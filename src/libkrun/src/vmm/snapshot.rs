// SPDX-License-Identifier: Apache-2.0
//! M9 VM snapshot file format + (de)serialization.
//!
//! Mechanism only — limina (the worker/supervisor) decides the path and when to snapshot. One
//! self-describing, CRC32-checked file holds every vCPU's [`VcpuState`], the VM-wide in-kernel
//! GIC blob, and the guest RAM regions (the caller skips the GPU/fs SHM window). Little-endian
//! throughout. The version is bumped on any layout change; a mismatched magic/version/CRC is a
//! hard, fail-closed error (Firecracker's "no cross-version migration" stance).

use std::fs;
use std::io;
use std::io::{Read as _, Write as _};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::sync_channel;

use devices::legacy::GpioState;
use devices::usb_state::{
    XhciEpState, XhciEventRingState, XhciPortState, XhciSlotState, XhciState,
};
use devices::virtio::MemState;
use hvf::{VcpuPower, VcpuState};
use utils::map_buf::MapBuf;
use vm_memory::{Bytes, GuestAddress, GuestMemoryBackend as _, GuestMemoryMmap};

const MAGIC: &[u8; 8] = b"LIMINAS1";
// v2 adds the legacy-device (PL061 GPIO) register section after the GIC blob (M9.2 restore wake).
// v3 widens every byte-section length prefix from u32 to u64: a guest-RAM region can be ≥ 4 GiB, and
// a u32 length silently truncated it (4 GiB → 0), so restore wrote back an empty region and the guest
// resumed into blank RAM. See `put_bytes`/`Reader::bytes`.
// v4 adds (a) a memory-layout identity header (fail closed if the restore worker's RAM/SHM layout
// differs from the captured one — else the restored PTEs/device mappings silently diverge) and (b) a
// per-device virtio-transport section (M9.3): devices the guest left `DRIVER_OK` across suspend (the
// GPU, which has no s2idle PM ops so it never resets/re-negotiates) need their transport re-activated
// on restore, or the fresh worker's device stays in INIT with dead queues and the guest wedges.
// v5 adds an optional GPU re-creation section (M9.3 venus snapshot-replay): the rutabaga-layer
// journal + per-context venus wire journals + mapped-blob contents, serialized by the GPU worker
// ('LGPU' payload). Replayed into the fresh renderer before the guest resumes so the guest's
// surviving venus world-view finds its host objects again instead of a dead ring.
// v6 (M9.4 snapshot speed) replaces the raw whole-RAM section + trailing whole-file CRC with:
// a CRC32 over the head (everything before the RAM section), then per-region CHUNKED FRAMES —
// all-zero chunks become data-less hole frames (a ballooned/idle guest is mostly zeros), the rest
// are lz4 block frames (or raw, if lz4 would grow them), each with its own CRC32 over the stored
// bytes. Save streams frames from a worker pool reading guest memory directly (no whole-RAM copy —
// the old path transiently held ~2× guest RAM and CRC'd ~9 GB serially, ~54 s for an 8 GiB guest);
// restore decompresses frames back into guest memory in parallel. Same fail-closed stance: bad
// magic/version, a head CRC mismatch, or any frame CRC/shape mismatch is a hard error.
// v7 adds an optional xHCI USB controller section (the M14 suspend/resume fix). A
// snapshot-suspend tears the worker down, so the controller's host-side state — its registers, the
// command-ring walker, the event-ring producer, and the per-slot / per-endpoint ring positions —
// is lost, while the guest resumes believing xHCI's own CSS/CRS save-restore preserved it: it
// light-resumes, its first command walks a blank controller, and USB dies. See
// docs/design/usb-xhci-snapshot/ in the limina repo.
// v8 adds each vCPU's PSCI power state. Deep suspend (PSCI SYSTEM_SUSPEND, which is what
// `systemctl suspend` means once we advertise PSCI 1.0) offlines every secondary through CPU_OFF
// and parks the caller in SYSTEM_SUSPEND, so a snapshot taken through the suspend bracket now
// captures parked vCPUs as a matter of course. Their saved PC is the instruction after a PSCI
// call that never returns; resuming them there makes a secondary return from CPU_OFF and the boot
// CPU return from a suspend it did not take, and the guest never executes anything again.
// v9 appends where every virtio-mmio device sits (type, base, irq). The guest's drivers are bound
// to those slots, and slots are handed out in attach order, so one device more or fewer shifts
// every device after it. Restore refuses a machine whose slots differ. A v8 file carries no
// record and is restored unchecked.
// v10 appends what each virtio-mmio device offered the guest: its feature bits, its queue count and
// the config fields that shape the driver's view of it (a console's port count, a GPU's scanouts).
// A build that changes any of them for a device at the same slot leaves the guest's driver bound to
// a device that is no longer the one it negotiated with; restore refuses it beside the slot check.
// A v9 file carries no fingerprint and is restored with only the slot check, and a warning.
// v11 appends the TPM: the device's registers and its backend's whole state, opaque here
// (`devices::tpm::TpmTis::save_state`). The guest resumes with no firmware run and no
// TPM2_Startup, so without it a restored TPM is a fresh one that has not started, and every
// command the guest sends it fails. A v10 file carries no TPM.
// v12 appends the virtio-mem device: its region, the requested size and the plugged runs. The
// plugged runs join the RAM regions; the rest of the region holds nothing, and reading it would
// give it pages. The guest's driver reads `plugged_size` back on thaw and expects the blocks it
// plugged, with their contents. A v11 file carries no virtio-mem device.
const VERSION: u32 = 12;
const OLDEST_READABLE_VERSION: u32 = 8;

/// v6 RAM chunk size: 4 MiB — large enough to amortize per-frame overhead, small enough to spread
/// across the worker pool and bound per-worker scratch memory.
const CHUNK_SIZE: usize = 4 << 20;
/// Frame kinds. ZERO carries no bytes (restore writes zeros); LZ4 is an lz4 block of the chunk;
/// RAW is the chunk verbatim (only when lz4 would not shrink it).
const FRAME_ZERO: u8 = 0;
const FRAME_LZ4: u8 = 1;
const FRAME_RAW: u8 = 2;

/// Worker-pool width for the RAM save/restore paths: every core but two, which stay free for the
/// VMM's own threads (the vCPUs are parked for both paths).
///
/// There is no upper cap. One used to sit at 8 on the belief that the pipeline was
/// memory-bandwidth-bound past that, but a 10 GiB save moves ~10 GB/s, a few percent of the
/// bandwidth; the save is lz4-bound and scales with workers (bench_real_snapshot, M4 Pro, lived-in
/// 10 GiB guest: 8 workers 1.13 s, 11 workers 0.92 s, 14 workers 0.87 s).
fn ram_workers() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().saturating_sub(2).max(2))
        .unwrap_or(4)
}

fn is_all_zero(b: &[u8]) -> bool {
    // u128 lanes; the unaligned head/tail are byte-checked. (A byte-wise `all()` over 4 MiB is the
    // hot path of the whole save — this vectorizes, plain bytes don't reliably.)
    let (head, mid, tail) = unsafe { b.align_to::<u128>() };
    head.iter().all(|&x| x == 0) && mid.iter().all(|&x| x == 0) && tail.iter().all(|&x| x == 0)
}

/// Whether nothing has ever been stored in these bytes of guest RAM, so that they are zeros which no
/// page holds: memory the guest never used, or gave back.
///
/// Reading them would make the pages, and so would writing zeros into them, and a VM suspended or
/// resumed would hold memory it never had. A page that is compressed or swapped out is not in core
/// either, and the kernel tells it apart (limina spikes/snapshot-memory, under real pressure).
fn untouched(mem: &GuestMemoryMmap, gpa: u64, len: usize) -> bool {
    // SAFETY: sysconf reads a constant.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let Ok(host) = mem.get_slice(GuestAddress(gpa), len) else {
        return false;
    };
    let host = host.ptr_guard().as_ptr() as usize;
    let first = host / page * page;
    let mut pages = vec![0 as libc::c_char; (host + len - first).div_ceil(page)];
    // SAFETY: the range is guest RAM, mapped for the life of `mem`; one byte per page of it.
    let rc = unsafe {
        libc::mincore(
            first as *const libc::c_void,
            host + len - first,
            pages.as_mut_ptr(),
        )
    };
    /// `MINCORE_PAGED_OUT` of `sys/mman.h`, which libc does not name.
    const PAGED_OUT: libc::c_int = 0x20;
    let held = (libc::MINCORE_INCORE | PAGED_OUT) as libc::c_char;
    rc == 0 && pages.iter().all(|&p| p & held == 0)
}

/// Memory-layout identity of the captured VM. Restore fails closed unless the fresh worker computes an
/// identical layout — the guest's page tables and the device SHM-window mappings are baked into the
/// snapshotted RAM at these exact addresses, so a mismatch (e.g. a different `--ram-mib`) is silent
/// corruption, not a migration.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct LayoutInfo {
    pub ram_start: u64,
    pub ram_last: u64,
    pub shm_start: u64,
    pub firmware: bool,
}

/// One virtqueue's negotiated register file, as the driver programmed it (guest-physical ring
/// addresses + size/ready). `next_avail`/`next_used` are deliberately NOT carried: after the
/// capture-time drain they equal `avail.idx == used.idx` in guest RAM, and the restore path derives
/// them from the restored rings (which also self-enforces the drain contract).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct QueueRegs {
    pub size: u16,
    pub ready: bool,
    pub desc: u64,
    pub avail: u64,
    pub used: u64,
}

/// A virtio-mmio device's transport state, captured for every transport still `device_status != 0` at
/// quiesce (today exactly virtio-gpu). Restore replays this as real negotiation writes, ending in the
/// genuine `DRIVER_OK`-triggered activation. `type_id`/`mmio_base`/`irq` are identity: restore fails
/// closed if the fresh worker registered the device differently.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DeviceTransportState {
    pub type_id: u32,
    pub mmio_base: u64,
    pub irq: u32,
    pub device_status: u32,
    pub acked_features: u64,
    pub config_generation: u32,
    pub isr: u32,
    pub queues: Vec<QueueRegs>,
}

/// Where one virtio-mmio device sits on the captured machine.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct DeviceSlot {
    pub type_id: u32,
    pub mmio_base: u64,
    pub irq: u32,
}

/// What one virtio-mmio device offered the guest on the captured machine, beyond where it sits.
///
/// Only what is fixed when the device is built: its offered features, its queue count, and the
/// config fields that decide what the guest's driver builds around it ([`topology`]). Config that
/// moves while the VM runs -- a disk's capacity, a balloon's target, a display's mode -- is not
/// part of it, or a restore on the same build would be refused.
///
/// [`topology`]: devices::virtio::VirtioDevice::snapshot_topology
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DeviceFingerprint {
    pub type_id: u32,
    pub mmio_base: u64,
    pub features: u64,
    pub queues: u32,
    pub topology: Vec<(String, u64)>,
}

impl DeviceFingerprint {
    fn offers(&self) -> String {
        let mut s = format!("features 0x{:x}, {} queues", self.features, self.queues);
        for (name, value) in &self.topology {
            s.push_str(&format!(", {name} {value}"));
        }
        s
    }
}

fn virtio_name(type_id: u32) -> String {
    match type_id {
        1 => "virtio-net".into(),
        2 => "virtio-blk".into(),
        3 => "virtio-console".into(),
        4 => "virtio-rng".into(),
        5 => "virtio-balloon".into(),
        16 => "virtio-gpu".into(),
        18 => "virtio-input".into(),
        19 => "virtio-vsock".into(),
        25 => "virtio-snd".into(),
        26 => "virtio-fs".into(),
        34 => "virtio-i2c".into(),
        t => format!("virtio type {t}"),
    }
}

fn describe(slots: &[&DeviceSlot]) -> String {
    slots
        .iter()
        .map(|s| {
            format!(
                "{} @0x{:x} irq {}",
                virtio_name(s.type_id),
                s.mmio_base,
                s.irq
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// How the machine being restored into differs from the captured one, or `None` if the two
/// place the same devices at the same slots.
pub fn slot_mismatch(captured: &[DeviceSlot], here: &[DeviceSlot]) -> Option<String> {
    let gone: Vec<_> = captured.iter().filter(|s| !here.contains(s)).collect();
    let new: Vec<_> = here.iter().filter(|s| !captured.contains(s)).collect();
    if gone.is_empty() && new.is_empty() {
        return None;
    }
    let mut parts = Vec::new();
    if !gone.is_empty() {
        parts.push(format!("suspended with {}", describe(&gone)));
    }
    if !new.is_empty() {
        parts.push(format!("now has {}", describe(&new)));
    }
    Some(parts.join("; "))
}

/// How the devices of the machine being restored into differ from the captured ones in what they
/// offer the guest, or `None` if every device at a captured slot offers what it did. A device at
/// a slot only one side has is [`slot_mismatch`]'s to report.
pub fn fingerprint_mismatch(
    captured: &[DeviceFingerprint],
    here: &[DeviceFingerprint],
) -> Option<String> {
    let parts: Vec<String> = captured
        .iter()
        .filter_map(|c| {
            let h = here
                .iter()
                .find(|h| h.type_id == c.type_id && h.mmio_base == c.mmio_base)?;
            (h != c).then(|| {
                format!(
                    "{} @0x{:x} was suspended offering {}, and now offers {}",
                    virtio_name(c.type_id),
                    c.mmio_base,
                    c.offers(),
                    h.offers()
                )
            })
        })
        .collect();
    (!parts.is_empty()).then(|| parts.join("; "))
}

/// Everything in a snapshot except the guest RAM (v6: RAM is streamed separately as chunked
/// frames — see [`write_streaming`] / [`SnapshotFile::apply_ram`]).
pub struct SnapshotHead {
    /// Per-vCPU architectural state, in vCPU-index order.
    pub vcpus: Vec<VcpuState>,
    /// The VM-wide in-kernel GICv3 distributor/redistributor blob.
    pub gic: Vec<u8>,
    /// The PL061 GPIO register file, if the VM has a GPIO device. Restored before the guest resumes
    /// so the injected wake demuxes (M9.2). `None` when there is no GPIO device (non-macOS/aarch64).
    pub gpio: Option<GpioState>,
    /// Memory-layout identity — checked against the restore worker's layout, fail-closed.
    pub layout: LayoutInfo,
    /// Per-device virtio-transport state for devices left `DRIVER_OK` across suspend (M9.3).
    pub devices: Vec<DeviceTransportState>,
    /// v5: the GPU re-creation section ('LGPU' payload from the GPU worker), if the VM had a
    /// venus renderer with recorded state. `None` = nothing to replay (software-2D / stock guest).
    pub gpu: Option<MapBuf>,
    /// v7: the emulated xHCI USB controller's host-side state, restored into the fresh
    /// controller before the guest resumes so its USB devices survive the suspend transparently.
    /// `None` when the VM has no USB controller.
    pub usb: Option<XhciState>,
    /// v9: every virtio-mmio device's slot. `None` for a v8 file, which never recorded them.
    pub slots: Option<Vec<DeviceSlot>>,
    /// v10: what every virtio-mmio device offered the guest. `None` for a file older than v10.
    pub fingerprints: Option<Vec<DeviceFingerprint>>,
    /// v11: the TPM, as `devices::tpm::TpmTis::save_state` saved it. `None` when the VM has no
    /// TPM, and for a file older than v11.
    pub tpm: Option<Vec<u8>>,
    /// v12: the virtio-mem device. `None` when the VM has none, and for a file older than v12.
    pub hotplug: Option<MemState>,
}

/// CRC-32 (IEEE 802.3, reflected): the head's and every RAM frame's integrity check.
///
/// It runs over the whole snapshot on both save and restore, so it must be fast: `crc32fast`
/// uses the ARMv8 CRC32 instructions: 11 GB/s on one core against the old byte-at-a-time table's
/// 0.5 GB/s, which cost ~7 s of worker time per save and again per restore of a 3.5 GB snapshot.
/// Same polynomial, init and final xor, so files written by either implementation verify under the
/// other.
fn crc32(data: &[u8]) -> u32 {
    crc32fast::hash(data)
}

// --- encode ---------------------------------------------------------------------------------

fn put_u16(v: &mut Vec<u8>, x: u16) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put_u64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put_u128(v: &mut Vec<u8>, x: u128) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put_bytes(v: &mut Vec<u8>, b: &[u8]) {
    // u64, not u32: a guest-RAM region routinely exceeds 4 GiB and a u32 length truncated it to 0.
    put_u64(v, b.len() as u64);
    v.extend_from_slice(b);
}
fn put_u64_slice(v: &mut Vec<u8>, s: &[u64]) {
    put_u32(v, s.len() as u32);
    for &x in s {
        put_u64(v, x);
    }
}

fn encode_vcpu(v: &mut Vec<u8>, s: &VcpuState) {
    for &x in &s.x {
        put_u64(v, x);
    }
    put_u64(v, s.pc);
    put_u64(v, s.cpsr);
    put_u64(v, s.fpcr);
    put_u64(v, s.fpsr);
    for &q in &s.q {
        put_u128(v, q);
    }
    put_u64_slice(v, &s.sysregs);
    put_u64_slice(v, &s.icc);
    put_u64(v, s.vtimer_offset);
    v.push(s.vtimer_masked as u8);
    v.push(s.pending_irq as u8);
    v.push(s.pending_fiq as u8);
    // v8: PSCI power state. Tag 0 = Running, 1 = Offline, 2 = SystemSuspended (+ entry,
    // context_id). A parked vCPU's saved PC sits after a PSCI call that must not return, so
    // without this the restore resumes it into a state the architecture forbids.
    match s.power {
        VcpuPower::Running => v.push(0),
        VcpuPower::Offline => v.push(1),
        VcpuPower::SystemSuspended { entry, context_id } => {
            v.push(2);
            put_u64(v, entry);
            put_u64(v, context_id);
        }
    }
}

fn encode_head(head: &SnapshotHead) -> Vec<u8> {
    encode_head_as(head, VERSION)
}

/// The head as version `version` lays it out. Only [`VERSION`] is ever written to a file; the
/// tests write older layouts to check how they are read.
fn encode_head_as(head: &SnapshotHead, version: u32) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(MAGIC);
    put_u32(&mut v, version);
    put_u32(&mut v, head.vcpus.len() as u32);
    for s in &head.vcpus {
        encode_vcpu(&mut v, s);
    }
    put_bytes(&mut v, &head.gic);
    // Legacy-device (PL061 GPIO) register section: a presence byte, then the 8 registers.
    match &head.gpio {
        Some(g) => {
            v.push(1);
            for x in [
                g.data, g.dir, g.isense, g.ibe, g.iev, g.im, g.istate, g.afsel,
            ] {
                put_u32(&mut v, x);
            }
        }
        None => v.push(0),
    }
    // v4 memory-layout identity header.
    put_u64(&mut v, head.layout.ram_start);
    put_u64(&mut v, head.layout.ram_last);
    put_u64(&mut v, head.layout.shm_start);
    v.push(head.layout.firmware as u8);
    // v4 per-device virtio-transport section.
    put_u32(&mut v, head.devices.len() as u32);
    for d in &head.devices {
        put_u32(&mut v, d.type_id);
        put_u64(&mut v, d.mmio_base);
        put_u32(&mut v, d.irq);
        put_u32(&mut v, d.device_status);
        put_u64(&mut v, d.acked_features);
        put_u32(&mut v, d.config_generation);
        put_u32(&mut v, d.isr);
        put_u32(&mut v, d.queues.len() as u32);
        for q in &d.queues {
            put_u16(&mut v, q.size);
            v.push(q.ready as u8);
            put_u64(&mut v, q.desc);
            put_u64(&mut v, q.avail);
            put_u64(&mut v, q.used);
        }
    }
    // v5 GPU re-creation section: presence byte + bytes. v6 compresses it — on a lived-in venus
    // guest the 'LGPU' payload (journal + blob + memory contents) dominates the head (hundreds of
    // MB) and lz4s well. Kind 2 = lz4 with the uncompressed size prefixed; kind 1 = raw fallback
    // when lz4 would not shrink it (tiny payloads).
    match &head.gpu {
        Some(g) => {
            let mut buf = MapBuf::zeroed(lz4_flex::block::get_maximum_output_size(g.len()));
            match lz4_flex::block::compress_into(g, &mut buf) {
                Ok(n) if n < g.len() => {
                    v.push(2);
                    put_u64(&mut v, g.len() as u64);
                    put_bytes(&mut v, &buf[..n]);
                }
                _ => {
                    v.push(1);
                    put_bytes(&mut v, g);
                }
            }
        }
        None => v.push(0),
    }
    // v7 xHCI USB controller section: a presence byte, then the register file, the ring positions
    // and the per-slot/per-endpoint state. Small and fixed-shape (no compression).
    match &head.usb {
        Some(u) => {
            v.push(1);
            encode_usb(&mut v, u);
        }
        None => v.push(0),
    }
    let slots = head.slots.as_deref().unwrap_or_default();
    put_u32(&mut v, slots.len() as u32);
    for s in slots {
        put_u32(&mut v, s.type_id);
        put_u64(&mut v, s.mmio_base);
        put_u32(&mut v, s.irq);
    }
    if version >= 10 {
        let prints = head.fingerprints.as_deref().unwrap_or_default();
        put_u32(&mut v, prints.len() as u32);
        for f in prints {
            put_u32(&mut v, f.type_id);
            put_u64(&mut v, f.mmio_base);
            put_u64(&mut v, f.features);
            put_u32(&mut v, f.queues);
            put_u32(&mut v, f.topology.len() as u32);
            for (name, value) in &f.topology {
                put_bytes(&mut v, name.as_bytes());
                put_u64(&mut v, *value);
            }
        }
    }
    if version >= 11 {
        match &head.tpm {
            Some(t) => {
                v.push(1);
                put_bytes(&mut v, t);
            }
            None => v.push(0),
        }
    }
    if version >= 12 {
        match &head.hotplug {
            Some(m) => {
                v.push(1);
                put_u64(&mut v, m.addr);
                put_u64(&mut v, m.region_size);
                put_u64(&mut v, m.requested_size);
                put_u32(&mut v, m.plugged.len() as u32);
                for &(gpa, len) in &m.plugged {
                    put_u64(&mut v, gpa);
                    put_u64(&mut v, len);
                }
            }
            None => v.push(0),
        }
    }
    v
}

/// Encode a ring position (dequeue pointer + Consumer Cycle State), presence-prefixed.
fn put_ring_pos(v: &mut Vec<u8>, p: &Option<(u64, bool)>) {
    match p {
        Some((ptr, ccs)) => {
            v.push(1);
            put_u64(v, *ptr);
            v.push(*ccs as u8);
        }
        None => v.push(0),
    }
}

fn encode_usb(v: &mut Vec<u8>, u: &XhciState) {
    put_u32(v, u.usbcmd);
    put_u32(v, u.usbsts);
    put_u32(v, u.dnctrl);
    put_u64(v, u.crcr);
    put_u64(v, u.dcbaap);
    put_u32(v, u.config);
    put_u32(v, u.iman);
    put_u32(v, u.imod);
    put_u32(v, u.erstsz);
    put_u64(v, u.erstba);
    put_u64(v, u.erdp);
    v.push(u.next_address);
    v.push(u.crcr_stop_write as u8);
    // Ports: PORTSC + the attached gadget's (idVendor, idProduct) identity.
    put_u32(v, u.ports.len() as u32);
    for p in &u.ports {
        put_u32(v, p.portsc);
        match p.model_id {
            Some((vid, pid)) => {
                v.push(1);
                put_u16(v, vid);
                put_u16(v, pid);
            }
            None => v.push(0),
        }
    }
    put_ring_pos(v, &u.cmd_ring);
    match &u.event_ring {
        Some(er) => {
            v.push(1);
            put_u64(v, er.seg_base);
            put_u32(v, er.seg_size);
            put_u32(v, er.enqueue_idx);
            v.push(er.pcs as u8);
        }
        None => v.push(0),
    }
    put_u32(v, u.slots.len() as u32);
    for s in &u.slots {
        v.push(s.slot_id);
        v.push(s.port);
        v.push(s.address);
        put_u32(v, s.state);
        v.push(s.config_value);
        put_ring_pos(v, &s.ep0_ring);
        put_u32(v, s.eps.len() as u32);
        for e in &s.eps {
            v.push(e.dci);
            put_u64(v, e.ring.0);
            v.push(e.ring.1 as u8);
            v.push(e.dir_in as u8);
            put_u32(v, e.ep_type);
            put_u32(v, e.state);
            put_u64(v, e.generation);
        }
    }
    v.push(u.work_run_started as u8);
    v.push(u.work_cmd_doorbell as u8);
    v.push(u.work_cmd_abort as u8);
    put_u32(v, u.work_ep_doorbells.len() as u32);
    for (slot, dci) in &u.work_ep_doorbells {
        v.push(*slot);
        v.push(*dci);
    }
    put_u32(v, u.work_port_events.len() as u32);
    for p in &u.work_port_events {
        v.push(*p);
    }
}

/// Save-side counters, for the operator-visible summary log line.
#[derive(Default)]
pub struct SaveStats {
    /// Total guest-RAM bytes covered (the uncompressed size).
    pub ram_bytes: u64,
    /// Bytes actually written to the file.
    pub written_bytes: u64,
    pub zero_frames: u64,
    pub lz4_frames: u64,
    pub raw_frames: u64,
    /// Where the wall time went, for the summary line. `head` is the encode (the GPU section's
    /// compress is serial); `write` and `wait` are the writer thread's time in `write`/`flush`
    /// and waiting on the pool; `work` and `stall` are summed over the pool's workers (reading +
    /// compressing chunks, and blocked handing a frame to a writer that is behind).
    pub head: std::time::Duration,
    pub write: std::time::Duration,
    pub wait: std::time::Duration,
    pub work: std::time::Duration,
    pub stall: std::time::Duration,
    /// The pool's width.
    pub workers: usize,
}

/// One produced RAM frame, in flight from a compressor worker to the writer.
struct Frame {
    off: u64,
    kind: u8,
    crc: u32,
    /// Of its own mapping: frames come in every size, and the heap would keep each it is given back.
    data: MapBuf,
}

/// Serialize a snapshot to `path`: the head (+ its CRC32), then each RAM region as chunked frames
/// produced by a worker pool reading `mem` directly — no whole-RAM intermediate copy. `regions` is
/// the caller's (gpa, len) list (the GPU/fs SHM window already excluded). vCPUs must be parked:
/// the workers read live guest memory.
///
/// The head's GPU section is taken once it is encoded: it runs to hundreds of MB, and the RAM
/// follows it into a VM that already holds all of its own.
pub fn write_streaming(
    path: &Path,
    head: &mut SnapshotHead,
    mem: &GuestMemoryMmap,
    regions: &[(u64, u64)],
) -> io::Result<SaveStats> {
    use std::sync::atomic::AtomicU64;
    use std::time::{Duration, Instant};
    // Owner-only: the file holds guest RAM, and with a TPM the TPM's seeds. Set as well as
    // created so: a file left by an interrupted save keeps the mode it was made with.
    let file = {
        use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
        let file = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(path)?;
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
        file
    };
    let mut out = io::BufWriter::with_capacity(4 << 20, file);
    let t = Instant::now();
    let mut hv = encode_head(head);
    head.gpu = None;
    let hcrc = crc32(&hv);
    put_u32(&mut hv, hcrc);
    put_u32(&mut hv, regions.len() as u32);
    let head_time = t.elapsed();
    let t = Instant::now();
    out.write_all(&hv)?;

    let mut stats = SaveStats {
        written_bytes: hv.len() as u64,
        head: head_time,
        write: t.elapsed(),
        ..Default::default()
    };
    drop(hv);
    let work_ns = AtomicU64::new(0);
    let stall_ns = AtomicU64::new(0);
    let workers = ram_workers();
    stats.workers = workers;
    for &(gpa, len) in regions {
        stats.ram_bytes += len;
        let nchunks = len.div_ceil(CHUNK_SIZE as u64) as usize;
        let mut rh = Vec::new();
        put_u64(&mut rh, gpa);
        put_u64(&mut rh, len);
        put_u32(&mut rh, CHUNK_SIZE as u32);
        put_u32(&mut rh, nchunks as u32);
        out.write_all(&rh)?;
        stats.written_bytes += rh.len() as u64;

        let next = AtomicUsize::new(0);
        std::thread::scope(|s| -> io::Result<()> {
            let (tx, rx) = sync_channel::<io::Result<Frame>>(workers);
            for _ in 0..workers {
                let tx = tx.clone();
                let next = &next;
                let (work_ns, stall_ns) = (&work_ns, &stall_ns);
                s.spawn(move || {
                    let mut inbuf = vec![0u8; CHUNK_SIZE];
                    let mut outbuf =
                        vec![0u8; lz4_flex::block::get_maximum_output_size(CHUNK_SIZE)];
                    let (mut work, mut stall) = (Duration::ZERO, Duration::ZERO);
                    let account = |work: Duration, stall: Duration| {
                        work_ns.fetch_add(work.as_nanos() as u64, Ordering::Relaxed);
                        stall_ns.fetch_add(stall.as_nanos() as u64, Ordering::Relaxed);
                    };
                    loop {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= nchunks {
                            account(work, stall);
                            return;
                        }
                        let t = Instant::now();
                        let off = idx as u64 * CHUNK_SIZE as u64;
                        let clen = (len - off).min(CHUNK_SIZE as u64) as usize;
                        let res = (|| -> io::Result<Frame> {
                            let empty = || Frame {
                                off,
                                kind: FRAME_ZERO,
                                crc: 0,
                                data: MapBuf::with_capacity(0),
                            };
                            if untouched(mem, gpa + off, clen) {
                                return Ok(empty());
                            }
                            mem.read_slice(&mut inbuf[..clen], GuestAddress(gpa + off))
                                .map_err(|e| {
                                    io::Error::other(format!(
                                        "snapshot: reading RAM at 0x{:x}: {e:?}",
                                        gpa + off
                                    ))
                                })?;
                            if is_all_zero(&inbuf[..clen]) {
                                return Ok(empty());
                            }
                            let n = lz4_flex::block::compress_into(&inbuf[..clen], &mut outbuf)
                                .map_err(|e| io::Error::other(format!("snapshot: lz4: {e}")))?;
                            let (kind, data) = if n < clen {
                                (FRAME_LZ4, MapBuf::from(&outbuf[..n]))
                            } else {
                                (FRAME_RAW, MapBuf::from(&inbuf[..clen]))
                            };
                            let crc = crc32(&data);
                            Ok(Frame {
                                off,
                                kind,
                                crc,
                                data,
                            })
                        })();
                        let failed = res.is_err();
                        work += t.elapsed();
                        let t = Instant::now();
                        let sent = tx.send(res).is_ok();
                        stall += t.elapsed();
                        if !sent || failed {
                            account(work, stall);
                            return; // writer gone (error abort), or our own error is now delivered
                        }
                    }
                });
            }
            drop(tx);
            // Frames arrive in completion order; each carries its offset, so order is immaterial.
            for _ in 0..nchunks {
                let t = Instant::now();
                let frame = rx
                    .recv()
                    .map_err(|_| io::Error::other("snapshot: compressor workers died"))??;
                stats.wait += t.elapsed();
                let t = Instant::now();
                let mut fh = Vec::with_capacity(21);
                put_u64(&mut fh, frame.off);
                fh.push(frame.kind);
                match frame.kind {
                    FRAME_ZERO => stats.zero_frames += 1,
                    _ => {
                        put_u32(&mut fh, frame.crc);
                        put_u64(&mut fh, frame.data.len() as u64);
                        if frame.kind == FRAME_LZ4 {
                            stats.lz4_frames += 1;
                        } else {
                            stats.raw_frames += 1;
                        }
                    }
                }
                out.write_all(&fh)?;
                out.write_all(&frame.data)?;
                stats.write += t.elapsed();
                stats.written_bytes += (fh.len() + frame.data.len()) as u64;
            }
            Ok(())
        })?;
    }
    let t = Instant::now();
    out.flush()?;
    stats.write += t.elapsed();
    stats.work = Duration::from_nanos(work_ns.into_inner());
    stats.stall = Duration::from_nanos(stall_ns.into_inner());
    Ok(stats)
}

// --- decode ---------------------------------------------------------------------------------

/// A bounds-checked little-endian cursor; every read fails closed on underrun.
/// Where a [`Reader`] gets its bytes: a buffer already in memory, or a snapshot file that is still
/// landing, in which case reads wait for the bytes they need.
enum Src<'a> {
    #[cfg(test)]
    Mem(&'a [u8]),
    File(&'a StreamedFile),
}

struct Reader<'a> {
    src: Src<'a>,
    pos: usize,
}

fn corrupt(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("snapshot: {what}"))
}

impl<'a> Reader<'a> {
    #[cfg(test)]
    fn mem(buf: &'a [u8]) -> Self {
        Reader {
            src: Src::Mem(buf),
            pos: 0,
        }
    }
    fn file(f: &'a StreamedFile, pos: usize) -> Self {
        Reader {
            src: Src::File(f),
            pos,
        }
    }
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or_else(|| corrupt("overflow"))?;
        let s = match self.src {
            #[cfg(test)]
            Src::Mem(buf) => buf.get(self.pos..end).ok_or_else(|| corrupt("truncated"))?,
            Src::File(f) => {
                f.wait_for(end)?;
                f.slice(self.pos, n)
            }
        };
        self.pos = end;
        Ok(s)
    }
    fn u16(&mut self) -> io::Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn u128(&mut self) -> io::Result<u128> {
        Ok(u128::from_le_bytes(self.take(16)?.try_into().unwrap()))
    }
    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn bytes(&mut self) -> io::Result<Vec<u8>> {
        let n = self.u64()? as usize;
        Ok(self.take(n)?.to_vec())
    }
}

/// Ceilings on the counts the head reads before its CRC is checked (see [`bounded_count`]). A vCPU
/// count comes from a `u8` (`krun_set_vm_config`); a vCPU saves 113 system registers and 9 GIC CPU
/// interface ones; the others are far past any device model.
const MAX_VCPUS: u32 = 255;
const MAX_VCPU_REGS: u32 = 1024;
const MAX_DEVICES: u32 = 1024;
const MAX_QUEUES: u32 = 1024;

fn decode_u64_vec(r: &mut Reader) -> io::Result<Vec<u64>> {
    let n = bounded_count(r, MAX_VCPU_REGS, "register")?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(r.u64()?);
    }
    Ok(out)
}

fn decode_vcpu(r: &mut Reader) -> io::Result<VcpuState> {
    let mut x = [0u64; 31];
    for slot in &mut x {
        *slot = r.u64()?;
    }
    let pc = r.u64()?;
    let cpsr = r.u64()?;
    let fpcr = r.u64()?;
    let fpsr = r.u64()?;
    let mut q = [0u128; 32];
    for slot in &mut q {
        *slot = r.u128()?;
    }
    let sysregs = decode_u64_vec(r)?;
    let icc = decode_u64_vec(r)?;
    let vtimer_offset = r.u64()?;
    let vtimer_masked = r.u8()? != 0;
    let pending_irq = r.u8()? != 0;
    let pending_fiq = r.u8()? != 0;
    let power = match r.u8()? {
        0 => VcpuPower::Running,
        1 => VcpuPower::Offline,
        2 => VcpuPower::SystemSuspended {
            entry: r.u64()?,
            context_id: r.u64()?,
        },
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown vCPU power tag {other}"),
            ));
        }
    };
    Ok(VcpuState {
        x,
        pc,
        cpsr,
        fpcr,
        fpsr,
        q,
        sysregs,
        icc,
        vtimer_offset,
        vtimer_masked,
        pending_irq,
        pending_fiq,
        power,
    })
}

/// A snapshot's leading bytes, read into memory by a background thread and readable as they land:
/// the head, whose length only parsing it tells.
///
/// The read keeps [`HEAD_AHEAD`] in front of the furthest byte asked for, so it runs on under the
/// parse and stops soon after it. The buffer has room for the whole file, and only what is read
/// costs memory.
///
/// The buffer is written only by the reader thread and only past `filled`, and every slice handed
/// out lies below `filled`, so no reader ever aliases bytes still being written. The reader
/// thread holds its own `Arc`, so the buffer outlives it.
struct StreamedFile {
    ptr: *mut u8,
    len: usize,
    /// How many leading bytes have landed. Only grows.
    filled: AtomicUsize,
    want: Mutex<Want>,
    /// Signalled when bytes land, when more are wanted, and when the read ends early.
    moved: std::sync::Condvar,
}

/// How far past what the head parse has asked for its reader goes.
const HEAD_AHEAD: usize = 32 << 20;

#[derive(Default)]
struct Want {
    /// The furthest byte anything has waited for.
    end: usize,
    /// Why the reader stopped short, once it has.
    failure: Option<(io::ErrorKind, String)>,
    /// Set once the head is parsed, or given up on: the reader stops.
    cancel: bool,
}

// SAFETY: the raw buffer is shared by the rules above; everything else is already Sync.
unsafe impl Send for StreamedFile {}
unsafe impl Sync for StreamedFile {}

impl StreamedFile {
    fn sized(len: usize, filled: usize) -> io::Result<Self> {
        // SAFETY: a fresh mapping, whose pages stay untouched until the read writes each once.
        // Its own and not the heap's, for the reason `utils::map_buf` gives.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len.max(1),
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(StreamedFile {
            ptr: ptr.cast(),
            len,
            filled: AtomicUsize::new(filled),
            want: Mutex::default(),
            moved: std::sync::Condvar::new(),
        })
    }

    fn open(path: &Path) -> io::Result<std::sync::Arc<Self>> {
        let mut file = fs::File::open(path)?;
        let len = usize::try_from(file.metadata()?.len())
            .map_err(|_| corrupt("snapshot larger than the address space"))?;
        let sf = std::sync::Arc::new(Self::sized(len, 0)?);
        let bg = sf.clone();
        std::thread::Builder::new()
            .name("snapshot-head".into())
            .spawn(move || bg.fill(&mut file))?;
        Ok(sf)
    }

    /// A file whose bytes are all in memory already: no reader thread, nothing left to land.
    #[cfg(any(test, fuzzing))]
    fn landed(buf: &[u8]) -> std::sync::Arc<Self> {
        let sf = Self::sized(buf.len(), buf.len()).expect("a mapping for the bytes");
        // SAFETY: the mapping holds `buf.len()` bytes and nothing else has seen it yet.
        unsafe { std::ptr::copy_nonoverlapping(buf.as_ptr(), sf.ptr, buf.len()) };
        std::sync::Arc::new(sf)
    }

    fn fill(&self, file: &mut fs::File) {
        const READ_CHUNK: usize = 8 << 20;
        let mut at = 0;
        while at < self.len {
            let limit = {
                let mut w = self.want.lock().unwrap();
                loop {
                    if w.cancel {
                        return;
                    }
                    if at < w.end + HEAD_AHEAD {
                        break (w.end + HEAD_AHEAD).min(self.len);
                    }
                    w = self.moved.wait(w).unwrap();
                }
            };
            let n = (limit - at).min(READ_CHUNK);
            // SAFETY: `at..at + n` is past `filled`, so no slice of it has been handed out.
            let dst = unsafe { std::slice::from_raw_parts_mut(self.ptr.add(at), n) };
            match file.read(dst) {
                Ok(0) => {
                    return self.fail(io::ErrorKind::UnexpectedEof, "the file shrank".into());
                }
                Ok(k) => {
                    at += k;
                    self.filled.store(at, Ordering::Release);
                    // Taken so a waiter between its check and its wait cannot miss this.
                    let _w = self.want.lock().unwrap();
                    self.moved.notify_all();
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return self.fail(e.kind(), e.to_string()),
            }
        }
    }

    fn fail(&self, kind: io::ErrorKind, msg: String) {
        self.want.lock().unwrap().failure = Some((kind, format!("snapshot read: {msg}")));
        self.moved.notify_all();
    }

    /// Nothing more will be asked for.
    fn cancel(&self) {
        self.want.lock().unwrap().cancel = true;
        self.moved.notify_all();
    }

    /// Block until the first `end` bytes have landed.
    fn wait_for(&self, end: usize) -> io::Result<()> {
        if end > self.len {
            return Err(corrupt("truncated"));
        }
        if self.filled.load(Ordering::Acquire) >= end {
            return Ok(());
        }
        let mut w = self.want.lock().unwrap();
        if w.end < end {
            w.end = end;
            self.moved.notify_all();
        }
        loop {
            if self.filled.load(Ordering::Acquire) >= end {
                return Ok(());
            }
            if let Some((kind, msg)) = &w.failure {
                return Err(io::Error::new(*kind, msg.clone()));
            }
            w = self.moved.wait(w).unwrap();
        }
    }

    /// `n` bytes at `off`, which the caller has already waited for.
    fn slice(&self, off: usize, n: usize) -> &[u8] {
        assert!(off + n <= self.filled.load(Ordering::Acquire));
        // SAFETY: landed bytes below `filled` are never written again.
        unsafe { std::slice::from_raw_parts(self.ptr.add(off), n) }
    }
}

impl Drop for StreamedFile {
    fn drop(&mut self) {
        // SAFETY: the mapping `sized` made; the reader thread's Arc is gone, so nothing else can
        // touch it.
        unsafe { libc::munmap(self.ptr.cast(), self.len.max(1)) };
    }
}

/// How many frames of a snapshot are in memory at once, [`CHUNK_SIZE`] each at most: enough for
/// every worker to have one and another waiting.
fn frame_buffers() -> usize {
    ram_workers() * 2 + 4
}

/// One RAM frame as stored in the file, checked against its region but not yet against its CRC.
struct StoredFrame {
    gpa: u64,
    ulen: usize,
    kind: u8,
    crc: u32,
    buf: MapBuf,
    /// How much of `buf` is the frame's.
    len: usize,
}

/// The RAM section, read frame by frame on a thread of its own from the moment the head is known
/// to be sound, so that a cold resume's IO overlaps the rest of the restore.
///
/// The frames pass through [`frame_buffers`] buffers, handed back once used: a VM resuming never
/// holds its snapshot beside the RAM the snapshot fills. Reused and not made afresh, because
/// mapping and unmapping each one stalls the pool, which is faulting guest RAM in at the time.
struct FrameStream {
    frames: crossbeam_channel::Receiver<io::Result<StoredFrame>>,
    spent: crossbeam_channel::Sender<MapBuf>,
}

impl FrameStream {
    /// Read `src`, which is at the RAM section. The reader stops when the stream is dropped.
    fn start(src: impl io::Read + Send + 'static) -> io::Result<Self> {
        let (tx, frames) = crossbeam_channel::bounded(frame_buffers());
        let (spent, back) = crossbeam_channel::unbounded();
        std::thread::Builder::new()
            .name("snapshot-read".into())
            .spawn(move || {
                let mut made = 0;
                let buffer = || {
                    if made < frame_buffers() && back.is_empty() {
                        made += 1;
                        return Some(MapBuf::zeroed(CHUNK_SIZE));
                    }
                    back.recv().ok()
                };
                let src = io::BufReader::with_capacity(64 << 10, src);
                if let Err(e) = read_frames(src, buffer, |f| tx.send(Ok(f)).is_ok()) {
                    let _ = tx.send(Err(e));
                }
            })?;
        Ok(FrameStream { frames, spent })
    }
}

/// Read the RAM section from `src`: each frame into a buffer from `buffer`, and on to `emit`. Ends
/// early, and well, when either has nobody left on the other side.
fn read_frames(
    mut src: impl io::Read,
    mut buffer: impl FnMut() -> Option<MapBuf>,
    mut emit: impl FnMut(StoredFrame) -> bool,
) -> io::Result<()> {
    fn fixed<const N: usize>(src: &mut impl io::Read) -> io::Result<[u8; N]> {
        let mut b = [0; N];
        src.read_exact(&mut b).map_err(short)?;
        Ok(b)
    }
    fn short(e: io::Error) -> io::Error {
        match e.kind() {
            io::ErrorKind::UnexpectedEof => corrupt("truncated"),
            kind => io::Error::new(kind, format!("snapshot read: {e}")),
        }
    }
    let region_count = u32::from_le_bytes(fixed(&mut src)?);
    for _ in 0..region_count {
        let gpa = u64::from_le_bytes(fixed(&mut src)?);
        let len = u64::from_le_bytes(fixed(&mut src)?);
        let chunk = u32::from_le_bytes(fixed(&mut src)?) as u64;
        let nframes = u32::from_le_bytes(fixed(&mut src)?);
        if gpa.checked_add(len).is_none() {
            return Err(corrupt("region past the top of the address space"));
        }
        // Every frame is sized by the chunk, and every version this reads writes CHUNK_SIZE, which
        // is what the buffers hold: anything larger is corruption.
        if chunk == 0 || chunk > CHUNK_SIZE as u64 {
            return Err(corrupt("implausible chunk size"));
        }
        if nframes as u64 != len.div_ceil(chunk) {
            return Err(corrupt("frame count does not cover the region"));
        }
        for _ in 0..nframes {
            let off = u64::from_le_bytes(fixed(&mut src)?);
            let [kind] = fixed(&mut src)?;
            if off >= len || off % chunk != 0 {
                return Err(corrupt("frame offset out of range"));
            }
            let ulen = (len - off).min(chunk) as usize;
            let mut frame = StoredFrame {
                gpa: gpa + off,
                ulen,
                kind,
                crc: 0,
                buf: MapBuf::with_capacity(0),
                len: 0,
            };
            match kind {
                FRAME_ZERO => {}
                FRAME_LZ4 | FRAME_RAW => {
                    frame.crc = u32::from_le_bytes(fixed(&mut src)?);
                    let stored = u64::from_le_bytes(fixed(&mut src)?);
                    // The writer stores a chunk raw when lz4 would not make it smaller.
                    if stored > ulen as u64 {
                        return Err(corrupt("frame larger than its chunk"));
                    }
                    frame.len = stored as usize;
                    let Some(buf) = buffer() else { return Ok(()) };
                    frame.buf = buf;
                    src.read_exact(&mut frame.buf[..frame.len]).map_err(short)?;
                }
                _ => return Err(corrupt("bad frame kind")),
            }
            if !emit(frame) {
                return Ok(());
            }
        }
    }
    match src.read(&mut [0])? {
        0 => Ok(()),
        _ => Err(corrupt("trailing garbage after RAM section")),
    }
}

/// A parsed-and-verified snapshot head, plus the RAM section still streaming in behind it, which
/// [`Self::apply_ram`] applies straight into guest memory.
pub struct SnapshotFile {
    pub head: SnapshotHead,
    /// Taken by the apply.
    ram: Mutex<Option<FrameStream>>,
    /// Byte offset of the RAM section (the u32 region count) within the file.
    #[cfg(test)]
    ram_off: usize,
}

/// Restore-side counters, for the operator-visible summary log line.
#[derive(Default)]
pub struct ApplyStats {
    /// Total guest-RAM bytes reconstructed (holes included).
    pub ram_bytes: u64,
    pub zero_frames: u64,
    pub data_frames: u64,
    /// Summed over the pool's workers: verifying + decompressing frames, and storing the result
    /// into guest memory (where first-touch page faults land).
    pub decode: std::time::Duration,
    pub store: std::time::Duration,
}

impl SnapshotFile {
    /// Decompress every RAM frame into `mem`. Holes are written as zeros where RAM holds anything:
    /// the fresh worker already wrote a boot payload + FDT into it, which the snapshot must fully
    /// overwrite.
    /// Parallel across a worker pool; frames target disjoint ranges. Fails closed on any frame
    /// CRC/shape mismatch or an out-of-range write.
    ///
    /// Once: the frames are let go of as they are applied.
    pub fn apply_ram(&self, mem: &GuestMemoryMmap) -> io::Result<ApplyStats> {
        use std::time::{Duration, Instant};
        let Some(FrameStream { frames, spent }) = self.ram.lock().unwrap().take() else {
            return Err(io::Error::other("snapshot: its RAM was applied already"));
        };
        let first_err: Mutex<Option<io::Error>> = Mutex::new(None);
        let decode_ns = std::sync::atomic::AtomicU64::new(0);
        let store_ns = std::sync::atomic::AtomicU64::new(0);
        let totals = Mutex::new(ApplyStats::default());
        let zeros = &MapBuf::zeroed(CHUNK_SIZE);
        // RAM is written before the whole file has been validated, as a frame failing its CRC
        // always could: a failed apply fails the restore, whose worker then exits with the memory
        // it wrote.
        std::thread::scope(|s| {
            for _ in 0..ram_workers() {
                let (frames, spent) = (frames.clone(), spent.clone());
                let (first_err, totals) = (&first_err, &totals);
                let (decode_ns, store_ns) = (&decode_ns, &store_ns);
                s.spawn(move || {
                    let mut outbuf = MapBuf::zeroed(CHUNK_SIZE);
                    let (mut decode, mut store) = (Duration::ZERO, Duration::ZERO);
                    let mut mine = ApplyStats::default();
                    for f in frames.iter() {
                        if first_err.lock().unwrap().is_some() {
                            break; // the last worker out stops the reader
                        }
                        let t = Instant::now();
                        // Ok(time spent storing into guest RAM).
                        let res = f.and_then(|f| {
                            let write = |buf: &[u8]| -> io::Result<Duration> {
                                let t = Instant::now();
                                mem.write_slice(buf, GuestAddress(f.gpa)).map_err(|e| {
                                    io::Error::other(format!(
                                        "snapshot: writing RAM at 0x{:x}: {e:?}",
                                        f.gpa
                                    ))
                                })?;
                                Ok(t.elapsed())
                            };
                            mine.ram_bytes += f.ulen as u64;
                            if f.kind == FRAME_ZERO {
                                mine.zero_frames += 1;
                                if untouched(mem, f.gpa, f.ulen) {
                                    return Ok(Duration::ZERO);
                                }
                                return write(&zeros[..f.ulen]);
                            }
                            mine.data_frames += 1;
                            let data = &f.buf[..f.len];
                            if crc32(data) != f.crc && !cfg!(fuzzing) {
                                return Err(corrupt("frame CRC mismatch"));
                            }
                            let stored = if f.kind == FRAME_RAW {
                                if data.len() != f.ulen {
                                    return Err(corrupt("raw frame length mismatch"));
                                }
                                write(data)?
                            } else {
                                let n =
                                    lz4_flex::block::decompress_into(data, &mut outbuf[..f.ulen])
                                        .map_err(|e| {
                                        corrupt(&format!("frame decompress failed: {e}"))
                                    })?;
                                if n != f.ulen {
                                    return Err(corrupt("frame decompressed size mismatch"));
                                }
                                write(&outbuf[..f.ulen])?
                            };
                            let _ = spent.send(f.buf);
                            Ok(stored)
                        });
                        let busy = t.elapsed();
                        match res {
                            Ok(st) => {
                                store += st;
                                decode += busy.saturating_sub(st);
                            }
                            Err(e) => {
                                first_err.lock().unwrap().get_or_insert(e);
                                break;
                            }
                        }
                    }
                    decode_ns.fetch_add(decode.as_nanos() as u64, Ordering::Relaxed);
                    store_ns.fetch_add(store.as_nanos() as u64, Ordering::Relaxed);
                    let mut all = totals.lock().unwrap();
                    all.ram_bytes += mine.ram_bytes;
                    all.zero_frames += mine.zero_frames;
                    all.data_frames += mine.data_frames;
                });
            }
            // The workers' are the only ones left: the reader ends with them, and they with it.
            drop((frames, spent));
        });
        let mut stats = totals.into_inner().unwrap();
        stats.decode = Duration::from_nanos(decode_ns.into_inner());
        stats.store = Duration::from_nanos(store_ns.into_inner());
        match first_err.into_inner().unwrap() {
            Some(e) => Err(e),
            None => Ok(stats),
        }
    }
}

/// Decode a presence-prefixed ring position.
fn decode_ring_pos(r: &mut Reader) -> io::Result<Option<(u64, bool)>> {
    match r.u8()? {
        0 => Ok(None),
        1 => {
            let ptr = r.u64()?;
            Ok(Some((ptr, decode_bool(r)?)))
        }
        _ => Err(corrupt("bad ring-position presence byte")),
    }
}

fn decode_bool(r: &mut Reader) -> io::Result<bool> {
    match r.u8()? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(corrupt("bad boolean byte")),
    }
}

/// Bound a decoded element count before it drives an allocation. The head CRC is only checked
/// *after* the whole head parses, so a corrupt length must not be trusted this far — and every
/// count here has a small hard ceiling from the controller's geometry anyway.
/// A virtio-mem region of 64 GiB in 2 MiB blocks, every other one plugged.
const MAX_PLUGGED_RUNS: u32 = 1 << 14;

fn bounded_count(r: &mut Reader, max: u32, what: &str) -> io::Result<usize> {
    let n = r.u32()?;
    if n > max {
        return Err(corrupt(&format!("implausible {what} count {n}")));
    }
    Ok(n as usize)
}

fn decode_usb(r: &mut Reader) -> io::Result<XhciState> {
    let usbcmd = r.u32()?;
    let usbsts = r.u32()?;
    let dnctrl = r.u32()?;
    let crcr = r.u64()?;
    let dcbaap = r.u64()?;
    let config = r.u32()?;
    let iman = r.u32()?;
    let imod = r.u32()?;
    let erstsz = r.u32()?;
    let erstba = r.u64()?;
    let erdp = r.u64()?;
    let next_address = r.u8()?;
    let crcr_stop_write = decode_bool(r)?;

    let port_count = bounded_count(r, 256, "usb port")?;
    let mut ports = Vec::with_capacity(port_count);
    for _ in 0..port_count {
        let portsc = r.u32()?;
        let model_id = match r.u8()? {
            0 => None,
            1 => Some((r.u16()?, r.u16()?)),
            _ => return Err(corrupt("bad usb model-id presence byte")),
        };
        ports.push(XhciPortState { portsc, model_id });
    }

    let cmd_ring = decode_ring_pos(r)?;
    let event_ring = match r.u8()? {
        0 => None,
        1 => Some(XhciEventRingState {
            seg_base: r.u64()?,
            seg_size: r.u32()?,
            enqueue_idx: r.u32()?,
            pcs: decode_bool(r)?,
        }),
        _ => return Err(corrupt("bad usb event-ring presence byte")),
    };

    let slot_count = bounded_count(r, 256, "usb slot")?;
    let mut slots = Vec::with_capacity(slot_count);
    for _ in 0..slot_count {
        let slot_id = r.u8()?;
        let port = r.u8()?;
        let address = r.u8()?;
        let state = r.u32()?;
        let config_value = r.u8()?;
        let ep0_ring = decode_ring_pos(r)?;
        let ep_count = bounded_count(r, 32, "usb endpoint")?;
        let mut eps = Vec::with_capacity(ep_count);
        for _ in 0..ep_count {
            let dci = r.u8()?;
            let ptr = r.u64()?;
            eps.push(XhciEpState {
                dci,
                ring: (ptr, decode_bool(r)?),
                dir_in: decode_bool(r)?,
                ep_type: r.u32()?,
                state: r.u32()?,
                generation: r.u64()?,
            });
        }
        slots.push(XhciSlotState {
            slot_id,
            port,
            address,
            state,
            config_value,
            ep0_ring,
            eps,
        });
    }

    let work_run_started = decode_bool(r)?;
    let work_cmd_doorbell = decode_bool(r)?;
    let work_cmd_abort = decode_bool(r)?;
    let db_count = bounded_count(r, 8192, "usb doorbell")?;
    let mut work_ep_doorbells = Vec::with_capacity(db_count);
    for _ in 0..db_count {
        work_ep_doorbells.push((r.u8()?, r.u8()?));
    }
    let pe_count = bounded_count(r, 8192, "usb port event")?;
    let mut work_port_events = Vec::with_capacity(pe_count);
    for _ in 0..pe_count {
        work_port_events.push(r.u8()?);
    }

    Ok(XhciState {
        usbcmd,
        usbsts,
        dnctrl,
        crcr,
        dcbaap,
        config,
        ports,
        iman,
        imod,
        erstsz,
        erstba,
        erdp,
        cmd_ring,
        event_ring,
        slots,
        next_address,
        crcr_stop_write,
        work_run_started,
        work_cmd_doorbell,
        work_cmd_abort,
        work_ep_doorbells,
        work_port_events,
    })
}

/// Read + verify a snapshot's head from `path` (magic, version, head CRC). The RAM frames are
/// verified per-frame when [`SnapshotFile::apply_ram`] runs.
pub fn read(path: &Path) -> io::Result<SnapshotFile> {
    parse(StreamedFile::open(path)?, |ram_off| {
        use std::io::Seek as _;
        let mut file = fs::File::open(path)?;
        file.seek(io::SeekFrom::Start(ram_off as u64))?;
        FrameStream::start(file)
    })
}

/// [`read`] over bytes already in memory, for the fuzz targets and the tests.
#[cfg(any(test, fuzzing))]
pub fn read_bytes(buf: Vec<u8>) -> io::Result<SnapshotFile> {
    parse(StreamedFile::landed(&buf), |ram_off| {
        let mut src = io::Cursor::new(buf);
        src.set_position(ram_off as u64);
        FrameStream::start(src)
    })
}

/// The head as [`write_streaming`] writes it, CRC included, for the fuzz targets' round trip.
#[cfg(fuzzing)]
pub fn encode_head_for_fuzzing(head: &SnapshotHead) -> Vec<u8> {
    let mut v = encode_head(head);
    let crc = crc32(&v);
    put_u32(&mut v, crc);
    v
}

/// Parse the head in `raw`, and have `ram` start on the RAM section behind it.
fn parse(
    raw: std::sync::Arc<StreamedFile>,
    ram: impl FnOnce(usize) -> io::Result<FrameStream>,
) -> io::Result<SnapshotFile> {
    let snap = parse_head(&raw, ram);
    raw.cancel();
    snap
}

fn parse_head(
    raw: &StreamedFile,
    ram: impl FnOnce(usize) -> io::Result<FrameStream>,
) -> io::Result<SnapshotFile> {
    if raw.len < 16 {
        return Err(corrupt("too small"));
    }
    let mut r = Reader::file(raw, 0);
    if r.take(8)? != MAGIC {
        return Err(corrupt("bad magic"));
    }
    let version = r.u32()?;
    if !(OLDEST_READABLE_VERSION..=VERSION).contains(&version) {
        return Err(corrupt("unsupported version"));
    }
    let vcpu_count = bounded_count(&mut r, MAX_VCPUS, "vCPU")?;
    let mut vcpus = Vec::with_capacity(vcpu_count);
    for _ in 0..vcpu_count {
        vcpus.push(decode_vcpu(&mut r)?);
    }
    let gic = r.bytes()?;
    let gpio = match r.u8()? {
        0 => None,
        1 => Some(GpioState {
            data: r.u32()?,
            dir: r.u32()?,
            isense: r.u32()?,
            ibe: r.u32()?,
            iev: r.u32()?,
            im: r.u32()?,
            istate: r.u32()?,
            afsel: r.u32()?,
        }),
        _ => return Err(corrupt("bad gpio presence byte")),
    };
    // v4 memory-layout identity header.
    let layout = LayoutInfo {
        ram_start: r.u64()?,
        ram_last: r.u64()?,
        shm_start: r.u64()?,
        firmware: match r.u8()? {
            0 => false,
            1 => true,
            _ => return Err(corrupt("bad layout firmware byte")),
        },
    };
    // v4 per-device virtio-transport section.
    let dev_count = bounded_count(&mut r, MAX_DEVICES, "device")?;
    let mut devices = Vec::with_capacity(dev_count);
    for _ in 0..dev_count {
        let type_id = r.u32()?;
        let mmio_base = r.u64()?;
        let irq = r.u32()?;
        let device_status = r.u32()?;
        let acked_features = r.u64()?;
        let config_generation = r.u32()?;
        let isr = r.u32()?;
        let q_count = bounded_count(&mut r, MAX_QUEUES, "queue")?;
        let mut queues = Vec::with_capacity(q_count);
        for _ in 0..q_count {
            let size = r.u16()?;
            let ready = match r.u8()? {
                0 => false,
                1 => true,
                _ => return Err(corrupt("bad queue ready byte")),
            };
            queues.push(QueueRegs {
                size,
                ready,
                desc: r.u64()?,
                avail: r.u64()?,
                used: r.u64()?,
            });
        }
        devices.push(DeviceTransportState {
            type_id,
            mmio_base,
            irq,
            device_status,
            acked_features,
            config_generation,
            isr,
            queues,
        });
    }
    // v5 GPU re-creation section (v6: kind 2 = lz4 with uncompressed-size prefix).
    // Decompressed below, once the RAM section is being read.
    let gpu = match r.u8()? {
        0 => None,
        1 => {
            let n = r.u64()? as usize;
            Some((r.take(n)?, None))
        }
        2 => {
            let ulen = r.u64()? as usize;
            let n = r.u64()? as usize;
            let comp = r.take(n)?;
            // lz4's max ratio is 255:1: a larger claimed size is corruption, not data, and would
            // drive a huge allocation.
            if ulen > comp.len().saturating_mul(256) {
                return Err(corrupt("gpu section size implausible"));
            }
            Some((comp, Some(ulen)))
        }
        _ => return Err(corrupt("bad gpu presence byte")),
    };
    // v7 xHCI USB controller section.
    let usb = match r.u8()? {
        0 => None,
        1 => Some(decode_usb(&mut r)?),
        _ => return Err(corrupt("bad usb presence byte")),
    };
    let slots = if version >= 9 {
        let n = bounded_count(&mut r, 1024, "device slot")?;
        let mut slots = Vec::with_capacity(n);
        for _ in 0..n {
            slots.push(DeviceSlot {
                type_id: r.u32()?,
                mmio_base: r.u64()?,
                irq: r.u32()?,
            });
        }
        Some(slots)
    } else {
        None
    };
    let fingerprints = if version >= 10 {
        let n = bounded_count(&mut r, 1024, "device fingerprint")?;
        let mut prints = Vec::with_capacity(n);
        for _ in 0..n {
            let type_id = r.u32()?;
            let mmio_base = r.u64()?;
            let features = r.u64()?;
            let queues = r.u32()?;
            let fields = bounded_count(&mut r, 64, "topology field")?;
            let mut topology = Vec::with_capacity(fields);
            for _ in 0..fields {
                let name = String::from_utf8(r.bytes()?)
                    .map_err(|_| corrupt("a topology field name is not UTF-8"))?;
                topology.push((name, r.u64()?));
            }
            prints.push(DeviceFingerprint {
                type_id,
                mmio_base,
                features,
                queues,
                topology,
            });
        }
        Some(prints)
    } else {
        None
    };
    let tpm = if version >= 11 {
        match r.u8()? {
            0 => None,
            1 => Some(r.bytes()?),
            _ => return Err(corrupt("bad tpm presence byte")),
        }
    } else {
        None
    };
    let hotplug = if version >= 12 {
        match r.u8()? {
            0 => None,
            1 => {
                let addr = r.u64()?;
                let region_size = r.u64()?;
                let requested_size = r.u64()?;
                let runs = bounded_count(&mut r, MAX_PLUGGED_RUNS, "plugged run")?;
                let mut plugged = Vec::with_capacity(runs);
                for _ in 0..runs {
                    plugged.push((r.u64()?, r.u64()?));
                }
                Some(MemState {
                    addr,
                    region_size,
                    requested_size,
                    plugged,
                })
            }
            _ => return Err(corrupt("bad virtio-mem presence byte")),
        }
    } else {
        None
    };
    // v6: the head is covered by its own CRC (the RAM frames each carry theirs).
    let head_end = r.pos;
    let stored = r.u32()?;
    // A fuzzer cannot forge a CRC, and everything past it would be out of its reach; the unit
    // tests keep the check honest.
    if crc32(raw.slice(0, head_end)) != stored && !cfg!(fuzzing) {
        return Err(corrupt("head CRC mismatch"));
    }
    let ram_off = r.pos;
    let ram = ram(ram_off)?;
    let gpu = match gpu {
        None => None,
        Some((bytes, None)) => Some(bytes.into()),
        Some((comp, Some(ulen))) => {
            let mut out = MapBuf::zeroed(ulen);
            let n = lz4_flex::block::decompress_into(comp, &mut out)
                .map_err(|e| corrupt(&format!("gpu section decompress failed: {e}")))?;
            if n != ulen {
                return Err(corrupt("gpu section decompressed size mismatch"));
            }
            Some(out)
        }
    };
    Ok(SnapshotFile {
        head: SnapshotHead {
            vcpus,
            gic,
            gpio,
            layout,
            devices,
            gpu,
            usb,
            slots,
            fingerprints,
            tpm,
            hotplug,
        },
        ram: Mutex::new(Some(ram)),
        #[cfg(test)]
        ram_off,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_vcpu(seed: u64) -> VcpuState {
        VcpuState {
            x: std::array::from_fn(|i| seed + i as u64),
            pc: seed + 100,
            cpsr: seed + 200,
            fpcr: seed + 300,
            fpsr: seed + 400,
            q: std::array::from_fn(|i| (seed as u128) << 64 | i as u128),
            sysregs: (0..113).map(|i| seed * 1000 + i).collect(),
            icc: (0..9).map(|i| seed * 10 + i).collect(),
            vtimer_offset: seed + 500,
            vtimer_masked: seed % 2 == 1,
            pending_irq: seed.is_multiple_of(2),
            pending_fiq: seed.is_multiple_of(3),
            // Vary by seed so the round-trip covers all three encodings, including the
            // variable-length one (SystemSuspended carries two u64s; the others carry none, so a
            // mis-sized tag would desync every field after it).
            power: match seed % 3 {
                0 => VcpuPower::Running,
                1 => VcpuPower::Offline,
                _ => VcpuPower::SystemSuspended {
                    entry: seed + 600,
                    context_id: seed + 700,
                },
            },
        }
    }

    fn sample_layout() -> LayoutInfo {
        LayoutInfo {
            ram_start: 0x4000_0000,
            ram_last: 0x1_4000_0000,
            shm_start: 0x1_8000_0000,
            firmware: true,
        }
    }

    fn sample_gpu_device() -> DeviceTransportState {
        DeviceTransportState {
            type_id: 16, // virtio-gpu
            mmio_base: 0x0a00_8000,
            irq: 47,
            device_status: 0xf,
            acked_features: 0x1_0000_012b,
            config_generation: 3,
            isr: 0,
            queues: vec![
                QueueRegs {
                    size: 64,
                    ready: true,
                    desc: 0x1_2340_0000,
                    avail: 0x1_2340_0400,
                    used: 0x1_2340_0800,
                },
                QueueRegs {
                    size: 16,
                    ready: true,
                    desc: 0x1_2350_0000,
                    avail: 0x1_2350_0100,
                    used: 0x1_2350_0200,
                },
            ],
        }
    }

    /// Two-region test memory: 8 MiB at 0x4000_0000 and 5 MiB at 0x8000_0000 (a non-chunk-multiple
    /// tail, so the short-final-frame path is exercised).
    const REGION_A: (u64, u64) = (0x4000_0000, 8 << 20);
    const REGION_B: (u64, u64) = (0x8000_0000, 5 << 20);

    fn test_mem() -> GuestMemoryMmap {
        GuestMemoryMmap::from_ranges(&[
            (GuestAddress(REGION_A.0), REGION_A.1 as usize),
            (GuestAddress(REGION_B.0), REGION_B.1 as usize),
        ])
        .expect("test guest memory")
    }

    /// Fill the test memory with: a whole-chunk hole (zeros), a compressible pattern, and
    /// LCG pseudorandom bytes (incompressible → exercises the RAW frame path).
    fn fill_test_mem(mem: &GuestMemoryMmap) {
        // Region A: first 4 MiB stay zero (a hole frame), second 4 MiB compressible.
        let compressible: Vec<u8> = (0..=255u8).cycle().take(4 << 20).collect();
        mem.write_slice(&compressible, GuestAddress(REGION_A.0 + (4 << 20)))
            .unwrap();
        // Region B: 5 MiB of LCG noise.
        let mut x = 0x12345678u64;
        let noise: Vec<u8> = (0..(5 << 20))
            .map(|_| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (x >> 33) as u8
            })
            .collect();
        mem.write_slice(&noise, GuestAddress(REGION_B.0)).unwrap();
    }

    fn read_back(mem: &GuestMemoryMmap, (gpa, len): (u64, u64)) -> Vec<u8> {
        let mut buf = vec![0u8; len as usize];
        mem.read_slice(&mut buf, GuestAddress(gpa)).unwrap();
        buf
    }

    /// A lived-in xHCI controller: two populated ports (one with a gadget that has since gone),
    /// an addressed+configured slot with two data endpoints, a mid-ring command walker and a
    /// mid-segment event-ring producer.
    fn sample_usb() -> XhciState {
        XhciState {
            usbcmd: 0x5,
            usbsts: 0x8,
            dnctrl: 0x5,
            crcr: 0x8400_4001,
            dcbaap: 0x8400_6000,
            config: 8,
            ports: vec![
                XhciPortState {
                    portsc: 0x0e01_0203,
                    model_id: Some((0x04f3, 0x0c7d)),
                },
                XhciPortState {
                    portsc: 0x0000_02a0,
                    model_id: None,
                },
            ],
            iman: 0x2,
            imod: 0x40,
            erstsz: 16,
            erstba: 0x8400_8000,
            erdp: 0x8401_0030,
            cmd_ring: Some((0x8400_4020, true)),
            event_ring: Some(XhciEventRingState {
                seg_base: 0x8401_0000,
                seg_size: 16,
                enqueue_idx: 5,
                pcs: false,
            }),
            slots: vec![XhciSlotState {
                slot_id: 1,
                port: 1,
                address: 2,
                state: 3,
                config_value: 1,
                ep0_ring: Some((0x8402_0000, true)),
                eps: vec![
                    XhciEpState {
                        dci: 2,
                        ring: (0x8403_0000, true),
                        dir_in: false,
                        ep_type: 2,
                        state: 1,
                        generation: 7,
                    },
                    XhciEpState {
                        dci: 3,
                        ring: (0x8404_0010, false),
                        dir_in: true,
                        ep_type: 6,
                        state: 3,
                        generation: 9,
                    },
                ],
            }],
            next_address: 3,
            crcr_stop_write: true,
            work_run_started: true,
            work_cmd_doorbell: false,
            work_cmd_abort: true,
            work_ep_doorbells: vec![(1, 3), (1, 2)],
            work_port_events: vec![1, 2],
        }
    }

    fn sample_head() -> SnapshotHead {
        SnapshotHead {
            vcpus: vec![sample_vcpu(1), sample_vcpu(2)],
            gic: vec![0xde, 0xad, 0xbe, 0xef, 0x00, 0x11],
            gpio: Some(GpioState {
                data: 0x40,
                dir: 0x1,
                isense: 0x2,
                ibe: 0x3,
                iev: 0x4,
                im: 0x78,
                istate: 0x40,
                afsel: 0x5,
            }),
            layout: sample_layout(),
            devices: vec![sample_gpu_device()],
            gpu: Some([0x4c, 0x47, 0x50, 0x55, 9, 9][..].into()),
            usb: Some(sample_usb()),
            slots: Some(windowed_slots()),
            fingerprints: Some(windowed_fingerprints()),
            tpm: Some(b"TIS1 and a backend".to_vec()),
            hotplug: Some(MemState {
                addr: 0x2_4000_0000,
                region_size: 1 << 31,
                requested_size: 1 << 30,
                plugged: vec![(0x2_4000_0000, 6 << 20), (0x2_4100_0000, 2 << 20)],
            }),
        }
    }

    fn slot(type_id: u32, mmio_base: u64, irq: u32) -> DeviceSlot {
        DeviceSlot {
            type_id,
            mmio_base,
            irq,
        }
    }

    /// A windowed machine: the GPU, then three input devices, then vsock.
    fn windowed_slots() -> Vec<DeviceSlot> {
        vec![
            slot(16, 0x0a00_8000, 47),
            slot(18, 0x0a00_9000, 48),
            slot(18, 0x0a00_a000, 49),
            slot(18, 0x0a00_b000, 50),
            slot(19, 0x0a00_c000, 51),
        ]
    }

    fn console(ports: u64, queues: u32) -> DeviceFingerprint {
        DeviceFingerprint {
            type_id: 3,
            mmio_base: 0x0a00_0000,
            features: 0x1_0000_0003,
            queues,
            topology: vec![("ports".into(), ports)],
        }
    }

    fn windowed_fingerprints() -> Vec<DeviceFingerprint> {
        vec![
            console(2, 6),
            DeviceFingerprint {
                type_id: 16,
                mmio_base: 0x0a00_8000,
                features: 0x1_0000_0019,
                queues: 2,
                topology: vec![("scanouts".into(), 1), ("capsets".into(), 2)],
            },
        ]
    }

    #[test]
    fn identical_fingerprints_match() {
        assert_eq!(
            fingerprint_mismatch(&windowed_fingerprints(), &windowed_fingerprints()),
            None
        );
    }

    /// A console that gained a port is the same device at the same slot, so the slot check
    /// passes it; the guest's multiport driver set up its queues for the old count.
    #[test]
    fn a_console_with_another_port_count_is_named_with_both_sides() {
        let mut here = windowed_fingerprints();
        here[0] = console(3, 8);
        let diff = fingerprint_mismatch(&windowed_fingerprints(), &here).expect("must differ");
        assert_eq!(
            diff,
            "virtio-console @0xa000000 was suspended offering features 0x100000003, 6 queues, \
             ports 2, and now offers features 0x100000003, 8 queues, ports 3"
        );
    }

    #[test]
    fn a_changed_feature_set_is_named_with_both_sides() {
        let mut here = windowed_fingerprints();
        here[1].features |= 1 << 2;
        let diff = fingerprint_mismatch(&windowed_fingerprints(), &here).expect("must differ");
        assert!(diff.starts_with("virtio-gpu @0xa008000"), "{diff}");
        assert!(diff.contains("offering features 0x100000019,"), "{diff}");
        assert!(diff.contains("now offers features 0x10000001d,"), "{diff}");
    }

    /// A device on only one side is the slot check's to report, not this one's.
    #[test]
    fn a_device_on_one_side_only_is_left_to_the_slot_check() {
        let fewer = vec![windowed_fingerprints()[1].clone()];
        assert_eq!(fingerprint_mismatch(&windowed_fingerprints(), &fewer), None);
        assert_eq!(fingerprint_mismatch(&fewer, &windowed_fingerprints()), None);
    }

    /// A v11 file has a TPM and no virtio-mem device, and reads as exactly that.
    #[test]
    fn a_v11_head_reads_without_a_virtio_mem_device() {
        let mut v = encode_head_as(&sample_head(), 11);
        let crc = crc32(&v);
        put_u32(&mut v, crc);
        put_u32(&mut v, 0); // no RAM regions
        let file = read_bytes(v).expect("a v11 head reads");
        assert_eq!(file.head.tpm, sample_head().tpm);
        assert_eq!(file.head.hotplug, None);
    }

    /// A v10 file has fingerprints and no TPM, and reads as exactly that.
    #[test]
    fn a_v10_head_reads_without_a_tpm() {
        let mut v = encode_head_as(&sample_head(), 10);
        let crc = crc32(&v);
        put_u32(&mut v, crc);
        put_u32(&mut v, 0); // no RAM regions
        let file = read_bytes(v).expect("a v10 head reads");
        assert_eq!(file.head.fingerprints, Some(windowed_fingerprints()));
        assert_eq!(file.head.tpm, None);
    }

    /// A v9 file has slots and no fingerprints, and reads as exactly that.
    #[test]
    fn a_v9_head_reads_without_fingerprints() {
        let mut v = encode_head_as(&sample_head(), 9);
        let crc = crc32(&v);
        put_u32(&mut v, crc);
        put_u32(&mut v, 0); // no RAM regions
        let file = read_bytes(v).expect("a v9 head reads");
        assert_eq!(file.head.slots, Some(windowed_slots()));
        assert_eq!(file.head.fingerprints, None);
    }

    #[test]
    fn identical_slots_match() {
        assert_eq!(slot_mismatch(&windowed_slots(), &windowed_slots()), None);
    }

    /// The same machine without its window: no input devices, so vsock takes the first input's
    /// slot. The guest's vsock driver would keep talking to what is now nothing.
    #[test]
    fn a_machine_without_the_input_devices_is_named_as_different() {
        let headless = vec![slot(16, 0x0a00_8000, 47), slot(19, 0x0a00_9000, 48)];
        let diff = slot_mismatch(&windowed_slots(), &headless).expect("must differ");
        assert!(
            diff.contains("suspended with virtio-input @0xa009000 irq 48"),
            "{diff}"
        );
        assert!(diff.contains("virtio-vsock @0xa00c000 irq 51"), "{diff}");
        assert!(
            diff.contains("now has virtio-vsock @0xa009000 irq 48"),
            "{diff}"
        );
    }

    #[test]
    fn an_extra_device_is_named_as_different() {
        let mut more = windowed_slots();
        more.push(slot(1, 0x0a00_d000, 52));
        let diff = slot_mismatch(&windowed_slots(), &more).expect("must differ");
        assert_eq!(diff, "now has virtio-net @0xa00d000 irq 52");
    }

    fn write_sample(path: &Path) -> (SaveStats, Vec<u8>, Vec<u8>) {
        let mem = test_mem();
        fill_test_mem(&mem);
        let stats = write_streaming(path, &mut sample_head(), &mem, &[REGION_A, REGION_B])
            .expect("write_streaming");
        (stats, read_back(&mem, REGION_A), read_back(&mem, REGION_B))
    }

    #[test]
    fn snapshot_file_round_trips() {
        let path =
            std::env::temp_dir().join(format!("limina-snap-test-{}.bin", std::process::id()));
        let (stats, want_a, want_b) = write_sample(&path);
        assert_eq!(stats.ram_bytes, REGION_A.1 + REGION_B.1);
        assert!(
            stats.zero_frames >= 1,
            "the zeroed chunk must become a hole"
        );
        assert!(stats.lz4_frames >= 1, "the pattern chunk must compress");
        // The hole + compression must shrink the file well below the raw RAM size.
        assert!(stats.written_bytes < stats.ram_bytes);
        // Guest RAM and the TPM's seeds: readable by the owner only, whatever the umask.
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600, "the snapshot is not owner-only");
        }

        let got = read(&path).expect("read");
        let head = &got.head;
        let want = sample_head();
        assert_eq!(head.vcpus.len(), 2);
        assert_eq!(head.vcpus[0].x, want.vcpus[0].x);
        assert_eq!(head.vcpus[1].q, want.vcpus[1].q);
        assert_eq!(head.vcpus[0].sysregs, want.vcpus[0].sysregs);
        assert_eq!(head.vcpus[1].icc, want.vcpus[1].icc);
        assert_eq!(head.vcpus[0].pending_irq, want.vcpus[0].pending_irq);
        // The power tag is variable-length (SystemSuspended carries two u64s, the others none),
        // so a wrong tag desyncs every field decoded after it. seed 1 is Offline, seed 2 is
        // SystemSuspended: both encodings, and the pair pins that the second vCPU decodes
        // correctly after the first one's shorter tag.
        assert_eq!(head.vcpus[0].power, VcpuPower::Offline);
        assert_eq!(
            head.vcpus[1].power,
            VcpuPower::SystemSuspended {
                entry: 2 + 600,
                context_id: 2 + 700
            }
        );
        assert_eq!(head.gic, want.gic);
        let gpio = head.gpio.as_ref().expect("gpio present");
        assert_eq!(gpio.im, 0x78);
        assert_eq!(gpio.istate, 0x40);
        assert_eq!(gpio.data, 0x40);
        assert_eq!(head.layout, want.layout);
        assert_eq!(head.devices, want.devices);
        assert_eq!(head.devices[0].queues[0].avail, 0x1_2340_0400);
        assert_eq!(head.gpu, want.gpu);
        // v7: the whole xHCI controller state, field for field (the `PartialEq` covers every
        // register, ring position, slot and endpoint — a dropped field fails here).
        assert_eq!(head.usb, want.usb);
        assert_eq!(head.slots, want.slots);
        assert_eq!(head.fingerprints, want.fingerprints);
        assert_eq!(head.tpm, want.tpm);
        assert_eq!(head.hotplug, want.hotplug);

        // Restore into memory pre-filled with garbage: data frames AND holes must both overwrite.
        let mem2 = test_mem();
        let junk = vec![0xAAu8; REGION_A.1 as usize];
        mem2.write_slice(&junk, GuestAddress(REGION_A.0)).unwrap();
        mem2.write_slice(&junk[..REGION_B.1 as usize], GuestAddress(REGION_B.0))
            .unwrap();
        let astats = got.apply_ram(&mem2).expect("apply_ram");
        let _ = fs::remove_file(&path);
        assert_eq!(astats.ram_bytes, REGION_A.1 + REGION_B.1);
        assert!(astats.zero_frames >= 1);
        assert_eq!(read_back(&mem2, REGION_A), want_a);
        assert_eq!(read_back(&mem2, REGION_B), want_b);
    }

    #[test]
    fn v4_device_transport_section_survives_no_devices() {
        // The common case (no sticky device) must encode an empty section and read back empty — not
        // desync the stream. Also pins the layout header round-trip in isolation.
        let mut head = SnapshotHead {
            vcpus: vec![sample_vcpu(3)],
            gic: vec![1, 2, 3, 4],
            gpio: None,
            layout: sample_layout(),
            devices: vec![],
            gpu: None,
            usb: None,
            slots: Some(vec![]),
            fingerprints: Some(vec![]),
            tpm: None,
            hotplug: None,
        };
        let mem = test_mem();
        let path =
            std::env::temp_dir().join(format!("limina-snap-v4-empty-{}.bin", std::process::id()));
        write_streaming(&path, &mut head, &mem, &[REGION_A]).expect("write");
        let got = read(&path).expect("read");
        let _ = fs::remove_file(&path);
        assert!(got.head.devices.is_empty());
        assert!(got.head.gpio.is_none());
        assert!(got.head.gpu.is_none());
        assert!(
            got.head.usb.is_none(),
            "an absent USB section must decode as None"
        );
        assert_eq!(got.head.layout, sample_layout());
    }

    /// Every count the head reads before its CRC is checked must be refused past its ceiling
    /// before it sizes an allocation: the vCPUs, each vCPU's register lists, the devices and each
    /// device's queues. A fuzzed head asked for 22.9 GB through a register count.
    #[test]
    fn head_counts_are_bounded_before_they_allocate() {
        fn prefix() -> Vec<u8> {
            let mut v = MAGIC.to_vec();
            put_u32(&mut v, VERSION);
            v
        }
        fn refused(mut v: Vec<u8>, what: &str) {
            v.resize(v.len().max(64), 0);
            let err = match read_bytes(v) {
                Ok(_) => panic!("a head with an implausible {what} count read"),
                Err(e) => e.to_string(),
            };
            assert!(
                err.contains(&format!("implausible {what} count")),
                "{what}: refused for the wrong reason: {err}"
            );
        }

        let mut v = prefix();
        put_u32(&mut v, 0xffff_ffff);
        refused(v, "vCPU");

        let mut v = prefix();
        put_u32(&mut v, 1);
        v.extend_from_slice(&[0; 31 * 8 + 4 * 8 + 32 * 16]);
        put_u32(&mut v, 0xffff_ffff);
        refused(v, "register");

        let mut v = prefix();
        put_u32(&mut v, 0); // vCPUs
        put_u64(&mut v, 0); // GIC blob
        v.push(0); // no GPIO
        v.extend_from_slice(&[0; 3 * 8 + 1]); // layout
        let devices = v.len();
        put_u32(&mut v, 0xffff_ffff);
        refused(v.clone(), "device");

        v.truncate(devices);
        put_u32(&mut v, 1);
        v.extend_from_slice(&[0; 4 + 8 + 4 + 4 + 8 + 4 + 4]); // one device's fields
        put_u32(&mut v, 0xffff_ffff);
        refused(v, "queue");
    }

    /// A frame's size comes from the region's chunk size, and each worker sizes its buffer to it
    /// before the write into guest RAM can fail. A zero frame costs nine bytes of file, so a
    /// corrupt chunk must be refused before any frame is handed out, or those bytes make a worker
    /// zero-fill up to 4 GiB.
    #[test]
    fn a_chunk_past_the_writers_is_refused_before_it_sizes_a_frame() {
        let head = SnapshotHead {
            vcpus: vec![],
            gic: vec![],
            gpio: None,
            layout: sample_layout(),
            devices: vec![],
            gpu: None,
            usb: None,
            slots: Some(vec![]),
            fingerprints: Some(vec![]),
            tpm: None,
            hotplug: None,
        };
        let mut v = encode_head(&head);
        let crc = crc32(&v);
        put_u32(&mut v, crc);
        put_u32(&mut v, 1); // regions
        put_u64(&mut v, REGION_A.0);
        put_u64(&mut v, u32::MAX as u64); // len
        put_u32(&mut v, u32::MAX); // chunk
        put_u32(&mut v, 1); // frames
        put_u64(&mut v, 0);
        v.push(FRAME_ZERO);
        let file = read_bytes(v).expect("the head is sound");
        let err = file
            .apply_ram(&test_mem())
            .err()
            .expect("a 4 GiB chunk applied");
        assert!(
            err.to_string().contains("implausible chunk size"),
            "refused for the wrong reason: {err}"
        );
    }

    /// A region's frames are addressed from its GPA, so a region reaching past the top of the
    /// address space must be refused, not overflow the address of a frame inside it.
    #[test]
    fn a_region_past_the_top_of_the_address_space_is_refused() {
        let head = SnapshotHead {
            vcpus: vec![],
            gic: vec![],
            gpio: None,
            layout: sample_layout(),
            devices: vec![],
            gpu: None,
            usb: None,
            slots: Some(vec![]),
            fingerprints: Some(vec![]),
            tpm: None,
            hotplug: None,
        };
        let mut v = encode_head(&head);
        let crc = crc32(&v);
        put_u32(&mut v, crc);
        put_u32(&mut v, 1); // regions
        put_u64(&mut v, u64::MAX - 0xfff);
        put_u64(&mut v, 2 * CHUNK_SIZE as u64);
        put_u32(&mut v, CHUNK_SIZE as u32);
        put_u32(&mut v, 2); // frames
        for off in [0, CHUNK_SIZE as u64] {
            put_u64(&mut v, off);
            v.push(FRAME_ZERO);
        }
        let file = read_bytes(v).expect("the head is sound");
        let err = file
            .apply_ram(&test_mem())
            .err()
            .expect("the region applied");
        assert!(
            err.to_string()
                .contains("region past the top of the address space"),
            "refused for the wrong reason: {err}"
        );
    }

    /// A corrupt element count in the USB section must fail closed, not drive a huge allocation:
    /// the head CRC is only verified once the whole head has parsed, so the counts cannot be
    /// trusted while decoding.
    #[test]
    fn usb_section_rejects_implausible_counts() {
        let mut v = Vec::new();
        put_u32(&mut v, 0xffff_ffff); // a "slot count" of 4 billion
        let mut r = Reader::mem(&v);
        let err = bounded_count(&mut r, 256, "usb slot").expect_err("must be rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn byte_section_length_is_u64_not_u32() {
        // Regression (M9.3 floor spike): a guest-RAM region ≥ 4 GiB has a length that does not fit
        // in a u32. The old encoder wrote `len as u32`, truncating a 4 GiB region's length to 0 while
        // still appending all 4 GiB of data — so the CRC matched, `write` "succeeded", and the file
        // was ~4 GiB, but on restore `bytes()` read length 0 and returned an EMPTY region. The guest
        // resumed into blank RAM and stalled. The length prefix MUST be a 64-bit value.
        let mut v = Vec::new();
        put_bytes(&mut v, &[0xABu8; 5]);
        assert_eq!(
            v.len(),
            8 + 5,
            "byte-section length must be a 64-bit prefix"
        );
        assert_eq!(
            &v[..8],
            &5u64.to_le_bytes(),
            "length encoded little-endian u64"
        );
        // And a length that would overflow u32 must survive the u64 round-trip in the header.
        let mut h = Vec::new();
        put_u64(&mut h, 0x1_0000_0000u64); // exactly 4 GiB — the value a u32 truncates to 0
        let mut r = Reader::mem(&h);
        assert_eq!(r.u64().unwrap(), 0x1_0000_0000u64);
    }

    #[test]
    fn gpu_section_compresses_and_round_trips() {
        // A realistic 'LGPU' payload is large and compressible — it must take the lz4 (kind 2)
        // path and decode byte-identical. (sample_head()'s 6-byte payload covers the raw fallback.)
        let payload: Vec<u8> = (0..=255u8).cycle().take(2 << 20).collect();
        let mut head = SnapshotHead {
            gpu: Some(payload[..].into()),
            ..sample_head()
        };
        let mem = test_mem();
        let path =
            std::env::temp_dir().join(format!("limina-snap-gpu-lz4-{}.bin", std::process::id()));
        let stats = write_streaming(&path, &mut head, &mem, &[REGION_B]).expect("write");
        let got = read(&path).expect("read");
        let _ = fs::remove_file(&path);
        assert_eq!(got.head.gpu.as_deref(), Some(payload.as_slice()));
        // The compressible 2 MiB payload must not have been stored raw.
        assert!(
            stats.written_bytes < payload.len() as u64,
            "gpu section should compress (file {} bytes vs {} payload)",
            stats.written_bytes,
            payload.len()
        );
    }

    #[test]
    fn snapshot_rejects_head_corruption() {
        let path = std::env::temp_dir().join(format!(
            "limina-snap-head-corrupt-{}.bin",
            std::process::id()
        ));
        let _ = write_sample(&path);
        // Flip a byte of the GIC blob, which parses whatever it holds: only the head CRC can
        // catch it. (A byte in a count or a presence flag would be refused by the parse instead,
        // and the CRC would go untested.)
        let mut raw = fs::read(&path).unwrap();
        let gic = raw
            .windows(4)
            .position(|w| w == [0xde, 0xad, 0xbe, 0xef])
            .expect("the sample's GIC blob");
        raw[gic] ^= 0xff;
        fs::write(&path, &raw).unwrap();
        let err = read(&path)
            .err()
            .expect("head-corrupted snapshot must be rejected");
        let _ = fs::remove_file(&path);
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(
            err.to_string().contains("head CRC mismatch"),
            "refused for the wrong reason: {err}"
        );
    }

    #[test]
    fn snapshot_rejects_frame_corruption() {
        // v6: RAM frames carry their own CRC, verified at apply time. Flip the file's last byte —
        // region B's frames are LCG noise, so the tail is always inside a data frame's bytes.
        let path = std::env::temp_dir().join(format!(
            "limina-snap-frame-corrupt-{}.bin",
            std::process::id()
        ));
        let _ = write_sample(&path);
        let mut raw = fs::read(&path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xff;
        fs::write(&path, &raw).unwrap();
        let got = read(&path).expect("head is intact; read must succeed");
        let err = got
            .apply_ram(&test_mem())
            .err()
            .expect("frame-corrupted snapshot must be rejected at apply");
        let _ = fs::remove_file(&path);
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    /// A restore that fails before `apply_ram` drops its snapshot while the file is still
    /// streaming in. The reader must stop on its own; the buffer it writes into outlives it.
    #[test]
    fn a_snapshot_dropped_mid_read_lets_its_reader_go() {
        let path =
            std::env::temp_dir().join(format!("limina-snap-drop-{}.bin", std::process::id()));
        let _ = write_sample(&path);
        for _ in 0..20 {
            let f = read(&path).expect("sample snapshot reads");
            drop(f);
        }
        // And a full read + apply after all that still works.
        let got = read(&path).unwrap();
        got.apply_ram(&test_mem()).unwrap();
        let _ = fs::remove_file(&path);
    }

    /// In guest RAM as the VMM builds it, and in a plain mapping.
    #[test]
    fn only_memory_nothing_was_stored_in_is_untouched() {
        const LEN: usize = 8 * CHUNK_SIZE;
        const GPA: u64 = 0x8000_0000;
        let at = |n: usize| GPA + (n * CHUNK_SIZE) as u64;
        let owned = hvf::guest_ram::allocate(
            LEN as u64,
            &hvf::guest_ram::BlockLayout::uniform(CHUNK_SIZE as u64).unwrap(),
        )
        .expect("guest RAM");
        let plain = GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(GPA), LEN)]).unwrap();
        let plain = plain.get_host_address(GuestAddress(GPA)).unwrap();
        for host in [owned as *mut u8, plain] {
            // SAFETY: LEN bytes mapped above, for the life of the test.
            let region = unsafe {
                vm_memory::MmapRegion::build_raw(
                    host,
                    LEN,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                )
            }
            .unwrap();
            let region = vm_memory::GuestRegionMmap::new(region, GuestAddress(GPA)).unwrap();
            let mem = GuestMemoryMmap::from_regions(vec![region]).unwrap();
            assert!((0..8).all(|n| untouched(&mem, at(n), CHUNK_SIZE)));
            mem.write_obj(1u8, GuestAddress(at(1) + CHUNK_SIZE as u64 - 1))
                .unwrap();
            mem.write_slice(&vec![7; CHUNK_SIZE], GuestAddress(at(3)))
                .unwrap();
            let got: Vec<bool> = (0..8).map(|n| untouched(&mem, at(n), CHUNK_SIZE)).collect();
            assert_eq!(got, [true, false, true, false, true, true, true, true]);
            assert_eq!(mem.read_obj::<u8>(GuestAddress(at(3))).unwrap(), 7);
        }
    }

    /// A file of more frames than there are buffers for goes through them whole.
    #[test]
    fn a_restore_reuses_its_buffers() {
        let len = (frame_buffers() + 8) * CHUNK_SIZE;
        let region = (0x8000_0000, len as u64);
        let ram = || GuestMemoryMmap::from_ranges(&[(GuestAddress(region.0), len)]).unwrap();
        // Noise, so that every frame is a full one.
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut noise = Vec::with_capacity(len);
        while noise.len() < len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            noise.extend_from_slice(&x.to_le_bytes());
        }
        let mem = ram();
        mem.write_slice(&noise, GuestAddress(region.0)).unwrap();
        let path =
            std::env::temp_dir().join(format!("limina-snap-reuse-{}.bin", std::process::id()));
        write_streaming(&path, &mut sample_head(), &mem, &[region]).expect("write");
        let got = read(&path).expect("read");
        let back = ram();
        got.apply_ram(&back).expect("apply");
        let _ = fs::remove_file(&path);
        assert!(read_back(&back, region) == noise);
        assert!(got.apply_ram(&back).is_err(), "applied twice");
    }

    /// A VM resuming holds its RAM and the frames on their way into it: the reader makes no buffer
    /// past its set, however long nobody takes a frame. The whole file beside the RAM put a 6 GiB
    /// VM at 11. And the reader ends when its snapshot does.
    #[test]
    fn a_reader_nobody_empties_stops_at_its_buffers() {
        struct Noise(std::sync::Arc<AtomicUsize>, io::Cursor<Vec<u8>>);
        impl io::Read for Noise {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                let n = self.1.read(buf)?;
                self.0.fetch_add(n, Ordering::Relaxed);
                Ok(n)
            }
        }
        const FRAMES: usize = 400;
        let mut section = Vec::new();
        put_u32(&mut section, 1);
        put_u64(&mut section, 0x8000_0000);
        put_u64(&mut section, (FRAMES * CHUNK_SIZE) as u64);
        put_u32(&mut section, CHUNK_SIZE as u32);
        put_u32(&mut section, FRAMES as u32);
        for i in 0..FRAMES {
            put_u64(&mut section, (i * CHUNK_SIZE) as u64);
            section.push(FRAME_LZ4);
            put_u32(&mut section, 0);
            put_u64(&mut section, 128 << 10);
            section.resize(section.len() + (128 << 10), 7);
        }
        let read = std::sync::Arc::new(AtomicUsize::new(0));
        let stream = FrameStream::start(Noise(read.clone(), io::Cursor::new(section))).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(300));
        let at = read.load(Ordering::Relaxed);
        assert!(at <= (frame_buffers() + 2) * (129 << 10), "read {at} bytes");
        drop(stream);
        let t = std::time::Instant::now();
        while std::sync::Arc::strong_count(&read) > 1 {
            assert!(
                t.elapsed().as_secs() < 5,
                "the reader outlived its snapshot"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    #[test]
    fn snapshot_rejects_truncation() {
        let path =
            std::env::temp_dir().join(format!("limina-snap-trunc-{}.bin", std::process::id()));
        let _ = write_sample(&path);
        let raw = fs::read(&path).unwrap();
        fs::write(&path, &raw[..raw.len() - 10]).unwrap();
        let got = read(&path).expect("head is intact; read must succeed");
        let err = got
            .apply_ram(&test_mem())
            .err()
            .expect("truncated snapshot must be rejected at apply");
        let _ = fs::remove_file(&path);
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    /// The frame and head CRCs are part of the on-disk format: whatever computes them must stay
    /// the reflected IEEE 802.3 CRC-32, or every snapshot already on disk fails to restore.
    #[test]
    fn crc32_is_ieee_802_3() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(&[]), 0);
        // Bit-by-bit reference over a buffer long and odd enough to cross any vector stride.
        let data: Vec<u8> = (0..100_003u32)
            .map(|i| (i.wrapping_mul(2654435761) >> 13) as u8)
            .collect();
        let mut want: u32 = 0xFFFF_FFFF;
        for &b in &data {
            want ^= b as u32;
            for _ in 0..8 {
                want = if want & 1 != 0 {
                    0xEDB8_8320 ^ (want >> 1)
                } else {
                    want >> 1
                };
            }
        }
        assert_eq!(crc32(&data), !want);
        assert_eq!(crc32(&data[7..]), {
            let mut c: u32 = 0xFFFF_FFFF;
            for &b in &data[7..] {
                c ^= b as u32;
                for _ in 0..8 {
                    c = if c & 1 != 0 {
                        0xEDB8_8320 ^ (c >> 1)
                    } else {
                        c >> 1
                    };
                }
            }
            !c
        });
    }

    /// The RAM regions a snapshot file covers, read back from its region headers.
    fn file_regions(path: &Path) -> Vec<(u64, u64)> {
        let raw = StreamedFile::open(path).unwrap();
        let mut r = Reader::file(&raw, read(path).unwrap().ram_off);
        let mut regions = Vec::new();
        for _ in 0..r.u32().unwrap() {
            let gpa = r.u64().unwrap();
            let len = r.u64().unwrap();
            let _chunk = r.u32().unwrap();
            for _ in 0..r.u32().unwrap() {
                let _off = r.u64().unwrap();
                if r.u8().unwrap() != FRAME_ZERO {
                    let _crc = r.u32().unwrap();
                    let dlen = r.u64().unwrap() as usize;
                    r.take(dlen).unwrap();
                }
            }
            regions.push((gpa, len));
        }
        regions
    }

    /// Suspend/resume RAM-path bench on a REAL snapshot (spikes/suspend-perf): read + apply it
    /// into fresh guest memory, then save that memory again, timing each phase. Needs RAM for
    /// the whole guest plus the file; run it in release, alone:
    ///   LIMINA_SNAPSHOT_BENCH=<snapshot> cargo test --release -p vmm --lib \
    ///     snapshot::tests::bench_real_snapshot -- --ignored --nocapture
    #[test]
    #[ignore = "bench: needs LIMINA_SNAPSHOT_BENCH=<snapshot file>"]
    fn bench_real_snapshot() {
        use std::time::Instant;
        let Some(src) = std::env::var_os("LIMINA_SNAPSHOT_BENCH") else {
            eprintln!("LIMINA_SNAPSHOT_BENCH unset; nothing to bench");
            return;
        };
        let src = Path::new(&src);
        // The region list comes from walking the whole file, which would wait for all of it and
        // hide the read/apply overlap under test. LIMINA_SNAPSHOT_BENCH_INDEX names a copy to
        // take it from instead, so a cold `src` stays cold until the timed read.
        let index = std::env::var_os("LIMINA_SNAPSHOT_BENCH_INDEX");
        let regions = file_regions(index.as_deref().map_or(src, Path::new));
        let ranges: Vec<_> = regions
            .iter()
            .map(|&(g, l)| (GuestAddress(g), l as usize))
            .collect();
        let mem = GuestMemoryMmap::from_ranges(&ranges).unwrap();

        let t0 = Instant::now();
        let mut f = read(src).unwrap();
        eprintln!(
            "bench: read + head verify {:.2}s ({} MiB)",
            t0.elapsed().as_secs_f64(),
            fs::metadata(src).unwrap().len() >> 20
        );
        let t = Instant::now();
        let a = f.apply_ram(&mem).unwrap();
        eprintln!("bench: read + apply {:.2}s", t0.elapsed().as_secs_f64());
        eprintln!(
            "bench: apply_ram {:.2}s ({} MiB, {} zero / {} data frames, {} workers; pool {:.2}s \
             decoding, {:.2}s storing)",
            t.elapsed().as_secs_f64(),
            a.ram_bytes >> 20,
            a.zero_frames,
            a.data_frames,
            ram_workers(),
            a.decode.as_secs_f64(),
            a.store.as_secs_f64()
        );

        // The save is dominated by CPU in the pool but its file write adds run-to-run noise, so
        // repeat it and report the spread.
        // LIMINA_SNAPSHOT_BENCH_SINK=null writes to /dev/null: the pool's compute alone.
        let null_sink = std::env::var("LIMINA_SNAPSHOT_BENCH_SINK").is_ok_and(|v| v == "null");
        let out = if null_sink {
            std::path::PathBuf::from("/dev/null")
        } else {
            src.with_extension("bench-out")
        };
        let gpu = f.head.gpu.clone();
        let mut secs = Vec::new();
        for _ in 0..5 {
            let t = Instant::now();
            let w = write_streaming(&out, &mut f.head, &mem, &regions).unwrap();
            secs.push(t.elapsed().as_secs_f64());
            f.head.gpu = gpu.clone();
            eprintln!(
                "bench:   head {:.2}s, writer {:.2}s write / {:.2}s wait, pool {:.1}s work / \
                 {:.1}s stall",
                w.head.as_secs_f64(),
                w.write.as_secs_f64(),
                w.wait.as_secs_f64(),
                w.work.as_secs_f64(),
                w.stall.as_secs_f64()
            );
            if !null_sink {
                let _ = fs::remove_file(&out);
            }
            assert_eq!(w.ram_bytes, a.ram_bytes);
            assert_eq!(w.zero_frames, a.zero_frames);
        }
        eprintln!(
            "bench: write_streaming x5 {secs:.2?} (sink: {})",
            out.display()
        );
        secs.sort_by(f64::total_cmp);
        eprintln!(
            "bench: write_streaming min {:.2}s median {:.2}s",
            secs[0], secs[2]
        );
    }
}
