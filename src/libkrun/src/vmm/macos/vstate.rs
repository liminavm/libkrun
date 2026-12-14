// Copyright 2018 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Portions Copyright 2017 The Chromium OS Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the THIRD-PARTY file.

use std::cell::Cell;
use std::collections::HashMap;
use std::fmt::{Display, Formatter};
use std::io;
use std::ops::Range;
use std::result;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use super::super::{FC_EXIT_CODE_GENERIC_ERROR, FC_EXIT_CODE_OK};
use super::vcpu_sched;
use super::wfi_latency::{self, Wake};
use crate::vmm::vmm_config::machine_config::CpuFeaturesTemplate;

use arch::ArchMemoryInfo;
use crossbeam_channel::{Receiver, RecvError, Select, Sender, after, select, unbounded};
use devices::legacy::VcpuList;
use hvf::{
    HvfVcpu, HvfVm, IpaGranule, ReleasedRam, VcpuExit, VcpuPower, VcpuState, Vcpus,
    vcpu_request_exit,
};
use utils::eventfd::EventFd;
use utils::worker_message::RECLAIM_BLOCK_SIZE;
use vm_memory::{
    Address, GuestAddress, GuestMemoryBackend, GuestMemoryError, GuestMemoryMmap, GuestMemoryRegion,
};

/// Errors associated with the wrappers over KVM ioctls.
#[derive(Debug)]
#[allow(unused)]
pub enum Error {
    /// Invalid guest memory configuration.
    GuestMemoryMmap(GuestMemoryError),
    /// The number of configured slots is bigger than the maximum reported by KVM.
    NotEnoughMemorySlots,
    /// Error configuring the general purpose aarch64 registers.
    REGSConfiguration(arch::aarch64::regs::Error),
    /// Cannot set the memory regions.
    SetUserMemoryRegion(hvf::Error),
    /// The vCPU event channel was closed (the vCPU thread has exited).
    VcpuChannelClosed,
    /// Failed to signal Vcpu.
    SignalVcpu(utils::errno::Error),
    /// Error doing Vcpu Init on Arm.
    VcpuArmInit,
    /// Error getting the Vcpu preferred target on Arm.
    VcpuArmPreferredTarget,
    /// vCPU count is not initialized.
    VcpuCountNotInitialized,
    /// Cannot run the VCPUs.
    VcpuRun,
    /// Cannot spawn a new vCPU thread.
    VcpuSpawn(io::Error),
    /// Cannot cleanly initialize vcpu TLS.
    VcpuTlsInit,
    /// Vcpu not present in TLS.
    VcpuTlsNotPresent,
    /// Unexpected KVM_RUN exit reason
    VcpuUnhandledKvmExit,
    /// Cannot configure the microvm.
    VmSetup(hvf::Error),
}

impl Display for Error {
    fn fmt(&self, f: &mut Formatter) -> std::fmt::Result {
        use self::Error::*;

        match self {
            GuestMemoryMmap(e) => write!(f, "Guest memory error: {e:?}"),
            VcpuCountNotInitialized => write!(f, "vCPU count is not initialized"),
            VmSetup(e) => write!(f, "Cannot configure the microvm: {e:?}"),
            VcpuRun => write!(f, "Cannot run the VCPUs"),
            NotEnoughMemorySlots => write!(
                f,
                "The number of configured slots is bigger than the maximum reported by KVM"
            ),
            SetUserMemoryRegion(e) => write!(f, "Cannot set the memory regions: {e:?}"),
            SignalVcpu(e) => write!(f, "Failed to signal Vcpu: {e}"),
            REGSConfiguration(e) => write!(
                f,
                "Error configuring the general purpose aarch64 registers: {e:?}"
            ),
            VcpuSpawn(e) => write!(f, "Cannot spawn a new vCPU thread: {e}"),
            VcpuTlsInit => write!(f, "Cannot clean init vcpu TLS"),
            VcpuTlsNotPresent => write!(f, "Vcpu not present in TLS"),
            VcpuUnhandledKvmExit => write!(f, "Unexpected KVM_RUN exit reason"),
            VcpuArmPreferredTarget => write!(f, "Error getting the Vcpu preferred target on Arm"),
            VcpuArmInit => write!(f, "Error doing Vcpu Init on Arm"),
            VcpuChannelClosed => write!(f, "vCPU event channel closed"),
        }
    }
}

pub type Result<T> = result::Result<T, Error>;

/// Maps fresh anonymous memory over the `len` bytes of guest memory at `guest_addr`, whose host
/// address is `host_addr`, with one mmap() for each block of `RECLAIM_BLOCK_SIZE` guest physical
/// addresses (the part of it that is in the range). XNU keeps these mappings apart, as the tests
/// check, so each block is a VM object of its own, which is freed with all of its pages when the
/// block is replaced.
///
/// A block that can't be replaced keeps its pages, because XNU puts them back when a MAP_FIXED
/// mmap() fails. The other blocks are replaced anyway, and the first error is returned.
///
/// # Safety
///
/// The range must be within one region of guest memory, whose contents the caller gives up.
unsafe fn map_fresh_blocks(host_addr: *mut u8, guest_addr: u64, len: u64) -> io::Result<()> {
    let end = guest_addr + len;
    let mut first_err = None;
    let mut addr = guest_addr;
    while addr < end {
        let block_end = (addr + 1).next_multiple_of(RECLAIM_BLOCK_SIZE).min(end);
        // SAFETY: the block is within the range, which the caller vouches for.
        let ret = unsafe {
            libc::mmap(
                host_addr.add((addr - guest_addr) as usize).cast(),
                (block_end - addr) as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_FIXED | libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if ret == libc::MAP_FAILED && first_err.is_none() {
            first_err = Some(io::Error::last_os_error());
        }
        addr = block_end;
    }
    first_err.map_or(Ok(()), Err)
}

/// Maps the guest memory in `ram` in blocks of `RECLAIM_BLOCK_SIZE`, so that [`Vm::reclaim_memory`]
/// can free each block on its own. Other regions, like the firmware and SHM ones, stay as they
/// are.
///
/// This throws away the contents of `ram`, so call it before anything is written there and before
/// the hypervisor maps it.
pub fn map_guest_ram_in_blocks(guest_mem: &GuestMemoryMmap, ram: Range<u64>) -> io::Result<()> {
    for region in guest_mem.iter() {
        let start = region.start_addr().raw_value().max(ram.start);
        let end = (region.start_addr().raw_value() + region.len()).min(ram.end);
        if start >= end {
            continue;
        }
        let host_addr = guest_mem
            .get_host_address(GuestAddress(start))
            .map_err(io::Error::other)?;
        // SAFETY: the range is within one region of guest memory, which holds nothing yet.
        unsafe { map_fresh_blocks(host_addr, start, end - start)? };
    }
    Ok(())
}

/// A wrapper around creating and using a VM.
pub struct Vm {
    hvf_vm: HvfVm,
}

impl Vm {
    /// Constructs a new `Vm` using the given `Kvm` instance.
    pub fn new(
        arch_mem_info: &mut ArchMemoryInfo,
        nested_enabled: bool,
        ipa_granule: Option<IpaGranule>,
    ) -> Result<Self> {
        let hvf_vm =
            HvfVm::new(arch_mem_info, nested_enabled, ipa_granule).map_err(Error::VmSetup)?;

        Ok(Vm { hvf_vm })
    }

    /// Initializes the guest memory.
    pub fn memory_init(&mut self, guest_mem: &GuestMemoryMmap) -> Result<()> {
        for region in guest_mem.iter() {
            // It's safe to unwrap because the guest address is valid.
            let host_addr = guest_mem.get_host_address(region.start_addr()).unwrap();
            debug!(
                "Guest memory host_addr={:x?} guest_addr={:x?} len={:x?}",
                host_addr,
                region.start_addr().raw_value(),
                region.len()
            );
            self.hvf_vm
                .map_memory(
                    host_addr as u64,
                    region.start_addr().raw_value(),
                    region.len(),
                    true,
                )
                .map_err(Error::SetUserMemoryRegion)?;
        }

        Ok(())
    }

    pub fn add_mapping(
        &self,
        reply_sender: Sender<bool>,
        host_addr: u64,
        guest_addr: u64,
        len: u64,
        writable: bool,
    ) {
        debug!(
            "add_mapping: host_addr={host_addr:x}, guest_addr={guest_addr:x}, len={len}, writable={writable}"
        );
        if let Err(e) = self.hvf_vm.unmap_memory(guest_addr, len) {
            error!("Error removing memory map: {e:?}");
        }

        if let Err(e) = self.hvf_vm.map_memory(host_addr, guest_addr, len, writable) {
            error!("Error adding memory map: {e:?}");
            reply_sender.send(false).unwrap();
        } else {
            reply_sender.send(true).unwrap();
        }
    }

    pub fn remove_mapping(&self, reply_sender: Sender<bool>, guest_addr: u64, len: u64) {
        debug!("remove_mapping: guest_addr={guest_addr:x}, len={len}");
        if let Err(e) = self.hvf_vm.unmap_memory(guest_addr, len) {
            error!("Error removing memory map: {e:?}");
            reply_sender.send(false).unwrap();
        } else {
            reply_sender.send(true).unwrap();
        }
    }

    /// Replaces the host pages backing a range of guest RAM with fresh anonymous memory, which
    /// gives them back to the system and leaves the range reading as zeroes. madvise() can't do
    /// this: it doesn't release the pages that the guest has written to.
    ///
    /// The range is replaced one block of `RECLAIM_BLOCK_SIZE` at a time, and has to be made of
    /// whole blocks: replacing part of a larger VM object leaves the pages of that part in
    /// memory, owned by no process. The hypervisor still unmaps and maps the range as a whole.
    ///
    /// Returns whether the pages were replaced. If they weren't, the range is mapped as before.
    /// An error means that it couldn't be mapped into the guest again.
    pub fn reclaim_memory(
        &self,
        guest_mem: &GuestMemoryMmap,
        guest_addr: u64,
        len: u64,
    ) -> Result<bool> {
        if len == 0
            || !guest_addr.is_multiple_of(RECLAIM_BLOCK_SIZE)
            || !len.is_multiple_of(RECLAIM_BLOCK_SIZE)
        {
            warn!(
                "Not reclaiming memory that isn't made of whole blocks: guest_addr={guest_addr:x}, len={len}"
            );
            return Ok(false);
        }
        // A range that isn't within a single region of guest memory would make mmap() replace
        // whatever else the VMM has mapped after the region.
        let Ok(slice) = guest_mem.get_slice(GuestAddress(guest_addr), len as usize) else {
            warn!(
                "Not reclaiming memory outside of a single guest memory region: guest_addr={guest_addr:x}, len={len}"
            );
            return Ok(false);
        };
        let host_addr = slice.ptr_guard_mut().as_ptr();
        if let Err(e) = self.hvf_vm.unmap_memory(guest_addr, len) {
            error!("Error removing memory map: {e:?}");
            return Ok(false);
        }

        // SAFETY: the range is within one region of guest memory, so only guest memory is
        // replaced, and it stays mapped for the VMM's accesses.
        let reclaimed = match unsafe { map_fresh_blocks(host_addr, guest_addr, len) } {
            Ok(()) => true,
            Err(e) => {
                error!("Error replacing guest memory: {e}");
                false
            }
        };

        self.hvf_vm
            .map_memory(host_addr as u64, guest_addr, len, true)
            .map_err(Error::SetUserMemoryRegion)?;
        Ok(reclaimed)
    }
}

/// Encapsulates configuration parameters for the guest vCPUS.
#[derive(Debug, Eq, PartialEq)]
pub struct VcpuConfig {
    /// Number of guest VCPUs.
    pub vcpu_count: u8,
    /// Enable hyperthreading in the CPUID configuration.
    pub ht_enabled: bool,
    /// CPUID template to use.
    pub cpu_template: Option<CpuFeaturesTemplate>,
}

// Using this for easier explicit type-casting to help IDEs interpret the code.
type VcpuCell = Cell<Option<*const Vcpu>>;

/// One-shot barrier that holds every restoring vCPU thread after it has created its HVF vCPU
/// (so MPIDR is set) but *before* it restores its register file, until the main thread has
/// restored the VM-wide in-kernel GIC (M9 restore). The ordering is load-bearing: `hv_gic_set_state`
/// requires the vCPUs to already exist with their MPIDRs, and each vCPU's per-CPU-interface (ICC)
/// registers — restored inside [`HvfVcpu::restore_state`] on the vCPU's own thread — must be applied
/// *after* the distributor/redistributor state, or interrupts won't deliver post-restore. Opened once.
pub struct RestoreGate {
    open: std::sync::Mutex<bool>,
    cv: std::sync::Condvar,
}

impl Default for RestoreGate {
    fn default() -> Self {
        Self {
            open: std::sync::Mutex::new(false),
            cv: std::sync::Condvar::new(),
        }
    }
}

impl RestoreGate {
    /// Block until [`open`](Self::open) is called (returns immediately if already open).
    pub fn wait(&self) {
        let mut opened = self.open.lock().unwrap();
        while !*opened {
            opened = self.cv.wait(opened).unwrap();
        }
    }

    /// Release every waiting vCPU. Called once, after the GIC has been restored.
    pub fn open(&self) {
        *self.open.lock().unwrap() = true;
        self.cv.notify_all();
    }
}

/// A wrapper around creating and using a kvm-based VCPU.
pub struct Vcpu {
    id: u8,
    ipa_size: u32,
    boot_entry_addr: u64,
    boot_receiver: Option<Receiver<u64>>,
    boot_senders: Option<HashMap<u64, Sender<u64>>>,
    fdt_addr: u64,
    mmio_bus: Option<devices::Bus>,
    /// limina M9.3 floor-spike oracle: base of the GPU/fs host-shared SHM window. A guest MMIO exit
    /// at or above this is a touch into a region the *fresh restore worker* has no `hv_vm_map` for
    /// (venus ring / `VkDeviceMemory` HOST3D blobs live here and are SKIPPED by `dump_ram`) — the
    /// unambiguous "GPU state gone on restore" fault. 0 = unset (no flagging).
    shm_start: u64,
    /// One-shot latch so the SHM-window fault is logged loudly once per vCPU, not per (flooding) access.
    shm_fault_logged: bool,
    #[cfg_attr(all(test, target_arch = "aarch64"), allow(unused))]
    exit_evt: EventFd,

    #[cfg(target_arch = "aarch64")]
    mpidr: u64,

    event_receiver: Receiver<VcpuEvent>,
    // The transmitting end of the events channel which will be given to the handler.
    event_sender: Option<Sender<VcpuEvent>>,
    // The receiving end of the responses channel which will be given to the handler.
    response_receiver: Option<Receiver<VcpuResponse>>,
    // The transmitting end of the responses channel owned by the vcpu side.
    response_sender: Sender<VcpuResponse>,

    vcpu_list: Arc<VcpuList>,
    nested_enabled: bool,

    /// M9 restore: this vCPU's saved architectural state. When `Some`, `run` restores it (via
    /// [`HvfVcpu::restore_state`]) instead of calling `set_initial_state`, and skips the PSCI
    /// `CPU_ON` boot-wait (a restored guest already onlined its secondaries and never re-sends it).
    restore_state: Option<VcpuState>,
    /// M9 restore: the shared gate this vCPU waits on (after creating its HVF vCPU, before
    /// restoring) until the main thread has restored the in-kernel GIC. `None` on a fresh boot.
    restore_gate: Option<Arc<RestoreGate>>,

    /// Balloon-released guest RAM (shared with the balloon device), handed to the HVF vCPU at
    /// thread start so stage-2 faults on released ranges are healed instead of stopping the VM.
    released_ram: Option<Arc<ReleasedRam>>,
}

impl Vcpu {
    thread_local!(static TLS_VCPU_PTR: VcpuCell = const { Cell::new(None) });

    /// Associates `self` with the current thread.
    ///
    /// It is a prerequisite to successfully run `init_thread_local_data()` before using
    /// `run_on_thread_local()` on the current thread.
    /// This function will return an error if there already is a `Vcpu` present in the TLS.
    fn init_thread_local_data(&mut self) -> Result<()> {
        Self::TLS_VCPU_PTR.with(|cell: &VcpuCell| {
            if cell.get().is_some() {
                return Err(Error::VcpuTlsInit);
            }
            cell.set(Some(self as *const Vcpu));
            Ok(())
        })
    }

    /// Deassociates `self` from the current thread.
    ///
    /// Should be called if the current `self` had called `init_thread_local_data()` and
    /// now needs to move to a different thread.
    ///
    /// Fails if `self` was not previously associated with the current thread.
    fn reset_thread_local_data(&mut self) -> Result<()> {
        // Best-effort to clean up TLS. If the `Vcpu` was moved to another thread
        // _before_ running this, then there is nothing we can do.
        Self::TLS_VCPU_PTR.with(|cell: &VcpuCell| {
            if let Some(vcpu_ptr) = cell.get()
                && std::ptr::eq(vcpu_ptr, self)
            {
                Self::TLS_VCPU_PTR.with(|cell: &VcpuCell| cell.take());
                return Ok(());
            }
            Err(Error::VcpuTlsNotPresent)
        })
    }

    /// Registers a signal handler which makes use of TLS and kvm immediate exit to
    /// kick the vcpu running on the current thread, if there is one.
    pub fn register_kick_signal_handler() {
        /*
        extern "C" fn handle_signal(_: c_int, _: *mut siginfo_t, _: *mut c_void) {
            // This is safe because it's temporarily aliasing the `Vcpu` object, but we are
            // only reading `vcpu.fd` which does not change for the lifetime of the `Vcpu`.
            unsafe {
                let _ = Vcpu::run_on_thread_local(|_vcpu| {
                    vcpu.fd.set_kvm_immediate_exit(1);
                    fence(Ordering::Release);
                });
            }
        }
        */

        //register_signal_handler(sigrtmin() + VCPU_RTSIG_OFFSET, handle_signal)
        //    .expect("Failed to register vcpu signal handler");
    }

    /// Constructs a new VCPU for `vm`.
    ///
    /// # Arguments
    ///
    /// * `id` - Represents the CPU number between [0, max vcpus).
    /// * `vm_fd` - The kvm `VmFd` for the virtual machine this vcpu will get attached to.
    /// * `exit_evt` - An `EventFd` that will be written into when this vcpu exits.
    pub fn new_aarch64(
        id: u8,
        ipa_size: u32,
        boot_entry_addr: GuestAddress,
        boot_receiver: Option<Receiver<u64>>,
        exit_evt: EventFd,
        vcpu_list: Arc<VcpuList>,
        nested_enabled: bool,
    ) -> Result<Self> {
        let (event_sender, event_receiver) = unbounded();
        let (response_sender, response_receiver) = unbounded();

        Ok(Vcpu {
            id,
            ipa_size,
            boot_entry_addr: boot_entry_addr.raw_value(),
            boot_receiver,
            boot_senders: None,
            fdt_addr: 0,
            mmio_bus: None,
            shm_start: 0,
            shm_fault_logged: false,
            exit_evt,
            mpidr: id as u64,
            event_receiver,
            event_sender: Some(event_sender),
            response_receiver: Some(response_receiver),
            response_sender,
            vcpu_list,
            nested_enabled,
            restore_state: None,
            restore_gate: None,
            released_ram: None,
        })
    }

    /// Returns the cpu index as seen by the guest OS.
    pub fn cpu_index(&self) -> u8 {
        self.id
    }

    /// M9 restore: hand this vCPU its saved state and the shared GIC-restore gate. `run` will then
    /// wait on the gate (until the GIC is restored) and `restore_state` instead of a fresh boot.
    #[cfg(target_arch = "aarch64")]
    pub fn set_restore(&mut self, state: VcpuState, gate: Arc<RestoreGate>) {
        self.restore_state = Some(state);
        self.restore_gate = Some(gate);
    }

    /// Gets the MPIDR register value.
    pub fn get_mpidr(&self) -> u64 {
        self.mpidr
    }

    /// limina M9.3: tell this vCPU the SHM-window base so an MMIO exit into it (a fresh-worker
    /// restore touching unmapped GPU/venus blob memory) is flagged as the "GPU gone on restore" fault.
    pub fn set_shm_start(&mut self, shm_start: u64) {
        self.shm_start = shm_start;
    }

    /// limina M9.3 floor-spike oracle. An MMIO exit at/above `shm_start` means the guest touched the
    /// GPU/fs host-shared window — which is `hv_vm_map`'d in a live worker (so it never traps there),
    /// but UNMAPPED in a fresh `--restore` worker until the guest re-establishes its blobs. venus'
    /// ring + every mappable `VkDeviceMemory` are HOST3D blobs in this window and are SKIPPED by
    /// `dump_ram`, so this exit is the unambiguous signature of "GPU/venus state is gone on restore."
    /// Only an exit no device claims counts: the virtio-gpu extension's doorbells live up there and
    /// trap by design. Logged loudly once per vCPU (the access would otherwise flood).
    fn flag_shm_window_fault(&mut self, vcpuid: u64, addr: u64, write: bool) {
        if self.shm_start != 0 && addr >= self.shm_start && !self.shm_fault_logged {
            self.shm_fault_logged = true;
            warn!(
                "M9.3 SHM-WINDOW FAULT: vCPU {vcpuid} MMIO {} 0x{addr:x} (>= shm_start 0x{:x}) — the \
                 guest touched GPU/venus blob memory the fresh restore worker has no mapping for \
                 (offset +0x{:x} into the window). This is the 'GPU state gone on restore' fault.",
                if write { "write" } else { "read" },
                self.shm_start,
                addr - self.shm_start,
            );
        }
    }

    /// Sets a MMIO bus for this vcpu.
    pub fn set_mmio_bus(&mut self, mmio_bus: devices::Bus) {
        self.mmio_bus = Some(mmio_bus);
    }

    /// Wire up the balloon-released RAM tracker (see [`ReleasedRam`]); forwarded to the HVF vCPU
    /// when its thread starts.
    pub fn set_released_ram(&mut self, released_ram: Arc<ReleasedRam>) {
        self.released_ram = Some(released_ram);
    }

    pub fn set_boot_senders(&mut self, boot_senders: HashMap<u64, Sender<u64>>) {
        self.boot_senders = Some(boot_senders);
    }

    /// Configures an aarch64 specific vcpu.
    ///
    /// # Arguments
    ///
    /// * `guest_mem` - The guest memory used by this microvm.
    pub fn configure_aarch64(&mut self, mem_info: &ArchMemoryInfo) -> Result<()> {
        self.fdt_addr = mem_info.fdt_addr;

        Ok(())
    }

    /// Moves the vcpu to its own thread and constructs a VcpuHandle.
    /// The handle can be used to control the remote vcpu.
    pub fn start_threaded(mut self) -> Result<VcpuHandle> {
        let event_sender = self.event_sender.take().unwrap();
        let response_receiver = self.response_receiver.take().unwrap();
        let (init_tls_sender, init_tls_receiver) = unbounded();

        let vcpu_thread = thread::Builder::new()
            .name(format!("fc_vcpu {}", self.cpu_index()))
            .spawn(move || {
                self.init_thread_local_data()
                    .expect("Cannot cleanly initialize vcpu TLS.");

                self.run(init_tls_sender);
            })
            .map_err(Error::VcpuSpawn)?;

        let hvf_id = init_tls_receiver
            .recv()
            .expect("Error waiting for TLS initialization.");

        Ok(VcpuHandle::new(
            event_sender,
            response_receiver,
            hvf_id,
            vcpu_thread,
        ))
    }

    /// Returns error or enum specifying whether emulation was handled or interrupted.
    fn run_emulation(&mut self, hvf_vcpu: &mut HvfVcpu) -> Result<VcpuEmulation> {
        let vcpuid = hvf_vcpu.id();

        match hvf_vcpu.run(self.vcpu_list.clone()) {
            Ok(exit) => match exit {
                VcpuExit::Breakpoint => {
                    debug!("vCPU {vcpuid} breakpoint");
                    Ok(VcpuEmulation::Interrupted)
                }
                VcpuExit::Canceled => {
                    debug!("vCPU {vcpuid} canceled");
                    Ok(VcpuEmulation::Handled)
                }
                VcpuExit::CpuOn(mpidr, entry, context_id) => {
                    debug!("CpuOn: mpidr=0x{mpidr:x} entry=0x{entry:x} context_id={context_id}");
                    if let Some(boot_senders) = &self.boot_senders {
                        if let Some(sender) = boot_senders.get(&mpidr) {
                            sender.send(entry).unwrap()
                        }
                    } else {
                        error!("CpuOn request coming from an unexpected vCPU={}", self.id);
                    }
                    Ok(VcpuEmulation::Handled)
                }
                VcpuExit::HypervisorCall => {
                    debug!("vCPU {vcpuid} HVC");
                    Ok(VcpuEmulation::Handled)
                }
                VcpuExit::MmioRead(addr, data) => {
                    let handled = self.mmio_bus.as_ref().is_some_and(|mmio_bus| {
                        debug!("vCPU {vcpuid} MMIO read 0x{addr:x}");
                        mmio_bus.read(vcpuid, addr, data)
                    });
                    if !handled {
                        self.flag_shm_window_fault(vcpuid, addr, false);
                    }
                    Ok(VcpuEmulation::Handled)
                }
                VcpuExit::MmioWrite(addr, data) => {
                    let handled = self
                        .mmio_bus
                        .as_ref()
                        .is_some_and(|mmio_bus| mmio_bus.write(vcpuid, addr, data));
                    if !handled {
                        self.flag_shm_window_fault(vcpuid, addr, true);
                    }
                    Ok(VcpuEmulation::Handled)
                }
                VcpuExit::PsciHandled => {
                    debug!("vCPU {vcpuid} PSCI");
                    Ok(VcpuEmulation::Handled)
                }
                VcpuExit::CpuOff => {
                    debug!("vCPU {vcpuid} PSCI CPU_OFF (offlining)");
                    Ok(VcpuEmulation::CpuOff)
                }
                VcpuExit::SystemSuspend { entry, context_id } => {
                    info!(
                        "vCPU {vcpuid} PSCI SYSTEM_SUSPEND (suspend-to-RAM); resume entry 0x{entry:x}"
                    );
                    Ok(VcpuEmulation::SystemSuspend { entry, context_id })
                }
                VcpuExit::SecureMonitorCall => {
                    debug!("vCPU {vcpuid} SMC");
                    Ok(VcpuEmulation::Handled)
                }
                VcpuExit::Reset => {
                    info!("vCPU {vcpuid} received reset signal");
                    Ok(VcpuEmulation::Reset)
                }
                VcpuExit::Shutdown => {
                    info!("vCPU {vcpuid} received shutdown signal");
                    Ok(VcpuEmulation::Stopped)
                }
                VcpuExit::StageTwoHealed => {
                    debug!("vCPU {vcpuid} stage-2 fault on balloon-released RAM healed");
                    Ok(VcpuEmulation::Handled)
                }
                VcpuExit::SystemRegister => {
                    debug!("vCPU {vcpuid} accessed a system register");
                    Ok(VcpuEmulation::Handled)
                }
                VcpuExit::VtimerActivated => {
                    debug!("vCPU {vcpuid} VtimerActivated");
                    self.vcpu_list.set_vtimer_irq(vcpuid);
                    Ok(VcpuEmulation::Handled)
                }
                VcpuExit::WaitForEvent => {
                    debug!("vCPU {vcpuid} WaitForEvent");
                    Ok(VcpuEmulation::WaitForEvent)
                }
                VcpuExit::WaitForEventExpired => {
                    debug!("vCPU {vcpuid} WaitForEventExpired");
                    Ok(VcpuEmulation::WaitForEventExpired)
                }
                VcpuExit::WaitForEventTimeout(duration) => {
                    debug!("vCPU {vcpuid} WaitForEventTimeout timeout={duration:?}");
                    Ok(VcpuEmulation::WaitForEventTimeout(duration))
                }
            },
            // A vCPU run error is no longer fatal to the worker process: log it and report an
            // emulation error so the run loop tears the VM down cleanly (FC_EXIT_CODE_GENERIC_ERROR)
            // instead of `panic!`ing. A stock guest that trips an unmodeled trap then degrades to a
            // clean stop the supervisor can report, not a crashed VMM.
            Err(e) => {
                error!("vCPU {vcpuid}: unrecoverable run error: {e}; stopping the VM");
                Err(Error::VcpuRun)
            }
        }
    }

    /// Main loop of the vCPU thread.
    pub fn run(&mut self, init_tls_sender: Sender<u64>) {
        // On this thread, before it ever enters the guest: the band applies to mach_thread_self().
        // The guard it hands back is this thread's own way out of the band — see `BandGuard`.
        vcpu_sched::set_latency_qos(self.id as u64);
        let band_guard = vcpu_sched::set_realtime_band(self.id as u64);
        let mut hvf_vcpu =
            HvfVcpu::new(self.mpidr, self.nested_enabled).expect("Can't create HVF vCPU");
        if let Some(released_ram) = self.released_ram.take() {
            hvf_vcpu.set_released_ram(released_ram);
        }
        let hvf_vcpuid = hvf_vcpu.id();
        // A vCPU restored into its SYSTEM_SUSPEND park is the wake target from the moment the
        // restore returns, which is before this thread can reach the park; recorded ahead of
        // the handshake below, which `start_vcpus` waits on.
        if let Some(VcpuState {
            power: VcpuPower::SystemSuspended { .. },
            ..
        }) = &self.restore_state
        {
            self.vcpu_list.set_system_suspended(hvf_vcpuid);
        }

        // Report the HVF-assigned vCPU id (creation order is not deterministic)
        // so the coordinator can break this vCPU out of HVF to pause it.
        init_tls_sender
            .send(hvf_vcpuid)
            .expect("Cannot notify vcpu TLS initialization.");

        let (wfe_sender, wfe_receiver) = unbounded();
        self.vcpu_list.register(hvf_vcpuid, wfe_sender);

        // A guest that saturates this vCPU may never leave the guest on its own, so the loop below
        // would never get to park and the real-time band's fail-safe would demote us. This kick
        // forces the exit; the loop decides whether a park is actually due.
        let heartbeat = Arc::new(vcpu_sched::Heartbeat::new());
        let hb_interval = vcpu_sched::heartbeat_interval();
        // The kick is needed for either job, and for opposite reasons: the heartbeat forces an
        // exit so the thread can *park* and keep the band, the band guard so it can *give the
        // band back*. Both are checks in the loop below, and a guest that never leaves on its own
        // reaches neither without this.
        let kick_interval = hb_interval.or_else(|| {
            band_guard
                .as_ref()
                .map(vcpu_sched::BandGuard::kick_interval)
        });
        if let Some(interval) = kick_interval {
            let heartbeat = Arc::clone(&heartbeat);
            thread::Builder::new()
                .name(format!("vcpu{}-hb", self.id))
                .spawn(move || {
                    loop {
                        thread::sleep(interval / 2);
                        if heartbeat.is_stale(interval) {
                            let _ = vcpu_request_exit(hvf_vcpuid);
                        }
                    }
                })
                .ok();
        }

        if let Some(state) = self.restore_state.take() {
            // M9 restore: the HVF vCPU now exists with its MPIDR set (a precondition for
            // `hv_gic_set_state`). Wait on the shared gate until the main thread has restored the
            // in-kernel GIC, then restore this vCPU's register file (which restores its ICC regs on
            // this thread, after the distributor/redistributor). We do NOT wait on the PSCI
            // `CPU_ON` boot channel — a restored guest already onlined its secondaries and never
            // re-sends it, so a secondary would otherwise park here forever.
            if let Some(gate) = self.restore_gate.take() {
                gate.wait();
            }
            // Test aid (LIMINA_TEST_RESTORE_VCPU_DELAY_MS): hold this vCPU back after the gate,
            // so the host's post-restore wake lands before the vCPU is back in its park.
            if let Some(delay) = std::env::var("LIMINA_TEST_RESTORE_VCPU_DELAY_MS")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
            {
                thread::sleep(Duration::from_millis(delay));
            }
            hvf_vcpu
                .restore_state(&state)
                .unwrap_or_else(|e| panic!("Can't restore HVF vCPU {hvf_vcpuid} state: {e}"));
            // The fresh worker has loaded this vCPU's saved register file into a live HVF vCPU
            // (behind the already-restored in-kernel GIC); it will resume executing at exactly the
            // guest PC captured at snapshot time. Emitting the PC makes the resume observable to an
            // operator (and to the M9.1 acceptance test) without needing the guest to reach any
            // device — device state is not restored until M9.2.
            info!(
                "vCPU {hvf_vcpuid} resumed from snapshot at pc={:#x}",
                state.pc
            );
            // Put a vCPU that was PARKED back into its park. Its saved PC is the instruction
            // after a PSCI call that does not return on success, so letting it run would make a
            // secondary return from CPU_OFF (which Linux treats as a BUG) and the boot CPU return
            // from a SYSTEM_SUSPEND it never took — the guest then executes nothing at all, which
            // is exactly what a restored deep-suspended guest did before this. Re-parking here
            // means the restore-path wake finds the same shape it would have found in the
            // original worker: cpu0 waiting to be re-armed, secondaries waiting for CPU_ON.
            match state.power {
                VcpuPower::Running => {}
                VcpuPower::Offline => {
                    self.vcpu_list.set_online(hvf_vcpuid, false);
                    band_powered_off(&band_guard, true);
                    self.handle_offline(&mut hvf_vcpu);
                    band_powered_off(&band_guard, false);
                    self.vcpu_list.set_parked(hvf_vcpuid, false);
                }
                VcpuPower::SystemSuspended { entry, context_id } => {
                    self.handle_system_suspend(&mut hvf_vcpu, &wfe_receiver, entry, context_id);
                    self.vcpu_list.set_parked(hvf_vcpuid, false);
                }
            }
        } else {
            let entry_addr = if self.boot_receiver.is_some() {
                band_powered_off(&band_guard, true);
                let entry = self.wait_for_boot_entry(&mut hvf_vcpu);
                band_powered_off(&band_guard, false);
                match entry {
                    Some(entry) => {
                        // Onlined: executing again from here until the next WFx wait.
                        self.vcpu_list.set_parked(hvf_vcpu.id(), false);
                        entry
                    }
                    None => return, // channels dropped: process tearing down
                }
            } else {
                self.boot_entry_addr
            };

            hvf_vcpu
                .set_initial_state(self.ipa_size, entry_addr, self.fdt_addr)
                .unwrap_or_else(|_| panic!("Can't set HVF vCPU {hvf_vcpuid} initial state"));
        }

        loop {
            // An out-of-band pause request breaks the vCPU out of HVF via
            // `vcpu_request_exit` (-> Canceled), so we observe it here between
            // guest runs and freeze on this thread, where the HvfVcpu lives.
            // A `Snapshot` saves this vCPU's state on its own thread (HVF register
            // affinity) and then parks the same way.
            if let Some(interval) = hb_interval {
                heartbeat.beat(interval);
            }
            // Before anything that could block: a vCPU which has stopped parking must give the
            // band back itself, because by then nothing else on the host may be getting a core
            // to do it for us.
            if let Some(guard) = &band_guard {
                guard.check();
            }
            if let Ok(ev) = self.event_receiver.try_recv() {
                self.service(&mut hvf_vcpu, ParkSite::RunLoop, Ok(ev));
            }
            match self.run_emulation(&mut hvf_vcpu) {
                // Emulation ran successfully, continue.
                Ok(VcpuEmulation::Handled) => (),
                // Emulation was interrupted by a breakpoint.
                Ok(VcpuEmulation::Interrupted) => self.wait_for_resume(),
                // The guest offlined this vCPU (PSCI CPU_OFF). Park the thread cleanly until a
                // matching CPU_ON re-onlines it — zero host CPU/wakeups, vs the busy-spin + VM
                // wedge of leaving CPU_OFF unmodeled.
                Ok(VcpuEmulation::CpuOff) => {
                    band_powered_off(&band_guard, true);
                    self.handle_offline(&mut hvf_vcpu);
                    band_powered_off(&band_guard, false);
                    self.vcpu_list.set_parked(hvf_vcpuid, false);
                }
                // The guest suspended the whole system (PSCI SYSTEM_SUSPEND). Park exactly as
                // for CPU_OFF, but wake on the host's `SystemWake` instead of a guest CPU_ON —
                // a system-suspended guest has no other vCPU left to issue one.
                Ok(VcpuEmulation::SystemSuspend { entry, context_id }) => {
                    self.handle_system_suspend(&mut hvf_vcpu, &wfe_receiver, entry, context_id);
                    self.vcpu_list.set_parked(hvf_vcpuid, false);
                }
                // Wait for an external event.
                Ok(VcpuEmulation::WaitForEvent) => {
                    // Parked around the wait, not just "quiet": the host-sleep bracket needs
                    // to tell a guest that has finished entering s2idle (every vCPU in WFx)
                    // from one still executing, and a busy vCPU takes no vmexits either.
                    self.vcpu_list.set_parked(hvf_vcpuid, true);
                    self.wait_for_event(hvf_vcpuid, &wfe_receiver, None, &mut hvf_vcpu);
                    self.vcpu_list.set_parked(hvf_vcpuid, false);
                    heartbeat.observed_block();
                }
                Ok(VcpuEmulation::WaitForEventExpired) => wfi_latency::record_expired(),
                Ok(VcpuEmulation::WaitForEventTimeout(timeout)) => {
                    self.vcpu_list.set_parked(hvf_vcpuid, true);
                    self.wait_for_event(hvf_vcpuid, &wfe_receiver, Some(timeout), &mut hvf_vcpu);
                    self.vcpu_list.set_parked(hvf_vcpuid, false);
                    heartbeat.observed_block();
                }
                // The guest asked to reboot (PSCI SYSTEM_RESET). libkrun is single-shot, so we
                // still tear the worker down, and the VMM picks an exit code the supervisor can
                // tell apart from a clean power-off (`DEFAULT_RESET_EXIT_CODE`).
                Ok(VcpuEmulation::Reset) => {
                    self.exit(VcpuResponse::Reset);
                    break;
                }
                // The guest halted / powered off (PSCI SYSTEM_OFF).
                Ok(VcpuEmulation::Stopped) => {
                    self.exit(VcpuResponse::Exited(FC_EXIT_CODE_OK));
                    break;
                }
                // Emulation errors lead to vCPU exit.
                Err(_) => {
                    self.exit(VcpuResponse::Exited(FC_EXIT_CODE_GENERIC_ERROR));
                    break;
                }
            }
        }
    }

    /// Park until woken by a device IRQ (`receiver`), the optional vtimer
    /// `timeout`, or an out-of-band [`VcpuEvent::Pause`]. Watching the pause
    /// channel here too is load-bearing: an idle vCPU blocks in this recv (not
    /// in HVF), so `vcpu_request_exit` can't break it out — without this arm a
    /// pause request would hang forever.
    fn wait_for_event(
        &mut self,
        hvf_vcpuid: u64,
        receiver: &Receiver<u32>,
        timeout: Option<Duration>,
        hvf_vcpu: &mut HvfVcpu,
    ) {
        if !self.vcpu_list.should_wait(hvf_vcpuid) {
            wfi_latency::record_no_wait();
            return;
        }
        // Which arm won matters beyond the pause check: a park cut short by an IRQ is early on
        // purpose, and counting it as punctual would report a healthy timer for a broken one.
        let measure = wfi_latency::enabled();
        let started = measure.then(Instant::now);
        let mut event = None;
        let wake = if let Some(timeout) = timeout {
            select! {
                recv(receiver) -> r => { r.expect("WFE channel closed unexpectedly"); Wake::Irq }
                recv(self.event_receiver) -> ev => { event = Some(ev); Wake::Pause }
                recv(after(timeout)) -> _ => Wake::Deadline,
            }
        } else {
            select! {
                recv(receiver) -> r => { r.expect("WFE channel closed unexpectedly"); Wake::Irq }
                recv(self.event_receiver) -> ev => { event = Some(ev); Wake::Pause }
            }
        };
        if let (Some(timeout), Some(started)) = (timeout, started) {
            wfi_latency::record(wake, timeout, started.elapsed());
        }
        // Taken off the channel, so it is this site's to service: nothing else will see it.
        if let Some(ev) = event {
            self.service(hvf_vcpu, ParkSite::WfxWait, ev);
        }
    }

    /// Wait for this secondary vCPU's first PSCI CPU_ON entry. Like [`Self::handle_offline`],
    /// the wait must service out-of-band Pause/Snapshot events: a live pause or an M9 suspend
    /// can arrive while the guest has not yet — or will never (`maxcpus=`, early-boot suspend)
    /// — onlined this vCPU. A bare `recv` here deadlocked the whole VM: `pause`/
    /// `snapshot_vcpus` wait for every vCPU's response while the event loop holds the vmm
    /// lock, and this vCPU never saw the event, so Resume could not even be processed.
    /// Returns `None` when the channels drop (process teardown).
    ///
    /// A never-onlined vCPU snapshotted here saves its reset-default register file; restore
    /// fidelity for not-currently-online vCPUs is the documented task #41 limitation (see
    /// `handle_offline`) — this wait only guarantees the save side completes.
    fn wait_for_boot_entry(&mut self, hvf_vcpu: &mut HvfVcpu) -> Option<u64> {
        // A vCPU the guest has not onlined yet (maxcpus=, or a suspend before SMP bring-up)
        // executes nothing, so it counts as parked — otherwise `all_parked` could never be
        // true on such a guest and the host-sleep bracket would always take its backstop.
        self.vcpu_list.set_parked(hvf_vcpu.id(), true);
        // Clones so the select does not borrow `self` across the pause_and_park/handle_snapshot
        // calls (same shape as handle_offline).
        let boot = self.boot_receiver.clone().unwrap();
        let events = self.event_receiver.clone();
        loop {
            let mut sel = Select::new();
            let boot_idx = sel.recv(&boot);
            let evt_idx = sel.recv(&events);
            let op = sel.select();
            let picked = op.index();
            if picked == boot_idx {
                return op.recv(&boot).ok();
            }
            debug_assert_eq!(picked, evt_idx);
            if self.service(hvf_vcpu, ParkSite::BootEntry, op.recv(&events)) == Serviced::Closed {
                return None; // channel dropped: process tearing down
            }
        }
    }

    /// The guest offlined this vCPU (PSCI CPU_OFF). Park the thread cleanly — blocked in a channel
    /// `recv`, consuming no host CPU or wakeups — until the guest re-onlines it, then re-arm the
    /// vCPU for a fresh secondary entry and return to the run loop. This is the whole point of
    /// modeling CPU_OFF: leaving it unmodeled makes the guest busy-spin in `cpu_die` (the VMM hit
    /// ~546% CPU) and wedge.
    ///
    /// Re-online reuses the DURABLE secondary boot channel (`boot_receiver`): the same channel that
    /// delivers the initial CPU_ON entry at boot delivers every subsequent re-online entry, sent by
    /// cpu0's `CpuOn` handler (`boot_senders`). We select on it AND the event channel so an M9
    /// snapshot `Pause`/`Snapshot` arriving while offlined is still serviced (otherwise `pause_vcpus`
    /// would hang waiting for this vCPU). `set_initial_state` (via `reonline`) runs here, on the
    /// vCPU's own thread, because HVF register access is thread-bound.
    ///
    /// A vCPU with no boot channel (cpu0 — Linux never offlines the boot CPU) parks on events only,
    /// with no re-online path; parking still beats spinning in the pathological case.
    ///
    /// KNOWN LIMITATION (snapshot + offline, task #41): the guest-visible online state lives in
    /// `VcpuList` and is not part of the M9 snapshot. If a snapshot is taken while a vCPU is
    /// offline-parked here, the restored worker resumes that vCPU's saved register file (PC just
    /// past its CPU_OFF HVC) rather than re-parking it, so the offline/online bookkeeping diverges:
    /// a later re-online of that CPU fails to bring it up (the guest's bounded CPU-bringup wait
    /// times out — no VMM wedge). Full fidelity needs the online state snapshotted and offlined
    /// vCPUs routed back into this park on restore.
    fn handle_offline(&mut self, hvf_vcpu: &mut HvfVcpu) {
        let hvf_vcpuid = hvf_vcpu.id();
        debug!("vCPU {hvf_vcpuid} parked (offlined via PSCI CPU_OFF)");
        self.vcpu_list.set_parked(hvf_vcpuid, true);
        hvf_vcpu.set_power(VcpuPower::Offline);
        // Clones so the select does not borrow `self` across the pause_and_park/handle_snapshot calls.
        let boot = self.boot_receiver.clone();
        let events = self.event_receiver.clone();
        loop {
            let mut sel = Select::new();
            let boot_idx = boot.as_ref().map(|r| sel.recv(r));
            let evt_idx = sel.recv(&events);
            let op = sel.select();
            let picked = op.index();
            if Some(picked) == boot_idx {
                let entry = match op.recv(boot.as_ref().unwrap()) {
                    Ok(entry) => entry,
                    Err(_) => return, // channel dropped: process tearing down
                };
                hvf_vcpu
                    .reonline(self.ipa_size, entry, self.fdt_addr)
                    .unwrap_or_else(|e| panic!("re-online of vCPU {hvf_vcpuid} failed: {e:?}"));
                hvf_vcpu.set_power(VcpuPower::Running);
                debug!("vCPU {hvf_vcpuid} re-onlined (PSCI CPU_ON) at entry 0x{entry:x}");
                return;
            }
            debug_assert_eq!(picked, evt_idx);
            // A snapshot Pause/Snapshot while offlined is serviced, then this keeps parking.
            if self.service(hvf_vcpu, ParkSite::Offline, op.recv(&events)) == Serviced::Closed {
                return; // channel dropped: process tearing down
            }
        }
    }

    /// The guest asked firmware to suspend the whole system (PSCI `SYSTEM_SUSPEND`). Park this
    /// vCPU — the last one still running — until the host sends [`VcpuEvent::SystemWake`], then
    /// re-arm it at the resume entry point the guest handed us and return to the run loop.
    ///
    /// Two things wake it: the host's explicit [`VcpuEvent::SystemWake`], and the `KEY_WAKEUP`
    /// GPIO, whose device wakes this vCPU through [`VcpuList::wake_system_suspended`] before it
    /// raises the line. The line itself cannot: on the in-kernel GIC an SPI is injected inside
    /// HVF and never reaches this thread, which is parked outside `hv_vcpu_run`. A wake that
    /// arrives before the park is waiting is held for it, so none is lost to the order.
    ///
    /// The re-arm is the CPU_ON reset shape ([`HvfVcpu::reonline`]): entry is a PHYSICAL address
    /// with the MMU and caches off, which is exactly the contract arm64's `cpu_resume` expects
    /// (it runs `init_kernel_el` → `__cpu_setup` → `__enable_mmu` before touching anything).
    /// `context_id` goes in X0 per the PSCI spec even though `cpu_resume` immediately zeroes it.
    ///
    /// Pause/Snapshot arriving while system-suspended are serviced in place, as in
    /// [`Self::handle_offline`], so the M9 bracket never hangs waiting for this vCPU.
    fn handle_system_suspend(
        &mut self,
        hvf_vcpu: &mut HvfVcpu,
        wfe_receiver: &Receiver<u32>,
        entry: u64,
        context_id: u64,
    ) {
        let hvf_vcpuid = hvf_vcpu.id();
        debug!("vCPU {hvf_vcpuid} parked (PSCI SYSTEM_SUSPEND), resume entry 0x{entry:x}");
        self.vcpu_list.set_parked(hvf_vcpuid, true);
        self.vcpu_list.set_system_suspended(hvf_vcpuid);
        hvf_vcpu.set_power(VcpuPower::SystemSuspended { entry, context_id });
        // Clone so the select does not borrow `self` across pause_and_park/handle_snapshot.
        let events = self.event_receiver.clone();
        loop {
            // Mark this vCPU waiting so a wake arrives over the wfe channel: it is parked in a
            // `recv`, not in `hv_vcpu_run`, so the `hv_vcpus_exit` kick a running vCPU gets
            // would reach nobody. False means a wake (or, on the userspace GIC, an IRQ) beat us
            // here, so resume immediately.
            let wake = if !self.vcpu_list.should_wait_system_suspended(hvf_vcpuid) {
                true
            } else {
                select! {
                    recv(wfe_receiver) -> r => {
                        r.expect("WFE channel closed unexpectedly");
                        true
                    }
                    recv(events) -> ev => match self.service(hvf_vcpu, ParkSite::SystemSuspended, ev) {
                        Serviced::SystemWake => true,
                        Serviced::Closed => return, // channel dropped: tearing down
                        Serviced::Continue | Serviced::Resumed => false,
                    },
                }
            };
            if !wake {
                continue;
            }
            hvf_vcpu
                .resume_from_system_suspend(self.ipa_size, entry, self.fdt_addr, context_id)
                .unwrap_or_else(|e| {
                    panic!("system-suspend resume of vCPU {hvf_vcpuid} failed: {e:?}")
                });
            self.vcpu_list.end_system_suspend(hvf_vcpuid);
            hvf_vcpu.set_power(VcpuPower::Running);
            info!("vCPU {hvf_vcpuid} resumed from PSCI SYSTEM_SUSPEND at 0x{entry:x}");
            return;
        }
    }

    /// Act on an event that reached this vCPU at `site`, as [`event_action`] says. Every place the
    /// thread waits for events hands them here, so what each site does with each event is written
    /// once, in a table that can be checked without a vCPU.
    fn service(
        &mut self,
        hvf_vcpu: &mut HvfVcpu,
        site: ParkSite,
        ev: result::Result<VcpuEvent, RecvError>,
    ) -> Serviced {
        match (event_action(site, &ev), ev) {
            (EventAction::Pause, _) => {
                self.pause_and_park(hvf_vcpu);
                Serviced::Continue
            }
            (EventAction::SnapshotAndPark, Ok(VcpuEvent::Snapshot(reply))) => {
                self.save_and_reply(hvf_vcpu, reply);
                self.park_until_resume(hvf_vcpu);
                Serviced::Continue
            }
            (EventAction::Snapshot, Ok(VcpuEvent::Snapshot(reply))) => {
                self.save_and_reply(hvf_vcpu, reply);
                Serviced::Continue
            }
            (EventAction::Resume, Ok(VcpuEvent::Resume(paused_ticks))) => {
                hvf_vcpu
                    .advance_vtimer_offset(paused_ticks)
                    .unwrap_or_else(|e| panic!("vCPU {} vtimer advance failed: {e:?}", self.id));
                self.response_sender
                    .send(VcpuResponse::Resumed)
                    .expect("failed to send Resumed status");
                Serviced::Resumed
            }
            (EventAction::SystemWake, _) => Serviced::SystemWake,
            (EventAction::Closed, _) => Serviced::Closed,
            (EventAction::Ignore, _) => Serviced::Continue,
            (action, _) => unreachable!("{action:?} for an event it does not describe"),
        }
    }

    /// Snapshot this vCPU (M9): save its full architectural state on this thread and send it
    /// back. Runs where a `Snapshot` is serviced, a clean boundary between `hv_vcpu_run` calls, so
    /// the captured register file is consistent.
    fn save_and_reply(&mut self, hvf_vcpu: &mut HvfVcpu, reply: Sender<Box<VcpuState>>) {
        // Test aid (LIMINA_TEST_FAIL_VCPU_SAVE=<vcpu id>): fail this vCPU's save, as a host that
        // refuses one of the reads would.
        let injected = std::env::var("LIMINA_TEST_FAIL_VCPU_SAVE")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            == Some(hvf_vcpu.id());
        let saved = if injected {
            Err(hvf::Error::VcpuSnapshot)
        } else {
            hvf_vcpu.save_state()
        };
        match saved {
            Ok(state) => {
                // If the collector is gone the whole snapshot is being aborted; just park.
                let _ = reply.send(Box::new(state));
            }
            Err(e) => {
                error!("vCPU {} snapshot save failed: {e}", hvf_vcpu.id());
                // Dropping `reply` without sending signals the collector that this vCPU failed.
            }
        }
    }

    /// Block until `Resume` (or the process tears down), servicing what arrives meanwhile as
    /// [`ParkSite::Parked`].
    fn park_until_resume(&mut self, hvf_vcpu: &mut HvfVcpu) {
        loop {
            let ev = self.event_receiver.recv();
            match self.service(hvf_vcpu, ParkSite::Parked, ev) {
                Serviced::Resumed | Serviced::Closed => return,
                Serviced::Continue | Serviced::SystemWake => {}
            }
        }
    }

    fn wait_for_resume(&mut self) {}

    /// Freeze this vCPU in response to a `Pause` event and block until `Resume`,
    /// which carries the paused tick count. Advancing the vtimer offset by it
    /// keeps the guest's CNTVCT continuous so armed timers don't fire en masse
    /// to catch up the gap. The coordinator computes the tick count once for the
    /// whole VM, so multi-vCPU offsets stay in lockstep.
    fn pause_and_park(&mut self, hvf_vcpu: &mut HvfVcpu) {
        self.response_sender
            .send(VcpuResponse::Paused)
            .expect("failed to send Paused status");
        self.park_until_resume(hvf_vcpu);
    }

    fn exit(&mut self, response: VcpuResponse) {
        self.response_sender
            .send(response)
            .expect("failed to send exit status");

        if let Err(e) = self.exit_evt.write(1) {
            error!("Failed signaling vcpu exit event: {e}");
        }
    }
}

impl Drop for Vcpu {
    fn drop(&mut self) {
        let _ = self.reset_thread_local_data();
    }
}

/// Where a vCPU thread is when an event reaches it. Every place the thread waits for one is here,
/// and each hands what it takes off the channel to [`Vcpu::service`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParkSite {
    /// The top of the run loop, between two guest runs.
    RunLoop,
    /// Blocked in a WFx wait ([`Vcpu::wait_for_event`]).
    WfxWait,
    /// A secondary waiting for its first `CPU_ON`.
    BootEntry,
    /// Offlined by PSCI `CPU_OFF`.
    Offline,
    /// Parked in PSCI `SYSTEM_SUSPEND`.
    SystemSuspended,
    /// Paused or snapshotted, until `Resume`.
    Parked,
}

impl ParkSite {
    #[cfg(test)]
    const ALL: [ParkSite; 6] = [
        ParkSite::RunLoop,
        ParkSite::WfxWait,
        ParkSite::BootEntry,
        ParkSite::Offline,
        ParkSite::SystemSuspended,
        ParkSite::Parked,
    ];
}

/// What a park site does with an event ([`event_action`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EventAction {
    /// Report `Paused` and park until `Resume`.
    Pause,
    /// Save this vCPU's state, send it back, and park until `Resume`.
    SnapshotAndPark,
    /// Save this vCPU's state and send it back. The vCPU is already parked.
    Snapshot,
    /// Leave the park: advance the vtimer by the paused ticks and report `Resumed`.
    Resume,
    /// Leave PSCI `SYSTEM_SUSPEND`.
    SystemWake,
    /// Nothing to do: a stale event, or one this site has no use for.
    Ignore,
    /// The channel is gone: the process is tearing down.
    Closed,
}

/// What [`Vcpu::service`] tells the site it was called from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Serviced {
    Continue,
    Resumed,
    SystemWake,
    Closed,
}

/// What `site` does with `ev`. The whole contract between the coordinator and a vCPU thread's
/// waits, in one place: [`Vmm::pause`](crate::Vmm) and `snapshot_vcpus` each wait for every
/// vCPU's answer while holding the VMM lock, so an event a site drops hangs or fails them.
fn event_action(site: ParkSite, ev: &result::Result<VcpuEvent, RecvError>) -> EventAction {
    use EventAction as A;
    use ParkSite as P;
    let Ok(ev) = ev else {
        return A::Closed;
    };
    match (ev, site) {
        // Already parked: the coordinator does not pause a paused VM.
        (VcpuEvent::Pause, P::Parked) => A::Ignore,
        (VcpuEvent::Pause, _) => A::Pause,
        // Already parked: answer, and stay parked for the one `Resume` that is coming. Ignored
        // here, a snapshot of a paused VM failed the moment its reply channel dropped.
        (VcpuEvent::Snapshot(_), P::Parked) => A::Snapshot,
        // Every other site, a WFx wait included: that one once treated a `Snapshot` as an IRQ
        // wake, dropping it and its reply channel with it, which fails `snapshot_vcpus` at once.
        (VcpuEvent::Snapshot(_), _) => A::SnapshotAndPark,
        (VcpuEvent::Resume(_), P::Parked) => A::Resume,
        // A stale resume with no pause.
        (VcpuEvent::Resume(_), _) => A::Ignore,
        (VcpuEvent::SystemWake, P::SystemSuspended) => A::SystemWake,
        // A system-wake for a vCPU that is not system-suspended.
        (VcpuEvent::SystemWake, _) => A::Ignore,
    }
}

#[derive(Debug)]
/// List of events that the Vcpu can receive.
pub enum VcpuEvent {
    /// Pause the Vcpu.
    Pause,
    /// Resume the Vcpu, advancing its vtimer offset by this many host ticks
    /// (the wall-clock time the VM spent paused). The coordinator sends the
    /// same value to every vCPU so their counters stay synchronized.
    Resume(u64),
    /// Snapshot this vCPU's full architectural state and send it back over the channel, then
    /// park (as for `Pause`) until `Resume`. The save runs on the vCPU's own thread because HVF
    /// binds register access there. Used by the M9 snapshot path.
    Snapshot(Sender<Box<VcpuState>>),
    /// Wake a vCPU parked in PSCI `SYSTEM_SUSPEND` (suspend-to-RAM). Delivered to the one vCPU
    /// that issued the call; it re-arms itself at the guest's recorded resume entry point and
    /// returns to the run loop. Harmless (ignored) for a vCPU that is not system-suspended.
    SystemWake,
}

#[derive(Debug, Eq, PartialEq)]
/// List of responses that the Vcpu reports.
pub enum VcpuResponse {
    /// Vcpu is paused.
    Paused,
    /// Vcpu is resumed.
    Resumed,
    /// Vcpu is stopped.
    Exited(u8),
    /// The guest asked for a reset.
    Reset,
}

/// Wrapper over Vcpu that hides the underlying interactions with the Vcpu thread.
pub struct VcpuHandle {
    event_sender: Sender<VcpuEvent>,
    response_receiver: Receiver<VcpuResponse>,
    hvf_id: u64,
}

impl VcpuHandle {
    pub fn new(
        event_sender: Sender<VcpuEvent>,
        response_receiver: Receiver<VcpuResponse>,
        hvf_id: u64,
        _vcpu_thread: thread::JoinHandle<()>,
    ) -> Self {
        Self {
            event_sender,
            response_receiver,
            hvf_id,
        }
    }

    /// HVF-assigned vCPU id, reported by the thread at boot. Used to break the
    /// vCPU out of HVF (`vcpu_request_exit`) when pausing.
    pub fn hvf_id(&self) -> u64 {
        self.hvf_id
    }

    pub fn send_event(&self, event: VcpuEvent) -> Result<()> {
        self.event_sender
            .send(event)
            .map_err(|_| Error::VcpuChannelClosed)
    }

    pub fn response_receiver(&self) -> &Receiver<VcpuResponse> {
        &self.response_receiver
    }
}

enum VcpuEmulation {
    Handled,
    Interrupted,
    Reset,
    Stopped,
    /// The guest offlined this vCPU (PSCI CPU_OFF) — park it until re-online.
    CpuOff,
    /// The guest asked firmware to suspend the whole system (PSCI `SYSTEM_SUSPEND`) — park this
    /// vCPU until the host wakes it, then re-arm at `entry`.
    SystemSuspend {
        entry: u64,
        context_id: u64,
    },
    WaitForEvent,
    WaitForEventExpired,
    WaitForEventTimeout(Duration),
}

/// Tell the band this vCPU is parked powered off, or running again (see
/// [`vcpu_sched::BandGuard::powered_off`]).
fn band_powered_off(guard: &Option<vcpu_sched::BandGuard>, off: bool) {
    if let Some(guard) = guard {
        guard.powered_off(off);
    }
}

#[cfg(test)]
mod tests {
    #[cfg(target_arch = "x86_64")]
    use crossbeam_channel::RecvTimeoutError;
    use std::sync::{Arc, LazyLock, Mutex, MutexGuard};
    #[cfg(target_arch = "x86_64")]
    use std::time::Duration;

    use super::*;
    use crate::vmm::macos::vm_map;
    use arch::aarch64::layout::DRAM_MEM_START_EFI;
    use devices::legacy::VcpuList;
    use std::collections::HashSet;
    use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

    /// The tests don't run the vCPUs, so any IPA size that HVF supports will do.
    const TEST_IPA_SIZE: u32 = 36;

    /// The coordinator's side of every park site, event by event. `Vmm::pause` and
    /// `snapshot_vcpus` each wait on every vCPU's answer with the VMM lock held, so a site that
    /// drops a `Pause` or a `Snapshot` hangs or fails them, and one that parks twice for one
    /// request needs a `Resume` nobody sends.
    #[test]
    fn every_park_site_answers_the_coordinator() {
        let snapshot = || Ok(VcpuEvent::Snapshot(unbounded().0));
        for site in ParkSite::ALL {
            let parked = site == ParkSite::Parked;
            assert_eq!(
                event_action(site, &snapshot()),
                if parked {
                    EventAction::Snapshot
                } else {
                    EventAction::SnapshotAndPark
                },
                "a Snapshot at {site:?} must be saved and answered, and park only a running vCPU"
            );
            assert_eq!(
                event_action(site, &Ok(VcpuEvent::Pause)),
                if parked {
                    EventAction::Ignore
                } else {
                    EventAction::Pause
                },
                "a Pause at {site:?}"
            );
            assert_eq!(
                event_action(site, &Ok(VcpuEvent::Resume(7))),
                if parked {
                    EventAction::Resume
                } else {
                    EventAction::Ignore
                },
                "a Resume at {site:?}"
            );
            assert_eq!(
                event_action(site, &Ok(VcpuEvent::SystemWake)),
                if site == ParkSite::SystemSuspended {
                    EventAction::SystemWake
                } else {
                    EventAction::Ignore
                },
                "a SystemWake at {site:?}"
            );
            assert_eq!(
                event_action(site, &Err(RecvError)),
                EventAction::Closed,
                "a closed channel at {site:?}"
            );
        }
    }

    // Auxiliary function being used throughout the tests.
    // Does NOT create a real HVF VM — Vcpu::new_aarch64 and most vcpu methods
    // work without one, keeping tests free from the one-VM-per-process limit.
    fn setup_vcpu(mem_size: usize) -> (Vcpu, GuestMemoryMmap) {
        let gm = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), mem_size)]).unwrap();
        let exit_evt = EventFd::new(utils::eventfd::EFD_NONBLOCK).unwrap();
        let vcpu_list = Arc::new(VcpuList::new(1));
        let vcpu = Vcpu::new_aarch64(
            1,
            TEST_IPA_SIZE,
            GuestAddress(0),
            None,
            exit_evt,
            vcpu_list,
            false,
        )
        .unwrap();
        (vcpu, gm)
    }

    #[test]
    fn test_set_mmio_bus() {
        let (mut vcpu, _) = setup_vcpu(0x1000);
        assert!(vcpu.mmio_bus.is_none());
        vcpu.set_mmio_bus(devices::Bus::new());
        assert!(vcpu.mmio_bus.is_some());
    }

    /// HVF has one VM per process, and Vm doesn't destroy it, so the tests that need one share it.
    fn test_vm() -> MutexGuard<'static, Vm> {
        static VM: LazyLock<Mutex<Vm>> = LazyLock::new(|| {
            Mutex::new(
                Vm::new(&mut arch::ArchMemoryInfo::default(), false, None)
                    .expect("Cannot create new vm"),
            )
        });
        VM.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn test_vm_memory_init() {
        let mut vm = test_vm();

        // Use a realistic guest physical address; hv_vm_map rejects GPA 0.
        let gm = GuestMemoryMmap::from_ranges(&[(
            GuestAddress(DRAM_MEM_START_EFI),
            0x20_0000, // 2 MB
        )])
        .unwrap();
        vm.memory_init(&gm).expect("memory_init failed");
    }

    #[test]
    fn test_configure_vcpu() {
        // configure_aarch64 only sets fdt_addr — no HVF VM needed.
        let mem_info = arch::ArchMemoryInfo::default();

        // Try it for when vcpu id is 0.
        let vcpu_list = Arc::new(VcpuList::new(1));
        let mut vcpu = Vcpu::new_aarch64(
            0,
            TEST_IPA_SIZE,
            GuestAddress(0),
            None,
            EventFd::new(utils::eventfd::EFD_NONBLOCK).unwrap(),
            vcpu_list,
            false,
        )
        .unwrap();
        assert!(vcpu.configure_aarch64(&mem_info).is_ok());

        // Try it for when vcpu id is NOT 0.
        let vcpu_list = Arc::new(VcpuList::new(2));
        let mut vcpu = Vcpu::new_aarch64(
            1,
            TEST_IPA_SIZE,
            GuestAddress(0),
            None,
            EventFd::new(utils::eventfd::EFD_NONBLOCK).unwrap(),
            vcpu_list,
            false,
        )
        .unwrap();
        assert!(vcpu.configure_aarch64(&mem_info).is_ok());
    }

    #[test]
    fn test_vcpu_tls() {
        let (mut vcpu, _) = setup_vcpu(0x1000);

        // Reset should fail before TLS is initialized.
        assert!(vcpu.reset_thread_local_data().is_err());

        // Initialize vcpu TLS.
        vcpu.init_thread_local_data().unwrap();

        // Reset vcpu TLS.
        assert!(vcpu.reset_thread_local_data().is_ok());

        // Second reset should return error.
        assert!(vcpu.reset_thread_local_data().is_err());
    }

    #[test]
    fn test_invalid_tls() {
        let (mut vcpu, _) = setup_vcpu(0x1000);
        // Initialize vcpu TLS.
        vcpu.init_thread_local_data().unwrap();
        // Trying to initialize non-empty TLS should error.
        vcpu.init_thread_local_data().unwrap_err();
    }

    const MIB: u64 = 1 << 20;

    fn page_size() -> u64 {
        // SAFETY: sysconf() has no preconditions.
        unsafe { libc::sysconf(libc::_SC_PAGESIZE) as u64 }
    }

    fn ram_memory(start: u64, len: u64) -> (GuestMemoryMmap, Range<u64>) {
        let gm = GuestMemoryMmap::from_ranges(&[(GuestAddress(start), len as usize)]).unwrap();
        (gm, start..start + len)
    }

    fn host_addr(gm: &GuestMemoryMmap, guest_addr: u64) -> u64 {
        gm.get_host_address(GuestAddress(guest_addr)).unwrap() as u64
    }

    /// Writes `byte` to the first byte of each page in `range`.
    fn touch(gm: &GuestMemoryMmap, range: Range<u64>, byte: u8) {
        for addr in range.step_by(page_size() as usize) {
            gm.write_obj(byte, GuestAddress(addr)).unwrap();
        }
    }

    /// Whether the first byte of each page in `range` is `byte`.
    fn reads(gm: &GuestMemoryMmap, range: Range<u64>, byte: u8) -> bool {
        range
            .step_by(page_size() as usize)
            .all(|addr| gm.read_obj::<u8>(GuestAddress(addr)).unwrap() == byte)
    }

    /// Checks that the blocks in `range` are map entries of their own that have no pages, neither
    /// mapped nor in their VM object. An object is judged by its pages and not by its id, because
    /// XNU may give the id of an object that it has just freed to the next new one.
    fn assert_blocks_are_empty(gm: &GuestMemoryMmap, range: Range<u64>) {
        for block in range.step_by(RECLAIM_BLOCK_SIZE as usize) {
            let entry = vm_map::entry(host_addr(gm, block));
            assert_eq!(entry.start, host_addr(gm, block), "block {block:#x}");
            assert_eq!(entry.size, RECLAIM_BLOCK_SIZE, "block {block:#x}");
            assert_eq!(entry.resident, 0, "block {block:#x}");
            assert_eq!(entry.object_resident, 0, "block {block:#x}");
        }
    }

    #[test]
    fn test_map_fresh_blocks_gives_each_block_an_object() {
        let (gm, ram) = ram_memory(DRAM_MEM_START_EFI, 16 * MIB);
        map_guest_ram_in_blocks(&gm, ram.clone()).unwrap();
        touch(&gm, ram.clone(), 1);

        let mut objects = HashSet::new();
        for block in ram.clone().step_by(RECLAIM_BLOCK_SIZE as usize) {
            let entry = vm_map::entry(host_addr(&gm, block));
            assert_eq!(entry.start, host_addr(&gm, block), "block {block:#x}");
            assert_eq!(entry.size, RECLAIM_BLOCK_SIZE, "block {block:#x}");
            assert_eq!(entry.offset, 0, "block {block:#x}");
            assert!(objects.insert(entry.object_id), "block {block:#x}");
        }
        assert!(reads(&gm, ram, 1));
    }

    #[test]
    fn test_map_guest_ram_in_blocks_leaves_other_regions_alone() {
        let ram = DRAM_MEM_START_EFI..DRAM_MEM_START_EFI + 8 * MIB;
        let gm = GuestMemoryMmap::from_ranges(&[
            (GuestAddress(0), 4 * MIB as usize),
            (GuestAddress(ram.start), (ram.end - ram.start) as usize),
        ])
        .unwrap();
        map_guest_ram_in_blocks(&gm, ram.clone()).unwrap();

        assert_eq!(vm_map::entry(host_addr(&gm, 0)).size, 4 * MIB);
        for block in ram.step_by(RECLAIM_BLOCK_SIZE as usize) {
            let entry = vm_map::entry(host_addr(&gm, block));
            assert_eq!(entry.size, RECLAIM_BLOCK_SIZE, "block {block:#x}");
        }
    }

    #[test]
    fn test_map_fresh_blocks_follows_guest_physical_blocks() {
        // RAM that starts and ends in the middle of a block has a shorter first and last block.
        let start = DRAM_MEM_START_EFI + MIB;
        let (gm, ram) = ram_memory(start, 6 * MIB);
        map_guest_ram_in_blocks(&gm, ram.clone()).unwrap();
        touch(&gm, ram, 1);

        let entries: Vec<_> = [start, start + MIB, start + 3 * MIB, start + 5 * MIB]
            .into_iter()
            .map(|addr| {
                let entry = vm_map::entry(host_addr(&gm, addr));
                (entry.start, entry.size)
            })
            .collect();
        assert_eq!(
            entries,
            [
                (host_addr(&gm, start), MIB),
                (host_addr(&gm, start + MIB), 2 * MIB),
                (host_addr(&gm, start + 3 * MIB), 2 * MIB),
                (host_addr(&gm, start + 5 * MIB), MIB),
            ]
        );
    }

    #[test]
    fn test_map_fresh_blocks_frees_the_pages_of_whole_blocks() {
        let (gm, ram) = ram_memory(DRAM_MEM_START_EFI, 16 * MIB);
        map_guest_ram_in_blocks(&gm, ram.clone()).unwrap();
        touch(&gm, ram.clone(), 1);
        let run = ram.start + 2 * MIB..ram.start + 8 * MIB;

        // SAFETY: the run is within the memory, and its contents aren't needed.
        unsafe {
            map_fresh_blocks(
                host_addr(&gm, run.start) as *mut u8,
                run.start,
                run.end - run.start,
            )
        }
        .unwrap();

        assert_blocks_are_empty(&gm, run.clone());
        assert!(reads(&gm, run.clone(), 0));
        assert!(reads(&gm, ram.start..run.start, 1));
        assert!(reads(&gm, run.end..ram.end, 1));
        // The blocks around the run still have their pages, and all of them are mapped.
        for block in ram.step_by(RECLAIM_BLOCK_SIZE as usize) {
            let entry = vm_map::entry(host_addr(&gm, block));
            assert!(entry.object_resident <= entry.resident, "block {block:#x}");
        }
    }

    #[test]
    fn test_reclaim_memory_replaces_whole_blocks_and_maps_them_back() {
        let mut vm = test_vm();
        // Where no other test maps memory into the same VM.
        let (gm, ram) = ram_memory(DRAM_MEM_START_EFI + (1 << 30), 16 * MIB);
        map_guest_ram_in_blocks(&gm, ram.clone()).unwrap();
        vm.memory_init(&gm).unwrap();
        touch(&gm, ram.clone(), 1);
        let run = ram.start + 2 * MIB..ram.start + 8 * MIB;

        assert!(
            vm.reclaim_memory(&gm, run.start, run.end - run.start)
                .unwrap()
        );

        assert_blocks_are_empty(&gm, run.clone());
        assert!(reads(&gm, run.clone(), 0));
        assert!(reads(&gm, ram.start..run.start, 1));
        assert!(reads(&gm, run.end..ram.end, 1));
        // The run is mapped into the guest again, so unmapping it works.
        vm.hvf_vm
            .unmap_memory(run.start, run.end - run.start)
            .unwrap();
    }

    #[test]
    fn test_reclaim_memory_refuses_what_is_not_whole_blocks() {
        let mut vm = test_vm();
        let (gm, ram) = ram_memory(DRAM_MEM_START_EFI + (2 << 30), 16 * MIB);
        map_guest_ram_in_blocks(&gm, ram.clone()).unwrap();
        vm.memory_init(&gm).unwrap();
        touch(&gm, ram.clone(), 1);
        let objects = || -> Vec<_> {
            ram.clone()
                .step_by(RECLAIM_BLOCK_SIZE as usize)
                .map(|block| {
                    let entry = vm_map::entry(host_addr(&gm, block));
                    (entry.start, entry.size, entry.object_id, entry.resident)
                })
                .collect()
        };
        let before = objects();

        // Nothing, less than a block, a part of a block, a block that starts in the middle of
        // one, and a run that ends in the middle of one.
        for (addr, len) in [
            (ram.start + 2 * MIB, 0),
            (ram.start + 2 * MIB, MIB),
            (ram.start + 2 * MIB, RECLAIM_BLOCK_SIZE - page_size()),
            (ram.start + 3 * MIB, RECLAIM_BLOCK_SIZE),
            (ram.start + 2 * MIB, 3 * MIB),
            (ram.start + 2 * MIB, 6 * MIB + page_size()),
        ] {
            assert!(
                !vm.reclaim_memory(&gm, addr, len).unwrap(),
                "guest {addr:#x}, len {len:#x}"
            );
        }

        // Nothing was replaced, and the hypervisor mapping wasn't touched either.
        assert_eq!(objects(), before);
        assert!(reads(&gm, ram.clone(), 1));
        vm.hvf_vm
            .unmap_memory(ram.start, ram.end - ram.start)
            .unwrap();
    }

    /// The reason why the memory that the balloon replaces has to be mapped in blocks: XNU keeps
    /// the pages of the part of a VM object that is replaced while the rest of the object is
    /// still mapped. If this test fails, XNU has changed and the blocks may not be needed.
    #[test]
    fn test_xnu_keeps_the_pages_of_a_partly_replaced_mapping() {
        let (gm, ram) = ram_memory(DRAM_MEM_START_EFI, 16 * MIB);
        let replaced = ram.end - 4 * MIB..ram.end;
        touch(&gm, replaced.clone(), 1);

        // Replace the range with fresh memory in one mmap(), as for a free page report.
        // SAFETY: the range is within the mapping of the memory, whose contents aren't needed.
        let ret = unsafe {
            libc::mmap(
                host_addr(&gm, replaced.start) as *mut libc::c_void,
                (replaced.end - replaced.start) as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_FIXED | libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        assert_ne!(ret, libc::MAP_FAILED);

        let kept = vm_map::entry(host_addr(&gm, ram.start));
        assert_eq!(kept.start, host_addr(&gm, ram.start));
        assert_eq!(kept.size, 12 * MIB);
        assert_eq!(kept.offset, 0);
        assert_ne!(kept.object_id, 0);
        assert_eq!(kept.resident, 0);
        let orphans = u64::from(kept.object_resident) * page_size();
        assert!(
            orphans >= 2 * MIB,
            "only {orphans} bytes of the replaced range are still in the object"
        );
    }

    #[cfg(target_arch = "x86_64")]
    // Sends an event to a vcpu and expects a particular response.
    fn queue_event_expect_response(handle: &VcpuHandle, event: VcpuEvent, response: VcpuResponse) {
        handle
            .send_event(event)
            .expect("failed to send event to vcpu");
        assert_eq!(
            handle
                .response_receiver()
                .recv_timeout(Duration::from_millis(100))
                .expect("did not receive event response from vcpu"),
            response
        );
    }

    #[cfg(target_arch = "x86_64")]
    // Sends an event to a vcpu and expects no response.
    fn queue_event_expect_timeout(handle: &VcpuHandle, event: VcpuEvent) {
        handle
            .send_event(event)
            .expect("failed to send event to vcpu");
        assert_eq!(
            handle
                .response_receiver()
                .recv_timeout(Duration::from_millis(100)),
            Err(RecvTimeoutError::Timeout)
        );
    }
}
