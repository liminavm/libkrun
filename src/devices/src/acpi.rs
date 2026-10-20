// SPDX-License-Identifier: Apache-2.0

//! limina: ACPI tables describing an aarch64 machine, for a guest booted through a firmware.
//!
//! The tables describe the same machine as the device tree from `fdt::create_fdt`, which the
//! firmware keeps reading for its own drivers. arm64 Linux uses one description or the other,
//! never both, so a firmware that installs these tables withholds the device tree from the OS.
//! The firmware finds the tables through the `libkrun,acpi-tables` node, RSDP first.

use std::collections::HashMap;
use std::fmt::Debug;

use acpi_tables::aml::{
    And, Arg, BufferData, CreateDWordField, Device, Else, Equal, If, Interrupt, Memory32Fixed,
    Method, Name, Notify, Or, Package, Path, ResourceTemplate, Return, Scope, Uuid,
};
use acpi_tables::fadt::{FADTBuilder, Flags};
use acpi_tables::madt::{
    EnabledStatus, GicVersion, Gicc, Gicd, Gicr, LocalInterruptController, MADT, Trigger,
};
use acpi_tables::pptt::{PPTT, ProcessorNode};
use acpi_tables::rsdp::Rsdp;
use acpi_tables::sdt::Sdt;
use acpi_tables::xsdt::XSDT;
use acpi_tables::{Aml, AmlSink};
use arch::aarch64::layout::{
    ACPI_SIZE, ACPI_START, GTIMER_HYP, GTIMER_PHYS, GTIMER_SEC, GTIMER_VIRT,
};
use vm_memory::{Bytes, GuestAddress, GuestMemoryBackend, GuestMemoryMmap};

use crate::DeviceType;
use crate::fdt::DeviceInfoForFDT;
use crate::legacy::gic::GICDevice;
use crate::legacy::{
    CppcLevels, IrqChip, REG_CPPC_DELIVERED, REG_CPPC_DESIRED, REG_CPPC_REFERENCE,
    VCPUFREQ_PER_CPU_OFFSET, VcpuPerfDomain,
};

const OEM_ID: [u8; 6] = *b"LIMINA";
const OEM_REVISION: u32 = 1;

/// Private peripheral interrupts are numbered from 16 in the GIC's interrupt space, which is
/// what ACPI GSIVs use.
const PPI_BASE: u32 = 16;

/// FADT `ARM_BOOT_ARCH`: PSCI is implemented, and its conduit is HVC rather than SMC.
const ARM_BOOT_ARCH_PSCI_COMPLIANT: u16 = 1 << 0;
#[cfg(target_os = "linux")]
const ARM_BOOT_ARCH_PSCI_USE_HVC: u16 = 1 << 1;

/// The PL061 lines the device tree's `gpio-keys` node names, which the VMM pulses from its
/// power, sleep and wake eventfds. Under ACPI they are GPIO-signalled events instead: the
/// controller's `_AEI` lists them and its `_Exx` methods notify the power and sleep buttons.
/// The restart line (5) has no ACPI button to map to.
const GPIO_POWER_LINE: u16 = 3;
const GPIO_SLEEP_LINE: u16 = 4;
const GPIO_WAKE_LINE: u16 = 6;
/// Button notification values: the button was pressed, or it woke the system.
const NOTIFY_BUTTON_PRESSED: u8 = 0x80;
const NOTIFY_BUTTON_WAKE: u8 = 0x02;

/// The TPM2 table: revision 4, a client platform, and the TIS (memory-mapped) start method.
const TPM2_REVISION: u8 = 4;
const TPM2_PLATFORM_CLIENT: u16 = 0;
const TPM2_START_METHOD_TIS: u32 = 6;

/// GTDT timer flags.
const GTDT_TIMER_ALWAYS_ON: u32 = 1 << 2;
const GTDT_REVISION: u8 = 3;
/// A GTDT field that names no memory-mapped counter.
const GTDT_NO_COUNTER_BLOCK: u64 = u64::MAX;

const SPCR_REVISION: u8 = 2;
const SPCR_INTERFACE_PL011: u8 = 3;
/// Generic Address Structure: system memory, 32-bit registers, dword access.
const GAS_SYSTEM_MEMORY: u8 = 0;
const GAS_ACCESS_DWORD: u8 = 3;
const SPCR_INTERRUPT_GIC: u8 = 1 << 3;
/// Keep whatever rate the UART is already programmed with.
const SPCR_BAUD_AS_IS: u8 = 0;

/// `_CPC` revision 3 (ACPI 6.5 §8.4.6.1): 23 entries, NumEntries and Revision included. Linux
/// reads as many elements as NumEntries says without checking the package's own count.
const CPC_REVISION: u32 = 3;
const CPC_ENTRIES: u32 = 23;
/// Generic Register Descriptor access sizes: dword and qword.
const GAS_ACCESS_QWORD: u8 = 4;
/// The platform-wide `_OSC` (ACPI 6.5 §6.2.11.2) and the capabilities it grants: CPPC, CPPC2,
/// and CPPC registers in system memory ("flexible address space"), without which arm64 Linux
/// refuses a `_CPC` whose registers are memory (`cppc_acpi.c`, `osc_cpc_flexible_adr_space_confirmed`).
const OSC_PLATFORM_UUID: &str = "0811B06E-4A27-44F9-8D60-3CBBC22E7B48";
const OSC_SB_CPC: u32 = 1 << 5;
const OSC_SB_CPCV2: u32 = 1 << 6;
const OSC_SB_CPC_FLEXIBLE_ADR_SPACE: u32 = 1 << 14;
/// `_OSC` status: the UUID is not one this method knows.
const OSC_UNRECOGNIZED_UUID: u32 = 1 << 2;
/// MADT GICC processor power efficiency classes: a little vCPU is the more efficient.
const EFFICIENCY_BIG: u8 = 1;
const EFFICIENCY_LITTLE: u8 = 0;

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    /// The machine's interrupt controller is not a GICv3, the only one these tables describe.
    UnsupportedGic(String),
    /// The tables do not fit in the ACPI window.
    TooLarge(usize),
    /// A device lies above 4 GiB, which its 32-bit memory descriptor cannot name.
    DeviceAbove4G(u64),
    /// Writing the tables to guest memory failed.
    Write,
}

pub type Result<T> = std::result::Result<T, Error>;

/// Writes the tables into the ACPI window when guest memory has one. Returns whether it did.
pub fn create_acpi_tables<T: DeviceInfoForFDT + Clone + Debug>(
    guest_mem: &GuestMemoryMmap,
    vcpu_mpidr: &[u64],
    device_info: &[(DeviceType, T)],
    gic_device: &IrqChip,
    spcr: bool,
    vcpu_perf: &[VcpuPerfDomain],
) -> Result<bool> {
    // The builders below key devices by `(type, name)`; registrations carry no names any
    // more, and nothing here reads them.
    let device_info: HashMap<(DeviceType, String), T> = device_info
        .iter()
        .enumerate()
        .map(|(index, (dtype, info))| ((*dtype, index.to_string()), info.clone()))
        .collect();
    let device_info = &device_info;
    if guest_mem.find_region(GuestAddress(ACPI_START)).is_none() {
        return Ok(false);
    }
    let gic = {
        let gic = gic_device.lock().unwrap();
        Gic {
            compatible: gic.fdt_compatibility(),
            properties: gic.device_properties(),
            maint_ppi: gic.fdt_maint_irq(),
        }
    };
    let blob = build_tables(ACPI_START, vcpu_mpidr, device_info, &gic, spcr, vcpu_perf)?;
    if blob.len() > ACPI_SIZE {
        return Err(Error::TooLarge(blob.len()));
    }
    guest_mem
        .write_slice(&blob, GuestAddress(ACPI_START))
        .map_err(|_| Error::Write)?;
    Ok(true)
}

struct Gic {
    compatible: String,
    /// `[distributor base, size, redistributors base, size]`.
    properties: Vec<u64>,
    maint_ppi: u32,
}

/// CPPC for a machine with little vCPUs: where the cpufreq device's per-vCPU windows start, and
/// each vCPU's levels. `None` for a uniform machine, which gets no energy model from CPPC
/// (`cppc_cpufreq` registers one only when the efficiency classes differ) and so has no use for
/// counters the guest would read on every tick.
struct Cppc {
    base: u64,
    levels: Vec<CppcLevels>,
}

impl Cppc {
    fn new<T: DeviceInfoForFDT>(
        device_info: &HashMap<(DeviceType, String), T>,
        vcpu_perf: &[VcpuPerfDomain],
    ) -> Option<Cppc> {
        let first = vcpu_perf.first()?.capacity;
        if vcpu_perf.iter().all(|p| p.capacity == first) {
            return None;
        }
        let base = device_info
            .iter()
            .find(|((t, _), _)| *t == DeviceType::CpuFreq)
            .map(|(_, info)| info.addr())?;
        Some(Cppc {
            base,
            levels: vcpu_perf.iter().map(VcpuPerfDomain::cppc_levels).collect(),
        })
    }

    /// The MADT efficiency class of each vCPU: big where its capacity is the highest.
    fn efficiency_classes(&self) -> Vec<u8> {
        let top = self.levels.iter().map(|l| l.highest).max().unwrap_or(0);
        self.levels
            .iter()
            .map(|l| match l.highest == top {
                true => EFFICIENCY_BIG,
                false => EFFICIENCY_LITTLE,
            })
            .collect()
    }
}

/// Lays the tables out from `base`: RSDP, XSDT, FADT, MADT, GTDT, PPTT, the SPCR when asked
/// for and there is a serial port, the TPM2 table when there is a TPM, then the DSDT, each
/// 8-byte aligned.
fn build_tables<T: DeviceInfoForFDT + Clone + Debug>(
    base: u64,
    vcpu_mpidr: &[u64],
    device_info: &HashMap<(DeviceType, String), T>,
    gic: &Gic,
    spcr: bool,
    vcpu_perf: &[VcpuPerfDomain],
) -> Result<Vec<u8>> {
    if gic.compatible != "arm,gic-v3" {
        return Err(Error::UnsupportedGic(gic.compatible.clone()));
    }
    let cppc = Cppc::new(device_info, vcpu_perf);
    let classes = cppc.as_ref().map(Cppc::efficiency_classes);
    let mut tables = vec![
        build_madt(
            vcpu_mpidr,
            &gic.properties,
            gic.maint_ppi,
            classes.as_deref(),
        ),
        build_gtdt(),
        build_pptt(vcpu_mpidr.len()),
    ];
    let uart = device_info
        .iter()
        .find(|((t, _), _)| *t == DeviceType::Serial)
        .map(|(_, info)| info);
    if let (true, Some(uart)) = (spcr, uart) {
        tables.push(build_spcr(uart.addr(), uart.irq()));
    }
    if device_info.keys().any(|(t, _)| *t == DeviceType::Tpm) {
        tables.push(build_tpm2());
    }
    let dsdt = build_dsdt(vcpu_mpidr.len(), device_info, cppc.as_ref())?;

    let rsdp_len = aml_bytes(&Rsdp::new(OEM_ID, 0)).len();
    let xsdt_len = build_xsdt(&vec![0; tables.len() + 1]).len();
    let fadt_len = build_fadt(0).len();

    let xsdt_addr = base + align8(rsdp_len);
    let fadt_addr = xsdt_addr + align8(xsdt_len);
    let mut entries = vec![fadt_addr];
    let mut next = fadt_addr + align8(fadt_len);
    for table in &tables {
        entries.push(next);
        next += align8(table.len());
    }
    let dsdt_addr = next;

    let mut layout = vec![
        (base, aml_bytes(&Rsdp::new(OEM_ID, xsdt_addr))),
        (xsdt_addr, build_xsdt(&entries)),
        (fadt_addr, build_fadt(dsdt_addr)),
    ];
    layout.extend(entries[1..].iter().copied().zip(tables));
    layout.push((dsdt_addr, dsdt));

    let mut blob = Vec::new();
    for (addr, table) in layout {
        blob.resize((addr - base) as usize, 0);
        blob.extend_from_slice(&table);
    }
    Ok(blob)
}

fn aml_bytes(aml: &dyn Aml) -> Vec<u8> {
    let mut bytes = Vec::new();
    aml.to_aml_bytes(&mut bytes);
    bytes
}

fn align8(len: usize) -> u64 {
    len.next_multiple_of(8) as u64
}

fn build_xsdt(entries: &[u64]) -> Vec<u8> {
    let mut xsdt = XSDT::new(OEM_ID, *b"LIMNXSDT", OEM_REVISION);
    for &entry in entries {
        xsdt.add_entry(entry);
    }
    let mut bytes = Vec::new();
    xsdt.to_aml_bytes(&mut bytes);
    bytes
}

fn build_fadt(dsdt_addr: u64) -> Vec<u8> {
    let mut builder = FADTBuilder::new(OEM_ID, *b"LIMNFACP", OEM_REVISION)
        .dsdt_64(dsdt_addr)
        .flag(Flags::HwReducedAcpi);
    #[cfg(target_os = "linux")]
    let arm_boot_arch = ARM_BOOT_ARCH_PSCI_COMPLIANT | ARM_BOOT_ARCH_PSCI_USE_HVC;
    #[cfg(not(target_os = "linux"))]
    let arm_boot_arch = ARM_BOOT_ARCH_PSCI_COMPLIANT;
    builder.arm_boot_arch = arm_boot_arch.into();
    let mut bytes = Vec::new();
    builder.finalize().to_aml_bytes(&mut bytes);
    bytes
}

fn build_madt(
    vcpu_mpidr: &[u64],
    gic_properties: &[u64],
    maint_ppi: u32,
    efficiency_classes: Option<&[u8]>,
) -> Vec<u8> {
    let mut madt = MADT::new(
        OEM_ID,
        *b"LIMNAPIC",
        OEM_REVISION,
        LocalInterruptController::Address(0),
    );
    for (index, &mpidr) in vcpu_mpidr.iter().enumerate() {
        madt.add_structure(
            Gicc::new(EnabledStatus::Enabled)
                .cpu_interface_number(index as u32)
                .acpi_processor_uid(index as u32)
                .mpidr(mpidr & 0xFF_00FF_FFFF)
                .maintenance_interrupt(PPI_BASE + maint_ppi, Trigger::Level)
                .power_efficiency_class(
                    efficiency_classes
                        .and_then(|c| c.get(index).copied())
                        .unwrap_or(0),
                ),
        );
    }
    madt.add_structure(Gicd::new(0, gic_properties[0], GicVersion::GICv3));
    madt.add_structure(Gicr::new(gic_properties[2], gic_properties[3] as u32));
    let mut bytes = Vec::new();
    madt.to_aml_bytes(&mut bytes);
    bytes
}

/// The architected timers, with the interrupts the device tree's `arm,armv8-timer` node names,
/// in the same roles: secure EL1, non-secure EL1, virtual EL1, EL2.
fn build_gtdt() -> Vec<u8> {
    let timer = |ppi: u32| [PPI_BASE + ppi, GTDT_TIMER_ALWAYS_ON];
    let mut gtdt = Sdt::new(
        *b"GTDT",
        36,
        GTDT_REVISION,
        OEM_ID,
        *b"LIMNGTDT",
        OEM_REVISION,
    );
    gtdt.append(GTDT_NO_COUNTER_BLOCK);
    gtdt.append(0u32);
    for ppi in [GTIMER_SEC, GTIMER_HYP, GTIMER_VIRT, GTIMER_PHYS] {
        gtdt.append(timer(ppi));
    }
    gtdt.append(GTDT_NO_COUNTER_BLOCK);
    // No platform timers; the offset is unused when the count is zero.
    gtdt.append([0u32, 0u32]);
    // The virtual EL2 timer (revision 3) is not provided.
    gtdt.append([0u32, 0u32]);
    gtdt.update_checksum();
    gtdt.as_slice().to_vec()
}

/// The serial console. arm64 Linux makes the SPCR's UART its preferred console, and unlike the
/// device tree's `stdout-path` its only one: `/dev/console` leaves the display, so it is opt-in.
fn build_spcr(base: u64, gsiv: u32) -> Vec<u8> {
    let mut spcr = Sdt::new(
        *b"SPCR",
        36,
        SPCR_REVISION,
        OEM_ID,
        *b"LIMNSPCR",
        OEM_REVISION,
    );
    spcr.append(SPCR_INTERFACE_PL011);
    spcr.append([0u8; 3]);
    spcr.append([GAS_SYSTEM_MEMORY, 32, 0, GAS_ACCESS_DWORD]);
    spcr.append(base);
    spcr.append(SPCR_INTERRUPT_GIC);
    // No PC-AT IRQ.
    spcr.append(0u8);
    spcr.append(gsiv);
    spcr.append(SPCR_BAUD_AS_IS);
    // No parity, one stop bit, no flow control, VT100.
    spcr.append([0u8, 1, 0, 0]);
    // Language, then "not a PCI device": device and vendor IDs 0xFFFF, the rest zero.
    spcr.append(0u8);
    spcr.append([0xFFFFu16, 0xFFFF]);
    spcr.append([0u8; 3]);
    spcr.append(0u32);
    spcr.append(0u8);
    spcr.append(0u32);
    spcr.update_checksum();
    spcr.as_slice().to_vec()
}

/// The TPM's TIS registers are memory-mapped (start method 6) and it has no CRB control area.
/// Linux's `tpm_tis` refuses an `MSFT0101` device without this table.
fn build_tpm2() -> Vec<u8> {
    let mut tpm2 = Sdt::new(
        *b"TPM2",
        36,
        TPM2_REVISION,
        OEM_ID,
        *b"LIMNTPM2",
        OEM_REVISION,
    );
    tpm2.append(TPM2_PLATFORM_CLIENT);
    tpm2.append(0u16);
    tpm2.append(0u64);
    tpm2.append(TPM2_START_METHOD_TIS);
    tpm2.update_checksum();
    tpm2.as_slice().to_vec()
}

/// One package holding every vCPU. Without a PPTT, arm64 Linux cannot work out the CPU
/// topology under ACPI and its cacheinfo and topology sysfs setup fail.
fn build_pptt(vcpus: usize) -> Vec<u8> {
    let mut pptt = PPTT::new(OEM_ID, *b"LIMNPPTT", OEM_REVISION);
    let package = pptt.add_processor(ProcessorNode::new(None, 0).physical());
    for index in 0..vcpus {
        pptt.add_processor(
            ProcessorNode::new(Some(&package), index as u32)
                .valid()
                .leaf(),
        );
    }
    aml_bytes(&pptt)
}

/// The vCPUs as processor devices, then the platform devices. arm64 Linux registers a CPU's
/// device (`/sys/devices/system/cpu/cpuN`) only for a processor device whose `_UID` matches a
/// MADT GICC's processor UID; without them it boots with no CPU devices, so the topology and
/// cacheinfo sysfs setup fails and anything reading it (lscpu, qemu-ga's vCPU calls) breaks.
fn build_dsdt<T: DeviceInfoForFDT + Clone + Debug>(
    vcpus: usize,
    device_info: &HashMap<(DeviceType, String), T>,
    cppc: Option<&Cppc>,
) -> Result<Vec<u8>> {
    let mut devices: Vec<_> = device_info
        .iter()
        .map(|((device_type, _), info)| (*device_type, info))
        .collect();
    devices.sort_by_key(|(_, info)| info.addr());

    let mut body = Vec::new();
    if cppc.is_some() {
        platform_osc(&mut body);
    }
    for index in 0..vcpus {
        let hid = Name::new(Path::new("_HID"), &"ACPI0007");
        let uid = Name::new(Path::new("_UID"), &(index as u32));
        let cpc = cppc.and_then(|c| {
            let levels = c.levels.get(index)?;
            Some(CpcPackage::new(
                c.base + index as u64 * VCPUFREQ_PER_CPU_OFFSET,
                levels,
            ))
        });
        let cpc = cpc.as_ref().map(|p| Name::new(Path::new("_CPC"), p));
        let mut children: Vec<&dyn Aml> = vec![&hid, &uid];
        if let Some(cpc) = &cpc {
            children.push(cpc);
        }
        Device::new(Path::new(&format!("C{index:03X}")), children).to_aml_bytes(&mut body);
    }
    let pwrb_hid = Name::new(Path::new("_HID"), &"PNP0C0C");
    let slpb_hid = Name::new(Path::new("_HID"), &"PNP0C0E");
    let button_uid = Name::new(Path::new("_UID"), &0u32);

    let gpio_events = GpioEvents::new();
    let mut virtio_uid = 0u32;
    for (device_type, info) in devices {
        let battery;
        let mut extra: Vec<&dyn Aml> = Vec::new();
        let mut irq = Some(info.irq());
        let (name, hid, uid) = match device_type {
            DeviceType::Virtio(virtio_type) => {
                virtio_uid += 1;
                let name = format!("VR{:02X}", virtio_uid - 1);
                #[cfg(not(feature = "tee"))]
                if virtio_type == crate::virtio::TYPE_I2C {
                    battery = SbsBattery::on(&name);
                    extra.push(&battery);
                }
                #[cfg(feature = "tee")]
                let _ = virtio_type;
                (name, "LNRO0005", virtio_uid - 1)
            }
            DeviceType::Serial => ("COM0".to_string(), "ARMH0011", 0),
            DeviceType::Xhci => ("USB0".to_string(), "PNP0D10", 0),
            DeviceType::Gpio => {
                Device::new(Path::new("PWRB"), vec![&pwrb_hid, &button_uid])
                    .to_aml_bytes(&mut body);
                Device::new(Path::new("SLPB"), vec![&slpb_hid, &button_uid])
                    .to_aml_bytes(&mut body);
                extra = gpio_events.children();
                ("GPO0".to_string(), "ARMH0061", 0)
            }
            // No interrupt: tpm_tis polls, as it does for the device-tree node.
            DeviceType::Tpm => {
                irq = None;
                ("TPM0".to_string(), "MSFT0101", 0)
            }
            // The cpufreq device is not a device here: its registers are what the processors'
            // `_CPC`s name. The PL031 has no ACPI binding; the OS reaches the clock through the
            // firmware's GetTime.
            _ => continue,
        };
        body.extend(mmio_device(&name, hid, uid, info, irq, &extra)?);
    }

    let mut dsdt = Sdt::new(*b"DSDT", 36, 2, OEM_ID, *b"LIMNDSDT", OEM_REVISION);
    dsdt.append_slice(&Scope::raw(Path::new("\\_SB_"), body));
    Ok(dsdt.as_slice().to_vec())
}

/// A Generic Register Descriptor (ACPI 6.5 §6.4.3.7) for a register in system memory, as a
/// buffer: the form a `_CPC` register entry takes. Written out rather than through
/// `acpi_tables::aml::Register`, whose descriptor length is wrong (0x12 for 0x0C).
fn memory_register(addr: u64, access: u8) -> BufferData {
    // Access sizes count from 1 = byte, so a dword is 32 bits and a qword 64.
    let bits = 8u8 << (access - 1);
    let mut bytes = vec![0x82, 0x0c, 0x00, GAS_SYSTEM_MEMORY, bits, 0, access];
    bytes.extend_from_slice(&addr.to_le_bytes());
    bytes.extend_from_slice(&[0x79, 0x00]);
    BufferData::new(bytes)
}

/// A vCPU's `_CPC`: its fixed levels, and the desired level and feedback counters in its window
/// of the cpufreq device. Every register it does not name is an Integer 0, which Linux reads as
/// "not supported"; the counters are 64-bit and never wrap, so the wraparound time is 0 too.
struct CpcPackage {
    levels: CppcLevels,
    desired: BufferData,
    reference: BufferData,
    delivered: BufferData,
}

impl CpcPackage {
    fn new(window: u64, levels: &CppcLevels) -> Self {
        CpcPackage {
            levels: *levels,
            desired: memory_register(window + REG_CPPC_DESIRED, GAS_ACCESS_DWORD),
            reference: memory_register(window + REG_CPPC_REFERENCE, GAS_ACCESS_QWORD),
            delivered: memory_register(window + REG_CPPC_DELIVERED, GAS_ACCESS_QWORD),
        }
    }
}

impl Aml for CpcPackage {
    fn to_aml_bytes(&self, sink: &mut dyn AmlSink) {
        let l = &self.levels;
        let unsupported = 0u32;
        // In `_CPC` order (ACPI 6.5 Table 8.31), which Linux indexes as `enum cppc_regs`.
        let entries: [&dyn Aml; CPC_ENTRIES as usize] = [
            &CPC_ENTRIES,
            &CPC_REVISION,
            &l.highest,
            &l.nominal,
            &l.lowest_nonlinear,
            &l.lowest,
            &unsupported, // guaranteed performance
            &self.desired,
            &unsupported, // minimum performance
            &unsupported, // maximum performance
            &unsupported, // performance reduction tolerance
            &unsupported, // time window
            &unsupported, // counter wraparound time
            &self.reference,
            &self.delivered,
            &unsupported, // performance limited
            &unsupported, // CPPC enable
            &unsupported, // autonomous selection
            &unsupported, // autonomous activity window
            &unsupported, // energy performance preference
            &l.nominal,   // reference performance: the reference counter counts at nominal
            &l.lowest_mhz,
            &l.nominal_mhz,
        ];
        Package::new(entries.to_vec()).to_aml_bytes(sink);
    }
}

/// `\_SB._OSC`: for the platform-wide UUID, of what the OS asks it grants only CPPC with its
/// registers in system memory; any other UUID it says it does not know. It never sets an error
/// bit for the platform UUID, which Linux 6.19 would take as a failed negotiation.
fn platform_osc(sink: &mut dyn AmlSink) {
    let (sts, cap) = (Path::new("STS0"), Path::new("CAP0"));
    let (arg0, arg3) = (Arg(0), Arg(3));
    let (sts_at, cap_at) = (0u8, 4u8);
    let create_sts = CreateDWordField::new(&sts, &arg3, &sts_at);
    let create_cap = CreateDWordField::new(&cap, &arg3, &cap_at);
    let uuid = Uuid::new(OSC_PLATFORM_UUID);
    let mask = OSC_SB_CPC | OSC_SB_CPCV2 | OSC_SB_CPC_FLEXIBLE_ADR_SPACE;
    let grant = And::new(&cap, &cap, &mask);
    let refuse = Or::new(&sts, &sts, &OSC_UNRECOGNIZED_UUID);
    let is_platform = Equal::new(&arg0, &uuid);
    let if_platform = If::new(&is_platform, vec![&grant]);
    let otherwise = Else::new(vec![&refuse]);
    let ret = Return::new(&arg3);
    Method::new(
        Path::new("_OSC"),
        4,
        false,
        vec![&create_sts, &create_cap, &if_platform, &otherwise, &ret],
    )
    .to_aml_bytes(sink);
}

/// One MMIO window and, if the device has one, an edge-triggered SPI: HVF's in-kernel GIC only
/// pulses SPIs, which is why the device tree declares them edge-triggered too.
fn mmio_device<T: DeviceInfoForFDT>(
    name: &str,
    hid: &'static str,
    uid: u32,
    info: &T,
    irq: Option<u32>,
    extra: &[&dyn Aml],
) -> Result<Vec<u8>> {
    let base = u32::try_from(info.addr()).map_err(|_| Error::DeviceAbove4G(info.addr()))?;
    let mem = Memory32Fixed::new(true, base, info.length() as u32);
    let irq = irq.map(|irq| Interrupt::new(true, true, false, false, irq));
    let mut descriptors: Vec<&dyn Aml> = vec![&mem];
    if let Some(irq) = &irq {
        descriptors.push(irq);
    }
    let resources = ResourceTemplate::new(descriptors);
    let hid = Name::new(Path::new("_HID"), &hid);
    let uid = Name::new(Path::new("_UID"), &uid);
    let crs = Name::new(Path::new("_CRS"), &resources);
    // Every device's DMA is the host reading guest memory, which is cache-coherent. Without
    // `_CCA`, arm64 Linux gives the device the dummy DMA ops and every mapping fails.
    let cca = Name::new(Path::new("_CCA"), &1u8);
    let mut children: Vec<&dyn Aml> = vec![&hid, &uid, &crs, &cca];
    children.extend_from_slice(extra);
    let mut bytes = Vec::new();
    Device::new(Path::new(name), children).to_aml_bytes(&mut bytes);
    Ok(bytes)
}

/// The PL061's `_AEI` and its event methods: the power and sleep lines press the buttons, and
/// the wake line, marked wake-capable so Linux arms its interrupt for wake during s2idle, tells
/// the sleep button it woke the system (a wake, not a press).
struct GpioEvents {
    aei: Name,
    methods: [EventMethod; 3],
}

impl GpioEvents {
    fn new() -> Self {
        let pins = [
            GpioInt::edge(GPIO_POWER_LINE, false),
            GpioInt::edge(GPIO_SLEEP_LINE, false),
            GpioInt::edge(GPIO_WAKE_LINE, true),
        ];
        let resources: Vec<&dyn Aml> = pins.iter().map(|pin| pin as &dyn Aml).collect();
        GpioEvents {
            aei: Name::new(Path::new("_AEI"), &ResourceTemplate::new(resources)),
            methods: [
                EventMethod::new(GPIO_POWER_LINE, "\\_SB_.PWRB", NOTIFY_BUTTON_PRESSED),
                EventMethod::new(GPIO_SLEEP_LINE, "\\_SB_.SLPB", NOTIFY_BUTTON_PRESSED),
                EventMethod::new(GPIO_WAKE_LINE, "\\_SB_.SLPB", NOTIFY_BUTTON_WAKE),
            ],
        }
    }

    fn children(&self) -> Vec<&dyn Aml> {
        let mut children: Vec<&dyn Aml> = vec![&self.aei];
        children.extend(self.methods.iter().map(|m| m as &dyn Aml));
        children
    }
}

/// The SBS smart battery on the virtio-i2c adapter, which the device tree declares as the
/// adapter's `sbs,sbs-battery` child. virtio-i2c gives its adapter the transport's ACPI node, so
/// Linux enumerates I2C clients whose I2cSerialBus resource names that node; PRP0001 and the
/// `compatible` property let the stock sbs-battery driver match it by its device-tree table.
#[cfg(not(feature = "tee"))]
struct SbsBattery {
    hid: Name,
    crs: Name,
    dsd: Name,
}

#[cfg(not(feature = "tee"))]
impl SbsBattery {
    /// `_DSD`'s device-properties UUID.
    const DEVICE_PROPERTIES: &'static str = "daffd814-6eba-4d8c-8a91-bc9bbf4aa301";

    fn on(adapter: &str) -> Self {
        let bus = I2cSerialBus {
            address: crate::virtio::i2c::SBS_BATTERY_ADDR,
            adapter: format!("\\_SB_.{adapter}"),
        };
        let compatible = Package::new(vec![&"compatible", &"sbs,sbs-battery"]);
        let properties = Package::new(vec![&compatible]);
        let uuid = Uuid::new(Self::DEVICE_PROPERTIES);
        SbsBattery {
            hid: Name::new(Path::new("_HID"), &"PRP0001"),
            crs: Name::new(Path::new("_CRS"), &ResourceTemplate::new(vec![&bus])),
            dsd: Name::new(Path::new("_DSD"), &Package::new(vec![&uuid, &properties])),
        }
    }
}

#[cfg(not(feature = "tee"))]
impl Aml for SbsBattery {
    fn to_aml_bytes(&self, sink: &mut dyn AmlSink) {
        Device::new(Path::new("BAT0"), vec![&self.hid, &self.crs, &self.dsd]).to_aml_bytes(sink);
    }
}

/// An I2cSerialBusV2 connection descriptor (ACPI 6.5, 6.4.3.8.2.1): a 7-bit, controller-initiated
/// client at `address` on the adapter whose ACPI path is `adapter`, at standard-mode speed.
#[cfg(not(feature = "tee"))]
struct I2cSerialBus {
    address: u16,
    adapter: String,
}

#[cfg(not(feature = "tee"))]
impl Aml for I2cSerialBus {
    fn to_aml_bytes(&self, sink: &mut dyn AmlSink) {
        const TYPE_DATA_LEN: u16 = 6;
        let source_len = self.adapter.len() as u16 + 1;
        sink.byte(0x8E);
        sink.word(15 + source_len);
        sink.byte(2); // revision
        sink.byte(0); // resource source index
        sink.byte(1); // I2C
        sink.byte(0x02); // consumer, controller-initiated
        sink.word(0); // 7-bit addressing
        sink.byte(1); // type-specific revision
        sink.word(TYPE_DATA_LEN);
        sink.dword(100_000);
        sink.word(self.address);
        sink.vec(self.adapter.as_bytes());
        sink.byte(0);
    }
}

/// `Method (_Exx) { Notify (<button>, <value>) }`, the handler ACPI runs for GPIO event line xx.
struct EventMethod {
    line: u16,
    button: Path,
    value: u8,
}

impl EventMethod {
    fn new(line: u16, button: &str, value: u8) -> Self {
        EventMethod {
            line,
            button: Path::new(button),
            value,
        }
    }
}

impl Aml for EventMethod {
    fn to_aml_bytes(&self, sink: &mut dyn AmlSink) {
        let notify = Notify::new(&self.button, &self.value);
        Method::new(
            Path::new(&format!("_E{:02X}", self.line)),
            0,
            false,
            vec![&notify],
        )
        .to_aml_bytes(sink);
    }
}

/// A GpioInt connection descriptor (ACPI 6.5, 6.4.3.8.1) for one edge-triggered, active-high
/// pin on `\_SB_.GPO0`.
struct GpioInt {
    pin: u16,
    wake: bool,
}

impl GpioInt {
    const SOURCE: &'static [u8] = b"\\_SB_.GPO0\0";
    const HEADER_LEN: u16 = 23;

    fn edge(pin: u16, wake: bool) -> Self {
        GpioInt { pin, wake }
    }
}

impl Aml for GpioInt {
    fn to_aml_bytes(&self, sink: &mut dyn AmlSink) {
        let pin_table = Self::HEADER_LEN;
        let source = pin_table + 2;
        let vendor = source + Self::SOURCE.len() as u16;
        // Edge-triggered, active high; exclusive, or exclusive and wake.
        let flags: u16 = 1 | if self.wake { 2 << 3 } else { 0 };
        sink.byte(0x8C);
        sink.word(vendor - 3);
        sink.byte(1); // revision
        sink.byte(0); // an interrupt connection
        sink.word(1); // consumer
        sink.word(flags);
        sink.byte(0); // default pull
        sink.word(0); // drive strength
        sink.word(0); // debounce
        sink.word(pin_table);
        sink.byte(0); // resource source index
        sink.word(source);
        sink.word(vendor);
        sink.word(0); // no vendor data
        sink.word(self.pin);
        sink.vec(Self::SOURCE);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug)]
    struct Info {
        addr: u64,
        irq: u32,
    }

    impl DeviceInfoForFDT for Info {
        fn addr(&self) -> u64 {
            self.addr
        }
        fn irq(&self) -> u32 {
            self.irq
        }
        fn length(&self) -> u64 {
            0x1000
        }
    }

    fn checksum_ok(table: &[u8]) -> bool {
        table.iter().fold(0u8, |sum, b| sum.wrapping_add(*b)) == 0
    }

    fn table_at(blob: &[u8], offset: usize) -> &[u8] {
        let len = u32::from_le_bytes(blob[offset + 4..offset + 8].try_into().unwrap()) as usize;
        &blob[offset..offset + len]
    }

    fn u64_at(bytes: &[u8], offset: usize) -> u64 {
        u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
    }

    #[test]
    fn madt_has_a_gicc_per_vcpu_then_gicd_and_gicr() {
        let madt = build_madt(
            &[0x8000_0000, 0x8000_0001],
            &[0x1000, 0x1_0000, 0x2000, 0x4_0000],
            9,
            None,
        );
        assert_eq!(&madt[..4], b"APIC");
        assert!(checksum_ok(&madt));
        let mut types = Vec::new();
        let mut offset = 44;
        while offset < madt.len() {
            types.push(madt[offset]);
            offset += madt[offset + 1] as usize;
        }
        assert_eq!(types, [0xb, 0xb, 0xc, 0xe]);
        // The second GICC's MPIDR, with the non-affinity bits cleared.
        assert_eq!(u64_at(&madt, 44 + 82 + 68), 1);
    }

    #[test]
    fn gtdt_names_the_device_tree_timer_interrupts() {
        let gtdt = build_gtdt();
        assert_eq!(&gtdt[..4], b"GTDT");
        assert_eq!(gtdt.len(), 104);
        assert!(checksum_ok(&gtdt));
        let gsiv = |offset: usize| u32::from_le_bytes(gtdt[offset..offset + 4].try_into().unwrap());
        assert_eq!(
            [gsiv(48), gsiv(56), gsiv(64), gsiv(72)],
            [
                16 + GTIMER_SEC,
                16 + GTIMER_HYP,
                16 + GTIMER_VIRT,
                16 + GTIMER_PHYS
            ]
        );
    }

    #[test]
    fn dsdt_describes_virtio_serial_and_xhci() {
        let mut devices = HashMap::new();
        devices.insert(
            (DeviceType::Virtio(2), "blk".into()),
            Info {
                addr: 0x0a00_2000,
                irq: 34,
            },
        );
        devices.insert(
            (DeviceType::Serial, "uart".into()),
            Info {
                addr: 0x0a00_1000,
                irq: 33,
            },
        );
        devices.insert(
            (DeviceType::Xhci, "usb".into()),
            Info {
                addr: 0x0a00_3000,
                irq: 35,
            },
        );
        devices.insert(
            (DeviceType::RTC, "rtc".into()),
            Info {
                addr: 0x0a00_4000,
                irq: 36,
            },
        );
        let dsdt = build_dsdt(2, &devices, None).unwrap();
        assert!(checksum_ok(&dsdt));
        for needle in [
            &b"ACPI0007"[..],
            b"C001",
            b"LNRO0005",
            b"ARMH0011",
            b"PNP0D10",
            b"_CCA",
        ] {
            assert!(dsdt.windows(needle.len()).any(|w| w == needle));
        }
        // The RTC has no ACPI binding and is left out.
        let irq36 = [0x89, 6, 0, 0x03, 1, 36, 0, 0, 0];
        assert!(!dsdt.windows(irq36.len()).any(|w| w == irq36));
    }

    /// arm64 Linux gives a device without `_CCA` the dummy DMA ops, whose every mapping fails:
    /// virtio-gpu's fbdev then cannot map its buffer and the guest has no console in the window.
    #[test]
    fn every_device_declares_coherent_dma() {
        let mut devices = HashMap::new();
        for (kind, name, addr) in [
            (
                DeviceType::Virtio(crate::virtio::TYPE_GPU),
                "gpu",
                0x0a00_2000,
            ),
            (DeviceType::Serial, "uart", 0x0a00_1000),
            (DeviceType::Xhci, "usb", 0x0a00_3000),
        ] {
            devices.insert((kind, name.into()), Info { addr, irq: 40 });
        }
        let dsdt = build_dsdt(1, &devices, None).unwrap();
        let cca = dsdt.windows(4).filter(|w| *w == b"_CCA").count();
        assert_eq!(cca, 3);
    }

    #[test]
    fn gpio_events_press_the_buttons_and_wake() {
        let mut devices = HashMap::new();
        devices.insert(
            (DeviceType::Gpio, "gpio".into()),
            Info {
                addr: 0x0a00_5000,
                irq: 37,
            },
        );
        let dsdt = build_dsdt(1, &devices, None).unwrap();
        assert!(checksum_ok(&dsdt));
        for needle in [
            &b"ARMH0061"[..],
            b"PNP0C0C",
            b"PNP0C0E",
            b"_AEI",
            b"_E03",
            b"_E04",
            b"_E06",
        ] {
            assert!(
                dsdt.windows(needle.len()).any(|w| w == needle),
                "{needle:?}"
            );
        }
    }

    #[test]
    fn the_i2c_adapter_carries_the_sbs_battery() {
        let mut devices = HashMap::new();
        devices.insert(
            (DeviceType::Virtio(crate::virtio::TYPE_I2C), "i2c".into()),
            Info {
                addr: 0x0a01_4000,
                irq: 48,
            },
        );
        let dsdt = build_dsdt(1, &devices, None).unwrap();
        assert!(checksum_ok(&dsdt));
        for needle in [
            &b"BAT0"[..],
            b"PRP0001",
            b"sbs,sbs-battery",
            b"\\_SB_.VR00\0",
        ] {
            assert!(
                dsdt.windows(needle.len()).any(|w| w == needle),
                "{needle:?}"
            );
        }
        let mut bus = Vec::new();
        I2cSerialBus {
            address: 0x0b,
            adapter: "\\_SB_.VR00".into(),
        }
        .to_aml_bytes(&mut bus);
        assert_eq!(bus.len(), 18 + 11);
        assert_eq!(u16::from_le_bytes([bus[1], bus[2]]) as usize, bus.len() - 3);
        assert_eq!(u16::from_le_bytes([bus[10], bus[11]]), 6);
        assert_eq!(u16::from_le_bytes([bus[16], bus[17]]), 0x0b);
    }

    #[test]
    fn gpio_int_descriptor_layout() {
        let mut bytes = Vec::new();
        GpioInt::edge(6, true).to_aml_bytes(&mut bytes);
        assert_eq!(bytes.len(), 36);
        assert_eq!(bytes[0], 0x8C);
        assert_eq!(u16::from_le_bytes([bytes[1], bytes[2]]), 33);
        // Edge-triggered, exclusive and wake.
        assert_eq!(u16::from_le_bytes([bytes[7], bytes[8]]), 0x11);
        // The pin, then the controller's path.
        assert_eq!(u16::from_le_bytes([bytes[23], bytes[24]]), 6);
        assert_eq!(&bytes[25..], b"\\_SB_.GPO0\0");
        let mut plain = Vec::new();
        GpioInt::edge(3, false).to_aml_bytes(&mut plain);
        assert_eq!(u16::from_le_bytes([plain[7], plain[8]]), 0x01);
    }

    #[test]
    fn rsdp_leads_to_every_table() {
        let gic = Gic {
            compatible: "arm,gic-v3".into(),
            properties: vec![0x1000, 0x1_0000, 0x2000, 0x4_0000],
            maint_ppi: 9,
        };
        let devices: HashMap<(DeviceType, String), Info> = HashMap::new();
        let base = 0x0408_0000;
        let blob = build_tables(base, &[0], &devices, &gic, false, &[]).unwrap();
        assert_eq!(&blob[..8], b"RSD PTR ");
        let xsdt = table_at(&blob, (u64_at(&blob, 24) - base) as usize);
        assert_eq!(&xsdt[..4], b"XSDT");
        let mut signatures = Vec::new();
        for entry in xsdt[36..].chunks(8) {
            let table = table_at(
                &blob,
                (u64::from_le_bytes(entry.try_into().unwrap()) - base) as usize,
            );
            assert!(checksum_ok(table));
            signatures.push(table[..4].to_vec());
            if &table[..4] == b"FACP" {
                let dsdt = table_at(&blob, (u64_at(table, 140) - base) as usize);
                assert_eq!(&dsdt[..4], b"DSDT");
                assert!(checksum_ok(dsdt));
            }
        }
        assert_eq!(signatures, [b"FACP", b"APIC", b"GTDT", b"PPTT"]);
    }

    fn signatures(blob: &[u8], base: u64) -> Vec<Vec<u8>> {
        let xsdt = table_at(blob, (u64_at(blob, 24) - base) as usize);
        xsdt[36..]
            .chunks(8)
            .map(|e| {
                table_at(
                    blob,
                    (u64::from_le_bytes(e.try_into().unwrap()) - base) as usize,
                )[..4]
                    .to_vec()
            })
            .collect()
    }

    #[test]
    fn the_spcr_is_written_only_when_asked_for_and_there_is_a_uart() {
        let gic = Gic {
            compatible: "arm,gic-v3".into(),
            properties: vec![0x1000, 0x1_0000, 0x2000, 0x4_0000],
            maint_ppi: 9,
        };
        let base = 0x0408_0000;
        let none: HashMap<(DeviceType, String), Info> = HashMap::new();
        let mut uart = HashMap::new();
        uart.insert(
            (DeviceType::Serial, "uart".into()),
            Info {
                addr: 0x0900_0000,
                irq: 33,
            },
        );
        let has_spcr = |devices: &HashMap<(DeviceType, String), Info>, spcr| {
            let blob = build_tables(base, &[0], devices, &gic, spcr, &[]).unwrap();
            signatures(&blob, base).contains(&b"SPCR".to_vec())
        };
        assert!(has_spcr(&uart, true));
        assert!(!has_spcr(&uart, false));
        assert!(!has_spcr(&none, true));
    }

    #[test]
    fn the_spcr_names_the_pl011_and_its_interrupt() {
        let spcr = build_spcr(0x0900_0000, 33);
        assert!(checksum_ok(&spcr));
        assert_eq!(&spcr[..4], b"SPCR");
        assert_eq!(spcr.len(), 80);
        assert_eq!(spcr[8], 2);
        assert_eq!(spcr[36], SPCR_INTERFACE_PL011);
        assert_eq!(spcr[40..44], [0, 32, 0, 3]);
        assert_eq!(u64_at(&spcr, 44), 0x0900_0000);
        assert_eq!(spcr[52], 1 << 3);
        assert_eq!(u32::from_le_bytes(spcr[54..58].try_into().unwrap()), 33);
        assert_eq!(spcr[60], 1);
        assert_eq!(spcr[64..68], [0xFF; 4]);
    }

    #[test]
    fn a_tpm_adds_its_table_and_a_device_without_an_interrupt() {
        let gic = Gic {
            compatible: "arm,gic-v3".into(),
            properties: vec![0x1000, 0x1_0000, 0x2000, 0x4_0000],
            maint_ppi: 9,
        };
        let mut devices = HashMap::new();
        devices.insert(
            (DeviceType::Tpm, "tpm".into()),
            Info {
                addr: 0x0a00_6000,
                irq: 0,
            },
        );
        let base = 0x0408_0000;
        let blob = build_tables(base, &[0], &devices, &gic, false, &[]).unwrap();
        let xsdt = table_at(&blob, (u64_at(&blob, 24) - base) as usize);
        let mut tpm2 = None;
        let mut dsdt = None;
        for entry in xsdt[36..].chunks(8) {
            let table = table_at(
                &blob,
                (u64::from_le_bytes(entry.try_into().unwrap()) - base) as usize,
            );
            assert!(checksum_ok(table));
            match &table[..4] {
                b"TPM2" => tpm2 = Some(table),
                b"FACP" => dsdt = Some(table_at(&blob, (u64_at(table, 140) - base) as usize)),
                _ => {}
            }
        }
        let tpm2 = tpm2.expect("no TPM2 table");
        assert_eq!(tpm2.len(), 52);
        assert_eq!(tpm2[8], 4);
        assert_eq!(u32::from_le_bytes(tpm2[48..52].try_into().unwrap()), 6);

        let dsdt = dsdt.unwrap();
        let at = dsdt.windows(8).position(|w| w == b"MSFT0101").unwrap();
        // The device's _CRS holds the memory window and no Extended Interrupt descriptor.
        let crs = dsdt[at..].windows(4).position(|w| w == b"_CRS").unwrap() + at;
        assert_eq!(dsdt[crs + 4], 0x11);
        // TPM0 is the last device, so the rest of the table is its _CRS.
        assert!(dsdt[crs..].contains(&0x86));
        assert!(!dsdt[crs..].contains(&0x89));
    }

    fn cpufreq_at(addr: u64) -> HashMap<(DeviceType, String), Info> {
        HashMap::from([(
            (DeviceType::CpuFreq, "cpufreq".to_string()),
            Info { addr, irq: 0 },
        )])
    }

    fn count(haystack: &[u8], needle: &[u8]) -> usize {
        haystack
            .windows(needle.len())
            .filter(|w| *w == needle)
            .count()
    }

    /// CPPC, and the `_OSC` arm64 Linux needs before it accepts memory registers in a `_CPC`,
    /// come only with little vCPUs: a uniform machine gets no energy model from them.
    #[test]
    fn cppc_is_described_only_for_a_machine_with_little_vcpus() {
        let devices = cpufreq_at(0x0a00_0000);
        for (little, cpcs) in [(0, 0), (1, 2)] {
            let cppc = Cppc::new(&devices, &VcpuPerfDomain::topology(2, little));
            let dsdt = build_dsdt(2, &devices, cppc.as_ref()).unwrap();
            assert_eq!(count(&dsdt, b"_CPC"), cpcs, "little={little}");
            assert_eq!(count(&dsdt, b"_OSC"), cpcs / 2, "little={little}");
        }
        assert!(Cppc::new(&cpufreq_at(0), &[]).is_none());
    }

    /// The little vCPU is the efficient one; the MADT says so in each GICC.
    #[test]
    fn the_madt_marks_little_vcpus_as_the_efficient_class() {
        let cppc = Cppc::new(&cpufreq_at(0x0a00_0000), &VcpuPerfDomain::topology(2, 1)).unwrap();
        let classes = cppc.efficiency_classes();
        assert_eq!(classes, [EFFICIENCY_BIG, EFFICIENCY_LITTLE]);
        let madt = build_madt(
            &[0x8000_0000, 0x8000_0001],
            &[0x1000, 0x1_0000, 0x2000, 0x4_0000],
            9,
            Some(&classes),
        );
        assert!(checksum_ok(&madt));
        assert_eq!([madt[44 + 76], madt[44 + 82 + 76]], [1, 0]);
    }

    /// A `_CPC` revision 3 package has 23 entries, and its registers name the vCPU's own window.
    #[test]
    fn a_cpc_names_its_vcpus_registers() {
        let levels = VcpuPerfDomain::topology(2, 1)[1].cppc_levels();
        let mut aml = Vec::new();
        CpcPackage::new(0x0a00_1000, &levels).to_aml_bytes(&mut aml);
        assert_eq!(aml[0], 0x12, "a package");
        let count_at = 1 + (aml[1] >> 6) as usize + 1;
        assert_eq!(aml[count_at], CPC_ENTRIES as u8);
        let addr = |reg: u64| (0x0a00_1000 + reg).to_le_bytes();
        // Linux masks a read with GENMASK(bit_width - 1, 0): a width past 64 shifts out of range.
        for (reg, bits, access) in [
            (REG_CPPC_DESIRED, 32, GAS_ACCESS_DWORD),
            (REG_CPPC_REFERENCE, 64, GAS_ACCESS_QWORD),
            (REG_CPPC_DELIVERED, 64, GAS_ACCESS_QWORD),
        ] {
            let mut gas = vec![0x82, 0x0c, 0x00, 0, bits, 0, access];
            gas.extend_from_slice(&addr(reg));
            assert_eq!(count(&aml, &gas), 1, "register {reg:#x}");
        }
    }
}
