// Copyright 2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Portions Copyright 2017 The Chromium OS Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the THIRD-PARTY file.

use std::fmt::Debug;
use std::{io, result};

use crate::DeviceType;
use crate::legacy::IrqChip;
use crate::legacy::gic::GICDevice;
use arch::aarch64::layout::{
    ACPI_SIZE, ACPI_START, BOOT_LOGO_START, EFI_VARS_SIZE, EFI_VARS_START, GTIMER_HYP, GTIMER_PHYS,
    GTIMER_SEC, GTIMER_VIRT,
};
use arch::{ArchMemoryInfo, InitrdConfig};
use rand::TryRng;
use rand::rngs::{SysError, SysRng};
use vm_fdt::{Error as FdtError, FdtWriter};
use vm_memory::{
    Address, Bytes, GuestAddress, GuestMemoryBackend, GuestMemoryError, GuestMemoryMmap,
};

// This is a value for uniquely identifying the FDT node declaring the interrupt controller.
const GIC_PHANDLE: u32 = 1;
// This is a value for uniquely identifying the FDT node containing the clock definition.
const CLOCK_PHANDLE: u32 = 2;
// This is a value for uniquely identifying the FDT node containing the gpio controller.
const GPIO_PHANDLE: u32 = 4;
/// Phandles for the CPU nodes, referenced from `/cpus/cpu-map`. Well clear of the handful of
/// small ids above so adding one there cannot collide with a vCPU.
const CPU_PHANDLE_BASE: u32 = 0x100;
// Read the documentation specified when appending the root node to the FDT.
const ADDRESS_CELLS: u32 = 0x2;
const SIZE_CELLS: u32 = 0x2;

// System restart
const KEY_RESTART: u32 = 0x198;
// Linux input code for the power key. systemd-logind maps KEY_POWER to HandlePowerKey
// (default: poweroff), so pulsing this line asks a stock guest to power off gracefully —
// the host-driven shutdown path (the shutdown eventfd).
const KEY_POWER: u32 = 116;
// Linux input code for the "sleep"/suspend key. systemd-logind maps KEY_SLEEP to its
// HandleSuspendKey action (default: suspend), so pulsing this line makes a stock guest
// enter suspend-to-idle with no guest agent (M9 freeze trigger, stock tier).
const KEY_SLEEP: u32 = 142;
// Linux input code for the wake key. Its gpio-keys node carries `wakeup-source`, so the guest
// arms this line's irq for wake (`enable_irq_wake`) during s2idle — pulsing it is what brings the
// guest OUT of suspend-to-idle (M9 restore: injected after reloading a quiesced snapshot).
const KEY_WAKEUP: u32 = 143;

// As per kvm tool and
// https://www.kernel.org/doc/Documentation/devicetree/bindings/interrupt-controller/arm%2Cgic.txt
// Look for "The 1st cell..."
const GIC_FDT_IRQ_TYPE_SPI: u32 = 0;
const GIC_FDT_IRQ_TYPE_PPI: u32 = 1;

// From https://elixir.bootlin.com/linux/v4.9.62/source/include/dt-bindings/interrupt-controller/irq.h#L17
const IRQ_TYPE_EDGE_RISING: u32 = 1;
const IRQ_TYPE_LEVEL_HI: u32 = 4;

/// Trait for devices to be added to the Flattened Device Tree.
pub trait DeviceInfoForFDT {
    /// Returns the address where this device will be loaded.
    fn addr(&self) -> u64;
    /// Returns the associated interrupt for this device.
    fn irq(&self) -> u32;
    /// Returns the amount of memory that needs to be reserved for this device.
    fn length(&self) -> u64;
}

/// Errors thrown while configuring the Flattened Device Tree for aarch64.
#[derive(Debug)]
pub enum Error {
    /// Creating FDT failed.
    CreateFDT(FdtError),
    /// Failure in calling syscall for terminating this FDT.
    FinishFDTReserveMap(io::Error),
    /// Failure in generating random bytes for FDT seeds.
    GenerateRandomSeed(SysError),
    /// Failure in writing FDT in memory.
    WriteFDTToMemory(GuestMemoryError),
}
type Result<T> = result::Result<T, Error>;

impl From<FdtError> for Error {
    fn from(item: FdtError) -> Self {
        Error::CreateFDT(item)
    }
}

/// Creates the flattened device tree for this aarch64 microVM.
#[allow(clippy::too_many_arguments)]
pub fn create_fdt<T: DeviceInfoForFDT + Clone + Debug>(
    guest_mem: &GuestMemoryMmap,
    arch_memory_info: &ArchMemoryInfo,
    vcpu_mpidr: Vec<u64>,
    cmdline: &str,
    device_info: &[(DeviceType, T)],
    gic_device: &IrqChip,
    initrd: &Option<InitrdConfig>,
    vcpu_capacities: &[u32],
    extra_bootargs: Option<&str>,
    boot_logo_len: Option<u64>,
    boot_menu: bool,
    boot_disc: bool,
) -> Result<Vec<u8>> {
    // Alocate stuff necessary for the holding the blob.
    let mut fdt = FdtWriter::new()?;

    // For an explanation why these nodes were introduced in the blob take a look at
    // https://github.com/torvalds/linux/blob/master/Documentation/devicetree/booting-without-of.txt#L845
    // Look for "Required nodes and properties".

    // Header or the root node as per above mentioned documentation.
    let root_node = fdt.begin_node("")?;
    fdt.property_string("compatible", "linux,dummy-virt")?;
    // For info on #address-cells and size-cells read "Note about cells and address representation"
    // from the above mentioned txt file.
    fdt.property_u32("#address-cells", ADDRESS_CELLS)?;
    fdt.property_u32("#size-cells", SIZE_CELLS)?;
    // This is not mandatory but we use it to point the root node to the node
    // containing description of the interrupt controller for this VM.
    fdt.property_u32("interrupt-parent", GIC_PHANDLE)?;
    create_cpu_nodes(&mut fdt, &vcpu_mpidr, vcpu_capacities)?;
    create_memory_node(&mut fdt, guest_mem, arch_memory_info)?;
    create_efi_vars_node(&mut fdt, guest_mem)?;
    create_acpi_tables_node(&mut fdt, guest_mem)?;
    create_boot_logo_node(&mut fdt, guest_mem, boot_logo_len)?;
    create_chosen_node(
        &mut fdt,
        cmdline,
        initrd,
        device_info,
        extra_bootargs,
        boot_menu,
        boot_disc,
    )?;
    create_gic_node(&mut fdt, gic_device)?;
    create_timer_node(&mut fdt)?;
    create_clock_node(&mut fdt)?;
    create_psci_node(&mut fdt)?;
    create_devices_node(&mut fdt, device_info)?;

    // End Header node.
    fdt.end_node(root_node)?;

    // Allocate another buffer so we can format and then write fdt to guest.
    let fdt_final = fdt.finish()?;

    // Write FDT to memory.
    let fdt_address = GuestAddress(arch_memory_info.fdt_addr);
    guest_mem
        .write_slice(fdt_final.as_slice(), fdt_address)
        .map_err(Error::WriteFDTToMemory)?;
    Ok(fdt_final)
}

// Auxiliary functions for writing u32/u64 numbers in big endian order.
fn to_be32(input: u32) -> [u8; 4] {
    u32::to_be_bytes(input)
}

fn to_be64(input: u64) -> [u8; 8] {
    u64::to_be_bytes(input)
}

// Helper functions for generating a properly formatted byte vector using 32-bit/64-bit cells.
fn generate_prop32(cells: &[u32]) -> Vec<u8> {
    let mut ret: Vec<u8> = Vec::new();
    for &e in cells {
        ret.extend(to_be32(e).iter());
    }
    ret
}

fn generate_prop64(cells: &[u64]) -> Vec<u8> {
    let mut ret: Vec<u8> = Vec::new();
    for &e in cells {
        ret.extend(to_be64(e).iter());
    }
    ret
}

// Following are the auxiliary function for creating the different nodes that we append to our FDT.
/// `vcpu_capacities` is either empty (a uniform machine: emit nothing) or holds one
/// `capacity-dmips-mhz` per vCPU. It is all-or-nothing on purpose —
/// `topology_parse_cpu_capacity()` treats a single CPU node missing the property as
/// "partial information" and throws away every capacity it has already parsed, falling the
/// whole machine back to a flat 1024.
fn create_cpu_nodes(
    fdt: &mut FdtWriter,
    vcpu_mpidr: &[u64],
    vcpu_capacities: &[u32],
) -> Result<()> {
    // See https://github.com/torvalds/linux/blob/master/Documentation/devicetree/bindings/arm/cpus.yaml.
    let cpu_node = fdt.begin_node("cpus")?;
    // As per documentation, on ARM v8 64-bit systems value should be set to 2.
    fdt.property_u32("#address-cells", 0x02)?;
    fdt.property_u32("#size-cells", 0x0)?;
    let num_cpus = vcpu_mpidr.len();

    for (index, mpidr) in vcpu_mpidr.iter().enumerate() {
        let cpu_name = format!("cpu@{index:x}");
        let cpu_name_node = fdt.begin_node(&cpu_name)?;
        fdt.property_string("device_type", "cpu")?;
        fdt.property_string("compatible", "arm,arm-v8")?;
        if num_cpus > 1 {
            // This is required on armv8 64-bit. See aforementioned documentation.
            fdt.property_string("enable-method", "psci")?;
        }
        // Set the field to first 24 bits of the MPIDR - Multiprocessor Affinity Register.
        // See http://infocenter.arm.com/help/index.jsp?topic=/com.arm.doc.ddi0488c/BABHBJCI.html.
        fdt.property_u64("reg", mpidr & 0x7FFFFF)?;
        if let Some(&capacity) = vcpu_capacities.get(index) {
            fdt.property_u32("capacity-dmips-mhz", capacity)?;
            fdt.property_u32("phandle", CPU_PHANDLE_BASE + index as u32)?;
        }
        fdt.end_node(cpu_name_node)?;
    }
    if !vcpu_capacities.is_empty() {
        create_cpu_map_node(fdt, vcpu_capacities)?;
    }
    fdt.end_node(cpu_node)?;
    Ok(())
}

/// `/cpus/cpu-map`, one cluster per run of equal-capacity CPUs.
///
/// This node is what makes the capacities *reach* the kernel: `parse_dt_topology()` returns
/// early when `/cpus/cpu-map` is absent, and `topology_parse_cpu_capacity()` is only ever
/// called from underneath it. `capacity-dmips-mhz` on the CPU nodes alone is read by nobody —
/// the properties are present, the guest reports a flat 1024, and nothing says why.
///
/// Emitted only for an asymmetric machine, so a default VM's device tree keeps exactly the
/// shape it has always had.
fn create_cpu_map_node(fdt: &mut FdtWriter, vcpu_capacities: &[u32]) -> Result<()> {
    let map = fdt.begin_node("cpu-map")?;
    let mut cluster = 0;
    let mut index = 0;
    while index < vcpu_capacities.len() {
        let capacity = vcpu_capacities[index];
        let cluster_node = fdt.begin_node(&format!("cluster{cluster}"))?;
        let mut core = 0;
        while index < vcpu_capacities.len() && vcpu_capacities[index] == capacity {
            let core_node = fdt.begin_node(&format!("core{core}"))?;
            fdt.property_u32("cpu", CPU_PHANDLE_BASE + index as u32)?;
            fdt.end_node(core_node)?;
            core += 1;
            index += 1;
        }
        fdt.end_node(cluster_node)?;
        cluster += 1;
    }
    fdt.end_node(map)?;
    Ok(())
}

fn create_memory_node(
    fdt: &mut FdtWriter,
    _guest_mem: &GuestMemoryMmap,
    arch_memory_info: &ArchMemoryInfo,
) -> Result<()> {
    let mem_size = arch_memory_info.ram_last_addr - arch_memory_info.ram_start_addr;
    // See https://github.com/torvalds/linux/blob/master/Documentation/devicetree/booting-without-of.txt#L960
    // for an explanation of this.
    let mem_reg_prop = generate_prop64(&[arch_memory_info.ram_start_addr, mem_size]);

    let mem_node = fdt.begin_node(&format!("memory@{:x}", arch_memory_info.ram_start_addr))?;
    fdt.property_string("device_type", "memory")?;
    fdt.property("reg", &mem_reg_prop)?;
    fdt.end_node(mem_node)?;
    Ok(())
}

/// limina: when guest memory holds a file-backed UEFI variable store, tell the firmware where.
/// It is not RAM for the OS to use: the firmware reserves it as runtime memory, and an OS booted
/// through it takes its memory map from UEFI, not from this tree.
fn create_efi_vars_node(fdt: &mut FdtWriter, guest_mem: &GuestMemoryMmap) -> Result<()> {
    if guest_mem
        .find_region(GuestAddress(EFI_VARS_START))
        .is_none()
    {
        return Ok(());
    }
    let node = fdt.begin_node(&format!("efi-vars@{EFI_VARS_START:x}"))?;
    fdt.property_string("compatible", "libkrun,efi-variable-store")?;
    fdt.property(
        "reg",
        &generate_prop64(&[EFI_VARS_START, EFI_VARS_SIZE as u64]),
    )?;
    fdt.end_node(node)?;
    Ok(())
}

/// limina: when guest memory holds an ACPI window, tell the firmware where its tables are. A
/// firmware that installs them hands the OS ACPI and withholds this tree.
fn create_acpi_tables_node(fdt: &mut FdtWriter, guest_mem: &GuestMemoryMmap) -> Result<()> {
    if guest_mem.find_region(GuestAddress(ACPI_START)).is_none() {
        return Ok(());
    }
    let node = fdt.begin_node(&format!("acpi-tables@{ACPI_START:x}"))?;
    fdt.property_string("compatible", "libkrun,acpi-tables")?;
    fdt.property("reg", &generate_prop64(&[ACPI_START, ACPI_SIZE as u64]))?;
    fdt.end_node(node)?;
    Ok(())
}

/// limina: when guest memory holds a boot logo, tell the firmware where it is and how long. Like
/// the ACPI window it is not RAM; the firmware publishes its own copy of what it draws.
fn create_boot_logo_node(
    fdt: &mut FdtWriter,
    guest_mem: &GuestMemoryMmap,
    len: Option<u64>,
) -> Result<()> {
    let Some(len) = len else {
        return Ok(());
    };
    if guest_mem
        .find_region(GuestAddress(BOOT_LOGO_START))
        .is_none()
    {
        return Ok(());
    }
    let node = fdt.begin_node(&format!("boot-logo@{BOOT_LOGO_START:x}"))?;
    fdt.property_string("compatible", "libkrun,boot-logo")?;
    fdt.property("reg", &generate_prop64(&[BOOT_LOGO_START, len]))?;
    fdt.end_node(node)?;
    Ok(())
}

fn create_chosen_node<T: DeviceInfoForFDT + Clone + Debug>(
    fdt: &mut FdtWriter,
    cmdline: &str,
    initrd: &Option<InitrdConfig>,
    dev_info: &[(DeviceType, T)],
    extra_bootargs: Option<&str>,
    boot_menu: bool,
    boot_disc: bool,
) -> Result<()> {
    let chosen_node = fdt.begin_node("chosen")?;
    fdt.property_string("bootargs", cmdline)?;
    // limina: for a firmware boot, where the kernel's command line is the loader's.
    if let Some(args) = extra_bootargs {
        fdt.property_string("libkrun,extra-bootargs", args)?;
    }
    // limina: a firmware that sees this shows its console and the loader's boot menu.
    if boot_menu {
        fdt.property_null("libkrun,boot-menu")?;
    }
    // limina: a firmware that sees this tries the loader on read-only media (a disc in a
    // drive) before the boot options an installed system left.
    if boot_disc {
        fdt.property_null("libkrun,boot-disc")?;
    }

    let mut rng_seed = [0u8; 64];
    SysRng
        .try_fill_bytes(&mut rng_seed)
        .map_err(Error::GenerateRandomSeed)?;
    fdt.property("rng-seed", &rng_seed)?;

    let mut kaslr_seed = [0u8; 8];
    SysRng
        .try_fill_bytes(&mut kaslr_seed)
        .map_err(Error::GenerateRandomSeed)?;
    fdt.property_u64("kaslr-seed", u64::from_ne_bytes(kaslr_seed))?;

    // If we have a legacy serial device, tell the guest this is the default console.
    // Clever guests will still switch to a better console (like virtio-console) if
    // it becomes available later, and this gives us a good fallback.
    for (device_type, info) in dev_info {
        if device_type == &DeviceType::Serial {
            fdt.property_string("stdout-path", &format!("/uart@{:x}", info.addr()))?;
        }
    }

    if let Some(initrd_config) = initrd {
        fdt.property_u64("linux,initrd-start", initrd_config.address.raw_value())?;
        fdt.property_u64(
            "linux,initrd-end",
            initrd_config.address.raw_value() + initrd_config.size as u64,
        )?;
    }

    fdt.end_node(chosen_node)?;

    Ok(())
}

fn create_gic_node(fdt: &mut FdtWriter, gic_device: &IrqChip) -> Result<()> {
    let gic_device = gic_device.lock().unwrap();
    let gic_reg_prop = generate_prop64(&gic_device.device_properties());

    let intc_node = fdt.begin_node("intc")?;
    fdt.property_string("compatible", &gic_device.fdt_compatibility())?;
    fdt.property_null("interrupt-controller")?;
    // "interrupt-cells" field specifies the number of cells needed to encode an
    // interrupt source. The type shall be a <u32> and the value shall be 3 if no PPI affinity description
    // is required.
    fdt.property_u32("#interrupt-cells", 3)?;
    fdt.property("reg", &gic_reg_prop)?;
    fdt.property_u32("phandle", GIC_PHANDLE)?;
    fdt.property_u32("#address-cells", 2)?;
    fdt.property_u32("#size-cells", 2)?;
    fdt.property_null("ranges")?;
    let gic_intr = [
        GIC_FDT_IRQ_TYPE_PPI,
        gic_device.fdt_maint_irq(),
        IRQ_TYPE_LEVEL_HI,
    ];
    let gic_intr_prop = generate_prop32(&gic_intr);

    fdt.property("interrupts", &gic_intr_prop)?;
    fdt.end_node(intc_node)?;

    Ok(())
}

fn create_clock_node(fdt: &mut FdtWriter) -> Result<()> {
    // The Advanced Peripheral Bus (APB) is part of the Advanced Microcontroller Bus Architecture
    // (AMBA) protocol family. It defines a low-cost interface that is optimized for minimal power
    // consumption and reduced interface complexity.
    // PCLK is the clock source and this node defines exactly the clock for the APB.
    let node = fdt.begin_node("apb-pclk")?;
    fdt.property_string("compatible", "fixed-clock")?;
    fdt.property_u32("#clock-cells", 0x0)?;
    fdt.property_u32("clock-frequency", 24000000)?;
    fdt.property_string("clock-output-names", "clk24mhz")?;
    fdt.property_u32("phandle", CLOCK_PHANDLE)?;
    fdt.end_node(node)?;

    Ok(())
}

fn create_timer_node(fdt: &mut FdtWriter) -> Result<()> {
    // See
    // https://github.com/torvalds/linux/blob/master/Documentation/devicetree/bindings/interrupt-controller/arch_timer.txt
    // These are fixed interrupt numbers for the timer device.
    let irqs = [GTIMER_SEC, GTIMER_HYP, GTIMER_VIRT, GTIMER_PHYS];
    let compatible = "arm,armv8-timer";

    let mut timer_reg_cells: Vec<u32> = Vec::new();
    for &irq in irqs.iter() {
        timer_reg_cells.push(GIC_FDT_IRQ_TYPE_PPI);
        timer_reg_cells.push(irq);
        timer_reg_cells.push(IRQ_TYPE_LEVEL_HI);
    }
    let timer_reg_prop = generate_prop32(timer_reg_cells.as_slice());

    let node = fdt.begin_node("timer")?;
    fdt.property_string("compatible", compatible)?;
    fdt.property_null("always-on")?;
    fdt.property("interrupts", &timer_reg_prop)?;
    fdt.end_node(node)?;

    Ok(())
}

fn create_psci_node(fdt: &mut FdtWriter) -> Result<()> {
    let compatible = "arm,psci-0.2";
    let node = fdt.begin_node("psci")?;
    fdt.property_string("compatible", compatible)?;
    // Two methods available: hvc and smc.
    // As per documentation, PSCI calls between a guest and hypervisor may use the HVC conduit instead of SMC.
    // So, since we are using kvm, we need to use hvc.
    #[cfg(target_os = "linux")]
    fdt.property_string("method", "hvc")?;
    #[cfg(target_os = "macos")]
    fdt.property_string("method", "smc")?;
    fdt.end_node(node)?;

    Ok(())
}

fn create_virtio_node<T: DeviceInfoForFDT + Clone + Debug>(
    fdt: &mut FdtWriter,
    dev_info: &T,
    virtio_type: u32,
) -> Result<()> {
    let device_reg_prop = generate_prop64(&[dev_info.addr(), dev_info.length()]);
    #[cfg(target_os = "linux")]
    let irq = generate_prop32(&[GIC_FDT_IRQ_TYPE_SPI, dev_info.irq(), IRQ_TYPE_EDGE_RISING]);
    #[cfg(target_os = "macos")]
    let irq = generate_prop32(&[
        GIC_FDT_IRQ_TYPE_SPI,
        dev_info.irq() - 32,
        IRQ_TYPE_EDGE_RISING,
    ]);

    let virtio_node = fdt.begin_node(&format!("virtio_mmio@{:x}", dev_info.addr()))?;
    fdt.property_string("compatible", "virtio,mmio")?;
    fdt.property("reg", &device_reg_prop)?;
    fdt.property("interrupts", &irq)?;
    fdt.property_u32("interrupt-parent", GIC_PHANDLE)?;

    // The virtio-i2c adapter carries its bus topology in the DT (the virtio core
    // adopts the transport's sole child node whose compatible is
    // "virtio,device<ID hex>"; the i2c core then instantiates that node's own
    // children as slaves — Documentation/devicetree/bindings/i2c/i2c-virtio.yaml).
    // Declare the emulated SBS smart battery so a stock guest's sbs-battery
    // driver binds it with no guest-side configuration.
    #[cfg(not(feature = "tee"))]
    if virtio_type == crate::virtio::TYPE_I2C {
        let i2c_node = fdt.begin_node("i2c")?;
        fdt.property_string("compatible", "virtio,device22")?;
        fdt.property_u32("#address-cells", 0x1)?;
        fdt.property_u32("#size-cells", 0x0)?;
        let battery_node =
            fdt.begin_node(&format!("battery@{:x}", crate::virtio::SBS_BATTERY_ADDR))?;
        fdt.property_string("compatible", "sbs,sbs-battery")?;
        fdt.property_u32("reg", u32::from(crate::virtio::SBS_BATTERY_ADDR))?;
        fdt.end_node(battery_node)?;
        fdt.end_node(i2c_node)?;
    }

    fdt.end_node(virtio_node)?;

    Ok(())
}

fn create_serial_node<T: DeviceInfoForFDT + Clone + Debug>(
    fdt: &mut FdtWriter,
    dev_info: &T,
) -> Result<()> {
    let serial_reg_prop = generate_prop64(&[dev_info.addr(), dev_info.length()]);
    #[cfg(target_os = "linux")]
    let irq = generate_prop32(&[GIC_FDT_IRQ_TYPE_SPI, dev_info.irq(), IRQ_TYPE_EDGE_RISING]);
    #[cfg(target_os = "macos")]
    let irq = generate_prop32(&[
        GIC_FDT_IRQ_TYPE_SPI,
        dev_info.irq() - 32,
        IRQ_TYPE_EDGE_RISING,
    ]);

    let node = fdt.begin_node(&format!("uart@{:x}", dev_info.addr()))?;
    fdt.property("compatible", b"arm,pl011\0arm,primecell\0")?;
    fdt.property_string("status", "okay")?;
    fdt.property("reg", &serial_reg_prop)?;
    fdt.property_u32("clocks", CLOCK_PHANDLE)?;
    fdt.property_string("clock-names", "apb_pclk")?;
    fdt.property("interrupts", &irq)?;
    fdt.end_node(node)?;

    Ok(())
}

fn create_rtc_node<T: DeviceInfoForFDT + Clone + Debug>(
    fdt: &mut FdtWriter,
    dev_info: &T,
) -> Result<()> {
    let compatible = b"arm,pl031\0arm,primecell\0";
    let rtc_reg_prop = generate_prop64(&[dev_info.addr(), dev_info.length()]);
    #[cfg(target_os = "linux")]
    let irq = generate_prop32(&[GIC_FDT_IRQ_TYPE_SPI, dev_info.irq(), IRQ_TYPE_LEVEL_HI]);
    // macOS/HVF: the in-kernel GIC's `set_irq` only asserts a one-shot pulse (no de-assert path),
    // so declare the alarm SPI edge-triggered (like the GPIO device) — the guest gets one edge per
    // fired alarm and clears it via RTCICR, with no risk of a held-high level re-firing.
    #[cfg(target_os = "macos")]
    let irq = generate_prop32(&[
        GIC_FDT_IRQ_TYPE_SPI,
        dev_info.irq() - 32,
        IRQ_TYPE_EDGE_RISING,
    ]);
    let rtc_node = fdt.begin_node(&format!("rtc@{:x}", dev_info.addr()))?;
    fdt.property("compatible", compatible)?;
    fdt.property("reg", &rtc_reg_prop)?;
    fdt.property("interrupts", &irq)?;
    fdt.property_u32("clocks", CLOCK_PHANDLE)?;
    fdt.property_string("clock-names", "apb_pclk")?;
    fdt.end_node(rtc_node)?;

    Ok(())
}

fn create_xhci_node<T: DeviceInfoForFDT + Clone + Debug>(
    fdt: &mut FdtWriter,
    dev_info: &T,
) -> Result<()> {
    let xhci_reg_prop = generate_prop64(&[dev_info.addr(), dev_info.length()]);
    // The Linux `xhci-plat` driver binds DT `compatible = "generic-xhci"` with one
    // `reg`, one `interrupts`, and optional `dma-coherent` (its guest-facing binding).
    #[cfg(target_os = "linux")]
    let irq = generate_prop32(&[GIC_FDT_IRQ_TYPE_SPI, dev_info.irq(), IRQ_TYPE_EDGE_RISING]);
    // macOS/HVF: the in-kernel GIC's `set_irq` (hv_gic_set_spi) takes the SPI index and
    // only asserts a one-shot pulse, so declare the interrupt edge-triggered (like the
    // RTC/GPIO devices) and write the SPI index (irq - 32), not the absolute INTID.
    #[cfg(target_os = "macos")]
    let irq = generate_prop32(&[
        GIC_FDT_IRQ_TYPE_SPI,
        dev_info.irq() - 32,
        IRQ_TYPE_EDGE_RISING,
    ]);

    let xhci_node = fdt.begin_node(&format!("usb@{:x}", dev_info.addr()))?;
    fdt.property_string("compatible", "generic-xhci")?;
    fdt.property("reg", &xhci_reg_prop)?;
    fdt.property("interrupts", &irq)?;
    fdt.property_u32("interrupt-parent", GIC_PHANDLE)?;
    // Guest RAM is coherent with the emulated controller's DMA (there is no real
    // device cache to maintain), so advertise dma-coherent to skip cache ops.
    fdt.property_null("dma-coherent")?;
    fdt.end_node(xhci_node)?;

    Ok(())
}

fn create_gpio_node<T: DeviceInfoForFDT + Clone + Debug>(
    fdt: &mut FdtWriter,
    dev_info: &T,
) -> Result<()> {
    let compatible = b"arm,pl061\0arm,primecell\0";

    let gpio_reg_prop = generate_prop64(&[dev_info.addr(), dev_info.length()]);
    let irq = generate_prop32(&[
        GIC_FDT_IRQ_TYPE_SPI,
        dev_info.irq() - 32,
        IRQ_TYPE_EDGE_RISING,
    ]);

    let gpio_node = fdt.begin_node(&format!("pl061@{:x}", dev_info.addr()))?;
    fdt.property("compatible", compatible)?;

    fdt.property("reg", &gpio_reg_prop)?;
    fdt.property("interrupts", &irq)?;
    fdt.property_null("gpio-controller")?;
    fdt.property_u32("#gpio-cells", 2)?;
    fdt.property_u32("clocks", CLOCK_PHANDLE)?;
    fdt.property_string("clock-names", "apb_pclk")?;
    fdt.property_u32("phandle", GPIO_PHANDLE)?;
    fdt.end_node(gpio_node)?;

    // gpio-keys node
    let gpio_keys_node = fdt.begin_node("gpio-keys")?;
    fdt.property_string("compatible", "gpio-keys")?;
    fdt.property_u32("#size-cells", 0)?;
    fdt.property_u32("#address-cells", 1)?;
    // Poweroff button (KEY_POWER on GPIO line 3) — the host pulses it to ask the guest to
    // power off gracefully (the shutdown eventfd → logind HandlePowerKey → poweroff).
    let gpio_keys_poweroff_node = fdt.begin_node("button@1")?;
    fdt.property_string("label", "GPIO Key Poweroff")?;
    fdt.property_u32("linux,code", KEY_POWER)?;
    let gpios = [GPIO_PHANDLE, 3, 0];
    fdt.property_array_u32("gpios", &gpios)?;
    fdt.end_node(gpio_keys_poweroff_node)?;
    // Suspend button (KEY_SLEEP on GPIO line 4) — the host pulses it to ask a cooperative
    // guest to suspend-to-idle with no agent (M9 freeze trigger, stock tier).
    let gpio_keys_suspend_node = fdt.begin_node("button@2")?;
    fdt.property_string("label", "GPIO Key Suspend")?;
    fdt.property_u32("linux,code", KEY_SLEEP)?;
    let suspend_gpios = [GPIO_PHANDLE, 4, 0];
    fdt.property_array_u32("gpios", &suspend_gpios)?;
    fdt.end_node(gpio_keys_suspend_node)?;
    // Restart button (KEY_RESTART on GPIO line 5) — the host pulses it to ask the guest to
    // reboot gracefully (the restart eventfd → logind HandleRebootKey → reboot → relaunch).
    let gpio_keys_restart_node = fdt.begin_node("button@3")?;
    fdt.property_string("label", "GPIO Key Restart")?;
    fdt.property_u32("linux,code", KEY_RESTART)?;
    let restart_gpios = [GPIO_PHANDLE, 5, 0];
    fdt.property_array_u32("gpios", &restart_gpios)?;
    fdt.end_node(gpio_keys_restart_node)?;
    // Wake button (KEY_WAKEUP on GPIO line 6) — a `wakeup-source` so the guest arms its irq for
    // wake during s2idle; pulsing it is the only line that brings the guest out of suspend-to-idle
    // (M9 restore: the worker injects it after reloading a quiesced snapshot).
    let gpio_keys_wake_node = fdt.begin_node("button@4")?;
    fdt.property_string("label", "GPIO Key Wakeup")?;
    fdt.property_u32("linux,code", KEY_WAKEUP)?;
    fdt.property_null("wakeup-source")?;
    let wake_gpios = [GPIO_PHANDLE, 6, 0];
    fdt.property_array_u32("gpios", &wake_gpios)?;
    fdt.end_node(gpio_keys_wake_node)?;
    fdt.end_node(gpio_keys_node)?;

    Ok(())
}

/// The virtual cpufreq controller (`Documentation/devicetree/bindings/cpufreq/
/// qemu,virtual-cpufreq.yaml`): compatible + reg, and deliberately nothing else. The binding
/// declares `additionalProperties: false` and takes no interrupt, so anything extra here — an
/// `interrupts` property copied from a neighbouring device, say — makes the guest reject the node
/// rather than bind it.
fn create_cpufreq_node<T: DeviceInfoForFDT + Clone + Debug>(
    fdt: &mut FdtWriter,
    dev_info: &T,
) -> Result<()> {
    let reg_prop = generate_prop64(&[dev_info.addr(), dev_info.length()]);
    let node = fdt.begin_node(&format!("cpufreq@{:x}", dev_info.addr()))?;
    fdt.property_string("compatible", "qemu,virtual-cpufreq")?;
    fdt.property("reg", &reg_prop)?;
    fdt.end_node(node)?;
    Ok(())
}

/// The TPM (`Documentation/devicetree/bindings/tpm/tcg,tpm-tis-mmio.yaml`'s binding, as QEMU's
/// `virt` machine emits it): compatible + reg. No `interrupts`: the device has none, and Linux's
/// `tpm_tis` polls when the node names no interrupt.
fn create_tpm_node<T: DeviceInfoForFDT + Clone + Debug>(
    fdt: &mut FdtWriter,
    dev_info: &T,
) -> Result<()> {
    let reg_prop = generate_prop64(&[dev_info.addr(), dev_info.length()]);
    let node = fdt.begin_node(&format!("tpm@{:x}", dev_info.addr()))?;
    fdt.property_string("compatible", "tcg,tpm-tis-mmio")?;
    fdt.property("reg", &reg_prop)?;
    fdt.end_node(node)?;
    Ok(())
}

fn create_devices_node<T: DeviceInfoForFDT + Clone + Debug>(
    fdt: &mut FdtWriter,
    dev_info: &[(DeviceType, T)],
) -> Result<()> {
    // Create one temp Vec to store all virtio devices
    let mut ordered_virtio_device: Vec<(&T, u32)> = Vec::new();

    for (device_type, info) in dev_info {
        match device_type {
            DeviceType::Gpio => create_gpio_node(fdt, info)?,
            DeviceType::RTC => create_rtc_node(fdt, info)?,
            DeviceType::Serial => create_serial_node(fdt, info)?,
            DeviceType::Xhci => create_xhci_node(fdt, info)?,
            DeviceType::CpuFreq => create_cpufreq_node(fdt, info)?,
            DeviceType::Tpm => create_tpm_node(fdt, info)?,
            DeviceType::Virtio(virtio_type) => {
                ordered_virtio_device.push((info, *virtio_type));
            }
        }
    }

    // Sort out virtio devices by address from low to high and insert them into fdt table.
    ordered_virtio_device.sort_by_key(|(a, _)| a.addr());
    for (ordered_device_info, virtio_type) in ordered_virtio_device.drain(..) {
        create_virtio_node(fdt, ordered_device_info, virtio_type)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[derive(Clone, Debug)]
    struct DummyDeviceInfo;

    impl DeviceInfoForFDT for DummyDeviceInfo {
        fn addr(&self) -> u64 {
            0
        }

        fn irq(&self) -> u32 {
            0
        }

        fn length(&self) -> u64 {
            0
        }
    }

    fn build_chosen_dtb(cmdline: &str) -> Vec<u8> {
        build_chosen_dtb_asking(cmdline, false)
    }

    fn build_chosen_dtb_asking(cmdline: &str, boot_disc: bool) -> Vec<u8> {
        let mut fdt = FdtWriter::new().expect("failed to create FdtWriter");
        let root = fdt.begin_node("").expect("failed to open root node");
        create_chosen_node::<DummyDeviceInfo>(
            &mut fdt,
            cmdline,
            &None,
            &[],
            None,
            false,
            boot_disc,
        )
        .expect("create_chosen_node failed");
        fdt.end_node(root).expect("failed to close root node");
        fdt.finish().expect("failed to finish FDT")
    }

    #[test]
    fn chosen_asks_for_the_disc_only_when_told_to() {
        let asked = parse_chosen_properties(&build_chosen_dtb_asking("quiet", true));
        assert_eq!(asked.get("libkrun,boot-disc"), Some(&Vec::new()));
        let plain = parse_chosen_properties(&build_chosen_dtb("quiet"));
        assert!(!plain.contains_key("libkrun,boot-disc"));
    }

    fn read_be_u32(bytes: &[u8], offset: usize) -> u32 {
        u32::from_be_bytes(bytes[offset..offset + 4].try_into().unwrap())
    }

    fn parse_chosen_properties(dtb: &[u8]) -> HashMap<String, Vec<u8>> {
        const FDT_MAGIC: u32 = 0xd00d_feed;
        const FDT_BEGIN_NODE: u32 = 1;
        const FDT_END_NODE: u32 = 2;
        const FDT_PROP: u32 = 3;
        const FDT_NOP: u32 = 4;
        const FDT_END: u32 = 9;

        assert_eq!(read_be_u32(dtb, 0), FDT_MAGIC);
        let mut off = read_be_u32(dtb, 8) as usize;
        let strings_off = read_be_u32(dtb, 12) as usize;

        let mut path: Vec<String> = Vec::new();
        let mut props = HashMap::new();

        loop {
            let token = read_be_u32(dtb, off);
            off += 4;
            match token {
                FDT_BEGIN_NODE => {
                    let end = dtb[off..].iter().position(|&b| b == 0).unwrap();
                    let name = std::str::from_utf8(&dtb[off..off + end]).unwrap();
                    path.push(name.to_string());
                    off += (end + 1 + 3) & !3;
                }
                FDT_END_NODE => {
                    path.pop();
                }
                FDT_PROP => {
                    let len = read_be_u32(dtb, off) as usize;
                    let nameoff = read_be_u32(dtb, off + 4) as usize;
                    off += 8;
                    let val = dtb[off..off + len].to_vec();
                    off += (len + 3) & !3;

                    if path.len() == 2 && path[0].is_empty() && path[1] == "chosen" {
                        let s_start = strings_off + nameoff;
                        let s_end = dtb[s_start..].iter().position(|&b| b == 0).unwrap();
                        let prop_name =
                            std::str::from_utf8(&dtb[s_start..s_start + s_end]).unwrap();
                        assert!(
                            props.insert(prop_name.to_string(), val).is_none(),
                            "duplicate /chosen property: {prop_name}"
                        );
                    }
                }
                FDT_NOP => {}
                FDT_END => break,
                other => panic!("unexpected FDT token: {other:#x}"),
            }
        }

        props
    }

    #[test]
    fn chosen_node_sets_fresh_rng_and_kaslr_seeds() {
        let props1 = parse_chosen_properties(&build_chosen_dtb("console=hvc0"));
        let props2 = parse_chosen_properties(&build_chosen_dtb("console=hvc0"));

        assert_eq!(props1.get("bootargs").unwrap(), b"console=hvc0\0");

        let rng1 = props1.get("rng-seed").expect("missing rng-seed");
        let rng2 = props2.get("rng-seed").expect("missing rng-seed");
        assert_eq!(rng1.len(), 64);
        assert_eq!(rng2.len(), 64);
        assert!(rng1.iter().any(|&b| b != 0), "rng-seed should not be zero");
        assert_ne!(rng1, rng2, "rng-seed should be freshly generated per FDT");

        let kaslr1 = props1.get("kaslr-seed").expect("missing kaslr-seed");
        let kaslr2 = props2.get("kaslr-seed").expect("missing kaslr-seed");
        assert_eq!(kaslr1.len(), 8);
        assert_eq!(kaslr2.len(), 8);
        assert!(
            kaslr1.iter().any(|&b| b != 0),
            "kaslr-seed should not be zero"
        );
        assert_ne!(
            kaslr1, kaslr2,
            "kaslr-seed should be freshly generated per FDT"
        );
    }
}
