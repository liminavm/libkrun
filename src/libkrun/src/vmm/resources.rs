// Copyright 2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//#![deny(warnings)]

#[cfg(feature = "tee")]
use std::fs::File;
#[cfg(feature = "tee")]
use std::io::BufReader;
#[cfg(unix)]
use std::os::fd::RawFd;
#[cfg(target_os = "windows")]
use std::os::windows::raw::HANDLE;
#[cfg(feature = "tee")]
use std::path::PathBuf;

#[cfg(feature = "tee")]
use serde::{Deserialize, Serialize};

use crate::vmm::vmm_config::external_kernel::ExternalKernel;
use crate::vmm::vmm_config::firmware::FirmwareConfig;
#[cfg(feature = "tdx")]
use crate::vmm::vmm_config::firmware::TeeFirmwareConfig;
use crate::vmm::vmm_config::kernel_bundle::KernelBundle;
#[cfg(feature = "tee")]
use crate::vmm::vmm_config::kernel_bundle::{InitrdBundle, QbootBundle, QbootBundleError};
use crate::vmm::vmm_config::kernel_cmdline::KernelCmdlineConfig;
use crate::vmm::vmm_config::machine_config::{VmConfig, VmConfigError};
use crate::vmm::vstate::VcpuConfig;
#[cfg(feature = "tee")]
use kbs_types::Tee;

#[cfg(target_os = "macos")]
pub use hvf::IpaGranule;
#[cfg(target_os = "macos")]
pub use hvf::guest_ram::BlockLayout;

type Result<E> = std::result::Result<(), E>;

/// Errors encountered when configuring microVM resources.
#[derive(Debug)]
#[allow(unused)]
#[allow(clippy::enum_variant_names)]
pub enum Error {
    /// Error opening TEE config file.
    #[cfg(feature = "tee")]
    OpenTeeConfig(std::io::Error),
    /// Error parsing TEE config file.
    #[cfg(feature = "tee")]
    ParseTeeConfig(serde_json::Error),
    /// microVM vCpus or memory configuration error.
    VmConfig(VmConfigError),
}

#[cfg(feature = "tee")]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TeeConfig {
    pub workload_id: String,
    pub cpus: u8,
    pub ram_mib: usize,
    pub tee: Tee,
    pub tee_data: String,
    pub attestation_url: String,
}

#[cfg(feature = "tee")]
impl Default for TeeConfig {
    fn default() -> Self {
        Self {
            workload_id: "".to_string(),
            cpus: 0,
            ram_mib: 0,
            tee: Tee::Sev,
            tee_data: "".to_string(),
            attestation_url: "".to_string(),
        }
    }
}

#[cfg(unix)]
pub struct SerialConsoleConfig {
    pub input_fd: RawFd,
    pub output_fd: RawFd,
}

#[cfg(target_os = "windows")]
pub struct SerialConsoleConfig {
    pub input_handle: HANDLE,
    pub output_handle: HANDLE,
}

/// A data structure that encapsulates the device configurations
/// held in the Vmm.
#[derive(Default)]
pub struct VmResources {
    /// The vCpu and memory configuration for this microVM.
    vm_config: VmConfig,
    /// The firmware to be loaded into the microVM.
    pub firmware_config: Option<FirmwareConfig>,
    /// The kernel command line for this microVM.
    pub kernel_cmdline: KernelCmdlineConfig,
    /// The parameters for the kernel bundle to be loaded in this microVM.
    pub kernel_bundle: Option<KernelBundle>,
    /// The path to an external kernel, as an alternative to KernelBundle.
    pub external_kernel: Option<ExternalKernel>,
    /// The parameters for the qboot bundle to be loaded in this microVM.
    #[cfg(feature = "tee")]
    pub qboot_bundle: Option<QbootBundle>,
    /// The parameters for the initrd bundle to be loaded in this microVM.
    #[cfg(feature = "tee")]
    pub initrd_bundle: Option<InitrdBundle>,
    /// User-provided TEE firmware configuration for TDX guests.
    #[cfg(feature = "tdx")]
    pub tee_firmware_config: Option<TeeFirmwareConfig>,
    /// TEE configuration
    #[cfg(feature = "tee")]
    pub tee_config: TeeConfig,
    /// SMBIOS OEM Strings
    pub smbios_oem_strings: Option<Vec<String>>,
    /// Whether to enable nested virtualization.
    pub nested_enabled: bool,
    /// The process exit code when the guest resets instead of powering off.
    pub reset_exit_code: Option<u8>,
    /// Whether to expose the host's invariant TSC capability.
    pub invariant_tsc: bool,
    /// Stage-2 translation granule to create the VM with. `None` keeps the host default
    /// (16 KiB on Apple silicon), which cannot express a 4 KiB-page guest's memory layout.
    #[cfg(target_os = "macos")]
    pub ipa_granule: Option<IpaGranule>,
    /// limina: build guest RAM from owned memory blocks cut this way (`hvf::guest_ram`), which
    /// bill a page the VMM and the guest both touch once, and release by whole block. `None`
    /// keeps an anonymous mapping.
    #[cfg(target_os = "macos")]
    pub guest_ram_blocks: Option<BlockLayout>,
    /// Whether to enable split irqchip
    pub split_irqchip: bool,
    /// Whether to ask for transparent huge pages for guest memory (Linux).
    #[cfg(target_os = "linux")]
    pub transparent_huge_pages: bool,
    /// Whether to expose ACPI tables. x86_64: when disabled, virtio-mmio devices are discovered
    /// via the kernel command line and SMP uses the MP table. aarch64 (limina, firmware boots
    /// only): the VMM also writes ACPI tables for the firmware to hand the OS in place of the
    /// device tree.
    pub acpi_enabled: bool,
    /// aarch64 ACPI only: name the serial port in an SPCR, which makes it the OS's preferred
    /// console the way the device tree's `stdout-path` does, but as its only console.
    pub acpi_spcr: bool,
    /// limina, firmware boots: arguments the firmware adds to a Linux kernel's command line as it
    /// starts it, handed over in the device tree's `/chosen/libkrun,extra-bootargs`.
    pub extra_bootargs: Option<String>,
    /// limina, aarch64 firmware boots: a BMP for the firmware to show as its boot logo in place
    /// of its own, written at `BOOT_LOGO_START`. At most `BOOT_LOGO_SIZE` bytes; the firmware
    /// decides whether it is a logo it can draw.
    pub boot_logo: Option<Vec<u8>>,
    /// limina, firmware boots: ask the firmware to show its console and the loader's boot menu
    /// this boot (`/chosen/libkrun,boot-menu`).
    pub boot_menu: bool,
    /// limina, firmware boots: ask the firmware to boot from read-only media, a disc in a drive,
    /// ahead of its boot options this boot (`/chosen/libkrun,boot-disc`).
    pub boot_disc: bool,
    /// The console id to use for console= in the kernel cmdline
    pub kernel_console: Option<String>,
    /// Serial consoles to attach to the guest
    pub serial_consoles: Vec<SerialConsoleConfig>,
    /// RISC-V ISA information discovered from KVM
    #[cfg(target_arch = "riscv64")]
    pub riscv_isa_info: Option<arch::riscv64::linux::kvm::RiscvIsaInfo>,
    /// limina: attach the emulated xHCI USB controller (platform `generic-xhci`).
    /// A plain bool so callers need no `usb`-feature cfg; the builder only acts on
    /// it when built with the `usb` feature (see devices::usb::xhci). Default off —
    /// a stock guest without it simply has no USB bus.
    pub usb: bool,
    /// limina: expose the virtual cpufreq controller (`qemu,virtual-cpufreq`) to the guest.
    /// Default off. It carries no interrupt and does not change how fast anything runs; it
    /// exists so the guest gains cpufreq policies and a frequency-invariance source, which are
    /// two of the preconditions for Energy Aware Scheduling (see devices::legacy::VirtCpuFreq).
    pub cpufreq: bool,
    /// limina: attach a TPM 2.0 (the TIS interface over MMIO, `tcg,tpm-tis-mmio`), backed by the
    /// janus engine. Default off. Exists only in a build with the `tpm` feature, so a VMM cannot
    /// ask for a TPM it was built without.
    #[cfg(feature = "tpm")]
    pub tpm: bool,
    /// limina: the file the TPM's NV lives in across runs, made with a new TPM when absent.
    /// `None` keeps it in memory for the life of the VM.
    #[cfg(feature = "tpm")]
    pub tpm_state: Option<std::path::PathBuf>,
    /// limina: issues the TPM's EK certificate when it has none. `None` leaves a TPM without
    /// one, as it was.
    #[cfg(feature = "tpm")]
    pub tpm_ek_certifier: Option<devices::tpm::EkCertifier>,
    /// limina: the file a firmware's UEFI variables live in across runs, mapped into the guest
    /// at `EFI_VARS_START` (aarch64, firmware boot only). Created when absent. `None` leaves the
    /// firmware's variables in RAM for one run.
    pub efi_vars: Option<std::path::PathBuf>,
    /// limina: how many of the vCPUs are "little" — advertised to the guest with a lower
    /// `capacity-dmips-mhz` and their own perf domain, and backed on the host by a vCPU thread
    /// at a macOS QoS class that lands it on an efficiency core. The last `little_vcpus` vCPUs
    /// are the little ones; CPU0 is never one. Ignored unless `cpufreq` is on, since the
    /// asymmetry is only useful to a guest that also has cpufreq policies. Default 0 —
    /// a uniform machine.
    pub little_vcpus: u32,
    /// limina: software-defined USB devices cold-plugged to the emulated xHCI
    /// controller's root ports (one per port, in order) before boot. Set by the
    /// caller (`limina-vmm`); the controller enumerates them once `usb` is on.
    #[cfg(feature = "usb")]
    pub usb_devices: Vec<std::sync::Arc<dyn devices::usb::UsbDeviceModel>>,
}

impl VmResources {
    /// Returns a VcpuConfig based on the vm config.
    pub fn vcpu_config(&self) -> VcpuConfig {
        // The unwraps are ok to use because the values are initialized using defaults if not
        // supplied by the user.
        VcpuConfig {
            vcpu_count: self.vm_config().vcpu_count.unwrap(),
            #[cfg(not(target_os = "windows"))]
            ht_enabled: self.vm_config().ht_enabled.unwrap(),
            #[cfg(not(target_os = "windows"))]
            cpu_template: self.vm_config().cpu_template,
            #[cfg(target_os = "linux")]
            nested_enabled: self.nested_enabled,
            #[cfg(target_os = "linux")]
            invariant_tsc: self.invariant_tsc,
        }
    }

    /// Returns the VmConfig.
    pub fn vm_config(&self) -> &VmConfig {
        &self.vm_config
    }

    /// Set the machine configuration of the microVM.
    pub fn set_vm_config(&mut self, machine_config: &VmConfig) -> Result<VmConfigError> {
        if machine_config.vcpu_count == Some(0) {
            return Err(VmConfigError::InvalidVcpuCount);
        }

        if machine_config.mem_size_mib == Some(0) {
            return Err(VmConfigError::InvalidMemorySize);
        }

        let ht_enabled = machine_config
            .ht_enabled
            .unwrap_or_else(|| self.vm_config.ht_enabled.unwrap());

        let vcpu_count_value = machine_config
            .vcpu_count
            .unwrap_or_else(|| self.vm_config.vcpu_count.unwrap());

        // If hyperthreading is enabled or is to be enabled in this call
        // only allow vcpu count to be 1 or even.
        if ht_enabled && vcpu_count_value > 1 && vcpu_count_value % 2 == 1 {
            return Err(VmConfigError::InvalidVcpuCount);
        }

        // Update all the fields that have a new value.
        self.vm_config.vcpu_count = Some(vcpu_count_value);
        self.vm_config.ht_enabled = Some(ht_enabled);

        if machine_config.mem_size_mib.is_some() {
            self.vm_config.mem_size_mib = machine_config.mem_size_mib;
        }

        if machine_config.cpu_template.is_some() {
            self.vm_config.cpu_template = machine_config.cpu_template;
        }

        Ok(())
    }

    pub fn external_kernel(&self) -> Option<&ExternalKernel> {
        self.external_kernel.as_ref()
    }

    pub fn set_firmware_config(&mut self, firmware_config: FirmwareConfig) {
        self.firmware_config = Some(firmware_config);
    }

    #[cfg(feature = "tee")]
    pub fn set_qboot_bundle(&mut self, qboot_bundle: QbootBundle) -> Result<QbootBundleError> {
        if qboot_bundle.size != 0x10000 {
            return Err(QbootBundleError::InvalidSize);
        }

        self.qboot_bundle = Some(qboot_bundle);
        Ok(())
    }

    #[cfg(feature = "tee")]
    pub fn set_initrd_bundle(&mut self, initrd_bundle: InitrdBundle) {
        self.initrd_bundle = Some(initrd_bundle);
    }

    #[cfg(feature = "tdx")]
    pub fn set_tee_firmware_config(&mut self, cfg: TeeFirmwareConfig) {
        self.tee_firmware_config = Some(cfg);
    }

    #[cfg(feature = "tee")]
    pub fn tee_config(&self) -> &TeeConfig {
        &self.tee_config
    }

    #[cfg(feature = "tee")]
    pub fn set_tee_config(&mut self, filepath: PathBuf) -> Result<Error> {
        let file = File::open(filepath.as_path()).map_err(Error::OpenTeeConfig)?;
        let reader = BufReader::new(file);
        let tee_config: TeeConfig =
            serde_json::from_reader(reader).map_err(Error::ParseTeeConfig)?;

        // Override VmConfig with TeeConfig values
        self.set_vm_config(&VmConfig {
            vcpu_count: Some(tee_config.cpus),
            mem_size_mib: Some(tee_config.ram_mib),
            ht_enabled: Some(false),
            cpu_template: None,
        })
        .map_err(Error::VmConfig)?;

        self.tee_config = tee_config;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::vmm::resources::VmResources;
    use crate::vmm::vmm_config::kernel_cmdline::KernelCmdlineConfig;
    use crate::vmm::vmm_config::machine_config::{CpuFeaturesTemplate, VmConfig, VmConfigError};
    use crate::vmm::vstate::VcpuConfig;

    fn default_kernel_cmdline() -> KernelCmdlineConfig {
        KernelCmdlineConfig {
            prolog: None,
            krun_env: None,
            epilog: None,
        }
    }

    fn default_vm_resources() -> VmResources {
        VmResources {
            vm_config: VmConfig::default(),
            firmware_config: None,
            kernel_cmdline: default_kernel_cmdline(),
            kernel_bundle: Default::default(),
            external_kernel: None,
            smbios_oem_strings: None,
            nested_enabled: false,
            reset_exit_code: None,
            invariant_tsc: false,
            #[cfg(target_os = "macos")]
            ipa_granule: None,
            #[cfg(target_os = "macos")]
            guest_ram_blocks: None,
            split_irqchip: false,
            #[cfg(target_os = "linux")]
            transparent_huge_pages: false,
            acpi_enabled: false,
            acpi_spcr: false,
            extra_bootargs: None,
            boot_logo: None,
            boot_menu: false,
            boot_disc: false,
            serial_consoles: Vec::new(),
            kernel_console: None,
            #[cfg(target_arch = "riscv64")]
            riscv_isa_info: None,
            usb: false,
            cpufreq: false,
            #[cfg(feature = "tpm")]
            tpm: false,
            #[cfg(feature = "tpm")]
            tpm_state: None,
            #[cfg(feature = "tpm")]
            tpm_ek_certifier: None,
            efi_vars: None,
            little_vcpus: 0,
            #[cfg(feature = "usb")]
            usb_devices: Vec::new(),
        }
    }

    #[test]
    fn test_vcpu_config() {
        let vm_resources = default_vm_resources();
        let expected_vcpu_config = VcpuConfig {
            vcpu_count: vm_resources.vm_config().vcpu_count.unwrap(),
            #[cfg(not(target_os = "windows"))]
            ht_enabled: vm_resources.vm_config().ht_enabled.unwrap(),
            #[cfg(not(target_os = "windows"))]
            cpu_template: vm_resources.vm_config().cpu_template,
            #[cfg(target_os = "linux")]
            nested_enabled: vm_resources.nested_enabled,
            #[cfg(target_os = "linux")]
            invariant_tsc: vm_resources.invariant_tsc,
        };

        let vcpu_config = vm_resources.vcpu_config();
        assert_eq!(vcpu_config, expected_vcpu_config);
    }

    #[test]
    fn test_vm_config() {
        let vm_resources = default_vm_resources();
        let expected_vm_cfg = VmConfig::default();

        assert_eq!(vm_resources.vm_config(), &expected_vm_cfg);
    }

    #[test]
    fn test_set_vm_config() {
        let mut vm_resources = default_vm_resources();
        let mut aux_vm_config = VmConfig {
            vcpu_count: Some(32),
            mem_size_mib: Some(512),
            ht_enabled: Some(true),
            cpu_template: Some(CpuFeaturesTemplate::T2),
        };

        assert_ne!(vm_resources.vm_config, aux_vm_config);
        vm_resources.set_vm_config(&aux_vm_config).unwrap();
        assert_eq!(vm_resources.vm_config, aux_vm_config);

        // Invalid vcpu count.
        aux_vm_config.vcpu_count = Some(0);
        assert_eq!(
            vm_resources.set_vm_config(&aux_vm_config),
            Err(VmConfigError::InvalidVcpuCount)
        );
        aux_vm_config.vcpu_count = Some(33);
        assert_eq!(
            vm_resources.set_vm_config(&aux_vm_config),
            Err(VmConfigError::InvalidVcpuCount)
        );
        aux_vm_config.vcpu_count = Some(32);

        // Invalid mem_size_mib.
        aux_vm_config.mem_size_mib = Some(0);
        assert_eq!(
            vm_resources.set_vm_config(&aux_vm_config),
            Err(VmConfigError::InvalidMemorySize)
        );
    }
}

#[cfg(all(test, feature = "tdx"))]
mod tee_firmware_tests {
    use super::*;
    use crate::vmm::vmm_config::firmware::{TeeFirmwareConfig, TeeFirmwareType};
    use std::path::PathBuf;

    #[test]
    fn test_set_and_get_tee_firmware_config() {
        let mut r = VmResources::default();
        assert!(r.tee_firmware_config.is_none());
        let cfg = TeeFirmwareConfig {
            fw_type: TeeFirmwareType::TdShim,
            path: PathBuf::from("/tmp/td-shim.bin"),
        };
        r.set_tee_firmware_config(cfg);
        assert_eq!(
            r.tee_firmware_config.unwrap().path,
            PathBuf::from("/tmp/td-shim.bin")
        );
    }
}
