// Copyright 2018 Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Portions Copyright 2017 The Chromium OS Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the THIRD-PARTY file.

//! Implements virtio devices, queues, and transport mechanisms.
use std;
use std::any::Any;
use std::io::Error as IOError;

#[cfg(not(feature = "tee"))]
pub mod balloon;
#[allow(dead_code)]
#[allow(non_camel_case_types)]
pub mod bindings;
pub mod block;
pub mod console;
pub mod descriptor_utils;
pub mod device;
pub mod dump_gate;
pub mod file_traits;
#[cfg(not(any(feature = "tee", feature = "aws-nitro")))]
pub mod fs;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(any(feature = "gpu", fuzzing, test))]
pub mod gpu_snapshot;
#[cfg(not(feature = "tee"))]
pub mod i2c;
#[cfg(all(unix, feature = "input"))]
pub mod input;
pub mod linux_errno;
#[cfg(not(feature = "tee"))]
pub mod mem;
mod mmio;
#[cfg(feature = "net")]
pub mod net;
mod pci;
mod queue;
#[cfg(not(feature = "tee"))]
pub mod rng;
#[cfg(target_os = "linux")]
pub mod rtc;
#[cfg(feature = "snd")]
pub mod snd;
#[cfg(feature = "vhost-user")]
pub mod vhost_user;
pub mod vsock;
pub mod wake_probe;

#[cfg(not(feature = "tee"))]
pub use self::balloon::*;
#[cfg(feature = "blk")]
pub use self::block::{Block, CacheType, HostFull, HostFullFn};
pub use self::console::*;
pub use self::device::*;
pub use self::dump_gate::{DumpGate, DumpSection};
#[cfg(not(any(feature = "tee", feature = "aws-nitro")))]
pub use self::fs::*;
#[cfg(feature = "gpu")]
pub use self::gpu::*;
#[cfg(not(feature = "tee"))]
pub use self::i2c::*;
#[cfg(not(feature = "tee"))]
pub use self::mem::*;
pub use self::mmio::*;
#[cfg(feature = "net")]
pub use self::net::Net;
pub use self::pci::*;
pub use self::queue::{Descriptor, DescriptorChain, Queue};
#[cfg(not(feature = "tee"))]
pub use self::rng::*;
#[cfg(target_os = "linux")]
pub use self::rtc::*;
#[cfg(feature = "snd")]
pub use self::snd::*;
#[cfg(feature = "vhost-user")]
pub use self::vhost_user::VhostUserDevice;
pub use self::vsock::*;

/// Drain an eventfd (read its 8-byte counter) so a level-triggered "spurious" event on an inactive
/// device doesn't immediately re-fire and busy-spin the worker's event loop. Used by the event
/// handlers' not-yet-activated branch: after a device reset (suspend/resume) the queue/kick eventfds
/// stay registered while the device is Inactive, and anything that writes one (a stale queue kick, or
/// the host balloon policy kicking its target eventfd) would otherwise spin the loop at 100% CPU for
/// the whole suspended interval. Nonblocking, so a spurious wakeup with nothing to read is harmless.
pub(crate) fn drain_eventfd(fd: std::os::unix::io::RawFd) {
    let mut buf = [0u8; 8];
    // SAFETY: `fd` is a valid, nonblocking eventfd owned by the calling device; the read cannot
    // block and writes only into our local buffer.
    let _ = unsafe { libc::read(fd, buf.as_mut_ptr() as *mut libc::c_void, buf.len()) };
}

/// Host socket channels supported by the cross-domain capset.
#[cfg_attr(
    feature = "ffi",
    ffier::export(cfg = "all(feature = \"gpu\", target_os = \"linux\")")
)]
#[cfg_attr(not(feature = "ffi"), cfg(all(feature = "gpu", target_os = "linux")))]
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrossDomainChannel {
    Wayland = 0x01,
    PipeWire = 0x10,
    X11 = 0x11,
    DbusSession = 0x12,
    DbusSystem = 0x13,
}

/// When the driver initializes the device, it lets the device know about the
/// completed stages using the Device Status Field.
///
/// These following consts are defined in the order in which the bits would
/// typically be set by the driver. INIT -> ACKNOWLEDGE -> DRIVER and so on.
///
/// This module is a 1:1 mapping for the Device Status Field in the virtio 1.0
/// specification, section 2.1.
mod device_status {
    pub const INIT: u32 = 0;
    pub const ACKNOWLEDGE: u32 = 1;
    pub const DRIVER: u32 = 2;
    pub const FAILED: u32 = 128;
    pub const FEATURES_OK: u32 = 8;
    pub const DRIVER_OK: u32 = 4;
}

/// Types taken from linux/virtio_ids.h.
/// Type 0 is not used by virtio. Use it as wildcard for non-virtio devices
pub const TYPE_NET: u32 = 1;
pub const TYPE_BLOCK: u32 = 2;

/// Interrupt flags (re: interrupt status & acknowledge registers).
/// See linux/virtio_mmio.h.
pub const VIRTIO_MMIO_INT_VRING: u32 = 0x01;
pub const VIRTIO_MMIO_INT_CONFIG: u32 = 0x02;

/// Offset from the base MMIO address of a virtio device used by the guest to notify the device of
/// queue events.
pub const NOTIFY_REG_OFFSET: u32 = 0x50;

#[derive(Debug)]
pub enum ActivateError {
    EpollCtl(IOError),
    BadActivate,
}

pub type ActivateResult = std::result::Result<(), ActivateError>;

/// Trait that helps in upcasting an object to Any
pub trait AsAny {
    fn as_any(&self) -> &dyn Any;

    fn as_mut_any(&mut self) -> &mut dyn Any;
}
impl<T: Any> AsAny for T {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_mut_any(&mut self) -> &mut dyn Any {
        self
    }
}
