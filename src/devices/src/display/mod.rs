// Copyright 2026, Red Hat Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//! Common display utilities for device implementations.
//!
//! This module provides display-related functionality that can be shared
//! across different device types (virtio-gpu, vhost-user-gpu, etc.).

#![cfg(any(feature = "gpu", feature = "vhost-user", fuzzing))]

pub mod display_backend;
pub mod edid;
pub mod types;

pub use display_backend::{NoopDisplay, NoopDisplayBackend, query_displays};
pub use edid::EdidInfo;
pub use types::{
    DetailedMode, DisplayInfo, DisplayInfoEdid, EdidIdentity, EdidParams, MAX_DISPLAYS,
    PhysicalSize, RefreshRange, StandardTiming, StandardTimings, edid_bytes,
};
