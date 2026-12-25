// Copyright 2018 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! A crate for handling 2D and 3D virtio-gpu hypercalls, along with graphics
//! swapchain allocation and mapping.

mod cross_domain;
mod generated;
mod gfxstream;
mod gfxstream_stub;
#[macro_use]
mod macros;
#[cfg(any(feature = "gfxstream", feature = "virgl_renderer"))]
mod renderer_utils;
mod rutabaga_2d;
mod rutabaga_core;
mod rutabaga_gralloc;
mod rutabaga_os;
mod rutabaga_snapshot;
mod rutabaga_utils;
mod virgl_renderer;

pub use crate::rutabaga_core::ContextCaptured;
pub use crate::rutabaga_core::ContextNotCaptured;
pub use crate::rutabaga_core::ContextPart;
pub use crate::rutabaga_core::ContextPartSink;
pub use crate::rutabaga_core::ContextRebuilt;
pub use crate::rutabaga_core::Rutabaga;
pub use crate::rutabaga_core::RutabagaBuilder;
pub use crate::rutabaga_core::calculate_capset_mask;
pub use crate::rutabaga_core::calculate_capset_names;
pub use crate::rutabaga_gralloc::DrmFormat;
pub use crate::rutabaga_gralloc::ImageAllocationInfo;
pub use crate::rutabaga_gralloc::ImageMemoryRequirements;
pub use crate::rutabaga_gralloc::RutabagaGralloc;
pub use crate::rutabaga_gralloc::RutabagaGrallocFlags;
pub use crate::rutabaga_os::AsRawDescriptor;
pub use crate::rutabaga_os::FromRawDescriptor as RutabagaFromRawDescriptor;
pub use crate::rutabaga_os::IntoRawDescriptor as RutabagaIntoRawDescriptor;
pub use crate::rutabaga_os::MappedRegion as RutabagaMappedRegion;
pub use crate::rutabaga_os::SafeDescriptor as RutabagaDescriptor;
pub use crate::rutabaga_utils::*;
#[cfg(all(feature = "virgl_renderer", target_os = "macos"))]
pub use crate::virgl_renderer::republish_iosurface;
/// The key virglrs signs the pipeline-cache data it hands a guest with; see
/// [`RutabagaBuilder::set_pipeline_cache_key`].
pub use virglrenderer::config::PipelineCacheKey;
/// What the renderer tells the VMM of beside fences; see [`RutabagaBuilder::set_renderer_callbacks`].
pub use virglrenderer::embedder::Callbacks as RendererCallbacks;
