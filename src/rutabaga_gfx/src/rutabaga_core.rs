// Copyright 2020 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! rutabaga_core: Cross-platform, Rust-based, Wayland and Vulkan centric GPU virtualization.
use std::collections::BTreeMap as Map;
use std::convert::TryInto;
use std::fs::File;
use std::io::IoSliceMut;
use std::io::Read;
use std::io::Write;
use std::sync::{Arc, Mutex};

use crate::cross_domain::CrossDomain;

#[cfg(feature = "gfxstream")]
use crate::gfxstream::Gfxstream;

use crate::rutabaga_2d::Rutabaga2D;
use crate::rutabaga_os::MemoryMapping;
use crate::rutabaga_os::SafeDescriptor;
use crate::rutabaga_snapshot::RutabagaResourceSnapshot;
use crate::rutabaga_snapshot::RutabagaSnapshot;
use crate::rutabaga_utils::*;

#[cfg(feature = "virgl_renderer")]
use crate::virgl_renderer::VirglRenderer;

const RUTABAGA_DEFAULT_WIDTH: u32 = 1280;
const RUTABAGA_DEFAULT_HEIGHT: u32 = 1024;

pub type ExportTable = Arc<Mutex<Map<(u64, u64), File>>>;

/// Information required for 2D functionality.
pub struct Rutabaga2DInfo {
    pub width: u32,
    pub height: u32,
    pub host_mem: Vec<u8>,
}

/// A Rutabaga resource, supporting 2D and 3D rutabaga features.  Assumes a single-threaded library.
pub struct RutabagaResource {
    pub resource_id: u32,
    pub handle: Option<Arc<RutabagaHandle>>,
    pub blob: bool,
    pub blob_mem: u32,
    pub blob_flags: u32,
    pub map_info: Option<u32>,
    #[cfg(target_os = "macos")]
    pub map_ptr: Option<u64>,
    pub info_2d: Option<Rutabaga2DInfo>,
    pub info_3d: Option<Resource3DInfo>,
    pub vulkan_info: Option<VulkanInfo>,
    pub backing_iovecs: Option<Vec<RutabagaIovec>>,

    /// Bitmask of components that have already imported this resource
    pub component_mask: u8,
    pub size: u64,
    pub mapping: Option<MemoryMapping>,
}

/// limina: one part of a context's state, as it went into a snapshot. `tag` and `key` are the
/// renderer's name for it.
#[derive(Clone, Copy, Debug)]
pub struct ContextPart<'a> {
    pub tag: u32,
    pub key: u64,
    pub bytes: &'a [u8],
}

/// limina: where the parts of a context's state go as they are taken.
pub trait ContextPartSink {
    /// A part the renderer has already made.
    fn part(&mut self, tag: u32, key: u64, bytes: Vec<u8>);
    /// A part of `len` bytes that `fill` writes into the sink's memory, kept only if it answers
    /// true.
    fn part_filled_by(
        &mut self,
        tag: u32,
        key: u64,
        len: usize,
        fill: &mut dyn FnMut(&mut [u8]) -> bool,
    );
}

/// limina: what a snapshot took of a context.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContextCaptured {
    /// Zero is a context with nothing to rebuild.
    pub parts: u32,
    /// Pieces of its contents that could not be read.
    pub unread: u32,
    /// The guest's own commands had ended the context before the snapshot.
    pub poisoned: bool,
}

/// limina: why a snapshot has nothing of a context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContextNotCaptured {
    /// The renderer does not have it: another component's, or none's.
    NotHere,
    /// Its state is out of the renderer's reach, for the reason given.
    Refused(&'static str),
    /// The renderer panicked earlier, and answers nothing.
    RendererDead,
}

/// limina: what one step of a context's rebuild put back, and what it did not.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContextRebuilt {
    pub contents: u32,
    pub contents_lost: u32,
    /// Journaled commands: the guest holds what they made.
    pub commands_lost: u64,
}

/// A RutabagaComponent is a building block of the Virtual Graphics Interface (VGI).  Each component
/// on it's own is sufficient to virtualize graphics on many Google products.  These components wrap
/// libraries like gfxstream or virglrenderer, and Rutabaga's own 2D and cross-domain prototype
/// functionality.
///
/// Most methods return a `RutabagaResult` that indicate the success, failure, or requested data for
/// the given command.
pub trait RutabagaComponent {
    /// Implementations should return the version and size of the given capset_id.  (0, 0) is
    /// returned by default.
    fn get_capset_info(&self, _capset_id: u32) -> (u32, u32) {
        (0, 0)
    }

    /// Implementations should return the capabilites of given a `capset_id` and `version`.  A
    /// zero-sized array is returned by default.
    fn get_capset(&self, _capset_id: u32, _version: u32) -> Vec<u8> {
        Vec::new()
    }

    /// Implementations should set their internal context to be the reserved context 0.
    fn force_ctx_0(&self) {}

    /// limina M9.3 diagnostics: implementations may log their live context/resource
    /// tables (virglrenderer dumps the vkr context list). Default: no-op. Must be
    /// called on the renderer thread.
    fn limina_dump_state(&self) {}

    /// limina: bring the component's hardware decodes to rest before a snapshot -- every decode
    /// thread idle, every decoded picture delivered into its target. Default: no-op, for a
    /// component that decodes synchronously or not at all. Renderer-thread-only.
    fn limina_settle_video(&self) {}

    /// limina: a context's place in its own journal, for the VMM to fence what it creates beside
    /// it. Renderer-thread-only, like the snapshot hooks below; every component but the renderer
    /// takes the do-nothing defaults.
    fn limina_journal_seq(&self, _ctx_id: u32) -> u64 {
        0
    }
    fn limina_journal_unpin(&self, _ctx_id: u32, _key: u64) {}

    /// limina: take one context's state as named parts, which mean something only to the renderer.
    fn limina_context_snapshot(
        &self,
        _ctx_id: u32,
        _sink: &mut dyn ContextPartSink,
    ) -> Result<ContextCaptured, ContextNotCaptured> {
        Err(ContextNotCaptured::NotHere)
    }
    /// limina: begin rebuilding a fresh context from its parts. Nothing runs until
    /// `limina_context_replay_upto` says how far, because what the journal names is created on the
    /// VMM's side.
    fn limina_context_restore_begin(&self, _ctx_id: u32, _parts: &[ContextPart<'_>]) -> bool {
        false
    }
    /// limina: advance a context's journal to `upto`. False means the feed could not run; commands
    /// the renderer could not use are its own to name, and are counted at the end.
    fn limina_context_replay_upto(&self, _ctx_id: u32, _upto: u64) -> bool {
        false
    }
    /// limina: run the rest of the journal, put back what must be there before the context goes
    /// on, and let it go on. `None` if it could not be done.
    fn limina_context_restore_end(
        &self,
        _ctx_id: u32,
        _parts: &[ContextPart<'_>],
    ) -> Option<ContextRebuilt> {
        None
    }
    /// limina: put back what a context's resources held, once every context has been rebuilt.
    fn limina_context_restore_contents(
        &self,
        _ctx_id: u32,
        _parts: &[ContextPart<'_>],
    ) -> Option<ContextRebuilt> {
        None
    }

    /// Implementations must create a fence that represents the completion of prior work.  This is
    /// required for synchronization with the guest kernel.
    fn create_fence(&mut self, _fence: RutabagaFence) -> RutabagaResult<()> {
        Ok(())
    }

    /// Used only by VirglRenderer to poll when its poll_descriptor is signaled.
    fn event_poll(&self) {}

    /// Used only by VirglRenderer to return a poll_descriptor that is signaled when a poll() is
    /// necessary.
    fn poll_descriptor(&self) -> Option<SafeDescriptor> {
        None
    }

    /// Implementations must create a resource with the given metadata.  For 2D rutabaga components,
    /// this a system memory allocation.  For 3D components, this is typically a GL texture or
    /// buffer.  Vulkan components should use blob resources instead.
    fn create_3d(
        &self,
        resource_id: u32,
        _resource_create_3d: ResourceCreate3D,
    ) -> RutabagaResult<RutabagaResource> {
        Ok(RutabagaResource {
            resource_id,
            handle: None,
            blob: false,
            blob_mem: 0,
            blob_flags: 0,
            map_info: None,
            #[cfg(target_os = "macos")]
            map_ptr: None,
            info_2d: None,
            info_3d: None,
            vulkan_info: None,
            backing_iovecs: None,
            component_mask: 0,
            size: 0,
            mapping: None,
        })
    }

    /// Implementations must attach `vecs` to the resource.
    fn attach_backing(
        &self,
        _resource_id: u32,
        _vecs: &mut Vec<RutabagaIovec>,
    ) -> RutabagaResult<()> {
        Ok(())
    }

    /// Implementations must detach `vecs` from the resource.
    fn detach_backing(&self, _resource_id: u32) {}

    /// Implementations must release the guest kernel reference on the resource.
    fn unref_resource(&self, _resource_id: u32) {}

    /// Implementations must perform the transfer write operation.  For 2D rutabaga components, this
    /// done via memcpy().  For 3D components, this is typically done via glTexSubImage(..).
    fn transfer_write(
        &self,
        _ctx_id: u32,
        _resource: &mut RutabagaResource,
        _transfer: Transfer3D,
    ) -> RutabagaResult<()> {
        Ok(())
    }

    /// Implementations must perform the transfer read operation.  For 2D rutabaga components, this
    /// done via memcpy().  For 3D components, this is typically done via glReadPixels(..).
    fn transfer_read(
        &self,
        _ctx_id: u32,
        _resource: &mut RutabagaResource,
        _transfer: Transfer3D,
        _buf: Option<IoSliceMut>,
    ) -> RutabagaResult<()> {
        Ok(())
    }

    /// limina: copy a scanout resource's presented IOSurface into `dst` (top-down BGRA,
    /// `dst_stride` bytes/row, `height` rows). Only the virgl/venus component implements it;
    /// it lets the headless capture display sink read frames that have no CPU transfer_read
    /// (venus zero-copy blobs only exist in the IOSurface's shared storage).
    fn read_iosurface(
        &self,
        _resource_id: u32,
        _dst: &mut [u8],
        _dst_stride: u32,
        _height: u32,
    ) -> RutabagaResult<()> {
        Err(RutabagaError::Unsupported)
    }

    /// limina: the inverse of [`Self::read_iosurface`], at the surface's own layout: `src` holds
    /// `height` rows `stride` bytes apart. A CPU write with no ordering against any renderer.
    #[cfg(target_os = "macos")]
    fn write_iosurface(
        &self,
        _resource_id: u32,
        _src: &[u8],
        _stride: u32,
        _height: u32,
    ) -> RutabagaResult<()> {
        Err(RutabagaError::Unsupported)
    }

    /// limina: a send right to the IOSurface `resource_id` is presented from, with its shape, for
    /// the embedder's own renderer to import. Only virgl implements it.
    #[cfg(target_os = "macos")]
    fn surface_port(&self, _resource_id: u32) -> RutabagaResult<(u32, SurfaceDesc)> {
        Err(RutabagaError::Unsupported)
    }

    /// limina tier-2 (macOS): the IOSurface id currently backing `resource_id`, or 0 once the
    /// surface it was created with has been freed. Only virgl implements it.
    #[cfg(target_os = "macos")]
    fn iosurface_id(&self, _resource_id: u32) -> RutabagaResult<u32> {
        Err(RutabagaError::Unsupported)
    }

    /// limina: every resource minted by [`Self::create_surface`] that still exists, with its
    /// shape read from the surface. Only virgl implements it.
    #[cfg(target_os = "macos")]
    fn embedder_surfaces(&self) -> Vec<(u32, SurfaceDesc)> {
        Vec::new()
    }

    /// limina: mint an IOSurface for the embedder's own renderer and make it a resource every
    /// context can reach (see [`Rutabaga::resource_create_surface`]). Only virgl implements it.
    #[cfg(target_os = "macos")]
    fn create_surface(
        &self,
        _resource_id: u32,
        _surface: SurfaceDesc,
    ) -> RutabagaResult<(RutabagaResource, u32)> {
        Err(RutabagaError::Unsupported)
    }

    /// limina vrend zero-copy scanout: complete what was rendered into the resource's display
    /// IOSurface before it is presented, and wait for it here. Only virgl implements it.
    fn sync_iosurface(&self, _resource_id: u32) -> RutabagaResult<()> {
        Err(RutabagaError::Unsupported)
    }

    /// limina vrend zero-copy scanout: the context whose completion the surface's contents wait
    /// on, so the caller can fence it instead of blocking in `sync_iosurface`. An error is "wait
    /// here after all". Only virgl implements it.
    #[cfg(target_os = "macos")]
    fn present_waits_on(&self, _resource_id: u32) -> RutabagaResult<u32> {
        Err(RutabagaError::Unsupported)
    }

    /// limina fence-accurate present: fence the work behind a flushed resource's contents and
    /// retire `cookie` as a present fence when it has finished. An error is "cannot be answered
    /// by a fence; present it instead". Only virgl implements it.
    #[cfg(target_os = "macos")]
    fn present_fence(&self, _resource_id: u32, _cookie: u64) -> RutabagaResult<()> {
        Err(RutabagaError::Unsupported)
    }

    /// limina: `present_fence`, copying the resource on its rendering context's queue as part of
    /// the fence, for a guest not held off its scanout. `Ok` is the surface to present instead of
    /// the resource's own; an error is "no ordered copy here; use `present_fence`", and nothing
    /// was fenced. `scanout_id` is the output it is presented on, whose copies are kept apart
    /// from every other output's. Only virgl implements it.
    #[cfg(target_os = "macos")]
    fn present_copy(
        &self,
        _resource_id: u32,
        _scanout_id: u32,
        _cookie: u64,
    ) -> RutabagaResult<u32> {
        Err(RutabagaError::Unsupported)
    }

    /// Implementations must flush the given resource to the display.
    fn resource_flush(&self, _resource_id: &mut RutabagaResource) -> RutabagaResult<()> {
        Err(RutabagaError::Unsupported)
    }

    /// Implementations must create a blob resource on success.  The memory parameters, size, and
    /// usage of the blob resource is given by `resource_create_blob`.
    fn create_blob(
        &mut self,
        _ctx_id: u32,
        _resource_id: u32,
        _resource_create_blob: ResourceCreateBlob,
        _iovec_opt: Option<Vec<RutabagaIovec>>,
        _handle_opt: Option<RutabagaHandle>,
    ) -> RutabagaResult<RutabagaResource> {
        Err(RutabagaError::Unsupported)
    }

    /// Implementations must map the blob resource on success, on the specified address and
    /// honoring prot and flags.
    fn resource_map(
        &self,
        _resource_id: u32,
        _addr: u64,
        _size: u64,
        _prot: i32,
        _flags: i32,
    ) -> RutabagaResult<()> {
        Err(RutabagaError::Unsupported)
    }

    /// Implementations must map the blob resource on success.  This is typically done by
    /// glMapBufferRange(...) or vkMapMemory.
    fn map(&self, _resource_id: u32) -> RutabagaResult<RutabagaMapping> {
        Err(RutabagaError::Unsupported)
    }

    /// Implementations must unmap the blob resource on success.  This is typically done by
    /// glUnmapBuffer(...) or vkUnmapMemory.
    fn unmap(&self, _resource_id: u32) -> RutabagaResult<()> {
        Err(RutabagaError::Unsupported)
    }

    /// Implementations must return a RutabagaHandle of the fence on success.
    fn export_fence(&self, _fence_id: u32) -> RutabagaResult<RutabagaHandle> {
        Err(RutabagaError::Unsupported)
    }

    /// Implementations must create a context for submitting commands.  The command stream of the
    /// context is determined by `context_init`.  For virgl contexts, it is a Gallium/TGSI command
    /// stream.  For gfxstream contexts, it's an autogenerated Vulkan or GLES streams.
    fn create_context(
        &self,
        _ctx_id: u32,
        _context_init: u32,
        _context_name: Option<&str>,
        _fence_handler: RutabagaFenceHandler,
    ) -> RutabagaResult<Box<dyn RutabagaContext>> {
        Err(RutabagaError::Unsupported)
    }
}

pub trait RutabagaContext {
    /// Implementations must return a RutabagaResource given the `resource_create_blob` parameters.
    fn context_create_blob(
        &mut self,
        _resource_id: u32,
        _resource_create_blob: ResourceCreateBlob,
        _handle_opt: Option<RutabagaHandle>,
    ) -> RutabagaResult<RutabagaResource> {
        Err(RutabagaError::Unsupported)
    }

    /// Implementations must handle the context-specific command stream.
    fn submit_cmd(&mut self, _commands: &mut [u8], _fence_ids: &[u64]) -> RutabagaResult<()>;

    /// Implementations may use `resource` in this context's command stream.
    fn attach(&mut self, _resource: &mut RutabagaResource);

    /// Implementations must stop using `resource` in this context's command stream.
    fn detach(&mut self, _resource: &RutabagaResource);

    /// Implementations must create a fence on specified `ring_idx` in `fence`.  This
    /// allows for multiple synchronizations timelines per RutabagaContext.
    fn context_create_fence(&mut self, _fence: RutabagaFence) -> RutabagaResult<()> {
        Err(RutabagaError::Unsupported)
    }

    /// Implementations must return the component type associated with the context.
    fn component_type(&self) -> RutabagaComponentType;
}

#[derive(Copy, Clone)]
struct RutabagaCapsetInfo {
    pub capset_id: u32,
    pub component: RutabagaComponentType,
    pub name: &'static str,
}

const RUTABAGA_CAPSETS: [RutabagaCapsetInfo; 9] = [
    RutabagaCapsetInfo {
        capset_id: RUTABAGA_CAPSET_VIRGL,
        component: RutabagaComponentType::VirglRenderer,
        name: "virgl",
    },
    RutabagaCapsetInfo {
        capset_id: RUTABAGA_CAPSET_VIRGL2,
        component: RutabagaComponentType::VirglRenderer,
        name: "virgl2",
    },
    RutabagaCapsetInfo {
        capset_id: RUTABAGA_CAPSET_GFXSTREAM_VULKAN,
        component: RutabagaComponentType::Gfxstream,
        name: "gfxstream-vulkan",
    },
    RutabagaCapsetInfo {
        capset_id: RUTABAGA_CAPSET_VENUS,
        component: RutabagaComponentType::VirglRenderer,
        name: "venus",
    },
    RutabagaCapsetInfo {
        capset_id: RUTABAGA_CAPSET_CROSS_DOMAIN,
        component: RutabagaComponentType::CrossDomain,
        name: "cross-domain",
    },
    RutabagaCapsetInfo {
        capset_id: RUTABAGA_CAPSET_DRM,
        component: RutabagaComponentType::VirglRenderer,
        name: "drm",
    },
    RutabagaCapsetInfo {
        capset_id: RUTABAGA_CAPSET_GFXSTREAM_MAGMA,
        component: RutabagaComponentType::Gfxstream,
        name: "gfxstream-magma",
    },
    RutabagaCapsetInfo {
        capset_id: RUTABAGA_CAPSET_GFXSTREAM_GLES,
        component: RutabagaComponentType::Gfxstream,
        name: "gfxstream-gles",
    },
    RutabagaCapsetInfo {
        capset_id: RUTABAGA_CAPSET_GFXSTREAM_COMPOSER,
        component: RutabagaComponentType::Gfxstream,
        name: "gfxstream-composer",
    },
];

pub fn calculate_capset_mask<'a, I: Iterator<Item = &'a str>>(context_names: I) -> u64 {
    let mut capset_mask = 0;
    for name in context_names {
        if let Some(capset) = RUTABAGA_CAPSETS.iter().find(|capset| capset.name == name) {
            capset_mask |= 1 << capset.capset_id;
        };
    }

    capset_mask
}

pub fn calculate_capset_names(capset_mask: u64) -> Vec<String> {
    RUTABAGA_CAPSETS
        .iter()
        .filter(|capset| capset_mask & (1 << capset.capset_id) != 0)
        .map(|capset| capset.name.to_string())
        .collect()
}

fn calculate_component(component_mask: u8) -> RutabagaResult<RutabagaComponentType> {
    if component_mask.count_ones() != 1 {
        return Err(RutabagaError::SpecViolation("can't infer single component"));
    }

    match component_mask.trailing_zeros() {
        0 => Ok(RutabagaComponentType::Rutabaga2D),
        1 => Ok(RutabagaComponentType::VirglRenderer),
        2 => Ok(RutabagaComponentType::Gfxstream),
        3 => Ok(RutabagaComponentType::CrossDomain),
        _ => Err(RutabagaError::InvalidComponent),
    }
}

/// The global libary handle used to query capability sets, create resources and contexts.
///
/// Currently, Rutabaga only supports one default component.  Many components running at the
/// same time is a stretch goal of Rutabaga GFX.
///
/// Not thread-safe, but can be made so easily.  Making non-Rutabaga, C/C++ components
/// thread-safe is more difficult.
pub struct Rutabaga {
    resources: Map<u32, RutabagaResource>,
    contexts: Map<u32, Box<dyn RutabagaContext>>,
    // Declare components after resources and contexts such that it is dropped last.
    components: Map<RutabagaComponentType, Box<dyn RutabagaComponent>>,
    default_component: RutabagaComponentType,
    capset_info: Vec<RutabagaCapsetInfo>,
    fence_handler: RutabagaFenceHandler,
}

impl Rutabaga {
    /// Take a snapshot of Rutabaga's current state. The snapshot is serialized into an opaque byte
    /// stream and written to `w`.
    ///
    /// Only supports Mode2D.
    pub fn snapshot(&self, w: &mut impl Write) -> RutabagaResult<()> {
        // We current only support snapshotting Rutabaga2D.
        if !(self.contexts.is_empty()
            && self
                .components
                .keys()
                .all(|t| *t == RutabagaComponentType::Rutabaga2D)
            && self.default_component == RutabagaComponentType::Rutabaga2D
            && self.capset_info.is_empty())
        {
            return Err(RutabagaError::Unsupported);
        }
        let snapshot = RutabagaSnapshot {
            resources: self
                .resources
                .iter()
                .map(|(i, r)| {
                    if !(r.handle.is_none()
                        && !r.blob
                        && r.blob_mem == 0
                        && r.blob_flags == 0
                        && r.map_info.is_none()
                        && r.info_3d.is_none()
                        && r.vulkan_info.is_none()
                        && r.component_mask == 1 << (RutabagaComponentType::Rutabaga2D as u8)
                        && r.mapping.is_none())
                    {
                        return Err(RutabagaError::Unsupported);
                    }
                    let info = r.info_2d.as_ref().ok_or(RutabagaError::Unsupported)?;
                    assert_eq!(
                        usize::try_from(info.width * info.height * 4).unwrap(),
                        info.host_mem.len()
                    );
                    assert_eq!(usize::try_from(r.size).unwrap(), info.host_mem.len());
                    let s = RutabagaResourceSnapshot {
                        resource_id: r.resource_id,
                        width: info.width,
                        height: info.height,
                    };
                    Ok((*i, s))
                })
                .collect::<RutabagaResult<_>>()?,
        };

        snapshot.serialize_to(w).map_err(RutabagaError::IoError)
    }

    /// Restore Rutabaga to a previously snapshot'd state.
    ///
    /// Snapshotting on one host machine and then restoring on another ("host migration") might
    /// work for very similar machines but isn't explicitly supported yet.
    ///
    /// Rutabaga will recreate resources internally, but it's the VMM's responsibility to re-attach
    /// backing iovecs and re-map the memory after re-creation. Specifically:
    ///
    /// * Mode2D
    ///    * The VMM must call `Rutabaga::attach_backing` calls for all resources that had backing
    ///      memory at the time of the snapshot.
    /// * ModeVirglRenderer
    ///    * Not supported.
    /// * ModeGfxstream
    ///    * Not supported.
    ///
    /// NOTES: This is required because the pointers to backing memory aren't stable, help from the
    /// VMM is necessary. In an alternative approach, the VMM could supply Rutabaga with callbacks
    /// to translate to/from stable guest physical addresses, but it is unclear how well that
    /// approach would scale to support 3D modes, which have others problems that require VMM help,
    /// like resource handles.
    pub fn restore(&mut self, r: &mut impl Read) -> RutabagaResult<()> {
        let snapshot = RutabagaSnapshot::deserialize_from(r).map_err(RutabagaError::IoError)?;

        // We currently only support restoring to a fresh Rutabaga2D instance.
        if !(self.resources.is_empty()
            && self.contexts.is_empty()
            && self
                .components
                .keys()
                .all(|t| *t == RutabagaComponentType::Rutabaga2D)
            && self.default_component == RutabagaComponentType::Rutabaga2D
            && self.capset_info.is_empty())
        {
            return Err(RutabagaError::Unsupported);
        }
        self.resources = snapshot
            .resources
            .into_iter()
            .map(|(i, s)| {
                let size = u64::from(s.width * s.height * 4);
                let r = RutabagaResource {
                    resource_id: s.resource_id,
                    handle: None,
                    blob: false,
                    blob_mem: 0,
                    blob_flags: 0,
                    map_info: None,
                    #[cfg(target_os = "macos")]
                    map_ptr: None,
                    info_2d: Some(Rutabaga2DInfo {
                        width: s.width,
                        height: s.height,
                        host_mem: vec![0; usize::try_from(size).unwrap()],
                    }),
                    info_3d: None,
                    vulkan_info: None,
                    // NOTE: `RutabagaResource::backing_iovecs` isn't snapshotted because the
                    // pointers won't be valid at restore time, see the `Rutabaga::restore` doc. If
                    // the client doesn't attach new iovecs, the restored resource will behave as
                    // if they had been detached (instead of segfaulting on the stale iovec
                    // pointers).
                    backing_iovecs: None,
                    component_mask: 1 << (RutabagaComponentType::Rutabaga2D as u8),
                    size,
                    mapping: None,
                };
                (i, r)
            })
            .collect();

        Ok(())
    }

    fn capset_id_to_component_type(&self, capset_id: u32) -> RutabagaResult<RutabagaComponentType> {
        let component = self
            .capset_info
            .iter()
            .find(|capset_info| capset_info.capset_id == capset_id)
            .ok_or(RutabagaError::InvalidCapset)?
            .component;

        Ok(component)
    }

    fn capset_index_to_component_info(&self, index: u32) -> RutabagaResult<RutabagaCapsetInfo> {
        let idx = index as usize;
        if idx >= self.capset_info.len() {
            return Err(RutabagaError::InvalidCapset);
        }

        Ok(self.capset_info[idx])
    }

    /// Gets the version and size for the capabilty set `index`.
    pub fn get_capset_info(&self, index: u32) -> RutabagaResult<(u32, u32, u32)> {
        let capset_info = self.capset_index_to_component_info(index)?;

        let component = self
            .components
            .get(&capset_info.component)
            .ok_or(RutabagaError::InvalidComponent)?;

        let (capset_version, capset_size) = component.get_capset_info(capset_info.capset_id);
        Ok((capset_info.capset_id, capset_version, capset_size))
    }

    /// Gets the capability set for the `capset_id` and `version`.
    /// Each capability set is associated with a context type, which is associated
    /// with a rutabaga component.
    pub fn get_capset(&self, capset_id: u32, version: u32) -> RutabagaResult<Vec<u8>> {
        // The default workaround is just until context types are fully supported in all
        // Google kernels.
        let component_type = self
            .capset_id_to_component_type(capset_id)
            .unwrap_or(self.default_component);

        let component = self
            .components
            .get(&component_type)
            .ok_or(RutabagaError::InvalidComponent)?;

        Ok(component.get_capset(capset_id, version))
    }

    /// Gets the number of capsets
    pub fn get_num_capsets(&self) -> u32 {
        self.capset_info.len() as u32
    }

    /// Forces context zero for the default rutabaga component.
    pub fn force_ctx_0(&self) {
        if let Some(component) = self.components.get(&self.default_component) {
            component.force_ctx_0();
        }
    }

    /// limina M9.3 diagnostics: dump the default component's live context/resource
    /// tables to the log, prefixed with rutabaga's own view (which ctx/resource ids
    /// the *translation layer* believes exist — a fresh renderer after a snapshot
    /// restore should show both views empty while the guest submits old ids).
    /// Must be called on the renderer thread.
    pub fn limina_dump_state(&self) {
        let ctx_ids: Vec<u32> = self.contexts.keys().copied().collect();
        let res_ids: Vec<u32> = self.resources.keys().copied().collect();
        log::warn!(
            "[GPUTRACE] rutabaga state: {} contexts {:?}, {} resources (ids {:?}{})",
            ctx_ids.len(),
            ctx_ids,
            res_ids.len(),
            &res_ids[..res_ids.len().min(32)],
            if res_ids.len() > 32 { " …" } else { "" }
        );
        if let Some(component) = self.components.get(&self.default_component) {
            component.limina_dump_state();
        }
    }

    /// limina: settle the default component's hardware decodes before a snapshot. See
    /// [`RutabagaComponent::limina_settle_video`].
    pub fn limina_settle_video(&self) {
        if let Some(component) = self.components.get(&self.default_component) {
            component.limina_settle_video();
        }
    }

    /// limina: the snapshot hooks, on the default component. Renderer-thread-only, like the dump
    /// above. See [`RutabagaComponent`].
    pub fn limina_journal_seq(&self, ctx_id: u32) -> u64 {
        self.components
            .get(&self.default_component)
            .map(|c| c.limina_journal_seq(ctx_id))
            .unwrap_or(0)
    }

    pub fn limina_journal_unpin(&self, ctx_id: u32, key: u64) {
        if let Some(c) = self.components.get(&self.default_component) {
            c.limina_journal_unpin(ctx_id, key);
        }
    }

    pub fn limina_context_snapshot(
        &self,
        ctx_id: u32,
        sink: &mut dyn ContextPartSink,
    ) -> Result<ContextCaptured, ContextNotCaptured> {
        self.components
            .get(&self.default_component)
            .ok_or(ContextNotCaptured::NotHere)?
            .limina_context_snapshot(ctx_id, sink)
    }

    pub fn limina_context_restore_begin(&self, ctx_id: u32, parts: &[ContextPart<'_>]) -> bool {
        self.components
            .get(&self.default_component)
            .is_some_and(|c| c.limina_context_restore_begin(ctx_id, parts))
    }

    pub fn limina_context_replay_upto(&self, ctx_id: u32, upto: u64) -> bool {
        self.components
            .get(&self.default_component)
            .is_some_and(|c| c.limina_context_replay_upto(ctx_id, upto))
    }

    pub fn limina_context_restore_end(
        &self,
        ctx_id: u32,
        parts: &[ContextPart<'_>],
    ) -> Option<ContextRebuilt> {
        self.components
            .get(&self.default_component)
            .and_then(|c| c.limina_context_restore_end(ctx_id, parts))
    }

    pub fn limina_context_restore_contents(
        &self,
        ctx_id: u32,
        parts: &[ContextPart<'_>],
    ) -> Option<ContextRebuilt> {
        self.components
            .get(&self.default_component)
            .and_then(|c| c.limina_context_restore_contents(ctx_id, parts))
    }

    /// Creates a fence with the given `fence`.
    /// If the flags include RUTABAGA_FLAG_INFO_RING_IDX, then the fence is created on a
    /// specific timeline on the specific context.
    pub fn create_fence(&mut self, fence: RutabagaFence) -> RutabagaResult<()> {
        if fence.flags & RUTABAGA_FLAG_INFO_RING_IDX != 0 {
            let ctx = self
                .contexts
                .get_mut(&fence.ctx_id)
                .ok_or(RutabagaError::InvalidContextId)?;

            ctx.context_create_fence(fence)?;
        } else {
            let component = self
                .components
                .get_mut(&self.default_component)
                .ok_or(RutabagaError::InvalidComponent)?;

            component.create_fence(fence)?;
        }

        Ok(())
    }

    /// Polls the default rutabaga component.
    pub fn event_poll(&self) {
        if let Some(component) = self.components.get(&self.default_component) {
            component.event_poll();
        }
    }

    /// Returns a pollable descriptor for the default rutabaga component. In practice, it is only
    /// not None if the default component is virglrenderer.
    pub fn poll_descriptor(&self) -> Option<SafeDescriptor> {
        let component = self.components.get(&self.default_component).or(None)?;
        component.poll_descriptor()
    }

    /// Creates a resource with the `resource_create_3d` metadata.
    pub fn resource_create_3d(
        &mut self,
        resource_id: u32,
        resource_create_3d: ResourceCreate3D,
    ) -> RutabagaResult<()> {
        let component = self
            .components
            .get_mut(&self.default_component)
            .ok_or(RutabagaError::InvalidComponent)?;

        if self.resources.contains_key(&resource_id) {
            return Err(RutabagaError::InvalidResourceId);
        }

        let resource = component.create_3d(resource_id, resource_create_3d)?;
        self.resources.insert(resource_id, resource);
        Ok(())
    }

    /// Attaches `vecs` to the resource.
    pub fn attach_backing(
        &mut self,
        resource_id: u32,
        mut vecs: Vec<RutabagaIovec>,
    ) -> RutabagaResult<()> {
        let component = self
            .components
            .get_mut(&self.default_component)
            .ok_or(RutabagaError::InvalidComponent)?;

        let resource = self
            .resources
            .get_mut(&resource_id)
            .ok_or(RutabagaError::InvalidResourceId)?;

        component.attach_backing(resource_id, &mut vecs)?;
        resource.backing_iovecs = Some(vecs);
        Ok(())
    }

    /// Detaches any previously attached iovecs from the resource.
    pub fn detach_backing(&mut self, resource_id: u32) -> RutabagaResult<()> {
        let component = self
            .components
            .get_mut(&self.default_component)
            .ok_or(RutabagaError::InvalidComponent)?;

        let resource = self
            .resources
            .get_mut(&resource_id)
            .ok_or(RutabagaError::InvalidResourceId)?;

        component.detach_backing(resource_id);
        resource.backing_iovecs = None;
        Ok(())
    }

    /// Releases guest kernel reference on the resource.
    pub fn unref_resource(&mut self, resource_id: u32) -> RutabagaResult<()> {
        let component = self
            .components
            .get_mut(&self.default_component)
            .ok_or(RutabagaError::InvalidComponent)?;

        self.resources
            .remove(&resource_id)
            .ok_or(RutabagaError::InvalidResourceId)?;

        component.unref_resource(resource_id);
        Ok(())
    }

    /// For HOST3D_GUEST resources, copies from the attached iovecs to the host resource.  For
    /// HOST3D resources, this may flush caches, though this feature is unused by guest userspace.
    pub fn transfer_write(
        &mut self,
        ctx_id: u32,
        resource_id: u32,
        transfer: Transfer3D,
    ) -> RutabagaResult<()> {
        let component = self
            .components
            .get(&self.default_component)
            .ok_or(RutabagaError::InvalidComponent)?;

        let resource = self
            .resources
            .get_mut(&resource_id)
            .ok_or(RutabagaError::InvalidResourceId)?;

        component.transfer_write(ctx_id, resource, transfer)
    }

    /// 1) If specified, copies to `buf` from the host resource.
    /// 2) Otherwise, for HOST3D_GUEST resources, copies to the attached iovecs from the host
    ///    resource.  For HOST3D resources, this may invalidate caches, though this feature is
    ///    unused by guest userspace.
    pub fn transfer_read(
        &mut self,
        ctx_id: u32,
        resource_id: u32,
        transfer: Transfer3D,
        buf: Option<IoSliceMut>,
    ) -> RutabagaResult<()> {
        let component = self
            .components
            .get(&self.default_component)
            .ok_or(RutabagaError::InvalidComponent)?;

        let resource = self
            .resources
            .get_mut(&resource_id)
            .ok_or(RutabagaError::InvalidResourceId)?;

        component.transfer_read(ctx_id, resource, transfer, buf)
    }

    pub fn resource_flush(&mut self, resource_id: u32) -> RutabagaResult<()> {
        let component = self
            .components
            .get(&self.default_component)
            .ok_or(RutabagaError::Unsupported)?;

        let resource = self
            .resources
            .get_mut(&resource_id)
            .ok_or(RutabagaError::InvalidResourceId)?;

        component.resource_flush(resource)
    }

    /// Creates a blob resource with the `ctx_id` and `resource_create_blob` metadata.
    /// Associates `iovecs` with the resource, if there are any.  Associates externally
    /// created `handle` with the resource, if there is any.
    pub fn resource_create_blob(
        &mut self,
        ctx_id: u32,
        resource_id: u32,
        resource_create_blob: ResourceCreateBlob,
        iovecs: Option<Vec<RutabagaIovec>>,
        handle: Option<RutabagaHandle>,
    ) -> RutabagaResult<()> {
        if self.resources.contains_key(&resource_id) {
            return Err(RutabagaError::InvalidResourceId);
        }

        let component = self
            .components
            .get_mut(&self.default_component)
            .ok_or(RutabagaError::InvalidComponent)?;

        let mut context = None;
        // For the cross-domain context, we'll need to create the blob resource via a home-grown
        // rutabaga context rather than one from an external C/C++ component.  Use `ctx_id` and
        // the component type if it happens to be a cross-domain context.
        if ctx_id > 0 {
            let ctx = self
                .contexts
                .get_mut(&ctx_id)
                .ok_or(RutabagaError::InvalidContextId)?;

            if ctx.component_type() == RutabagaComponentType::CrossDomain {
                context = Some(ctx);
            }
        }

        let resource = match context {
            Some(ctx) => ctx.context_create_blob(resource_id, resource_create_blob, handle)?,
            None => {
                component.create_blob(ctx_id, resource_id, resource_create_blob, iovecs, handle)?
            }
        };

        self.resources.insert(resource_id, resource);
        Ok(())
    }

    pub fn resource_map(
        &mut self,
        resource_id: u32,
        addr: u64,
        size: u64,
        prot: i32,
        flags: i32,
    ) -> RutabagaResult<()> {
        let resource = self
            .resources
            .get_mut(&resource_id)
            .ok_or(RutabagaError::InvalidResourceId)?;

        let component_type = calculate_component(resource.component_mask)?;
        if component_type == RutabagaComponentType::CrossDomain {
            resource.mapping = None;
            return Ok(());
        }

        let component = self
            .components
            .get(&component_type)
            .ok_or(RutabagaError::InvalidComponent)?;

        component.resource_map(resource_id, addr, size, prot, flags)
    }

    /// Returns a memory mapping of the blob resource.
    pub fn map(&mut self, resource_id: u32) -> RutabagaResult<RutabagaMapping> {
        let resource = self
            .resources
            .get_mut(&resource_id)
            .ok_or(RutabagaError::InvalidResourceId)?;

        let component_type = calculate_component(resource.component_mask)?;
        if component_type == RutabagaComponentType::CrossDomain {
            let handle_opt = resource.handle.take();
            match handle_opt {
                Some(handle) => {
                    if handle.handle_type != RUTABAGA_MEM_HANDLE_TYPE_SHM {
                        return Err(RutabagaError::SpecViolation(
                            "expected a shared memory handle",
                        ));
                    }

                    let clone = handle.try_clone()?;
                    let resource_size: usize = resource.size.try_into()?;
                    let map_info = resource
                        .map_info
                        .ok_or(RutabagaError::SpecViolation("no map info available"))?;

                    // Creating the mapping closes the cloned descriptor.
                    let mapping = MemoryMapping::from_safe_descriptor(
                        clone.os_handle,
                        resource_size,
                        map_info,
                    )?;
                    let rutabaga_mapping = mapping.as_rutabaga_mapping();
                    resource.handle = Some(handle);
                    resource.mapping = Some(mapping);

                    return Ok(rutabaga_mapping);
                }
                None => return Err(RutabagaError::SpecViolation("expected a handle to map")),
            }
        }

        let component = self
            .components
            .get(&component_type)
            .ok_or(RutabagaError::InvalidComponent)?;

        component.map(resource_id)
    }

    /// Unmaps the blob resource from the default component
    pub fn unmap(&mut self, resource_id: u32) -> RutabagaResult<()> {
        let resource = self
            .resources
            .get_mut(&resource_id)
            .ok_or(RutabagaError::InvalidResourceId)?;

        let component_type = calculate_component(resource.component_mask)?;
        if component_type == RutabagaComponentType::CrossDomain {
            resource.mapping = None;
            return Ok(());
        }

        let component = self
            .components
            .get(&component_type)
            .ok_or(RutabagaError::InvalidComponent)?;

        component.unmap(resource_id)
    }

    /// Returns the `map_info` of the blob resource. The valid values for `map_info`
    /// are defined in the virtio-gpu spec.
    pub fn map_info(&self, resource_id: u32) -> RutabagaResult<u32> {
        let resource = self
            .resources
            .get(&resource_id)
            .ok_or(RutabagaError::InvalidResourceId)?;

        resource
            .map_info
            .ok_or(RutabagaError::SpecViolation("no map info available"))
    }

    /// Returns the `map_ptr` of the blob resource.
    #[cfg(target_os = "macos")]
    pub fn map_ptr(&self, resource_id: u32) -> RutabagaResult<u64> {
        let resource = self
            .resources
            .get(&resource_id)
            .ok_or(RutabagaError::InvalidResourceId)?;

        resource
            .map_ptr
            .ok_or(RutabagaError::SpecViolation("no map ptr available"))
    }

    /// limina tier-2: returns the IOSurface id currently backing a scanout resource, or an error
    /// if it is not IOSurface-backed. Used by SET_SCANOUT/SET_SCANOUT_BLOB to present the surface
    /// zero-copy instead of reading the SHM carrier. NOT a release key -- a release undoes a
    /// publish, so it is keyed on the id that was published (`VirtioGpuResource`).
    ///
    /// Asks the renderer every time, deliberately. This used to answer from an id stamped on the
    /// `RutabagaResource` at create, but the surface's owner (a venus `VkImage`, a vrend resource)
    /// can free it while the resource lives on, and an IOSurface id is reusable the moment its
    /// surface dies -- so a stamped id could name a stranger's surface. virglrenderer zeroes its
    /// own cached copy when it frees a surface, so this answers 0 exactly then, and every caller
    /// already treats 0 as "not IOSurface-backed".
    /// limina: a resource whose storage is an IOSurface minted for a renderer of the embedder's
    /// own, which renders into it out of this process (limina's Metal transport). Any context
    /// reaches it as a share of the surface: vrend adopts it as a texture's storage, venus
    /// imports it. Returns a send right for the surface, the caller's to move to that renderer.
    #[cfg(target_os = "macos")]
    pub fn resource_create_surface(
        &mut self,
        resource_id: u32,
        surface: SurfaceDesc,
    ) -> RutabagaResult<u32> {
        if self.resources.contains_key(&resource_id) {
            return Err(RutabagaError::InvalidResourceId);
        }
        let component = self
            .components
            .get(&self.default_component)
            .ok_or(RutabagaError::InvalidComponent)?;
        let (resource, port) = component.create_surface(resource_id, surface)?;
        self.resources.insert(resource_id, resource);
        Ok(port)
    }

    /// The surface resource `resource_id` is presented from, by send right, with its shape.
    #[cfg(target_os = "macos")]
    pub fn resource_surface_port(&self, resource_id: u32) -> RutabagaResult<(u32, SurfaceDesc)> {
        if !self.resources.contains_key(&resource_id) {
            return Err(RutabagaError::InvalidResourceId);
        }
        let component = self
            .components
            .get(&self.default_component)
            .ok_or(RutabagaError::InvalidComponent)?;
        component.surface_port(resource_id)
    }

    /// The surfaces [`Self::resource_create_surface`] minted that still exist, by resource, with
    /// their shapes: what a snapshot carries to make them again.
    #[cfg(target_os = "macos")]
    pub fn embedder_surfaces(&self) -> Vec<(u32, SurfaceDesc)> {
        self.components
            .get(&self.default_component)
            .map(|c| c.embedder_surfaces())
            .unwrap_or_default()
    }

    #[cfg(target_os = "macos")]
    pub fn iosurface_id(&self, resource_id: u32) -> RutabagaResult<u32> {
        let component = self
            .components
            .get(&self.default_component)
            .ok_or(RutabagaError::InvalidComponent)?;

        component.iosurface_id(resource_id)
    }

    /// limina: copy a scanout resource's presented IOSurface into `dst` (top-down BGRA,
    /// `dst_stride` bytes/row, `height` rows). Dispatches to the component — only virgl/venus
    /// implements it. The headless capture display sink uses this because venus zero-copy blobs
    /// have no CPU transfer_read; the frame only lives in the IOSurface's shared storage.
    pub fn read_iosurface(
        &self,
        resource_id: u32,
        dst: &mut [u8],
        dst_stride: u32,
        height: u32,
    ) -> RutabagaResult<()> {
        let component = self
            .components
            .get(&self.default_component)
            .ok_or(RutabagaError::InvalidComponent)?;

        component.read_iosurface(resource_id, dst, dst_stride, height)
    }

    /// limina: writes `height` rows, `stride` bytes apart, into the surface `resource_id` is
    /// presented from. Nothing may be drawing into it or reading it meanwhile.
    #[cfg(target_os = "macos")]
    pub fn write_iosurface(
        &self,
        resource_id: u32,
        src: &[u8],
        stride: u32,
        height: u32,
    ) -> RutabagaResult<()> {
        let component = self
            .components
            .get(&self.default_component)
            .ok_or(RutabagaError::InvalidComponent)?;
        component.write_iosurface(resource_id, src, stride, height)
    }

    /// limina vrend zero-copy scanout: complete a vrend scanout's renders, waiting here. Call
    /// before presenting the id for a scanout that needs it (plain SET_SCANOUT resources — venus
    /// blobs render into the surface directly and never need it).
    ///
    /// This waits on the thread that calls it, which is the one servicing virtio-gpu for every
    /// guest context. Prefer `present_waits_on` where the frame can be parked: same wait, another
    /// thread.
    #[cfg(target_os = "macos")]
    pub fn sync_iosurface(&self, resource_id: u32) -> RutabagaResult<()> {
        let component = self
            .components
            .get(&self.default_component)
            .ok_or(RutabagaError::InvalidComponent)?;

        component.sync_iosurface(resource_id)
    }

    /// limina vrend zero-copy scanout: the context whose completion a scanout's contents wait on.
    ///
    /// Fence that context, present when the fence retires, and the same work is waited for without
    /// this thread stopping. An error means it cannot be done that way for this resource and
    /// `sync_iosurface` is the answer.
    #[cfg(target_os = "macos")]
    pub fn present_waits_on(&self, resource_id: u32) -> RutabagaResult<u32> {
        let component = self
            .components
            .get(&self.default_component)
            .ok_or(RutabagaError::InvalidComponent)?;

        component.present_waits_on(resource_id)
    }

    /// limina fence-accurate present: fence what produced a flushed resource's contents.
    ///
    /// The frame parked on `cookie` is shown when the fence retires, which is true GPU
    /// completion. An error means this present cannot be answered by a fence and the frame
    /// should be shown now.
    #[cfg(target_os = "macos")]
    pub fn present_fence(&self, resource_id: u32, cookie: u64) -> RutabagaResult<()> {
        let component = self
            .components
            .get(&self.default_component)
            .ok_or(RutabagaError::InvalidComponent)?;

        component.present_fence(resource_id, cookie)
    }

    /// limina: fence what produced a flushed resource's contents and copy them, in order with the
    /// guest's later work, into a surface of the renderer's own. `Ok` names that surface; the
    /// frame parked on `cookie` shows it when the fence retires. An error means no ordered copy
    /// could be taken, nothing was fenced, and the caller should use `present_fence`.
    /// `scanout_id` is the output the resource is presented on.
    #[cfg(target_os = "macos")]
    pub fn present_copy(
        &self,
        resource_id: u32,
        scanout_id: u32,
        cookie: u64,
    ) -> RutabagaResult<u32> {
        let component = self
            .components
            .get(&self.default_component)
            .ok_or(RutabagaError::InvalidComponent)?;

        component.present_copy(resource_id, scanout_id, cookie)
    }

    /// Returns the `vulkan_info` of the blob resource, which consists of the physical device
    /// index and memory index associated with the resource.
    pub fn vulkan_info(&self, resource_id: u32) -> RutabagaResult<VulkanInfo> {
        let resource = self
            .resources
            .get(&resource_id)
            .ok_or(RutabagaError::InvalidResourceId)?;

        resource.vulkan_info.ok_or(RutabagaError::InvalidVulkanInfo)
    }

    /// Returns the 3D info associated with the resource, if any.
    pub fn query(&self, resource_id: u32) -> RutabagaResult<Resource3DInfo> {
        let resource = self
            .resources
            .get(&resource_id)
            .ok_or(RutabagaError::InvalidResourceId)?;

        resource
            .info_3d
            .ok_or(RutabagaError::SpecViolation("no 3d info available"))
    }

    /// Exports a blob resource.  See virtio-gpu spec for blob flag use flags.
    pub fn export_blob(&mut self, resource_id: u32) -> RutabagaResult<RutabagaHandle> {
        let resource = self
            .resources
            .get_mut(&resource_id)
            .ok_or(RutabagaError::InvalidResourceId)?;

        // We can inspect blob flags only once guest minigbm is fully transitioned to blob.
        let share_mask = RUTABAGA_BLOB_FLAG_USE_SHAREABLE | RUTABAGA_BLOB_FLAG_USE_CROSS_DEVICE;
        let shareable = (resource.blob_flags & share_mask != 0) || !resource.blob;

        let opt = resource.handle.take();

        match (opt, shareable) {
            (Some(handle), true) => {
                let clone = handle.try_clone()?;
                resource.handle = Some(handle);
                Ok(clone)
            }
            (Some(handle), false) => {
                // Exactly one strong reference in this case.
                let hnd =
                    Arc::try_unwrap(handle).map_err(|_| RutabagaError::InvalidRutabagaHandle)?;
                Ok(hnd)
            }
            _ => Err(RutabagaError::InvalidRutabagaHandle),
        }
    }

    /// Exports the given fence for import into other processes.
    pub fn export_fence(&self, fence_id: u32) -> RutabagaResult<RutabagaHandle> {
        let component = self
            .components
            .get(&self.default_component)
            .ok_or(RutabagaError::InvalidComponent)?;

        component.export_fence(fence_id)
    }

    /// Creates a context with the given `ctx_id` and `context_init` variable.
    /// `context_init` is used to determine which rutabaga component creates the context.
    pub fn create_context(
        &mut self,
        ctx_id: u32,
        context_init: u32,
        context_name: Option<&str>,
    ) -> RutabagaResult<()> {
        // The default workaround is just until context types are fully supported in all
        // Google kernels.
        let capset_id = context_init & RUTABAGA_CONTEXT_INIT_CAPSET_ID_MASK;
        let component_type = self
            .capset_id_to_component_type(capset_id)
            .unwrap_or(self.default_component);

        let component = self
            .components
            .get_mut(&component_type)
            .ok_or(RutabagaError::InvalidComponent)?;

        if self.contexts.contains_key(&ctx_id) {
            return Err(RutabagaError::InvalidContextId);
        }

        let ctx = component.create_context(
            ctx_id,
            context_init,
            context_name,
            self.fence_handler.clone(),
        )?;
        self.contexts.insert(ctx_id, ctx);
        Ok(())
    }

    /// Destroys the context given by `ctx_id`.
    pub fn destroy_context(&mut self, ctx_id: u32) -> RutabagaResult<()> {
        self.contexts
            .remove(&ctx_id)
            .ok_or(RutabagaError::InvalidContextId)?;
        Ok(())
    }

    /// limina (dirty-reset hardening): drop ALL live contexts and resources without tearing down
    /// the process-global renderer/components or capset state. On a *dirty* virtio-gpu device
    /// reset — a guest compositor that crashed mid-teardown (the reset to device-status 0 races
    /// the in-flight `CTX_DESTROY`s and they never drain), or a firmware→kernel hand-off — the
    /// guest's contexts/resources survive in this init-once singleton renderer. The re-initialized
    /// guest then re-creates contexts/resources with the same ids it re-assigns from zero, which
    /// collide with the leaked ids: `create_context` / `resource_create_*` hit their
    /// `contains_key` guards and fail (`InvalidContextId` / `InvalidResourceId`), cascade-crashing
    /// the recovering session's GPU clients. Clearing here lets the next session start as clean as
    /// a fresh boot. Must run on the renderer's own thread-bound thread — `reset_session` does.
    /// (On a *clean* reset both maps are already empty, so this is a no-op.)
    pub fn reset_session_state(&mut self) {
        // Contexts first — the field drop order is contexts-before-resources, and a context may
        // reference attached resources. `destroy_context` is just a map removal (the GPU-side
        // context tears down in the `Box<dyn RutabagaContext>` Drop), so `clear()` is identical to
        // destroying every context.
        self.contexts.clear();
        // Resources need the component notified too (`unref_resource` removes from the map AND
        // calls `component.unref_resource`); a bare `clear()` would leak the renderer-side
        // resource. Snapshot the ids first to avoid borrowing `self.resources` while we mutate it.
        let resource_ids: Vec<u32> = self.resources.keys().copied().collect();
        for resource_id in resource_ids {
            let _ = self.unref_resource(resource_id);
        }
    }

    /// Attaches the resource given by `resource_id` to the context given by `ctx_id`.
    pub fn context_attach_resource(&mut self, ctx_id: u32, resource_id: u32) -> RutabagaResult<()> {
        // In limina's coexist GPU mode the 2D scanout resources (the boot framebuffer, fbcon)
        // live in the software-2D path, not in this 3D renderer's resource map. The guest kernel
        // still issues CTX_ATTACH_RESOURCE for them against its 3D context; that attach has no 3D
        // resource to bind and doesn't need one (the 2D path serves the resource directly), so a
        // missing endpoint is an idempotent no-op rather than an error — returning one only
        // surfaces a benign ErrUnspec dmesg line in the guest. Real 3D resources are present in
        // the map and attach normally.
        let Some(resource) = self.resources.get_mut(&resource_id) else {
            return Ok(());
        };
        let Some(ctx) = self.contexts.get_mut(&ctx_id) else {
            return Ok(());
        };

        ctx.attach(resource);
        Ok(())
    }

    /// Detaches the resource given by `resource_id` from the context given by `ctx_id`.
    pub fn context_detach_resource(&mut self, ctx_id: u32, resource_id: u32) -> RutabagaResult<()> {
        // Detaching a resource whose context — or the resource itself — has already been torn
        // down is a no-op, not an error: the attachment we would remove is already gone. The
        // guest legitimately races CTX_DETACH_RESOURCE against context/resource destruction at
        // teardown; erroring there only surfaces a benign ErrUnspec dmesg line in the guest.
        // Treat the missing-endpoint case as idempotent success.
        let Some(resource) = self.resources.get_mut(&resource_id) else {
            return Ok(());
        };
        let Some(ctx) = self.contexts.get_mut(&ctx_id) else {
            return Ok(());
        };

        ctx.detach(resource);
        Ok(())
    }

    /// submits `commands` to the context given by `ctx_id`.
    pub fn submit_command(
        &mut self,
        ctx_id: u32,
        commands: &mut [u8],
        fence_ids: &[u64],
    ) -> RutabagaResult<()> {
        let ctx = self
            .contexts
            .get_mut(&ctx_id)
            .ok_or(RutabagaError::InvalidContextId)?;

        ctx.submit_cmd(commands, fence_ids)
    }
}

/// Rutabaga Builder, following the Rust builder pattern.
#[derive(Clone)]
pub struct RutabagaBuilder {
    display_width: u32,
    display_height: u32,
    default_component: RutabagaComponentType,
    gfxstream_flags: GfxstreamFlags,
    virglrenderer_flags: VirglRendererFlags,
    capset_mask: u64,
    channels: Option<Vec<RutabagaChannel>>,
    debug_handler: Option<RutabagaDebugHandler>,
    export_table: Option<ExportTable>,
    pipeline_cache_key: Option<crate::PipelineCacheKey>,
    renderer_callbacks: crate::RendererCallbacks,
}

impl RutabagaBuilder {
    /// Create new a RutabagaBuilder.
    pub fn new(
        default_component: RutabagaComponentType,
        virgl_flags: u32,
        capset_mask: u64,
    ) -> RutabagaBuilder {
        let gfxstream_flags = GfxstreamFlags::new();
        RutabagaBuilder {
            display_width: RUTABAGA_DEFAULT_WIDTH,
            display_height: RUTABAGA_DEFAULT_HEIGHT,
            default_component,
            gfxstream_flags,
            virglrenderer_flags: virgl_flags.into(),
            capset_mask,
            channels: None,
            debug_handler: None,
            export_table: None,
            pipeline_cache_key: None,
            renderer_callbacks: Default::default(),
        }
    }

    /// Set display width for the RutabagaBuilder
    pub fn set_display_width(mut self, display_width: u32) -> RutabagaBuilder {
        self.display_width = display_width;
        self
    }

    /// Set display height for the RutabagaBuilder
    pub fn set_display_height(mut self, display_height: u32) -> RutabagaBuilder {
        self.display_height = display_height;
        self
    }

    /// Sets use EGL flags in gfxstream + virglrenderer.
    pub fn set_use_egl(mut self, v: bool) -> RutabagaBuilder {
        self.gfxstream_flags = self.gfxstream_flags.use_egl(v);
        self.virglrenderer_flags = self.virglrenderer_flags.use_egl(v);
        self
    }

    /// Sets use GLES in gfxstream + virglrenderer.
    pub fn set_use_gles(mut self, v: bool) -> RutabagaBuilder {
        self.gfxstream_flags = self.gfxstream_flags.use_gles(v);
        self.virglrenderer_flags = self.virglrenderer_flags.use_gles(v);
        self
    }

    /// Sets use GLX flags in gfxstream + virglrenderer.
    pub fn set_use_glx(mut self, v: bool) -> RutabagaBuilder {
        self.gfxstream_flags = self.gfxstream_flags.use_glx(v);
        self.virglrenderer_flags = self.virglrenderer_flags.use_glx(v);
        self
    }

    /// Sets use surfaceless flags in gfxstream + virglrenderer.
    pub fn set_use_surfaceless(mut self, v: bool) -> RutabagaBuilder {
        self.gfxstream_flags = self.gfxstream_flags.use_surfaceless(v);
        self.virglrenderer_flags = self.virglrenderer_flags.use_surfaceless(v);
        self
    }

    /// Sets use Vulkan in gfxstream + virglrenderer.
    pub fn set_use_vulkan(mut self, v: bool) -> RutabagaBuilder {
        self.gfxstream_flags = self.gfxstream_flags.use_vulkan(v);
        self.virglrenderer_flags = self.virglrenderer_flags.use_venus(v);
        self
    }

    /// Sets use external blob in gfxstream + virglrenderer.
    pub fn set_use_external_blob(mut self, v: bool) -> RutabagaBuilder {
        self.gfxstream_flags = self.gfxstream_flags.use_external_blob(v);
        self.virglrenderer_flags = self.virglrenderer_flags.use_external_blob(v);
        self
    }

    /// Sets use system blob in gfxstream.
    pub fn set_use_system_blob(mut self, v: bool) -> RutabagaBuilder {
        self.gfxstream_flags = self.gfxstream_flags.use_system_blob(v);
        self
    }

    /// Sets use render server in virglrenderer.
    pub fn set_use_render_server(mut self, v: bool) -> RutabagaBuilder {
        self.virglrenderer_flags = self.virglrenderer_flags.use_render_server(v);
        self
    }

    /// Sets use drm in virglrenderer.
    pub fn set_use_drm(mut self, v: bool) -> RutabagaBuilder {
        self.virglrenderer_flags = self.virglrenderer_flags.use_drm(v);
        self
    }

    /// Use the Vulkan swapchain to draw on the host window for gfxstream.
    pub fn set_wsi(mut self, v: RutabagaWsi) -> RutabagaBuilder {
        self.gfxstream_flags = self.gfxstream_flags.set_wsi(v);
        self
    }

    /// Set rutabaga channels for the RutabagaBuilder
    pub fn set_rutabaga_channels(
        mut self,
        channels: Option<Vec<RutabagaChannel>>,
    ) -> RutabagaBuilder {
        self.channels = channels;
        self
    }

    /// Set rutabaga channels for the RutabagaBuilder
    pub fn set_debug_handler(
        mut self,
        debug_handler: Option<RutabagaDebugHandler>,
    ) -> RutabagaBuilder {
        self.debug_handler = debug_handler;
        self
    }

    pub fn set_export_table(mut self, export_table: ExportTable) -> RutabagaBuilder {
        self.export_table = Some(export_table);
        self
    }

    /// limina: the key virglrs signs the pipeline-cache data it hands the guest with, and checks
    /// a guest's initial data against. Pass the same key on every launch of a VM and its saved
    /// caches stay warm across boots; without one virglrs makes a key per process, so a cache
    /// from an earlier boot is ignored (created empty, which Vulkan allows).
    pub fn set_pipeline_cache_key(mut self, key: crate::PipelineCacheKey) -> RutabagaBuilder {
        self.pipeline_cache_key = Some(key);
        self
    }

    /// limina: what virglrs tells the VMM of beside fences: the surfaces it mints, the copies it
    /// needs made, the video it decodes.
    pub fn set_renderer_callbacks(
        mut self,
        callbacks: crate::RendererCallbacks,
    ) -> RutabagaBuilder {
        self.renderer_callbacks = callbacks;
        self
    }

    /// Builds Rutabaga and returns a handle to it.
    ///
    /// This should be only called once per every virtual machine instance.  Rutabaga tries to
    /// intialize all 3D components which have been built. In 2D mode, only the 2D component is
    /// initialized.
    pub fn build(
        mut self,
        fence_handler: RutabagaFenceHandler,
        #[allow(unused_variables)] rutabaga_server_descriptor: Option<SafeDescriptor>,
    ) -> RutabagaResult<Rutabaga> {
        let mut rutabaga_components: Map<RutabagaComponentType, Box<dyn RutabagaComponent>> =
            Default::default();

        #[allow(unused_mut)]
        let mut rutabaga_capsets: Vec<RutabagaCapsetInfo> = Default::default();

        let capset_enabled =
            |capset_id: u32| -> bool { (self.capset_mask & (1 << capset_id)) != 0 };

        let mut push_capset = |capset_id: u32| {
            if let Some(capset) = RUTABAGA_CAPSETS
                .iter()
                .find(|capset| capset_id == capset.capset_id)
            {
                if self.capset_mask != 0 {
                    if capset_enabled(capset.capset_id) {
                        rutabaga_capsets.push(*capset);
                    }
                } else {
                    // Unconditionally push capset -- this should eventually be deleted when context types are
                    // always specified by crosvm launchers.
                    rutabaga_capsets.push(*capset);
                }
            };
        };

        if self.capset_mask != 0 {
            let supports_gfxstream = capset_enabled(RUTABAGA_CAPSET_GFXSTREAM_VULKAN)
                | capset_enabled(RUTABAGA_CAPSET_GFXSTREAM_MAGMA)
                | capset_enabled(RUTABAGA_CAPSET_GFXSTREAM_GLES)
                | capset_enabled(RUTABAGA_CAPSET_GFXSTREAM_COMPOSER);
            let supports_virglrenderer = capset_enabled(RUTABAGA_CAPSET_VIRGL2)
                | capset_enabled(RUTABAGA_CAPSET_VENUS)
                | capset_enabled(RUTABAGA_CAPSET_DRM);

            if supports_gfxstream {
                self.default_component = RutabagaComponentType::Gfxstream;
            } else if supports_virglrenderer {
                self.default_component = RutabagaComponentType::VirglRenderer;
            } else {
                self.default_component = RutabagaComponentType::CrossDomain;
            }

            self.virglrenderer_flags = self
                .virglrenderer_flags
                .use_virgl(capset_enabled(RUTABAGA_CAPSET_VIRGL2))
                .use_venus(capset_enabled(RUTABAGA_CAPSET_VENUS))
                .use_drm(capset_enabled(RUTABAGA_CAPSET_DRM));

            self.gfxstream_flags = self
                .gfxstream_flags
                .use_gles(capset_enabled(RUTABAGA_CAPSET_GFXSTREAM_GLES))
                .use_vulkan(capset_enabled(RUTABAGA_CAPSET_GFXSTREAM_VULKAN))
        }

        // Make sure that disabled components are not used as default.
        #[cfg(not(feature = "virgl_renderer"))]
        if self.default_component == RutabagaComponentType::VirglRenderer {
            return Err(RutabagaError::InvalidRutabagaBuild(
                "virgl renderer feature not enabled",
            ));
        }
        #[cfg(not(feature = "gfxstream"))]
        if self.default_component == RutabagaComponentType::Gfxstream {
            return Err(RutabagaError::InvalidRutabagaBuild(
                "gfxstream feature not enabled",
            ));
        }

        if self.default_component == RutabagaComponentType::Rutabaga2D {
            let rutabaga_2d = Rutabaga2D::init(fence_handler.clone())?;
            rutabaga_components.insert(RutabagaComponentType::Rutabaga2D, rutabaga_2d);
        } else {
            #[cfg(feature = "virgl_renderer")]
            if self.default_component == RutabagaComponentType::VirglRenderer {
                #[cfg(not(feature = "virgl_renderer_next"))]
                let rutabaga_server_descriptor = None;

                let virgl = VirglRenderer::init(
                    self.virglrenderer_flags,
                    fence_handler.clone(),
                    rutabaga_server_descriptor,
                    self.pipeline_cache_key.take(),
                    std::mem::take(&mut self.renderer_callbacks),
                )?;
                rutabaga_components.insert(RutabagaComponentType::VirglRenderer, virgl);

                push_capset(RUTABAGA_CAPSET_VIRGL);
                push_capset(RUTABAGA_CAPSET_VIRGL2);
                push_capset(RUTABAGA_CAPSET_VENUS);
                push_capset(RUTABAGA_CAPSET_DRM);
            }

            #[cfg(feature = "gfxstream")]
            if self.default_component == RutabagaComponentType::Gfxstream {
                let gfxstream = Gfxstream::init(
                    self.display_width,
                    self.display_height,
                    self.gfxstream_flags,
                    fence_handler.clone(),
                    self.debug_handler.clone(),
                )?;

                rutabaga_components.insert(RutabagaComponentType::Gfxstream, gfxstream);

                push_capset(RUTABAGA_CAPSET_GFXSTREAM_VULKAN);
                push_capset(RUTABAGA_CAPSET_GFXSTREAM_MAGMA);
                push_capset(RUTABAGA_CAPSET_GFXSTREAM_GLES);
                push_capset(RUTABAGA_CAPSET_GFXSTREAM_COMPOSER);
            }

            let cross_domain = CrossDomain::init(
                self.channels,
                fence_handler.clone(),
                self.export_table.take(),
            )?;
            rutabaga_components.insert(RutabagaComponentType::CrossDomain, cross_domain);
            push_capset(RUTABAGA_CAPSET_CROSS_DOMAIN);
        }

        Ok(Rutabaga {
            resources: Default::default(),
            contexts: Default::default(),
            components: rutabaga_components,
            default_component: self.default_component,
            capset_info: rutabaga_capsets,
            fence_handler,
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::*;

    fn new_2d() -> Rutabaga {
        RutabagaBuilder::new(RutabagaComponentType::Rutabaga2D, 0, 0)
            .build(RutabagaHandler::new(|_| {}), None)
            .unwrap()
    }

    #[test]
    fn snapshot_restore_2d_no_resources() {
        let mut buffer = std::io::Cursor::new(Vec::new());

        let rutabaga1 = new_2d();
        rutabaga1.snapshot(&mut buffer).unwrap();

        let mut rutabaga1 = new_2d();
        rutabaga1.restore(&mut &buffer.get_ref()[..]).unwrap();
    }

    #[test]
    fn snapshot_restore_2d_one_resource() {
        let resource_id = 123;
        let resource_create_3d = ResourceCreate3D {
            target: RUTABAGA_PIPE_TEXTURE_2D,
            format: 1,
            bind: RUTABAGA_PIPE_BIND_RENDER_TARGET,
            width: 100,
            height: 200,
            depth: 1,
            array_size: 1,
            last_level: 0,
            nr_samples: 0,
            flags: 0,
        };

        let mut buffer = std::io::Cursor::new(Vec::new());

        let mut rutabaga1 = new_2d();
        rutabaga1
            .resource_create_3d(resource_id, resource_create_3d)
            .unwrap();
        rutabaga1
            .attach_backing(
                resource_id,
                vec![RutabagaIovec {
                    base: std::ptr::null_mut(),
                    len: 456,
                }],
            )
            .unwrap();
        rutabaga1.snapshot(&mut buffer).unwrap();

        let mut rutabaga2 = new_2d();
        rutabaga2.restore(&mut &buffer.get_ref()[..]).unwrap();

        assert_eq!(rutabaga2.resources.len(), 1);
        let rutabaga_resource = rutabaga2.resources.get(&resource_id).unwrap();
        assert_eq!(rutabaga_resource.resource_id, resource_id);
        assert_eq!(
            rutabaga_resource.info_2d.as_ref().unwrap().width,
            resource_create_3d.width
        );
        assert_eq!(
            rutabaga_resource.info_2d.as_ref().unwrap().height,
            resource_create_3d.height
        );
        // NOTE: We attached an backing iovec, but it should be gone post-restore.
        assert!(rutabaga_resource.backing_iovecs.is_none());
    }
}
