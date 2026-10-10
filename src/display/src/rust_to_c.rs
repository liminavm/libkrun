use crate::{
    DisplayBackend, DisplayBackendError, DisplayBasicFramebufferVtable, DisplayFeatures,
    DisplayVtable, DmabufExport, Rect, ResourceFormat,
};
use log::error;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr;
use std::ptr::{null, null_mut};

pub trait DisplayBackendNew<T: Sync> {
    fn new(userdata: Option<&T>) -> Self;
}

pub trait DisplayBackendBasicFramebuffer {
    fn configure_scanout(
        &mut self,
        scanout_id: u32,
        display_width: u32,
        display_height: u32,
        width: u32,
        height: u32,
        format: ResourceFormat,
    ) -> Result<(), DisplayBackendError>;

    fn disable_scanout(&mut self, scanout_id: u32) -> Result<(), DisplayBackendError>;

    fn alloc_frame(&mut self, scanout_id: u32) -> Result<(u32, &mut [u8]), DisplayBackendError>;

    fn present_frame(
        &mut self,
        scanout_id: u32,
        frame_id: u32,
        rect: Option<&Rect>,
    ) -> Result<(), DisplayBackendError>;

    /// (Optional, limina) Set the hardware cursor image + hotspot on one scanout. `width`/
    /// `height` of 0 (or an empty `buffer`) hides the cursor. Default: unsupported (backends
    /// without an overlay simply don't get a hardware cursor — the guest keeps its software
    /// fallback).
    ///
    /// `scanout_id` is load-bearing on a multi-head guest: a compositor enables the cursor plane
    /// on only the CRTC the pointer is on and disables the others, so this is the whole signal
    /// for which display should show the sprite.
    #[allow(clippy::too_many_arguments)]
    fn set_cursor(
        &mut self,
        _scanout_id: u32,
        _width: u32,
        _height: u32,
        _hot_x: u32,
        _hot_y: u32,
        _format: ResourceFormat,
        _buffer: &[u8],
    ) -> Result<(), DisplayBackendError> {
        Err(DisplayBackendError::MethodNotSupported)
    }

    /// (Optional, limina) Move the hardware cursor to (`x`, `y`) in `scanout_id`'s pixels.
    /// Default: unsupported.
    fn move_cursor(
        &mut self,
        _scanout_id: u32,
        _x: u32,
        _y: u32,
    ) -> Result<(), DisplayBackendError> {
        Err(DisplayBackendError::MethodNotSupported)
    }

    /// (Optional, limina) Present an externally-rendered global IOSurface to the display
    /// zero-copy (venus SET_SCANOUT_BLOB scanouts). No prior `alloc_frame`; the surface is
    /// owned by the renderer. Default: unsupported (device falls back to the readback path).
    fn present_surface(
        &mut self,
        _scanout_id: u32,
        _iosurface_id: u32,
        _rect: Option<&Rect>,
    ) -> Result<(), DisplayBackendError> {
        Err(DisplayBackendError::MethodNotSupported)
    }

    /// (Optional, limina) The guest dropped its last reference to a scanout resource, and the
    /// IOSurface behind it will not be presented again.
    ///
    /// A backend that hands surfaces to another process cannot otherwise learn this: the guest's
    /// `RESOURCE_UNREF` is the only signal, and on macOS an IOSurface's storage bills to the task
    /// that created it, so the holder sees no pressure of its own to let go. Default: unsupported.
    fn release_surface(&mut self, _iosurface_id: u32) -> Result<(), DisplayBackendError> {
        Err(DisplayBackendError::MethodNotSupported)
    }

    /// (Optional, limina) Hand a surface this backend still owns to the consumer again.
    ///
    /// Surfaces passed by capability have no global name: once the consumer has dropped one, only
    /// this backend can hand it over. `InvalidParam` means we do not hold it — it is gone, not
    /// merely dropped. Default: unsupported.
    fn republish_surface(&mut self, _iosurface_id: u32) -> Result<(), DisplayBackendError> {
        Err(DisplayBackendError::MethodNotSupported)
    }

    /// (Optional, limina) A guest OS driver has taken over the device — the first
    /// `VIRTIO_GPU_CMD_GET_EDID` of the run, which boot firmware never sends.
    ///
    /// The two consumers of the device do not have the same constraints: firmware drivers
    /// commonly hardcode scanout 0, an OS driver enumerates every scanout and follows hotplug.
    /// A backend that arranges displays needs to know which one it is talking to. Default:
    /// unsupported.
    fn guest_driver_ready(&mut self) -> Result<(), DisplayBackendError> {
        Err(DisplayBackendError::MethodNotSupported)
    }

    /// (Optional, limina) Whether the guest is held off `scanout_id`'s presented buffers. A
    /// guest whose scanout flushes carry no fence cannot be, and may draw into a buffer the
    /// consumer is still showing; a consumer should then show a copy. Called when the answer
    /// changes. Default: unsupported.
    fn scanout_held(&mut self, _scanout_id: u32, _held: bool) -> Result<(), DisplayBackendError> {
        Err(DisplayBackendError::MethodNotSupported)
    }

    /// (Optional, limina) The next present on `scanout_id` shows guest resource `resource_id`
    /// (never 0): the resource whose flush produced it. Called immediately before
    /// `present_frame`/`present_surface`; a present with no such call before it shows no guest
    /// resource. Default: unsupported.
    fn frame_resource(
        &mut self,
        _scanout_id: u32,
        _resource_id: u32,
    ) -> Result<(), DisplayBackendError> {
        Err(DisplayBackendError::MethodNotSupported)
    }
}

pub trait DisplayBackendDmabuf {
    fn disable_scanout(&mut self, scanout_id: u32) -> Result<(), DisplayBackendError>;

    fn import_dmabuf(&mut self, dmabuf_export: &DmabufExport) -> Result<u32, DisplayBackendError>;

    fn unref_dmabuf(&mut self, dmabuf_id: u32) -> Result<(), DisplayBackendError>;

    fn configure_scanout_dmabuf(
        &mut self,
        scanout_id: u32,
        display_width: u32,
        display_height: u32,
        dmabuf_id: u32,
        src_rect: Option<&Rect>,
    ) -> Result<(), DisplayBackendError>;

    fn present_dmabuf(
        &mut self,
        scanout_id: u32,
        damage_area: Option<&Rect>,
    ) -> Result<(), DisplayBackendError>;
}

pub trait IntoDisplayBackend<T: Sync> {
    fn into_display_backend(userdata: Option<&T>) -> DisplayBackend<'_>;
}

impl<T: Sync, I: DisplayBackendBasicFramebuffer + DisplayBackendNew<T>> IntoDisplayBackend<T>
    for I
{
    fn into_display_backend(userdata: Option<&T>) -> DisplayBackend<'_> {
        extern "C" fn create_fn<T: Sync, I: DisplayBackendNew<T>>(
            instance: *mut *mut c_void,
            userdata: *const c_void,
            _reserved: *const c_void,
        ) -> i32 {
            unsafe {
                assert_ne!(
                    instance,
                    null_mut(),
                    "Pointer to location where to create instance cannot be null"
                );
                let userdata_ref = (userdata as *const T).as_ref();
                *(instance as *mut *mut I) = Box::into_raw(Box::new(I::new(userdata_ref)));
            }
            0
        }

        extern "C" fn destroy_fn<I>(instance: *mut c_void) -> i32 {
            drop(unsafe { Box::from_raw(instance as *mut I) });
            0
        }

        fn cast_instance<'a, I: DisplayBackendBasicFramebuffer>(
            instance: *mut c_void,
        ) -> &'a mut I {
            assert_ne!(instance, null_mut());
            unsafe { &mut *(instance as *mut I) }
        }

        extern "C" fn configure_scanout_fn<I: DisplayBackendBasicFramebuffer>(
            instance: *mut c_void,
            scanout_id: u32,
            display_width: u32,
            display_height: u32,
            width: u32,
            height: u32,
            format: u32,
        ) -> i32 {
            let Ok(format) = ResourceFormat::try_from(format) else {
                error!("Unknown display format: {format}");
                return DisplayBackendError::InvalidParam as i32;
            };

            from_rust_result(cast_instance::<I>(instance).configure_scanout(
                scanout_id,
                display_width,
                display_height,
                width,
                height,
                format,
            ))
        }

        extern "C" fn disable_scanout_fb<I: DisplayBackendBasicFramebuffer>(
            instance: *mut c_void,
            scanout_id: u32,
        ) -> i32 {
            from_rust_result(cast_instance::<I>(instance).disable_scanout(scanout_id))
        }

        extern "C" fn alloc_frame<I: DisplayBackendBasicFramebuffer>(
            instance: *mut c_void,
            scanout_id: u32,
            buffer: *mut *mut u8,
            buffer_size: *mut usize,
        ) -> i32 {
            match cast_instance::<I>(instance).alloc_frame(scanout_id) {
                Ok((frame_id, allocated_buffer)) => {
                    unsafe {
                        *buffer_size = allocated_buffer.len();
                        *buffer = allocated_buffer.as_mut_ptr();
                    }
                    frame_id as i32
                }
                Err(e) => e as i32,
            }
        }

        extern "C" fn present_frame<I: DisplayBackendBasicFramebuffer>(
            instance: *mut c_void,
            scanout_id: u32,
            frame_id: u32,
            rect: *const Rect,
        ) -> i32 {
            // SAFETY: The pointer obtained from the bindings should be safe
            let rect: Option<&Rect> = unsafe { ptr_to_option_ref(rect) };
            from_rust_result(cast_instance::<I>(instance).present_frame(scanout_id, frame_id, rect))
        }

        #[allow(clippy::too_many_arguments)]
        extern "C" fn set_cursor_fn<I: DisplayBackendBasicFramebuffer>(
            instance: *mut c_void,
            scanout_id: u32,
            width: u32,
            height: u32,
            hot_x: u32,
            hot_y: u32,
            format: u32,
            buffer: *const u8,
            buffer_size: usize,
        ) -> i32 {
            // A hide (width/height 0) carries no pixels and no meaningful format; default it.
            let format = if width == 0 || height == 0 {
                ResourceFormat::BGRA
            } else {
                match ResourceFormat::try_from(format) {
                    Ok(f) => f,
                    Err(()) => {
                        error!("set_cursor: unknown format: {format}");
                        return DisplayBackendError::InvalidParam as i32;
                    }
                }
            };
            // SAFETY: the GPU device passes a valid pointer/len for the call's duration, or NULL.
            let pixels: &[u8] = if buffer.is_null() || buffer_size == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(buffer, buffer_size) }
            };
            from_rust_result(
                cast_instance::<I>(instance)
                    .set_cursor(scanout_id, width, height, hot_x, hot_y, format, pixels),
            )
        }

        extern "C" fn move_cursor_fn<I: DisplayBackendBasicFramebuffer>(
            instance: *mut c_void,
            scanout_id: u32,
            x: u32,
            y: u32,
        ) -> i32 {
            from_rust_result(cast_instance::<I>(instance).move_cursor(scanout_id, x, y))
        }

        extern "C" fn present_surface_fn<I: DisplayBackendBasicFramebuffer>(
            instance: *mut c_void,
            scanout_id: u32,
            iosurface_id: u32,
            rect: *const Rect,
        ) -> i32 {
            // SAFETY: The pointer obtained from the bindings should be safe
            let rect: Option<&Rect> = unsafe { ptr_to_option_ref(rect) };
            from_rust_result(cast_instance::<I>(instance).present_surface(
                scanout_id,
                iosurface_id,
                rect,
            ))
        }

        extern "C" fn release_surface_fn<I: DisplayBackendBasicFramebuffer>(
            instance: *mut c_void,
            iosurface_id: u32,
        ) -> i32 {
            from_rust_result(cast_instance::<I>(instance).release_surface(iosurface_id))
        }

        extern "C" fn republish_surface_fn<I: DisplayBackendBasicFramebuffer>(
            instance: *mut c_void,
            iosurface_id: u32,
        ) -> i32 {
            from_rust_result(cast_instance::<I>(instance).republish_surface(iosurface_id))
        }

        extern "C" fn guest_driver_ready_fn<I: DisplayBackendBasicFramebuffer>(
            instance: *mut c_void,
        ) -> i32 {
            from_rust_result(cast_instance::<I>(instance).guest_driver_ready())
        }

        extern "C" fn scanout_held_fn<I: DisplayBackendBasicFramebuffer>(
            instance: *mut c_void,
            scanout_id: u32,
            held: u32,
        ) -> i32 {
            from_rust_result(cast_instance::<I>(instance).scanout_held(scanout_id, held != 0))
        }

        extern "C" fn frame_resource_fn<I: DisplayBackendBasicFramebuffer>(
            instance: *mut c_void,
            scanout_id: u32,
            resource_id: u32,
        ) -> i32 {
            from_rust_result(cast_instance::<I>(instance).frame_resource(scanout_id, resource_id))
        }

        DisplayBackend {
            create_userdata: userdata.map_or(null(), |t| ptr::from_ref(t) as *const c_void),
            create_userdata_lifetime: PhantomData,
            features: DisplayFeatures::BASIC_FRAMEBUFFER.bits(),
            create_fn: Some(create_fn::<T, I>),
            vtable: DisplayVtable {
                basic_framebuffer: DisplayBasicFramebufferVtable {
                    destroy: Some(destroy_fn::<I>),
                    configure_scanout: Some(configure_scanout_fn::<I>),
                    present_frame: Some(present_frame::<I>),
                    alloc_frame: Some(alloc_frame::<I>),
                    disable_scanout: Some(disable_scanout_fb::<I>),
                    import_dmabuf: None,
                    unref_dmabuf: None,
                    configure_scanout_dmabuf: None,
                    present_dmabuf: None,
                    set_cursor: Some(set_cursor_fn::<I>),
                    move_cursor: Some(move_cursor_fn::<I>),
                    present_surface: Some(present_surface_fn::<I>),
                    release_surface: Some(release_surface_fn::<I>),
                    republish_surface: Some(republish_surface_fn::<I>),
                    guest_driver_ready: Some(guest_driver_ready_fn::<I>),
                    scanout_held: Some(scanout_held_fn::<I>),
                    frame_resource: Some(frame_resource_fn::<I>),
                },
            },
        }
    }
}

pub mod dmabuf_backend {
    use super::*;

    pub extern "C" fn create_fn<T: Sync, I: DisplayBackendNew<T>>(
        instance: *mut *mut c_void,
        userdata: *const c_void,
        _reserved: *const c_void,
    ) -> i32 {
        unsafe {
            assert_ne!(
                instance,
                null_mut(),
                "Pointer to location where to create instance cannot be null"
            );
            let userdata_ref = (userdata as *const T).as_ref();
            *(instance as *mut *mut I) = Box::into_raw(Box::new(I::new(userdata_ref)));
        }
        0
    }

    pub extern "C" fn destroy_fn<I>(instance: *mut c_void) -> i32 {
        drop(unsafe { Box::from_raw(instance as *mut I) });
        0
    }

    fn cast_instance<'a, I: DisplayBackendDmabuf>(instance: *mut c_void) -> &'a mut I {
        assert_ne!(instance, null_mut());
        unsafe { &mut *(instance as *mut I) }
    }

    /// # Safety
    /// - `instance` must point to a valid, aligned `I` created by `create_fn`, with no concurrent mutable access.
    /// - `dmabuf_export` must point to a valid, readable `DmabufExport`.
    pub unsafe extern "C" fn import_dmabuf_fn<I: DisplayBackendDmabuf>(
        instance: *mut c_void,
        dmabuf_export: *const DmabufExport,
    ) -> i32 {
        let dmabuf =
            unsafe { ptr_to_option_ref(dmabuf_export) }.expect("dmabuf_export must not be null");
        match cast_instance::<I>(instance).import_dmabuf(dmabuf) {
            Ok(dmabuf_id) => dmabuf_id as i32,
            Err(e) => e as i32,
        }
    }

    pub extern "C" fn unref_dmabuf_fn<I: DisplayBackendDmabuf>(
        instance: *mut c_void,
        dmabuf_id: u32,
    ) -> i32 {
        from_rust_result(cast_instance::<I>(instance).unref_dmabuf(dmabuf_id))
    }

    /// # Safety
    /// - `instance` must point to a valid `I` with no concurrent mutable access.
    /// - `src_rect` must be null or point to a valid, readable `Rect`.
    pub unsafe extern "C" fn configure_scanout_dmabuf_fn<I: DisplayBackendDmabuf>(
        instance: *mut c_void,
        scanout_id: u32,
        display_width: u32,
        display_height: u32,
        dmabuf_id: u32,
        src_rect: *const Rect,
    ) -> i32 {
        let src_rect = unsafe { ptr_to_option_ref(src_rect) };
        from_rust_result(cast_instance::<I>(instance).configure_scanout_dmabuf(
            scanout_id,
            display_width,
            display_height,
            dmabuf_id,
            src_rect,
        ))
    }

    /// # Safety
    /// - `instance` must point to a valid `I` with no concurrent mutable access.
    /// - `damage_area` must be null or point to a valid, readable `Rect`.
    pub unsafe extern "C" fn present_dmabuf_fn<I: DisplayBackendDmabuf>(
        instance: *mut c_void,
        scanout_id: u32,
        damage_area: *const Rect,
    ) -> i32 {
        let damage_area = unsafe { ptr_to_option_ref(damage_area) };
        from_rust_result(cast_instance::<I>(instance).present_dmabuf(scanout_id, damage_area))
    }

    pub extern "C" fn disable_scanout_dmabuf<I: DisplayBackendDmabuf>(
        instance: *mut c_void,
        scanout_id: u32,
    ) -> i32 {
        from_rust_result(cast_instance::<I>(instance).disable_scanout(scanout_id))
    }
}

unsafe fn ptr_to_option_ref<'a, T>(x: *const T) -> Option<&'a T> {
    if x.is_null() {
        None
    } else {
        // SAFETY: this method is unsafe, up to the caller to be sure
        unsafe { Some(&*x) }
    }
}

fn from_rust_result(result: Result<(), DisplayBackendError>) -> i32 {
    match result {
        Ok(()) => 0,
        Err(e) => e as i32,
    }
}
