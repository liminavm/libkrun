//! Display (monitor) properties a backend reports to the GPU device.

use crate::DisplayBackendError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EdidParams {
    pub refresh_rate: u32,
    /// limina: the preferred mode's exact refresh rate, in millihertz (59950 for a 59.95 Hz
    /// panel). When set it alone sets that mode's pixel clock, to the encoding's full 10 kHz
    /// precision, so a guest whose vblank timer runs off the mode ticks at the host display's
    /// rate rather than beating against it; `refresh_rate` still names the mode everywhere a
    /// whole number of Hz is wanted. `None` keeps the historical clock, byte for byte.
    pub refresh_millihertz: Option<u32>,
    pub physical_size: PhysicalSize,
    /// The *stable identity* half of the EDID: the fields a guest compositor uses to recognize
    /// this monitor across mode changes and reboots (and to key its remembered per-monitor
    /// configuration). `None` keeps the historical anonymous identity (`RHT`, product 1,
    /// serial 1, name `krun-display`), which is what a caller that never sets one gets.
    pub identity: Option<EdidIdentity>,
    /// Monitor range limits (descriptor tag `0xFD`). When set, the EDID also declares itself a
    /// continuous-frequency display, so the guest may infer modes within the range.
    pub range: Option<RefreshRange>,
    /// Replaces the built-in standard-timing list with caller-supplied modes. These are
    /// advertised *non-preferred* — only the detailed timing built from the display's current
    /// size is preferred (and the guest prunes any other preferred mode; see
    /// `docs/design/stable-edid-hotplug.md`).
    pub standard_timings: Option<StandardTimings>,
    /// An additional detailed timing (e.g. the same size at the panel's other refresh rate),
    /// emitted as the second detailed descriptor and therefore non-preferred.
    pub alt_mode: Option<DetailedMode>,
}

/// Density the default EDID claims, and therefore what a guest that is never given a real
/// identity computes its scale from.
///
/// A desktop density, because the physical size tracks the mode: at 300 the generator described
/// a 2560x1440 display as 8.5 x 4.8 inches — a ~10" retina panel that does not exist — and every
/// guest compositor that trusts the EDID picked a HiDPI scale for it. A window-driven boot never
/// saw this, because the supervisor replaces the identity with the host screen's on the first
/// poll after a frame; a boot with no window keeps it for the life of the VM, which is how a
/// seated 2560x1440 desktop ended up laid out at scale 2 on a phantom 10" monitor.
///
/// 96 is the density a monitor of unknown size is conventionally assumed to have, and it is what
/// limina's own pushed identities use to mean "an ordinary desktop panel".
const DEFAULT_DPI: u32 = 96;

impl Default for EdidParams {
    fn default() -> Self {
        EdidParams {
            refresh_rate: 60,
            refresh_millihertz: None,
            physical_size: PhysicalSize::Dpi(DEFAULT_DPI),
            identity: None,
            range: None,
            standard_timings: None,
            alt_mode: None,
        }
    }
}

/// The identity fields of a generated EDID. Deliberately `Copy` and fixed-size so `EdidParams`
/// stays `Copy` and can be pushed at runtime without allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EdidIdentity {
    /// Three upper-case letters, PNP-style (bytes 8-9, five bits per letter).
    pub manufacturer: [u8; 3],
    /// Manufacturer product code (bytes 10-11).
    pub product_id: u16,
    /// Serial number (bytes 12-15). Non-zero, unique per physical display.
    pub serial: u32,
    /// Display product name, ASCII, `0x0A`-terminated and space-padded to 13 bytes
    /// (descriptor tag `0xFC`).
    pub product_name: [u8; 13],
    /// Optional display product serial *string* (descriptor tag `0xFF`), same padding rule.
    pub serial_string: Option<[u8; 13]>,
}

/// Vertical/horizontal limits for the monitor-range-limits descriptor (tag `0xFD`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefreshRange {
    pub min_vertical_hz: u8,
    pub max_vertical_hz: u8,
    /// Horizontal rates in kHz. Wider than the descriptor's byte on purpose: EDID 1.4
    /// carries a +255 kHz offset flag per bound, and a 4K panel at 120 Hz needs it.
    pub min_horizontal_khz: u16,
    pub max_horizontal_khz: u16,
    /// Maximum pixel clock in MHz; stored in the descriptor rounded up to a 10 MHz step.
    pub max_pixel_clock_mhz: u32,
}

/// One entry of the standard-timing list (bytes 38-53). The encoding only admits four aspect
/// ratios, widths that are a multiple of 8 in `256..=2288`, and refresh rates in `60..=123`;
/// entries that don't fit are dropped by the generator rather than mis-encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StandardTiming {
    pub width: u16,
    pub height: u16,
    pub refresh_hz: u16,
}

/// The eight standard-timing slots.
pub type StandardTimings = [Option<StandardTiming>; 8];

/// A full detailed timing: everything else about it (blanking, porches) uses the generator's
/// defaults, as the built-in preferred timing does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DetailedMode {
    pub width: u32,
    pub height: u32,
    pub refresh_hz: u32,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum PhysicalSize {
    Dpi(u32),
    DimensionsMillimeters(u16, u16),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DisplayInfoEdid {
    Generated(EdidParams),
    Provided(Box<[u8]>),
}

/// The properties of one display.
///
/// The preferred size can differ from the guest framebuffer size and
/// remains available when the display is disabled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisplayInfo {
    /// Whether the guest sees this scanout as a *connected* display. Reported through
    /// `GET_DISPLAY_INFO`, where the guest driver turns it straight into connector status
    /// (`virtio_gpu_conn_detect`), so clearing it is a genuine unplug.
    pub enabled: bool,
    pub width: u32,
    pub height: u32,
    /// limina (arrangement relay): where this display sits in the guest's desktop, in the
    /// coordinates the guest compositor lays monitors out in (mutter consumes the DRM
    /// `suggested X`/`suggested Y` connector properties as *logical* coordinates, verbatim).
    /// Reported through `GET_DISPLAY_INFO` as the scanout rect's `r.x`/`r.y`, which the
    /// stock guest driver already stores and ignores — a position-aware driver turns it
    /// into the suggested-offset properties. (0, 0) when the host has no arrangement to
    /// suggest.
    pub position: (u32, u32),
    pub edid: DisplayInfoEdid,
}

impl Default for DisplayInfo {
    fn default() -> Self {
        Self::new(0, 0)
    }
}

impl DisplayInfo {
    /// A connected display of this preferred size, with a generated EDID.
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            enabled: true,
            width,
            height,
            position: (0, 0),
            edid: DisplayInfoEdid::Generated(EdidParams::default()),
        }
    }

    pub fn is_connected(&self) -> bool {
        self.enabled
    }
}

/// Collects the properties of one display while the device queries the
/// backend with [`DisplayContext::display_info`](crate::DisplayContext::display_info).
///
/// Valid only for the duration of that call. The EDID setters other than
/// [`DisplayInfoWriter::edid`] have no effect once a raw EDID was provided.
pub struct DisplayInfoWriter<'a> {
    target: &'a mut DisplayInfo,
}

impl<'a> DisplayInfoWriter<'a> {
    pub fn new(target: &'a mut DisplayInfo) -> Self {
        Self { target }
    }

    /// limina: takes every property at once, for a Rust backend that describes its displays with
    /// the parts of [`EdidParams`] and [`DisplayInfo`] the setters below do not reach.
    pub fn set(&mut self, info: DisplayInfo) {
        *self.target = info;
    }

    fn edid_params(&mut self) -> Option<&mut EdidParams> {
        match &mut self.target.edid {
            DisplayInfoEdid::Generated(params) => Some(params),
            DisplayInfoEdid::Provided(_) => None,
        }
    }
}

#[ffier::export(invariant('a))]
impl<'a> DisplayInfoWriter<'a> {
    /// Sets whether the guest sees the display as connected. Defaults to true.
    /// Disabling the display preserves its preferred size and EDID.
    pub fn enabled(&mut self, enabled: bool) {
        self.target.enabled = enabled;
    }

    /// Sets the preferred width and height in pixels without changing whether
    /// the display is enabled.
    pub fn size(&mut self, width: u32, height: u32) {
        self.target.width = width;
        self.target.height = height;
    }

    /// Copies the supplied EDID bytes to replace the generated EDID.
    /// Supply one to eight complete 128-byte blocks (1024 bytes maximum).
    /// Any other length returns InvalidParam and leaves the EDID unchanged.
    /// The caller is responsible for the contents, including extension counts
    /// and checksums.
    ///
    /// Set the preferred size separately. Once a raw EDID is supplied,
    /// changes to the generated EDID parameters have no effect.
    pub fn edid(&mut self, edid: &[u8]) -> Result<(), DisplayBackendError> {
        if !(128..=1024).contains(&edid.len()) || !edid.len().is_multiple_of(128) {
            return Err(DisplayBackendError::InvalidParam);
        }
        self.target.edid = DisplayInfoEdid::Provided(edid.into());
        Ok(())
    }

    /// Sets the pixel density in dots per inch for the generated EDID.
    /// This replaces any physical dimensions set in millimeters.
    pub fn dpi(&mut self, dpi: u32) {
        if let Some(params) = self.edid_params() {
            params.physical_size = PhysicalSize::Dpi(dpi);
        }
    }

    /// Sets physical dimensions in millimeters for the generated EDID.
    /// This replaces any previously supplied pixel density.
    pub fn physical_size(&mut self, width_mm: u16, height_mm: u16) {
        if let Some(params) = self.edid_params() {
            params.physical_size = PhysicalSize::DimensionsMillimeters(width_mm, height_mm);
        }
    }

    /// Sets the refresh rate in hertz for the generated EDID. Defaults to 60.
    pub fn refresh_rate(&mut self, rate: u32) {
        if let Some(params) = self.edid_params() {
            params.refresh_rate = rate;
            params.refresh_millihertz = None;
        }
    }

    /// Sets the PNP manufacturer ID and product name of the generated EDID.
    ///
    /// `manufacturer` must be exactly 3 ASCII uppercase letters and
    /// `display_name` must be 1 to 13 bytes. The writer validates both
    /// arguments even when a raw EDID overrides these settings.
    pub fn edid_name(
        &mut self,
        manufacturer: &str,
        display_name: &str,
    ) -> Result<(), DisplayBackendError> {
        let mfr = manufacturer.as_bytes();
        if mfr.len() != 3 || !mfr.iter().all(u8::is_ascii_uppercase) {
            return Err(DisplayBackendError::InvalidParam);
        }
        if display_name.is_empty() || display_name.len() > 13 {
            return Err(DisplayBackendError::InvalidParam);
        }
        if let Some(params) = self.edid_params() {
            // The name descriptor is ASCII, ended by 0x0A and padded with spaces to 13 bytes.
            let mut product_name = [b' '; 13];
            product_name[..display_name.len()].copy_from_slice(display_name.as_bytes());
            if let Some(end) = product_name.get_mut(display_name.len()) {
                *end = 0x0A;
            }
            // Keep the rest of an identity already set; otherwise the historical product and
            // serial.
            params.identity = Some(EdidIdentity {
                manufacturer: [mfr[0], mfr[1], mfr[2]],
                product_id: params.identity.map_or(1, |i| i.product_id),
                serial: params.identity.map_or(1, |i| i.serial),
                product_name,
                serial_string: params.identity.and_then(|i| i.serial_string),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edid_accepts_one_to_eight_blocks() {
        let mut info = DisplayInfo::default();
        for blocks in 1..=8 {
            let bytes = vec![0x42; blocks * 128];
            DisplayInfoWriter::new(&mut info).edid(&bytes).unwrap();
            assert_eq!(info.edid, DisplayInfoEdid::Provided(bytes.into()));
        }
    }

    #[test]
    fn invalid_edid_length_preserves_previous_edid() {
        let mut info = DisplayInfo::default();
        let mut writer = DisplayInfoWriter::new(&mut info);
        writer.edid(&[1; 128]).unwrap();
        for len in [0, 127, 129, 1023, 1025, 1152] {
            assert!(matches!(
                writer.edid(&vec![0; len]),
                Err(DisplayBackendError::InvalidParam)
            ));
        }
        assert_eq!(info.edid, DisplayInfoEdid::Provided(Box::new([1; 128])));
    }

    #[test]
    fn edid_name_keeps_the_rest_of_an_identity() {
        let mut info = DisplayInfo::default();
        let identity = EdidIdentity {
            manufacturer: *b"LMN",
            product_id: 7,
            serial: 9,
            product_name: *b"limina\n      ",
            serial_string: Some(*b"0009\n        "),
        };
        info.edid = DisplayInfoEdid::Generated(EdidParams {
            identity: Some(identity),
            ..EdidParams::default()
        });
        DisplayInfoWriter::new(&mut info)
            .edid_name("ABC", "panel")
            .unwrap();
        let DisplayInfoEdid::Generated(params) = &info.edid else {
            panic!("the EDID is generated");
        };
        assert_eq!(
            params.identity,
            Some(EdidIdentity {
                manufacturer: *b"ABC",
                product_name: *b"panel\n       ",
                ..identity
            })
        );
    }

    #[test]
    fn enabled_is_independent_of_size_and_edid() {
        let mut info = DisplayInfo::default();
        assert!(info.is_connected());
        let mut writer = DisplayInfoWriter::new(&mut info);
        writer.edid(&[1; 128]).unwrap();
        writer.enabled(false);
        writer.size(1920, 1080);
        assert!(!info.is_connected());
        assert_eq!((info.width, info.height), (1920, 1080));
        assert_eq!(info.edid, DisplayInfoEdid::Provided(Box::new([1; 128])));

        DisplayInfoWriter::new(&mut info).enabled(true);
        assert!(info.is_connected());
        assert_eq!((info.width, info.height), (1920, 1080));
    }
}
