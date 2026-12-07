// Copyright 2022 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Implementation of the EDID specification provided by software.
//! EDID spec: <https://glenwing.github.io/docs/VESA-EEDID-A2.pdf>

//! This module is used to create the Extended Display Identification Data (EDID), which will be
//! exposed to the guest system.
//!
//! We ignore most of the spec, the point here being for us to provide enough for graphics to work
//! and to allow us to configure the resolution and refresh rate (via the preferred timing mode
//! pixel clock).
//!
//! The EDID spec defines a number of methods to provide mode information, but in priority order the
//! "detailed" timing information is first, so we provide a single block of detailed timing
//! information and no other form of timing information.
//!
//! limina extension: [`EdidParams`] can additionally carry a stable *identity* (manufacturer,
//! product, serial, name), a caller-supplied standard-timing list, a second detailed timing and
//! monitor range limits — everything a guest compositor needs to recognize the display across
//! mode changes and to know its real refresh range. All of it is optional and defaults to the
//! historical output byte for byte. See `docs/design/stable-edid-hotplug.md`.
use super::types::{EdidIdentity, EdidParams, PhysicalSize, RefreshRange, StandardTiming};

const EDID_DATA_LENGTH: usize = 128;
/// Offset of the first 18-byte descriptor block; there are four, back to back.
const DESCRIPTOR_BASE: usize = 54;
const DESCRIPTOR_LEN: usize = 18;
const DESCRIPTOR_COUNT: usize = 4;
/// Descriptor tags we emit (EDID 1.4 §3.10.3).
const TAG_SERIAL_STRING: u8 = 0xFF;
const TAG_RANGE_LIMITS: u8 = 0xFD;
const TAG_PRODUCT_NAME: u8 = 0xFC;
const TAG_DUMMY: u8 = 0x10;
/// Range-descriptor flag byte: "range limits only" — no GTF/CVT formula. This is the *only*
/// variant Linux accepts for the VRR/`monitor_range` info (`drm_edid.c` `get_monitor_range`),
/// and it keeps inferred modes to the standard DMT list filtered by the range.
const RANGE_LIMITS_ONLY: u8 = 0x01;
/// Feature-support bit 0 (byte 24): continuous-frequency display. Linux requires it *together*
/// with the range descriptor before it will read the monitor's refresh range at all.
const FEATURE_CONTINUOUS_FREQ: u8 = 1 << 0;
/// Video input definition (byte 20): digital input, 8 bits per colour, DisplayPort. Left zero,
/// this byte means *analog* — which is what every EDID parser then reported for a virtual
/// display that has never been anything but digital, and it denies the guest a colour depth.
const VIDEO_INPUT_DIGITAL_8BPC_DP: u8 = 0x80 | (0b010 << 4) | 0x05;
/// Byte 126: number of extension blocks following the base block.
const EXTENSION_COUNT_OFFSET: usize = 126;
const DISPLAYID_EXT_TAG: u8 = 0x70;
const DISPLAYID_VERSION_1_3: u8 = 0x13;
const DISPLAYID_TYPE_I_TIMING: u8 = 0x03;
const DISPLAYID_SECTION_HEADER_LEN: usize = 4;
const DISPLAYID_BLOCK_HEADER_LEN: usize = 3;
const DISPLAYID_TIMING_LEN: usize = 20;
/// The section and its checksum sit between the extension tag and the extension checksum.
const DISPLAYID_MAX_TIMINGS: usize =
    (EDID_DATA_LENGTH - 1 - DISPLAYID_SECTION_HEADER_LEN - DISPLAYID_BLOCK_HEADER_LEN - 1 - 1)
        / DISPLAYID_TIMING_LEN;
const DISPLAYID_TIMING_PREFERRED: u8 = 0x80;
const DISPLAYID_ASPECT_UNDEFINED: u8 = 0x08;

const DEFAULT_HORIZONTAL_BLANKING: u16 = 560;
const DEFAULT_VERTICAL_BLANKING: u16 = 50;
const DEFAULT_HORIZONTAL_FRONT_PORCH: u16 = 64;
const DEFAULT_VERTICAL_FRONT_PORCH: u16 = 1;
const DEFAULT_HORIZONTAL_SYNC_PULSE: u16 = 192;
const DEFAULT_VERTICAL_SYNC_PULSE: u16 = 3;
const MILLIMETERS_PER_INCH: f32 = 25.4;

#[derive(Clone)]
pub struct EdidInfo {
    width: u32,
    height: u32,
    refresh_rate: u32,
    horizontal_blanking: u16,
    vertical_blanking: u16,
    horizontal_front: u16,
    vertical_front: u16,
    horizontal_sync: u16,
    vertical_sync: u16,
    width_millimeters: u16,
    height_millimeters: u16,
    /// limina: the optional identity / mode-list / range extensions (see module docs).
    params: EdidParams,
}

impl EdidInfo {
    /// Only width, height and refresh rate are required for the graphics stack to work, so instead
    /// of pulling actual numbers from the system, we just use some typical values to populate other
    /// fields for now.
    pub fn new(width: u32, height: u32, params: &EdidParams) -> Self {
        let (width_millimeters, height_millimeters) = match params.physical_size {
            PhysicalSize::Dpi(dpi) => (
                ((width as f32 / dpi as f32) * MILLIMETERS_PER_INCH) as u16,
                ((height as f32 / dpi as f32) * MILLIMETERS_PER_INCH) as u16,
            ),
            PhysicalSize::DimensionsMillimeters(width, height) => (width, height),
        };

        Self {
            width,
            height,
            refresh_rate: params.refresh_rate,
            horizontal_blanking: DEFAULT_HORIZONTAL_BLANKING,
            vertical_blanking: DEFAULT_VERTICAL_BLANKING,
            horizontal_front: DEFAULT_HORIZONTAL_FRONT_PORCH,
            vertical_front: DEFAULT_VERTICAL_FRONT_PORCH,
            horizontal_sync: DEFAULT_HORIZONTAL_SYNC_PULSE,
            vertical_sync: DEFAULT_VERTICAL_SYNC_PULSE,
            width_millimeters,
            height_millimeters,
            params: *params,
        }
    }

    pub fn width_centimeters(&self) -> u8 {
        (self.width_millimeters / 10) as u8
    }

    pub fn height_centimeters(&self) -> u8 {
        (self.height_millimeters / 10) as u8
    }

    pub fn bytes(self) -> Box<[u8]> {
        // A base-block detailed timing holds a 16-bit clock and 12-bit sizes. A
        // larger mode goes in a DisplayID extension, whose Type I timing holds
        // a 24-bit clock and 16-bit sizes, all stored minus one.
        let extended = self.displayid_timings();
        let extensions = usize::from(!extended.is_empty());

        let mut edid_box: Box<[u8]> =
            vec![0; (1 + extensions) * EDID_DATA_LENGTH].into_boxed_slice();
        let (edid, extension) = edid_box.split_at_mut(EDID_DATA_LENGTH);

        populate_header(edid, self.params.identity.as_ref());
        populate_edid_version(edid);
        populate_size(edid, &self);
        populate_features(edid, &self.params);
        populate_standard_timings(edid, &self);
        populate_descriptors(edid, &self);

        edid[EXTENSION_COUNT_OFFSET] = extensions as u8;
        calculate_checksum(edid);

        if extensions == 1 {
            populate_displayid(extension, &self, &extended);
            calculate_checksum(extension);
        }

        edid_box
    }

    /// The advertised modes a base detailed timing cannot hold, preferred first. The base
    /// block still carries the preferred mode, clamped or scaled down, for a guest that does
    /// not read DisplayID; Linux sorts the DisplayID copy first when the sizes match, and
    /// virtio-gpu drops a preferred mode of another size.
    fn displayid_timings(&self) -> Vec<ExtendedTiming> {
        let mut out = Vec::new();
        let mut consider = |width, height, refresh_hz, preferred| {
            let clock = self.clock(width, height, refresh_hz);
            if !fits_base_block(width, height, clock) && fits_displayid(width, height, clock) {
                out.push(ExtendedTiming {
                    width,
                    height,
                    refresh_hz,
                    preferred,
                });
            }
        };
        consider(self.width, self.height, self.refresh_rate, true);
        if let Some(alt) = self.params.alt_mode.as_ref() {
            consider(alt.width, alt.height, alt.refresh_hz, false);
        }
        if out.len() > DISPLAYID_MAX_TIMINGS {
            debug!(
                "edid: {} timings overflow the base block, {DISPLAYID_MAX_TIMINGS} fit one \
                 DisplayID extension; dropping {}",
                out.len(),
                out.len() - DISPLAYID_MAX_TIMINGS
            );
            out.truncate(DISPLAYID_MAX_TIMINGS);
        }
        out
    }

    /// The pixel clock in 10 kHz steps.
    ///
    /// The formula for getting refresh rate out of this value is:
    ///   refresh_rate = clk * 10000 / (htotal * vtotal)
    /// Solving for clk:
    ///   clk = (refresh_rate * htotal * vtotal) / 10000
    ///
    /// Pseudocode of kernel logic for vrefresh:
    ///    vtotal := mode->vtotal;
    ///    calc_val := (clock * 1000) / htotal
    ///    refresh := (calc_val + vtotal / 2) / vtotal
    ///    if flags & INTERLACE: refresh *= 2
    ///    if flags & DBLSCAN: refresh /= 2
    ///    if vscan > 1: refresh /= vscan
    fn clock(&self, width: u32, height: u32, refresh_rate: u32) -> u64 {
        let htotal = u64::from(width) + u64::from(self.horizontal_blanking);
        let vtotal = u64::from(height) + u64::from(self.vertical_blanking);
        let pixels = htotal.saturating_mul(vtotal);
        match self.exact_millihertz(width, height, refresh_rate) {
            // To the field's own 10 kHz step: what the guest's vblank timer runs off.
            Some(mhz) => {
                u64::from(mhz)
                    .saturating_mul(pixels)
                    .saturating_add(5_000_000)
                    / 10_000_000
            }
            // Historical: in 100 kHz steps, which put a 60 Hz 2560x1440 mode at 59.995 Hz.
            None => (u64::from(refresh_rate).saturating_mul(pixels) / 10000 + 5) / 10 * 10,
        }
    }

    /// The exact rate to time this mode at, when it is the preferred mode and one was given.
    fn exact_millihertz(&self, width: u32, height: u32, refresh_hz: u32) -> Option<u32> {
        self.params
            .refresh_millihertz
            .filter(|_| (width, height, refresh_hz) == (self.width, self.height, self.refresh_rate))
    }
}

fn fits_base_block(width: u32, height: u32, clock: u64) -> bool {
    width < 4096 && height < 4096 && clock <= u64::from(u16::MAX)
}

fn fits_displayid(width: u32, height: u32, clock: u64) -> bool {
    (1..=1 << 24).contains(&clock)
        && (1..=1 << 16).contains(&width)
        && (1..=1 << 16).contains(&height)
}

/// Fill the four 18-byte descriptor blocks, in priority order:
///
/// 0. the **detailed timing for the display's current mode** — must come first: EDID 1.4 makes
///    the first detailed timing the preferred mode unconditionally (`drm_edid.c`
///    `add_detailed_modes`), and the guest prunes any *other* preferred mode that doesn't match
///    the size we simultaneously push through `GET_DISPLAY_INFO` (`virtgpu_display.c`
///    `virtio_gpu_conn_mode_valid`).
/// 1. the product name — the identity anchor, always present.
/// 2. the monitor range limits, when set.
/// 3. the alternate detailed timing, when set (non-preferred, being second).
/// 4. the serial string, when set.
///
/// Only the first four survive. With no limina extensions in play this reduces to exactly the
/// historical two blocks + two zeroed ones, so the default output is unchanged byte for byte.
fn populate_descriptors(edid: &mut [u8], info: &EdidInfo) {
    let identity = info.params.identity.as_ref();
    let mut blocks: Vec<[u8; DESCRIPTOR_LEN]> = Vec::with_capacity(DESCRIPTOR_COUNT);

    // EDID 1.4 requires a timing in the first descriptor, so a mode too large for one is
    // divided by the smallest whole factor that fits.
    let factor = info.width.max(info.height) / 4096 + 1;
    blocks.push(detailed_timing_descriptor(
        info,
        (info.width / factor).max(1),
        (info.height / factor).max(1),
        info.refresh_rate,
    ));
    blocks.push(string_descriptor(
        TAG_PRODUCT_NAME,
        identity.map_or(DEFAULT_PRODUCT_NAME, |i| i.product_name),
    ));
    if let Some(range) = info.params.range.as_ref() {
        blocks.push(range_limits_descriptor(range));
    }
    if let Some(alt) = info
        .params
        .alt_mode
        .as_ref()
        .filter(|alt| alt.width < 4096 && alt.height < 4096)
    {
        blocks.push(detailed_timing_descriptor(
            info,
            alt.width,
            alt.height,
            alt.refresh_hz,
        ));
    }
    if let Some(serial) = identity.and_then(|i| i.serial_string) {
        blocks.push(string_descriptor(TAG_SERIAL_STRING, serial));
    }
    if blocks.len() > DESCRIPTOR_COUNT {
        // A base EDID block has room for four descriptors and no more. Everything load-bearing
        // (the preferred timing, the product name) is at the front of the priority order, so
        // what falls off here is an extra: say so rather than dropping it silently.
        debug!(
            "edid: {} descriptors requested, {DESCRIPTOR_COUNT} fit; dropping the lowest-priority \
             {} (a DisplayID extension block would carry them)",
            blocks.len(),
            blocks.len() - DESCRIPTOR_COUNT
        );
    }
    blocks.truncate(DESCRIPTOR_COUNT);

    // Spare blocks: a proper "unused" descriptor once we're emitting a limina identity, but
    // left as zeroes on the historical path so that output stays byte-identical. (Linux is
    // happy either way — it skips a descriptor whose pixel clock is 0 and whose tag it doesn't
    // know — but a zero tag is not a legal descriptor and stricter parsers do complain.)
    if identity.is_some() {
        while blocks.len() < DESCRIPTOR_COUNT {
            blocks.push(dummy_descriptor());
        }
    }

    for (index, block) in blocks.iter().enumerate() {
        let start = DESCRIPTOR_BASE + index * DESCRIPTOR_LEN;
        edid[start..start + DESCRIPTOR_LEN].copy_from_slice(block);
    }
}

/// A mode bound for the DisplayID extension block.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct ExtendedTiming {
    width: u32,
    height: u32,
    refresh_hz: u32,
    preferred: bool,
}

/// A DisplayID 1.3 extension block with one Type I detailed timing per mode.
fn populate_displayid(extension: &mut [u8], info: &EdidInfo, timings: &[ExtendedTiming]) {
    let timings_length = timings.len() * DISPLAYID_TIMING_LEN;
    let block_length = DISPLAYID_BLOCK_HEADER_LEN + timings_length;

    extension[0] = DISPLAYID_EXT_TAG;
    let section = &mut extension[1..];
    section[0] = DISPLAYID_VERSION_1_3;
    section[1] = block_length as u8;
    section[2] = 0x00; // no product type
    section[3] = 0; // no further sections

    let block = &mut section[DISPLAYID_SECTION_HEADER_LEN..][..block_length];
    block[0] = DISPLAYID_TYPE_I_TIMING;
    block[1] = 0x00;
    block[2] = timings_length as u8;
    for (timing, out) in timings.iter().zip(
        block[DISPLAYID_BLOCK_HEADER_LEN..]
            .as_chunks_mut::<DISPLAYID_TIMING_LEN>()
            .0,
    ) {
        let clock = info.clock(timing.width, timing.height, timing.refresh_hz) as u32 - 1;
        out[0..3].copy_from_slice(&clock.to_le_bytes()[..3]);
        out[3] = DISPLAYID_ASPECT_UNDEFINED
            | if timing.preferred {
                DISPLAYID_TIMING_PREFERRED
            } else {
                0
            };
        let fields = [
            timing.width,
            u32::from(info.horizontal_blanking),
            u32::from(info.horizontal_front),
            u32::from(info.horizontal_sync),
            timing.height,
            u32::from(info.vertical_blanking),
            u32::from(info.vertical_front),
            u32::from(info.vertical_sync),
        ];
        for (i, field) in fields.into_iter().enumerate() {
            out[4 + 2 * i..6 + 2 * i].copy_from_slice(&((field - 1) as u16).to_le_bytes());
        }
    }

    let end = DISPLAYID_SECTION_HEADER_LEN + block_length;
    let sum = section[..end].iter().fold(0u8, |a, &b| a.wrapping_add(b));
    section[end] = sum.wrapping_neg();
}

/// The historical product name. Padded to 13 bytes with the `0x0A` terminator the spec asks for.
const DEFAULT_PRODUCT_NAME: [u8; 13] = *b"krun-display\n";

/// A string descriptor (product name `0xFC`, serial `0xFF`): 5-byte header then 13 bytes of
/// already-padded ASCII (§3.10.3.4).
fn string_descriptor(tag: u8, text: [u8; 13]) -> [u8; DESCRIPTOR_LEN] {
    let mut block = [0u8; DESCRIPTOR_LEN];
    block[0..5].copy_from_slice(&[0x00, 0x00, 0x00, tag, 0x00]);
    block[5..].copy_from_slice(&text);
    block
}

/// The monitor range-limits descriptor (`0xFD`). We always use the "range limits only" variant:
/// it is the one Linux requires before it will believe the refresh range (and hence before VRR
/// can ever be advertised), and it keeps guest-inferred modes to the DMT list clipped by the
/// range instead of a synthesized GTF/CVT continuum.
fn range_limits_descriptor(range: &RefreshRange) -> [u8; DESCRIPTOR_LEN] {
    let mut block = [0u8; DESCRIPTOR_LEN];
    block[0..4].copy_from_slice(&[0x00, 0x00, 0x00, TAG_RANGE_LIMITS]);
    // Byte 4 is the EDID 1.4 offset-flags byte: a set bit means "add 255 to this bound".
    // The horizontal rates need it — a 4K panel at 120 Hz is 265 kHz, past what the byte
    // holds — and understating the bound would have the guest prune a mode we advertise.
    let (min_h, min_h_offset) = split_offset(range.min_horizontal_khz);
    let (max_h, max_h_offset) = split_offset(range.max_horizontal_khz);
    block[4] = (u8::from(min_h_offset) << 2) | (u8::from(max_h_offset) << 3);
    block[5] = range.min_vertical_hz;
    block[6] = range.max_vertical_hz;
    block[7] = min_h;
    block[8] = max_h;
    // Max pixel clock, in 10 MHz steps, rounded *up* so the advertised limit never sits below
    // a mode we also advertise.
    block[9] = range.max_pixel_clock_mhz.div_ceil(10).min(0xFF) as u8;
    block[10] = RANGE_LIMITS_ONLY;
    // Padding mandated for the range-limits-only variant.
    block[11] = 0x0A;
    block[12..].fill(0x20);
    block
}

/// Split a range bound into the descriptor's byte plus its "+255" offset flag, saturating at
/// the 510 the encoding can express at all.
fn split_offset(value: u16) -> (u8, bool) {
    match value {
        0..=255 => (value as u8, false),
        _ => ((value - 255).min(255) as u8, true),
    }
}

/// The "unused descriptor" filler (§3.10.3.11).
fn dummy_descriptor() -> [u8; DESCRIPTOR_LEN] {
    let mut block = [0u8; DESCRIPTOR_LEN];
    block[3] = TAG_DUMMY;
    block[5] = 0x0A;
    block[6..].fill(0x20);
    block
}

/// Video input definition (20) and feature-support (24). Declaring continuous frequency is what
/// lets the guest read the range descriptor at all (`drm_edid.c` `drm_get_monitor_range` bails
/// without it), so the range and that bit are set together or not at all.
fn populate_features(edid: &mut [u8], params: &EdidParams) {
    edid[20] = VIDEO_INPUT_DIGITAL_8BPC_DP;
    if params.range.is_some() {
        edid[24] |= FEATURE_CONTINUOUS_FREQ;
    }
}

fn detailed_timing_descriptor(
    info: &EdidInfo,
    width: u32,
    height: u32,
    refresh_rate: u32,
) -> [u8; DESCRIPTOR_LEN] {
    let mut block = [0u8; DESCRIPTOR_LEN];
    populate_detailed_timing(&mut block, info, width, height, refresh_rate);
    block
}

fn populate_detailed_timing(
    edid_block: &mut [u8],
    info: &EdidInfo,
    width: u32,
    height: u32,
    refresh_rate: u32,
) {
    assert_eq!(edid_block.len(), 18);

    // Detailed timings
    //
    // 18 Byte Descriptors - 72 Bytes
    // The 72 bytes in this section are divided into four data fields. Each of the four data fields
    // are 18 bytes in length. These 18 byte data fields shall contain either detailed timing data
    // as described in Section 3.10.2 or other types of data as described in Section 3.10.3. The
    // addresses and the contents of the four 18 byte descriptors are shown in Table 3.20.
    //
    // We leave the bottom 6 bytes of this block purposefully empty.
    let horizontal_blanking_lsb: u8 = (info.horizontal_blanking & 0xFF) as u8;
    let horizontal_blanking_msb: u8 = ((info.horizontal_blanking >> 8) & 0x0F) as u8;

    let vertical_blanking_lsb: u8 = (info.vertical_blanking & 0xFF) as u8;
    let vertical_blanking_msb: u8 = ((info.vertical_blanking >> 8) & 0x0F) as u8;

    // The pixel clock is what controls the refresh timing information. A mode above the
    // field's 655.35 MHz is clamped, not wrapped: the size still comes through and the
    // refresh is understated; the DisplayID block carries the honest timing.
    let rounded = info.clock(width, height, refresh_rate);
    if rounded > u64::from(u16::MAX) {
        info!(
            "edid: {width}x{height}@{refresh_rate} needs a {} MHz pixel clock, above the \
             655.35 MHz a detailed timing can express; the detailed timing understates the \
             refresh, the DisplayID block carries it",
            rounded / 100
        );
    }
    let clock = rounded.min(u64::from(u16::MAX)) as u16;
    edid_block[0..2].copy_from_slice(&clock.to_le_bytes());

    let width_lsb: u8 = (width & 0xFF) as u8;
    let width_msb: u8 = ((width >> 8) & 0x0F) as u8;

    // Horizointal Addressable Video in pixels.
    edid_block[2] = width_lsb;
    // Horizontal blanking in pixels.
    edid_block[3] = horizontal_blanking_lsb;
    // Upper bits of the two above vals.
    edid_block[4] = horizontal_blanking_msb | (width_msb << 4);

    let vertical_active: u32 = height;
    let vertical_active_lsb: u8 = (vertical_active & 0xFF) as u8;
    let vertical_active_msb: u8 = ((vertical_active >> 8) & 0x0F) as u8;

    // Vertical addressable video in *lines*
    edid_block[5] = vertical_active_lsb;
    // Vertical blanking in lines
    edid_block[6] = vertical_blanking_lsb;
    // Sigbits of the above.
    edid_block[7] = vertical_blanking_msb | (vertical_active_msb << 4);

    let horizontal_front_lsb: u8 = (info.horizontal_front & 0xFF) as u8; // least sig 8 bits
    let horizontal_front_msb: u8 = ((info.horizontal_front >> 8) & 0x03) as u8; // most sig 2 bits
    let horizontal_sync_lsb: u8 = (info.horizontal_sync & 0xFF) as u8; // least sig 8 bits
    let horizontal_sync_msb: u8 = ((info.horizontal_sync >> 8) & 0x03) as u8; // most sig 2 bits

    let vertical_front_lsb: u8 = (info.vertical_front & 0x0F) as u8; // least sig 4 bits
    let vertical_front_msb: u8 = ((info.vertical_front >> 8) & 0x0F) as u8; // most sig 2 bits
    let vertical_sync_lsb: u8 = (info.vertical_sync & 0xFF) as u8; // least sig 4 bits
    let vertical_sync_msb: u8 = ((info.vertical_sync >> 8) & 0x0F) as u8; // most sig 2 bits

    // Horizontal front porch in pixels.
    edid_block[8] = horizontal_front_lsb;
    // Horizontal sync pulse width in pixels.
    edid_block[9] = horizontal_sync_lsb;
    // LSB of vertical front porch and sync pulse
    edid_block[10] = vertical_sync_lsb | (vertical_front_lsb << 4);
    // Upper 2 bits of these values.
    edid_block[11] = vertical_sync_msb
        | (vertical_front_msb << 2)
        | (horizontal_sync_msb << 4)
        | (horizontal_front_msb << 6);

    let width_millimeters_lsb: u8 = (info.width_millimeters & 0xFF) as u8; // least sig 8 bits
    let width_millimeters_msb: u8 = ((info.width_millimeters >> 8) & 0xF) as u8; // most sig 4 bits

    let height_millimeters_lsb: u8 = (info.height_millimeters & 0xFF) as u8; // least sig 8 bits
    let height_millimeters_msb: u8 = ((info.height_millimeters >> 8) & 0xF) as u8; // most sig 4 bits

    edid_block[12] = width_millimeters_lsb;
    edid_block[13] = height_millimeters_lsb;
    edid_block[14] = height_millimeters_msb | (width_millimeters_msb << 4);
}

// The EDID header. This is defined by the EDID spec.
fn populate_header(edid: &mut [u8], identity: Option<&EdidIdentity>) {
    edid[0] = 0x00;
    edid[1] = 0xFF;
    edid[2] = 0xFF;
    edid[3] = 0xFF;
    edid[4] = 0xFF;
    edid[5] = 0xFF;
    edid[6] = 0xFF;
    edid[7] = 0x00;

    // Red Hat 'RHT' is also used in QEMU, though it is not technically officially assigned.
    // A caller-supplied identity overrides it (limina names its own displays), and the whole
    // triple travels together: vendor + product + serial is what a guest compositor keys its
    // remembered per-monitor configuration on, so these must stay put across mode changes.
    let manufacturer_name = identity.map_or(*b"RHT", |i| i.manufacturer);
    // 00001 -> A, 00010 -> B, etc
    let manufacturer_id: u16 = manufacturer_name
        .iter()
        .map(|c| (c.to_ascii_uppercase().wrapping_sub(b'A').wrapping_add(1)) & 0x1F)
        .fold(0u16, |res, lsb| (res << 5) | (lsb as u16));
    edid[8..10].copy_from_slice(&manufacturer_id.to_be_bytes());

    let manufacture_product_id: u16 = identity.map_or(1, |i| i.product_id);
    edid[10..12].copy_from_slice(&manufacture_product_id.to_le_bytes());

    let serial_id: u32 = identity.map_or(1, |i| i.serial);
    edid[12..16].copy_from_slice(&serial_id.to_le_bytes());

    let manufacture_week: u8 = 30;
    edid[16] = manufacture_week;

    let manufacture_year: u32 = 2025;
    edid[17] = (manufacture_year - 1990u32) as u8;
}

// The standard timings are 8 timing modes with a lower priority (and different data format)
// than the 4 detailed timing modes. A caller may supply its own list (the host display's real
// modes); otherwise the built-in one below is used. These are never *preferred* modes, which is
// what makes it safe to advertise sizes the display isn't currently set to.
fn populate_standard_timings(edid: &mut [u8], info: &EdidInfo) {
    if let Some(timings) = info.params.standard_timings.as_ref() {
        for (index, slot) in timings.iter().enumerate() {
            let encoded = slot.and_then(encode_standard_timing);
            let (byte0, byte1) = encoded.unwrap_or(UNUSED_STANDARD_TIMING);
            edid[0x26 + (index * 2)] = byte0;
            edid[0x27 + (index * 2)] = byte1;
        }
        return;
    }

    const fn aspect_ratio(width: u32, height: u32) -> (u32, u32) {
        let divisor = gcd(width, height);
        (width / divisor, height / divisor)
    }

    const fn aspect_ratio_bits(width: u32, height: u32) -> u8 {
        match aspect_ratio(width, height) {
            (8, 5) => 0x0,
            (4, 3) => 0x1,
            (5, 4) => 0x2,
            (16, 9) => 0x3,
            _ => panic!("Not a standard aspect ratio"),
        }
    }

    const fn resolution(width: u32, height: u32) -> (u32, u32, u8) {
        (width, height, aspect_ratio_bits(width, height))
    }

    const RESOLUTIONS: [(u32, u32, u8); 8] = [
        resolution(800, 600),
        resolution(1280, 1024),
        resolution(1400, 1050),
        resolution(1440, 900),
        resolution(1600, 900),
        resolution(1680, 1050),
        resolution(1856, 1392),
        resolution(1920, 1200),
    ];

    // Index 0 is horizontal pixels / 8 - 31.
    // Index 1 is the aspect ratio in bits 7-6 and (refresh rate - 60) in bits 5-0 (EDID §3.9;
    // `EDID_TIMING_ASPECT_SHIFT` = 6 in Linux's `drm_edid.h`). The aspect bits MUST be shifted
    // into place — writing them unshifted lands them in the refresh field, which silently
    // turns e.g. 1600x900 (aspect code 3) into 1600x1000 @ 63 Hz. All eight entries here are
    // 60 Hz, so the refresh field is zero. Modes larger than the display are left out, and the
    // unused slots are marked 0x0101.
    let mut slot = 0;
    for (width, height, aspect_ratio_bits) in RESOLUTIONS {
        if width > info.width || height > info.height {
            continue;
        }
        edid[0x26 + (slot * 2)] = (width / 8 - 31) as u8;
        edid[0x27 + (slot * 2)] = aspect_ratio_bits << 6;
        slot += 1;
    }
    for i in slot..8 {
        edid[0x26 + (i * 2)] = 0x01;
        edid[0x27 + (i * 2)] = 0x01;
    }
}

/// The "unused" standard-timing slot (EDID §3.9: `0x01, 0x01`).
const UNUSED_STANDARD_TIMING: (u8, u8) = (0x01, 0x01);

/// Encode one caller-supplied standard timing, or `None` when the entry can't be represented:
/// the format only admits widths that are a multiple of 8 in `256..=2288`, refresh rates in
/// `60..=123`, and the four aspect ratios below. Dropping an unrepresentable mode is the right
/// failure — mis-encoding one advertises a resolution the caller never asked for.
fn encode_standard_timing(timing: StandardTiming) -> Option<(u8, u8)> {
    let width = u32::from(timing.width);
    let height = u32::from(timing.height);
    if width % 8 != 0 || !(256..=2288).contains(&width) || height == 0 {
        return None;
    }
    if !(60..=123).contains(&timing.refresh_hz) {
        return None;
    }
    let divisor = gcd(width, height);
    let aspect_bits: u8 = match (width / divisor, height / divisor) {
        (16, 10) | (8, 5) => 0x0,
        (4, 3) => 0x1,
        (5, 4) => 0x2,
        (16, 9) => 0x3,
        _ => return None,
    };
    let byte0 = (width / 8 - 31) as u8;
    let byte1 = (aspect_bits << 6) | ((timing.refresh_hz - 60) as u8 & 0x3F);
    Some((byte0, byte1))
}

// Per the EDID spec, needs to be 1 and 4.
fn populate_edid_version(edid: &mut [u8]) {
    edid[18] = 1;
    edid[19] = 4;
}

fn populate_size(edid: &mut [u8], info: &EdidInfo) {
    edid[21] = info.width_centimeters();
    edid[22] = info.height_centimeters();
}

fn calculate_checksum(edid: &mut [u8]) {
    let mut checksum: u8 = 0;
    for byte in edid.iter().take(EDID_DATA_LENGTH - 1) {
        checksum = checksum.wrapping_add(*byte);
    }

    if checksum != 0 {
        checksum = 255 - checksum + 1;
    }

    edid[127] = checksum;
}

const fn gcd(x: u32, y: u32) -> u32 {
    match y {
        0 => x,
        _ => gcd(y, x % y),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::display::types::DetailedMode;
    use crate::display::types::StandardTimings;

    /// Decode a 13-byte descriptor payload the way a parser would: up to the `0x0A` terminator.
    fn descriptor_text(block: &[u8]) -> String {
        let payload = &block[5..18];
        let end = payload.iter().position(|b| *b == 0x0A).unwrap_or(13);
        String::from_utf8_lossy(&payload[..end]).into_owned()
    }

    fn descriptor(edid: &[u8], index: usize) -> &[u8] {
        let start = DESCRIPTOR_BASE + index * DESCRIPTOR_LEN;
        &edid[start..start + DESCRIPTOR_LEN]
    }

    /// A descriptor is a *detailed timing* iff its pixel clock (first two bytes) is non-zero;
    /// otherwise byte 3 is the display-descriptor tag. Same rule Linux uses.
    fn is_detailed_timing(block: &[u8]) -> bool {
        block[0] != 0 || block[1] != 0
    }

    /// Decode a detailed timing back to (width, height, refresh Hz), inverting the generator via
    /// the kernel's own formula (`refresh = clock * 10000 / (htotal * vtotal)`).
    fn decode_detailed(block: &[u8]) -> (u32, u32, u32) {
        let clock = u16::from_le_bytes([block[0], block[1]]) as u32;
        let width = block[2] as u32 | (((block[4] >> 4) as u32) << 8);
        let h_blank = block[3] as u32 | ((block[4] & 0x0F) as u32) << 8;
        let height = block[5] as u32 | (((block[7] >> 4) as u32) << 8);
        let v_blank = block[6] as u32 | ((block[7] & 0x0F) as u32) << 8;
        let htotal = width + h_blank;
        let vtotal = height + v_blank;
        // Rounded, as `drm_mode_vrefresh` does — the pixel clock only has 10 kHz resolution, so
        // an exact division would report 121 Hz for a 120 Hz mode.
        let pixels = htotal * vtotal;
        let refresh = (clock * 10000 + pixels / 2) / pixels;
        (width, height, refresh)
    }

    /// Decode the standard-timing list the way `drm_mode_std` does: `hsize = byte0 * 8 + 248`,
    /// aspect ratio from bits 7-6, vertical frequency = bits 5-0 + 60.
    fn decode_standard_timings(edid: &[u8]) -> Vec<(u32, u32, u32)> {
        let mut out = Vec::new();
        for index in 0..8 {
            let byte0 = edid[0x26 + index * 2];
            let byte1 = edid[0x27 + index * 2];
            if (byte0, byte1) == UNUSED_STANDARD_TIMING {
                continue;
            }
            let hsize = byte0 as u32 * 8 + 248;
            let vsize = match byte1 >> 6 {
                0x0 => hsize * 10 / 16,
                0x1 => hsize * 3 / 4,
                0x2 => hsize * 4 / 5,
                _ => hsize * 9 / 16,
            };
            out.push((hsize, vsize, (byte1 & 0x3F) as u32 + 60));
        }
        out
    }

    /// Parse the DisplayID extension exactly as `drm_displayid.c` does: validate the structure
    /// checksum over `sizeof(header) + bytes + 1` starting at extension byte 1, walk the blocks
    /// from byte 5, and decode each Type I timing with `drm_mode_displayid_detailed`'s
    /// arithmetic (a 10 kHz clock). Returns (width, height, refresh Hz, preferred) per timing.
    ///
    /// Deliberately an independent reimplementation rather than a call back into the generator —
    /// a decoder that shares the encoder's mistakes proves nothing.
    fn decode_displayid(edid: &[u8]) -> Vec<(u32, u32, u32, bool)> {
        assert_eq!(edid.len(), 256, "no extension present");
        assert_eq!(edid[126], 1, "the base block must declare the extension");
        let ext = &edid[128..];
        assert_eq!(ext[0], DISPLAYID_EXT_TAG);

        // "EDID extensions block checksum isn't for us": the structure spans [1, 127).
        let bytes = ext[2] as usize;
        let dispid_length = DISPLAYID_SECTION_HEADER_LEN + bytes + 1;
        assert!(
            dispid_length < 127,
            "DisplayID structure overruns the block"
        );
        let csum = ext[1..1 + dispid_length]
            .iter()
            .fold(0u8, |acc, b| acc.wrapping_add(*b));
        assert_eq!(csum, 0, "DisplayID checksum invalid");

        let mut out = Vec::new();
        let mut idx = 1 + DISPLAYID_SECTION_HEADER_LEN;
        let end = 1 + DISPLAYID_SECTION_HEADER_LEN + bytes;
        while idx + DISPLAYID_BLOCK_HEADER_LEN <= end {
            let tag = ext[idx];
            let num_bytes = ext[idx + 2] as usize;
            assert!(idx + DISPLAYID_BLOCK_HEADER_LEN + num_bytes <= end);
            if tag == DISPLAYID_TYPE_I_TIMING {
                assert_eq!(
                    num_bytes % 20,
                    0,
                    "the kernel drops a block that isn't a multiple of 20"
                );
                for t in 0..num_bytes / 20 {
                    let b = &ext[idx + DISPLAYID_BLOCK_HEADER_LEN + t * 20..];
                    let clock = (b[0] as u64 | (b[1] as u64) << 8 | (b[2] as u64) << 16) + 1;
                    let field = |at: usize| (b[at] as u32 | (b[at + 1] as u32) << 8) + 1;
                    let hactive = field(4);
                    let hblank = field(6);
                    let vactive = field(12);
                    let vblank = field(14);
                    let pixels = u64::from((hactive + hblank) * (vactive + vblank));
                    let refresh = ((clock * 10000 + pixels / 2) / pixels) as u32;
                    out.push((hactive, vactive, refresh, b[3] & 0x80 != 0));
                }
            }
            idx += DISPLAYID_BLOCK_HEADER_LEN + num_bytes;
        }
        out
    }

    fn checksum_is_valid(edid: &[u8]) -> bool {
        edid.iter().fold(0u8, |acc, b| acc.wrapping_add(*b)) == 0
    }

    fn name(text: &str) -> [u8; 13] {
        let mut out = [0x20u8; 13];
        let bytes = text.as_bytes();
        let len = bytes.len().min(12);
        out[..len].copy_from_slice(&bytes[..len]);
        out[len] = 0x0A;
        out
    }

    fn identity() -> EdidIdentity {
        EdidIdentity {
            manufacturer: *b"LMN",
            product_id: 0xBEEF,
            serial: 0x0123_4567,
            product_name: name("Built-in"),
            serial_string: Some(name("HOST-UUID-1")),
        }
    }

    fn build(width: u32, height: u32, params: &EdidParams) -> Box<[u8]> {
        EdidInfo::new(width, height, params).bytes()
    }

    #[test]
    fn default_edid_is_well_formed() {
        let edid = build(1920, 1080, &EdidParams::default());

        assert_eq!(
            &edid[0..8],
            &[0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00]
        );
        assert_eq!((edid[18], edid[19]), (1, 4), "EDID 1.4");
        assert!(checksum_is_valid(&edid));
        assert!(is_detailed_timing(descriptor(&edid, 0)));
        assert_eq!(descriptor(&edid, 1)[3], TAG_PRODUCT_NAME);
        assert_eq!(descriptor_text(descriptor(&edid, 1)), "krun-display");
        assert_eq!(decode_detailed(descriptor(&edid, 0)), (1920, 1080, 60));
        // The display is digital, not analog — byte 20 was left zero, which every parser reads
        // as an analog input.
        assert_eq!(edid[20] & 0x80, 0x80, "digital input bit");
        assert_eq!((edid[20] >> 4) & 0x07, 0b010, "8 bits per colour");
        // No identity ⇒ the historical anonymous one, and no range ⇒ no continuous-frequency bit.
        assert_eq!(&edid[10..12], &1u16.to_le_bytes());
        assert_eq!(&edid[12..16], &1u32.to_le_bytes());
        assert_eq!(edid[24] & FEATURE_CONTINUOUS_FREQ, 0);
    }

    /// The built-in standard timings must decode back to the resolutions they name. This is the
    /// regression test for the aspect bits having been written unshifted, which silently turned
    /// five of the eight entries into different resolutions (1600x900 → 1600x1000 @ 63 Hz).
    #[test]
    fn builtin_standard_timings_decode_to_their_resolutions() {
        // Large enough that the size cap keeps all eight.
        let edid = build(2560, 1600, &EdidParams::default());
        let decoded = decode_standard_timings(&edid);

        for expected in [
            (1440, 900, 60),
            (1600, 900, 60),
            (800, 600, 60),
            (1680, 1050, 60),
            (1856, 1392, 60),
            (1280, 1024, 60),
            (1400, 1050, 60),
            (1920, 1200, 60),
        ] {
            assert!(
                decoded.contains(&expected),
                "standard timing {expected:?} missing; decoded list was {decoded:?}"
            );
        }
    }

    /// The point of the whole exercise: a mode change must not disturb one identity byte.
    #[test]
    fn identity_survives_a_mode_change() {
        let params = EdidParams {
            identity: Some(identity()),
            ..EdidParams::default()
        };
        let small = build(1280, 800, &params);
        let large = build(2560, 1440, &params);

        // Vendor / product / serial / manufacture date: bytes 8..18.
        assert_eq!(&small[8..18], &large[8..18]);
        // And the string descriptors that carry the name and serial.
        assert_eq!(descriptor(&small, 1), descriptor(&large, 1));
        assert_eq!(descriptor_text(descriptor(&small, 1)), "Built-in");
        let serial_index = 2;
        assert_eq!(descriptor(&small, serial_index)[3], TAG_SERIAL_STRING);
        assert_eq!(
            descriptor(&small, serial_index),
            descriptor(&large, serial_index)
        );

        // The timing, meanwhile, must have moved.
        assert_eq!(decode_detailed(descriptor(&small, 0)), (1280, 800, 60));
        assert_eq!(decode_detailed(descriptor(&large, 0)), (2560, 1440, 60));
        assert!(checksum_is_valid(&small) && checksum_is_valid(&large));
    }

    #[test]
    fn identity_encodes_the_manufacturer_and_ids() {
        let params = EdidParams {
            identity: Some(identity()),
            ..EdidParams::default()
        };
        let edid = build(1920, 1080, &params);

        // 'LMN' → five bits per letter, big-endian: L=12, M=13, N=14.
        let expected = ((12u16) << 10) | ((13u16) << 5) | 14u16;
        assert_eq!(&edid[8..10], &expected.to_be_bytes());
        assert_eq!(&edid[10..12], &0xBEEFu16.to_le_bytes());
        assert_eq!(&edid[12..16], &0x0123_4567u32.to_le_bytes());
    }

    /// Two different host displays must never collide, and the same one must be reproducible.
    #[test]
    fn distinct_identities_produce_distinct_edids() {
        let a = EdidParams {
            identity: Some(identity()),
            ..EdidParams::default()
        };
        let mut other = identity();
        other.serial = 0x89AB_CDEF;
        other.product_name = name("External");
        let b = EdidParams {
            identity: Some(other),
            ..EdidParams::default()
        };

        assert_ne!(build(1920, 1080, &a), build(1920, 1080, &b));
        assert_eq!(build(1920, 1080, &a), build(1920, 1080, &a));
    }

    /// The range descriptor and the continuous-frequency feature bit must appear together —
    /// Linux ignores the range entirely without the bit (`drm_get_monitor_range`), and the
    /// "range limits only" flag is the only variant it accepts for the VRR range.
    #[test]
    fn range_limits_are_emitted_in_the_form_linux_accepts() {
        let params = EdidParams {
            identity: Some(identity()),
            range: Some(RefreshRange {
                min_vertical_hz: 48,
                max_vertical_hz: 120,
                min_horizontal_khz: 30,
                max_horizontal_khz: 200,
                max_pixel_clock_mhz: 675,
            }),
            ..EdidParams::default()
        };
        let edid = build(3024, 1964, &params);

        assert_eq!(edid[24] & FEATURE_CONTINUOUS_FREQ, FEATURE_CONTINUOUS_FREQ);
        let block = descriptor(&edid, 2);
        assert_eq!(block[3], TAG_RANGE_LIMITS);
        assert_eq!(block[4], 0x00, "no vfreq offsets");
        assert_eq!((block[5], block[6]), (48, 120));
        assert_eq!((block[7], block[8]), (30, 200));
        assert_eq!(block[9], 68, "max pixel clock rounds UP to a 10 MHz step");
        assert_eq!(block[10], RANGE_LIMITS_ONLY);
        assert!(checksum_is_valid(&edid));
    }

    /// The alternate mode must land in a *later* detailed-timing slot: EDID 1.4 makes the first
    /// detailed timing preferred, and the guest prunes any preferred mode that disagrees with
    /// the size pushed through GET_DISPLAY_INFO.
    #[test]
    fn alt_mode_is_a_non_preferred_second_detailed_timing() {
        // The match-host geometry of a ProMotion MacBook panel (screen *points*, which is what
        // limina drives the guest to), at both of its refresh rates.
        let params = EdidParams {
            identity: Some(identity()),
            refresh_rate: 120,
            alt_mode: Some(DetailedMode {
                width: 1512,
                height: 982,
                refresh_hz: 60,
            }),
            ..EdidParams::default()
        };
        let edid = build(1512, 982, &params);

        let first = descriptor(&edid, 0);
        assert!(is_detailed_timing(first));
        assert_eq!(decode_detailed(first), (1512, 982, 120));

        let alt_index = (0..DESCRIPTOR_COUNT)
            .skip(1)
            .find(|i| is_detailed_timing(descriptor(&edid, *i)))
            .expect("the alternate detailed timing should occupy a later slot");
        assert_eq!(
            decode_detailed(descriptor(&edid, alt_index)),
            (1512, 982, 60)
        );
    }

    /// A mode whose pixel clock overflows the 16-bit field must be *clamped*, never wrapped:
    /// wrapping silently advertised 3024x1964 @ 120 Hz as a 30 Hz mode. The size — which is
    /// what actually drives the scanout — must still be exact.
    #[test]
    fn an_exact_rate_sets_the_preferred_clock_to_the_field_precision() {
        let params = EdidParams {
            identity: Some(identity()),
            refresh_rate: 60,
            refresh_millihertz: Some(59_950),
            alt_mode: Some(DetailedMode {
                width: 1920,
                height: 1080,
                refresh_hz: 60,
            }),
            ..EdidParams::default()
        };
        let edid = build(2560, 1440, &params);
        let clock = |block: &[u8]| u32::from(u16::from_le_bytes([block[0], block[1]]));
        let total = |block: &[u8]| {
            let (w, h, _) = decode_detailed(block);
            let hb = block[3] as u32 | ((block[4] & 0x0F) as u32) << 8;
            let vb = block[6] as u32 | ((block[7] & 0x0F) as u32) << 8;
            u64::from((w + hb) * (h + vb))
        };
        let preferred = descriptor(&edid, 0);
        // The rate the guest's timer will run at, from the encoded clock.
        let millihertz = u64::from(clock(preferred)) * 10_000_000 / total(preferred);
        assert!(
            millihertz.abs_diff(59_950) <= 2,
            "the preferred mode runs at {millihertz} mHz, not 59950"
        );
        // Still a 60 Hz mode by name.
        assert_eq!(decode_detailed(preferred).2, 60);
        // Only the preferred mode is retimed.
        let alt = descriptor(&edid, 2);
        assert_eq!(decode_detailed(alt), (1920, 1080, 60));
        let historical = build(
            2560,
            1440,
            &EdidParams {
                refresh_millihertz: None,
                ..params
            },
        );
        assert_eq!(clock(alt), clock(descriptor(&historical, 2)));
    }

    #[test]
    fn without_an_exact_rate_the_clock_is_unchanged() {
        let base = EdidParams {
            identity: Some(identity()),
            ..EdidParams::default()
        };
        assert_eq!(base.refresh_millihertz, None);
        let edid = build(2560, 1440, &base);
        // 60 * 3120 * 1490 / 10000, rounded to 100 kHz: the historical 278.9 MHz.
        let block = descriptor(&edid, 0);
        assert_eq!(u16::from_le_bytes([block[0], block[1]]), 27890);
    }

    #[test]
    fn an_overflowing_pixel_clock_saturates_instead_of_wrapping() {
        let params = EdidParams {
            identity: Some(identity()),
            refresh_rate: 120,
            ..EdidParams::default()
        };
        let edid = build(3024, 1964, &params);

        let block = descriptor(&edid, 0);
        assert_eq!(u16::from_le_bytes([block[0], block[1]]), u16::MAX);
        let (width, height, refresh) = decode_detailed(block);
        assert_eq!((width, height), (3024, 1964));
        assert!(
            refresh < 120,
            "an unencodable refresh must be understated, not fabricated (got {refresh})"
        );
    }

    /// 7680x4320 @ 120 Hz needs refresh * htotal * vtotal ≈ 4.4e9, past `u32::MAX`: the
    /// whole-Hz path must saturate the detailed timing, not overflow (a debug-build panic).
    #[test]
    fn an_8k_high_refresh_mode_does_not_overflow_the_clock_product() {
        let params = EdidParams {
            identity: Some(identity()),
            refresh_rate: 120,
            ..EdidParams::default()
        };
        let edid = build(7680, 4320, &params);

        let block = descriptor(&edid, 0);
        assert_eq!(u16::from_le_bytes([block[0], block[1]]), u16::MAX);
        assert_eq!(decode_displayid(&edid), vec![(7680, 4320, 120, true)]);
    }

    /// The DisplayID copy of an over-ceiling preferred mode keeps the host panel's exact rate,
    /// at the same 10 kHz step as a detailed timing.
    #[test]
    fn an_over_ceiling_mode_keeps_its_exact_rate_in_displayid() {
        let params = EdidParams {
            identity: Some(identity()),
            refresh_rate: 120,
            refresh_millihertz: Some(119_880),
            ..EdidParams::default()
        };
        let edid = build(3024, 1964, &params);
        let ext = &edid[128..];
        let timing = &ext[8..28];
        let clock =
            (u64::from(timing[0]) | u64::from(timing[1]) << 8 | u64::from(timing[2]) << 16) + 1;
        let pixels = u64::from(
            (3024 + DEFAULT_HORIZONTAL_BLANKING as u32) * (1964 + DEFAULT_VERTICAL_BLANKING as u32),
        );
        let millihertz = clock * 10_000_000 / pixels;
        assert!(
            millihertz.abs_diff(119_880) <= 2,
            "the DisplayID mode runs at {millihertz} mHz, not 119880"
        );
        assert_eq!(decode_displayid(&edid), vec![(3024, 1964, 120, true)]);
    }

    /// An alternate mode too large for a detailed timing rides only in DisplayID: a base
    /// descriptor would write its size modulo 4096.
    #[test]
    fn an_alternate_mode_too_large_for_a_detailed_timing_is_only_in_displayid() {
        let params = EdidParams {
            identity: Some(identity()),
            refresh_rate: 60,
            alt_mode: Some(DetailedMode {
                width: 5120,
                height: 2880,
                refresh_hz: 60,
            }),
            ..EdidParams::default()
        };
        let edid = build(2560, 1440, &params);

        assert_eq!(decode_displayid(&edid), vec![(5120, 2880, 60, false)]);
        assert!(
            (1..DESCRIPTOR_COUNT).all(|i| !is_detailed_timing(descriptor(&edid, i))),
            "no base descriptor carries the alternate mode"
        );
    }

    #[test]
    fn supplied_standard_timings_replace_the_builtin_list() {
        let mut timings: StandardTimings = [None; 8];
        timings[0] = Some(StandardTiming {
            width: 1920,
            height: 1080,
            refresh_hz: 60,
        });
        timings[1] = Some(StandardTiming {
            width: 1280,
            height: 800,
            refresh_hz: 120,
        });
        let params = EdidParams {
            identity: Some(identity()),
            standard_timings: Some(timings),
            ..EdidParams::default()
        };
        let edid = build(1920, 1080, &params);

        let decoded = decode_standard_timings(&edid);
        assert_eq!(decoded, vec![(1920, 1080, 60), (1280, 800, 120)]);
    }

    /// Modes the format can't express are dropped, never mis-encoded into a different mode.
    #[test]
    fn unrepresentable_standard_timings_are_dropped() {
        for bad in [
            // Width not a multiple of 8.
            StandardTiming {
                width: 900,
                height: 600,
                refresh_hz: 60,
            },
            // Width out of the encodable range.
            StandardTiming {
                width: 3024,
                height: 1964,
                refresh_hz: 60,
            },
            // Refresh out of the 60..=123 window.
            StandardTiming {
                width: 1920,
                height: 1080,
                refresh_hz: 144,
            },
            // Not one of the four encodable aspect ratios.
            StandardTiming {
                width: 1024,
                height: 600,
                refresh_hz: 60,
            },
        ] {
            assert_eq!(
                encode_standard_timing(bad),
                None,
                "should not encode {bad:?}"
            );
        }
    }

    /// Spare descriptor slots get the proper "unused" tag on the limina path, and stay zeroed on
    /// the historical one (so that output is byte-identical to what callers already got).
    #[test]
    fn spare_descriptors_are_tagged_only_on_the_identity_path() {
        let plain = build(1920, 1080, &EdidParams::default());
        assert_eq!(descriptor(&plain, 2), [0u8; DESCRIPTOR_LEN]);
        assert_eq!(descriptor(&plain, 3), [0u8; DESCRIPTOR_LEN]);

        let mut ident = identity();
        ident.serial_string = None;
        let params = EdidParams {
            identity: Some(ident),
            ..EdidParams::default()
        };
        let edid = build(1920, 1080, &params);
        assert_eq!(descriptor(&edid, 2)[3], TAG_DUMMY);
        assert_eq!(descriptor(&edid, 3)[3], TAG_DUMMY);
        assert!(checksum_is_valid(&edid));
    }

    /// Physical size tracks the mode at constant DPI — deliberately, so a resize never changes
    /// the DPI the guest computes and therefore never flips its scale factor mid-drag.
    #[test]
    fn dpi_is_constant_across_a_resize() {
        let params = EdidParams {
            identity: Some(identity()),
            physical_size: PhysicalSize::Dpi(150),
            ..EdidParams::default()
        };
        let small = build(1500, 1000, &params);
        let large = build(3000, 2000, &params);

        // 1500 px @ 150 dpi = 10 in = 254 mm ⇒ 25 cm; double the pixels, double the size.
        assert_eq!((small[21], small[22]), (25, 16));
        assert_eq!((large[21], large[22]), (50, 33));
    }

    fn identity_named(manufacturer: [u8; 3], product_name: [u8; 13]) -> EdidParams {
        EdidParams {
            identity: Some(EdidIdentity {
                manufacturer,
                product_id: 1,
                serial: 1,
                product_name,
                serial_string: None,
            }),
            ..EdidParams::default()
        }
    }

    fn decode_manufacturer(edid: &[u8]) -> [u8; 3] {
        let id = u16::from_be_bytes([edid[8], edid[9]]);
        [
            b'A' + ((id >> 10) & 0x1F) as u8 - 1,
            b'A' + ((id >> 5) & 0x1F) as u8 - 1,
            b'A' + (id & 0x1F) as u8 - 1,
        ]
    }

    #[test]
    fn manufacturer_encoding() {
        let edid = build(1920, 1080, &EdidParams::default());
        assert_eq!(decode_manufacturer(&edid), *b"RHT");
        let edid = build(1920, 1080, &identity_named(*b"GGL", name("x")));
        assert_eq!(decode_manufacturer(&edid), *b"GGL");
    }

    // Android's PhysicalDisplayId is derived from the EDID manufacturer ID
    // (bytes 8-9) and a CityHash of the display name (descriptor 0xFC).
    // The Cuttlefish APEX IDC files hardcode hashes for manufacturer "GGL"
    // and display name "CrosvmDisplay". This test verifies our EDID produces
    // the exact bytes Android expects, so touch routing works without
    // modifying any Android code.
    #[test]
    fn crosvm_display_android_id_compatibility() {
        let edid = build(1920, 1080, &identity_named(*b"GGL", *b"CrosvmDisplay"));

        // Android reads manufacturer ID as big-endian u16 from bytes 8-9.
        // GGL: G=7, G=7, L=12 → (7 << 10) | (7 << 5) | 12 = 0x1CEC
        let manufacturer_id = u16::from_be_bytes([edid[8], edid[9]]);
        assert_eq!(manufacturer_id, 0x1CEC);

        // Android extracts the display name from the 0xFC descriptor (bytes 77-90),
        // strips the newline terminator, and hashes via CityHash64. Verify the name
        // is stored verbatim so the hash will match.
        assert_eq!(&edid[72..77], &[0x00, 0x00, 0x00, 0xFC, 0x00]);
        assert_eq!(&edid[77..90], b"CrosvmDisplay");
    }

    /// Standard timings never advertise a mode larger than the display.
    #[test]
    fn builtin_standard_timings_fit_the_display() {
        let edid = build(1024, 768, &EdidParams::default());
        let decoded = decode_standard_timings(&edid);
        assert_eq!(decoded, vec![(800, 600, 60)]);
    }

    /// The default identity has to describe a monitor a desktop mode could plausibly belong to.
    ///
    /// A caller that never sets a physical size gets this, and a guest compositor takes it at its
    /// word: at 300 dpi a 2560x1440 display measured 8.5 x 4.8 inches, so mutter read a ~10"
    /// retina panel and laid a seated desktop out at scale 2. Only window-driven boots escaped
    /// it, by replacing the identity with the host screen's — every headless or capture boot kept
    /// the phantom panel for the life of the VM.
    #[test]
    fn the_default_physical_size_is_a_desktop_panel_not_a_phone() {
        let edid = build(2560, 1440, &EdidParams::default());
        let (cm_w, cm_h) = (edid[21] as f32, edid[22] as f32);
        let diagonal_inches = (cm_w * cm_w + cm_h * cm_h).sqrt() / 2.54;
        assert!(
            (24.0..=34.0).contains(&diagonal_inches),
            "2560x1440 with no identity set should read as a desktop monitor, got \
             {diagonal_inches:.1}\" ({cm_w}x{cm_h} cm)"
        );
    }

    /// A mode the base block cannot express gets an honest copy in a DisplayID Type I timing:
    /// 3024x1964 @ 120 Hz needs an 866 MHz pixel clock, 1.3x the 655.35 MHz the base detailed
    /// timing tops out at. Without this the guest is told 90 Hz and can never select 120.
    #[test]
    fn a_mode_over_the_base_clock_ceiling_is_carried_in_a_displayid_block() {
        let params = EdidParams {
            refresh_rate: 120,
            identity: Some(identity()),
            ..EdidParams::default()
        };
        let edid = build(3024, 1964, &params);

        assert_eq!(edid.len(), 256, "an extension block must be appended");
        assert!(
            checksum_is_valid(&edid[..128]),
            "base checksum covers byte 126"
        );
        assert!(checksum_is_valid(&edid[128..]));

        // The base block still carries the mode at the *size* the guest is being driven to —
        // that is what `virtio_gpu_conn_mode_valid` matches against — with a clamped refresh.
        let base = decode_detailed(descriptor(&edid, 0));
        assert_eq!((base.0, base.1), (3024, 1964));
        assert!(
            base.2 < 120,
            "the base timing is necessarily clamped, got {}",
            base.2
        );

        // ...and the extension carries the truth, marked preferred so it sorts ahead of it.
        let timings = decode_displayid(&edid);
        assert_eq!(timings.len(), 1);
        assert_eq!(timings[0], (3024, 1964, 120, true));
    }

    /// A mode that fits the base block must not grow an extension: the historical single-block
    /// output stays byte for byte what it was.
    #[test]
    fn a_representable_mode_emits_no_extension() {
        let edid = build(1920, 1080, &EdidParams::default());
        assert_eq!(edid.len(), 128);
        assert_eq!(edid[126], 0, "extension count stays zero");
        assert!(checksum_is_valid(&edid));
    }

    /// Only the overflowing timings go to the extension. An alt mode that fits stays a base
    /// descriptor; one that doesn't joins the block, non-preferred (there is one preferred mode).
    #[test]
    fn only_overflowing_timings_move_to_the_extension() {
        // Current mode overflows, alt is a comfortable 60 Hz at the same size.
        let params = EdidParams {
            refresh_rate: 120,
            identity: Some(identity()),
            alt_mode: Some(DetailedMode {
                width: 3024,
                height: 1964,
                refresh_hz: 60,
            }),
            ..EdidParams::default()
        };
        let edid = build(3024, 1964, &params);
        let timings = decode_displayid(&edid);
        assert_eq!(
            timings,
            vec![(3024, 1964, 120, true)],
            "only the 120 Hz mode overflows"
        );
        // The 60 Hz alt is still an ordinary base descriptor (slot 2: no range is set here,
        // so the alt timing follows the product name directly).
        assert_eq!(decode_detailed(descriptor(&edid, 2)), (3024, 1964, 60));

        // Now make the alt overflow too: it joins the block and is NOT preferred.
        let params = EdidParams {
            alt_mode: Some(DetailedMode {
                width: 3024,
                height: 1964,
                refresh_hz: 100,
            }),
            ..params
        };
        let timings = decode_displayid(&build(3024, 1964, &params));
        assert_eq!(
            timings,
            vec![(3024, 1964, 120, true), (3024, 1964, 100, false)]
        );
    }

    /// The kernel drops the whole block if its length isn't a multiple of 20, and rejects the
    /// whole structure on a bad checksum — both are asserted inside `decode_displayid`, so this
    /// pins the block header fields it reads to get there.
    #[test]
    fn the_displayid_block_declares_what_the_kernel_expects() {
        let params = EdidParams {
            refresh_rate: 120,
            ..EdidParams::default()
        };
        let edid = build(3024, 1964, &params);
        let ext = &edid[128..];
        assert_eq!(ext[0], 0x70, "DISPLAYID_EXT");
        assert_eq!(ext[1], 0x13, "DisplayID 1.3");
        assert_eq!(ext[2] as usize, DISPLAYID_BLOCK_HEADER_LEN + 20);
        assert_eq!(ext[4], 0, "no further DisplayID sections");
        assert_eq!(ext[5], 0x03, "Type I detailed timing");
        assert_eq!(ext[7], 20, "one 20-byte timing");
        // Everything past the structure and before the EDID extension checksum is padding.
        assert!(
            ext[1 + DISPLAYID_SECTION_HEADER_LEN + ext[2] as usize + 1..127]
                .iter()
                .all(|b| *b == 0)
        );
    }

    /// A horizontal rate past 255 kHz — a 4K panel at 120 Hz — must ride the EDID 1.4 "+255"
    /// offset flag rather than clamp, or the guest prunes the very mode we advertise.
    #[test]
    fn a_horizontal_rate_over_the_byte_uses_the_offset_flag() {
        assert_eq!(split_offset(242), (242, false));
        assert_eq!(split_offset(255), (255, false));
        assert_eq!(split_offset(265), (10, true));
        assert_eq!(split_offset(510), (255, true));
        // Past what the encoding can express at all: saturate rather than wrap.
        assert_eq!(split_offset(9000), (255, true));

        let range = RefreshRange {
            min_vertical_hz: 48,
            max_vertical_hz: 120,
            min_horizontal_khz: 106,
            max_horizontal_khz: 265,
            max_pixel_clock_mhz: 1200,
        };
        let params = EdidParams {
            identity: Some(identity()),
            range: Some(range),
            ..EdidParams::default()
        };
        let edid = build(3840, 2160, &params);
        let block = descriptor(&edid, 2);
        assert_eq!(block[3], TAG_RANGE_LIMITS);
        assert_eq!(block[4], 1 << 3, "only the max-horizontal offset is set");
        assert_eq!(block[7], 106, "the min fits the byte untouched");
        assert_eq!(block[8], 10, "265 - 255");
        assert_eq!(
            block[5..7],
            [48, 120],
            "vertical rates never need the offset"
        );
    }

    /// The base block's detailed timing as (clock in 10 kHz, width, height).
    fn base_block_mode(edid: &[u8]) -> (u64, u32, u32) {
        let dtd = &edid[54..72];
        let clock = u16::from_le_bytes([dtd[0], dtd[1]]);
        let width = dtd[2] as u32 | ((dtd[4] as u32 >> 4) << 8);
        let height = dtd[5] as u32 | ((dtd[7] as u32 >> 4) << 8);
        (clock as u64, width, height)
    }

    /// The pixel clock in 10 kHz, rounded to 100 kHz, with the default blanking.
    fn expected_clock(width: u32, height: u32, refresh_rate: u32) -> u64 {
        let pixels = (width as u64 + DEFAULT_HORIZONTAL_BLANKING as u64)
            * (height as u64 + DEFAULT_VERTICAL_BLANKING as u64);
        ((refresh_rate as u64).saturating_mul(pixels) / 10000 + 5) / 10 * 10
    }

    /// What a guest that doesn't read DisplayID gets: the size divided by the
    /// smallest whole factor that fits 12 bits, its clock capped at 16 bits.
    fn expected_base_block(width: u32, height: u32, refresh_rate: u32) -> (u64, u32, u32) {
        let factor = width.max(height) / 4096 + 1;
        let (width, height) = ((width / factor).max(1), (height / factor).max(1));
        let clock = expected_clock(width, height, refresh_rate).min(u16::MAX as u64);
        (clock, width, height)
    }

    /// The DisplayID extension's Type I timing as (clock in 10 kHz, width,
    /// height), or None without an extension.
    fn displayid_mode(edid: &[u8]) -> Option<(u64, u32, u32)> {
        if edid[126] == 0 {
            return None;
        }
        assert_eq!(edid[126], 1);
        let ext = &edid[128..256];
        assert_eq!(ext[0], 0x70);
        let section = &ext[1..];
        let section_length = section[1] as usize;
        assert_eq!(section_length, 23);
        let sum = section[..4 + section_length + 1]
            .iter()
            .fold(0u8, |a, &b| a.wrapping_add(b));
        assert_eq!(sum, 0, "DisplayID section checksum");
        assert_eq!(section[4], 0x03, "Type I timing");
        let timing = &ext[8..];
        assert_eq!(timing[3] & 0x80, 0x80, "preferred");
        let field = |i: usize| u16::from_le_bytes([timing[i], timing[i + 1]]) as u32 + 1;
        let clock = u32::from_le_bytes([timing[0], timing[1], timing[2], 0]) as u64 + 1;
        Some((clock, field(4), field(12)))
    }

    #[test]
    fn modes_beyond_the_base_block() {
        for (width, height, refresh_rate) in [
            (1920, 1080, 60),
            (2560, 1440, 144),
            (2392, 1800, 120),
            (3024, 1964, 120),
            (3840, 2160, 60),
            (3840, 2160, 120),
            (3840, 2160, 144),
            (4096, 2160, 60),
            (5120, 2880, 60),
            (6016, 3384, 60),
            (7680, 4320, 60),
            (7680, 4320, 120),
            (8192, 8192, 60),
            (8192, 2, 60),
        ] {
            let params = EdidParams {
                refresh_rate,
                ..EdidParams::default()
            };
            let edid = EdidInfo::new(width, height, &params).bytes();

            for block in edid.chunks(EDID_DATA_LENGTH) {
                let sum = block.iter().fold(0u8, |a, &b| a.wrapping_add(b));
                assert_eq!(sum, 0, "{width}x{height}@{refresh_rate} checksum");
            }
            let mode = (expected_clock(width, height, refresh_rate), width, height);
            let base_block = base_block_mode(&edid);
            assert_eq!(
                displayid_mode(&edid).unwrap_or(base_block),
                mode,
                "{width}x{height}@{refresh_rate} preferred mode"
            );
            assert_eq!(
                base_block,
                expected_base_block(width, height, refresh_rate),
                "{width}x{height}@{refresh_rate} base block"
            );
        }
    }

    #[test]
    fn base_block_only_when_the_mode_fits() {
        let edid = EdidInfo::new(3840, 2160, &EdidParams::default()).bytes();
        assert_eq!(edid.len(), EDID_DATA_LENGTH);
        assert_eq!(edid[126], 0);
    }

    #[test]
    fn base_block_only_when_the_mode_fits_neither() {
        for (width, height, refresh_rate) in [
            (16384, 16384, 610),
            (65537, 1080, 60),
            (65536, 65536, u32::MAX),
        ] {
            let params = EdidParams {
                refresh_rate,
                ..EdidParams::default()
            };
            let edid = EdidInfo::new(width, height, &params).bytes();
            assert_eq!(edid.len(), EDID_DATA_LENGTH);
            assert_eq!(edid[126], 0);
            assert_eq!(
                base_block_mode(&edid),
                expected_base_block(width, height, refresh_rate)
            );
        }
    }
}
