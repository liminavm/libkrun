// Copyright 2026 The limina Authors.
// SPDX-License-Identifier: Apache-2.0

//! What the guest played and when, as a file: `LIMINA_SND_TAP=<path>`, off by default.
//!
//! For measurements that need each sample's time on the host's clock (audio against video, say).
//! The render callback copies every buffer it hands CoreAudio, silence included, into a ring; a
//! thread writes it out. The file is a run of blocks, little-endian 32-bit words:
//!
//! ```text
//! magic "STAP" | channels | frames | frames that came from the guest | latency frames |
//! play time, low and high | callback time, low and high | frames x channels f32 samples
//! ```
//!
//! Times are `CLOCK_MONOTONIC_RAW` nanoseconds. The play time is when CoreAudio gives the
//! buffer's first sample to the device; it is heard `latency frames` later (the device's and its
//! stream's latency). A buffer that did not fit in the ring is left out whole, and counted in the
//! log.

use std::ffi::c_void;
use std::io::Write;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use super::audio_macos::{SpscRing, output_pipeline_frames};

pub(super) const MAGIC: u32 = u32::from_le_bytes(*b"STAP");
pub(super) const HEADER_WORDS: usize = 9;

/// Several seconds of stereo at 48 kHz.
const RING_WORDS: usize = 1 << 20;

#[repr(C)]
struct AudioTimeStamp {
    sample_time: f64,
    host_time: u64,
    rate_scalar: f64,
    word_clock_time: u64,
    smpte: [u32; 6],
    flags: u32,
    reserved: u32,
}
const HOST_TIME_VALID: u32 = 1 << 1;

#[repr(C)]
struct Timebase {
    numer: u32,
    denom: u32,
}

unsafe extern "C" {
    fn mach_absolute_time() -> u64;
    fn mach_continuous_time() -> u64;
    fn mach_timebase_info(info: *mut Timebase) -> i32;
}

pub(crate) struct Tap {
    ring: SpscRing,
    latency_frames: AtomicU32,
    dropped: AtomicU64,
    timebase: Timebase,
}

/// The process's tap, if it was asked for. Opens the file at the first call; not from the render
/// thread.
pub(super) fn get() -> Option<Arc<Tap>> {
    static TAP: OnceLock<Option<Arc<Tap>>> = OnceLock::new();
    TAP.get_or_init(|| {
        let path = std::env::var_os("LIMINA_SND_TAP").filter(|p| !p.is_empty())?;
        match start(path.as_ref()) {
            Ok(tap) => {
                log::info!("snd: writing what the guest plays to {}", path.display());
                Some(tap)
            }
            Err(e) => {
                log::error!("snd: no tap at {}: {e}", path.display());
                None
            }
        }
    })
    .clone()
}

fn start(path: &std::path::Path) -> std::io::Result<Arc<Tap>> {
    let mut file = std::fs::File::create(path)?;
    let tap = Arc::new(Tap::new(RING_WORDS));
    let ours = tap.clone();
    std::thread::Builder::new()
        .name("snd-tap".into())
        .spawn(move || {
            let mut words = vec![0f32; 1 << 16];
            let mut told = 0;
            loop {
                ours.latency_frames
                    .store(output_pipeline_frames(), Ordering::Relaxed);
                for _ in 0..20 {
                    if let Err(e) = ours.write_out(&mut file, &mut words) {
                        log::error!("snd: the tap stops: {e}");
                        return;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                let dropped = ours.dropped.load(Ordering::Relaxed);
                if dropped != told {
                    log::warn!("snd: the tap has left out {dropped} buffers");
                    told = dropped;
                }
            }
        })?;
    Ok(tap)
}

impl Tap {
    fn new(words: usize) -> Self {
        let mut timebase = Timebase { numer: 1, denom: 1 };
        // SAFETY: fills the struct it is given.
        unsafe { mach_timebase_info(&mut timebase) };
        Tap {
            ring: SpscRing::new(words),
            latency_frames: AtomicU32::new(0),
            dropped: AtomicU64::new(0),
            timebase,
        }
    }

    fn ns(&self, ticks: u64) -> u64 {
        (u128::from(ticks) * u128::from(self.timebase.numer) / u128::from(self.timebase.denom))
            as u64
    }

    /// Take a buffer the render callback has filled. On the realtime thread: no locks, no
    /// allocation.
    ///
    /// # Safety
    /// `stamp` is null or the callback's `AudioTimeStamp`.
    pub(super) unsafe fn note(
        &self,
        stamp: *const c_void,
        channels: usize,
        guest: usize,
        out: &[f32],
    ) {
        // SAFETY: both only read a clock.
        let (absolute, continuous) = unsafe { (mach_absolute_time(), mach_continuous_time()) };
        // SAFETY: by this function's contract.
        let stamp = unsafe { (stamp as *const AudioTimeStamp).as_ref() };
        let play = stamp
            .filter(|s| s.flags & HOST_TIME_VALID != 0)
            // The stamp does not count the Mac's sleep and the frame records' clock does.
            .map_or(0, |s| {
                self.ns(s.host_time + continuous.saturating_sub(absolute))
            });
        let now = self.ns(continuous);
        let header = [
            MAGIC,
            channels as u32,
            (out.len() / channels) as u32,
            (guest / channels) as u32,
            self.latency_frames.load(Ordering::Relaxed),
            play as u32,
            (play >> 32) as u32,
            now as u32,
            (now >> 32) as u32,
        ]
        .map(f32::from_bits);
        if self.ring.space() < header.len() + out.len() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return;
        }
        self.ring.push(&header);
        self.ring.push(out);
    }

    fn write_out(&self, to: &mut impl Write, words: &mut [f32]) -> std::io::Result<()> {
        loop {
            let n = self.ring.pull(words);
            if n == 0 {
                return Ok(());
            }
            let bytes: Vec<u8> = words[..n]
                .iter()
                .flat_map(|w| w.to_bits().to_le_bytes())
                .collect();
            to.write_all(&bytes)?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stamp(host_time: u64, flags: u32) -> AudioTimeStamp {
        AudioTimeStamp {
            sample_time: 0.0,
            host_time,
            rate_scalar: 1.0,
            word_clock_time: 0,
            smpte: [0; 6],
            flags,
            reserved: 0,
        }
    }

    /// Two buffers read back as they were played, with the time CoreAudio gave them, and one that
    /// does not fit leaves no part of itself behind.
    #[test]
    fn the_tap_writes_whole_buffers_with_their_times() {
        let tap = Tap::new(2 * (HEADER_WORDS + 4) + 3);
        tap.latency_frames.store(760, Ordering::Relaxed);
        // SAFETY: a clock read.
        let now = unsafe { mach_absolute_time() };
        let ahead = now + 240_000;
        let s = stamp(ahead, HOST_TIME_VALID);
        let at = &s as *const _ as *const c_void;
        // SAFETY: a stamp, or null.
        unsafe {
            tap.note(at, 2, 4, &[0.1, -0.1, 0.2, -0.2]);
            tap.note(std::ptr::null(), 2, 2, &[0.3, -0.3, 0.0, 0.0]);
            tap.note(at, 2, 4, &[9.0; 4]);
        }
        let mut file = Vec::new();
        tap.write_out(&mut file, &mut [0.0; 5]).unwrap();
        let words: Vec<u32> = file
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(words.len(), 2 * (HEADER_WORDS + 4));
        assert_eq!(tap.dropped.load(Ordering::Relaxed), 1);
        let (a, b) = words.split_at(HEADER_WORDS + 4);
        assert_eq!(a[..5], [MAGIC, 2, 2, 2, 760]);
        assert_eq!(b[..5], [MAGIC, 2, 2, 1, 760]);
        let time = |w: &[u32]| u64::from(w[0]) | u64::from(w[1]) << 32;
        let (play, called) = (time(&a[5..]), time(&a[7..]));
        let lead = tap.ns(240_000);
        assert!(play > called && play - called <= lead, "{play} {called}");
        assert_eq!(time(&b[5..]), 0, "no stamp, no play time");
        assert_eq!(f32::from_bits(a[HEADER_WORDS + 1]), -0.1);
        assert_eq!(f32::from_bits(b[HEADER_WORDS]), 0.3);
    }
}
