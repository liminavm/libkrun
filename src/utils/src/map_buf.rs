// Copyright 2026 The libkrun Authors
// SPDX-License-Identifier: Apache-2.0

//! Byte buffers in a mapping of their own, for the snapshot-sized ones.
//!
//! macOS's allocator keeps a large block it is given back, and the pages stay in the process's
//! `phys_footprint` until the host runs short: a buffer of hundreds of MB freed after a restore is
//! billed to the VM for the rest of its life. A [`MapBuf`] is unmapped when it is dropped, so what
//! it held leaves the footprint at once.

use std::ops::{Deref, DerefMut, Range};
use std::sync::Arc;

#[cfg(unix)]
mod imp {
    use std::ptr::NonNull;

    /// An anonymous private mapping of at least `cap` bytes, zeroed.
    pub struct Map {
        ptr: NonNull<u8>,
        cap: usize,
    }

    // SAFETY: the mapping is plain memory this value alone owns.
    unsafe impl Send for Map {}
    // SAFETY: as above; shared access only reads.
    unsafe impl Sync for Map {}

    impl Map {
        pub fn new(cap: usize) -> Self {
            if cap == 0 {
                return Map {
                    ptr: NonNull::dangling(),
                    cap,
                };
            }
            // SAFETY: a fresh anonymous mapping, placed by the kernel.
            let p = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    cap,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                    -1,
                    0,
                )
            };
            // As an allocation the heap refuses does.
            if p == libc::MAP_FAILED {
                std::alloc::handle_alloc_error(std::alloc::Layout::array::<u8>(cap).unwrap());
            }
            Map {
                ptr: NonNull::new(p.cast()).expect("mmap placed a mapping at 0"),
                cap,
            }
        }

        pub fn cap(&self) -> usize {
            self.cap
        }

        pub fn as_slice(&self) -> &[u8] {
            // SAFETY: `cap` bytes this value owns, zeroed by the kernel.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.cap) }
        }

        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            // SAFETY: as in `as_slice`, and `&mut self` is the only way in.
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.cap) }
        }
    }

    impl Drop for Map {
        fn drop(&mut self) {
            if self.cap > 0 {
                // SAFETY: the mapping `new` made, unmapped once.
                unsafe { libc::munmap(self.ptr.as_ptr().cast(), self.cap) };
            }
        }
    }
}

#[cfg(not(unix))]
mod imp {
    pub struct Map(Box<[u8]>);

    impl Map {
        pub fn new(cap: usize) -> Self {
            Map(vec![0; cap].into_boxed_slice())
        }
        pub fn cap(&self) -> usize {
            self.0.len()
        }
        pub fn as_slice(&self) -> &[u8] {
            &self.0
        }
        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            &mut self.0
        }
    }
}

/// A growable byte buffer that leaves the process's footprint when it is dropped.
pub struct MapBuf {
    map: imp::Map,
    len: usize,
}

impl MapBuf {
    /// Empty, with room for `cap` bytes. Room not written to costs no memory.
    pub fn with_capacity(cap: usize) -> Self {
        MapBuf {
            map: imp::Map::new(cap),
            len: 0,
        }
    }

    /// `len` zero bytes.
    pub fn zeroed(len: usize) -> Self {
        MapBuf {
            map: imp::Map::new(len),
            len,
        }
    }

    pub fn push(&mut self, b: u8) {
        self.extend_from_slice(&[b]);
    }

    pub fn extend_from_slice(&mut self, s: &[u8]) {
        let end = self.len.checked_add(s.len()).expect("capacity overflow");
        if end > self.map.cap() {
            let mut grown = imp::Map::new(end.max(self.map.cap() * 2).max(64 << 10));
            grown.as_mut_slice()[..self.len].copy_from_slice(self);
            self.map = grown;
        }
        self.map.as_mut_slice()[self.len..end].copy_from_slice(s);
        self.len = end;
    }
}

impl Deref for MapBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.map.as_slice()[..self.len]
    }
}

impl DerefMut for MapBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.map.as_mut_slice()[..self.len]
    }
}

impl From<&[u8]> for MapBuf {
    fn from(s: &[u8]) -> Self {
        let mut b = MapBuf::with_capacity(s.len());
        b.extend_from_slice(s);
        b
    }
}

impl Clone for MapBuf {
    fn clone(&self) -> Self {
        MapBuf::from(&self[..])
    }
}

impl PartialEq for MapBuf {
    fn eq(&self, other: &Self) -> bool {
        self[..] == other[..]
    }
}

impl std::fmt::Debug for MapBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MapBuf({} bytes)", self.len)
    }
}

/// Bytes that are a buffer of their own, or a part of a [`MapBuf`] several of them share: what a
/// parser hands out in place of a copy.
#[derive(Clone)]
pub enum SharedBytes {
    Own(Vec<u8>),
    Part(Arc<MapBuf>, Range<usize>),
}

impl SharedBytes {
    /// The bytes at `r`, still in the same buffer where that is shared.
    pub fn part(&self, r: Range<usize>) -> SharedBytes {
        match self {
            SharedBytes::Own(v) => SharedBytes::Own(v[r].to_vec()),
            SharedBytes::Part(b, all) => {
                assert!(r.start <= r.end && r.end <= all.len());
                SharedBytes::Part(b.clone(), all.start + r.start..all.start + r.end)
            }
        }
    }
}

impl Default for SharedBytes {
    fn default() -> Self {
        SharedBytes::Own(Vec::new())
    }
}

impl Deref for SharedBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            SharedBytes::Own(v) => v,
            SharedBytes::Part(b, r) => &b[r.clone()],
        }
    }
}

impl From<Vec<u8>> for SharedBytes {
    fn from(v: Vec<u8>) -> Self {
        SharedBytes::Own(v)
    }
}

impl From<MapBuf> for SharedBytes {
    fn from(b: MapBuf) -> Self {
        let all = 0..b.len();
        SharedBytes::Part(Arc::new(b), all)
    }
}

impl PartialEq for SharedBytes {
    fn eq(&self, other: &Self) -> bool {
        self[..] == other[..]
    }
}

impl std::fmt::Debug for SharedBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SharedBytes({} bytes)", self.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_map_buf_grows_and_keeps_its_bytes() {
        let mut b = MapBuf::with_capacity(0);
        assert!(b.is_empty());
        let mut want = Vec::new();
        for i in 0..200_000u32 {
            b.extend_from_slice(&i.to_le_bytes());
            want.extend_from_slice(&i.to_le_bytes());
        }
        b.push(9);
        want.push(9);
        assert_eq!(&b[..], &want[..]);
        assert_eq!(b.clone(), b);
        assert!(MapBuf::zeroed(70_000).iter().all(|&x| x == 0));
    }

    #[test]
    fn a_part_outlives_the_handle_it_was_taken_from() {
        let whole = Arc::new(MapBuf::from(&b"0123456789"[..]));
        let part = SharedBytes::Part(whole.clone(), 2..5);
        drop(whole);
        assert_eq!(&part[..], b"234");
        assert_eq!(&part.part(1..3)[..], b"34");
        assert_eq!(part, SharedBytes::from(b"234".to_vec()));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn a_dropped_map_buf_leaves_the_footprint() {
        fn footprint() -> u64 {
            // SAFETY: plain data, filled by the call for this process.
            let mut info: libc::rusage_info_v2 = unsafe { std::mem::zeroed() };
            let rc = unsafe {
                libc::proc_pid_rusage(
                    libc::getpid(),
                    libc::RUSAGE_INFO_V2,
                    (&raw mut info).cast::<libc::rusage_info_t>(),
                )
            };
            assert_eq!(rc, 0);
            info.ri_phys_footprint
        }
        const LEN: usize = 256 << 20;
        let before = footprint();
        let mut b = MapBuf::zeroed(LEN);
        b.fill(7);
        let full = footprint();
        drop(b);
        let after = footprint();
        let slack = 64 << 20;
        assert!(full >= before + LEN as u64 - slack, "{before} -> {full}");
        assert!(after <= before + slack, "{before} -> {full} -> {after}");
    }
}
