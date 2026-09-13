use std::cmp;
use std::os::fd::AsRawFd;
use std::result;
use std::thread;

use utils::epoll::{ControlOperation, Epoll, EpollEvent, EventSet};
use utils::eventfd::EventFd;
use virtio_bindings::virtio_net::VIRTIO_NET_HDR_F_DATA_VALID;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use crate::virtio::net::backend::ConnectError;
use crate::virtio::net::backend::{NetBackend, ReadError, WriteError};
use crate::virtio::net::device::{FrontendError, RxError, TxError, VirtioNetBackend};
#[cfg(target_os = "linux")]
use crate::virtio::net::tap::Tap;
use crate::virtio::net::unixgram::Unixgram;
use crate::virtio::net::unixstream::Unixstream;
use crate::virtio::net::{MAX_BUFFER_SIZE, QUEUE_SIZE, VNET_HDR_LEN};
use crate::virtio::{DeviceQueue, InterruptTransport};

#[cfg(target_os = "macos")]
use std::os::fd::RawFd;

pub struct NetWorker {
    rx_q: DeviceQueue,
    tx_q: DeviceQueue,
    interrupt: InterruptTransport,

    mem: GuestMemoryMmap,
    backend: Box<dyn NetBackend + Send>,
    // Signalled by `Net::reset` (suspend/resume): the worker drains it, drops out of its epoll
    // loop, and exits so the device can be re-activated with fresh queues.
    stop_fd: EventFd,

    rx_frame_buf: [u8; MAX_BUFFER_SIZE],
    rx_frame_buf_len: usize,
    rx_has_deferred_frame: bool,
    // The guest negotiated GUEST_CSUM, so a frame from a proxy can reach it marked checksum-valid.
    rx_data_valid: bool,

    tx_iovec: Vec<(GuestAddress, usize)>,
    tx_frame_buf: [u8; MAX_BUFFER_SIZE],
    tx_frame_len: usize,
    tx_has_deferred_frame: bool,
}

/// Open the network backend from its config. Kept separate from [`NetWorker`] so the backend
/// connection (e.g. the gvproxy unixgram socket) is created once by the [`Net`] device and
/// **preserved across suspend/resume** — the worker borrows it and hands it back on reset, instead
/// of tearing the gateway connection down and reconnecting (which would drop gvproxy).
pub(crate) fn connect_backend(
    cfg_backend: &VirtioNetBackend,
    vnet_features: u64,
) -> Result<Box<dyn NetBackend + Send>, ConnectError> {
    let _ = vnet_features; // only the Tap backend (Linux) uses it
    Ok(match cfg_backend {
        VirtioNetBackend::UnixstreamFd(fd) => Box::new(Unixstream::new(
            fd.try_clone().map_err(ConnectError::DuplicateSocket)?,
        )),
        VirtioNetBackend::UnixstreamPath(path) => Box::new(Unixstream::open(path.clone())?),
        VirtioNetBackend::UnixgramFd(fd, vnet_hdr) => Box::new(
            Unixgram::new(fd.try_clone().map_err(ConnectError::DuplicateSocket)?)
                .with_vnet_hdr(*vnet_hdr),
        ),
        VirtioNetBackend::UnixgramPath(path, vfkit_magic, vnet_hdr) => {
            Box::new(Unixgram::open(path.clone(), *vfkit_magic, *vnet_hdr)?)
        }
        #[cfg(target_os = "linux")]
        VirtioNetBackend::Tap(tap_name) => Box::new(Tap::new(tap_name.clone(), vnet_features)?),
    })
}

impl NetWorker {
    pub fn new(
        rx_q: DeviceQueue,
        tx_q: DeviceQueue,
        interrupt: InterruptTransport,
        mem: GuestMemoryMmap,
        backend: Box<dyn NetBackend + Send>,
        stop_fd: EventFd,
        rx_data_valid: bool,
    ) -> Self {
        Self {
            rx_q,
            tx_q,

            mem,
            backend,
            interrupt,
            stop_fd,

            rx_frame_buf: [0u8; MAX_BUFFER_SIZE],
            rx_frame_buf_len: 0,
            rx_has_deferred_frame: false,
            rx_data_valid,

            tx_frame_buf: [0u8; MAX_BUFFER_SIZE],
            tx_frame_len: 0,
            tx_iovec: Vec::with_capacity(QUEUE_SIZE as usize),
            tx_has_deferred_frame: false,
        }
    }

    /// Run the worker on its own thread. The join handle yields the backend back when the worker
    /// stops (on reset), so the device can reuse the same gateway connection on re-activate.
    pub fn run(self) -> thread::JoinHandle<Box<dyn NetBackend + Send>> {
        thread::Builder::new()
            .name("virtio-net worker".into())
            .spawn(|| self.work())
            .unwrap()
    }

    fn work(mut self) -> Box<dyn NetBackend + Send> {
        #[cfg(target_os = "macos")]
        const TX_TIMER_FD: RawFd = -2;

        let virtq_rx_ev_fd = self.rx_q.event.as_raw_fd();
        let virtq_tx_ev_fd = self.tx_q.event.as_raw_fd();
        let backend_socket = self.backend.raw_socket_fd();
        let stop_ev_fd = self.stop_fd.as_raw_fd();

        let mut epoll = Epoll::new().unwrap();

        let _ = epoll.ctl(
            ControlOperation::Add,
            stop_ev_fd,
            &EpollEvent::new(EventSet::IN, stop_ev_fd as u64),
        );
        let _ = epoll.ctl(
            ControlOperation::Add,
            virtq_rx_ev_fd,
            &EpollEvent::new(EventSet::IN, virtq_rx_ev_fd as u64),
        );
        let _ = epoll.ctl(
            ControlOperation::Add,
            virtq_tx_ev_fd,
            &EpollEvent::new(EventSet::IN, virtq_tx_ev_fd as u64),
        );
        let _ = epoll.ctl(
            ControlOperation::Add,
            backend_socket,
            &EpollEvent::new(
                EventSet::IN | EventSet::OUT | EventSet::EDGE_TRIGGERED | EventSet::READ_HANG_UP,
                backend_socket as u64,
            ),
        );

        let mut epoll_events = vec![EpollEvent::new(EventSet::empty(), 0); 32];
        'poll: loop {
            match epoll.wait(epoll_events.len(), -1, epoll_events.as_mut_slice()) {
                Ok(ev_cnt) => {
                    for event in &epoll_events[0..ev_cnt] {
                        let source = event.fd();
                        let event_set = event.event_set();
                        match event_set {
                            EventSet::IN if source == stop_ev_fd => {
                                // Reset/suspend: drain the signal and exit so the device can be
                                // cleanly re-activated (new queues) on resume.
                                let _ = self.stop_fd.read();
                                break 'poll;
                            }
                            EventSet::IN if source == virtq_rx_ev_fd => {
                                self.process_rx_queue_event();
                            }
                            EventSet::IN if source == virtq_tx_ev_fd => {
                                self.process_tx_queue_event();
                            }
                            _ if source == backend_socket => {
                                if event_set.contains(EventSet::HANG_UP)
                                    || event_set.contains(EventSet::READ_HANG_UP)
                                {
                                    log::error!(
                                        "Got {event_set:?} on backend fd, virtio-net will stop working"
                                    );
                                    eprintln!(
                                        "LIBKRUN VIRTIO-NET FATAL: Backend process seems to have quit or crashed! Networking is now disabled!"
                                    );
                                } else {
                                    if event_set.contains(EventSet::IN) {
                                        self.process_backend_socket_readable()
                                    }

                                    if event_set.contains(EventSet::OUT) {
                                        self.process_backend_socket_writeable()
                                    }
                                }
                            }
                            #[cfg(target_os = "macos")]
                            _ if event_set.is_empty() && source == TX_TIMER_FD => {
                                self.process_tx_loop();
                            }
                            _ => {
                                log::warn!(
                                    "Received unknown event: {event_set:?} from fd: {source:?}"
                                );
                            }
                        }
                    }

                    // Arm the retry timer after processing all events, so it
                    // reflects the final state of tx_has_deferred_frame.
                    #[cfg(target_os = "macos")]
                    if self.tx_has_deferred_frame {
                        let delay = self.backend.write_retry_delay_us();
                        if delay > 0 {
                            epoll.add_oneshot_timer(delay, TX_TIMER_FD as u64);
                        }
                    }
                }
                Err(e) => {
                    debug!("vsock: failed to consume muxer epoll event: {e}");
                }
            }
        }

        // The poll loop broke on `stop_fd` (reset): hand the backend connection back so the device
        // can reuse it when the guest re-activates the NIC on resume, instead of reconnecting.
        self.backend
    }

    fn process_rx_queue_event(&mut self) {
        if let Err(e) = self.rx_q.event.read() {
            log::error!("Failed to get rx event from queue: {e:?}");
        }
        if let Err(e) = self.rx_q.queue.disable_notification(&self.mem) {
            error!("error disabling queue notifications: {e:?}");
        }
        self.process_rx_until_blocked("queue event");
        if let Err(e) = self.rx_q.queue.enable_notification(&self.mem) {
            error!("error disabling queue notifications: {e:?}");
        }
    }

    fn process_tx_queue_event(&mut self) {
        match self.tx_q.event.read() {
            Ok(_) => self.process_tx_loop(),
            Err(e) => {
                log::error!("Failed to get tx queue event from queue: {e:?}");
            }
        }
    }

    fn process_backend_socket_readable(&mut self) {
        if let Err(e) = self.rx_q.queue.enable_notification(&self.mem) {
            error!("error disabling queue notifications: {e:?}");
        }
        self.process_rx_until_blocked("backend socket readable");
        if !self.rx_has_deferred_frame
            && let Err(e) = self.rx_q.queue.disable_notification(&self.mem)
        {
            error!("error disabling queue notifications: {e:?}");
        }
    }

    // With EVENT_IDX the guest only notifies once it passes the last published avail_event, and
    // one published before a pass that deferred a frame is never passed again. Two passes that
    // take no descriptor mean pop() refuses them: stop rather than spin.
    fn process_rx_until_blocked(&mut self, trigger: &str) {
        let mut idle_passes = 0;
        loop {
            let next_avail = self.rx_q.queue.next_avail;
            if let Err(e) = self.process_rx() {
                log::error!("Failed to process rx: {e:?} (triggered by {trigger})");
            }
            if !self.rx_has_deferred_frame {
                return;
            }
            idle_passes = if self.rx_q.queue.next_avail == next_avail {
                idle_passes + 1
            } else {
                0
            };
            match self.rx_q.queue.enable_notification(&self.mem) {
                Ok(true) if idle_passes < 2 => continue,
                Ok(_) => return,
                Err(e) => {
                    error!("error enabling queue notifications: {e:?}");
                    return;
                }
            }
        }
    }

    fn process_backend_socket_writeable(&mut self) {
        match self
            .backend
            .try_finish_write(VNET_HDR_LEN, &self.tx_frame_buf[..self.tx_frame_len])
        {
            Ok(()) => self.process_tx_loop(),
            Err(WriteError::PartialWrite | WriteError::NothingWritten) => {}
            Err(e @ WriteError::Internal(_)) => {
                log::error!("Failed to finish write: {e:?}");
            }
            Err(e @ WriteError::ProcessNotRunning) => {
                log::debug!("Failed to finish write: {e:?}");
            }
        }
    }

    fn process_rx(&mut self) -> result::Result<(), RxError> {
        // if we have a deferred frame we try to process it first,
        // if that is not possible, we don't continue processing other frames
        let mut signal_queue = false;
        if self.rx_has_deferred_frame {
            if self.write_frame_to_guest() {
                self.rx_has_deferred_frame = false;
                signal_queue = true;
            } else {
                return Ok(());
            }
        }

        // Read as many frames as possible.
        let result = loop {
            match self.read_into_rx_frame_buf_from_backend() {
                Ok(()) => {
                    if self.write_frame_to_guest() {
                        signal_queue = true;
                    } else {
                        self.rx_has_deferred_frame = true;
                        break Ok(());
                    }
                }
                Err(ReadError::NothingRead) => break Ok(()),
                Err(e @ ReadError::Internal(_)) => break Err(RxError::Backend(e)),
            }
        };

        // At this point we processed as many Rx frames as possible. Wake the guest only if it is
        // waiting: with EVENT_IDX, NAPI parks `used_event` while it polls and trusts the device
        // not to interrupt again until it moves, so signalling every drain costs the guest an
        // interrupt per frame.
        if signal_queue
            && self
                .rx_q
                .queue
                .needs_notification(&self.mem)
                .unwrap_or(true)
        {
            self.interrupt
                .try_signal_used_queue()
                .map_err(RxError::DeviceError)?;
        }

        result
    }

    fn process_tx_loop(&mut self) {
        loop {
            self.tx_q.queue.disable_notification(&self.mem).unwrap();

            let result = self.process_tx();
            self.tx_has_deferred_frame = matches!(
                result,
                Err(TxError::Backend(
                    WriteError::NothingWritten | WriteError::PartialWrite
                ))
            );
            if let Err(ref e) = result
                && !self.tx_has_deferred_frame
            {
                log::error!("Failed to process tx: {e:?}");
            }

            let has_new_entries = self.tx_q.queue.enable_notification(&self.mem).unwrap();
            // A failed continuation cannot consume the next descriptor until
            // the buffered frame is finished; retrying here would spin.
            let continuation_failed = result.is_err() && self.backend.has_unfinished_write();
            if self.tx_has_deferred_frame || continuation_failed || !has_new_entries {
                break;
            }
        }
    }

    fn process_tx(&mut self) -> result::Result<(), TxError> {
        let tx_queue = &mut self.tx_q.queue;

        if self.backend.has_unfinished_write() {
            self.backend
                .try_finish_write(VNET_HDR_LEN, &self.tx_frame_buf[..self.tx_frame_len])
                .map_err(TxError::Backend)?;
        }

        let mut raise_irq = false;
        let mut result = Ok(());

        while let Some(head) = tx_queue.pop(&self.mem) {
            let head_index = head.index;
            let mut next_desc = Some(head);

            self.tx_iovec.clear();
            while let Some(desc) = next_desc {
                if desc.is_write_only() {
                    self.tx_iovec.clear();
                    break;
                }
                self.tx_iovec.push((desc.addr, desc.len as usize));
                next_desc = desc.next_descriptor();
            }

            // Copy buffer from across multiple descriptors.
            let mut read_count = 0;
            for (desc_addr, desc_len) in self.tx_iovec.drain(..) {
                let limit = cmp::min(read_count + desc_len, self.tx_frame_buf.len());

                let read_result = self
                    .mem
                    .read_slice(&mut self.tx_frame_buf[read_count..limit], desc_addr);
                match read_result {
                    Ok(()) => {
                        read_count += limit - read_count;
                    }
                    Err(e) => {
                        log::error!("Failed to read slice: {e:?}");
                        read_count = 0;
                        break;
                    }
                }
            }

            self.tx_frame_len = read_count;
            match self
                .backend
                .write_frame(VNET_HDR_LEN, &mut self.tx_frame_buf[..read_count])
            {
                Ok(()) => {
                    self.tx_frame_len = 0;
                    tx_queue
                        .add_used(&self.mem, head_index, 0)
                        .map_err(TxError::QueueError)?;
                    raise_irq = true;
                }
                Err(WriteError::NothingWritten) => {
                    tx_queue.undo_pop();
                    result = Err(TxError::Backend(WriteError::NothingWritten));
                    break;
                }
                Err(WriteError::PartialWrite) => {
                    log::trace!("process_tx: partial write");
                    /*
                    This situation should be pretty rare, assuming reasonably sized socket buffers.
                    We have written only a part of a frame to the backend socket (the socket is full).

                    The frame we have read from the guest remains in tx_frame_buf, and will be sent
                    later.

                    Note that we cannot wait for the backend to process our sending frames, because
                    the backend could be blocked on sending a remainder of a frame to us - us waiting
                    for backend would cause a deadlock.
                     */
                    tx_queue
                        .add_used(&self.mem, head_index, 0)
                        .map_err(TxError::QueueError)?;
                    raise_irq = true;
                    result = Err(TxError::Backend(WriteError::PartialWrite));
                    break;
                }
                Err(e @ WriteError::Internal(_) | e @ WriteError::ProcessNotRunning) => {
                    return Err(TxError::Backend(e));
                }
            }
        }

        if raise_irq && tx_queue.needs_notification(&self.mem).unwrap() {
            self.interrupt
                .try_signal_used_queue()
                .map_err(TxError::DeviceError)?;
        }

        result
    }

    // Copies a single frame from `self.rx_frame_buf` into the guest.
    fn write_frame_to_guest_impl(&mut self) -> result::Result<(), FrontendError> {
        let mut result: std::result::Result<(), FrontendError> = Ok(());

        let queue = &mut self.rx_q.queue;
        let head_descriptor = queue.pop(&self.mem).ok_or(FrontendError::EmptyQueue)?;
        let head_index = head_descriptor.index;

        let mut frame_slice = &self.rx_frame_buf[..self.rx_frame_buf_len];

        let frame_len = frame_slice.len();
        let mut maybe_next_descriptor = Some(head_descriptor);
        while let Some(descriptor) = &maybe_next_descriptor {
            if frame_slice.is_empty() {
                break;
            }

            if !descriptor.is_write_only() {
                result = Err(FrontendError::ReadOnlyDescriptor);
                break;
            }

            let len = std::cmp::min(frame_slice.len(), descriptor.len as usize);
            match self.mem.write_slice(&frame_slice[..len], descriptor.addr) {
                Ok(()) => {
                    frame_slice = &frame_slice[len..];
                }
                Err(e) => {
                    log::error!("Failed to write slice: {e:?}");
                    result = Err(FrontendError::GuestMemory(e));
                    break;
                }
            };

            maybe_next_descriptor = descriptor.next_descriptor();
        }
        if result.is_ok() && !frame_slice.is_empty() {
            log::warn!("Receiving buffer is too small to hold frame of current size");
            result = Err(FrontendError::DescriptorChainTooSmall);
        }

        // Mark the descriptor chain as used. If an error occurred, skip the descriptor chain.
        let used_len = if result.is_err() { 0 } else { frame_len as u32 };
        queue
            .add_used(&self.mem, head_index, used_len)
            .map_err(FrontendError::QueueError)?;
        result
    }

    // Copies a single frame from `self.rx_frame_buf` into the guest. In case of an error retries
    // the operation if possible. Returns true if the operation was successfull.
    fn write_frame_to_guest(&mut self) -> bool {
        let max_iterations = self.rx_q.queue.actual_size();
        for _ in 0..max_iterations {
            match self.write_frame_to_guest_impl() {
                Ok(()) => return true,
                Err(FrontendError::EmptyQueue) => {
                    // retry
                    continue;
                }
                Err(_) => {
                    // retry
                    continue;
                }
            }
        }

        false
    }

    /// Fills self.rx_frame_buf with an ethernet frame from backend and prepends virtio_net_hdr to it
    fn read_into_rx_frame_buf_from_backend(&mut self) -> result::Result<(), ReadError> {
        self.rx_frame_buf_len = self.backend.read_frame(&mut self.rx_frame_buf)?;
        // A proxy's frames come out of its own network stack over a local socket, checksums
        // already right; without the flag the guest re-sums every byte it receives.
        if self.rx_data_valid && self.backend.synthesizes_vnet_hdr() {
            self.rx_frame_buf[0] = VIRTIO_NET_HDR_F_DATA_VALID as u8;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod rx_tests {
    use std::collections::VecDeque;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use utils::eventfd::EFD_NONBLOCK;
    use vm_memory::GuestAddress;

    use super::*;
    use crate::virtio::device::{InterruptHandler, InterruptType};
    use crate::virtio::net::write_virtio_net_hdr;
    use crate::virtio::queue::VIRTQ_DESC_F_WRITE;
    use crate::virtio::queue::tests::VirtQueue as GuestQueue;

    /// A backend holding the frames the proxy has queued for the guest; `synthesizes` false
    /// stands in for a tap, which relays the host kernel's header (blank here).
    struct Proxy {
        frames: VecDeque<Vec<u8>>,
        synthesizes: bool,
    }

    impl NetBackend for Proxy {
        fn synthesizes_vnet_hdr(&self) -> bool {
            self.synthesizes
        }
        fn read_frame(&mut self, buf: &mut [u8]) -> result::Result<usize, ReadError> {
            let frame = self.frames.pop_front().ok_or(ReadError::NothingRead)?;
            let hdr_len = write_virtio_net_hdr(buf);
            buf[hdr_len..hdr_len + frame.len()].copy_from_slice(&frame);
            Ok(hdr_len + frame.len())
        }
        fn write_frame(&mut self, _: usize, _: &mut [u8]) -> result::Result<(), WriteError> {
            Ok(())
        }
        fn has_unfinished_write(&self) -> bool {
            false
        }
        fn try_finish_write(&mut self, _: usize, _: &[u8]) -> result::Result<(), WriteError> {
            Ok(())
        }
        fn raw_socket_fd(&self) -> RawFd {
            -1
        }
    }

    fn memory() -> GuestMemoryMmap {
        GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x20000)]).unwrap()
    }

    /// A worker whose RX ring holds `buffers` posted 4 KiB buffers, with EVENT_IDX negotiated,
    /// and whose proxy has `frames` small frames waiting.
    fn worker(
        mem: &GuestMemoryMmap,
        rx: &GuestQueue,
        tx: &GuestQueue,
        buffers: u16,
        frames: usize,
    ) -> (NetWorker, Arc<UsedQueueSignals>) {
        worker_with(mem, rx, tx, buffers, frames, false, true)
    }

    fn worker_with(
        mem: &GuestMemoryMmap,
        rx: &GuestQueue,
        tx: &GuestQueue,
        buffers: u16,
        frames: usize,
        guest_csum: bool,
        synthesizes: bool,
    ) -> (NetWorker, Arc<UsedQueueSignals>) {
        for i in 0..buffers {
            rx.dtable[i as usize].set(0x8000 + i as u64 * 0x1000, 0x1000, VIRTQ_DESC_F_WRITE, 0);
            rx.avail.ring[i as usize].set(i);
        }
        rx.avail.idx.set(buffers);
        let queue = |q: &GuestQueue| {
            let mut queue = q.create_queue();
            queue.set_event_idx(true);
            DeviceQueue::new(queue, Arc::new(EventFd::new(EFD_NONBLOCK).unwrap()))
        };
        let signals = Arc::new(UsedQueueSignals::default());
        let interrupt = InterruptTransport::from_handler(signals.clone());
        let proxy = Proxy {
            frames: (0..frames).map(|_| vec![0xab; 60]).collect(),
            synthesizes,
        };
        let worker = NetWorker::new(
            queue(rx),
            queue(tx),
            interrupt.clone(),
            mem.clone(),
            Box::new(proxy),
            EventFd::new(EFD_NONBLOCK).unwrap(),
            guest_csum,
        );
        (worker, signals)
    }

    /// Records whether the device signaled its used queues since the last `take_interrupt`.
    #[derive(Default)]
    struct UsedQueueSignals(AtomicBool);

    impl InterruptHandler for UsedQueueSignals {
        fn try_signal(&self, interrupt: InterruptType) -> Result<(), crate::Error> {
            if let InterruptType::UsedQueue = interrupt {
                self.0.store(true, Ordering::SeqCst);
            }
            Ok(())
        }
    }

    fn take_interrupt(signals: &UsedQueueSignals) -> bool {
        signals.0.swap(false, Ordering::SeqCst)
    }

    #[test]
    fn a_guest_still_polling_its_rx_ring_is_not_interrupted() {
        let mem = memory();
        let rx = GuestQueue::new(GuestAddress(0x1000), &mem, 16);
        let tx = GuestQueue::new(GuestAddress(0x3000), &mem, 16);
        let (mut worker, interrupt) = worker(&mem, &rx, &tx, 8, 2);

        // NAPI parks used_event while it polls; the frames land, the doorbell stays quiet.
        rx.avail.event.set(8);
        worker.process_backend_socket_readable();

        assert_eq!(rx.used.idx.get(), 2, "both frames were delivered");
        assert!(
            !take_interrupt(&interrupt),
            "used index 2 has not passed used_event 8"
        );
    }

    /// The virtio-net header flags the guest found on the first RX buffer.
    fn delivered_hdr_flags(mem: &GuestMemoryMmap) -> u8 {
        mem.read_obj(GuestAddress(0x8000)).unwrap()
    }

    #[test]
    fn a_frame_from_the_proxy_reaches_a_csum_guest_marked_valid() {
        let mem = memory();
        let rx = GuestQueue::new(GuestAddress(0x1000), &mem, 16);
        let tx = GuestQueue::new(GuestAddress(0x3000), &mem, 16);
        let (mut worker, _interrupt) = worker_with(&mem, &rx, &tx, 8, 1, true, true);

        worker.process_backend_socket_readable();

        // The proxy built this frame in its own stack and handed it over a local socket; with
        // the flag the guest skips re-summing every byte.
        assert_eq!(delivered_hdr_flags(&mem), VIRTIO_NET_HDR_F_DATA_VALID as u8);
    }

    #[test]
    fn a_guest_without_guest_csum_gets_a_zero_header() {
        let mem = memory();
        let rx = GuestQueue::new(GuestAddress(0x1000), &mem, 16);
        let tx = GuestQueue::new(GuestAddress(0x3000), &mem, 16);
        let (mut worker, _interrupt) = worker_with(&mem, &rx, &tx, 8, 1, false, true);

        worker.process_backend_socket_readable();

        assert_eq!(delivered_hdr_flags(&mem), 0);
    }

    #[test]
    fn a_backend_that_brings_its_own_header_keeps_it() {
        let mem = memory();
        let rx = GuestQueue::new(GuestAddress(0x1000), &mem, 16);
        let tx = GuestQueue::new(GuestAddress(0x3000), &mem, 16);
        let (mut worker, _interrupt) = worker_with(&mem, &rx, &tx, 8, 1, true, false);

        worker.process_backend_socket_readable();

        // A tap hands over the kernel's own header; its flags are the kernel's to set.
        assert_eq!(delivered_hdr_flags(&mem), 0);
    }

    #[test]
    fn a_guest_waiting_on_its_rx_ring_is_interrupted() {
        let mem = memory();
        let rx = GuestQueue::new(GuestAddress(0x1000), &mem, 16);
        let tx = GuestQueue::new(GuestAddress(0x3000), &mem, 16);
        let (mut worker, interrupt) = worker(&mem, &rx, &tx, 8, 2);

        rx.avail.event.set(0);
        worker.process_backend_socket_readable();

        assert!(
            take_interrupt(&interrupt),
            "used index 2 passes used_event 0"
        );
    }
}
