// SPDX-License-Identifier: Apache-2.0

//! The janus TPM 2.0 engine as a [`TpmBackend`] (limina).

use std::fs::{self, OpenOptions};
use std::io::{self, Write as _};
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use zeroize::Zeroizing;

use super::{Locality, TpmBackend};

/// Randomness from the host's CSPRNG, and time from its monotonic clock.
struct Host {
    /// When the device was made: the TPM only uses differences between readings.
    epoch: Instant,
}

impl Host {
    fn new() -> Host {
        Host {
            epoch: Instant::now(),
        }
    }
}

impl janus::Platform for Host {
    fn fill_random(&mut self, buf: &mut [u8]) {
        // The host CSPRNG failing is not something a TPM can answer around: every key, nonce
        // and seed would be predictable. Stop loudly.
        getrandom::fill(buf).expect("the host CSPRNG failed");
    }

    fn now_ms(&mut self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

/// Where the TPM's NV lives between runs, and the fingerprint of what the file holds: enough to
/// tell whether the NV changed since, without a second copy of its secrets. `None` until there is a
/// file.
struct StateFile {
    path: PathBuf,
    written: Option<[u8; 32]>,
}

impl StateFile {
    /// Stores `state` unless the file already holds it.
    fn store(&mut self, state: &[u8]) -> io::Result<()> {
        let fingerprint = janus::fingerprint(state);
        if self.written == Some(fingerprint) {
            return Ok(());
        }
        self.write(state)?;
        self.written = Some(fingerprint);
        Ok(())
    }

    /// Replaces the file with `state`: a sibling `.tmp`, readable by its owner only, synced,
    /// then renamed over it, so the path never holds a partial state.
    fn write(&self, state: &[u8]) -> io::Result<()> {
        let mut name = self.path.file_name().unwrap_or_default().to_os_string();
        name.push(".tmp");
        let tmp = self.path.with_file_name(name);
        let mut f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)?;
        f.write_all(state)?;
        f.sync_all()?;
        fs::rename(&tmp, &self.path)?;
        if let Some(dir) = self.path.parent().filter(|d| !d.as_os_str().is_empty()) {
            fs::File::open(dir)?.sync_all()?;
        }
        Ok(())
    }
}

/// Issues the certificate for an endorsement key: given the EK's public key as an uncompressed
/// SEC1 point, returns the DER certificate the TPM holds for it. Who signs it is the VMM's.
pub type EkCertifier = Arc<dyn Fn(&[u8]) -> io::Result<Vec<u8>> + Send + Sync>;

/// Gives a TPM without an EK certificate one, as its manufacturer would have. A TPM made or
/// restored before there was a certifier gets it the next time it loads. When the certifier
/// fails, the TPM comes up as before, without one: no consumer needs it to work.
fn certify(tpm: &mut janus::Janus<Host>, certifier: Option<&EkCertifier>) {
    let Some(certifier) = certifier else { return };
    let profile = janus::EkProfile::EccNistP256;
    if tpm.has_ek_certificate(profile) {
        return;
    }
    let provisioned = certifier(&tpm.endorsement_key(profile)).and_then(|der| {
        tpm.provision_ek_certificate(profile, &der)
            .map_err(io::Error::other)
    });
    match provisioned {
        Ok(()) => info!("tpm: provisioned an EK certificate"),
        Err(e) => warn!("tpm: the TPM has no EK certificate: {e}"),
    }
}

/// A janus TPM: in memory for the life of the VM, or kept in a state file across runs.
pub struct JanusBackend {
    tpm: janus::Janus<Host>,
    file: Option<StateFile>,
}

impl JanusBackend {
    /// A freshly manufactured TPM that lives in memory: a new one every run.
    pub fn new(certifier: Option<&EkCertifier>) -> Self {
        let mut tpm = janus::Janus::manufacture(Host::new());
        certify(&mut tpm, certifier);
        JanusBackend { tpm, file: None }
    }

    /// The TPM `path` holds, or, when there is no such file, a freshly manufactured one written
    /// there at once. A file that is there but does not restore is an error, never replaced:
    /// a new TPM in its place would lose every secret sealed to the old one.
    ///
    /// A TPM without an EK certificate is given one by `certifier`, and the state file is
    /// rewritten with it.
    pub fn with_state_file(path: &Path, certifier: Option<&EkCertifier>) -> io::Result<Self> {
        let (mut tpm, written) = match fs::read(path).map(Zeroizing::new) {
            Ok(bytes) => {
                let tpm = janus::Janus::restore(Host::new(), &bytes).map_err(|e| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("{}: {e}", path.display()),
                    )
                })?;
                (tpm, Some(janus::fingerprint(&bytes)))
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                (janus::Janus::manufacture(Host::new()), None)
            }
            Err(e) => return Err(e),
        };
        certify(&mut tpm, certifier);
        let mut file = StateFile {
            path: path.to_owned(),
            written,
        };
        file.store(&tpm.state())?;
        Ok(JanusBackend {
            tpm,
            file: Some(file),
        })
    }

    /// Writes the TPM's NV out if it changed.
    fn persist(&mut self) -> io::Result<()> {
        let Some(file) = &mut self.file else {
            return Ok(());
        };
        file.store(&self.tpm.state()).inspect_err(|e| {
            error!(
                "tpm: writing its state to {} failed: {e}",
                file.path.display()
            );
        })
    }
}

/// `TPM_RC_NV_UNAVAILABLE`: the command may succeed once the NV takes writes again.
const NV_UNAVAILABLE: [u8; 10] = [0x80, 0x01, 0, 0, 0, 10, 0, 0, 0x09, 0x23];

/// Whether `command` stands even if what it changed in NV cannot be stored. These are what a boot
/// needs of its TPM, and what is lost with the VM is that it did not shut down in order.
fn stands_unstored(command: &[u8]) -> bool {
    const STARTUP: u32 = 0x144;
    const PCR_EXTEND: u32 = 0x182;
    const PCR_EVENT: u32 = 0x13c;
    const SELF_TEST: u32 = 0x143;
    matches!(
        word(command, 6),
        STARTUP | PCR_EXTEND | PCR_EVENT | SELF_TEST
    )
}

impl TpmBackend for JanusBackend {
    fn command(&mut self, locality: Locality, command: &[u8]) -> Vec<u8> {
        let locality =
            janus::Locality::new(locality.get()).expect("the device has five localities");
        // What to go back to should the command's effect turn out not to be storable. The clocks
        // come first: what they change is not the command's.
        let before = self.file.is_some().then(|| {
            self.tpm.advance_clocks();
            self.tpm.snapshot()
        });
        let response = self.tpm.execute(locality, command);
        trace!(
            "tpm: command {:#x} -> {:#x}",
            word(command, 6),
            word(&response, 6)
        );
        // The response waits for this, so that a guest never sees a write succeed that a crash
        // could undo.
        let Err(_) = self.persist() else {
            return response;
        };
        // A failed command keeps its effect: that is the count of failed authorizations, and
        // taking it back would allow as many guesses as anyone likes. It stays in memory, and the
        // next command writes it if it can.
        if word(&response, 6) != 0 || stands_unstored(command) {
            return response;
        }
        let before = before.expect("there is a file");
        match janus::Janus::resume(Host::new(), &before) {
            // It changed nothing: what could not be written was already waiting, and a guest that
            // only reads must not be refused for it.
            Ok(tpm) if *tpm.state() == *self.tpm.state() => response,
            Ok(tpm) => {
                self.tpm = tpm;
                NV_UNAVAILABLE.to_vec()
            }
            Err(e) => {
                error!("tpm: its own snapshot does not resume: {e}");
                response
            }
        }
    }

    fn init(&mut self) {
        self.tpm.init();
    }

    fn snapshot(&self) -> Vec<u8> {
        self.tpm.snapshot().to_vec()
    }

    /// The TPM the snapshot holds replaces this one, and its NV replaces the state file's: a
    /// restored machine rolls its TPM back to the snapshot as it does its RAM, so what the
    /// guest believes is sealed, persistent or counted is what the TPM holds.
    fn resume(&mut self, snapshot: &[u8]) -> io::Result<()> {
        let tpm = janus::Janus::resume(Host::new(), snapshot).map_err(|e| {
            io::Error::new(io::ErrorKind::InvalidData, format!("TPM snapshot: {e}"))
        })?;
        // Stored first: an error leaves both the TPM and its file as they were.
        if let Some(file) = &mut self.file {
            file.store(&tpm.state())?;
        }
        self.tpm = tpm;
        Ok(())
    }
}

/// The big-endian `u32` at `at`, or 0 where there is none: a command or response code, for
/// the trace.
fn word(bytes: &[u8], at: usize) -> u32 {
    bytes
        .get(at..at + 4)
        .map_or(0, |b| u32::from_be_bytes(b.try_into().unwrap()))
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt as _;

    use super::*;

    /// TPM2_Startup(CLEAR) and TPM2_Shutdown(CLEAR).
    const STARTUP: [u8; 12] = [0x80, 0x01, 0, 0, 0, 12, 0, 0, 0x01, 0x44, 0, 0];
    const SHUTDOWN: [u8; 12] = [0x80, 0x01, 0, 0, 0, 12, 0, 0, 0x01, 0x45, 0, 0];

    fn rc(r: &[u8]) -> u32 {
        u32::from_be_bytes(r[6..10].try_into().unwrap())
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("krun-tpm-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir.join("tpm.state")
    }

    /// A new file is written at once, owner-only; a second run restores it and finds the
    /// first run's orderly shutdown.
    #[test]
    fn a_state_file_carries_the_tpm_to_the_next_run() {
        let path = scratch("carry");
        let mut first = JanusBackend::with_state_file(&path, None).unwrap();
        let created = fs::read(&path).unwrap();
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        first.init();
        assert_eq!(rc(&first.command(Locality::new(0).unwrap(), &STARTUP)), 0);
        let started = fs::read(&path).unwrap();
        assert_ne!(
            started, created,
            "Startup's orderly-state change was not written"
        );
        assert_eq!(rc(&first.command(Locality::new(0).unwrap(), &SHUTDOWN)), 0);
        let shut = fs::read(&path).unwrap();
        drop(first);

        let mut second = JanusBackend::with_state_file(&path, None).unwrap();
        assert_eq!(
            fs::read(&path).unwrap(),
            shut,
            "restoring rewrote an unchanged state"
        );
        second.init();
        assert_eq!(rc(&second.command(Locality::new(0).unwrap(), &STARTUP)), 0);
        assert!(!path.with_file_name("tpm.state.tmp").exists());
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    /// A snapshot resumes the TPM running, with no Startup, and rolls the state file back to
    /// the NV it held then; one that is not a snapshot is refused and changes nothing.
    #[test]
    fn a_snapshot_resumes_the_running_tpm_and_its_state_file() {
        let path = scratch("snapshot");
        let mut tpm = JanusBackend::with_state_file(&path, None).unwrap();
        tpm.init();
        assert_eq!(rc(&tpm.command(Locality::new(0).unwrap(), &STARTUP)), 0);
        let snapshot = tpm.snapshot();
        let then = fs::read(&path).unwrap();
        assert_eq!(rc(&tpm.command(Locality::new(0).unwrap(), &SHUTDOWN)), 0);
        drop(tpm);

        let mut resumed = JanusBackend::with_state_file(&path, None).unwrap();
        assert_ne!(
            fs::read(&path).unwrap(),
            then,
            "the Shutdown was not written"
        );
        let refused = resumed.resume(&fs::read(&path).unwrap()).unwrap_err();
        assert_eq!(refused.kind(), io::ErrorKind::InvalidData);
        resumed.resume(&snapshot).unwrap();
        assert_eq!(
            fs::read(&path).unwrap(),
            then,
            "the state file was not rolled back"
        );
        // Running: a second Startup is TPM_RC_INITIALIZE.
        let again = resumed.command(Locality::new(0).unwrap(), &STARTUP);
        assert_eq!(rc(&again), 0x100);
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    /// TPM2_HierarchyChangeAuth of the owner, from `old` to `new`, with a password.
    fn change_owner_auth(old: &[u8], new: &[u8]) -> Vec<u8> {
        let sized = |b: &[u8]| {
            let mut v = (b.len() as u16).to_be_bytes().to_vec();
            v.extend_from_slice(b);
            v
        };
        let mut auth = 0x4000_0009u32.to_be_bytes().to_vec();
        auth.extend(sized(&[]));
        auth.push(0);
        auth.extend(sized(old));
        let mut body = 0x129u32.to_be_bytes().to_vec();
        body.extend(0x4000_0001u32.to_be_bytes());
        body.extend((auth.len() as u32).to_be_bytes());
        body.extend(auth);
        body.extend(sized(new));
        let mut c = vec![0x80, 0x02];
        c.extend((body.len() as u32 + 6).to_be_bytes());
        c.extend(body);
        c
    }

    /// A command whose effect cannot be stored has not happened, and says so; what a boot needs
    /// goes on. Once the disk takes writes again, so does the TPM.
    #[test]
    fn a_write_that_cannot_be_stored_is_not_answered_as_done() {
        let path = scratch("full");
        let dir = path.parent().unwrap().to_owned();
        let writable = |yes: bool| {
            let mode = if yes { 0o700 } else { 0o500 };
            fs::set_permissions(&dir, fs::Permissions::from_mode(mode)).unwrap();
        };
        let l = Locality::new(0).unwrap();
        let mut tpm = JanusBackend::with_state_file(&path, None).unwrap();
        tpm.init();
        writable(false);
        assert_eq!(rc(&tpm.command(l, &STARTUP)), 0, "a boot goes on");
        // TPM2_GetCapability of the PCR banks, and TPM2_GetRandom of 8 bytes.
        let banks = [
            0x80, 0x01, 0, 0, 0, 22, 0, 0, 0x01, 0x7a, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 1,
        ];
        let random = [0x80, 0x01, 0, 0, 0, 12, 0, 0, 0x01, 0x7b, 0, 8];
        assert_eq!(rc(&tpm.command(l, &banks)), 0, "a read is not a write");
        assert_eq!(rc(&tpm.command(l, &random)), 0);
        let stored = fs::read(&path).unwrap();
        assert_eq!(rc(&tpm.command(l, &change_owner_auth(b"", b"new"))), 0x923);
        assert_eq!(fs::read(&path).unwrap(), stored);
        // The old authorization still holds, in memory as on disk.
        writable(true);
        assert_ne!(rc(&tpm.command(l, &change_owner_auth(b"new", b"x"))), 0);
        assert_eq!(rc(&tpm.command(l, &change_owner_auth(b"", b"new"))), 0);
        assert_ne!(fs::read(&path).unwrap(), stored);

        // A resume that cannot be stored leaves the TPM as it was.
        let snapshot = {
            let mut other = JanusBackend::new(None);
            other.init();
            assert_eq!(rc(&other.command(l, &STARTUP)), 0);
            other.snapshot()
        };
        writable(false);
        assert!(tpm.resume(&snapshot).is_err());
        writable(true);
        assert_eq!(rc(&tpm.command(l, &change_owner_auth(b"new", b""))), 0);
        fs::remove_dir_all(&dir).unwrap();
    }

    fn counting(calls: &Arc<std::sync::atomic::AtomicUsize>) -> EkCertifier {
        let calls = calls.clone();
        Arc::new(move |point: &[u8]| {
            calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            assert_eq!(point.len(), 65, "an uncompressed P-256 point");
            Ok(b"a certificate".to_vec())
        })
    }

    /// A TPM made before there was a certifier gets its certificate on the next load, in the
    /// state file; one that has it is not certified again.
    #[test]
    fn a_tpm_without_an_ek_certificate_gets_one_once() {
        let path = scratch("certify");
        drop(JanusBackend::with_state_file(&path, None).unwrap());
        let bare = fs::read(&path).unwrap();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let certifier = counting(&calls);

        let tpm = JanusBackend::with_state_file(&path, Some(&certifier)).unwrap();
        assert!(tpm.tpm.has_ek_certificate(janus::EkProfile::EccNistP256));
        assert_ne!(
            fs::read(&path).unwrap(),
            bare,
            "the certificate was not written"
        );
        drop(tpm);
        let certified = fs::read(&path).unwrap();

        drop(JanusBackend::with_state_file(&path, Some(&certifier)).unwrap());
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(fs::read(&path).unwrap(), certified);
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    /// A certifier that fails leaves the TPM as it was, running.
    #[test]
    fn a_failing_certifier_leaves_a_working_tpm() {
        let failing: EkCertifier = Arc::new(|_: &[u8]| Err(io::Error::other("no CA")));
        let mut tpm = JanusBackend::new(Some(&failing));
        assert!(!tpm.tpm.has_ek_certificate(janus::EkProfile::EccNistP256));
        tpm.init();
        assert_eq!(rc(&tpm.command(Locality::new(0).unwrap(), &STARTUP)), 0);
    }

    /// A file that is not a state is refused, and left as it was.
    #[test]
    fn a_damaged_state_file_is_refused_and_kept() {
        let path = scratch("damaged");
        fs::write(&path, b"not a TPM").unwrap();
        let e = JanusBackend::with_state_file(&path, None).err().unwrap();
        assert_eq!(e.kind(), io::ErrorKind::InvalidData);
        assert_eq!(fs::read(&path).unwrap(), b"not a TPM");
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}
