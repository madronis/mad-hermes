//! Additive custom certificate authorities for outbound rustls clients.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};

#[cfg(unix)]
use std::os::unix::fs::MetadataExt;

use reqwest::{Certificate, ClientBuilder};

type CaCertificateCache = HashMap<Vec<PathBuf>, CachedCaEntry>;

#[derive(Default)]
struct CaCacheState {
    entries: CaCertificateCache,
    tick: u64,
}

struct CachedCaEntry {
    fingerprints: Vec<Option<FileFingerprint>>,
    certificates: Vec<Certificate>,
    last_used: u64,
}

#[derive(Debug, Eq, PartialEq)]
struct FileFingerprint {
    len: u64,
    modified: Option<std::time::SystemTime>,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    ctime: i64,
    #[cfg(unix)]
    ctime_nsec: i64,
}

const MAX_EXTRA_CA_CACHE_KEYS: usize = 16;
static EXTRA_CA_CACHE: OnceLock<Mutex<CaCacheState>> = OnceLock::new();

/// Build a reqwest client with Mozilla WebPKI roots and optional PEM CA bundles.
///
/// Both `SSL_CERT_FILE` and `HERMES_EXTRA_CA_CERT` are additive. Missing files
/// are ignored, while unreadable or malformed bundles produce warnings without
/// disabling certificate verification or the built-in public roots.
pub fn reqwest_client_builder_with_extra_ca() -> ClientBuilder {
    let mut builder = reqwest::Client::builder().tls_built_in_root_certs(true);
    let mut seen = BTreeSet::new();
    let mut paths = Vec::new();
    for key in ["SSL_CERT_FILE", "HERMES_EXTRA_CA_CERT"] {
        let Some(path) = std::env::var_os(key).and_then(extra_ca_path) else {
            continue;
        };
        if seen.insert(path.clone()) {
            paths.push(path);
        }
    }
    if paths.is_empty() {
        return builder;
    }
    let cache = EXTRA_CA_CACHE.get_or_init(Default::default);
    for certificate in cached_extra_ca_certificates(cache, &paths) {
        builder = builder.add_root_certificate(certificate);
    }
    builder
}

fn extra_ca_path(value: std::ffi::OsString) -> Option<PathBuf> {
    match value.into_string() {
        Ok(value) => {
            let trimmed = value.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(PathBuf::from(trimmed))
            }
        }
        Err(value) if value.is_empty() => None,
        Err(value) => Some(PathBuf::from(value)),
    }
}

fn lock_ca_cache(cache: &Mutex<CaCacheState>) -> MutexGuard<'_, CaCacheState> {
    match cache.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            let mut guard = poisoned.into_inner();
            *guard = CaCacheState::default();
            cache.clear_poison();
            guard
        }
    }
}

fn next_ca_cache_tick(cache: &mut CaCacheState) -> u64 {
    cache.tick = cache.tick.saturating_add(1);
    cache.tick
}

fn file_fingerprint(path: &Path) -> Option<FileFingerprint> {
    let metadata = std::fs::metadata(path).ok()?;
    if !metadata.is_file() {
        return None;
    }
    Some(FileFingerprint {
        len: metadata.len(),
        modified: metadata.modified().ok(),
        #[cfg(unix)]
        dev: metadata.dev(),
        #[cfg(unix)]
        ino: metadata.ino(),
        #[cfg(unix)]
        ctime: metadata.ctime(),
        #[cfg(unix)]
        ctime_nsec: metadata.ctime_nsec(),
    })
}

fn current_fingerprints(paths: &[PathBuf]) -> Vec<Option<FileFingerprint>> {
    paths.iter().map(|path| file_fingerprint(path)).collect()
}

fn cached_extra_ca_certificates(
    cache: &Mutex<CaCacheState>,
    paths: &[PathBuf],
) -> Vec<Certificate> {
    let current_fingerprints = current_fingerprints(paths);
    {
        let mut cache = lock_ca_cache(cache);
        let tick = next_ca_cache_tick(&mut cache);
        if let Some(entry) = cache.entries.get_mut(paths)
            && entry.fingerprints == current_fingerprints
        {
            entry.last_used = tick;
            return entry.certificates.clone();
        }
    }

    let mut certificates = Vec::new();
    let mut cacheable = true;
    for path in paths {
        match read_extra_ca_certificates_with_status("SSL_CERT_FILE/HERMES_EXTRA_CA_CERT", path) {
            ExtraCaReadOutcome::Cacheable(mut loaded) => certificates.append(&mut loaded),
            ExtraCaReadOutcome::TransientIo => cacheable = false,
        }
    }
    if !cacheable {
        return certificates;
    }

    let mut cache = lock_ca_cache(cache);
    if !cache.entries.contains_key(paths) && cache.entries.len() >= MAX_EXTRA_CA_CACHE_KEYS {
        let least_recently_used = cache
            .entries
            .iter()
            .min_by_key(|(_, entry)| entry.last_used)
            .map(|(key, _)| key.clone());
        if let Some(key) = least_recently_used {
            cache.entries.remove(&key);
        }
    }
    let tick = next_ca_cache_tick(&mut cache);
    cache.entries.insert(
        paths.to_vec(),
        CachedCaEntry {
            fingerprints: current_fingerprints,
            certificates: certificates.clone(),
            last_used: tick,
        },
    );
    certificates
}

const MAX_EXTRA_CA_BUNDLE_BYTES: u64 = 2 * 1024 * 1024;

enum ExtraCaReadOutcome {
    Cacheable(Vec<Certificate>),
    TransientIo,
}

#[cfg(unix)]
fn open_extra_ca_file(path: &Path) -> std::io::Result<Option<std::fs::File>> {
    use rustix::fs::{Mode, OFlags};

    let fd = rustix::fs::open(
        path,
        OFlags::RDONLY | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(std::io::Error::from)?;
    let file = std::fs::File::from(fd);
    if file.metadata()?.is_file() {
        Ok(Some(file))
    } else {
        Ok(None)
    }
}

#[cfg(not(unix))]
fn open_extra_ca_file(path: &Path) -> std::io::Result<Option<std::fs::File>> {
    if !std::fs::metadata(path)?.is_file() {
        return Ok(None);
    }
    let file = std::fs::File::open(path)?;
    if file.metadata()?.is_file() {
        Ok(Some(file))
    } else {
        Ok(None)
    }
}

fn read_extra_ca_certificates_with_status(key: &str, path: &Path) -> ExtraCaReadOutcome {
    let file = match open_extra_ca_file(path) {
        Ok(Some(file)) => file,
        Ok(None) => {
            tracing::warn!(%key, "optional CA bundle is not a regular file");
            return ExtraCaReadOutcome::Cacheable(Vec::new());
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            tracing::debug!(%key, "optional CA bundle is absent");
            return ExtraCaReadOutcome::Cacheable(Vec::new());
        }
        Err(error) => {
            tracing::warn!(%key, error_kind = ?error.kind(), "cannot open optional CA bundle");
            return ExtraCaReadOutcome::TransientIo;
        }
    };

    let mut pem = Vec::new();
    let read_result = std::io::Read::read_to_end(
        &mut std::io::Read::take(file, MAX_EXTRA_CA_BUNDLE_BYTES + 1),
        &mut pem,
    );
    match read_result {
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            tracing::debug!(%key, "optional CA bundle is absent");
            return ExtraCaReadOutcome::Cacheable(Vec::new());
        }
        Err(error) => {
            tracing::warn!(%key, error_kind = ?error.kind(), "cannot read optional CA bundle");
            return ExtraCaReadOutcome::TransientIo;
        }
    }
    if pem.len() as u64 > MAX_EXTRA_CA_BUNDLE_BYTES {
        tracing::warn!(%key, max_bytes = MAX_EXTRA_CA_BUNDLE_BYTES, "optional CA bundle exceeds size limit");
        return ExtraCaReadOutcome::Cacheable(Vec::new());
    }
    let certificates = match Certificate::from_pem_bundle(&pem) {
        Ok(certificates) if !certificates.is_empty() => {
            tracing::debug!(%key, count = certificates.len(), "loaded additional CA certificates");
            certificates
        }
        Ok(_) => {
            tracing::warn!(%key, "optional CA bundle contains no PEM certificates");
            Vec::new()
        }
        Err(_) => {
            tracing::warn!(%key, "cannot parse optional CA bundle");
            Vec::new()
        }
    };
    ExtraCaReadOutcome::Cacheable(certificates)
}

#[cfg(test)]
fn read_extra_ca_certificates(key: &str, path: &Path) -> Vec<Certificate> {
    match read_extra_ca_certificates_with_status(key, path) {
        ExtraCaReadOutcome::Cacheable(certificates) => certificates,
        ExtraCaReadOutcome::TransientIo => Vec::new(),
    }
}

#[cfg(test)]
fn add_extra_ca_file(mut builder: ClientBuilder, key: &str, path: &Path) -> (ClientBuilder, usize) {
    let certificates = read_extra_ca_certificates(key, path);
    let count = certificates.len();
    for certificate in certificates {
        builder = builder.add_root_certificate(certificate);
    }
    (builder, count)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use rustls::RootCertStore;
    use rustls_pki_types::{CertificateDer, pem::PemObject};

    use super::*;

    const TEST_CA: &str = r"-----BEGIN CERTIFICATE-----
MIIDNTCCAh2gAwIBAgIUTwrT7m6eX1T0n3g0ppOFLC5FRFMwDQYJKoZIhvcNAQEL
BQAwIjEgMB4GA1UEAwwXSGVybWVzIENvbnRyYWN0IFRlc3QgQ0EwHhcNMjYxMjE0
MTMzNjU4WhcNMzYxMjExMTMzNjU4WjAiMSAwHgYDVQQDDBdIZXJtZXMgQ29udHJh
Y3QgVGVzdCBDQTCCASIwDQYJKoZIhvcNAQEBBQADggEPADCCAQoCggEBAM54MV0P
C3gXQ/Dulp5I/hLdxJKZGPQKVHVULr6XHwYoGKUqkJn6gy8ucQ088zh/BgiFIQ+t
Zy8W04OzUoG5nKkXUzULBsbFpvvy3P4VAPYXWqEf6xvzWI4ycfE8bZH5nNFdpUmZ
zCiRP6x14P8noctnPxBxknN0TveFsGNya4se5GS1dK/tfNNMpYFBFG8QGRkgy5Vl
jS9GaGoeUcoIz1gHUG1JJtyNJKgPO8Vgq8lA/ArLmEdpY8/2QR5OrZfC/xqtl5HY
t+8ARZmEkmqjfklA7GgdmIHi42VCx0h4PpkdNNUy1SsGFmrQD1UFWyRG388s9syz
JMI5ZG6BMvVtsR8CAwEAAaNjMGEwHQYDVR0OBBYEFMz98YjWFL3mOp32aHZ07K3S
x9/wMB8GA1UdIwQYMBaAFMz98YjWFL3mOp32aHZ07K3Sx9/wMA8GA1UdEwEB/wQF
MAMBAf8wDgYDVR0PAQH/BAQDAgEGMA0GCSqGSIb3DQEBCwUAA4IBAQALc+YBgDg3
FpOPpNuGKI+RUCDP/3H28hkcq2yuCbg+/YTWijAlCGgoCQR1ZL7rh8h019MADkoD
SpI5B80c5zQ85kgcFPWS5wemii8VtwPe+SA17s14qAyY3Paaen2+yQUoY8NEsj8s
41xtCUT6vzubteiOcN277v3ay0YHPCSIDCoafK62Kx4T4btntMyfYxi53AGeU9KQ
m2oxO+qCXUiHVG2jP4Xv/FHCWzTz0c7rwVURDGu+f8/5L8iV/IjmP7fmlxAF2Jts
CGjSsk8fWb9UmpA8o8Jq8o/qe78mBrp+diMqilX7VJe6xZEsfIQi/BSbOP6hsfO7
/VNzHWlPWBfe
-----END CERTIFICATE-----";

    #[test]
    fn webpki_roots_and_extra_pem_bundle_are_additive() {
        let directory = tempfile::tempdir().unwrap();
        let bundle = directory.path().join("extra-ca.pem");
        std::fs::write(&bundle, format!("{TEST_CA}\n{TEST_CA}")).unwrap();
        let (builder, loaded) = add_extra_ca_file(
            reqwest::Client::builder().tls_built_in_root_certs(true),
            "HERMES_EXTRA_CA_CERT",
            &bundle,
        );
        assert_eq!(loaded, 2);
        builder.build().unwrap();

        let mut roots = RootCertStore::empty();
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        let webpki_count = roots.len();
        assert!(webpki_count > 0);
        let custom = CertificateDer::pem_slice_iter(TEST_CA.as_bytes())
            .next()
            .unwrap()
            .unwrap();
        let (added, ignored) = roots.add_parsable_certificates([custom]);
        assert_eq!((added, ignored), (1, 0));
        assert_eq!(roots.len(), webpki_count + 1);
    }

    #[test]
    fn absent_or_invalid_extra_ca_keeps_a_verifying_client() {
        let directory = tempfile::tempdir().unwrap();
        let missing = directory.path().join("missing-ca.pem");
        let (builder, loaded) = add_extra_ca_file(
            reqwest::Client::builder().tls_built_in_root_certs(true),
            "SSL_CERT_FILE",
            &missing,
        );
        assert_eq!(loaded, 0);
        builder.build().unwrap();

        std::fs::write(&missing, "not a PEM certificate").unwrap();
        let (builder, loaded) = add_extra_ca_file(
            reqwest::Client::builder().tls_built_in_root_certs(true),
            "SSL_CERT_FILE",
            &missing,
        );
        assert_eq!(loaded, 0);
        builder.build().unwrap();
    }

    #[test]
    fn extra_ca_size_limit_and_symlinked_bundle_are_handled() {
        let directory = tempfile::tempdir().unwrap();
        let bundle = directory.path().join("bundle.pem");
        let oversized = usize::try_from(MAX_EXTRA_CA_BUNDLE_BYTES).unwrap() + 1;
        std::fs::write(&bundle, vec![b'x'; oversized]).unwrap();
        assert!(read_extra_ca_certificates("HERMES_EXTRA_CA_CERT", &bundle).is_empty());

        #[cfg(unix)]
        {
            std::fs::write(&bundle, TEST_CA).unwrap();
            let projected = directory.path().join("projected-ca.pem");
            std::os::unix::fs::symlink(&bundle, &projected).unwrap();
            assert_eq!(
                read_extra_ca_certificates("HERMES_EXTRA_CA_CERT", &projected).len(),
                1
            );
        }
    }

    #[test]
    fn extra_ca_cache_reuses_keys_and_inserts_different_paths() {
        let directory = tempfile::tempdir().unwrap();
        let first = directory.path().join("first.pem");
        let second = directory.path().join("second.pem");
        let startup = directory.path().join("startup.pem");
        std::fs::write(&first, format!("{TEST_CA}\n{TEST_CA}")).unwrap();
        std::fs::write(&second, TEST_CA).unwrap();
        let cache = Mutex::new(CaCacheState::default());
        let first_paths = vec![first.clone()];
        let second_paths = vec![second.clone()];
        let startup_paths = vec![startup.clone()];

        assert_eq!(cached_extra_ca_certificates(&cache, &first_paths).len(), 2);
        let initial_last_used = cache
            .lock()
            .unwrap()
            .entries
            .get(&first_paths)
            .unwrap()
            .last_used;
        assert_eq!(cached_extra_ca_certificates(&cache, &first_paths).len(), 2);
        let reused_last_used = cache
            .lock()
            .unwrap()
            .entries
            .get(&first_paths)
            .unwrap()
            .last_used;
        assert!(reused_last_used > initial_last_used);
        assert_eq!(cached_extra_ca_certificates(&cache, &second_paths).len(), 1);
        assert_eq!(cache.lock().unwrap().entries.len(), 2);

        std::fs::write(&first, "not a PEM certificate").unwrap();
        assert!(cached_extra_ca_certificates(&cache, &first_paths).is_empty());
        std::fs::remove_file(&first).unwrap();
        assert!(cached_extra_ca_certificates(&cache, &first_paths).is_empty());

        assert!(cached_extra_ca_certificates(&cache, &startup_paths).is_empty());
        std::fs::write(&startup, TEST_CA).unwrap();
        assert_eq!(
            cached_extra_ca_certificates(&cache, &startup_paths).len(),
            1
        );

        #[cfg(unix)]
        {
            let projected = directory.path().join("cache-projected-ca.pem");
            std::os::unix::fs::symlink(&second, &projected).unwrap();
            assert_eq!(
                cached_extra_ca_certificates(&cache, std::slice::from_ref(&projected)).len(),
                1
            );
            let directory_paths = vec![directory.path().to_path_buf()];
            assert!(cached_extra_ca_certificates(&cache, &directory_paths).is_empty());
        }

        let lru_cache = Mutex::new(CaCacheState::default());
        let oldest_paths = vec![directory.path().join("lru-oldest.pem")];
        let recent_paths = second_paths.clone();
        assert!(cached_extra_ca_certificates(&lru_cache, &oldest_paths).is_empty());
        assert_eq!(
            cached_extra_ca_certificates(&lru_cache, &recent_paths).len(),
            1
        );
        for idx in 2..MAX_EXTRA_CA_CACHE_KEYS {
            let key = vec![directory.path().join(format!("lru-{idx}.pem"))];
            assert!(cached_extra_ca_certificates(&lru_cache, &key).is_empty());
        }
        assert_eq!(
            lru_cache.lock().unwrap().entries.len(),
            MAX_EXTRA_CA_CACHE_KEYS
        );
        assert_eq!(
            cached_extra_ca_certificates(&lru_cache, &recent_paths).len(),
            1
        );
        let newest_paths = vec![directory.path().join("lru-newest.pem")];
        assert!(cached_extra_ca_certificates(&lru_cache, &newest_paths).is_empty());
        let lru_state = lru_cache.lock().unwrap();
        assert!(lru_state.entries.len() <= MAX_EXTRA_CA_CACHE_KEYS);
        assert!(lru_state.entries.contains_key(&recent_paths));
        assert!(!lru_state.entries.contains_key(&oldest_paths));
        drop(lru_state);

        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = cache.lock().unwrap();
            panic!("poison cache");
        }));
        assert_eq!(cached_extra_ca_certificates(&cache, &second_paths).len(), 1);
        assert_eq!(cache.lock().unwrap().entries.len(), 1);
    }

    #[test]
    fn extra_ca_paths_trim_utf8_and_preserve_non_utf8() {
        assert_eq!(
            extra_ca_path(std::ffi::OsString::from("  bundle.pem\t")),
            Some(PathBuf::from("bundle.pem"))
        );
        assert!(extra_ca_path(std::ffi::OsString::from(" \t")).is_none());
        assert!(extra_ca_path(std::ffi::OsString::new()).is_none());

        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;

            let path = std::ffi::OsString::from_vec(vec![b'/', b't', b'm', b'p', b'/', 0xff]);
            assert_eq!(extra_ca_path(path.clone()), Some(PathBuf::from(path)));
        }
    }
}
