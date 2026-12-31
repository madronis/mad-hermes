//! Built-in package registry loading that waits for an in-progress loader.
//!
//! Rust port of upstream `d748f772a6a` (`pm/registry.py`). A process may start
//! two lookups at once: the first thread begins importing a built-in package
//! catalogue, and the second reaches the registry while that import is still
//! running. Treating a module that is merely present as fully loaded lets the
//! second lookup answer "unknown package" before the first has registered
//! anything. The registry therefore distinguishes unloaded, loading, and
//! loaded modules; a lookup on a loading module waits for the first loader to
//! finish instead of skipping it. A loader that unwinds releases its claim
//! while the panic leaves this module, so a wait can never be stranded on a
//! module whose loader stopped without committing a result.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

/// One package definition registered in the built-in package catalogue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Package {
    name: String,
}

impl Package {
    /// Build a package definition with a non-empty name.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into() }
    }

    /// Registered package name used as the catalogue key.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
}

/// Load state of one built-in catalogue module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModuleState {
    /// No thread has imported this module yet.
    Unloaded,
    /// One thread is importing it and may still register packages.
    Loading,
    /// The import completed and every package it registers is visible.
    Loaded,
}

/// Mutable registry state guarded by one mutex.
#[derive(Debug, Default)]
struct RegistryState {
    packages: BTreeMap<String, Package>,
    modules: BTreeMap<String, ModuleState>,
}

/// Why a package lookup failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackageLookupError {
    /// The requested package is not in the built-in catalogue.
    Unknown(String),
    /// A built-in catalogue module failed to import.
    LoadFailed {
        /// Module name whose import failed.
        module: String,
        /// Import error reported by the loader.
        error: String,
    },
}

impl fmt::Display for PackageLookupError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown(name) => write!(formatter, "unknown package: {name}"),
            Self::LoadFailed { module, error } => {
                write!(
                    formatter,
                    "failed to load built-in package module {module}: {error}"
                )
            }
        }
    }
}

impl std::error::Error for PackageLookupError {}

/// Lazy built-in package registry whose lookups wait for concurrent loaders.
///
/// Registration happens while a catalogue module imports. A lookup never
/// treats a module another thread is loading as loaded: it waits on the
/// readiness condition until that import completes (or fails).
#[derive(Debug)]
pub struct BuiltinPackageRegistry {
    state: Mutex<RegistryState>,
    ready: Condvar,
}

impl Default for BuiltinPackageRegistry {
    fn default() -> Self {
        Self {
            state: Mutex::new(RegistryState::default()),
            ready: Condvar::new(),
        }
    }
}

/// Claim on one module that is mid-import, released on every exit path.
///
/// A thread marks its module `ModuleState::Loading` before it calls the
/// caller-supplied importer and drops the mutex. If that importer returns
/// `Err`, or unwinds entirely, the bookkeeping that records the outcome is
/// never reached. Without this guard the module would stay
/// `ModuleState::Loading` forever and `Condvar::notify_all` would never fire,
/// leaving every present and future waiter parked in `wait_while` on a claim
/// that nobody owns. Dropping an uncommitted guard restores
/// `ModuleState::Unloaded` under the mutex and wakes the waiters, so an
/// unwinding loader behaves exactly like one that reported failure.
struct LoadingGuard<'a> {
    registry: &'a BuiltinPackageRegistry,
    module: &'a str,
    committed: bool,
}

impl<'a> LoadingGuard<'a> {
    /// Arm a guard for a module this thread just marked `ModuleState::Loading`.
    fn new(registry: &'a BuiltinPackageRegistry, module: &'a str) -> Self {
        Self {
            registry,
            module,
            committed: false,
        }
    }

    /// Disarm the guard because the module reached `ModuleState::Loaded`.
    fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for LoadingGuard<'_> {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        let mut state = self.registry.lock_state();
        if state.modules.get(self.module).copied() == Some(ModuleState::Loading) {
            state
                .modules
                .insert(self.module.to_owned(), ModuleState::Unloaded);
        }
        drop(state);
        self.registry.ready.notify_all();
    }
}

impl BuiltinPackageRegistry {
    /// Build an empty registry whose catalogue has not been loaded yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn lock_state(&self) -> MutexGuard<'_, RegistryState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Register one package definition, rejecting an empty name.
    pub fn register(&self, package: Package) -> Result<(), String> {
        if package.name().trim().is_empty() {
            return Err("package has no name".to_owned());
        }
        let mut state = self.lock_state();
        state.packages.insert(package.name().to_owned(), package);
        Ok(())
    }

    /// Ensure every named built-in module has finished loading.
    ///
    /// For each module this always takes the load path unless a previous call
    /// already completed it. If another thread is currently importing the
    /// module, this waits for that import to finish rather than reading a
    /// half-populated catalogue. An importer that unwinds releases its claim
    /// before the panic leaves this function, so waiters observe the module as
    /// unloaded (and may retry) instead of blocking on a claim that is gone.
    pub fn ensure_builtin_modules(
        &self,
        modules: &[&str],
        mut import_module: impl FnMut(&str) -> Result<(), String>,
    ) -> Result<(), PackageLookupError> {
        for module in modules {
            let mut state = self.lock_state();
            loop {
                match state
                    .modules
                    .get(*module)
                    .copied()
                    .unwrap_or(ModuleState::Unloaded)
                {
                    ModuleState::Loaded => break,
                    ModuleState::Loading => {
                        state = self
                            .ready
                            .wait_while(state, |state| {
                                state.modules.get(*module).copied() == Some(ModuleState::Loading)
                            })
                            .unwrap_or_else(PoisonError::into_inner);
                    }
                    ModuleState::Unloaded => {
                        state
                            .modules
                            .insert((*module).to_owned(), ModuleState::Loading);
                        drop(state);
                        let mut guard = LoadingGuard::new(self, module);
                        match import_module(module) {
                            Ok(()) => {
                                let mut state = self.lock_state();
                                state
                                    .modules
                                    .insert((*module).to_owned(), ModuleState::Loaded);
                                drop(state);
                                guard.commit();
                                self.ready.notify_all();
                                break;
                            }
                            Err(error) => {
                                drop(guard);
                                return Err(PackageLookupError::LoadFailed {
                                    module: (*module).to_owned(),
                                    error,
                                });
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Look up one package after the built-in catalogue modules finish loading.
    ///
    /// The lookup waits for another thread that is still importing the
    /// catalogue, so a second voice note arriving during startup sees the
    /// package instead of a half-loaded registry.
    pub fn get_package(
        &self,
        name: &str,
        modules: &[&str],
        import_module: impl FnMut(&str) -> Result<(), String>,
    ) -> Result<Package, PackageLookupError> {
        self.ensure_builtin_modules(modules, import_module)?;
        let state = self.lock_state();
        state
            .packages
            .get(name)
            .cloned()
            .ok_or_else(|| PackageLookupError::Unknown(name.to_owned()))
    }

    /// List every registered package name in sorted order.
    pub fn all_packages(
        &self,
        modules: &[&str],
        import_module: impl FnMut(&str) -> Result<(), String>,
    ) -> Result<Vec<String>, PackageLookupError> {
        self.ensure_builtin_modules(modules, import_module)?;
        let state = self.lock_state();
        Ok(state.packages.keys().cloned().collect())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Arc;
    use std::time::Duration;

    use super::*;

    /// Error the parked waiter reports once the failed claim is released.
    const WAITER_ERROR: &str = "the woken waiter retries the import itself";

    #[test]
    fn a_lookup_waits_for_packages_another_thread_is_still_loading() {
        let registry = BuiltinPackageRegistry::new();
        let started = Arc::new((Mutex::new(false), Condvar::new()));
        let release = Arc::new((Mutex::new(false), Condvar::new()));

        let registry_ref = &registry;
        let (first_result, second_result) = std::thread::scope(|scope| {
            let first_started = Arc::clone(&started);
            let first_release = Arc::clone(&release);
            let first = scope.spawn(move || {
                registry_ref.get_package("speech", &["slow_catalogue"], |_module| {
                    {
                        let (lock, ready) = &*first_started;
                        *lock.lock().unwrap() = true;
                        ready.notify_all();
                    }
                    {
                        let (lock, ready) = &*first_release;
                        let mut released = lock.lock().unwrap();
                        while !*released {
                            released = ready.wait(released).unwrap();
                        }
                    }
                    registry_ref.register(Package::new("speech"))
                })
            });

            {
                let (lock, ready) = &*started;
                let mut is_started = lock.lock().unwrap();
                while !*is_started {
                    is_started = ready.wait(is_started).unwrap();
                }
            }

            let second_done = Arc::new((Mutex::new(false), Condvar::new()));
            let second_done_flag = Arc::clone(&second_done);
            let second = scope.spawn(move || {
                let outcome = registry_ref.get_package("speech", &["slow_catalogue"], |_module| {
                    Err("the second lookup must wait, not reload".to_owned())
                });
                let (lock, ready) = &*second_done_flag;
                *lock.lock().unwrap() = true;
                ready.notify_all();
                outcome
            });

            {
                let (lock, ready) = &*second_done;
                let done = lock.lock().unwrap();
                let (done, _) = ready
                    .wait_timeout_while(done, Duration::from_millis(50), |done| !*done)
                    .unwrap();
                assert!(
                    !*done,
                    "the second lookup must still be waiting for the first loader"
                );
            }

            {
                let (lock, ready) = &*release;
                *lock.lock().unwrap() = true;
                ready.notify_all();
            }

            (first.join().unwrap(), second.join().unwrap())
        });

        assert_eq!(first_result.unwrap().name(), "speech");
        assert_eq!(second_result.unwrap().name(), "speech");
    }

    #[test]
    fn built_in_modules_load_once_and_listing_is_sorted() {
        let registry = BuiltinPackageRegistry::new();
        let mut imports = 0_u32;
        let modules = ["pm.packages", "pm.speech_packages"];

        let node = registry
            .get_package("node", &modules, |module| {
                imports += 1;
                registry.register(Package::new("node"))?;
                if module == "pm.speech_packages" {
                    registry.register(Package::new("speech"))?;
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(node.name(), "node");
        assert_eq!(imports, 2);

        let speech = registry
            .get_package("speech", &modules, |_module| {
                Err("a loaded module must not be imported again".to_owned())
            })
            .unwrap();
        assert_eq!(speech.name(), "speech");
        assert_eq!(imports, 2);

        let listed = registry
            .all_packages(&modules, |_module| {
                Err("a loaded module must not be imported again".to_owned())
            })
            .unwrap();
        assert_eq!(listed, vec!["node".to_owned(), "speech".to_owned()]);
    }

    #[test]
    fn unknown_packages_and_import_failures_are_distinct_errors() {
        let registry = BuiltinPackageRegistry::new();

        let unknown = registry
            .get_package("missing", &["pm.packages"], |_module| Ok(()))
            .unwrap_err();
        assert_eq!(unknown, PackageLookupError::Unknown("missing".to_owned()));
        assert_eq!(unknown.to_string(), "unknown package: missing");

        let failed = registry
            .get_package("missing", &["broken_catalogue"], |_module| {
                Err("syntax error".to_owned())
            })
            .unwrap_err();
        assert_eq!(
            failed,
            PackageLookupError::LoadFailed {
                module: "broken_catalogue".to_owned(),
                error: "syntax error".to_owned(),
            }
        );
        assert!(
            failed
                .to_string()
                .contains("failed to load built-in package module broken_catalogue")
        );

        assert!(registry.register(Package::new("")).is_err());
        assert!(registry.register(Package::new("   ")).is_err());
    }

    /// Drive one unwinding loader while a second lookup waits on its claim.
    ///
    /// Returns whether the importer panic escaped `get_package`, plus the
    /// outcome the parked waiter observed after the abandoned claim was
    /// released. The waiter is proved to be parked before the loader is
    /// allowed to panic, so a missing wake-up deadlocks this helper instead of
    /// passing silently.
    fn unwind_round(
        registry: &BuiltinPackageRegistry,
        module: &str,
    ) -> (bool, Result<Package, PackageLookupError>) {
        let loader_started = (Mutex::new(false), Condvar::new());
        let loader_release = (Mutex::new(false), Condvar::new());
        let waiter_done = (Mutex::new(false), Condvar::new());

        std::thread::scope(|scope| {
            let loader = scope.spawn(|| {
                catch_unwind(AssertUnwindSafe(|| {
                    registry.get_package("speech", &[module], |_module| {
                        {
                            let (lock, ready) = &loader_started;
                            *lock.lock().unwrap() = true;
                            ready.notify_all();
                        }
                        {
                            let (lock, ready) = &loader_release;
                            let mut released = lock.lock().unwrap();
                            while !*released {
                                released = ready.wait(released).unwrap();
                            }
                        }
                        panic!("the built-in catalogue loader exploded");
                    })
                }))
                .is_err()
            });

            {
                let (lock, ready) = &loader_started;
                let mut started = lock.lock().unwrap();
                while !*started {
                    started = ready.wait(started).unwrap();
                }
            }

            let waiter = scope.spawn(|| {
                let outcome = registry
                    .get_package("speech", &[module], |_module| Err(WAITER_ERROR.to_owned()));
                let (lock, ready) = &waiter_done;
                *lock.lock().unwrap() = true;
                ready.notify_all();
                outcome
            });

            {
                let (lock, ready) = &waiter_done;
                let done = lock.lock().unwrap();
                let (done, _) = ready
                    .wait_timeout_while(done, Duration::from_millis(50), |done| !*done)
                    .unwrap();
                assert!(!*done, "the waiter must block while the importer runs");
            }

            {
                let (lock, ready) = &loader_release;
                *lock.lock().unwrap() = true;
                ready.notify_all();
            }

            {
                let (lock, ready) = &waiter_done;
                let done = lock.lock().unwrap();
                let (done, _) = ready
                    .wait_timeout_while(done, Duration::from_secs(5), |done| !*done)
                    .unwrap();
                assert!(
                    *done,
                    "the released claim must wake the parked waiter, not strand it"
                );
            }

            (loader.join().unwrap(), waiter.join().unwrap())
        })
    }

    #[test]
    fn a_panicking_loader_resets_the_module_and_wakes_waiters() {
        const MODULE: &str = "exploding_catalogue";

        let registry = BuiltinPackageRegistry::new();
        let (loader_panicked, waiter_result) = unwind_round(&registry, MODULE);

        assert!(
            loader_panicked,
            "an unwinding importer must escape get_package as a panic"
        );
        assert_eq!(
            waiter_result.unwrap_err(),
            PackageLookupError::LoadFailed {
                module: MODULE.to_owned(),
                error: WAITER_ERROR.to_owned(),
            }
        );
        assert_eq!(
            registry.lock_state().modules.get(MODULE).copied(),
            Some(ModuleState::Unloaded)
        );

        let mut imports = 0_u32;
        let package = registry
            .get_package("speech", &[MODULE], |_module| {
                imports += 1;
                registry.register(Package::new("speech"))
            })
            .unwrap();
        assert_eq!(package.name(), "speech");
        assert_eq!(imports, 1);
        assert_eq!(
            registry.lock_state().modules.get(MODULE).copied(),
            Some(ModuleState::Loaded)
        );
    }
}
