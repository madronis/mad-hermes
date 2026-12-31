//! Keeps a live context limit with its primary route through fallback.
//!
//! The configured `model.context_length` pin is cached twice: on the route
//! (read by switch and fallback resolution and by every display surface) and
//! on the compressor (its own re-resolution). The primary route's snapshot
//! carries a third copy. Fallback installs, one-turn overrides and live
//! settings edits move between those copies, and the rules are stated here as
//! pure functions over an explicit [`ContextLimitState`]:
//!
//! * binding a route clears both cached copies, so the bound model's own
//!   window is resolved instead of the previous model's stale value, and a
//!   fallback of the same size as the primary is not itself pinned;
//! * leaving the primary (first fallback hop or one-turn override) stamps the
//!   snapshot with the pin actually in force, so a settings edit made since
//!   startup survives the round trip;
//! * a settings revision is consumed once, even while a backup serves: the
//!   saved primary is updated against its own identity, and a compressor
//!   engine without a writable pin still sees the route pin move;
//! * a pin removed while the primary was inactive is inferred again on
//!   restore, with the restored route's own credential.

#![forbid(unsafe_code)]

/// The context-length pin a runtime snapshot carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextPin {
    /// The snapshot predates the pin field; the route keeps its current pin.
    Unrecorded,
    /// Recorded, and no pin is in force.
    Unpinned,
    /// Recorded override of the model's own context window.
    Pinned(u64),
}

impl ContextPin {
    /// The override in force, if any.
    #[must_use]
    pub const fn value(self) -> Option<u64> {
        match self {
            Self::Pinned(value) => Some(value),
            _ => None,
        }
    }
}

impl From<Option<u64>> for ContextPin {
    fn from(pin: Option<u64>) -> Self {
        match pin {
            Some(value) => Self::Pinned(value),
            None => Self::Unpinned,
        }
    }
}

/// Where the compressor keeps its copy of the pin.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum CompressorPin {
    /// No compressor is attached to the session yet.
    #[default]
    Absent,
    /// A plugin engine resolves its own window and exposes no writable pin.
    ReadOnly,
    /// The engine exposes a writable pin.
    Writable(Option<u64>),
}

/// The live context-limit bookkeeping of one session.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ContextLimitState {
    /// Pin the route reads (`_config_context_length`).
    pub route_pin: Option<u64>,
    /// The compressor's copy of the pin.
    pub compressor_pin: CompressorPin,
    /// Window the compressor compresses against right now.
    pub compressor_window: Option<u64>,
}

impl ContextLimitState {
    /// Store the durable pin on every cached copy of it.
    ///
    /// A live path that updated only one copy left the other stale, so a
    /// session could report a pinned ceiling while compressing against a
    /// different window. An engine that exposes no writable pin is skipped:
    /// the route pin still moves.
    pub fn set_config_context_length(&mut self, value: Option<u64>) {
        self.route_pin = value;
        if let CompressorPin::Writable(pin) = &mut self.compressor_pin {
            *pin = value;
        }
    }

    /// Whether a pinned ceiling is reported for the route serving now.
    #[must_use]
    pub const fn is_pinned(&self) -> bool {
        self.route_pin.is_some()
    }

    /// The compressor's copy of the pin, when it exposes one.
    #[must_use]
    pub const fn compressor_pin_value(&self) -> Option<u64> {
        match self.compressor_pin {
            CompressorPin::Writable(pin) => pin,
            _ => None,
        }
    }
}

/// The model, provider, and endpoint one route serves with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouteIdentity {
    /// Model identifier the provider answers for.
    pub model: String,
    /// Provider identifier.
    pub provider: String,
    /// Endpoint base URL.
    pub base_url: String,
}

/// The primary route's saved runtime, as far as its context limit goes.
///
/// No `Debug` implementation is derived on purpose: the credential it carries
/// must never reach a log line.
#[derive(Clone, PartialEq, Eq)]
pub struct PrimaryRuntime {
    /// Identity of the saved route.
    pub identity: RouteIdentity,
    /// Pin the saved route started with, replaced by the pin in force when it
    /// was left.
    pub config_context_length: ContextPin,
    /// Window the compressor used on the saved route; `None` asks for a new
    /// inference on restore.
    pub compressor_context_length: Option<u64>,
    /// Credential of the saved route, used again when its window is inferred.
    pub credential: String,
}

impl PrimaryRuntime {
    /// Build the snapshot of a route serving with `pin` in force.
    #[must_use]
    pub fn new(identity: RouteIdentity, pin: ContextPin, window: Option<u64>) -> Self {
        Self {
            identity,
            config_context_length: pin,
            compressor_context_length: window,
            credential: String::new(),
        }
    }

    /// Attach the credential the saved route answered with.
    #[must_use]
    pub fn with_credential(mut self, credential: impl Into<String>) -> Self {
        self.credential = credential.into();
        self
    }
}

/// Bind a route (fallback install or model switch).
///
/// Both cached pins are cleared first: the new model's own context window is
/// resolved instead of the previous model's stale value.
pub fn bind_route(state: &mut ContextLimitState) {
    state.set_config_context_length(None);
}

/// Stamp the pin in force on `primary` when the route serving now is the
/// primary being left.
///
/// Both a one-turn override and the first fallback hop leave the current
/// primary, and a live settings edit may have replaced or removed its startup
/// pin. Returns whether the snapshot changed.
#[must_use]
pub fn stamp_primary_context_limit(
    primary: &mut PrimaryRuntime,
    state: &ContextLimitState,
    fallback_active: bool,
) -> bool {
    let live = ContextPin::from(state.route_pin);
    if fallback_active || primary.config_context_length == live {
        return false;
    }
    primary.config_context_length = live;
    primary.compressor_context_length = state.compressor_window;
    true
}

/// The `model.context_length` override the settings hold for `model`.
///
/// The pin describes the configured default route, so a session that switched
/// elsewhere must not have it re-applied on a settings save: the pin is
/// scoped to the configured default model alone.
#[must_use]
pub fn scoped_pin(
    default_model: Option<&str>,
    context_length: Option<u64>,
    model: &str,
) -> Option<u64> {
    (default_model == Some(model))
        .then_some(context_length)
        .flatten()
}

/// One settings revision, scoped to the route it describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SettingsRevision {
    /// Pin the revision holds for the saved primary's own identity.
    pub primary_pin: Option<u64>,
    /// Pin the revision holds for the route serving now.
    pub live_pin: Option<u64>,
    /// Whether a fallback is serving the session.
    pub fallback_active: bool,
}

/// Consume one settings revision.
///
/// The revision is consumed once, even while a backup is serving: the saved
/// primary is updated against its own identity, without receiving the pin
/// the backup is scoped out of. A pin that is set moves both cached copies
/// and the window; a pin that was removed drops both copies and forces the
/// window to be inferred again on next use, whatever the compressor exposes.
pub fn apply_settings_revision(
    state: &mut ContextLimitState,
    primary: Option<&mut PrimaryRuntime>,
    revision: SettingsRevision,
) {
    if revision.fallback_active
        && let Some(primary) = primary
        && !primary.identity.model.is_empty()
        && primary.config_context_length != ContextPin::from(revision.primary_pin)
    {
        primary.config_context_length = ContextPin::from(revision.primary_pin);
        // `None` is inferred on restore, never while a backup serves.
        primary.compressor_context_length = revision.primary_pin;
    }
    if let Some(live) = revision.live_pin {
        state.set_config_context_length(Some(live));
        state.compressor_window = Some(live);
    } else {
        state.set_config_context_length(None);
        state.compressor_window = None;
    }
}

/// The window to compress against once `primary` is serving again.
///
/// A window saved with the snapshot is used as it is. One removed by a
/// settings edit while the primary was inactive is inferred again through
/// `infer`, which is given the saved route's identity and its own credential:
/// the context size of a model can depend on the account that asks.
#[must_use]
pub fn restore_window(
    primary: &PrimaryRuntime,
    infer: impl FnOnce(&RouteIdentity, &str) -> Option<u64>,
) -> Option<u64> {
    primary
        .compressor_context_length
        .or_else(|| infer(&primary.identity, &primary.credential))
}

/// Put `state` back on the runtime recorded in `primary`.
///
/// The window comes from [`restore_window`]; a snapshot that records its pin
/// (anything but [`ContextPin::Unrecorded`]) moves both cached copies to it.
pub fn reinstall_runtime_snapshot(
    state: &mut ContextLimitState,
    primary: &PrimaryRuntime,
    infer: impl FnOnce(&RouteIdentity, &str) -> Option<u64>,
) {
    state.compressor_window = restore_window(primary, infer);
    if primary.config_context_length != ContextPin::Unrecorded {
        state.set_config_context_length(primary.config_context_length.value());
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EffortSource {
    PrimaryUser,
    FallbackSwap(u64),
    Voice,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct VoiceSnapshot {
    live: Option<String>,
    source: EffortSource,
}

/// Reasoning effort saved for the primary route and changed by temporary
/// fallback and voice turns. The outer option records whether a snapshot is
/// active; the inner option preserves an explicit absence of effort.
#[allow(clippy::option_option)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReasoningRuntime {
    live: Option<String>,
    primary: Option<Option<String>>,
    fallback_assigned: Option<Option<String>>,
    voice_live: Option<VoiceSnapshot>,
    source: EffortSource,
    next_fallback_token: u64,
}

impl ReasoningRuntime {
    /// Snapshot the primary route, including an effort of `None`.
    #[must_use]
    pub fn new(live: Option<String>) -> Self {
        Self {
            primary: Some(live.clone()),
            live,
            fallback_assigned: None,
            voice_live: None,
            source: EffortSource::PrimaryUser,
            next_fallback_token: 0,
        }
    }

    /// Effort the next request must carry.
    #[must_use]
    pub fn current(&self) -> Option<&str> {
        self.live.as_deref()
    }

    fn durable(&self) -> Option<String> {
        let source = if self.source == EffortSource::Voice {
            self.voice_live
                .as_ref()
                .map_or(EffortSource::PrimaryUser, |saved| saved.source)
        } else {
            self.source
        };
        match source {
            EffortSource::PrimaryUser if self.source == EffortSource::Voice => self
                .voice_live
                .as_ref()
                .and_then(|saved| saved.live.clone()),
            EffortSource::PrimaryUser => self.live.clone(),
            EffortSource::FallbackSwap(_) | EffortSource::Voice => {
                self.primary.as_ref().and_then(Option::clone)
            }
        }
    }

    /// Record an effort explicitly chosen by the user. During fallback it is
    /// kept on restore; a voice override is handled by the voice methods below.
    pub fn set_user_effort(&mut self, effort: Option<String>) {
        self.live = effort;
        self.source = EffortSource::PrimaryUser;
        if self.fallback_assigned.is_none() {
            self.primary = Some(self.live.clone());
        }
    }

    /// Begin a fallback with its freshly resolved effort.
    pub fn begin_fallback(&mut self, effort: Option<String>) {
        if self.fallback_assigned.is_some() && self.source == EffortSource::PrimaryUser {
            self.primary = Some(self.live.clone());
        }
        self.next_fallback_token = self.next_fallback_token.saturating_add(1);
        self.live.clone_from(&effort);
        self.fallback_assigned = Some(effort);
        self.source = EffortSource::FallbackSwap(self.next_fallback_token);
    }

    /// Restore the session effort, dropping a route-derived fallback override
    /// while preserving an explicit user choice made during fallback.
    pub fn restore_primary(&mut self) {
        let restored = self.durable();
        let voice = self.voice_live.take();
        let voice_effort = (self.source == EffortSource::Voice).then(|| self.live.clone());
        self.live.clone_from(&restored);
        self.primary = Some(restored.clone());
        self.fallback_assigned = None;
        self.source = EffortSource::PrimaryUser;
        if voice.is_some() {
            self.voice_live = Some(VoiceSnapshot {
                live: restored,
                source: EffortSource::PrimaryUser,
            });
            if let Some(voice_effort) = voice_effort {
                self.live = voice_effort;
                self.source = EffortSource::Voice;
            }
        }
    }

    /// Apply a one-turn voice override without making it durable.
    pub fn begin_voice(&mut self, effort: Option<String>) {
        if self.voice_live.is_none() {
            self.voice_live = Some(VoiceSnapshot {
                live: self.live.clone(),
                source: self.source,
            });
        }
        self.live = effort;
        self.source = EffortSource::Voice;
    }

    /// End the voice override unless a user or fallback transition replaced it.
    pub fn end_voice(&mut self) {
        let Some(saved) = self.voice_live.take() else {
            return;
        };
        if self.source == EffortSource::Voice {
            self.live = saved.live;
            self.source = saved.source;
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;

    const ENDPOINT: &str = "https://api.openai.com/v1";

    fn pinned(value: u64) -> ContextLimitState {
        ContextLimitState {
            route_pin: Some(value),
            compressor_pin: CompressorPin::Writable(Some(value)),
            compressor_window: Some(value),
        }
    }

    fn primary(model: &str) -> PrimaryRuntime {
        let identity = RouteIdentity {
            model: model.to_owned(),
            provider: "openai-api".to_owned(),
            base_url: ENDPOINT.to_owned(),
        };
        PrimaryRuntime::new(identity, ContextPin::Unpinned, None)
    }

    #[test]
    fn fallback_round_trip_scopes_the_live_context_pin() {
        // A live edit after construction: the same numeric window as the
        // fallback, but only the primary is pinned.
        let mut state = pinned(128_000);
        let mut snapshot = primary("gpt-4.1");
        assert!(stamp_primary_context_limit(&mut snapshot, &state, false));
        assert_eq!(snapshot.config_context_length, ContextPin::Pinned(128_000));

        bind_route(&mut state);
        assert!(!state.is_pinned());
        assert_eq!(state.compressor_pin_value(), None);
        // The fallback resolves its own window; the same size is not a pin.
        state.compressor_window = Some(128_000);
        assert!(!state.is_pinned());
        assert!(!stamp_primary_context_limit(&mut snapshot, &state, true));

        reinstall_runtime_snapshot(&mut state, &snapshot, |_, _| None);
        assert_eq!(state.route_pin, Some(128_000));
        assert_eq!(state.compressor_pin_value(), Some(128_000));
        assert_eq!(state.compressor_window, Some(128_000));
        assert!(state.is_pinned());
    }

    #[test]
    fn a_settings_edit_while_a_backup_serves_reaches_the_primary_on_restore() {
        let mut state = pinned(128_000);
        let mut snapshot = primary("gpt-4.1");
        assert!(stamp_primary_context_limit(&mut snapshot, &state, false));
        bind_route(&mut state);
        let revision = SettingsRevision {
            primary_pin: scoped_pin(Some("gpt-4.1"), Some(300_000), "gpt-4.1"),
            live_pin: scoped_pin(Some("gpt-4.1"), Some(300_000), "gpt-4o"),
            fallback_active: true,
        };
        assert_eq!(
            (revision.primary_pin, revision.live_pin),
            (Some(300_000), None)
        );

        apply_settings_revision(&mut state, Some(&mut snapshot), revision);
        assert_eq!(snapshot.config_context_length, ContextPin::Pinned(300_000));
        assert_eq!(snapshot.compressor_context_length, Some(300_000));
        // The backup never takes the primary's pin.
        assert!(!state.is_pinned());
        assert_eq!(state.compressor_pin_value(), None);

        reinstall_runtime_snapshot(&mut state, &snapshot, |_, _| None);
        assert_eq!(
            (state.route_pin, state.compressor_window),
            (Some(300_000), Some(300_000))
        );
    }

    #[test]
    fn a_removed_pin_is_inferred_with_the_restored_route_credential() {
        let mut state = pinned(128_000);
        let mut snapshot = primary("gpt-4.1").with_credential("fixture-key");
        assert!(stamp_primary_context_limit(&mut snapshot, &state, false));
        bind_route(&mut state);
        apply_settings_revision(
            &mut state,
            Some(&mut snapshot),
            SettingsRevision {
                primary_pin: scoped_pin(Some("gpt-4.1"), None, "gpt-4.1"),
                live_pin: None,
                fallback_active: true,
            },
        );
        assert_eq!(snapshot.config_context_length, ContextPin::Unpinned);
        assert_eq!(snapshot.compressor_context_length, None);

        let mut asked = Vec::new();
        let infer = |identity: &RouteIdentity, credential: &str| {
            asked.push((identity.model.clone(), credential.to_owned()));
            Some(128_000)
        };
        reinstall_runtime_snapshot(&mut state, &snapshot, infer);
        assert_eq!(
            asked,
            vec![("gpt-4.1".to_owned(), "fixture-key".to_owned())]
        );
        assert_eq!(state.compressor_window, Some(128_000));
        assert_eq!(state.compressor_pin_value(), None);
        assert!(!state.is_pinned());
    }

    #[test]
    fn a_saved_window_is_never_inferred_again() {
        let saved = PrimaryRuntime::new(
            RouteIdentity {
                model: "gpt-4.1".to_owned(),
                provider: "openai-api".to_owned(),
                base_url: ENDPOINT.to_owned(),
            },
            ContextPin::Unpinned,
            Some(64_000),
        );
        let window = restore_window(&saved, |_, _| -> Option<u64> {
            panic!("a saved window must be used as it is")
        });
        assert_eq!(window, Some(64_000));
    }

    #[test]
    fn an_engine_without_a_writable_pin_still_sees_the_route_pin_move() {
        let mut state = ContextLimitState {
            compressor_pin: CompressorPin::ReadOnly,
            compressor_window: Some(64_000),
            ..ContextLimitState::default()
        };
        state.set_config_context_length(Some(200_000));
        assert_eq!(state.route_pin, Some(200_000));
        assert_eq!(state.compressor_pin, CompressorPin::ReadOnly);
        assert_eq!(state.compressor_pin_value(), None);
        state.set_config_context_length(None);
        assert_eq!(state.route_pin, None);
        assert_eq!(state.compressor_pin, CompressorPin::ReadOnly);
    }

    #[test]
    fn a_live_pin_moves_both_copies_and_a_removed_pin_forces_reinference() {
        let mut state = ContextLimitState {
            compressor_pin: CompressorPin::Writable(None),
            ..ContextLimitState::default()
        };
        apply_settings_revision(
            &mut state,
            None,
            SettingsRevision {
                primary_pin: None,
                live_pin: Some(64_000),
                fallback_active: false,
            },
        );
        assert_eq!(state, pinned(64_000));
        apply_settings_revision(
            &mut state,
            None,
            SettingsRevision {
                primary_pin: None,
                live_pin: None,
                fallback_active: false,
            },
        );
        assert_eq!(state.route_pin, None);
        assert_eq!(state.compressor_pin_value(), None);
        assert_eq!(state.compressor_window, None);
    }

    #[test]
    fn a_removed_pin_clears_the_route_pin_whatever_the_compressor_exposes() {
        for compressor_pin in [
            CompressorPin::Absent,
            CompressorPin::ReadOnly,
            CompressorPin::Writable(None),
        ] {
            let mut state = ContextLimitState {
                route_pin: Some(128_000),
                compressor_pin,
                compressor_window: Some(128_000),
            };
            apply_settings_revision(
                &mut state,
                None,
                SettingsRevision {
                    primary_pin: None,
                    live_pin: None,
                    fallback_active: false,
                },
            );
            assert_eq!(state.route_pin, None, "{compressor_pin:?}");
            assert_eq!(state.compressor_window, None, "{compressor_pin:?}");
            assert!(!state.is_pinned(), "{compressor_pin:?}");
        }
    }

    #[test]
    fn stamping_reports_whether_the_snapshot_changed() {
        let state = pinned(128_000);
        let mut same = primary("gpt-4.1");
        same.config_context_length = ContextPin::Pinned(128_000);
        assert!(!stamp_primary_context_limit(&mut same, &state, false));
        assert!(!stamp_primary_context_limit(&mut same, &state, true));
        let mut unrecorded = primary("gpt-4.1");
        unrecorded.config_context_length = ContextPin::Unrecorded;
        assert!(stamp_primary_context_limit(&mut unrecorded, &state, false));
    }

    #[test]
    fn an_unrecorded_pin_leaves_the_route_pin_alone() {
        let mut state = pinned(128_000);
        let snapshot = PrimaryRuntime::new(
            RouteIdentity {
                model: "gpt-4.1".to_owned(),
                provider: "openai-api".to_owned(),
                base_url: ENDPOINT.to_owned(),
            },
            ContextPin::Unrecorded,
            Some(128_000),
        );
        reinstall_runtime_snapshot(&mut state, &snapshot, |_, _| None);
        assert_eq!(state.route_pin, Some(128_000));
        assert_eq!(state.compressor_window, Some(128_000));
    }

    #[test]
    fn the_settings_pin_is_scoped_to_the_default_model() {
        assert_eq!(
            scoped_pin(Some("gpt-4.1"), Some(300_000), "gpt-4.1"),
            Some(300_000)
        );
        assert_eq!(scoped_pin(Some("gpt-4.1"), Some(300_000), "gpt-4o"), None);
        assert_eq!(scoped_pin(None, Some(300_000), "gpt-4.1"), None);
        assert_eq!(scoped_pin(Some("gpt-4.1"), None, "gpt-4.1"), None);
    }

    #[test]
    fn primary_reasoning_round_trips_including_an_absent_effort() {
        for (started, latest) in [
            (Some("medium"), Some("medium")),
            (None, None),
            (Some("medium"), Some("high")),
        ] {
            let mut runtime = ReasoningRuntime::new(started.map(str::to_owned));
            runtime.set_user_effort(latest.map(str::to_owned));
            runtime.begin_fallback(Some("none".to_owned()));
            assert_eq!(runtime.current(), Some("none"));
            runtime.restore_primary();
            assert_eq!(runtime.current(), latest);
        }
    }

    #[test]
    fn a_user_choice_during_fallback_survives_restore_even_when_equal_to_the_override() {
        for picked in [Some("high"), Some("none")] {
            let mut runtime = ReasoningRuntime::new(Some("medium".to_owned()));
            runtime.begin_fallback(Some("none".to_owned()));
            runtime.set_user_effort(picked.map(str::to_owned));
            runtime.begin_fallback(Some("minimal".to_owned()));
            runtime.restore_primary();
            assert_eq!(runtime.current(), picked);
        }
    }

    #[test]
    fn a_voice_override_is_not_saved_as_the_session_effort() {
        for session in [Some("medium"), Some("none"), None] {
            let mut runtime = ReasoningRuntime::new(session.map(str::to_owned));
            runtime.begin_voice(Some("low".to_owned()));
            runtime.begin_fallback(Some("none".to_owned()));
            runtime.end_voice();
            assert_eq!(runtime.current(), Some("none"));
            runtime.restore_primary();
            assert_eq!(runtime.current(), session);
        }
    }

    #[test]
    fn ending_voice_restores_only_an_unreplaced_voice_override() {
        let mut runtime = ReasoningRuntime::new(Some("medium".to_owned()));
        runtime.begin_fallback(Some("none".to_owned()));
        runtime.begin_voice(Some("low".to_owned()));
        runtime.restore_primary();
        assert_eq!(runtime.current(), Some("low"));
        runtime.end_voice();
        assert_eq!(runtime.current(), Some("medium"));

        runtime.begin_fallback(Some("minimal".to_owned()));
        runtime.begin_voice(Some("low".to_owned()));
        runtime.set_user_effort(Some("none".to_owned()));
        runtime.end_voice();
        assert_eq!(runtime.current(), Some("none"));
        runtime.restore_primary();
        assert_eq!(runtime.current(), Some("none"));
    }
}
