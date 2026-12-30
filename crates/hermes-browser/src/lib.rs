//! `hermes-browser`: SSRF-guarded CDP browser automation and computer-use tools.
//!
//! The crate combines a real asynchronous Chrome DevTools Protocol client,
//! deterministic transport injection, session-scoped tab management, strict
//! navigation policy, secret-safe previews, and Hermes tool adapters.

#![forbid(unsafe_code)]

pub mod browser_tab_web_model_sms_parity;
pub mod cdp;
pub mod computer_use_controls;
pub mod computer_use_followup;
pub mod computer_use_input;
pub mod cua_driver;
pub mod dialog;
pub mod exec_harness;
pub mod page_identity_guard;
pub mod page_refs;
mod page_refs_redaction;
pub mod real_profile;
pub mod run_steps;
pub mod screenshot_dedup;
pub mod session;
pub mod shared_tab_pin;
pub mod tools;
pub mod url_policy;

pub use cdp::{
    BrowserBinary, CdpClient, CdpConfig, CdpTarget, CdpTransport, CdpVersion, DEFAULT_CDP_TIMEOUT,
    DEFAULT_MAX_PAYLOAD_BYTES, MAX_DOM_SNAPSHOT_CHARS, discover_version, list_targets,
    shared_transport,
};
pub use computer_use_input::{
    DragPoints, GestureButton, InputRefusal, PASSIVE_ROLES, ParsedKeyCombo, Rect, UiElement,
    VerifiedWindowRead, WindowOverlay, apply_gesture_args, approval_summary, changed_refusal,
    drag_point, is_known_modifier, matching_rows, normalize_modifier, normalize_modifiers,
    parse_key_combo, place_element_drag, resolve_drag_points, same_control, summarize_click,
    summarize_drag, summarize_gesture,
};
pub use cua_driver::{
    CuaDaemonProbeBudget, CuaDriverContractStatus, CuaDriverPlatform, CuaDriverProcessRunner,
    CuaOrphanReaperReport, EmbeddedCuaDaemon, EmbeddedCuaDaemonConfig, EmbeddedCuaDaemonController,
    EmbeddedCuaPermissionMode, SystemCuaDriverRunner,
};
pub use dialog::{
    BrowserDialogTool, DialogQueue, DialogRegistry, MAX_DIALOG_ID_BYTES, MAX_DIALOG_TEXT_BYTES,
    MAX_PENDING_DIALOGS, PendingDialog, validate_dialog_id,
};
pub use page_identity_guard::{
    BUSCTL_BINARY, BUSCTL_CALL_TIMEOUT, CaptureGuard, CapturedDriftGuard, CapturedPage,
    DriftObservation, MAX_BUSCTL_ARG_BYTES, MAX_PAGE_DOCUMENTS, MAX_PAGE_IDENTITY_CHARS,
    PAGE_CHANGED_MESSAGE, TITLE_CHANGED_MESSAGE, TitleVerdict, WindowAnchor, busctl_call_argv,
    locate_busctl,
};
pub use page_refs::{
    DEFAULT_PAGE_LIST_ITEMS, FieldMetadata, MAX_PAGE_ACTION_CHANGES, MAX_PAGE_FIND_CHARS,
    MAX_PAGE_LIST_ITEMS, MAX_PAGE_LIST_TEXT_CHARS, MAX_PAGE_REF_BYTES, click_ref, document_ref_tag,
    fill_ref, is_sensitive_field, page_list, page_list_with_limit, redact_browser_input,
};
pub use real_profile::{
    ActiveOwnerRecord, ActiveProfileRegistry, BrowserCandidate, CleanupDisposition,
    PreservedProfileCopy, ProfileCopyStore, RealProfileCandidates, RealProfileChoice,
    RealProfileConsent, RealProfileIdentity, RealProfileInfo, RealProfileRoute,
    RealProfileSettingsChanged, SnapshotCleanupReport, cleanup_real_profile_snapshots,
    cleanup_stale_real_profile_snapshots, clear_active_profile, confirm_real_profile_consent,
    discover_real_profile_candidates, ensure_real_profile_route, load_real_profile_choice,
    load_real_profile_settings, prepare_real_profile_route, publish_active_profile,
    resolve_real_profile_identity, route_real_profile_launch, running_real_profile,
    served_profile_choice,
};
pub use run_steps::{
    AllowAllLease, BatchInputGuard, BatchReceipt, BatchStep, BatchValidationError,
    BatchValidationErrorKind, LeaseFence, LostReply, MAX_BATCH_STEPS, MAX_STEP_WAIT_MS,
    STALE_CAPTURE_ERROR, STALE_CAPTURE_HINT, SessionLeaseFence, StepAbort, StepAction, StepBatch,
    StepDispatcher, StepErrorKind, StepOutcome, StepReceipt, StepVerdict, UNCERTAIN_OUTCOME_NOTE,
    run_steps, run_steps_guarded,
};
pub use screenshot_dedup::{
    DeliveryTicket, FrameKey, MAX_CONSECUTIVE_OMISSIONS, MAX_TRACKED_SESSIONS, ScreenshotDelivery,
    ScreenshotLedger,
};
pub use session::{
    BrowserSessionInfo, BrowserSessionManager, DialogState, SessionConfig, Viewport,
};
pub use shared_tab_pin::{
    OWN_TAB_MARKER_PREFIX, SharedTabPin, daemon_identity_token, ensure_own_tab,
    own_tab_marker_name, read_daemon_record, validate_shared_session_name,
};
pub use tools::{
    BrowserDesktopBackend, BrowserTool, ComputerUseTool, CuaDriverHost, CuaDriverRuntime,
    CuaDriverToolConfig, DesktopBackend, MouseButton, SCREENSHOT_DELIVERY_PENDING_FIELD,
    SCREENSHOT_DELIVERY_TICKET_FIELD,
};
pub use url_policy::{BrowserUrlPolicy, ValidatedBrowserUrl, VaultPreviewRedactor};

/// Crate semantic version string.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
