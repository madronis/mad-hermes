//! Local, content-free explanation of prompt-cache reads, misses, and rewrites.

use std::collections::BTreeMap;

/// Request and result field used to carry a miss ledger between managed workers.
pub const CARRY_FIELD: &str = "prompt_cache_miss_v1";
/// Cause used when no local request change explains a miss.
pub const UNEXPLAINED: &str = "unexplained";
/// Maximum number of request pieces carried to another worker.
pub const CARRY_PIECES: usize = 4096;

/// Whether a request reads the root chat's cache or a child's cache.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CacheScope {
    /// The root conversation.
    #[default]
    Main,
    /// A delegated child conversation.
    Child,
}

/// Cache verdict for the most recently answered request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Observed {
    /// The reported read met the warm-cache threshold.
    Hit,
    /// The reported read was below the warm-cache threshold.
    Miss,
    /// No earlier reported reply supplied a comparison baseline.
    First,
    /// The reply did not report a cache-read counter.
    Unreported,
}

/// Whether Hermes itself caused a cache rebuild.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MissKind {
    /// A local rewrite or route change explains the miss.
    Expected,
    /// The miss was not required by a known local rewrite.
    Surprise,
}

/// Confidence in the explanation attached to a miss.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Confidence {
    /// A local witness proves the rebuild.
    Expected,
    /// A request or upstream change is a likely explanation.
    Likely,
    /// A proven cache-window expiry is a possible explanation.
    Possible,
    /// Nothing local changed, so the upstream cause is unknown.
    Unknown,
}

/// Explanation of a prompt-cache miss.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Cause {
    /// Manual or automatic context compaction.
    Compaction,
    /// Provider, URL, model, or route changed.
    RouteChange,
    /// The session or its compression continuation changed.
    NewSession,
    /// The upstream that served the reply changed.
    UpstreamChanged,
    /// The cache scope, key, tier, or retention changed.
    ScopeChanged,
    /// The tool list changed.
    ToolsChanged,
    /// The system prompt changed.
    SystemChanged,
    /// A message in the prompt prefix changed or was truncated.
    HistoryChanged,
    /// Thinking mode or its token budget changed.
    ThinkingChanged,
    /// Reasoning effort changed.
    EffortChanged,
    /// The cache clock had certainly expired before transmission.
    Expired,
    /// No local cause was observed.
    Unexplained,
}

impl Cause {
    /// Stable string used by transport-facing summaries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compaction => "compaction",
            Self::RouteChange => "route_change",
            Self::NewSession => "new_session",
            Self::UpstreamChanged => "upstream_changed",
            Self::ScopeChanged => "scope_changed",
            Self::ToolsChanged => "tools_changed",
            Self::SystemChanged => "system_changed",
            Self::HistoryChanged => "history_changed",
            Self::ThinkingChanged => "thinking_changed",
            Self::EffortChanged => "effort_changed",
            Self::Expired => "expired",
            Self::Unexplained => UNEXPLAINED,
        }
    }
}

/// A diffable part of the outbound prompt.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PieceKind {
    /// Model selection.
    Model,
    /// Tool declarations.
    Tools,
    /// System prompt.
    System,
    /// User message.
    User,
    /// Assistant message.
    Assistant,
    /// Tool-result message.
    Tool,
    /// A message with another role.
    Other,
    /// The previous prefix was longer than the current prefix.
    Truncated,
}

impl PieceKind {
    fn from_role(role: &str) -> Self {
        match role.trim().to_ascii_lowercase().as_str() {
            "user" => Self::User,
            "assistant" => Self::Assistant,
            "tool" => Self::Tool,
            _ => Self::Other,
        }
    }
}

/// Deterministic 128-bit digest that retains no prompt text.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Digest([u8; 16]);

struct DigestWriter(u128);

impl DigestWriter {
    fn new() -> Self {
        Self(0x6c72_2e07_bb01_4262_b821_7562_95c5_8d00)
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 ^= u128::from(*byte);
            self.0 = self
                .0
                .wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013b);
        }
    }

    fn write_length(&mut self, length: usize) {
        self.write(&u64::try_from(length).unwrap_or(u64::MAX).to_be_bytes());
    }

    fn finish(self) -> Digest {
        Digest(self.0.to_be_bytes())
    }
}

impl Digest {
    fn parts(parts: &[&[u8]]) -> Self {
        let mut writer = DigestWriter::new();
        for part in parts {
            writer.write_length(part.len());
            writer.write(part);
        }
        writer.finish()
    }

    fn text(value: &str) -> Self {
        Self::parts(&[value.as_bytes()])
    }

    fn normalized(value: &str) -> Self {
        Self::text(value.trim().to_ascii_lowercase().as_str())
    }
}

/// One request piece and its content-free digest.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RequestPiece {
    /// Which request piece this digest represents.
    pub kind: PieceKind,
    /// Digest of the exact wire value for this piece.
    pub digest: Digest,
}

/// Small JSON-like value used to fingerprint wire bodies without a serializer dependency.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WireValue {
    /// JSON null.
    Null,
    /// Boolean value.
    Bool(bool),
    /// Integer value, including integer token budgets.
    Integer(i64),
    /// String value.
    String(String),
    /// Ordered sequence.
    Array(Vec<Self>),
    /// Object with deterministically ordered keys.
    Object(BTreeMap<String, Self>),
}

impl WireValue {
    fn digest(&self) -> Digest {
        let mut writer = DigestWriter::new();
        self.write_digest(&mut writer);
        writer.finish()
    }

    fn write_digest(&self, writer: &mut DigestWriter) {
        match self {
            Self::Null => writer.write(b"null"),
            Self::Bool(value) => writer.write(if *value { b"true" } else { b"false" }),
            Self::Integer(value) => {
                writer.write(b"integer");
                writer.write(&value.to_be_bytes());
            }
            Self::String(value) => {
                writer.write(b"string");
                writer.write_length(value.len());
                writer.write(value.as_bytes());
            }
            Self::Array(values) => {
                writer.write(b"array");
                writer.write_length(values.len());
                for value in values {
                    value.write_digest(writer);
                }
            }
            Self::Object(values) => {
                writer.write(b"object");
                writer.write_length(values.len());
                for (key, value) in values {
                    writer.write_length(key.len());
                    writer.write(key.as_bytes());
                    value.write_digest(writer);
                }
            }
        }
    }

    fn object(&self) -> Option<&BTreeMap<String, Self>> {
        if let Self::Object(value) = self {
            Some(value)
        } else {
            None
        }
    }

    fn string(&self) -> Option<&str> {
        if let Self::String(value) = self {
            Some(value)
        } else {
            None
        }
    }

    fn integer(&self) -> Option<i64> {
        if let Self::Integer(value) = self {
            Some(*value)
        } else {
            None
        }
    }
}

/// Top-level request fields and the `extra_body` fields overlaid on them.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct WireBody {
    /// Ordinary top-level request fields.
    pub fields: BTreeMap<String, WireValue>,
    /// Transport overrides that replace same-named top-level fields.
    pub extra_body: BTreeMap<String, WireValue>,
}

impl WireBody {
    fn sent_fields(&self) -> BTreeMap<String, WireValue> {
        let mut sent = self.fields.clone();
        sent.extend(self.extra_body.clone());
        sent
    }
}

/// Metadata and body of one request about to be sent.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WireRequest {
    /// Exact provider-bound request fields and transport overlays.
    pub body: WireBody,
    /// Session identifier used as an independent new-session witness.
    pub session_id: String,
    /// Deterministic send time in milliseconds.
    pub sent_at_ms: u64,
    /// Current invalidated cache-clock reason, if any.
    pub clock_reason: Option<String>,
    /// Whether a proven or declared cache window had ended before sending.
    pub clock_expired: bool,
    /// Context-engine rewrite counter when the request is sent.
    pub rewrites: u64,
    /// Root or child cache scope.
    pub scope: CacheScope,
    /// Provider name, hashed into the route witness.
    pub provider: String,
    /// Base URL, normalized and hashed into the route witness.
    pub base_url: String,
}

/// Content-free cache facts retained for an in-flight or answered request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RequestFacts {
    pieces: Vec<RequestPiece>,
    effort: Option<String>,
    thinking: Option<String>,
    sent_at_ms: u64,
    clock_reason: Option<String>,
    clock_expired: bool,
    session_id: String,
    rewrites: u64,
    scope: CacheScope,
    cache_key: Option<Digest>,
    upstream: Option<Digest>,
    route: Option<Digest>,
}

impl RequestFacts {
    /// Reduce a request to digests and non-content cache options.
    #[must_use]
    pub fn from_request(request: &WireRequest) -> Self {
        let sent = request.body.sent_fields();
        let model = sent.get("model").and_then(WireValue::string).unwrap_or("");
        let route = route_digest(&request.provider, &request.base_url, model);
        Self {
            pieces: request_pieces(&sent),
            effort: request_effort(&sent),
            thinking: request_thinking(&sent, &request.body.extra_body),
            sent_at_ms: request.sent_at_ms,
            clock_reason: normalized_name(request.clock_reason.as_deref()),
            clock_expired: request.clock_expired,
            session_id: request.session_id.clone(),
            rewrites: request.rewrites,
            scope: request.scope,
            cache_key: request_cache_key(&sent),
            upstream: None,
            route,
        }
    }

    /// Request piece digests in wire-prefix order.
    #[must_use]
    pub fn pieces(&self) -> &[RequestPiece] {
        &self.pieces
    }

    /// Normalized reasoning effort, if requested.
    #[must_use]
    pub fn effort(&self) -> Option<&str> {
        self.effort.as_deref()
    }

    /// Normalized thinking mode and optional budget, if requested.
    #[must_use]
    pub fn thinking(&self) -> Option<&str> {
        self.thinking.as_deref()
    }

    fn with_upstream(mut self, upstream: Option<&str>) -> Self {
        self.upstream = upstream.map(Digest::normalized);
        self
    }

    fn bound_for_carry(&mut self) {
        if self.pieces.len() > CARRY_PIECES {
            self.pieces.clear();
        }
        self.rewrites = 0;
    }
}

fn normalized_name(value: Option<&str>) -> Option<String> {
    value.and_then(|name| {
        let normalized = name.trim().to_ascii_lowercase();
        if normalized.is_empty() {
            None
        } else {
            Some(normalized)
        }
    })
}

fn request_pieces(sent: &BTreeMap<String, WireValue>) -> Vec<RequestPiece> {
    let mut pieces = Vec::new();
    if let Some(model) = sent.get("model") {
        pieces.push(RequestPiece {
            kind: PieceKind::Model,
            digest: model.digest(),
        });
    }
    for (key, kind) in [("system", PieceKind::System), ("tools", PieceKind::Tools)] {
        if let Some(value) = sent.get(key) {
            pieces.push(RequestPiece {
                kind,
                digest: value.digest(),
            });
        }
    }
    let messages = sent.get("messages").and_then(|value| {
        if let WireValue::Array(messages) = value {
            Some(messages.as_slice())
        } else {
            None
        }
    });
    if let Some(messages) = messages {
        pieces.extend(messages.iter().map(|message| {
            let role = message
                .object()
                .and_then(|object| object.get("role"))
                .and_then(WireValue::string)
                .unwrap_or("");
            RequestPiece {
                kind: PieceKind::from_role(role),
                digest: message.digest(),
            }
        }));
    }
    pieces
}

fn request_effort(sent: &BTreeMap<String, WireValue>) -> Option<String> {
    if let Some(effort) = sent.get("reasoning_effort").and_then(WireValue::string) {
        return normalized_name(Some(effort));
    }
    for key in ["reasoning", "output_config"] {
        let effort = sent
            .get(key)
            .and_then(WireValue::object)
            .and_then(|object| object.get("effort"))
            .and_then(WireValue::string);
        if let Some(effort) = normalized_name(effort) {
            return Some(effort);
        }
    }
    None
}

fn request_thinking(
    sent: &BTreeMap<String, WireValue>,
    extra_body: &BTreeMap<String, WireValue>,
) -> Option<String> {
    if let Some(thinking) = sent.get("thinking").and_then(WireValue::object) {
        let kind = normalized_name(thinking.get("type").and_then(WireValue::string))
            .unwrap_or_else(|| "set".to_owned());
        if let Some(budget) = thinking.get("budget_tokens").and_then(WireValue::integer) {
            return Some(format!("{kind}:{budget}"));
        }
        return Some(kind);
    }
    let enabled = extra_body
        .get("reasoning")
        .and_then(WireValue::object)
        .and_then(|reasoning| reasoning.get("enabled"));
    if let Some(WireValue::Bool(enabled)) = enabled {
        return Some(if *enabled { "enabled" } else { "disabled" }.to_owned());
    }
    None
}

fn request_cache_key(sent: &BTreeMap<String, WireValue>) -> Option<Digest> {
    let key = sent.get("prompt_cache_key");
    let options = sent.get("prompt_cache_options");
    let retention = sent.get("prompt_cache_retention");
    let direct_ttl = sent.get("prompt_cache_ttl");
    if key.is_none() && options.is_none() && retention.is_none() && direct_ttl.is_none() {
        return None;
    }
    let mut writer = DigestWriter::new();
    for value in [key, options, retention, direct_ttl].into_iter().flatten() {
        value.write_digest(&mut writer);
    }
    Some(writer.finish())
}

fn route_digest(provider: &str, base_url: &str, model: &str) -> Option<Digest> {
    if provider.is_empty() && base_url.is_empty() && model.is_empty() {
        return None;
    }
    let normalized_url = base_url.trim().trim_end_matches('/').to_ascii_lowercase();
    Some(Digest::parts(&[
        provider.trim().to_ascii_lowercase().as_bytes(),
        normalized_url.as_bytes(),
        model.as_bytes(),
    ]))
}

/// Usage counters attached to one reply.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ResponseUsage {
    /// Non-cached input tokens reported by the provider.
    pub input_tokens: u64,
    /// Generated tokens reported by the provider.
    pub output_tokens: u64,
    /// Reported cache read, with `Some(0)` distinct from an absent counter.
    pub cache_read_tokens: Option<u64>,
    /// Reported cache write, with absence meaning unknown rather than zero.
    pub cache_write_tokens: Option<u64>,
    /// Whole prompt size, or the available local estimate when not proven.
    pub prompt_tokens: u64,
    /// Whether the provider proved that `prompt_tokens` is the whole prompt.
    pub prompt_reported: bool,
}

impl ResponseUsage {
    /// Usage-less reply shape, which cannot produce a cache miss.
    #[must_use]
    pub const fn unreported() -> Self {
        Self {
            input_tokens: 0,
            output_tokens: 0,
            cache_read_tokens: None,
            cache_write_tokens: None,
            prompt_tokens: 0,
            prompt_reported: false,
        }
    }
}

/// Latest miss details, safe to expose without exposing prompt content.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MissReport {
    /// Send time of the request whose reply missed.
    pub at_ms: u64,
    /// Expected or surprise miss.
    pub kind: MissKind,
    /// Best local explanation.
    pub cause: Cause,
    /// Confidence in that explanation.
    pub confidence: Confidence,
    /// Reported cache-read tokens, including an explicit zero.
    pub read_tokens: u64,
    /// Reported write tokens, or `None` when unknown.
    pub write_tokens: Option<u64>,
    /// Prompt tokens used for the local recaching estimate.
    pub prompt_tokens: u64,
    /// First changed request piece, if a divergence was found.
    pub diverged_at: Option<PieceKind>,
}

/// Aggregate child misses included in a root chat's summary.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ChildTally {
    /// Expected child misses.
    pub expected: u64,
    /// Unexpected child misses.
    pub surprises: u64,
    /// Reported cache writes on unexpected child misses.
    pub written_tokens: u64,
    /// Most recent child miss.
    pub last: Option<MissReport>,
}

/// Public, content-free ledger summary for status and context surfaces.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MissSummary {
    /// Root or child cache scope of the latest request.
    pub scope: CacheScope,
    /// Latest cache verdict.
    pub observed: Observed,
    /// Answered requests, including replies with unreported cache reads.
    pub requests: u64,
    /// Number of expected misses.
    pub expected: u64,
    /// Number of unexpected misses.
    pub surprises: u64,
    /// Estimated prompt tokens not read on unexpected misses.
    pub recached_tokens: u64,
    /// Reported cache writes on unexpected misses.
    pub written_tokens: u64,
    /// Unexpected misses whose write counter was not reported.
    pub writes_unknown: u64,
    /// Details of the latest miss.
    pub last: Option<MissReport>,
    /// Child misses folded into this root chat.
    pub children: Option<ChildTally>,
}

/// Mutable miss history for one live conversation or private review fork.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct MissLedger {
    scope: CacheScope,
    observed: Option<Observed>,
    requests: u64,
    expected: u64,
    surprises: u64,
    recached_tokens: u64,
    written_tokens: u64,
    writes_unknown: u64,
    last: Option<MissReport>,
    children: Option<ChildTally>,
    answered: Option<RequestFacts>,
    answered_cached: u64,
    rewrites_pending: u64,
    in_flight: Option<RequestFacts>,
    rebase: bool,
}

impl MissLedger {
    /// Create a ledger with no answered baseline.
    #[must_use]
    pub fn new(scope: CacheScope) -> Self {
        Self {
            scope,
            ..Self::default()
        }
    }

    /// Clear all history on `/new`, retaining only the cache scope.
    pub fn reset(&mut self) {
        *self = Self::new(self.scope);
    }

    /// Return the safe summary, or `None` before any reply was observed.
    #[must_use]
    pub fn payload(&self) -> Option<MissSummary> {
        self.observed.map(|observed| MissSummary {
            scope: self.scope,
            observed,
            requests: self.requests,
            expected: self.expected,
            surprises: self.surprises,
            recached_tokens: self.recached_tokens,
            written_tokens: self.written_tokens,
            writes_unknown: self.writes_unknown,
            last: self.last.clone(),
            children: self.children.clone(),
        })
    }

    /// Observe the exact request sent to the provider, replacing any abandoned attempt.
    pub fn observe_request(&mut self, request: &WireRequest) {
        self.in_flight = Some(RequestFacts::from_request(request));
    }

    /// Drop an attempt that middleware answered without sending to the provider.
    pub fn abandon_request(&mut self) {
        self.in_flight = None;
    }

    /// Fold a usage-less or otherwise cache-unreported reply into observation state.
    ///
    /// This consumes the in-flight request and preserves the last reported baseline.
    pub fn observe_usage_less(&mut self, upstream: Option<&str>) {
        self.observe_response(ResponseUsage::unreported(), upstream);
    }

    /// Fold one answered reply into this ledger and return a new miss, if any.
    pub fn observe_response(
        &mut self,
        usage: ResponseUsage,
        upstream: Option<&str>,
    ) -> Option<MissReport> {
        let current = self.in_flight.take()?.with_upstream(upstream);
        self.classify(&current, usage)
    }

    /// Mark a manual `/compress`, whether in place or rotating, as a pending rewrite.
    pub fn follow_published_compaction(&mut self) {
        self.rewrites_pending = self.rewrites_pending.saturating_add(1);
    }

    /// Export content-free state for a successor worker after recording its engine count.
    #[must_use]
    pub fn export_state(&self, engine_rewrites: u64) -> Option<CarriedLedger> {
        if self.requests == 0 {
            return None;
        }
        let mut carried = self.clone();
        carried.in_flight = None;
        carried.rebase = false;
        if let Some(answered) = carried.answered.as_mut() {
            if engine_rewrites != answered.rewrites {
                carried.rewrites_pending = carried.rewrites_pending.max(1);
            }
            answered.bound_for_carry();
        }
        Some(CarriedLedger { ledger: carried })
    }

    /// Fold a child's miss into its root chat without moving the child's baseline.
    pub fn fold_child(&mut self, report: MissReport) {
        let tally = self.children.get_or_insert_with(ChildTally::default);
        match report.kind {
            MissKind::Expected => tally.expected = tally.expected.saturating_add(1),
            MissKind::Surprise => {
                tally.surprises = tally.surprises.saturating_add(1);
                tally.written_tokens = tally
                    .written_tokens
                    .saturating_add(report.write_tokens.unwrap_or(0));
            }
        }
        tally.last = Some(report);
    }

    /// Restore this worker's post-construction engine rewrite count as its new baseline.
    pub fn adopt_worker_baseline(&mut self, engine_rewrites: u64) {
        if self.rebase {
            if let Some(answered) = self.answered.as_mut() {
                answered.rewrites = engine_rewrites;
            }
            self.rebase = false;
        }
    }

    fn classify(&mut self, current: &RequestFacts, usage: ResponseUsage) -> Option<MissReport> {
        let previous = self.answered.clone();
        let mut cached = self.answered_cached;
        self.requests = self.requests.saturating_add(1);
        self.scope = current.scope;
        let Some(read) = usage.cache_read_tokens else {
            self.observed = Some(Observed::Unreported);
            return None;
        };
        let rewritten = self.rewrites_pending > 0;
        self.rewrites_pending = 0;
        if usage.prompt_reported && usage.prompt_tokens > 0 {
            cached = cached.min(usage.prompt_tokens);
        }
        let next_cached = match usage.cache_write_tokens {
            Some(write) => read.saturating_add(write),
            None => read.max(cached),
        };
        self.answered_cached = if next_cached == 0 {
            cached
        } else {
            next_cached
        };
        self.answered = Some(current.clone());
        let Some(previous) = previous else {
            self.observed = Some(Observed::First);
            return None;
        };
        if cached == 0 {
            self.observed = Some(Observed::First);
            return None;
        }
        let warm_threshold = cached / 2 + cached % 2;
        if read >= warm_threshold {
            self.observed = Some(Observed::Hit);
            return None;
        }
        self.observed = Some(Observed::Miss);
        let (mut kind, mut cause, diverged_at) = miss_cause(&previous, current);
        if kind == MissKind::Surprise && rewritten {
            kind = MissKind::Expected;
            cause = Cause::Compaction;
        }
        self.record_miss(kind, read, usage);
        let confidence = match (kind, cause) {
            (MissKind::Expected, _) => Confidence::Expected,
            (MissKind::Surprise, Cause::Expired) => Confidence::Possible,
            (MissKind::Surprise, Cause::Unexplained) => Confidence::Unknown,
            (MissKind::Surprise, _) => Confidence::Likely,
        };
        let report = MissReport {
            at_ms: current.sent_at_ms,
            kind,
            cause,
            confidence,
            read_tokens: read,
            write_tokens: usage.cache_write_tokens,
            prompt_tokens: usage.prompt_tokens,
            diverged_at,
        };
        self.last = Some(report.clone());
        Some(report)
    }

    fn record_miss(&mut self, kind: MissKind, read: u64, usage: ResponseUsage) {
        match kind {
            MissKind::Expected => self.expected = self.expected.saturating_add(1),
            MissKind::Surprise => {
                self.surprises = self.surprises.saturating_add(1);
                self.recached_tokens = self
                    .recached_tokens
                    .saturating_add(usage.prompt_tokens.saturating_sub(read));
                self.written_tokens = self
                    .written_tokens
                    .saturating_add(usage.cache_write_tokens.unwrap_or(0));
                if usage.cache_write_tokens.is_none() {
                    self.writes_unknown = self.writes_unknown.saturating_add(1);
                }
            }
        }
    }
}

/// Content-free state held by an owner while no managed worker is running.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CarriedLedger {
    ledger: MissLedger,
}

impl CarriedLedger {
    /// Restore a fresh worker, leaving its rewrite count to be adopted after construction.
    #[must_use]
    pub fn restore(&self) -> MissLedger {
        let mut restored = self.ledger.clone();
        restored.rebase = restored.answered.is_some();
        restored
    }

    /// Return this held ledger's safe summary for agentless context surfaces.
    #[must_use]
    pub fn payload(&self) -> Option<MissSummary> {
        self.ledger.payload()
    }

    /// Record an owner-side `/compress` outside a managed worker turn.
    pub fn follow_published_compaction(&mut self) {
        self.ledger.follow_published_compaction();
    }
}

/// Profile and session identity for a live ledger, including private review forks.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SessionLedger {
    profile: String,
    session_id: String,
    ledger: MissLedger,
}

impl SessionLedger {
    /// Allocate an independently owned chat ledger.
    #[must_use]
    pub fn new(profile: &str, session_id: &str) -> Self {
        Self {
            profile: profile.to_owned(),
            session_id: session_id.to_owned(),
            ledger: MissLedger::default(),
        }
    }

    /// Allocate a private review ledger sharing an identity but no mutable history.
    #[must_use]
    pub fn review_fork(&self) -> Self {
        Self::new(&self.profile, &self.session_id)
    }

    /// Profile scope of this ledger.
    #[must_use]
    pub fn profile(&self) -> &str {
        &self.profile
    }

    /// Current logical or continuation session identifier.
    #[must_use]
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Mutable cache-miss ledger.
    #[must_use]
    pub fn ledger_mut(&mut self) -> &mut MissLedger {
        &mut self.ledger
    }

    /// Follow a compression rotation without clearing history or rewrite witnesses.
    pub fn rotate(&mut self, continuation_id: &str) {
        continuation_id.clone_into(&mut self.session_id);
    }

    /// Reset cleanly on `/new`, independently of compression continuations.
    pub fn new_session(&mut self, session_id: &str) {
        session_id.clone_into(&mut self.session_id);
        self.ledger.reset();
    }
}

fn expected_clock_cause(reason: Option<&str>) -> Option<Cause> {
    match reason {
        Some("compacted") => Some(Cause::Compaction),
        Some("route_changed") => Some(Cause::RouteChange),
        Some("session_rotated") => Some(Cause::NewSession),
        _ => None,
    }
}

fn diverged_at(previous: &[RequestPiece], current: &[RequestPiece]) -> Option<PieceKind> {
    for (old, new) in previous.iter().zip(current) {
        if old != new {
            return Some(old.kind);
        }
    }
    if previous.len() > current.len() {
        Some(PieceKind::Truncated)
    } else {
        None
    }
}

fn miss_cause(
    previous: &RequestFacts,
    current: &RequestFacts,
) -> (MissKind, Cause, Option<PieceKind>) {
    let point = diverged_at(&previous.pieces, &current.pieces);
    let new_clock_reason = current.clock_reason != previous.clock_reason;
    if new_clock_reason && let Some(cause) = expected_clock_cause(current.clock_reason.as_deref()) {
        return (MissKind::Expected, cause, point);
    }
    if current.session_id != previous.session_id {
        return (MissKind::Expected, Cause::NewSession, point);
    }
    if current.rewrites != previous.rewrites {
        return (MissKind::Expected, Cause::Compaction, point);
    }
    if previous.route.is_some() && current.route.is_some() && previous.route != current.route {
        return (MissKind::Expected, Cause::RouteChange, point);
    }
    if point == Some(PieceKind::Model) {
        return (MissKind::Expected, Cause::RouteChange, point);
    }
    if previous.upstream.is_some()
        && current.upstream.is_some()
        && previous.upstream != current.upstream
    {
        return (MissKind::Surprise, Cause::UpstreamChanged, point);
    }
    if (current.scope, current.cache_key) != (previous.scope, previous.cache_key) {
        return (MissKind::Surprise, Cause::ScopeChanged, point);
    }
    if let Some(cause) = divergence_cause(point) {
        return (MissKind::Surprise, cause, point);
    }
    if current.thinking != previous.thinking {
        return (MissKind::Surprise, Cause::ThinkingChanged, point);
    }
    if current.effort != previous.effort {
        return (MissKind::Surprise, Cause::EffortChanged, point);
    }
    if current.clock_expired {
        return (MissKind::Surprise, Cause::Expired, point);
    }
    (MissKind::Surprise, Cause::Unexplained, point)
}

fn divergence_cause(point: Option<PieceKind>) -> Option<Cause> {
    match point {
        Some(PieceKind::Tools) => Some(Cause::ToolsChanged),
        Some(PieceKind::System) => Some(Cause::SystemChanged),
        Some(
            PieceKind::User
            | PieceKind::Assistant
            | PieceKind::Tool
            | PieceKind::Other
            | PieceKind::Truncated,
        ) => Some(Cause::HistoryChanged),
        Some(PieceKind::Model) | None => None,
    }
}

/// Prices in millionths of a US dollar per million tokens, one per token class.
#[allow(clippy::struct_field_names)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TokenPrices {
    /// Price for ordinary input tokens.
    pub input_tokens: u64,
    /// Price for generated tokens.
    pub output_tokens: u64,
    /// Price for tokens read from cache.
    pub cache_read_tokens: u64,
    /// Price for tokens written to cache.
    pub cache_write_tokens: u64,
}

/// Cost per token class in millionths of a US dollar.
#[allow(clippy::struct_field_names)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TokenCosts {
    /// Cost of ordinary input tokens.
    pub input_tokens: u128,
    /// Cost of generated tokens.
    pub output_tokens: u128,
    /// Cost of tokens read from cache.
    pub cache_read_tokens: u128,
    /// Cost of tokens written to cache.
    pub cache_write_tokens: u128,
}

impl TokenCosts {
    /// Total cost across all four token classes.
    #[must_use]
    pub fn total(self) -> u128 {
        self.input_tokens
            .saturating_add(self.output_tokens)
            .saturating_add(self.cache_read_tokens)
            .saturating_add(self.cache_write_tokens)
    }
}

/// Estimate cost with all four token quantities explicit, including zero quantities.
#[must_use]
pub fn estimate_cost(
    input_tokens: u64,
    output_tokens: u64,
    cache_read_tokens: u64,
    cache_write_tokens: u64,
    prices: TokenPrices,
) -> TokenCosts {
    fn component(tokens: u64, price: u64) -> u128 {
        u128::from(tokens).saturating_mul(u128::from(price)) / 1_000_000
    }
    TokenCosts {
        input_tokens: component(input_tokens, prices.input_tokens),
        output_tokens: component(output_tokens, prices.output_tokens),
        cache_read_tokens: component(cache_read_tokens, prices.cache_read_tokens),
        cache_write_tokens: component(cache_write_tokens, prices.cache_write_tokens),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn message(role: &str, content: &str) -> WireValue {
        WireValue::Object(BTreeMap::from([
            ("role".to_owned(), WireValue::String(role.to_owned())),
            ("content".to_owned(), WireValue::String(content.to_owned())),
        ]))
    }

    fn body(model: &str, system: &str, history: &[(&str, &str)]) -> WireBody {
        WireBody {
            fields: BTreeMap::from([
                ("model".to_owned(), WireValue::String(model.to_owned())),
                ("system".to_owned(), WireValue::String(system.to_owned())),
                (
                    "tools".to_owned(),
                    WireValue::Array(vec![WireValue::String("search".to_owned())]),
                ),
                (
                    "messages".to_owned(),
                    WireValue::Array(
                        history
                            .iter()
                            .map(|(role, content)| message(role, content))
                            .collect(),
                    ),
                ),
            ]),
            extra_body: BTreeMap::new(),
        }
    }

    fn request(history: &[(&str, &str)]) -> WireRequest {
        WireRequest {
            body: body("model-a", "stable", history),
            session_id: "session-a".to_owned(),
            sent_at_ms: 100,
            clock_reason: None,
            clock_expired: false,
            rewrites: 0,
            scope: CacheScope::Main,
            provider: "provider-a".to_owned(),
            base_url: "HTTPS://PROVIDER.INVALID/".to_owned(),
        }
    }

    fn usage(read: Option<u64>, write: Option<u64>, prompt: u64) -> ResponseUsage {
        ResponseUsage {
            input_tokens: prompt,
            output_tokens: 20,
            cache_read_tokens: read,
            cache_write_tokens: write,
            prompt_tokens: prompt,
            prompt_reported: true,
        }
    }

    fn warm_ledger() -> MissLedger {
        let mut ledger = MissLedger::default();
        ledger.observe_request(&request(&[("user", "one")]));
        assert_eq!(
            ledger.observe_response(usage(Some(0), Some(200), 200), Some("primary"),),
            None
        );
        ledger
    }

    fn last(ledger: &MissLedger) -> MissReport {
        ledger.payload().and_then(|summary| summary.last).unwrap()
    }

    #[test]
    fn zero_read_is_a_miss_but_absent_read_is_unreported() {
        let mut ledger = warm_ledger();
        ledger.observe_request(&request(&[("user", "two")]));
        assert!(
            ledger
                .observe_response(usage(Some(0), None, 200), None)
                .is_some()
        );
        let summary = ledger.payload().unwrap();
        assert_eq!(summary.observed, Observed::Miss);
        assert_eq!(summary.surprises, 1);
        assert_eq!(summary.writes_unknown, 1);
        assert_eq!(last(&ledger).write_tokens, None);

        ledger.observe_request(&request(&[("user", "three")]));
        assert_eq!(
            ledger.observe_response(usage(None, Some(500), 500), None),
            None
        );
        let summary = ledger.payload().unwrap();
        assert_eq!(summary.observed, Observed::Unreported);
        assert_eq!(summary.surprises, 1);
        assert_eq!(summary.writes_unknown, 1);
    }

    #[test]
    fn first_hit_and_half_share_use_reported_baseline() {
        for read in [50, 49] {
            let mut ledger = MissLedger::default();
            ledger.observe_request(&request(&[]));
            assert_eq!(
                ledger.observe_response(usage(Some(0), Some(100), 100), None),
                None
            );
            assert_eq!(ledger.payload().unwrap().observed, Observed::First);
            ledger.observe_request(&request(&[]));
            let report = ledger.observe_response(usage(Some(read), Some(50), 100), None);
            assert_eq!(report.is_some(), read == 49);
            assert_eq!(ledger.payload().unwrap().surprises, u64::from(read == 49));
        }
    }

    #[test]
    fn absent_write_preserves_baseline_and_explicit_zero_does_not_invent_a_miss() {
        let mut ledger = MissLedger::default();
        ledger.observe_request(&request(&[]));
        ledger.observe_response(usage(Some(80), Some(20), 100), None);
        ledger.observe_request(&request(&[]));
        assert_eq!(
            ledger.observe_response(usage(Some(60), None, 100), None),
            None
        );
        ledger.observe_request(&request(&[]));
        assert!(
            ledger
                .observe_response(usage(Some(0), Some(0), 100), None)
                .is_some()
        );
        assert_eq!(ledger.payload().unwrap().surprises, 1);
    }

    #[test]
    fn extra_body_replaces_prompt_and_thinking_precedes_effort() {
        let mut initial = request(&[]);
        initial.body.fields.insert(
            "reasoning_effort".to_owned(),
            WireValue::String("high".to_owned()),
        );
        initial.body.extra_body.insert(
            "thinking".to_owned(),
            WireValue::Object(BTreeMap::from([
                ("type".to_owned(), WireValue::String("enabled".to_owned())),
                ("budget_tokens".to_owned(), WireValue::Integer(1024)),
            ])),
        );
        let facts = RequestFacts::from_request(&initial);
        assert_eq!(facts.thinking(), Some("enabled:1024"));
        assert_eq!(facts.effort(), Some("high"));

        let mut changed = initial.clone();
        changed.body.extra_body.insert(
            "system".to_owned(),
            WireValue::String("wire override".to_owned()),
        );
        assert_ne!(
            facts.pieces(),
            RequestFacts::from_request(&changed).pieces()
        );
        changed.body.extra_body.remove("system");

        let mut ledger = MissLedger::default();
        ledger.observe_request(&initial);
        ledger.observe_response(usage(Some(0), Some(100), 100), None);
        changed.body.fields.insert(
            "reasoning_effort".to_owned(),
            WireValue::String("low".to_owned()),
        );
        changed.body.extra_body.insert(
            "thinking".to_owned(),
            WireValue::Object(BTreeMap::from([(
                "type".to_owned(),
                WireValue::String("disabled".to_owned()),
            )])),
        );
        ledger.observe_request(&changed);
        ledger.observe_response(usage(Some(0), Some(0), 100), None);
        assert_eq!(last(&ledger).cause, Cause::ThinkingChanged);
    }

    #[test]
    fn each_prompt_piece_has_its_own_explanation() {
        let cases = [
            ("tools", Cause::ToolsChanged),
            ("system", Cause::SystemChanged),
            ("messages", Cause::HistoryChanged),
        ];
        for (key, expected) in cases {
            let mut ledger = warm_ledger();
            let mut changed = request(&[("user", "one")]);
            changed.body.fields.insert(
                key.to_owned(),
                if key == "messages" {
                    WireValue::Array(vec![message("assistant", "different")])
                } else {
                    WireValue::String("different".to_owned())
                },
            );
            ledger.observe_request(&changed);
            ledger.observe_response(usage(Some(0), Some(200), 200), None);
            assert_eq!(last(&ledger).cause, expected);
        }
    }

    #[test]
    fn truncation_is_history_change_but_appending_is_not_a_divergence() {
        let mut facts = request(&[("user", "one"), ("assistant", "two")]);
        let previous = RequestFacts::from_request(&facts);
        facts.body.fields.insert(
            "messages".to_owned(),
            WireValue::Array(vec![message("user", "one")]),
        );
        assert_eq!(
            diverged_at(
                previous.pieces(),
                RequestFacts::from_request(&facts).pieces()
            ),
            Some(PieceKind::Truncated)
        );
        let short = facts;
        assert_eq!(
            diverged_at(
                RequestFacts::from_request(&request(&[("user", "one")])).pieces(),
                RequestFacts::from_request(&short).pieces(),
            ),
            None
        );
    }

    #[test]
    fn route_model_and_session_rewrites_are_expected() {
        let cases = [
            ("route", Cause::RouteChange),
            ("model", Cause::RouteChange),
            ("session", Cause::NewSession),
            ("rewrites", Cause::Compaction),
        ];
        for (change, expected) in cases {
            let mut ledger = warm_ledger();
            let mut changed = request(&[("user", "one")]);
            match change {
                "route" => changed.base_url = "https://elsewhere.invalid".to_owned(),
                "model" => changed.body = body("model-b", "stable", &[("user", "one")]),
                "session" => changed.session_id = "continuation".to_owned(),
                _ => changed.rewrites = 1,
            }
            ledger.observe_request(&changed);
            let report = ledger
                .observe_response(usage(Some(0), Some(200), 200), None)
                .unwrap();
            assert_eq!(report.cause, expected);
            assert_eq!(report.kind, MissKind::Expected);
            assert_eq!(report.confidence, Confidence::Expected);
        }
    }

    #[test]
    fn cache_scope_key_upstream_and_effort_changes_are_surprises() {
        let cases = [
            ("scope", Cause::ScopeChanged),
            ("key", Cause::ScopeChanged),
            ("upstream", Cause::UpstreamChanged),
            ("effort", Cause::EffortChanged),
        ];
        for (change, expected) in cases {
            let mut ledger = warm_ledger();
            let mut changed = request(&[("user", "one")]);
            match change {
                "scope" => changed.scope = CacheScope::Child,
                "key" => {
                    changed.body.fields.insert(
                        "prompt_cache_key".to_owned(),
                        WireValue::String("tier-two".to_owned()),
                    );
                }
                "effort" => {
                    changed.body.fields.insert(
                        "reasoning_effort".to_owned(),
                        WireValue::String("high".to_owned()),
                    );
                }
                _ => {}
            }
            ledger.observe_request(&changed);
            let report = ledger
                .observe_response(
                    usage(Some(0), Some(200), 200),
                    if change == "upstream" {
                        Some("backup")
                    } else {
                        None
                    },
                )
                .unwrap();
            assert_eq!(report.cause, expected);
            assert_eq!(report.kind, MissKind::Surprise);
        }
    }

    #[test]
    fn expiry_requires_proof_and_otherwise_cause_is_unknown() {
        let mut expired = warm_ledger();
        let mut proof = request(&[("user", "one")]);
        proof.clock_expired = true;
        expired.observe_request(&proof);
        let report = expired
            .observe_response(usage(Some(0), Some(200), 200), None)
            .unwrap();
        assert_eq!(report.cause, Cause::Expired);
        assert_eq!(report.confidence, Confidence::Possible);

        let mut unknown = warm_ledger();
        unknown.observe_request(&request(&[("user", "one")]));
        let report = unknown
            .observe_response(usage(Some(0), Some(200), 200), None)
            .unwrap();
        assert_eq!(report.cause, Cause::Unexplained);
        assert_eq!(report.confidence, Confidence::Unknown);
        assert_eq!(report.cause.as_str(), UNEXPLAINED);
    }

    #[test]
    fn manual_compaction_witness_survives_and_is_consumed_once() {
        let mut ledger = warm_ledger();
        ledger.follow_published_compaction();
        ledger.observe_request(&request(&[("user", "one")]));
        let report = ledger
            .observe_response(usage(Some(0), Some(200), 200), None)
            .unwrap();
        assert_eq!(report.kind, MissKind::Expected);
        assert_eq!(report.cause, Cause::Compaction);

        ledger.observe_request(&request(&[("user", "one")]));
        let report = ledger
            .observe_response(usage(Some(0), Some(200), 200), None)
            .unwrap();
        assert_eq!(report.kind, MissKind::Surprise);
    }

    #[test]
    fn provider_prompt_proof_clamps_post_compaction_baseline() {
        let mut ledger = MissLedger::default();
        ledger.observe_request(&request(&[]));
        ledger.observe_response(usage(Some(0), Some(1_000), 1_000), None);
        ledger.follow_published_compaction();
        ledger.observe_request(&request(&[]));
        ledger.observe_response(usage(Some(90), Some(10), 100), None);
        ledger.observe_request(&request(&[]));
        assert_eq!(
            ledger.observe_response(usage(Some(60), Some(100), 100), None),
            None
        );
        assert_eq!(ledger.payload().unwrap().observed, Observed::Hit);
    }

    #[test]
    fn unproven_prompt_size_does_not_clamp_post_compaction_baseline() {
        let mut ledger = MissLedger::default();
        ledger.observe_request(&request(&[]));
        ledger.observe_response(usage(Some(0), Some(1_000), 1_000), None);
        ledger.follow_published_compaction();
        ledger.observe_request(&request(&[]));
        let mut unproven = usage(Some(90), Some(10), 100);
        unproven.prompt_reported = false;
        let report = ledger.observe_response(unproven, None).unwrap();
        assert_eq!(report.kind, MissKind::Expected);
        assert_eq!(report.cause, Cause::Compaction);
    }

    #[test]
    fn clock_reason_explains_only_the_first_rebuild_under_that_reason() {
        let mut ledger = warm_ledger();
        let mut compacted = request(&[("user", "one")]);
        compacted.clock_reason = Some("compacted".to_owned());
        ledger.observe_request(&compacted);
        let first = ledger
            .observe_response(usage(Some(0), Some(200), 200), None)
            .unwrap();
        assert_eq!(first.kind, MissKind::Expected);
        assert_eq!(first.cause, Cause::Compaction);

        ledger.observe_request(&compacted);
        let second = ledger
            .observe_response(usage(Some(0), Some(200), 200), None)
            .unwrap();
        assert_eq!(second.kind, MissKind::Surprise);
        assert_eq!(second.cause, Cause::Unexplained);
    }

    #[test]
    fn worker_restore_rebases_rewrite_count_and_export_witnesses_new_rewrite() {
        let ledger = warm_ledger();
        let carried = ledger.export_state(0).unwrap();
        let mut restored = carried.restore();
        restored.adopt_worker_baseline(7);
        let mut unchanged = request(&[("user", "one")]);
        unchanged.rewrites = 7;
        restored.observe_request(&unchanged);
        assert_eq!(
            restored
                .observe_response(usage(Some(0), Some(200), 200), None)
                .unwrap()
                .kind,
            MissKind::Surprise
        );

        let carried = restored.export_state(7).unwrap();
        let mut compacted = carried.restore();
        compacted.follow_published_compaction();
        let carried = compacted.export_state(8).unwrap();
        let mut successor = carried.restore();
        successor.adopt_worker_baseline(8);
        let mut next = request(&[("user", "one")]);
        next.rewrites = 8;
        successor.observe_request(&next);
        let report = successor
            .observe_response(usage(Some(0), Some(200), 200), None)
            .unwrap();
        assert_eq!(report.kind, MissKind::Expected);
        assert_eq!(report.cause, Cause::Compaction);
    }

    #[test]
    fn usage_less_reply_preserves_counts_and_abandoned_request_does_not_respond() {
        let mut ledger = warm_ledger();
        let before = ledger.payload().unwrap();
        ledger.observe_request(&request(&[("user", "two")]));
        ledger.observe_usage_less(None);
        let after = ledger.payload().unwrap();
        assert_eq!(after.expected, before.expected);
        assert_eq!(after.surprises, before.surprises);
        assert_eq!(after.observed, Observed::Unreported);
        assert_eq!(after.requests, before.requests + 1);

        ledger.observe_request(&request(&[("user", "three")]));
        ledger.abandon_request();
        assert_eq!(
            ledger.observe_response(usage(Some(0), Some(0), 0), None),
            None
        );
        assert_eq!(ledger.payload().unwrap().requests, after.requests);
    }

    #[test]
    fn review_forks_rotation_and_new_have_distinct_lifetimes() {
        let mut chat = SessionLedger::new("profile-a", "session-a");
        chat.ledger_mut().observe_request(&request(&[]));
        chat.ledger_mut()
            .observe_response(usage(Some(0), Some(100), 100), None);
        let chat_before_review = chat.ledger.payload();
        let mut review = chat.review_fork();
        assert_eq!(review.profile(), "profile-a");
        assert_eq!(review.session_id(), "session-a");
        review.ledger_mut().observe_request(&request(&[]));
        review
            .ledger_mut()
            .observe_response(usage(Some(0), Some(200), 200), None);
        review.ledger_mut().observe_request(&request(&[]));
        let report = review
            .ledger_mut()
            .observe_response(usage(Some(0), Some(200), 200), None)
            .unwrap();
        assert_eq!(report.kind, MissKind::Surprise);
        assert_eq!(chat.ledger.payload(), chat_before_review);
        assert_eq!(review.ledger.requests, 2);

        chat.rotate("continuation");
        assert_eq!(chat.session_id(), "continuation");
        assert_eq!(chat.ledger.requests, 1);
        chat.new_session("fresh");
        assert_eq!(chat.session_id(), "fresh");
        assert_eq!(chat.ledger.payload(), None);
        assert_eq!(review.ledger.requests, 2);
    }

    #[test]
    fn child_misses_fold_into_root_and_preserve_write_totals() {
        let mut root = MissLedger::default();
        let report = MissReport {
            at_ms: 100,
            kind: MissKind::Surprise,
            cause: Cause::ToolsChanged,
            confidence: Confidence::Likely,
            read_tokens: 0,
            write_tokens: None,
            prompt_tokens: 100,
            diverged_at: Some(PieceKind::Tools),
        };
        root.fold_child(report.clone());
        root.fold_child(MissReport {
            kind: MissKind::Expected,
            write_tokens: Some(50),
            ..report
        });
        let children = root.children.unwrap();
        assert_eq!(children.expected, 1);
        assert_eq!(children.surprises, 1);
        assert_eq!(children.written_tokens, 0);
        assert_eq!(children.last.unwrap().kind, MissKind::Expected);
    }

    #[test]
    fn surprise_totals_keep_unknown_writes_and_explicit_four_token_costs() {
        let mut ledger = warm_ledger();
        ledger.observe_request(&request(&[("user", "one")]));
        ledger.observe_response(usage(Some(10), None, 210), None);
        let summary = ledger.payload().unwrap();
        assert_eq!(summary.recached_tokens, 200);
        assert_eq!(summary.written_tokens, 0);
        assert_eq!(summary.writes_unknown, 1);

        let costs = estimate_cost(
            1_000_000,
            2_000_000,
            4_000_000,
            8_000_000,
            TokenPrices {
                input_tokens: 3,
                output_tokens: 15,
                cache_read_tokens: 1,
                cache_write_tokens: 4,
            },
        );
        assert_eq!(costs.input_tokens, 3);
        assert_eq!(costs.output_tokens, 30);
        assert_eq!(costs.cache_read_tokens, 4);
        assert_eq!(costs.cache_write_tokens, 32);
        assert_eq!(costs.total(), 69);
        assert_eq!(CARRY_FIELD, "prompt_cache_miss_v1");
    }

    #[test]
    fn carry_bounds_piece_list_and_keeps_empty_pieces_deterministic() {
        let long_history: Vec<WireValue> = (0..=CARRY_PIECES)
            .map(|index| message("user", &index.to_string()))
            .collect();
        let mut large = request(&[]);
        large
            .body
            .fields
            .insert("messages".to_owned(), WireValue::Array(long_history));
        let mut ledger = MissLedger::default();
        ledger.observe_request(&large);
        ledger.observe_response(usage(Some(0), Some(100), 100), None);
        let carried = ledger.export_state(0).unwrap();
        let restored = carried.restore();
        assert_eq!(restored.answered.unwrap().pieces(), Vec::new());
    }
}
