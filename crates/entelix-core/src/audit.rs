//! `AuditSink` — typed channel for managed-agent audit events that
//! the SDK records into a session log.
//!
//! ## Why a `*_core` trait rather than `entelix-session::SessionLog`
//!
//! `SessionLog` is the persistence shape (`async append(events)`).
//! Tools / graphs / recipes that want to *emit* a single audit
//! event need a narrower surface: typed `record_*` methods with no
//! awareness of `GraphEvent`'s exact wire shape, ordinal accounting,
//! or `ThreadKey` plumbing. Pinning `AuditSink` in `entelix-core`
//! also breaks the dependency cycle that would otherwise force
//! `entelix-tools` and `entelix-graph` to depend on `entelix-session`.
//!
//! ## Wire-up
//!
//! Operators wire one `Arc<dyn AuditSink>` per agent run via
//! [`crate::context::ExecutionContext::with_audit_sink`]. The
//! `entelix-session` crate ships `SessionAuditSink` — a tiny
//! adapter that maps each `record_*` call onto a fire-and-forget
//! `SessionLog::append`. Recipes that don't wire a sink see no
//! change in behaviour: the absent extension makes every emit site
//! a no-op via `ctx.audit_sink()` returning `None`.
//!
//! ## Concurrency
//!
//! Methods are `&self` and synchronous so emit sites sit inside hot
//! dispatch loops without `.await` ceremony. Implementations that
//! ultimately persist via async backends spawn a detached task
//! inside the method — the audit channel is fire-and-forget by
//! design (an audit-sink failure must never block the agent).

use std::sync::Arc;

/// Typed audit-event channel. See module docs.
pub trait AuditSink: Send + Sync + 'static {
    /// Record that a sub-agent was dispatched from the parent run.
    fn record_sub_agent_invoked(&self, agent_id: &str, sub_thread_id: &str);

    /// Record that a supervisor recipe handed control between
    /// named agents. `from = None` on the first turn.
    fn record_agent_handoff(&self, from: Option<&str>, to: &str);

    /// Record that the run paused at a HITL interrupt — a
    /// graph-scheduled `interrupt_before` / `interrupt_after`, an
    /// `ApprovalLayer::AwaitExternal` gate, or a tool body that
    /// opted into auditing its own `crate::interrupt(payload)` raise.
    /// Pairs with [`Self::record_resumed`] which fires on the
    /// matching resume.
    ///
    /// **Originator-only contract**: every emit site is the *first*
    /// layer to see the interrupt — the graph dispatch loop does
    /// NOT re-record at propagating catch sites, so a nested
    /// sub-agent that interrupts produces exactly one audit record
    /// regardless of how many graph layers re-throw the same
    /// `Error::Interrupted`. Tool authors who raise interrupts via
    /// `crate::interrupt` / `crate::interrupt_with` and want
    /// durable audit call this method directly before returning the
    /// error.
    ///
    /// `Agent::execute` emits the matching
    /// `entelix_agents::AgentEvent::Interrupted` event on its
    /// `AgentEventSink` for runtime telemetry — distinct channel
    /// from this durable audit one, so wiring both never produces
    /// duplicate records.
    fn record_interrupted(
        &self,
        kind: &crate::interruption::InterruptionKind,
        payload: &serde_json::Value,
    );

    /// Record that the run resumed from a prior checkpoint.
    /// `from_checkpoint` is the empty string when the resume
    /// happened from a fresh state.
    fn record_resumed(&self, from_checkpoint: &str);

    /// Record that a long-term memory tier returned `hits` records
    /// for `namespace_key`. The hits themselves stay outside the
    /// audit channel — the model-facing content already lands in
    /// `AssistantMessage` / `ToolResult`, and storing the full
    /// retrieved corpus inline would balloon the audit trail.
    fn record_memory_recall(&self, tier: &str, namespace_key: &str, hits: usize);

    /// Record that a [`crate::RunBudget`] axis hit its cap and
    /// short-circuited the run with `Error::UsageLimitExceeded`.
    /// The typed [`crate::run_budget::UsageLimitBreach`] carries
    /// both the breaching axis (variant) and the magnitude (typed
    /// per variant: `u64` count for tokens / requests / tool
    /// calls, `Decimal` USD for the cost axis), so emit sites
    /// pass the breach value straight through from the matching
    /// `Error::UsageLimitExceeded(breach)` arm.
    fn record_usage_limit_exceeded(&self, breach: &crate::run_budget::UsageLimitBreach);

    /// Record that an auto-compaction adapter trimmed the working
    /// message slice. `dropped_chars` is the character cost of the
    /// turns the compactor dropped (or summarised away);
    /// `retained_chars` is the cost of the turns the post-compaction
    /// slice carries forward. Operators correlate the pair against
    /// the threshold they wired to detect drift between configured
    /// budget and actual trim — production observability for the
    /// `RunnableCompacting` path (lives in `entelix-agents`).
    fn record_context_compacted(&self, dropped_chars: usize, retained_chars: usize);

    /// Record that
    /// [`crate::tools::ToolErrorPolicyLayer`] escalated a classified
    /// tool failure to terminal — the reasoning loop returns
    /// `Error::ToolErrorTerminal` to the caller without consulting
    /// the model. Operator-class failures (auth rotation, quota
    /// exhaustion, permanent vendor 4xx) surface here as a typed
    /// audit-channel event rather than being absorbed into a
    /// generic `recursion_limit_exceeded` after the model has
    /// already burned tokens retrying.
    ///
    /// `kind` is the `ToolErrorKind` that matched the active
    /// `ToolErrorPolicy::terminate_on` set; `tool_name` echoes the
    /// dispatched tool. Tenant and thread scope ride on the sink
    /// adapter's own `ThreadKey` — mirrors the rest of the
    /// `record_*` surface (no `tenant_id` / `run_id` parameters on
    /// any trait method).
    fn record_tool_error_terminal(&self, kind: crate::tools::ToolErrorKind, tool_name: &str);
}

/// `Arc`-shaped handle the [`crate::context::ExecutionContext`]
/// extension carries. Wraps `Arc<dyn AuditSink>` in a newtype so
/// the `Extensions` slot lookup by `TypeId` is unambiguous.
#[derive(Clone)]
pub struct AuditSinkHandle(Arc<dyn AuditSink>);

impl AuditSinkHandle {
    /// Wrap an `Arc<dyn AuditSink>` for stashing in
    /// [`crate::context::ExecutionContext`].
    #[must_use]
    pub const fn new(sink: Arc<dyn AuditSink>) -> Self {
        Self(sink)
    }

    /// Borrow the underlying sink.
    #[must_use]
    pub fn as_sink(&self) -> &dyn AuditSink {
        &*self.0
    }

    /// Clone the underlying `Arc` for use in spawned tasks or
    /// fan-out across multiple emit sites.
    #[must_use]
    pub fn clone_arc(&self) -> Arc<dyn AuditSink> {
        Arc::clone(&self.0)
    }
}

impl std::fmt::Debug for AuditSinkHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AuditSinkHandle").finish_non_exhaustive()
    }
}
