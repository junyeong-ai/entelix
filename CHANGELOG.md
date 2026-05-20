# Changelog

All notable changes to **entelix** are recorded here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the workspace adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
(pre-1.0 convention: the minor component carries breaking-change semantics).

Workspace releases ship in lockstep — every member crate carries the
same version. Annotated git tags (`vX.Y.Z`) point at the release
commit and mirror the headline summary of each entry below.

## [0.6.1] — 2026-05-20

### Fixed
- **Docs (rustdoc -D warnings)** — fix two broken cross-crate
  intra-doc links introduced in 0.6.0: `audit.rs`'s reference to
  `AgentEvent::Interrupted` (lives in `entelix-agents`, not
  `entelix-core`) and `event.rs`'s `crate::Error::Interrupted`
  reference (`Error` is in `entelix-core`). `ToolErrorKindSet` doc
  no longer links to `ToolErrorKind::bit_index` (the helper is
  `pub(crate)`; a public doc cannot resolve it).

### Supply chain
- **`astral-tokio-tar 0.6.1 → 0.6.2`** — resolves
  [RUSTSEC-2026-0145](https://rustsec.org/advisories/RUSTSEC-2026-0145)
  (PAX header smuggling) via `cargo update`. Reachable only as a
  dev-only transitive of `testcontainers 0.27.3`.
- **`deny.toml [bans] allow-wildcard-paths = true`** — explicit
  exception for the path-only dev-deps the proc-macro crates carry
  on `entelix-graph` / `entelix-tools`. Cargo strips path-only
  dev-deps at packaging time, so they never reach published
  Cargo.toml; the option scopes the wildcard relaxation to that
  exact shape without weakening the production rule.

### Tests
- **`live_vertex_gemini_tool_calling`** — file-level
  `#![allow(clippy::too_many_lines)]` with documented rationale:
  live-API tests narrate one end-to-end wire round-trip per
  `#[test]`; splitting into helpers shuffles code without reducing
  maintenance cost.

## [0.6.0] — 2026-05-20

### Added
- `Error::ToolErrorTerminal { kind, tool_name, source }` — typed
  loop-termination primitive. Reasoning recipes propagate it like
  `Error::Interrupted` (return to caller without re-prompting the
  model). `envelope()` and `LlmRenderable::render_for_llm` delegate
  to `source` so wire identity stays authoritative; the terminal
  flag rides on `AgentEvent::Failed::kind`.
- `ToolErrorPolicy` + `ToolErrorPolicyLayer` (`NAME =
  "tool_error_policy"`) — operator-tunable classification gate on
  the tool-side `Service<ToolInvocation>` spine.
  `ToolErrorPolicy::operator_safe()` = `Auth | Quota | Permanent`.
  `Internal` is deliberately excluded to keep the `_` catch-all
  bucket from silently terminating every future unclassified
  `Error` variant. Control signals (`Cancelled` /
  `DeadlineExceeded` / `Interrupted` / `ModelRetry`) pass through
  before classification.
- `ToolErrorKind` gains `wire_id()` / `bit_index()` / serde
  derives + the `ToolErrorKindSet` `u16` bitset.
- `AgentEvent::Interrupted { kind: InterruptionKind, payload }` —
  third terminal lifecycle variant alongside `Complete` / `Failed`.
  `Error::Interrupted` is routed through this event before
  `Failed` fires, so HITL pause-and-resume gets its own dashboard
  bucket.
- `FailureKind` enum on `AgentEvent::Failed::kind`:
  `ToolErrorTerminal { kind, tool_name }` / `UsageLimitExceeded` /
  `Cancelled` / `DeadlineExceeded` / `ModelDispatch` / `Internal`
  / `Unclassified` (SDK-version drift bucket separate from
  programmer error). `wire_id()` is the patch-version-stable
  string for OTel (`entelix.failure.kind`).
- `AgentEvent::ToolError.kind: ToolErrorKind` — dashboards split
  error volumes by kind without re-classifying from the envelope.
- `AuditSink::record_tool_error_terminal(kind, tool_name)` +
  `record_interrupted(kind, payload)` — originator-only contract
  (graph schedule sites, `ApprovalLayer::AwaitExternal`, opt-in
  tool authors). Nested sub-agent interrupts produce exactly one
  audit entry; the policy-layer catch-site does not re-record.
- `GraphEvent::ToolErrorTerminal { error_kind, tool_name }` +
  `GraphEvent::Interrupt { interruption_kind, payload }` — durable
  log surfaces for the new audit events. Field names avoid the
  `kind` token because the `#[serde(tag = "kind")]` enum
  discriminator already consumes it.
- `OtelLayer` emits `entelix.tool.terminal` /
  `entelix.tool.error_kind` on the tool span's error branch and
  `entelix.failure.kind` on the agent-run span (sync + stream
  symmetric).
- `docs/architecture/principles.md` adds the termination-axes
  table covering all five typed short-circuit signals
  (Cancellation / Deadline / HITL pause / Budget breach /
  Operator policy).

### Changed (breaking)
- `AuditSink` trait gains two required methods
  (`record_tool_error_terminal`, `record_interrupted`).
  Downstream `impl AuditSink` sites must add the new methods.
- `AgentEvent::Failed` gains the required `kind: FailureKind`
  field. Pattern matches without a `..` rest pattern must include
  the new field.
- `AgentEvent::ToolError` gains the required `kind: ToolErrorKind`
  field with the same migration shape.
- `GraphEvent::Interrupt` gains the required `interruption_kind:
  InterruptionKind` field.
- `DefaultRetryClassifier::should_retry` walks the
  `ToolErrorTerminal` wrap chain to the leaf so retry decisions
  stay identical regardless of layer ordering — behaviour change
  for custom errors that wrap inside `ToolErrorTerminal`.
- `ToolRegistry::dispatch` self-wraps the pre-call budget gate's
  `Error::UsageLimitExceeded` into `Error::ToolErrorTerminal {
  kind: Quota, .. }` so the gate cannot bypass the policy layer.
  Callers that pattern-match on `UsageLimitExceeded` from tool
  dispatch must add the `ToolErrorTerminal` arm (or use
  `Error::envelope()`, which is stable).

### Docs
- Root `CLAUDE.md`, `.claude/rules/`, and READMEs realigned with
  Claude Code memory best practices
  (<https://code.claude.com/docs/en/memory>): all under 200 lines,
  progressive disclosure via subdirectory CLAUDE.md, path-scoped
  rules in `.claude/rules/`, removed high-maintenance / low-value
  content (crate enumeration, comparison tables, specific example
  filenames, magic counts).

## [0.5.5] — 2026-05-18

### Fixed
- `GeminiCodec` now translates JSON Schema 2020-12 keywords that
  Gemini's protobuf schema rejects into the OpenAPI 3.0 subset
  dialect Gemini accepts, on every `functionDeclarations[].parameters`
  payload the codec emits:
  - `type: [T, "null"]` (the nullable-array form `schemars 1.x`
    produces for `Option<T>`) → `type: T` plus a sibling
    `nullable: true`. Without this Vertex returns
    `400 Unknown name "type" … Proto field is not repeating,
    cannot start list` and every tool with an optional field
    becomes uncallable.
  - `oneOf` / `anyOf` of `{const: X}` alternatives (the shape
    `schemars 1.x` produces for Rust `enum` variants — bare
    `{const}` for undocumented variants and `{const, description,
    type}` for variants with doc comments, the dominant shape in
    production) → a single schema with `type` + `enum`. Per-variant
    `description` keys fold into the parent's `description` as a
    Markdown bullet list (`Values:\n- \`X\`: <desc>`) so the model
    keeps the per-value documentation `schemars` derived from each
    variant's doc comment. Mixed-type or non-scalar consts,
    struct-variant alternatives (any unrecognised key like
    `properties`), and disjunctions on parents already carrying
    structural object-shape keys decline collapse so the operator's
    intent reaches the vendor unaltered.
  - Standalone `{const: X}` literals at any schema-walk position
    (the shape `schemars 1.x` produces for the discriminator
    property of an internally-tagged enum,
    `#[serde(tag = "kind")] enum E { A {…}, B {…} }`, where each
    variant's `kind` field becomes a `{type:"string", const:"a"}`
    standalone literal) → `{type: <sibling-or-inferred>, enum:
    [const_value]}`. Single-value `enum` is JSON Schema's lossless
    equivalent of `const` and the form Gemini's protobuf schema
    accepts. Sibling `type` inconsistent with the const's inferred
    scalar type coerces to the inferred type with `LossyEncode`
    rather than silently overriding the operator's input.
  Inputs Gemini cannot represent (`type: ["null"]`, multi-type
  unions, alternative `type` inconsistent with its `const`) surface
  through `ModelWarning::LossyEncode` instead of being silently
  coerced. The translation is vendor-specific by design —
  `OpenAiChatCodec`, `OpenAiResponsesCodec`,
  `AnthropicMessagesCodec`, and `BedrockConverseCodec` keep
  accepting JSON Schema 2020-12 forms natively (regression-locked
  on each codec's tool-emit path).
- Operator-supplied `response_format.json_schema.schema` now flows
  through `LlmFacingSchema::strip` in every codec
  (`AnthropicMessagesCodec`, `BedrockConverseCodec`, `GeminiCodec`,
  `OpenAiChatCodec`, `OpenAiResponsesCodec`) on both Native and Tool
  paths — there is no `SchemaToolAdapter`-equivalent for
  `ResponseFormat`, so the codec is the only boundary that can
  enforce envelope removal on this path. `ToolKind::Function::input_schema`
  continues to strip at `SchemaToolAdapter::new` (the canonical
  registration path); operators constructing `ToolSpec::function`
  directly with raw `schemars::schema_for!` output should run
  `LlmFacingSchema::strip` themselves or use the adapter.
- `LlmFacingSchema::strip` no longer stack-overflows on
  self-referential `$ref` chains. Recursive Rust types
  (`struct Tree { children: Vec<Tree> }`, AST nodes, ontology
  graphs) generate schemars output where `$defs` body re-references
  itself. The inliner now tracks a visited-name stack along the
  recursion branch; a second hit on the same `$defs` name breaks
  the cycle by substituting an accept-any `{}` schema and
  `tracing::warn!`-s the cycle chain. Non-cyclic shared refs (one
  `$def` referenced from multiple sites with no recursion through
  it) continue to inline at every usage.

## [0.5.4] — 2026-05-13

### Changed
- CI workflows align with `rust-toolchain.toml` via
  `actions-rust-lang/setup-rust-toolchain@v1` (the prior
  `dtolnay/rust-toolchain@stable` rev ignored the channel pin,
  diverging CI from local). Per-job `shared-key` cache isolation
  declares the `xtask` sub-workspace explicitly. The test step
  splits `cargo nextest run` from `cargo test --doc` since nextest
  skips doctests.
- `codeql-action` `@v3` → `@v4` (v3 deprecation). The `actions`
  language joins the matrix so workflow YAML itself is scanned for
  script-injection and untrusted-input pitfalls.
- `dependabot.yml` carries semver-tiered `cooldown` (cargo major
  14d / minor 5d / patch 2d, github-actions 3d) so day-zero
  releases pass through the yank window; security updates bypass
  cooldown by Dependabot policy.

### Added
- `.github/workflows/toolchain.yml` (manual dispatch) — bot pushes
  a `rust-toolchain/bump-<version>` branch with the toml channel
  updated and emits a prefilled compare URL in the run summary.
  `GITHUB_TOKEN`-created PRs do not fire downstream workflows, so
  the maintainer's 1-click opens the PR under their own identity
  and `ci.yml` gates the bump normally. `git ls-remote` detects
  stale branches from prior closed bump PRs.

### Fixed
- `live-api.yml` stops exposing vendor secrets at job scope —
  job-level env carries only `HAS_*` booleans, actual API keys
  land at step scope on the step that uses them. Vendor matching
  is token-delimited (`anthropic` no longer matches `notanthropic`).
  A `validate vendor selection` pre-step fails fast on unknown
  tokens, missing secrets, and zero-resolution inputs (e.g. `","`).
  User input flows through env, not direct expression
  interpolation, closing the script-injection path CodeQL's
  `actions`-language scan flags.

### Removed
- Redundant `live` job from `ci.yml` — `live-api.yml` is the single
  source of vendor smokes.

## [0.5.3] — 2026-05-12

### Changed
- `StateErasureSink<S>` 의 `PhantomData` marker — covariant +
  `Send`/`Sync` inheritance from `S`, matching the
  `impl<S: Send + Sync + 'static> AgentEventSink<S>` bound.
- `entelix-agents` crate description reflects the full surface
  (recipes + tool-side layer ecosystem + sink adapters + chat-shape
  state helpers).

### Added
- `AgentEvent::erase_state` carries an executable `# Examples` doc
  block; `StateErasureSink::new` doc references the multi-agent
  fan-in pattern.
- Wire-site regression `state_erasure_sink_pins_first_party_recipe_state_types`
  pins the adapter against the SDK's own state types
  (`ReActState` / `ChatState` / `SupervisorState`).

### Removed
- Over-scoped `#[allow(clippy::unwrap_used)]` on
  `entelix-agents/src/state.rs` test module.
- Root `CLAUDE.md` dev-env content (linker `rustflags`, nextest
  install hint, per-invariant `cargo xtask <name>` enumeration).
  CLAUDE.md is loaded into every Claude Code session — per-developer
  toolchain optimization belongs in contributor docs, not the
  per-session context budget. Net: 183 → 122 lines. Every removed
  line is re-discoverable via `cargo xtask --help` or the inline
  `Enforced by cargo xtask …` references inside each invariant body.

## [0.5.2] — 2026-05-12

### Added
- Chat-shape state accessor — `ChatState` / `ReActState` /
  `SupervisorState::last_assistant_text(&self) -> Option<String>`
  concatenates every `ContentPart::Text` block of the most recent
  `Role::Assistant` message; the canonical SSE / chat-UI extraction
  point. `Reasoning` and `ToolUse` blocks are excluded by design.
- `AgentEvent<S>::erase_state(self) -> AgentEvent<()>` — generic
  parameter erasure, `Complete::state` replaced with `()` and every
  other variant rebuilt with identical field values.
- `StateErasureSink<S>` adapter wraps any `Arc<dyn AgentEventSink<()>>`
  and produces an `AgentEventSink<S>` for any `S`, fanning in
  heterogeneous agents to a single state-agnostic audit / SSE / OTel
  pipeline.
- `CostMeter` concurrency regression — `replace_pricing` (full table)
  and `replace_model_pricing` (single row) serialise correctly under
  cloned-meter contention.

### Documentation
- Sub-crate `CLAUDE.md` files refreshed against the 0.5.1 surface
  (`layer_named` / `replace_model_pricing` / `pricing_snapshot`) and
  the 0.5.2 additions.

## [0.5.1] — 2026-05-12

### Added
- `ChatModel::layer_named` + `ToolRegistry::layer_named` convenience
  — sugar over `WithName::new(name, layer)` for composing external
  `tower::Layer` middleware without implementing `NamedLayer`
  manually.
- `CostMeter::replace_model_pricing(model, pricing)` — single-row
  partial pricing swap, parallel to the existing
  `replace_pricing(table)` family. Inserts when the model is
  absent.
- `CostMeter::pricing_snapshot()` — owned `PricingTable` clone for
  admin diff / external-store reconciliation flows.

## [0.5.0] — 2026-05-12

### Added
- `entelix_core::ErrorEnvelope` — the canonical typed wire shape
  produced by `Error::envelope()`, bundling `wire_code`,
  `wire_class`, `retry_after_secs`, and `provider_status` into one
  `Copy` value. Derives `serde::Serialize` for SSE / audit
  forwarding.
- `AgentEvent<S>` variants carry `tenant_id: TenantId` (multi-tenant
  scope mandatory at every emit, per invariant 11). `Failed` and
  `ToolError` carry `envelope: ErrorEnvelope`.
- `ToolApprovalEventSink::record_approved` / `record_denied` take
  `tenant_id: &TenantId` as the first argument.
- `entelix_policy::UnknownModelSink` trait + `CostMeter::with_unknown_model_sink`
  — fires on every unknown-model dispatch attempt regardless of
  `UnknownModelPolicy::{Reject, WarnOnce}`.
- `PolicyRegistry::mutate_fallback` / `mutate_tenant` — closure-based
  atomic partial updates serialised by the slot's write lock.
- `entelix_core::service::NamedLayer` trait + `WithName<L>` wrapper.
  `ChatModel::layer_names()` and `ToolRegistry::layer_names()`
  expose the composed layer stack in insertion order. Eight
  first-party `NamedLayer` impls — `policy`, `otel`, `retry`
  (cross-spine); `tool_approval`, `tool_event`, `tool_hook`,
  `tool_retry`, `tool_scope` (tool-only).

### Changed
- `Error::wire_code()` / `Error::wire_class()` removed — read the
  envelope's fields via `Error::envelope()`.
- `TenantPolicyBuilder` removed — `TenantPolicy::new().with_*(...)`
  is the construction surface.
- `ChatModel::layer<L>` and `ToolRegistry::layer<L>` require
  `L: NamedLayer`; external `tower::Layer` middleware composes via
  `WithName::new(name, inner)`.

[0.5.3]: https://github.com/junyeong-ai/entelix/releases/tag/v0.5.3
[0.5.2]: https://github.com/junyeong-ai/entelix/releases/tag/v0.5.2
[0.5.1]: https://github.com/junyeong-ai/entelix/releases/tag/v0.5.1
[0.5.0]: https://github.com/junyeong-ai/entelix/releases/tag/v0.5.0
