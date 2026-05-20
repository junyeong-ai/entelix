# CLAUDE.md — entelix

General-purpose agentic-AI SDK in Rust. Domain-shaped concerns (sandboxing, custom approvers, ambient task-locals, vendor-specific backends) land as `trait` impls or `feature` flags — never built-in opinion. Web-service-native, multi-tenant from day 1, OpenTelemetry GenAI semconv-native.

Crate-specific surfaces live in each `crates/<name>/CLAUDE.md` (loaded on demand when Claude reads files in that directory). Path-scoped style rules live in `.claude/rules/`.

## Architecture invariants — these are LAW

A PR contradicting any invariant is invalid regardless of how clean the code looks. CI enforces what is enforceable; reviewer enforces the rest.

### State

1. **Session is event SSoT** — `entelix_session::SessionGraph::events: Vec<GraphEvent>` is the only first-class data for audit. No message cache.
2. **Harness is stateless** — `Agent` holds no persistent state. Crash → `wake(thread_id)` → resume from event log + checkpoint.
3. **3-tier state separation** — *StateGraph state* (per-thread typed working memory), *SessionGraph events* (per-thread audit log), *Memory Store* (cross-thread knowledge) are orthogonal.

### Contracts

4. **Tool contract is `execute(input, ctx) → output`** — the only behavioural method on `Tool`. `metadata()` returns a fixed-shape descriptor. No back-channels.
5. **Provider IR before wire format** — every model call passes through `entelix_core::ir::ModelRequest`. Public API never returns vendor-shaped JSON.
6. **Lossy encoding emits warnings** — codec dropping information emits `ir::ModelWarning::LossyEncode`. Silent loss is a bug.

### Composition

7. **`Runnable<I, O>` is the composition contract** — anything composable implements it. `.pipe()` is the universal connector.
8. **`StateGraph<S>` is the control-flow contract** — multi-step / conditional / cyclic flows. Ad-hoc loops in user code are a smell.

### Security

9. **No filesystem, no shell** — first-party crates do NOT import `std::fs`, `std::path`, `std::process`, `tokio::fs`, `tokio::process`, `landlock`, `seatbelt`, `tree-sitter*`, `nix`. Coding-shape tools live in `entelix-tools-coding` and delegate every syscall through the operator-supplied `Sandbox` trait. Credential-storage exception is allowlisted per-crate in `cargo xtask no-fs`'s `CREDENTIAL_STORAGE_EXEMPTIONS`. Enforced by `cargo xtask no-fs`.
10. **Credentials never reach Tool input** — they live exclusively in `entelix_core::auth::CredentialProvider`; transport adds headers. `ExecutionContext` does NOT embed `CredentialProvider`. Type-checked.
11. **`Namespace::new(tenant_id)` is mandatory** — every persistence boundary requires a tenant. No constructor omits it. Cross-tenant leak is structurally impossible.

### Cost & Operations

12. **Cost is transactional** — `gen_ai.*.cost` emits only in the `Ok` branch. Streaming emits on terminal `StreamDelta::Stop` after the aggregator reconstructs the response. Mid-flight error never charges.
13. **Backend isolation tests at the persistence layer** — every `Store` / `VectorStore` / `Checkpointer` / `SessionLog` impl runs namespace-collision tests under the real backend (testcontainers). In-memory mock tests are insufficient.

### Engineering

14. **No backwards-compatibility shims** — name / type / signature changes delete the old in the same PR. No `#[deprecated]`, no `pub use OldName as NewName`, no fallback constructors. Enforced by `cargo xtask no-shims`.
15. **No silent fallback** — codecs / transports / cost meter never substitute a plausible default for a missing or unknown vendor signal. Information loss surfaces through `ModelWarning::LossyEncode` or `StopReason::Other { raw }`. Vendor-mandatory fields reject at encode time. Default-injecting (`unwrap_or(4096)`, `cache_rate.unwrap_or(input/10)`, …) is a bug regardless of how reasonable the default looks. Enforced by `cargo xtask silent-fallback` + `crates/entelix-core/tests/codec_consistency_matrix.rs`.
16. **LLM / operator channel separation** — `Display` text, source-error chains, vendor status codes, internal type identifiers, raw distance scores, and ISO-8601 timestamps never reach the model. Dynamic data flows through the sealed `LlmRenderable::for_llm → RenderedForLlm<T>` funnel; static schemas through `LlmFacingSchema::strip`. Tool outputs use default-deny exposure knobs. Operator channels (sinks, OTel, logs) keep the full diagnostic. Enforced by `crates/entelix-tools/tests/llm_context_economy.rs`.
17. **Heuristic policy externalisation** — embedded heuristics (retry / fallback / routing / recursion / probability literals) live on typed `*Policy` / `*Decision` surfaces operators override. Vendor-authoritative signals beat self-jitter (vendor `Retry-After` takes precedence over computed backoff). Probability literals (`0.X`) in dispatch paths are forbidden by `cargo xtask magic-constants`.
18. **Managed-agent lifecycle is auditable** — sub-agent dispatch, supervisor handoff, resume, memory recall, run-budget breach, auto-compaction, and operator-policy termination emit through the typed `AuditSink` channel. Methods are sync `&self` (no `.await` ceremony). Sink failures land in `tracing::warn!` and never propagate. Absent sink → silent no-op.
19. **Tool-side layer ecosystem is `D`-free** — `Tool<D = ()>` carries operator-supplied deps; the layer ecosystem consumes the `D`-free `ToolInvocation` so layers compile regardless of `D`. Every first-party layer implements `NamedLayer` with a stable `NAME`; external middleware participates via `WithName::new(name, inner)`.
20. **Validation retry budget is unified** — schema-mismatch and `OutputValidator` failures share one budget (`ChatModelConfig::validation_retries`) routed through `Error::ModelRetry { hint, attempt }`. The chat model's retry loop catches the variant and reflects the hint as a corrective `User` message. Operators don't choose between two retry paths.
21. **Compaction pair invariant is type-enforced** — `CompactedHistory`'s `ToolPair` fields are private; the only construction path is `CompactedHistory::group(events)`. External `Compactor` impls drop or pass through pairs but cannot fabricate them.
22. **Provider IR promotion criterion** — a vendor knob lands on `ModelRequest` (cross-provider IR) only when **two or more distinct first-party vendors** carry the concept natively. Single-vendor knobs live on a per-vendor `*Ext`. New IR field PRs cite the two distinct native vendors in the doc-comment.

## Lock ordering

Multi-lock acquisition order — always nest in this direction, never the reverse:

```
tenant > session > checkpoint > memory > tool_registry > orchestrator
```

**Never hold any lock across `.await` on a user-supplied future** (`Tool::execute`, `Layer::Service::call`). Drop the guard before `.await`, or scope it inside a non-async block.

## Cancellation

Every async API that may run > 100ms accepts `tokio_util::sync::CancellationToken` (re-exported as `entelix_core::cancellation::CancellationToken`). Long loops poll `ctx.is_cancelled()`. Deadlines are `ExecutionContext::deadline()`; sub-agents inherit automatically.

## Error conventions

- **Module-internal errors** are typed enums (`CodecError`, `GraphError`, …).
- **Public crate API** surfaces `entelix_core::Error`. Never expose `anyhow::Error` from public.
- `Error` is `#[non_exhaustive]` with `Debug + Display + Send + Sync + 'static`. `Result<T> = std::result::Result<T, Error>`.
- Full variant taxonomy + helpers → `crates/entelix-core/CLAUDE.md`.
- Integrators surfacing errors over a wire envelope key off `Error::envelope() -> ErrorEnvelope` — the single canonical inspector (`wire_code`, `wire_class`, `retry_after_secs`, `provider_status`). Never parse the `Display` string.

## Naming

Full taxonomy in `.claude/rules/naming.md` (path-scoped to `**/*.rs`). Type suffixes (`*Codec`, `*Transport`, `*Provider`, …), the `Runnable<Verb>` composition prefix, builder verb-prefix exception (`with_*` / `add_*` / `set_*` / `register`), and the ctx-first / ctx-last parameter-ordering split all live there. Forbidden suffixes (`*Engine`, `*Wrapper`, `*Handler`, `*Helper`, `*Util`) and `get_*` accessors are reviewer-rejected. `cargo xtask naming` enforces a subset.

## Anthropic managed-agent shape — non-negotiable

This SDK mirrors [Anthropic's managed-agents pattern](https://www.anthropic.com/engineering/managed-agents):

- **Session** = `SessionGraph` (event log, externally stored)
- **Harness** = `Agent` + codecs (stateless brain, replaceable)
- **Hand** = `Tool` trait (sandbox-agnostic, single `execute` interface)
- **Brain passes hand** — `Subagent::builder` narrows the parent `ToolRegistry` (`restrict_to` / `filter`); the narrowed view shares the parent's layer factory. A `Subagent` *never* constructs a fresh `ToolRegistry::new()`. Enforced by `cargo xtask managed-shape`.
- **Lazy provisioning** — MCP / cloud connections opened on tool call.
- **Wake / resume** — first-class.

Reject feature proposals that blur these boundaries: harness caching session state, tool inputs touching credentials, sub-agent paths that bypass the parent registry's layer stack.

## Workspace layout

DAG root: `entelix-core` (depends on no other entelix crate). Adding any `entelix-*` to its `Cargo.toml` breaks the workspace — wire the dependency the other way around.

Key references:

- Architecture principles → `docs/architecture/principles.md`
- Feature flags → facade `crates/entelix/Cargo.toml` is the **single source of truth**; `full` aggregates everything
- Public-API baselines → `docs/public-api/<crate>.txt`

## Commands

```bash
cargo xtask gates                       # local — fmt + clippy + test + AST invariants
cargo xtask gates-ci                    # CI — adds --all-features/--all-targets, doc -D warnings, public-api drift, feature-matrix, supply-chain
cargo xtask invariants                  # AST invariants only — subcommands listed in `cargo xtask --help`
cargo xtask freeze-public-api [<crate>] # refreeze baselines after a deliberate API change
cargo test --workspace --all-features -- --ignored   # live integration (requires API keys)
```

`gates-ci` is the merge gate. PR cannot merge with a red `gates-ci` run. Iterating? Use per-crate targets (`cargo test -p <crate> --lib <module>`) and reach for `gates` only at slice boundaries.
