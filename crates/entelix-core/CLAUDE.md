# entelix-core

DAG root. Depends on **no** other entelix crate. Adding any `entelix-*` to `Cargo.toml` here breaks the workspace.

## Surface

- **`ir::`** — provider-neutral payloads (`ModelRequest`, `ModelResponse`, `Message`, `ContentPart`, `ToolUse`, `ToolResult`, `StopReason`, `ModelWarning`, `ProviderExtensions`, `ProviderEchoSnapshot`). `ModelRequest::continue_turn(prior_response, next_message)` advances to the next conversational turn.
- **`codecs::`** — `Codec` trait + one impl per vendor wire format (Anthropic Messages, OpenAI Chat, OpenAI Responses, Gemini, Bedrock Converse). Stateless; `encode` total, `decode` panic-free.
- **`transports::`** — `Transport` trait + `DirectTransport`. Cloud-routed transports live in `entelix-cloud`.
- **`tools::`** — `Tool<D = ()>` trait, `ToolRegistry<D = ()>`, `ToolMetadata`, `ToolEffect`, `RetryHint`. In-crate layers: `RetryToolLayer` (`"tool_retry"`), `ScopedToolLayer` (`"tool_scope"`), `ToolErrorPolicyLayer` (`"tool_error_policy"` — escalates kinds in `ToolErrorPolicy::terminate_on` to `Error::ToolErrorTerminal`). `D` is operator-supplied typed deps; the layer ecosystem consumes the `D`-free `ToolInvocation` (invariant 19).
- **`tools::progress::`** — `ToolProgressSink` + `CurrentToolInvocation` + `ToolProgress`. Tools emit phase transitions via `ctx.record_phase(...)`. Fire-and-forget per invariant 18.
- **`auth::`** — `CredentialProvider` + `ApiKeyProvider`, `BearerProvider`, `Cached*`, `Chained*`. Tokens never leave this module via context (invariant 10).
- **`service::`** — `tower::Service` spine: `ModelInvocation`, `ToolInvocation`, `StreamingModelInvocation`. `NamedLayer` trait required on every composed layer; `WithName::new(name, inner)` wraps external `tower::Layer` middleware. `*::layer_names()` surfaces the stack for boot-time diagnostics.
- **`context::ExecutionContext`** — request-scope carrier (`cancellation`, `deadline`, `thread_id`, `tenant_id`, `run_id`, `parent_run_id`, `idempotency_key`, `run_budget`, `audit_sink`, `tool_progress_sink`, type-keyed `extensions`).
- **`agent_context::AgentContext<D>`** — wraps `ExecutionContext` + typed operator deps `D` (default `()`). Threads through to leaf `Tool::execute`.
- **`extensions::Extensions`** — type-keyed `Arc<HashMap<TypeId, …>>`, copy-on-write. Mirrors `http::Extensions`. **Never stash credentials here** (invariant 10).
- **`chat::ChatModel`** — `complete` (text), `complete_full`, `complete_typed::<O>` (typed structured output via `LlmFacingSchema::strip`), `complete_typed_validated::<O>(., validator)`. `with_validation_retries(n)` enables the unified retry loop through `Error::ModelRetry` (invariant 20). `layer<L: NamedLayer>(layer)` composes onto both one-shot and streaming spines.
- **`output_validator::OutputValidator<O>`** — `Fn(&O) -> Result<()>` blanket impl. Returning `Err(Error::ModelRetry { hint, .. })` routes through the chat model retry loop.
- **`overrides::`** — `RunOverrides` (loop-level: `model` / `system_prompt` / `max_iterations`) and `RequestOverrides` (request-level: `temperature` / `top_p` / `top_k` / `max_tokens` / `stop_sequences` / `reasoning_effort` / `tool_choice` / `response_format` / `parallel_tool_calls`). Flow through `ExecutionContext::add_extension`.
- **`interruption::`** — `InterruptionKind::{Custom, ApprovalPending { tool_use_id }, ScheduledPause { phase, node }}`. `interrupt(payload)` / `interrupt_with(kind, payload)` raise `Error::Interrupted`.
- **`time::Clock`** — `SystemClock` delegates to `tokio::time::Instant`. DAG-root so rate limiters, retry backoff, TTL pruning all share one time abstraction without depending on `entelix-policy`.
- **`run_budget::RunBudget`** — axis caps (requests, input/output/total tokens, tool_calls, USD cost). `UsageLimitBreach` typed enum carries axis + magnitude. Sub-agent fan-out shares `Arc<RunBudgetState>`.
- **`tokens::`** — `TokenCounter` trait + `ByteCountTokenCounter` (conservative over-count fallback) + `TokenCounterRegistry` + `Resolution { Matched, Fallback }`. Registry routes `(provider, model)` via longest-prefix; `Resolution` lets production paths branch on miss instead of silently absorbing (invariant 15).
- **`error::Error`** — top-level public API. `ProviderErrorKind { Network, Tls, Dns, Http(u16) }` so retry classifiers branch on a typed signal, not a `status: 0` sentinel. `Error::provider_http(status, …)` coerces statuses outside `400..=599` to `ProviderErrorKind::Network` (invariant 15). `Error::envelope() -> ErrorEnvelope` is the single canonical wire-shape inspector (`wire_code`, `wire_class`, `retry_after_secs`, `provider_status`). `Error::ToolErrorTerminal { kind, tool_name, source }` is the operator-policy termination variant (raised by `ToolErrorPolicyLayer`); `envelope()` delegates to source so wire identity reflects the underlying category.

## Crate-local rules

- New codec / transport / tool: implement the trait, add the `*Codec` / `*Transport` / `*Tool` suffix, do not add a method to the trait — extend metadata or add a sibling trait instead.
- New IR field: bump `ProviderExtensions` for vendor-specific knobs; only add to `ModelRequest`/`Response` itself if every codec carries it natively (invariant 22).
- Lossy codec encoding emits `ModelWarning::LossyEncode`. Silent drop fails review (invariant 6).

## Forbidden

- `std::fs`, `std::process`, `tokio::fs`, `tokio::process`, `landlock`, `seatbelt` (invariant 9).
- Embedding `CredentialProvider` in `ExecutionContext` (invariant 10).
- Returning `anyhow::Error` from public API.
- Trait methods returning vendor-shaped JSON (invariant 5).
