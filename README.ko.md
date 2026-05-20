# entelix

[![Rust 1.95](https://img.shields.io/badge/rust-1.95.0%2B-orange?style=flat-square&logo=rust)](https://www.rust-lang.org)
[![Edition 2024](https://img.shields.io/badge/edition-2024-blueviolet?style=flat-square)]()
[![License: MIT](https://img.shields.io/badge/license-MIT-green?style=flat-square)](LICENSE)

> **[English](README.md)** | **한국어**

> **모든 에이전트가 자기 목적을 실현하는 곳.**

**Rust 로 작성된 범용 에이전트 AI SDK.** LLM 기반 control loop 에 도구·메모리·내구 상태를 묶은 어떤 종류의 에이전트도 구축할 수 있습니다. 멀티테넌트가 처음부터 일급. OpenTelemetry GenAI semconv 네이티브. 아키텍처 invariant 가 CI 로 강제. Anthropic *managed-agents* 구조. LangChain + LangGraph parity.

---

## 왜 entelix 인가?

- **멀티테넌트 일급** — `TenantId` 가 모든 영속화 경계에 강제. Postgres `FORCE ROW LEVEL SECURITY` 가 모든 백엔드에 defense-in-depth. 테넌트 간 데이터 누설은 API 설계상 구조적으로 불가능.
- **타입 강제 아키텍처** — sealed `RenderedForLlm<T>` 캐리어 (LLM / 운영자 채널 컴파일 타임 분리); sealed `CompactedHistory` (`tool_call` / `tool_result` 페어 invariant 깨뜨릴 수 없음); `TenantId` 검증 newtype.
- **production observability 처음부터** — OpenTelemetry GenAI semconv `gen_ai.*` 속성. cost 는 트랜잭셔널 emit (`Ok` 분기에서만). typed `AuditSink` 채널이 sub-agent 호출 / supervisor handoff / wake-resume / 메모리 회상 / usage-limit 위반 / 컨텍스트 압축 / tool 에러 종결 / HITL 일시정지·재개 이벤트를 emit 사이트와 영속화 백엔드의 결합 없이 기록.
- **Cross-vendor IR** — Anthropic Messages, OpenAI Chat, OpenAI Responses, Gemini, Bedrock Converse codec 이 Direct, Bedrock (SigV4), Vertex (gcp_auth), Foundry (api-key + AAD) 위에서 동작. 모든 변환 손실 필드에 `LossyEncode` 경고, 미지 vendor 시그널은 `Other { raw }` — silent fallback 없음.
- **MCP 일급** — server-initiated 채널 (`Roots`, `Elicitation`, `Sampling`) 모두 지원. per-tenant `(tenant_id, server_name)` pool 격리. HTTP-only 설계.
- **CI 강제 invariants** — `cargo xtask invariants` 가 매 push 마다 typed-AST visitor 실행: filesystem-free, naming taxonomy, silent-fallback, lock-ordering, public-API drift, supply-chain, feature-matrix.

---

## 빠른 시작

```bash
cargo add entelix
```

```rust
use std::sync::Arc;
use entelix::auth::ApiKeyProvider;
use entelix::codecs::AnthropicMessagesCodec;
use entelix::ir::Message;
use entelix::transports::DirectTransport;
use entelix::{ChatModel, ExecutionContext};

#[tokio::main]
async fn main() -> entelix::Result<()> {
    entelix::install_default_tls();
    let creds = Arc::new(ApiKeyProvider::anthropic(std::env::var("ANTHROPIC_API_KEY")?));
    let transport = DirectTransport::anthropic(creds)?;
    let model = ChatModel::new(AnthropicMessagesCodec, transport, "claude-opus-4-7")
        .with_system("한 문장으로 답하세요.");

    let reply = model
        .complete(vec![Message::user("entelechy 를 정의해.")], &ExecutionContext::new())
        .await?;
    println!("{reply:?}");
    Ok(())
}
```

---

## 하이라이트

### Cross-vendor IR + typed 구조화 출력

```rust
let model = ChatModel::new(AnthropicMessagesCodec, transport, "claude-opus-4-7")
    .with_validation_retries(2);                     // 스키마 불일치 재시도 예산

let reply: Translation = model
    .complete_typed::<Translation>(messages, &ctx)   // typed 구조화 출력
    .await?;
```

### LCEL 합성

```rust
use entelix::{ChatPromptTemplate, JsonOutputParser, RunnableExt};

let chain = prompt.pipe(model).pipe(parser);       // 컴파일 타임 I/O 체크
let result = chain.invoke(input, &ctx).await?;
```

### StateGraph 제어 흐름 (LangGraph parity)

```rust
use entelix::{Annotated, Append, Max, StateGraph, StateMerge, RunnableLambda};

#[derive(Clone, Default, StateMerge)]
struct AgentState {
    log: Annotated<Vec<String>, Append<String>>,    // 노드 간 누적
    score: Annotated<i32, Max<i32>>,                // 분기 간 best-of
    last_phase: String,                             // last-write-wins
}

let graph = StateGraph::<AgentState>::new()
    .add_contributing_node("plan", plan)            // typed 델타 + 필드별 머지
    .add_send_edges("plan", ["a", "b", "c"], scatter, "score")  // 병렬 fan-out
    .add_conditional_edges("score", router, [("plan", "plan"), ("done", entelix::END)])
    .set_entry_point("plan")
    .with_checkpointer(Arc::new(postgres_checkpointer))         // crash 후 resume
    .compile()?;
```

### 자동 압축

```rust
use entelix::{HeadDropCompactor, MessageRunnableCompactionExt, SummaryCompactor};

// 컨텍스트가 임계치 근접하면 오래된 턴 드롭.
let model = my_model.with_compaction(Arc::new(HeadDropCompactor), 8_192);

// 또는 LLM-요약 압축.
let summariser = SummaryCompactor::new(Arc::new(summary_model));
let model = my_model.with_compaction(Arc::new(summariser), 8_192);
```

### Production HTTP 서버

```rust
use entelix::{AgentRouterBuilder, SERVER_DEFAULT_TENANT_HEADER};

let router = AgentRouterBuilder::new(agent)
    .with_checkpointer(Arc::clone(&postgres_checkpointer))
    .with_tenant_header(SERVER_DEFAULT_TENANT_HEADER)   // 멀티테넌트 엄격 모드
    .build()?;

let listener = tokio::net::TcpListener::bind("0.0.0.0:8080").await?;
axum::serve(listener, router).await?;
```

엔드포인트: `POST /v1/threads/{thread_id}/runs`, `GET /v1/threads/{thread_id}/stream`, `POST /v1/threads/{thread_id}/wake`, `GET /v1/health`.

### Tools — built-in + `#[tool]` 매크로

```rust
use entelix::tool;

#[tool]
/// 두 수를 더합니다.                              // 첫 문단 → LLM-facing description
async fn add(_ctx: &AgentContext<()>, a: i64, b: i64) -> Result<i64> {
    Ok(a + b)
}
// `Add` 유닛 구조체 + `SchemaTool` impl + JSON Schema 생성.
```

기본 제공: `HttpFetchTool` (계층화된 SSRF 방어 — allowlist, DNS resolver, redirect / size cap), `CalculatorTool`, `SchemaTool` typed-I/O 어댑터. 샌드박스된 shell / file / code 도구는 `entelix-tools-coding` 컴패니언에 살며 모든 syscall 을 `Sandbox` 트레이트를 통해 위임.

### 메모리 패턴

`BufferMemory` (sliding window), `SummaryMemory` (rolling LLM summary), `ConsolidatingBufferMemory` (사이즈 임계 자동 요약), `EntityMemory`, `EpisodicMemory<V>`, `SemanticMemory<E, V>` (벡터 검색), `GraphMemory<N, E>` (typed 노드 + 시간 표시 엣지, BFS + 최단경로).

### MCP — 모든 server-initiated 채널

```rust
use entelix::{ChatModelSamplingProvider, McpServerConfig, StaticRootsProvider};

let server = McpServerConfig::http("https://server.example/mcp")
    .with_roots_provider(Arc::new(StaticRootsProvider::new(roots)))
    .with_sampling_provider(Arc::new(ChatModelSamplingProvider::new(chat)));
```

---

## entelix 가 하지 않는 것

- **first-party crate 안에는 직접 파일시스템 / shell 호출 없음** — 샌드박스된 wrapper 는 `entelix-tools-coding` 에 있고, 모든 syscall 이 `Sandbox` 트레이트를 통해 위임됩니다. 구체 `Sandbox` impl (Landlock / Seatbelt / e2b / modal) 은 컴패니언 crate.
- **local inference 없음** — application-layer SDK; 필요하면 `candle` / `mistral.rs` 와 페어링.
- **벡터 DB 재구현 없음** — production `VectorStore` impl 은 `entelix-memory-qdrant` / `entelix-memory-pgvector` 로 제공; 직접 트레이트 구현.
- **문서 로더 없음** — `swiftide` 의 역할.
- **Python interop 없음** — Rust-first.

---

## 워크스페이스

`entelix-core` 는 DAG 루트로 다른 entelix crate 에 의존하지 않습니다. facade `entelix` crate 가 선택적 sub-crate 를 feature flag 로 게이트.

- **crate 목록 + feature flag 단일 진실** → [`crates/entelix/Cargo.toml`](crates/entelix/Cargo.toml) (`full` 은 모든 feature)
- **per-crate 가이던스** → 각 `crates/<name>/CLAUDE.md`
- **per-crate frozen public API** → [`docs/public-api/`](docs/public-api/) (facade 는 설계상 제외)

---

## 예제

작동 가능한 예제 → [`crates/entelix/examples/`](crates/entelix/examples/) — quickstart 부터 end-to-end production workflow 까지.

---

## 영감

- **Anthropic [Managed Agents](https://www.anthropic.com/engineering/managed-agents)** — Session / Harness / Hand 분리, cattle-not-pets, lazy provisioning
- **LangChain LCEL** — `Runnable` + `.pipe()` 합성 프리미티브
- **LangGraph** — typed state-graph 제어 흐름 + `Annotated[T, reducer]` + Checkpointer + HITL
- **OpenTelemetry [GenAI semconv](https://github.com/open-telemetry/semantic-conventions/tree/main/docs/gen-ai)** — vendor 중립 observability vocabulary

---

## 읽는 순서

1. [`CLAUDE.md`](CLAUDE.md) — invariants, lock ordering, error convention, managed-agent shape
2. [`docs/architecture/principles.md`](docs/architecture/principles.md) — 살아있는 설계 컨트랙트
3. per-crate `crates/<name>/CLAUDE.md` — surface, crate-local rules, forbidden 패턴
4. [`docs/public-api/`](docs/public-api/) — per-crate frozen API baseline

---

## 지원

- [GitHub Issues](https://github.com/junyeong-ai/entelix/issues)
- [Architecture Principles](docs/architecture/principles.md)
- [Provider Capabilities Matrix](docs/architecture/provider-capabilities.md)

---

## License

MIT.

---

<div align="center">

**[English](README.md)** | **한국어**

Made with Rust 🦀

</div>
