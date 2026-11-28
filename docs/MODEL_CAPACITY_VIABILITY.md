# Model Capacity and Workflow Viability

**Status:** planning worksheet; no runtime provider selection changes

**Checked:** 2026-11-22 (Asia/Kolkata)
**Scope:** rough capacity and fit assessment for ingestion, create, update, and retrieval workflows.

## Decision Rules

- A model is a candidate only when the account can call its API endpoint. A model
  visible in a playground is not necessarily API-enabled for that account or region.
- Treat a provider dashboard, model response headers, and a small live canary as
  the source of truth. Public tables are defaults, not contractual capacity.
- Plan from the tightest of requests/minute (RPM), requests/day (RPD), input
  tokens/minute (TPM), output tokens/minute, and tokens/day (TPD). Reserve at
  least 20% of each limit for retries and user-facing work.
- “Free” means no listed token charge, not unlimited or production-grade capacity.
  Do not use a free endpoint as the only path for an approval-gated write.

## Current Application Boundary

The application uses Groq through `GenerativeAiProvider` for assistant proposals and uses a
separate sequential Gemini → NVIDIA NIM → OpenRouter → Groq card path for ingestion. It uses LlamaParse for PDF
conversion, generates Groq chunk cards during ingestion, and uses local BGE Small
embeddings plus hybrid lexical/cosine retrieval. Retrieval itself does **not** call
a hosted LLM. Any other provider below is a planning candidate and needs an adapter,
credential handling and live-provider validation before it can be selected at runtime.

The configured default models are:

- assistant/create/update text: `openai/gpt-oss-20b` on Groq;
- assistant/create/update vision: `qwen/qwen3.8-27b` on Groq;
- ingestion chunk cards: `openai/gpt-oss-20b`, then `openai/gpt-oss-120b` on Groq.

### Structured-output compatibility audit — 2026-11-28

The LangChain factory currently uses JSON mode plus local Pydantic validation. Provider-documentation
review confirms this request shape for the configured Groq and NVIDIA NIM models. Gemini documents
structured JSON through both its native API and OpenAI-compatible path, but each configured Gemini
model still needs a live canary before production rollout. OpenRouter is endpoint-specific:
`nvidia/nemotron-3.5-super-vl:free` advertises JSON Schema `response_format`, while
`nvidia/nemotron-3-ultra-550b-a55b:free` and `nvidia/nemotron-3.5-lightning:free` explicitly do
not support `response_format`; those two free variants have been removed from the defaults and
dispatcher, and configuration validation rejects them if an override attempts to reintroduce them.

This is documentation and mocked-contract verification, not live provider verification: no provider
keys were configured in the workspace, so no external model calls were made. See the detailed
[LangChain provider matrix](LANGCHAIN_MIGRATION_PLAN.md#documentation-and-local-contract-verification--2026-11-28)
for the source links and remaining live-canary gates.

## Workflow Fit

| Workflow | LLM role | Context/capacity concern | Recommended model class |
| --- | --- | --- | --- |
| Ingestion | Create short, structured cards from already extracted, bounded chunks. | Throughput and TPD dominate; never submit a whole corpus in one prompt. OCR/PDF conversion is separate. | Fast text model; Groq GPT-OSS 20B primary. A multimodal model is only needed if images/documents bypass the extraction boundary. |
| Create | Synthesize selected chunks into a proposed new note. | The existing cap is 10 selected notes and 120,000 characters of assistant context; prompt packing must remain below the endpoint input window. | Text model with structured JSON; use vision only for direct image/PDF input. |
| Update | Produce bounded, independently approvable note/section proposals. | Preserve room for the target snapshot, cited evidence, rules, and JSON output. This is write-adjacent: reliability matters more than free capacity. | Groq GPT-OSS 20B; use Groq Qwen vision model only when source evidence is visual. |
| Retrieval | Find and rank citations; optionally answer using retrieved chunks. | Retrieval capacity comes from the local database and BGE embeddings, not an LLM window. The answering step has the same 120,000-character context cap. | Local hybrid retrieval first; a text model only for the final grounded answer. |

## Provider Capacity Sheet

### Gemini Developer API

Free-tier quota is per **project and model**. The limits below are the values reported
from this project's [AI Studio rate-limit page](https://aistudio.google.com/rate-limit)
on 2026-11-22. Google evaluates RPM, input TPM, and RPD separately; RPD resets at
midnight Pacific. Re-check the dashboard before a deployment because these limits can
change with account status or model availability.

| Model available to this account | Input / output context | Free RPM | Free TPM | Free RPD | Workflow fit | Decision |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `gemini-2.5-flash` | Verify in its model card before enabling. | 5 | 250,000 | 20 | Ingestion, create, update, grounded answer. | Strong general candidate. |
| `gemini-2.5-flash-lite` | Verify in its model card before enabling. | 10 | 250,000 | 20 | High-volume chunk classification/card extraction. | Cost/capacity-oriented candidate. |
| `gemini-3-flash` | Verify in its model card before enabling. | 5 | 250,000 | 20 | Create, update, grounded answer. | Candidate; validate structured output. |
| `gemini-3.1-flash-lite` | Verify in its model card before enabling. | 15 | 250,000 | 500 | Ingestion and lightweight retrieval answers. | Best reported Gemini quota for bulk card work. |
| `gemini-3.5-flash-lite` | Verify in its model card before enabling. | 15 | 250,000 | 500 | Ingestion and lightweight retrieval answers. | Best reported Gemini quota for bulk card work. |
| `gemini-3.6-flash` | Verify in its model card before enabling. | 5 | 250,000 | 20 | Create, update, grounded answer. | Candidate; validate structured output. |
| `gemini-3.8-flash` | **1,048,576 input / 65,536 output tokens**. | 5 | 250,000 | 20 | Long selected-source synthesis; multimodal ingestion; create/update. | Best Gemini option for unusually large, bounded source sets. |
| `gemini-4-hydrogen` | Verify in its model card before enabling. | 5 | 250,000 | 20 | Evaluate only after a small quality/cost trial. | No default recommendation yet. |

Gemini model documentation: [rate-limit semantics](https://aistudio.google.com/docs/rate-limits) and [Gemini 3.8 Flash model card](https://aistudio.google.com/docs/models/gemini-3.8-flash).

### NVIDIA NIM Hosted Endpoints

NVIDIA offers free serverless endpoints for development through the Developer
Program, but does not publish a stable universal free RPM/TPM/RPD table. Therefore,
the numeric fields are intentionally **unknown until a canary records response
headers or a 429**. The catalog badge **Free Endpoint** or **Downloadable Free
Endpoint** indicates a hosted endpoint is available; it is not an unlimited quota.

| Hosted endpoint candidate | Advertised context / output | Free RPM / TPM / RPD | Workflow fit | Decision |
| --- | --- | --- | --- | --- |
| `nvidia/nemotron-3.5-super-vl-120b-a12b` | 1M-token context advertised by the model family; verify endpoint output cap. | Unknown; canary required. | Direct document/image/screenshot understanding, long-source synthesis. | Best NIM candidate for multimodal ingestion. |
| `nvidia/nemotron-3.5-lightning-30b-a3b` | Verify endpoint model card. | Unknown; canary required. | Fast text cards, summaries, simple retrieval answers. | Text-throughput candidate. |
| `nvidia/nemotron-3-ultra-550b-a55b` | 1M-token context advertised; verify endpoint cap. | Unknown; canary required. | Complex create/update reasoning. | Quality fallback, not ingestion default. |
| `deepseek-ai/deepseek-v4.1-flash` | Verify endpoint model card. | Unknown; canary required. | Multimodal ingestion and general synthesis. | Evaluate against Super VL. |
| `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | 300K-token context advertised; verify endpoint cap. | Unknown; canary required. | Audio/image/video-aware ingestion. | Use only if these modalities enter scope. |

Source: [NVIDIA API Catalog](https://build.nvidia.com/explore/discover). A NIM
endpoint should not be placed in an automated fallback chain until its observed
limits, latency, output validity, and retention/privacy terms are recorded.

### OpenRouter Free Models

For models whose ID ends in `:free`, OpenRouter currently documents **20 RPM and
50 RPD per account**. The RPD allowance becomes **1,000** after purchasing at least
$10 in credits. Failed attempts count. This quota is shared by the free-model
route, so it is unsuitable as the only provider for multi-user ingestion.

| Free model ID | Context / max output | Rate limits for rough calculation | Workflow fit | Decision |
| --- | --- | --- | --- | --- |
| `nvidia/nemotron-3.5-super-vl:free` | 1,000,000 / 131,072 tokens. | 20 RPM; 50 RPD (or 1,000 RPD after qualifying credit purchase). | Multimodal documents/screenshots and long synthesis. | Best free OpenRouter candidate. |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | Verify active endpoint before use; model family advertises 1M context. | Same shared free quota. | Complex text synthesis. | Removed: no `response_format` support. |
| `nvidia/nemotron-3.5-lightning:free` | Verify active endpoint before use. | Same shared free quota. | Fast text cards and summaries. | Removed: no `response_format` support. |
| `google/gemma-4-26b-a4b-it:free` | 262,144 / 32,768 tokens. | Same shared free quota. | General text/image tasks. | Lightweight fallback. |
| `google/gemma-4-31b-it:free` | Verify active endpoint before use. | Same shared free quota. | General text/image tasks. | Alternative fallback. |
| `openrouter/free` | Variable: router picks an eligible free model. | Same shared free quota. | Experiments only. | Do not use for deterministic approval proposals. |

The roster, exact IDs, capabilities, and contexts can change without notice. Read
the live [free-model router](https://openrouter.ai/openrouter/free) or call
[`GET /api/v1/models`](https://openrouter.ai/api/v1/models) at deployment time;
pin a named `:free` model rather than using `openrouter/free` when output behavior
must be reproducible. Limit source: [OpenRouter free models](https://openrouter.ai/collections/free-models).

### Groq Free Plan

Groq reports limits by model and organization. The configured application defaults
match its documented base Developer/free-plan values below; response headers and the
account Limits page override this worksheet. Cache hits do not count toward quota.

| Model | Context window | RPM | RPD | TPM | TPD | Workflow fit |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `openai/gpt-oss-20b` | Verify in Groq model card. | 30 | 1,000 | 8,000 | 200,000 | Current text default for ingestion cards, create, update, and grounded answers. |
| `openai/gpt-oss-120b` | Verify in Groq model card. | 30 | 1,000 | 8,000 | 200,000 | Current ingestion fallback; reserve for difficult chunks. |
| `qwen/qwen3.8-27b` | Verify in Groq model card. | 30 | 1,000 | 8,000 | 200,000 | Current vision default for visual evidence in create/update. |

Source: [Groq rate limits](https://console.groq.com/docs/rate-limits). The project
already exposes these defaults as configurable quota settings; lower them when the
account's console reports a smaller allowance.

## Rough Capacity Calculations

Use actual measurements from a representative request, including prompt and output
tokens. Do not estimate from characters alone once the API returns token counts.

```text
safe_RPM  = floor(provider_RPM * 0.80)
safe_TPM  = floor(provider_TPM * 0.80)
safe_RPD  = floor(provider_RPD * 0.80)
safe_TPD  = floor(provider_TPD * 0.80)

requests_per_minute = min(
  safe_RPM,
  floor(safe_TPM / average_request_tokens)
)

requests_per_day = min(
  safe_RPD,
  floor(safe_TPD / average_request_tokens)
)

ingested_chunks_per_day = floor(requests_per_day / calls_per_chunk)
```

For the current Groq defaults, the 80% safety budget is **24 RPM**, **800 RPD**,
**6,400 TPM**, and **160,000 TPD**. With a 500-token request, TPD is the binding
limit: roughly **320 requests/day** before allowing for retries; with one card call
per chunk, that is roughly 320 chunks/day. With a 1,000-token request, it is roughly
160 chunks/day. Recalculate per workflow because create/update prompts are much
larger than card-generation prompts.

For OpenRouter without purchased credits, reserve only **40 successful requests/day**
after the 20% buffer. That is adequate for developer canaries, not background
ingestion or a shared user workload.

## Provider Selection by Workflow

| Workflow | Primary | Acceptable fallback | Avoid |
| --- | --- | --- | --- |
| Ingestion cards | Groq GPT-OSS 20B | Groq GPT-OSS 120B; Gemini Flash-Lite after adapter/canary | OpenRouter free for scheduled bulk work. |
| Visual/document ingestion | Current LlamaParse extraction followed by Groq cards | Gemini 3.8 Flash or NIM Super VL after adapter/canary | Sending full raw corpora to a free endpoint. |
| Create and update proposals | Groq GPT-OSS 20B; Groq Qwen vision when necessary | Gemini 3.8 Flash or NIM Ultra after schema and approval tests | `openrouter/free`, because routing can change the model. |
| Retrieval | Local BGE + lexical/cosine hybrid retrieval | Hosted model only for final grounded response | Using an LLM as the retrieval index. |

## Before Enabling a New Provider

1. Record account, region, model ID, RPM, RPD, TPM, TPD, context, output cap, and
   source URL/dashboard timestamp in this file.
2. Run a canary for text, structured JSON, and (where relevant) image/PDF inputs;
   save only aggregate token/latency/error metrics, never note content or credentials.
3. Add the provider behind `GenerativeAiProvider`, preserve per-user encrypted
   credentials, and enforce bounded retries with 429-aware cooldowns.
4. Add focused tests for model selection, fallback, structured-output rejection,
   quota exhaustion, and approval safety.
5. Keep retrieval local and maintain the existing Drive revision/citation checks
   before a generated answer or proposal is shown.
