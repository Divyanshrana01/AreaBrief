# Decisions

Newest changes go in the table they belong to, with the date.

## Decided

| Date | Decision | Reason |
|---|---|---|
| 2026-12-14 | LangGraph, hand-built `StateGraph`, no prebuilt agent | Owner's choice. Keeps the loop explicit and explainable. |
| 2026-12-14 | Baselines use the same framework (fixed-edge graph) | The only difference between systems is the graph topology. |
| 2026-12-14 | LLM is `openai/gpt-oss-120b` on Groq, client `ChatGroq` from `langchain-groq` | Owner's choice. Replaces DeepSeek V4.1 Flash on the Hugging Face router, which returned 402 (no prepaid credits). |
| 2026-12-14 | Pin the exact model string and provider, and write both into every `evals/results/*.json` | Hosted models change. |
| 2026-12-14 | Postgres over DuckDB. Redis for runtime cache only. CI uses committed JSON fixtures | Planned stack. |
| 2026-12-14 | Sale prices match on postcode sector (for example `CH1 2`), not radius | Price Paid has no coordinates. Geocoding millions of rows is not worth it for v1. |
| 2026-12-14 | Docker Postgres on host port 5433, Redis on 6380, both bound to `127.0.0.1` | A local Postgres and Redis already use 5432 and 6379. |
| 2026-12-14 | Dependencies managed with `uv` | Planned stack. |
| 2026-12-14 | No AI co-author lines in commits. Nothing is pushed without the owner's permission | Owner's rule. |
| 2026-12-14 | LLM temperature 0, set in `src/areabrief/llm.py` | Keeps eval runs as repeatable as a hosted model allows. |

## Open

| Decide at | Question |
|---|---|
| Before first push | Which branch or environment counts as staging |
| Step 0 | Remove unused packages: `langchain-openai`, `langchain-huggingface`, `huggingface-hub`, `accelerate` |
| Step 4 | Sale prices window and property type filters |
| Step 5 | Collision years to load (default: last 5 published years) |
| Step 8 | Crime time window (3, 6 or 12 months) |
| Step 12 | Max agent steps. Start at 8, tune from eval data, record the final value and why |
| Before first v2 run | v2 thresholds, set by the owner: success gain, cost ceiling, p95 latency ceiling |

## Notes

- Step 1 (2026-12-14): `scripts/smoke_llm.py` passed 3 of 3 runs on Groq with two sequential tool calls and no malformed calls.
- Reasoning: Groq returned `reasoning_content` on both tool-call turns and not on the final turn. `langchain-groq` 1.2.1 does not send it back on later turns; only content and tool calls are resent.
