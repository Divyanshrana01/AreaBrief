# AreaBrief

An agent that takes one or more UK postcodes and a question, calls read-only
tools over open data, and returns a structured briefing where every figure
points to the tool call that produced it.

## What it answers
- Crime near a postcode (data.police.uk)
- Sale prices (HM Land Registry Price Paid)
- Road collisions (DfT STATS19)
- Nearest railway stations (NaPTAN) and grocery stores (Geolytix), as
  straight-line distance in metres

## How it works
FastAPI receives the request. A hand-built LangGraph loop lets the model
(DeepSeek V4.1 Flash via the Hugging Face router) choose tools, then writes a
Pydantic `Briefing`. Datasets live in Postgres, live API responses are cached
in Redis, and runs are traced in LangSmith.

## How it is evaluated
40 tasks (easy, multi-tool, messy input, tool failure, out-of-scope, refusal,
prompt injection). Gold answers come from SQL on frozen recorded responses.
The agent is compared against two baselines: one LLM call with no tools, and a
fixed call-everything pipeline.

## Results
Add the measured numbers from `evals/results/` here after the first full run.

## Run it
    cp .env.example .env
    docker compose up -d
    uv sync
    uv run pytest

## Limits
Distances are straight-line, not walking or driving routes. Data is open
government data under its own licences, not live market data.