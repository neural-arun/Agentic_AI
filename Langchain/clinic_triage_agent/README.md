# City General Clinic — Modular LangChain v1 Capstone

A production-structured multi-file project combining every concept from the 5-part visual guide in [`visual_guides/langchain_mastery/`](../../visual_guides/langchain_mastery/).

- **OpenAI default:** `gpt-6-luna`
- **OpenRouter default:** `meta-llama/llama-3.3-70b-instruct:free` (free tier)

## How the Files Connect

```mermaid
flowchart LR
    M["main.py (Entry Point)"] --> C["config.py (Model & Settings)"]
    M --> A["agent.py (Agent Assembly)"]
    A --> C
    A --> S["schemas.py (TriageDecision)"]
    A --> T["tools.py (Agent Tools)"]
    T --> D["mock_db.py (Clinic Records)"]
```

## What Each File Does

| File | Job / Responsibility | Concepts Used |
|---|---|---|
| [`config.py`](./config.py) | Loads `.env`, stores settings/thresholds, and initializes the chat model (`gpt-6-luna` or free OpenRouter model). | `init_chat_model`, provider switching |
| [`schemas.py`](./schemas.py) | Defines the strict `TriageDecision` Pydantic output contract for downstream EHR systems. | Structured output (`BaseModel`, `Field`) |
| [`mock_db.py`](./mock_db.py) | Holds the in-memory clinic ward beds and patient allergies (swap for a real DB in production). | Data isolation layer |
| [`tools.py`](./tools.py) | Defines executable `@tool` functions with clear docstrings so the AI knows when to call each one. | `check_ward_beds`, `check_allergies`, `assign_patient_bed` |
| [`agent.py`](./agent.py) | Wires the model, tools, system prompt, output schema, memory, and middleware into one agent. | `create_agent`, `InMemorySaver`, `SummarizationMiddleware`, `HumanInTheLoopMiddleware` |
| [`main.py`](./main.py) | Runs the full demo: prints `model.profile`, executes `.batch()` and `.stream()`, invokes the agent, handles HITL `approve`/`reject`, and logs token usage. | `.batch()`, `.stream()`, `HumanMessage`, `Command(resume=...)`, `usage_metadata` |

## How to Run

From the repo root (with `OPENAI_API_KEY` or `OPENROUTER_API_KEY` in `.env`):

```bash
uv run python Langchain/clinic_triage_agent/main.py
```
