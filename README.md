# Agentic AI

A structured, hands-on workspace for building production-ready AI agents with **LangChain v1**, **LangGraph**, **OpenAI**, and **OpenRouter**, managed with **`uv`**.

---

## Repository Structure

```text
Agentic_AI/
├── Langchain/
│   ├── 01_setup_agents_and_models.ipynb   # uv setup, create_agent, OpenAI & OpenRouter, profiles, stream & batch
│   ├── 02_tools_and_messages.ipynb        # @tool, bind_tools, manual tool loop, System/Human/AI/Tool messages
│   ├── 03_structured_output.ipynb         # Pydantic BaseModel, nested schemas, TypedDict, @dataclass, response_format
│   └── 04_middleware_and_hitl.ipynb       # SummarizationMiddleware, HumanInTheLoopMiddleware, Command resume flows
├── notes/
│   └── langchain_v1_complete_notes.md     # Comprehensive LangChain v1 engineering reference & cheat sheet
├── main.py                                # Default uv entry point
├── pyproject.toml                         # Project metadata & dependencies
├── uv.lock                                # Deterministic lockfile
├── .python-version                        # Pinned Python version (3.12)
└── .gitignore                             # Secret-hardened ignore rules (.env, keys, .venv, local DBs)
```

---

## What's Covered

### 1. [Engineering Reference (`notes/langchain_v1_complete_notes.md`)](./notes/langchain_v1_complete_notes.md)
A concise, end-to-end reference guide covering:
- **Project & Environment Setup** with `uv` and `.env`
- **Standard LLM Pipelines vs. Autonomous Agents** (ReAct architecture)
- **Agents (`create_agent`)** and tool orchestration
- **Model Integration** via `init_chat_model`, `ChatOpenAI`, and `ChatOpenRouter`
- **Streaming & Parallel Batching** (`.stream()`, `.batch()`, `max_concurrency`)
- **Tools & Message Types** (`@tool`, `bind_tools`, `SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage`)
- **Structured Outputs** (Pydantic, `TypedDict`, `@dataclass`, `include_raw=True`, `response_format`)
- **Middleware & Persistence** (`SummarizationMiddleware`, `HumanInTheLoopMiddleware`, `InMemorySaver`, `Command`)

### 2. Interactive Notebooks ([`Langchain/`](./Langchain/))
| # | Notebook | Topics |
|---|---|---|
| 01 | [Setup, Agents & Models](./Langchain/01_setup_agents_and_models.ipynb) | `create_agent`, `init_chat_model`, `ChatOpenAI`, `ChatOpenRouter`, `.profile`, `.stream()`, `.batch()` |
| 02 | [Tools & Messages](./Langchain/02_tools_and_messages.ipynb) | `@tool`, `bind_tools`, manual tool execution loop, message roles, `usage_metadata`, `tool_call_id` |
| 03 | [Structured Output](./Langchain/03_structured_output.ipynb) | Pydantic `BaseModel`, `include_raw=True`, nested schemas, `TypedDict`, `@dataclass`, `response_format` |
| 04 | [Middleware & HITL](./Langchain/04_middleware_and_hitl.ipynb) | `SummarizationMiddleware` (`messages` / `tokens` / `fraction`), `HumanInTheLoopMiddleware` (`approve` / `reject` / `edit`) |

---

## Quickstart

### 1. Clone & Sync Environment
```bash
git clone https://github.com/neural-arun/Agentic_AI.git
cd Agentic_AI
uv sync
```

### 2. Install Notebook & LangChain Dependencies
```bash
uv add langchain langchain-openai langchain-openrouter python-dotenv ipykernel
```

### 3. Configure API Keys
Create a `.env` file at the project root (automatically ignored by `.gitignore`):
```env
OPENAI_API_KEY="sk-..."
OPENROUTER_API_KEY="sk-or-..."
```

### 4. Run Scripts or Notebooks
```bash
# Run via uv without manual activation
uv run main.py

# Or activate the virtual environment for interactive work
source .venv/bin/activate
```
Open any notebook in [`Langchain/`](./Langchain/), select the `.venv` Python kernel, and run cell by cell.

---

## Security
[`.gitignore`](./.gitignore) explicitly excludes `.env`, `.env.*`, key/certificate files (`*.pem`, `*.key`), local credential configs, `.venv/`, vector stores, and SQLite databases so API keys and local artifacts stay out of Git history.
