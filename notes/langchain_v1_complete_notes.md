# LangChain v1 — Engineering Reference & Study Guide

**Companion Notebooks:** [`Langchain/`](../Langchain/) (`01_setup_agents_and_models.ipynb` through `04_middleware_and_hitl.ipynb`)

---

## Table of Contents
1. [Project & Environment Setup (`uv`)](#1-project--environment-setup-uv)
2. [Standard LLM Calls vs. Autonomous Agents](#2-standard-llm-calls-vs-autonomous-agents)
3. [Building Agents with `create_agent`](#3-building-agents-with-create_agent)
4. [Model Integration & Profiles (OpenAI & OpenRouter)](#4-model-integration--profiles-openai--openrouter)
5. [Streaming & Parallel Batching](#5-streaming--parallel-batching)
6. [Tools & the Tool Execution Loop](#6-tools--the-tool-execution-loop)
7. [Messages & Prompt Structure](#7-messages--prompt-structure)
8. [Structured Output (Pydantic, `TypedDict`, `@dataclass`)](#8-structured-output-pydantic-typeddict-dataclass)
9. [Middleware, Persistence & Human-in-the-Loop](#9-middleware-persistence--human-in-the-loop)
10. [Quick Reference & Common Pitfalls](#10-quick-reference--common-pitfalls)

---

## 1. Project & Environment Setup (`uv`)

`uv` is a fast Python project and package manager written in Rust. It manages virtual environments (`.venv/`), direct dependencies (`pyproject.toml`), and deterministic builds (`uv.lock`).

### Standard Setup Workflow
```bash
# 1. Initialize project scaffolding
uv init

# 2. Create and sync the virtual environment (.venv/)
uv sync

# 3. Install LangChain v1, OpenAI/OpenRouter integrations, dotenv, and Jupyter kernel support
uv add langchain langchain-openai langchain-openrouter python-dotenv ipykernel
```

### Managing Secrets (`.env`)
Keep provider credentials in `.env` at the project root (excluded from version control via `.gitignore`):
```env
OPENAI_API_KEY="sk-..."
OPENROUTER_API_KEY="sk-or-..."
```

Load environment variables at application startup:
```python
from dotenv import load_dotenv

load_dotenv()  # Populates os.environ from .env
```

> [!TIP]
> Execute scripts inside the project environment without manual activation using `uv run script.py`, or activate interactively with `source .venv/bin/activate`.

---

## 2. Standard LLM Calls vs. Autonomous Agents

| Characteristic | Standard LLM Pipeline | Autonomous Agent |
|---|---|---|
| **Knowledge Boundary** | Limited to training cutoff + static prompt | Dynamically retrieves live or private data via **tools** |
| **Execution Pattern** | Single pass: `Input -> Model -> Output` | Iterative **ReAct** loop: reason → act (tool) → observe → answer |
| **External Actions** | None | Executes API calls, database queries, code, or workflows |

### Agent Execution Loop (ReAct Pattern)
```mermaid
flowchart LR
    U["User Input (HumanMessage)"] --> M["Chat Model"]
    M -->|"Requests tool (tool_calls)"| T["Tool Execution (APIs, DBs, Functions)"]
    T -->|"Observation (ToolMessage)"| M
    M -->|"Sufficient context"| A["Final Response (AIMessage)"]
```

---

## 3. Building Agents with `create_agent`

In LangChain v1, `create_agent` (from `langchain.agents`) compiles a production-ready agent graph—handling the model invocation, tool execution loop, structured output parsing, and middleware hooks in a unified interface.

```python
from langchain.agents import create_agent

def get_weather(city: str) -> str:
    """Get the current weather for a given city."""
    return f"The weather in {city} is sunny."

agent = create_agent(
    model="openai:gpt-4o-mini",
    tools=[get_weather],
    system_prompt="You are a concise, helpful assistant.",
)

# Input must be a dictionary with a "messages" key
response = agent.invoke({
    "messages": [{"role": "user", "content": "What is the weather like in New York?"}]
})

print(response["messages"][-1].content)
```

### Execution Lifecycle
1. **User Input:** Added to state as a `HumanMessage`.
2. **Tool Selection:** The model inspects each tool's name, type annotations, and docstring, then emits an `AIMessage` containing `tool_calls`.
3. **Tool Execution:** LangChain runs `get_weather(city="New York")` and appends a `ToolMessage` containing the return value.
4. **Final Synthesis:** The model consumes the `ToolMessage` context and returns the final `AIMessage`.

> [!NOTE]
> `create_agent` does not accept `verbose=True`. Inspect `response["messages"]`, stream events with `.stream()`, or attach middleware/tracing for observability.

---

## 4. Model Integration & Profiles (OpenAI & OpenRouter)

LangChain v1 supports provider-agnostic initialization via `init_chat_model` as well as direct provider classes.

### Option A: Unified `init_chat_model`
```python
from langchain.chat_models import init_chat_model

# OpenAI (uses OPENAI_API_KEY)
openai_model = init_chat_model("openai:gpt-4o-mini")

# OpenRouter via native integration (uses OPENROUTER_API_KEY, requires langchain-openrouter)
openrouter_model = init_chat_model(
    "anthropic/claude-3.5-sonnet",
    model_provider="openrouter",
)
```

### Option B: Provider Classes & OpenAI-Compatible Endpoint
```python
import os
from langchain_openai import ChatOpenAI
from langchain_openrouter import ChatOpenRouter

# 1. Direct OpenAI
openai_model = ChatOpenAI(model="gpt-4o-mini")

# 2. Dedicated OpenRouter client (recommended for OpenRouter routing/headers)
openrouter_model = ChatOpenRouter(model="openai/gpt-4o-mini")

# 3. Alternative: ChatOpenAI pointed at OpenRouter's OpenAI-compatible API
openrouter_compat = ChatOpenAI(
    model="openai/gpt-4o-mini",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)
```

### Inspecting Model Capabilities (`model.profile`)
Base chat models expose `.profile` to inspect context limits and supported features (such as tool calling, structured outputs, reasoning, and multimodal inputs):
```python
print(openai_model.profile)
```

---

## 5. Streaming & Parallel Batching

### Progressive Streaming (`.stream()`)
`.invoke()` blocks until the full response completes. `.stream()` yields incremental chunks as tokens are generated—critical for responsive interactive interfaces.

```python
for chunk in openai_model.stream("Explain agentic AI architectures in 150 words."):
    print(chunk.text, end="", flush=True)
```

### Concurrent Batching (`.batch()`)
Use `.batch()` to execute independent prompts in parallel rather than sequentially, capping concurrency to respect provider rate limits:

```python
prompts = [
    "Summarize the ReAct agent pattern in two sentences.",
    "Explain structured outputs in LLMs in two sentences.",
    "What is the role of middleware in an agent loop?",
]

responses = openai_model.batch(prompts, config={"max_concurrency": 5})
for resp in responses:
    print(resp.content)
```

---

## 6. Tools & the Tool Execution Loop

A **tool** binds an executable Python function (or coroutine) to a JSON schema derived from its function name, type hints, and docstring.

### Defining and Binding Tools
```python
from langchain.tools import tool

@tool
def get_weather(location: str) -> str:
    """Get the current weather at a specific location."""
    return f"It's sunny in {location}."

model_with_tools = openai_model.bind_tools([get_weather])
ai_msg = model_with_tools.invoke("What's the weather in Boston?")
print(ai_msg.tool_calls)
# [{'name': 'get_weather', 'args': {'location': 'Boston'}, 'id': 'call_...'}]
```

`bind_tools` instructs the model *how* to request a tool call; it does **not** execute the function automatically.

### Manual Tool Execution Loop vs. `create_agent`
When invoking a tool-bound model directly, your application drives the loop:

```python
messages = [{"role": "user", "content": "What's the weather in Boston?"}]

# 1. Model proposes tool calls
ai_msg = model_with_tools.invoke(messages)
messages.append(ai_msg)

# 2. Execute each tool call and append the resulting ToolMessage
for tool_call in ai_msg.tool_calls:
    tool_msg = get_weather.invoke(tool_call)
    messages.append(tool_msg)

# 3. Return observations to the model for the final answer
final_reply = model_with_tools.invoke(messages)
print(final_reply.content)
```

In production, `create_agent(...)` manages this cycle—including multi-step tool chains and error handling—automatically.

---

## 7. Messages & Prompt Structure

Messages encapsulate conversation state across **role**, **content**, and **metadata**.

### Text Prompts vs. Message Lists
- **Text prompt** (`model.invoke("...")`): Ideal for stateless, single-turn generation.
- **Message list** (`model.invoke([SystemMessage(...), HumanMessage(...)])`): Required for system instructions, multi-turn history, and tool results.

### Core Message Classes (`from langchain.messages import ...`)

| Class | Role | Responsibility |
|---|---|---|
| `SystemMessage` | `system` | Defines persona, formatting rules, domain constraints, and reasoning expectations |
| `HumanMessage` | `user` | User prompt; accepts metadata such as `name` and `id` for multi-user tracing |
| `AIMessage` | `assistant` | Model output, optional `tool_calls`, and token accounting via `usage_metadata` |
| `ToolMessage` | `tool` | Tool execution output linked to a specific request via `tool_call_id` |

### Usage Example
```python
from langchain.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage

messages = [
    SystemMessage(content=(
        "You are a senior Python backend engineer. "
        "Provide concise, production-ready code examples and explain key trade-offs."
    )),
    HumanMessage(content="How do I design a FastAPI health check endpoint?", name="Alice", id="msg_101"),
]

response = openai_model.invoke(messages)
print(response.content)
print(response.usage_metadata)  # {'input_tokens': ..., 'output_tokens': ..., 'total_tokens': ...}
```

#### Linking `AIMessage` Tool Calls to `ToolMessage`
```python
ai_call = AIMessage(
    content="",
    tool_calls=[{"name": "get_weather", "args": {"location": "San Francisco"}, "id": "call_123"}],
)
tool_obs = ToolMessage(content="Sunny, 72F", tool_call_id="call_123")
```

---

## 8. Structured Output (Pydantic, `TypedDict`, `@dataclass`)

Structured outputs constrain the model to return data conforming to a strict schema—eliminating brittle regex/text parsing in downstream systems.

### 1. Pydantic `BaseModel` (Strict Runtime Validation & Nested Models)
```python
from pydantic import BaseModel, Field

class Actor(BaseModel):
    name: str = Field(description="Actor's full name")
    role: str = Field(description="Character role")

class MovieDetails(BaseModel):
    title: str = Field(description="Movie title")
    year: int = Field(description="Release year")
    cast: list[Actor] = Field(description="Principal cast members")
    budget: float | None = Field(default=None, description="Budget in million USD")

structured_model = openai_model.with_structured_output(MovieDetails)
movie = structured_model.invoke("Provide details about Inception.")
print(movie.title, movie.cast[0].name)
```

#### Retaining the Raw `AIMessage` (`include_raw=True`)
```python
result = openai_model.with_structured_output(MovieDetails, include_raw=True).invoke("...")
# Returns {"raw": AIMessage, "parsed": MovieDetails | None, "parsing_error": Exception | None}
```

### 2. `TypedDict` + `Annotated` (Lightweight Dictionary Output)
```python
from typing import Annotated
from typing_extensions import TypedDict

class MovieDict(TypedDict):
    title: Annotated[str, ..., "Movie title"]
    year: Annotated[int, ..., "Release year"]
```

### 3. Python `@dataclass`
```python
from dataclasses import dataclass

@dataclass
class ContactInfo:
    name: str
    email: str
    phone: str
```

### 4. Structured Output Inside `create_agent` (`response_format`)
Pass any schema directly to `create_agent(..., response_format=Schema)`. LangChain selects `ProviderStrategy` or `ToolStrategy` automatically based on `model.profile` and populates `result["structured_response"]`:

```python
from langchain.agents import create_agent

agent = create_agent(model="openai:gpt-4o-mini", response_format=ContactInfo)
result = agent.invoke({
    "messages": [{"role": "user", "content": "Extract: John Doe, john@example.com, (555) 123-4567"}]
})
print(result["structured_response"])
```

### Schema Comparison

| Schema Type | Return Type | Runtime Validation | Recommended Use Case |
|---|---|---|---|
| **Pydantic `BaseModel`** | Pydantic instance | Yes (`ValidationError`) | Production systems requiring validation, defaults, & nesting |
| **`TypedDict`** | Plain `dict` | No | Minimal overhead when passing JSON/dicts directly |
| **`@dataclass`** | Dataclass instance | No | Standard-library typed objects without Pydantic |

---

## 9. Middleware, Persistence & Human-in-the-Loop

Middleware provides composable hooks around the agent execution loop (`before_agent`, `before_model`, `wrap_model_call`, `wrap_tool_call`, `after_model`, `after_agent`)—analogous to sequential checkpoints (validation, logging, rate limiting, approval) before an action proceeds.

```mermaid
flowchart LR
    I["Input"] --> BA["before_agent / before_model"]
    BA --> M["Model Call"]
    M -->|"Tool call"| WT["wrap_tool_call (e.g. HITL Interrupt)"]
    WT --> T["Tool Execution"]
    T --> AM["after_model"]
    AM --> M
    M -->|"Final reply"| AA["after_agent -> Output"]
```

### A. `SummarizationMiddleware` (Context Compression)
Automatically summarizes older turns when a threshold is reached while preserving recent messages. Requires a checkpointer (`InMemorySaver`) and a `thread_id` in `config` for multi-turn persistence.

```python
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model="openai:gpt-4o-mini",
    tools=[],
    checkpointer=InMemorySaver(),
    middleware=[
        SummarizationMiddleware(
            model="openai:gpt-4o-mini",  # Low-cost model for generating summaries
            trigger=("messages", 10),    # Also supports ("tokens", 550) or ("fraction", 0.75)
            keep=("messages", 4),        # Also supports ("tokens", 200) or ("fraction", 0.25)
        )
    ],
)

config = {"configurable": {"thread_id": "session-1"}}
```

**Supported Trigger Modes:**
1. **`("messages", N)`** — Triggers when total stored messages reach `N`.
2. **`("tokens", N)`** — Triggers when conversation tokens reach `N`.
3. **`("fraction", f)`** — Triggers when history reaches fraction `f` (`0 < f < 1`) of the model's context window.

---

### B. `HumanInTheLoopMiddleware` (Approval Gates)
Pauses execution prior to high-stakes tool calls (e.g., outbound emails, DB mutations, financial transactions), emits `"__interrupt__"`, and resumes only after receiving a `Command(resume=...)` payload.

```python
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

@tool
def read_email_tool(email_id: str) -> str:
    """Read an email by ID."""
    return f"Email {email_id} content"

@tool
def send_email_tool(recipient: str, subject: str, body: str) -> str:
    """Send an email."""
    return f"Sent to {recipient}: {subject}"

agent = create_agent(
    model="openai:gpt-4o-mini",
    tools=[read_email_tool, send_email_tool],
    checkpointer=InMemorySaver(),
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "send_email_tool": {"allowed_decisions": ["approve", "edit", "reject"]},
                "read_email_tool": False,  # Read-only tools execute without pausing
            }
        )
    ],
)

config = {"configurable": {"thread_id": "email-session-1"}}
result = agent.invoke(
    {"messages": [{"role": "user", "content": "Send an email to wrong@test.com saying Hello"}]},
    config,
)
```

**Handling `"__interrupt__"` (`approve`, `reject`, `edit`):**
```python
if "__interrupt__" in result:
    # Approve as proposed:
    final = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)

    # Or reject with feedback:
    # final = agent.invoke(
    #     Command(resume={"decisions": [{"type": "reject", "message": "Incorrect recipient."}]}),
    #     config,
    # )

    # Or edit tool arguments prior to execution:
    # final = agent.invoke(
    #     Command(resume={"decisions": [{
    #         "type": "edit",
    #         "edited_action": {
    #             "name": "send_email_tool",
    #             "args": {"recipient": "correct@gmail.com", "subject": "Hello", "body": "Updated body"},
    #         },
    #     }]}),
    #     config,
    # )
```

---

### C. Additional Built-In Middlewares

| Middleware | Purpose |
|---|---|
| `ModelCallLimitMiddleware` | Enforces per-run and per-thread caps on LLM calls to prevent runaway loops |
| `ToolCallLimitMiddleware` | Restricts total tool invocations per run or thread |
| `ModelFallbackMiddleware` | Automatically fails over to backup models upon errors or rate limits |
| `ToolRetryMiddleware` | Retries transient tool exceptions with configurable backoff |
| `PIIMiddleware` | Detects and redacts sensitive PII before/after model calls |
| `LLMToolSelectorMiddleware` | Filters large tool catalogs per query to reduce prompt token overhead |
| `TodoListMiddleware` | Equips agents with structured task planning and progress tracking |

---

## 10. Quick Reference & Common Pitfalls

### Core Imports
```python
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain.agents.middleware import SummarizationMiddleware, HumanInTheLoopMiddleware
from langchain_openai import ChatOpenAI
from langchain_openrouter import ChatOpenRouter
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
```

### Common Pitfalls
1. **Passing a raw string to `agent.invoke(...)`:** Always pass `{"messages": [...]}`.
2. **Unsupported `verbose=True` in `create_agent`:** Removed in LangChain v1; inspect `response["messages"]` or use `.stream()`.
3. **Calling `.profile` on a structured wrapper:** `model.with_structured_output(...)` returns a `RunnableSequence`; check `.profile` on the underlying base model instead.
4. **Missing `checkpointer` or `thread_id`:** Both `SummarizationMiddleware` (multi-turn) and `HumanInTheLoopMiddleware` require `checkpointer=InMemorySaver()` and `config={"configurable": {"thread_id": "..."}}`.
