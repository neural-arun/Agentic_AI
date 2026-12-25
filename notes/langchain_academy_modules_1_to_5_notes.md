# LangChain Academy (Modules 1–5) — Master System-Design Notes

> Compiled by 5 parallel research subagents reading every `.ipynb` file inside [`sub_notes/langchain-academy/`](../sub_notes/langchain-academy/).

---

## Module 1 — Foundations, Router, Agent & Memory

1. **`simple-graph.ipynb`**
   - **State / Reducer:** `TypedDict` with `graph_state: str` (default **override**).
   - **Topology:** `START -> node_1 -> decide_mood (conditional) -> node_2 | node_3 -> END`.
   - **Mental model:** Shared typed state flows through node functions; conditional edges route dynamically.

2. **`chain.ipynb`**
   - **State / Reducer:** `MessagesState` (`messages: Annotated[list[AnyMessage], add_messages]`).
   - **Topology:** `START -> tool_calling_llm -> END`.
   - **Key insight:** `bind_tools()` only lets the LLM emit `tool_calls` — tools are **not executed yet**.

3. **`router.ipynb`**
   - **Topology:** `START -> tool_calling_llm -> tools_condition -> tools (ToolNode) | END`; `tools -> END`.
   - **Key insight:** One-shot LLM routing. No return edge from `ToolNode` back to the LLM.

4. **`agent.ipynb`**
   - **Topology:** `START -> assistant -> tools_condition -> tools | END`; **`tools -> assistant`** (cycle!).
   - **Key insight:** Adding one edge (`tools -> assistant`) turns a router into a **ReAct autonomous loop**.

5. **`agent-memory.ipynb`**
   - **Persistence:** `MemorySaver()` compiled via `builder.compile(checkpointer=memory)` + `thread_id` in `config`.
   - **Key insight:** Zero graph changes needed to add multi-turn session memory.

6. **`deployment.ipynb`**
   - **API:** `langgraph dev` locally (`http://127.0.0.1:2024`) or LangSmith Cloud via `studio/langgraph.json`.
   - **SDK:** `client.threads.create()` + `client.runs.stream(..., stream_mode="values")`.

---

## Module 2 — State, Reducers & External Memory

1. **`state-schema.ipynb`**
   - `TypedDict` & `dataclass`: static hints only, **no runtime enforcement**.
   - `Pydantic BaseModel` + `@field_validator`: enforces types/constraints **at runtime** (`ValidationError`).

2. **`state-reducers.ipynb`**
   - Parallel writes without a reducer raise `InvalidUpdateError`.
   - `operator.add` concatenates lists (crashes with `TypeError` on `None`; use a custom reducer to coerce `None -> []`).
   - `add_messages`: supports **append**, **overwrite by `id`**, and **delete via `RemoveMessage(id=m.id)`**.

3. **`multiple-schemas.ipynb`**
   - `PrivateState` hides intermediate scratchpad keys between nodes.
   - `StateGraph(OverallState, input_schema=InputState, output_schema=OutputState)` restricts external I/O.

4. **`trim-filter-messages.ipynb`**
   - **`RemoveMessage`**: permanently deletes messages from graph state.
   - **Slicing / `trim_messages(max_tokens=100, strategy="last")`**: restricts only what the LLM sees; state stays intact.

5. **`chatbot-summarization.ipynb`**
   - `class State(MessagesState): summary: str`.
   - `should_continue`: if `len(messages) > 6`, route to `summarize_conversation`, keep last 2 messages via `RemoveMessage`, and inject `summary` as a `SystemMessage`.

6. **`chatbot-external-memory.ipynb`**
   - Swaps `MemorySaver` for `SqliteSaver` (`sqlite3.connect("state_db/example.db", check_same_thread=False)`).
   - Survives restarts; Postgres is the production equivalent.

---

## Module 3 — Streaming, HITL & Time Travel

1. **`streaming-interruption.ipynb`**
   - `stream_mode="values"` (full state) vs. `stream_mode="updates"` (per-node deltas).
   - Token streaming via `.astream_events(..., version="v2")` filtering `on_chat_model_stream`.

2. **`breakpoints.ipynb`**
   - Static pause: `builder.compile(interrupt_before=["tools"], checkpointer=MemorySaver())`.
   - Resume by passing `None` as input: `graph.stream(None, thread, stream_mode="values")`.

3. **`edit-state-human-feedback.ipynb`**
   - `graph.update_state(thread, {"messages": ...})` while paused.
   - With `as_node="human_feedback"`, the update routes as if that placeholder node produced it.

4. **`dynamic-breakpoints.ipynb`**
   - `raise NodeInterrupt(...)` inside a node based on runtime state.
   - Resuming without updating state hits the **same interrupt again** (stuck loop).

5. **`time-travel.ipynb`**
   - `get_state_history(thread)` returns snapshots newest → oldest.
   - **Replay:** pass old `to_replay.config` directly.
   - **Fork:** call `update_state(to_fork.config, ...)` to branch a new checkpoint.

---

## Module 4 — Parallelism, Subgraphs & Research Assistant

1. **`parallelization.ipynb`**
   - Fan-out/fan-in requires reducers (`operator.add`) on shared keys.
   - Different branch depths synchronize automatically before the fan-in node runs.
   - Deterministic ordering via custom `sorting_reducer` or separate temp keys.

2. **`sub-graph.ipynb`**
   - Compiled `StateGraph`s added as nodes; communicate only via overlapping keys.
   - Define narrow `output_schema` so unmodified input keys aren't re-emitted (avoiding parallel collisions).
   - `graph.get_graph(xray=1)` inspects nested subgraphs.

3. **`map-reduce.ipynb`**
   - Dynamic fan-out with `Send(target_node_name, payload_dict)` inside conditional edges.
   - Payload does **not** need to match `OverallState`; target node runs with its own local schema.

4. **`research-assistant.ipynb`** (Full STORM-style Capstone)
   - Combines `MemorySaver` + `interrupt_before=["human_feedback"]` + `Send()` map-reduce + parallel `conduct_interview` subgraphs + parallel report synthesis (`write_introduction`, `write_report`, `write_conclusion` -> `finalize_report`).

---

## Module 5 — Long-Term Memory & Store

1. **`memory_store.ipynb`**
   - Checkpointer (`MemorySaver`) = within-thread (`thread_id`).
   - Store (`BaseStore` / `InMemoryStore`) = cross-thread (`user_id`).
   - Ops: `store.put(namespace, key, value)`, `store.get(namespace, key)`, `store.search(namespace)`.

2. **`memoryschema_profile.ipynb`**
   - Single fixed-shape profile document updated at one key via **Trustcall** JSON Patch (`PatchDoc`).

3. **`memoryschema_collection.ipynb`**
   - Open-ended list of separate documents under UUID keys with `store.search()` + Trustcall `enable_inserts=True`.

4. **`memory_agent.ipynb`** (`task_mAIstro`)
   - Manages 3 namespaces: `("profile", user_id)`, `("todo", user_id)`, and `("instructions", user_id)`.
   - Single routing tool `UpdateMemory(update_type: Literal["user", "todo", "instructions"])` routes to `update_profile`, `update_todos`, or `update_instructions` and loops back to `task_mAIstro`.
