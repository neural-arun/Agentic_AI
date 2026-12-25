"""Entry point for the City General Clinic LangChain v1 capstone."""

from __future__ import annotations

from langchain.messages import HumanMessage
from langgraph.types import Command

from agent import build_agent
from config import BATCH_MAX_CONCURRENCY, DEFAULT_THREAD_ID, build_model


def demo_batch_and_stream(model) -> None:
    """Show parallel .batch() and progressive .stream() before running the agent."""
    print("\n--- 1. Parallel .batch(): Summarizing 3 waiting room notes ---")
    notes = [
        "Summarize in 10 words: 6yo child with 102F fever since morning.",
        "Summarize in 10 words: Adult with mild ankle sprain, no swelling.",
        "Summarize in 10 words: 55yo with chest tightness, sweating.",
    ]
    summaries = model.batch(notes, config={"max_concurrency": BATCH_MAX_CONCURRENCY})
    for idx, resp in enumerate(summaries, start=1):
        print(f"  Patient {idx}: {resp.content}")

    print("\n--- 2. Live .stream(): Start-of-shift reminder ---")
    for chunk in model.stream(
        "Give a calm 1-sentence start-of-shift reminder for triage nurses."
    ):
        print(chunk.text, end="", flush=True)
    print("\n")


def main() -> None:
    model = build_model()

    print("=== City General Clinic — Modular LangChain v1 Capstone ===")
    print("Model profile:", model.profile)

    demo_batch_and_stream(model)

    agent = build_agent(model)
    config = {"configurable": {"thread_id": DEFAULT_THREAD_ID}}

    prompt = (
        "Asha Patel has a 102.4F fever and needs urgent admission. "
        "Check her allergies, check Pediatrics ward beds, and assign her to the first open bed."
    )
    print(f"--- 3. Running Agent ---\nNurse: {prompt}\n")

    result = agent.invoke({"messages": [HumanMessage(content=prompt)]}, config=config)

    while "__interrupt__" in result:
        print("HITL PAUSE: The agent wants to call `assign_patient_bed`.")
        choice = input("Approve bed assignment? (approve / reject): ").strip().lower()
        if choice not in ("approve", "reject"):
            choice = "reject"
        result = agent.invoke(
            Command(resume={"decisions": [{"type": choice}]}),
            config=config,
        )

    print("\n--- 4. Final Structured Output ---")
    print(result.get("structured_response"))

    last_msg = result["messages"][-1]
    print("\n--- 5. Token Usage ---")
    print(getattr(last_msg, "usage_metadata", None))


if __name__ == "__main__":
    main()
