"""Agent assembly layer combining model, tools, schema, memory, and middleware."""

from __future__ import annotations

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    SummarizationMiddleware,
)
from langgraph.checkpoint.memory import InMemorySaver

from config import SUMMARY_KEEP_MESSAGES, SUMMARY_TRIGGER_MESSAGES
from schemas import TriageDecision
from tools import ALL_TOOLS

SYSTEM_PROMPT = (
    "You are the City General Clinic triage assistant. "
    "Always check open beds and patient allergies using tools before recommending or assigning a bed. "
    "Never invent bed numbers."
)


def build_agent(model):
    """Compile and return the production-structured LangChain v1 triage agent."""
    return create_agent(
        model=model,
        tools=ALL_TOOLS,
        system_prompt=SYSTEM_PROMPT,
        response_format=TriageDecision,
        checkpointer=InMemorySaver(),
        middleware=[
            SummarizationMiddleware(
                model=model,
                trigger=("messages", SUMMARY_TRIGGER_MESSAGES),
                keep=("messages", SUMMARY_KEEP_MESSAGES),
            ),
            HumanInTheLoopMiddleware(
                interrupt_on={
                    "assign_patient_bed": {
                        "allowed_decisions": ["approve", "reject"],
                    }
                }
            ),
        ],
    )
