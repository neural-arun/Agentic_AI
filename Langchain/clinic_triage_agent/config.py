"""Configuration and model initialization.

Uses `gpt-6-luna` for OpenAI and a free model from OpenRouter when falling back.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

OPENAI_MODEL = "openai:gpt-6-luna"
OPENROUTER_FREE_MODEL = "meta-llama/llama-3.3-70b-instruct:free"

DEFAULT_THREAD_ID = "clinic-shift-001"
SUMMARY_TRIGGER_MESSAGES = 8
SUMMARY_KEEP_MESSAGES = 4
BATCH_MAX_CONCURRENCY = 3


def build_model():
    """Return a provider-agnostic LangChain chat model from .env keys."""
    if os.getenv("OPENAI_API_KEY"):
        return init_chat_model(OPENAI_MODEL)
    if os.getenv("OPENROUTER_API_KEY"):
        return init_chat_model(OPENROUTER_FREE_MODEL, model_provider="openrouter")
    raise RuntimeError(
        "Missing API key. Set OPENAI_API_KEY or OPENROUTER_API_KEY in your .env file."
    )
