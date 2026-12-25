"""Structured output schemas (data contracts) for the triage system."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class TriageDecision(BaseModel):
    """Validated record returned by the triage agent for downstream EHR systems."""

    patient_name: str = Field(description="Patient's full name")
    ward: str = Field(description="Recommended hospital ward")
    assigned_bed: str | None = Field(
        default=None, description="Assigned bed ID if approved, otherwise None"
    )
    allergies: list[str] = Field(description="Recorded drug allergies")
    priority: Literal["routine", "urgent", "critical"] = Field(
        description="Triage urgency level"
    )
    summary: str = Field(description="One-sentence handoff summary for the charge nurse")
