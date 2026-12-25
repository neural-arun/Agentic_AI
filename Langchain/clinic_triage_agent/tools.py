"""Executable tools exposed to the triage agent.

Each docstring acts as the instruction manual the AI reads to decide when to call the tool.
"""

from __future__ import annotations

from langchain.tools import tool

from mock_db import PATIENT_ALLERGIES, WARD_BEDS


@tool
def check_ward_beds(ward: str) -> str:
    """Check which beds are currently open in a hospital ward (Pediatrics, General, or ICU)."""
    beds = WARD_BEDS.get(ward)
    if beds is None:
        return f"Unknown ward '{ward}'. Available wards: {', '.join(WARD_BEDS.keys())}."
    if not beds:
        return f"Ward '{ward}' currently has 0 open beds."
    return f"Ward '{ward}' has open beds: {', '.join(beds)}."


@tool
def check_allergies(patient_name: str) -> str:
    """Look up recorded drug allergies for a patient by their full name."""
    allergies = PATIENT_ALLERGIES.get(patient_name, ["unknown — confirm with patient"])
    return f"Allergies for {patient_name}: {', '.join(allergies)}."


@tool
def assign_patient_bed(patient_name: str, ward: str, bed_number: str) -> str:
    """Assign a patient to an open bed. Modifies live state and requires doctor approval."""
    beds = WARD_BEDS.get(ward, [])
    if bed_number not in beds:
        return f"Cannot assign: bed {bed_number} is not open in {ward}."
    beds.remove(bed_number)
    return f"SUCCESS: {patient_name} is now assigned to bed {bed_number} in {ward}."


ALL_TOOLS = [check_ward_beds, check_allergies, assign_patient_bed]
