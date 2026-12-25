"""In-memory mock database representing City General Clinic records."""

from __future__ import annotations

WARD_BEDS: dict[str, list[str]] = {
    "Pediatrics": ["P-101", "P-104"],
    "General": ["G-202"],
    "ICU": [],
}

PATIENT_ALLERGIES: dict[str, list[str]] = {
    "Asha Patel": ["penicillin"],
    "Rohan Verma": ["none on file"],
}
