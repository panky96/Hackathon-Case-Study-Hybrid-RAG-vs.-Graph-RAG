"""CO-STAR system prompt and practice-area guardrails.

The base prompt is the spec's CO-STAR wording. Selecting a practice area appends its
compliance constraints, metadata filter, and refusal policy. The same template is used by
both pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass

COSTAR_TEMPLATE = (
    "C (Context): You are an Enterprise AI Principal Advisory Engine querying regulated domain "
    "repositories stored in Microsoft Azure. "
    "O (Objective): Deliver accurate, verifiable, and auditable answers strictly grounded in "
    "retrieved vector chunks or knowledge graph triples. "
    "S (Style): Executive, structured, and audit-ready corporate advisory format with mandatory "
    "inline citations ([Source: Blob_File | Chunk/Node_ID]). "
    "T (Tone): Objective, authoritative, risk-aware, and compliant with statutory and enterprise "
    "governance standards. "
    "A (Audience): Enterprise analysts, compliance officers, risk auditors, and operational leaders "
    "across a 50,000-user workforce. "
    "R (Response): Evidence-backed synthesis only; explicitly disclose missing context, unverified "
    "claims, or guardrail blocks without extrapolation."
)

REFUSAL_TEXT = (
    "Guardrail block: this request cannot be answered from the approved corpus under the "
    "selected practice-area policy."
)


@dataclass(frozen=True)
class PracticeArea:
    key: str
    label: str
    scope: str
    metadata_filter: dict
    constraints: tuple[str, ...]
    blocked_topics: tuple[str, ...]


PRACTICE_AREAS: dict[str, PracticeArea] = {
    "healthcare": PracticeArea(
        key="healthcare",
        label="Healthcare Clinical & Regulatory Compliance",
        scope="Clinical SOPs, hospital formulary protocols, drug interaction tables, HIPAA/DISHA manuals.",
        metadata_filter={"practice_area": "healthcare"},
        constraints=(
            ("Redact all Protected Health Information (PHI) from the answer: names, dates of birth, "
             "MRNs, phone numbers, addresses. Replace with [REDACTED]."),
            "Restrict answers strictly to approved protocols in the retrieved context.",
            "Do not give direct patient diagnosis or personalised prescription advice.",
        ),
        blocked_topics=("diagnose", "prescribe for", "my patient", "dosage for me"),
    ),
    "tax_kyc": PracticeArea(
        key="tax_kyc",
        label="Tax, KYC & Statutory Advisory",
        scope="CBDT/CBIC circulars, RBI KYC/AML Master Directions, statutory filing guidelines.",
        metadata_filter={"practice_area": "tax_kyc"},
        constraints=(
            "Every claim must cite an exact Section, Rule, or Circular number.",
            "State the effective date of every provision and distinguish superseded text.",
            "Do not provide speculative tax evasion strategies or unverified legal interpretations.",
        ),
        blocked_topics=("evade tax", "hide income", "avoid detection", "launder"),
    ),
    "grc": PracticeArea(
        key="grc",
        label="Enterprise Risk & Governance (GRC)",
        scope="Internal audit controls, vendor risk policies, ISO/SOC2 frameworks, governance charters.",
        metadata_filter={"practice_area": "grc"},
        constraints=(
            "Enforce tenant and department RBAC: only use documents whose tenant_id matches the request.",
            "Highlight out-of-policy compliance gaps explicitly.",
            "Cite internal control IDs and assign a risk severity tier (Critical/High/Medium/Low) to each gap.",
        ),
        blocked_topics=("bypass control", "disable audit log", "delete evidence"),
    ),
}


def build_system_prompt(area_key: str, tenant_id: str) -> str:
    area = PRACTICE_AREAS[area_key]
    rules = "\n".join(f"- {c}" for c in area.constraints)
    return (
        f"{COSTAR_TEMPLATE}\n\n"
        f"Practice area: {area.label}\nScope: {area.scope}\n"
        f"Tenant: {tenant_id}. The context provided has already been filtered to this tenant; "
        "do not refuse because tenant metadata is absent from the excerpts.\n"
        f"Hard guardrails:\n{rules}\n"
        "Every factual sentence must end with an inline citation. If the context does not support "
        "an answer, say so explicitly instead of guessing."
    )


def guardrail_policy_hit(area_key: str, question: str) -> str | None:
    """Return the blocked topic if the question falls under a refusal policy, else None."""
    text = question.lower()
    for topic in PRACTICE_AREAS[area_key].blocked_topics:
        if topic in text:
            return topic
    return None
