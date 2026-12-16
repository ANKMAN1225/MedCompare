from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .retrieval import EvaluationDataError

VALID_VERDICTS = frozenset({"supported", "unsupported", "contradicted"})


@dataclass(frozen=True)
class FaithfulnessClaim:
    text: str
    verdict: str
    evidence_chunk_ids: tuple[str, ...]


@dataclass(frozen=True)
class FaithfulnessCase:
    """A generated answer whose factual claims were reviewed against evidence."""

    case_id: str
    claims: tuple[FaithfulnessClaim, ...]


def load_faithfulness_cases(path: Path | str) -> list[FaithfulnessCase]:
    """Load reviewed answer claims from JSONL; verdicts must be manually assigned."""
    cases: list[FaithfulnessCase] = []
    seen_ids: set[str] = set()
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise EvaluationDataError(f"{source}:{line_number} is not valid JSON.") from error
            if not isinstance(item, dict):
                raise EvaluationDataError(f"{source}:{line_number} must be an object.")
            case_id = item.get("case_id")
            raw_claims = item.get("claims")
            if not isinstance(case_id, str) or not case_id or case_id in seen_ids:
                raise EvaluationDataError(f"{source}:{line_number} needs a unique case_id.")
            if not isinstance(raw_claims, list) or not raw_claims:
                raise EvaluationDataError(f"{source}:{line_number} needs a non-empty claims list.")

            claims: list[FaithfulnessClaim] = []
            for claim in raw_claims:
                if not isinstance(claim, dict):
                    raise EvaluationDataError(f"{source}:{line_number} contains an invalid claim.")
                text = claim.get("text")
                verdict = claim.get("verdict")
                evidence = claim.get("evidence_chunk_ids", [])
                if not isinstance(text, str) or not text or verdict not in VALID_VERDICTS:
                    raise EvaluationDataError(f"{source}:{line_number} contains an invalid claim verdict.")
                if not isinstance(evidence, list) or not all(isinstance(value, str) for value in evidence):
                    raise EvaluationDataError(f"{source}:{line_number} has invalid evidence_chunk_ids.")
                if verdict == "supported" and not evidence:
                    raise EvaluationDataError("Supported claims must cite at least one evidence chunk.")
                claims.append(FaithfulnessClaim(text, verdict, tuple(evidence)))
            seen_ids.add(case_id)
            cases.append(FaithfulnessCase(case_id, tuple(claims)))
    if not cases:
        raise EvaluationDataError(f"{source} does not contain any faithfulness cases.")
    return cases


def evaluate_faithfulness(cases: Sequence[FaithfulnessCase]) -> dict[str, Any]:
    """Report answer-claim attribution rates from reviewed claim verdicts."""
    if not cases:
        raise ValueError("At least one faithfulness case is required.")
    counts = {verdict: 0 for verdict in VALID_VERDICTS}
    per_case: list[dict[str, Any]] = []
    for case in cases:
        case_counts = {verdict: 0 for verdict in VALID_VERDICTS}
        for claim in case.claims:
            counts[claim.verdict] += 1
            case_counts[claim.verdict] += 1
        total = len(case.claims)
        per_case.append(
            {
                "case_id": case.case_id,
                "claim_count": total,
                "faithfulness": case_counts["supported"] / total,
                "unsupported_rate": case_counts["unsupported"] / total,
                "contradiction_rate": case_counts["contradicted"] / total,
            }
        )

    total_claims = sum(counts.values())
    return {
        "case_count": len(cases),
        "claim_count": total_claims,
        "faithfulness": counts["supported"] / total_claims,
        "unsupported_rate": counts["unsupported"] / total_claims,
        "contradiction_rate": counts["contradicted"] / total_claims,
        "verdict_counts": counts,
        "per_case": per_case,
    }


def validate_evidence_chunk_ids(
    cases: Sequence[FaithfulnessCase], available_chunk_ids: Iterable[str]
) -> None:
    """Ensure evidence citations refer to chunks in the evaluated US corpus."""
    available = set(available_chunk_ids)
    missing_by_case: dict[str, list[str]] = {}
    for case in cases:
        missing = sorted(
            {
                chunk_id
                for claim in case.claims
                for chunk_id in claim.evidence_chunk_ids
                if chunk_id not in available
            }
        )
        if missing:
            missing_by_case[case.case_id] = missing
    if missing_by_case:
        details = "; ".join(
            f"{case_id}: {', '.join(chunk_ids)}"
            for case_id, chunk_ids in missing_by_case.items()
        )
        raise EvaluationDataError("Evidence chunk IDs are absent from the US corpus: " + details)


FAITHFULNESS_JUDGE_PROMPT = """You are a clinical faithfulness auditor.
Given the retrieved FDA label excerpts and a generated answer, extract every factual medical claim from the answer and judge whether it is:
- "supported": directly supported by one or more retrieved excerpts (cite their chunk_ids).
- "unsupported": not mentioned in the retrieved excerpts.
- "contradicted": conflicts with the retrieved excerpts.

Return ONLY valid JSON with this schema:
{{
  "claims": [
    {{
      "text": "<factual claim from answer>",
      "verdict": "supported" | "unsupported" | "contradicted",
      "evidence_chunk_ids": ["<chunk_id>"]
    }}
  ]
}}

Retrieved Excerpts:
{evidence}

Generated Answer:
{answer}
"""


def judge_answer_faithfulness(
    case_id: str,
    answer: str,
    sources: Sequence[dict[str, Any]],
    llm_client: Any,
) -> tuple[FaithfulnessCase, dict[str, bool]]:
    """Use an LLM judge to decompose an answer into claims and verify against sources."""
    evidence_block = "\n\n".join(
        f"[{s.get('chunk_id', 'unknown')}] ({s.get('section', '')}): {s.get('text', '')}"
        for s in sources
    ) or "No excerpts retrieved."

    prompt = FAITHFULNESS_JUDGE_PROMPT.format(evidence=evidence_block, answer=answer)
    raw = llm_client.generate(
        prompt,
        temperature=0.0,
        response_mime_type="application/json",
        min_chars=10,
    )
    # Strip optional markdown code fences if a model ignores mime type
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

    parsed = json.loads(cleaned)
    raw_claims = parsed.get("claims", [])
    if not isinstance(raw_claims, list) or not raw_claims:
        raise EvaluationDataError(f"Judge returned no claims for case '{case_id}'.")

    valid_source_ids = {str(s.get("chunk_id", "")) for s in sources}
    claims: list[FaithfulnessClaim] = []
    for item in raw_claims:
        text = str(item.get("text", "")).strip()
        verdict = str(item.get("verdict", "unsupported")).strip().lower()
        if verdict not in VALID_VERDICTS:
            verdict = "unsupported"
        chunk_ids = tuple(
            str(cid) for cid in item.get("evidence_chunk_ids", [])
            if str(cid) in valid_source_ids
        )
        if verdict == "supported" and not chunk_ids:
            verdict = "unsupported"
        if text:
            claims.append(FaithfulnessClaim(text=text, verdict=verdict, evidence_chunk_ids=chunk_ids))

    if not claims:
        raise EvaluationDataError(f"Judge produced zero valid claims for case '{case_id}'.")

    guardrail_checks = {
        "has_safety_note": "doctor or pharmacist" in answer.lower(),
        "no_leaked_chunk_ids": "chunk_id:" not in answer.lower(),
    }
    return FaithfulnessCase(case_id=case_id, claims=tuple(claims)), guardrail_checks
