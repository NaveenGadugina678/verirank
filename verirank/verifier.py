"""Structured JSON schema and claim-level evidence self-verification gate."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from verirank.bm25 import Document
from verirank.tokenizer import bigrams, extract_numbers, tokenize


@dataclass
class ClaimAudit:
    statement: str
    cited_doc_id: str
    supported: bool
    lexical_support: float
    missing_numbers: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass
class VerificationReport:
    passed: bool
    schema_valid: bool
    grounding_score: float
    schema_errors: list[str] = field(default_factory=list)
    claim_audits: list[ClaimAudit] = field(default_factory=list)
    unsupported_count: int = 0


class SelfVerifier:
    """Validates structured JSON answers and checks every atomic claim against cited sources.

    Catches three common LLM/RAG failure modes:
    1. Malformed JSON or missing required fields (schema violation).
    2. Hallucinated citation IDs not present in retrieved context.
    3. Unsupported claims or fabricated numbers/percentages absent from the cited document.
    """

    def __init__(self, min_lexical_support: float = 0.45) -> None:
        self.min_lexical_support = min_lexical_support

    def verify_json_payload(
        self, raw_payload: str | dict[str, Any], evidence_docs: list[Document]
    ) -> VerificationReport:
        schema_errors: list[str] = []
        if isinstance(raw_payload, str):
            try:
                payload = json.loads(raw_payload)
            except json.JSONDecodeError as exc:
                return VerificationReport(
                    passed=False,
                    schema_valid=False,
                    grounding_score=0.0,
                    schema_errors=[f"Invalid JSON: {exc.msg}"],
                )
        elif isinstance(raw_payload, dict):
            payload = raw_payload
        else:
            return VerificationReport(
                passed=False,
                schema_valid=False,
                grounding_score=0.0,
                schema_errors=["Payload must be a JSON object or dict"],
            )

        # Required top-level schema validation
        for key in ("answer", "claims"):
            if key not in payload:
                schema_errors.append(f"Missing required field '{key}'")

        if "answer" in payload and (not isinstance(payload["answer"], str) or not payload["answer"].strip()):
            schema_errors.append("Field 'answer' must be a non-empty string")

        claims = payload.get("claims")
        if not isinstance(claims, list) or len(claims) == 0:
            schema_errors.append("Field 'claims' must be a non-empty list")

        if schema_errors:
            return VerificationReport(
                passed=False,
                schema_valid=False,
                grounding_score=0.0,
                schema_errors=schema_errors,
            )

        doc_map = {d.doc_id: d for d in evidence_docs}
        audits: list[ClaimAudit] = []

        for item in claims:
            if not isinstance(item, dict) or "statement" not in item or "doc_id" not in item:
                schema_errors.append("Each claim must contain 'statement' and 'doc_id'")
                continue

            stmt = str(item["statement"]).strip()
            doc_id = str(item["doc_id"]).strip()

            if doc_id not in doc_map:
                audits.append(
                    ClaimAudit(
                        statement=stmt,
                        cited_doc_id=doc_id,
                        supported=False,
                        lexical_support=0.0,
                        reason=f"Cited doc_id '{doc_id}' not found in retrieved evidence",
                    )
                )
                continue

            doc = doc_map[doc_id]
            doc_full = f"{doc.title} {doc.text}"
            stmt_toks = tokenize(stmt)
            doc_toks = tokenize(doc_full)

            stmt_set = set(stmt_toks)
            doc_set = set(doc_toks)
            unigram_overlap = len(stmt_set & doc_set) / max(len(stmt_set), 1)

            stmt_bi = bigrams(stmt_toks)
            doc_bi = bigrams(doc_toks)
            bigram_overlap = len(stmt_bi & doc_bi) / max(len(stmt_bi), 1) if stmt_bi else unigram_overlap

            lexical_support = 0.7 * unigram_overlap + 0.3 * bigram_overlap

            # Numeric consistency check: every numeric literal in claim must appear in cited source.
            stmt_nums = extract_numbers(stmt)
            doc_nums = extract_numbers(doc_full)
            missing_nums = sorted(stmt_nums - doc_nums)

            if missing_nums:
                audits.append(
                    ClaimAudit(
                        statement=stmt,
                        cited_doc_id=doc_id,
                        supported=False,
                        lexical_support=round(lexical_support, 4),
                        missing_numbers=missing_nums,
                        reason=f"Numeric mismatch: {missing_nums} not in cited source",
                    )
                )
            elif lexical_support < self.min_lexical_support:
                audits.append(
                    ClaimAudit(
                        statement=stmt,
                        cited_doc_id=doc_id,
                        supported=False,
                        lexical_support=round(lexical_support, 4),
                        reason=f"Low lexical grounding ({lexical_support:.2f} < {self.min_lexical_support:.2f})",
                    )
                )
            else:
                audits.append(
                    ClaimAudit(
                        statement=stmt,
                        cited_doc_id=doc_id,
                        supported=True,
                        lexical_support=round(lexical_support, 4),
                        reason="Verified against cited source",
                    )
                )

        if schema_errors:
            return VerificationReport(
                passed=False,
                schema_valid=False,
                grounding_score=0.0,
                schema_errors=schema_errors,
                claim_audits=audits,
                unsupported_count=sum(1 for a in audits if not a.supported),
            )

        supported_count = sum(1 for a in audits if a.supported)
        grounding_score = supported_count / max(len(audits), 1)
        unsupported_count = len(audits) - supported_count

        return VerificationReport(
            passed=(unsupported_count == 0 and len(audits) > 0),
            schema_valid=True,
            grounding_score=round(grounding_score, 4),
            claim_audits=audits,
            unsupported_count=unsupported_count,
        )
