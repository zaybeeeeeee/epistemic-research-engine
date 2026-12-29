"""Model-agnostic AuditClient Protocol, live GeminiAuditClient, and offline ReplayAuditClient."""

from __future__ import annotations

import os
import re
import time
from collections.abc import Mapping
from typing import Any, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

from epistemic_engine.schemas import (
    BatchWitnessEntailmentAudit,
    EpistemicAuditV3,
    WitnessEntailmentItem,
)

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"

_SchemaT = TypeVar("_SchemaT", bound=BaseModel)


@runtime_checkable
class AuditClient(Protocol):
    """Model-agnostic contract for Stage 4 (Main Audit) and Stage 6 (Blind Entailment)."""

    def run_main_audit(
        self,
        user_payload: str,
        system_prompt: str,
    ) -> EpistemicAuditV3: ...

    def run_stage_b_entailment(
        self,
        entailment_payload: str,
        system_prompt: str,
    ) -> BatchWitnessEntailmentAudit: ...


class GeminiAuditClient:
    """Live Google Gemini provider using google-genai for explicit manual CLI audits."""

    def __init__(
        self,
        api_key: str | None = None,
        model_id: str = DEFAULT_GEMINI_MODEL,
        max_retries: int = 3,
        retry_delay_s: float = 10.0,
    ) -> None:
        resolved_key = (api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")).strip()
        if not resolved_key or resolved_key == "your_ai_studio_free_tier_key":
            raise ValueError(
                "GEMINI_API_KEY is required for live GeminiAuditClient runs. "
                "Set it in your environment or local .env file."
            )

        from google import genai  # Lazy import keeps offline imports fast & decoupled

        self.model_id = model_id
        self.max_retries = max(1, max_retries)
        self.retry_delay_s = retry_delay_s
        self._client = genai.Client(api_key=resolved_key)

    def _generate_structured(
        self,
        contents: str,
        system_prompt: str,
        schema_cls: type[_SchemaT],
    ) -> _SchemaT:
        from google.genai import types

        for attempt in range(self.max_retries):
            try:
                response = self._client.models.generate_content(
                    model=self.model_id,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        response_mime_type="application/json",
                        response_schema=schema_cls,
                        temperature=0.0,
                    ),
                )
                if response.parsed is not None:
                    return schema_cls.model_validate(response.parsed)
                if response.text:
                    return schema_cls.model_validate_json(response.text)
                raise RuntimeError("Empty structured response returned by Gemini API.")
            except Exception as exc:
                if "429" in str(exc) or attempt == self.max_retries - 1:
                    raise
                time.sleep(self.retry_delay_s * (attempt + 1))

        raise RuntimeError("Exhausted Gemini structured generation retries.")

    def run_main_audit(
        self,
        user_payload: str,
        system_prompt: str,
    ) -> EpistemicAuditV3:
        return self._generate_structured(user_payload, system_prompt, EpistemicAuditV3)

    def run_stage_b_entailment(
        self,
        entailment_payload: str,
        system_prompt: str,
    ) -> BatchWitnessEntailmentAudit:
        return self._generate_structured(
            entailment_payload,
            system_prompt,
            BatchWitnessEntailmentAudit,
        )


class ReplayAuditClient:
    """Deterministic 0-API offline AuditClient for full 8-stage pipeline replay tests."""

    def __init__(
        self,
        audits_by_query: Mapping[str, EpistemicAuditV3 | dict[str, Any]],
        entailments_by_query: Mapping[
            str,
            BatchWitnessEntailmentAudit | dict[str, Any] | list[WitnessEntailmentItem | dict[str, Any]],
        ]
        | None = None,
    ) -> None:
        self._audits: dict[str, EpistemicAuditV3] = {
            q: (
                val
                if isinstance(val, EpistemicAuditV3)
                else EpistemicAuditV3.model_validate(val)
            )
            for q, val in audits_by_query.items()
        }
        self._entailments: dict[str, BatchWitnessEntailmentAudit] = {}
        for q, raw in (entailments_by_query or {}).items():
            if isinstance(raw, BatchWitnessEntailmentAudit):
                self._entailments[q] = raw
            elif isinstance(raw, list):
                self._entailments[q] = BatchWitnessEntailmentAudit.model_validate({"verdicts": raw})
            else:
                self._entailments[q] = BatchWitnessEntailmentAudit.model_validate(raw)

        self._active_query: str | None = None
        self.stage4_calls: int = 0
        self.stage6_calls: int = 0
        self.stage4_payloads: list[str] = []
        self.stage6_payloads: list[str] = []

    @staticmethod
    def _extract_query(user_payload: str) -> str:
        marker = "QUERY TO AUDIT:\n"
        if marker in user_payload:
            return user_payload.split(marker, 1)[1].strip()
        return user_payload.strip()

    def run_main_audit(
        self,
        user_payload: str,
        system_prompt: str,
    ) -> EpistemicAuditV3:
        _ = system_prompt
        self.stage4_calls += 1
        self.stage4_payloads.append(user_payload)
        query = self._extract_query(user_payload)
        if query not in self._audits:
            raise KeyError(f"ReplayAuditClient has no registered Stage 4 audit for query: {query!r}")
        self._active_query = query
        return self._audits[query].model_copy(deep=True)

    def run_stage_b_entailment(
        self,
        entailment_payload: str,
        system_prompt: str,
    ) -> BatchWitnessEntailmentAudit:
        _ = system_prompt
        self.stage6_calls += 1
        self.stage6_payloads.append(entailment_payload)

        if self._active_query is None or self._active_query not in self._entailments:
            raise KeyError(
                f"ReplayAuditClient has no registered Stage B entailment for query: {self._active_query!r}"
            )

        requested_ids = re.findall(r"(?m)^ID:\s*(\S+)\s*$", entailment_payload)
        registered = self._entailments[self._active_query]
        verdict_map = {v.witness_id: v for v in registered.verdicts}

        missing = [wid for wid in requested_ids if wid not in verdict_map]
        if missing:
            raise KeyError(f"ReplayAuditClient missing Stage B verdicts for witness IDs: {missing}")

        ordered_verdicts = [verdict_map[wid].model_copy(deep=True) for wid in requested_ids]
        return BatchWitnessEntailmentAudit(verdicts=ordered_verdicts)
