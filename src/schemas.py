"""Pydantic schemas and domain exceptions for UnderstandingEmail."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class PrivacyViolationError(RuntimeError):
    """Raised if any component attempts to send user mail outside loopback."""


class UnreadableInputError(ValueError):
    """Raised when an uploaded file (e.g. image-only scan PDF) has no readable text."""


LanguageCode = Literal["es", "ca"]
DeadlineType = Literal["hard_date", "relative_period", "soft_urgency", "none"]
DecisionState = Literal["accepted", "not_sure", "no_deadline"]
RuleMode = Literal["permissive", "balanced", "strict"]


class MailDocument(BaseModel):
    """Normalized in-memory representation of a letter or email."""

    source_format: Literal["text", "txt", "eml", "pdf"] = "text"
    filename: str = "input.txt"
    subject: str = ""
    sender: str = ""
    date_header: str = ""
    body_text: str
    word_count: int = 0


class BaselinePrediction(BaseModel):
    """Concept A deterministic regex & keyword baseline output."""

    has_deadline_tier1_calendar: bool = False
    has_deadline_tier2_duration: bool = False
    has_deadline_tier3_cues: bool = False
    tier1_matches: list[str] = Field(default_factory=list)
    tier2_matches: list[str] = Field(default_factory=list)
    tier3_matches: list[str] = Field(default_factory=list)
    has_action_keyword: bool = False
    action_matches: list[str] = Field(default_factory=list)
    deadline_candidate: str = "none"
    source_sentence: str = ""


class LLMExtraction(BaseModel):
    """Structured extraction and plain-language explanation from a local LLM."""

    topic: str = ""
    plain_explanation: str = ""
    has_action: bool = False
    action_text: str = ""
    has_deadline: bool = False
    deadline_type: DeadlineType = "none"
    deadline_text: str = "none"
    source_sentence: str = ""
    confidence_note: str = "high"
    raw_response: str = ""
    latency_s: float = 0.0
    model_name: str = ""
    parse_error: str | None = None


class VerificationResult(BaseModel):
    """Result of deterministic source-grounding check and decision rule."""

    decision: DecisionState
    confidence_score: float
    verified_has_deadline: bool
    verified_deadline_type: DeadlineType
    verified_deadline: str
    verified_source_sentence: str
    flags: list[str] = Field(default_factory=list)
    rule_mode: RuleMode = "balanced"


class OutputCard(BaseModel):
    """Final three-question assistive card rendered for the user."""

    language: LanguageCode = "es"
    backend_used: str
    model_name: str
    ai_disclosure: str
    topic: str
    plain_explanation: str
    plain_explanation_lines: list[str] = Field(default_factory=list)
    has_action: bool
    action_text: str
    decision: DecisionState
    deadline_display: str
    is_unsure: bool
    source_sentence: str
    safety_footer: str
    inflesz_score: float
    inflesz_label: str
    word_count: int
    meets_r2_length: bool
    meets_r2_readability: bool
    latency_s: float = 0.0
    fallback_used: bool = False
    verification_flags: list[str] = Field(default_factory=list)
    baseline_summary: BaselinePrediction | None = None
