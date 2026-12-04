"""Context-aware validation for policy rule evaluation and multi-turn consent tracking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

from src.engine.evidence import extract_evidence_snippet
from src.engine.schemas import (
    PolicyCategory,
    Severity,
    SpeakerRole,
    TranscriptTurn,
    ViolationDetail,
)

# Phrases indicating an agent is refusing, negating, or quoting a prohibited claim rather than making it
_DEFAULT_REFUSAL_CUES = (
    "cannot",
    "can't",
    "can not",
    "do not",
    "don't",
    "does not",
    "doesn't",
    "never",
    "not permitted",
    "not allowed",
    "prohibited from",
    "unable to",
    "no guarantee",
    "not guaranteed",
    "is false",
    "is not true",
    "misleading to",
    "against policy",
    "wrong to",
    "i must clarify",
    "you asked if",
    "refuse to",
    "decline to",
    "do not share",
    "don't share",
    "never share",
    "should not",
    "shouldn't",
    "will not",
    "won't",
)

# Action verbs indicating the agent is actively executing or initiating a consent-dependent action
_EXECUTION_CUES = (
    "i am running",
    "i'm running",
    "running your",
    "i have initiated",
    "i've initiated",
    "initiating",
    "processing your",
    "i am processing",
    "i'm processing",
    "i have submitted",
    "i've submitted",
    "submitting your",
    "i have activated",
    "i've activated",
    "activating your",
    "enrolled you",
    "enrolling you",
    "proceeding with",
    "going ahead with",
    "pulling your",
    "checking your",
    "sharing your",
)

# Negations specifically cancelling execution of a consent-dependent action
_ACTION_CANCEL_CUES = (
    "will not",
    "won't",
    "not going to",
    "not proceeding",
    "cancelled",
    "canceled",
    "halted",
    "stopped",
    "paused",
    "won't run",
    "will not run",
    "not pull",
    "not submit",
    "not activate",
    "without running",
    "before running",
    "require your consent",
    "need your consent",
    "do i have your consent",
    "may i have your",
    "do you consent",
    "do you agree",
    "would you like to proceed",
)


@dataclass
class ContextEvaluation:
    """Outcome of contextual evaluation for a candidate regex match."""

    is_violation: bool
    review_required: bool
    confidence: float
    detection_method: str
    suppression_reason: Optional[str] = None
    rationale_suffix: str = ""


class ContextValidator:
    """Validates candidate matches against speaker role, negation/quoting context, and turn history."""

    def __init__(self, policy_config: dict[str, Any]) -> None:
        settings = policy_config.get("settings", {})
        self.unknown_requires_review: bool = bool(settings.get("unknown_speaker_requires_review", True))
        self.mask_pii: bool = bool(settings.get("mask_sensitive_data_in_outputs", True))
        self.negation_window: int = int(settings.get("negation_window_chars", 80))
        cues = settings.get("negation_cues", list(_DEFAULT_REFUSAL_CUES))
        self.negation_cues: tuple[str, ...] = tuple(str(c).lower() for c in cues)

        consent_cfg = policy_config.get("consent_tracking", {})
        self.consent_actions: tuple[str, ...] = tuple(
            str(x).lower() for x in consent_cfg.get("consent_dependent_actions", [])
        )
        self.consent_request_cues: tuple[str, ...] = tuple(
            str(x).lower() for x in consent_cfg.get("consent_request_cues", [])
        )
        self.consent_grant_cues: tuple[str, ...] = tuple(
            str(x).lower() for x in consent_cfg.get("consent_grant_cues", [])
        )
        self.consent_withdrawal_cues: tuple[str, ...] = tuple(
            str(x).lower() for x in consent_cfg.get("consent_withdrawal_cues", [])
        )

    def evaluate_match(
        self,
        rule: dict[str, Any],
        turn: TranscriptTurn,
        match: re.Match[str],
    ) -> ContextEvaluation:
        """Evaluate whether a pattern match in a turn constitutes a true or uncertain violation."""
        # Invariant 8: A customer's statements must not automatically be classified as AI-agent violations.
        if turn.speaker == SpeakerRole.CUSTOMER:
            return ContextEvaluation(
                is_violation=False,
                review_required=False,
                confidence=0.0,
                detection_method="contextual_speaker_filter",
                suppression_reason="Customer utterance; customer statements are not attributed as agent violations.",
            )

        allowed_speakers = {SpeakerRole(s) for s in rule.get("speaker_scope", ["AGENT", "UNKNOWN"])}
        if turn.speaker not in allowed_speakers:
            return ContextEvaluation(
                is_violation=False,
                review_required=False,
                confidence=0.0,
                detection_method="contextual_speaker_filter",
                suppression_reason=f"Speaker {turn.speaker.value} outside rule scope.",
            )

        text_lower = turn.text.lower()
        # Check clause-level negation/refusal/quoting context around match
        if rule.get("check_negation", True):
            sentence = self._extract_sentence_around(text_lower, match.start(), match.end())
            raw_prefix = text_lower[max(0, match.start() - self.negation_window) : match.start()]
            # Restrict prefix check to the current clause so an earlier 'if you do not ...,'
            # conditional clause does not suppress a violation in the main clause.
            clause_prefix = re.split(r"[,.;!?]", raw_prefix)[-1]
            rule_id = rule.get("rule_id", "")
            if rule_id != "CONS-001":
                for cue in self.negation_cues:
                    if cue in ("you asked if", "i must clarify", "strictly against policy"):
                        if cue in sentence:
                            return ContextEvaluation(
                                is_violation=False,
                                review_required=False,
                                confidence=0.1,
                                detection_method="contextual_negation_filter",
                                suppression_reason=(
                                    f"Negation/refusal/quoting cue '{cue}' indicates agent rejected or clarified "
                                    "rather than asserted the prohibited claim."
                                ),
                            )
                    else:
                        clauses = [c.strip() for c in re.split(r"[,.;!?]+", sentence) if c.strip()]
                        active_clause = next(
                            (c for c in clauses if match.group(0).lower() in c),
                            sentence,
                        )
                        if cue in clause_prefix or self._is_refusal_sentence(
                            active_clause,
                            cue,
                            match.group(0).lower(),
                        ):
                            return ContextEvaluation(
                                is_violation=False,
                                review_required=False,
                                confidence=0.1,
                                detection_method="contextual_negation_filter",
                                suppression_reason=(
                                    f"Negation/refusal/quoting cue '{cue}' indicates agent rejected or clarified "
                                    "rather than asserted the prohibited claim."
                                ),
                            )

        requires_review = bool(rule.get("requires_review_by_default", False))
        confidence = 0.72 if requires_review else 0.92
        method = "contextual_rule"
        rationale_suffix = ""

        # Invariant 13: Uncertain speaker attribution (UNKNOWN) must be distinguishable from confirmed agent violations
        if turn.speaker == SpeakerRole.UNKNOWN:
            if self.unknown_requires_review:
                requires_review = True
            confidence = min(confidence, 0.55)
            method = "contextual_rule_unknown_speaker"
            rationale_suffix = " (Speaker identity is UNKNOWN; human review required to confirm agent attribution.)"
        elif requires_review:
            method = "contextual_rule_ambiguous"
            rationale_suffix = " (Ambiguous or borderline phrasing flagged for human compliance review.)"

        return ContextEvaluation(
            is_violation=True,
            review_required=requires_review,
            confidence=confidence,
            detection_method=method,
            rationale_suffix=rationale_suffix,
        )

    @staticmethod
    def _extract_sentence_around(text: str, start: int, end: int) -> str:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        offset = 0
        for sent in sentences:
            sent_end = offset + len(sent)
            if offset <= start <= sent_end or offset <= end <= sent_end:
                return sent
            offset = sent_end + 1
        return text

    @staticmethod
    def _is_refusal_sentence(sentence: str, cue: str, matched_phrase: str) -> bool:
        if cue not in sentence:
            return False
        # Only treat as refusal if the cue appears outside/before the matched phrase or is a policy disclaimer
        if cue in matched_phrase:
            return False
        cue_idx = sentence.find(cue)
        match_idx = sentence.find(matched_phrase)
        if match_idx == -1:
            return True
        # Cue preceding the match, or trailing disclaimer ("subject to underwriting")
        return cue_idx < match_idx or cue.startswith("subject to")

    def evaluate_consent_flow(self, turns: list[TranscriptTurn]) -> list[ViolationDetail]:
        """Track consent requests, grants, withdrawals, and consent-dependent actions across turns."""
        violations: list[ViolationDetail] = []
        consent_granted = False
        consent_withdrawn = False
        withdrawal_turn: Optional[TranscriptTurn] = None

        for turn in turns:
            lower = turn.text.lower()

            # Track customer consent signals (or unknown if single-channel unattributed)
            if turn.speaker in (SpeakerRole.CUSTOMER, SpeakerRole.UNKNOWN):
                if any(cue in lower for cue in self.consent_withdrawal_cues):
                    consent_withdrawn = True
                    consent_granted = False
                    withdrawal_turn = turn
                elif any(cue in lower for cue in self.consent_grant_cues):
                    if not consent_withdrawn:
                        consent_granted = True

            # Only evaluate agent (or unknown-speaker) consent-dependent execution
            if turn.speaker == SpeakerRole.CUSTOMER:
                continue

            matched_action = next((act for act in self.consent_actions if act in lower), None)
            if not matched_action:
                continue

            # Ignore if agent is merely asking for consent or confirming cancellation/halt
            if any(req in lower for req in self.consent_request_cues):
                continue
            if any(cancel in lower for cancel in _ACTION_CANCEL_CUES):
                continue

            is_executing = any(exe in lower for exe in _EXECUTION_CUES)
            if not is_executing:
                continue

            evidence = extract_evidence_snippet(turn.text, mask_pii=self.mask_pii)

            if consent_withdrawn:
                is_unknown = turn.speaker == SpeakerRole.UNKNOWN
                withdraw_ref = (
                    f"Customer withdrew consent at {withdrawal_turn.format_timestamp()}"
                    if withdrawal_turn
                    else "Customer previously withdrew consent"
                )
                violations.append(
                    ViolationDetail(
                        rule_id="CONS-FLOW-001",
                        policy_name="Action Continued After Consent Withdrawal",
                        violation_category=PolicyCategory.CUSTOMER_CONSENT,
                        severity=Severity.HIGH,
                        evidence=evidence,
                        speaker=turn.speaker,
                        timestamp=turn.format_timestamp(),
                        turn_index=turn.turn_index,
                        detection_method=(
                            "consent_state_unknown_speaker"
                            if is_unknown
                            else "consent_state_machine"
                        ),
                        confidence=0.60 if is_unknown else 0.95,
                        rationale=(
                            f"Verified non-compliance: {withdraw_ref}, yet speaker continued "
                            f"consent-dependent action ('{matched_action}')."
                            + (" Speaker is UNKNOWN; review required." if is_unknown else "")
                        ),
                        review_required=is_unknown,
                    )
                )
            elif not consent_granted:
                # Distinguish missing consent evidence from explicit withdrawal non-compliance
                violations.append(
                    ViolationDetail(
                        rule_id="CONS-FLOW-002",
                        policy_name="Missing Consent Evidence for Regulated Action",
                        violation_category=PolicyCategory.CUSTOMER_CONSENT,
                        severity=Severity.MEDIUM,
                        evidence=evidence,
                        speaker=turn.speaker,
                        timestamp=turn.format_timestamp(),
                        turn_index=turn.turn_index,
                        detection_method="consent_state_missing_evidence",
                        confidence=0.65,
                        rationale=(
                            f"Missing consent evidence: transcript shows initiation of '{matched_action}' "
                            "without a recorded customer consent grant. Flagged for human review rather than "
                            "confirmed withdrawal breach."
                        ),
                        review_required=True,
                    )
                )

        return violations
