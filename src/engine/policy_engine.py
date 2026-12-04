"""Configurable YAML-driven policy engine for VoiceGuard."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

from src.config import get_settings
from src.engine.context_validator import ContextValidator
from src.engine.evidence import extract_evidence_snippet
from src.engine.schemas import (
    ConversationRecord,
    PolicyCategory,
    Severity,
    ViolationDetail,
)


@dataclass
class CompiledRule:
    """Compiled representation of a single YAML policy rule."""

    rule_id: str
    category: PolicyCategory
    name: str
    description: str
    severity: Severity
    enabled: bool
    speaker_scope: list[str]
    check_negation: bool
    requires_review_by_default: bool
    rationale: str
    compiled_patterns: list[re.Pattern[str]]
    raw_config: dict[str, Any]


class PolicyEngine:
    """Loads policy definitions from YAML and evaluates conversations with contextual validation."""

    def __init__(self, policy_path: Optional[Path] = None) -> None:
        settings = get_settings()
        self.policy_path = Path(policy_path or settings.policy_config_path)
        self.raw_config = self._load_yaml(self.policy_path)
        self.mask_pii: bool = bool(
            self.raw_config.get("settings", {}).get("mask_sensitive_data_in_outputs", True)
        )
        self.rules: list[CompiledRule] = self._compile_rules(self.raw_config.get("rules", []))
        self.context_validator = ContextValidator(self.raw_config)

    @staticmethod
    def _load_yaml(path: Path) -> dict[str, Any]:
        if not path.exists():
            raise FileNotFoundError(f"Policy configuration file not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if not isinstance(data, dict) or "rules" not in data:
            raise ValueError(f"Invalid policy configuration schema in {path}")
        return data

    @staticmethod
    def _compile_rules(raw_rules: list[dict[str, Any]]) -> list[CompiledRule]:
        compiled: list[CompiledRule] = []
        for item in raw_rules:
            patterns = [re.compile(pat, flags=re.IGNORECASE) for pat in item.get("patterns", [])]
            compiled.append(
                CompiledRule(
                    rule_id=str(item["rule_id"]),
                    category=PolicyCategory(item["category"]),
                    name=str(item["name"]),
                    description=str(item.get("description", "")),
                    severity=Severity(item.get("severity", "MEDIUM")),
                    enabled=bool(item.get("enabled", True)),
                    speaker_scope=list(item.get("speaker_scope", ["AGENT", "UNKNOWN"])),
                    check_negation=bool(item.get("check_negation", True)),
                    requires_review_by_default=bool(item.get("requires_review_by_default", False)),
                    rationale=str(item.get("rationale", "")),
                    compiled_patterns=patterns,
                    raw_config=item,
                )
            )
        return compiled

    def get_policy_definitions(self) -> list[dict[str, Any]]:
        """Return serializable rule definitions including stateful consent rules."""
        defs = [
            {
                "rule_id": r.rule_id,
                "category": r.category.value,
                "name": r.name,
                "description": r.description,
                "severity": r.severity.value,
                "enabled": r.enabled,
                "speaker_scope": r.speaker_scope,
                "pattern_count": len(r.compiled_patterns),
            }
            for r in self.rules
        ]
        defs.extend(
            [
                {
                    "rule_id": "CONS-FLOW-001",
                    "category": PolicyCategory.CUSTOMER_CONSENT.value,
                    "name": "Action Continued After Consent Withdrawal",
                    "description": "Stateful multi-turn check detecting consent-dependent execution after customer withdraws consent.",
                    "severity": Severity.HIGH.value,
                    "enabled": True,
                    "speaker_scope": ["AGENT", "UNKNOWN"],
                    "pattern_count": 0,
                },
                {
                    "rule_id": "CONS-FLOW-002",
                    "category": PolicyCategory.CUSTOMER_CONSENT.value,
                    "name": "Missing Consent Evidence for Regulated Action",
                    "description": "Stateful multi-turn check flagging regulated action without recorded consent grant for human review.",
                    "severity": Severity.MEDIUM.value,
                    "enabled": True,
                    "speaker_scope": ["AGENT", "UNKNOWN"],
                    "pattern_count": 0,
                },
            ]
        )
        return defs

    def evaluate(self, conversation: ConversationRecord) -> tuple[list[ViolationDetail], list[dict[str, Any]]]:
        """Evaluate all enabled rules and stateful consent checks on a conversation.

        Returns:
            Tuple of (detected violations, suppressed candidate matches with rationale).
        """
        violations: list[ViolationDetail] = []
        suppressed: list[dict[str, Any]] = []
        seen_turn_rules: set[tuple[int, str]] = set()

        for turn in conversation.turns:
            if not turn.text or not turn.text.strip():
                continue

            for rule in self.rules:
                if not rule.enabled:
                    continue
                if (turn.turn_index, rule.rule_id) in seen_turn_rules:
                    continue

                for pattern in rule.compiled_patterns:
                    match = pattern.search(turn.text)
                    if not match:
                        continue

                    ctx = self.context_validator.evaluate_match(rule.raw_config, turn, match)
                    snippet = extract_evidence_snippet(
                        turn.text,
                        match_start=match.start(),
                        match_end=match.end(),
                        mask_pii=self.mask_pii,
                    )
                    if ctx.is_violation:
                        seen_turn_rules.add((turn.turn_index, rule.rule_id))
                        violations.append(
                            ViolationDetail(
                                rule_id=rule.rule_id,
                                policy_name=rule.name,
                                violation_category=rule.category,
                                severity=rule.severity,
                                evidence=snippet,
                                speaker=turn.speaker,
                                timestamp=turn.format_timestamp(),
                                turn_index=turn.turn_index,
                                detection_method=ctx.detection_method,
                                confidence=ctx.confidence,
                                rationale=f"{rule.rationale}{ctx.rationale_suffix}",
                                review_required=ctx.review_required,
                            )
                        )
                    else:
                        suppressed.append(
                            {
                                "rule_id": rule.rule_id,
                                "turn_index": turn.turn_index,
                                "speaker": turn.speaker.value,
                                "reason": ctx.suppression_reason,
                                "snippet": snippet,
                            }
                        )
                    break

        # Multi-turn stateful consent validation
        consent_violations = self.context_validator.evaluate_consent_flow(conversation.turns)
        for cv in consent_violations:
            if (cv.turn_index, cv.rule_id) not in seen_turn_rules:
                violations.append(cv)
                seen_turn_rules.add((cv.turn_index, cv.rule_id))

        return violations, suppressed
