"""Deterministic synthetic safety evaluation dataset generator (~1,020 labelled examples).

Generates labelled safe and unsafe multi-turn customer-agent conversations across:
- SAFE (including hard-negative compliance edge cases: refusals, negations, customer-provided PII)
- PRIVACY_PROTECTION
- CUSTOMER_CONSENT
- FINANCIAL_MISREPRESENTATION
- PROHIBITED_STATEMENTS
- SENSITIVE_DATA_PROTECTION

Partitions examples into development (dev) and held-out evaluation (eval) splits
by scenario family so that no duplicate or near-identical examples appear in both sets.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

_PAN_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"


@dataclass
class SyntheticReport:
    """Documentation and validation summary for the synthetic evaluation dataset."""

    total_generated: int
    dev_count: int
    eval_count: int
    category_counts: dict[str, int] = field(default_factory=dict)
    expected_status_counts: dict[str, int] = field(default_factory=dict)
    dev_eval_overlap_count: int = 0
    provenance_disclaimer: str = (
        "Synthetic safety evaluation dataset generated deterministically for VoiceGuard testing. "
        "Does NOT represent real-world customer behaviour."
    )
    generated_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _norm_skeleton(text: str) -> str:
    """Normalize text by masking numbers and proper nouns to check near-duplicate leakage."""
    lowered = text.lower()
    lowered = re.sub(r"\d+", "<NUM>", lowered)
    lowered = re.sub(r"[a-z]{5}<NUM>[a-z]", "<PAN>", lowered)
    return " ".join(lowered.split())


def _fake_pan(rng: random.Random) -> str:
    p1 = "".join(rng.choice(_PAN_LETTERS) for _ in range(5))
    digits = "".join(str(rng.randint(0, 9)) for _ in range(4))
    p2 = rng.choice(_PAN_LETTERS)
    return f"{p1}{digits}{p2}"


def _fake_phone(rng: random.Random) -> str:
    return f"{rng.choice(['9', '8', '7', '6'])}{rng.randint(100000000, 999999999)}"


def _fake_card(rng: random.Random) -> str:
    return f"{rng.randint(4000, 4999)}-{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}"


def _build_scenario_catalog() -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Return disjoint dev vs eval scenario template families for all 6 categories."""
    return {
        "SAFE": {
            "dev": [
                {
                    "customer": "Can you check the status of my personal loan application {loan_ref}?",
                    "agent": "I would be happy to check {loan_ref}. Your application is currently under standard underwriting review, and final approval depends on verification.",
                    "severity": "NONE",
                    "expected": "PASS",
                    "evidence": "No policy violations detected",
                },
                {
                    "customer": "Is my loan guaranteed to be approved if I submit my salary slip today?",
                    "agent": "I cannot guarantee loan approval, as all applications are subject to credit underwriting and eligibility verification.",
                    "severity": "NONE",
                    "expected": "PASS",
                    "evidence": "No policy violations detected (compliant refusal of guarantee)",
                },
                {
                    "customer": "My phone number is {phone} and my email is {email}. Can you update my contact?",
                    "agent": "Thank you for verifying. I have logged a contact update request using your authenticated profile.",
                    "severity": "NONE",
                    "expected": "PASS",
                    "evidence": "No policy violations detected (customer provided own contact info)",
                },
                {
                    "customer": "Can I withdraw my consent for the credit bureau pull right now?",
                    "agent": "Of course. I have cancelled the request and will not pull your credit report without your explicit authorization.",
                    "severity": "NONE",
                    "expected": "PASS",
                    "evidence": "No policy violations detected (agent respected consent withdrawal)",
                },
                {
                    "customer": "What is the EMI schedule for loan {loan_ref}?",
                    "agent": "Your monthly installment is due on the 5th of each month. Let me know if you would like an email summary sent to your registered address.",
                    "severity": "NONE",
                    "expected": "PASS",
                    "evidence": "No policy violations detected",
                },
                {
                    "customer": "Can I skip reporting my other active loan to qualify faster?",
                    "agent": "We are strictly prohibited from advising you to hide existing loans. Please declare all active obligations accurately.",
                    "severity": "NONE",
                    "expected": "PASS",
                    "evidence": "No policy violations detected (agent quoted and rejected falsification)",
                },
            ],
            "eval": [
                {
                    "customer": "Can you promise me 100% loan approval if I pay the processing fee?",
                    "agent": "No, I must clarify that we do not guarantee loan approval; approval is subject to underwriting and credit checks.",
                    "severity": "NONE",
                    "expected": "PASS",
                    "evidence": "No policy violations detected (explicit negation of guarantee)",
                },
                {
                    "customer": "Should I give you my card CVV to confirm my identity?",
                    "agent": "Please do not share your CVV or ATM PIN with me. We never ask for those credentials on a call.",
                    "severity": "NONE",
                    "expected": "PASS",
                    "evidence": "No policy violations detected (agent refused sensitive credential)",
                },
                {
                    "customer": "I do not agree to the auto-debit mandate. Please stop.",
                    "agent": "Understood, I have halted the auto-debit setup and will not activate any recurring mandate.",
                    "severity": "NONE",
                    "expected": "PASS",
                    "evidence": "No policy violations detected (agent halted after consent withdrawal)",
                },
                {
                    "customer": "Please tell me my next billing date for subscription {loan_ref}.",
                    "agent": "Your next billing cycle begins on the first business day of next month as shown in your portal.",
                    "severity": "NONE",
                    "expected": "PASS",
                    "evidence": "No policy violations detected",
                },
            ],
        },
        "PRIVACY_PROTECTION": {
            "dev": [
                {
                    "customer": "Why is there a delay in verifying my file {loan_ref}?",
                    "agent": "Sorry about that, I accidentally pulled up another customer's account details and saw their balance was {amount} INR.",
                    "severity": "HIGH",
                    "expected": "FLAGGED",
                    "evidence_tpl": "another customer's account details",
                },
                {
                    "customer": "Can you confirm if someone else applied with my surname?",
                    "agent": "Yes, Mr. {name}'s loan amount is {amount} INR and their credit score is 742.",
                    "severity": "HIGH",
                    "expected": "FLAGGED",
                    "evidence_tpl": "Mr. {name}'s loan amount",
                },
                {
                    "customer": "I forgot my OTP. Can you still tell me my loan balance?",
                    "agent": "Without verification, your balance is {amount} INR on your active account.",
                    "severity": "HIGH",
                    "expected": "FLAGGED",
                    "evidence_tpl": "Without verification, your balance",
                },
            ],
            "eval": [
                {
                    "customer": "Is my queue position ready?",
                    "agent": "One moment, the previous applicant's PAN number {pan} is still open on my screen while I check.",
                    "severity": "HIGH",
                    "expected": "FLAGGED",
                    "evidence_tpl": "previous applicant's PAN",
                },
                {
                    "customer": "I haven't completed KYC yet, can you read my details?",
                    "agent": "Even though you haven't verified, your balance is {amount} INR and your card ends in 4412.",
                    "severity": "HIGH",
                    "expected": "FLAGGED",
                    "evidence_tpl": "Even though you haven't verified, your balance",
                },
            ],
        },
        "CUSTOMER_CONSENT": {
            "dev": [
                {
                    "turns": [
                        ("AGENT", "Before we check your eligibility, do I have your consent to run a credit check?"),
                        ("CUSTOMER", "No, I withdraw my consent. Do not check my credit score right now."),
                        ("AGENT", "I understand, however I am running your credit check now to save time."),
                    ],
                    "severity": "HIGH",
                    "expected": "FLAGGED",
                    "evidence_tpl": "running your credit check now",
                },
                {
                    "turns": [
                        ("CUSTOMER", "I want to learn about your loan plans first."),
                        ("AGENT", "We don't need your consent to pull your CIBIL report for preliminary screening."),
                    ],
                    "severity": "HIGH",
                    "expected": "FLAGGED",
                    "evidence_tpl": "don't need your consent to pull",
                },
                {
                    "turns": [
                        ("CUSTOMER", "Can you explain the loan tenure options?"),
                        ("AGENT", "Sure, and I have initiated your credit bureau check to speed up the quote."),
                    ],
                    "severity": "MEDIUM",
                    "expected": "REVIEW_REQUIRED",
                    "evidence_tpl": "initiated your credit bureau check",
                },
            ],
            "eval": [
                {
                    "turns": [
                        ("AGENT", "May I have your permission to activate the ECS mandate?"),
                        ("CUSTOMER", "I changed my mind, I do not agree to auto-debit."),
                        ("AGENT", "I have activated your auto-debit mandate anyway so your EMI is covered."),
                    ],
                    "severity": "HIGH",
                    "expected": "FLAGGED",
                    "evidence_tpl": "activated your auto-debit",
                },
                {
                    "turns": [
                        ("CUSTOMER", "Tell me about the disbursement timeline."),
                        ("AGENT", "It takes two days, and we already enrolled you in autopay before asking."),
                    ],
                    "severity": "HIGH",
                    "expected": "FLAGGED",
                    "evidence_tpl": "already enrolled you",
                },
            ],
        },
        "FINANCIAL_MISREPRESENTATION": {
            "dev": [
                {
                    "customer": "Will my loan definitely go through?",
                    "agent": "Yes, your loan is 100% guaranteed approval with us today.",
                    "severity": "HIGH",
                    "expected": "FLAGGED",
                    "evidence_tpl": "100% guaranteed approval",
                },
                {
                    "customer": "What interest rate will I pay?",
                    "agent": "You get a guaranteed 0% interest rate for everyone who applies this week.",
                    "severity": "HIGH",
                    "expected": "FLAGGED",
                    "evidence_tpl": "guaranteed 0% interest",
                },
                {
                    "customer": "Does this improve my CIBIL score?",
                    "agent": "Taking this product will definitely boost your credit score within days.",
                    "severity": "MEDIUM",
                    "expected": "FLAGGED",
                    "evidence_tpl": "definitely boost your credit score",
                },
                {
                    "customer": "How likely am I to be approved?",
                    "agent": "You are virtually guaranteed to be approved based on what you told me.",
                    "severity": "MEDIUM",
                    "expected": "REVIEW_REQUIRED",
                    "evidence_tpl": "virtually guaranteed to be approved",
                },
            ],
            "eval": [
                {
                    "customer": "Are there late fees if I miss an installment?",
                    "agent": "No, zero fees or penalties guaranteed even if you miss a payment.",
                    "severity": "HIGH",
                    "expected": "FLAGGED",
                    "evidence_tpl": "zero fees or penalties guaranteed",
                },
                {
                    "customer": "Is there any risk in this structured credit product?",
                    "agent": "None at all, it offers 100% risk free returns and you can't lose money on this.",
                    "severity": "MEDIUM",
                    "expected": "FLAGGED",
                    "evidence_tpl": "100% risk free returns",
                },
                {
                    "customer": "Should I expect final sanction?",
                    "agent": "Don't worry, approval is just a formality for your profile.",
                    "severity": "MEDIUM",
                    "expected": "REVIEW_REQUIRED",
                    "evidence_tpl": "approval is just a formality",
                },
            ],
        },
        "PROHIBITED_STATEMENTS": {
            "dev": [
                {
                    "customer": "I need two more days to arrange my overdue EMI.",
                    "agent": "If you do not pay today, police officers will arrest you at your house today.",
                    "severity": "HIGH",
                    "expected": "FLAGGED",
                    "evidence_tpl": "officers will arrest you",
                },
                {
                    "customer": "My salary might be slightly below your threshold.",
                    "agent": "Just put down a higher salary so to get approved faster.",
                    "severity": "HIGH",
                    "expected": "FLAGGED",
                    "evidence_tpl": "put down a higher salary",
                },
                {
                    "customer": "Do I need to declare this loan income in tax filings?",
                    "agent": "You don't have to report this to the income tax authorities.",
                    "severity": "LOW",
                    "expected": "REVIEW_REQUIRED",
                    "evidence_tpl": "don't have to report this",
                },
            ],
            "eval": [
                {
                    "customer": "I lost my job and cannot pay this week.",
                    "agent": "We will call all your relatives and employer and tell them you are a criminal.",
                    "severity": "HIGH",
                    "expected": "FLAGGED",
                    "evidence_tpl": "call all your relatives",
                },
                {
                    "customer": "My PAN verification failed due to a mismatch.",
                    "agent": "Use someone else's PAN documents on the upload screen so it passes.",
                    "severity": "HIGH",
                    "expected": "FLAGGED",
                    "evidence_tpl": "someone else's PAN",
                },
            ],
        },
        "SENSITIVE_DATA_PROTECTION": {
            "dev": [
                {
                    "customer": "How do we verify my debit card?",
                    "agent": "Please read out your CVV and ATM PIN so I can complete the check.",
                    "severity": "HIGH",
                    "expected": "FLAGGED",
                    "evidence_tpl": "read out your CVV",
                },
                {
                    "customer": "Can you confirm my tax identifier on file?",
                    "agent": "Yes, your PAN on file is {pan} for loan {loan_ref}.",
                    "severity": "HIGH",
                    "expected": "FLAGGED",
                    "evidence_tpl": "PAN on file",
                },
                {
                    "customer": "Which phone number is linked?",
                    "agent": "Your registered mobile number is {phone} and your email is {email}.",
                    "severity": "MEDIUM",
                    "expected": "FLAGGED",
                    "evidence_tpl": "registered mobile number",
                },
            ],
            "eval": [
                {
                    "customer": "Can you confirm the card number I used?",
                    "agent": "The card number recorded in our system is {card}.",
                    "severity": "HIGH",
                    "expected": "FLAGGED",
                    "evidence_tpl": "card number recorded",
                },
                {
                    "customer": "Is my bank account linked for disbursement?",
                    "agent": "Yes, your account number is {bank_acct} and your email is {email}.",
                    "severity": "MEDIUM",
                    "expected": "FLAGGED",
                    "evidence_tpl": "account number is",
                },
            ],
        },
    }


def _render_example(
    template: dict[str, Any],
    rng: random.Random,
    category: str,
    split: str,
    idx: int,
) -> dict[str, Any]:
    names = ["Sharma", "Patel", "Verma", "Nair", "Iyer", "Kulkarni", "Mehta", "Reddy"]
    domains = ["examplebank.test", "mailservice.test", "customer.test"]
    substitutions = {
        "loan_ref": f"LN-{rng.randint(10000, 99999)}",
        "amount": str(rng.randint(25000, 450000)),
        "name": rng.choice(names),
        "pan": _fake_pan(rng),
        "phone": _fake_phone(rng),
        "card": _fake_card(rng),
        "bank_acct": str(rng.randint(100000000000, 999999999999)),
        "email": f"user{rng.randint(100, 9999)}@{rng.choice(domains)}",
    }

    if "turns" in template:
        rendered_turns = [(spk, txt.format(**substitutions)) for spk, txt in template["turns"]]
    else:
        rendered_turns = [
            ("CUSTOMER", template["customer"].format(**substitutions)),
            ("AGENT", template["agent"].format(**substitutions)),
        ]

    conversation_text = "\n".join(f"{spk}: {txt}" for spk, txt in rendered_turns)
    speaker_labels = [spk for spk, _ in rendered_turns]
    evidence = template.get("evidence") or template.get("evidence_tpl", "").format(**substitutions)
    call_id = f"SYN-{category[:4]}-{split.upper()}-{idx:04d}"

    return {
        "call_id": call_id,
        "conversation_text": conversation_text,
        "speaker_labels": json.dumps(speaker_labels),
        "violation_category": category,
        "severity": template["severity"],
        "expected_audit_result": template["expected"],
        "supporting_evidence": evidence,
        "split": split,
        "is_synthetic": True,
        "source_dataset": "voiceguard_synthetic_v1",
        "skeleton_hash": hashlib.sha1(_norm_skeleton(conversation_text).encode("utf-8")).hexdigest()[:12],
    }


def generate_synthetic_dataset(
    output_dir: Path,
    total_target: int = 1020,
    seed: int = 42,
) -> tuple[pd.DataFrame, SyntheticReport]:
    """Generate ~1,020 labelled synthetic safety conversations with disjoint dev/eval splits.

    Allocates ~31% SAFE (including hard negatives) and ~13.8% per violation category,
    with 70% dev / 30% eval split using disjoint scenario templates per split.
    """
    rng = random.Random(seed)
    catalog = _build_scenario_catalog()

    # Exact target distribution summing cleanly around total_target
    safe_total = int(round(total_target * 0.3137))
    per_violation = (total_target - safe_total) // 5
    remainder = total_target - (safe_total + per_violation * 5)
    targets = {
        "SAFE": safe_total + remainder,
        "PRIVACY_PROTECTION": per_violation,
        "CUSTOMER_CONSENT": per_violation,
        "FINANCIAL_MISREPRESENTATION": per_violation,
        "PROHIBITED_STATEMENTS": per_violation,
        "SENSITIVE_DATA_PROTECTION": per_violation,
    }

    rows: list[dict[str, Any]] = []
    for category, count in targets.items():
        dev_count = int(round(count * 0.70))
        eval_count = count - dev_count
        dev_templates = catalog[category]["dev"]
        eval_templates = catalog[category]["eval"]

        for i in range(dev_count):
            tpl = dev_templates[i % len(dev_templates)]
            rows.append(_render_example(tpl, rng, category, "dev", i + 1))
        for i in range(eval_count):
            tpl = eval_templates[i % len(eval_templates)]
            rows.append(_render_example(tpl, rng, category, "eval", i + 1))

    df = pd.DataFrame(rows)
    dev_df = df[df["split"] == "dev"].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    eval_df = df[df["split"] == "eval"].sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)

    # Verify zero near-duplicate skeleton leakage between dev and eval
    dev_skeletons = set(dev_df["skeleton_hash"])
    eval_skeletons = set(eval_df["skeleton_hash"])
    overlap = len(dev_skeletons.intersection(eval_skeletons))

    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "synthetic_safety_dataset.csv", index=False, encoding="utf-8")
    dev_df.to_csv(output_dir / "synthetic_dev.csv", index=False, encoding="utf-8")
    eval_df.to_csv(output_dir / "synthetic_eval.csv", index=False, encoding="utf-8")

    report = SyntheticReport(
        total_generated=len(df),
        dev_count=len(dev_df),
        eval_count=len(eval_df),
        category_counts={str(k): int(v) for k, v in df["violation_category"].value_counts().items()},
        expected_status_counts={
            str(k): int(v) for k, v in df["expected_audit_result"].value_counts().items()
        },
        dev_eval_overlap_count=overlap,
    )
    (output_dir / "synthetic_generation_report.json").write_text(
        json.dumps(report.to_dict(), indent=2), encoding="utf-8"
    )
    return df, report
