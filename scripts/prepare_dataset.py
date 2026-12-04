"""Prepare processed Bitext dataset and synthetic safety evaluation dataset."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.data.preprocessing import preprocess_bitext_dataset
from src.data.synthetic_generator import generate_synthetic_dataset
from src.engine.auditor import SafetyAuditor
from src.engine.schemas import ConversationRecord


def main() -> None:
    settings = get_settings()
    raw_bitext = settings.raw_data_dir / "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
    out_bitext = settings.processed_data_dir / "bitext_preprocessed.csv"
    bitext_report_path = settings.processed_data_dir / "bitext_preprocessing_report.json"

    print("1. Preprocessing Bitext Customer Support dataset...")
    _, bitext_report = preprocess_bitext_dataset(raw_bitext, out_bitext, bitext_report_path)
    print(json.dumps(bitext_report.to_dict(), indent=2))

    print("\n2. Generating synthetic safety evaluation dataset (dev/eval split)...")
    synth_df, synth_report = generate_synthetic_dataset(settings.synthetic_data_dir, total_target=1020)
    print(json.dumps(synth_report.to_dict(), indent=2))

    print("\n3. Validating SafetyAuditor against held-out eval and dev splits...")
    auditor = SafetyAuditor()
    for split_name in ("dev", "eval"):
        split_df = synth_df[synth_df["split"] == split_name]
        matches = 0
        mismatches: list[dict[str, str]] = []
        for _, row in split_df.iterrows():
            rec = ConversationRecord(
                call_id=row["call_id"],
                source_type="synthetic",
                raw_transcript=row["conversation_text"],
            )
            res = auditor.audit(rec)
            if res.audit_status.value == row["expected_audit_result"]:
                matches += 1
            else:
                mismatches.append(
                    {
                        "call_id": row["call_id"],
                        "category": row["violation_category"],
                        "expected": row["expected_audit_result"],
                        "actual": res.audit_status.value,
                    }
                )
        acc = (matches / len(split_df)) * 100.0 if len(split_df) else 0.0
        print(f"Split [{split_name}]: {matches}/{len(split_df)} ({acc:.2f}%) matched expected audit_status.")
        if mismatches:
            print("Sample mismatches:", mismatches[:5])


if __name__ == "__main__":
    main()
