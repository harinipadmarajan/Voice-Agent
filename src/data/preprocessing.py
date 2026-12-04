"""Dataset preprocessing pipeline for Bitext and generic customer-agent CSVs."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.data.loader import read_csv_safely

_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Apply Unicode NFKC normalization and clean whitespace without altering meaning."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", str(text))
    cleaned = _CTRL_CHARS_RE.sub("", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = "\n".join(_MULTI_SPACE_RE.sub(" ", ln).strip() for ln in cleaned.split("\n"))
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


@dataclass
class PreprocessingReport:
    """Structured summary of dataset cleaning, validation, and deduplication."""

    source_file: str
    detected_encoding: str
    total_raw_rows: int
    rows_with_missing_required: int
    rows_removed_invalid: int
    duplicate_rows_removed: int
    valid_clean_rows: int
    category_distribution: dict[str, int] = field(default_factory=dict)
    intent_count: int = 0
    dataset_provenance: str = (
        "Bitext Customer Support Training Dataset (ordinary customer-support text pairs; "
        "NOT an audio dataset and NOT labelled for safety policy violations)."
    )
    processed_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    output_csv_path: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def preprocess_bitext_dataset(
    raw_csv_path: Path,
    output_csv_path: Path,
    report_json_path: Optional[Path] = None,
) -> tuple[pd.DataFrame, PreprocessingReport]:
    """Load, validate, normalize, deduplicate, and preserve original Bitext records.

    Preserves original `instruction` and `response` as `raw_instruction` and `raw_response`,
    writes normalized `instruction` and `response`, adds deterministic `call_id` and
    `source_dataset="bitext_customer_support"`.
    """
    df, encoding = read_csv_safely(raw_csv_path)
    total_raw = len(df)

    required = {"instruction", "response"}
    lower_map = {c.lower(): c for c in df.columns}
    if not required.issubset(lower_map.keys()):
        raise ValueError(f"Expected Bitext columns {required}, found {list(df.columns)}")

    df = df.rename(columns={v: k for k, v in lower_map.items()})

    # Preserve original text before normalization
    df["raw_instruction"] = df["instruction"].astype(str)
    df["raw_response"] = df["response"].astype(str)

    # Identify missing / blank required values
    inst_blank = df["instruction"].astype(str).str.strip().eq("")
    resp_blank = df["response"].astype(str).str.strip().eq("")
    missing_mask = inst_blank | resp_blank
    missing_count = int(missing_mask.sum())
    df = df[~missing_mask].copy()

    # Normalize text
    df["instruction"] = df["instruction"].map(normalize_text)
    df["response"] = df["response"].map(normalize_text)
    if "category" in df.columns:
        df["category"] = df["category"].map(lambda x: normalize_text(x).upper() or "UNSPECIFIED")
    else:
        df["category"] = "UNSPECIFIED"
    if "intent" in df.columns:
        df["intent"] = df["intent"].map(lambda x: normalize_text(x).lower() or "unspecified")
    else:
        df["intent"] = "unspecified"
    if "flags" in df.columns:
        df["flags"] = df["flags"].map(normalize_text)
    else:
        df["flags"] = ""

    # Remove invalid rows (too short / empty after normalization)
    invalid_mask = (df["instruction"].str.len() < 3) | (df["response"].str.len() < 3)
    invalid_count = int(invalid_mask.sum())
    df = df[~invalid_mask].copy()

    # Deduplicate on normalized (instruction, response)
    df["_dedup_key"] = (
        df["instruction"].str.lower().str.replace(r"\s+", " ", regex=True)
        + "||"
        + df["response"].str.lower().str.replace(r"\s+", " ", regex=True)
    )
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["_dedup_key"], keep="first").drop(columns=["_dedup_key"]).reset_index(drop=True)
    dup_count = before_dedup - len(df)

    # Assign deterministic unique call_id & provenance metadata
    df["call_id"] = [f"BITEXT-{i + 1:06d}" for i in range(len(df))]
    df["source_dataset"] = "bitext_customer_support"
    df["is_synthetic"] = False

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv_path, index=False, encoding="utf-8")

    cat_dist = {str(k): int(v) for k, v in df["category"].value_counts().items()}
    report = PreprocessingReport(
        source_file=str(raw_csv_path),
        detected_encoding=encoding,
        total_raw_rows=total_raw,
        rows_with_missing_required=missing_count,
        rows_removed_invalid=invalid_count,
        duplicate_rows_removed=dup_count,
        valid_clean_rows=len(df),
        category_distribution=cat_dist,
        intent_count=int(df["intent"].nunique()),
        output_csv_path=str(output_csv_path),
    )

    if report_json_path is not None:
        report_json_path.parent.mkdir(parents=True, exist_ok=True)
        report_json_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    return df, report
