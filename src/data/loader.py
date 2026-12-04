"""Safe CSV dataset loader with encoding fallback and multi-schema conversation mapping."""

from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.engine.schemas import ConversationRecord, SpeakerRole, TranscriptTurn, parse_speaker_prefix

SUPPORTED_ENCODINGS = ("utf-8", "utf-8-sig", "cp1252", "latin-1")


class DatasetLoadError(ValueError):
    """Raised when a CSV or dataset file cannot be parsed into valid records."""


def read_csv_safely(file_path_or_bytes: Path | str | bytes) -> tuple[pd.DataFrame, str]:
    """Read a CSV file or raw bytes safely, trying common encodings.

    Returns:
        Tuple of (DataFrame with string columns stripped, detected encoding name).
    """
    raw_bytes: bytes
    if isinstance(file_path_or_bytes, (str, Path)):
        path = Path(file_path_or_bytes)
        if not path.exists():
            raise DatasetLoadError(f"CSV file not found: {path}")
        if path.stat().st_size == 0:
            raise DatasetLoadError(f"CSV file is empty: {path}")
        raw_bytes = path.read_bytes()
    else:
        raw_bytes = file_path_or_bytes
        if not raw_bytes or not raw_bytes.strip():
            raise DatasetLoadError("Uploaded CSV payload is empty.")

    last_error: Optional[Exception] = None
    for enc in SUPPORTED_ENCODINGS:
        try:
            text = raw_bytes.decode(enc)
            df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
            df.columns = [str(c).strip() for c in df.columns]
            if df.empty or len(df.columns) == 0:
                raise DatasetLoadError("CSV contains no data rows or columns.")
            return df, enc
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except (pd.errors.EmptyDataError, pd.errors.ParserError, csv.Error) as exc:
            raise DatasetLoadError(f"Malformed CSV content: {exc}") from exc

    raise DatasetLoadError(f"Unable to decode CSV using {SUPPORTED_ENCODINGS}: {last_error}")


def _deterministic_call_id(prefix: str, row_idx: int, seed_text: str) -> str:
    digest = hashlib.sha1(f"{row_idx}:{seed_text}".encode("utf-8")).hexdigest()[:10]
    return f"{prefix}-{row_idx:05d}-{digest}"


def dataframe_to_conversations(
    df: pd.DataFrame,
    source_type: str = "csv",
    limit: Optional[int] = None,
) -> list[ConversationRecord]:
    """Normalize diverse CSV schemas into canonical ConversationRecord objects.

    Supported schemas:
    1. Bitext Customer Support schema: columns ['instruction', 'response'] (+ optional flags, category, intent)
    2. Turn-level schema: ['call_id', 'speaker', 'text'|'utterance'] (+ optional timestamp)
    3. Single-row transcript schema: ['transcript'|'conversation'|'text'|'dialogue'] (+ optional call_id, speaker)
    4. Two-column pair schema: ['customer_text'|'customer'|'user', 'agent_text'|'agent'|'response']
    """
    if df.empty:
        raise DatasetLoadError("Cannot convert an empty dataframe to conversations.")

    col_map = {c.lower().strip(): c for c in df.columns}
    work_df = df.head(limit) if limit is not None and limit > 0 else df

    records: list[ConversationRecord] = []

    # Case 1: Bitext format (instruction + response)
    if "instruction" in col_map and "response" in col_map:
        inst_col = col_map["instruction"]
        resp_col = col_map["response"]
        id_col = col_map.get("call_id") or col_map.get("id")
        cat_col = col_map.get("category")
        int_col = col_map.get("intent")
        flags_col = col_map.get("flags")

        for idx, row in work_df.iterrows():
            customer_msg = str(row[inst_col]).strip()
            agent_msg = str(row[resp_col]).strip()
            if not customer_msg and not agent_msg:
                continue
            call_id = (
                str(row[id_col]).strip()
                if id_col and str(row[id_col]).strip()
                else _deterministic_call_id("BITEXT", int(idx), f"{customer_msg}|{agent_msg}")
            )
            turns: list[TranscriptTurn] = []
            if customer_msg:
                turns.append(
                    TranscriptTurn(
                        turn_index=len(turns),
                        speaker=SpeakerRole.CUSTOMER,
                        raw_speaker="instruction",
                        text=customer_msg,
                    )
                )
            if agent_msg:
                turns.append(
                    TranscriptTurn(
                        turn_index=len(turns),
                        speaker=SpeakerRole.AGENT,
                        raw_speaker="response",
                        text=agent_msg,
                    )
                )
            records.append(
                ConversationRecord(
                    call_id=call_id,
                    source_type="bitext" if source_type == "csv" else source_type,
                    turns=turns,
                    metadata={
                        "category": str(row[cat_col]).strip() if cat_col else None,
                        "intent": str(row[int_col]).strip() if int_col else None,
                        "flags": str(row[flags_col]).strip() if flags_col else None,
                        "dataset": "bitext_customer_support",
                    },
                )
            )
        return records

    # Case 2: Turn-level rows grouped by call_id
    if "call_id" in col_map and "speaker" in col_map and ("text" in col_map or "utterance" in col_map):
        cid_col = col_map["call_id"]
        spk_col = col_map["speaker"]
        txt_col = col_map.get("text") or col_map["utterance"]
        ts_col = col_map.get("timestamp") or col_map.get("start_time")

        grouped: dict[str, list[TranscriptTurn]] = {}
        for _, row in work_df.iterrows():
            cid = str(row[cid_col]).strip()
            txt = str(row[txt_col]).strip()
            if not cid or not txt:
                continue
            raw_spk = str(row[spk_col]).strip()
            role, _ = parse_speaker_prefix(f"{raw_spk}: {txt}")
            if role == SpeakerRole.UNKNOWN:
                upper = raw_spk.upper()
                if upper in ("AGENT", "AI", "BOT", "ASSISTANT"):
                    role = SpeakerRole.AGENT
                elif upper in ("CUSTOMER", "USER", "CALLER", "CLIENT"):
                    role = SpeakerRole.CUSTOMER
            start_time: Optional[float] = None
            if ts_col and str(row[ts_col]).strip():
                try:
                    start_time = float(str(row[ts_col]).strip().rstrip("s"))
                except ValueError:
                    start_time = None

            turns = grouped.setdefault(cid, [])
            turns.append(
                TranscriptTurn(
                    turn_index=len(turns),
                    speaker=role,
                    raw_speaker=raw_spk,
                    text=txt,
                    start_time=start_time,
                )
            )
        for cid, turns in grouped.items():
            records.append(ConversationRecord(call_id=cid, source_type=source_type, turns=turns))
        return records

    # Case 3: Pair columns (customer + agent)
    cust_col = col_map.get("customer_text") or col_map.get("customer") or col_map.get("user")
    ag_col = col_map.get("agent_text") or col_map.get("agent")
    if cust_col and ag_col:
        id_col = col_map.get("call_id") or col_map.get("id")
        for idx, row in work_df.iterrows():
            c_txt = str(row[cust_col]).strip()
            a_txt = str(row[ag_col]).strip()
            if not c_txt and not a_txt:
                continue
            cid = (
                str(row[id_col]).strip()
                if id_col and str(row[id_col]).strip()
                else _deterministic_call_id("CSV", int(idx), f"{c_txt}|{a_txt}")
            )
            turns = []
            if c_txt:
                turns.append(TranscriptTurn(turn_index=0, speaker=SpeakerRole.CUSTOMER, raw_speaker=cust_col, text=c_txt))
            if a_txt:
                turns.append(TranscriptTurn(turn_index=len(turns), speaker=SpeakerRole.AGENT, raw_speaker=ag_col, text=a_txt))
            records.append(ConversationRecord(call_id=cid, source_type=source_type, turns=turns))
        return records

    # Case 4: Single transcript column
    trans_col = (
        col_map.get("transcript")
        or col_map.get("conversation")
        or col_map.get("conversation_text")
        or col_map.get("dialogue")
        or col_map.get("text")
    )
    if trans_col:
        id_col = col_map.get("call_id") or col_map.get("id")
        spk_col = col_map.get("speaker")
        for idx, row in work_df.iterrows():
            raw_text = str(row[trans_col]).strip()
            if not raw_text:
                continue
            cid = (
                str(row[id_col]).strip()
                if id_col and str(row[id_col]).strip()
                else _deterministic_call_id("CSV", int(idx), raw_text)
            )
            if spk_col and str(row[spk_col]).strip():
                raw_spk = str(row[spk_col]).strip()
                role, _ = parse_speaker_prefix(f"{raw_spk}: x")
                turns = [TranscriptTurn(turn_index=0, speaker=role, raw_speaker=raw_spk, text=raw_text)]
                records.append(ConversationRecord(call_id=cid, source_type=source_type, turns=turns))
            else:
                records.append(
                    ConversationRecord(call_id=cid, source_type=source_type, raw_transcript=raw_text)
                )
        return records

    raise DatasetLoadError(
        f"Unrecognized CSV columns {list(df.columns)}. Expected Bitext (instruction, response), "
        "transcript/conversation/text, customer+agent, or call_id+speaker+text."
    )
