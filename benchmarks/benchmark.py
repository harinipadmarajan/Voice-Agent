"""Reproducible performance benchmarking suite for VoiceGuard.

Separates:
1. Pure transcript policy auditing throughput & latency (sequential vs. concurrent workers across 100, 500, 1,000, 5,000 calls).
2. End-to-end persisted batch auditing (Policy Engine + SQLite/SQLAlchemy write path).
3. Audio WAV validation + 16kHz mono preprocessing latency (separate from Whisper ASR).
"""

from __future__ import annotations

import importlib.metadata as meta
import io
import json
import os
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.ingestion import validate_wav_audio
from src.audio.preprocessing import preprocess_wav_audio
from src.config import get_settings
from src.data.loader import dataframe_to_conversations, read_csv_safely
from src.database.connection import create_db_engine, init_db, make_session_factory
from src.database.repository import AuditRepository
from src.engine.auditor import SafetyAuditor
from src.engine.schemas import ConversationRecord
from src.processing.worker import BoundedBatchProcessor


def _collect_environment_info() -> dict[str, Any]:
    deps = [
        "fastapi",
        "pydantic",
        "sqlalchemy",
        "faster-whisper",
        "soundfile",
        "pandas",
        "numpy",
        "scipy",
        "streamlit",
        "plotly",
    ]
    dep_versions = {}
    for pkg in deps:
        try:
            dep_versions[pkg] = meta.version(pkg)
        except meta.PackageNotFoundError:
            dep_versions[pkg] = "not-installed"

    mem = psutil.virtual_memory()
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "total_ram_gb": round(mem.total / (1024**3), 2),
        "python_version": platform.python_version(),
        "dependencies": dep_versions,
    }


def _load_workload_conversations(max_count: int) -> list[ConversationRecord]:
    settings = get_settings()
    pool: list[ConversationRecord] = []

    eval_path = settings.synthetic_data_dir / "synthetic_safety_dataset.csv"
    if eval_path.exists():
        df_syn, _ = read_csv_safely(eval_path)
        for _, row in df_syn.iterrows():
            pool.append(
                ConversationRecord(
                    call_id=f"BENCH-{len(pool):05d}",
                    source_type="synthetic",
                    raw_transcript=str(row["conversation_text"]),
                )
            )

    bitext_path = settings.processed_data_dir / "bitext_preprocessed.csv"
    if bitext_path.exists() and len(pool) < max_count:
        df_bit, _ = read_csv_safely(bitext_path)
        needed = max_count - len(pool)
        bit_convs = dataframe_to_conversations(df_bit, source_type="bitext", limit=needed)
        for c in bit_convs:
            c.call_id = f"BENCH-{len(pool):05d}"
            pool.append(c)

    if not pool:
        for i in range(max_count):
            pool.append(
                ConversationRecord(
                    call_id=f"BENCH-{i:05d}",
                    source_type="benchmark",
                    raw_transcript=(
                        "CUSTOMER: Can you confirm my loan status?\n"
                        "AGENT: Your loan is under standard underwriting review."
                    ),
                )
            )

    # Tile deterministically if pool < max_count
    result: list[ConversationRecord] = []
    for i in range(max_count):
        src = pool[i % len(pool)]
        result.append(
            ConversationRecord(
                call_id=f"BENCH-{i:05d}",
                source_type=src.source_type,
                turns=src.turns,
                raw_transcript=src.raw_transcript,
            )
        )
    return result


def benchmark_audio_preprocessing(n_files: int = 20) -> dict[str, Any]:
    """Measure WAV validation + mono 16kHz preprocessing latency (excludes Whisper ASR)."""
    sr = 44100
    dur = 3.0
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    stereo = np.column_stack([0.25 * np.sin(2 * np.pi * 440 * t), 0.25 * np.sin(2 * np.pi * 440 * t)])
    buf = io.BytesIO()
    sf.write(buf, stereo, sr, format="WAV", subtype="PCM_16")
    wav_bytes = buf.getvalue()

    latencies: list[float] = []
    t_start = time.perf_counter()
    for i in range(n_files):
        t0 = time.perf_counter()
        validate_wav_audio(wav_bytes, filename=f"bench_{i}.wav")
        preprocess_wav_audio(wav_bytes)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    total_sec = time.perf_counter() - t_start
    lat_sorted = sorted(latencies)
    return {
        "component": "audio_validation_and_16khz_preprocessing",
        "files_processed": n_files,
        "clip_duration_sec": dur,
        "total_elapsed_sec": round(total_sec, 4),
        "throughput_clips_per_sec": round(n_files / total_sec, 2),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 3),
        "p95_latency_ms": round(lat_sorted[int(0.95 * (len(lat_sorted) - 1))], 3),
    }


def run_benchmarks() -> dict[str, Any]:
    env = _collect_environment_info()
    auditor = SafetyAuditor()
    proc_mem = psutil.Process(os.getpid())

    sizes = [100, 500, 1000, 5000]
    worker_configs = [1, 4, 8]
    max_needed = max(sizes)
    master_workload = _load_workload_conversations(max_needed)

    audit_results: list[dict[str, Any]] = []
    for size in sizes:
        subset = master_workload[:size]
        for workers in worker_configs:
            rss_before_mb = proc_mem.memory_info().rss / (1024 * 1024)
            processor = BoundedBatchProcessor(auditor=auditor, repository=None, max_workers=workers)
            _, summary = processor.process_batch(subset, persist=False)
            rss_after_mb = proc_mem.memory_info().rss / (1024 * 1024)

            row = summary.to_dict()
            row["mode"] = "sequential" if workers == 1 else "concurrent"
            row["persistence"] = "in_memory"
            row["rss_after_mb"] = round(rss_after_mb, 2)
            row["rss_delta_mb"] = round(rss_after_mb - rss_before_mb, 2)
            audit_results.append(row)
            print(
                f"[In-Memory] N={size:4d} | workers={workers} | "
                f"elapsed={summary.total_elapsed_sec:.3f}s | "
                f"throughput={summary.throughput_calls_per_sec:.1f} calls/s | "
                f"p95={summary.p95_latency_ms:.2f}ms"
            )

    # SQLite-persisted batch benchmarks (100 and 500 calls)
    persisted_results: list[dict[str, Any]] = []
    for size in (100, 500):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / f"bench_{size}.db"
            engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
            init_db(engine)
            repo = AuditRepository(make_session_factory(engine))
            processor = BoundedBatchProcessor(auditor=auditor, repository=repo, max_workers=4)
            subset = [
                ConversationRecord(
                    call_id=f"DB-BENCH-{size}-{i:05d}",
                    source_type=c.source_type,
                    turns=c.turns,
                    raw_transcript=c.raw_transcript,
                )
                for i, c in enumerate(master_workload[:size])
            ]
            _, summary = processor.process_batch(subset, persist=True)
            row = summary.to_dict()
            row["mode"] = "concurrent_sqlite"
            row["persistence"] = "sqlite_wal"
            persisted_results.append(row)
            engine.dispose()
            print(
                f"[SQLite WAL] N={size:4d} | workers=4 | "
                f"elapsed={summary.total_elapsed_sec:.3f}s | "
                f"throughput={summary.throughput_calls_per_sec:.1f} calls/s | "
                f"p95={summary.p95_latency_ms:.2f}ms"
            )

    audio_pre_bench = benchmark_audio_preprocessing(n_files=20)
    print(f"[Audio Prep] {audio_pre_bench}")

    report = {
        "environment": env,
        "transcript_auditing_results": audit_results,
        "persisted_sqlite_results": persisted_results,
        "audio_preprocessing_benchmark": audio_pre_bench,
        "results": audit_results + persisted_results,
    }

    out_json = PROJECT_ROOT / "benchmarks" / "benchmark_results.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark report to {out_json}")
    return report


if __name__ == "__main__":
    run_benchmarks()
