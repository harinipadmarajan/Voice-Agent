"""Bounded concurrent batch processor with error isolation, retries, and latency telemetry."""

from __future__ import annotations

import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from src.config import get_settings
from src.database.repository import AuditRepository
from src.engine.auditor import SafetyAuditor
from src.engine.schemas import AuditResult, AuditStatus, ConversationRecord
from src.logging_config import get_logger

logger = get_logger("processing.worker")


@dataclass
class BatchExecutionSummary:
    """Telemetry for a concurrent batch auditing execution."""

    batch_id: str
    total_submitted: int
    processed_count: int
    duplicate_prevented_count: int
    failed_count: int
    worker_count: int
    total_elapsed_sec: float
    throughput_calls_per_sec: float
    avg_latency_ms: float
    median_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    error_rate: float
    executed_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    k = (len(sorted_values) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_values) - 1)
    if f == c:
        return sorted_values[f]
    return sorted_values[f] + (sorted_values[c] - sorted_values[f]) * (k - f)


class BoundedBatchProcessor:
    """Executes safety audits concurrently over a bounded worker pool with per-job error isolation."""

    _history_lock = threading.Lock()
    _recent_batches: list[dict[str, Any]] = []

    def __init__(
        self,
        auditor: SafetyAuditor,
        repository: Optional[AuditRepository] = None,
        max_workers: Optional[int] = None,
        max_retries: Optional[int] = None,
        retry_backoff_sec: Optional[float] = None,
    ) -> None:
        settings = get_settings()
        self.auditor = auditor
        self.repository = repository
        self.max_workers = max(1, max_workers if max_workers is not None else settings.max_workers)
        self.max_retries = max(0, max_retries if max_retries is not None else settings.job_max_retries)
        self.retry_backoff_sec = (
            retry_backoff_sec if retry_backoff_sec is not None else settings.retry_backoff_sec
        )

    @classmethod
    def get_recent_batches(cls) -> list[dict[str, Any]]:
        with cls._history_lock:
            return list(cls._recent_batches)

    @classmethod
    def record_batch_summary(cls, summary: BatchExecutionSummary) -> None:
        with cls._history_lock:
            cls._recent_batches.insert(0, summary.to_dict())
            del cls._recent_batches[50:]

    def _run_single_job(
        self,
        conversation: ConversationRecord,
        allow_reprocess: bool = False,
        job_hook: Optional[Callable[[ConversationRecord], None]] = None,
    ) -> tuple[AuditResult, bool, float, Optional[str]]:
        """Audit and optionally persist one conversation with retry on transient failures."""
        t0 = time.perf_counter()
        last_exc: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            try:
                if job_hook is not None:
                    job_hook(conversation)
                result = self.auditor.audit(conversation)
                duplicate_prevented = False
                if self.repository is not None:
                    result, duplicate_prevented = self.repository.save_audit(
                        conversation, result, allow_reprocess=allow_reprocess
                    )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return result, duplicate_prevented, latency_ms, None
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    f"Job attempt {attempt + 1} failed for call_id={conversation.call_id}: {exc}"
                )
                if attempt < self.max_retries and self.retry_backoff_sec > 0:
                    time.sleep(self.retry_backoff_sec * (attempt + 1))

        # Isolate failure: return explicit ERROR AuditResult instead of crashing batch
        latency_ms = (time.perf_counter() - t0) * 1000.0
        err_msg = f"Worker failed after {self.max_retries + 1} attempts: {last_exc}"
        fallback_error = AuditResult(
            call_id=conversation.call_id,
            audit_status=AuditStatus.ERROR,
            violation_detected=False,
            detection_method="worker_error_isolation",
            review_required=True,
            error_message=err_msg,
            processing_time_ms=round(latency_ms, 3),
            content_hash=conversation.content_hash(),
            source_type=conversation.source_type,
        )
        return fallback_error, False, latency_ms, err_msg

    def process_batch(
        self,
        conversations: list[ConversationRecord],
        allow_reprocess: bool = False,
        persist: bool = True,
        job_hook: Optional[Callable[[ConversationRecord], None]] = None,
    ) -> tuple[list[AuditResult], BatchExecutionSummary]:
        """Process a batch of conversations using bounded worker concurrency."""
        batch_id = f"BATCH-{int(time.time() * 1000)}"
        start = time.perf_counter()

        if not conversations:
            summary = BatchExecutionSummary(
                batch_id=batch_id,
                total_submitted=0,
                processed_count=0,
                duplicate_prevented_count=0,
                failed_count=0,
                worker_count=self.max_workers,
                total_elapsed_sec=0.0,
                throughput_calls_per_sec=0.0,
                avg_latency_ms=0.0,
                median_latency_ms=0.0,
                p95_latency_ms=0.0,
                p99_latency_ms=0.0,
                error_rate=0.0,
            )
            return [], summary

        original_repo = self.repository
        if not persist:
            self.repository = None

        results_by_idx: dict[int, AuditResult] = {}
        latencies_ms: list[float] = []
        dup_count = 0
        fail_count = 0

        try:
            workers = min(self.max_workers, len(conversations))
            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_map = {
                    executor.submit(
                        self._run_single_job,
                        conv,
                        allow_reprocess,
                        job_hook,
                    ): idx
                    for idx, conv in enumerate(conversations)
                }
                for future in as_completed(future_map):
                    idx = future_map[future]
                    try:
                        res, is_dup, lat_ms, err = future.result()
                        results_by_idx[idx] = res
                        latencies_ms.append(lat_ms)
                        if is_dup:
                            dup_count += 1
                        if err is not None or res.audit_status == AuditStatus.ERROR:
                            fail_count += 1
                    except Exception as exc:
                        conv = conversations[idx]
                        fail_count += 1
                        results_by_idx[idx] = AuditResult(
                            call_id=conv.call_id,
                            audit_status=AuditStatus.ERROR,
                            violation_detected=False,
                            detection_method="worker_future_exception",
                            review_required=True,
                            error_message=f"Unhandled future error: {exc}",
                            content_hash=conv.content_hash(),
                            source_type=conv.source_type,
                        )
        finally:
            self.repository = original_repo

        ordered_results = [results_by_idx[i] for i in range(len(conversations))]
        total_elapsed = max(1e-6, time.perf_counter() - start)
        sorted_lat = sorted(latencies_ms)
        total_n = len(conversations)

        summary = BatchExecutionSummary(
            batch_id=batch_id,
            total_submitted=total_n,
            processed_count=total_n - fail_count,
            duplicate_prevented_count=dup_count,
            failed_count=fail_count,
            worker_count=min(self.max_workers, total_n),
            total_elapsed_sec=round(total_elapsed, 4),
            throughput_calls_per_sec=round(total_n / total_elapsed, 2),
            avg_latency_ms=round(statistics.mean(sorted_lat), 3) if sorted_lat else 0.0,
            median_latency_ms=round(statistics.median(sorted_lat), 3) if sorted_lat else 0.0,
            p95_latency_ms=round(_percentile(sorted_lat, 95.0), 3),
            p99_latency_ms=round(_percentile(sorted_lat, 99.0), 3),
            error_rate=round(fail_count / total_n, 4) if total_n else 0.0,
        )
        self.record_batch_summary(summary)
        return ordered_results, summary
