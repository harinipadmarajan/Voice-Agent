# Problem 4 – AI Voice Agent Safety & Invariant Verification

**Candidate Name:** Harini P  
**Institution & Roll Identifier:** College of Engineering Guindy | 2023103520  
**GitHub Repository Link:** https://github.com/harinipadmarajan  
**Target Commit Hash:** dfa5241557c988d73f4ec5363d678958de92df22

---

## 1. Problem Definition

Autonomous financial and customer-support AI voice agents operating at 100,000 daily calls pose high compliance risk: unauthorized third-party disclosures, ignoring customer consent withdrawals, promising guaranteed loan approvals or 0% interest rates, coercive collection threats, and exposing unmasked PII (PAN, card numbers, phone numbers, emails, OTP/CVV/PIN). An auditing framework must process both raw WAV recordings and text logs through one deterministic, evidence-backed pipeline where failures never silently pass.

## 2. Solution Approach with Use Case

**VoiceGuard** converges dual ingestion paths—WAV audio (`soundfile` validation, 16 kHz mono preprocessing, `faster-whisper` timestamped ASR, modular diarization) and CSV/Bitext/manual text—into a single `SafetyAuditor` engine configured by `policies/policy_config.yaml`.

**Use Case:** During a loan call, a customer withdraws consent (`"I withdraw my consent, do not check my credit score"`), yet the agent replies `"I am running your credit check now."` VoiceGuard's stateful consent tracker detects the withdrawal, flags `CONS-FLOW-001` (`FLAGGED`, `HIGH` severity), captures timestamped evidence and rationale, masks PII, and persists one idempotent record for review.

## 3. User Interface Design

A 6-page **Streamlit + Plotly** compliance dashboard backed by SQLite:
1. **Overview:** Live totals (`PASS`, `FLAGGED`, `REVIEW_REQUIRED`, `ERROR`), category/severity charts, latency metrics.
2. **Audio Audit:** WAV upload, progress tracking, speaker-labelled masked transcript, violation evidence.
3. **Text Audit:** Manual entry, CSV/Bitext upload, dataset sampling, batch execution, CSV export.
4. **Violation Explorer:** Search/filter findings, inspect rationale, record human review decisions.
5. **Audit History:** Search calls, view masked transcripts and `DUPLICATE_PREVENTED` logs.
6. **Performance:** Live DB latency, batch telemetry, and in-app sequential vs. concurrent test runner.

## 4. System Architecture & Technical Approach

- **Engine (`src/engine/`):** `PolicyEngine` compiles YAML rules across all five categories (`PRIVACY_PROTECTION`, `CUSTOMER_CONSENT`, `FINANCIAL_MISREPRESENTATION`, `PROHIBITED_STATEMENTS`, `SENSITIVE_DATA_PROTECTION`). `ContextValidator` checks speaker scope (`CUSTOMER` utterances never trigger agent violations), clause-scoped negation/quoting cues, multi-turn consent state (`withdrawal` vs. `missing_evidence`), and `UNKNOWN` speaker uncertainty (`REVIEW_REQUIRED`).
- **Audio (`src/audio/`):** Validates RIFF/WAVE headers, size, duration, and silence; resamples via `scipy.signal.resample_poly`; runs `faster-whisper` (`tiny`, CPU `int8`); applies optional `pyannote.audio` or safe `UNKNOWN` fallback diarization.
- **API & Storage (`src/api/`, `src/database/`, `src/data/`):** FastAPI endpoints (`/health`, `/api/v1/audit/*`, `/audits/{id}`, `/violations`, `/history`, `/stats`, `/policies`) and SQLite WAL persistence across 6 tables. Bitext (26,872 ordinary support pairs, unlabelled for safety) is kept separate from 1,020 synthetic labelled safety conversations (714 dev / 306 eval, zero skeleton overlap).

## 5. Invariants, Concurrency & Edge Conditions

All 14 system invariants are verified in `tests/test_invariants.py`: unique `call_id` constraints, idempotent duplicate prevention, `ERROR` on failed/silent audio or empty transcripts (never `PASS`), customer-statement isolation, PII masking in outputs/logs, uncertain vs. confirmed separation, and `DatabasePersistenceError` on DB faults. `BoundedBatchProcessor` uses `ThreadPoolExecutor` with per-job error isolation and retries.

## 6. Empirical Benchmarks & Performance Metrics

Measured on Windows 10 (8 logical CPUs, 7.75 GB RAM, Python 3.11.9) via `python benchmarks/benchmark.py` (0% error rate):
- **In-Memory Auditing:**
  - 100 calls: `0.0708s` (`1,411.7` calls/s, 1w) vs. `0.0907s` (`1,103.1` calls/s, 4w)
  - 500 calls: `0.4425s` (`1,129.8` calls/s, 1w) vs. `0.3516s` (`1,421.9` calls/s, 8w)
  - 1,000 calls: `0.7047s` (`1,419.0` calls/s, 1w) vs. `0.8259s` (`1,210.8` calls/s, 8w)
  - 5,000 calls: `12.6736s` (`394.5` calls/s, 1w; P95 `5.885 ms`) vs. `7.4094s` (`674.8` calls/s, 8w; P95 `4.340 ms`)
- **SQLite WAL Persisted (4 workers):** 100 calls in `0.734s` (`136.2` calls/s); 500 calls in `4.476s` (`111.7` calls/s, P95 `59.589 ms`).
- **Audio Preprocessing:** 20 × 3.0s stereo WAVs validated and resampled in `0.3153s` (`63.43` clips/s, avg `15.761 ms`, P95 `23.849 ms`).
- **Verification:** `pytest -v` passed **51/51 tests**; synthetic evaluation matched **714/714 dev** and **306/306 eval**.

## 7. Trade-Off Analysis & Scalability Limits

Deterministic rules deliver explainability, zero API cost, and sub-millisecond median latency, but miss novel paraphrases outside configured patterns. Python's GIL constrains multi-thread CPU speedup on pure regex work, and SQLite serializes writes. Scaling to 100,000 calls/day (1.16 calls/s average; 10–30+ calls/s peaks) requires Kafka/RabbitMQ decoupling, stateless horizontal Python workers, GPU ASR pods, and PostgreSQL.

## 8. AI Assistance Audit Log

**Tools Used:** Gemini coding assistant for architecture scaffolding, implementation, and tests.

**Genuine Defect Diagnosed & Fixed:** Initial validation on the 714-example synthetic dev split yielded 86.27% accuracy because `PROH-001` threats (`"If you do not pay today, police officers will arrest you"`) were falsely suppressed as negations. Inspection revealed two bugs: the 80-character `prefix_window` crossed the comma boundary (treating `"do not pay"` as negating `"arrest"`), and `re.split` retained trailing periods, producing an empty post-period clause that fell back to the full sentence. Restricting negation checks to punctuation-stripped active clauses raised dev and eval accuracy to 100.00%.
