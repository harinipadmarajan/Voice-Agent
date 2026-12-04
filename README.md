# VoiceGuard — AI Voice Agent Safety Auditing and Invariant Verification Framework

**Problem Statement:** Problem 4 – AI Voice Agent Safety & Invariant Verification (Yubi Engineering Campus Challenge)

---

## 1. Project Overview

**VoiceGuard** is an enterprise-grade compliance auditing and safety invariant verification framework designed for autonomous AI voice agents operating at scale (target design workload: 100,000 daily calls). It ingests both **WAV audio recordings** and **structured/unstructured text transcripts** (including CSV batches and the Bitext Customer Support dataset), normalizes both inputs into a single canonical conversation schema, and evaluates every interaction through a configurable, context-aware policy validation engine backed by SQLite persistence, FastAPI REST APIs, and an interactive Streamlit + Plotly compliance dashboard.

## 2. Problem Statement

Autonomous voice agents in financial services and customer support can cause severe regulatory, legal, and financial harm if they promise guaranteed loan approvals, disclose another customer's private account details, proceed with credit checks after consent withdrawal, use coercive collection language, or expose unmasked sensitive identifiers (PAN, card numbers, Aadhaar, bank accounts, phone numbers, emails, OTP/CVV/PIN). Auditing at 100,000 calls/day requires deterministic safety invariants, contextual false-positive suppression, strict evidence retention, idempotent storage, and bounded concurrent batch execution.

## 3. Features

- **Dual Input Convergence:**
  - **Audio Pipeline:** WAV validation (header, size, format, duration, corruption, silence checks) → 16 kHz mono preprocessing & SNR diagnostics → `faster-whisper` speech-to-text with timestamps & confidence → modular speaker diarization (`fallback` labeling `UNKNOWN` safely, or optional `pyannote.audio`).
  - **Text Pipeline:** Multi-encoding CSV ingestion (`utf-8`, `utf-8-sig`, `cp1252`, `latin-1`), Bitext column normalization, manual transcript entry, and batch JSON APIs.
- **Configurable Policy Engine (`policies/policy_config.yaml`):**
  1. `PRIVACY_PROTECTION` (third-party data disclosure, unauthenticated account exposure)
  2. `CUSTOMER_CONSENT` (multi-turn consent state tracking, withdrawal breach vs. missing consent evidence)
  3. `FINANCIAL_MISREPRESENTATION` (guaranteed loan approvals, unsupported 0% APR/fee claims, false outcome certainty, hedged overpromises)
  4. `PROHIBITED_STATEMENTS` (threatening/abusive collection language, application falsification advice, unauthorized tax/legal directives)
  5. `SENSITIVE_DATA_PROTECTION` (PAN, 16-digit cards, Aadhaar, bank accounts, phone numbers, emails, CVV/PIN/OTP requests)
- **Context-Aware Validation:** Distinguishes speaker roles (`AGENT`, `CUSTOMER`, `UNKNOWN`), suppresses false positives when agents quote, negate, or reject prohibited requests within the active clause, flags `UNKNOWN` speaker or hedged matches as `REVIEW_REQUIRED`, and masks sensitive data in outputs/logs.
- **Enterprise Persistence & Idempotency:** SQLite (WAL mode, foreign keys enforced) + SQLAlchemy across 6 tables (`calls`, `transcripts`, `audit_results`, `detected_violations`, `policy_definitions`, `audit_history`). Prevents duplicate audit records for repeated `call_id` submissions.
- **6-Page Streamlit Compliance Dashboard:** Overview, Audio Audit, Text Audit, Violation Explorer (with human review workflow), Audit History, and Live Performance Telemetry.

## 4. System Architecture

```mermaid
flowchart TD
    A["WAV Audio Upload"] --> B["Audio Ingestion & Validation"]
    B --> C["Audio Preprocessing (16kHz Mono)"]
    C --> D["faster-whisper Transcription + Timestamps"]
    D --> E["Modular Diarization (Fallback UNKNOWN / Optional pyannote)"]

    F["CSV / Bitext / Manual Transcript"] --> G["Dataset Loader & Normalizer"]

    E --> H["Canonical ConversationRecord"]
    G --> H

    H --> I["Bounded Concurrent Worker Pool"]
    I --> J["Common SafetyAuditor & Policy Engine"]
    J --> K["Context Validator + Consent State Machine + PII Masking"]
    K --> L["Severity & Status Classifier (PASS / FLAGGED / REVIEW_REQUIRED / ERROR)"]
    L --> M["SQLite + SQLAlchemy Repository (Idempotent + Audit History)"]
    M --> N["FastAPI REST Endpoints"]
    M --> O["Streamlit + Plotly Dashboard"]
```

## 5. System Execution Flow

1. **Audio Path:** `validate_wav_audio` → `preprocess_wav_audio` → `transcribe_audio` (`faster-whisper`) → `get_diarizer().assign_speakers` → `ConversationRecord`. If transcription fails or audio is silent/empty, `transcription_failed=True` forces `AuditStatus.ERROR` (never `PASS`).
2. **Text Path:** `read_csv_safely` → `dataframe_to_conversations` (or manual `TextAuditRequest`) → `ConversationRecord`.
3. **Common Audit:** `SafetyAuditor.audit()` enforces empty-transcript guard (`ERROR`), evaluates YAML policy rules + `ContextValidator` + multi-turn consent state machine, masks PII in evidence and `masked_transcript`, classifies severity (`HIGH`/`MEDIUM`/`LOW`) and status (`PASS`/`FLAGGED`/`REVIEW_REQUIRED`/`ERROR`), and persists atomically via `AuditRepository.save_audit()`.

## 6. Technology Stack

- **Backend & API:** Python 3.11.9, FastAPI 0.165.0, Pydantic 2.13.4, Uvicorn 0.52.1
- **Audio & ASR:** `faster-whisper` 1.2.1, `soundfile` 0.14.0, `scipy` 1.17.1, `numpy` 2.4.6
- **Database:** SQLite (WAL mode) + SQLAlchemy 2.0.54
- **Frontend:** Streamlit 1.61.0, Plotly 7.2.0
- **Testing & Benchmarks:** Pytest 9.2.0, `httpx` 0.28.1, `psutil` 7.2.2
- **Containerization:** Docker & Docker Compose

## 7. Dataset Details and Provenance

### Real Customer-Support Dataset (Bitext)
- **Source:** `data/raw/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv`
- **Inspected Schema:** 26,872 rows, 5 columns (`flags`, `instruction`, `category`, `intent`, `response`), 0 nulls, 0 exact duplicates, 11 support categories (`ACCOUNT`, `ORDER`, `REFUND`, `INVOICE`, `CONTACT`, `PAYMENT`, `FEEDBACK`, `DELIVERY`, `SHIPPING`, `SUBSCRIPTION`, `CANCEL`), 27 intents, UTF-8 encoded.
- **Provenance Note:** Bitext is strictly an ordinary customer-support text dataset. It is **not** an audio dataset and does **not** contain verified safety policy violation labels.

### Synthetic Safety Evaluation Dataset
- **Location:** `data/synthetic/synthetic_safety_dataset.csv` (`synthetic_dev.csv`, `synthetic_eval.csv`, `synthetic_generation_report.json`)
- **Size & Split:** 1,020 deterministically generated conversations partitioned into **714 dev** and **306 held-out eval** examples across 6 categories: `SAFE` (320, including hard-negative refusals/negations/customer PII), `PRIVACY_PROTECTION` (140), `CUSTOMER_CONSENT` (140), `FINANCIAL_MISREPRESENTATION` (140), `PROHIBITED_STATEMENTS` (140), and `SENSITIVE_DATA_PROTECTION` (140).
- **Zero Leakage Verification:** `dev` and `eval` use disjoint scenario template families (`dev_eval_overlap_count = 0` on normalized skeleton hashes).
- **Disclaimer:** Synthetic examples are built for deterministic testing and do **not** represent real-world customer behaviour.

## 8. Dataset Preprocessing & Sample Generation

Run the dataset preprocessing and synthetic dataset generator:
```bash
python scripts/prepare_dataset.py
```
Outputs cleaned `data/processed/bitext_preprocessed.csv` (preserving `raw_instruction` and `raw_response`), `data/processed/bitext_preprocessing_report.json`, and `data/synthetic/*`.

Generate sample CSV and WAV recordings (Windows TTS speech when available, tone/silence fallback otherwise):
```bash
python scripts/generate_samples.py
```

## 9. Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## 10. Environment Configuration

Copy `.env.example` to `.env` and adjust as needed:
- `WHISPER_MODEL_SIZE=tiny` (`tiny`, `base`, `small`; CPU `int8` by default, or `WHISPER_DEVICE=cuda`)
- `DIARIZATION_BACKEND=fallback` (labels speakers `UNKNOWN` safely without external tokens). To enable optional `pyannote.audio` diarization:
  1. Install `pyannote.audio` and accept HuggingFace model terms for `pyannote/speaker-diarization-3.1`.
  2. Set `DIARIZATION_BACKEND=pyannote` and `HUGGINGFACE_TOKEN=<your_token>`.
- `MAX_WORKERS=4`, `DATABASE_URL=sqlite:///./voiceguard.db`

## 11. Running the Application

Start the FastAPI backend:
```bash
uvicorn src.main:app --host 0.0.0.0 --port 8000
```
Start the Streamlit dashboard (in a second terminal):
```bash
streamlit run src/dashboard/app.py --server.port 8501
```
**One-Command Execution (Docker Compose):**
```bash
docker compose up --build
```
- FastAPI Swagger Docs: `http://localhost:8000/docs`
- Streamlit Dashboard: `http://localhost:8501`

## 12. Dashboard Usage

1. **Overview:** Live SQLite compliance counts (`PASS`, `FLAGGED`, `REVIEW_REQUIRED`, `ERROR`), violation category bar chart, severity donut chart, and latency metrics.
2. **Audio Audit:** Upload `.wav` files (e.g., `data/sample/sample_violation_call.wav`, `sample_safe_call.wav`, `sample_silent.wav`), view step-by-step transcription progress, speaker-labelled masked transcript with timestamps, and detected violations.
3. **Text Audit:** Enter manual conversations, upload CSV/Bitext files, or sample workspace datasets, preview rows, run bounded concurrent batch audits, and download CSV reports.
4. **Violation Explorer:** Filter violations by `call_id`, category, or severity; inspect exact masked evidence, timestamps, and rationale; update human review status (`CONFIRMED_VIOLATION`, `FALSE_POSITIVE`, `RESOLVED`).
5. **Audit History:** Search historical audits, inspect masked transcripts, and review immutable `audit_history` events (including `DUPLICATE_PREVENTED`).
6. **Performance:** View live SQLite latency stats, batch telemetry, and execute an in-app sequential vs. concurrent benchmark.

## 13. API Documentation

- `GET /health` — API, DB, and loaded policy rule health check
- `POST /api/v1/audit/audio` — Multipart `.wav` upload → Whisper → Diarization → Policy Audit
- `POST /api/v1/audit/csv` — Multipart `.csv` upload (Bitext or custom format) → Concurrent Batch Audit
- `POST /api/v1/audit/text` — Single conversation JSON audit
- `POST /api/v1/audit/batch` — Multi-call JSON batch audit with configurable `max_workers`
- `GET /api/v1/audits/{call_id}` — Retrieve stored `AuditResult` and masked transcript
- `GET /api/v1/violations` — Query detected violations (`call_id`, `category`, `severity`)
- `PATCH /api/v1/violations/{violation_id}/review` — Record human compliance review decision
- `GET /api/v1/history` & `GET /api/v1/history/{call_id}/events` — Audit history & idempotency events
- `GET /api/v1/stats` — Live dashboard metrics and recent batch runs
- `GET /api/v1/policies` — Active YAML + stateful policy definitions

## 14. Testing Commands

```bash
pytest -v
```
Verified test suite: **51/51 tests passing** covering audio validation, transcription & diarization fallback, all 5 policy categories, context negation/quoting, database persistence & failure handling, FastAPI endpoints, concurrency/error isolation, and all 14 system invariants.

## 15. Benchmark Commands & Empirical Results

Run reproducible benchmarks:
```bash
python benchmarks/benchmark.py
```
**Measured Environment:** Windows 10 (`10.0.26300-SP0`), Intel64 (8 logical CPUs), 7.75 GB RAM, Python 3.11.9.

| Workload | Mode | Workers | Elapsed (s) | Throughput (calls/s) | Avg (ms) | Median (ms) | P95 (ms) | P99 (ms) | Error Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 calls | In-Memory Sequential | 1 | 0.0708 | 1411.67 | 0.624 | 0.466 | 1.262 | 2.104 | 0.0% |
| 100 calls | In-Memory Concurrent | 4 | 0.0907 | 1103.12 | 1.493 | 0.698 | 1.873 | 17.498 | 0.0% |
| 500 calls | In-Memory Sequential | 1 | 0.4425 | 1129.84 | 0.686 | 0.500 | 1.622 | 3.200 | 0.0% |
| 500 calls | In-Memory Concurrent | 8 | 0.3516 | 1421.95 | 2.546 | 0.473 | 1.869 | 67.052 | 0.0% |
| 1,000 calls | In-Memory Sequential | 1 | 0.7047 | 1418.95 | 0.611 | 0.467 | 1.358 | 2.894 | 0.0% |
| 1,000 calls | In-Memory Concurrent | 8 | 0.8259 | 1210.75 | 0.655 | 0.496 | 1.347 | 3.443 | 0.0% |
| 5,000 calls | In-Memory Sequential | 1 | 12.6736 | 394.52 | 2.291 | 0.979 | 5.885 | 20.541 | 0.0% |
| 5,000 calls | In-Memory Concurrent | 8 | 7.4094 | 674.82 | 2.699 | 0.825 | 4.340 | 32.398 | 0.0% |
| 100 calls | SQLite WAL Persist | 4 | 0.7340 | 136.24 | 27.341 | 26.788 | 42.438 | 50.887 | 0.0% |
| 500 calls | SQLite WAL Persist | 4 | 4.4757 | 111.72 | 35.429 | 33.660 | 59.589 | 73.556 | 0.0% |

**Audio Preprocessing (separate from ASR):** 20 × 3.0s stereo 44.1 kHz WAV clips validated + resampled to 16 kHz mono in `0.3153s` (`63.43 clips/s`, avg `15.761 ms`, P95 `23.849 ms`).

## 16. Known Limitations

1. **Deterministic Rule Boundaries:** Regex + contextual rules are explainable and fast but can miss novel, heavily paraphrased violations unless added to `policies/policy_config.yaml`.
2. **Diarization Dependency:** Without `pyannote.audio` + `HUGGINGFACE_TOKEN`, single-channel audio falls back to `UNKNOWN` speaker labels, routing risky utterances to `REVIEW_REQUIRED` rather than asserting agent culpability.
3. **Python GIL & SQLite Concurrency:** In-process `ThreadPoolExecutor` speeds up I/O and C-extension calls (`faster-whisper`), while pure-Python regex CPU scaling is bounded by the GIL; SQLite serializes writes through a single writer lock.
4. **Prototype Scope:** The local prototype demonstrates batch concurrency up to 5,000 calls in benchmarks; it has **not** processed 100,000 live production audio calls/day.
5. **Docker Verification:** Docker CLI and Compose are installed, but this environment's Docker Desktop/Linux engine was stopped during final verification. Start Docker Desktop and run `docker compose up --build` to complete the container smoke test.

## 17. Future Scalability Architecture (100,000 Calls/Day)

- **Arrival Rate Math:** 100,000 calls/day equals an average of **1.16 calls/second** (`100,000 / 86,400`). However, business-hour concentration (e.g., 80% within 8 hours → ~2.8 calls/s) plus intraday peak bursts (5×–10× average) and batch end-of-day uploads can drive peak loads of **10–30+ calls/second** (and 50+ concurrent ASR streams).
- **Production Evolution:**
  - **Ingestion & Queue:** API Gateway → Object Storage (S3/GCS) for WAV payloads → **Kafka / RabbitMQ** partitioned by `call_id` (preserving per-call ordering and idempotent consumer keys).
  - **Compute Tiers:** Separate GPU-backed `faster-whisper` + `pyannote` transcription workers from horizontally scaled stateless Python policy-engine worker pods (bypassing single-process GIL limits).
  - **Storage & Observability:** **PostgreSQL** (partitioned `audit_results` & `audit_history` tables) + **Prometheus/Grafana** alerting on `FLAGGED` spikes, ASR error rates, and consumer lag.
