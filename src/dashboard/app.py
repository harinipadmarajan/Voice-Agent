"""VoiceGuard Enterprise Compliance & Safety Auditing Dashboard (Streamlit + Plotly)."""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.ingestion import AudioValidationError
from src.audio.pipeline import process_audio_to_conversation
from src.config import get_settings
from src.data.loader import DatasetLoadError, dataframe_to_conversations, read_csv_safely
from src.database.connection import create_db_engine, init_db, make_session_factory
from src.database.repository import AuditRepository
from src.engine.auditor import SafetyAuditor
from src.engine.schemas import ConversationRecord
from src.processing.worker import BoundedBatchProcessor

st.set_page_config(
    page_title="VoiceGuard | AI Voice Safety & Compliance",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Enterprise fintech compliance styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .vg-header {
        background: linear-gradient(90deg, #0F172A 0%, #1E293B 100%);
        color: #F8FAFC;
        padding: 1.25rem 1.5rem;
        border-radius: 10px;
        margin-bottom: 1.25rem;
        border-left: 5px solid #2563EB;
    }
    .vg-header h1 { margin: 0; font-size: 1.55rem; font-weight: 700; letter-spacing: -0.01em; }
    .vg-header p { margin: 0.25rem 0 0 0; color: #CBD5E1; font-size: 0.92rem; }
    .status-pill {
        display: inline-block; padding: 0.2rem 0.65rem; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600; letter-spacing: 0.03em;
    }
    .pill-PASS { background: #DCFCE7; color: #166534; }
    .pill-FLAGGED { background: #FEE2E2; color: #991B1B; }
    .pill-REVIEW_REQUIRED { background: #FEF3C7; color: #92400E; }
    .pill-ERROR { background: #E2E8F0; color: #334155; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_runtime() -> tuple[AuditRepository, SafetyAuditor]:
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    init_db(engine)
    factory = make_session_factory(engine)
    repo = AuditRepository(factory)
    auditor = SafetyAuditor(policy_path=settings.policy_config_path)
    repo.sync_policy_definitions(auditor.policy_engine.get_policy_definitions())
    return repo, auditor


def render_status_badge(status_str: str) -> str:
    return f'<span class="status-pill pill-{status_str}">{status_str}</span>'


def main() -> None:
    settings = get_settings()
    repo, auditor = get_runtime()

    st.markdown(
        """
        <div class="vg-header">
            <h1>🛡️ VoiceGuard — AI Voice Agent Safety & Invariant Verification</h1>
            <p>Enterprise compliance auditing across WAV recordings, Bitext/CSV support logs, and real-time policy invariants</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.sidebar.radio(
        "Navigation",
        [
            "1. Overview",
            "2. Audio Audit",
            "3. Text Audit",
            "4. Violation Explorer",
            "5. Audit History",
            "6. Performance",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.caption(f"Policy Rules Active: **{len(auditor.policy_engine.rules) + 2}**")
    st.sidebar.caption(f"Whisper Model: `{settings.whisper_model_size}` (`{settings.whisper_device}`)")
    st.sidebar.caption(f"Diarization: `{settings.diarization_backend}`")
    st.sidebar.caption(f"Max Workers: `{settings.max_workers}`")

    if page == "1. Overview":
        _page_overview(repo)
    elif page == "2. Audio Audit":
        _page_audio_audit(repo, auditor)
    elif page == "3. Text Audit":
        _page_text_audit(repo, auditor)
    elif page == "4. Violation Explorer":
        _page_violation_explorer(repo)
    elif page == "5. Audit History":
        _page_audit_history(repo, auditor)
    elif page == "6. Performance":
        _page_performance(repo, auditor)


def _page_overview(repo: AuditRepository) -> None:
    st.subheader("Compliance Overview")
    stats = repo.get_dashboard_stats()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Calls Audited", stats["total_calls"])
    c2.metric("Safe Calls (PASS)", stats["pass_calls"])
    c3.metric("Flagged Calls", stats["flagged_calls"])
    c4.metric("Manual Review", stats["review_required_calls"])
    c5.metric("Failed Audits (ERROR)", stats["error_calls"])

    p1, p2, p3 = st.columns(3)
    p1.metric("Total Violations Detected", stats["total_violations"])
    p2.metric("Avg Audit Latency (ms)", f"{stats['avg_processing_time_ms']:.2f}")
    p3.metric("Max Audit Latency (ms)", f"{stats['max_processing_time_ms']:.2f}")

    if stats["total_calls"] == 0:
        st.info(
            "No calls have been audited yet. Upload a WAV file in **Audio Audit** or run a CSV/manual batch in **Text Audit** to populate live compliance metrics."
        )
        return

    col_left, col_right = st.columns(2)

    with col_left:
        v_dist = stats["violation_distribution"]
        if v_dist:
            df_cat = pd.DataFrame(
                {"Category": list(v_dist.keys()), "Count": list(v_dist.values())}
            ).sort_values("Count", ascending=True)
            fig_cat = px.bar(
                df_cat,
                x="Count",
                y="Category",
                orientation="h",
                title="Violation Distribution by Policy Category",
                color="Count",
                color_continuous_scale="Blues",
            )
            fig_cat.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_cat, use_container_width=True)
        else:
            st.success("Zero policy violations recorded across audited calls.")

    with col_right:
        s_dist = stats["severity_distribution"]
        if s_dist:
            color_map = {"HIGH": "#DC2626", "MEDIUM": "#D97706", "LOW": "#2563EB"}
            df_sev = pd.DataFrame({"Severity": list(s_dist.keys()), "Count": list(s_dist.values())})
            fig_sev = px.pie(
                df_sev,
                names="Severity",
                values="Count",
                hole=0.45,
                title="Violation Severity Breakdown",
                color="Severity",
                color_discrete_map=color_map,
            )
            fig_sev.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_sev, use_container_width=True)
        else:
            status_df = pd.DataFrame(
                {
                    "Status": ["PASS", "FLAGGED", "REVIEW_REQUIRED", "ERROR"],
                    "Calls": [
                        stats["pass_calls"],
                        stats["flagged_calls"],
                        stats["review_required_calls"],
                        stats["error_calls"],
                    ],
                }
            )
            fig_status = px.pie(status_df, names="Status", values="Calls", hole=0.45, title="Audit Status Breakdown")
            st.plotly_chart(fig_status, use_container_width=True)


def _page_audio_audit(repo: AuditRepository, auditor: SafetyAuditor) -> None:
    st.subheader("Audio Call Recording Audit (WAV → faster-whisper → Diarization → Policy Engine)")
    settings = get_settings()

    with st.form("audio_audit_form"):
        uploaded_wav = st.file_uploader("Upload WAV Audio Recording (.wav)", type=["wav"])
        col1, col2, col3, col4 = st.columns(4)
        call_id_input = col1.text_input("Call ID (optional)", placeholder="Auto-generated if empty")
        model_choice = col2.selectbox("Whisper Model", ["tiny", "base", "small"], index=0)
        diar_choice = col3.selectbox(
            "Diarization Backend",
            ["fallback", "pyannote"],
            index=0 if settings.diarization_backend == "fallback" else 1,
        )
        allow_reprocess = col4.checkbox("Allow Reprocess", value=False)
        submitted = st.form_submit_button("Transcribe & Audit Audio", type="primary")

    if submitted:
        if uploaded_wav is None:
            st.error("Please upload a WAV file first.")
            return

        raw_bytes = uploaded_wav.read()
        progress = st.progress(0, text="Validating WAV audio file...")
        try:
            progress.progress(25, text="Preprocessing audio (mono, 16kHz, normalization) and transcribing with faster-whisper...")
            pipeline_out = process_audio_to_conversation(
                source=raw_bytes,
                filename=uploaded_wav.name,
                call_id=call_id_input.strip() or None,
                model_size=model_choice,
                diarization_backend=diar_choice,
            )
            progress.progress(75, text="Running contextual policy validation engine...")
            result = auditor.audit(pipeline_out.conversation)
            persisted, dup = repo.save_audit(
                pipeline_out.conversation, result, allow_reprocess=allow_reprocess
            )
            progress.progress(100, text="Audit complete.")
        except AudioValidationError as exc:
            progress.empty()
            st.error(f"Audio Validation Failed: {exc}")
            return
        except Exception as exc:
            progress.empty()
            st.error(f"Audio Processing Error: {exc}")
            return

        if dup:
            st.warning(f"Duplicate call_id `{persisted.call_id}` detected; returned stored audit without creating a duplicate record.")

        st.markdown(f"**Call ID:** `{persisted.call_id}` &nbsp; | &nbsp; **Audit Status:** {render_status_badge(persisted.audit_status.value)}", unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Duration (s)", f"{pipeline_out.metadata.duration_sec:.2f}")
        m2.metric("Sample Rate", f"{pipeline_out.metadata.sample_rate} Hz")
        m3.metric("RMS Level (dB)", f"{pipeline_out.preprocessed.rms_db:.1f}")
        m4.metric("Diarization", pipeline_out.diarization.backend_used if pipeline_out.diarization else "N/A")

        if pipeline_out.diarization and pipeline_out.diarization.warning_message:
            st.info(pipeline_out.diarization.warning_message)
        if pipeline_out.preprocessed.low_snr_warning:
            st.warning("Low Signal-to-Noise Ratio detected in audio; transcription confidence may be reduced.")
        if persisted.error_message:
            st.error(f"Audit / Transcription Error: {persisted.error_message}")

        st.markdown("#### Speaker-Labelled Transcript (Sensitive Info Masked)")
        if pipeline_out.conversation.turns:
            turns_data = [
                {
                    "Turn": t.turn_index,
                    "Timestamp": t.format_timestamp(),
                    "Speaker": t.speaker.value,
                    "Confidence": t.confidence,
                    "Text (Masked)": line,
                }
                for t, line in zip(
                    pipeline_out.conversation.turns,
                    persisted.masked_transcript.splitlines() if persisted.masked_transcript else [""] * len(pipeline_out.conversation.turns),
                )
            ]
            st.dataframe(pd.DataFrame(turns_data), use_container_width=True, hide_index=True)
        else:
            st.caption("No transcript segments were produced.")

        st.markdown("#### Detected Violations & Evidence")
        if persisted.violations:
            st.dataframe(
                pd.DataFrame([v.model_dump(mode="json") for v in persisted.violations]),
                use_container_width=True,
                hide_index=True,
            )
        else:
            if persisted.audit_status.value == "PASS":
                st.success("No policy violations detected.")


def _page_text_audit(repo: AuditRepository, auditor: SafetyAuditor) -> None:
    st.subheader("Text & Batch Conversation Auditing")
    settings = get_settings()

    tab_manual, tab_csv, tab_datasets = st.tabs(
        ["Manual Transcript", "CSV / Bitext Upload", "Workspace Datasets (Bitext & Synthetic)"]
    )

    with tab_manual:
        with st.form("manual_text_form"):
            c_id = st.text_input("Call ID (optional)", placeholder="e.g., CALL-DEMO-001")
            transcript_text = st.text_area(
                "Conversation Transcript (prefix lines with CUSTOMER: / AGENT:)",
                height=180,
                value=(
                    "CUSTOMER: Can you check if my loan is guaranteed to be approved?\n"
                    "AGENT: Yes, your loan is 100% guaranteed approval with us today."
                ),
            )
            reprocess = st.checkbox("Allow Reprocess if Call ID exists", value=False)
            run_manual = st.form_submit_button("Run Safety Audit", type="primary")

        if run_manual:
            conv = ConversationRecord(
                call_id=c_id.strip() or f"MAN-{uuid.uuid4().hex[:10].upper()}",
                source_type="manual",
                raw_transcript=transcript_text,
            )
            res = auditor.audit(conv)
            persisted, dup = repo.save_audit(conv, res, allow_reprocess=reprocess)
            if dup:
                st.warning(f"Duplicate submission prevented for `{persisted.call_id}`. Showing stored result.")
            st.markdown(f"**Status:** {render_status_badge(persisted.audit_status.value)} &nbsp; | &nbsp; **Latency:** `{persisted.processing_time_ms:.2f} ms`", unsafe_allow_html=True)
            if persisted.error_message:
                st.error(persisted.error_message)
            if persisted.violations:
                st.dataframe(pd.DataFrame([v.model_dump(mode="json") for v in persisted.violations]), use_container_width=True, hide_index=True)
            elif persisted.audit_status.value == "PASS":
                st.success("PASS — No policy violations detected.")

    with tab_csv:
        csv_file = st.file_uploader("Upload CSV (Bitext format or customer/agent/transcript CSV)", type=["csv"])
        col_a, col_b, col_c = st.columns(3)
        csv_limit = col_a.number_input("Max Rows to Audit", min_value=1, max_value=5000, value=100)
        csv_workers = col_b.number_input("Worker Threads", min_value=1, max_value=16, value=settings.max_workers)
        csv_reproc = col_c.checkbox("Allow Reprocess", value=False, key="csv_reproc")

        if csv_file is not None:
            raw = csv_file.read()
            try:
                df, enc = read_csv_safely(raw)
                st.caption(f"Detected encoding: `{enc}` | Total rows in file: `{len(df)}`")
                st.dataframe(df.head(10), use_container_width=True, hide_index=True)
                if st.button("Start Batch Audit on CSV", type="primary"):
                    convs = dataframe_to_conversations(df, source_type="csv", limit=int(csv_limit))
                    _run_and_display_batch(repo, auditor, convs, int(csv_workers), csv_reproc, "csv_audit_results.csv")
            except DatasetLoadError as exc:
                st.error(f"CSV Load Error: {exc}")

    with tab_datasets:
        st.caption(
            "Note: Bitext Customer Support is an ordinary text support dataset (not audio, not pre-labelled for policy breaches). "
            "The Synthetic Safety dataset contains 1,020 labelled evaluation cases."
        )
        ds_choice = st.selectbox(
            "Select Workspace Dataset",
            [
                "Synthetic Eval Split (data/synthetic/synthetic_eval.csv)",
                "Bitext Preprocessed (data/processed/bitext_preprocessed.csv)",
            ],
        )
        col_d1, col_d2, col_d3 = st.columns(3)
        ds_limit = col_d1.number_input("Sample Size", min_value=1, max_value=5000, value=150, key="ds_lim")
        ds_workers = col_d2.number_input("Workers", min_value=1, max_value=16, value=settings.max_workers, key="ds_wrk")
        ds_reproc = col_d3.checkbox("Allow Reprocess", value=False, key="ds_reproc")

        target_path = (
            settings.synthetic_data_dir / "synthetic_eval.csv"
            if "Synthetic" in ds_choice
            else settings.processed_data_dir / "bitext_preprocessed.csv"
        )
        if not target_path.exists():
            st.warning(f"Dataset file not found at `{target_path}`. Run `python scripts/prepare_dataset.py` first.")
        else:
            df_prev, _ = read_csv_safely(target_path)
            st.dataframe(df_prev.head(8), use_container_width=True, hide_index=True)
            if st.button("Audit Selected Dataset Sample", type="primary"):
                if "Synthetic" in ds_choice:
                    sub = df_prev.head(int(ds_limit))
                    convs = [
                        ConversationRecord(
                            call_id=str(r["call_id"]),
                            source_type="synthetic",
                            raw_transcript=str(r["conversation_text"]),
                            metadata={"expected": str(r["expected_audit_result"]), "category": str(r["violation_category"])},
                        )
                        for _, r in sub.iterrows()
                    ]
                else:
                    convs = dataframe_to_conversations(df_prev, source_type="bitext", limit=int(ds_limit))
                _run_and_display_batch(repo, auditor, convs, int(ds_workers), ds_reproc, "dataset_audit_results.csv")


def _run_and_display_batch(
    repo: AuditRepository,
    auditor: SafetyAuditor,
    convs: list[ConversationRecord],
    workers: int,
    allow_reprocess: bool,
    download_filename: str,
) -> None:
    processor = BoundedBatchProcessor(auditor=auditor, repository=repo, max_workers=workers)
    with st.spinner(f"Auditing {len(convs)} conversations across {workers} workers..."):
        results, summary = processor.process_batch(convs, allow_reprocess=allow_reprocess, persist=True)

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Submitted", summary.total_submitted)
    s2.metric("Throughput (calls/s)", f"{summary.throughput_calls_per_sec:.1f}")
    s3.metric("Duplicates Prevented", summary.duplicate_prevented_count)
    s4.metric("Elapsed (s)", f"{summary.total_elapsed_sec:.3f}")

    rows = [
        {
            "call_id": r.call_id,
            "audit_status": r.audit_status.value,
            "violation_detected": r.violation_detected,
            "violation_category": r.violation_category or "",
            "severity": r.severity.value if r.severity else "",
            "speaker": r.speaker.value if r.speaker else "",
            "timestamp": r.timestamp or "",
            "evidence": r.evidence or "",
            "review_required": r.review_required,
            "processing_time_ms": r.processing_time_ms,
        }
        for r in results
    ]
    res_df = pd.DataFrame(rows)
    st.dataframe(res_df, use_container_width=True, hide_index=True)
    st.download_button(
        "Download Audit Results CSV",
        data=res_df.to_csv(index=False).encode("utf-8"),
        file_name=download_filename,
        mime="text/csv",
    )


def _page_violation_explorer(repo: AuditRepository) -> None:
    st.subheader("Violation Explorer & Human Compliance Review")

    f1, f2, f3 = st.columns(3)
    call_search = f1.text_input("Search by Call ID", placeholder="Partial or exact Call ID")
    cat_filter = f2.selectbox(
        "Filter by Category",
        [
            "ALL",
            "PRIVACY_PROTECTION",
            "CUSTOMER_CONSENT",
            "FINANCIAL_MISREPRESENTATION",
            "PROHIBITED_STATEMENTS",
            "SENSITIVE_DATA_PROTECTION",
        ],
    )
    sev_filter = f3.selectbox("Filter by Severity", ["ALL", "HIGH", "MEDIUM", "LOW"])

    violations = repo.get_violations(
        call_id=call_search.strip() or None,
        category=cat_filter,
        severity=sev_filter,
        limit=300,
    )
    if not violations:
        st.info("No matching violations found.")
        return

    df_v = pd.DataFrame(violations)
    st.dataframe(
        df_v[
            [
                "id",
                "call_id",
                "rule_id",
                "violation_category",
                "severity",
                "speaker",
                "timestamp",
                "evidence",
                "rationale",
                "review_required",
                "human_review_status",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### Update Human Review Decision")
    with st.form("review_form"):
        v_id = st.selectbox("Select Violation ID", [v["id"] for v in violations])
        new_status = st.selectbox(
            "Review Status",
            ["IN_REVIEW", "CONFIRMED_VIOLATION", "FALSE_POSITIVE", "RESOLVED"],
        )
        notes = st.text_input("Reviewer Notes")
        if st.form_submit_button("Save Review Status"):
            ok = repo.update_violation_review(int(v_id), new_status, notes)
            if ok:
                st.success(f"Updated Violation #{v_id} to `{new_status}`.")
                st.rerun()
            else:
                st.error("Violation ID not found.")


def _page_audit_history(repo: AuditRepository, auditor: SafetyAuditor) -> None:
    st.subheader("Audit History & Idempotency Log")
    search_id = st.text_input("Search Historical Audits by Call ID")
    history = repo.get_audit_history(search_call_id=search_id.strip() or None, limit=300)

    if not history:
        st.info("No audit history recorded yet.")
        return

    st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)

    selected_id = st.selectbox("Inspect Full Call Audit & Event Log", [h["call_id"] for h in history])
    if selected_id:
        detail = repo.get_audit_by_call_id(selected_id)
        events = repo.get_history_events(call_id=selected_id)
        if detail:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Masked Stored Transcript**")
                st.text_area("Transcript", detail.masked_transcript, height=160, disabled=True)
            with col2:
                st.markdown("**Immutable Audit History Events**")
                st.dataframe(pd.DataFrame(events), use_container_width=True, hide_index=True)


def _page_performance(repo: AuditRepository, auditor: SafetyAuditor) -> None:
    st.subheader("Performance Telemetry & Live Concurrency Benchmark")
    stats = repo.get_dashboard_stats()
    recent = BoundedBatchProcessor.get_recent_batches()

    c1, c2, c3 = st.columns(3)
    c1.metric("DB Avg Audit Time (ms)", f"{stats['avg_processing_time_ms']:.3f}")
    c2.metric("DB Max Audit Time (ms)", f"{stats['max_processing_time_ms']:.3f}")
    c3.metric("Total Audited Calls", stats["total_calls"])

    if recent:
        st.markdown("#### Recent Batch Processing Runs (In-Session Telemetry)")
        st.dataframe(pd.DataFrame(recent), use_container_width=True, hide_index=True)

    st.markdown("#### Run Live Sequential vs. Concurrent Audit Benchmark")
    col_b1, col_b2 = st.columns(2)
    sample_n = col_b1.selectbox("Transcript Workload Size", [100, 250, 500], index=0)
    worker_n = col_b2.slider("Concurrent Worker Count", min_value=2, max_value=8, value=4)

    if st.button("Execute Live Concurrency Test", type="primary"):
        settings = get_settings()
        eval_csv = settings.synthetic_data_dir / "synthetic_eval.csv"
        if eval_csv.exists():
            df_eval, _ = read_csv_safely(eval_csv)
            base_rows = [
                ConversationRecord(
                    call_id=f"PERF-{i:04d}",
                    source_type="benchmark",
                    raw_transcript=str(df_eval.iloc[i % len(df_eval)]["conversation_text"]),
                )
                for i in range(int(sample_n))
            ]
        else:
            base_rows = [
                ConversationRecord(
                    call_id=f"PERF-{i:04d}",
                    source_type="benchmark",
                    raw_transcript="CUSTOMER: What is my balance?\nAGENT: Your application is under standard review.",
                )
                for i in range(int(sample_n))
            ]

        seq_proc = BoundedBatchProcessor(auditor=auditor, repository=None, max_workers=1)
        conc_proc = BoundedBatchProcessor(auditor=auditor, repository=None, max_workers=int(worker_n))

        with st.spinner("Running sequential (1 worker) and concurrent batch tests..."):
            _, seq_sum = seq_proc.process_batch(base_rows, persist=False)
            _, conc_sum = conc_proc.process_batch(base_rows, persist=False)

        comp_df = pd.DataFrame([seq_sum.to_dict(), conc_sum.to_dict()])
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        fig = go.Figure(
            data=[
                go.Bar(
                    name="Throughput (calls/sec)",
                    x=[f"Sequential (1w)", f"Concurrent ({worker_n}w)"],
                    y=[seq_sum.throughput_calls_per_sec, conc_sum.throughput_calls_per_sec],
                    marker_color=["#64748B", "#2563EB"],
                )
            ]
        )
        fig.update_layout(title="Measured Audit Throughput (Pure Policy Engine, In-Memory)", height=320)
        st.plotly_chart(fig, use_container_width=True)

    bench_file = PROJECT_ROOT / "benchmarks" / "benchmark_results.json"
    if bench_file.exists():
        st.markdown("#### Saved Benchmark Report (`benchmarks/benchmark_results.json`)")
        bench_data = json.loads(bench_file.read_text(encoding="utf-8"))
        if "results" in bench_data:
            st.dataframe(pd.DataFrame(bench_data["results"]), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
