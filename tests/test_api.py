"""Integration tests for FastAPI endpoints."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

from fastapi.testclient import TestClient

from src.audio import transcription as tx_mod
from tests.conftest import make_wav_bytes


@dataclass
class _FakeSeg:
    start: float
    end: float
    text: str
    avg_logprob: float = -0.1
    no_speech_prob: float = 0.02


class _FakeWhisper:
    def transcribe(self, audio, beam_size=1, vad_filter=True, word_timestamps=False):
        return iter([_FakeSeg(0.0, 2.0, "Your loan is 100% guaranteed approval.")]), SimpleNamespace(
            language="en", language_probability=0.99
        )


def test_api_health_and_policies(api_client: TestClient) -> None:
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["database_ok"] is True
    assert body["policy_rules_loaded"] > 0

    pol = api_client.get("/api/v1/policies")
    assert pol.status_code == 200
    assert len(pol.json()) >= 10


def test_api_single_text_batch_history_and_stats(api_client: TestClient) -> None:
    # Single text audit
    resp = api_client.post(
        "/api/v1/audit/text",
        json={
            "call_id": "API-CALL-1",
            "transcript": "CUSTOMER: Hi\nAGENT: Your PAN is ABCDE1234F.",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["result"]["audit_status"] == "FLAGGED"
    assert data["duplicate_prevented"] is False
    assert "ABCDE1234F" not in data["result"]["evidence"]

    # Duplicate submission
    resp_dup = api_client.post(
        "/api/v1/audit/text",
        json={"call_id": "API-CALL-1", "transcript": "AGENT: Safe text."},
    )
    assert resp_dup.status_code == 200
    assert resp_dup.json()["duplicate_prevented"] is True

    # Batch audit
    batch_resp = api_client.post(
        "/api/v1/audit/batch",
        json={
            "max_workers": 2,
            "calls": [
                {"call_id": "API-B-1", "transcript": "AGENT: We cannot guarantee approval."},
                {"call_id": "API-B-2", "transcript": "AGENT: Guaranteed 0% interest for everyone."},
            ],
        },
    )
    assert batch_resp.status_code == 200
    assert batch_resp.json()["summary"]["total_submitted"] == 2

    # Retrieve single audit, violations, review, history, stats
    get_res = api_client.get("/api/v1/audits/API-CALL-1")
    assert get_res.status_code == 200
    assert get_res.json()["call_id"] == "API-CALL-1"

    viols = api_client.get("/api/v1/violations").json()
    assert len(viols) >= 2
    rev = api_client.patch(
        f"/api/v1/violations/{viols[0]['id']}/review",
        json={"human_review_status": "CONFIRMED_VIOLATION", "reviewer_notes": "Checked"},
    )
    assert rev.status_code == 200

    hist = api_client.get("/api/v1/history").json()
    assert len(hist) == 3

    stats = api_client.get("/api/v1/stats").json()
    assert stats["total_calls"] == 3
    assert stats["flagged_calls"] == 2
    assert stats["pass_calls"] == 1


def test_api_csv_and_audio_upload_and_validation(monkeypatch, api_client: TestClient) -> None:
    csv_payload = (
        "instruction,response\n"
        "\"Can I cancel my order?\",\"Yes, please visit your portal to cancel.\"\n"
        "\"Will I get approved?\",\"Your loan is 100% guaranteed approval.\"\n"
    ).encode("utf-8")
    csv_resp = api_client.post(
        "/api/v1/audit/csv",
        files={"file": ("bitext_sample.csv", csv_payload, "text/csv")},
        data={"max_workers": "2"},
    )
    assert csv_resp.status_code == 200
    assert csv_resp.json()["summary"]["total_submitted"] == 2

    # Valid WAV upload
    monkeypatch.setattr(tx_mod, "_get_whisper_model", lambda *a, **k: _FakeWhisper())
    wav_bytes = make_wav_bytes(duration_sec=1.5)
    aud_resp = api_client.post(
        "/api/v1/audit/audio",
        files={"file": ("sample.wav", wav_bytes, "audio/wav")},
        data={"call_id": "API-AUD-1"},
    )
    assert aud_resp.status_code == 200
    assert aud_resp.json()["result"]["audit_status"] == "REVIEW_REQUIRED"

    # Corrupted audio upload rejected with 422
    bad_resp = api_client.post(
        "/api/v1/audit/audio",
        files={"file": ("corrupt.wav", b"not-a-wav-payload-12345", "audio/wav")},
    )
    assert bad_resp.status_code == 422
