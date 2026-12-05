"""API, upload validation, job processing and video-serving tests.

Uses real dataset files as inputs (one CowRumIA clip, one CBVD-5 video). The video
test processes a 10 s clip end-to-end (~20-40 s on CPU).
"""
import shutil
import time
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import config
from backend.api.main import app

CR = pd.read_csv(config.MANIFEST_DIR / "cowrumia.csv")
AUDIO_FILE = Path(CR[(CR.split == "test") & (CR.label == "stressed")].path.iloc[0])
VIDEO_FILE = config.CBVD_ROOT / "videos" / "videos" / "196.mp4"  # held-out TEST video (all 5 behaviours)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def wait(client, job_id, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = client.get(f"/api/jobs/{job_id}/status").json()
        if s["status"] in ("completed", "failed"):
            return client.get(f"/api/jobs/{job_id}").json()
        time.sleep(0.5)
    raise TimeoutError(job_id)


def test_health(client):
    r = client.get("/api/health").json()
    assert r["status"] == "ok" and r["device"] == "cpu"
    assert r["telegram_configured"] is False
    assert set(r["models_available"]) >= {"audio_stress", "audio_call_type", "cow_detector", "behavior"}


def test_models_endpoint(client):
    r = client.get("/api/models").json()
    assert r["audio_stress"]["available"] and r["audio_stress"]["test_metrics"]["macro_f1"] > 0


def test_upload_requires_a_file(client):
    assert client.post("/api/jobs").status_code == 400


def test_upload_rejects_bad_type(client):
    r = client.post("/api/jobs", files={"audio": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_upload_rejects_empty(client):
    r = client.post("/api/jobs", files={"audio": ("empty.wav", b"", "audio/wav")})
    assert r.status_code == 400


def test_invalid_job_id(client):
    assert client.get("/api/jobs/not-a-job-id").status_code == 400
    assert client.get("/api/jobs/%2e%2e%2f%2e%2e%2fetc/artifacts/video").status_code in (400, 404)
    assert client.get("/api/jobs/" + "0" * 32).status_code == 404
    assert client.get("/api/jobs/" + "0" * 32 + "/artifacts/video").status_code == 404


def test_corrupt_audio_fails_gracefully(client):
    r = client.post("/api/jobs", files={"audio": ("bad.wav", b"RIFF0000WAVEjunkjunk", "audio/wav")})
    j = wait(client, r.json()["job_id"])
    assert j["status"] == "failed" and j["result"]["audio"]["status"] == "failed"
    assert j["result"]["combined"]["available"] is False


def test_audio_only_job(client):
    with open(AUDIO_FILE, "rb") as f:
        r = client.post("/api/jobs", files={"audio": (AUDIO_FILE.name, f, "audio/wav")})
    assert r.status_code == 202
    j = wait(client, r.json()["job_id"])
    assert j["status"] == "completed", j.get("error")
    a = j["result"]["audio"]
    assert a["models"]["stress"]["prediction"] in ("stressed", "calm")
    assert a["models"]["call_type"]["prediction"] in ("HFC", "LFC")
    assert j["result"]["video"]["status"] == "not_provided"
    assert j["result"]["combined"]["available"] is False       # require_both policy
    assert j["result"]["alert"]["status"] in ("not_triggered", "not_configured")
    client.delete(f"/api/jobs/{j['id']}")


def test_missing_model_is_reported(client, monkeypatch):
    from backend.services import model_registry
    monkeypatch.setitem(model_registry.AUDIO_MODELS, "audio_call_type", Path("does/not/exist.joblib"))
    with open(AUDIO_FILE, "rb") as f:
        r = client.post("/api/jobs", files={"audio": (AUDIO_FILE.name, f, "audio/wav")})
    j = wait(client, r.json()["job_id"])
    assert j["status"] == "completed"
    assert j["result"]["audio"]["models"]["call_type"]["available"] is False
    assert j["result"]["audio"]["models"]["stress"]["available"] is True
    client.delete(f"/api/jobs/{j['id']}")


@pytest.mark.skipif(not VIDEO_FILE.exists(), reason="CBVD-5 test video not found")
def test_video_and_audio_job_and_range_serving(client):
    with open(VIDEO_FILE, "rb") as v, open(AUDIO_FILE, "rb") as a:
        r = client.post("/api/jobs", files={"video": (VIDEO_FILE.name, v, "video/mp4"),
                                            "audio": (AUDIO_FILE.name, a, "audio/wav")})
    j = wait(client, r.json()["job_id"])
    assert j["status"] == "completed", j.get("error")
    vres = j["result"]["video"]
    assert vres["status"] == "completed" and vres["detection"]["frames_analysed"] > 0
    assert vres["encoder"].startswith("ffmpeg")
    assert j["result"]["combined"]["available"] is True
    url = f"/api/jobs/{j['id']}/artifacts/video"
    full = client.get(url)
    assert full.status_code == 200 and full.headers["content-type"] == "video/mp4"
    assert full.content[4:8] == b"ftyp"
    part = client.get(url, headers={"Range": "bytes=0-1023"})
    assert part.status_code == 206 and len(part.content) == 1024
    assert part.headers["content-range"].startswith("bytes 0-1023/")
    assert client.get(url, headers={"Range": "bytes=999999999-"}).status_code == 416
    assert client.get(f"/api/jobs/{j['id']}/artifacts/detections").status_code == 200
    assert client.get(f"/api/jobs/{j['id']}/artifacts/secret").status_code == 404
    client.delete(f"/api/jobs/{j['id']}")


@pytest.mark.skipif(not VIDEO_FILE.exists(), reason="CBVD-5 test video not found")
def test_video_without_ffmpeg_falls_back(tmp_path, monkeypatch):
    from backend.services import video_service
    real_which = shutil.which
    monkeypatch.setattr(video_service.shutil, "which", lambda n: None if n in ("ffmpeg", "ffprobe") else real_which(n))
    res = video_service.analyze_video(VIDEO_FILE, tmp_path)
    assert res["encoder"].startswith("opencv") and (tmp_path / "annotated.mp4").stat().st_size > 0


def test_telegram_test_not_configured(client):
    r = client.post("/api/telegram/test").json()
    assert r["configured"] is False and r["sent"] is False
