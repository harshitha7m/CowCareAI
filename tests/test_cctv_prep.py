"""Phase 0 (CCTV preparation) tests: DB migration, stream-ready audio path, CCTV audio simulation."""
import sqlite3

import numpy as np
import pandas as pd

from backend import config
from backend.database import db
from backend.models.audio_features import SR, degrade_g711


def test_jobs_have_source_and_captured_at():
    db.init_db()
    cols = {r[1] for r in sqlite3.connect(config.DB_PATH).execute("PRAGMA table_info(jobs)")}
    assert {"source", "captured_at"} <= cols
    db.create_job("c" * 32, audio_name="seg.wav", audio_path="x", source="cctv", captured_at="2026-11-16T10:00:00+00:00")
    db.create_job("u" * 32, audio_name="up.wav", audio_path="y")
    cctv, n_cctv = db.list_jobs(source="cctv")
    assert n_cctv >= 1 and all(j["source"] == "cctv" for j in cctv)
    assert db.get_job("u" * 32)["source"] == "upload"           # default keeps uploads unchanged


def test_migration_adds_columns_to_old_database(tmp_path, monkeypatch):
    old = tmp_path / "old.sqlite3"
    con = sqlite3.connect(old)
    con.execute("CREATE TABLE jobs (id TEXT PRIMARY KEY, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, "
                "status TEXT NOT NULL, stage TEXT, progress REAL DEFAULT 0, video_name TEXT, video_path TEXT, "
                "audio_name TEXT, audio_path TEXT, model_versions TEXT, result TEXT, alert_status TEXT, error TEXT, "
                "runtime_s REAL)")
    con.execute("INSERT INTO jobs (id, created_at, updated_at, status) VALUES ('old', 't', 't', 'completed')")
    con.commit()
    con.close()
    monkeypatch.setattr(config, "DB_PATH", old)
    db.init_db()
    assert db.get_job("old")["source"] == "upload"


def test_degrade_g711_keeps_length_and_removes_high_frequencies():
    t = np.arange(SR * 2) / SR
    y = (0.3 * np.sin(2 * np.pi * 300 * t) + 0.3 * np.sin(2 * np.pi * 6000 * t)).astype(np.float32)
    d = degrade_g711(y)
    assert d.shape == y.shape and d.dtype == np.float32
    spec = np.abs(np.fft.rfft(d))
    freqs = np.fft.rfftfreq(len(d), 1 / SR)
    low = spec[(freqs > 250) & (freqs < 350)].max()
    high = spec[(freqs > 5900) & (freqs < 6100)].max()
    assert high < 0.05 * low                                     # 6 kHz cannot pass an 8 kHz channel


def test_analyze_waveform_matches_file_analysis():
    from backend.services.audio_service import analyze_audio, analyze_waveform, decode_audio
    cr = pd.read_csv(config.MANIFEST_DIR / "cowrumia.csv")
    path = cr[cr.split == "test"].path.iloc[0]
    a = analyze_audio(path)
    b = analyze_waveform(decode_audio(path))
    for k in ("stress", "call_type"):
        assert abs(a["models"][k]["file_probability_positive"] - b["models"][k]["file_probability_positive"]) < 1e-9
    assert a["windows_total"] == b["windows_total"]


def test_cctv_audio_uses_camera_trained_stress_model():
    from backend.services.audio_service import analyze_audio
    from backend.services.model_registry import registry
    cctv = registry.audio_classifier("audio_stress_cctv")
    if cctv is None:
        import pytest
        pytest.skip("models/audio_stress_cctv not trained")
    cr = pd.read_csv(config.MANIFEST_DIR / "cowrumia.csv")
    path = cr[cr.split == "test"].path.iloc[0]
    up = analyze_audio(path, source="upload")["models"]["stress"]
    cam = analyze_audio(path, source="cctv")["models"]["stress"]
    assert up["version"] == registry.audio_classifier("audio_stress")["meta"]["version"]
    assert cam["version"] == cctv["meta"]["version"] and cam["threshold"] == cctv["meta"]["threshold"]
