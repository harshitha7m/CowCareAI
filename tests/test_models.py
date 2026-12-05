"""Model loading, scoring policy and alert-rule unit tests."""
import numpy as np
import pytest

from backend import config
from backend.services import alerts, scoring
from backend.services.model_registry import registry


def test_audio_classifiers_load_and_predict():
    for name, dim in (("audio_stress", None), ("audio_call_type", None)):
        clf = registry.audio_classifier(name)
        assert clf is not None, f"{name} missing - run backend.training.train_audio"
        meta = clf["meta"]
        d = 2048 if meta["features"] == "cnn14" else 221
        p = clf["model"].predict_proba(np.zeros((3, d), np.float32))
        assert p.shape == (3, 2)
        assert 0 < meta["threshold"] < 1


def test_cnn14_loads_strict_and_embeds():
    emb = registry.cnn14()
    e, t = emb.embed_with_tags(np.zeros((2, int(config.AUDIO_WINDOW_S * config.AUDIO_SR)), np.float32))
    assert e.shape == (2, 2048) and t.shape == (2, 527)


def test_behavior_heads_classes():
    h = registry.behavior_heads()
    assert h is not None, "behaviour heads missing - run backend.training.train_behavior"
    assert set(h["primary"].classes_) == {"Standing", "Lying_Down", "Foraging", "Drinking_Water", "Rumination"}
    assert set(h["posture"].classes_) == {"stand", "lying"}
    assert h["primary"].predict_proba(np.zeros((1, 1280), np.float32)).shape == (1, 5)


def test_detector_loads():
    from backend.services.video_service import cow_class_id
    det = registry.detector()
    assert det is not None and cow_class_id(det) in det.names
    assert len(det.names) == 1 or det.names[cow_class_id(det)] == "cow"


# ---------- scoring policy ----------
VIDEO_OK = {"status": "completed", "behavior": {"available": True, "observation_fractions":
                                                  {"Standing": 0.5, "Foraging": 0.5}}}
AUDIO_OK = {"status": "completed", "models": {"stress": {"available": True, "file_probability_positive": 0.8}}}


def test_combined_score_both():
    c = scoring.combined_score(VIDEO_OK, AUDIO_OK)
    assert c["available"] and c["score"] == pytest.approx(0.7 * 0.5 + 0.3 * 0.8)


def test_combined_score_missing_modality_is_not_zero(monkeypatch):
    c = scoring.combined_score(VIDEO_OK, {"status": "not_provided"})
    assert not c["available"] and c["score"] is None and c["audio_component"] is None
    monkeypatch.setattr(config, "SCORE_MISSING_POLICY", "renormalize")
    c = scoring.combined_score(VIDEO_OK, {"status": "failed"})
    assert c["available"] and c["single_modality"] and c["score"] == pytest.approx(0.5)


# ---------- alert rule ----------
def _audio(ps, ph):
    return {"status": "completed",
            "models": {"stress": {"available": True, "positive_label": "stressed"},
                       "call_type": {"available": True, "positive_label": "HFC"}},
            "timeline": [{"start_s": 0, "end_s": 2, "active": True, "p_stressed": ps, "p_HFC": ph}]}


def test_rule_requires_both_conditions():
    assert alerts.evaluate_rule(_audio(0.9, 0.9))[0]
    assert not alerts.evaluate_rule(_audio(0.9, 0.1))[0]
    assert not alerts.evaluate_rule(_audio(0.1, 0.9))[0]


def test_alert_dedup_and_cooldown(tmp_path, monkeypatch):
    from backend.database import db
    db.init_db()
    f = tmp_path / "a.wav"
    f.write_bytes(b"RIFF-test-audio")
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "x")
    monkeypatch.setattr(config, "TELEGRAM_CHAT_ID", "y")
    sent = []
    monkeypatch.setattr(alerts, "send_telegram", lambda text, photo=None: (sent.append(text), (True, None))[1])
    r1 = alerts.process_job_alert("job1", f, _audio(0.95, 0.95))
    r2 = alerts.process_job_alert("job2", f, _audio(0.95, 0.95))          # same file -> duplicate
    g = tmp_path / "b.wav"
    g.write_bytes(b"RIFF-other-audio")
    r3 = alerts.process_job_alert("job3", g, _audio(0.95, 0.95))          # new file within cooldown
    assert (r1["status"], r2["status"], r3["status"]) == ("sent", "duplicate", "cooldown")
    assert len(sent) == 1


def test_alert_not_configured(tmp_path):
    from backend.database import db
    db.init_db()
    f = tmp_path / "c.wav"
    f.write_bytes(b"RIFF-third")
    assert alerts.process_job_alert("job4", f, _audio(0.95, 0.95))["status"] == "not_configured"


def test_send_held_back_alert_now(tmp_path, monkeypatch):
    from backend.database import db
    db.init_db()
    audio = tmp_path / "held.wav"
    audio.write_bytes(b"RIFF-held-back-audio")
    monkeypatch.setattr(config, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "x")
    monkeypatch.setattr(config, "TELEGRAM_CHAT_ID", "y")
    sent = []
    monkeypatch.setattr(alerts, "send_telegram", lambda text, photo=None: (sent.append(text), (True, None))[1])
    jid = "f" * 32
    (tmp_path / jid).mkdir()
    db.create_job(jid, audio_name="held.wav", audio_path=str(audio))
    db.update_job(jid, status="completed", result={"job_id": jid, "alert": {
        "rule": alerts.RULE, "triggered": True, "status": "cooldown", "message": "msg", "snapshot": None}})
    out = alerts.send_job_alert_now(jid)
    assert out["status"] == "sent" and sent == ["msg"]
    assert db.get_job(jid)["alert_status"] == "sent"
    with pytest.raises(ValueError):          # already sent -> not again
        alerts.send_job_alert_now(jid)
    db.update_job(jid, result={"job_id": jid, "alert": {"triggered": False, "status": "not_triggered"}})
    with pytest.raises(ValueError):          # rule never triggered
        alerts.send_job_alert_now(jid)


def test_dedup_window_expires_and_duplicate_can_be_sent_by_hand(tmp_path, monkeypatch):
    from backend.database import db
    db.init_db()
    f = tmp_path / "again.wav"
    f.write_bytes(b"RIFF-same-file-twice")
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "x")
    monkeypatch.setattr(config, "TELEGRAM_CHAT_ID", "y")
    monkeypatch.setattr(config, "ALERT_COOLDOWN_S", 0)
    monkeypatch.setattr(alerts, "send_telegram", lambda text, photo=None: (True, None))
    assert alerts.process_job_alert("dupA", f, _audio(0.95, 0.95))["status"] == "sent"
    assert alerts.process_job_alert("dupB", f, _audio(0.95, 0.95))["status"] == "duplicate"   # within 10 min
    monkeypatch.setattr(config, "ALERT_DEDUP_WINDOW_S", 0)                                        # window over
    assert alerts.process_job_alert("dupC", f, _audio(0.95, 0.95))["status"] == "sent"
    assert "duplicate" in alerts.RESENDABLE
