"""Telegram alerts with rule evaluation, cooldown and de-duplication.

Rule "stress_and_high_frequency_call" fires when at least one active 2 s audio window has
  P(stressed) >= ALERT_STRESS_THRESHOLD  AND  P(HFC) >= ALERT_HFC_THRESHOLD.
Both scores come from the same window, so the condition refers to the same sound.
De-duplication: the same audio file (SHA-256) does not trigger the rule again within ALERT_DEDUP_WINDOW_S (10 min).
Cooldown: after a sent alert, the rule is muted for ALERT_COOLDOWN_S seconds.
When a video was analysed, the annotated frame with the most cows is attached (sendPhoto).
Secrets come only from TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID environment variables.
"""
import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path

import cv2
import requests

from backend import config
from backend.database import db

log = logging.getLogger("cowcare.alerts")
RULE = "stress_and_high_frequency_call"


def telegram_configured():
    return bool(config.TELEGRAM_BOT_TOKEN and config.TELEGRAM_CHAT_ID)


def send_telegram(text, photo=None):
    """Send a text message, or a photo with the text as caption (falls back to text if the photo fails)."""
    if not telegram_configured():
        return False, "Telegram not configured (set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)"
    base = f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}"
    if photo and Path(photo).exists() and len(text) <= 1024:  # Telegram caption limit
        try:
            with open(photo, "rb") as f:
                r = requests.post(f"{base}/sendPhoto", data={"chat_id": config.TELEGRAM_CHAT_ID, "caption": text},
                                  files={"photo": ("cowcare_alert.jpg", f, "image/jpeg")}, timeout=30)
            if r.status_code == 200 and r.json().get("ok"):
                return True, None
            log.warning("sendPhoto failed (%s); falling back to text", r.status_code)
        except requests.RequestException as e:
            log.warning("sendPhoto network error %s; falling back to text", type(e).__name__)
    try:
        r = requests.post(f"{base}/sendMessage",
                          json={"chat_id": config.TELEGRAM_CHAT_ID, "text": text}, timeout=15)
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if r.status_code == 200 and body.get("ok"):
            return True, None
        return False, f"Telegram API error {r.status_code}: {body.get('description', r.text[:200])}"
    except requests.RequestException as e:
        return False, f"network error: {type(e).__name__}"  # never echo the URL (contains the token)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def alert_snapshot(job_id, video_result):
    """Save the annotated video frame with the most detected cows as alert_frame.jpg (None if no video)."""
    if not video_result or video_result.get("status") != "completed":
        return None
    src = config.JOBS_DIR / job_id / video_result.get("annotated_video", "annotated.mp4")
    out = config.JOBS_DIR / job_id / "alert_frame.jpg"
    if not src.exists():
        return None
    counts = video_result.get("counts_timeline") or []
    t = max(counts, key=lambda c: c["cows"])["time_s"] if counts else 0.0
    try:
        cap = cv2.VideoCapture(str(src))
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        cap.release()
        if ok and cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 88]):
            return out
    except Exception:
        log.exception("could not create alert snapshot")
    return None


def evaluate_rule(audio_result):
    """Return list of windows that satisfy the rule (empty if not met / not evaluable)."""
    if not audio_result or audio_result.get("status") != "completed":
        return [], "audio not analysed"
    models = audio_result.get("models", {})
    s, c = models.get("stress", {}), models.get("call_type", {})
    if not (s.get("available") and c.get("available")):
        return [], "stress and call-type models are both required"
    ps, pc = f"p_{s['positive_label']}", f"p_{c['positive_label']}"
    hits = [w for w in audio_result.get("timeline", [])
            if w.get("active") and w.get(ps) is not None and w.get(pc) is not None
            and w[ps] >= config.ALERT_STRESS_THRESHOLD and w[pc] >= config.ALERT_HFC_THRESHOLD]
    return hits, None


def process_job_alert(job_id, audio_path, audio_result, video_result=None):
    hits, reason = evaluate_rule(audio_result)
    if not hits:
        return dict(rule=RULE, triggered=False, status="not_triggered", reason=reason or "criteria not met")
    dedup_key = f"{RULE}:{file_sha256(audio_path)[:32]}"
    best = max(hits, key=lambda w: min(w.get("p_stressed", 0), w.get("p_HFC", 0)))
    lines = [
        "CowCareAI monitoring alert (experimental)",
        f"Job: {job_id}",
        f"Rule: audio stress >= {config.ALERT_STRESS_THRESHOLD:.2f} AND high-frequency call >= {config.ALERT_HFC_THRESHOLD:.2f}",
        f"Matching 2 s windows: {len(hits)} (strongest at {best['start_s']}-{best['end_s']} s: "
        f"stress {best.get('p_stressed', 0):.2f}, HFC {best.get('p_HFC', 0):.2f})",
    ]
    if video_result and video_result.get("status") == "completed":
        d = video_result.get("detection", {})
        lines.append(f"Video: {d.get('unique_tracks', 0)} tracked cows, max {d.get('max_cows_in_frame', 0)} per frame")
    lines.append("Vocalisation-based screening only - not a diagnosis.")
    msg = "\n".join(lines)
    snapshot = alert_snapshot(job_id, video_result)

    if db.alert_sent_with_key(dedup_key, within_s=config.ALERT_DEDUP_WINDOW_S):
        status, err = "duplicate", (f"this audio file already triggered an alert in the last "
                                    f"{config.ALERT_DEDUP_WINDOW_S // 60} min")
    elif not telegram_configured():
        status, err = "not_configured", "Telegram not configured"
    else:
        last = db.last_sent_alert(RULE)
        age = None
        if last:
            age = (datetime.now(timezone.utc) - datetime.fromisoformat(last["created_at"])).total_seconds()
        if age is not None and age < config.ALERT_COOLDOWN_S:
            status, err = "cooldown", f"previous alert {age:.0f} s ago (cooldown {config.ALERT_COOLDOWN_S} s)"
        else:
            ok, err = send_telegram(msg, photo=snapshot)
            status = "sent" if ok else "failed"
    db.add_alert(job_id, RULE, dedup_key, status, msg, err)
    return dict(rule=RULE, triggered=True, status=status, reason=err, matching_windows=len(hits), message=msg,
                snapshot=snapshot.name if snapshot else None)


def send_test_alert():
    ok, err = send_telegram("CowCareAI test alert: Telegram is configured correctly.")
    status = "test" if ok else ("not_configured" if not telegram_configured() else "failed")
    db.add_alert(None, "test", None, status, "test message", err)
    return dict(configured=telegram_configured(), sent=ok, error=err)


RESENDABLE = {"cooldown", "failed", "not_configured", "duplicate"}


def send_job_alert_now(job_id):
    """Send a triggered alert that was held back (cooldown / duplicate / failed / not configured) because the
    user clicked "Send this alert now". Manual sends skip cooldown and de-duplication (no flood risk); a job whose
    alert is already 'sent' is refused. Returns the updated alert dict, or raises ValueError with a reason."""
    job = db.get_job(job_id)
    alert = ((job or {}).get("result") or {}).get("alert") or {}
    if not alert.get("triggered"):
        raise ValueError("the alert rule was not triggered for this job")
    if alert.get("status") not in RESENDABLE:
        raise ValueError(f"alert status is '{alert.get('status')}' - nothing to send")
    dedup_key = f"{RULE}:{file_sha256(job['audio_path'])[:32]}"
    if not telegram_configured():
        raise ValueError("Telegram not configured (set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env and restart)")
    snap = config.JOBS_DIR / job_id / alert["snapshot"] if alert.get("snapshot") else None
    ok, err = send_telegram(alert["message"], photo=snap)
    status = "sent" if ok else "failed"
    db.add_alert(job_id, RULE, dedup_key, status, alert["message"], err or "sent manually from the dashboard")
    alert.update(status=status, reason=err or "sent manually from the dashboard")
    result = job["result"]
    result["alert"] = alert
    db.update_job(job_id, result=result, alert_status=status)
    (config.JOBS_DIR / job_id / "result.json").write_text(__import__("json").dumps(result, indent=2, default=str))
    return alert
