"""Background job execution.

One worker thread processes jobs sequentially: with ~7 GB RAM and a CPU-only machine,
running two video analyses at once would be slower overall and risk swapping. API
requests only enqueue work and return immediately; progress is written to SQLite.
"""
import json
import logging
import queue
import threading
import time
import traceback

from backend import config
from backend.database import db
from backend.services import alerts, scoring
from backend.services.model_registry import registry

log = logging.getLogger("cowcare.jobs")
_q: "queue.Queue[str]" = queue.Queue()
_worker = None


def job_dir(job_id):
    d = config.JOBS_DIR / job_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def enqueue(job_id):
    _q.put(job_id)


def start_worker():
    global _worker
    if _worker and _worker.is_alive():
        return
    for jid in db.queued_jobs():  # resume jobs queued before a restart
        _q.put(jid)
    _worker = threading.Thread(target=_loop, name="cowcare-worker", daemon=True)
    _worker.start()


def _loop():
    while True:
        jid = _q.get()
        try:
            run_job(jid)
        except Exception:
            log.exception("job %s crashed", jid)
        finally:
            _q.task_done()


def run_job(job_id):
    job = db.get_job(job_id)
    if not job or job["status"] != "queued":
        return
    t0 = time.time()
    db.update_job(job_id, status="running", stage="starting", progress=0.01, model_versions=registry.versions())
    out = job_dir(job_id)
    has_v, has_a = bool(job["video_path"]), bool(job["audio_path"])
    span_v = 0.75 if (has_v and has_a) else 1.0

    def prog(base, span):
        def f(frac, stage):
            db.update_job(job_id, progress=round(base + span * frac, 4), stage=stage)
        return f

    result = dict(job_id=job_id, video=None, audio=None)
    errors = []
    if has_v:
        try:
            from backend.services.video_service import analyze_video
            result["video"] = analyze_video(job["video_path"], out, prog(0.0, span_v * 0.98))
        except Exception as e:
            log.exception("video failed for %s", job_id)
            result["video"] = dict(status="failed", error=f"{type(e).__name__}: {e}")
            errors.append(f"video: {e}")
    else:
        result["video"] = dict(status="not_provided")
    if has_a:
        try:
            from backend.services.audio_service import analyze_audio
            base = span_v if has_v else 0.0
            result["audio"] = analyze_audio(job["audio_path"], prog(base, (1 - base) * 0.98),
                                            source=job.get("source") or "upload")
        except Exception as e:
            log.exception("audio failed for %s", job_id)
            result["audio"] = dict(status="failed", error=f"{type(e).__name__}: {e}")
            errors.append(f"audio: {e}")
    else:
        result["audio"] = dict(status="not_provided")

    result["combined"] = scoring.combined_score(result["video"], result["audio"])
    alert = dict(status="not_evaluated", reason="no audio")
    if has_a and result["audio"].get("status") == "completed":
        try:
            alert = alerts.process_job_alert(job_id, job["audio_path"], result["audio"], result["video"])
        except Exception as e:
            log.exception("alert failed")
            alert = dict(status="failed", reason=str(e))
    result["alert"] = alert
    ok_any = any((result[m] or {}).get("status") == "completed" for m in ("video", "audio"))
    status = "completed" if ok_any else "failed"
    runtime = round(time.time() - t0, 2)
    (out / "result.json").write_text(json.dumps(result, indent=2, default=str))
    db.update_job(job_id, status=status, stage="done" if ok_any else "failed", progress=1.0, result=result,
                  alert_status=alert.get("status"), error="; ".join(errors) or None, runtime_s=runtime)
    log.info("job %s %s in %.1fs", job_id, status, runtime)


def run_job_sync(job_id):
    """For tests / CLI: run a queued job in the current thread."""
    try:
        run_job(job_id)
    except Exception:
        db.update_job(job_id, status="failed", error=traceback.format_exc()[-500:])
