"""CowCareAI FastAPI application.

Run:  .venv\\Scripts\\python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
"""
import logging
from contextlib import asynccontextmanager
import os
import platform
import re
import shutil
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend import config
from backend.database import db
from backend.services import alerts, jobs
from backend.services.model_registry import registry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("cowcare.api")

@asynccontextmanager
async def lifespan(_app):
    startup()
    yield


app = FastAPI(title="CowCareAI API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])

JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")
ARTIFACTS = {"video": ("annotated.mp4", "video/mp4"), "detections": ("detections.csv", "text/csv"),
             "result": ("result.json", "application/json"), "alert_frame": ("alert_frame.jpg", "image/jpeg")}
STARTED = time.time()


def _warmup():
    """Load every model once in the background so the first job does not pay the load cost."""
    t0 = time.time()
    for name, fn in (("cnn14", registry.cnn14), ("stress", lambda: registry.audio_classifier("audio_stress")),
                     ("call_type", lambda: registry.audio_classifier("audio_call_type")),
                     ("detector", registry.detector), ("behavior", registry.behavior_heads),
                     ("crop_embedder", registry.crop_embedder)):
        try:
            fn()
        except Exception:
            log.exception("warm-up failed for %s", name)
    log.info("models warmed up in %.1fs", time.time() - t0)


def startup():
    db.init_db()
    jobs.start_worker()
    if not os.environ.get("COWCARE_NO_WARMUP"):
        import threading
        threading.Thread(target=_warmup, name="cowcare-warmup", daemon=True).start()
    log.info("CowCareAI API ready; ffmpeg=%s telegram=%s", bool(shutil.which("ffmpeg")), alerts.telegram_configured())


def _job_or_404(job_id):
    if not JOB_ID_RE.match(job_id):
        raise HTTPException(400, "invalid job id")
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    return job


async def _save_upload(f: UploadFile, kind: str, dest_dir: Path):
    ext = Path(f.filename or "").suffix.lower()
    allowed = config.VIDEO_EXTS if kind == "video" else config.AUDIO_EXTS
    if ext not in allowed:
        raise HTTPException(415, f"unsupported {kind} type '{ext}'. Allowed: {sorted(allowed)}")
    limit = (config.MAX_VIDEO_MB if kind == "video" else config.MAX_AUDIO_MB) * 1024 * 1024
    dest = dest_dir / f"{kind}{ext}"  # server-chosen name; the client filename is never used as a path
    size = 0
    with open(dest, "wb") as out:
        while chunk := await f.read(1 << 20):
            size += len(chunk)
            if size > limit:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"{kind} exceeds {limit // (1024 * 1024)} MB")
            out.write(chunk)
    if size == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, f"{kind} file is empty")
    return dest, Path(f.filename).name[:200], size


@app.post("/api/jobs", status_code=202)
async def create_job(video: UploadFile | None = File(None), audio: UploadFile | None = File(None)):
    if not video and not audio:
        raise HTTPException(400, "upload at least one file: 'video' and/or 'audio'")
    job_id = uuid.uuid4().hex
    up = config.UPLOADS_DIR / job_id
    up.mkdir(parents=True)
    try:
        v = await _save_upload(video, "video", up) if video else None
        a = await _save_upload(audio, "audio", up) if audio else None
    except HTTPException:
        shutil.rmtree(up, ignore_errors=True)
        raise
    db.create_job(job_id, video_name=v[1] if v else None, video_path=str(v[0]) if v else None,
                  audio_name=a[1] if a else None, audio_path=str(a[0]) if a else None)
    jobs.enqueue(job_id)
    return {"job_id": job_id, "status": "queued", "video": bool(v), "audio": bool(a)}


@app.get("/api/jobs")
def list_jobs(limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
              source: str | None = Query(None, pattern="^(upload|cctv)$")):
    rows, total = db.list_jobs(limit, offset, source=source)
    return {"total": total, "items": rows}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = _job_or_404(job_id)
    job.pop("video_path", None)
    job.pop("audio_path", None)
    return job


@app.get("/api/jobs/{job_id}/status")
def job_status(job_id: str):
    j = _job_or_404(job_id)
    return {k: j.get(k) for k in ("id", "status", "stage", "progress", "error", "updated_at", "runtime_s")}


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    j = _job_or_404(job_id)
    if j["status"] == "running":
        raise HTTPException(409, "job is running")
    shutil.rmtree(config.JOBS_DIR / job_id, ignore_errors=True)
    shutil.rmtree(config.UPLOADS_DIR / job_id, ignore_errors=True)
    db.delete_job(job_id)
    return {"deleted": job_id}


def _range_stream(path: Path, start: int, end: int, chunk=1 << 20):
    with open(path, "rb") as f:
        f.seek(start)
        left = end - start + 1
        while left > 0:
            data = f.read(min(chunk, left))
            if not data:
                break
            left -= len(data)
            yield data


@app.get("/api/jobs/{job_id}/artifacts/{name}")
def artifact(job_id: str, name: str, request: Request, download: bool = False):
    _job_or_404(job_id)
    if name not in ARTIFACTS:
        raise HTTPException(404, "unknown artifact")
    fname, mime = ARTIFACTS[name]
    path = (config.JOBS_DIR / job_id / fname).resolve()
    if config.JOBS_DIR.resolve() not in path.parents or not path.exists():
        raise HTTPException(404, "artifact not available")
    size = path.stat().st_size
    headers = {"Accept-Ranges": "bytes"}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="cowcare_{job_id[:8]}_{fname}"'
    rng = request.headers.get("range")
    if rng and (m := re.match(r"bytes=(\d*)-(\d*)", rng)):
        start = int(m.group(1)) if m.group(1) else max(0, size - int(m.group(2) or 0))
        end = int(m.group(2)) if m.group(1) and m.group(2) else size - 1
        if start >= size or end < start:
            return JSONResponse({"detail": "range not satisfiable"}, status_code=416,
                                headers={"Content-Range": f"bytes */{size}"})
        end = min(end, size - 1)
        headers.update({"Content-Range": f"bytes {start}-{end}/{size}", "Content-Length": str(end - start + 1)})
        return StreamingResponse(_range_stream(path, start, end), status_code=206, media_type=mime, headers=headers)
    return FileResponse(path, media_type=mime, headers=headers)


@app.get("/api/models")
def models():
    return registry.status()


@app.get("/api/health")
def health():
    import torch
    st = registry.status()
    return {
        "status": "ok", "uptime_s": round(time.time() - STARTED, 1),
        "ffmpeg": bool(shutil.which("ffmpeg")), "ffprobe": bool(shutil.which("ffprobe")),
        "ffmpeg_help": None if shutil.which("ffmpeg") else
        "Install FFmpeg: winget install Gyan.FFmpeg (or download from https://www.gyan.dev/ffmpeg/builds/) "
        "and add its bin folder to PATH, then restart the server.",
        "telegram_configured": alerts.telegram_configured(),
        "models_available": {k: v["available"] for k, v in st.items()},
        "device": "cpu", "cuda_available": torch.cuda.is_available(), "torch": torch.__version__,
        "cpu_threads": torch.get_num_threads(), "python": platform.python_version(), "platform": platform.platform(),
        "db": str(config.DB_PATH), **db.stats(),
    }


@app.post("/api/jobs/{job_id}/alert/send")
def send_job_alert(job_id: str):
    j = _job_or_404(job_id)
    if j["status"] != "completed":
        raise HTTPException(409, "job is not completed")
    try:
        return alerts.send_job_alert_now(job_id)
    except ValueError as e:
        raise HTTPException(409, str(e))


@app.get("/api/alerts")
def list_alerts(limit: int = Query(100, ge=1, le=500)):
    return {"items": db.list_alerts(limit), "telegram_configured": alerts.telegram_configured(),
            "rule": {"name": alerts.RULE, "stress_threshold": config.ALERT_STRESS_THRESHOLD,
                     "hfc_threshold": config.ALERT_HFC_THRESHOLD, "cooldown_s": config.ALERT_COOLDOWN_S}}


@app.get("/api/telegram/status")
def telegram_status():
    return {"configured": alerts.telegram_configured(),
            "missing": [k for k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID") if not os.environ.get(k)]}


@app.post("/api/telegram/test")
def telegram_test():
    return alerts.send_test_alert()


@app.post("/api/maintenance/cleanup")
def cleanup(older_than_days: int = Query(7, ge=1)):
    """Delete finished jobs (uploads + outputs + DB rows) older than N days."""
    cutoff = time.time() - older_than_days * 86400
    removed = []
    rows, _ = db.list_jobs(limit=10000)
    for j in rows:
        if j["status"] in ("completed", "failed") and time.mktime(time.strptime(j["created_at"][:19],
                                                                                "%Y-%m-%dT%H:%M:%S")) < cutoff:
            shutil.rmtree(config.JOBS_DIR / j["id"], ignore_errors=True)
            shutil.rmtree(config.UPLOADS_DIR / j["id"], ignore_errors=True)
            db.delete_job(j["id"])
            removed.append(j["id"])
    return {"removed": len(removed)}


# Serve the built React app (frontend/dist) at / when present.
_dist = config.PROJECT_ROOT / "frontend" / "dist"
if _dist.exists():
    app.mount("/assets", StaticFiles(directory=_dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404)
        f = (_dist / path).resolve()
        if path and _dist.resolve() in f.parents and f.is_file():
            return FileResponse(f)
        return FileResponse(_dist / "index.html")
