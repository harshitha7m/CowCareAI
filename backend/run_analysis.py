"""Run one analysis job from the command line (same code path as the API worker).

Usage: python -m backend.run_analysis [--video PATH] [--audio PATH]
Inputs are copied into uploads/<job_id>/ exactly as the API would store them; results
appear in the dashboard's job list as well.
"""
import argparse
import json
import shutil
import uuid
from pathlib import Path

from backend import config
from backend.database import db
from backend.services import jobs


def submit_and_run(video=None, audio=None, source="upload", captured_at=None, move=False):
    """Create a job exactly as the API would (files placed in uploads/<job_id>/) and run it now.
    move=True moves the input instead of copying it (used for freshly recorded CCTV clips)."""
    db.init_db()
    job_id = uuid.uuid4().hex
    up = config.UPLOADS_DIR / job_id
    up.mkdir(parents=True)
    paths = {}
    for kind, src in (("video", video), ("audio", audio)):
        if src:
            dst = up / f"{kind}{Path(src).suffix.lower()}"
            if move and kind == "video" and audio == video:
                shutil.copyfile(src, dst)            # same file serves both inputs; keep it for the audio step
            elif move:
                shutil.move(str(src), dst)
            else:
                shutil.copyfile(src, dst)
            paths[kind] = (Path(src).name, str(dst))
    db.create_job(job_id, *(paths.get("video") or (None, None)), *(paths.get("audio") or (None, None)),
                  source=source, captured_at=captured_at)
    jobs.run_job_sync(job_id)
    return job_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video")
    ap.add_argument("--audio")
    ap.add_argument("--source", choices=["upload", "cctv"], default="upload")
    a = ap.parse_args()
    if not a.video and not a.audio:
        ap.error("give --video and/or --audio")
    job_id = submit_and_run(a.video, a.audio, a.source)
    j = db.get_job(job_id)
    r = j["result"] or {}
    summary = dict(job_id=job_id, status=j["status"], runtime_s=j["runtime_s"], error=j["error"],
                   video_timing=(r.get("video") or {}).get("timing"),
                   detection=(r.get("video") or {}).get("detection"),
                   behavior_fractions=((r.get("video") or {}).get("behavior") or {}).get("observation_fractions"),
                   audio={k: {x: v.get(x) for x in ("prediction", "confidence")}
                          for k, v in ((r.get("audio") or {}).get("models") or {}).items()},
                   combined_score=(r.get("combined") or {}).get("score"), alert=(r.get("alert") or {}).get("status"),
                   outputs=str(config.JOBS_DIR / job_id))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
