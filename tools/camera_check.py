"""Check the CCTV camera end to end and (optionally) run CowCareAI on a real clip.

Reads CCTV_RTSP_MAIN_URL / CCTV_RTSP_SUB_URL from .env (passwords are never printed).

    python tools/camera_check.py                 # streams, snapshot, 15 s test recording, microphone level
    python tools/camera_check.py --analyze       # ... then analyse a 30 s clip with all four models
    python tools/camera_check.py --seconds 60 --analyze

Outputs go to outputs/cctv/check_<time>/ ; the analysed clip appears in the dashboard as a CCTV job.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
    sys.exit(subprocess.call([str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from backend import config  # noqa: E402

RTSP_IN = ["-rtsp_transport", "tcp", "-timeout", "8000000"]   # TCP is more reliable on cables/hotspots; 8 s timeout


def mask(url):
    """rtsp://user:secret@host/... -> rtsp://user:***@host/..."""
    return re.sub(r"(rtsp://[^:/@]+):[^@]*@", r"\1:***@", url or "")


def probe(url):
    r = subprocess.run(["ffprobe", "-v", "error", *RTSP_IN, "-show_entries",
                        "stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels",
                        "-of", "json", url], capture_output=True, text=True, timeout=40)
    if r.returncode != 0:
        msg = r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "no response"
        return None, mask(msg).replace(url, mask(url))
    return json.loads(r.stdout).get("streams", []), None


def describe(streams):
    out = []
    for s in streams:
        if s["codec_type"] == "video":
            out.append(f"video {s['codec_name']} {s.get('width')}x{s.get('height')} @ {s.get('r_frame_rate')}")
        elif s["codec_type"] == "audio":
            out.append(f"audio {s['codec_name']} {s.get('sample_rate')} Hz, {s.get('channels')} ch")
    return "; ".join(out)


def mic_level(clip):
    """Decode the clip's audio to 16 kHz mono and report loudness in dBFS."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(clip), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                       capture_output=True, timeout=120)
    y = np.frombuffer(r.stdout, np.float32)
    if len(y) == 0:
        return None
    frames = y[: len(y) // 1600 * 1600].reshape(-1, 1600)               # 100 ms blocks
    db = 20 * np.log10(np.sqrt((frames.astype(np.float64) ** 2).mean(1)) + 1e-12)
    return dict(seconds=round(len(y) / 16000, 1), mean_dbfs=round(float(db.mean()), 1),
                loudest_dbfs=round(float(db.max()), 1), quietest_dbfs=round(float(db.min()), 1))


def record(url, seconds, out):
    """Copy the camera's H.264 video as-is; convert its audio (often G.711) to AAC so MP4 can hold it."""
    cmd = ["ffmpeg", "-v", "error", "-y", *RTSP_IN, "-i", url, "-t", str(seconds), "-map", "0:v:0", "-map", "0:a:0?",
           "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=seconds + 60)
    return r.returncode == 0 and out.exists() and out.stat().st_size > 0, mask(r.stderr.strip()[-300:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=30, help="length of the clip to analyse (with --analyze)")
    ap.add_argument("--analyze", action="store_true", help="run all CowCareAI models on a recorded clip")
    a = ap.parse_args()
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        sys.exit("FFmpeg/ffprobe not found on PATH")
    main_url, sub_url = config.CCTV_RTSP_MAIN_URL, config.CCTV_RTSP_SUB_URL
    if not main_url:
        sys.exit("Set CCTV_RTSP_MAIN_URL (and CCTV_RTSP_SUB_URL) in .env first - see .env.example")
    out = config.CCTV_DIR / f"check_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    report = {"main_url": mask(main_url), "sub_url": mask(sub_url)}

    print(f"1) Streams\n   main: {mask(main_url)}")
    streams, err = probe(main_url)
    if streams is None:
        sys.exit(f"   FAILED: {err}\n   Check: cable/power, camera IP, user/password, RTSP path (see docs).")
    print(f"   OK  {describe(streams)}")
    has_audio = any(s["codec_type"] == "audio" for s in streams)
    if not has_audio:
        print("   ! no audio stream - enable audio for the MAIN stream in the camera's web page (Setup > Camera > Audio)")
    report["main_streams"] = streams
    if sub_url:
        sub, err = probe(sub_url)
        print(f"   sub:  {mask(sub_url)}\n   {'OK  ' + describe(sub) if sub else 'FAILED: ' + str(err)}")
        report["sub_streams"] = sub

    print("2) Snapshot")
    snap = out / "snapshot.jpg"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *RTSP_IN, "-i", main_url, "-frames:v", "1", "-q:v", "3", str(snap)],
                   capture_output=True, timeout=60)
    print(f"   {'saved ' + str(snap) if snap.exists() else 'FAILED'}")

    print("3) 15 s test recording + microphone level (make a sound near the camera now)")
    test_clip = out / "test_15s.mp4"
    ok, err = record(main_url, 15, test_clip)
    print(f"   {'saved ' + str(test_clip) if ok else 'FAILED: ' + err}")
    if ok and has_audio:
        lvl = mic_level(test_clip)
        report["mic_level"] = lvl
        if lvl is None:
            print("   ! audio track present but could not be decoded")
        else:
            verdict = ("SILENT - microphone probably disabled or muted" if lvl["loudest_dbfs"] < -60 else
                       "very quiet - raise the camera's audio input volume" if lvl["loudest_dbfs"] < -40 else "OK - sound captured")
            print(f"   level: mean {lvl['mean_dbfs']} dBFS, loudest {lvl['loudest_dbfs']} dBFS -> {verdict}")
            report["mic_verdict"] = verdict
    (out / "report.json").write_text(json.dumps(report, indent=2))

    if a.analyze:
        print(f"4) Recording {a.seconds} s and running CowCareAI (this takes about {a.seconds * 2} s on this laptop)...")
        clip = out / f"cctv_{a.seconds}s.mp4"
        captured = datetime.now(timezone.utc).isoformat(timespec="seconds")
        ok, err = record(main_url, a.seconds, clip)
        if not ok:
            sys.exit(f"   recording FAILED: {err}")
        from backend.database import db
        from backend.run_analysis import submit_and_run
        job_id = submit_and_run(video=clip, audio=clip if has_audio else None, source="cctv", captured_at=captured)
        j = db.get_job(job_id)
        r = j["result"] or {}
        v, au = r.get("video") or {}, r.get("audio") or {}
        print(f"   job {job_id}: {j['status']} in {j['runtime_s']} s")
        if v.get("status") == "completed":
            d = v["detection"]
            print(f"   video: {d['unique_tracks']} tracked cows (max {d['max_cows_in_frame']} per frame); behaviour "
                  f"{ {k: round(x, 2) for k, x in v['behavior']['observation_fractions'].items()} }")
        for k, m in (au.get("models") or {}).items():
            if m.get("available"):
                print(f"   audio {k}: {m['prediction']} (P={m['file_probability_positive']})")
        print(f"   alert: {(r.get('alert') or {}).get('status')}   open: http://127.0.0.1:8000/jobs/{job_id}")


if __name__ == "__main__":
    main()
