"""Simulated CCTV camera for developing CowCareAI without the real CP PLUS camera.

Replays a video file in a loop as two password-protected RTSP streams, like an IP camera:
    main stream: rtsp://simcam:simcam123@127.0.0.1:8554/cam1/main  (original video, H.264, + audio)
    sub  stream: rtsp://simcam:simcam123@127.0.0.1:8554/cam1/sub   (640x360 H.264, low CPU preview)
Audio is converted to 8 kHz G.711 mu-law - what CCTV microphones typically send.

Usage (from the project folder):
    python tools/simulate_camera.py                       # CBVD test video 196 with its own barn audio
    python tools/simulate_camera.py --audio "<call.wav>" --audio-gap 20
                       # replace the audio with a cow call repeated every ~20 s (to test alerts)
Stop with Ctrl+C. These simulator credentials are NOT secrets; real camera credentials go in .env.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
    sys.exit(subprocess.call([str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT))

MEDIAMTX = ROOT / "tools" / "mediamtx" / "mediamtx.exe"
CONFIG = ROOT / "tools" / "mediamtx" / "cowcare_sim.yml"
DEFAULT_VIDEO = ROOT / "video_data_real" / "CBVD-5" / "videos" / "videos" / "196.mp4"
PUBLISH = "rtsp://127.0.0.1:8554/cam1"
READ_URL = "rtsp://simcam:simcam123@127.0.0.1:8554/cam1"


def build_audio_loop(call, gap_s, tmp):
    """call + gap_s seconds of silence -> one WAV that ffmpeg loops forever."""
    out = Path(tmp) / "call_loop.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(call), "-af", f"apad=pad_dur={gap_s}",
                    "-ac", "1", "-ar", "16000", str(out)], check=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=str(DEFAULT_VIDEO))
    ap.add_argument("--audio", help="optional audio file to use instead of the video's own soundtrack")
    ap.add_argument("--audio-gap", type=float, default=20.0, help="seconds of silence between repeats of --audio")
    a = ap.parse_args()
    for tool in ("ffmpeg",):
        if not shutil.which(tool):
            sys.exit(f"{tool} not found on PATH")
    if not MEDIAMTX.exists():
        sys.exit(f"MediaMTX not found at {MEDIAMTX}")

    tmp = tempfile.mkdtemp(prefix="cowcare_simcam_")
    procs = [subprocess.Popen([str(MEDIAMTX), str(CONFIG)])]
    time.sleep(1.5)
    inputs = ["-re", "-stream_loop", "-1", "-i", a.video]
    amap = "0:a:0?"
    if a.audio:
        inputs += ["-stream_loop", "-1", "-i", str(build_audio_loop(a.audio, a.audio_gap, tmp))]
        amap = "1:a:0"
    g711 = ["-c:a", "pcm_mulaw", "-ar", "8000", "-ac", "1"]
    # main: copy the H.264 video (no re-encode) + G.711 audio
    procs.append(subprocess.Popen(["ffmpeg", "-v", "error", *inputs, "-map", "0:v:0", "-map", amap,
                                   "-c:v", "copy", *g711, "-f", "rtsp", "-rtsp_transport", "tcp", f"{PUBLISH}/main"]))
    # sub: small H.264 preview stream, video only (like a camera's sub stream)
    procs.append(subprocess.Popen(["ffmpeg", "-v", "error", "-re", "-stream_loop", "-1", "-i", a.video, "-map", "0:v:0",
                                   "-vf", "scale=640:360", "-r", "10", "-c:v", "libx264", "-preset", "ultrafast",
                                   "-tune", "zerolatency", "-g", "20", "-f", "rtsp", "-rtsp_transport", "tcp",
                                   f"{PUBLISH}/sub"]))
    print("Simulated camera running (Ctrl+C to stop):")
    print(f"  main: {READ_URL}/main")
    print(f"  sub:  {READ_URL}/sub")
    try:
        while all(p.poll() is None for p in procs):
            time.sleep(1)
        print("a simulator process stopped unexpectedly")
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            p.terminate()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
