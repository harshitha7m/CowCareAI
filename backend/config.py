"""Central configuration for CowCareAI.

Every path and threshold lives here. Values can be overridden with environment
variables (prefix COWCARE_) so nothing needs editing for a different machine.
Secrets (Telegram) are read from the environment only and never stored here.
"""
import os
from pathlib import Path


def _env(name, default, cast=str):
    v = os.environ.get(f"COWCARE_{name}")
    return cast(v) if v is not None else default


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path):
    """Minimal .env reader (KEY=VALUE lines). Real environment variables take precedence."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


if not os.environ.get("COWCARE_SKIP_DOTENV"):
    _load_dotenv(PROJECT_ROOT / ".env")

# ---- Original datasets (read-only; never modified) ----
BOVINETALK_ROOT = Path(_env("BOVINETALK_ROOT", str(
    PROJECT_ROOT / "audio_data_real" / "BovineTalk" / "bovinetalk-main-Cattle sounds database (raw data)"
    / "Cattle sounds database (raw data)")))
COWRUMIA_ROOT = Path(_env("COWRUMIA_ROOT", str(PROJECT_ROOT / "audio_data_real" / "CowRumIA" / "CowRumIA-Dataset")))
CBVD_ROOT = Path(_env("CBVD_ROOT", str(PROJECT_ROOT / "video_data_real" / "CBVD-5")))

# ---- Project storage ----
DATA_DIR = PROJECT_ROOT / "data"
MANIFEST_DIR = DATA_DIR / "manifests"
CACHE_DIR = DATA_DIR / "cache"
MODELS_DIR = PROJECT_ROOT / "models"
PRETRAINED_DIR = MODELS_DIR / "pretrained"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = OUTPUTS_DIR / "reports"
JOBS_DIR = OUTPUTS_DIR / "jobs"
UPLOADS_DIR = PROJECT_ROOT / "uploads"
DB_PATH = Path(_env("DB_PATH", str(DATA_DIR / "cowcare.sqlite3")))

# ---- Audio front-end (shared by both audio models so embeddings are computed once) ----
AUDIO_SR = 16000            # PANNs Cnn14_16k native rate
AUDIO_WINDOW_S = 2.0        # analysis window; training clips and inference chunks use the same size
AUDIO_HOP_S = 1.0
AUDIO_MIN_ACTIVE_DB = -45.0  # chunks quieter than this (RMS dBFS) are treated as "no vocalisation"
CNN14_WEIGHTS = PRETRAINED_DIR / "Cnn14_16k_mAP=0.438.pth"

# ---- Video ----
FINETUNED_DETECTOR = MODELS_DIR / "detector" / "cow_yolo11n_cbvd.pt"   # single class "cow", trained at 416
_default_det = FINETUNED_DETECTOR if FINETUNED_DETECTOR.exists() else PRETRAINED_DIR / "yolo11n.pt"
YOLO_WEIGHTS = Path(_env("YOLO_WEIGHTS", str(_default_det)))
YOLO_COW_CLASS = 19          # COCO class id for "cow" (fine-tuned model: resolved from model.names)
DETECT_CONF = _env("DETECT_CONF", 0.30 if YOLO_WEIGHTS == FINETUNED_DETECTOR else 0.25, float)  # 0.30 chosen on VAL (max F1 / min count error)
DETECT_IMGSZ = _env("DETECT_IMGSZ", 416 if YOLO_WEIGHTS == FINETUNED_DETECTOR else 640, int)
VIDEO_SAMPLE_FPS = _env("VIDEO_SAMPLE_FPS", 5.0, float)   # frames per second sent to detector + tracker
VIDEO_BEHAVIOR_FPS = _env("VIDEO_BEHAVIOR_FPS", 2.5, float)  # behaviour classification rate (<= sample fps)
VIDEO_BATCH = _env("VIDEO_BATCH", 8, int)
VIDEO_MAX_OUTPUT_WIDTH = _env("VIDEO_MAX_OUTPUT_WIDTH", 1280, int)
BEHAVIOR_BACKBONE = "efficientnet_b0"
BEHAVIOR_IMGSZ = 224

# ---- Uploads ----
MAX_VIDEO_MB = _env("MAX_VIDEO_MB", 500, int)
MAX_AUDIO_MB = _env("MAX_AUDIO_MB", 100, int)
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

# ---- Combined experimental monitoring score (see docs/SCORING.md) ----
SCORE_VIDEO_WEIGHT = _env("SCORE_VIDEO_WEIGHT", 0.7, float)
SCORE_AUDIO_WEIGHT = _env("SCORE_AUDIO_WEIGHT", 0.3, float)
# "require_both": combined score only when both modalities succeeded (default)
# "renormalize": use the available modality alone, flagged as single-modality
SCORE_MISSING_POLICY = _env("SCORE_MISSING_POLICY", "require_both")

# ---- Alerts ----
ALERT_STRESS_THRESHOLD = _env("ALERT_STRESS_THRESHOLD", 0.70, float)
ALERT_HFC_THRESHOLD = _env("ALERT_HFC_THRESHOLD", 0.70, float)
ALERT_DEDUP_WINDOW_S = _env("ALERT_DEDUP_WINDOW_S", 600, int)  # same audio file will not alert again within this time
ALERT_COOLDOWN_S = _env("ALERT_COOLDOWN_S", 60, int)  # same file never re-alerts (dedup); this only limits bursts
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
# ---- CCTV camera (credentials only from .env / environment; never sent to the frontend or logs) ----
CCTV_RTSP_MAIN_URL = os.environ.get("CCTV_RTSP_MAIN_URL", "")
CCTV_RTSP_SUB_URL = os.environ.get("CCTV_RTSP_SUB_URL", "")
CCTV_DIR = OUTPUTS_DIR / "cctv"
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

SEED = 42

for _d in (MANIFEST_DIR, CACHE_DIR, MODELS_DIR, REPORTS_DIR, JOBS_DIR, UPLOADS_DIR, CCTV_DIR):
    _d.mkdir(parents=True, exist_ok=True)
