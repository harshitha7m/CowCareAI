"""Load every model once per process and report availability.

Models are loaded lazily on first use and then reused for every job/frame.
A missing model is reported (not raised) so the API can still serve the other modality.
"""
import json
import logging
import threading
from pathlib import Path

import joblib

from backend import config

log = logging.getLogger("cowcare.models")

AUDIO_MODELS = {
    "audio_stress": config.MODELS_DIR / "audio_stress" / "model.joblib",
    "audio_call_type": config.MODELS_DIR / "audio_call_type" / "model.joblib",
    # stress head retrained on original + simulated 8 kHz G.711 audio; used only for CCTV recordings
    "audio_stress_cctv": config.MODELS_DIR / "audio_stress_cctv" / "model.joblib",
}
BEHAVIOR_MODEL = config.MODELS_DIR / "behavior" / "heads.joblib"
REPORTS = {
    "audio_stress": config.REPORTS_DIR / "audio_stress_report.json",
    "audio_call_type": config.REPORTS_DIR / "audio_call_type_report.json",
    "audio_stress_cctv": config.REPORTS_DIR / "audio_stress_cctv_report.json",
    "behavior": config.REPORTS_DIR / "behavior_report.json",
    "detector": config.REPORTS_DIR / "detector_eval_test.json",
}


class Registry:
    def __init__(self):
        self._lock = threading.Lock()
        self._cache = {}
        self.errors = {}

    def _get(self, name, loader):
        with self._lock:
            if name not in self._cache:
                try:
                    self._cache[name] = loader()
                    self.errors.pop(name, None)
                except Exception as e:  # keep serving other models
                    log.exception("failed to load %s", name)
                    self.errors[name] = f"{type(e).__name__}: {e}"
                    return None
            return self._cache[name]

    # ---- audio ----
    def audio_classifier(self, name):
        p = AUDIO_MODELS[name]
        return self._get(name, lambda: joblib.load(p)) if p.exists() else None

    def cnn14(self):
        from backend.models.audio_features import Embedder
        return self._get("cnn14", Embedder) if config.CNN14_WEIGHTS.exists() else None

    # ---- video ----
    def detector(self):
        def load():
            from ultralytics import YOLO
            return YOLO(str(config.YOLO_WEIGHTS))
        return self._get("detector", load) if config.YOLO_WEIGHTS.exists() else None

    def new_detector(self):
        """Fresh detector instance (tracker state is per-instance, so one per video)."""
        from ultralytics import YOLO
        return YOLO(str(config.YOLO_WEIGHTS)) if config.YOLO_WEIGHTS.exists() else None

    def crop_embedder(self):
        from backend.models.behavior import CropEmbedder
        return self._get("crop_embedder", CropEmbedder)

    def behavior_heads(self):
        return self._get("behavior", lambda: joblib.load(BEHAVIOR_MODEL)) if BEHAVIOR_MODEL.exists() else None

    # ---- status ----
    def status(self):
        def meta_of(path):
            mp = Path(path).with_name("meta.json")
            return json.loads(mp.read_text()) if mp.exists() else None

        def report(name):
            p = REPORTS.get(name)
            return json.loads(p.read_text()) if p and p.exists() else None

        out = {}
        for name, p in AUDIO_MODELS.items():
            rep = report(name)
            out[name] = dict(available=p.exists(), path=str(p), meta=meta_of(p), error=self.errors.get(name),
                             test_metrics=_slim(rep["test_metrics"]) if rep else None,
                             duration_only_baseline=_slim(rep.get("duration_only_baseline_test")) if rep else None)
        out["cnn14_embedder"] = dict(available=config.CNN14_WEIGHTS.exists(), path=str(config.CNN14_WEIGHTS),
                                     error=self.errors.get("cnn14"))
        det = report("detector")
        dmeta = config.MODELS_DIR / "detector" / "meta.json"
        out["cow_detector"] = dict(available=config.YOLO_WEIGHTS.exists(), path=str(config.YOLO_WEIGHTS),
                                   imgsz=config.DETECT_IMGSZ,
                                   meta=json.loads(dmeta.read_text()) if dmeta.exists() and
                                   config.YOLO_WEIGHTS == config.FINETUNED_DETECTOR else None,
                                   error=self.errors.get("detector"),
                                   evaluation=det["results"] if det else None,
                                   caveats=det.get("caveats") if det else None)
        beh = report("behavior")
        bmeta = BEHAVIOR_MODEL.with_name("meta.json")
        out["behavior"] = dict(available=BEHAVIOR_MODEL.exists(), path=str(BEHAVIOR_MODEL),
                               meta=json.loads(bmeta.read_text()) if bmeta.exists() else None,
                               error=self.errors.get("behavior"),
                               test_metrics={k: _slim(v) for k, v in beh["test"].items()} if beh else None,
                               leave_one_camera_out=beh.get("loco") if beh else None,
                               bootstrap=beh.get("bootstrap") if beh else None)
        return out

    def versions(self):
        s = self.status()
        v = {k: (s[k].get("meta") or {}).get("version") for k in ("audio_stress", "audio_stress_cctv", "audio_call_type", "behavior")}
        v["cow_detector"] = Path(config.YOLO_WEIGHTS).name + (f" ({(s['cow_detector'].get('meta') or {}).get('version')})"
                                                              if s["cow_detector"].get("meta") else "")
        v["cnn14_embedder"] = config.CNN14_WEIGHTS.name
        return v


def _slim(m):
    if not m:
        return m
    keep = ("n", "threshold", "accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "per_class", "confusion_matrix",
            "bootstrap_95ci_grouped", "note")
    return {k: m[k] for k in keep if k in m}


registry = Registry()
