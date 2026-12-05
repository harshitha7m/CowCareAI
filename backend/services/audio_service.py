"""Audio analysis: decode once, window, embed once, run both audio classifiers.

Both classifiers were trained on isolated cattle vocalisations (single calls of ~1-4 s).
For a longer recording we therefore:
  * slide the same 2 s / 1 s window used in training,
  * skip near-silent windows (RMS < AUDIO_MIN_ACTIVE_DB) as "no vocalisation",
  * report the pretrained AudioSet animal-sound score (max of Animal / Livestock / Cattle / Moo) as a weak cue of whether a
    cow call is present at all (windows without one are out-of-distribution for both models),
  * aggregate file-level probabilities as the mean over active windows - the same
    aggregation used to evaluate the models on whole clips.
"""
import logging
import shutil
import subprocess

import numpy as np

from backend import config
from backend.models.audio_features import AUDIOSET_ANIMAL_SOUND, SR, handcrafted, make_windows, rms_db
from backend.services.model_registry import registry

log = logging.getLogger("cowcare.audio")


def decode_audio(path):
    """Decode any supported format straight to 16 kHz mono float32 (one resample)."""
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
        r = subprocess.run(cmd, capture_output=True, timeout=600)
        if r.returncode != 0:
            raise ValueError(f"ffmpeg could not decode audio: {r.stderr.decode(errors='ignore')[:300]}")
        return np.frombuffer(r.stdout, dtype=np.float32).copy()
    import librosa  # fallback (WAV/FLAC/OGG via soundfile)
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    return y.astype(np.float32)


def probe_audio(path):
    try:
        import soundfile as sf
        i = sf.info(str(path))
        return dict(samplerate=i.samplerate, channels=i.channels, format=i.format, subtype=i.subtype)
    except Exception:
        return {}


def _predict(clf, feats_by_name, mask):
    meta = clf["meta"]
    X = feats_by_name[meta["features"]][mask]
    if len(X) == 0:
        return np.zeros(0)
    return clf["model"].predict_proba(X)[:, 1]


def analyze_audio(path, progress=lambda f, s: None, source="upload"):
    """Analyse an audio FILE (uploads, recorded CCTV segments)."""
    progress(0.02, "decoding audio")
    return analyze_waveform(decode_audio(path), progress, file_info=probe_audio(path), source=source)


def analyze_waveform(y, progress=lambda f, s: None, file_info=None, source="upload"):
    """Analyse 16 kHz mono float32 samples already in memory (shared by files and live streams).
    source='cctv' uses the stress model trained for 8 kHz camera microphones, when it is available."""
    duration = len(y) / SR
    info = dict(duration_s=round(duration, 3), analysis_sample_rate=SR, **(file_info or {}))
    if duration < 0.3:
        raise ValueError(f"audio too short ({duration:.2f} s)")
    windows, starts = make_windows(y)
    level = rms_db(windows)
    active = level >= config.AUDIO_MIN_ACTIVE_DB
    progress(0.1, f"{len(windows)} windows, {int(active.sum())} above silence threshold")

    stress_clf = registry.audio_classifier("audio_stress")
    if source == "cctv" and registry.audio_classifier("audio_stress_cctv") is not None:
        stress_clf = registry.audio_classifier("audio_stress_cctv")
    call_clf = registry.audio_classifier("audio_call_type")
    needed = {c["meta"]["features"] for c in (stress_clf, call_clf) if c}
    feats = {}
    tags = np.full((len(windows), 527), np.nan, np.float32)
    embedder = registry.cnn14()
    if embedder is not None and active.any():
        progress(0.15, "computing Cnn14 embeddings")
        e, t = embedder.embed_with_tags(windows[active])
        feats["cnn14"] = np.zeros((len(windows), e.shape[1]), np.float32)
        feats["cnn14"][active] = e
        tags[active] = t
    if "handcrafted" in needed and active.any():
        progress(0.6, "computing spectral features")
        feats["handcrafted"] = np.zeros((len(windows), 221), np.float32)
        feats["handcrafted"][active] = np.stack([handcrafted(w) for w in windows[active]])
    progress(0.85, "classifying")

    models = {}
    for key, clf in (("stress", stress_clf), ("call_type", call_clf)):
        if clf is None:
            models[key] = dict(available=False, error=registry.errors.get(f"audio_{key}", "model not trained"))
            continue
        meta = clf["meta"]
        p = np.full(len(windows), np.nan)
        if active.any() and meta["features"] in feats:
            p[active] = _predict(clf, feats, active)
        thr = meta["threshold"]
        valid = ~np.isnan(p)
        file_p = float(np.nanmean(p)) if valid.any() else None
        neg, pos = meta["labels"]["0"], meta["labels"]["1"]
        models[key] = dict(
            available=True, version=meta["version"], threshold=thr, positive_label=pos,
            file_probability_positive=file_p,
            prediction=None if file_p is None else (pos if file_p >= thr else neg),
            # probability the model assigns to the predicted class (uncalibrated; may be < 0.5 when thr < 0.5)
            confidence=None if file_p is None else (file_p if file_p >= thr else 1 - file_p),
            probabilities=None if file_p is None else {pos: file_p, neg: 1 - file_p},
            max_window_probability=float(np.nanmax(p)) if valid.any() else None,
            fraction_windows_positive=float(np.mean(p[valid] >= thr)) if valid.any() else None,
            _window_probs=p,
        )
    cattle = np.nanmax(tags[:, AUDIOSET_ANIMAL_SOUND], axis=1) if not np.all(np.isnan(tags)) else tags[:, 0]
    timeline = []
    for i, s in enumerate(starts):
        row = dict(start_s=round(float(s), 2), end_s=round(float(s) + config.AUDIO_WINDOW_S, 2),
                   rms_db=round(float(level[i]), 1), active=bool(active[i]),
                   cattle_sound_score=None if np.isnan(cattle[i]) else round(float(cattle[i]), 3))
        for key in ("stress", "call_type"):
            m = models[key]
            if m.get("available"):
                v = m["_window_probs"][i]
                row[f"p_{m['positive_label']}"] = None if np.isnan(v) else round(float(v), 4)
        timeline.append(row)
    for m in models.values():
        m.pop("_window_probs", None)
    cattle_valid = cattle[~np.isnan(cattle)]
    warnings = []
    if duration > 10:
        warnings.append("Models were trained on isolated calls (~1-4 s). Results for long recordings are "
                        "aggregated over 2 s windows; windows without a cow call are out-of-distribution.")
    if len(cattle_valid) and cattle_valid.max() < 0.05:
        warnings.append("The pretrained AudioSet tagger found little evidence of an animal sound in this file; "
                        "stress / call-type outputs may be unreliable (the tagger is a weak cue, not a detector).")
    if not active.any():
        warnings.append("No window exceeded the silence threshold; nothing was classified.")
    progress(1.0, "audio done")
    return dict(status="completed", file_info=info, windows_total=len(windows), windows_active=int(active.sum()),
                window_s=config.AUDIO_WINDOW_S, hop_s=config.AUDIO_HOP_S,
                cattle_sound_score_max=float(cattle_valid.max()) if len(cattle_valid) else None,
                models=models, timeline=timeline, warnings=warnings,
                interpretation="Vocalisation classifiers only. 'stressed' means the call resembles calls labelled "
                               "as stress in CowRumIA; it is not a diagnosis of stress, pain or illness.")
