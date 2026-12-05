"""Experimental combined monitoring score (70 % video / 30 % audio by default).

THIS IS NOT A CALIBRATED PROBABILITY OF STRESS OR DISEASE. Documented in docs/SCORING.md.

Components, each mapped to [0, 1] where higher = "worth a closer look":
  video_component  V = sum_b w_b * f_b, f_b = fraction of cow observations (track-smoothed)
                       predicted as behaviour b, w_b from VIDEO_BEHAVIOR_WEIGHTS.
                       Default weights treat standing/lying *without* feeding, drinking or
                       ruminating as "idle" (1.0 / 0.5) and maintenance behaviours as 0.
                       This is a heuristic chosen for the demo, not a validated welfare index.
  audio_component  A = file-level P(stressed) from the audio stress classifier (mean over
                       active 2 s windows). It reflects similarity to calls labelled "stress"
                       in CowRumIA, not a diagnosis.
  combined         S = w_v * V + w_a * A    (w_v = 0.7, w_a = 0.3, configurable)

Missing modality policy (SCORE_MISSING_POLICY):
  require_both  (default) combined score = unavailable; components still shown
  renormalize   combined = the available component alone, flagged single_modality=True
A failed or absent modality is never silently scored as 0.
Video and audio are not synchronised to individual cows: the score is file-level.
"""
from backend import config

VIDEO_BEHAVIOR_WEIGHTS = {"Standing": 1.0, "Lying_Down": 0.5, "Foraging": 0.0, "Drinking_Water": 0.0,
                          "Rumination": 0.0}


def video_component(video_result):
    if not video_result or video_result.get("status") != "completed":
        return None, "video unavailable"
    beh = video_result.get("behavior") or {}
    fr = {k: v for k, v in (beh.get("observation_fractions") or {}).items() if k in VIDEO_BEHAVIOR_WEIGHTS}
    if not beh.get("available") or not fr:
        return None, "no behaviour predictions (no cows detected or behaviour model missing)"
    tot = sum(fr.values())
    return sum(VIDEO_BEHAVIOR_WEIGHTS[k] * v / tot for k, v in fr.items()), None


def audio_component(audio_result):
    if not audio_result or audio_result.get("status") != "completed":
        return None, "audio unavailable"
    m = (audio_result.get("models") or {}).get("stress") or {}
    p = m.get("file_probability_positive")
    if not m.get("available") or p is None:
        return None, "no stress prediction (model missing or no active audio windows)"
    return float(p), None


def combined_score(video_result, audio_result):
    wv, wa = config.SCORE_VIDEO_WEIGHT, config.SCORE_AUDIO_WEIGHT
    V, v_reason = video_component(video_result)
    A, a_reason = audio_component(audio_result)
    out = dict(label="experimental monitoring score (not a calibrated probability, not a diagnosis)",
               weights=dict(video=wv, audio=wa), policy=config.SCORE_MISSING_POLICY,
               video_component=V, audio_component=A, video_unavailable_reason=v_reason,
               audio_unavailable_reason=a_reason, video_behavior_weights=VIDEO_BEHAVIOR_WEIGHTS,
               formula=f"S = {wv} * V + {wa} * A", synchronised=False,
               scope="file-level: audio and video are not linked to the same individual cow")
    if V is not None and A is not None:
        out.update(score=round(wv * V + wa * A, 4), single_modality=False, available=True)
    elif config.SCORE_MISSING_POLICY == "renormalize" and (V is not None or A is not None):
        out.update(score=round(V if V is not None else A, 4), single_modality=True, available=True,
                   note="only one modality available; score renormalised to that modality")
    else:
        out.update(score=None, single_modality=None, available=False,
                   note="combined score unavailable: both modalities are required under the current policy")
    return out
