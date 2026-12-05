# Combined monitoring score and alert rule

Implemented in `backend/services/scoring.py` and `backend/services/alerts.py`; all values configurable
through environment variables (see `.env.example`).

## What the score is – and is not

* It is an **experimental monitoring score** in [0, 1] meant to rank files for a human to look at.
* It is **not** a calibrated probability of stress, pain or disease, and it has **not** been validated
  against any welfare outcome. No dataset available to this project links audio, video and a welfare label.
* Audio and video are **not synchronised** and are not linked to the same animal. The score is file-level.

## Formula

```
S = w_v · V + w_a · A          w_v = 0.7 (COWCARE_SCORE_VIDEO_WEIGHT), w_a = 0.3 (COWCARE_SCORE_AUDIO_WEIGHT)
```

**V – video component.** Fraction of track-smoothed cow observations per behaviour, weighted:

| Behaviour | weight | rationale (heuristic) |
|---|---|---|
| Standing (idle, no feeding/drinking/ruminating) | 1.0 | idle standing |
| Lying_Down (idle) | 0.5 | resting is normal; idle lying weighted half |
| Foraging | 0 | maintenance behaviour |
| Drinking_Water | 0 | maintenance behaviour |
| Rumination | 0 | maintenance behaviour |

V is therefore "share of observed cow-time without feeding, drinking or ruminating". In a 10-second clip this is
a snapshot, not a time budget; reduced rumination/feeding are only meaningful welfare indicators over hours.

**A – audio component.** File-level P(stressed) from the stress classifier (mean over active 2-s windows) =
similarity to calls labelled "stress" in CowRumIA. Logistic-regression probabilities trained with class weights
are not calibrated to real prevalence.

The two components are on a 0–1 scale but measure different things; the weighting reflects the project
requirement (70/30), not an empirically fitted relation.

## Missing modality (COWCARE_SCORE_MISSING_POLICY)

| Policy | Behaviour |
|---|---|
| `require_both` (default) | score = unavailable; separate modality results still shown |
| `renormalize` | score = the available component alone, flagged `single_modality: true` |

A missing or failed modality is never treated as 0.

## Telegram alert rule `stress_and_high_frequency_call`

Fires when **one and the same 2-s audio window** (above the silence threshold) has

* P(stressed) ≥ `COWCARE_ALERT_STRESS_THRESHOLD` (default 0.70) **and**
* P(HFC) ≥ `COWCARE_ALERT_HFC_THRESHOLD` (default 0.70).

Safeguards:

* **De-duplication** – SHA-256 of the audio file; the same file does not alert again within `COWCARE_ALERT_DEDUP_WINDOW_S` (default 10 min).
* **Cooldown** – after a *sent* alert the rule is muted for `COWCARE_ALERT_COOLDOWN_S` (default 60 s). An alert held back by
  the cooldown, the de-duplication or a failed send can be sent manually from the job's Combined findings page (**Send this alert now**).
* Every evaluation outcome (`sent`, `not_configured`, `cooldown`, `duplicate`, `failed`) is logged in SQLite and shown on
  the Alerts page.
* When a video is included, the annotated frame with the most detected cows is attached to the Telegram message
  (`sendPhoto`, falls back to text) and shown on the Combined findings page. The alert remains file-level: audio and
  video are not synchronised, so the photo does not show which cow made the sound (this note was removed from the
  message text at the project owner's request and is kept in the dashboard and this document).
* Secrets only from `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID`; the token is never logged or echoed in errors.
