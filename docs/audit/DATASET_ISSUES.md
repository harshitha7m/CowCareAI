# Dataset issues and open questions

Status: ✅ handled in code · ⚠️ documented limitation · ❓ needs your input / external confirmation.

## Corrupted, missing or inconsistent files

| # | Dataset | Issue | Status |
|---|---|---|---|
| 1 | BovineTalk | `HFC_08.15wav`, `LFC_07.30`, `HFC_07.45_1wav.wav`: broken names, not in `out.txt` (audio is valid) | ✅ kept out of training (`bovinetalk_unverified.csv`) |
| 2 | BovineTalk | cow 0096: 56 files, no `out.txt`, different naming (`HFC_1_7,30.wav`), 2 byte-identical pairs incl. `LFC_11_10 - Copy.wav`, heavy clipping | ✅ excluded; ❓ labels could be verified to add a 20th cow |
| 3 | BovineTalk | 341 files contain clipped samples (144 > 10 %); 5 near-silent LFC files | ⚠️ kept (genuine annotated calls) |
| 4 | BovineTalk | sample rate/recorder differs by cow (44.1 vs 48 kHz; 161 stereo) | ✅ resampled to 16 kHz mono; ⚠️ cow-ID tasks would leak |
| 5 | CowRumIA | **25 "calm beef" clips are BovineTalk LFC recordings** (22 `Inicial_NEE`, 2 `InicialFrecuencias_NEE`, `Posta_NEE (1)`) | ✅ excluded; ❓ report to dataset author |
| 6 | CowRumIA | 7 groups of overlapping cuts (e.g. `Posta_EE (27)/(28)`) | ✅ kept on one side of every split |
| 7 | CowRumIA | class ↔ source (internet sources only in calm-dairy) and class ↔ duration | ⚠️ shortcut baseline reported (AUC 0.70) |
| 8 | CowRumIA | `FS_LNE.wav` 44.1 kHz; durations 1.2–4.4 s (README: 48 kHz, ~3 s) | ✅ harmless after resampling |
| 9 | CBVD-5 | `ava_test` = `ava_val` duplicated; 5 videos in train and val; mini val = test | ✅ own split |
| 10 | CBVD-5 | 13 stand+lying boxes, 8 without posture, 4 degenerate | ✅ excluded (25 boxes) |
| 11 | CBVD-5 | 150 videos in `videos/` + all 200 in `videos_add/` unannotated; 923 keyframes without boxes | ⚠️ not used |
| 12 | CBVD-5 | `rawframes_mini/6` missing; rawframes are 256×256 squashed at 30 fps while videos are 25 fps | ⚠️ not used for training |
| 13 | CBVD-5 | paper reports 4,122 keyframes / 27,501 labels; local + Kaggle: 25,324 boxes on 3,199 keyframes | ⚠️ documented |
| 14 | CBVD-5 | `New folder/` (empty) | ⚠️ harmless; can be deleted by you |

## Licensing

| Dataset | Finding | Open question |
|---|---|---|
| BovineTalk | GitLab repo declares **no licence**; article is CC BY | ❓ ask the authors (Zamansky / Gavojdian) for permission to redistribute or publish derived models |
| CowRumIA | CC BY 4.0 (Zenodo, open) | ❓ third-party clips (YouTube, Freesound, Berlin archive, Kaggle, Mendeley) may have their own terms |
| CBVD-5 | CC0 Public Domain on Kaggle | none |

## Decisions that are yours to make

1. **Combined-score weights for behaviours** (`backend/services/scoring.py`): current heuristic Standing 1.0,
   Lying 0.5, others 0 – confirm with your supervisor or replace.
2. **Missing-modality policy**: `require_both` (default) or `renormalize`.
3. **Alert thresholds** (0.70 / 0.70, cooldown 600 s).
4. Whether to invest GPU time in a temporal behaviour model and a longer detector run (see README "Next improvements").

## Additional information that would help

* CowRumIA: animal/session IDs and the expert labelling protocol.
* Any audio recorded together with the CBVD-5 (or your own) video, with timestamps – the only route to genuine
  audio–video fusion.
