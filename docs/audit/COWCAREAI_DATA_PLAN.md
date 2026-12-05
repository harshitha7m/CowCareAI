# CowCareAI – minimum viable data plan (as implemented)

## 1. Datasets used and kept separate

| Dataset | Used for | Kept separate because |
|---|---|---|
| BovineTalk (1,089 annotated calls, 19 cows) | Model 2: HFC vs LFC call type | different label meaning and recording chain from CowRumIA |
| CowRumIA (599 clips, BovineTalk copies removed) | Model 1: stressed vs calm vocalisation | label = inferred state; contains copies of BovineTalk |
| CBVD-5 (25,299 usable boxes, 537 videos) | Model 3: cow detection · Model 4: behaviour | only visual data; no link to the audio datasets |
| Not used | BovineTalk cow 0096 + 3 typo files (59), CBVD `videos_add` (200 unannotated), CBVD dense proposals (pickle) | no verified labels / not needed |

## 2. Feasible tasks and labels

| Task | Labels | Output in the app |
|---|---|---|
| Stress-like vs calm vocalisation | `estres_*` → stressed, `no_estres_*` → calm (original 4 labels kept in manifest) | file + 2 s window probabilities |
| Call type | HFC / LFC from `out.txt` `Call type` | file + window probabilities |
| Cow detection | all CBVD boxes as one class "cow" | boxes, confidence, counts over time |
| Behaviour | primary = activity if present else posture → Standing, Lying_Down, Foraging, Drinking_Water, Rumination; plus posture (stand/lying) and activity (none/foraging/drinking/rumination) heads | per-cow label, smoothed per track |
| Tracking | none (no ground truth) – ByteTrack used for smoothing/summaries only | track IDs, not identities |

**Not supported by the labels:** health/illness/pain diagnosis, individual cow identification across videos,
synchronised audio–video events, time budgets over hours/days, validated multimodal fusion.

## 3. Preprocessing (reproducible: `train_all.bat`)

* Audio: decode once to 16 kHz mono; 2.0 s windows, 1.0 s hop; clips shorter than 2 s are tiled (no zero padding,
  so duration cannot leak); silence gate −45 dBFS; features = Cnn14 embedding (2048-d) and log-mel/MFCC statistics
  (221-d); cached in `data/cache/`.
* Video: detector on frames sampled at 5 fps (416 px); crops with 10 % context → 224 px → frozen EfficientNet-B0
  (1280-d) at 2.5 fps; per-track temporal smoothing over ≈2 s.
* Duplicate detection: MD5 + gain-invariant audio fingerprinting across both audio datasets.

## 4. Splits

| Model | Unit of grouping | Train / val / test |
|---|---|---|
| Call type | cow | 15 cows (5-fold grouped CV) / – / 4 cows (234 calls) |
| Stress | clips sharing audio (no IDs exist) | 480 clips (5-fold grouped CV) / – / 119 clips |
| Detector | video, contiguous ID ranges per camera | 372 videos (742 keyframes) / 81 / 81 (485 keyframes) |
| Behaviour | same video split | 16,906 / 4,723 / 3,670 boxes |

Test data never used for training, model selection, early stopping or thresholds (all chosen on CV or val).

## 5. Metrics

Per-class precision, recall, F1; macro-F1; balanced accuracy; ROC-AUC (binary); confusion matrices; grouped
bootstrap 95 % CIs; detector AP50, precision/recall at the deployed threshold, count MAE; shortcut baselines;
leave-one-camera-out diagnostic. Accuracy is reported but never alone.

## 6. Limitations that must be stated in the report

1. One farm per dataset (BovineTalk, CBVD-5); CowRumIA has no animal IDs → no unseen-farm/animal claims.
2. Only 12 calm clips in the stress test set → wide CI (macro-F1 0.67–0.92).
3. Rumination and drinking are temporal behaviours judged from single frames (F1 0.55 and 0.40).
4. The 70/30 combined score is an uncalibrated, unvalidated monitoring heuristic; alerts are file-level.
5. "Stressed" describes similarity to labelled calls, not a diagnosis.
