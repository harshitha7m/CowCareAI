# CowCareAI – data findings and decisions

Every number below was measured on the local files by the scripts in `backend/preprocessing/`
(manifests in `data/manifests/`). Original datasets were never modified.

## 1. BovineTalk (HFC / LFC calls)

| Item | Verified value |
|---|---|
| Location | `audio_data_real/BovineTalk/.../Cattle sounds database (raw data)` |
| Layout | `COWS <date>/COW ID <id>/<HFC|LFC>/` – 10 recording days, 20 cows, each cow recorded on one day (one session) |
| Audio files | 1,148 readable WAVs (1,146 with a `.wav` extension + `HFC_08.15wav`, `LFC_07.30`) |
| Annotated (`out.txt`) | **1,089** rows → HFC 920 / LFC 169, every row matched to a file, `Call type` always equals folder, `sound duration` equals file duration exactly |
| Unverified (not used as labels) | 59 = 56 files of cow 0096 (no `out.txt`, different file naming, two byte-identical pairs incl. `LFC_11_10 - Copy.wav`) + 3 files whose names have typos |
| Format | PCM-16 WAV; 44.1 kHz (568 annotated) or 48 kHz (521); 161 stereo files |
| Recorder ↔ cow | each day one cow at 44.1 kHz and the other at 48 kHz → recorder is confounded with cow identity (irrelevant for HFC/LFC, which occurs on both) |
| Quality | 341 files contain clipped samples (144 with >10 % clipped), 5 LFC files are near-silent (≈ −51 dBFS RMS) |

**Decision.** Supervised set = the 1,089 annotated rows. Split **by cow**: test cows
1882, 2400, 5102, 5420 (195 HFC / 39 LFC); model selection by 5-fold grouped CV over the 15 training cows.

## 2. CowRumIA (stress / calm)

| Item | Verified value |
|---|---|
| Files | 624 WAVs, counts match the README: estres_engorda 194, no_estres_engorda 39, estres_leche 350 (124 adult + 226 calf), no_estres_leche 41 |
| Format | PCM-16 mono, 48 kHz (one file `FS_LNE.wav` is 44.1 kHz, contrary to README), peak-normalised to −1 dBFS, 1.2–4.4 s (README: "~3 s") |
| Provenance | file prefix encodes source (Posta farm, Venaderos ranch, Berlin archive, Freesound "FS", YouTube "NRYT/CMYT", "Inicial"); internet sources appear only in the calm-dairy class |
| Animal IDs | none |

**Critical finding – cross-dataset duplicates.** Audio fingerprinting (validated: modified copies BER 0.06–0.24,
unrelated clips 0.42–0.44) shows **25 of the 39 `no_estres_engorda` ("calm, beef") clips are BovineTalk LFC recordings**
(bit-error-rate ≈ 0, identical durations): all 22 `Inicial_NEE`, both `InicialFrecuencias_NEE` and `Posta_NEE (1)`.
BovineTalk records Holstein dairy cows in an experimental protocol, so both the "beef" and the "calm" labels of these
clips are contradicted by their real source, and the `Posta_` prefix is not reliable provenance.

**Decisions.**
* Binary mapping: `estres_engorda`, `estres_leche` → **stressed**; `no_estres_engorda`, `no_estres_leche` → **calm**.
  Original labels and sub-groups (beef / dairy adult / dairy calf) are kept in `cowrumia.csv`.
* The 25 BovineTalk copies are **excluded** (`include_default = False`). Sensitivity run that adds them to training:
  test macro-F1 0.765 vs 0.815 without them (`outputs/reports/audio_stress_with_bt_copies_report.json`).
* 7 groups of clips share audio inside CowRumIA (overlapping cuts); groups are kept on one side of the split.
* Split: StratifiedGroupKFold fold 0 as test (107 stressed / 12 calm); remaining 480 clips for training/CV.
* Imbalance (544 : 80 overall): class-weighted loss, threshold tuned on out-of-fold training predictions only,
  metrics = per-class P/R/F1, macro-F1, balanced accuracy, ROC-AUC, confusion matrix, grouped bootstrap CI.
* Shortcut check: clip **duration alone** reaches ROC-AUC 0.70 on the test set (calm clips are shorter). Audio windows
  are tiled to a fixed 2 s so duration is not visible to the model through padding.

**Limits.** No animal or session IDs → generalisation to unseen animals/farms cannot be measured. Only 12 calm test clips
→ wide confidence intervals. "Stressed" means "resembles calls labelled stress in CowRumIA", not a diagnosis.

## 3. CBVD-5 (images, videos, behaviour boxes)

| Item | Verified value |
|---|---|
| Videos | 887 MP4 (H.264 1920×1080, 25 fps, ≈10 s): 687 in `videos/` (IDs 1–689, 236 and 309 absent) with 8 kHz AAC audio; 200 in `videos_add/` (700–899) **without audio and without any annotation** |
| Frames | `labelframes` 4,122 + `labelframes_add` 1,200 keyframes (1920×1080); `minilabelframes` 4,122 (256×256); `rawframes_mini` 686 folders × 300 frames (256×256, aspect squashed) |
| Annotations | `CBVD-5.csv` (VIA export) and `annotations/ava_{train,val}_v2.1.csv` contain the **same 25,324 boxes** on 3,199 keyframes of 537 videos (keyframes at 2–7 s) |
| Labels | multi-label per box: posture (stand / lying) + optional activity (foraging / drinking water / rumination); 13 boxes say both stand and lying, 8 have no posture, 4 degenerate boxes |
| Identity | AVA entity id is always 1 → **no tracking IDs** |
| Shipped splits | `ava_test` = `ava_val` duplicated twice (not independent); 5 videos appear in both train and val; `miniannotations` val and test are byte-identical |
| Cameras | fixed fisheye cameras of one barn in video-ID blocks of ~98 (on-screen camera label; confirmed by image clustering) |

**Decisions.**
* Own split: inside each of the 7 camera blocks, contiguous video-ID ranges 70 / 15 / 15 → 375 / 81 / 81 videos.
  No video contributes to more than one split. Leave-one-camera-out is reported as an unseen-viewpoint diagnostic.
* Labels: 5-class *primary behaviour* (activity if present else posture) for the dashboard, plus separate posture and
  activity heads. The old single-folder crop dataset (25,324 crops, previous project) stored the same box under two
  different classes and used a random crop-level split, so its 79.8 % validation accuracy is not comparable and the
  checkpoint was not reused.
* Detector: the old fine-tuned YOLO11n used a random per-image split of all keyframes (every video seen in training),
  so it cannot be evaluated cleanly on CBVD; it is reported only as a leaky reference.
* COCO-pretrained YOLO11n/YOLOv8n reach only AP50 ≈ 0.20–0.23 (recall ≈ 0.12) on the held-out test keyframes: the
  fisheye barn views differ strongly from COCO, so fine-tuning was justified. A clean YOLO11n was fine-tuned on
  2 keyframes per TRAIN video (742 images; neighbouring keyframes of a 10 s clip are near-duplicates) at 416 px:
  stage 1 backbone frozen (plateau val mAP50 ≈ 0.61 after 4 epochs), stage 2 full network from the stage-1 weights
  (val mAP50 0.798, **selected**), stage 3 continued from stage 2 (early-stopped at 0.788, **rejected** on val).
  Confidence threshold 0.30 chosen on val (max F1 / min count error). Test (485 keyframes, 3,677 cows): AP50 0.777,
  P 0.74 / R 0.71, count MAE 1.69.
  Input size is not the bottleneck (the old model scores val mAP50 0.952 at 416 vs 0.974 at 640); more data/epochs
  (e.g. all 6 keyframes per video on a GPU) is the main lever for further gains.

**Limits.** One farm, one breed, 7 cameras, 10-second clips → no claim about other farms. Rumination and drinking
are temporal behaviours judged here from single frames.

## 4. Can audio and video be fused?

No. No dataset links an audio clip to a video, an animal, or a shared timestamp/session. CBVD videos carry an 8 kHz
audio track, but it is unlabelled. The app therefore analyses each modality separately, shows them side by side, and
offers an explicitly *experimental* weighted score (docs/SCORING.md) – this is multimodal **presentation**, not validated
multimodal fusion.
