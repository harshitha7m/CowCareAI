# Video / image dataset audit – CBVD-5

**[V]** verified locally · **[D]** documentation (Li et al., *Sci. Rep.* 2024, PMC11319619; Kaggle page) · **[E]** estimate.

## 1. Inventory [V]

| Item | Count | Format | Notes |
|---|---|---|---|
| `videos/videos/*.mp4` | 687 (IDs 1–689; 236, 309 absent) | H.264 1920×1080, 25 fps, ≈10 s, AAC 8 kHz mono audio | 537 annotated, 150 not |
| `videos_add/videos/*.mp4` | 200 (IDs 700–899) | same, **no audio** | **no annotations** |
| `labelframes/labelframes` | 4,122 jpg 1920×1080 | keyframes `<vid>_<sec>.jpg`, sec 2–7 | 3,199 annotated, 923 without boxes |
| `labelframes_add/labelframes` | 1,200 jpg | keyframes of videos 700–899 | unannotated |
| `minilabelframes` | 4,122 jpg 256×256 | squashed copies of labelframes | – |
| `rawframes_mini/<vid>/` | 686 × 300 jpg 256×256 | 30 fps-equivalent frame dumps, aspect squashed | video 6 missing |
| `CBVD-5.csv` | 25,324 rows | VIA export, pixel boxes, multi-select attribute | identical boxes to AVA csv |
| `annotations/ava_{train,val,test}_v2.1.csv` | 34,102 / 3,761 / 7,522 rows | AVA | test = val ×2 |
| `miniannotations/` | same rows, coords quantised to 1/256 | AVA | val and test byte-identical |
| `*.pkl` dense proposals | 6 | FAIR proposals (pickled) | not used (pickle = code execution risk) |
| `New folder/` | empty | – | created by the user, safe to ignore |

The 887 videos and 215,244 JPGs exactly match the original tree listing in `cbvd_structure.txt` [V].

## 2. Annotation types and behaviour labels

* **Spatio-temporal boxes on keyframes** (1 per second, seconds 2–7 of each 10 s clip) [V]. Not frame-level for
  all frames, no temporal segments, no tracking/identity IDs (entity id is always 1) [V].
* Each box = **one posture** (stand / lying) + **optional activity** (foraging, drinking water, rumination) [V/D].
  Definitions [D]: standing upright; lying recumbent; foraging = head at trough taking/chewing feed;
  drinking = at water source lapping; rumination = rhythmic jaw movement while standing or lying.
* Counts on 25,324 boxes: stand 8,272 · stand+foraging 5,676 · lying+rumination 4,955 · lying 4,505 ·
  stand+rumination 1,124 · stand+drinking 738 · lying+foraging 33 · minor/invalid 21 [V].
* Annotation errors: 13 stand+lying contradictions, 8 boxes without posture, 4 degenerate boxes, 26 boxes extending
  slightly outside the frame (clipped) [V].

## 3. Suitability

| Task | Supported? | Evidence |
|---|---|---|
| Cow detection | **Yes** – boxes appear exhaustive enough for training | Fine-tuned YOLO11n test AP50 0.777 vs COCO 0.22 [V] |
| Image-level behaviour classification (per box) | **Yes**, with multi-label structure | posture F1 0.975; 5-class primary macro-F1 0.622 [V] |
| Video-level / temporal behaviour (clip models, e.g. SlowFast) | Partly – 6 keyframes per clip, rawframes available | paper's SlowFast baseline 21.28 % error on its own random split [D] |
| Tracking (MOT evaluation) | **No ground truth** (no IDs) | tracker used at inference only (ByteTrack), not evaluated [V] |
| Temporal behaviour analysis (time budgets) | Only within 10 s clips; no long sequences of the same animal | 687 random 10 s cuts from 96 h [D] |
| Generalisation | Unseen videos/time windows of the same 7 cameras – yes; unseen cameras – diagnostic only; **unseen farms – no** | leave-one-camera-out primary macro-F1 0.39–0.62 [V] |

## 4. Data quality and leakage risks

* **Shipped splits are unusable**: `ava_test` duplicates `ava_val`; 5 videos are in both train and val [V].
* **Near-duplicate frames**: 6 keyframes per 10 s clip are highly correlated – random image/crop splits (as in the
  previous project) leak; the previous behaviour model also stored each multi-label box under two classes.
* **Camera/scene correlation**: fixed cameras in ID blocks of ~98 videos; neighbouring IDs share scene and lighting
  [V by image clustering + on-screen camera label].
* Same 107 cows appear across videos without identities [D] → animal-level independence cannot be enforced.

## 5. Preprocessing strategy (implemented)

1. `build_cbvd_manifest.py`: union of AVA train+val (deduplicated) → one row per box with posture, activity,
   primary behaviour, pixel box, camera block, usability flags.
2. **Split**: within each camera block, contiguous video-ID ranges 70/15/15 → 375 / 81 / 81 videos (16,906 /
   4,723 / 3,670 usable boxes). No video in two splits (unit-tested).
3. **Detection dataset** (`train_detector.py`): 2 keyframes per train/val video, YOLO labels written to
   `data/yolo_cbvd/` with hard-linked images (originals untouched).
4. **Behaviour dataset** (`extract_behavior_features.py`): each keyframe decoded once, boxes cropped with 10 %
   context to 224×224, frozen EfficientNet-B0 embeddings cached (no crop JPGs written).
5. Evaluation on test videos only; thresholds chosen on val.

Sources: [Li et al. 2024, Sci. Rep. (PMC11319619)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11319619/) ·
[CBVD-5 on Kaggle (CC0)](https://www.kaggle.com/datasets/fandaoerji/cbvd-5cow-behavior-video-dataset) ·
[Cattle-CLIP (AVA-format note)](https://arxiv.org/pdf/2510.09203)
