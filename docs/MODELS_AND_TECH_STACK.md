# CowCareAI – how the models work, and the tech stack

CowCareAI runs **four separate models**: two listen, two look. Each one answers a different question, was trained on a
different dataset, and is evaluated on data it never saw during training. Their outputs are shown side by side in the
dashboard and combined only by a documented, experimental score.

```
                ┌──────────────── VIDEO ─────────────────┐            ┌──────────── AUDIO ─────────────┐
 uploaded .mp4 ─► frames (5 per second)                   │ uploaded ─► decode to 16 kHz mono (FFmpeg)    │
                │   │                                     │  .wav/.mp3│   │                              │
                │   ▼  Model 3: Cow detector (YOLO11n)    │           │   ▼ 2-second windows, 1 s step   │
                │   boxes + ByteTrack IDs ("Cow 7")       │           │   ├─► Model 1: Stress vs calm    │
                │   │                                     │           │   └─► Model 2: High vs low call  │
                │   ▼  Model 4: Behaviour (EfficientNet)  │           └───────────────┬────────────────┘
                │   Standing / Lying / Foraging /         │                           │
                │   Drinking / Ruminating per cow         │                           │
                └───────────────┬─────────────────────────┘                           │
                                ▼                                                     ▼
                annotated video, counts, per-cow summaries         per-window probabilities, file verdicts
                                └──────────────► combined score (70 % video / 30 % audio) ◄────┘
                                                 Telegram alert (stress AND high-frequency call)
```

---

## Model 1 – Audio: stressed vs calm vocalisation

| | |
|---|---|
| **Question** | Does this cow call sound like the calls labelled *stress* or *calm* in the CowRumIA dataset? |
| **Input** | Any audio file (WAV, MP3, FLAC, OGG, M4A) |
| **Output** | `stressed` / `calm`, probability, and a probability for every 2-second window |
| **Training data** | CowRumIA – 599 clips (544 stressed, 80 calm originally; 25 calm clips removed because they are copies of BovineTalk recordings) |

**How it works**
1. The audio is decoded once by FFmpeg to 16 kHz mono and cut into 2-second windows (1-second step). Very quiet windows
   (below −45 dBFS) are skipped as "no call".
2. Each window goes through **PANNs Cnn14**, a 14-layer convolutional network pretrained by Kong et al. (2020) on
   **AudioSet** (2 million YouTube clips, 527 sound classes). We do **not** retrain it; we only read its 2,048-number
   "embedding" – a compact description of what the sound is like.
3. A **logistic regression** (scikit-learn, class-weighted so the rare *calm* class counts as much as *stressed*) turns
   the embedding into P(stressed). The file verdict is the mean over all windows, compared with a threshold of **0.57**
   that was tuned on training data only.

**Why this design:** only ~600 clips exist – far too few to train a deep network from scratch. A frozen pretrained
network plus a small classifier is fast on a CPU and much less prone to over-fitting. In cross-validation this beat a
hand-crafted-feature baseline slightly for this dataset (mixed sources).

**Test result (119 unseen clips):** macro-F1 **0.815** (95 % CI 0.67–0.92), balanced accuracy 0.815, ROC-AUC 0.938;
calm recall 8/12, stressed recall 103/107.
**Limits:** only 12 calm clips in the test set; no animal IDs, so performance on new farms is unknown; "stressed"
means *sounds like* a labelled stress call – not a diagnosis.
Files: `models/audio_stress/model.joblib`, code `backend/training/train_audio.py`.

---

## Model 2 – Audio: high-frequency vs low-frequency call (HFC / LFC)

| | |
|---|---|
| **Question** | Is the call a high-frequency (open-mouth, long-distance, arousal) or low-frequency (closed-mouth, close-contact) call? |
| **Input / output** | Same audio windows as Model 1 → `HFC` / `LFC` + probability |
| **Training data** | BovineTalk – 1,089 manually annotated calls of 19 dairy cows (920 HFC, 169 LFC) |

**How it works**
1. Same 2-second windows as Model 1.
2. For each window we compute **221 classic acoustic features** with librosa: log-mel spectrogram statistics (64 bands),
   20 MFCCs and their changes over time, spectral centroid, bandwidth, roll-off, flatness, zero-crossing rate.
3. A **logistic regression** maps them to P(HFC); decision threshold **0.20** (tuned on training data).

**Why this design:** HFC vs LFC is mainly about pitch and spectral shape, which classic features capture directly. In
cross-validation these features beat the Cnn14 embedding (AUC 0.979 vs 0.940) and are cheaper.

**Test result (4 cows never seen in training, 234 calls):** macro-F1 **0.977** (95 % CI 0.92–1.00), ROC-AUC 0.998;
only 3 of 234 calls wrong.
**Limits:** one farm and one recording protocol; probabilities between 0.2 and 0.5 are borderline.
Files: `models/audio_call_type/model.joblib`.

---

## Model 3 – Video: cow detector (+ tracker)

| | |
|---|---|
| **Question** | Where is every cow in the frame? |
| **Input** | Video frames (sampled at 5 per second) |
| **Output** | Bounding boxes with confidence, a track ID per cow ("Cow 7"), cow counts over time |
| **Training data** | CBVD-5 – 742 keyframes from 372 training videos (7 barn cameras), all cows boxed |

**How it works**
1. **YOLO11n** (Ultralytics) – a small, fast object detector (≈2.6 million parameters). It starts from weights
   pretrained on the COCO dataset, which already contains a "cow" class.
2. COCO cows look nothing like these overhead fisheye barn cameras (pretrained recall only 12 %), so it was
   **fine-tuned** on CBVD-5 in two stages on the CPU: (1) backbone frozen, 4 epochs; (2) whole network, 10 epochs.
   Images are 416 px; total ≈45 minutes. A third stage was tried and rejected because it was not better on validation.
3. **ByteTrack** links boxes across frames so each cow keeps an ID; IDs are used to smooth behaviour labels and to
   build per-cow summaries. (IDs can switch when cows overlap – they are not permanent identities.)
4. Confidence threshold **0.30** (chosen on validation videos).

**Test result (81 unseen videos, 485 keyframes, 3,677 cows):** AP50 **0.777** (COCO model: 0.22), precision 0.74,
recall 0.71, average count error 1.7 cows per frame.
Files: `models/detector/cow_yolo11n_cbvd.pt`, code `backend/training/train_detector.py`.

---

## Model 4 – Video: behaviour recognition

| | |
|---|---|
| **Question** | What is each detected cow doing? |
| **Input** | The image crop of each detected cow |
| **Output** | Standing · Lying down · Foraging · Drinking water · Ruminating (+ posture and activity separately), with confidence |
| **Training data** | CBVD-5 – 25,299 annotated cow boxes from 537 videos |

**How it works**
1. Each cow box is cut out (with 10 % margin) and resized to 224×224.
2. **EfficientNet-B0** (torchvision, pretrained on ImageNet, kept frozen) converts the crop into 1,280 numbers.
3. Three small **neural-network heads** (scikit-learn MLP, 256 hidden units) read those numbers:
   * *primary behaviour* (5 classes, shown on the video),
   * *posture* (standing / lying),
   * *activity* (none / foraging / drinking / ruminating).
4. In a video, each cow's predictions are averaged over the last ~2 seconds of its track, so labels do not flicker.
   Behaviour runs 2.5 times per second to keep processing fast.

**Why this design:** the dataset labels posture and activity together (a cow can be *lying* and *ruminating*), so the
labels were split into heads instead of forcing one label per box. Frozen features made training take minutes on a
CPU instead of hours.

**Test result (81 unseen videos, 3,670 boxes):** posture macro-F1 **0.975**; 5-class behaviour macro-F1 **0.622**
(Standing 0.87, Foraging 0.69, Lying 0.59, Ruminating 0.55, Drinking 0.40).
**Limits:** rumination and drinking are *movements* (jaw, head) that a single still frame barely shows; on a camera
never seen in training, accuracy drops (macro-F1 0.39–0.62). A model that looks at several frames per cow is the next
improvement.
Files: `models/behavior/heads.joblib`, code `backend/training/train_behavior.py`.

---

## Combined score and alert (not a model – a documented rule)

* **Score** = 0.7 × video part + 0.3 × audio part.
  Video part = share of observed cow-time spent idle (standing 1.0, lying 0.5, feeding/drinking/ruminating 0).
  Audio part = P(stressed) from Model 1. It is an **experimental monitoring score**, not a probability of illness.
  If one modality is missing, the score is shown as unavailable instead of pretending the missing part is zero.
* **Telegram alert** fires when one 2-second audio window has P(stressed) ≥ 0.70 **and** P(HFC) ≥ 0.70. The message
  includes the annotated video frame with the most cows. The same audio file does not alert again within 10 minutes; a 60-second cooldown
  prevents bursts; held-back alerts can be sent by hand. Details: [SCORING.md](SCORING.md).

## How the models were evaluated (why the numbers can be trusted)

* **No leakage:** calls from the same cow, clips that share audio, and frames from the same video were always kept on
  the same side of the train/test split. The dataset's own CBVD-5 "test" file turned out to be a copy of its
  validation file, so a new split was made.
* **Test data never used for choices:** model type, settings, thresholds and early stopping were chosen on training
  cross-validation or validation videos; the test set was scored once at the end.
* **Shortcut checks:** a "clip length only" baseline shows whether a model could cheat (for CowRumIA it reaches
  AUC 0.70, for BovineTalk 0.53).
* **Honest metrics:** per-class precision, recall and F1, confusion matrices and 95 % confidence intervals – never
  accuracy alone. Full reports: `outputs/reports/*.json`. Data findings: [DATA_DECISIONS.md](DATA_DECISIONS.md) and
  [audit/](audit/).

---

## Tech stack

| Layer | Technology (version) | Used for |
|---|---|---|
| Language | Python 3.10 (virtual env `.venv`) | backend, training, tests |
| Deep learning | **PyTorch 2.8 (CPU)**, torchvision 0.23 | EfficientNet-B0 behaviour features, Cnn14 audio features |
| Object detection | **Ultralytics 8.3.179** (YOLO11n), ByteTrack (+ `lap` 0.5.12) | cow detection, fine-tuning, tracking |
| Audio | **librosa 0.11**, soundfile 0.14, torchlibrosa 0.1.0, soxr | features, spectrograms for Cnn14 |
| Pretrained weights | PANNs **Cnn14_16k** (AudioSet), **EfficientNet-B0** (ImageNet), **YOLO11n** (COCO) | transfer learning |
| Classic ML | **scikit-learn 1.7.2**, NumPy 2.1, SciPy 1.15, pandas 2.3, joblib | classifiers, metrics, manifests |
| Video / media | **OpenCV 4.12**, **FFmpeg** (2024-12 build) | frame reading, drawing boxes, H.264 encoding, audio decoding |
| Backend API | **FastAPI 0.115**, Uvicorn 0.32, python-multipart | REST API, uploads, video streaming (HTTP Range) |
| Database | **SQLite** (Python `sqlite3`) | jobs, results, alert log |
| Background work | Python worker thread + queue | analyses run without blocking the website |
| Alerts | **Telegram Bot API** via `requests` | text + photo alerts |
| Frontend | **React 18.3**, React Router 6.28, **Vite 5.4**, plain CSS, SVG charts | dashboard (mobile-friendly, light/dark) |
| Testing | **pytest 8.3** (31 tests), FastAPI TestClient | data, models, API, uploads, alerts |
| Tooling | VS Code (tasks + debug configs in `.vscode/`), Node.js 24 / npm | development on Windows 11 |
| Hardware | AMD Ryzen 5 5500U CPU, 8 GB RAM, **no GPU required** | training and inference |

Speed on this laptop: a 10-second 1080p video takes ≈20–25 s; a 3-second call ≈2 s.
