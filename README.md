# CowCareAI – sensor-free cattle monitoring (audio + video)

Final-year project. Upload a farm **video** and/or a cattle **audio** recording; the app detects and tracks cows,
recognises five behaviours, classifies vocalisations (stress vs calm, high- vs low-frequency call), produces an
annotated video, an experimental 70/30 monitoring score and optional Telegram alerts.

> Research prototype. Outputs are monitoring cues, **not** veterinary diagnoses. Every limitation is documented in
> [docs/DATA_DECISIONS.md](docs/DATA_DECISIONS.md) and [docs/SCORING.md](docs/SCORING.md).
>
> **Full explanation of the whole project** (every step, every model, why each input is prepared that way, why 70/30):
> [docs/PROJECT_EXPLAINED.md](docs/PROJECT_EXPLAINED.md)
>
> How the models work + tech stack: [docs/MODELS_AND_TECH_STACK.md](docs/MODELS_AND_TECH_STACK.md)
>
> Dataset audit: [DATASET_AUDIT](docs/audit/DATASET_AUDIT.md) · [AUDIO_DATASET_COMPARISON](docs/audit/AUDIO_DATASET_COMPARISON.md) ·
> [VIDEO_DATASET_AUDIT](docs/audit/VIDEO_DATASET_AUDIT.md) · [COWCAREAI_DATA_PLAN](docs/audit/COWCAREAI_DATA_PLAN.md) ·
> [DATASET_ISSUES](docs/audit/DATASET_ISSUES.md) (sources, licences, discrepancies, open questions).

## Quick start (Windows 11, CPU only)

Prerequisites: Python 3.10, Node.js 18+, FFmpeg on PATH (`winget install Gyan.FFmpeg`).

```bat
setup_windows.bat        :: venv + pinned packages + frontend build (one time)
run_backend.bat          :: API + dashboard on http://127.0.0.1:8000
```

* Dashboard: http://127.0.0.1:8000 · API docs: http://127.0.0.1:8000/docs
* Frontend hot reload (optional): `run_frontend_dev.bat` → http://localhost:5173 (proxies `/api` to port 8000)
* Telegram (optional): copy `.env.example` → `.env`, set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`, restart,
  then **Alerts → Send test alert**. Without them, alerts are still evaluated and logged as `not_configured`.
* Command-line analysis: `.venv\Scripts\python -m backend.run_analysis --video clip.mp4 --audio call.wav`
* Tests: `.venv\Scripts\python -m pytest -q`
* Retrain everything from the original datasets: `train_all.bat` (cached steps are skipped; see *Training* below).

The datasets stay where they are (`audio_data_real/`, `video_data_real/`) and are only read.

### Run from VS Code

**Simplest:** open `app.py` and press ▶ **Run Python File** (top-right). The dashboard opens at http://127.0.0.1:8000;
stop it with **Ctrl+C** in the terminal. (`python app.py` in any terminal does the same.)

More options:

1. **File → Open Folder…** → `D:\Desktop\Project_real`. Accept the recommended extensions (Python, Python Debugger).
2. The interpreter is preset to `.venv\Scripts\python.exe` (`.vscode/settings.json`); if VS Code asks, pick it via
   **Ctrl+Shift+P → Python: Select Interpreter**.
3. **Start the app:** **Ctrl+Shift+B** (default build task *CowCare: run app*) → open http://127.0.0.1:8000.
   Stop it with the trash-can icon on the task's terminal.
4. Other one-click tasks (**Ctrl+Shift+P → Tasks: Run Task**): *frontend dev server* (hot reload on :5173, keep the
   app task running), *build frontend* (after editing `frontend/src`), *run all tests*, *analyse demo video + audio (CLI)*,
   *retrain everything*.
5. **Debugging:** Run and Debug panel (**Ctrl+Shift+D**) → *CowCare: debug backend* (breakpoints in `backend/…`),
   *debug one analysis (CLI)*, or *debug tests*. Tests also appear in the Testing panel (beaker icon).

Only one server can use port 8000 – stop the task before starting the debug configuration (or vice versa).

## What the system does

```
video ─► frames sampled at 5 fps ─► YOLO11n cow detector (fine-tuned on CBVD-5) ─► ByteTrack IDs
                                     └► crop ─► frozen EfficientNet-B0 ─► behaviour heads (2.5 fps, ~2 s track smoothing)
       every original frame ─► boxes/labels drawn ─► ffmpeg H.264 (+ original audio) ─► annotated.mp4
audio ─► ffmpeg decode to 16 kHz mono ─► 2 s windows / 1 s hop ─► silence gate
                                     ├► PANNs Cnn14 embedding ─► stress vs calm classifier
                                     ├► log-mel/MFCC statistics ─► HFC vs LFC classifier
                                     └► AudioSet animal-sound score (weak cue: is there an animal call?)
both ─► separate results + experimental score S = 0.7·V + 0.3·A ─► alert rule ─► Telegram (cooldown + dedup)
```

Jobs run in one background worker thread (keeps RAM bounded on a 7 GB laptop); the API returns immediately and the
dashboard polls progress. Results, model versions, errors and alert status are stored in SQLite (`data/cowcare.sqlite3`).

## Models and honest evaluation

All numbers are on **held-out test data that was never used for training, model selection, early stopping or
threshold tuning**. Full reports: `outputs/reports/*.json`. Plain-language explanation of every model and the tech stack:
[docs/MODELS_AND_TECH_STACK.md](docs/MODELS_AND_TECH_STACK.md).

| # | Task | Data / split | Model | Test result |
|---|---|---|---|---|
| 1 | Stress vs calm vocalisation | CowRumIA, 599 clips (25 BovineTalk copies excluded); grouped split; test 107 stressed / 12 calm | frozen PANNs Cnn14 embedding + logistic regression (class-weighted) | macro-F1 **0.815** (95 % CI 0.67–0.92), balanced acc. 0.815, ROC-AUC 0.938; calm recall 8/12 |
| 2 | HFC vs LFC call | BovineTalk 1,089 annotated calls, 19 cows; **4 unseen test cows** (195 HFC / 39 LFC) | log-mel/MFCC statistics + logistic regression (beat Cnn14 in grouped CV: AUC 0.979 vs 0.940) | macro-F1 **0.977** (cow-bootstrap CI 0.92–1.00), balanced acc. 0.982, ROC-AUC 0.998 |
| 3 | Cow detection | CBVD-5: 742 keyframes of 372 train videos; val 81 / test 81 videos (all 485 test keyframes, 3,677 cows) | YOLO11n (COCO) fine-tuned at 416 px, 2 stages | AP50 **0.777**, precision 0.74 / recall 0.71 at conf 0.30 (chosen on val), count MAE 1.69 cows/frame; COCO YOLO11n only AP50 0.22 (recall 0.12) |
| 4 | Behaviour (5 classes) | CBVD-5 25,299 boxes; 375 / 81 / 81 videos, contiguous ID ranges per camera | frozen EfficientNet-B0 + MLP heads | primary macro-F1 **0.622** (CI 0.56–0.67); posture (stand/lying) **0.975**; activity 0.605 |

Detector notes: the old project's fine-tuned YOLO scores AP50 0.96 on the same test keyframes, but it was trained on a random
per-image split that included these test videos, so that number is not a valid estimate (reported as a leaky reference).
Continuing training from the selected model with a restarted schedule (stage 3) did not improve val mAP50 (0.788 < 0.798), so the
next lever is more training data – all 6 keyframes per video (3× images) and a longer schedule, ideally on a GPU.

Audio thresholds: stress 0.57 and HFC 0.20 were tuned on out-of-fold training predictions. 0.20 is the lower edge of the
search grid, so P(HFC) between 0.2 and 0.5 is a borderline call (e.g. the single LFC test error has P(HFC)=0.47). Probabilities
come from class-weighted models and are not calibrated; the dashboard shows P and the threshold side by side.

Shortcut checks: clip duration alone gives AUC 0.53 for call type (no shortcut) but **0.70 for stress** (calm clips are
shorter in CowRumIA) – the model sees fixed 2 s tiled windows, not durations.

Behaviour per class (test F1): Standing 0.87 · Foraging 0.69 · Lying_Down 0.59 · Rumination 0.55 · Drinking_Water 0.40.
Most errors are lying-idle ↔ ruminating and standing ↔ drinking: both differences are *movements* (jaw, head) that a
single frame barely shows. On a camera never seen in training (leave-one-camera-out) primary macro-F1 falls to 0.39–0.62,
so expect lower accuracy in other barns.

### What the data cannot support (documented, not hidden)

* **No validated audio–video fusion**: no dataset links a sound to a video, an animal or a shared timestamp. The app
  shows both modalities side by side; the 70/30 score is an *experimental, uncalibrated* monitoring score.
* **No diagnosis**: "stressed" = similar to calls labelled stress in CowRumIA. No health/illness labels exist.
* **No persistent cow identity**: CBVD-5 has no identity labels; ByteTrack IDs are per video and can switch.
* **Generalisation**: one barn (CBVD-5), one farm protocol (BovineTalk), no animal IDs in CowRumIA → no claim about
  unseen farms. CowRumIA has only 80 calm clips (55 after removing BovineTalk copies).

## Previous project artefacts (checked, not reused)

Found in `D:\Desktop\Major_Project0\Projecttttttt\CowCareAI`: `behaviour_classifier.keras` (EfficientNetB0, reported 79.8 %)
and a fine-tuned YOLO `cow_detector/best.pt`. Both were trained on random image/crop-level splits (every video seen in
training; the behaviour crops stored each multi-label box under two different classes), so their scores are not valid
estimates. The old detector is kept only as a *leaky reference* row in the detector report.

## Project structure

```
backend/
  api/main.py               FastAPI routes (upload, jobs, artifacts with HTTP Range, models, health, alerts, Telegram test, cleanup)
  services/                 audio_service, video_service, scoring, alerts, jobs (worker), model_registry (load-once)
  models/                   cnn14.py (PANNs), audio_features.py (shared front-end), behavior.py (crop embedder)
  preprocessing/            audio/CBVD manifest builders, audio fingerprinting (duplicate detection)
  training/                 feature extraction (cached), train_audio, train_behavior, train_detector, eval_detector
  database/db.py            SQLite (jobs, alerts)
  run_analysis.py           CLI
frontend/src/               React + Vite dashboard (pages/, components/, services/api.js)
data/manifests/             verified manifests + summaries (small CSV/JSON)
data/cache/                 cached audio windows & crop embeddings (re-created by training scripts)
models/                     audio_*/model.joblib, behavior/heads.joblib, detector/cow_yolo11n_cbvd.pt, pretrained/
outputs/reports/            evaluation reports;  outputs/jobs/<id>/  annotated.mp4, detections.csv, result.json
uploads/<id>/               uploaded files (server-chosen names)
tests/                      manifest, model, API, upload, video-serving tests
docs/                       DATA_DECISIONS.md, SCORING.md
```

## API

| Method | Route | Purpose |
|---|---|---|
| POST | `/api/jobs` (multipart `video`, `audio`) | upload + queue a job (202) |
| GET | `/api/jobs`, `/api/jobs/{id}`, `/api/jobs/{id}/status` | history, full result, lightweight progress |
| GET | `/api/jobs/{id}/artifacts/{video|detections|result}` | stream (Range) or `?download=true` |
| DELETE | `/api/jobs/{id}` | delete job + files |
| GET | `/api/models`, `/api/health` | model availability/metrics, system health (ffmpeg, Telegram, CPU) |
| GET | `/api/alerts` · `/api/telegram/status` · POST `/api/telegram/test` | alert log and Telegram checks |
| POST | `/api/maintenance/cleanup?older_than_days=7` | remove old finished jobs |

## Training (reproducible, CPU)

`train_all.bat` runs, in order (measured on Ryzen 5 5500U, 6 cores, no GPU):

| Step | Script | Time |
|---|---|---|
| audio manifests + fingerprint duplicate scan | `preprocessing.build_audio_manifests` | ~2 min |
| CBVD manifest + split | `preprocessing.build_cbvd_manifest` | ~15 s |
| audio window features (Cnn14 + handcrafted), cached | `training.extract_audio_features` | ~7 min |
| HFC/LFC + stress classifiers | `training.train_audio call_type|stress` | ~30 s each |
| crop embeddings (25,299 boxes), cached | `training.extract_behavior_features` | ~26 min |
| behaviour heads + camera diagnostic | `training.train_behavior` | ~17 min |
| detector fine-tune | `training.train_detector --epochs 12 --imgsz 416` | ~45 min (stage 1 frozen 4 epochs + stage 2 full 10 epochs); a 3rd stage was tried and rejected on val |
| detector evaluation | `training.eval_detector` | ~5 min |

To train elsewhere (e.g. a GPU machine), copy the project, run the same scripts, and copy back `models/` – the app only
loads files from `models/`.

## Measured inference speed (Ryzen 5 5500U, CPU only, models pre-loaded)

| Input | Time | Breakdown |
|---|---|---|
| 10 s 1080p25 CBVD video (≈12 cows) | **≈20 s** (0.5× real time) | detection+tracking 5 fps ≈ 4 s · behaviour 2.5 fps ≈ 10.5 s · decode/draw/H.264 encode ≈ 5.5 s |
| 3 s WAV call | **≈2 s** | ffmpeg decode, 3 windows, Cnn14 + handcrafted features, both classifiers |
| Server start | API ready in ~5 s; all models warm in the background in ~30 s | |

Optimisations applied: models loaded once (registry + start-up warm-up); one worker thread; detector on 5 fps samples
and behaviour on 2.5 fps (labels held per track in between); all crops of a frame embedded in one batch
(channels-last, `inference_mode`); audio decoded once straight to 16 kHz by ffmpeg and silent windows skipped;
one Cnn14 pass shared by both audio models; frames piped directly into ffmpeg (no temp files); output frames resized
with bilinear interpolation (INTER_AREA cost 5 s per 10 s clip). TorchScript freezing was benchmarked and was
*slower* (45 vs 32 ms/crop) so it is not used. Speed knobs (see `.env.example`): `COWCARE_VIDEO_SAMPLE_FPS`,
`COWCARE_VIDEO_BEHAVIOR_FPS`, `COWCARE_VIDEO_MAX_OUTPUT_WIDTH`, `COWCARE_DETECT_IMGSZ`.

## Verified

* `pytest`: 31 tests – manifests & leakage (9), model loading, scoring policy, alert rule/cooldown/dedup (10),
  API: health, models, upload validation (no file / bad type / empty / corrupt audio), audio-only job, missing model,
  video+audio job, HTTP Range video serving (206/416), artifact allow-list, ffmpeg-missing fallback, Telegram
  not configured (11).
* End-to-end in the browser: job with CBVD test video 196 + CowRumIA test clip → annotated 1280×720 H.264 video
  plays and seeks in the dashboard; video, audio and combined pages render; no horizontal scrolling at 375 px width.
* Not verified: a real Telegram delivery (no bot token on this machine) – use **Alerts → Send test alert** after
  setting `.env`.

## Next improvements (by expected value)

1. Temporal behaviour model (e.g. features over 1–2 s of frames per track) – rumination/drinking are movements.
2. Retrain the detector on all 6 keyframes per video with a longer schedule (GPU recommended): `train_detector --frames-per-video 6`.
3. More calm vocalisations with animal/session IDs to evaluate the stress model on unseen animals.
4. A synchronised, identity-linked audio+video dataset is required before any real multimodal fusion can be validated.

