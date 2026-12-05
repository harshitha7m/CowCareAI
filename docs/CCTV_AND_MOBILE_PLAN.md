# CCTV integration and mobile access – understanding and phased roadmap

Status: **planning only – no code changed yet.** Written 2026-11-16 after re-inspecting the actual source in
`D:\Desktop\Project_real` (no ZIP needed – the workspace is the source). Labels: **[V]** verified on this machine or in
code, **[D]** from documentation, **[E]** estimate, **[H]** hypothesis to test on the real camera.

---

## 1. What CowCareAI is today (from the code, not from memory)

| Area | What the code actually does | Where |
|---|---|---|
| Input | **Uploaded files only**: one video and/or one audio file per job (`POST /api/jobs`), stored in `uploads/<job_id>/` | `backend/api/main.py` |
| Jobs | SQLite row → in-memory queue → **one background worker thread** runs video, then audio, then score + alert | `backend/services/jobs.py`, `backend/database/db.py` (tables `jobs`, `alerts`) |
| Video | `analyze_video(path, out_dir)`: OpenCV reads a **file**, YOLO11n (CBVD-fine-tuned, 416 px, conf 0.30) + ByteTrack on 5 fps samples, behaviour at 2.5 fps, annotated H.264 via FFmpeg | `backend/services/video_service.py` |
| Behaviour | **Frozen EfficientNet-B0 embeddings + 3 MLP heads** (primary 5 classes, posture, activity) – not a fine-tuned EfficientNet classifier | `backend/models/behavior.py`, `models/behavior/heads.joblib` |
| Audio | `analyze_audio(path)`: FFmpeg decodes a **file** to 16 kHz mono, 2 s windows / 1 s hop; **stress = PANNs Cnn14 embedding + logistic regression**; **HFC/LFC = 221 hand-crafted librosa features + logistic regression** (Cnn14 is *not* used for HFC/LFC) | `backend/services/audio_service.py` |
| Models | Loaded once by `model_registry.registry`, warmed up at server start | `backend/services/model_registry.py` |
| Combined | `S = 0.7·V + 0.3·A`, experimental and unvalidated; unavailable if a modality is missing | `backend/services/scoring.py` |
| Alerts | Telegram (text + annotated photo), rule = stress ≥ 0.70 AND HFC ≥ 0.70 in the same 2 s window, 10-min per-file de-dup, 60 s cooldown, manual "send now" | `backend/services/alerts.py` |
| Frontend | React 18 + Vite: Overview, New analysis, Analysis jobs, Job page (video/audio/combined tabs), Alerts; already responsive (checked at 375 px); **no PWA manifest / service worker yet** | `frontend/src/` |
| Server | Uvicorn bound to **127.0.0.1:8000** (laptop only); CORS limited to localhost:5173 | `app.py`, `backend/api/main.py` |
| Endpoints | `POST/GET /api/jobs`, `GET /api/jobs/{id}`, `/status`, `DELETE`, `/artifacts/{video,detections,result,alert_frame}`, `POST /alert/send`, `GET /api/alerts`, `/api/health`, `/api/models`, `/api/telegram/{status,test}`, `POST /api/maintenance/cleanup` | `backend/api/main.py` |

Datasets actually used by the trained models: **CBVD-5, BovineTalk, CowRumIA**. *MmCows is not used anywhere in the
current code* (it only existed in an older project folder). The `datasets/` folder in the project root holds a few
loose test files (2 videos, 8 WAVs) and is not used by the code.

## 2. The camera

CP PLUS **CP-UNC-DA21PL3C-Y** – 2 MP IR dome, 3.6 mm, built-in mic, IP67, H.265/H.264, G.711a/G.711µ/G.726/PCM audio,
RTSP, ONVIF S/T, RJ45, 12 V DC or PoE [user + label]. No public datasheet exists for this exact variant (the CP PLUS page
returns 404); sibling models (DA21PL3-Y, DA21PL3C-L-Y) list **max ~2.8–4.5 W** [D] → a 12 V **1 A** adapter is ample.
CP PLUS IP cameras commonly use Dahua-style firmware; the expected RTSP path is
`rtsp://<user>:<password>@<camera-ip>:554/cam/realmonitor?channel=1&subtype=0` (main) / `subtype=1` (sub) **[H – must be
verified on the camera]**. The default IP is **not documented** for this model **[H]**; we will discover it (§5).

## 3. Findings that shape the plan

1. **The laptop has no Ethernet port** [V – `Get-NetAdapter` shows only "Realtek RTL8821CE 802.11ac" Wi-Fi and Bluetooth].
   A direct camera↔laptop cable needs a **USB-to-Ethernet adapter**.
2. **Windows "hosted network" is not supported** by this Wi-Fi card [V – `netsh wlan show drivers`]; the newer *Mobile
   Hotspot* may still work but often needs an internet connection to share **[H]**. A laptop-hosted Wi-Fi for phones
   is therefore unreliable.
3. **Camera audio quality matters for the stress model** [V – simulation on the held-out test sets]:

   | Model | Original audio | Simulated CCTV audio (8 kHz G.711 µ-law) |
   |---|---|---|
   | Stress vs calm | macro-F1 0.815, AUC 0.938 | **macro-F1 0.709, AUC 0.861** |
   | HFC vs LFC | macro-F1 0.977, AUC 0.998 | macro-F1 0.960, AUC 0.998 |

   → Prefer **PCM / 16 kHz** on the camera if the menu offers it; otherwise retrain the stress head on 8 kHz-simulated
   audio (cheap: cached-feature retraining, minutes) and report the drop honestly.
4. **CPU budget** [V – measured]: full analysis of 1080p video runs at ~0.4–0.5× real time (≈12 cows). Continuous,
   every-frame live analysis of video is **not possible** on this laptop; audio analysis is cheap (≈0.15 s per 2 s window).
5. **Telegram needs internet**; the farm has none. Alerts must also appear **in the dashboard** (local), and Telegram
   works only when the laptop has internet (e.g. USB/Wi-Fi tethering from a phone).
6. **Browsers cannot play RTSP.** Live video must be converted (MJPEG, HLS or WebRTC – §6).
7. **Service workers (full PWA) need HTTPS** except on `localhost`. Over `http://<laptop-ip>:8000` a phone can still
   "Add to Home screen", but offline caching / push needs HTTPS (self-signed certificate) – optional (Phase 6).

## 4. Network options (development vs farm)

**Option A – small Wi-Fi router as an offline local network (recommended for both testing and the farm)**
```
 [12 V adapter]──Camera ──Ethernet──► Router LAN port      (no internet needed; router = local DHCP + Wi-Fi)
                                       │  Wi-Fi
                       Laptop (server) ◄┤
                    Farmer's phone(s)  ◄┘   open http://<laptop-ip>:8000
```
* Solves all three problems at once: no USB adapter, no hotspot uncertainty, phones join the router's Wi-Fi.
* Camera main stream ~2–4 Mbit/s – far below router/Wi-Fi capacity [E].

**Option B – direct cable (the original idea) – fine for first bring-up only**
```
 Camera ──Ethernet──► USB-to-Ethernet adapter ──► Laptop      (static IPs on one subnet)
 Phones: only via Windows Mobile Hotspot (may refuse without internet) [H]
```

**Shopping list (approximate Indian prices [E], verify before buying)**

| Item | Needed for | Approx. cost |
|---|---|---|
| 12 V DC adapter, **≥ 1 A**, 5.5 × 2.1 mm barrel, **centre-positive** (check the camera pigtail label) | camera power | ₹150–350 |
| Cat6 patch cable, RJ45 both ends (length to reach; outdoor-rated if exposed) | data | ₹100–400 |
| Basic Wi-Fi router with LAN ports (any brand) | Option A | ₹900–1,500 |
| *or* USB 3.0 Gigabit Ethernet adapter (Realtek RTL8153 chipset, driverless on Windows) | Option B | ₹500–900 |
| *Optional:* 802.3af PoE injector (replaces the 12 V adapter – one cable carries power + data) | tidier install | ₹600–1,000 |

## 5. Target architecture

```
                     ┌──────────────────────── Laptop (FastAPI, CPU) ─────────────────────────────┐
 CP PLUS camera      │                                                                             │
  main stream ───────┼─► Recorder (FFmpeg): RTSP → 30–60 s MP4 segments (video copy + AAC audio)   │
  (H.264 + audio)    │        │ every segment                                                      │
                     │        ├─► AUDIO job (every segment)  → existing analyze_audio → alerts      │
                     │        └─► VIDEO job (duty-cycled, e.g. 1 segment / N min) → existing        │
                     │             analyze_video → annotated clip, behaviour summary              │
  sub stream ────────┼─► Live preview: low-res frames → MJPEG endpoint (optionally live boxes)     │
  (D1 / 640×480)     │                                                                             │
                     │  SQLite: jobs (+ source = 'cctv', segment start time), alerts, cctv status │
                     └─────────────────────────────┬───────────────────────────────────────────────┘
                                                   │ http://<laptop-ip>:8000 on the local Wi-Fi
                                  Dashboard (desktop + phone): Live page, history, alerts
```

Why this design:
* **Maximum reuse:** every recorded segment becomes an ordinary job with `source = 'cctv'`, so the existing models,
  annotated video, result pages, history, combined score, Telegram alerts and tests all work unchanged. Uploads keep
  working exactly as before.
* **Fits the CPU:** audio (cheap) is analysed for every segment; video (expensive) on a schedule; the live preview uses
  the camera's low-resolution sub-stream and needs almost no CPU.
* **Robust:** FFmpeg and the preview reader reconnect automatically when the camera drops; the camera password lives
  only in `.env` and is masked in logs and API responses.

## 6. Delivering live video to browsers

| Method | Latency | Audio | Extra software | Verdict |
|---|---|---|---|---|
| **MJPEG over HTTP** (FastAPI streams JPEGs from the sub-stream) | < 1 s | no | none | **MVP** – works in every mobile browser, can draw live boxes |
| HLS (FFmpeg writes `.m3u8` + segments, needs **H.264**, not H.265) | 4–10 s | yes | none (hls.js in the page) | optional, for listening live |
| WebRTC (e.g. MediaMTX relay) | < 1 s | yes | one extra program | only if real-time audio is required |

Set both camera streams to **H.264** (H.265 is not playable in most browsers).

## 7. Phased roadmap (one phase at a time, each ends with a test)

| Phase | Goal | Main work | Test / done when |
|---|---|---|---|
| **0 – Prepare without the camera** (can start now) | Make the pipeline stream-ready | (a) small refactor: split `analyze_audio` into "decode file" + reusable `analyze_waveform`; add `source` column to `jobs`; (b) **simulated camera**: replay a CBVD video as an RTSP stream locally so all later phases can be built and tested before the hardware arrives (needs approval to download a small free RTSP relay, MediaMTX); (c) 8 kHz robustness: retrain the stress head on G.711-simulated features | all 32 existing tests still pass; RTSP test stream plays in VLC; stress model's 8 kHz test score reported |
| **1 – Hardware bring-up** | Camera reachable without internet | buy adapter/cable (+ router or USB-Ethernet); power up; find camera IP (`arp -a`, CP PLUS IP-finder / ONVIF Device Manager); static IPs if direct; web login; set H.264 + enable audio (prefer PCM/16 kHz); create a non-admin RTSP user | `Test-NetConnection <ip> -Port 554` succeeds; VLC plays `rtsp://…` video; **`ffprobe` shows an audio stream** and a recorded clip contains the cow-shed sound |
| **2 – Recorder + live preview** | Continuous capture | `backend/services/cctv_service.py`: FFmpeg segment recorder with auto-reconnect, disk-space cap; MJPEG preview endpoint; `/api/cctv/status`, `start`, `stop`; credentials from `.env` | unplug/replug the cable → recording resumes; preview visible at `/api/cctv/preview.mjpg` |
| **3 – Live analysis + alerts** | AI on the stream | scheduler turns segments into jobs (audio every segment, video every N minutes); alerts reuse the existing rule; local "alert" banner for offline farms; retention policy | a staged sound (playing a stress call near the mic) triggers an alert; CPU stays below ~80 % |
| **4 – Live page in the dashboard** | Farmer view | new `Live` page: preview, current cow count/behaviour mix, latest audio verdict, stress status, recent alerts, segment history; reuse existing job pages for details | usable on a 375 px phone screen; existing pages unchanged |
| **5 – Phone access on the local network** | Farmers' phones | bind to `0.0.0.0` (option in `app.py`), Windows Firewall rule for port 8000 (Private network only), CORS/LAN config, simple dashboard PIN, `manifest.json` + icons ("Add to Home screen") | phone on the same Wi-Fi opens `http://<laptop-ip>:8000`, sees live view and alerts |
| **6 – Farm deployment hardening** (optional) | Reliability | auto-start on boot, power/UPS notes, HTTPS + service worker if offline PWA is wanted, Telegram via phone tethering | 24-hour unattended run with logs |

Every phase: complete files, exact PowerShell commands, where each file goes, and how to test – before moving on.

## 8. Decisions (answered 2026-11-16)

| Question | Decision |
|---|---|
| Network | **Camera → Cat6 → USB-to-Ethernet adapter → laptop**; laptop and phones join the **farmer's phone hotspot** (gives the laptop internet for Telegram, phones reach the dashboard). No router needed. |
| Power | **12 V DC adapter, ≥ 1 A, 5.5 × 2.1 mm, centre-positive.** Never the laptop charger (19–20 V would damage the camera); laptop USB cannot supply enough power. |
| Phase 0 | Approved and **done** (§9). |
| Video analysis rate | Target **one 30 s clip per minute**; start at 30 s / 2 min and tune rates in Phase 3 (a 30 s 1080p clip currently takes ~60–75 s at full settings). |
| Retention | Keep **24 h** of recordings (≈ 20–45 GB [E]; 103 GB free). |
| Telegram | Farmer's phone hotspot provides internet → Telegram alerts work at the farm. |

## 9. Phase 0 results (no hardware needed) – done 2026-11-16

| Item | What was done | Verified |
|---|---|---|
| Stream-ready audio | `analyze_audio(path)` now decodes and calls the new `analyze_waveform(samples)`; live audio can use the same code | identical outputs (test) |
| Jobs know their origin | `jobs.source` (`upload` / `cctv`) and `jobs.captured_at`, added by an automatic migration; `GET /api/jobs?source=cctv` | old databases upgrade in place; 8 existing jobs → `upload` |
| Simulated camera | `tools/simulate_camera.py` + MediaMTX v1.21.3 (`tools/get_mediamtx.py`, SHA-256 verified): password-protected RTSP, main 1920×1080 H.264 + **G.711 8 kHz** audio, sub 640×360; listens on **127.0.0.1:8554 only** (UDP and extra protocols off) | ffprobe shows both streams; wrong password → 401 |
| Camera-audio robustness | `degrade_g711()` + `extract_audio_features --g711` + `train_audio --augment-g711` | see table |
| CCTV stress model | `models/audio_stress_cctv` (original + simulated G.711 training) used **only for `source='cctv'` jobs**; uploads keep the original models | test |

Simulated-CCTV evaluation (grouped CV on 480 training clips decides; test = 119 clips, only 12 calm):

| Stress model | CV AUC original / CCTV | Test macro-F1 original / CCTV |
|---|---|---|
| original (uploads) | 0.851 / 0.784 | 0.815 / 0.709 |
| CCTV-trained (camera jobs) | 0.865 / **0.860** | 0.743 / 0.685 |

The cross-validation (4× more data) shows a clear gain on camera audio; the small test set shows a difference inside its
confidence interval. HFC/LFC is robust without retraining (CV 0.976 vs 0.977) and was left unchanged. Final verdict on
real camera audio needs labelled recordings from the actual shed (future work).

Run the simulator: `python tools\simulate_camera.py` → test in VLC with
`rtsp://simcam:simcam123@127.0.0.1:8554/cam1/main` (simulator credentials only; real ones go in `.env`).

## 10. Original questions (kept for reference)

1. **Network:** Option A (router, recommended) or Option B (USB-Ethernet adapter, direct cable)?
2. **Power:** 12 V adapter (as planned) or PoE injector?
3. **Phase 0 now?** It needs no hardware. It includes downloading MediaMTX (free, open-source, ~20 MB) to simulate the
   camera – OK to download?
4. **Video analysis frequency** on the laptop (e.g. one 30 s clip every 5 minutes) and how many days of recordings to keep.
5. **Telegram at the farm:** is a phone available for tethering, or are dashboard-only alerts acceptable there?
