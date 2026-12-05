# CowCareAI – the whole project, explained

This document walks through **everything** that happens in CowCareAI: what problem it solves, what data it learned
from, how each model works inside, how and why its input is prepared the way it is, how the website and alerts work,
how the models were tested, and why the combined score uses 70 % video and 30 % audio.

Shorter companion documents: [MODELS_AND_TECH_STACK.md](MODELS_AND_TECH_STACK.md) (one page per model),
[DATA_DECISIONS.md](DATA_DECISIONS.md) (data problems found), [SCORING.md](SCORING.md) (score + alert rule).

---

## Contents

1. [The idea in one paragraph](#1-the-idea-in-one-paragraph)
2. [What happens when you upload files – the full journey](#2-what-happens-when-you-upload-files--the-full-journey)
3. [The data the models learned from](#3-the-data-the-models-learned-from)
4. [Machine-learning ideas used everywhere in this project](#4-machine-learning-ideas-used-everywhere-in-this-project)
5. [The audio side: preparing the sound](#5-the-audio-side-preparing-the-sound)
6. [Model 1 – Stressed vs calm call](#6-model-1--stressed-vs-calm-call)
7. [Model 2 – High-frequency vs low-frequency call](#7-model-2--high-frequency-vs-low-frequency-call)
8. [The video side: preparing the frames](#8-the-video-side-preparing-the-frames)
9. [Model 3 – Cow detector and tracker](#9-model-3--cow-detector-and-tracker)
10. [Model 4 – Behaviour recognition](#10-model-4--behaviour-recognition)
11. [Building the annotated video](#11-building-the-annotated-video)
12. [The combined score and the 70 / 30 split](#12-the-combined-score-and-the-70--30-split)
13. [Telegram alerts](#13-telegram-alerts)
14. [The backend (server) – how the pieces are wired](#14-the-backend-server--how-the-pieces-are-wired)
15. [The website (dashboard)](#15-the-website-dashboard)
16. [How the models were trained and tested fairly](#16-how-the-models-were-trained-and-tested-fairly)
17. [Making it fast on a laptop CPU](#17-making-it-fast-on-a-laptop-cpu)
18. [Limitations and what to improve next](#18-limitations-and-what-to-improve-next)
19. [Likely viva questions – short answers](#19-likely-viva-questions--short-answers)
20. [Glossary](#20-glossary)

---

## 1. The idea in one paragraph

Farmers cannot watch every cow all day, and wearable sensors (collars, ear tags) cost money and need maintenance.
CowCareAI is **sensor-free**: it only uses what an ordinary barn camera and a microphone record. From **video** it
finds every cow, follows each one, and recognises what it is doing (standing, lying, eating, drinking, ruminating).
From **audio** it judges whether a cow's call sounds *stressed or calm* and whether it is a *high- or low-frequency*
call. The two are shown side by side, combined into an experimental "monitoring score", and an alert is sent to the
farmer's phone (Telegram) when the sound looks worrying. It is a **screening tool that points a human to look**, not
a vet.

---

## 2. What happens when you upload files – the full journey

```
 You (browser)                 Server (FastAPI)                      Background worker
 ─────────────                 ────────────────                      ─────────────────
 choose video + audio  ──►  1. check type & size, save to
 click "Start analysis"        uploads/<job id>/video.mp4, audio.mp3
                            2. write a "queued" row in SQLite
 page shows progress   ◄──  3. reply "202 accepted, job id = …"
 (asks every 1.5 s)                                           ──►  4. VIDEO: frames → detector → tracker
                                                                      → behaviour → annotated.mp4
                                                                   5. AUDIO: decode → 2 s windows
                                                                      → Model 1 + Model 2
                                                                   6. combined score (70/30)
                                                                   7. alert rule → Telegram (+ photo)
                                                                   8. save result.json, mark "completed"
 results pages appear  ◄──  9. serve results, video (with seeking), CSV
```

Why it is built like this:

* **The upload returns immediately** and the work happens in the background. Analysing a video takes 20–60 seconds;
  if the browser had to wait for that inside one request, it would time out and the page would freeze.
* **One background worker** processes jobs one after another. The laptop has ~7 GB of RAM; two video analyses at once
  would compete for memory and CPU and finish *later* overall.
* **Everything is stored** (SQLite row + `outputs/jobs/<id>/` folder), so old jobs can be reopened, and a server
  restart does not lose results.
* **Either file is optional.** If only video (or only audio) is uploaded, only that half runs and the other half is
  clearly marked "not provided".

---

## 3. The data the models learned from

| Dataset | What it contains | Used to train |
|---|---|---|
| **CowRumIA** (Mexico, 2026) | 624 short cow calls labelled *stressed* or *calm* (beef / dairy / calves). | Model 1 |
| **BovineTalk** (Romania, 2024) | 1,089 annotated calls from 19 dairy cows kept alone (isolated) for 4 hours, labelled *HFC* or *LFC*. | Model 2 |
| **CBVD-5** (China, 2024) | 687 ten-second barn videos from 7 cameras; 25,324 boxes drawn around cows with behaviour labels. | Models 3 and 4 |

Before training, every file was checked. Important things found and fixed (details in
[DATA_DECISIONS.md](DATA_DECISIONS.md) and [audit/](audit/)):

* **25 "calm" CowRumIA clips are actually copies of BovineTalk recordings** (found with an audio-fingerprint search).
  They were removed – their label is doubtful and they would make the two audio datasets overlap.
* **CBVD-5's own "test" file is just its "validation" file copied twice**, so it cannot measure anything. A new,
  clean split was made.
* **The three datasets have nothing in common** – different farms, countries, animals, times. No video has a matching
  labelled sound. This is why audio and video are analysed **separately** (see section 12).

---

## 4. Machine-learning ideas used everywhere in this project

Read this once; every model below uses these ideas.

**Transfer learning.** Training a big neural network from zero needs hundreds of thousands of examples and a GPU. We
have hundreds to tens of thousands and a laptop CPU. So we take a network **already trained** by researchers on a huge
general dataset (AudioSet for sounds, ImageNet for photos, COCO for objects) and reuse what it learned.

**Embedding (feature vector).** A pretrained network is used as a "describer": we feed it a sound or an image and
read a list of numbers from its last layers – e.g. 2,048 numbers for a sound, 1,280 for an image. Similar inputs get
similar lists. This list is called an *embedding*.

**Frozen backbone + small head.** We keep the big network unchanged (*frozen*) and train only a **small classifier**
(the *head*) on top of the embeddings. Advantages: trains in seconds to minutes, needs little data, much less risk of
memorising the training set (*over-fitting*), and the embeddings can be computed once and **cached**.

**Logistic regression.** The simplest probability classifier: it multiplies each input number by a learned weight,
adds them up, and squashes the total into a probability between 0 and 1. With thousands of inputs and a few hundred
examples it is robust and hard to over-fit. Its strength of regularisation is called **C** (smaller C = simpler model);
C was chosen by cross-validation.

**MLP (multi-layer perceptron).** A small neural network with one hidden layer (here 256 neurons): it can learn
non-linear combinations that logistic regression cannot. Used for the behaviour heads where there are ~17,000
examples – enough data for a slightly more flexible model.

**Standardisation.** Before a classifier, each input number is shifted and scaled to mean 0 and spread 1 (learned on
training data only). Without this, features with large numbers would dominate.

**Class imbalance and class weights.** Stressed calls outnumber calm ones ~7 : 1; HFC outnumber LFC ~5 : 1. A lazy
model could predict "stressed" always and look 87 % accurate. **Class weighting** makes every rare-class mistake count
proportionally more in training, so the model must learn the rare class too.

**Decision threshold.** A classifier outputs a probability; we decide "yes" when it is above a threshold. 0.5 is not
automatically best with imbalanced data, so the threshold is **tuned on training data** (never on test data) to
maximise macro-F1.

**Data leakage.** Leakage = the test set secretly contains information from the training set (e.g. the same cow, the
same recording, or the next video frame). It makes scores look great but they are false. Preventing it is the most
important rule of this project (section 16).

**Metrics.**
* *Precision* – of everything predicted as class X, how much really is X.
* *Recall* – of everything that really is X, how much was found.
* *F1* – balance of precision and recall. *Macro-F1* – the average F1 over classes, so a rare class counts as much as
  a common one. *Balanced accuracy* – average recall over classes.
* *ROC-AUC* – how well the probabilities rank positives above negatives (0.5 = coin flip, 1 = perfect).
* *AP50* – for detection: quality of boxes that overlap the true box by at least 50 %.
* *95 % confidence interval* – the range the score would likely fall in with a different sample of test data.

---

## 5. The audio side: preparing the sound

Both audio models share the same preparation, done **once** per file.

### 5.1 Decode to 16 kHz mono with FFmpeg

* **What:** whatever is uploaded (WAV, MP3, M4A, FLAC, OGG; mono or stereo; 44.1 or 48 kHz) is converted by FFmpeg
  into one channel at 16,000 samples per second, as floating-point numbers.
* **Why mono:** a cow call is the same sound on both channels; one channel halves the work.
* **Why 16 kHz:** the pretrained audio network (Cnn14) was trained at exactly 16 kHz – it must see sound the way it
  learned it. 16 kHz keeps all frequencies up to 8 kHz, which covers cattle calls (fundamental ~70–280 Hz, harmonics
  and formants up to a few kHz).
* **Why FFmpeg:** it reads every common format and resamples in one step, so the audio is resampled **once only**.

### 5.2 Cut into 2-second windows with a 1-second step

* **What:** the waveform is cut into overlapping 2.0-second pieces starting every 1.0 second (0–2 s, 1–3 s, 2–4 s, …).
  The last window is aligned to the end so nothing is missed.
* **Why 2 seconds:** the training clips are single calls, median ~1.6 s (BovineTalk) and ~3 s (CowRumIA). Two seconds
  holds most of a call. Using the **same window in training and in the app** means the model always sees input of the
  kind it learned from.
* **Why overlap:** a call that starts at 1.5 s would be cut in half by non-overlapping windows; with a 1 s step it is
  fully inside at least one window.
* **Why it allows long files:** a 5-minute recording simply becomes ~300 windows, and the result is shown as a
  **timeline** of probabilities.

### 5.3 Short clips are repeated, not padded with silence

* **What:** a clip shorter than 2 s is *tiled* (played again from the start) until it fills 2 s.
* **Why:** in CowRumIA, calm clips are shorter than stressed clips. If short clips were padded with silence, the model
  could learn "lots of silence = calm" – a **shortcut** unrelated to the sound itself. A "duration-only" test model
  reaches AUC 0.70 on CowRumIA, proving this shortcut exists; tiling hides duration from the model.

### 5.4 Silence gate

* **What:** windows quieter than −45 dBFS (average loudness) are marked "inactive" and not classified.
* **Why:** both models were trained on calls, not on silence or background hum. Classifying silence would produce
  random, meaningless predictions.

### 5.5 Animal-sound cue (AudioSet tagger)

* **What:** Cnn14 was trained to recognise 527 everyday sound types. We read its scores for "Animal", "Livestock",
  "Cattle" and "Moo" and show the maximum as an **animal-sound score**.
* **Why:** our two classifiers assume there *is* a cow call. If someone uploads music or speech, this cue warns that
  the results may be meaningless. It is only a weak hint (it sometimes calls a cow's bellow "Roar").

### 5.6 From window results to a file result

* Each active window gets a probability from each model. The **file probability = average over active windows** –
  exactly how the models were scored during testing, so the tested accuracy applies to the file verdict.
* The page also shows the **highest window** and the **share of windows above the threshold**, because a long
  recording may contain one stressed call among many calm ones.

---

## 6. Model 1 – Stressed vs calm call

### Why this model exists
Stress-related calls can be an early, non-invasive sign that something is wrong (separation, pain, hunger, handling).
Detecting calls that *resemble* stress calls lets the farmer check the animal.

### How the input is turned into a decision

```
2-s window (32,000 samples)
  └► STFT: 512-sample (32 ms) frames every 160 samples (10 ms)        ← how the sound changes over time
      └► 64 mel bands, 50–8,000 Hz, log scale  = "log-mel spectrogram" (201 time steps × 64 bands)
          └► Cnn14: 6 convolution blocks (64 → 128 → 256 → 512 → 1024 → 2048 channels)
              └► average over frequency, then max + mean over time
                  └► fully-connected layer → 2,048-number embedding
                      └► standardise → logistic regression (C = 0.01, class-weighted) → P(stressed)
```

* **Spectrogram:** a picture of the sound – time on one axis, pitch on the other, brightness = loudness. The **mel**
  scale spaces the pitch bands like human (and roughly mammal) hearing; the **log** makes quiet and loud parts
  comparable.
* **Cnn14** treats the spectrogram like an image. Each block has two 3×3 convolutions (small pattern detectors),
  batch normalisation and ReLU, then halves the resolution. Early blocks detect simple patterns (edges in time and
  pitch, harmonics); later blocks detect whole sound shapes (rising bellow, harsh noise). Pooling over time with
  "max + mean" captures both the strongest moment and the overall character.
* Cnn14 (about 80 million numbers) was trained by Kong et al. (2020) on **AudioSet**, so it already knows a huge
  variety of sounds, including animal calls. We **freeze** it and only train the logistic regression.

### Why these choices
* Only ~600 clips from many different sources (farms, archives, internet) – a pretrained network gives features that
  are robust to recording differences. In grouped cross-validation, Cnn14 embeddings and hand-crafted features tied
  (AUC 0.851); Cnn14 with C = 0.01 was selected.
* **Threshold 0.57** maximised macro-F1 on cross-validated *training* predictions.

### Results and meaning
* 119 unseen test clips: **macro-F1 0.815** (95 % CI 0.67–0.92), ROC-AUC 0.938; calm found 8 of 12, stressed found
  103 of 107.
* "Stressed" means **"sounds like the calls labelled stressed in CowRumIA"**. Those labels came from the recording
  context and expert judgement, not from blood tests – so it is not a diagnosis.

---

## 7. Model 2 – High-frequency vs low-frequency call

### Why this model exists
Cows make two kinds of calls: **LFC** (low-frequency, mouth closed or nearly closed, used for close contact, linked to
calmer states) and **HFC** (high-frequency, mouth open, loud, long-distance, linked to higher arousal or distress,
e.g. isolation). The type of call adds context to the stress model – the alert uses both.

### How the input is turned into a decision
For each 2-second window, **221 classic acoustic numbers** are calculated with librosa:

| Feature group | Count | What it captures |
|---|---|---|
| Log-mel band means and spreads | 64 + 64 | how much energy at each pitch region and how much it varies |
| MFCCs (mean, spread) | 20 + 20 | the overall "shape" of the spectrum (timbre / vocal-tract shape) |
| MFCC changes over time (mean, spread) | 20 + 20 | how quickly the timbre changes |
| Spectral centroid, bandwidth, roll-off, flatness, zero-crossing rate (mean, spread) | 10 | brightness, spread, noisiness |
| Loudness percentiles over time | 3 | how the call's loudness rises and falls |

Then: standardise → logistic regression (C = 0.01, class-weighted) → P(HFC). Decision threshold **0.20**.

### Why classic features here (and not Cnn14)?
HFC vs LFC is mostly a question of **pitch and spectral brightness**, which these features measure directly. In
cross-validation they beat Cnn14 (AUC **0.979** vs 0.940), and they are faster. All BovineTalk calls come from one
farm and one recording set-up, so there is less need for the robustness of a big pretrained network.

### Results
4 cows that the model **never heard during training**: **macro-F1 0.977** (95 % CI 0.92–1.00), ROC-AUC 0.998 –
only 3 of 234 calls wrong. Because the threshold is low (0.20), P(HFC) values between 0.2 and 0.5 are borderline.

---

## 8. The video side: preparing the frames

* **Reading:** OpenCV reads the video frame by frame (CBVD videos: 1920×1080, 25 frames per second, 10 s).
* **Sampling at 5 frames per second:** the detector looks at every 5th frame (5 per second), not all 25.
  *Why:* cows move slowly; 5 per second is plenty to follow them, and it makes detection **5× cheaper**.
* **Every frame still goes into the output video**, with the most recent boxes drawn on it, so the annotated video
  is smooth and keeps its original timing.

---

## 9. Model 3 – Cow detector and tracker

### Why this model exists
Everything on the video side starts from knowing **where each cow is**: counting cows, following each one, and
cropping each cow for the behaviour model.

### How YOLO11n works (simplified)
**YOLO** ("You Only Look Once") looks at the whole image in **one pass**:
1. The frame is resized to **416×416** (letterboxed, keeping the shape).
2. A **backbone** of convolution layers turns the image into feature maps; a **neck** (feature pyramid) mixes
   fine detail with big-picture context.
3. A **head** looks at every position of three grids (fine, medium, coarse – for small, medium and large cows) and
   predicts: "is there a cow centred here, and where are its 4 edges?" plus a confidence.
4. **Non-maximum suppression** removes duplicate boxes for the same cow; boxes below **confidence 0.30** are dropped.

YOLO11n ("nano") is the smallest version (~2.6 million numbers) – chosen because it runs on a laptop CPU at
~90 ms per frame.

### Why it had to be fine-tuned
The off-the-shelf YOLO11n was trained on **COCO** photos, where cows are seen from the side in fields. CBVD-5 cameras
are **fisheye cameras mounted high in a barn**, looking down at crowded cows behind metal fences. The COCO model found
only **12 %** of the cows. So it was **fine-tuned** (training continued) on CBVD-5 boxes:

| Stage | What was trained | Result on validation videos |
|---|---|---|
| 1 | Only the head; the backbone frozen (4 epochs) | mAP50 0.61 – stopped improving |
| 2 | The whole network, starting from stage 1 (10 epochs) | mAP50 **0.80 – selected** |
| 3 | 10 more epochs from stage 2 | 0.79 – worse, **rejected** |

Input choices for training:
* **Only 2 of the 6 annotated frames per video** – frames one second apart are nearly identical; using all 6 triples the
  training time but adds little new information.
* **416-pixel images** instead of 640 – ~2.4× less computation; a check showed the resolution was not the bottleneck.
* **Only training videos** – the test videos were never shown to the detector (an older detector from the previous
  project had seen them, so its 0.96 score was not trustworthy).

Result on 81 unseen test videos (3,677 cows): **AP50 0.777** (COCO model 0.22), precision 0.74, recall 0.71, and the
cow count per frame is off by **1.7** on average.

### Tracking with ByteTrack – giving each cow an ID
The detector works on single frames; it does not know that the cow in frame 10 is the same as in frame 15.
**ByteTrack** links them:
1. A **Kalman filter** predicts where each known cow will be in the next sampled frame (from its recent motion).
2. New boxes are matched to predictions by **overlap (IoU)** using the Hungarian algorithm (`lap` library).
3. ByteTrack's trick: it first matches confident boxes, then also uses **low-confidence boxes** to keep tracks alive
   when a cow is partly hidden behind a fence or another cow.
4. Unmatched boxes start new tracks ("Cow 18").

**Why:** IDs let us smooth each cow's behaviour over time and report per-cow summaries ("Cow 7 was standing 100 % of the
time"). IDs are **per video** and can switch when cows overlap – they are not permanent identities (the dataset has no
identity labels to train that).

---

## 10. Model 4 – Behaviour recognition

### Why this model exists
Behaviour is the main welfare signal on the video side: how much cows lie (rest), eat, drink and ruminate (chew cud).
Changes in these are classic early signs of illness or discomfort.

### How the input is prepared
1. Each detected cow's box is **expanded by 10 %** on every side – heads and legs often stick out of the drawn box,
   and the head is exactly where eating, drinking and chewing happen.
2. The crop is resized to **224×224** pixels and normalised with ImageNet's average colours – the exact input size
   and colour scaling EfficientNet-B0 was trained with.
3. All cows in a frame are processed **together in one batch** (faster than one by one).

### How the model works
* **EfficientNet-B0** (torchvision, pretrained on **ImageNet** – 1.2 million photos of 1,000 object types) turns each
  crop into **1,280 numbers**. It is built from *MBConv* blocks: cheap depth-wise convolutions plus
  "squeeze-and-excitation" (the network learns which feature channels matter for this image). It is frozen.
* Three small **MLP heads** (256 hidden neurons each, scikit-learn) read those numbers:

| Head | Classes | Why it exists |
|---|---|---|
| **Primary behaviour** (shown on video) | Standing, Lying, Foraging, Drinking, Ruminating | the one label a farmer wants to see |
| **Posture** | stand, lying | posture is very reliable (F1 0.975) and useful on its own |
| **Activity** | none, foraging, drinking, ruminating | what the cow is doing regardless of posture |

**Why split the labels?** In CBVD-5 every box has a posture **and possibly** an activity (e.g. *lying + ruminating*).
The previous project copied such a box into two class folders – the same image with two different "correct" answers –
which confuses a model. Here the "primary" label is *the activity if there is one, otherwise the posture*, and posture
and activity are also learned separately.

### Temporal smoothing
A single frame can be ambiguous (is the jaw moving?). For each tracked cow the app **averages the last ~2 seconds** of
behaviour probabilities before choosing the label. Behaviour is computed **2.5 times per second** (every second
detection frame) – fast enough to be smooth, half the cost. A newly appearing cow gets a label immediately.

### Results (81 unseen test videos, 3,670 cow boxes)
* Posture macro-F1 **0.975**.
* 5-class behaviour macro-F1 **0.622**: Standing 0.87, Foraging 0.69, Lying 0.59, Ruminating 0.55, Drinking 0.40.
* Most errors: *lying still* vs *lying and ruminating*, and *standing* vs *drinking* – the difference is **movement**
  (jaw, head), which one still image barely shows.
* On a camera never seen in training the score falls to 0.39–0.62 – expect lower accuracy in a different barn.

---

## 11. Building the annotated video

* Boxes and labels ("Cow 9 | Standing 100 %") are drawn with OpenCV; colour = behaviour. A header shows time and the
  cow count.
* Frames are streamed straight into **FFmpeg**, which encodes **H.264** video (`libx264`, `yuv420p`, CRF 23,
  `veryfast`) – the format every browser can play. OpenCV's default MP4 codec often does **not** play in browsers.
* `+faststart` puts the index at the start of the file so playback begins before the whole file downloads.
* The **original audio track** is copied in, and the width is limited to 1,280 px to keep files small.
* The server supports **HTTP Range requests**, which is what lets you jump to any second in the browser player.
* Also saved: `detections.csv` (every box, track, behaviour and probability, per analysed frame) and summaries
  (cows over time, behaviour timeline, per-cow table).

---

## 12. The combined score and the 70 / 30 split

### The formula

```
S = 0.7 × V + 0.3 × A
```

* **V – video part (0–1):** the share of observed cow-time that is *idle*, using weights
  Standing = 1.0, Lying = 0.5, Foraging = Drinking = Ruminating = 0.
  Idea: healthy cows spend much of their time eating, drinking and ruminating; long idle standing can indicate
  discomfort (lameness, heat stress), lying is normal rest so it counts half.
* **A – audio part (0–1):** the file-level P(stressed) from Model 1.
* If **either part is missing or failed**, the score is shown as **unavailable** (it never treats a missing part as
  0, which would wrongly lower the score). Optionally (`renormalize` policy) the available part can be shown alone,
  clearly marked "single modality".

### Why 70 % video and 30 % audio

**Where the numbers come from:** the 70/30 split is a **requirement of the project specification** – it was not
learned from data. No dataset available to us contains video and audio of the *same* cows with a *welfare outcome*
(e.g. "this cow was later found ill"), so it is impossible to fit or validate the best weights. What we can do is
explain why giving video the larger share is a **sensible design choice**:

1. **Video covers every cow, all the time.** In a 10-second clip, video gives ~50 analysed frames × ~10 cows =
   hundreds of observations. Audio gives evidence only when a cow happens to call, often a handful of windows.
2. **Video can be tied to a specific cow; audio cannot.** The microphone hears the whole barn – we do not know which cow
   called. A file-level sound should not outweigh per-cow visual evidence.
3. **The video models rest on more data.** Detector and behaviour models were trained and tested on hundreds of
   videos and tens of thousands of boxes; the stress model on ~600 clips with only 12 calm test clips (its confidence
   interval is wide, 0.67–0.92).
4. **Behaviour is the established welfare indicator.** Lying, feeding and rumination time are standard measures in
   animal-welfare science; vocal stress indicators are newer and less standardised.
5. **But audio still matters (30 %, not 0 %).** A distress call is an *early*, attention-grabbing signal that may come
   before visible behaviour changes – which is why the **alert** is driven by audio alone, independently of the score.

**What the score is NOT:** it is not a probability of stress or disease, the two parts are on different, uncalibrated
scales, and video and audio are not synchronised to the same cow. It is an **experimental monitoring score** for ranking
recordings to look at. The weights and the behaviour weights are configurable (`COWCARE_SCORE_VIDEO_WEIGHT`,
`COWCARE_SCORE_AUDIO_WEIGHT` in `.env`; behaviour weights in `backend/services/scoring.py`).

**How it could be validated in future:** record synchronised video + audio of known cows, have a vet label which cows
had a welfare problem, then fit the weights (e.g. by logistic regression on V and A) and measure accuracy.

---

## 13. Telegram alerts

* **Rule:** alert when **one and the same 2-second window** has P(stressed) ≥ 0.70 **and** P(HFC) ≥ 0.70.
  *Why both:* a loud, open-mouth high-frequency call that also sounds stressed is the most specific warning sign;
  requiring both in the **same** window means both models are talking about the same sound. 0.70 (stricter than the
  decision thresholds) reduces false alarms.
* **Message:** job ID, rule, how many windows matched and the strongest one, number of tracked cows, and – if a video
  was analysed – a **photo**: the annotated frame with the most cows.
* **No spam:** the same audio file (identified by its SHA-256 fingerprint) does not alert again within 10 minutes;
  after any sent alert the rule waits 60 s (cooldown). An alert held back by either rule can still be sent by hand from
  the job page ("Send this alert now").
* **Security:** the bot token and chat ID are read from `.env` only, never written in code or shown in error messages.
* Every evaluation (sent, cooldown, duplicate, not configured, failed) is logged in the database and listed on the
  **Alerts** page.

---

## 14. The backend (server) – how the pieces are wired

| Part | File | Role |
|---|---|---|
| API | `backend/api/main.py` | FastAPI routes: upload/start job, job status/results, video & CSV download (with HTTP Range), health, alerts, Telegram test, cleanup; also serves the built website |
| Job worker | `backend/services/jobs.py` | one background thread; runs video then audio, score, alert; writes progress to the database |
| Model registry | `backend/services/model_registry.py` | loads each model **once** and reuses it; reports missing models instead of crashing |
| Video analysis | `backend/services/video_service.py` | frames → detector → tracker → behaviour → annotated video + summaries |
| Audio analysis | `backend/services/audio_service.py` | decode → windows → both audio models → timeline |
| Score / alerts | `backend/services/scoring.py`, `alerts.py` | 70/30 score; alert rule, Telegram, de-duplication, cooldown |
| Database | `backend/database/db.py` | SQLite tables `jobs` (status, paths, model versions, results, errors, timings) and `alerts` |
| Settings | `backend/config.py`, `.env` | all paths, thresholds, speed settings; secrets only from `.env` |
| Start-up | `app.py` | starts the server in the project's environment and opens the browser |

Safety details: uploads get server-chosen file names (a user's file name is never used as a path), file type and size
are checked (video ≤ 500 MB, audio ≤ 100 MB), job IDs are validated, and only whitelisted result files can be
downloaded. On start-up all models are **pre-loaded in the background** (~30 s), so the first job is not slowed down.

---

## 15. The website (dashboard)

Built with **React** (a JavaScript library for interactive pages) and **Vite** (build tool). Pages:

* **Overview** – counts of jobs and alerts, system status (FFmpeg, Telegram, models ready), recent jobs.
* **New analysis** – drag-and-drop video and/or audio, file checks, **upload progress bar**.
* **Analysis jobs** – history with status, progress, runtime, alert status, delete, clean-up of old jobs.
* **Job page** with three tabs:
  * *Video results* – annotated video player, cows-over-time chart, behaviour distribution and timeline, per-cow table.
  * *Audio results* – verdicts with probability and threshold, window-by-window timeline chart, warnings.
  * *Combined findings* – the 70/30 score and its parts, separate findings, alert status with the photo, model versions.
* **Alerts** – Telegram status, test button, the rule, and the alert log.

While a job runs, the page asks the server for its progress every 1.5 seconds. The design works on phones (no sideways
scrolling at 375 px width) and follows the system's light/dark mode.

---

## 16. How the models were trained and tested fairly

| Model | Grouping (what is never split between train and test) | Training / test |
|---|---|---|
| Stress | clips that share audio (CowRumIA has no animal IDs) | 480 clips / 119 clips |
| Call type | **cow** | 15 cows / 4 different cows |
| Detector, behaviour | **video**, in continuous ID blocks per camera (neighbouring videos are similar) | 375 (+81 validation) / 81 videos |

* **Model choice, settings, thresholds and early stopping** were decided using cross-validation on the training data
  (audio) or the validation videos (video). The **test set was used once**, at the end.
* **Shortcut checks:** a model that only sees clip length was trained as a warning baseline.
* **Sensitivity check:** putting the 25 doubtful CowRumIA clips back made the test result worse (0.815 → 0.765) – this
  supports removing them.
* **Unseen-camera check:** training on 6 cameras and testing on the 7th shows how much accuracy drops in a new view.
* **Confidence intervals** were computed by re-sampling whole cows/videos, not single samples (samples from the same cow
  or video are not independent).
* **31 automated tests** check the data splits for leakage, model loading, the score and alert logic, uploads (wrong
  type, empty, corrupt), video streaming, and behaviour when FFmpeg, a model, or Telegram is missing.

---

## 17. Making it fast on a laptop CPU

| Technique | Effect |
|---|---|
| Frozen pretrained networks + small heads | training in seconds/minutes instead of GPU-hours |
| Embeddings cached on disk (`data/cache/`) | re-training heads never re-reads the 25k images or 1,700 sounds |
| Detection at 5 fps, behaviour at 2.5 fps | 5–10× less model work than analysing all 25 frames per second |
| Batch all cows of a frame | one network call per frame instead of one per cow |
| Models loaded once + start-up warm-up | no loading delay per job or per frame |
| One shared Cnn14 pass for both audio models | audio processed once |
| Frames piped directly into FFmpeg | no temporary image files |
| Detector at 416 px | ~2.4× less work than 640 px with similar accuracy |

Measured: a 10-second 1080p video ≈ 20–25 s; a 3-second call ≈ 2 s (Ryzen 5 5500U, no GPU). All speed settings can be
changed in `.env`.

---

## 18. Limitations and what to improve next

* **No validated audio–video fusion** – no dataset links sounds to specific cows on video. The 70/30 score is a
  documented heuristic.
* **Single-frame behaviour** – rumination and drinking need motion; a model looking at a short clip per cow (e.g. 1–2 s
  of frames) is the main improvement.
* **Generalisation** – each dataset comes from one farm (or, for CowRumIA, mixed sources without animal IDs). Results in
  a different barn will be lower until the models are fine-tuned on local data.
* **Small calm-call set** – only 55 usable calm clips; more calm recordings with animal IDs are needed.
* **Detector** – more training frames (all 6 per video) and longer training on a GPU would likely raise AP50 above 0.78.
* **Licences** – BovineTalk's repository declares no licence; ask the authors before publishing models trained on it.

---

## 19. Likely viva questions – short answers

**Why not train one big model on everything?** The datasets have different labels, animals and recording set-ups and
are not linked to each other. One model would mix unrelated tasks and could not be evaluated honestly. Four focused
models are simpler, testable and replaceable.

**Why pretrained models?** Too little data and no GPU to train deep networks from scratch; pretrained features are
robust and fast to use.

**Why logistic regression instead of a deep classifier for audio?** A few hundred clips: a simple, regularised model on
good features generalises better and is easy to explain. It was compared against alternatives in cross-validation.

**Why is accuracy not reported alone?** With 7 : 1 imbalance, "always predict stressed" scores 87 % accuracy but is
useless. Macro-F1 and balanced accuracy expose that.

**How do you know there is no leakage?** Splits are grouped by cow / shared audio / video; automated tests check that
no group appears on both sides; duplicates were removed using audio fingerprints; the test set was used once.

**Why is the old project's 79.8 % behaviour accuracy not comparable?** It used a random crop-level split (frames of the
same video in train and test) and stored the same crop under two labels. Our 0.62 macro-F1 is measured on unseen videos
and over all five classes equally – a much harder and more honest test.

**Why 70/30?** Project requirement; justified by video's coverage of every cow, per-cow evidence and stronger training
data, while audio provides early file-level warning (which separately drives alerts). Not empirically validated – see
section 12.

**Can it diagnose illness?** No. It flags behaviour patterns and calls that resemble stress calls so a person can check.

---

## 20. Glossary

| Term | Meaning |
|---|---|
| AP50 / mAP50 | detection quality counting a box as correct if it overlaps the true box by ≥ 50 % |
| AudioSet / ImageNet / COCO | large public datasets of sounds / photos / objects used to pretrain networks |
| Batch | several inputs processed by a network in one go |
| ByteTrack | algorithm that links detections across frames into tracks (IDs) |
| Class weight | extra importance given to rare classes during training |
| CNN | convolutional neural network – learns local patterns in images or spectrograms |
| Cross-validation | repeatedly training on part of the training data and checking on the rest, to choose settings |
| dBFS | loudness relative to the maximum possible digital level (0 dBFS = maximum) |
| Embedding | a list of numbers describing an input, taken from a pretrained network |
| Epoch | one pass of training over the whole training set |
| Fine-tuning | continuing to train a pretrained network on new data |
| H.264 | the video compression format all browsers play |
| HFC / LFC | high- / low-frequency cow call |
| IoU | overlap of two boxes divided by their combined area |
| Leakage | test data secretly related to training data, inflating scores |
| Log-mel spectrogram | picture of a sound with time × pitch (mel scale), loudness in log scale |
| Macro-F1 | F1 averaged over classes, each class weighted equally |
| MFCC | compact numbers describing the shape of a sound's spectrum |
| MLP | small fully-connected neural network |
| NMS | removing duplicate overlapping boxes for the same object |
| Threshold | probability above which the answer is "yes" |
| Transfer learning | reusing a network trained on one task for another |
| YOLO | single-pass object detector ("You Only Look Once") |
