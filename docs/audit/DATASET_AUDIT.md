# Dataset audit – CowCareAI

Audit date: 2026-10-22, updated 2026-10-24. Method: every file was enumerated and opened read-only by the scripts in
`backend/preprocessing/` (manifests in `data/manifests/`). Labels: **[V]** verified on local files, **[D]** stated in
external documentation (cited), **[E]** estimate, **[H]** hypothesis.

Companion documents: [AUDIO_DATASET_COMPARISON.md](AUDIO_DATASET_COMPARISON.md) ·
[VIDEO_DATASET_AUDIT.md](VIDEO_DATASET_AUDIT.md) · [COWCAREAI_DATA_PLAN.md](COWCAREAI_DATA_PLAN.md) ·
[DATASET_ISSUES.md](DATASET_ISSUES.md) · decisions applied in code: [../DATA_DECISIONS.md](../DATA_DECISIONS.md).

## 1. Identities and locations

| | Audio A – BovineTalk | Audio B – CowRumIA | Visual – CBVD-5 |
|---|---|---|---|
| Local root | `audio_data_real/BovineTalk/bovinetalk-main-Cattle sounds database (raw data)/` | `audio_data_real/CowRumIA/CowRumIA-Dataset/` | `video_data_real/CBVD-5/` |
| Source | GitLab `is-annazam/bovinetalk` [D] | Zenodo 10.5281/zenodo.20406266 v1.0.0 [D] | Kaggle `fandaoerji/cbvd-5cow-behavior-video-dataset` [D] |
| Publication | Gavojdian et al., *Front. Vet. Sci.* 2024, 10.3389/fvets.2024.1357109 [D] | Tena Salas, UAA thesis 2026 (README) [D] | Li et al., *Sci. Rep.* 2024 (PMC11319619) [D] |
| Size on disk | 197 MB [V] | 168 MB [V] | 11.6 GB on Kaggle [D]; local copy complete vs. `cbvd_structure.txt` [V] |
| Licence | **none declared** on the repository [V via GitLab API]; article CC BY [D] | CC BY 4.0, open access [D, matches local README] | CC0: Public Domain (Kaggle) [D]; article CC BY 4.0 [D] |

## 2. Folder structures [V]

```
BovineTalk/…/Cattle sounds database (raw data)/
  COWS <date>/                      10 recording days (Aug 29 – Sep 16)
    COW ID <id>/                    2 cows per day, 20 cows, each cow on one day only
      [<id>_]HFC/ , [<id>_]LFC/     *.wav + out.txt (acoustic-feature table, 1 row per call)
      (cow 2400 has no LFC folder; cow 0096 has no out.txt)
CowRumIA-Dataset/
  engorda_estres/  engorda_no_estres/  leche_estres/{leche_estres,Becerra_estres}/  leche_no_estres/  README.txt
CBVD-5/
  CBVD-5.csv (VIA export)  cbvd_structure.txt (tree of the original)
  annotations/ miniannotations/      AVA-format csv, label maps, FAIR dense-proposal pkl
  videos/videos/ (687 mp4)  videos_add/videos/ (200 mp4)
  labelframes/labelframes/ (4,122 jpg)  labelframes_add/labelframes/ (1,200 jpg)  minilabelframes/ (4,122 jpg)
  rawframes_mini/<vid>/img_00001..00300.jpg (686 folders)   New folder/ (empty, user-created)
```

## 3. Verified file counts and formats

| | BovineTalk | CowRumIA | CBVD-5 |
|---|---|---|---|
| Audio files | 1,148 WAV (1,146 `.wav` + `HFC_08.15wav`, `LFC_07.30` with broken extensions), all decodable | 624 WAV, all decodable | 687 videos carry an AAC 8 kHz mono track (unlabelled) |
| Encoding | PCM-16; 44.1 kHz ×570 / 48 kHz ×578; 161 stereo | PCM-16 mono; 48 kHz ×623, 44.1 kHz ×1 | H.264 1920×1080, 25 fps, 10.0–10.12 s (all 887 readable by ffprobe) |
| Duration | 0.61–9.58 s, median 1.64 s, total 31.5 min | 1.20–4.36 s, median 2.96 s, total 29.2 min | 887 × ~10 s ≈ 2.5 h |
| Images | – | – | 215,244 JPG = 205,800 rawframes (256×256) + 4,122 + 1,200 keyframes (1920×1080) + 4,122 mini (256×256) |
| Annotation files | 37 `out.txt` (1,089 rows) | none (labels = folders) | AVA csv (train/val/test), VIA csv, pbtxt/labelmap, 6 proposal pkl |
| Duplicates | 2 byte-identical pairs (cow 0096) | 0 byte duplicates; 7 overlapping-cut groups | 0 duplicate boxes |
| Corrupt / unreadable | 0 | 0 | 0 videos, 0 keyframes (sampled header + full keyframe read) |

## 4. Label distributions

* **BovineTalk [V]** – annotated rows: HFC 920 / LFC 169 (folder counts incl. unannotated: HFC 955 / LFC 193).
  Paper reports 1,144 calls, HF 952 / LF 192 [D] – local copy has 4 more files (incl. 2 duplicates).
* **CowRumIA [V]** – estres_engorda 194 · no_estres_engorda 39 · estres_leche 350 (124 adult + 226 calf) ·
  no_estres_leche 41 → binary stressed 544 / calm 80 (6.8 : 1).
* **CBVD-5 [V]** – 25,324 boxes on 3,199 keyframes of 537 videos. Box label combinations: stand 8,272 ·
  stand+foraging 5,676 · lying+rumination 4,955 · lying 4,505 · stand+rumination 1,124 · stand+drinking 738 ·
  lying+foraging 33 · stand+lying 13 (contradictory) · drinking 6 · foraging 2.

## 5. Annotation formats

* **BovineTalk** – one CSV row per call: file, *Call type*, 25 Praat acoustic features (F0 stats, formants,
  AM, harmonicity, Wiener entropy). Manually trimmed calls, labelled by call type [D]. `sound duration` equals the
  file duration exactly for all 1,089 rows [V] → features were computed on these exact files.
* **CowRumIA** – file-level folder label only; no timestamps, animal or session IDs; source encoded in file prefix.
  Labels "validated by domain experts" [D] – validation protocol not published.
* **CBVD-5** – AVA rows `video, second, x1, y1, x2, y2 (normalised), action_id, entity_id`; one row per (box, label).
  Entity id always 1 → no identities [V]. VIA csv holds the same boxes in pixels with multi-select attributes [V].

## 6. Data-quality issues (summary – details in DATASET_ISSUES.md)

* 25 CowRumIA "calm beef" clips are BovineTalk recordings (fingerprint BER ≈ 0) [V].
* CBVD-5 `ava_test` = `ava_val` ×2; 5 videos in both train and val [V].
* BovineTalk recorder confounded with cow (sample rate differs by cow) [V]; 341 files clipped [V].
* CowRumIA class correlates with source and with clip duration (duration-only AUC 0.70) [V].

## 7. Discrepancies between documentation and local files

| Claim (source) | Local finding |
|---|---|
| BovineTalk: 44.1 kHz recordings (paper) | 578 of 1,148 files are 48 kHz [V] |
| BovineTalk: 1,144 calls, 952 HF / 192 LF (paper) | 1,148 files; 1,089 annotated rows (920 / 169) [V] |
| CowRumIA: all 48 kHz, ~3 s (README) | one 44.1 kHz file; 1.2–4.4 s [V] |
| CowRumIA: recordings from Aguascalientes + archives (Zenodo) | 25 clips are BovineTalk (Romania) recordings [V] |
| CBVD-5: 4,122 keyframes, 27,501 labels (paper) | 3,199 annotated keyframes, 25,324 boxes – matches Kaggle's 25,324 [V] |
| CBVD-5: frame rate raised to 30 fps (paper) | videos are 25 fps; rawframes have 300 frames / 10 s (30 fps) [V] |
| CBVD-5: 206,100 frames (paper) | 205,800 – `rawframes_mini/6` missing [V] |
| CBVD-5: random 70/20/10 split (paper) | shipped test file is val duplicated; no independent test split [V] |

## 8. Limitations and uncertainties

* Licence of BovineTalk data is undeclared → redistribution not permitted by default; academic use with citation is
  the conservative reading **[H]** – confirm with the authors.
* CowRumIA's CC BY 4.0 covers the author's recordings; clips taken from YouTube/Freesound/Kaggle/Berlin archive may
  carry their own terms **[H]**.
* No dataset links audio to video, animals across modalities, or shared timestamps → no validated fusion possible.
