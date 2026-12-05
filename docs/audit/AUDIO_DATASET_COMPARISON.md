# Audio dataset comparison – BovineTalk vs CowRumIA

**[V]** verified locally · **[D]** documentation · **[E]** estimate · **[H]** hypothesis. Results measured with the
code in `backend/` (reports in `outputs/reports/`).

## 1. At a glance

| | BovineTalk (A) | CowRumIA (B) |
|---|---|---|
| Content | raw waveforms of single trimmed calls + per-call acoustic feature table [V] | raw waveforms of trimmed calls, normalised and silence-trimmed [V/D] |
| Label meaning | **vocalisation type**: HF/HFC (open mouth, long-distance, higher arousal) vs LF/LFC (closed mouth, close contact) [D] | **inferred state × production system**: stress / calm × beef / dairy (incl. calves) [D] |
| Label level | clip (one call per file), manual [D] | clip, folder-level, "validated by experts" [D] |
| Mutually exclusive | yes [V] | yes [V] |
| Clips | 1,089 annotated (+59 unverified) [V] | 624 (599 after removing BovineTalk copies) [V] |
| Independent sources | 20 cows, 10 days, 1 farm (Balotesti, Romania), 2 recorders [D/V] | ≥ 9 file-prefix sources: 2 Mexican farms, Berlin archive, Freesound, YouTube, … ; no animal IDs [V] |
| Recording conditions | barn, tethered isolated cows, directional mics 5–6 m [D]; clipping in 341 files [V] | phone + wireless mic on farms; internet sources of unknown setup; loudness/peak normalised [D/V] |
| Background / other animals | trimmed, "cleaned from background noises" [D]; some near-silent clips [V] | noise varies by source [H]; AudioSet tagger labels some clips "Roar"/"Animal" [V] |
| Imbalance | HFC : LFC = 5.4 : 1 [V] | stressed : calm = 6.8 : 1 (9.9 : 1 after exclusion) [V] |
| Leakage risks | same cow in many clips; recorder ≡ cow; 2 byte duplicates (unannotated cow) | overlapping cuts (7 groups); class ↔ source; class ↔ duration (AUC 0.70); **25 clips copied from BovineTalk** |
| Licence | none declared (repo) [V] | CC BY 4.0 [D] |

## 2. Label compatibility – can the datasets be combined?

**No, not into one classifier.** [V + reasoning]

* The taxonomies measure different things: call *type* (acoustic production) vs *affective state* (an inferred,
  context-based label). HFC is associated with arousal/negative states in the literature, but BovineTalk's LFCs were
  also produced during a negative isolation challenge – so HFC/LFC cannot be mapped to stressed/calm.
* CowRumIA already contains 25 BovineTalk LFC clips relabelled "calm beef". Training on both would leak these clips and
  contradict their original context.
* Recording chains differ (directional mics vs phone/wireless mic vs internet audio): a merged model would partly learn
  the source.

**Decision:** two separate models with separate evaluation, run on the same uploaded audio (one shared Cnn14 pass).
Any rule that uses both outputs (the Telegram alert) is documented as a heuristic.

## 3. Task suitability and measured feasibility

| Approach | BovineTalk HFC/LFC (grouped CV AUC, 15 training cows) | CowRumIA stress/calm (grouped CV AUC) |
|---|---|---|
| Log-mel/MFCC statistics + logistic regression | **0.979** | 0.851 |
| PANNs Cnn14 (AudioSet) embedding + logistic regression | 0.940 | **0.851** (selected, C=0.01) |
| Duration only (shortcut check) | 0.669 | 0.690 |
| Held-out test, selected model | macro-F1 **0.977**, AUC 0.998, 4 unseen cows | macro-F1 **0.815**, AUC 0.938, 12 calm / 107 stressed |

* Traditional ML on handcrafted features is a strong baseline; transfer learning helps CowRumIA (mixed sources) more.
* Neither dataset supports event *detection/localisation* in continuous audio (only isolated calls) – the app applies
  the classifiers on 2 s windows of long recordings and flags this as out-of-distribution.
* BovineTalk also supports individual-cow identification [D], but recorder ≡ cow makes that task leak-prone [V].

## 4. Recommended evaluation methodology (implemented)

1. **Group splits**: BovineTalk by cow (test cows 1882, 2400, 5102, 5420); CowRumIA by shared-audio group
   (StratifiedGroupKFold) after removing BovineTalk copies.
2. Model selection and threshold tuning with 5-fold grouped CV **inside the training split only**.
3. Single evaluation on the held-out test split: per-class precision/recall/F1, macro-F1, balanced accuracy,
   ROC-AUC, confusion matrix, grouped bootstrap 95 % CI.
4. Shortcut baselines (duration only) reported next to every model.
5. Sensitivity analysis: adding the 25 BovineTalk copies to CowRumIA training lowers test macro-F1 0.815 → 0.765.

## 5. What would make the audio results stronger

* CowRumIA: animal and session IDs, more calm calls from the same farms/devices as the stress calls, and a published
  labelling protocol → enables leave-farm-out evaluation.
* BovineTalk: the 56 unannotated cow-0096 files could be labelled to add a 20th cow.
* For monitoring: continuous barn recordings with timestamped call annotations (needed for detection/localisation).

Sources: [BovineTalk paper (PMC10867142)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10867142/) ·
[BovineTalk repository](https://gitlab.com/is-annazam/bovinetalk) ·
[CowRumIA on Zenodo](https://zenodo.org/doi/10.5281/zenodo.20406266) ·
[HFC terminology, Jobarteh et al. 2025](https://www.frontiersin.org/journals/veterinary-science/articles/10.3389/fvets.2025.1704031/pdf)
