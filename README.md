# SpaceNet 2 Speedrun: how far have we come since 2017?

The [SpaceNet 2 building-footprint challenge](https://medium.com/the-downlinq/2nd-spacenet-competition-winners-code-release-c7473eea7c11)
(2017) asked for every building footprint in 0.3 m WorldView-3 imagery of four cities: Las Vegas, Paris, Shanghai and
Khartoum (650 × 650 px tiles). This repo re-runs it with 2026 tools as a measure of progress. It covers:

1. **Zero-shot models** with no SpaceNet training: vision-language models (Gemma 4, Qwen3-VL, Nemotron VL), SAM 2.1
   (with and without VLM box prompts) and SAM 3 (text prompt "building").
2. **A modern supervised model** (ConvNeXt-B U-Net with watershed post-processing, about an hour on one GPU), plus
   EfficientNetV2-M, a DINOv3 satellite-pretrained ViT and an ensemble.
3. **A 1:1 rerun of the 2017 winner** (XD_XD's original code, retrained on our split) to compare on identical tiles.
4. **Ablations**: post-processing search, 8-band multispectral vs RGB input.
5. **Generalisation**: the same models on the other SpaceNet building datasets (SN4, SN6, SN7, SN8), a model trained on
   all of them, and a model trained without SN2 tested on the SN2 cities.
6. **SAR**: SpaceNet 6's radar half (Capella's airborne X-band SAR over Rotterdam), the same recipe against the 2020
   winners, ablations of their SAR-specific tricks, and multi-look fusion of overlapping strips.
7. **SAR from orbit**: 46 open Capella and Umbra collects over the Las Vegas Strip, scored one satellite pass at a time.
   Models are used as is from SpaceNet 6, adapted with Overture labels, and rebuilt for the single pass, scored on
   held-out ground and set beside the optical footprints.

All compute ran on Hugging Face (Inference Providers for the VLMs, HF Jobs for GPUs and CPUs). The work was done by Claude
(Claude Code, Opus 5.5) over about three days of wall-clock time. **Story map:**
[huggingface.co/spaces/Rootkit29/spacenet-speedrun](https://huggingface.co/spaces/Rootkit29/spacenet-speedrun). **Total cost ≈ $249: $147 Hugging Face + $101 Claude**
([details](#cost-claude-and-hugging-face)), plus about $34 of Hugging Face compute for the SAR sections (8c, 8d). The full session trace is in [`trace/`](#session-trace). The headline
model itself costs $2.26 of GPU time.

## Key findings

| Approach (scored on our held-out SN2 `val`, 1,037 tiles, unless noted) | SpaceNet training data | Overall F1 |
|---|---|---|
| **ConvNeXt-B U-Net, RGB, 1 model, 53 min on 1×A100 (~$2.20)** | SN2 train | **0.755** |
| … with per-city post-processing (2-fold cross-validated on val) | SN2 train | 0.761 |
| … with all 8 multispectral bands | SN2 train | 0.752 |
| … EfficientNetV2-M encoder / ensemble of both | SN2 train | 0.731 / 0.752 |
| … trained on SN2 + SN4 + SN6 + SN8 ("generalist") | SN2, SN4, SN6, SN8 | 0.738 |
| … DINOv3 ViT-L satellite-pretrained encoder | SN2 train | 0.716 |
| *XD_XD, 2017 winner (official test set; [leaderboard](#target-to-beat-2017-final-leaderboard))* | *SN2 train* | *0.693* |
| XD_XD's code retrained on our split: Paris / Khartoum only | SN2 train | 0.697 / 0.512 |
| **SAM 3, text prompt "building", zero-shot** | **none** | **0.642** |
| Gemma 4 31B boxes → SAM 2.1, zero-shot (100-tile `eval_small`) | none | 0.462 |
| ConvNeXt-B U-Net trained on SN4 + SN6 + SN8 only (SN2 cities unseen) | SN4, SN6, SN8 | 0.325 |
| Gemma 4 31B boxes alone, zero-shot (`eval_small`) | none | 0.279 |

1. **We win now.** A single RGB ConvNeXt-B U-Net trained for under an hour scores 0.755 against XD_XD's 0.693, and leads
   in all four cities. On identical tiles (XD_XD's own code retrained on our split) the lead is about 0.10 in both
   cities we could finish.
2. **The 2017 winner's extra inputs no longer matter.** 8-band multispectral input gives no gain over RGB (every
   difference within ±0.004 and inside its 95 % CI). XD_XD's OpenStreetMap layers are not needed either: our models use
   none.
3. **Zero-shot is now competitive with 2017.** SAM 3 with one English word scores 0.642, level with 2017's 2nd place and
   0.05 behind the winner, with no SpaceNet labels. It is within 0.02 of the retrained XD_XD in Paris and Khartoum.
   VLMs alone cannot draw footprints, but their boxes are usable SAM prompts.
4. **The gains come from the model, not post-processing.** A cross-validated post-processing search adds only +0.005.
   The satellite-pretrained DINOv3 ViT is worse than an ImageNet ConvNeXt (−0.04).
5. **Supervised models need data from the target region.** Pooling SN4/SN6/SN8 into training costs 0.017 on SN2 and
   roughly doubles F1 on those datasets. But a model trained without SN2 scores only 0.325 on the SN2 cities, half of
   zero-shot SAM 3. Planet 4 m imagery (SN7) is out of reach for any 0.3 m model.
6. **~400 labelled chips are enough to beat the 2017 winner.** That is about 8 k buildings, or 4 % of the training
   set. Returns diminish after ~1,000 chips; dense cities such as Shanghai keep improving with more labels
   ([section 6b](#6b-how-many-labelled-chips-does-it-take)).
7. **SN4 (off-nadir): a 2026 ensemble reaches the 2019 winner's level, but it is not a clear win.** The plain recipe
   scores 0.642 against cannab's 0.730. The winner's look-angle input, no flips or rotations (they mirror the lean
   every collect shares), all ~950 training locations and 2× upsampling bring a single model to 0.725–0.737. Four such
   models plus a LightGBM false-positive filter score **0.751 on our 40 test locations**, ahead of cannab in all three
   look-angle bands. But the same pipeline scores 0.715 on the 48 held-out tuning locations, and **0.729 pooled over all
   88**. Which locations are drawn moves the score by ±0.03, more than the margin, and the official test labels were
   never released. So this is parity with first place, not a win
   ([section 8b](#8b-spacenet-4-head-to-head-the-off-nadir-challenge)).
8. **Open building data is a usable reference only where its conventions match.** Overture (Microsoft ML +
   OpenStreetMap) matches SpaceNet's Vegas labels at F1 0.80. Against it, our model holds its accuracy on 15 km² of
   unseen strip, with pixel agreement unchanged. In Paris, Shanghai and Khartoum, Overture outlines terraces,
   compounds or footprints rather than SpaceNet-style roofs, so it cannot measure accuracy there.
9. **SAR (SpaceNet 6): the 2026 recipe beats the 2020 winner, but radar still trails optical by a wide margin.** One
   model on one SAR look scores 0.466 under the challenge rule, against the winner's 0.424 on the official test set.
   Fusing the ~13 overlapping strips over each location raises it to 0.526 (+0.05, the largest single gain).
   * The same model on optical imagery of the same tiles scores 0.689.
   * Nothing optical transfers: SAM 3 scores 0.06 on SAR and an optical model 0.001.
   * Optical pretraining no longer helps. Aligning the look direction and allowing only the flip that preserves it
     are each worth +0.03 ([section 8c](#8c-spacenet-6-from-sar-buildings-from-capellas-airborne-radar)).
10. **From orbit, one satellite pass maps about a third of the buildings optical imagery finds, and few houses.**
    These are 46 open Capella and Umbra collects over the Las Vegas Strip, scored against Overture on held-out cells.
    * The SN6 model, used as is on one Umbra collect, scores 0.12 (houses about 0.01).
    * A single-pass model fine-tuned on Overture labels, working in the ground frame with the incidence as input,
      reaches a median of **0.27 per collect** (houses 0.16).
    * The best single pass is Capella's terrain-corrected, multilooked image: **0.37, houses 0.35** (recall 0.33).
      For comparison, the optical footprints score 0.64 (recall 0.58) on nearby ground inside the WorldView-3 strip.
    * Heights from one pass are rough: 1.4–2.3 m mean error. Resort towers are never found.
    * Houses fail because they are rarely detected in one collect, not because of layover. Combining many collects
      (a side result) reaches 0.40
      ([section 8d](#8d-from-orbit-capella-and-umbra-radar-over-the-las-vegas-strip)).

![qualitative](results/qualitative.png)

*Left: ground truth. Middle: fully zero-shot Gemma 4 → SAM 2.1. Right: supervised ConvNeXt-B U-Net. One val tile per city.*

## Target to beat (2017 final leaderboard)

F1 at IoU ≥ 0.5:

| Entry | Vegas | Paris | Shanghai | Khartoum | **Overall** |
|---|---|---|---|---|---|
| XD_XD (1st: per-city U-Net ensemble, 8-band multispectral + OpenStreetMap) | 0.885 | 0.745 | 0.597 | 0.544 | **0.693** |
| wleite (2nd) | | | | | 0.643 |
| nofto (3rd) | | | | | 0.579 |

Sources: DeepGlobe 2018 paper, Table 2 ([arXiv:1805.06561](https://arxiv.org/abs/1805.06561)); SpaceNet paper
([arXiv:1807.01232](https://arxiv.org/abs/1807.01232)).

## Evaluation protocol

* **Splits.** The official test labels were never released, so everything is scored on a held-out 10 % of the public
  training tiles. The split is a deterministic MD5 hash: `val` = 1,037 tiles, 20,859 buildings. Supervised
  post-processing thresholds are tuned on a separate 5 % `tune` split carved out of train. No model ever trains on `val`.
  * Expensive zero-shot runs use `eval_small`: a fixed 25 val tiles per city (100 tiles, 1,649 buildings).
  * Our `val` comes from the same AOIs as the 2017 test set but is not the same tiles. Comparisons with the leaderboard
    are therefore close but not exact. The XD_XD rerun gives an exact comparison.
* **Metric** (`sn2/metric.py`): one-to-one greedy matching at IoU ≥ 0.5, F1 accumulated per city. Overall = mean of the
  four city F1s, as on the 2017 leaderboard. Polygons under 20 px² are ignored on both sides.
  * Sanity check: ground truth → rasterised masks → our watershed → polygons scores 0.998.
* **Input.** Pansharpened RGB (PS-RGB) at 0.3 m, stretched to 8-bit with a fixed per-city 1–99 % percentile stretch
  (`scripts/prepare_dataset.py`). The multispectral ablation uses the 8-band PS-MS product with the same stretch.
* **Noise level.** Most supervised numbers are single runs. The same recipe on the RGB product and on the RGB bands of
  the 8-band product differs by 0.003, so differences under about 0.005 are within noise. For the band ablation this is
  measured with a paired bootstrap over val tiles.

## Results

### 1. Zero-shot vision-language models

`eval_small`: 100 val tiles, 1,649 buildings.

Prompt: "Detect EVERY building footprint … return JSON `box_2d` normalized 0–1000". Each model is scored with whichever box
axis order it actually emits (Gemma: `[y0,x0,y1,x1]`; Qwen3-VL/Nemotron: `[x0,y0,x1,y1]`). "2×2" means the tile is split into
4 crops, each upsampled to 650 px and queried separately (`scripts/eval_vlm.py`).

| Model (HF Inference Providers) | Output | Vegas | Paris | Shanghai | Khartoum | **Overall** | API cost |
|---|---|---|---|---|---|---|---|
| google/gemma-4-31B-it | boxes, 2×2 crops | 0.487 | 0.138 | 0.240 | 0.252 | **0.279** | $0.04 |
| google/gemma-4-26B-A4B-it | boxes, 2×2 crops | 0.424 | 0.080 | 0.200 | 0.213 | **0.229** | $0.03 |
| google/gemma-4-26B-A4B-it | boxes | 0.271 | 0.033 | 0.160 | 0.154 | 0.155 | $0.01 |
| google/gemma-4-31B-it | boxes | 0.247 | 0.045 | 0.124 | 0.158 | 0.143 | $0.01 |
| Qwen/Qwen3-VL-235B-A22B-Instruct | boxes | 0.152 | 0.018 | 0.075 | 0.119 | 0.091 | $0.27 |
| nvidia/Nemotron-3.5-Super-VL-120B-A12B | boxes | 0.093 | 0.065 | 0.086 | 0.109 | 0.088 | $0.16 |
| google/gemma-4-31B-it | polygons | 0.000 | 0.008 | 0.008 | 0.000 | 0.004 | $0.03 |

### 2. Zero-shot SAM 2.1

hiera-large, tile upsampled 2×, same 100 tiles (`jobs/sam_eval.py`):

| Pipeline | Vegas | Paris | Shanghai | Khartoum | **Overall** |
|---|---|---|---|---|---|
| *Oracle: ground-truth boxes → SAM 2.1* | *0.982* | *0.956* | *0.973* | *0.967* | ***0.970*** |
| **Gemma 4 31B boxes (2×2 crops) → SAM 2.1** | 0.639 | 0.425 | 0.381 | 0.403 | **0.462** |
| Gemma 4 26B boxes (2×2 crops) → SAM 2.1 | 0.600 | 0.433 | 0.395 | 0.364 | 0.448 |
| Gemma 4 26B boxes → SAM 2.1 | 0.576 | 0.355 | 0.377 | 0.302 | 0.403 |
| Gemma 4 31B boxes → SAM 2.1 | 0.554 | 0.260 | 0.337 | 0.339 | 0.373 |
| SAM 2.1 automatic masks + SigLIP2 zero-shot "building roof" filter | 0.438 | 0.287 | 0.275 | 0.297 | 0.324 |
| SAM 2.1 automatic masks (everything) | 0.196 | 0.135 | 0.149 | 0.161 | 0.160 |

* **SAM's masks are essentially solved.** Given perfect boxes it scores 0.97, so the bottleneck is *recognition*: finding
  every building.
* **VLMs can't produce footprints on their own.** Their boxes are too loose for IoU ≥ 0.5 and their polygons are nonsense.
* **VLM boxes make good SAM prompts.** VLM → SAM is a 0.46 fully zero-shot pipeline for a few cents of API calls.
  Cropping (more pixels per building) is the biggest single lever.
* **Recall is the limiter.** Gemma finds about 50–60 % of buildings and under-counts dense blocks.

### 3. Zero-shot SAM 3

`jobs/sam3_eval.py`: SAM 3 (`facebook/sam3`, transformers `Sam3Model`) is prompted with a single word on the whole RGB
tile, and instances above a score threshold become polygons. Prompt, crop grid and threshold were chosen on `eval_small`
("building" beat "house" and "roof"; 2×2 crops hurt). The full `val` split was then scored once.

| Split / threshold | Vegas | Paris | Shanghai | Khartoum | **Overall** |
|---|---|---|---|---|---|
| eval_small (100 tiles), 0.4 | 0.855 | 0.672 | 0.589 | 0.567 | 0.671 |
| **val (1,037 tiles), 0.4** | 0.810 | 0.678 | 0.584 | 0.497 | **0.642** |
| val, best threshold (0.35) | | | | | 0.644 |

* One English word beats the best SAM 2.1 / VLM pipeline by 0.18. It is level with 2017's 2nd place (0.643) and 0.05
  behind the winner.
* Precision is decent (0.67–0.88). **Recall is the limit in the dense cities** (Khartoum 0.40, Shanghai 0.51): SAM 3
  merges or skips small touching buildings.
* The `eval_small` estimate (0.671) was optimistic because it over-weights easier tiles.

### 4. Supervised U-Net

Full `val`: 1,037 tiles, 20,859 buildings.

**Recipe** (`jobs/train_seg.py`):
* **Model:** a U-Net (segmentation_models_pytorch) with a timm ImageNet-21k/22k encoder. It has 3 sigmoid outputs:
  building body, a 2-px border, and building-building contact.
* **Training:** weighted BCE + Dice loss on images upsampled 1.5× (0.2 m/px), using random 512 px crops with scale
  jitter, flips/rot90 and photometric jitter. AdamW with cosine LR in bf16, 20k steps × batch 12 (about 25 epochs).
* **Inference:**
  * 4-way flip/transpose test-time augmentation.
  * Marker-controlled watershed, with seeds = body·(1−border)·(1−contact).
  * `approxPolyDP` turns the instances into polygons.
  * Thresholds are tuned on the `tune` split.

| Model | Vegas | Paris | Shanghai | Khartoum | **Overall** |
|---|---|---|---|---|---|
| XD_XD, 2017 winner (official test set) | 0.885 | 0.745 | 0.597 | 0.544 | 0.693 |
| **ConvNeXt-B U-Net (RGB)** | **0.892** | **0.807** | **0.709** | 0.611 | **0.755** |
| EfficientNetV2-M U-Net (RGB) | 0.878 | 0.768 | 0.691 | 0.586 | 0.731 |
| Ensemble (mean of both; wider post-processing grid) | 0.890 | 0.800 | 0.706 | **0.612** | 0.752 |
| DINOv3 ViT-L/16 SAT-493M U-Net (blocks 6/12/18/24 + conv stem; backbone LR 0.1×) | 0.867 | 0.746 | 0.690 | 0.559 | 0.716 |

* **The biggest gains over 2017 are in the hard cities:** Shanghai +0.11, Khartoum +0.07, Paris +0.06. Vegas was already
  near saturation in 2017.
* **The satellite-pretrained DINOv3 backbone is worse than ImageNet ConvNeXt-B (−0.04)**, despite 3× the parameters and
  2.4× the training time.
  * Its 16 px patches give features too coarse for 3–15 m buildings, and the conv stem and decoder must recover the
    boundary detail.
  * Satellite pretraining does not replace a convolutional, high-resolution encoder for footprints.
* Precision and recall per city are in `results/supervised/*.json`.

### 5. Head to head: XD_XD's 2017 code retrained on our split

For a strict 1:1 comparison, `jobs/xdxd/` runs XD_XD's original code
([BuildingDetectors_Round2/1-XD_XD](https://github.com/SpaceNetChallenge/BuildingDetectors_Round2)) **unmodified** on our
train/val split. That means:
* his per-city v9s, v13 and v16 (OpenStreetMap) U-Nets;
* his v17 ensemble;
* his own thresholds and min-area tuning.

His SN2 weights were never released, so the models are retrained. Only the 2017 environment is replaced:
* **Framework.** Keras 1.1 / Theano 0.9 / CUDA 8 cannot run on current GPUs. `jobs/xdxd/shim/keras` re-implements the
  Keras-1 API his code uses on PyTorch: layers, `fit`/`fit_generator`, checkpoints and early stopping.
* **Libraries.** 2017 library behaviour is pinned:
  * numpy 1.23, pandas 1.5 and click 6.7;
  * shapely 1.8, patched so empty polygons behave like shapely 1.5;
  * `gdal`, replaced by a rasterio shim.

  CUDA must be initialised before shapely 1.8 is imported, or torch segfaults.
* **OpenStreetMap.** His OSM layers came from Mapzen Metro Extracts, which went offline in 2018. `jobs/xdxd/osm_2017.py`
  rebuilds them from the **2017-05-01 OSM planet** (61 GB) in the same imposm shapefile layout.
* **Data.** `jobs/xdxd/stage_data.py` lays out our split in the 2017 directory structure, with the original 16-bit
  RGB-PanSharpen, MUL-PanSharpen and PAN tiles.

Scored with our metric on our `val` tiles (`results/xdxd/`):

| City | XD_XD retrained, our val (P / R) | XD_XD 2017 leaderboard | **ConvNeXt-B U-Net** | SAM 3 zero-shot |
|---|---|---|---|---|
| Paris (105 tiles) | 0.697 (0.77 / 0.64) | 0.745 | **0.807** | 0.678 |
| Khartoum (87 tiles) | 0.512 (0.62 / 0.44) | 0.544 | **0.611** | 0.497 |

* **The reproduction looks faithful, not tuned.** It lands 0.03–0.05 below the leaderboard scores, which is plausible
  for a different test set and a rebuilt framework and OSM stack.
* **On identical tiles the 2026 model is about 0.10 ahead in both cities**, slightly more than against the leaderboard.
* **SAM 3 with no training is within 0.02** of the retrained 2017 winner in both cities.
* **Vegas and Shanghai were not completed.**
  * With batch size 2, his v13 and v16 models take about 2.5–3 h each per city, even on an A100.
  * Those runs were cancelled because they could not finish within the remaining credit, and models are only saved at
    the end.
  * They also need more than 46 GB of RAM for preprocessing.

#### The 2nd-place entry, wleite (0.643): not rerun, assessed

wleite's code (`2-wleite` in the same repository) uses no deep learning at all. It is two-stage random forests in about
2,250 lines of self-written Java, with per-city models and no external data or OSM.
* **Inputs:** PAN, 16-bit RGB (stretched, blurred, converted to HSL) and the raw low-resolution 8-band MS. wleite
  found pansharpened MS worse.
* **Stage 1, pixels:** two 60-tree forests predict "inside building" and "border" from 68 hand-made features per pixel:
  local statistics over 1–11 px windows, texture codes, MS values and MS edges.
* **Stage 2, polygons:**
  * Flood-fill (inside − w·border) at 25 thresholds × 3 border weights, then take convex hulls.
  * A 120-tree forest scores each candidate polygon on 209 features for P(IoU > 0.5).
  * Per-city probability thresholds, then greedy non-maximum suppression.

It is a hand-built version of the modern pipeline:
* the inside and border maps are our body/border heads;
* multi-threshold flood fill is the watershed;
* the polygon scorer is learned proposal filtering.

The author named its limits himself: candidates miss many small buildings, and convex hulls cannot fit irregular
shapes. Learned features and non-convex masks remove both.

A 1:1 rerun looks cheap and needs no code changes:
* **Toolchain:** CPU only; Java 8 (an `eclipse-temurin:8-jre` image); about 70 GB RAM; one 32-vCPU job.
* **Estimate:** about 5–9 h and $10–17 for all four cities. This is an estimate, not measured; a Khartoum-only pilot
  (~$1–2) would calibrate it.
* **Staging:** the existing XD_XD layout plus the raw `MS` product as `MUL/`.

### 6. Post-processing is saturated

`scripts/pp_search.py` re-runs the watershed on the ConvNeXt-B model's saved val probabilities over:
* 36 threshold settings;
* polygon dilation of 0–1.5 px;
* minimum polygon area of 20–100 px;
* one global setting, or a setting per city.

To keep it honest, settings are chosen on one half of `val` and scored on the other, then the halves are swapped
(2-fold cross-validation).

| Post-processing | Vegas | Paris | Shanghai | Khartoum | **Overall** |
|---|---|---|---|---|---|
| Thresholds tuned on `tune` (the 0.755 model) | 0.893 | 0.807 | 0.709 | 0.613 | 0.7555 |
| Best global thresholds | 0.891 | 0.812 | 0.713 | 0.614 | 0.7575 |
| + 0.5 px dilation and min-area filter | 0.892 | 0.816 | 0.713 | 0.615 | 0.7588 |
| Everything per city | 0.892 | 0.815 | 0.716 | 0.620 | **0.7607** |

* **The ceiling is close.** Even the in-sample optimum is only 0.761.
* **The chosen settings differ between the two halves**, so part of the +0.005 is noise.
* **The most consistent change is a stricter seed threshold**, 0.8 rather than 0.7, which merges fewer touching
  buildings. Going higher (0.85–0.9) is worse.
* **The remaining errors are in the probabilities, not the polygon extraction**
  (`results/supervised/pp_search_convnextb.json`).

### 6b. How many labelled chips does it take?

The same ConvNeXt-B recipe was trained on random subsets of the 9,041 labelled training chips
(`train_seg.py --n_train N --subset_seed s`). Each subset is stratified by city in proportion, so the mix stays fixed.
* **Training budget:** 20k steps for every run, so only the labels change.
* **Post-processing:** fixed at the full model's thresholds, so the 480-chip tuning split adds no hidden labels.
* **Scoring:** the full 1,037-chip validation split.
* **Repeats:** a second random draw at 100 and 300 chips measures how much the particular subset matters.

![learning curve](results/learning_curve/learning_curve.png)

| Labelled chips | Buildings labelled | Area | Overall F1 | Vegas | Paris | Shanghai | Khartoum |
|---|---|---|---|---|---|---|---|
| 100 | ~2.1 k | 3.8 km² | 0.610 (0.622 / 0.599) | 0.832 | 0.656 | 0.538 | 0.415 |
| 300 | ~6 k | 11 km² | 0.688 (0.688 / 0.687) | 0.862 | 0.729 | 0.619 | 0.540 |
| 1,000 | 21 k | 38 km² | 0.718 | 0.883 | 0.772 | 0.645 | 0.573 |
| 3,000 | 61 k | 114 km² | 0.740 | 0.887 | 0.795 | 0.677 | 0.602 |
| 9,041 (all) | 189 k | 344 km² | **0.755** | 0.892 | 0.807 | 0.709 | 0.611 |

Thresholds, interpolated on the log scale:

| Target | Chips needed | Buildings | Area |
|---|---|---|---|
| Beat zero-shot SAM 3 (0.642) | ~150 | ~3 k | ~6 km² |
| **Beat the 2017 winner (0.693)** | **~400** | ~8 k | ~15 km² |
| 97 % of the full result (0.733) | ~2,000 | ~42 k | ~76 km² |

The full result needs all 9,041 chips. In other words, a 2026 model trained on 4 % of the SpaceNet 2 labels already
beats the 2017 winner, who trained on all of them.

* **Returns diminish.** Tripling the labels adds +0.078, then +0.031, then +0.022, then +0.015. Past ~1,000 chips each
  doubling is worth about 0.01.
* **Easy cities saturate early.** Vegas is within 0.01 of its final score at 1,000 chips.
* **Dense, irregular cities keep learning.** Shanghai gains +0.032 from 3,000 to 9,041 chips and is still rising.
  Khartoum gains less in absolute terms but stays the hardest city. If you are labelling, spend the budget on the hard
  cities.
* **Variance is small.** The two random draws differ by 0.023 at 100 chips and by 0.002 at 300.
* **Cost:** six runs × ~55 min on an A100, about $14 (`results/learning_curve/`).

### 7. Do the 8 multispectral bands matter? No.

XD_XD used all 8 WorldView-3 bands. To test whether they help a modern model:
* **Data.** The 8-band pansharpened product (PS-MS, 0.3 m, same pixel grid as RGB) was converted with the same per-city
  stretch as our RGB tiles (`jobs/prep_ms.py`). Its red, green and blue bands correlate 0.9985–0.9999 with the RGB
  tiles.
* **Runs.** The ConvNeXt-B recipe was retrained three times, changing only the input bands (`train_seg.py --bands`).
* **Initialisation.** Extra bands enter the first conv with **zero-initialised** filters. Each run therefore starts
  exactly as the RGB model (verified bit-identical) and only changes if the bands carry signal.

| Input (from PS-MS unless noted) | Vegas | Paris | Shanghai | Khartoum | **Overall** | Δ vs MS-RGB, 95 % CI |
|---|---|---|---|---|---|---|
| PS-RGB product (the 0.755 model) | 0.892 | 0.807 | 0.709 | 0.611 | 0.755 | −0.002 … +0.009 |
| MS red/green/blue (WV-3 bands 5,3,2) | 0.899 | 0.796 | 0.705 | 0.605 | 0.752 | – |
| MS RGB + NIR1 | 0.896 | 0.802 | 0.709 | 0.595 | 0.750 | −0.007 … +0.004 |
| **MS all 8 bands** (+ coastal, yellow, red-edge, NIR2) | 0.893 | 0.799 | 0.709 | 0.608 | 0.752 | −0.004 … +0.006 |

CI: paired bootstrap over val tiles, resampled within each city (`scripts/band_ablation.py`,
`results/supervised/band_ablation.json`).

* **No band combination moves the score beyond run-to-run noise.** All differences are ≤ 0.004 and every CI contains 0,
  overall and in every city.
* **NIR does not help even in Khartoum.** Telling bare soil, roof and vegetation apart was the expected win there.
  At 0.3 m, footprint extraction is a *spatial* problem (edges, shape, shadow), and RGB colour is enough.
* **Spectral indices (NDVI etc.) were not run separately.** They are fixed functions of red and NIR, and the network
  gained nothing with NIR available, so a precomputed index is very unlikely to help.
* **PAN is not a separate input.** Both pansharpened products are already built at PAN's 0.3 m resolution.
* **Why the bands may have helped in 2017 (not tested):** XD_XD's U-Nets were trained from scratch, while an
  ImageNet-pretrained encoder already extracts what it needs from RGB.
* **Data defect:** SpaceNet's PS-MS files are blank (all zeros) for 10 Vegas tiles whose RGB files are fine, 2 of them in
  val. Excluding those tiles changes no score by more than 0.0001.

### 8. How general is it? Other SpaceNet building datasets

**Data.** The other SpaceNet building datasets are resampled to SN2's 0.3 m GSD, converted to 8-bit RGB, and cut into
sub-tiles of at most 1,600 px (`scripts/prepare_xds.py`). They are scored with the same F1 @ IoU ≥ 0.5 scorer, with
TP/FP/FN pooled per group.

**Test splits are held out by location**, and `scripts/check_leakage.py` audits train/test overlap by geographic
footprint:
* **SN4 (Atlanta, 27 look angles).** A test location is test at every angle. None of the 40 test locations appears in
  the 300 training locations.
* **SN8 is clean.** 0 of 48 Germany and 3 of 142 Louisiana test tiles touch a training image, covering 1.4 % of test area
  on average.
* **SN6 (Rotterdam) is split geographically.** Its tiles come from overlapping imaging strips, so a split by tile number
  leaked: 99.8 % of test area was covered by training images.
  * 1 km grid cells are hashed to test, and no training tile may come within 50 m of a test tile.
  * That gives 300 test and 1,495 train tiles, with 0 test tiles overlapping training.
* **SN1 (Rio) is excluded** because of poor label quality.
* **SN7 (Planet 4 m) is never trained on.** It is a pure unseen-sensor test.

**Models.**
* **SN2-only:** the 0.755 ConvNeXt-B above, applied zero-shot.
* **Generalist:** the same recipe trained on SN2 plus the SN4/SN6/SN8 train splits, 20k steps, 81 min on 1×A100.
  * 40 % of crops come from SN2 and 20 % each from SN4, SN6 and SN8 (area-weighted within each).
  * SN4 has 3,000 tiles but only 300 distinct locations; SN6 has 1,495 tiles and SN8 1,217.

| Dataset (test split) | SN2-only F1 | **Generalist F1** | Generalist P / R |
|---|---|---|---|
| SN2 val (in-domain) | 0.755 | 0.738 | (per city in json) |
| SN4 Atlanta, nadir ≤ 25° | 0.394 | **0.735** | 0.77 / 0.70 |
| SN4 Atlanta, off-nadir 26–39° | 0.195 | **0.504** | 0.57 / 0.45 |
| SN4 Atlanta, very off-nadir ≥ 40° | 0.025 | **0.271** | 0.40 / 0.21 |
| SN6 Rotterdam (optical PS-RGB, geographic split) | 0.335 | **0.436** | 0.73 / 0.31 |
| SN8 Louisiana-East (pre-flood) | 0.534 | **0.809** | 0.81 / 0.81 |
| SN8 Germany (pre-flood) | 0.107 | **0.581** | 0.56 / 0.60 |
| SN7 Planet 4 m (unseen) | 0.0005 | 0.000 | – |

* **A model trained on one dataset is narrow.** Out of domain, the SN2-only model stays fairly precise but misses most
  buildings, and it collapses as look angle grows.
* **A single model trained on the pooled data is general.** It loses only 0.017 on SN2 and roughly doubles F1 on SN4 and
  SN8.
  * For reference, the SN4 paper's best baseline (TernausNet, trained on SN4) scored 0.62 / 0.43 / 0.22 on the three
    angle bands. Our generalist scores 0.74 / 0.50 / 0.27, but on our own location-held-out split, not the official test
    set.
* **SN6 stays hard (0.44).** Recall is only 0.31 on Rotterdam's dense, small, shadowed buildings. Half of them are
  under 20 m², which the SN6 challenge ignored. Under its rule this model scores 0.670. The challenge itself was
  SAR-only: see [section 8c](#8c-spacenet-6-from-sar-buildings-from-capellas-airborne-radar).
* **Three SN4 collects stay near zero even for the generalist:** 29°, 32° and 53° (0.21 / 0.04 / 0.06). Most collects at
  similar angles score 0.5–0.7, so this looks like image/label misregistration in those collects. This has not been
  verified.
* **SN7 is out of reach for any 0.3 m model.** At 4 m a house is about 2–3 px, and resampling cannot create that detail.
* **SN8 reference scores are not comparable**, because SN8 was scored with a different, flood-attribute metric.
* An earlier generalist on the leaky SN6 split scored 0.743 on SN2 and within 0.02 of these numbers elsewhere
  (`results/transfer/generalist_nosn1_convnextb.json`).

**Can it generalise to cities it has never seen?** Not well. The same recipe was trained only on SN4 + SN6 + SN8, with no
SN2 at all and fixed post-processing, so no SN2 labels were used anywhere.

| City | No-SN2 model F1 | Precision / recall | Trained on SN2 | SAM 3 zero-shot |
|---|---|---|---|---|
| Vegas | 0.497 | 0.69 / 0.39 | 0.892 | 0.810 |
| Paris | 0.569 | 0.71 / 0.47 | 0.807 | 0.678 |
| Shanghai | 0.184 | 0.58 / 0.11 | 0.709 | 0.584 |
| Khartoum | 0.051 | 0.51 / 0.03 | 0.611 | 0.497 |
| **Overall** | **0.325** | | **0.755** | **0.642** |

* **The US and European datasets don't cover these cities.** Three building datasets from the US and Europe contain
  nothing like dense Chinese blocks or Sudanese compounds.
* **Even Vegas loses most of its recall.** US suburbs should look familiar, so this is probably SN2's tighter labelling
  style.
* **Zero-shot SAM 3 is twice as good on unseen cities** as this supervised model.

Per-angle and per-region numbers are in `results/transfer/{sn2only,generalist_geo}_convnextb.json`,
`results/transfer/sn2only_convnextb_sn6geo.json` and `results/supervised/nosn2_convnextb_20k.json`, produced by
`jobs/transfer_eval.py`.

### 8b. SpaceNet 4 head to head: the off-nadir challenge

How does the same recipe do against the SN4 (off-nadir, Atlanta, 27 look angles from 7° to 54°) winners?

**The model** is ConvNeXt-B, trained on SN4 only at SN4's native 0.5 m:
* **Data:** all 27 collects × 540 training locations, 14,579 tiles (`jobs/prep_sn4_full.py`), with no look-angle
  input.
* **Recipe and post-processing:** the same as the SN2 model, a single model with no ensemble.
* **Test set:** our 40 held-out locations × 27 collects, 1,080 tiles and 56 k buildings. They share no ground with
  training.
* **Metric:** the official one. Per-building F1 (IoU ≥ 0.5) is pooled within each look-angle band, and the score is the
  mean of the three bands.
* **Caveat:** the official test labels were never released, so our test locations differ from the official test set.
  Our numbers are comparable to the leaderboard, not identical.

| Entry | Overall | Nadir (≤ 25°) | Off-nadir (26–40°) | Very off-nadir (> 40°) |
|---|---|---|---|---|
| **4-model ensemble + LightGBM false-positive filter (ours, our 40 test locations)** | **0.751** | **0.845** | **0.785** | **0.623** |
| *same pipeline, 48 tuning locations (out-of-fold filter)* | *0.715* | *0.820* | *0.749* | *0.576* |
| 4-model ensemble, no filter (ours) | 0.743 | 0.842 | 0.772 | 0.613 |
| Best single model: ConvNeXt-B, 2×, no flips, angle + position input (ours) | 0.737 | 0.836 | 0.771 | 0.605 |
| cannab (1st) | 0.730 | 0.821 | 0.766 | 0.602 |
| selim_sef (2nd) | 0.723 | 0.822 | 0.765 | 0.583 |
| MaksimovKA (3rd) | 0.706 | 0.804 | 0.749 | 0.563 |
| number13 (4th) | 0.703 | 0.804 | 0.742 | 0.561 |
| **ConvNeXt-B U-Net + look-angle input, no flips, all locations (ours)** | **0.701** | 0.814 | 0.738 | 0.552 |
| XD_XD (5th) | 0.695 | 0.803 | 0.739 | 0.544 |
| ConvNeXt-B U-Net + look-angle input, 2× internal scale (ours) | 0.695 | 0.828 | 0.742 | 0.516 |
| ConvNeXt-B U-Net + look-angle input, per-band thresholds (ours) | 0.680 | 0.808 | 0.720 | 0.513 |
| ConvNeXt-B U-Net, SN4 only, plain recipe (ours) | 0.642 | 0.793 | 0.691 | 0.442 |
| Generalist, all four SpaceNets (ours, 0.3 m) | 0.503 | 0.735 | 0.504 | 0.271 |
| Challenge baseline (TernausNet) | 0.43 | 0.62 | 0.43 | 0.22 |

*Leaderboard: CosmiQ Works / SpaceNet 4 results. Ours: `results/transfer/sn4full_convnextb.json` (plain),
`sn4cond_s15_convnextb.json`, `sn4cond_s20_eval.json`, `sn4cond_noflip_all_s15.json`, and
`results/sn4_win/final_ens_results.json` and `final_fpfilter.json` (ensemble and filter). The tuning-locations row uses
the filter's out-of-fold scores; its per-band values are the tuning F1s of the chosen settings.*

The bullets below follow the runs in order. The first ones describe the plain recipe, before any of the winners'
ideas were added; the win attempt is [at the end](#trying-to-win-four-models-and-a-false-positive-filter).

* **Unlike SN2, the plain recipe does not beat the SN4 winners.** It is 0.09 behind cannab and 0.05 behind
  5th place.
  * The gap grows with look angle: −0.03 at nadir, −0.08 off-nadir, −0.16 very off-nadir.
  * Near nadir, where SN4 looks like SN2, the recipe is within 0.03 of first place.
* **Per angle:** 0.82 at 7–8°, 0.72–0.79 at 21–30°, 0.60–0.73 at 32–42°, 0.46–0.56 at 44–50°, 0.41 at 52°. The two
  53° collects average 0.17.
* **What the winners added:** this is what a recipe-only model misses.
  * cannab fed the network the look angle, catalogue id and tile position.
  * He trained an auxiliary output for occluded buildings.
  * He ensembled 4 models × 8 folds over all ~1,000 training locations.
  * A LightGBM classifier filtered false positives.

  Look-angle conditioning and false-positive filtering address the very off-nadir failure mode directly. Leaning,
  displaced buildings label poorly against nadir-drawn footprints.
* **Compared with our own models:**
  * The dedicated SN4 model is +0.14 over the 4-SpaceNet generalist (0.503). The generalist saw 9 of the 27 angles,
    fewer locations, and SN4 resampled to 0.3 m.
  * It is +0.21 over the challenge baseline.
* **Borrowing the winner's ideas closes two-thirds of the gap** (`jobs/train_sn4.py`, `results/transfer/sn4cond_*.json`):

  | Change (cumulative) | Overall | Nadir | Off | Very off |
  |---|---|---|---|---|
  | Plain recipe | 0.642 | 0.793 | 0.691 | 0.442 |
  | + look-angle and collect input, as cannab | 0.673 | 0.806 | 0.715 | 0.498 |
  | + watershed thresholds tuned per band | 0.680 | 0.808 | 0.720 | 0.513 |
  | + no flips or rotations, all ~950 training locations | **0.701** | 0.814 | 0.738 | **0.552** |

  Side branches from the 0.680 model, both with flips and 540 locations:

  | Variant | Overall | Nadir | Off | Very off |
  |---|---|---|---|---|
  | 2× internal upsampling (0.25 m) instead of 1.5× | 0.695 | **0.828** | **0.742** | 0.516 |
  | Ensemble of the 1.5× and 2× models | 0.695 | 0.821 | 0.738 | 0.527 |

  * **Look-angle input.** Constant input planes carry the angle and a one-hot of the 27 collects; the new first-conv
    filters start at zero. This is the biggest single gain, +0.031. Most of it is very off-nadir (+0.056), where the
    network can now learn each viewing geometry's lean and displacement.
  * **Per-band thresholds.** These are tuned on 5 % of the training locations (29 whole locations, 783 tiles), held out from
    training; the test set is never used. They add +0.008, mostly very off-nadir: stricter seeds raise precision from
    0.59 to 0.62.
  * **Finer internal scale.** Upsampling 2× instead of 1.5× gives 0.695 (+0.015), mostly at nadir and off-nadir
    (+0.02 each). That is the best nadir score of any entry, 0.828 vs cannab's 0.821. Very off-nadir it adds only
    +0.003.
  * **Ensemble.** Averaging the 1.5× and 2× models gives 0.695 as well, so it is not worth doubling inference.
* **No flips or rotations: the test that reached 5th place** (`train_sn4.py --cond --scale 1.5 --no_geo_aug`,
  `results/transfer/sn4cond_noflip_all_s15.json`).
  * **Hypothesis.** Within one collect every building leans the same way, and the footprint sits at a consistent offset
    from the roof. Random flips and 90° rotations in training, and flip averaging at test time, show the network
    leans in every direction. That erases exactly the per-collect geometry the look-angle input is meant to supply.
    cannab also reported that flips and rotations made his score worse.
  * **Setup:**
    * Angle-aware model at 1.5×.
    * No flips or rot90 in training. Scale jitter and brightness/contrast/gamma jitter stay.
    * No flip TTA at test.
    * Thresholds tuned per band on held-out training locations, as before.
  * **Data:** also moves from 540 to all ~950 training locations: 24,299 training tiles and 1,296 tuning tiles, with the
    same 40 test locations. The two changes were deliberately combined to see whether the recipe could reach 5th place.
  * **Result: 0.701**, +0.021 over the matching 1.5× model. That is ahead of XD_XD's 0.695 (5th) and 0.002 behind
    number13 (4th).
    * Very off-nadir is 0.552 (+0.039), ahead of 5th place's 0.544. Recall there rises from 44 % to 50 %, and precision
      holds at 0.62.
  * **The gain tracks look angle,** which points to the flips rather than the extra data:

    | Look angle | 7–16° | 19–30° | 32–42° | 44–50° | 52° | 53° |
    |---|---|---|---|---|---|---|
    | Change in F1 vs the 0.680 model | +0.00 to +0.01 | +0.00 to +0.04 | +0.00 to +0.05 | +0.02 to +0.04 | +0.06 | +0.09 |

    * More data alone would help roughly evenly, worth about +0.01 by the SN2 learning curve.
    * Here the gain is near zero at nadir, where there is no lean to preserve, and largest at 52–53°: 0.30 to 0.39 at
      53°.
    * The two changes were not run separately, so the split between them is inferred, not measured.
  * **Cost:**
    * Training job: 2 h 12 min on an A100, $5.48. It was OOM-killed after training: the training dataset still held
      all 24 k images in RAM when test inference started. The fix is in `train_sn4.py`; the model had already been saved.
    * Scoring-only rerun on the saved model: 27 min, $1.12.
    * Data prep for all locations: $0.62.
* **Where the gap was at 0.701 (0.029 to cannab), before the win attempt.**
  * At nadir we are level with or ahead of every entry: 0.814 here, and 0.828 with 2× upsampling.
  * The deficit is very off-nadir: 0.552 vs cannab's 0.602. It is still mostly recall: we find half of the buildings
    beyond 40°, and 0.39 F1 at 53°.
  * The labels are ground footprints, while the image shows each roof displaced along the satellite's line of sight. A
    prediction on the visible building often misses IoU 0.5.
  * Differences of ~0.01 are within test-set noise: 40 held-out locations, not the official test set.
  * **The obvious next run** combines all three wins: no flips, all locations and 2× upsampling. The 2× gain was at
    nadir and off-nadir and the no-flip gain was very off-nadir, so they may add up. They do: that run is the first
    member of the ensemble below, at 0.725.
* **Cost of the improvement runs:**
  * Angle-aware 1.5× run: 115 min on an A100, $4.78.
  * 2× run: about $4.60 for training (cancelled when credit ran out), then $1.54 for scoring.
  * 1.5× + 2× ensemble scoring: $2.91.
  * No-flip all-locations run: $7.22 including prep and the rerun. A launch that failed on a wrong data path cost $0.03,
    and the smoke test $0.05.
  * Total: about $21.
* **Cost of the plain SN4 baseline:** about $4.30 in total.
  * Data prep: 9 min on CPU ($0.27).
  * Training: 86 min on one A100 ($3.59). Loading 14.6 k tiles from the bucket took 36 min of that, and training 48 min.
  * Evaluation: 11 min ($0.44).

#### Trying to win: four models and a false-positive filter

The goal was to beat cannab's 0.730 (0.821 / 0.766 / 0.602) on the SN4 metric. The plan, kept entirely off the test set:
1. combine the three wins (angle input, no flips, all locations) with 2× upsampling;
2. train four diverse members;
3. choose the ensemble and the watershed settings on the 48 tuning locations;
4. add cannab's last stage, a LightGBM classifier that drops likely false positives, also fitted on the tuning locations;
5. score the test set once.

**The members** (`jobs/train_sn4.py --cond --no_geo_aug --scale 2.0`, all ~950 training locations minus the tuning
locations, each 2–2¾ h on one A100). Each is scored alone with its own tuned settings:

| Member | Encoder | Extra input | Steps | Test | Nadir | Off | Very off |
|---|---|---|---|---|---|---|---|
| B | ConvNeXt-B (ImageNet-22k) | – | 40 k | 0.725 | 0.828 | 0.759 | 0.588 |
| B + position | ConvNeXt-B (ImageNet-22k) | easting, northing | 40 k | **0.737** | 0.836 | 0.771 | **0.605** |
| L + position | ConvNeXt-L (ImageNet-22k) | easting, northing | 30 k | 0.735 | **0.844** | 0.771 | 0.590 |
| CLIP-B + position | ConvNeXt-B (CLIP LAION-2B) | easting, northing | 40 k | 0.719 | 0.816 | 0.754 | 0.586 |
| *the 0.701 model, 1.5×* | ConvNeXt-B | – | | 0.704 | 0.814 | 0.739 | 0.559 |
| *the flip-trained 2× model* | ConvNeXt-B | – | | 0.700 | 0.826 | 0.746 | 0.529 |

* **Combining the three wins with 2× works.** Member B alone scores 0.725, up from 0.701 at 1.5× and 0.695 for the
  flip-trained 2× model. Very off-nadir rises from 0.552 and 0.516 to 0.588, so the two gains do add up.
* **Position input helps.** Two more constant planes carry each tile's easting and northing, scaled to the Atlanta
  extent; cannab used tile position too. B + position beats B by 0.012 (different seed, so part of it may be noise).
  This is fair to the challenge: the official test tiles came from the same city and carried the same geolocation.
* **A single model now passes cannab on our test set.** That holds for two of the four.
* **Members were not tuned on test.** Each member's own settings, and the choice of members, came from the tuning
  locations.

**The ensemble.** Three candidates were scored on the tuning locations (`jobs/eval_sn4_ens.py`): the four new members,
plus the 0.701 model, plus the flip-trained 2× model. The four new members alone were best (0.7082 on tuning, vs 0.7080
and 0.7076: the older models add nothing). On test they score **0.743** (0.842 / 0.772 / 0.613), already 0.013 ahead
of cannab.

**The false-positive filter** (`scripts/sn4_fpfilter.py`, run locally on CPU):
* **Rows:** every predicted building from the ensemble, for each of 24 watershed settings. That is 1.76 M rows on the
  tuning tiles.
* **Features:** size, seed size, mean and max building probability, border and contact probability, a contrast ring,
  shape (solidity, elongation, vertices), tile edge, look angle, and tile context.
* **Classifier:** gradient-boosted, predicting whether the building is a true positive. It is cross-validated in 5 folds
  grouped by location.
* **Choice:** per look-angle band, the (watershed setting, score threshold) pair with the best out-of-fold F1.
* **Test:** the classifier, refit on all tuning tiles, filters the test predictions once.
* **Why exact:** watershed instances never overlap, so dropping a prediction cannot create a new match.
* **Result: 0.751** (0.845 / 0.785 / 0.623), +0.008 over the unfiltered ensemble. A threshold on mean building
  probability alone gives +0.003.

**Is it a win? On our test set yes; overall, parity.**
* **The test-set result.** 0.751 is ahead of cannab's 0.730 in every band: +0.024 nadir, +0.019 off-nadir, +0.021
  very off-nadir.
* **The spread from the location draw.** Resampling the 40 test locations (bootstrap, all 27 views of a location
  together) gives a 95 % interval of **0.718–0.782**.
* **The tuning locations.** The same pipeline scores **0.715** there, with the filter's out-of-fold scores, and a 95 %
  interval of 0.696–0.733. Every model in this section scores 0.03–0.05 lower on the tuning locations than on test, so
  the 40 test locations are simply easier than the 48 tuning ones.
* **Pooled over all 88 held-out locations: 0.729,** level with cannab's 0.730.
* **A further caveat.** cannab's number is on the official test set, whose labels were never released, so no split we
  can make is the same test.
* **The honest summary.** A 2026 recipe of four U-Nets plus the winner's tricks reaches the 2019 winner's level. It may
  pass it, but by less than the uncertainty in the comparison.

**What it took beyond the 0.701 model:** 2× upsampling, position input, four members rather than cannab's 32 (4 models × 8 folds), and his false-positive filter. Not copied: his auxiliary
output for occluded buildings. Not tried: using the other 26 views of the same location at test time.

**Engineering:**
* **The bucket mount was the bottleneck.** Reading 25.6 k separate PNGs ran at about 11 files/s, 37 min per training
  job. Packing them once into 34 shards of about 1 GB (`jobs/pack_sn4_images.py`, 12 min on CPU) cut that to under
  2 min.
* **Masks were pre-rendered as well.** At 2× they are 1800 × 1800 px, 79 GB for all tiles uncompressed, which does not
  fit next to the images in a 142 GB job. As PNG-compressed shards they take 0.9 GB (`jobs/pack_sn4_masks.py`).
* **A faster scorer.** The per-building post-processing works on each building's bounding box instead of the whole
  tile (`jobs/sn4_pp.py`). It gives identical polygons 6× faster. That let one 2-hour job score 24 settings for three candidate
  ensembles and six single models on 2,376 tiles.

**Cost of the win attempt: $35.55 of Hugging Face compute.**
* Training the four members: $24.28.
* Scoring: $5.36 (the final ensemble, 1 h 57 min, $4.88; a first check on the 0.701 model, $0.48).
* Data packing: $0.87.
* Smoke tests: $0.04.
* Wasted: $5.00. The four members were first launched without a timeout, and HF Jobs stops jobs at 30 min by default.

### 8c. SpaceNet 6 from SAR: buildings from Capella's airborne radar

SpaceNet 6 (MSAW, Rotterdam, 2020) is a SAR challenge. Its imagery was collected for Capella Space by an airborne
quad-polarisation X-band sensor at 0.5 m, with optical WorldView-2 for training only. **The task is footprints from SAR
alone at test time.** Section 8 used only the optical half. This section runs the same recipe on the radar.
Sections 8c and 8d are told as a separate story map:
[Rootkit29/spacenet-sar-speedrun](https://huggingface.co/spaces/Rootkit29/spacenet-sar-speedrun).

**Data.**
* **Same tiles, same labels, same split as section 8.** The SAR-Intensity tiles share the optical tiles' grid (identical
  transform and no-data mask), so the labels and the leakage-free geographic split carry over unchanged
  (`jobs/prep_sn6_sar.py`).
  * Test: 300 tiles from 61 strips, 9,046 buildings of at least 20 m².
  * Train: 1,172 tiles. Tune: 88 tiles from one 1 km cell, with the 235 training tiles within 50 m of it dropped.
* **Input.** The four polarisations are already in dB. HV and VH are near-identical, so three channels are kept: HH,
  (HV+VH)/2 and VV. Each gets one fixed 1–99 % stretch to 8 bits, then the same resampling to the 0.3 m frame as the
  optical tiles.
* **Metric: the challenge rule, plus ours.** Per-building F1 at IoU ≥ 0.5, pooled over the test tiles. The SN6 rule
  ignores buildings under 20 m² (80 px at 0.5 m) on both sides. **That removes half of Rotterdam's labels** (backyard
  sheds), so section 8's optical 0.436 becomes 0.670 under the challenge rule. Our usual rule is reported alongside.
* **2020 reference.** On the official scoring set the winner (zbigniewwojna) scored 0.424 (P 0.53 / R 0.35), and places
  2–5 scored 0.396–0.400. The organisers' baseline scored 0.243 there (0.21 in the dataset paper, on its own split).
  Source: the winners' repository, `CosmiQ/SpaceNet_SAR_Buildings_Solutions`, performance table. Its labels were never released, so our test
  tiles differ: comparable, not identical.

**Model.** The SN2 recipe (ConvNeXt-B U-Net, body/border/contact, watershed, 20k steps, about 55 min on one A100) in
`jobs/train_sn6_sar.py`, with two SAR-specific choices taken from the 2020 write-ups:
* **Orientation alignment.** Strips were imaged looking north or south (`SAR_orientations.txt`). Tiles from the
  minority direction are rotated 180° before the network and the output is rotated back, so layover always points the
  same way. The overlays confirm this: double-bounce lines sit on north walls in one orientation and south walls in
  the other.
* **Left-right flips only.** The look direction is along the image y axis, so an x mirror keeps it, while vertical
  flips and 90° rotations change it. This is the same lesson as SN4's lean direction (section 8b). The same flips are
  the test-time augmentation.

| SN6 test, 300 tiles | F1, SN6 rule (≥ 20 m²) | P / R | F1, our rule |
|---|---|---|---|
| *Optical, same recipe and split (`sn6opt_20k`)* | *0.689* | *0.75 / 0.64* | *0.459* |
| *Optical generalist from section 8* | *0.670* | *0.75 / 0.61* | *0.438* |
| **SAR, 2-model ensemble + multi-look fusion** | **0.526** | 0.64 / 0.44 | 0.335 |
| SAR, multi-look fusion (1 model) | 0.515 | 0.63 / 0.44 | 0.328 |
| **SAR, single model, single look (`sn6sar_imnet_20k`)** | **0.466** | 0.58 / 0.39 | 0.296 |
| SAR, same, initialised from the optical generalist | 0.455 | 0.57 / 0.38 | 0.288 |
| SAR, no orientation alignment | 0.437 | 0.55 / 0.36 | 0.276 |
| SAR, all flips and rotations (as for optical) | 0.439 | 0.57 / 0.36 | 0.276 |
| SAM 3 "building", zero-shot, optical (2×2 crops) | 0.455 | 0.54 / 0.39 | 0.299 |
| SAM 3 "building", zero-shot, SAR (2×2 crops, best threshold) | 0.061 | 0.09 / 0.05 | 0.038 |
| Optical generalist applied to SAR, zero-shot | 0.001 | 0.15 / 0.00 | 0.001 |
| *2020 winner, official test set* | *0.424* | *0.53 / 0.35* | |
| *2020 organisers' baseline, official test set* | *0.243* | *0.31 / 0.20* | |

Paired bootstrap 95 % intervals for the differences (SN6 rule, resampling whole 1 km test cells, 9 cells;
`results/sn6_sar/paired_bootstrap.json`):

| Comparison | Δ F1 | 95 % CI (cells) | 95 % CI (tiles) |
|---|---|---|---|
| No orientation alignment vs aligned | −0.029 | −0.043 … −0.022 | −0.037 … −0.020 |
| All flips/rotations vs left-right only | −0.027 | −0.042 … −0.011 | −0.037 … −0.017 |
| Optical-pretrained init vs ImageNet | −0.011 | −0.028 … +0.004 | −0.020 … −0.003 |
| Multi-look fusion vs single look | **+0.049** | +0.020 … +0.063 | +0.035 … +0.063 |
| 2-model ensemble + fusion vs 1 model + fusion | +0.011 | −0.002 … +0.029 | +0.004 … +0.017 |

These intervals cover the choice of test ground only. Each row is one training run, and the two 20k ImageNet-init
models differ by about 0.01 at the same settings.

* **The 2026 recipe beats the 2020 winner by a wide margin.** One model on one look scores 0.466 against 0.424 for an
  eight-model ensemble, and 0.526 with fusion. The caveat is the same as for SN4: these are different test tiles. Here
  the margin (+0.05 to +0.10) is larger than the location effect we measured on SN4 (±0.03).
* **SAR is still well behind optical on the same ground: 0.53 vs 0.69.** SAR misses more than half the buildings, and
  recall is the gap, as on SN4 at extreme angles. Under our usual rule, which keeps the backyard sheds, SAR finds
  only 22 % of the buildings.
* **The 2020 SAR lessons hold.**
  * Aligning the look direction is worth +0.03.
  * So is restricting augmentation to the flip that preserves it.
  * Without alignment, the minority orientation drops most (0.405 → 0.366).
* **Optical pretraining no longer helps.** Initialising from our optical generalist instead of ImageNet gives −0.011
  (CI includes 0). In 2020 it took the baseline from 0.135 to 0.21, but that baseline used a much weaker
  encoder (VGG-11). A strong ImageNet-22k ConvNeXt learns SAR directly from 1,172 tiles.
* **Multi-look fusion is the largest single gain (+0.05).** Each SN6 test tile is covered by about 13 other test
  tiles from other strips over the same ground, with independent speckle. The strips register to each other to within
  0.2–0.35 m, measured by phase correlation of the predictions.
  * Each tile's probability map is averaged with its overlapping neighbours, aligned by their UTM bounds, inside its
    own valid footprint. This uses SAR images only, no labels, and the thresholds are re-picked on fused tune maps.
  * Both precision (0.58 → 0.63) and recall (0.39 → 0.44) rise.
  * A first version that also filled each tile's no-data area from its neighbours lost precision: the labels only
    cover each tile's own footprint.
  * The third-place 2020 entry used strip adjacency in a related way.
  * **For Capella and Umbra this is the practical takeaway:** repeat collects of the same site (Umbra's timelapse
    sites, Capella's revisits) should be fused at the prediction level.
* **Zero-shot does not transfer to SAR.**
  * The optical model scores 0.001 on SAR.
  * SAM 3, which matches the 2017 winner's runner-up on optical SN2, scores 0.06 on SAR. On optical SN6 it scores
    0.455, about two-thirds of a trained model.
  * Nothing about building appearance in optical imagery carries over to bright double-bounce lines, layover and
    shadow. **A SAR building model needs SAR labels.** That is what makes BRIGHT (Capella/Umbra SAR with labels) and
    SN6 valuable.
* **Orientation-1 strips score lower for optical too** (0.64 vs 0.74 optical, 0.41 vs 0.53 SAR). Most of that gap is
  the ground those strips cover, not the look direction.
* **The tune cell is hard for SAR** (F1 0.11–0.17 on 88 tiles, against 0.47 on test; optical scores 0.64 there). The
  watershed thresholds it picks are still near-optimal on test. Seven settings checked afterwards on the test maps
  (diagnostic only) all land within 0.011 of the tuned one.

* **Not finished: a 40k-step run.** Training loss was still falling at 20k steps. A 40k-step run was cancelled by the
  platform at step 19,200, without a cancel command from us, so whether longer training helps is open.

Results: `results/sn6_sar/*.json`. **Cost of this section: about $18.6 of Hugging Face compute.**
* 9 A100 training or evaluation jobs: $16.4.
* SAM 3: $0.74.
* SAR prep on CPU: $0.05.
* The cancelled 40k run: about 52 min, ≈ $2.15. It reports no running time, so this is estimated from its logs.

### 8d. From orbit: Capella and Umbra radar over the Las Vegas Strip

Section 8c used airborne SAR. Can the same model map buildings from **spaceborne** SAR, which is what Capella and
Umbra sell? Both release open data under CC BY 4.0.

**The goal is one satellite pass:** one collect in, footprints and heights out. Results that combine several collects
are reported too, but as side results. "Collect" means one satellite pass. "Multilooked" keeps its usual SAR meaning:
averaging within a collect, as in Capella's product (9 looks) or Umbra's (2 azimuth looks).

**Finding data over SpaceNet cities.** We crawled both STAC catalogues: 9,999 Capella items and 1,556 Umbra items
(`results/sar_vegas/collects.json`).
* **Las Vegas has the most.** Umbra keeps a timelapse task over the stadium next to the Las Vegas Strip, with 45
  spotlight collects (VV, 2025-01 to 2025-11, 0.21 m pixels, 26–45 km² each, incidence 31–64°). Capella has one
  terrain-corrected HH spotlight collect (2023-11-19, 0.35 m, 44 km²).
* **The overlap with the WorldView-3 strip is small.** Capella covers 12.7 km² of it; Umbra about 4.6 km². Overture
  covers everything.
* **Other cities.** Umbra's 30 Rotterdam collects image the port, at most 0.8 km² of our SN6 test tiles. Paris,
  Shanghai, Khartoum, Moscow and Rio have 1–8 Capella collects each. Atlanta and the SN5/SN8 cities have none.

**Pipeline** (`jobs/sar_vegas_infer.py`, `jobs/sar_vegas_fuse.py`):
1. **A single-polarisation SN6 model.** It is trained with HH or VV at random, plus ±15° rotation, resolution and
   noise augmentation. On SN6 it scores 0.425 on one strip and 0.483 fused (VV), against 0.466 / 0.515 with
   quad-pol.
2. **Each collect onto one ground grid** (UTM 11N, 0.5 m, area-averaged intensity). The dB values are mapped
   linearly onto SN6's 8-bit scale. Linear and full histogram matching tie in the smoke test (0.31 vs 0.31).
3. **Rotated so the satellite is at the top**, the frame the SN6 model learned. We measured it on SN6: building
   sides facing the sensor are brighter. The smoke test confirms the direction: F1 0.31 against 0.09 for the
   opposite rotation.
4. **Registration.** Umbra's GEC product is ellipsoid-corrected, and the valley rises 576 → 721 m across the
   scenes, so a ground point is displaced toward the satellite by (h − h_ref)·cot θ.
   * Each map is orthorectified with the Copernicus GLO-30 DEM, smoothed to terrain.
   * One constant offset per collect is then fitted against Overture, **only on a 5 km² band that is never
     scored**. Residuals are mostly under 15 m.
   * Capella (terrain-corrected) is fitted to the fused Umbra map, without labels.
   * One collect (2025-10-12, 64° incidence) had no correlation peak and is left out of the zero-shot run. In the
     adapted run it registers, but finds nothing in the test cells.
   * Without registration a single collect scores 0.05–0.09 instead of ~0.31.
5. **Evaluation on held-out ground.** The ground seen by ≥ 90 % of the Umbra collects (17 km²) is cut into
   500 m cells, hashed into test and non-test.
   * Watershed thresholds are picked on non-test cells; every number below is on test cells: 1,341 Overture
     buildings, 604 in residential cells (median footprint < 300 m²) and 737 in large-building cells.
   * Metric: F1 at IoU ≥ 0.5, buildings ≥ 20 m², one-to-one matching against Overture.

**Then adapt it with open labels** (`jobs/train_sar_vegas.py`).
* Non-test cells are split again: 75 % train, 25 % tune (thresholds only).
* The SN6 model is fine-tuned for 8k steps (32 min, $1.34) on 3,598 windows from all collects, labelled with the
  9,844 Overture buildings in train cells.
* The labels are mapped into each collect's own geometry (DEM displacement and registration in reverse). Test and
  tune ground, plus a 50 m buffer, is blanked.

| Test cells (17 km², 1,341 buildings) | SN6 model, zero-shot | Adapted with Overture labels |
|---|---|---|
| Umbra VV, one collect (median of 44–45) | 0.116 | 0.204 |
| Capella HH, one collect | 0.135 | **0.283** |
| Umbra, 16 collects fused | 0.199 | 0.297 |
| Umbra, all collects fused | 0.186 | 0.304 |
| **All Umbra + Capella fused** | 0.193 (P 0.43 / R 0.12) | **0.314** (P 0.60 / R 0.21) |
| … large-building cells | 0.296 | **0.448** |
| … residential cells | 0.043 | 0.125 |
| *Reference: optical (WorldView-3) footprints, region O* | *0.635* | |
| *Capella one collect, same region O* | *0.105* | *0.286* |

Region O is the 7.7 km² of the WorldView-3 strip inside the Capella footprint; it is used for no choice. Overture
there is 2026, Umbra 2025, Capella 2023, WorldView-3 2015, so some disagreement is real change.

![Radar footprints over the averaged Umbra image](results/sar_vegas/vegas_sar_preview.png)

*Adapted radar footprints (orange) over the mean of 45 Umbra collects west of the Strip, with Overture (pink). Apartment
blocks and many commercial buildings are found; the four large warehouses in the middle are missed. This ground may
include cells used for fine-tuning; the scores are from held-out cells only.*

Recall by building size, all collects fused, adapted:

| Footprint | 20–100 m² | 100–300 m² | 300–1,000 m² | 1,000–5,000 m² | > 5,000 m² |
|---|---|---|---|---|---|
| Recall | 0.00 | 0.03 | 0.27 | **0.50** | 0.28 |

By height: buildings under 6 m 0.20, 6–12 m 0.37, 12–30 m 0.31, and above 30 m (the resort towers) **0**.

* **Spaceborne SAR without spaceborne labels barely works.** The SN6 model finds some warehouses and big
  commercial buildings (0.30 in large-building cells, fused) and almost no houses (0.04).
  * The information is there: the mean of 44 collects image shows apartment blocks and small buildings clearly, aligned
    with Overture.
  * But one polarisation, 31–45° incidence and a desert city are too far from airborne quad-pol Rotterdam.
* **An hour of adaptation with open labels from neighbouring ground doubles it.** Fused F1 goes 0.19 → 0.31,
  large buildings 0.30 → 0.45, and a single Capella collect 0.14 → 0.28.
  * On the same ground (region O), one adapted Capella collect scores 0.29 against 0.64 for our optical footprints.
  * It is still far below the airborne result (0.53).
* **Fusing collects helps, but less than on SN6.** One collect to 16 collects raises zero-shot F1 0.12 → 0.20 and adapted
  F1 0.20 → 0.30. Beyond 16 collects it flattens: these collects come from at least six azimuths and 31–64°
  incidence, so layover points in different directions and fusing blurs small buildings.
  * **The best single collect is Capella's:** terrain-corrected, multilooked (ENL 9), 29° incidence. On houses it
    beats all 45 Umbra collects fused (0.25 vs 0.12).
* **Resort towers are never found** (recall 0 above 30 m, both models). Their layover reaches hundreds of metres in
  a different direction for every collect. Footprints of tall buildings from SAR need explicit geometry, not a
  segmentation model.
**Single pass: the best model so far** (`jobs/sar_mv.py train --k_min 1 --k_max 1`,
`results/sar_vegas/single_pass/`). This model sees one collect per sample:
* in the ground frame, turned so its satellite is at the top, with a cot θ channel;
* a footprint head and a height head;
* initialised from the adapted model and trained for 8k steps (31 min) on train cells.

Each of 13 collects (Capella plus two Umbra collects per viewing direction, at low and high incidence) is scored on
its own, on the held-out test cells it covers, with thresholds tuned on the tune cells.

| One collect, F1 vs Overture (median of 13) | All | Houses | Large buildings |
|---|---|---|---|
| Adapted single-look model (above) | 0.230 | 0.114 | 0.319 |
| **Single-pass model** | **0.265** | **0.157** | **0.359** |
| Single-pass model + SpaceNet 6 LiDAR-height batches (30 %) | 0.242 | 0.145 | 0.361 |
| Multi-collect model (below), given one collect | 0.210 | 0.127 | 0.282 |

| Collect | Sat. azimuth / incidence | Adapted | Single-pass model (houses) | Height error: mean (median-guess baseline), corr. |
|---|---|---|---|---|
| **Capella HH, 2023-11-19** (own footprint, 12.9 km²) | 336° / 29° | 0.330 | **0.372** (0.353) | 1.9 m (2.2 m), 0.59 |
| Umbra 2025-02-03 | 258° / 45° | 0.321 | 0.333 (0.207) | 1.8 m (2.3 m), 0.63 |
| Umbra 2025-10-24 | 100° / 38° | 0.308 | 0.334 (0.238) | 2.1 m (2.6 m), 0.55 |
| Umbra 2025-09-01 | 101° / 37° | 0.275 | 0.329 (0.218) | 1.8 m (2.3 m), 0.64 |
| Umbra 2025-02-07 | 77° / 45° | 0.289 | 0.324 (0.204) | 1.8 m (2.3 m), 0.62 |
| Umbra 2025-05-02 | 77° / 34° | 0.227 | 0.283 (0.184) | 1.7 m (2.2 m), 0.61 |
| Umbra 2025-03-04 | 86° / 44° | 0.204 | 0.265 (0.107) | 1.4 m (2.0 m), 0.74 |
| Umbra 2025-05-22 | 91° / 32° | 0.183 | 0.255 (0.155) | 1.6 m (2.1 m), 0.54 |
| Umbra 2025-05-25 | 249° / 31° | 0.203 | 0.251 (0.157) | 1.7 m (2.4 m), 0.59 |
| Umbra 2025-07-24 | 296° / 39° | 0.238 | 0.225 (0.099) | 1.7 m (2.3 m), 0.66 |
| Umbra 2025-10-19 | 298° / 43° | 0.230 | 0.221 (0.087) | 1.9 m (2.3 m), 0.59 |
| Umbra 2025-11-09 | 237° / 43° | 0.156 | 0.180 (0.063) | 2.0 m (2.7 m), 0.59 |
| Umbra 2025-11-05 | 128° / 40° | 0.100 | 0.097 (0.004) | 2.3 m (2.5 m), 0.55 |

* **The single-pass model wins on 10 of 13 collects:** median 0.23 → 0.27, houses 0.11 → 0.16. It works in the ground
  frame with the incidence as input and is trained per collect.
* **The best single pass is Capella's: F1 0.37, houses 0.35** (P 0.42 / R 0.33). It is terrain-corrected and
  already multilooked (9 looks) on board, so it is the cleanest single image.
* **The median single pass finds about a third of what optical finds:** recall 0.21 (precision 0.36) against 0.58 for
  the optical footprints.
* **Viewing geometry matters as much as the model.**
  * Umbra collects viewed from the east (satellite at 77–101°) reach 0.26–0.33.
  * West-north-west (~297°) reaches 0.22; the November 2025 collects at 128° and 237° reach only 0.10–0.18.
  * In three of the four direction pairs, the steeper collect (44–45°) beats the shallower one (31–34°): less layover.
* **Heights from one pass:** 1.4–2.3 m mean error on matched buildings, against 2.0–2.7 m for always guessing the
  median; correlation about 0.6. Useful but rough, and tower heights are still missing.
* **What does not help a single pass:**
  * training on many collects at once (0.21 when given one);
  * SpaceNet 6 LiDAR-height batches (0.24).
* **Caveats.**
  * The adapted column comes from the earlier fusion-job harness: thresholds pooled over collects, no 10 m inset
    from the image edge.
  * The gain is consistent across collects, but differences of a few hundredths are within noise.
  * Each model is a single training run.
* **Cost: $7.34** (two trainings, three per-collect evaluations).

**Why houses fail: not layover** (`scripts/sar_house_diagnostic.py`, `results/sar_vegas/house_diagnostic.json`).
The sample is 413 houses (< 300 m², median 207 m² and 3.6 m tall) in the held-out residential test cells.

* **Layover is small and already handled.** A 3.6 m roof leans only 4–5 m toward the satellite at Umbra's 38–41°.
  The houses the model finds sit on their footprints:

  | Single collect (adapted) | Houses found (IoU ≥ 0.1) | IoU ≥ 0.5 | Offset toward satellite | Roof layover expected |
  |---|---|---|---|---|
  | Capella, 29° | 74 | 30 | −0.5 m | 10.3 m |
  | Umbra, 38° | 133 | 39 | +2.3 m | 5.3 m |
  | Umbra, 41° | 128 | 24 | +0.2 m | 4.3 m |

  * The model learned on SpaceNet 6 to draw the wall base, not the leaning roof.
  * House F1 barely depends on incidence: 0.08 at 30–36°, 0.11–0.12 at 36–46°.
* **Most houses are never detected in a single collect:** only 20–30 % get any prediction.
* **Averaging across look directions erases houses.** A house's bright edges come from a different side in each
  direction. In the mean of 45 collects they nearly vanish, while big flat roofs survive (image below). That is why fusion
  helps large buildings far more than houses.
* **Fused predictions merge neighbours.**
  * The fused map puts probability > 0.5 within 15 m of 76 % of houses.
  * But the polygons drawn from it cover 2.2 houses each (median 877 m²).
  * Only 2 % of houses match at IoU ≥ 0.5 (23 % at ≥ 0.1, 39 % any overlap). Large buildings match at 50 %.

![Houses in one Capella collect, one Umbra collect, the mean of 45 collects and the fused probability](results/sar_vegas/houses_closeup.jpg)

*52 houses east of the Strip (200 m), Overture outlines in pink. Clockwise from top left: one Capella collect, one Umbra
collect, the fused building probability, and the mean of 45 collects. Each house is a clear bright roof in a single collect and
almost gone in the mean; the probability is centred on houses but runs together along each row.*

**Side result: combining collects** (`jobs/sar_mv.py`, results in `results/sar_vegas/multiview/`). This is not the
single-pass goal, but it shows what combining collects is worth.
Layover follows a known rule: a return from height h appears h·cot θ toward the satellite. So the next model keeps
each collect separate and tests height hypotheses, as multi-view stereo does:

1. **Each collect is its own layer.** It is rotated so its satellite is at the top (the frame the SN6 encoder was trained
   in), with a fourth input plane cot θ (metres of layover per metre of height). A shared ConvNeXt-B encoder,
   initialised from the adapted model, encodes it, and the features are rotated back to the ground frame.
2. **Plane sweep over heights** (0, 3, 6, 10, 15, 25, 40 m). Each collect's features are sampled h·cot θ toward its
   satellite, and the collects are compared. The per-pixel spread across collects is the cost, and a softmax over heights
   weights the per-height means. Where the collects agree, the scatterer's height is right: roof returns line up instead
   of cancelling.
3. **Decoding in the ground frame** gives footprints (body / border / contact, watershed) plus a height head
   supervised with Overture heights. Footprint plus height is an LoD1 block model.
4. **A control with the sweep off** (plain masked mean over collects) separates the geometry from multi-collect learning.

The geometry (rotations, layover shifts, azimuth updates under flips and 90° rotations) is unit-tested.
Training uses the same train / tune / test cells as above, so the result compares directly with 0.31 (houses 0.12).

A third, **combined** run added the literature ideas below:
* height hypotheses per level, reaching 240 m at stride 32;
* a 192 m context;
* a learnable sweep sharpness (50× learning rate);
* 30 % of batches from SpaceNet 6's overlapping airborne strips with LiDAR roof heights (8,154 buildings);
* collects orthorectified with a bare-earth terrain model (Copernicus DSM, 350 m grey opening) and re-registered on the
  registration band.

All runs: 6–7k steps, 31–79 min on one A100.

| Test cells, all collects, F1 vs Overture | F1 (P / R) | Houses | Large buildings | Height of matched buildings: mean / median error (median-guess baseline), corr. |
|---|---|---|---|---|---|
| Before: probability average of single collects (adapted) | 0.314 (0.60 / 0.21) | 0.125 | 0.448 | — |
| **Multi-collect, per-collect rotation, feature mean (control)** | **0.398** (0.55 / 0.31) | **0.325** | 0.454 | 1.9 / 0.8 m (2.8 m), 0.57 |
| … plus height sweep, fixed sharpness | 0.362 (0.54 / 0.27) | 0.233 | 0.460 | 1.6 / 0.7 m (2.5 m), 0.66 |
| … plus everything (combined run) | 0.315 (0.50 / 0.23) | 0.124 | 0.448 | 2.2 / 1.1 m (2.7 m), 0.65 |

| Same models, collect subsets | All 45 + Capella | Viewed from the east only (24 collects) | Viewed from the west only (18 collects) |
|---|---|---|---|
| Control | 0.398 (houses 0.325) | 0.351 (0.247) | 0.342 (0.274) |
| Sweep, fixed sharpness | 0.362 (0.233) | 0.306 (0.143) | 0.296 (0.179) |
| Combined | 0.315 (0.124) | 0.304 (0.132) | 0.283 (0.163) |

* **Keeping collects separate is the big win.** Fused F1 goes 0.31 → 0.40, and houses almost triple (0.12 → 0.33). The
  control keeps each collect as its own layer, turns it satellite-up and averages encoder features, not
  probabilities. This confirms the deep dive: averaging collects from different directions in pixel space cancels houses.
* **The explicit layover sweep did not help footprints.**
  * Houses drop to 0.23; large buildings are unchanged.
  * Height agreement improves a little: correlation 0.66 vs 0.57, error relative to the median-guess baseline about
    the same.
  * Given its own learning rate, the sweep sharpness fell from 4 to 0.7–1.4. The model chose a soft blend across
    height hypotheses, which smears small buildings.
* **The combined run was the worst** (0.315, houses 0.12). It changed five things at once, so the drop cannot be pinned
  on any one; the next step is single-change ablations from the control.
* **Both viewing directions matter.** East-only (24 collects, 32–45° incidence) and west-only (18 collects) each reach about 0.35;
  together they reach 0.40, and houses rise from 0.25 / 0.27 to 0.33.
* **Heights: the control is within 0.8 m median (1.9 m mean)** on matched buildings, against 2.8 m for always guessing
  the median. These are mostly low buildings: towers still never match, so no tower heights.
* **Caveats.**
  * Single training runs; the run-to-run spread is probably ±0.02–0.03.
  * Height is scored only on matched buildings, so each model's height set differs.
  * The combined run used re-registered collects, so its test count is 1,342 instead of 1,341.
* **Cost: $10.61** for 10 jobs (export, three trainings, evaluations).

**Related work: is this new?** The ingredients are known; we found no work that combines them. This is from about ten
English-language searches, so related work may exist, for example in Chinese multi-aspect / microwave-vision 3D
research (the SARMV3D dataset).

| Work | What it does | How it relates |
|---|---|---|
| Recla & Schmitt, [ISPRS Annals 2024](https://isprs-annals.copernicus.org/articles/X-2-2024/193/2024/isprs-annals-X-2-2024-193-2024.pdf) | Two TerraSAR-X spotlight images from opposite orbits, geocoded onto a bare-earth DTM, two encoder heads, concatenated, nDSM out. Height MAE 3.5 m vs 4.4 m single-look (Berlin); averaging single-look predictions does not help (4.5 m). States no prior end-to-end DL method for multi-aspect SAR height. | Same ground-frame idea; exactly two looks, geometry learned implicitly. |
| SARFormer, Prexl, Recla & Schmitt, [arXiv 2504.08441](https://arxiv.org/pdf/2504.08441) | ViT over 1–3 views; per-view embedding of (cos az, sin az, 1/tan θ, mode). Footprint mIoU 0.67 → 0.74 from one to two views, no gain from a third; height MAE 5.2 → 4.4 m; up to 17 % lower RMSE; self-supervised pretraining helps. | Closest to "tell the model each layer's look angle". Geometry is a hint, not a constraint. Their plateau at three views matches ours at ~16. |
| Sun et al., [DLR 2022](https://arxiv.org/pdf/2111.09460); Memar et al., [2025](https://arxiv.org/pdf/2507.08096) | Single-image height from layover length given a GIS footprint (bounding-box regression). | A route to tower heights here, since Overture gives footprints. |
| SatMVS, [Gao et al. 2021](https://ar5iv.labs.arxiv.org/html/2109.11121); plane-sweep MVS [survey](https://arxiv.org/pdf/2106.15328) | Optical satellite multi-view stereo: warp views onto world-frame height planes, score agreement, coarse-to-fine. | Our sweep is the radar analogue: the warp is a shift of h·cot θ toward each satellite. |
| StereoSAR4DSM ([DLR](https://elib.dlr.de/223431/4/Deep_Learning_for_Radargrammetric_DSM_Generation_A_StereoSAR_Dataset_and_Multi-Scale_Fusion_Network.pdf)); RoMa for airborne SAR ([2025](https://arxiv.org/html/2505.20876v2)) | Learned SAR stereo matching (radargrammetry) for DSMs. | Same goal, image pairs. |
| Thiele, Soergel et al. ([thesis 2013](https://www.pf.bgu.tum.de/pub/2013/thiele_phd13_dis.pdf), [CMRT09](https://www.pf.bgu.tum.de/isprs/cmrt09/pub/CMRT09_Wegner_et_al.pdf)) | Classical multi-aspect (In)SAR: per-collect bright lines and corners, fused in ground coordinates. | Same "fuse after, per collect" intuition, without learning. |
| [SAR-NeRF](https://arxiv.org/html/2307.05087v1), [Radar Fields](https://ar5iv.labs.arxiv.org/html/2312.12961), [inverse rendering 2025](https://arxiv.org/pdf/2502.10492) | Differentiable SAR rendering fitted to many views. | Physics-based alternative; not yet shown on large real urban stacks. |
| TomoSAR + DL ([2026](https://arxiv.org/html/2601.00658v1)) | Height from coherent complex stacks with baselines. | Needs SLC stacks; Umbra's open SICD data might partly allow it. |

**What looks new in ours:**
* an explicit layover plane sweep inside the learned feature space;
* any number of collects (tens, from six or more azimuths), fused in an order-independent way;
* per-collect rotation to the satellite-at-top frame, so the SN6-trained encoder can be reused;
* open commercial spotlight data with open map labels (Overture) instead of LiDAR.

The sweep mirrors classical multi-image radargrammetry, which also tests height hypotheses across images; what is
new is doing it on learned features for many collects.

**Worth adopting next, from the same literature:**
* report same-side pairs at different incidence (parallax h·(cot θ₁ − cot θ₂) without opposite-side occlusion; the
  Umbra collects viewed from the east span 32–45°);
* a coarse-to-fine sweep, as in SatMVS, to reach 100–200 m towers;
* a footprint-conditioned height head for tall buildings (Sun et al.);
* height pretraining on SN6's LiDAR building heights;
* self-supervised pretraining on the ~11k unlabelled Capella / Umbra items;
* a bare-earth DTM (FABDEM, non-commercial licence) instead of the smoothed Copernicus surface model.

* **Product: footprints with heights from one pass** (`jobs/sar_mv.py product`, scored by
  `scripts/sar_single_pass_overlap.py`, results in `results/sar_vegas/single_pass_products.json`). The single-pass
  model runs over a whole collect, with the post-processing tuned for that collect. Each footprint gets the median
  of the height map inside it. Two passes are published next to the optical footprints in
  [Rootkit29/vegas-wv3-building-footprints](https://huggingface.co/datasets/Rootkit29/vegas-wv3-building-footprints)
  (config `sar`, `data/sar/`). They replace the earlier product fused over all collects.

  | Pass | Footprints (25 km²) | F1 vs Overture, held-out cells (P / R) | Height error, matched (constant guess) |
  |---|---|---|---|
  | Capella 2023-11-19, HH, 29°, satellite at 336° | 3,302 | **0.360** (0.42 / 0.31) | 1.86 m (2.26 m), n = 613 |
  | Umbra-10 2025-10-24, VV, 38°, satellite at 100° | 1,829 | **0.345** (0.46 / 0.27) | 1.80 m (2.22 m), n = 441 |
  | Same Umbra pass, SpaceNet 6 model as is | 1,765 | 0.246 (0.34 / 0.19) | – |

  * **Against optical on the same ground:** where Capella's pass overlaps the WorldView-3 strip, on held-out cells
    only (624 Overture buildings), Capella scores 0.338 and the WorldView-3 footprints 0.686. One radar pass gives
    about half of what one optical image gives. (The earlier figure, 0.29 vs 0.64, used the adapted single-look
    model and all of region O.)
  * The product's F1 is within 0.012 of the per-collect evaluation (0.372 and 0.334). The product polygonizes with
    1 km tiles and a 300 m margin (the evaluation used 500 m / 50 m). Merged blobs over the resorts are wider than
    50 m and were cut at tile seams.
  * It is still a demonstration, not a map: towers are never found and recall is about 0.3.

**Cost: $15.11 of Hugging Face compute.**
* SN6 single-polarisation model: $4.45.
* Inference on 46 collects, zero-shot and adapted: $7.50.
* Fusion and evaluation: $1.82.
* Adaptation: $1.34.

Results: `results/sar_vegas/`.

### 9. Open building datasets (Overture Maps) and the full image strips

Overture Maps' building layer (release 2026-11-18) merges OpenStreetMap, Microsoft ML Buildings, Google Open Buildings
and others, and tags each footprint with its source. Two questions:
1. How well does it match SpaceNet's labels?
2. Can it serve as the reference for checking our model on the **full WorldView-3 strips** the SpaceNet chips were
   cut from, i.e. ground no SpaceNet label covers?

The query is DuckDB over Overture's public GeoParquet, filtered by bounding box. Scoring uses the same metric as
everywhere else: each Overture polygon is projected into the tile's pixel grid and clipped like the SpaceNet labels
(`scripts/overture_eval.py`).

**Overture against SpaceNet's labels on our val tiles:**

| City | Overture F1 (P / R) | Best shift ≤ 3 m | Main sources in the area |
|---|---|---|---|
| Vegas | **0.801** (0.85 / 0.76) | 0.801 (no shift) | OpenStreetMap 84 k, Microsoft ML 74 k |
| Paris | 0.192 (0.15 / 0.28) | 0.290 | OpenStreetMap 76 k |
| Shanghai | 0.098 (0.11 / 0.09) | 0.183 | China building dataset (Zenodo 8174931) 89 k |
| Khartoum | 0.098 (0.07 / 0.19) | 0.134 | OpenStreetMap 385 k, Google 88 k, Microsoft 19 k |

![SpaceNet labels vs Overture](results/overture/overlay_gt_vs_overture.jpg)

* **Vegas: Overture is essentially another label set for the same buildings.** Microsoft and OpenStreetMap are both about
  85 % precise against SpaceNet, below our model (0.892) and close to SAM 3 (0.810).
* **Elsewhere the mismatch is labelling convention, not missing buildings** (see the overlay):
  * **Paris:** outlines are shifted a few metres, because Overture traces footprints while the 2016 off-nadir image
    shows rooftops.
  * **Shanghai:** the dataset outlines whole terraces as one polygon; SpaceNet outlines each house.
  * **Khartoum:** OSM mostly maps walled compounds, not the buildings inside them.
  * Ten years of construction and demolition since the 2015–16 imagery add to all of this.
* **Pixel-level F1 is fairer to a different convention.** It asks whether the same ground is marked as built. Overture
  vs SpaceNet scores 0.81 / 0.54 / 0.53 / 0.54 by pixel.

**The full strips.** The four strips are 15–60 km long, and the SpaceNet chips are pixel-identical crops of them
(verified), so the model and preprocessing apply unchanged. `jobs/strip_eval.py`:
* builds each city's mosaic from its strip files;
* drops every 650 px window within ~100 m of any SpaceNet chip, train or official test;
* samples 400 windows per city, 15 km² each, 61 km² in total;
* runs the 0.755 ConvNeXt-B model with its original post-processing.

The predictions are then scored against Overture (`scripts/strip_vs_overture.py`). The validation tiles serve as
calibration, because there all three label sets exist.

| City | Model vs SpaceNet labels, val (object / pixel F1) | Model vs Overture, val | **Model vs Overture, unseen strip windows** |
|---|---|---|---|
| Vegas | 0.892 / 0.922 | 0.832 / 0.823 | **0.790 / 0.824** |
| Paris | 0.807 / 0.861 | 0.181 / 0.548 | 0.176 / 0.689 |
| Shanghai | 0.709 / 0.885 | 0.093 / 0.529 | 0.056 / 0.496 |
| Khartoum | 0.611 / 0.863 | 0.100 / 0.567 | 0.049 / 0.552 |

* **Vegas, the one city where Overture is a valid reference: the model holds up across the strip.**
  * Pixel agreement is identical (0.823 on val, 0.824 on the strips).
  * Object agreement drops by 0.04 (0.832 → 0.790).
  * Read against the calibration, the model's object F1 on unseen parts of the strip is probably around 0.85, against
    0.892 on val. This is an inference, not a measurement.
* **Other cities: no sign of degradation at pixel level** (Paris higher, Shanghai −0.03, Khartoum −0.02).
  * Object-level agreement with Overture is not meaningful there because of the convention mismatch.
* **Building density on the strips**, model vs Overture per km²:

  | City | Model | Overture |
  |---|---|---|
  | Vegas | 568 | 509 |
  | Paris | 276 | 546 |
  | Shanghai | 308 | 219 |
  | Khartoum | 928 | 2005 |

  Paris's higher Overture count reflects its finer cadastral splitting, and Khartoum's reflects compound plots plus
  machine-learned footprints.
* **Caveat:** Overture's completeness also varies across a strip (OSM mapping effort, ML coverage and recency), so part
  of any change in agreement comes from the reference rather than the model.
* **Cost:** the strip inference is one A10G job, about 45 min (~$0.75). The Overture queries take seconds each, from a
  public bucket.

Results are in `results/overture/`. The strip predictions themselves are in the private bucket (`strip_eval/`).

### 10. Product: building footprints for the entire Vegas strip (cloud-native GeoParquet)

The validated model was run over the **whole Vegas WorldView-3 strip**: about 14 × 16 km of 0.3 m imagery, read
straight from SpaceNet's public COGs. The output is **157,339 buildings in one 30 MB GeoParquet 1.1 file**, published
as a public Hugging Face dataset:
[`Rootkit29/vegas-wv3-building-footprints`](https://huggingface.co/datasets/Rootkit29/vegas-wv3-building-footprints).

![Vegas strip footprints](results/footprints/vegas_strip_preview.png)

* **Seamless.** 1,300 px windows on an 1,100 px core grid. Each building is kept only by the window whose core
  contains its centroid, and 417 near-duplicates at core boundaries are removed. No pair of footprints overlaps by more
  than half.
* **Schema.** `id`, `geometry` (EPSG:4326), a GeoParquet 1.1 `bbox` covering column, `area_m2` (UTM 11N),
  `confidence`, `spacenet_split` (train / val / test_public / outside), `acquired`, `source_image` and `model`.
* **Layout.** Rows are Hilbert-sorted into 8 row groups (zstd). Remote bounding-box queries need only range requests:
  * DuckDB: 919 buildings in 1.8 s;
  * GeoPandas `read_parquet(..., bbox=...)`: 1.1 s.
* **QA** (`scripts/footprints_qa.py`, `results/footprints/aoi_2_vegas_qa.json`):

  | Check | Object F1 | Pixel F1 |
  |---|---|---|
  | vs SpaceNet labels on the 386 held-out val chips | **0.897** | 0.912 |
  | vs Overture inside SpaceNet chips | 0.829 | 0.841 |
  | vs Overture outside SpaceNet chips (39,595 buildings) | **0.825** | 0.839 |

  * Strip-wide tiling loses nothing against the per-chip result (0.892).
  * Agreement with an independent reference is the same on ground SpaceNet never labelled.
* **Time and cost.**
  * Compute: one `a10g-large` job, 2,492 windows, **30 min wall clock (35 min billed), $0.87**. Including a 4-minute
    test run, compute was **$0.97**.
  * End to end, from request to published dataset: about 50 min and about **$4**, of which about $3 was the Claude
    agent.
* **Code:** `jobs/strip_footprints.py`. Change `--aoi` to run the other cities; their strips are 2–4× larger.

### 11. Story map

[`story/index.html`](story/index.html) is an interactive, scroll-driven telling of this whole project.
* **Public:** the Hugging Face Space **<https://huggingface.co/spaces/Rootkit29/spacenet-speedrun>** (static), built by
  `scripts/build_space.py`. Page, deck.gl, imagery and vector chunks are all self-hosted in the Space; large files are
  served from Hugging Face's CDN with open CORS.
* **Scrolling chapters** move a deck.gl (WebGL) map of the Vegas strip and switch its layers.
* **Streamed layers:**
  * the WorldView-3 imagery, as a 4.8 m overview, 185 tiles at 1.2 m, and 0.3 m insets;
  * the model's 157k footprints, SpaceNet's 110k labels, 148k Overture buildings and the 5k chip grid.
* **Streaming is by viewport.** Every layer is served as a static file next to the page, and a layer loads only for
  the area in view. Vector layers are cut into 4 × 4 spatial chunks of quantised, gzipped binary.
* **Explore mode:** toggle layers, colour footprints by confidence or SpaceNet coverage, and hover any building.
* **Rebuild:** `python scripts/build_story_assets.py data/story_assets` regenerates all assets from the public
  SpaceNet strip and this repo's outputs, about 61 MB in 240 files.
* **Radar has its own story map:** **<https://huggingface.co/spaces/Rootkit29/spacenet-sar-speedrun>** (also a
  claude.ai artifact: <https://claude.ai/artifact/9bwH6XPcmSEr7VNbPrTwEW>, built with `--txt_chunks`)
  ([`sar_story/index.html`](sar_story/index.html), sections 8c–8d).
  * It covers one Umbra pass (2025-10-24) and the Capella pass, with the WorldView-3 tiles where they overlap. The
    45-pass mean is kept as an illustration only.
  * Footprint layers, each from one pass: the single-pass model on the Umbra pass (1,829) and on the Capella pass
    (3,302), each with heights, and the SpaceNet 6 model as is on the same Umbra pass (1,765). Also Overture (27k)
    and the optical footprints (8.9k).
  * Eleven chapters, from "what radar sees" through why houses fail and related work to the comparison with optical.
  * `scripts/build_sar_space.py` builds and uploads it from the single-pass products (`jobs/sar_mv.py product`) and
    `jobs/sar_vegas_fuse.py`'s imagery (28 MB).

### 12. Cross-check: GEO-Bench-2

[GEO-Bench-2](https://huggingface.co/spaces/aialliance/GEO-Bench-2-Leaderboard) benchmarks 18 backbones on 19 Earth
observation tasks, with 5–15 seeds each. Two of the tasks are SpaceNet 2 and SpaceNet 7, scored as semantic
segmentation:
* mIoU over building/background pixels;
* U-Net decoder, full fine-tuning;
* the benchmark's own splits and preprocessing.

Summary: `results/geobench2/summary.json`.

| Backbone (full fine-tune, U-Net) | SpaceNet 2 mIoU | SpaceNet 7 mIoU | Mean rank, all 19 tasks |
|---|---|---|---|
| DINOv3 ConvNeXt-L | **0.883** | 0.622 | 5.8 |
| ImageNet-22k ConvNeXt-XL | 0.879 | 0.619 | **4.8** |
| ImageNet-22k ConvNeXt-L | 0.877 | 0.608 | 6.0 |
| Prithvi-EO-2.0 600M | 0.875 | 0.617 | 8.7 |
| DINOv3 ViT-L/16 (web) | 0.874 | 0.613 | 6.6 |
| Clay v1 base | 0.870 | **0.633** | 7.4 |
| TerraMind v1 large | 0.869 | 0.583 | 7.8 |
| ResNet-50 (ImageNet) | 0.865 | 0.594 | 12.2 |

* **It independently backs our encoder finding.** ImageNet-22k ConvNeXts are at or near the top on SpaceNet 2 and best
  on average across all 19 tasks. No remote-sensing foundation model (Prithvi, TerraMind, Clay, Satlas, DOFA, SSL4EO)
  beats them on SpaceNet 2. Our own test found the same: a satellite-pretrained DINOv3 ViT-L scored 0.716 F1 against
  ConvNeXt-B's 0.755.
* **Pixel mIoU hides what the SpaceNet metric shows.**
  * On GEO-Bench-2, the 8 backbones above span only 0.018 mIoU on SpaceNet 2.
  * On the per-building F1 metric, our ConvNeXt-B vs DINOv3 ViT-L gap is 0.04, and 2017-vs-2026 is 0.06.
  * Separating touching buildings and matching each at IoU ≥ 0.5 is far more discriminating than labelling pixels.
* **For scale:** our ConvNeXt-B scores **0.896 pixel mIoU** (building IoU 0.823) on our SN2 validation split, using
  the body channel thresholded at 0.5 (`results/supervised/convnextb_pixel_miou.json`). That is above every
  GEO-Bench-2 entry. The splits, bands and tiling differ, so it is indicative only.
* **Frozen encoders cost 0.01–0.05 mIoU on SpaceNet 2.** Full fine-tuning, as we do, is the right default.

## What it took to win in 2017 vs. now

XD_XD's 2017 winning recipe had four parts:
* a separate U-Net set per city, trained from scratch;
* 8-band multispectral input;
* OpenStreetMap layers (buildings, roads, land use, water) rasterised as extra input channels;
* a three-model ensemble with per-city minimum-area tuning.

In 2026 none of those extras is needed:
* **One model handles all four cities**, with RGB input, no OSM, no ensemble and about an hour of training.
* **The gain comes from two things:**
  * an ImageNet-21k/22k-pretrained encoder;
  * a body/border/contact output with watershed instance separation, which splits touching buildings.
* **The ablations rule out the other explanations.** Multispectral bands add nothing, post-processing adds +0.005, and a
  bigger satellite-pretrained ViT is worse.
* **Zero-shot now reaches 2017's 2nd place.** SAM 3 needs only a text prompt.

## Repository layout

```
sn2/metric.py              SpaceNet F1 scorer (+ CSV IO)
sn2/vlm.py                 HF router client, prompts, box/polygon parsing
scripts/prepare_dataset.py S3 → 8-bit PS-RGB PNG tiles, labels, splits (train/val/eval_small), per-city stretch
scripts/make_shards.py     per-city uint8 .npy shards for fast loading in Jobs
scripts/eval_vlm.py        zero-shot VLM benchmark (cached raw responses in results/raw/)
scripts/export_prompts.py  VLM boxes → SAM box prompts
scripts/make_figure.py     qualitative figure; scripts/overlay.py: prediction overlays
scripts/prepare_xds.py     other SpaceNet building datasets → 0.3 m RGB sub-tiles, labels, location-held-out splits
scripts/check_leakage.py   geographic train/test overlap audit (SN6, SN8)
scripts/pp_search.py       post-processing search on saved val probabilities (2-fold CV)
scripts/band_ablation.py   scores the multispectral runs, paired bootstrap CIs
scripts/overture_eval.py   Overture Maps buildings vs SpaceNet labels on val (per source, best-shift search)
scripts/strip_vs_overture.py  model vs Overture on full-strip windows, calibrated on val (object + pixel F1)
jobs/strip_eval.py         HF Jobs (GPU): model inference on the full WorldView-3 strips, away from all SpaceNet chips
jobs/strip_footprints.py   HF Jobs (GPU): seamless footprints for a whole strip -> GeoParquet 1.1 (Hilbert-sorted, bbox covering)
scripts/plot_learning_curve.py label-budget learning curve figure + summary
scripts/build_story_assets.py  imagery pyramid + chunked vector layers for the story map (story/index.html)
scripts/footprints_qa.py   QA of a strip footprint product (vs SpaceNet val labels, vs Overture, duplicates)
scripts/session_costs.py   Claude + Hugging Face cost from the transcript and job records → results/costs.json
scripts/export_trace.py    scrubbed session transcript → trace/
jobs/sam_eval.py           HF Jobs (GPU): SAM 2.1 automatic / SigLIP2-filtered / box-prompted
jobs/sam3_eval.py          HF Jobs (GPU): SAM 3 text-prompted segmentation
jobs/train_seg.py          HF Jobs (GPU): supervised U-Net training, tuned watershed, val scoring
                             --extra sn4,sn6,sn8 (generalist), --bands 4,2,1,6 (multispectral), --pp (fixed thresholds)
jobs/transfer_eval.py      HF Jobs (GPU): cross-dataset scoring per angle band / region
jobs/train_sn4.py          HF Jobs (GPU): SN4 model with look-angle input, scale, per-band tuning, ensembles (8b)
jobs/prep_sn4_full.py      HF Jobs (CPU): all 27 SN4 collects at native 0.5 m, location-held-out (for 8b)
jobs/prep_ms.py            HF Jobs (CPU): 8-band PS-MS → uint8 shards aligned with the RGB shards
jobs/prep_sn6_sar.py       HF Jobs (CPU): SN6 SAR-Intensity (HH, HV/VH, VV) for our SN6 split, fixed dB stretch (8c)
jobs/train_sn6_sar.py      HF Jobs (GPU): SN6 from SAR (or optical) with orientation alignment, look-direction-safe
                             flips, --fuse multi-look fusion, --ensemble (8c)
jobs/sam3_sn6.py           HF Jobs (GPU): zero-shot SAM 3 on SN6 SAR and optical (8c)
jobs/sar_vegas_infer.py    HF Jobs (GPU): Capella/Umbra collect -> ground grid, SN6 dB scale, satellite-up rotation, model (8d)
jobs/sar_vegas_fuse.py     HF Jobs (CPU): DEM orthorectification, registration, fusion, test-cell scoring, GeoParquet (8d)
jobs/train_sar_vegas.py    HF Jobs (GPU): adapt the SAR model with Overture labels on train cells only (8d)
jobs/sar_mv.py             HF Jobs: geometry-aware multi-look model (per-look rotation, layover plane sweep, height head)
scripts/sar_single_pass_overlap.py  scores the single-pass products and the optical footprints on held-out cells
scripts/build_sar_space.py the radar story Space (sar_story/index.html + imagery pyramids and footprint chunks)
scripts/build_sar_story_assets.py  helpers for it (WebP pyramids, binary vector chunks)
sar_story/index.html       the radar story map page
jobs/xdxd/                 XD_XD 2017 reproduction: Keras-1 → PyTorch shim, data staging, 2017 OSM rebuild, run script
trace/                     the Claude Code session that built this repo (readable TRACE.md + full transcript)
results/                   JSON results per section (vlm_*, sam/, sam3/, supervised/, transfer/, xdxd/), raw VLM outputs
```

Data and job outputs live on the Hub (private):
* **Dataset** `Rootkit29/spacenet2-speedrun`: tiles, labels, splits, RGB shards, other-dataset tiles and code.
* **Bucket** `Rootkit29/sn2-runs`: checkpoints, val probabilities and predictions, multispectral shards, XD_XD outputs
  and the rebuilt 2017 OSM layers.

Jobs mount both as volumes, so no token is needed inside a job. Typical commands:

```bash
M="-v hf://datasets/Rootkit29/spacenet2-speedrun:/sn2 -v hf://buckets/Rootkit29/sn2-runs:/out"
ENC=tu-convnext_base.fb_in22k_ft_in1k
# supervised RGB model (0.755)
hf jobs uv run --flavor a100-large --timeout 3h -d $M jobs/train_seg.py --run convnextb_unet_20k \
  --encoder $ENC --steps 20000 --bs 12 --crop 512 --lr 2e-4
# generalist (SN2 + SN4/SN6/SN8); no-SN2 model: --extra_frac 1.0 --pp '{"t_mask":0.3,"t_seed":0.8,"min_seed":30}'
hf jobs uv run --flavor a100-large --timeout 3h -d $M jobs/train_seg.py --run generalist_geo_convnextb_20k \
  --encoder $ENC --steps 20000 --bs 12 --crop 512 --lr 2e-4 --extra sn4,sn6,sn8 --extra_frac 0.6
# multispectral: build shards once, then pick bands (RGB first)
hf jobs uv run --flavor cpu-performance --timeout 90m -d $M jobs/prep_ms.py
hf jobs uv run --flavor a100-large --timeout 2h -d $M jobs/train_seg.py --run ms8_convnextb_20k \
  --encoder $ENC --steps 20000 --bs 12 --crop 512 --lr 2e-4 --bands 4,2,1,0,3,5,6,7
# zero-shot SAM 3 (weights copied to the bucket; gated on the Hub)
hf jobs uv run --flavor a100-large --timeout 2h -d $M jobs/sam3_eval.py --split val --prompts building --grids 1
# cross-dataset transfer
hf jobs uv run --flavor a100-large --timeout 2h -d $M jobs/transfer_eval.py --tag generalist_geo_convnextb \
  --models /out/generalist_geo_convnextb_20k/model.pt=$ENC --datasets sn4,sn6,sn7,sn8
# XD_XD 2017 reproduction, one city per job (Vegas/Shanghai need > 46 GB RAM)
hf jobs run --flavor a10g-large --timeout 6h -d $M python:3.11-bookworm bash /sn2/xdxd/run_xdxd.sh AOI_3_Paris
# SN6 from SAR (8c): prep once, train, then fused evaluation of an ensemble
hf jobs uv run --flavor cpu-performance --timeout 90m -d $M jobs/prep_sn6_sar.py --workers 32
hf jobs uv run --flavor a100-large --timeout 3h -d $M jobs/train_sn6_sar.py --run sn6sar_imnet_20k --encoder $ENC
hf jobs uv run --flavor a100-large --timeout 1h -d $M jobs/train_sn6_sar.py --run sn6sar_ens2_fused --eval_only \
  --fuse 1 --encoder $ENC --init_from /out/sn6sar_imnet_20k/model.pt --ensemble /out/sn6sar_optinit_20k/model.pt
# spaceborne SAR over Las Vegas (8d): per-collect inference (split --names over 3 jobs), fusion + scoring,
# adaptation with Overture labels, then the same two steps with the adapted model
hf jobs uv run --flavor a100-large --timeout 2h -d $M jobs/sar_vegas_infer.py --names <comma list>
hf jobs uv run --flavor cpu-performance --timeout 3h -d $M -v hf://datasets/Rootkit29/vegas-wv3-building-footprints:/opt \
  jobs/sar_vegas_fuse.py --out /out/sar_vegas/fused_v2
hf jobs uv run --flavor a100-large --timeout 2h -d $M jobs/train_sar_vegas.py
hf jobs uv run --flavor a100-large --timeout 2h -d $M jobs/sar_vegas_infer.py --model /out/sarvegas_ft/model.pt \
  --out /out/sar_vegas/probs_ft --names <comma list>
hf jobs uv run --flavor cpu-performance --timeout 3h -d $M -v hf://datasets/Rootkit29/vegas-wv3-building-footprints:/opt \
  jobs/sar_vegas_fuse.py --probs /out/sar_vegas/probs_ft --out /out/sar_vegas/fused_ft --tune_on tune
# single pass (8d): register each collect onto the ground grid, train the K=1 model, score one collect at a time,
# then footprints with heights over a whole pass (plus the SpaceNet 6 model as is on the same pass)
hf jobs uv run --flavor a100-large --timeout 2h -d $M jobs/sar_mv.py export
hf jobs uv run --flavor a100-large --timeout 3h -d $M jobs/sar_mv.py train --run sar_sp --k_min 1 --k_max 1 --heights 0 --steps 8000
hf jobs uv run --flavor a100-large --timeout 3h -d $M jobs/sar_mv.py eval --run sar_sp --tag single --subsets only=<collect>
hf jobs uv run --flavor a100-large --timeout 1h -d $M jobs/sar_mv.py product --run sar_sp \
  --names capella_C09_SP_GEO_HH_20231119132416,umbra_2025-10-24-18-41-30_UMBRA-10 --zeroshot_probs /out/sar_vegas/probs
python scripts/sar_single_pass_overlap.py --products <single_pass_products> --capella_img <capella_hh.tif> \
  --umbra_img <registered umbra tif> --optical <parquet> --overture data/overture/vegas_sar_area.parquet \
  --out results/sar_vegas/single_pass_products.json
# local, no GPU
python scripts/pp_search.py --probs val_probs_u8.npz --out results/supervised/pp_search_convnextb.json
python scripts/band_ablation.py <dir with val_predictions csvs> results/supervised/band_ablation.json
```

## Cost: Claude and Hugging Face

Computed by `scripts/session_costs.py` → `results/costs.json`. Inputs are the session transcript (token usage of every
Claude API request) and the Hugging Face job records (`list_jobs` × the per-minute price in `list_jobs_hardware`). The
session ran from 2026-11-26 00:47 to 2026-11-29 05:10 UTC.

| | Cost |
|---|---|
| Claude (agent doing all the work), API list-price equivalent | **$100.78** |
| Hugging Face Jobs (96 jobs: 48.9 A100-hours, 11.1 A10G-large hours, CPU) | **$147.43** |
| Hugging Face Inference Providers (VLM benchmark) | $0.70 |
| **Total** | **≈ $248.9** |

**Claude.**

| Model | Requests | Input tokens | Output tokens | Cache reads | Cache writes (1 h) | Cost |
|---|---|---|---|---|---|---|
| Claude Opus 5.5 (main agent and the wleite research agent) | 886 | 1.9 k | 810 k | 264.3 M | 3.89 M | $100.77 |
| Claude Haiku 5.5 (small helper agents) | 8 | – | 9 k | 65 k | 72 k (5 min) | $0.01 |

* **Prices are API list prices** (Opus 5.5: $4 in / $20 out per MTok, $0.20 cache read, $8 for 1-hour cache writes).
  The work ran through Claude Code, so actual billing depends on the plan; these numbers are what the same tokens cost
  on the API.
* **Most of the cost is re-reading context, not writing.** The output (code, analysis, this README) is $16.20. Cache
  reads of the growing conversation are $52.86 and cache writes $31.71: every step of a long agent session re-reads the
  history from cache.
* **The harness roughly agrees.** Claude Code's own running total was $90.12 at its last recorded checkpoint, which
  came before the SN4 win attempt; the session was continued after a context compaction.
* **Hours of model time against days of wall clock.** At that checkpoint the model had used about 2 hours and its tools
  about 4. Most of the ~76 h wall clock was waiting on GPU jobs.

**Hugging Face, by experiment.**

| Experiment | Jobs | Running time | Cost |
|---|---|---|---|
| SN4 off-nadir models (plain, angle-aware, no-flip, then the win attempt: data packing, 4 members, ensemble; incl. an OOM-killed run and 4 timed-out launches) | 26 | 24.8 h | $60.84 |
| XD_XD 2017 reproduction (incl. OSM planet rebuild, failed environment attempts, cancelled Vegas/Shanghai) | 23 | 19.2 h | $34.78 |
| Label-budget learning curve (6 runs) | 6 | 5.1 h | $12.84 |
| Generalist training (incl. a cancelled run with SN1) | 3 | 3.4 h | $8.57 |
| Multispectral ablation (shard prep, 3 runs, data checks) | 7 | 3.1 h | $7.60 |
| Supervised SN2 models (EffNetV2-M, ConvNeXt-B, ensemble) | 4 | 2.5 h | $6.26 |
| DINOv3 | 1 | 2.2 h | $5.40 |
| Transfer / generalisation evals | 5 | 1.6 h | $3.78 |
| No-SN2 training | 1 | 1.3 h | $3.26 |
| Full-strip evaluation and Vegas footprints | 4 | 1.3 h | $1.61 |
| SAM 2.1 | 4 | 0.6 h | $1.38 |
| SAM 3 | 2 | 0.4 h | $1.11 |
| Smoke tests and checks | 10 | – | $0.00 |

**Hugging Face, by hardware.**

| Flavor | Price | Jobs | Running time | Cost |
|---|---|---|---|---|
| a100-large (A100 80 GB) | $2.50/h | 50 | 48.9 h | $122.33 |
| a10g-large | $1.50/h | 16 | 11.1 h | $16.64 |
| cpu-performance | $1.90/h | 5 | 4.0 h | $7.57 |
| a10g-small, cpu-basic, cpu-upgrade, l40sx1 | | 25 | 1.5 h | $0.89 |

Notes on the Hugging Face figures:
* **Cancelled jobs.** These report no running time. Their end time is taken from the session record: the cancel command,
  or the last log write for the three jobs the platform cancelled when prepaid credit ran out. The two earliest are upper
  bounds.
* **Not included:** storage of the private dataset and bucket, and jobs that another, unrelated session ran on the same
  Hugging Face account (`OTHER_SESSION_PREFIXES` in the script).
* **Where the money went:** the largest item, 41 % of the compute, was SN4. More than half of that was the attempt to
  reach the 2019 winner ($35.55). Next was the XD_XD reproduction ($34.78), because his 2017 schedule trains with batch
  size 2. The 2026 SN2 model that beats XD_XD costs $2.26.

## Session trace

[`trace/`](trace/) holds the complete record of the Claude Code session that produced this repo:

* `trace/TRACE.md`: a readable rendering of every user prompt, every Claude reply, and every tool call with its command.
  Tool results are truncated to 1,500 characters. The context-compaction summary is included where the conversation was
  compacted.
* `trace/session.jsonl.gz`: the full transcript (about 4,700 entries), with every tool call and untruncated result.
* `trace/subagents/*.jsonl.gz`: the four helper-agent transcripts, including the wleite research agent.

Personal details are scrubbed by `scripts/export_trace.py`: e-mail addresses, the Hugging Face account response (name,
e-mail, orgs, billing) and the claude.ai organisation id. No credentials were ever in the session, because all access
was proxy-injected.

Some mistakes are visible in the trace and were fixed:
* **SAM 3.** A running score was mis-reported as the final one.
* **SN6.** The first split leaked test ground into training, and was redone geographically.
* **XD_XD.** Several environment failures came before the reproduction ran.
* **Multispectral check.** Five blank-tile IDs were briefly invented in a script before being replaced with the
  real list.

## Limitations and open questions

* **`val` is not the official test set.** Use the XD_XD rerun rows for exact like-for-like comparison.
* **The XD_XD rerun covers only Paris and Khartoum.** Finishing Vegas and Shanghai needs a high-RAM GPU for about 6 h per
  city, and checkpoints saved per stage first.
* **Most supervised numbers are single training runs.** Differences under about 0.005 are within noise.
* **SN6 SAR test tiles are not the official test set** either, and the 2020 scores are only published as an image
  (the winners' repository: 0.424). The SAR models are single runs. Open SAR questions: longer training (the 40k run was cancelled), all
  four polarisations instead of three channels, and training on fused inputs.
* **Spaceborne SAR is scored against Overture**, not hand labels, on one city. Open questions: fusing image stacks per
  look direction before the model (the 44-look mean image is far cleaner than any single look), explicit layover
  handling for towers, BRIGHT's labelled Capella/Umbra scenes, and Capella's multilooked product in more cities.
* **Ideas not tried:**
  * Multi-scale test-time augmentation.
  * Seed ensembles.
  * Longer schedules on larger crops.
  * Fine-tuning SAM 3 on pooled SpaceNet data, to combine its open-world recognition with SpaceNet's labelling style.
  * Using the supervised model's boxes as SAM prompts.
