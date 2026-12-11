# BRIDGE-SP

BRIDGE-SP predicts spatial protein abundance from spatial RNA measurements and
optional matched H&E images. This repository contains model training and
inference, protein-prediction benchmarks, cell classification, SpatialGlue
integration, and tertiary lymphoid structure (TLS) recognition.

## Reproduction map

Start with [data preparation](#data) and [environment setup](#environments), then
follow the workflows below. Each notebook is run from its containing directory,
with all cells executed in order. [The figure gallery](#figures) shows all six
main figures and eight Extended Data figures, with panel-level code references.

| Workflow | Computation and outputs | Paper panels |
| --- | --- | --- |
| [1. Train BRIDGE-SP and export predictions](#training) | Registered RNA/protein data and H&E images → spatial splits, patches, checkpoints and prediction CSVs | Inputs to benchmark, ablation and downstream panels |
| [2. Evaluate predictions and draw benchmarks](#benchmarks) | Workflow 1 predictions and baseline results → protein metrics, statistics, SVGs and Excel workbooks | Fig. 1d–e, 2d–e, 3b–d, 4b–e; Extended Data Fig. 3–4, 5c–e, 6b–d, 7a, 8 |
| [3. SPATCH transfer experiments](#spatch) | Fifteen datasets → with/without-pretraining models, transfer predictions and comparisons | Extended Data Fig. 7b–c |
| [4. CosMx cell classification](#cell-classification) | Breast and glioblastoma data → protein predictions, paired cells and nested-LOPO classification | Fig. 4g–h |
| [5. SpatialGlue and BANKSY](#spatialglue) | Xenium data, Workflow 1 predictions and baseline results → domains, weights and clustering agreement | Fig. 5b–d |
| [6. NSCLC TLS recognition](#tls) | NSCLC RNA, TLS labels and histology → protein predictions, differential signals, Dice and classifiers | Fig. 6b–e |
| [7. Dataset displays and competition scores](#overview) | Measured data/H&E and the embedded leaderboard → spatial overviews, distributions and leaderboard plots | Fig. 2b, 4a; Extended Data Fig. 1, 5a–b, 6a |

```text
stp-challenge-260319/   Model training, validation and inference
result_evaluation/     Prediction metrics, statistics and figures
CellClassification/    CosMx cell classification
SpatialGlue_tutorials/ SpatialGlue and BANKSY integration
TLSRecognition/        NSCLC TLS recognition
```

The computational workflows export individual SVG panels and result tables.
The previews below show the assembled manuscript figures. Framework diagrams,
experimental schematics and the final page layout are manuscript artwork; their
panel numbers are identified in the gallery.

<a id="data"></a>
## Data preparation

### Download saved outputs and checkpoints

The saved outputs support downstream analysis and figure reproduction; the
checkpoints can be used to rerun inference with the workflows below.

| Download | Size | Contents |
| --- | --- | --- |
| [BRIDGE-SP_outputs.zip](https://drive.google.com/file/d/1Ztoxtq8rkEzZLHJxLjeN--5nxdim0kMV/view?usp=sharing) | 14.97 GB | Saved predictions, evaluation metrics and downstream analysis outputs |
| [BRIDGE-SP_checkpoints.zip](https://drive.google.com/file/d/1vvW0DC7je5MaFFSE4Q0N9pAU4PMS3fPq/view?usp=sharing) | 122.62 GB | Trained model checkpoints and preprocessing assets |
| [SHA256SUMS](https://drive.google.com/file/d/1R9aDpeEZit20UTnoYnA3LGUZ9kvcMc5w/view?usp=sharing) | 180 bytes | SHA-256 checksums for both archives |

Download the three files into the repository root, then verify and extract them
there to preserve the paths expected by the notebooks:

```bash
sha256sum -c SHA256SUMS
unzip BRIDGE-SP_outputs.zip
unzip BRIDGE-SP_checkpoints.zip
```

The archives include `OUTPUTS_README.md` and `CHECKPOINTS_README.md`, together
with file manifests describing their contents. Prepare the starting data below
for workflows that read the original datasets.

### Dataset sources

| Dataset | Source | Use |
| --- | --- | --- |
| STP development and test brain glioma | [STP Open Challenge 2025](https://www.codabench.org/competitions/10696/) | In-sample, cross-sample and cross-tissue evaluation |
| Private spinal cord, sample `188374` | Author-provided study dataset | In-sample evaluation, cross-tissue transfer and ablations |
| Xenium renal cell carcinoma | [10x Genomics dataset](https://www.10xgenomics.com/datasets/xenium-protein-ffpe-human-renal-carcinoma) | Cell-resolved prediction and SpatialGlue |
| CosMx Human Breast FFPE | [Bruker multiomic dataset](https://brukerspatialbiology.com/products/cosmx-spatial-molecular-imager/ffpe-dataset/cosmx-human-multiomic-breast-dataset/) | Training for zero-shot CosMx protein prediction |
| CosMx glioblastoma | [Study data, Zenodo](https://doi.org/10.5281/zenodo.16876764) | Cell classification; paired RNA/CODEX records from Table S8 |
| SPATCH | [SPATCH data portal](https://spatch.pku-genomics.org/) | Transfer across five technologies and three tissues |
| NSCLC after immunochemotherapy | [Study data, Zenodo](https://zenodo.org/records/14728962) | TLS analysis; access is requested through the dataset record |

### Starting data and reference assets

Prepare the registered study data and the study annotations. Workflow 1
generates the five spatial train/test partitions. RNA counts are read from `adata.X`;
measured proteins and spatial metadata are read from `adata.obs`. H&E image
coordinates must match `pxl_row_in_fullres` and `pxl_col_in_fullres`, and protein
names and barcodes must agree with the ground-truth tables.

| Location | Starting data or reference asset |
| --- | --- |
| `stp-challenge-260319/data/` | Xenium tissue-region partitions: `xenium_train.h5ad` and `xenium_test.h5ad` |
| `result_evaluation/DATA_DIRECTORY/` | `challenge_train.h5ad`, `challenge_test.h5ad`, `glioma_sp_188374_26um.h5ad`, `xenium.h5ad`; matching full-resolution H&E images `challenge_train_he.tif`, `challenge_test_he.tif`, `188374.tif`, `xenium.tif` |
| `stp-challenge-260319/cache/Corpus-30M/` | scConcept pretrained weights and gene vocabulary |
| `stp-challenge-260319/data/SPATCH/` | Fifteen pairs of `rna_16um_full_gene.h5ad` and `protein_16um.h5ad`, containing registered 16 µm RNA/protein bins, and their full-resolution H&E images |
| `stp-challenge-260319/cosmx_gencode_v38/` | Full-gene `CosMx_Human_Breast_FFPE.h5ad` and the 91 Antonio FOV H5AD files in `inputs/`; GENCODE v38 annotation and the scConcept gene vocabulary in `references/` |
| `CellClassification/inputs/` | Table S8, unpacked RNA/CODEX matrices and the cell-label CSV described in Workflow 4 |
| `SpatialGlue_tutorials/` | `Xenium_V1_Human_Kidney_FFPE_Protein_updated_annotation.geojson`; reuse the Xenium H5AD and H&E image above |
| `TLSRecognition/inputs/` | `qc_spots_tls.h5ad` with study TLS labels, P01 H&E and scaling factors in `P01_spatial/`; patient H5AD files and registered full-resolution H&E images for inference are configured in Workflow 6 |

The benchmark uses results from ElasticNet, cTPNet, SPIDER, DGAT, NicheTrans,
NicheTrans (HE), Nicheformer, Nicheformer (MLP), SToFM and SToFM (MLP). Run these
external implementations with the paper's splits and protocol, and place their
prediction CSVs in the method directories listed in Workflow 2.

The workflows below generate spatial splits, H&E patches, ground-truth CSVs,
BRIDGE-SP checkpoints and predictions, per-protein metrics, paired CosMx H5AD
files, TLS classifier scores, figures and
Excel workbooks in sequence.

<a id="environments"></a>
## Environment setup

Run the following from the repository root. `BRIDGE_SP_ROOT` is used in the
commands below to make working directories explicit.

```bash
export BRIDGE_SP_ROOT="$PWD"
conda env create -f stp-challenge-260319/environment.yaml
conda activate scconcept
python -m pip install scikit-misc
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
python -m pip install --no-deps -e "$BRIDGE_SP_ROOT/stp-challenge-260319"
export PYTHONPATH="$BRIDGE_SP_ROOT/stp-challenge-260319/src${PYTHONPATH:+:$PYTHONPATH}"
```

Use `scconcept` for training, prediction, metric evaluation and CosMx
classification. SpatialGlue has its own environment:

```bash
conda env create -f "$BRIDGE_SP_ROOT/SpatialGlue_tutorials/environment.yaml"
conda activate SpatialGlue
python -m pip install scikit-misc
python -m ipykernel install --user --name SpatialGlue --display-name "Python (SpatialGlue)"
```

Use Python 3.13.5 and the MKL numerical libraries for TLS analysis:

```bash
conda create -n bridge-sp-tls --override-channels -c defaults \
  python=3.13.5=h4612cfd_100_cp313 \
  numpy=2.1.3=py313hf4aebb8_0 \
  scipy=1.15.3=py313h7f54423_0 \
  scikit-learn=1.6.1=py313h6a678d5_0 \
  pandas=2.2.3=py313h6a678d5_0 \
  joblib=1.4.2 threadpoolctl=3.5.0 \
  blas=1.0=mkl mkl=2023.1.0 intel-openmp=2023.1.0 pip -y
conda activate bridge-sp-tls
python -m pip install -r "$BRIDGE_SP_ROOT/TLSRecognition/requirements.txt" jupyterlab ipykernel
```

Set dataset paths, GPU settings and SLURM account/partition in the configuration
and submission scripts for the compute environment. Preserve the experiment
hyperparameters and split assignments. The scConcept `Corpus-30M` weights and
vocabulary are cached under `stp-challenge-260319/cache/`.

<a id="training"></a>
## Workflow 1: Train BRIDGE-SP and export predictions

### 1.0 Generate spatial splits and H&E patches

Open [`split_test.ipynb`](stp-challenge-260319/split_test.ipynb) in the
`scconcept` environment, with `stp-challenge-260319/` as the working directory:

```bash
conda activate scconcept
cd "$BRIDGE_SP_ROOT/stp-challenge-260319"
jupyter lab split_test.ipynb
```

Set `dataset_type` to each value below and run all cells once per dataset.
The notebook reads the registered H5AD from `result_evaluation/DATA_DIRECTORY/`,
divides its `array_row`/`array_col` extent into a 5 × 5 grid, and selects 20% of
the occupied blocks for testing with seeds 1–5. It writes five
`train_split<N>.h5ad`/`test_split<N>.h5ad` pairs for each dataset.

| `dataset_type` | Input H5AD | Generated directory |
| --- | --- | --- |
| `challenge_train` | `challenge_train.h5ad` | `data/splits_challenge_train/` |
| `challenge_test` | `challenge_test.h5ad` | `data/splits_challenge_test/` |
| `188374` | `glioma_sp_188374_26um.h5ad` | `data/splits_188374/` |

During training, `utils/data_utils.py::split_adata` selects validation regions
from each training partition using the configured `val_ratio` and
`split_random_seed`. Xenium uses its fixed tissue-region train/test partition;
SPATCH and CosMx use the same validation-splitting function during training.

Then extract the H&E patches:

Open [`split_he_patch.ipynb`](stp-challenge-260319/split_he_patch.ipynb) in the
`scconcept` environment, with `stp-challenge-260319/` as the working directory:

```bash
conda activate scconcept
cd "$BRIDGE_SP_ROOT/stp-challenge-260319"
jupyter lab split_he_patch.ipynb
```

Keep `TEST = True`. For each dataset, set `test_adata_path`, `test_tif_path` and
`test_patch_dir` in the path cell using the table below, then run all cells.
The H5AD supplies barcodes in `obs_names` and image-pixel coordinates in
`obs['pxl_row_in_fullres']` and `obs['pxl_col_in_fullres']`. The notebook rounds
the coordinates, crops 224 × 224 pixels from the registered image and writes
`<barcode>.png` into the selected output directory.

| Dataset | `test_adata_path` | `test_tif_path` | `test_patch_dir` (generated) |
| --- | --- | --- | --- |
| STP development | `../result_evaluation/DATA_DIRECTORY/challenge_train.h5ad` | `../result_evaluation/DATA_DIRECTORY/challenge_train_he.tif` | `data/challenge_train_patches_224` |
| STP test | `../result_evaluation/DATA_DIRECTORY/challenge_test.h5ad` | `../result_evaluation/DATA_DIRECTORY/challenge_test_he.tif` | `data/challenge_test_patches_224` |
| Spinal cord | `../result_evaluation/DATA_DIRECTORY/glioma_sp_188374_26um.h5ad` | `../result_evaluation/DATA_DIRECTORY/188374.tif` | `data/he_patches_188374_test_224` |
| Xenium | `../result_evaluation/DATA_DIRECTORY/xenium.h5ad` | `../result_evaluation/DATA_DIRECTORY/xenium.tif` | `data/he_patches_xenium_224` |

The subsequent training and inference configurations use these generated patch
directories. SPATCH and NSCLC use their dataset-specific patch notebooks in Workflows 3 and 6.

Make the three full-sample H5AD files available under `data/` for the
cross-sample and cross-tissue submission scripts. When preparing a fresh
checkout, create these links once from `stp-challenge-260319/`:

```bash
cd "$BRIDGE_SP_ROOT/stp-challenge-260319"
for filename in challenge_train.h5ad challenge_test.h5ad glioma_sp_188374_26um.h5ad; do
  ln -s "../../result_evaluation/DATA_DIRECTORY/$filename" "data/$filename"
done
```

### 1.1 Main models

Work in `stp-challenge-260319/`. Train the full model and the model without H&E
on all five splits of `challenge_train` (STP development) and `188374` (spinal
cord). Train Xenium on its fixed train/test partition.

```bash
conda activate scconcept
cd "$BRIDGE_SP_ROOT/stp-challenge-260319"
mkdir -p logs logs-ablation
for variant in rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias rgb_resnet-no_he_no_he_prompt_in_sc_he_projection_neck_spatial_bias; do
  for dataset in challenge_train 188374; do
    for split in 1 2 3 4 5; do
      sbatch "scripts/submit-${dataset}-adaptive_${variant}.sh" "$split"
    done
  done
  sbatch "scripts/submit-xenium-adaptive_${variant}.sh"
done
```

Training includes validation and evaluation of the validation-selected checkpoint.
Each run writes a checkpoint, preprocessing assets and `test_predictions.csv`
under `lightning_logs/<run_id>/`. Keep `protein_preprocessor.pkl`, gene metadata
and the saved training reference H5AD files together with the checkpoint.

The training CSV contains model-scale protein predictions. To obtain raw-scale
values for the spatial and downstream analyses, run the existing inference entry
point on the held-out H5AD. It applies the saved inverse transformation and clips
negative raw-scale predictions to zero. For example, after setting the run and
validation-selected checkpoint paths:

```bash
BRIDGE_SP_RUN="$BRIDGE_SP_ROOT/stp-challenge-260319/lightning_logs/<run_id>"
BRIDGE_SP_CHECKPOINT="$BRIDGE_SP_RUN/checkpoints/<checkpoint-relative-path>"
python test_adaptive_neighborhood_external_rgb_resnet.py \
  --config configs/splits_188374_adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias.yaml \
  --checkpoint-path "$BRIDGE_SP_CHECKPOINT" \
  --base-dir "$BRIDGE_SP_RUN" \
  --external-test-h5ad-path data/splits_188374/test_split1.h5ad \
  --rgb-patch-dir data/he_patches_188374_test_224 \
  --output-dir ../result_evaluation/ours-no_he_prompt_in_sc_he_projection_neck_spatial_bias/188374_splits1 \
  --save-predictions-csv test_predictions_denorm.csv
```

Set `<checkpoint-relative-path>` to the complete path below `checkpoints/`,
including any subdirectory, for example `step=123-val/spearman_ema=0.8000.ckpt`.
Keep `--base-dir` set to the training run directory containing `gene_names.txt`,
`num_hvg.txt`, `protein_preprocessor.pkl` and the saved training reference H5AD files.

Repeat with the matching dataset, split, configuration and checkpoint. For Xenium,
use `data/xenium_test.h5ad` and write to the method's `xenium/` directory. Omit
`--rgb-patch-dir` for the no-H&E model. See the
[training guide](stp-challenge-260319/README.md) for direct training commands
without SLURM.

### 1.2 Cross-sample and cross-tissue predictions

After training finishes, generate predictions for the three benchmark directions:

| Source → target | Paper panels |
| --- | --- |
| `challenge_train` → `challenge_test` (STP development → STP test) | Fig. 2e; Extended Data Fig. 3c–d, 4 |
| `challenge_train` → `188374` (STP development → spinal cord) | Fig. 3c–d; Extended Data Fig. 5d–e |
| `188374` → `challenge_test` (spinal cord → STP test) | Fig. 3c–d; Extended Data Fig. 5d–e |

```bash
for variant in rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias rgb_resnet-no_he_no_he_prompt_in_sc_he_projection_neck_spatial_bias; do
  sbatch "scripts/submit-adaptive_external_test_${variant}.sh" 1,2,3,4,5 challenge_train challenge_test
  sbatch "scripts/submit-adaptive_external_test_${variant}.sh" 1,2,3,4,5 challenge_train 188374
  sbatch "scripts/submit-adaptive_external_test_${variant}.sh" 1,2,3,4,5 188374 challenge_test
done
```

Checkpoint selection is automatic in these submission commands. For each split,
the script selects the most recently modified matching training run and uses its
`checkpoints/lightning_logs/version_0/metrics.csv` to choose the saved checkpoint
with the highest `val/spearman_ema`. It writes raw-scale
`external_test_predictions.csv` files below that training run.
Place each prediction in
`result_evaluation/<method>/<source>_to_<target>_splits<N>/`.

### 1.3 Component ablations

Use the matching training and external-test scripts in
[`scripts-ablation/`](stp-challenge-260319/scripts-ablation/) for all five splits.
The suffixes below identify configurations relative to the full model.

| Experiment | Configuration/script identifier | Evaluation settings | Panels |
| --- | --- | --- | --- |
| Alignment loss | `spatial_bias_no_alignment`, `spatial_bias_align_w0.5`, `spatial_bias_align_w1`; full model uses weight 0.1 | `188374` → `challenge_train`; `188374` → `challenge_test` | Extended Data Fig. 8a–b |
| Cross-attention replacement | `spatial_bias_mean` | `188374` → `challenge_train`; `188374` → `challenge_test` | Fig. 1e; Extended Data Fig. 8e–f |
| Multi-scale fusion replacement | `spatial_bias_lstm` | `188374` → `challenge_train`; `188374` → `challenge_test` | Fig. 1e; Extended Data Fig. 8c–d |
| Remove morphology, quantitative RNA or scFM branch | `no_he_no_he_prompt...`, `no_lstm_no_he_prompt...`, `no_sc_no_he_prompt...` | `188374` in-sample; `188374` → `challenge_train`; `188374` → `challenge_test` | Extended Data Fig. 8g; morphology removal also contributes to Fig. 1e |

Train each component variant on `188374`. After training, use its external-test
script for the two spinal-cord-to-brain directions. Fig. 1e averages the two
directions for the full model and the cross-attention, multi-scale-fusion and
morphology variants. Extended Data Fig. 8g also uses held-out `188374` predictions
for the three branch-removal models.

For the full and no-H&E models trained in Section 1.1, add predictions from
`188374` to `challenge_train` for these ablations:

```bash
for variant in rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias rgb_resnet-no_he_no_he_prompt_in_sc_he_projection_neck_spatial_bias; do
  sbatch "scripts/submit-adaptive_external_test_${variant}.sh" 1,2,3,4,5 188374 challenge_train
done
```

### 1.4 Pretraining comparison

Fig. 1d and Extended Data Fig. 7a compare the full model with
`spatial_bias_no_pretrain` across nine settings, each with five splits:

| Evaluation group | Settings |
| --- | --- |
| In-sample | `challenge_train`, `challenge_test`, `188374` |
| Cross-sample | `challenge_train` → `challenge_test`; `challenge_test` → `challenge_train` |
| Cross-tissue | `challenge_train` → `188374`; `challenge_test` → `188374`; `188374` → `challenge_train`; `188374` → `challenge_test` |

Reuse the full-model training runs from Section 1.1, train the full model on
`challenge_test`, and train the no-pretraining model on all three datasets:

```bash
for split in 1 2 3 4 5; do
  sbatch scripts/submit-challenge_test-adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias.sh "$split"
  for dataset in challenge_train challenge_test 188374; do
    sbatch "scripts-ablation/submit-${dataset}-adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias_no_pretrain.sh" "$split"
  done
done
```

Export raw-scale held-out predictions for both models as in Section 1.1.
After training finishes, reuse the full-model transfers from Sections 1.2–1.3
and generate the remaining predictions:

```bash
variant=rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias
sbatch "scripts/submit-adaptive_external_test_${variant}.sh" 1,2,3,4,5 challenge_test challenge_train
sbatch "scripts/submit-adaptive_external_test_${variant}.sh" 1,2,3,4,5 challenge_test 188374

variant=rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias_no_pretrain
sbatch "scripts-ablation/submit-adaptive_external_test_${variant}.sh" 1,2,3,4,5 challenge_train challenge_test
sbatch "scripts-ablation/submit-adaptive_external_test_${variant}.sh" 1,2,3,4,5 challenge_test challenge_train
sbatch "scripts-ablation/submit-adaptive_external_test_${variant}.sh" 1,2,3,4,5 challenge_train 188374
sbatch "scripts-ablation/submit-adaptive_external_test_${variant}.sh" 1,2,3,4,5 challenge_test 188374
sbatch "scripts-ablation/submit-adaptive_external_test_${variant}.sh" 1,2,3,4,5 188374 challenge_train
sbatch "scripts-ablation/submit-adaptive_external_test_${variant}.sh" 1,2,3,4,5 188374 challenge_test
```

Retain the model directory names used by the evaluation notebooks.

<a id="benchmarks"></a>
## Workflow 2: Evaluate predictions and draw benchmark panels

### 2.1 Generate ground truth and arrange predictions

After generating the spatial splits in Section 1.0 and the SPATCH H5AD files
with [`prepare_spatch_common_genes.ipynb`](stp-challenge-260319/prepare_spatch_common_genes.ipynb)
as described in Workflow 3, run
[`generate_gt_csv.ipynb`](result_evaluation/generate_gt_csv.ipynb) in
`result_evaluation/`:

```bash
conda activate scconcept
cd "$BRIDGE_SP_ROOT/result_evaluation"
jupyter lab generate_gt_csv.ipynb
```

Run all cells. The notebook exports measured protein values and spatial
coordinates from the H5AD files, retaining their barcode order.

| Source H5AD | Generated CSV |
| --- | --- |
| `../stp-challenge-260319/data/splits_<dataset>/test_split<N>.h5ad` for `challenge_train`, `challenge_test`, `188374` and splits 1–5 | `ground_truth/<dataset>_splits<N>/ground_truth.csv` |
| The three full STP/spinal-cord H5AD files in `DATA_DIRECTORY/` | `ground_truth/challenge_train.csv`, `challenge_test.csv`, `188374.csv` |
| `../stp-challenge-260319/data/xenium_test.h5ad` | `ground_truth/xenium_test.csv` |
| `../stp-challenge-260319/data/SPATCH/<platform>/<tissue>/16um_common_gene.h5ad` | `ground_truth/SPATCH/<platform>/<tissue>/protein_16um.csv` |

Collect the BRIDGE-SP predictions generated in Workflow 1 and the external
baseline results in this layout, with one prediction CSV per split directory:

```text
result_evaluation/
├── <method>/
│   ├── challenge_train_splits1/...csv
│   ├── challenge_test_splits1/...csv
│   ├── 188374_splits1/...csv
│   ├── challenge_train_to_challenge_test_splits1/...csv
│   ├── <source>_to_<target>_splits1/...csv
│   └── xenium/...csv
└── ground_truth/
    ├── <dataset>_splits1/ground_truth.csv
    ├── challenge_train.csv
    ├── challenge_test.csv
    ├── 188374.csv
    └── xenium_test.csv
```

Include splits 1–5. Ground-truth CSVs contain a barcode index, `array_row`,
`array_col`, and measured protein columns. Cross-domain evaluation uses the
full target-sample ground truth and the shared protein panel. Predictions need
matching barcode/protein identifiers; the notebooks align rows before computing
metrics.

| Method label | Directory under `result_evaluation/` |
| --- | --- |
| BRIDGE-SP | `ours-no_he_prompt_in_sc_he_projection_neck_spatial_bias` |
| BRIDGE-SP (w/o HE) | `ours-no_he_no_he_prompt_in_sc_he_projection_neck_spatial_bias` |
| Ablations | The corresponding `ours-...` configuration names from Sections 1.3–1.4 |
| ElasticNet, cTPNet, SPIDER, DGAT | `ElasticNet`, `cTPNet`, `SPIDER`, `DGAT` |
| NicheTrans, NicheTrans (HE) | `NicheTrans-new`, `NicheTrans_HE-new` |
| Nicheformer, Nicheformer (MLP) | `Nicheformer`, `Nicheformer-zero` |
| SToFM, SToFM (MLP) | `SToFM`, `SToFM-zero` |

### 2.2 Compute all required per-protein metrics

```bash
conda activate scconcept
cd "$BRIDGE_SP_ROOT/result_evaluation"
jupyter lab
```

1. Run [`evaluate_metrics.ipynb`](result_evaluation/evaluate_metrics.ipynb).
   It evaluates the main benchmark datasets, all three in-sample datasets for
   the full and no-pretraining models, and `188374` for the branch-removal models.
2. Run [`evaluate_cross_domain.ipynb`](result_evaluation/evaluate_cross_domain.ipynb).
   It evaluates the three benchmark directions in Section 1.2, the two
   spinal-cord-to-brain directions for module and branch ablations in Section 1.3,
   and all six directed transfers for the pretraining comparison in Section 1.4.

Both notebooks write `evaluation_medians.csv` next to each prediction. Despite
the filename, each row is a protein, containing SCC, PCC and Moran's BV. These
files are the inputs to the figure notebooks.

### 2.3 Generate statistics and SVG panels

Run [`Fig1-4_ExtFig3-8.ipynb`](result_evaluation/Fig1-4_ExtFig3-8.ipynb) from top
to bottom, then [`ExtFig8g.ipynb`](result_evaluation/ExtFig8g.ipynb).

| Notebook section | Generated panels |
| --- | --- |
| In-sample protein metrics | Fig. 2d, 3b, 4b–c; Extended Data Fig. 3a–b, 5c, 6b |
| Cross-sample Top-10 bars | Fig. 2e; Extended Data Fig. 3c–d |
| Cross-tissue Top-10 bubbles | Fig. 3c; Extended Data Fig. 5d–e |
| Xenium per-protein plots | Fig. 4d; Extended Data Fig. 6c–d |
| Spatial marker maps | Fig. 3d, 4e; Extended Data Fig. 4 |
| Alignment and fusion ablations | Fig. 1e; Extended Data Fig. 8a–f |
| Branch-removal analysis (`ExtFig8g.ipynb`) | Extended Data Fig. 8g |
| Pretraining comparisons across nine settings | Fig. 1d; Extended Data Fig. 7a |

The spatial-map section reuses the Workflow 1 prediction matrices and the study
coordinates/RNA H5AD files to draw the spatial marker panels.
Outputs are under `figures/bridge_sp_protein_metrics/`,
`figures/single_branch_ablation/`, and
`result_tables/bridge_sp_protein_metrics/figure_data/`.
The final notebook section exports figure-source CSVs.

The comparison notebook also writes both Excel workbooks as part of its figure
workflow:

| Notebook section | Workbook | Contents |
| --- | --- | --- |
| Benchmark result workbook | `result_tables/four_datasets_metrics.xlsx` | Model scores and 95% CIs; comparisons with the best baseline, including differences, 95% CIs, W and P values |
| Ablation result workbook | `result_tables/ablation_metrics.xlsx` | Pretraining, component and branch-removal results, including model scores, differences, 95% CIs, W and P values |

<a id="spatch"></a>
## Workflow 3: SPATCH transfer experiments

Place `rna_16um_full_gene.h5ad`, `protein_16um.h5ad` and the registered
full-resolution H&E image in `data/SPATCH/<platform>/<tissue>/` for all
combinations of five platforms (`CosMx_6K`, `Stereo-seq_v1.3`, `Visium_HD_FF`,
`Visium_HD_FFPE`, `Xenium_5K`) and three tissues (`COAD`, `HCC`, `OV`). These H5AD
inputs contain RNA and protein measurements registered to the same 16 µm bins.

Run [`prepare_spatch_common_genes.ipynb`](stp-challenge-260319/prepare_spatch_common_genes.ipynb)
from `stp-challenge-260319/` in the `scconcept` environment. It aligns the RNA
panels by Ensembl ID, selects the 2,478-gene panel, and writes
`16um_common_gene.h5ad` for each dataset with measured proteins in `obs`.

Run [`get_patch_from_wsi_SPATCH.ipynb`](stp-challenge-260319/get_patch_from_wsi_SPATCH.ipynb)
from `stp-challenge-260319/`. It reads pixel coordinates from each
`rna_16um_full_gene.h5ad` and the registered `HE.tif`, crops 224 × 224 pixels
with zero padding at the image boundary, and writes all fifteen
`data/SPATCH/<platform>/<tissue>/he_patches_224/` directories.

1. In `stp-challenge-260319/`, train each source with
   `sbatch scripts/submit-spatch-adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias.sh <platform> <tissue>`
   and the corresponding `_no_pretrain.sh` script.
2. After each training run finishes, use
   `sbatch scripts/submit-adaptive_external_test_spatch_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias.sh <platform> <tissue>`
   and its `_no_pretrain.sh` counterpart. Each script automatically selects the
   source run and its validation-selected checkpoint. Each source is tested on
   the other fourteen datasets: 210 directed transfers per model, 420 in total.
3. Retain the `spatch_<platform>_<tissue>_<timestamp>_adaptive_.../external_test_output_spatch_.../`
   directory structure under the full-model and no-pretraining method directories
   in `result_evaluation/`. The inference entry point already saves raw-scale
   values. Name these files `external_test_predictions_denorm.csv`, which is the
   filename scanned by the figure notebook; no additional inverse transform is
   required. Use the ground-truth CSVs generated in Section 2.1 at
   `ground_truth/SPATCH/<platform>/<tissue>/protein_16um.csv`.
4. Run [`ExtFig7bc.ipynb`](result_evaluation/ExtFig7bc.ipynb) in
   `result_evaluation/`. It computes metrics on the fifteen shared proteins,
   groups transfers into the three technology/tissue categories, and generates
   **Extended Data Fig. 7b–c**.

Figures and tables are saved in `figures/spatch_prediction_performance/` and
`result_tables/spatch_prediction_performance/`.

<a id="cell-classification"></a>
## Workflow 4: CosMx cell classification

1. Place the full-gene breast H5AD at
   `stp-challenge-260319/cosmx_gencode_v38/inputs/CosMx_Human_Breast_FFPE/CosMx_Human_Breast_FFPE.h5ad`
   and the 91 Antonio FOV H5AD files under
   `stp-challenge-260319/cosmx_gencode_v38/inputs/CosMx_Antonio_h5ad/<sample>/`.
   Run [`prepare_cosmx_gene_intersection.ipynb`](stp-challenge-260319/prepare_cosmx_gene_intersection.ipynb)
   from `stp-challenge-260319/` in the `scconcept` environment. It generates
   `CosMx_Human_Breast_FFPE_b1_gene_intersection.h5ad` with 977 genes in the
   Antonio panel order, preserving all 147,846 breast cells and measured proteins.

   Prepare the fixed annotations in the
   [GENCODE v38 mapping guide](stp-challenge-260319/cosmx_gencode_v38/README.md),
   then map the generated intersection and source H5AD files:

   ```bash
   cd "$BRIDGE_SP_ROOT"
   conda activate scconcept
   python stp-challenge-260319/cosmx_gencode_v38/map_cosmx_gencode_v38.py
   ```

2. Make the mapped `outputs/` data available at
   `stp-challenge-260319/data/cosmx_gencode_v38/`, or set the equivalent paths in
   the training configuration and inference script. In `stp-challenge-260319/`,
   submit `scripts/submit-cosmx_human_breast_ffpe_b1_gencode_v38.sbatch`.
   When training finishes, set `base_dir` and `checkpoint_path` in
   `scripts/submit-adaptive_external_test_cosmx_antonio_gencode_v38.sbatch` to
   that run's validation-selected checkpoint, then submit it.
3. Collect the per-FOV `external_test_output_*/external_test_predictions.csv`
   directories generated in step 2 under `CellClassification/inputs/predicted_protein/`.
   Prepare `inputs/TableS8.xlsx` (sheet `Table S8A`), the cell-label file
   `inputs/mData_CosMx1k_CosMx6k_current_samples_labels_from_rdata.csv`, and the
   unpacked `raw_rna/<sample>/` and `raw_protein/<sample>/` matrices for
   `UM02`, `UM04`, `UM06-P`, and `UM07-R`. RNA inputs contain `matrix.mtx`,
   `genes.tsv`, `cells.tsv`, and `coordinates.tsv`; protein inputs contain
   `matrix.mtx`, `proteins.tsv`, and `cells.tsv`.
4. Work in `CellClassification/` and run
   [`create_table_s8_paired_rna_protein_h5ad.ipynb`](CellClassification/create_table_s8_paired_rna_protein_h5ad.ipynb)
   to create `inputs/paired_rna_protein/<sample>.h5ad`.
5. Run [`Fig4gh.ipynb`](CellClassification/Fig4gh.ipynb). It fits nested
   leave-one-patient-out classifiers on matched cells and compares virtual and
   adjacent-section measured proteins. **Fig. 4g–h** and classifier outputs are
   written to `CellClassification/outputs/`.

   The verified setting for reproducing the saved Fig. 4g–h values is
   **64 OpenBLAS threads**. Set this before launching Jupyter:

   ```bash
   conda activate scconcept
   export OPENBLAS_NUM_THREADS=64
   cd "$BRIDGE_SP_ROOT/CellClassification"
   jupyter lab Fig4gh.ipynb
   ```

   The Logistic Regression refit is sensitive to BLAS thread count even with
   a fixed random seed. If Jupyter is already running, stop and relaunch it
   with this setting so the kernel loads NumPy with the intended thread count.

<a id="spatialglue"></a>
## Workflow 5: SpatialGlue and BANKSY

Complete the Xenium prediction runs in Workflow 1 and prepare the ten baseline
prediction sets. In [`Fig5bcd.ipynb`](SpatialGlue_tutorials/docs/source/Fig5bcd.ipynb),
configure `rna_path`, `pathology_path` and `method_configs[*]['path']` for the
Xenium test H5AD, the pathology GeoJSON, and each protein prediction CSV. The
H&E display also reads `result_evaluation/DATA_DIRECTORY/xenium.tif`.

```bash
conda activate SpatialGlue
cd "$BRIDGE_SP_ROOT/SpatialGlue_tutorials/docs/source"
jupyter lab Fig5bcd.ipynb
```

Run all cells, including the BANKSY and final spatial-display cells. The notebook
samples 100,000 test-region cells with seed 2022, integrates RNA with each protein
source, and computes NMI/ARI against the measured RNA–protein reference clusters.
For a full refit in a directory that already contains results, set
`force_refit_methods = set(method_configs) | {'BANKSY (Only RNA)'}` in the
configuration cell. An empty results directory fits the models automatically.

This generates **Fig. 5b** (NMI/ARI), **5c** (modality weights), and **5d**
(spatial domains and histology). Outputs are under
`figures/xenium_all_methods/`, `spatialglue_cluster_labels/xenium_all_methods/`,
and `spatialglue_cell_weights/xenium_all_methods/`. The final spatial panel is
saved in `figures/xenium_all_methods/boxed_zooms/`. See the
[SpatialGlue guide](SpatialGlue_tutorials/README.rst) for environment details.

<a id="tls"></a>
## Workflow 6: NSCLC TLS recognition

### 6.1 Generate predictions and prepare annotations

Use a trained STP development model from Workflow 1 for zero-shot NSCLC
prediction for P01, P02, P03, P04, P05, P06, P07, P09, P11, P12, P15, P16, P17
and P19. Run [`get_patch_from_wsi_NSCLC_ICB_Zhang.ipynb`](stp-challenge-260319/get_patch_from_wsi_NSCLC_ICB_Zhang.ipynb)
from `stp-challenge-260319/`, with patient H5AD files under
`data/NSCLC_ICB_Zhang/challenge_genes/` and registered images under `wsi/`.
It crops 224 × 224 pixels from TIFF images and 448 × 448 pixels from
`P17.jpg` and `P19.jpg`, resizing these to 224 × 224 with Lanczos for P17
and bicubic interpolation for P19. Patches are saved
to `data/NSCLC_ICB_Zhang/he_patches_<patient>_224`. In `stp-challenge-260319/`, configure the patient H5AD and
the generated patch paths, then run:

```bash
conda activate scconcept
cd "$BRIDGE_SP_ROOT/stp-challenge-260319"
sbatch scripts/submit-adaptive_external_test_NSCLC_ICB_Zhang_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias_extract_fused_features.sh \
  1 challenge_train
```

The script automatically selects the most recently modified **challenge_train
split 1** run and its validation-selected checkpoint, using the preprocessing
assets from that run. It exports both fused features and raw-scale proteins;
the figure notebooks read the protein CSVs.
Collect the patient prediction directories generated by this step under
`TLSRecognition/inputs/protein_predictions/`,
preserving names such as
`external_test_output_NSCLC_ICB_Zhang_P01_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias_fused_features/`.

Prepare these analysis inputs:

| Input | Contents |
| --- | --- |
| `inputs/qc_spots_tls.h5ad` | The study's common-QC matrix: 56,808 spots, 12,320 genes, fourteen patients; patient IDs, barcodes, coordinates and TLS labels |
| `inputs/P01_spatial/` | P01 Visium H&E image and scaling factors |

The common-QC matrix and reference TLS labels are prepared upstream; these
notebooks consume those annotations.

### 6.2 Refit the classifiers and generate Fig. 6b–e

```bash
conda activate bridge-sp-tls
cd "$BRIDGE_SP_ROOT/TLSRecognition"
LOPO_RETRAIN_MODELS=1 LOPO_RETRAIN_RNA_PCA=1 jupyter lab
```

Run the notebooks in this order:

| Order | Notebook | Computation | Panel |
| --- | --- | --- | --- |
| 1 | [Fig6b_protein.ipynb](TLSRecognition/Fig6b_protein.ipynb) | Patient-paired differential predicted protein abundance | Fig. 6b, protein |
| 2 | [Fig6b_rna_Fig6d.ipynb](TLSRecognition/Fig6b_rna_Fig6d.ipynb) | Matched RNA differential analysis and patient-paired CD8 Dice | Fig. 6b, RNA; Fig. 6d |
| 3 | [Fig6c.ipynb](TLSRecognition/Fig6c.ipynb) | P01 histology, CD8 RNA and predicted CD8 with TLS contours | Fig. 6c |
| 4 | [Fig6e.ipynb](TLSRecognition/Fig6e.ipynb) | Nested-LOPO protein and RNA-PCA classification; paired statistics | Fig. 6e |

The RNA notebook depends on the protein differential results. Setting both
environment switches refits the classifiers; without them, `Fig6e.ipynb` reads
the fold-score CSVs generated by an earlier classifier run. Models are saved
under `results/lopo_models/`, and
figures/statistics under `results/`. See the [TLS guide](TLSRecognition/README.md)
for the output SVG filenames and analysis definitions.

<a id="overview"></a>
## Workflow 7: Dataset displays and competition scores

These plots can be run after preparing measured data and images; they do not
depend on model training.

| Working directory | Notebook | Panel/output |
| --- | --- | --- |
| `result_evaluation/` | [ExtFig1a_STP_development.ipynb](result_evaluation/ExtFig1a_STP_development.ipynb), [ExtFig1a_STP_test.ipynb](result_evaluation/ExtFig1a_STP_test.ipynb) | Extended Data Fig. 1a: H&E, RNA and protein maps |
| `result_evaluation/` | [ExtFig5a.ipynb](result_evaluation/ExtFig5a.ipynb) | Extended Data Fig. 5a: spinal-cord maps |
| `result_evaluation/` | [Fig4a.ipynb](result_evaluation/Fig4a.ipynb) | Fig. 4a: Xenium image and molecular maps |
| `result_evaluation/` | [ExtFig1b_ExtFig5b_ExtFig6a.ipynb](result_evaluation/ExtFig1b_ExtFig5b_ExtFig6a.ipynb) | Extended Data Fig. 1b, 5b, 6a: RNA/protein abundance distributions |
| `result_evaluation/` | [Fig2b_ExtFig1c.ipynb](result_evaluation/Fig2b_ExtFig1c.ipynb) | Fig. 2b and Extended Data Fig. 1c: competition leaderboard |

Run the four spatial notebooks listed above to generate the spatial SVGs in
`DATA_DIRECTORY/`. They import shared plotting functions from
[`plot_spatial_qc_on_he.py`](result_evaluation/plot_spatial_qc_on_he.py).
The abundance notebook saves eight SVGs in
`figures/rna_protein_abundance_violin/`. The leaderboard notebook uses its
embedded score table and writes `stp_final_task_top10_scc_bar.svg` and
`stp_final_task_scc_heatmap.svg` in `result_evaluation/`.

<a id="figures"></a>
## Paper figures and panel-to-code index

The images below are manuscript previews. The linked notebooks regenerate their
computational panels as SVGs; the diagrams and panel assembly are static artwork.

### Figure 1 — Framework and core ablations

**Workflow:** [training](#training) → [evaluation](#benchmarks).
Panels **a–c** are framework, architecture and evaluation schematics.
Panels **d–e** come from the pretraining and core-module sections of
[Fig1-4_ExtFig3-8.ipynb](result_evaluation/Fig1-4_ExtFig3-8.ipynb).

![Figure 1: BRIDGE-SP framework and core ablations](.github/assets/Fig1.png)

### Figure 2 — STP challenge and brain benchmarks

**Workflows:** [training/evaluation](#benchmarks) and [competition scores](#overview).
Panels **a, c** are experimental/evaluation schematics; **b** is generated by
[Fig2b_ExtFig1c.ipynb](result_evaluation/Fig2b_ExtFig1c.ipynb); **d–e** by
[Fig1-4_ExtFig3-8.ipynb](result_evaluation/Fig1-4_ExtFig3-8.ipynb).

![Figure 2: STP leaderboard and brain benchmarks](.github/assets/Fig2.png)

### Figure 3 — Spinal-cord and cross-tissue benchmarks

**Workflow:** [training](#training) → [evaluation and spatial maps](#benchmarks).
Panel **a** is the dataset schematic. Panels **b–d** are generated by
[Fig1-4_ExtFig3-8.ipynb](result_evaluation/Fig1-4_ExtFig3-8.ipynb), using spinal-cord
in-sample predictions, `challenge_train` → `188374`, and
`188374` → `challenge_test`.

![Figure 3: Spinal-cord and cross-tissue benchmarks](.github/assets/Fig3.png)

### Figure 4 — Xenium prediction and CosMx cell classification

**Workflows:** [dataset display](#overview), [benchmarks](#benchmarks), and
[cell classification](#cell-classification). Panel **a** uses
[Fig4a.ipynb](result_evaluation/Fig4a.ipynb) for the image/molecular
maps, alongside schematic artwork. Panels **b–e** use
[Fig1-4_ExtFig3-8.ipynb](result_evaluation/Fig1-4_ExtFig3-8.ipynb);
**f** is the application schematic; **g–h** use
[Fig4gh.ipynb](CellClassification/Fig4gh.ipynb).

![Figure 4: Xenium prediction and CosMx cell classification](.github/assets/Fig4.png)

### Figure 5 — Spatial domains

**Workflow:** [Xenium predictions](#training) → [SpatialGlue and BANKSY](#spatialglue).
Panel **a** is the workflow schematic. Panels **b–d** use
[Fig5bcd.ipynb](SpatialGlue_tutorials/docs/source/Fig5bcd.ipynb).

![Figure 5: SpatialGlue and BANKSY spatial domains](.github/assets/Fig5.png)

### Figure 6 — TLS recognition

**Workflow:** [NSCLC prediction and TLS analysis](#tls).
Panel **a** is the application schematic. Panel **b** uses
[Fig6b_protein.ipynb](TLSRecognition/Fig6b_protein.ipynb) and
[Fig6b_rna_Fig6d.ipynb](TLSRecognition/Fig6b_rna_Fig6d.ipynb);
**c** uses [Fig6c.ipynb](TLSRecognition/Fig6c.ipynb);
**d** uses [Fig6b_rna_Fig6d.ipynb](TLSRecognition/Fig6b_rna_Fig6d.ipynb);
**e** uses [Fig6e.ipynb](TLSRecognition/Fig6e.ipynb).

![Figure 6: NSCLC TLS recognition](.github/assets/Fig6.png)

### Extended Data Figure 1 — STP dataset overview and leaderboard

**Workflow:** [dataset displays and competition scores](#overview).
Panel **a** uses the two `ExtFig1a_STP_*.ipynb` notebooks; **b** uses
[ExtFig1b_ExtFig5b_ExtFig6a.ipynb](result_evaluation/ExtFig1b_ExtFig5b_ExtFig6a.ipynb);
**c** uses [Fig2b_ExtFig1c.ipynb](result_evaluation/Fig2b_ExtFig1c.ipynb).

![Extended Data Figure 1: STP overview and leaderboard](.github/assets/ExtFig1.png)

### Extended Data Figure 2 — Competition ensemble schematic

This is the manuscript schematic of the competition training and ensemble
strategy. It has no plotting notebook.

![Extended Data Figure 2: Competition training and ensemble strategy](.github/assets/ExtFig2.png)

### Extended Data Figure 3 — Additional STP metrics

**Workflow:** [training](#training) → [benchmark evaluation](#benchmarks).
Panels **a–d** use [Fig1-4_ExtFig3-8.ipynb](result_evaluation/Fig1-4_ExtFig3-8.ipynb):
in-sample PCC/Moran's BV and cross-sample Top-10 PCC/Moran's BV.

![Extended Data Figure 3: Additional STP metrics](.github/assets/ExtFig3.png)

### Extended Data Figure 4 — STP cross-sample spatial predictions

**Workflow:** [cross-sample prediction](#training) → [spatial marker maps](#benchmarks).
Run the spatial-marker section of
[Fig1-4_ExtFig3-8.ipynb](result_evaluation/Fig1-4_ExtFig3-8.ipynb) for the
`challenge_train` → `challenge_test` setting.

![Extended Data Figure 4: STP spatial prediction maps](.github/assets/ExtFig4.png)

### Extended Data Figure 5 — Spinal-cord overview and additional metrics

**Workflows:** [dataset display](#overview) and [benchmark evaluation](#benchmarks).
Panel **a** uses [ExtFig5a.ipynb](result_evaluation/ExtFig5a.ipynb);
**b** uses [ExtFig1b_ExtFig5b_ExtFig6a.ipynb](result_evaluation/ExtFig1b_ExtFig5b_ExtFig6a.ipynb);
**c–e** use [Fig1-4_ExtFig3-8.ipynb](result_evaluation/Fig1-4_ExtFig3-8.ipynb).

![Extended Data Figure 5: Spinal-cord overview and metrics](.github/assets/ExtFig5.png)

### Extended Data Figure 6 — Additional Xenium evaluation

**Workflows:** [abundance distributions](#overview) and [benchmark evaluation](#benchmarks).
Panel **a** uses [ExtFig1b_ExtFig5b_ExtFig6a.ipynb](result_evaluation/ExtFig1b_ExtFig5b_ExtFig6a.ipynb);
**b–d** use [Fig1-4_ExtFig3-8.ipynb](result_evaluation/Fig1-4_ExtFig3-8.ipynb).

![Extended Data Figure 6: Additional Xenium evaluation](.github/assets/ExtFig6.png)

### Extended Data Figure 7 — Pretraining across evaluation settings

**Workflows:** [pretraining ablations](#training), [metric aggregation](#benchmarks),
and [SPATCH transfer](#spatch). Panel **a** uses the nine-setting pretraining section
of [Fig1-4_ExtFig3-8.ipynb](result_evaluation/Fig1-4_ExtFig3-8.ipynb);
**b–c** use [ExtFig7bc.ipynb](result_evaluation/ExtFig7bc.ipynb).

![Extended Data Figure 7: Pretraining and SPATCH transfer](.github/assets/ExtFig7.png)

### Extended Data Figure 8 — Component ablations

**Workflow:** [ablation training](#training) → [ablation evaluation](#benchmarks).
Panels **a–f** use [Fig1-4_ExtFig3-8.ipynb](result_evaluation/Fig1-4_ExtFig3-8.ipynb);
**g** uses [ExtFig8g.ipynb](result_evaluation/ExtFig8g.ipynb).

![Extended Data Figure 8: Component ablations](.github/assets/ExtFig8.png)
