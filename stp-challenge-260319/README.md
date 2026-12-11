# BRIDGE-SP training

This directory contains the BRIDGE-SP implementation, configurations,
and SLURM scripts. Sample `188374` is the private spinal cord dataset used for
the main five-split experiments and ablations.

## Environment setup

The `scconcept` environment was exported from the environment used for these
experiments:

```bash
conda env create -f environment.yaml
conda activate scconcept
python -m pip install scikit-misc
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
python -m pip install --no-deps -e .
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

If the environment already exists:

```bash
conda env update -n scconcept -f environment.yaml --prune
conda activate scconcept
python -m pip install scikit-misc
python -m pip install --no-deps -e .
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

The scConcept `Corpus-30M` model is downloaded into `cache/` on first use when
it is not already available locally.

## Repository structure

- `prepare_spatch_common_genes.ipynb`: align the fifteen SPATCH RNA panels and combine measured proteins into the training H5AD files.
- `prepare_cosmx_gene_intersection.ipynb`: select the Antonio 977-gene panel from the full breast dataset before GENCODE mapping.
- `split_test.ipynb`: generate the five spatial train/test partitions for the STP datasets and spinal cord sample.
- `split_he_patch.ipynb`: generate barcode-named H&E patches from registered images and H5AD coordinates.
- `configs/`: experiment configurations.
- `scripts/`: main private spinal cord and challenge-dataset SLURM scripts.
- `scripts-ablation/`: private spinal cord ablation scripts.
- `models/`, `datasets/`, `experiments/`: BRIDGE-SP training implementation.
- `src/concept/`: scConcept runtime implementation.
- `train_adaptive_neighborhood_rgb_resnet.py`: training and final-test entry
  point.
- `test_adaptive_neighborhood_external_rgb_resnet.py`: external-test entry
  point for a saved checkpoint.

## Data layout

Run `split_test.ipynb` for `challenge_train`, `challenge_test` and `188374`,
then generate the H&E patch directories with `split_he_patch.ipynb`. Use the
dataset paths in [Section 1.0 of the main guide](../README.md#10-generate-spatial-splits-and-he-patches).
The layout below shows the generated splits and patches alongside the Xenium
tissue-region H5AD files. The three full-sample links reuse the starting H5AD
files in `result_evaluation/DATA_DIRECTORY/`; create them with the commands in
Section 1.0 of the main guide. Training creates the validation split internally.

```text
data/
├── challenge_train.h5ad             # link to the full STP development sample
├── challenge_test.h5ad              # link to the full STP test sample
├── glioma_sp_188374_26um.h5ad        # link to the full spinal cord sample
├── splits_188374/                    # private spinal cord, five train/test splits
├── he_patches_188374_test_224/       # private spinal cord H&E patches
├── splits_challenge_test/
├── challenge_test_patches_224/
├── splits_challenge_train/
├── challenge_train_patches_224/
├── xenium_train.h5ad
├── xenium_test.h5ad
└── he_patches_xenium_224/
```

## Train the private spinal cord model

The main model is trained separately on splits 1 through 5. Submit one split
with:

```bash
conda activate scconcept
sbatch scripts/submit-188374-adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias.sh 1
```

Replace `1` with a split number from `1` to `5`. The script selects
`data/splits_188374/train_split<SPLIT>.h5ad` and
`data/splits_188374/test_split<SPLIT>.h5ad` automatically.

Run the same configuration without SLURM:

```bash
conda activate scconcept
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python train_adaptive_neighborhood_rgb_resnet.py \
  --config configs/splits_188374_adaptive_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias.yaml \
  --train_h5ad_path data/splits_188374/train_split1.h5ad \
  --test_h5ad_path data/splits_188374/test_split1.h5ad
```

Use the corresponding script under `scripts-ablation/` for the LSTM,
mean-aggregation, no-alignment, no-pretraining, alignment-weight, and
branch-removal ablations.

## Additional paper experiments

The full RNA + H&E model is displayed as `BRIDGE-SP`; the RNA-only model is
displayed as `BRIDGE-SP (w/o HE)`. Baseline probes are displayed as
`Nicheformer (MLP)` and `SToFM (MLP)`.

- Branch removal: the `no_lstm_no_he_prompt` and `no_sc_no_he_prompt`
  configurations, model classes, and training/external-test scripts are included
  under `configs/`, `models/`, and `scripts-ablation/`.
- Brain-dataset pretraining ablations: the `splits_challenge_train` and
  `splits_challenge_test` configurations ending in `spatial_bias_no_pretrain`
  have matching scripts in `scripts-ablation/`.
- SPATCH: `scripts/submit-spatch-adaptive_rgb_resnet-*.sh` and
  `scripts/submit-adaptive_external_test_spatch_rgb_resnet-*.sh` cover training
  and external testing, with and without pretraining.
- CosMx: `configs/splits_cosmx_human_breast_ffpe_b1_gene_intersection_adaptive_rgb_resnet-no_he_no_he_prompt_in_sc_he_projection_neck_spatial_bias.yaml`
  uses `STPTripleBranchDataModuleNoRGBPatchMulti` and the GENCODE v38 inputs.
  Run `scripts/submit-cosmx_human_breast_ffpe_b1_gencode_v38.sbatch` for training
  and `scripts/submit-adaptive_external_test_cosmx_antonio_gencode_v38.sbatch`
  for the predictions used by the cell-classification notebooks.
- NSCLC: `test_adaptive_neighborhood_external_rgb_resnet_extract_fused_features.py`
  exports fused representations and protein predictions; the matching
  `scripts/submit-adaptive_external_test_NSCLC_ICB_Zhang_*.sh` script runs the
  cohort inference.

Set the dataset and checkpoint paths, SLURM account, and partition for your
compute environment before submitting jobs.

## Final test after training

`train_adaptive_neighborhood_rgb_resnet.py` automatically evaluates the best
checkpoint after training whenever `test_h5ad_path` is set. With EMA enabled,
the best EMA weights are loaded before `trainer.test()` runs. Predictions are
saved as:

```text
lightning_logs/<run_id>/test_predictions.csv
```

The CSV contains one row per test barcode and one column per predicted protein.

## External test

External testing is a separate inference step and does not perform training.
For the five spinal-cord-to-STP-test transfers, submit:

```bash
conda activate scconcept
sbatch scripts/submit-adaptive_external_test_rgb_resnet-no_he_prompt_in_sc_he_projection_neck_spatial_bias.sh 1,2,3,4,5 188374 challenge_test
```

For each split, the script selects the most recently modified matching training
run and the saved checkpoint with the highest `val/spearman_ema` in
`checkpoints/lightning_logs/version_0/metrics.csv`. The component-ablation,
SPATCH and NSCLC submission scripts also select checkpoints automatically when
the optional checkpoint argument is omitted. The CosMx submission script uses
its explicit `base_dir` and `checkpoint_path` settings.

To run a specific checkpoint directly, supply its complete path and the training
run directory:

```bash
conda activate scconcept
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python test_adaptive_neighborhood_external_rgb_resnet.py \
  --config "configs/<training-config>.yaml" \
  --checkpoint-path "lightning_logs/<run_id>/checkpoints/<checkpoint-relative-path>" \
  --base-dir "lightning_logs/<run_id>" \
  --external-test-h5ad-path "data/<external-test>.h5ad" \
  --rgb-patch-dir "data/<external-test-patches>" \
  --output-dir "lightning_logs/<run_id>/external_test_output" \
  --verbose
```

`--config` must be the configuration used to train the checkpoint. Set
`--base-dir` to the training run containing `gene_names.txt`, `num_hvg.txt`,
`protein_preprocessor.pkl` and the saved training reference H5AD files.
`<checkpoint-relative-path>` includes any subdirectory below `checkpoints/`,
for example `step=123-val/spearman_ema=0.8000.ckpt`.
For a no-H&E model, omit
`--rgb-patch-dir`.

Predictions are saved as `external_test_predictions.csv` in the output
directory. If the external H5AD contains the expected protein ground truth,
per-protein and summary metrics are also saved under
`external_test_output/per_protein_metrics/`.
