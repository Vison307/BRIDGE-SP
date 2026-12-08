# BRIDGE-SP Manuscript Figures

Plotting code for 59 BRIDGE-SP manuscript figure outputs, with public data for 55.
This is a standalone figure-reproduction package, not the training repository.
The default run uses bundled inputs; no HPC connection, model checkpoint, GPU,
or original project directory is needed.

The manuscript has not yet undergone peer review. Private spinal-cord H&E
images, observation-level abundance values, and spatial arrays are not
distributed. Protein-level summary metrics, aggregate statistics, and
cross-tissue evaluation results are included. Main Fig. 3d and Supp Fig. 5a-b
retain their plotting code and input paths, but their data files are not bundled.

## Run

Use Python 3.11-3.13. The package was tested with Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python reproduce_figures.py
python -m unittest discover -s tests -v
```

SVGs are written to `figures/`. Text remains editable. Arial is used in the
original abundance and P01 panels; installing Arial preserves their typography.
Matplotlib substitutes an available font when Arial is absent.

To redraw selected groups:

```bash
python reproduce_figures.py leaderboard tls tls_spatial tls_lopo
```

## Private Inputs

The following local paths are retained for Main Fig. 3d and Supp Fig. 5a-b.
All four files and generated figures are excluded by `.gitignore`.

| Local Input Path | Paper Panel |
| --- | --- |
| `data/spatial/challenge_train_to_188374.npz` | Main 3d |
| `data/spatial/188374_to_challenge_test.npz` | Main 3d |
| `data/overview/spinal_cord.npz` | Supp 5a |
| `data/abundance/spinal_cord.npz` | Supp 5a-b |

With these files available locally, include the private panels explicitly:

```bash
python reproduce_figures.py --include-private
BRIDGE_SP_INCLUDE_PRIVATE=1 python -m unittest discover -s tests -v
```

This renders all 59 outputs. To rerun only the three affected groups, use
`python reproduce_figures.py spatial abundance overview --include-private`.
The default command renders only the 55 public-data outputs, even when private
files are present. Selecting private panels requires all four files; the scripts
read the listed paths directly and do not download or replace missing data.

## Export Settings

Benchmark and marker-spatial plots default to 300 dpi for raster layers embedded
inside SVG. The original 1200 dpi export setting can be selected with
`FIGURE_DPI=1200 python reproduce_figures.py benchmark spatial`.
Other groups retain their original export resolutions. Numeric results do not
depend on this setting.

## Figure Index

`figure_manifest.csv` maps each output to its paper panel, plotting script, and
input files. Its `svg_text_sha256` column records the complete ordered text of
the original source SVG, including statistical annotations. Supplementary
figures are called "Extended Data Figures" in the paper PDF; the manifest uses
`Supp Fig.` for the same numbering. The `access` column marks the four outputs
that require private input files; all other rows use bundled public data.

| Group | Paper Panels |
| --- | --- |
| `leaderboard` | Main 2b; Supp 1c |
| `benchmark` | Main 1d-e, 2d-e, 3b-c, 4b-d; Supp 3, 5c-e, 6b-d, 7, 8a |
| `spatial` | Main 3d (private inputs), 4e; Supp 4 |
| `abundance` | Supp 1b, 5b (private inputs), 6a |
| `overview` | Supp 1a, 5a (private inputs); image components of Main 4a |
| `spatch` | Supp 8b-c |
| `cosmx` | Main 4g-h |
| `spatialglue` | Main 5b-d |
| `tls`, `tls_spatial`, `tls_lopo` | Main 6b-e |

Excluded schematic panels are Main 1a-c, 2a/c, 3a, 4f, 5a, 6a, and Supp 2.
Main 4a includes the tissue and molecular image components, not the assembled
workflow layout. Final page assembly and manually added region boxes in Main
3d, Main 4e, and Supp 4 are also excluded. The underlying plots for these panels
are implemented; Main 3d requires local private inputs. Main 5d retains its
scripted ROI layout, and Main 6c retains the registered TLS reference boundaries.

## Data And Provenance

- `data/benchmark/`: original per-protein five-fold means, plotted point
  estimates, confidence intervals, and paired tests. Repeated values from
  multiple panel exports are stored once. This includes the approved
  spinal-cord and cross-tissue summary results, not per-observation measurements.
- `data/spatial/`: selected Challenge and Xenium markers after the original
  quantile transformation, with their plotting coordinates. NPZ files are
  losslessly compressed and contain no pickled objects.
- `data/abundance/`: per-observation `log10(total RNA counts + 1)` and
  `log10(mean protein abundance + 1)` for Challenge and Xenium, shared by violin
  and overview plots. No spinal-cord observations are bundled.
- `data/overview/`: Challenge and Xenium observation coordinates, downsampled
  H&E display images, crop extents, and the Xenium train/test boundary.
- `data/leaderboard/`: original nine-team, 44-protein challenge leaderboard,
  including the official top-10 SCC means.
- `data/spatch/`: 210 pretrained pair-level protein medians and the original
  pair-cluster bootstrap summaries for three transfer classes.
- `data/cosmx/`: 16 outer-fold patient results for two protein sources and two
  classification tasks, recovered from the patient-point vector coordinates in
  the two original SVGs. Patient identities follow the original script's point
  order. The original patient table was not saved, and refitting did not recover
  identical scores. These are figure-recovered values with approximately
  1e-9 coordinate precision, not the original full-precision classifier output.
  The original plotting code recomputes means and bootstrap intervals from them.
- `data/spatialglue/`: original sampled-cell coordinates, aligned labels,
  NMI/ARI scores, the three displayed modality-weight matrices, pathology
  boundaries, and the displayed H&E crop. No SpatialGlue or BANKSY refitting.
- `data/tls/`: protein effects, matched-RNA effects, paired CD8 Dice, displayed
  P01 arrays, and the two manuscript LOPO groups. RNA BH-FDR values retain the
  original all-QC-gene correction. LOPO intervals retain the original seeded
  bootstrap sequence, without bundling unrelated RNA control groups.

Plotting bodies were extracted from the existing notebooks under
`result_evaluation/`, `result_evaluation/DATA_DIRECTORY/`,
`SpatialGlue_tutorials/docs/source/`, `CellClassification/`, and `CellClassification/NSCLC/`.
Raw-data loading was replaced with the bundled figure tables and arrays;
notebook previews and duplicate table exports were removed.

The package redraws panels from the analysis results. It does not retrain models
or recompute the full experiment from raw observations. Existing preprocessing
choices remain reflected in those results, including the cTPNet/SPIDER CLR
handling, DGAT/SToFM negative-value clipping, and Nicheformer missing-value fill.

Model checkpoints, full prediction directories, raw H5AD/WSI files, runtime
benchmarks, exploratory branch-contribution analyses, alternate unused figures,
notebook outputs, and source-repository Git history are not included.

## Verification

Run the complete rendering command before running the tests. The eight tests
check panel coverage, all 30 bundled input files, the 55 public-data SVGs, original SVG
text fingerprints, recomputed benchmark summaries, manuscript sample sizes,
14-patient TLS means and paired tests, plotting-code structure, and the private
input paths and ignore rules. Full local verification additionally checks the
four private inputs and four corresponding outputs, including 49,273 spinal-cord
observations. The public-data tests do not need private input files.

Both rendering modes were executed on 2026-12-08. All 55 public-data outputs
and the four additional private-data outputs matched the original source SVGs
in structure after excluding generation metadata. The retained benchmark tables
are unchanged, including the spinal-cord and cross-tissue summary results. For the figure-recovered
CosMx data, patient points and confidence intervals agree with the original
source SVGs within 0.000002 pt after aligning chart origins.

Plotting scripts use explicit imports, documented helpers, and panel-level
sections. Notebook preview placeholders, unused analysis configuration,
redundant closing calls, and missing-data fallbacks have been removed.
Verification assertions live in `tests/`, separately from the plotting code.

## GitHub

Commit the bundled `data/`, `scripts/`, `tests/`, manifest, requirements, and this README.
Generated `figures/`, Python caches, and virtual environments are ignored.
All bundled files are below 25 MiB, so they fit within GitHub's
[regular file-size limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
without Git LFS. Remote commits and pushes are separate from figure generation.

This release starts from a new root commit containing only the sanitized
package, with later commits retaining private-panel code and paths only.
No previous source-repository commits, notebooks, notebook outputs, private spatial
arrays, or private H&E images are included in its history. The complete local
research project remains unchanged. Publishing to an existing repository
was completed by replacing its old history. Keep future commits on this
sanitized branch; do not merge the previous research-repository history.
