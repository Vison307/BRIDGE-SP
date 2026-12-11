SpatialGlue benchmark and figure generation
===========================================

This directory contains the SpatialGlue Xenium integration benchmark used to
compare measured protein with protein predictions from BRIDGE-SP and the other
methods. The executable analysis is the following notebook:

``docs/source/Fig5bcd.ipynb``

Environment setup
-----------------

The environment was exported from the Conda environment used for the analysis.
Create it and register its Jupyter kernel with:

.. code-block:: bash

   cd SpatialGlue_tutorials
   conda env create -f environment.yaml
   conda activate SpatialGlue
   python -m pip install scikit-misc
   python -m ipykernel install --user --name SpatialGlue --display-name "Python (SpatialGlue)"

If ``SpatialGlue`` already exists, update it instead:

.. code-block:: bash

   conda env update -n SpatialGlue -f environment.yaml --prune
   conda activate SpatialGlue
   python -m pip install scikit-misc

Data and prediction paths
-------------------------

Use the Xenium BRIDGE-SP predictions generated in Workflow 1 of the main guide
and the external baseline results. Open section **2. Input paths and method
definitions** and set the paths for the local checkout:

- ``rna_path``: Xenium test H5AD file.
- ``pathology_path``: the ``Xenium_V1_Human_Kidney_FFPE_Protein_updated_annotation.geojson`` file.
- every ``method_configs[*]['path']``: the corresponding prediction CSV under
  ``result_evaluation/``.

The BANKSY and final spatial-display cells also contain input paths for
RNA, H&E and pathology annotations. Update those paths before running the cells.

Run the notebook and generate figures
-------------------------------------

Interactive execution:

.. code-block:: bash

   conda activate SpatialGlue
   cd SpatialGlue_tutorials
   jupyter lab "docs/source/Fig5bcd.ipynb"

Select the ``Python (SpatialGlue)`` kernel and run all cells in order.

For non-interactive execution from the command line:

.. code-block:: bash

   conda activate SpatialGlue
   cd SpatialGlue_tutorials/docs/source
   jupyter nbconvert \
     --to notebook \
     --execute \
     --inplace \
     --ExecutePreprocessor.kernel_name=SpatialGlue \
     --ExecutePreprocessor.timeout=-1 \
     "Fig5bcd.ipynb"

The notebook samples 100,000 Xenium cells and trains SpatialGlue independently
for each protein source. GPU execution is recommended.

Generated outputs
-----------------

After all cells finish, the main outputs are written under ``docs/source/``:

- ``figures/xenium_all_methods/``: the combined spatial-domain panel,
  modality-weight plots and the NMI/ARI comparison.
- ``spatialglue_cluster_labels/xenium_all_methods/``: per-method cluster labels,
  the combined aligned labels and NMI/ARI values.
- ``spatialglue_cell_weights/xenium_all_methods/``: per-cell RNA and protein
  modality weights.

BRIDGE-SP training
------------------

BRIDGE-SP uses the separate ``scconcept`` environment. See
``../stp-challenge-260319/README.md`` for private spinal cord training and
external-test commands.
