from common import (
    DATA,
    INCLUDE_PRIVATE,
    np,
    output_dir,
    pd,
    plt,
    sns,
)  # Draw selected distributions.

DATASET_SLUGS = {
    "Challenge Train": "challenge_train",
    "Challenge Test": "challenge_test",
    "Xenium": "xenium",
}
if INCLUDE_PRIVATE:  # Add the locally available spinal-cord distributions.
    DATASET_SLUGS["Spinal Cord"] = "spinal_cord"  # Resolve data/abundance/spinal_cord.npz.


MODALITY_COLORS = {"RNA Expression": "#80b1d3", "Protein Abundance": "#fb8072"}


MODALITY_SLUGS = {"RNA Expression": "rna_expression", "Protein Abundance": "protein_abundance"}


OUTPUT_DIR = output_dir("abundance")  # Save the selected supplementary panels.
abundance_by_dataset = {}  # Preserve the source dataset order.
for label, slug in DATASET_SLUGS.items():  # Read the two plotted distributions per dataset.
    with np.load(
        DATA / "abundance" / f"{slug}.npz"
    ) as bundle:  # Open the lossless numeric archive.
        abundance_by_dataset[label] = pd.DataFrame(
            bundle["values"], columns=list(MODALITY_COLORS)
        )  # Restore RNA and protein column labels.


def draw_distribution(
    ax: plt.Axes, values: pd.Series, modality: str, observation_count: int
) -> None:
    """Draw one colored violin with a white box plot overlay.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target subplot for the distribution.
    values : pd.Series
        Per-bin log10-transformed abundance values.
    modality : str
        ``RNA Expression`` or ``Protein Abundance``; selects labels and colors.
    observation_count : int
        Number of bins or cells represented by the distribution.

    Returns
    -------
    None
        The supplied axes are modified in place.

    Core responsibility
    -------------------
    Render one publication-style violin and expose its median and interquartile range with an overlaid box plot.
    """
    # Draw the kernel-density violin in the modality-specific color.
    sns.violinplot(
        y=values,
        color=MODALITY_COLORS[modality],
        saturation=1,
        inner=None,
        cut=0,
        width=0.88,
        linewidth=0,
        bw_adjust=0.8,
        gridsize=200,
        ax=ax,
    )
    # Overlay a compact white box, black median, and whiskers as in the reference figure.
    sns.boxplot(
        y=values,
        width=0.15,
        showfliers=False,
        boxprops={"facecolor": "white", "edgecolor": "#4d4d4d", "linewidth": 0.9, "zorder": 3},
        medianprops={"color": "#4d4d4d", "linewidth": 1.2, "zorder": 4},
        whiskerprops={"color": "#4d4d4d", "linewidth": 0.8, "zorder": 4},
        capprops={"color": "#4d4d4d", "linewidth": 0.8, "zorder": 4},
        ax=ax,
    )
    # Place the modality and sample size together below the violin.
    ax.set_xlabel(f"{modality}\nn = {observation_count:,} bins")
    # Use the transformation-specific vertical label for the selected modality.
    ax.set_ylabel(
        "log10(total RNA counts + 1)"
        if modality == "RNA Expression"
        else "log10(mean protein abundance + 1)"
    )
    # Remove the unused categorical tick beneath the single violin.
    ax.set_xticks([])
    # Remove background grids for a clean distribution panel.
    ax.grid(False)
    # Keep only the left and bottom axes visible.
    ax.spines[["top", "right"]].set_visible(False)


# Preserve labels as editable SVG text instead of Matplotlib glyph-path references.
plt.rcParams["svg.fonttype"] = "none"
# Use Arial consistently so design software can outline the text without font substitution.
sns.set_theme(
    style="ticks",
    context="paper",
    rc={"font.family": "Arial", "font.sans-serif": ["Arial"], "axes.linewidth": 0.8},
)
# Collect the output paths for a compact completion report.
figure_paths = []

# Create an independent figure for every dataset and every modality.
for dataset_name, abundance_df in abundance_by_dataset.items():
    # Separate RNA and protein rather than placing them in a shared canvas.
    for modality in MODALITY_COLORS:
        # Create a new single-panel canvas for exactly one distribution.
        fig, ax = plt.subplots(figsize=(3.0, 4.2), dpi=160)
        # Draw the selected dataset-modality distribution.
        draw_distribution(ax, abundance_df[modality], modality, len(abundance_df))
        # Identify the dataset at the top of its standalone figure.
        ax.set_title(dataset_name, fontsize=11, fontweight="bold", pad=10)
        # Use one descriptive SVG filename per independent figure.
        figure_path = (
            OUTPUT_DIR / f"{DATASET_SLUGS[dataset_name]}_{MODALITY_SLUGS[modality]}_violin.svg"
        )
        # Balance the margins around the single violin.
        fig.tight_layout()
        # Save only the current dataset-modality figure.
        fig.savefig(figure_path, format="svg", bbox_inches="tight")
        plt.close(fig)  # Release the exported figure.
        # Record its path for the final report.
        figure_paths.append(figure_path)

# Print the independent figure paths after successful rendering.
for figure_path in figure_paths:
    # Emit one saved SVG path per line.
    print(figure_path)
