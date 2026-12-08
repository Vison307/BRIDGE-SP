from common import (
    DATA,
    INCLUDE_PRIVATE,
    Path,
    mpl,
    np,
    output_dir,
    plt,
)  # Load H&E arrays and spatial plotting tools.

from matplotlib.patches import Rectangle  # Outline the measured spatial region.

OUTPUT_DIR = output_dir("overview")  # Group dataset H&E and molecular overview panels.

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.linewidth": 0.6,
        "figure.facecolor": "white",
        "svg.fonttype": "none",
    }
)

qc_cmap = plt.get_cmap("magma")  # Preserve the full-range molecular abundance colormap.


def rasterize_non_text(figure):
    """Rasterize every non-text artist while preserving editable SVG text.

    Args:
        figure (matplotlib.figure.Figure): H&E panels, spots, and colorbars.

    Returns:
        None. Non-text artists in the supplied figure are marked as rasterized.
    """
    for axis in figure.axes:
        axis.patch.set_rasterized(True)
        for patch in axis.patches:
            patch.set_rasterized(True)
        for line in axis.lines:
            line.set_rasterized(True)
        for collection in axis.collections:
            collection.set_rasterized(True)
        for image in axis.images:
            image.set_rasterized(True)
        for spine in axis.spines.values():
            spine.set_rasterized(True)  # Preserve the original colorbar-frame raster grouping.
        for tick in axis.xaxis.get_major_ticks() + axis.yaxis.get_major_ticks():
            tick.tick1line.set_rasterized(True)
            tick.tick2line.set_rasterized(True)


def draw_split_boundary(ax, boundary):
    """Draw the Xenium train/test boundary on one spatial panel.

    Args:
        ax (matplotlib.axes.Axes): Panel receiving the boundary.
        boundary (numpy.ndarray | None): Two endpoint arrays, present only for Xenium.

    Returns:
        None. The supplied axis is modified in place.
    """
    if boundary is not None:
        ax.plot(
            boundary[0],
            boundary[1],
            color="#00FFFF",
            linewidth=1.4,
            linestyle="--",
        )


def draw_wsi_panel(ax, image, extent, x, y, boundary=None):
    """Draw the complete H&E WSI and outline the measured spatial region.

    Args:
        ax (matplotlib.axes.Axes): Panel receiving the full WSI and bounding box.
        image (numpy.ndarray): Downsampled RGB pixels of the complete WSI.
        extent (numpy.ndarray): Full-resolution left, right, bottom, and top coordinates.
        x, y (numpy.ndarray): Spot or cell centers in full-resolution TIFF pixels.
        boundary (numpy.ndarray | None): Xenium train/test endpoints in pixels.

    Returns:
        None. The supplied axis is modified in place.
    """
    ax.imshow(image, extent=extent, origin="upper")
    measured_region = Rectangle(
        (x.min(), y.min()),
        x.max() - x.min(),
        y.max() - y.min(),
        fill=False,
        edgecolor="#D62728",
        linewidth=1.8,
    )
    ax.add_patch(measured_region)
    draw_split_boundary(ax, boundary)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_title("Original H&E WSI", fontsize=11, pad=6)
    ax.set_axis_off()


def draw_spatial_panel(
    ax,
    colorbar_ax,
    image,
    extent,
    x,
    y,
    values,
    title,
    colorbar_label,
    spot_size,
    boundary=None,
):
    """Overlay one spot-level value on an H&E image.

    Args:
        ax (matplotlib.axes.Axes): Panel receiving the H&E image and spot layer.
        colorbar_ax (matplotlib.axes.Axes): Axis reserved for the colorbar.
        image (numpy.ndarray): Downsampled RGB H&E crop.
        extent (numpy.ndarray): Full-resolution left, right, bottom, and top coordinates.
        x, y (numpy.ndarray): Spot centers in full-resolution pixels.
        values (numpy.ndarray): Per-spot color values.
        title (str): Panel title.
        colorbar_label (str): Label describing the spot color scale.
        spot_size (float): Scatter marker area in points squared.
        boundary (numpy.ndarray | None): Xenium train/test endpoints in pixels.

    Returns:
        None. The supplied axis is modified in place.
    """
    ax.imshow(image, extent=extent, origin="upper")
    points = ax.scatter(
        x,
        y,
        c=values,
        cmap=qc_cmap,
        s=spot_size,
        alpha=0.65,
        linewidths=0,
        rasterized=True,
    )
    draw_split_boundary(ax, boundary)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_title(title, fontsize=11, pad=6)
    ax.set_axis_off()
    colorbar = ax.figure.colorbar(points, cax=colorbar_ax)
    colorbar.set_label(colorbar_label, rotation=90)
    colorbar.outline.set_linewidth(0.5)


def plot_dataset(config: dict) -> Path:
    """Draw a dataset's H&E, RNA, and protein maps from bundled figure inputs.

    Args:
        config (dict): Dataset slug, display name, marker size, and SVG filename.
    Returns:
        Path: Saved three-panel dataset overview.
    Core responsibility:
        Preserve the source layout while sharing abundance values with the violin plots.
    """
    with np.load(
        DATA / "overview" / f"{config['slug']}.npz"
    ) as bundle:  # Load downsampled images and original coordinates.
        x, y = bundle["coords"].T  # Preserve the observation order shared with abundance values.
        wsi_image, wsi_extent = (
            bundle["wsi_image"],
            bundle["wsi_extent"],
        )  # Restore full-slide display pixels and extent.
        crop_image, crop_extent = (
            bundle["crop_image"],
            bundle["crop_extent"],
        )  # Restore the measured-region image crop.
        boundary = (
            bundle["boundary"] if bundle["boundary"].size else None
        )  # Restore the Xenium train/test separator.
    with np.load(
        DATA / "abundance" / f"{config['slug']}.npz"
    ) as bundle:  # Reuse the same per-observation values as the distribution plots.
        rna_values, protein_values = bundle[
            "values"
        ].T  # Read log10 RNA totals and mean protein abundance.
    panel_height = 4.0
    figure_height = 5.0
    wsi_width = panel_height * (wsi_extent[1] - wsi_extent[0]) / (wsi_extent[2] - wsi_extent[3])
    crop_width = (
        panel_height * (crop_extent[1] - crop_extent[0]) / (crop_extent[2] - crop_extent[3])
    )
    left_margin = 0.35
    panel_gap = 0.45
    colorbar_gap = 0.10
    colorbar_width = 0.13
    metric_gap = 0.78
    right_margin = 0.50
    figure_width = (
        left_margin
        + wsi_width
        + panel_gap
        + crop_width
        + colorbar_gap
        + colorbar_width
        + metric_gap
        + crop_width
        + colorbar_gap
        + colorbar_width
        + right_margin
    )
    figure = plt.figure(figsize=(figure_width, figure_height))
    panel_bottom = 0.35
    colorbar_height = panel_height * 0.72
    colorbar_bottom = panel_bottom + (panel_height - colorbar_height) / 2
    x_position = left_margin
    wsi_ax = figure.add_axes(
        [
            x_position / figure_width,
            panel_bottom / figure_height,
            wsi_width / figure_width,
            panel_height / figure_height,
        ]
    )
    x_position += wsi_width + panel_gap
    rna_ax = figure.add_axes(
        [
            x_position / figure_width,
            panel_bottom / figure_height,
            crop_width / figure_width,
            panel_height / figure_height,
        ]
    )
    x_position += crop_width + colorbar_gap
    rna_colorbar_ax = figure.add_axes(
        [
            x_position / figure_width,
            colorbar_bottom / figure_height,
            colorbar_width / figure_width,
            colorbar_height / figure_height,
        ]
    )
    x_position += colorbar_width + metric_gap
    protein_ax = figure.add_axes(
        [
            x_position / figure_width,
            panel_bottom / figure_height,
            crop_width / figure_width,
            panel_height / figure_height,
        ]
    )
    x_position += crop_width + colorbar_gap
    protein_colorbar_ax = figure.add_axes(
        [
            x_position / figure_width,
            colorbar_bottom / figure_height,
            colorbar_width / figure_width,
            colorbar_height / figure_height,
        ]
    )
    draw_wsi_panel(wsi_ax, wsi_image, wsi_extent, x, y, boundary)
    draw_spatial_panel(
        rna_ax,
        rna_colorbar_ax,
        crop_image,
        crop_extent,
        x,
        y,
        rna_values,
        "Total RNA counts",
        "log10(total RNA counts + 1)",
        config["spot_size"],
        boundary,
    )
    draw_spatial_panel(
        protein_ax,
        protein_colorbar_ax,
        crop_image,
        crop_extent,
        x,
        y,
        protein_values,
        "Mean protein signal",
        "log10(mean protein signal + 1)",
        config["spot_size"],
        boundary,
    )
    figure.suptitle(f'{config["name"]}: spot-level QC on H&E (n = {len(x):,})', fontsize=14)
    rasterize_non_text(figure)
    figure.savefig(OUTPUT_DIR / config["output"], format="svg", dpi=200, bbox_inches="tight")
    plt.close(figure)
    return (OUTPUT_DIR / config["output"]).resolve()


DATASETS = [
    {
        "slug": "challenge_train",
        "name": "Challenge train",
        "spot_size": 2.2,
        "output": "challenge_train_spatial_qc_on_he.svg",
    },
    {
        "slug": "challenge_test",
        "name": "Challenge test",
        "spot_size": 2.2,
        "output": "challenge_test_spatial_qc_on_he.svg",
    },
    {"slug": "xenium", "name": "Xenium", "spot_size": 1.0, "output": "xenium_spatial_qc_on_he.svg"},
]  # Keep only displayed dataset configuration.
if INCLUDE_PRIVATE:  # Add the spinal-cord overview from local image and observation arrays.
    DATASETS.insert(
        2,
        {
            "slug": "spinal_cord",
            "name": "188374 (26 um)",
            "spot_size": 4.0,
            "output": "glioma_sp_188374_26um_spatial_qc_on_he.svg",
        },
    )  # Preserve the original dataset order and plotting parameters.
for config in DATASETS:  # Render one overview per dataset.
    print(plot_dataset(config))  # Report the generated SVG path.
