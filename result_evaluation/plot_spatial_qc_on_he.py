from pathlib import Path

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import tifffile


DATA_DIR = Path(__file__).resolve().parent / "DATA_DIRECTORY"  # Locate spatial-plot H5AD, H&E and SVG files.

DATASETS = [
    {
        "h5ad": DATA_DIR / "challenge_train.h5ad",
        "tif": DATA_DIR / "challenge_train_he.tif",
        "name": "Challenge train",
        "output": DATA_DIR / "challenge_train_spatial_qc_on_he.svg",
        "metadata": [
            "in_tissue",
            "array_row",
            "array_col",
            "pxl_row_in_fullres",
            "pxl_col_in_fullres",
            "split",
        ],
        "spot_size": 2.2,
    },
    {
        "h5ad": DATA_DIR / "challenge_test.h5ad",
        "tif": DATA_DIR / "challenge_test_he.tif",
        "name": "Challenge test",
        "output": DATA_DIR / "challenge_test_spatial_qc_on_he.svg",
        "metadata": [
            "in_tissue",
            "array_row",
            "array_col",
            "pxl_row_in_fullres",
            "pxl_col_in_fullres",
        ],
        "spot_size": 2.2,
    },
    {
        "h5ad": DATA_DIR / "glioma_sp_188374_26um.h5ad",
        "tif": DATA_DIR / "188374.tif",
        "name": "188374 (26 um)",
        "output": DATA_DIR / "glioma_sp_188374_26um_spatial_qc_on_he.svg",
        "metadata": [
            "in_tissue",
            "array_row",
            "array_col",
            "pxl_row_in_fullres",
            "pxl_col_in_fullres",
        ],
        "spot_size": 4.0,
    },
    {
        "h5ad": DATA_DIR / "xenium.h5ad",
        "tif": DATA_DIR / "xenium.tif",
        "name": "Xenium",
        "output": DATA_DIR / "xenium_spatial_qc_on_he.svg",
        "metadata": [
            "pxl_col_in_fullres",
            "pxl_row_in_fullres",
            "x_centroid",
            "y_centroid",
            "split",
        ],
        "spot_size": 1.0,
        "show_split_boundary": True,
    },
]


mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.linewidth": 0.6,
        "figure.facecolor": "white",
        "svg.fonttype": "none",
    }
)
qc_cmap = plt.get_cmap("magma")


def rasterize_non_text(figure):
    """Rasterize every non-text artist while preserving editable SVG text.

    Args:
        figure: Matplotlib figure containing H&E images, spots, and colorbars.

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
            spine.set_rasterized(True)
        for tick in axis.xaxis.get_major_ticks() + axis.yaxis.get_major_ticks():
            tick.tick1line.set_rasterized(True)
            tick.tick2line.set_rasterized(True)


def load_spot_values(h5ad_path, metadata_columns):
    """Load spot coordinates and QC values.

    Args:
        h5ad_path: Path to an h5ad file whose X matrix contains RNA counts.
        metadata_columns: obs columns that must not be treated as protein signals.

    Returns:
        x, y: Spot centers in full-resolution TIFF pixel coordinates.
        rna_values: log10(total RNA counts + 1) for every spot.
        protein_values: log10(mean protein signal + 1) for every spot.
    """
    adata = ad.read_h5ad(h5ad_path, backed="r")
    protein_columns = adata.obs.columns[~adata.obs.columns.isin(metadata_columns)]
    x = adata.obs["pxl_col_in_fullres"].to_numpy(copy=True)
    y = adata.obs["pxl_row_in_fullres"].to_numpy(copy=True)
    protein_mean = adata.obs[protein_columns].mean(axis=1).to_numpy()
    rna_total = np.empty(adata.n_obs, dtype=np.float64)

    for start in range(0, adata.n_obs, 50_000):
        end = min(start + 50_000, adata.n_obs)
        rna_total[start:end] = np.asarray(adata.X[start:end].sum(axis=1)).ravel()

    adata.file.close()
    return x, y, np.log10(rna_total + 1), np.log10(protein_mean + 1)


def load_he_crop(tif_path, x, y, margin_fraction=0.05, max_side=2_400):
    """Read a downsampled H&E crop around all spots without loading the full TIFF.

    Args:
        tif_path: Path to the full-resolution H&E TIFF.
        x, y: Spot centers in the TIFF pixel coordinate system.
        margin_fraction: Extra crop margin as a fraction of the spot extent.
        max_side: Maximum pixel length of the returned crop's longer side.

    Returns:
        image_crop: RGB H&E crop downsampled for plotting.
        extent: Full-resolution (left, right, bottom, top) plot coordinates.
    """
    image = tifffile.memmap(tif_path, mode="r")
    image_height, image_width = image.shape[:2]
    x_margin = (x.max() - x.min()) * margin_fraction
    y_margin = (y.max() - y.min()) * margin_fraction
    x0 = max(0, int(np.floor(x.min() - x_margin)))
    x1 = min(image_width, int(np.ceil(x.max() + x_margin)))
    y0 = max(0, int(np.floor(y.min() - y_margin)))
    y1 = min(image_height, int(np.ceil(y.max() + y_margin)))
    step = max(1, int(np.ceil(max(x1 - x0, y1 - y0) / max_side)))
    image_crop = np.asarray(image[y0:y1:step, x0:x1:step]).copy()
    return image_crop, (x0, x1, y1, y0)


def load_he_wsi(tif_path, max_side=2_400):
    """Read a downsampled view of the complete H&E WSI.

    Args:
        tif_path: Path to the full-resolution H&E TIFF.
        max_side: Maximum pixel length of the returned WSI's longer side.

    Returns:
        image_wsi: Downsampled RGB image containing the complete WSI.
        extent: Full-resolution (left, right, bottom, top) WSI coordinates.
    """
    image = tifffile.memmap(tif_path, mode="r")
    image_height, image_width = image.shape[:2]
    step = max(1, int(np.ceil(max(image_width, image_height) / max_side)))
    image_wsi = np.asarray(image[::step, ::step]).copy()
    return image_wsi, (0, image_width, image_height, 0)


def load_xenium_split_boundary(h5ad_path):
    """Map the Xenium train/test centroid boundary to full-resolution pixels.

    Args:
        h5ad_path: Path to Xenium h5ad containing split, centroid, and pixel data.

    Returns:
        boundary_x, boundary_y: Two endpoint arrays describing the train/test
            boundary in full-resolution TIFF pixel coordinates.
    """
    adata = ad.read_h5ad(h5ad_path, backed="r")
    obs = adata.obs[
        [
            "split",
            "x_centroid",
            "y_centroid",
            "pxl_col_in_fullres",
            "pxl_row_in_fullres",
        ]
    ]
    train_x_max = obs.loc[obs["split"] == "train", "x_centroid"].max()
    test_x_min = obs.loc[obs["split"] == "test", "x_centroid"].min()
    boundary_centroid_x = (train_x_max + test_x_min) / 2
    centroid_design = np.column_stack(
        [obs["x_centroid"], obs["y_centroid"], np.ones(adata.n_obs)]
    )
    pixel_coordinates = obs[
        ["pxl_col_in_fullres", "pxl_row_in_fullres"]
    ].to_numpy()
    centroid_to_pixel = np.linalg.lstsq(
        centroid_design, pixel_coordinates, rcond=None
    )[0]
    boundary_centroids = np.array(
        [
            [boundary_centroid_x, obs["y_centroid"].min(), 1],
            [boundary_centroid_x, obs["y_centroid"].max(), 1],
        ]
    )
    boundary_pixels = boundary_centroids @ centroid_to_pixel
    adata.file.close()
    return boundary_pixels[:, 0], boundary_pixels[:, 1]


def draw_split_boundary(ax, boundary):
    """Draw the Xenium train/test boundary on one spatial panel.

    Args:
        ax: Matplotlib axis receiving the boundary.
        boundary: Tuple containing boundary x and y endpoint arrays, or None.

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
        ax: Matplotlib axis that receives the full WSI and bounding box.
        image: Downsampled RGB image containing the complete WSI.
        extent: Full-resolution plot coordinates for the WSI.
        x, y: Spot or cell centers in full-resolution TIFF pixel coordinates.
        boundary: Optional Xenium train/test boundary in pixel coordinates.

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
        ax: Matplotlib axis that receives the H&E image and spot layer.
        colorbar_ax: Matplotlib axis reserved for the panel's colorbar.
        image: Downsampled RGB H&E crop.
        extent: Full-resolution plot coordinates for the H&E crop.
        x, y: Spot centers in full-resolution pixel coordinates.
        values: Numeric value used to color each spot.
        title: Panel title.
        colorbar_label: Label describing the spot color scale.
        spot_size: Scatter marker area in points squared.
        boundary: Optional Xenium train/test boundary in pixel coordinates.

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


def plot_dataset(config):
    """Create the WSI, RNA, and protein spatial QC image for one dataset.

    Args:
        config: Dictionary containing input paths, display name, metadata columns,
            marker size, and output path.

    Returns:
        Path: Absolute path to the SVG written to config["output"].
    """
    x, y, rna_values, protein_values = load_spot_values(
        config["h5ad"], config["metadata"]
    )
    wsi_image, wsi_extent = load_he_wsi(config["tif"])
    crop_image, crop_extent = load_he_crop(config["tif"], x, y)
    boundary = (
        load_xenium_split_boundary(config["h5ad"])
        if config.get("show_split_boundary", False)
        else None
    )
    panel_height = 4.0
    figure_height = 5.0
    wsi_width = panel_height * (wsi_extent[1] - wsi_extent[0]) / (
        wsi_extent[2] - wsi_extent[3]
    )
    crop_width = panel_height * (crop_extent[1] - crop_extent[0]) / (
        crop_extent[2] - crop_extent[3]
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
    figure.suptitle(
        f'{config["name"]}: spot-level QC on H&E (n = {len(x):,})', fontsize=14
    )
    rasterize_non_text(figure)
    figure.savefig(config["output"], format="svg", dpi=200, bbox_inches="tight")
    plt.close(figure)
    return Path(config["output"]).resolve()


if __name__ == "__main__":
    for dataset in DATASETS:
        output_path = plot_dataset(dataset)
        print(f"Wrote {output_path}")
