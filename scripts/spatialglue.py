from common import (
    DATA,
    np,
    output_dir,
    pd,
    plt,
    read_table,
    sns,
)  # Draw clustering scores, weights, and maps.

import json  # Read the bundled pathology boundaries.
from PIL import Image  # Read the cropped histology pixels.
from matplotlib.collections import LineCollection  # Draw pathology outlines.
from matplotlib.patches import Rectangle  # Draw the existing ROI annotations.

figures_dir = output_dir("spatialglue")  # Save the five Main Fig. 5 outputs.
with np.load(
    DATA / "spatialglue" / "clusters.npz"
) as bundle:  # Read the common sampled-cell arrays.
    spatial = bundle["coords"]  # Preserve original full-resolution coordinates.
    saved_labels = pd.DataFrame(
        bundle["labels"].astype(str), columns=bundle["methods"]
    )  # Restore ordered method columns and categorical labels.
    banksy_labels = pd.Series(bundle["banksy"].astype(str))  # Restore aligned BANKSY labels.
scores = read_table(DATA / "spatialglue" / "nmi_ari.csv")  # Read the published NMI and ARI scores.
pathology_features = json.loads((DATA / "spatialglue" / "pathology.geojson").read_text())[
    "features"
]  # Load the exact pathology polygons.
histology_crop = np.asarray(
    Image.open(DATA / "spatialglue" / "histology_crop.png")
)  # Load the displayed WSI crop only.
histology_x0, histology_x1 = int(spatial[:, 0].min()), int(
    spatial[:, 0].max()
)  # Recover the original crop's spatial extent.
histology_y0, histology_y1 = int(spatial[:, 1].min()), int(
    spatial[:, 1].max()
)  # Recover its vertical extent.
n_clusters = 6  # Preserve the six aligned spatial domains.


def rasterize_plot_artists(ax):
    """Rasterize plot marks while retaining editable text.

    Args:
        ax (matplotlib.axes.Axes): Score or modality-weight panel.
    Returns:
        matplotlib.axes.Axes: The same panel with rasterized non-text artists.
    """
    for artist in [*ax.collections, *ax.lines, *ax.patches]:
        artist.set_rasterized(True)
    for spine in ax.spines.values():
        spine.set_rasterized(True)
    for axis in [ax.xaxis, ax.yaxis]:
        for tick in axis.get_major_ticks():
            tick.tick1line.set_rasterized(True)
            tick.tick2line.set_rasterized(True)
    return ax


method_positions = np.arange(len(scores))
bar_width = 0.38

fig, ax = plt.subplots(figsize=(13, 5.5))
nmi_bars = ax.bar(
    method_positions - bar_width / 2,
    scores["NMI"],
    bar_width,
    label="NMI",
    color="#b3cde3",
    edgecolor="black",
    linewidth=1.0,
)
ari_bars = ax.bar(
    method_positions + bar_width / 2,
    scores["ARI"],
    bar_width,
    label="ARI",
    color="#fbb4ae",
    edgecolor="black",
    linewidth=1.0,
)
ax.bar_label(nmi_bars, fmt="%.3f", padding=3, fontsize=8)
ax.bar_label(ari_bars, fmt="%.3f", padding=3, fontsize=8)
ax.set_xticks(method_positions, scores["Method"], rotation=45, ha="right")
ax.set_ylabel("Score")
ax.set_ylim(0, scores[["NMI", "ARI"]].to_numpy().max() + 0.11)
ax.margins(x=0.015)
# 将横纵网格置于柱子后方以辅助比较方法与分数。
ax.set_axisbelow(True)
ax.grid(axis="both", color="#d9d9d9", linewidth=0.8, alpha=0.8)
ax.legend(loc="upper right", frameon=False)
rasterize_plot_artists(ax)
fig.tight_layout()
fig.savefig(figures_dir / "spatialglue_nmi_ari.svg", format="svg", dpi=300, bbox_inches="tight")
plt.close(fig)

with np.load(
    DATA / "spatialglue" / "weights.npz"
) as bundle:  # Load the three displayed learned weight matrices.
    for method, slug in [
        ("Ground Truth", "ground_truth"),
        ("BRIDGE-SP (w/o HE)", "bridge_sp_only_rna"),
        ("BRIDGE-SP", "bridge_sp"),
    ]:  # Follow the publication panel order.
        output_path = (
            figures_dir / f"modality_weight_{slug}.svg"
        )  # Set one output per displayed model.
        cell_weight_data = pd.DataFrame(
            {
                "Cluster": saved_labels[method],
                "RNA": bundle[slug][:, 0],
                "Protein": bundle[slug][:, 1],
            }
        )  # Pair aligned clusters with the two learned weights.
        weight_data = cell_weight_data.melt(
            id_vars=["Cluster"],
            value_vars=["RNA", "Protein"],
            var_name="Modality",
            value_name="Weight",
        )

        fig, ax = plt.subplots(figsize=(5, 3))
        sns.violinplot(
            data=weight_data,
            x="Cluster",
            y="Weight",
            hue="Modality",
            split=True,
            inner="quart",
            linewidth=1,
            # Reference clustering 的 Protein 使用紫色，其他配色保持不变。
            palette={
                "RNA": "#b3cde3",
                "Protein": "#bebada" if method == "Ground Truth" else "#fbb4ae",
            },
            saturation=1,
            ax=ax,
            order=[str(i) for i in range(1, n_clusters + 1)],
        )
        ax.set_title(f"{method}: RNA vs protein")
        ax.set_xlabel("Aligned SpatialGlue cluster")
        # 将横纵网格置于小提琴图后方以辅助比较 cluster 和 weight。
        ax.set_axisbelow(True)
        ax.grid(axis="both", color="#d9d9d9", linewidth=0.8, alpha=0.8)
        ax.legend(loc="upper right", frameon=False)
        rasterize_plot_artists(ax)
        fig.tight_layout()
        fig.savefig(output_path, format="svg", dpi=300, bbox_inches="tight")
        plt.close(fig)

cluster_palette = ["#8dd3c7", "#ffffb3", "#bebada", "#fb8072", "#80b1d3", "#fdb462"]


zoom_boxes = {
    1: (0.13, 0.44, 0.56, 0.85),  # Position 1: left, top, right, bottom fractions.
    2: (
        0.00,
        0.23,
        0.35,
        0.58,
    ),  # Position 2: shared upper-left square for cTPNet, DGAT, and SToFM.
    3: (
        0.626,
        0.761,
        0.843,
        0.995,
    ),  # Position 3: vertically mirrored reference region at the lower-right pathology boundary.
}


roi_colors = {1: "#1f6feb", 2: "#00a99d", 3: "#a855c1"}


def rotate_coordinates(points):
    """Apply the same half-turn to cells and pathology boundaries.

    Args:
        points (numpy.ndarray): N by 2 rightward-x, downward-y image coordinates.
    Returns:
        numpy.ndarray: N by 2 coordinates after a 180-degree rotation.
    """
    return -points[
        :, :2
    ]  # Map original (x, y) to (-x, -y), a 180-degree turn rather than an additional turn from the previous figure.


source_x_limits = (
    spatial[:, 0].min(),
    spatial[:, 0].max(),
)  # Preserve the original horizontal extent for the established ROI locations.
source_y_limits = (
    spatial[:, 1].min(),
    spatial[:, 1].max(),
)  # Preserve the original vertical extent for the established ROI locations.
spatial = rotate_coordinates(
    spatial
)  # Rotate every cell once, keeping its label and row order unchanged.
histology_crop = np.rot90(
    histology_crop, k=2
)  # Rotate the original H&E pixels counterclockwise by the same 180 degrees.

# Use one rotated spatial extent for every overview, including histology, to preserve identical panel geometry.
x_limits = (spatial[:, 0].min(), spatial[:, 0].max())  # Freeze the common horizontal extent.
y_limits = (spatial[:, 1].min(), spatial[:, 1].max())  # Freeze the common vertical extent.
map_aspect = np.ptp(spatial[:, 0]) / np.ptp(
    spatial[:, 1]
)  # Convert overview widths to matching physical heights.


def get_square_box(position):
    """Locate a published square ROI in the rotated tissue view.

    Args:
        position (int): ROI number 1, 2, or 3 in zoom_boxes.
    Returns:
        tuple[float, float, float, float]: Left, right, top, and bottom coordinates.
    """
    left, top, right, bottom = zoom_boxes[position]  # Read the original normalized ROI location.
    center_x = (
        source_x_limits[0] + (left + right) * np.ptp(source_x_limits) / 2
    )  # Recover the original horizontal center.
    center_y = (
        source_y_limits[0] + (top + bottom) * np.ptp(source_y_limits) / 2
    )  # Recover the original vertical center.
    side = min(
        (right - left) * np.ptp(source_x_limits), (bottom - top) * np.ptp(source_y_limits)
    )  # Preserve the original square's spatial size.
    return (
        -center_x - side / 2,
        -center_x + side / 2,
        -center_y - side / 2,
        -center_y + side / 2,
    )  # Rotate the original crop center to (-x, -y) and return its ordered edges.


def draw_pathology_boundaries(ax):
    """Overlay the original pathology polygons in the rotated coordinate system.

    Args:
        ax (matplotlib.axes.Axes): Overview or ROI panel in full-resolution pixels.
    Returns:
        None: Adds colored, clipped, rasterized boundaries to ax.
    """
    for feature in pathology_features:  # Draw every pathology feature.
        rings = [
            rotate_coordinates(np.asarray(ring)) for ring in feature["geometry"]["coordinates"]
        ]  # Rotate the rings of each bundled Polygon.
        properties = feature["properties"].get(
            "classification", feature["properties"]
        )  # The source stores RGB in classification for five polygons and directly for four.
        color = (
            np.asarray(properties["color"]) / 255
        )  # Convert the RGB color to Matplotlib's range.
        ax.add_collection(
            LineCollection(rings, colors=[color], linewidths=1.0, zorder=8, rasterized=True),
            autolim=False,
        )  # Preserve and rasterize annotation lines.


def make_panel(left, top, width, height, view_x, view_y, zorder=1):
    """Position one aspect-matched panel with an opaque background.

    Args:
        left, top, width, height (float): Panel position and dimensions in inches.
        view_x, view_y (tuple[float, float]): Spatial coordinate limits.
        zorder (int): Panel drawing layer.
    Returns:
        matplotlib.axes.Axes: Panel with downward-positive image orientation.
    """
    ax = fig.add_axes(
        [
            left / figure_width,
            (top - height) / figure_height,
            width / figure_width,
            height / figure_height,
        ],
        zorder=zorder,
    )  # Convert the fixed physical box to figure coordinates.
    ax.set_xlim(*view_x)  # Apply the horizontal crop.
    ax.set_ylim(view_y[1], view_y[0])  # Keep the established downward-positive image orientation.
    ax.set_aspect(
        "equal", adjustable="box", anchor="C"
    )  # Preserve tissue geometry in an already aspect-matched box.
    ax.set_axis_off()  # Hide coordinate axes without relying on their default background patch.
    background = Rectangle(
        (0, 0),
        1,
        1,
        transform=ax.transAxes,
        facecolor="white",
        edgecolor="none",
        alpha=1,
        zorder=-100,
        rasterized=True,
    )  # Build a fully opaque white background.
    ax.add_patch(background)  # Cover underlying overview content inside every ROI panel.
    return ax  # Return the positioned panel for its plot and frame.


def draw_clusters(ax, labels, point_size):
    """Draw six aligned clusters followed by their pathology boundaries.

    Args:
        ax (matplotlib.axes.Axes): Target spatial panel.
        labels (pandas.Series): Cluster labels in the common sampled-cell order.
        point_size (float): Scatter marker area in squared points.
    Returns:
        None: Adds the cluster and pathology layers to ax.
    """
    cluster_values = labels.to_numpy().astype(str)  # Convert labels once per panel.
    for cluster_index, color in enumerate(
        cluster_palette, start=1
    ):  # Keep the original cluster drawing order.
        mask = cluster_values == str(cluster_index)  # Select cells in this cluster.
        ax.scatter(
            spatial[mask, 0],
            spatial[mask, 1],
            s=point_size,
            c=color,
            linewidths=0,
            zorder=1,
            rasterized=True,
        )  # Draw the cells at their shared rotated coordinates.
    draw_pathology_boundaries(ax)  # Add the rasterized pathology lines above the cells.


def add_frame(ax, color="black", width=2.0, white_edge=False):
    """Frame an overview or separate an inset from the map beneath it.

    Args:
        ax (matplotlib.axes.Axes): Panel to frame.
        color (str): Matplotlib border color.
        width (float): Border width in points.
        white_edge (bool): Add a white separation band around ROI panels.
    Returns:
        None: Adds a rasterized border to ax.
    """
    if white_edge:  # Give all ROI panels the same white separation width.
        ax.add_patch(
            Rectangle(
                (0, 0),
                1,
                1,
                transform=ax.transAxes,
                fill=False,
                edgecolor="white",
                linewidth=5.0,
                clip_on=False,
                zorder=19,
                rasterized=True,
            )
        )  # Mask lines reaching the ROI edge.
    ax.add_patch(
        Rectangle(
            (0, 0),
            1,
            1,
            transform=ax.transAxes,
            fill=False,
            edgecolor=color,
            linewidth=width,
            clip_on=False,
            zorder=20,
            rasterized=True,
        )
    )  # Draw the visible border above the white band.


def add_roi_box(ax, position, numbered=False):
    """Mark the crop location on a full tissue map.

    Args:
        ax (matplotlib.axes.Axes): Overview receiving the selection box.
        position (int): ROI number 1, 2, or 3.
        numbered (bool): Add the location number used on the reference overview.
    Returns:
        None: Adds the selection rectangle and its optional identifier to ax.
    """
    box_x0, box_x1, box_y0, box_y1 = get_square_box(
        position
    )  # Read the same crop used by the local panels.
    ax.add_patch(
        Rectangle(
            (box_x0, box_y0),
            box_x1 - box_x0,
            box_y1 - box_y0,
            fill=False,
            edgecolor=roi_colors[position],
            linewidth=2.0,
            zorder=12,
            rasterized=True,
        )
    )  # Draw the ROI-colored selection.
    if numbered:  # Label only the shared Reference overview.
        label_x = (
            box_x0 if position == 1 else box_x1
        )  # Rotate the original label corners to keep numbers away from the overlapping boxes.
        label_y = (
            box_y0 if position == 1 else box_y1
        )  # Place ROI 1 at upper-left and the other labels at lower-right after the half-turn.
        offset = (
            (5, -5) if position == 1 else (-5, 5)
        )  # Inset the upright numbers by the same fixed five points.
        ax.annotate(
            str(position),
            (label_x, label_y),
            xytext=offset,
            textcoords="offset points",
            ha="left" if position == 1 else "right",
            va="top" if position == 1 else "bottom",
            fontsize=12,
            fontweight="bold",
            color="black",
            bbox=dict(facecolor="white", edgecolor="none", alpha=1, pad=1.2),
            zorder=30,
        )  # Keep the rotated-location ROI number black, readable, and editable.


def draw_roi(left, top, method, position, border_color, side):
    """Draw a local control or comparison inset from the same spatial crop.

    Args:
        left, top, side (float): Square position and size in inches.
        method (str): Column of aligned labels in saved_labels.
        position (int): ROI number 1, 2, or 3.
        border_color (str): Matplotlib border color.
    Returns:
        matplotlib.axes.Axes: The cluster panel with pathology overlay and frame.
    """
    box_x0, box_x1, box_y0, box_y1 = get_square_box(
        position
    )  # Retrieve the shared rotated spatial crop.
    ax = make_panel(
        left, top, side, side, (box_x0, box_x1), (box_y0, box_y1), zorder=30
    )  # Place the requested physical square without changing its tissue region.
    point_size = (
        2.0 if position == 3 else 1.0
    )  # Preserve the established position-specific zoom marker sizes.
    draw_clusters(ax, saved_labels[method], point_size)  # Draw the local clusters and annotations.
    add_frame(
        ax, color=border_color, white_edge=True
    )  # Match the overview border width, keeping only Reference crops ROI-colored.
    return ax  # Expose its actual rendered bounds for layout verification.


def add_title(center_x, panel_top, title):
    """Place a method heading at the common panel-title baseline.

    Args:
        center_x, panel_top (float): Heading anchor in inches.
        title (str): Displayed method name.
    Returns:
        matplotlib.text.Text: The editable title artist.
    """
    return fig.text(
        center_x / figure_width,
        (panel_top + 0.12) / figure_height,
        title,
        fontsize=14,
        fontweight="bold",
        color="black",
        ha="center",
        va="bottom",
    )  # Share the same title offset and baseline.


comparison_methods = {
    1: ["ElasticNet", "NicheTrans", "SToFM (MLP)"],  # Compare these three methods in ROI 1.
    2: ["cTPNet", "DGAT", "SToFM"],  # Compare these three methods in ROI 2.
    3: [
        "NicheTrans (HE)",
        "Nicheformer",
        "Nicheformer (MLP)",
    ],  # Compare these three methods in ROI 3.
}  # Preserve the requested failure-mode grouping.

# Set physical dimensions once so rendered axes, rather than just their grid cells, share exact boundaries.
figure_width = 20.0  # Preserve the current total figure width in inches.
left_margin, right_margin = 0.4, 0.4  # Use equal outer margins and one common right boundary.
content_width = figure_width - left_margin - right_margin  # Set the shared width of all four rows.
overview_gap = 0.20  # Preserve the spacing and widths of the five shared overviews.
zoom_fraction = 0.46  # Retain the original scale used to set the common ROI side.
original_method_width = (content_width - 5 * overview_gap) / (
    3 + 3 * zoom_fraction
)  # Recover the previous overview width before reducing the nine method maps.
roi_side = (
    original_method_width * zoom_fraction
)  # Preserve the existing right-hand inset side length.
shared_roi_side = (
    roi_side * 1.10
)  # Enlarge only the three left-hand control crops in each row by 10 percent.
method_width = (
    original_method_width * 0.90
)  # Reduce only the nine supporting full maps by 10 percent in each dimension.
method_height = (
    method_width / map_aspect
)  # Match the true spatial aspect without shrinking or padding.
gap_unit = (
    content_width - 3 * method_width - 3 * shared_roi_side
) / 4.25  # Tighten gaps to accommodate the larger controls without changing the total width.
shared_gap, block_gap, method_gap = (
    0.5 * gap_unit,
    1.25 * gap_unit,
    gap_unit,
)  # Keep control crops close together and separate the two comparison blocks.
shared_block_width = (
    3 * shared_roi_side + 2 * shared_gap
)  # Span the left block with three enlarged control crops.
shared_lefts = left_margin + np.arange(3) * (
    shared_roi_side + shared_gap
)  # Align the enlarged control columns across all ROI rows.
method_lefts = (
    left_margin + shared_block_width + block_gap + np.arange(3) * (method_width + method_gap)
)  # End every right-hand method row at the shared overview's right edge.
overview_width = (
    content_width - 4 * overview_gap
) / 5  # Keep all five shared overview widths unchanged after rotation.
overview_height = (
    overview_width / map_aspect
)  # Use precisely the same extent and height for all five overviews.
row_gap = (
    0.50  # Tighten all three row gaps equally while leaving room for the unchanged method titles.
)
figure_height = (
    0.6 + overview_height + 3 * method_height + 3 * row_gap + 0.3
)  # Shorten the canvas to fit the compact rows without resizing any panel.
first_top = figure_height - 0.6  # Preserve the top title margin on the shorter canvas.
roi_row_tops = [
    first_top - overview_height - row_gap - row * (method_height + row_gap) for row in range(3)
]  # Freeze each comparison row's common upper edge.
fig = plt.figure(
    figsize=(figure_width, figure_height), facecolor="white"
)  # Use a white canvas with no colored row backgrounds.

# Draw five shared overviews, with numbered selection boxes exclusively on Reference.
overview_methods = [
    "Histology annotation",
    "Ground Truth",
    "BANKSY",
    "BRIDGE-SP (w/o HE)",
    "BRIDGE-SP",
]  # Preserve the five shared views.
overview_titles = [
    "Histology annotation",
    "Reference",
    "BANKSY",
    "BRIDGE-SP (w/o HE)",
    "BRIDGE-SP",
]  # Display concise overview headings.
for column, (method, title) in enumerate(
    zip(overview_methods, overview_titles)
):  # Fill the shared overview row.
    left = left_margin + column * (
        overview_width + overview_gap
    )  # Preserve the original placement of all five shared overviews.
    ax = make_panel(
        left, first_top, overview_width, overview_height, x_limits, y_limits
    )  # Create a top- and bottom-aligned overview.
    if method == "Histology annotation":  # Draw H&E in the first shared panel.
        ax.imshow(
            histology_crop,
            extent=(-histology_x1, -histology_x0, -histology_y0, -histology_y1),
            origin="upper",
            zorder=1,
            rasterized=True,
        )  # Place the half-turned H&E pixels in the same (-x, -y) coordinates as the annotations.
        draw_pathology_boundaries(ax)  # Preserve the histology annotation overlay.
    else:  # Draw saved clusters for the remaining four shared panels.
        labels = (
            banksy_labels if method == "BANKSY" else saved_labels[method]
        )  # Select the already aligned labels.
        draw_clusters(ax, labels, 0.5)  # Retain the main-map marker size.
    if method == "Ground Truth":  # Mark ROI locations only on Reference.
        for position in [1, 2, 3]:  # Show all three ROI locations once.
            add_roi_box(
                ax, position, numbered=True
            )  # Add its colored square and clear black number.
    add_frame(ax)  # Use the same 2 pt black frame as the local panels.
    add_title(left + overview_width / 2, first_top, title)  # Align the five overview titles.

# Match the supplied layout: shared control crops at left, with three full maps and their insets at right.
shared_methods = [
    "Ground Truth",
    "BRIDGE-SP (w/o HE)",
    "BRIDGE-SP",
]  # Order the three control crops as in the reference layout.
shared_titles = [
    "Reference",
    "BRIDGE-SP (w/o HE)",
    "BRIDGE-SP",
]  # Keep the control headings black and editable.
for row, (position, methods) in enumerate(
    comparison_methods.items()
):  # Repeat the same layout for ROI 1-3.
    panel_top = roi_row_tops[row]  # Share one top edge among the three right-hand full maps.
    panel_bottom = (
        panel_top - method_height
    )  # Set the common bottom edge of the whole comparison row.
    shared_top = (
        panel_bottom + shared_roi_side
    )  # Bottom-align the enlarged controls to the rotated method full maps.
    fig.text(
        left_margin / figure_width,
        panel_top / figure_height,
        f'{chr(ord("b") + row)}  Failure mode {position}',
        fontsize=16,
        fontweight="bold",
        color="black",
        ha="left",
        va="top",
    )  # Align the failure-mode heading's top with the right-hand full maps.
    fig.text(
        left_margin / figure_width,
        (panel_top - 0.43) / figure_height,
        f"ROI {position}",
        fontsize=13,
        color="black",
        ha="left",
        va="top",
    )  # Keep the black ROI identifier at a fixed distance below the heading.
    for left, method, title in zip(
        shared_lefts, shared_methods, shared_titles
    ):  # Draw Reference and both BRIDGE-SP crops together in the left block.
        border_color = (
            roi_colors[position] if method == "Ground Truth" else "black"
        )  # Keep Reference ROI-colored and make both BRIDGE-SP variants black-framed.
        draw_roi(
            left, shared_top, method, position, border_color, shared_roi_side
        )  # Draw the enlarged control crop.
        add_title(
            left + shared_roi_side / 2, shared_top, title
        )  # Center its heading above the crop.
    for left, method in zip(
        method_lefts, methods
    ):  # Draw the three right-hand methods assigned to this failure mode.
        ax = make_panel(
            left, panel_top, method_width, method_height, x_limits, y_limits
        )  # Align every method overview to the same top and bottom edges.
        draw_clusters(ax, saved_labels[method], 0.5)  # Preserve the full-map scatter size.
        add_roi_box(ax, position)  # Mark the corresponding ROI in its established color.
        add_frame(ax)  # Match the full map's 2 pt black border to the small panels.
        roi_top = (
            panel_bottom + roi_side
        )  # Set the inset's top so its bottom aligns exactly with the full map's bottom.
        draw_roi(
            left, roi_top, method, position, "black", roi_side
        )  # Put the inset at the map's lower-left corner.
        add_title(
            left + method_width / 2, panel_top, method
        )  # Align method titles to one baseline.

figure_path = figures_dir / "shared_full_maps_failure_mode_rows.svg"  # Save the combined ROI panel.
fig.savefig(
    figure_path, format="svg", dpi=450, facecolor="white", transparent=False, bbox_inches=None
)  # Save only the final figure with fixed boundaries and editable text.
plt.close(
    fig
)  # Prevent the notebook backend from producing a second, differently cropped PNG preview.
print(f"Saved: {figure_path}")  # Report only the final SVG path.
