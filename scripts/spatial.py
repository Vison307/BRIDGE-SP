from common import (
    DATA,
    INCLUDE_PRIVATE,
    SAVE_DPI,
    np,
    output_dir,
    plt,
    sns,
)  # Load bundled arrays and plotting tools.

sns.set_theme(style="whitegrid", context="talk")  # Match the benchmark panel theme.

SPATIAL_SETTINGS = {
    "challenge_train_to_challenge_test": {
        "label": "Challenge Train -> Challenge Test",
        "markers": None,
    },
    "xenium": {
        "label": "Xenium",
        "markers": ["CD20", "Vimentin", "CD31", "HLA-DR"],
    },
}
LAYOUTS = [
    ["challenge_train_to_challenge_test"],
    ["xenium"],
]  # Group the public spatial panels by experiment.
if INCLUDE_PRIVATE:  # Add the combined cross-tissue panel with local private inputs.
    SPATIAL_SETTINGS.update(
        {
            "188374_to_challenge_test": {
                "label": "Spinal Cord -> Challenge Test",
                "markers": ["OLIG2"],
            },
            "challenge_train_to_188374": {
                "label": "Challenge Train -> Spinal Cord",
                "markers": ["CD45"],
            },
        }
    )  # Restore the two Main Fig. 3d marker settings.
    LAYOUTS.insert(
        0, ["challenge_train_to_188374", "188374_to_challenge_test"]
    )  # Keep the original cross-tissue row order.


PROTEIN_TO_GENE = {
    "SIRP": "SIRPA",
    "ICOS": "ICOS",
    "CD45": "PTPRC",
    "OLIG2": "OLIG2",
    "CD21": "CR2",
    "FOXP3": "FOXP3",
    "IDH1": "IDH1",
    "MAP2": "MAP2",  # 当前三方 Top-10 交集的其余 RNA 对应基因。
}


FOCUSED_DIR = output_dir("spatial")  # Save the selected spatial layouts.
spatial_data = {}  # Collect bundled marker arrays in publication order.
for setting in SPATIAL_SETTINGS:  # Load the selected experiment arrays.
    with np.load(
        DATA / "spatial" / f"{setting}.npz"
    ) as bundle:  # Read the lossless numeric arrays.
        spatial_data[setting] = {
            key: bundle[key] for key in bundle.files
        }  # Materialize arrays before closing the archive.
    markers = spatial_data[setting]["markers"]  # Read the original selected marker order.
    spatial_data[setting]["strata"] = (
        dict(zip(markers, ["Highest Moran's I", "Medium Moran's I", "Lowest Moran's I"]))
        if setting == "challenge_train_to_challenge_test"
        else {}
    )  # Restore marker-selection row labels.


for settings in LAYOUTS:  # Draw each selected spatial layout independently.
    xenium = settings == ["xenium"]  # 区分 Xenium 四列布局与泛化图五列布局。
    column_titles = (["RNA"] if not xenium else []) + [
        "GT protein",
        "SOTA",
        "BRIDGE-SP (w/o HE)",
        "BRIDGE-SP",
    ]  # 最后两列分别对应 RNA Only 和完整模型。
    plot_rows = [
        (setting, marker_index)
        for setting in settings
        for marker_index in range(len(spatial_data[setting]["markers"]))
    ]  # 按任务和 marker 顺序排列图中的各行。
    row_heights = [
        (1.32 if xenium else 1.2)
        * np.ptp(spatial_data[setting]["coords"][:, 0])
        / np.ptp(spatial_data[setting]["coords"][:, 1])
        for setting, _ in plot_rows
    ]  # 按面板宽度和组织的空间长宽比确定行高。
    row_gap = 0.12 if xenium else 0.28  # 为相邻行保留间距。
    figure_height = (
        sum(row_heights) + row_gap * (len(plot_rows) - 1) + (0.88 if xenium else 0.5)
    )  # 为标题、标签和色条留出空间。
    fig, axes = plt.subplots(
        len(plot_rows),
        len(column_titles),
        figsize=(6.0 if xenium else 9.2, figure_height),
        squeeze=False,
        gridspec_kw={"height_ratios": row_heights},
    )  # 创建按组织比例分配行高的空间图。
    fig.subplots_adjust(
        left=0.075 if xenium else 0.20,
        right=0.985 if xenium else 0.92,
        top=1 - 0.28 / figure_height,
        bottom=(0.60 if xenium else 0.22) / figure_height,
        wspace=0.045 if xenium else 0.15,
        hspace=row_gap / np.mean(row_heights),
    )  # 紧凑排列面板并保留行标签和色条空间。
    for row_index, (setting, marker_index) in enumerate(plot_rows):  # 逐行绘制所选 marker。
        data = spatial_data[setting]  # 获取当前任务的空间数据。
        protein = data["markers"][marker_index]  # 获取当前 marker。
        if not xenium:
            panel_labels = [f"RNA: {PROTEIN_TO_GENE[protein]}", f"Protein: {protein}"] + [
                f"Virtual Protein: {protein}"
            ] * 3  # 设置泛化图每个面板下方的分子名称。
        for column_index, ax in enumerate(axes[row_index]):  # 依次绘制各列的表达值。
            image = ax.scatter(
                data["coords"][:, 1],
                data["coords"][:, 0],
                c=data["values"][:, marker_index, column_index],
                s=0.2,
                linewidths=0,
                cmap="magma",
                vmin=0,
                vmax=1,
                rasterized=True,
            )  # 按原始坐标逐点绘制表达值；散点图层在 SVG 导出时栅格化。
            ax.set_aspect("equal")  # 保持空间坐标的横纵比例。
            if not setting.endswith("_to_188374"):  # Spinal-cord coordinates increase upward.
                ax.invert_yaxis()  # Challenge and Xenium coordinates increase downward.
            if setting.endswith("_to_challenge_test"):
                ax.invert_xaxis()  # Challenge 的 array_col 从右向左递增。
            ax.margins(0)  # 将坐标范围贴合空间位置的边界。
            ax.set_title(
                column_titles[column_index] if row_index == 0 else "",
                fontsize=10 if xenium else 8,
                fontweight="bold" if xenium and column_index >= 2 else "normal",
                pad=6,
            )  # 在第一行上方显示列标题。
            if not xenium:
                ax.set_xlabel(
                    panel_labels[column_index], fontsize=7, labelpad=2
                )  # 在泛化图面板下方显示 RNA 或蛋白名称。
            ax.set(xticks=[], yticks=[])  # 隐藏坐标刻度。
            ax.grid(False)  # 清除背景网格。
            for spine in ax.spines.values():
                spine.set(color="black", linewidth=0.7)  # 用细黑线勾勒面板边框。
        if xenium:
            axes[row_index, 0].set_ylabel(
                protein, fontsize=10, labelpad=5
            )  # 在 Xenium 每行左侧竖排蛋白名称。
        else:
            row_label = SPATIAL_SETTINGS[setting]["label"].replace(
                " -> ", " →\n"
            )  # 将训练集和测试集分两行显示。
            if data["strata"]:
                row_label += (
                    f"\n{data['strata'][protein]}"  # 在自动 marker 图中注明 GT Moran's I 排序位置。
                )
            axes[row_index, 0].text(
                -0.06,
                0.5,
                row_label,
                transform=axes[row_index, 0].transAxes,
                ha="right",
                va="center",
                fontsize=7,
            )  # 在每行左侧显示任务标签。
    fig.canvas.draw()  # 更新空间面板的实际位置。
    panel_top, panel_bottom = (
        axes[0, -1].get_position().y1,
        axes[-1, -1].get_position().y0,
    )  # 获取面板区域的上下边界。
    if xenium:
        panel_left, panel_right = (
            axes[-1, 0].get_position().x0,
            axes[-1, -1].get_position().x1,
        )  # 获取四列面板的左右边界。
        colorbar_ax = fig.add_axes(
            [
                panel_left,
                panel_bottom - 0.20 / figure_height,
                panel_right - panel_left,
                0.07 / figure_height,
            ]
        )  # 在底部放置与四列等宽的横向色条。
    else:
        colorbar_ax = fig.add_axes(
            [0.932, panel_bottom, 0.010, panel_top - panel_bottom]
        )  # 在右侧放置贯穿各行的公共色条。
    colorbar = fig.colorbar(
        image, cax=colorbar_ax, orientation="horizontal" if xenium else "vertical"
    )  # 使用各列共享的 0–1 色阶。
    colorbar.ax.tick_params(
        labelsize=8 if xenium else 7, length=3, width=0.7, pad=2
    )  # 设置紧凑的色条刻度。
    colorbar.set_label(
        "Quantile-transformed value", fontsize=9 if xenium else 7, labelpad=3 if xenium else 5
    )  # 标注颜色对应的数值。
    colorbar.outline.set_linewidth(0.7)  # 设置色条边框宽度。
    output_path = FOCUSED_DIR / (
        "focused_spatial_heatmap_spinal_cord_challenge_two_settings.svg"
        if len(settings) == 2
        else f"focused_spatial_heatmap_{plot_rows[0][0]}.svg"
    )  # 确定空间图的输出路径。
    fig.savefig(output_path, format="svg", dpi=SAVE_DPI, facecolor="white")  # 保存 SVG。
    plt.close(fig)  # 释放当前 Figure。
