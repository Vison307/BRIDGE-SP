from common import (
    DATA,
    SAVE_DPI,
    Path,
    mpl,
    np,
    output_dir,
    plt,
    read_table,
    sns,
)  # Load figure data and plotting libraries.
from benchmark_style import (  # Share model labels, panel dimensions, and annotation helpers.
    BAR_PANEL_HEIGHT_WIDTH_RATIO,
    IN_SAMPLE_DATASETS,
    METRICS,
    METRIC_FILE_STEMS,
    METRIC_LABELS,
    PANEL_HEIGHT_WIDTH_RATIO,
    PLOT_METHOD_COLORS,
    PLOT_METHOD_DISPLAY,
    PLOT_METHOD_ORDER,
    TARGET_METHODS,
    format_delta_ci_p_value,
    format_p_value,
    rasterize_non_text,
)

FIGURE_DIR = output_dir("benchmark")  # Save all benchmark statistics panels together.
TABLES = DATA / "benchmark"  # Locate the consolidated original summaries.
protein_mean_df = read_table(TABLES / "protein_metrics.csv")  # Load per-protein five-fold means.
cross_sample_top10_df = read_table(
    TABLES / "summary.csv"
)  # Load point estimates and bootstrap limits.
comparison_df = read_table(TABLES / "comparisons.csv")  # Load published paired comparisons.
ablation_summary_df = read_table(TABLES / "ablations.csv")  # Load parameter-ablation summaries.


def add_boxplot_pvalue_line(ax: plt.Axes, y1: float, y2: float, x: float, text: str) -> None:
    """
    输入参数:
        ax (matplotlib.axes.Axes): 需要添加标注的 Axes。
        y1 (float): baseline 方法在 y 轴上的位置。
        y2 (float): target 方法在 y 轴上的位置。
        x (float): 显著性线在数据坐标中的 x 坐标。
        text (str): Delta、95% CI 和 P-value 文本。
    返回值:
        None。
    函数作用:
        在横向 box plot 的右侧数据区域添加 baseline 到 target 的 delta、95% CI 和 P-value 长线。
    """
    # 将显著性比较线保留为 SVG 中可独立编辑的矢量线。
    comparison_line = ax.plot([x, x], [y1, y2], color="black", linewidth=1.2, clip_on=False)[0]
    comparison_line.set_label(
        "_vector_comparison"
    )  # Keep statistical brackets as editable vectors.
    ax.text(
        x - 0.024,
        (y1 + y2) / 2,
        text,
        ha="center",
        va="center",
        fontsize=9,
        rotation=90,
        clip_on=False,
    )


# Main 2d, 3b, 4b-c; Supp 3a-b, 5c, 6b: per-protein distributions.
plot_df = protein_mean_df[protein_mean_df["experiment"].isin(IN_SAMPLE_DATASETS)].copy()
plot_df["method"] = plot_df["method_dir"].map(PLOT_METHOD_DISPLAY)
method_labels = [PLOT_METHOD_DISPLAY[method_dir] for method_dir in PLOT_METHOD_ORDER]
box_palette = {
    PLOT_METHOD_DISPLAY[method_dir]: PLOT_METHOD_COLORS[method_dir]
    for method_dir in PLOT_METHOD_ORDER
}

for metric in METRICS:
    metric_label = METRIC_LABELS[metric]
    metric_stem = METRIC_FILE_STEMS[metric]
    for dataset in IN_SAMPLE_DATASETS:
        dataset_df = plot_df[plot_df["experiment"] == dataset]
        fig, ax = plt.subplots(figsize=(13.5, 7))
        # 使用方法专属填充色，并将箱体边框、中位线、须线和端帽统一设为黑色。
        sns.boxplot(
            data=dataset_df,
            x=metric,
            y="method",
            hue="method",
            order=method_labels,
            hue_order=method_labels,
            palette=box_palette,
            saturation=1,
            showfliers=False,
            linewidth=1,
            boxprops={"edgecolor": "black"},
            medianprops={"color": "black"},
            whiskerprops={"color": "black"},
            capprops={"color": "black"},
            dodge=False,
            legend=False,
            ax=ax,
        )
        # 使用不透明黑色散点展示每个蛋白质的指标值。
        sns.stripplot(
            data=dataset_df,
            x=metric,
            y="method",
            order=method_labels,
            color="black",
            size=2.5,
            alpha=1.0,
            jitter=0.25,
            ax=ax,
        )
        ax.set_title(f"{dataset} In-sample Protein-level {metric_label}")
        ax.set_xlabel(f"Protein-level mean {metric_label}")
        ax.set_ylabel("")
        current_min = dataset_df[metric].min()
        current_max = dataset_df[metric].max()
        x_line = max(0.84, current_max + 0.10)
        # 按固定目标顺序分别绘制 BRIDGE-SP 和 BRIDGE-SP (w/o HE) 的比较线。
        target_rows = comparison_df[
            (comparison_df["experiment"] == dataset) & (comparison_df["metric"] == metric)
        ].set_index("target_method_dir")
        y_lookup = {label: i for i, label in enumerate(method_labels)}
        for offset, target_method_dir in enumerate(TARGET_METHODS):
            row = target_rows.loc[target_method_dir]
            target_label = PLOT_METHOD_DISPLAY[target_method_dir]
            baseline_label = PLOT_METHOD_DISPLAY[
                row["baseline_method_dir"]
            ]  # 从模型目录名获取图中标签。
            label = format_delta_ci_p_value(
                "median",
                metric,
                float(row["delta"]),
                float(row["delta_ci_low"]),
                float(row["delta_ci_high"]),
                float(row["p_value"]),
            )
            add_boxplot_pvalue_line(
                ax, y_lookup[baseline_label], y_lookup[target_label], x_line + offset * 0.10, label
            )
        comparison_right = x_line + (len(TARGET_METHODS) - 1) * 0.10 + 0.08
        ax.set_xlim(left=min(-0.05, current_min - 0.05), right=max(1.0, comparison_right))
        # 固定纯绘图区的高宽比，不计入坐标轴名称和刻度标签。
        ax.set_box_aspect(PANEL_HEIGHT_WIDTH_RATIO)
        fig.tight_layout()
        rasterize_non_text(fig)
        out_stem = f"in_sample_{metric_stem}_horizontal_boxplot_{dataset}"
        fig.savefig(FIGURE_DIR / f"{out_stem}.svg", format="svg", bbox_inches="tight", dpi=SAVE_DPI)
        plt.close(fig)  # Release the exported figure.


def add_top_pvalue_line(ax: plt.Axes, x1: float, x2: float, y: float, text: str) -> None:
    """
    输入参数:
        ax (matplotlib.axes.Axes): 需要添加标注的 Axes。
        x1 (float): baseline bar 的 x 坐标。
        x2 (float): target bar 的 x 坐标。
        y (float): 显著性线的 y 坐标。
        text (str): Delta、95% CI 和 P-value 文本。
    返回值:
        None。
    函数作用:
        在柱状图顶部添加不与柱子重叠的黑色 delta、95% CI 和 P-value 横线。
    """
    # 将每条柱状图比较横线保留为 SVG 中可独立编辑的矢量对象。
    comparison_line = ax.plot([x1, x2], [y, y], color="black", linewidth=1.5, zorder=20)[0]
    comparison_line.set_label(
        "_vector_comparison"
    )  # Keep statistical brackets as editable vectors.
    ax.text(
        (x1 + x2) / 2,
        y + 0.006,
        text,
        ha="center",
        va="bottom",
        fontsize=9,
        color="black",
        zorder=21,
    )


# Main 2e; Supp 3c-d: cross-sample Top-10 summaries.
bar_conditions = [
    ("challenge_train_to_challenge_test", "Challenge Train -> Challenge Test"),
]
colors = ["#b3cde3", "#fbb4ae"]
method_labels = [PLOT_METHOD_DISPLAY[method_dir] for method_dir in PLOT_METHOD_ORDER]
x_positions = np.arange(len(PLOT_METHOD_ORDER)) * 1.6
bar_width = 0.9  # 加宽单方向柱子，柱间保留 0.7 的间隙。

for metric in METRICS:
    metric_label = METRIC_LABELS[metric]
    metric_stem = METRIC_FILE_STEMS[metric]
    # 缩小横向画布，并为坐标轴标签预留 panel 外空间。
    fig, ax = plt.subplots(figsize=(15, 9))
    ymax = 0.0
    bar_lookup = {}
    for i, (experiment, condition_label) in enumerate(bar_conditions):
        setting_df = cross_sample_top10_df[
            (cross_sample_top10_df["experiment"] == experiment)
            & (cross_sample_top10_df["metric"] == metric)
        ].copy()
        setting_df = setting_df.set_index("method_dir").reindex(PLOT_METHOD_ORDER).reset_index()
        y = setting_df["value"].to_numpy(dtype=float)
        ci_low = setting_df["ci_low"].to_numpy(dtype=float)
        ci_high = setting_df["ci_high"].to_numpy(dtype=float)
        yerr = np.vstack([y - ci_low, ci_high - y])
        # 按条件数量居中排列柱子，单组时偏移为 0，与方法刻度对齐。
        offset = (i - (len(bar_conditions) - 1) / 2) * bar_width
        ax.bar(
            x_positions + offset,
            y,
            width=bar_width,
            color=colors[i],
            edgecolor="black",
            linewidth=1.0,
            label=condition_label,
        )
        ax.errorbar(
            x_positions + offset,
            y,
            yerr=yerr,
            fmt="none",
            ecolor="black",
            elinewidth=1.0,
            capsize=3,
            capthick=1.0,
        )
        for method_dir, xi, yi, hi in zip(PLOT_METHOD_ORDER, x_positions + offset, y, ci_high):
            bar_lookup[(experiment, method_dir)] = {"x": xi, "ci_high": hi}
            ax.text(xi, hi + 0.01, f"{yi:.3f}", ha="center", va="bottom", fontsize=9)
        ymax = max(ymax, float(ci_high.max()))  # Place comparisons above the largest interval.
    # 将四组比较标记紧凑排列在最高误差线之上，减少顶部空白。
    bracket_base_y = ymax + 0.08
    bracket_gap = 0.055
    bracket_i = 0
    for experiment, _ in bar_conditions:
        for target_method_dir in TARGET_METHODS:
            row = comparison_df[
                (comparison_df["experiment"] == experiment)
                & (comparison_df["metric"] == metric)
                & (comparison_df["target_method_dir"] == target_method_dir)
            ].iloc[0]
            baseline_bar = bar_lookup[(experiment, row["baseline_method_dir"])]
            target_bar = bar_lookup[(experiment, target_method_dir)]
            y_line = bracket_base_y + bracket_i * bracket_gap
            label = format_delta_ci_p_value(
                "Top10",
                metric,
                float(row["delta"]),
                float(row["delta_ci_low"]),
                float(row["delta_ci_high"]),
                float(row["p_value"]),
            )
            add_top_pvalue_line(ax, baseline_bar["x"], target_bar["x"], y_line, label)
            bracket_i += 1
    ax.set_xticks(x_positions)
    ax.set_xticklabels(method_labels, rotation=30, ha="right")
    ax.set_xlabel("Method")
    ax.set_ylabel(f"Top-10 Mean {metric_label}")
    ax.set_title(f"Challenge Train/Test Cross-sample Generalization: Top-10 Mean {metric_label}")
    ax.set_ylim(0, bracket_base_y + (bracket_i - 1) * bracket_gap + 0.05)
    ax.set_xlim(x_positions[0] - 1.0, x_positions[-1] + 1.0)
    # 固定纯柱状图 panel 的高宽比，不计入坐标轴名称和刻度标签。
    ax.set_box_aspect(BAR_PANEL_HEIGHT_WIDTH_RATIO)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    rasterize_non_text(fig)
    fig.savefig(
        FIGURE_DIR / f"challenge_train_to_test_top10_{metric_stem}_bar.svg",
        format="svg",
        bbox_inches="tight",
        dpi=SAVE_DPI,
    )
    plt.close(fig)  # Release the exported figure.


# Main 3c; Supp 5d-e: two cross-tissue transfer directions.
two_bubble_conditions = ["challenge_train_to_188374", "188374_to_challenge_test"]
cross_tissue_labels = [
    "STP Development Brain →\nPrivate Spinal Cord",
    "Private Spinal Cord →\nSTP Test Brain",
]  # 设置两行数据集标签。
cross_tissue_method_labels = [
    "ElasticNet",
    "cTPNet",
    "SPIDER",
    "DGAT",
    "NicheTrans",
    "NicheTrans (HE)",
    "Nicheformer",
    "Nicheformer (MLP)",
    "SToFM",
    "SToFM (MLP)",
    "BRIDGE-SP (w/o HE)",
    "BRIDGE-SP",
]  # 设置与数据顺序一致的方法显示名称。


def plot_cross_tissue_bubbles(metric: str) -> Path:
    """绘制两行跨组织性能气泡图。

    输入参数:
        metric (str): SCC、PCC 或 Moran_BV，选择现有 Top-10 结果表中的指标。
    返回值:
        Path: 当前指标的两行气泡图 SVG 文件路径。
    核心职责:
        根据性能与比较统计绘制两行气泡矩阵，并在右侧放置大小图例和水平色条。
    """
    selected = cross_sample_top10_df["experiment"].isin(
        two_bubble_conditions
    ) & cross_sample_top10_df["metric"].eq(
        metric
    )  # 选择两个条件和十二种方法。
    values = (
        cross_sample_top10_df.loc[selected]
        .pivot(index="experiment", columns="method_dir", values="value")
        .loc[two_bubble_conditions, PLOT_METHOD_ORDER]
    )  # 固定两行十二列的数据顺序。
    value_min, value_max = (
        values.to_numpy().min(),
        values.to_numpy().max(),
    )  # 沿用当前图的数值范围缩放气泡面积。
    size_min, size_max = 500, 2400  # 保留现有最小与最大气泡面积。
    sizes = size_min + (size_max - size_min) * (values - value_min) / (
        value_max - value_min
    )  # 将指标值线性映射到气泡面积。
    rank_percent = (
        100 * (values.rank(axis=1, method="average") - 1) / (len(PLOT_METHOD_ORDER) - 1)
    )  # 独立计算每一行的方法排名百分位。
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "pastel_rank_gradient", ["#b3cde3", "#ffffcc", "#fbb4ae"]
    )  # 保留原有低排名蓝色、中间浅黄、高排名红色的映射。
    fig = plt.figure(figsize=(13.8, 4.4), facecolor="white")  # 创建横向画布。
    ax = fig.add_axes(
        [0.175, 0.32, 0.69, 0.60], facecolor="white"
    )  # 固定主图位置，为左侧标签和右侧图例保留空间。
    x_positions = np.arange(len(PLOT_METHOD_ORDER))  # 十二种方法使用等距横坐标。
    y_positions = np.array([0.0, 1.2])  # 固定两行气泡中心间距。
    for row_index, condition in enumerate(two_bubble_conditions):  # 依次绘制上下两行结果。
        y = y_positions[row_index]  # 获取当前实验条件的纵坐标。
        bubbles = ax.scatter(
            x_positions,
            np.repeat(y, len(x_positions)),
            s=sizes.loc[condition].to_numpy(),
            c=rank_percent.loc[condition].to_numpy(),
            cmap=cmap,
            vmin=0,
            vmax=100,
            edgecolors="white",
            linewidths=1.1,
            alpha=0.92,
            zorder=3,
        )  # 绘制以面积表示性能、颜色表示排名的气泡。
        bubbles.set_gid(f"cross_tissue_bubbles_{condition}")  # 为每行气泡保留独立矢量分组。
        for x, value in zip(x_positions, values.loc[condition]):  # 在气泡中央显示现有性能值。
            ax.text(
                x,
                y,
                f"{value:.3f}",
                ha="center",
                va="center",
                fontsize=13.5,
                color="black",
                zorder=4,
            )  # 使用三位小数和普通字重。
        for comparison_index, target_method_dir in enumerate(
            TARGET_METHODS
        ):  # 在当前行上方分别标注两个 BRIDGE-SP 版本的比较。
            comparison = comparison_df.loc[
                comparison_df["experiment"].eq(condition)
                & comparison_df["metric"].eq(metric)
                & comparison_df["target_method_dir"].eq(target_method_dir)
            ].iloc[
                0
            ]  # 读取已完成的 delta、置信区间与 P 值。
            x1, x2 = PLOT_METHOD_ORDER.index(
                comparison["baseline_method_dir"]
            ), PLOT_METHOD_ORDER.index(
                target_method_dir
            )  # 将比较线两端对齐到对应的方法列。
            line_y = y - 0.58 + comparison_index * 0.24  # 将两条比较线错开放在气泡上方。
            label = f"Δ={comparison['delta']:.3f}[{comparison['delta_ci_low']:.3f},{comparison['delta_ci_high']:.3f}], {format_p_value(comparison['p_value'])}"  # 格式化 delta、95% CI 和 P 值。
            ax.plot(
                [x1, x2],
                [line_y, line_y],
                color="black",
                linewidth=0.8,
                solid_capstyle="butt",
                zorder=5,
            )  # 使用没有竖向端点的细水平比较线。
            ax.text(
                (x1 + x2) / 2,
                line_y - 0.018,
                label,
                ha="center",
                va="bottom",
                fontsize=10.5,
                color="black",
                zorder=6,
            )  # 将完整统计文本置于对应比较线上方。
    ax.set_xlim(-0.5, len(PLOT_METHOD_ORDER) - 0.5)  # 将主图边界放在首尾方法外侧半格。
    ax.set_ylim(1.62, -0.82)  # 固定上方标注区和下方气泡边距。
    ax.set_xticks(
        x_positions,
        cross_tissue_method_labels,
        rotation=32,
        ha="center",
        rotation_mode="default",
        fontsize=13.5,
    )  # 将倾斜方法名居中对齐到各列气泡。
    ax.set_yticks(y_positions, cross_tissue_labels, fontsize=13.5)  # 显示两行数据集名称。
    ax.tick_params(
        axis="both", length=0, pad=5, colors="#333333"
    )  # 隐藏刻度短线并收紧标签与面板距离。
    for tick_label in ax.get_xticklabels()[-2:]:  # 突出显示两个 BRIDGE-SP 版本。
        tick_label.set_fontweight("bold")  # 对两个目标方法使用加粗标签。
    ax.set_title(
        "Cross-Tissue", fontsize=16, fontweight="bold", color="#333333", pad=3, x=0.47
    )  # 设置居中的图标题。
    ax.grid(axis="x", color="#eeeeee", linewidth=0.8)  # 仅保留浅灰色竖向网格。
    ax.grid(axis="y", visible=False)  # 取消两行之间的水平网格。
    for spine in ax.spines.values():  # 统一主图边框样式。
        spine.set_color("#bfbfbf")  # 使用浅灰边框。
        spine.set_linewidth(1.1)  # 保持边框细于主要图形。
    size_ax = fig.add_axes([0.886, 0.41, 0.105, 0.55])  # 在主图右上方放置气泡大小图例。
    size_ax.set(xlim=(0, 1), ylim=(0, 1))  # 用固定比例坐标控制图例间距。
    size_ax.axis("off")  # 隐藏图例坐标轴。
    size_ax.text(
        0.43,
        0.99,
        f"Bubble size\nTop-10 {METRIC_LABELS[metric]}",
        ha="center",
        va="top",
        fontsize=13.5,
        color="#333333",
    )  # 将面积图例标题置于三个示例圆上方。
    for value, y in zip([0.25, 0.45, 0.65], [0.685, 0.455, 0.16]):  # 排列气泡大小图例的三个示例。
        size = float(
            np.clip(
                size_min + (size_max - size_min) * (value - value_min) / (value_max - value_min),
                size_min,
                size_max,
            )
        )  # 沿用主图面积比例计算图例圆大小。
        legend_bubble = size_ax.scatter(
            [0.28], [y], s=size, color="lightgray", edgecolors="white", linewidths=1.1, alpha=0.92
        )  # 绘制灰色示例圆。
        legend_bubble.set_gid(
            f"size_legend_bubble_{int(value * 100)}"
        )  # 保留每个图例圆的独立矢量对象。
        size_ax.text(
            0.58, y, f"{value:.2f}", ha="left", va="center", fontsize=13, color="#333333"
        )  # 将数值放在圆右侧。
    color_ax = fig.add_axes([0.886, 0.18, 0.105, 0.22])  # 将横向颜色图例放到大小图例下方。
    color_ax.axis("off")  # 隐藏颜色图例的辅助坐标轴。
    color_ax.text(
        0.415, 0.99, "Color\nrank percentile", ha="center", va="top", fontsize=13.5, color="#333333"
    )  # 在色条上方居中排列两行标题。
    colorbar_ax = color_ax.inset_axes(
        [0.0, 0.24, 0.83, 0.24]
    )  # 设置横向色条的宽度、高度和右下位置。
    colorbar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 100), cmap=cmap),
        cax=colorbar_ax,
        orientation="horizontal",
        ticks=[0, 50, 100],
    )  # 保留蓝—浅黄—红映射，将 0、50、100 从左到右排列。
    colorbar.ax.tick_params(
        labelsize=11, length=2, pad=3, colors="#333333"
    )  # 将排名刻度置于横向色条下方。
    colorbar.outline.set_edgecolor("#444444")  # 保持色条的深灰轮廓。
    colorbar.outline.set_linewidth(0.8)  # 使用与原色条一致的边框线宽。
    colorbar.solids.set_rasterized(False)  # 保留色条为可编辑矢量元素。
    output_path = (
        FIGURE_DIR
        / f"spinal_cord_cross_sample_top10_{METRIC_FILE_STEMS[metric]}_bubble_two_conditions.svg"
    )  # 更新原有两行图文件。
    fig.savefig(
        output_path, format="svg", facecolor="white", dpi=SAVE_DPI
    )  # 保存一份文字、气泡和图例均可编辑的 SVG。
    plt.close(fig)  # 释放图形资源。
    return output_path  # 返回导出的图稿路径。


for metric in METRICS:  # 将同一版式应用于 SCC、PCC 和 Moran’s BV。
    plot_cross_tissue_bubbles(metric)


# Main 4d; Supp 6c-d: Xenium per-protein SCC, PCC, and Moran's BV.
# 按当前方法顺序为 Xenium 散点和图例建立独立的十二色映射。
xenium_palette = [
    "#8dd3c7",
    "#ffffb3",
    "#bebada",
    "#fb8072",
    "#80b1d3",
    "#fdb462",
    "#b3de69",
    "#fccde5",
    "#d9d9d9",
    "#bc80bd",
    "#d9d9d9",
    "#969696",
]
xenium_method_colors = dict(zip(PLOT_METHOD_ORDER, xenium_palette))
xenium_per_protein_df = protein_mean_df[protein_mean_df["experiment"] == "xenium"][
    ["method_dir", "Protein", "SCC", "PCC", "Moran_BV"]
]

xenium_method_offsets = dict(
    zip(
        PLOT_METHOD_ORDER,
        np.linspace(-0.28, 0.28, len(PLOT_METHOD_ORDER)),
    )
)
xenium_ours_methods = {
    "ours-no_he_no_he_prompt_in_sc_he_projection_neck_spatial_bias",
    "ours-no_he_prompt_in_sc_he_projection_neck_spatial_bias",
}
xenium_method_offsets["ours-no_he_no_he_prompt_in_sc_he_projection_neck_spatial_bias"] = -0.18
xenium_method_offsets["ours-no_he_prompt_in_sc_he_projection_neck_spatial_bias"] = 0.18

xenium_metric_paths = []
for metric in ["SCC", "PCC", "Moran_BV"]:
    protein_order = (
        xenium_per_protein_df[
            xenium_per_protein_df["method_dir"]
            == "ours-no_he_prompt_in_sc_he_projection_neck_spatial_bias"
        ]
        .set_index("Protein")[metric]
        .sort_values()
        .index.tolist()
    )
    y_positions = np.arange(len(protein_order))
    figure_height = 0.36 * len(protein_order) + 2.0
    fig, ax = plt.subplots(figsize=(7.2, figure_height))
    fig.subplots_adjust(left=0.17, right=0.96, top=0.94, bottom=0.08)
    for method_dir in PLOT_METHOD_ORDER:
        protein_values = (
            xenium_per_protein_df[xenium_per_protein_df["method_dir"] == method_dir]
            .set_index("Protein")[metric]
            .reindex(protein_order)
        )
        is_ours = method_dir in xenium_ours_methods
        ax.scatter(
            protein_values.to_numpy(float),
            y_positions + xenium_method_offsets[method_dir],
            s=58 if is_ours else 24,
            color=xenium_method_colors[method_dir],
            edgecolors="black" if is_ours else "none",
            linewidths=1.15 if is_ours else 0,
            alpha=1.0,
            zorder=3 if is_ours else 2,
            label=PLOT_METHOD_DISPLAY[method_dir],
        )
    ax.axvline(0, color="#555555", linestyle=":", linewidth=0.8)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(protein_order, fontsize=9)
    ax.tick_params(axis="x", labelsize=9)
    ax.set_xlabel(METRIC_LABELS[metric], fontsize=11)
    ax.set_ylabel("Protein", fontsize=11)
    ax.set_title(
        f"Xenium per-protein {METRIC_LABELS[metric]}",
        fontsize=13,
        loc="center",
    )
    ax.grid(True, axis="both", color="#d9d9d9", linewidth=0.6)
    ax.set_axisbelow(True)
    legend_top = 0.965
    legend_step = 0.018
    legend_bottom = legend_top - legend_step * len(PLOT_METHOD_ORDER)
    legend_box = mpl.patches.FancyBboxPatch(
        (0.035, legend_bottom),
        0.36,
        legend_top - legend_bottom,
        boxstyle="round,pad=0.004",
        transform=ax.transAxes,
        facecolor="white",
        edgecolor="#bdbdbd",
        linewidth=0.6,
        zorder=4,
    )
    ax.add_patch(legend_box)
    for legend_index, method_dir in enumerate(PLOT_METHOD_ORDER):
        legend_y = legend_top - legend_step * (legend_index + 0.5)
        is_ours = method_dir in xenium_ours_methods
        ax.scatter(
            [0.057],
            [legend_y],
            transform=ax.transAxes,
            s=58 if is_ours else 24,
            color=xenium_method_colors[method_dir],
            edgecolors="black" if is_ours else "none",
            linewidths=1.15 if is_ours else 0,
            zorder=5,
            clip_on=False,
        )
        ax.text(
            0.078,
            legend_y,
            PLOT_METHOD_DISPLAY[method_dir],
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=7.5,
            zorder=6,
        )
    output_path = FIGURE_DIR / f"xenium_per_protein_{METRIC_FILE_STEMS[metric]}.svg"
    rasterize_non_text(fig)
    fig.savefig(
        output_path,
        format="svg",
        facecolor="white",
        dpi=SAVE_DPI,
    )
    plt.close(fig)  # Release the exported figure.
    xenium_metric_paths.append(output_path)

for path in xenium_metric_paths:
    print(path)


# Supp 7a-f: alignment weight, multi-scale fusion, and cross-attention ablations.
ABLATION_REFERENCE = "ours-no_he_prompt_in_sc_he_projection_neck_spatial_bias"
ABLATION_METHOD_DISPLAY = {
    ABLATION_REFERENCE: "Full model",
    "ours-no_he_prompt_in_sc_he_projection_neck_spatial_bias_no_alignment": "w/o alignment",
    "ours-no_he_prompt_in_sc_he_projection_neck_spatial_bias_mean": "Mean pooling",
    "ours-no_he_prompt_in_sc_he_projection_neck_spatial_bias_align_w1": "Alignment weight = 1",
    "ours-no_he_prompt_in_sc_he_projection_neck_spatial_bias_align_w0.5": "Alignment weight = 0.5",
    "ours-no_he_prompt_in_sc_he_projection_neck_spatial_bias_lstm": "LSTM fusion",
    "ours-no_he_prompt_in_sc_he_projection_neck_spatial_bias_no_pretrain": "w/o pretraining",
}
ABLATION_SETTINGS = {
    "188374": {
        "test_dataset": "188374",
        "statistic": "median",
        "display": "Private Spinal Cord (in-sample)",
    },
    "188374_to_challenge_train": {
        "test_dataset": "challenge_train",
        "statistic": "top10_mean",
        "display": "Spinal Cord -> Challenge Train",
    },
    "188374_to_challenge_test": {
        "test_dataset": "challenge_test",
        "statistic": "top10_mean",
        "display": "Spinal Cord -> Challenge Test",
    },
}


ALIGNMENT_MODELS = {
    f"{ABLATION_REFERENCE}_no_alignment": ("0", "w/o alignment"),
    ABLATION_REFERENCE: ("0.1", "BRIDGE-SP"),
    f"{ABLATION_REFERENCE}_align_w0.5": ("0.5", ""),
    f"{ABLATION_REFERENCE}_align_w1": ("1.0", ""),
}  # 按图中顺序记录各模型的权重标签和补充说明。
PAIRWISE_ABLATIONS = [
    ("ours-no_he_prompt_in_sc_he_projection_neck_spatial_bias_mean", "mean_pooling"),
    ("ours-no_he_prompt_in_sc_he_projection_neck_spatial_bias_lstm", "lstm_fusion"),
]
# 森林图使用当前 palette 中较深的蓝色、珊瑚色和紫色。
ABLATION_METRIC_COLORS = {"SCC": "#80b1d3", "PCC": "#fb8072", "Moran_BV": "#bc80bd"}
ablation_figure_paths = []


def add_ablation_comparison_line(
    ax: plt.Axes, x1: float, x2: float, y: float, text_offset: float, text: str
) -> None:
    """
    输入参数:
        ax (matplotlib.axes.Axes): 需要添加模型比较横线的坐标轴。
        x1 (float): Full model 对应点或柱子的 x 坐标。
        x2 (float): 被比较消融模型对应点或柱子的 x 坐标。
        y (float): 比较横线的 y 坐标。
        text_offset (float): 标注文字相对横线向上的距离。
        text (str): 仅包含 delta、区间和 P-value 的两行标注。
    返回值:
        None。
    函数作用:
        在原始指标图上方添加可在 SVG 中独立移动的无端点比较直线和精简统计标注。
    """
    # 单独保存比较线对象，避免其被合并进栅格图层。
    (comparison_line,) = ax.plot([x1, x2], [y, y], color="black", linewidth=1.2, clip_on=False)
    comparison_line.set_label(
        "_vector_comparison"
    )  # Keep statistical brackets as editable vectors.
    ax.text((x1 + x2) / 2, y + text_offset, text, ha="center", va="bottom", fontsize=9)


for experiment in ("188374_to_challenge_train", "188374_to_challenge_test"):  # 遍历两个跨组织任务。
    setting = ABLATION_SETTINGS[experiment]  # 读取任务显示名称。
    statistic_label = "Top-10 Mean"
    # 将四个 alignment weight 从上到下排成森林图行。
    y_positions = np.arange(len(ALIGNMENT_MODELS))[::-1]
    y_lookup = dict(zip(ALIGNMENT_MODELS, y_positions))
    reference_y = y_lookup[ABLATION_REFERENCE]
    # 三个指标共用横轴范围，便于直接比较原始指标及其 95% CI。
    alignment_rows = ablation_summary_df[
        (ablation_summary_df["experiment"] == experiment)
        & ablation_summary_df["method_dir"].isin(ALIGNMENT_MODELS)
        & ablation_summary_df["metric"].isin(METRICS)
    ]
    alignment_lower = float(alignment_rows["ci_low"].min())
    alignment_upper = float(alignment_rows["ci_high"].max())
    alignment_span = alignment_upper - alignment_lower  # Scale margins to the published intervals.
    x_limits = (alignment_lower - alignment_span * 0.12, alignment_upper + alignment_span * 0.12)
    # 整张森林图固定为横向黄金比例，第一列专门放 alignment weight 标签。
    golden_ratio = (1.0 + np.sqrt(5.0)) / 2.0
    fig = plt.figure(figsize=(13, 13 / golden_ratio))
    grid = fig.add_gridspec(1, 4, width_ratios=[0.34, 1.0, 1.0, 1.0], wspace=0.10)
    label_ax = fig.add_subplot(grid[0])
    metric_axes = [fig.add_subplot(grid[index]) for index in range(1, 4)]
    # 设置左侧标签列。
    label_ax.set_xlim(0.0, 1.0)
    label_ax.set_ylim(-0.62, 3.52)
    label_ax.axis("off")
    label_ax.text(
        0.0,
        1.02,
        "Alignment weight",
        transform=label_ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )
    # 写入权重主标签及必要的模型说明。
    for method_dir, (weight_label, description) in ALIGNMENT_MODELS.items():
        row_y = y_lookup[method_dir]
        font_weight = "bold" if method_dir == ABLATION_REFERENCE else "normal"
        label_ax.text(
            0.08,
            row_y + 0.06,
            weight_label,
            ha="left",
            va="center",
            fontsize=10,
            fontweight=font_weight,
        )
        if description:
            label_ax.text(
                0.08, row_y - 0.16, description, ha="left", va="center", fontsize=9, color="#666666"
            )
    # 分别绘制 SCC、PCC 和 Moran's BV 三个森林图面板。
    for metric_ax, metric in zip(metric_axes, METRICS):
        plot_rows = (
            alignment_rows[alignment_rows["metric"] == metric]
            .set_index("method_dir")
            .reindex(ALIGNMENT_MODELS)
        )
        # 每个权重用点表示原始指标，用水平误差线表示 95% CI。
        for method_dir in ALIGNMENT_MODELS:
            row = plot_rows.loc[method_dir]
            row_y = y_lookup[method_dir]
            value = float(row["value"])
            ci_low = float(row["ci_low"])
            ci_high = float(row["ci_high"])
            x_error = np.array([[value - ci_low], [ci_high - value]])
            metric_ax.errorbar(
                value,
                row_y,
                xerr=x_error,
                color=ABLATION_METRIC_COLORS[metric],
                marker="o",
                markersize=6,
                linewidth=1.5,
                capsize=4,
                zorder=2,
            )
            # Reference 行只标记基准，其余行标记相对 0.1 的 delta、区间和 P-value。
            if method_dir == ABLATION_REFERENCE:
                metric_ax.text(
                    value,
                    row_y - 0.27,
                    "Reference",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="#666666",
                )
            else:
                delta_text = f"Δ {row['delta']:+.3f} [{row['delta_ci_low']:.3f}, {row['delta_ci_high']:.3f}]".replace(
                    "-", "−"
                )
                p_text = "P < 0.001" if row["p_value"] < 0.001 else f"P = {row['p_value']:.3f}"
                metric_ax.text(
                    value, row_y - 0.20, delta_text, ha="center", va="center", fontsize=9
                )
                metric_ax.text(value, row_y - 0.40, p_text, ha="center", va="center", fontsize=9)
        # 统一面板标题、横轴范围和简洁坐标轴样式。
        metric_ax.set_title(METRIC_LABELS[metric], fontsize=11, fontweight="bold", pad=10)
        metric_ax.set_xlim(*x_limits)
        metric_ax.set_ylim(-0.62, 3.52)
        metric_ax.set_yticks(y_positions)
        metric_ax.set_yticklabels([])
        metric_ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5))
        metric_ax.tick_params(axis="x", labelsize=9, colors="#666666")
        metric_ax.tick_params(axis="y", length=0)
        metric_ax.set_axisbelow(True)
        metric_ax.grid(False)
        metric_ax.grid(axis="x", color="#d9d9d9", linewidth=0.8, linestyle="--")
        metric_ax.spines["top"].set_visible(False)
        metric_ax.spines["right"].set_visible(False)
        metric_ax.spines["left"].set_color("#999999")
        metric_ax.spines["left"].set_linewidth(1.2)
        metric_ax.spines["bottom"].set_color("#999999")
        metric_ax.spines["bottom"].set_linewidth(1.2)
    # 压缩外边距，并在三个指标面板下方添加共享横轴标题。
    fig.subplots_adjust(left=0.04, right=0.98, top=0.90, bottom=0.13, wspace=0.10)
    # 将四个面板背景设为透明，使跨面板 reference 灰带保持连续。
    for panel_ax in [label_ax, *metric_axes]:
        panel_ax.set_facecolor("none")
        panel_ax.set_zorder(1)
    # 将 reference 行的数据坐标转换为 Figure 坐标并绘制一条完整灰带。
    band_bottom = fig.transFigure.inverted().transform(
        metric_axes[0].transData.transform((x_limits[0], reference_y - 0.42))
    )[1]
    band_top = fig.transFigure.inverted().transform(
        metric_axes[0].transData.transform((x_limits[0], reference_y + 0.42))
    )[1]
    reference_band = mpl.patches.Rectangle(
        (0.04, band_bottom),
        0.94,
        band_top - band_bottom,
        transform=fig.transFigure,
        facecolor="#f3f3f3",
        edgecolor="none",
        zorder=0,
    )
    fig.add_artist(reference_band)
    fig.text(0.61, 0.055, f"{statistic_label} metric value", ha="center", va="center", fontsize=10)
    rasterize_non_text(fig)
    figure_path = FIGURE_DIR / f"ablation_alignment_weights_{experiment}.svg"
    fig.savefig(figure_path, format="svg", dpi=SAVE_DPI)
    plt.close(fig)  # Release the exported figure.
    ablation_figure_paths.append(figure_path)

    for method_dir, file_stem in PAIRWISE_ABLATIONS:
        reference_rows = (
            ablation_summary_df[
                (ablation_summary_df["experiment"] == experiment)
                & (ablation_summary_df["method_dir"] == ABLATION_REFERENCE)
            ]
            .set_index("metric")
            .reindex(METRICS)
        )
        method_rows = (
            ablation_summary_df[
                (ablation_summary_df["experiment"] == experiment)
                & (ablation_summary_df["method_dir"] == method_dir)
            ]
            .set_index("metric")
            .reindex(METRICS)
        )
        reference_values = reference_rows["value"].to_numpy(dtype=float)
        method_values = method_rows["value"].to_numpy(dtype=float)
        reference_ci_low = reference_rows["ci_low"].to_numpy(dtype=float)
        reference_ci_high = reference_rows["ci_high"].to_numpy(dtype=float)
        method_ci_low = method_rows["ci_low"].to_numpy(dtype=float)
        method_ci_high = method_rows["ci_high"].to_numpy(dtype=float)
        metric_positions = np.arange(len(METRICS))
        bar_width = 0.34
        reference_positions = metric_positions - bar_width / 2
        method_positions = metric_positions + bar_width / 2
        fig, ax = plt.subplots(figsize=(10, 7.5))
        # 使用 Pastel1 浅蓝和浅粉区分完整模型与消融模型，并添加黑色柱体外框。
        ax.bar(
            reference_positions,
            reference_values,
            width=bar_width,
            color="#b3cde3",
            edgecolor="black",
            linewidth=1.0,
            label="Full model",
        )
        ax.bar(
            method_positions,
            method_values,
            width=bar_width,
            color="#fbb4ae",
            edgecolor="black",
            linewidth=1.0,
            label=ABLATION_METHOD_DISPLAY[method_dir],
        )
        ax.errorbar(
            reference_positions,
            reference_values,
            yerr=np.vstack(
                [reference_values - reference_ci_low, reference_ci_high - reference_values]
            ),
            fmt="none",
            ecolor="black",
            elinewidth=1.2,
            capsize=4,
            capthick=1.2,
        )
        ax.errorbar(
            method_positions,
            method_values,
            yerr=np.vstack([method_values - method_ci_low, method_ci_high - method_values]),
            fmt="none",
            ecolor="black",
            elinewidth=1.2,
            capsize=4,
            capthick=1.2,
        )
        raw_span = float(
            np.concatenate([reference_ci_high, method_ci_high]).max()
        )  # Scale annotations to the tallest interval.
        comparison_y_values = []
        for metric_index, metric in enumerate(METRICS):
            comparison_y = (
                max(reference_ci_high[metric_index], method_ci_high[metric_index]) + raw_span * 0.05
            )
            comparison_text = f"Δ={method_rows.loc[metric, 'delta']:.3f} [{method_rows.loc[metric, 'delta_ci_low']:.3f}, {method_rows.loc[metric, 'delta_ci_high']:.3f}]\nP = {method_rows.loc[metric, 'p_value']:.3f}"
            add_ablation_comparison_line(
                ax,
                reference_positions[metric_index],
                method_positions[metric_index],
                comparison_y,
                raw_span * 0.018,
                comparison_text,
            )
            comparison_y_values.append(comparison_y)
        ax.set_xticks(metric_positions)
        ax.set_xticklabels([METRIC_LABELS[metric] for metric in METRICS])
        ax.set_ylabel(f"Original {statistic_label} Metric Value")
        ax.set_title(f"Full model vs {ABLATION_METHOD_DISPLAY[method_dir]}\n{setting['display']}")
        ax.set_ylim(0, max(comparison_y_values) + raw_span * 0.30)
        ax.set_xlim(metric_positions[0] - 0.55, metric_positions[-1] + 0.55)
        ax.grid(axis="y", alpha=0.28)
        ax.legend(frameon=False, loc="upper right", fontsize=11, handlelength=1.5)
        fig.tight_layout()
        rasterize_non_text(fig)
        figure_path = FIGURE_DIR / f"ablation_full_vs_{file_stem}_{experiment}.svg"
        fig.savefig(figure_path, format="svg", bbox_inches="tight", dpi=SAVE_DPI)
        plt.close(fig)  # Release the exported figure.
        ablation_figure_paths.append(figure_path)

for path in ablation_figure_paths:
    print(path)


# Supp 7g, 8a; Main 1d-e: branch ablations and pretraining summaries.
BRANCH_ABLATIONS = {  # 按形态、定量 RNA、基础模型分支排列热图行。
    "ours-no_he_no_he_prompt_in_sc_he_projection_neck_spatial_bias": "Morphology\n(H&E)",
    "ours-no_lstm_no_he_prompt_in_sc_he_projection_neck_spatial_bias": "Quantitative RNA\n(LSTM)",
    "ours-no_sc_no_he_prompt_in_sc_he_projection_neck_spatial_bias": "Foundation model\n(scConcept)",
}


FOREST_GROUPS = {  # 按图中顺序记录任务分组及显示名称。
    "In-sample": {
        "challenge_train": "Challenge Train",
        "challenge_test": "Challenge Test",
        "188374": "Spinal Cord",
    },
    "Cross-sample": {
        "challenge_train_to_challenge_test": "Train → Test",
        "challenge_test_to_challenge_train": "Test → Train",
    },
    "Cross-site": {
        "188374_to_challenge_train": "Spinal → Train",
        "188374_to_challenge_test": "Spinal → Test",
        "challenge_train_to_188374": "Train → Spinal",
        "challenge_test_to_188374": "Test → Spinal",
    },
}


branch_rows = read_table(TABLES / "branch_ablation_heatmap.csv")  # Load the 27 branch comparisons.
branch_delta_matrix = branch_rows.pivot(
    index="plot_row", columns="plot_column", values="delta"
).to_numpy()  # Preserve the original row and column order.
branch_p_matrix = branch_rows.pivot(
    index="plot_row", columns="plot_column", values="p_value"
).to_numpy()  # Align significance marks to effects.
challenge_pretrain_scc_forest_df = read_table(
    TABLES / "ablation_pretrain_vs_no_pretrain_challenge_train_test.csv"
)  # Load nine tasks and four pooled estimates.
pretrain_core_df = challenge_pretrain_scc_forest_df.loc[
    challenge_pretrain_scc_forest_df["row_type"].isin(["group", "overall"]),
    ["group", "median_delta_scc", "ci_low", "ci_high", "n_proteins"],
].rename(
    columns={"group": "label", "median_delta_scc": "estimate"}
)  # Reuse pooled values for Main Fig. 1d.
pretrain_core_df["label"] = pretrain_core_df["label"].replace(
    {"Cross-site": "Cross-tissue"}
)  # Match the panel's group labels.
module_core_df = read_table(
    TABLES / "ablation_core_design_modules_scc.csv"
)  # Load the four module estimates.


branch_cmap = mpl.colors.LinearSegmentedColormap.from_list(
    "branch_delta", ["#B3CDE3", "#FFFFCC", "#FBB4AE"], N=257
)  # 将负值、零值、正值映射为浅蓝、淡黄、浅红。
fig = plt.figure(figsize=(13.7, 4.9), facecolor="white")  # 使用原热图的横向画布。
ax = fig.add_axes([0.21, 0.31, 0.70, 0.45])  # 为行标签和分组标题预留空间。
cax = fig.add_axes([0.93, 0.31, 0.014, 0.45])  # 在右侧放置共享色条。
sns.heatmap(
    branch_delta_matrix,
    ax=ax,
    cbar_ax=cax,
    cmap=branch_cmap,
    vmin=-0.08,
    vmax=0.08,
    linewidths=1.5,
    linecolor="white",
    xticklabels=["SCC", "PCC", "Moran’s BV"] * 3,
    yticklabels=list(BRANCH_ABLATIONS.values()),
    cbar_kws={"label": "Δ"},
)  # 绘制 27 个效果量格子。
ax.set(xlabel="", ylabel="")  # 清空轴名称。
ax.tick_params(
    axis="x",
    top=True,
    bottom=False,
    labeltop=True,
    labelbottom=False,
    length=0,
    pad=8,
    labelsize=10,
)  # 在每组上方显示指标名称。
ax.tick_params(axis="y", length=0, pad=12, labelsize=12)  # 设置分支标签间距。
plt.setp(ax.get_xticklabels(), rotation=0)  # 横向显示指标名称。
plt.setp(ax.get_yticklabels(), rotation=0, ha="right", va="center")  # 居中对齐分支名称。
for group_index, label in enumerate(
    ["Spinal cord in-sample", "Spinal cord → STP development", "Spinal cord → STP test"]
):  # 标注三个任务。
    ax.text(
        group_index * 3 + 1.5,
        1.30,
        label,
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=12,
        fontweight="semibold",
        linespacing=1.25,
    )
    ax.plot(
        [group_index * 3 + 0.08, group_index * 3 + 2.92],
        [1.22, 1.22],
        transform=ax.get_xaxis_transform(),
        color="#b8b8b8",
        linewidth=0.8,
        clip_on=False,
    )  # 用短横线标明每组范围。
for boundary in [3, 6]:  # 分隔三个任务的列组。
    ax.axvline(boundary, color="white", linewidth=5)
for row in range(3):  # 逐行标注三个分支。
    for column in range(9):  # 逐列标注三个任务的指标。
        delta = branch_delta_matrix[row, column]  # 读取带符号效果量。
        star = "*" if branch_p_matrix[row, column] < 0.05 else ""  # 用星号标记双侧 P < 0.05。
        ax.text(
            column + 0.5,
            row + 0.5,
            f"{delta:+.4f}{star}",
            ha="center",
            va="center",
            color="#222222",
            fontsize=12,
        )  # 将数值与星号写入同一可编辑文本对象。
cax.set_yticks([-0.08, 0, 0.08])  # 标注色阶端点和零值。
cax.yaxis.set_major_formatter(
    mpl.ticker.FuncFormatter(lambda value, position: "0" if value == 0 else f"{value:+.2f}")
)  # 显示色条刻度的正负号。
cax.tick_params(labelsize=9, length=3)  # 设置色条刻度样式。
cax.yaxis.label.set_size(10)  # 设置色条标签字号。
branch_figure_path = FIGURE_DIR / "branch_ablation_heatmap.svg"  # 沿用热图文件路径。
fig.savefig(
    branch_figure_path, format="svg", bbox_inches="tight", facecolor="white"
)  # 保存可编辑 SVG。
plt.close(fig)  # 释放当前图形。


group_plot_ranges = {}  # 保存分组阴影的起点、高度和标签位置。
current_y = 0.0  # 从图顶端开始排列。
for group in FOREST_GROUPS:  # 为三个实验组依次分配纵坐标。
    row_indices = challenge_pretrain_scc_forest_df.index[
        challenge_pretrain_scc_forest_df["group"] == group
    ]
    group_start_y = current_y
    challenge_pretrain_scc_forest_df.loc[row_indices, "plot_y"] = (
        np.arange(len(row_indices)) + current_y
    )  # 组内各行等距排列。
    current_y += len(row_indices)
    group_plot_ranges[group] = (
        group_start_y - 0.42,
        current_y - 0.58 - (group_start_y - 0.42),
        (group_start_y + current_y - 1.0) / 2.0,
    )  # 阴影覆盖组内全部行。
    current_y += 0.75  # 为下一组预留间隔。
challenge_pretrain_scc_forest_df.loc[
    challenge_pretrain_scc_forest_df["row_type"] == "overall", "plot_y"
] = current_y  # 将 Overall 放在最后。
group_plot_ranges["Overall"] = (current_y - 0.42, 0.84, current_y)  # 设置 Overall 的独立阴影。
fig, ax = plt.subplots(figsize=(16, 10.5))  # 为左侧分组名和右侧统计标注预留横向空间。
for group, (
    start_y,
    height,
    label_y,
) in group_plot_ranges.items():  # 统一绘制各组和 Overall 的背景与组名。
    background = mpl.patches.Rectangle(
        (-0.40, start_y),
        1.43 - (-0.40),
        height,
        transform=ax.get_yaxis_transform(),
        facecolor="#F3F3F3",
        edgecolor="none",
        zorder=0,
        clip_on=False,
    )
    background.set_in_layout(False)  # 避免轴外阴影压缩主绘图区。
    ax.add_patch(background)
    ax.text(
        -0.29,
        label_y,
        group,
        transform=ax.get_yaxis_transform(),
        rotation=90,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#333333",
        clip_on=False,
    )  # 在左侧竖排显示组名。
for row in challenge_pretrain_scc_forest_df.itertuples(index=False):  # 绘制十三行效果量和置信区间。
    is_setting = row.row_type == "setting"
    color = "#80b1d3" if is_setting else "#fb8072"  # 普通任务为蓝色，Combined 和 Overall 为珊瑚色。
    ax.errorbar(
        row.median_delta_scc,
        row.plot_y,
        xerr=[[row.median_delta_scc - row.ci_low], [row.ci_high - row.median_delta_scc]],
        fmt="o",
        color=color,
        ecolor=color,
        elinewidth=1.8 if is_setting else 2.4,
        capsize=4 if is_setting else 5,
        capthick=1.5 if is_setting else 2.0,
        markersize=7.5 if is_setting else 9.5,
        zorder=3,
    )  # 用较粗的点线突出汇总行。
    ax.text(
        1.02,
        row.plot_y,
        f"{row.median_delta_scc:.3f} [{row.ci_low:.3f}, {row.ci_high:.3f}]",
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="center",
        fontsize=10,
        clip_on=False,
    )  # 标注效果量和 CI。
    ax.text(
        1.29,
        row.plot_y,
        format_p_value(row.p_value),
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="center",
        fontsize=10,
        clip_on=False,
    )  # 标注双侧 P 值。
ci_min = float(challenge_pretrain_scc_forest_df["ci_low"].min())  # 获取所有 CI 的左边界。
ci_max = float(challenge_pretrain_scc_forest_df["ci_high"].max())  # 获取所有 CI 的右边界。
ci_span = ci_max - ci_min
ax.axvline(0, color="black", linewidth=1.1, linestyle="--", zorder=1)  # 标出零效应线。
ax.set_xlim(
    min(ci_min, 0.0) - ci_span * 0.10, max(ci_max, 0.0) + ci_span * 0.10
)  # 为 CI 两端预留空白。
ax.set_ylim(current_y + 0.7, -0.7)  # 按表格顺序从上到下显示。
ax.set_yticks(challenge_pretrain_scc_forest_df["plot_y"])
ax.set_yticklabels(challenge_pretrain_scc_forest_df["label"])
for tick_label, row_type in zip(
    ax.get_yticklabels(), challenge_pretrain_scc_forest_df["row_type"]
):  # 加粗 Combined 和 Overall 标签。
    tick_label.set_fontweight("normal" if row_type == "setting" else "bold")
ax.set_xlabel("ΔSCC (Full pretrained − No pretrain)")
ax.set_title(
    "Pretraining effect across nine evaluation settings\nMedian ΔSCC with protein-level bootstrap 95% CI",
    loc="left",
)
ax.text(
    1.02,
    1.01,
    "Effect size (95% CI)",
    transform=ax.transAxes,
    ha="left",
    va="bottom",
    fontsize=11,
    fontweight="bold",
    clip_on=False,
)  # 添加效果量列表头。
ax.text(
    1.29,
    1.01,
    "P-value",
    transform=ax.transAxes,
    ha="left",
    va="bottom",
    fontsize=11,
    fontweight="bold",
    clip_on=False,
)  # 添加 P 值列表头。
ax.grid(axis="x", alpha=0.22)  # 保留横轴参考网格。
ax.grid(axis="y", visible=False)
fig.subplots_adjust(left=0.22, right=0.70, top=0.90, bottom=0.10)  # 固定主绘图区和两侧标注区域。
rasterize_non_text(fig)  # 保留可编辑文字并栅格化非文字元素。
challenge_pretrain_figure_path = (
    FIGURE_DIR / "ablation_pretrain_vs_no_pretrain_challenge_train_test.svg"
)
fig.savefig(
    challenge_pretrain_figure_path, format="svg", bbox_inches="tight", dpi=SAVE_DPI
)  # 保存森林图。
plt.close(fig)  # Release the exported figure.


core_experiment_color, core_summary_color = "#80b1d3", "#fb8072"  # 普通行用蓝色，汇总行用珊瑚色。
module_full_value = module_core_df.loc[module_core_df["label"] == "Full model", "estimate"].iloc[
    0
]  # 获取模块图参考线的位置。
for (
    panel_df,
    xlabel,
    reference,
    highlight,
    file_stem,
    panel_ticks,
) in [  # 定义两张图的数据、横轴、参考线、强调行和刻度。
    (
        pretrain_core_df,
        "Median paired ΔSCC",
        0.0,
        "Overall",
        "pretraining",
        [-0.02, 0.00, 0.02, 0.04],
    ),
    (
        module_core_df,
        "Top-10 mean SCC",
        module_full_value,
        "Full model",
        "modules",
        [0.25, 0.30, 0.35, 0.40],
    ),
]:
    panel_fig = plt.figure(figsize=(8.3, 4.8), facecolor="white")  # 创建固定尺寸的画布。
    panel_ax = panel_fig.add_axes([0.31, 0.20, 0.65, 0.64])  # 为左侧标签和横轴标题预留空间。
    panel_ax.grid(False, which="both", axis="both")  # 关闭横纵轴网格线。
    panel_y = np.arange(len(panel_df), dtype=float)  # 按表格顺序安排各行。
    panel_y[-1] += 0.2  # 在汇总行前增加间距。
    panel_ax.axvline(
        reference,
        color=core_summary_color if file_stem == "modules" else "#888888",
        linestyle=(0, (4, 3)),
        linewidth=1.3,
        zorder=1,
    )  # 标出零效应或完整模型的参考值。
    for y, row in zip(panel_y, panel_df.itertuples(index=False)):  # 逐行绘制效果量及 CI。
        color = (
            core_summary_color if row.label == highlight else core_experiment_color
        )  # 突出 Overall 和完整模型。
        panel_ax.errorbar(  # 绘制点估计与非对称 95% CI。
            row.estimate,
            y,
            xerr=[[row.estimate - row.ci_low], [row.ci_high - row.estimate]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=2.8,
            capsize=0,
            markersize=9 if row.label == highlight else 8,
            zorder=3,
        )
    panel_ax.axhline(panel_y[-1] - 0.6, color="#D9D9D9", linewidth=1.1, zorder=0)  # 分隔汇总行。
    panel_ax.set(
        yticks=panel_y,
        yticklabels=panel_df["label"],
        ylim=(panel_y[-1] + 0.45, -0.45),
        xlabel=xlabel,
    )  # 设置行标签、显示顺序与横轴标题。
    panel_ax.get_yticklabels()[-1].set_fontweight("bold")  # 加粗汇总行标签。
    panel_ax.spines[["top", "right", "left"]].set_visible(False)  # 隐藏上、右、左边框。
    panel_ax.spines["bottom"].set(color="#555555", linewidth=1.2)  # 设置底部边框样式。
    panel_ax.tick_params(axis="y", length=0, pad=12)  # 调整行标签间距并隐藏纵轴刻度线。
    panel_ax.tick_params(
        axis="x", bottom=True, length=5, width=1.2, color="#555555"
    )  # 设置横轴刻度线。
    tick_padding = (panel_ticks[1] - panel_ticks[0]) / 4  # 在横轴两端预留四分之一个刻度间隔。
    panel_ax.set_xticks(panel_ticks)  # 设置四个横轴刻度。
    panel_ax.set_xlim(
        panel_ticks[0] - tick_padding, panel_ticks[-1] + tick_padding
    )  # 固定横轴范围。
    panel_ax.xaxis.set_major_formatter(
        mpl.ticker.StrMethodFormatter("{x:.2f}")
    )  # 统一刻度小数位数。
    panel_path = FIGURE_DIR / f"ablation_core_design_{file_stem}_scc.svg"  # 设置图片路径。
    panel_fig.savefig(panel_path, format="svg")  # 保存 SVG。
    plt.close(panel_fig)  # Release the exported figure.
