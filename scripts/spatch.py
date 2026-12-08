from common import (
    DATA,
    np,
    output_dir,
    plt,
    read_table,
    sns,
)  # Draw transfer distributions and paired-effect summaries.

FIGURE_DIR = output_dir("spatch")  # Save the two SPATCH supplementary panels.

PAIR_KEYS = ["source_technology", "source_tissue", "target_technology", "target_tissue"]
# 固定三个指标的列名和展示顺序。
METRICS = ["SCC", "PCC", "Moran_BV"]
METRIC_LABELS = {"SCC": "SCC", "PCC": "PCC", "Moran_BV": "Moran's BV"}
# 固定三类迁移的内部顺序和图中标签。
TRANSFER_ORDER = [
    "same_technology_cross_tissue",
    "same_tissue_cross_technology",
    "cross_technology_cross_tissue",
]
TRANSFER_LABELS = {
    "same_technology_cross_tissue": "Same technology\ncross-tissue",
    "same_tissue_cross_technology": "Same tissue\ncross-technology",
    "cross_technology_cross_tissue": "Cross-technology\ncross-tissue",
}
# 设置论文图的基础风格。
plt.rcParams["svg.fonttype"] = "none"
sns.set_theme(style="whitegrid", context="talk")


spatch_transfer_delta_summary_df = read_table(
    DATA / "spatch" / "paired_delta_summary.csv"
)  # Load the original forest estimates.
pretrained_pair_df = read_table(
    DATA / "spatch" / "pretrained_pair_medians.csv"
)  # Load 210 published transfer pairs.
pair_columns = [
    "model",
    *PAIR_KEYS,
    "transfer_type",
]  # Retain each transfer's identifying metadata.
pair_counts = pretrained_pair_df.groupby(
    "transfer_type"
).size()  # Count pairs for the category labels.
n_proteins = int(
    spatch_transfer_delta_summary_df["n_proteins"].iloc[0]
)  # Read the shared protein count used by the paired analysis.


# 为三类迁移设置由上到下的森林图纵坐标。
forest_y = np.arange(len(TRANSFER_ORDER))[::-1].astype(float)
# 使用与 pretrained 原始性能箱线图一致的三类迁移配色。
transfer_palette = dict(zip(TRANSFER_ORDER, ["#fb8072", "#80b1d3", "#fdb462"]))
# 创建宽度更紧凑、高度略增加的三个横向森林图面板。
fig, axes = plt.subplots(1, 3, figsize=(14.5, 7.6), sharey=True)
# 逐面板绘制一个指标的 median paired delta 和 95% CI。
for ax, metric in zip(axes, METRICS):
    # 按固定迁移顺序排列当前指标的三行汇总结果。
    metric_summary_df = (
        spatch_transfer_delta_summary_df[spatch_transfer_delta_summary_df["metric"] == metric]
        .set_index("transfer_type")
        .reindex(TRANSFER_ORDER)
    )
    # 读取三类迁移的总体 protein-level paired delta 中位数。
    estimates = metric_summary_df["median_paired_delta"].to_numpy()
    # 读取 pair-cluster bootstrap 置信下限。
    ci_low = metric_summary_df["ci_low"].to_numpy()
    # 读取 pair-cluster bootstrap 置信上限。
    ci_high = metric_summary_df["ci_high"].to_numpy()
    # 读取三类迁移的双侧 paired Wilcoxon p-values。
    p_values = metric_summary_df["p_value"].to_numpy()
    # 计算同时包含零值与置信区间的横轴下限。
    metric_min = min(0.0, ci_low.min())
    # 计算同时包含零值与置信区间的横轴上限。
    metric_max = max(0.0, ci_high.max())
    # 计算用于横轴边距的显示跨度。
    metric_span = metric_max - metric_min
    # 逐行绘制一种迁移类别的汇总森林线。
    for row_index, (y_position, transfer_type) in enumerate(zip(forest_y, TRANSFER_ORDER)):
        # 将当前类别的不对称置信区间转换为左右误差。
        row_xerr = np.array(
            [
                [estimates[row_index] - ci_low[row_index]],
                [ci_high[row_index] - estimates[row_index]],
            ]
        )
        # 使用同一类别颜色绘制总体 median paired delta 和 95% CI。
        ax.errorbar(
            estimates[row_index],
            y_position,
            xerr=row_xerr,
            fmt="o",
            color=transfer_palette[transfer_type],
            ecolor=transfer_palette[transfer_type],
            markeredgewidth=0,
            elinewidth=2.4,
            capsize=4,
            capthick=2.0,
            markersize=9,
            zorder=3,
        )
        # 对小于 0.001 的 p-value 使用阈值格式，其余保留三位小数。
        p_label = "<0.001" if p_values[row_index] < 0.001 else f"{p_values[row_index]:.3f}"
        # 在当前森林点线上方使用黑色标注总体效应量、置信区间和 p-value。
        ax.text(
            estimates[row_index],
            y_position + 0.23,
            f"Δ={estimates[row_index]:+.3f} [{ci_low[row_index]:+.3f}, {ci_high[row_index]:+.3f}]\np={p_label}",
            color="#000000",
            fontsize=8.5,
            va="bottom",
            ha="center",
        )
    # 添加两个模型无差异的竖向零值参考虚线。
    ax.axvline(0, color="#4D4D4D", linewidth=1.2, linestyle="--", zorder=1)
    # 在横轴两端为置信区间和统计文字保留紧凑边距。
    ax.set_xlim(metric_min - 0.16 * metric_span, metric_max + 0.16 * metric_span)
    # 固定三类迁移的纵向显示范围。
    ax.set_ylim(forest_y[-1] - 0.45, forest_y[0] + 0.68)
    # 设置白色面板背景以避免任何行阴影。
    ax.set_facecolor("#FFFFFF")
    # 使用黑色设置当前指标面板标题。
    ax.set_title(METRIC_LABELS[metric], fontweight="bold", color="#000000")
    # 使用黑色设置带方向的横轴标签。
    ax.set_xlabel("Median paired Δ", color="#000000")
    # 将横轴刻度统一保留三位小数。
    ax.xaxis.set_major_formatter("{x:.3f}")
    # 将全部坐标轴刻度文字设置为黑色。
    ax.tick_params(axis="both", colors="#000000")
    # 仅保留浅灰色竖向网格以辅助读取横轴值。
    ax.grid(axis="x", color="#D9D9D9", linewidth=1.0)
    # 关闭水平网格以避免形成行阴影效果。
    ax.grid(axis="y", visible=False)
    # 隐藏面板左侧和顶部边框以突出点线信息。
    sns.despine(ax=ax, left=True, bottom=False)
# 在最左面板显示三类迁移、pair 数量和公共 protein 数量。
axes[0].set_yticks(
    forest_y,
    [
        f"{TRANSFER_LABELS[item]}\n({int(pair_counts[item])} pairs × {n_proteins} proteins)"
        for item in TRANSFER_ORDER
    ],
)
# 将三类迁移的纵轴文字全部设置为黑色。
axes[0].tick_params(axis="y", colors="#000000")
# 使用黑色添加统一图题并说明中心估计和 protein 点。
fig.suptitle(
    "SPATCH protein-level pretrained effect\nMedian paired Δ with pair-cluster bootstrap 95% CI",
    fontsize=18,
    fontweight="bold",
    color="#000000",
    y=1.05,
)
# 在整图底部统一说明 paired delta 的计算方向。
fig.text(
    0.5,
    0.03,
    "Pretrained − No pretrain; >0 favors pretrained",
    ha="center",
    va="center",
    color="#000000",
    fontsize=13,
)
# 调整面板间距并为底部公共说明留白。
fig.tight_layout(rect=[0, 0.07, 1, 1], w_pad=1.6)
# 将更新后的 paired delta 森林图保存为可编辑文字的 SVG。
performance_figure_path = (
    FIGURE_DIR / "spatch_pretrained_vs_no_pretrain_protein_paired_delta_forest.svg"
)
# 写出指定的 SVG 森林图文件。
fig.savefig(performance_figure_path, format="svg", bbox_inches="tight", dpi=300)
plt.close(fig)  # Release the exported figure.
# 输出所有相关结果路径。


print(performance_figure_path)


pretrained_pair_long_df = pretrained_pair_df.melt(
    id_vars=pair_columns, value_vars=METRICS, var_name="metric", value_name="performance"
)
# 使用指定的珊瑚色、蓝色和橙色区分三类迁移。
pretrained_transfer_palette = transfer_palette  # Share the transfer colors between panels.
# 固定散点横向抖动的随机种子。
np.random.seed(0)
# 创建 SCC、PCC 和 Moran's BV 三个原始性能分面。
fig, axes = plt.subplots(1, 3, figsize=(18, 6.5), sharey=False)
# 逐面板绘制一个指标的跨 pair 性能分布。
for ax, metric in zip(axes, METRICS):
    # 提取当前指标的 210 个 pretrained pair-level protein medians。
    metric_df = pretrained_pair_long_df[pretrained_pair_long_df["metric"] == metric]
    # 使用不透明的 palette 配色箱线图展示每类迁移的分布。
    sns.boxplot(
        data=metric_df,
        x="transfer_type",
        y="performance",
        hue="transfer_type",
        order=TRANSFER_ORDER,
        hue_order=TRANSFER_ORDER,
        palette=pretrained_transfer_palette,
        saturation=1,
        width=0.62,
        showfliers=False,
        linewidth=1.2,
        legend=False,
        ax=ax,
    )
    # 以黑色叠加全部单个有向 pair protein median 点。
    sns.stripplot(
        data=metric_df,
        x="transfer_type",
        y="performance",
        order=TRANSFER_ORDER,
        color="#000000",
        jitter=0.18,
        size=2.5,
        linewidth=0,
        ax=ax,
    )
    # 添加零性能参考虚线。
    ax.axhline(0, color="#4D4D4D", linewidth=1.0, linestyle="--")
    # 将内部类别名替换为可读标签并标注 pair 数量。
    ax.set_xticks(
        np.arange(len(TRANSFER_ORDER)),
        [f"{TRANSFER_LABELS[item]}\n(n={int(pair_counts[item])})" for item in TRANSFER_ORDER],
    )
    # 设置当前指标面板标题和坐标轴标签。
    ax.set_title(METRIC_LABELS[metric], fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Pair-level protein median performance" if ax is axes[0] else "")
    # 仅保留水平网格以方便读取性能值。
    ax.grid(axis="x", visible=False)
# 添加 pretrained 单模型原始性能图的统一标题。
fig.suptitle(
    "SPATCH pretrained cross-dataset performance\nPair-level median across all proteins and three transfer classes",
    fontsize=18,
    fontweight="bold",
    y=1.04,
)
# 调整分面间距以避免类别标签重叠。
fig.tight_layout()
# 设置各迁移类别下 protein median 分布图的保存路径。
pretrained_figure_path = FIGURE_DIR / "spatch_cross_dataset_performance_median_by_transfer_type.svg"
# 将分布图保存为可编辑文字的 SVG。
fig.savefig(pretrained_figure_path, format="svg", bbox_inches="tight", dpi=300)
plt.close(fig)  # Release the exported figure.
# 输出分布图的保存路径。
print(pretrained_figure_path)
