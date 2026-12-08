from common import (
    DATA,
    np,
    output_dir,
    plt,
    read_table,
    sns,
)  # Read patient scores and draw paired bars.

from scipy.stats import bootstrap  # Reproduce the original patient-level percentile intervals.

OUTPUT_DIR = output_dir("cosmx")  # Save Main Fig. 4g and 4h.
RANDOM_SEED = 0  # Preserve the original bootstrap sequence.
SAMPLES = ["UM02", "UM04", "UM06-P", "UM07-R"]  # Keep paired patients in the original order.
performance_by_patient = read_table(
    DATA / "cosmx" / "patient_scores.csv"
)  # Read both sources and both classification tasks.


# 使用参考 notebook 完全一致的白色网格与 notebook 字号上下文。
sns.set_theme(style="whitegrid", context="notebook")
# 显式使用参考 SVG 中记录的 Arial 优先字体栈。
plt.rcParams["font.family"] = "sans-serif"
# 按参考 SVG 的顺序设置 Arial 及兼容回退字体。
plt.rcParams["font.sans-serif"] = [
    "Arial",
    "DejaVu Sans",
    "Liberation Sans",
    "Bitstream Vera Sans",
    "sans-serif",
]
# 固定参考图的全局正文与刻度字号。
plt.rcParams["font.size"] = 11
# 固定参考图的坐标轴标题字号。
plt.rcParams["axes.labelsize"] = 12
# 固定参考图的横轴刻度字号。
plt.rcParams["xtick.labelsize"] = 11
# 固定参考图的纵轴刻度字号。
plt.rcParams["ytick.labelsize"] = 11
# 固定参考图的图例字号。
plt.rcParams["legend.fontsize"] = 11
# 固定所有普通文字和轴标题使用正常字重。
plt.rcParams["font.weight"] = "normal"
plt.rcParams["axes.labelweight"] = "normal"
# 固定两种蛋白来源为参考图的浅蓝与浅粉配色。
source_colors = {"Predicted protein": "#b3cde3", "Adjacent-section true protein": "#fbb4ae"}
# 使用圆形和方形区分两种蛋白来源的逐患者点。
source_markers = {"Predicted protein": "o", "Adjacent-section true protein": "s"}
# 固定两种蛋白来源相对于每个指标中心的参考横向偏移。
source_offsets = {"Predicted protein": -0.16, "Adjacent-section true protein": 0.16}
# 定义每张独立图中的 AUROC 与 AUPRC 两组指标。
metric_specs = [("auroc", "AUROC"), ("auprc", "AUPRC")]
# 创建与参考 notebook 一致的可复现 bootstrap 随机数生成器。
bootstrap_rng = np.random.default_rng(RANDOM_SEED)


# 定义单个任务的参考样式配对柱状图函数。
def plot_task_barplot(task_name: str, title: str, filename: str) -> None:
    """绘制并保存一个分类任务的 AUROC/AUPRC 配对柱状图。

    参数
    ----
    task_name : str
        performance_by_patient 中用于筛选逐患者结果的任务名称。
    title : str
        当前独立图顶部显示的任务标题。
    filename : str
        当前透明 SVG 在 OUTPUT_DIR 中的文件名。

    返回
    ----
    None
        函数保存一张透明 SVG。

    核心职责
    --------
    按参考 notebook 样式绘制均值柱、bootstrap 95% CI、LOPO 点和患者配对线。
    """
    # 创建更窄、更高的单面板图以增大高度/宽度比例。
    figure, axis = plt.subplots(figsize=(6.2, 7.0))
    # 将整张图与坐标轴背景设为透明。
    figure.patch.set_alpha(0)
    axis.set_facecolor("none")
    # 初始化当前图中患者点、CI 与均值标签的最高位置。
    plot_top = 0.0
    # 依次绘制当前任务的 AUROC 与 AUPRC 两组结果。
    for metric_index, (metric, metric_label) in enumerate(metric_specs):
        # 提取当前任务及指标的两种蛋白来源逐患者结果。
        task_scores = performance_by_patient.loc[
            performance_by_patient["task"].eq(task_name),
            ["held_out_patient", "protein_source", metric],
        ]
        # 将逐患者结果转为患者×蛋白来源宽表以保持严格配对。
        paired_scores = task_scores.pivot(
            index="held_out_patient", columns="protein_source", values=metric
        ).loc[SAMPLES, list(source_colors)]
        # 为当前指标生成两种蛋白来源的固定无抖动横轴位置。
        paired_positions = {
            source: np.repeat(metric_index + source_offsets[source], len(paired_scores))
            for source in source_colors
        }
        # 依次用浅灰细线连接四位患者的配对分数。
        for patient_index in range(len(paired_scores)):
            # 绘制当前患者 predicted 与 adjacent true protein 之间的配对线。
            axis.plot(
                [
                    paired_positions["Predicted protein"][patient_index],
                    paired_positions["Adjacent-section true protein"][patient_index],
                ],
                [
                    paired_scores["Predicted protein"].iloc[patient_index],
                    paired_scores["Adjacent-section true protein"].iloc[patient_index],
                ],
                color="#BDBDBD",
                linewidth=0.8,
                alpha=0.50,
                zorder=2,
            )
        # 依次绘制两种蛋白来源的患者点、均值柱和 bootstrap 95% CI。
        for source in source_colors:
            # 提取当前蛋白来源的四个逐患者分数。
            source_values = paired_scores[source].to_numpy()
            # 绘制位于柱子和配对线前方的无抖动实心患者点。
            axis.scatter(
                paired_positions[source],
                source_values,
                s=42,
                marker=source_markers[source],
                color=source_colors[source],
                alpha=0.88,
                edgecolors="black",
                linewidth=0.5,
                zorder=3,
            )
            # 对四位患者的等权均值执行 10000 次 percentile bootstrap。
            bootstrap_result = bootstrap(
                (source_values,),
                np.mean,
                n_resamples=10000,
                confidence_level=0.95,
                method="percentile",
                random_state=bootstrap_rng,
            )
            # 提取均值和 percentile bootstrap 95% CI 上下限。
            mean_value = source_values.mean()
            ci_lower = bootstrap_result.confidence_interval.low
            ci_upper = bootstrap_result.confidence_interval.high
            # 将置信区间转换为 Matplotlib 所需的非对称误差长度。
            bootstrap_ci_error = np.array([[mean_value - ci_lower], [ci_upper - mean_value]])
            # 计算当前均值柱的固定横轴中心。
            bar_position = metric_index + source_offsets[source]
            # 在最底层绘制半透明均值柱和 percentile bootstrap 95% CI。
            axis.bar(
                bar_position,
                mean_value,
                width=0.28,
                yerr=bootstrap_ci_error,
                color=source_colors[source],
                edgecolor="black",
                linewidth=1.0,
                alpha=1.0,
                capsize=4,
                label=source if metric_index == 0 else "_nolegend_",
                error_kw={"ecolor": "black", "elinewidth": 1.7, "capthick": 1.7},
                zorder=1,
            )
            # 将均值标签放在 CI 上限和最高患者点二者较高值之上。
            mean_annotation_y = max(ci_upper, source_values.max()) + 0.018
            # 使用较大的黑色四位小数居中标注均值。
            axis.text(
                bar_position,
                mean_annotation_y,
                f"{mean_value:.4f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                color="#000000",
                zorder=4,
            )
            # 更新当前图需要容纳的最高文字位置。
            plot_top = max(plot_top, mean_annotation_y)
    # 固定 AUROC 与 AUPRC 的不旋转横轴标签和范围。
    axis.set_xticks(
        np.arange(len(metric_specs)),
        [metric_label for _, metric_label in metric_specs],
        color="#000000",
    )
    axis.set_xlim(-0.5, len(metric_specs) - 0.5)
    # 将纵轴上限收紧到可容纳最高标签的下一个 0.1。
    y_max = min(1.0, np.ceil((plot_top + 0.05) * 10) / 10)
    # 从零开始使用当前任务的紧凑纵轴及参考 0.2 刻度间隔。
    axis.set_ylim(0, y_max)
    axis.set_yticks(np.arange(0, y_max + 0.001, 0.2))
    # 设置轴标题、任务标题和黑色刻度文字。
    axis.set_xlabel("", color="#000000")
    axis.set_ylabel("Classification performance", color="#000000")
    axis.set_title(title, fontsize=12, fontweight="normal", color="#000000", pad=10)
    axis.tick_params(axis="both", colors="#000000")
    # 隐藏顶部与右侧边框并仅保留横向网格。
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="x", visible=True)
    # 在横轴下方放置无标题双列图例。
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.085),
        ncol=2,
        frameon=False,
        labelcolor="#000000",
        columnspacing=1.8,
        handlelength=1.4,
    )
    # 设置适合高宽比和底部图例的页面边距。
    figure.subplots_adjust(left=0.15, right=0.98, bottom=0.17, top=0.93)
    # 保存文字可编辑的透明 SVG。
    plot_path = OUTPUT_DIR / filename
    figure.savefig(plot_path, format="svg", bbox_inches="tight", transparent=True)
    # 关闭当前图以避免重复生成栅格输出。
    plt.close(figure)


# 分别输出 4-state 与全体 clustered/dispersed 两张图。
plot_task_barplot("4-state", "4-state", "predicted_vs_adjacent_true_protein_4_state_barplot.svg")
plot_task_barplot(
    "Clustered vs dispersed (all)",
    "Clustered vs dispersed (all)",
    "predicted_vs_adjacent_true_protein_clustered_vs_dispersed_all_barplot.svg",
)
