from common import (
    DATA,
    np,
    output_dir,
    plt,
    read_table,
    sns,
)  # Draw the paired 14-patient classification results.

RESULTS_DIR = output_dir("tls")  # Save the published two-group classification panel.
patient_scores = read_table(
    DATA / "tls" / "lopo_patient_scores.csv"
)  # Read paired outer-fold scores.
TLS_PATIENTS = (
    patient_scores["patient"].drop_duplicates().tolist()
)  # Preserve the original patient order.
paired_metric_table = patient_scores.pivot(
    index="patient", columns="modality", values=["roc_auc", "auprc", "balanced_accuracy"]
).loc[
    TLS_PATIENTS
]  # Align both groups within each metric.
plot_statistics = read_table(
    DATA / "tls" / "lopo_statistics.csv"
)  # Load original seeded percentile intervals.
paired_tests = plot_statistics.loc[
    plot_statistics["modality"].eq("rna_pca_44"), ["metric", "modality", "p_raw"]
]  # Select the three published paired tests.


# 固定双组图仅比较Virtual Protein 44与固定44维RNA PCA。
protein_pca_order = ["protein_44", "rna_pca_44"]
# 独立双组图仅展示AUROC、AUPRC及balanced accuracy。
protein_pca_metric_names = {
    "roc_auc": "AUROC",
    "auprc": "AUPRC",
    "balanced_accuracy": "Balanced accuracy",
}
protein_pca_labels = {"protein_44": "Virtual Protein", "rna_pca_44": "RNA PCA"}
# 直接复用六组图的患者配对数据、bootstrap区间和Wilcoxon结果。
protein_pca_statistics = plot_statistics.loc[
    plot_statistics["modality"].isin(protein_pca_order)
    & plot_statistics["metric"].isin(protein_pca_metric_names)
]
# 按参考图使用浅蓝色Virtual Protein和浅粉色RNA PCA。
protein_pca_colors = {"protein_44": "#b3cde3", "rna_pca_44": "#fbb4ae"}
# 延续白底网格及可编辑SVG文字。
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["svg.fonttype"] = "none"
figure, axis = plt.subplots(figsize=(7.5, 5.3))
figure.set_facecolor("white")
# 三项性能指标分别并排放置两组，保持患者配对关系。
metric_positions = np.arange(len(protein_pca_metric_names))
modality_offsets = np.array([-0.17, 0.17])
for metric_position, metric in zip(metric_positions, protein_pca_metric_names):
    # 按原14位患者顺序读取两个模型的外层测试表现。
    positions = metric_position + modality_offsets
    patient_values = paired_metric_table[metric][protein_pca_order]
    # 用细灰线连接同一患者的两组结果。
    for patient in TLS_PATIENTS:
        axis.plot(
            positions,
            patient_values.loc[patient].to_numpy(),
            color="#BDBDBD",
            linewidth=0.65,
            alpha=0.35,
            zorder=2,
        )
    # 分别绘制均值柱、95%置信区间和全部患者散点。
    for position, modality in zip(positions, protein_pca_order):
        values = patient_values[modality].to_numpy()
        statistic = protein_pca_statistics.loc[
            protein_pca_statistics["metric"].eq(metric)
            & protein_pca_statistics["modality"].eq(modality)
        ].iloc[0]
        error = np.array(
            [
                [statistic["mean_value"] - statistic["ci_lower"]],
                [statistic["ci_upper"] - statistic["mean_value"]],
            ]
        )
        label = protein_pca_labels[modality] if metric == "roc_auc" else None
        axis.bar(
            position,
            statistic["mean_value"],
            width=0.28,
            yerr=error,
            color=protein_pca_colors[modality],
            edgecolor="black",
            linewidth=0.6,
            capsize=3,
            error_kw={"ecolor": "#454545", "elinewidth": 1.0},
            label=label,
            zorder=1,
        )
        axis.scatter(
            np.repeat(position, len(values)),
            values,
            s=24,
            marker="o" if modality == "protein_44" else "s",
            color=protein_pca_colors[modality],
            edgecolor="black",
            linewidth=0.5,
            zorder=3,
        )
        # 在最高散点与置信区间上方标注四位小数均值。
        axis.text(
            position,
            max(values.max(), statistic["ci_upper"]) + 0.018,
            f"{statistic['mean_value']:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
            color="black",
        )
    # 每项指标仅保留这两个模型之间的双侧配对Wilcoxon检验。
    p_value = paired_tests.loc[
        paired_tests["metric"].eq(metric) & paired_tests["modality"].eq("rna_pca_44"), "p_raw"
    ].iloc[0]
    p_label = "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3g}"
    axis.plot(
        positions, [1.08, 1.08], color="black", linewidth=0.8, solid_capstyle="butt", zorder=4
    )
    axis.text(metric_position, 1.092, p_label, ha="center", va="bottom", fontsize=9, color="black")
# 设置三项指标标签、性能刻度及顶部检验标注空间。
axis.set_xticks(metric_positions, list(protein_pca_metric_names.values()), fontsize=11)
axis.set_xlim(metric_positions[0] - 0.52, metric_positions[-1] + 0.52)
axis.set_ylim(0, 1.17)
axis.set_yticks(np.arange(0, 1.01, 0.2))
axis.set_ylabel("Classification performance", color="black", fontsize=11)
axis.tick_params(axis="both", colors="black")
# 保留细黑边框和浅灰色水平网格。
axis.spines[["top", "right"]].set_visible(False)
axis.grid(axis="x", visible=False)
axis.grid(axis="y", color="#DDDDDD", linewidth=0.7)
for spine in axis.spines.values():
    spine.set_color("black")
    spine.set_linewidth(0.6)
# 将两组图例置于图下方，保持紧凑布局。
axis.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=2,
    frameon=False,
    fontsize=11,
    labelcolor="black",
    handlelength=1.6,
    columnspacing=2.5,
)
figure.subplots_adjust(left=0.085, right=0.99, bottom=0.20, top=0.99)
# 为独立双组比较保存一份文字可编辑的正式SVG。
protein_pca_plot_path = RESULTS_DIR / "lopo_tls_non_tls_virtual_protein_vs_rna_pca44.svg"
figure.savefig(
    protein_pca_plot_path, format="svg", bbox_inches="tight", facecolor="white", transparent=False
)
plt.close(figure)
