from common import (
    DATA,
    np,
    output_dir,
    pd,
    plt,
    read_table,
    sns,
)  # Draw paired TLS effects and overlap scores.

from scipy.stats import wilcoxon  # Recompute the exact paired Dice test from the bundled patients.

RESULTS_DIR = output_dir("tls")  # Save all five Main Fig. 6 panels.
protein_results = read_table(
    DATA / "tls" / "protein_differential.csv"
)  # Load full-panel protein selection statistics.
rna_results = read_table(
    DATA / "tls" / "matched_rna_differential.csv"
)  # Load matched-gene effects with the original full-gene BH-FDR.
rna_genes = rna_results["gene"].tolist()  # Identify the mapped genes retained by the original QC.
paired_cd8_dice = read_table(
    DATA / "tls" / "paired_cd8_dice.csv"
)  # Load all 14 paired patient scores.
protein_statistics = protein_results.rename(
    columns={
        "median_difference_TLS_minus_non_TLS": "protein_median_CLR_difference",
        "bh_fdr": "protein_bh_fdr",
        "significant_at_fdr_0.05": "protein_significant_fdr",
    }
)  # Restore the names used by the RNA panel.


PROTEIN_TO_RNA = {
    "MPO": ["MPO"],
    "CD20": ["MS4A1"],
    "CD3e": ["CD3E"],
    "Granzyme K": ["GZMK"],
    "HLA-A": ["HLA-A"],
    "CXCR5": ["CXCR5"],
    "CD8": ["CD8A", "CD8B"],
    "TOX": ["TOX"],
    "Granzyme B": ["GZMB"],
    "CD44": ["CD44"],
    "CD45": ["PTPRC"],
    "CD21": ["CR2"],
}  # Map only the displayed TLS-upregulated proteins to RNA genes.

sns.set_theme(style="whitegrid", context="notebook")  # Restore the original plot theme.
plt.rcParams["svg.fonttype"] = "none"  # Keep SVG text editable.

# 筛选BH-FDR小于0.05且效应量大于0的全部TLS上调蛋白，再按效应量从高到低排序。
tls_up_proteins = (
    protein_results.loc[
        protein_results["bh_fdr"].lt(0.05)
        & protein_results["median_difference_TLS_minus_non_TLS"].gt(0)
    ]
    .sort_values("median_difference_TLS_minus_non_TLS", ascending=False)
    .copy()
)
# 按效应量降序结果生成棒棒糖图的纵轴位置。
y_positions = np.arange(len(tls_up_proteins))
# 用负log10 BH-FDR表示显著性，使BH-FDR越小的蛋白端点越大。
tls_up_significance = -np.log10(tls_up_proteins["bh_fdr"].to_numpy())
tls_up_point_sizes = 70 + 150 * (tls_up_significance - tls_up_significance.min()) / (
    tls_up_significance.max() - tls_up_significance.min()
)
# 在实际BH-FDR范围内等比取三个值，用于构建可直接解读的端点大小图例。
tls_up_legend_fdr = np.geomspace(
    tls_up_proteins["bh_fdr"].max(), tls_up_proteins["bh_fdr"].min(), num=3
)
tls_up_legend_significance = -np.log10(tls_up_legend_fdr)
tls_up_legend_sizes = 70 + 150 * (tls_up_legend_significance - tls_up_significance.min()) / (
    tls_up_significance.max() - tls_up_significance.min()
)
# 使用柱状图参考色中的深蓝色创建TLS上调蛋白棒棒糖图。
deep_blue = "#b3cde3"
# 固定protein与matched RNA棒棒糖图的数据面板物理高度为3.72英寸。
lollipop_panel_height_inches = 3.72
figure, axis = plt.subplots(figsize=(4.6, 6.0))
axis.hlines(
    y_positions,
    0,
    tls_up_proteins["median_difference_TLS_minus_non_TLS"],
    color=deep_blue,
    linewidth=1.5,
    alpha=0.72,
    zorder=1,
)
axis.scatter(
    tls_up_proteins["median_difference_TLS_minus_non_TLS"],
    y_positions,
    s=tls_up_point_sizes,
    color=deep_blue,
    edgecolor="black",
    linewidth=0.7,
    zorder=2,
)
# 在每个端点右侧固定偏移10 pt，标注四位小数精度的TLS减non-TLS中位CLR效应量。
for effect, y_position in zip(tls_up_proteins["median_difference_TLS_minus_non_TLS"], y_positions):
    axis.annotate(
        f"{effect:.4f}",
        xy=(effect, y_position),
        xytext=(10, 0),
        textcoords="offset points",
        va="center",
        ha="left",
        fontsize=9,
        color="#1F1F1F",
    )
# 设置蛋白排序、坐标标题与留给效应量标注的横轴空间。
axis.set_yticks(y_positions, tls_up_proteins["protein"])
axis.invert_yaxis()
axis.set_xlim(0, tls_up_proteins["median_difference_TLS_minus_non_TLS"].max() * 1.20)
axis.set_xlabel("TLS − non-TLS median CLR difference")
axis.set_ylabel("TLS-up protein")
axis.set_title("TLS-upregulated predicted proteins")
# 用实际BH-FDR数值创建端点面积图例。
tls_up_size_handles = [
    axis.scatter(
        [], [], s=point_size, color=deep_blue, edgecolor="black", linewidth=0.7, label=f"{fdr:.2g}"
    )
    for fdr, point_size in zip(tls_up_legend_fdr, tls_up_legend_sizes)
]
axis.legend(
    handles=tls_up_size_handles,
    title="BH-FDR (adjusted p-value)",
    loc="upper center",
    bbox_to_anchor=(0.5, -0.18),
    ncol=3,
    frameon=False,
    columnspacing=1.2,
    handletextpad=0.6,
    fontsize=9,
)
# 弱化非必要的图框元素并保留浅色横轴网格。
axis.tick_params(axis="y", length=0, pad=5)
axis.grid(axis="y", visible=False)
axis.grid(axis="x", color="#D9D9D9", linewidth=0.7, alpha=0.65)
axis.spines[["top", "right", "left"]].set_visible(False)
figure.subplots_adjust(
    left=0.28, right=0.96, bottom=0.28, top=0.28 + lollipop_panel_height_inches / 6.0
)
# 将最终棒棒糖图仅保存为SVG矢量格式。
tls_up_lollipop_path = RESULTS_DIR / "tls_upregulated_predicted_proteins_lollipop.svg"
figure.savefig(tls_up_lollipop_path, format="svg", bbox_inches="tight", transparent=True)
plt.close(figure)


paired_cd8_wilcoxon = wilcoxon(
    paired_cd8_dice["cd8a_plus_cd8b_rna"],
    paired_cd8_dice["predicted_cd8_protein"],
    alternative="two-sided",
    method="exact",
)
# 计算两种CD8指标的患者平均Dice，用于绘制均值横线。
cd8a_plus_cd8b_mean = paired_cd8_dice["cd8a_plus_cd8b_rna"].mean()
predicted_cd8_mean = paired_cd8_dice["predicted_cd8_protein"].mean()
# 创建仅包含CD8A加CD8B RNA和预测CD8蛋白的患者配对斜率图。
rna_dice_color = "#fbb4ae"
protein_dice_color = "#b3cde3"
figure, axis = plt.subplots(figsize=(4.2, 4.3))
# 用浅灰线连接每位患者的两个Dice，表示患者内配对变化。
for patient_row in paired_cd8_dice.itertuples():
    axis.plot(
        [0, 1],
        [patient_row.predicted_cd8_protein, patient_row.cd8a_plus_cd8b_rna],
        color="#C7C7C7",
        linewidth=0.9,
        alpha=0.55,
        zorder=1,
    )
# 在左侧绘制预测蛋白Dice，在右侧绘制RNA Dice，并放大患者端点。
axis.scatter(
    np.zeros(len(paired_cd8_dice)),
    paired_cd8_dice["predicted_cd8_protein"],
    s=58,
    color=protein_dice_color,
    edgecolor="black",
    linewidth=0.5,
    zorder=3,
)
axis.scatter(
    np.ones(len(paired_cd8_dice)),
    paired_cd8_dice["cd8a_plus_cd8b_rna"],
    s=58,
    color=rna_dice_color,
    edgecolor="black",
    linewidth=0.5,
    zorder=3,
)
# 在两个区域上叠加同色均值横线，并在横线右侧标注三位小数Dice。
axis.hlines(predicted_cd8_mean, -0.10, 0.10, color=protein_dice_color, linewidth=3.2, zorder=4)
axis.hlines(cd8a_plus_cd8b_mean, 0.90, 1.10, color=rna_dice_color, linewidth=3.2, zorder=4)
axis.text(
    0.13,
    predicted_cd8_mean,
    f"mean = {predicted_cd8_mean:.3f}",
    va="center",
    ha="left",
    fontsize=10.5,
    color="#000000",
)
axis.text(
    0.87,
    cd8a_plus_cd8b_mean,
    f"mean = {cd8a_plus_cd8b_mean:.3f}",
    va="center",
    ha="right",
    fontsize=10.5,
    color="#000000",
)
# 在两个区域上方绘制连接横线，并标注双侧Wilcoxon配对符号秩检验P值。
cd8_dice_maximum = paired_cd8_dice[["cd8a_plus_cd8b_rna", "predicted_cd8_protein"]].to_numpy().max()
wilcoxon_line_y = cd8_dice_maximum + 0.050
axis.hlines(wilcoxon_line_y, 0, 1, color="#333333", linewidth=1.1, clip_on=False)
axis.text(
    0.5,
    wilcoxon_line_y + 0.010,
    f"Two-sided Wilcoxon signed-rank test\np = {paired_cd8_wilcoxon.pvalue:.3g}",
    ha="center",
    va="bottom",
    fontsize=10.5,
    color="#000000",
    linespacing=1.05,
)
# 设置仅含组名的x轴标签、Dice纵轴和紧凑的显示范围。
axis.set_xticks(
    [0, 1], ["Predicted CD8\nprotein", "CD8A + CD8B\nRNA"], color="#000000", fontsize=11
)
axis.set_xlim(-0.16, 1.16)
cd8_dice_minimum = paired_cd8_dice[["cd8a_plus_cd8b_rna", "predicted_cd8_protein"]].to_numpy().min()
axis.set_ylim(max(0, cd8_dice_minimum - 0.045), wilcoxon_line_y + 0.060)
axis.set_xlabel("", color="#000000")
axis.set_ylabel("TLS overlap (Dice coefficient)", color="#000000", fontsize=12)
axis.set_title("TLS identification by CD8-based Otsu masks", color="#000000", fontsize=13, pad=7)
axis.tick_params(axis="both", colors="#000000", labelsize=11)
axis.spines[["top", "right"]].set_visible(False)

for spine in axis.spines.values():
    spine.set_color("#000000")
    spine.set_linewidth(0.6)
axis.grid(axis="x", visible=False)
axis.grid(axis="y", color="#D9D9D9", linewidth=0.7, alpha=0.65)
figure.tight_layout(pad=0.4)
# 将CD8A加CD8B RNA与预测CD8蛋白的配对斜率图保存为SVG矢量格式。
cd8_dice_slopeplot_path = (
    RESULTS_DIR / "cd8a_plus_cd8b_rna_vs_predicted_cd8_protein_paired_dice_slopeplot.svg"
)
figure.savefig(cd8_dice_slopeplot_path, format="svg", bbox_inches="tight", transparent=True)
plt.close(figure)

# 筛选蛋白层面BH-FDR小于0.05且效应量大于0的全部TLS上调蛋白，并按蛋白效应量降序排列。
tls_up_protein_order = (
    protein_statistics.loc[
        protein_statistics["protein_significant_fdr"]
        & protein_statistics["protein_median_CLR_difference"].gt(0)
    ]
    .sort_values("protein_median_CLR_difference", ascending=False)
    .reset_index(drop=True)
)
# 将蛋白按效应量排序后展开为独立RNA行，使CD8A和CD8B各占一行。
rna_lollipop_rows = pd.DataFrame(
    [
        {"protein": protein_row["protein"], "gene": gene}
        for _, protein_row in tls_up_protein_order.iterrows()
        for gene in PROTEIN_TO_RNA[protein_row["protein"]]
    ]
)
rna_lollipop_rows["y_position"] = np.arange(len(rna_lollipop_rows))
# 固定除CD8A和CD8B共享标签外的每个RNA行左侧gene标签。
rna_lollipop_row_labels = {
    "MPO": "MPO",
    "CD44": "CD44",
    "TOX": "TOX",
    "MS4A1": "MS4A1 (CD20)",
    "GZMB": "GZMB",
    "CD3E": "CD3E",
    "HLA-A": "HLA-A",
    "GZMK": "GZMK",
    "CR2": "CR2 (CD21)",
    "CXCR5": "CXCR5",
    "PTPRC": "PTPRC (CD45)",
}
rna_lollipop_rows["row_label"] = rna_lollipop_rows["gene"].map(rna_lollipop_row_labels)
# 将通过共同gene QC的对应RNA效应量和BH-FDR整理为绘图端点表。
rna_lollipop_points = rna_lollipop_rows.merge(
    rna_results[["gene", "mean_patient_log2_expression_difference", "bh_fdr"]],
    on="gene",
    how="inner",
    sort=False,
).rename(
    columns={"mean_patient_log2_expression_difference": "rna_effect", "bh_fdr": "rna_bh_fdr"}
)  # Keep only QC-retained genes while preserving the protein-derived row order.
# 组装绘图端点并根据BH-FDR 0.05阈值标记实心和空心端点。
rna_lollipop_points["significant"] = rna_lollipop_points["rna_bh_fdr"].lt(0.05)
# 用负log10 BH-FDR线性映射端点面积，使BH-FDR越小的RNA端点越大。
rna_lollipop_significance = -np.log10(rna_lollipop_points["rna_bh_fdr"].to_numpy())
rna_lollipop_points["point_size"] = 70 + 150 * (
    rna_lollipop_significance - rna_lollipop_significance.min()
) / (rna_lollipop_significance.max() - rna_lollipop_significance.min())
# 在实际BH-FDR范围内等比取三个值，用于创建端点大小图例。
rna_lollipop_legend_fdr = np.geomspace(
    rna_lollipop_points["rna_bh_fdr"].max(), rna_lollipop_points["rna_bh_fdr"].min(), num=3
)
rna_lollipop_legend_significance = -np.log10(rna_lollipop_legend_fdr)
rna_lollipop_legend_sizes = 70 + 150 * (
    rna_lollipop_legend_significance - rna_lollipop_significance.min()
) / (rna_lollipop_significance.max() - rna_lollipop_significance.min())
# 使用统一浅粉色创建按蛋白效应量排序的RNA棒棒糖图。
rna_pink = "#fbb4ae"
# 固定matched RNA与protein棒棒糖图的数据面板物理高度为3.72英寸。
lollipop_panel_height_inches = 3.72
figure, axis = plt.subplots(figsize=(4.8, 6.7))
axis.hlines(
    rna_lollipop_points["y_position"],
    0,
    rna_lollipop_points["rna_effect"],
    color=rna_pink,
    linewidth=1.5,
    zorder=1,
)
# 将BH-FDR小于0.05的RNA绘制为实心端点。
rna_filled_points = rna_lollipop_points.loc[rna_lollipop_points["significant"]]
axis.scatter(
    rna_filled_points["rna_effect"],
    rna_filled_points["y_position"],
    s=rna_filled_points["point_size"],
    color=rna_pink,
    edgecolor="black",
    linewidth=0.7,
    zorder=3,
)
# 将BH-FDR大于等于0.05的RNA绘制为黄色边框空心端点。
rna_open_points = rna_lollipop_points.loc[~rna_lollipop_points["significant"]]
axis.scatter(
    rna_open_points["rna_effect"],
    rna_open_points["y_position"],
    s=rna_open_points["point_size"],
    facecolors="white",
    edgecolors="black",
    linewidth=1.7,
    zorder=3,
)
# 对MPO和CXCR5两个被gene QC排除的整行仅添加灰色文字，不绘制横线或端点。
qc_excluded_rows = rna_lollipop_rows.loc[~rna_lollipop_rows["gene"].isin(rna_genes)]
for qc_row in qc_excluded_rows.itertuples():
    axis.text(
        0.5,
        qc_row.y_position,
        "QC-excluded",
        transform=axis.get_yaxis_transform(),
        va="center",
        ha="center",
        fontsize=9,
        color="#9A9A9A",
    )
# 对除CD8外的空心端点在右侧标注gene名和三位小数BH-FDR。
for point_row in rna_open_points.loc[~rna_open_points["gene"].isin(["CD8A", "CD8B"])].itertuples():
    axis.annotate(
        f"{point_row.gene}: q = {point_row.rna_bh_fdr:.3f}",
        xy=(point_row.rna_effect, point_row.y_position),
        xytext=(8, 0),
        textcoords="offset points",
        va="center",
        ha="left",
        fontsize=8.5,
        color="#333333",
    )
# CD8A和CD8B各占一行，将各自BH-FDR固定偏移到对应棒棒糖端点右侧。
cd8_rna_points = rna_lollipop_points.loc[rna_lollipop_points["gene"].isin(["CD8A", "CD8B"])]
for cd8_row in cd8_rna_points.itertuples():
    axis.annotate(
        f"{cd8_row.gene}: q = {cd8_row.rna_bh_fdr:.3f}",
        xy=(cd8_row.rna_effect, cd8_row.y_position),
        xytext=(8, 0),
        textcoords="offset points",
        va="center",
        ha="left",
        fontsize=8.5,
        color="#333333",
    )
# 在CD8A和CD8B两个数据行中间放置共享标签，其余RNA保持各自独立标签。
non_cd8_lollipop_rows = rna_lollipop_rows.loc[~rna_lollipop_rows["gene"].isin(["CD8A", "CD8B"])]
rna_lollipop_tick_positions = np.concatenate(
    [[0.5], non_cd8_lollipop_rows["y_position"].to_numpy()]
)
rna_lollipop_tick_labels = ["CD8A/CD8B"] + non_cd8_lollipop_rows["row_label"].tolist()
axis.set_yticks(rna_lollipop_tick_positions, rna_lollipop_tick_labels)
axis.invert_yaxis()
axis.set_xlim(0, rna_lollipop_points["rna_effect"].max() * 1.16)
axis.set_xlabel("TLS − non-TLS mean log2 expression difference")
axis.set_ylabel("Matched RNA gene")
axis.set_title("RNA corresponding to TLS-upregulated proteins")
# 在图下方创建三个实际BH-FDR值的端点大小图例。
rna_size_handles = [
    axis.scatter(
        [], [], s=point_size, color=rna_pink, edgecolor="black", linewidth=0.7, label=f"{fdr:.2g}"
    )
    for fdr, point_size in zip(rna_lollipop_legend_fdr, rna_lollipop_legend_sizes)
]
rna_size_legend = axis.legend(
    handles=rna_size_handles,
    title="BH-FDR (point size)",
    loc="upper center",
    bbox_to_anchor=(0.5, -0.17),
    ncol=3,
    frameon=False,
    columnspacing=1.2,
    handletextpad=0.6,
    fontsize=9,
)
axis.add_artist(rna_size_legend)
# 在大小图例下方补充BH-FDR是否小于0.05的实心和空心图例。
rna_fill_handles = [
    axis.scatter(
        [],
        [],
        s=90,
        color=rna_pink,
        edgecolor="black",
        linewidth=0.7,
        label="BH-FDR < 0.05 (filled)",
    ),
    axis.scatter(
        [],
        [],
        s=90,
        facecolors="white",
        edgecolors="black",
        linewidth=1.7,
        label="BH-FDR ≥ 0.05 (open)",
    ),
]
axis.legend(
    handles=rna_fill_handles,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.29),
    ncol=2,
    frameon=False,
    columnspacing=1.4,
    handletextpad=0.6,
    fontsize=9,
)
# 弱化非必要的图框元素，仅保留浅色横轴网格。
axis.tick_params(axis="y", length=0, pad=5)
axis.grid(axis="y", visible=False)
axis.grid(axis="x", color="#D9D9D9", linewidth=0.7, alpha=0.65)
axis.spines[["top", "right", "left"]].set_visible(False)
figure.subplots_adjust(
    left=0.30, right=0.96, bottom=0.34, top=0.34 + lollipop_panel_height_inches / 6.7
)
# 将最终RNA棒棒糖图仅保存为SVG矢量格式。
tls_matched_rna_lollipop_path = RESULTS_DIR / "tls_upregulated_protein_matched_rna_lollipop.svg"
figure.savefig(tls_matched_rna_lollipop_path, format="svg", bbox_inches="tight", transparent=True)
plt.close(figure)
