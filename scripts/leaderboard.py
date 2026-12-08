from common import (
    DATA,
    mpl,
    output_dir,
    plt,
    read_table,
    sns,
)  # Draw both panels from the nine-team scores.

sns.set_theme(style="white", context="notebook")
plt.rcParams["svg.fonttype"] = "none"

# 沿用气泡图的蓝—浅黄—红连续渐变，分别表示低、中、高 SCC。
bubble_gradient_colors = ["#b3cde3", "#ffffcc", "#fbb4ae"]
bubble_cmap = mpl.colors.LinearSegmentedColormap.from_list(
    "pastel_rank_gradient", bubble_gradient_colors
)

OUTPUT_DIR = output_dir("leaderboard")  # Group the two challenge leaderboard panels.
df = read_table(DATA / "leaderboard" / "leaderboard.csv")  # Read published team scores.

protein_columns = [
    column for column in df.columns if column.startswith("SCC (")
]  # 保留原有四十四个蛋白及列顺序。
protein_names = [
    column.removeprefix("SCC (").removesuffix(")") for column in protein_columns
]  # 提取蛋白名称作为列标签。
row_labels = ["BRIDGE-SP\nChallenge Ver."] + [
    f"Rank {rank}" for rank in df["Rank"].iloc[1:]
]  # 按参考图显示第一名名称与其余排名。
heatmap_data = df[protein_columns].copy() * 100  # 继续使用 SCC 百分比数值。
heatmap_data[heatmap_data == 0] = 0.0  # 将负零统一显示为零。
heatmap_data.index = row_labels  # 设置热图行标签。

fig = plt.figure(figsize=(15, 6.25), facecolor="white")  # 使用参考图的紧凑横向画布比例。
ax = fig.add_axes(
    [0.110, 0.150, 0.834, 0.730]
)  # 固定矩阵位置，并为行标签、底部蛋白名称和右侧均值留出空间。
sns.heatmap(
    heatmap_data,  # 使用原始 SCC 百分比矩阵。
    ax=ax,  # 将矩阵绘制在固定位置。
    cmap=bubble_cmap,  # 保留当前蓝—浅黄—红配色。
    vmin=-25,  # 保留原色阶下限。
    vmax=75,  # 保留原色阶上限。
    annot=True,  # 保留每个单元格的 SCC 数值。
    fmt=".0f",  # 将百分比显示为整数。
    annot_kws={"fontsize": 14, "fontweight": "normal"},  # 按参考图放大单元格数值。
    linewidths=0.4,  # 保留细网格边界。
    linecolor="white",  # 保留原白色单元格分隔线。
    cbar=False,  # 在下方代码中单独添加顶部横向色条。
)
ax.set_xticklabels(
    protein_names, rotation=45, ha="right", rotation_mode="anchor", fontsize=14, fontweight="normal"
)  # 将蛋白名称紧凑斜排在矩阵下方。
ax.set_yticklabels(row_labels, rotation=0, fontsize=14)  # 左侧显示两行首名标签和其余排名。
ax.tick_params(axis="both", length=0, pad=5, colors="#333333")  # 隐藏刻度短线并收紧标签间距。
ax.set_xlabel("")  # 按参考图去掉底部轴标题。
ax.set_ylabel("")  # 按参考图去掉左侧轴标题。

mean_x = len(protein_columns) + 1.35  # 将均值列紧邻矩阵右侧排列。
for row_index, mean_value in enumerate(df["TOP10 SCC Mean"]):  # 保留各排名原有的 Top-10 均值。
    ax.text(
        mean_x,
        row_index + 0.5,
        f"{mean_value * 100:.0f}",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="normal",
        color="#262626",
    )  # 将普通字重的百分比数值与每一行垂直对齐。
ax.text(
    mean_x,
    -0.25,
    "TOP-10\nSCC (%)",
    ha="center",
    va="bottom",
    fontsize=14,
    fontweight="normal",
    color="#333333",
)  # 按参考图使用两行均值列标题。

colorbar_ax = fig.add_axes([0.175, 0.905, 0.310, 0.027])  # 按参考图将细横向色条置于热图左上方。
colorbar = fig.colorbar(
    ax.collections[0], cax=colorbar_ax, orientation="horizontal", ticks=[-20, 0, 20, 40, 60]
)  # 直接使用热图的原配色与 -25% 至 75% 数值范围。
colorbar.ax.xaxis.set_ticks_position("top")  # 将色条刻度放在上方。
colorbar.ax.tick_params(
    axis="x", length=3, width=0.8, direction="out", pad=6, labelsize=14, colors="#333333"
)  # 在每个数字下方添加向外的短刻度线，并保留普通字号与间距。
colorbar.outline.set_visible(False)  # 按参考图隐藏色条外框。
colorbar.solids.set_rasterized(False)  # 保留色条为可编辑矢量。
colorbar.solids.set_edgecolor("face")  # 避免矢量色块拼接出现白缝。
fig.text(
    0.110,
    0.9185,
    "SCC (%)",
    ha="left",
    va="center",
    fontsize=14,
    fontweight="normal",
    color="#333333",
)  # 将普通字重的色条标签放在左侧。

fig.savefig(
    OUTPUT_DIR / "stp_final_task_scc_heatmap.svg", format="svg", facecolor="white"
)  # 保存单份可编辑 SVG，并保持固定画布比例。
plt.close(fig)  # Release the exported figure.

ranked_teams = df.sort_values("Rank").reset_index(drop=True)  # 按最终榜单名次排列九支队伍。
team_labels = ["BRIDGE-SP\nChallenge Ver."] + [
    f"Team {rank}" for rank in ranked_teams["Rank"].iloc[1:]
]  # 使用论文中的参赛版本名称及匿名队伍标签。
team_colors = [
    "#8dd3c7",
    "#ffffb3",
    "#bebada",
    "#fb8072",
    "#80b1d3",
    "#b3de69",
    "#fccde5",
    "#d9d9d9",
    "#bc80bd",
]  # 保留论文九支队伍对应的颜色。

leaderboard_fig, leaderboard_ax = plt.subplots(
    figsize=(6.4, 4.4), facecolor="white"
)  # 为两行首名标签和九根横向柱保留固定空间。
leaderboard_bars = leaderboard_ax.barh(
    ranked_teams.index,
    ranked_teams["TOP10 SCC Mean"],
    height=0.68,
    color=team_colors,
    edgecolor="black",
    linewidth=0.8,
)  # 以榜单 Top-10 均值作为柱长，不添加未提供的误差条。
leaderboard_ax.bar_label(
    leaderboard_bars, fmt="%.2f", padding=5, fontsize=11, color="black"
)  # 在每根柱末端标注两位小数分数。
leaderboard_ax.set_yticks(
    ranked_teams.index, team_labels, fontsize=11
)  # 将队伍标签与横向柱中心对齐。
leaderboard_ax.get_yticklabels()[0].set_fontweight("bold")  # 突出显示 BRIDGE-SP 的参赛版本。
leaderboard_ax.invert_yaxis()  # 将排名第一的队伍放在最上方。
leaderboard_ax.set_xlim(0, 0.65)  # 为最大分数 0.58 及柱末端文字留出右侧空间。
leaderboard_ax.set_xticks([tick / 10 for tick in range(7)])  # 按论文显示 0.0 至 0.6 的 SCC 刻度。
leaderboard_ax.xaxis.set_major_formatter(
    mpl.ticker.FormatStrFormatter("%.1f")
)  # 将横轴刻度统一显示为一位小数。
leaderboard_ax.set_xlabel("Top-10 SCC", fontsize=12, color="black")  # 标明排行榜的评分指标。
leaderboard_ax.set_ylabel("")  # 由逐行队伍名称直接标识纵轴。
leaderboard_ax.tick_params(
    axis="x", bottom=True, length=3, width=0.8, labelsize=11, colors="black"
)  # 保留简洁的黑色横轴刻度。
leaderboard_ax.tick_params(
    axis="y", left=False, length=0, pad=7, colors="black"
)  # 隐藏纵轴短刻度并留出标签间隔。
leaderboard_ax.grid(False)  # 沿用论文无背景网格的排行榜样式。
leaderboard_ax.spines[["top", "right"]].set_visible(False)  # 只保留左侧和底部坐标轴边框。
for spine in leaderboard_ax.spines.values():  # 统一坐标轴边框的颜色与宽度。
    spine.set_color("black")  # 使用与柱边缘一致的黑色边框。
    spine.set_linewidth(0.8)  # 使用细线避免边框压过数据。
leaderboard_fig.subplots_adjust(
    left=0.30, right=0.98, bottom=0.16, top=0.98
)  # 为左侧两行标签和底部轴标题固定留白。
leaderboard_fig.savefig(
    OUTPUT_DIR / "stp_final_task_top10_scc_bar.svg", format="svg", facecolor="white"
)  # 仅保存文字可编辑的正式 SVG。
plt.close(leaderboard_fig)  # 释放当前排行榜绘图资源。
