from common import DATA, np, output_dir, plt  # Load the P01 arrays and draw the spatial triptych.

from io import BytesIO  # Keep SVG regrouping in memory.
from lxml import etree  # Preserve the original independently editable SVG panels.
from matplotlib.collections import (
    EllipseCollection,
)  # Draw spots at their original physical diameter.
from matplotlib.colors import Normalize  # Use the complete RNA and protein value ranges.
from matplotlib.lines import Line2D  # Draw the TLS boundary legend.

RESULTS_DIR = output_dir("tls")  # Save the P01 spatial triptych with the other TLS panels.
TLS_COLOR = "#0072B2"  # Preserve the reference TLS boundary color.
plt.rcParams.update(
    {"font.family": "Arial", "font.size": 10, "figure.dpi": 160, "svg.fonttype": "none"}
)  # Match the original spatial panel typography.
with np.load(DATA / "tls" / "p01_spatial.npz") as bundle:  # Load only the displayed P01 arrays.
    rna_score, protein_raw, xy_hires = (
        bundle["rna_score"],
        bundle["protein_raw"],
        bundle["xy_hires"],
    )  # Restore paired spot values and pixel coordinates.
    spot_diameter = float(bundle["spot_diameter"])  # Restore the original Visium spot diameter.
    boundary_x, boundary_y, tls_mask = (
        bundle["boundary_x"],
        bundle["boundary_y"],
        bundle["tls_mask"],
    )  # Restore the registered reference contours.
    he_image = bundle["he_image"]  # Restore the original displayed H&E image.
protein_vmin, protein_vmax = (
    protein_raw.min(),
    protein_raw.max(),
)  # Preserve the original complete protein color range.


# 保持原有空间视野，按参考图安排三个等高面板及右侧竖向色条。
padding = 2 * spot_diameter  # 保留组织周围的原有留白。
xlim = (
    xy_hires[:, 0].min() - padding,
    xy_hires[:, 0].max() + padding,
)  # 固定三幅图共用的横向范围。
ylim = (
    xy_hires[:, 1].max() + padding,
    xy_hires[:, 1].min() - padding,
)  # 固定三幅图共用的纵向范围。
panel_width = 4.1  # 保留单幅空间图的物理宽度，单位为英寸。
he_rna_gap, rna_protein_gap = 0.50, 1.75  # 为中间面板右侧的色条、刻度和说明预留空间。
left_margin, right_margin, bottom_margin, top_margin = (
    0.10,
    1.30,
    0.10,
    0.42,
)  # 收紧上下留白并保留右侧色条说明空间。
panel_height = (
    panel_width * (ylim[0] - ylim[1]) / (xlim[1] - xlim[0])
)  # 根据空间坐标比例确定一致的面板高度。
panel_lefts = [
    left_margin,
    left_margin + panel_width + he_rna_gap,
    left_margin + 2 * panel_width + he_rna_gap + rna_protein_gap,
]  # 按参考图定义三个面板的左边缘。
figure_width = panel_lefts[-1] + panel_width + right_margin  # 将最右侧色条和说明计入画布宽度。
figure_height = panel_height + bottom_margin + top_margin  # 取消底部横向色条占用的空间。
figure = plt.figure(figsize=(figure_width, figure_height))  # 创建紧凑横排三联图。
panel_ids = ["he", "rna", "protein"]  # 固定三个可编辑SVG分组的名称。
axes = [
    figure.add_axes(
        [
            left / figure_width,
            bottom_margin / figure_height,
            panel_width / figure_width,
            panel_height / figure_height,
        ]
    )
    for left in panel_lefts
]  # 按英寸坐标放置三个等大的面板。

image_height, image_width = he_image.shape[:2]  # 获取组织图像的像素尺寸。
image_extent = (-0.5, image_width - 0.5, image_height - 0.5, -0.5)  # 将图像像素中心与spot坐标对齐。
for index, axis in enumerate(axes):  # 为三幅图配置相同视野及组织底图。
    axis.set_gid(f"{panel_ids[index]}_image")  # 给每幅空间图设置独立SVG标识。
    axis.set_rasterization_zorder(5)  # 将组织、spots和TLS边界合并为每幅图的一张位图。
    axis.imshow(
        he_image, origin="upper", extent=image_extent, alpha=1.0 if index == 0 else 0.22, zorder=0
    )  # 沿用各面板现有的组织底图透明度。
    axis.set_xlim(xlim)  # 应用共用横向范围。
    axis.set_ylim(ylim)  # 应用共用纵向范围。
    axis.set_aspect("equal")  # 保持组织形态的真实比例。
    axis.set_axis_off()  # 隐藏空间坐标刻度与边框。

# RNA显示CP10k加log1p数值，蛋白显示原始模型输出。
for column, values, label in [
    (1, rna_score, "log1p[CP10k(CD8A) + CP10k(CD8B)]"),
    (2, protein_raw, "Predicted CD8 (raw model output)"),
]:
    # 按Visium实际spot直径绘制表达值，使用完整取值范围及原有配色。
    spots = EllipseCollection(
        widths=[spot_diameter],
        heights=[spot_diameter],
        angles=[0],
        units="xy",
        offsets=xy_hires,
        offset_transform=axes[column].transData,
        cmap="YlOrRd",
        norm=Normalize(
            vmin=protein_vmin if column == 2 else values.min(),
            vmax=protein_vmax if column == 2 else values.max(),
        ),
        edgecolors="none",
        linewidths=0,
        zorder=2,
    )
    spots.set_array(values)  # 将该面板的表达值映射到颜色。
    axes[column].add_collection(spots)  # 将全部spots添加到所属面板。
    position = axes[column].get_position()  # 读取面板位置以对齐右侧色条。
    colorbar_axis = figure.add_axes(
        [position.x1 + 0.24 / figure_width, position.y0, 0.10 / figure_width, position.height]
    )  # 放置与空间图等高的细长竖向色条。
    colorbar_axis.set_gid(f"{panel_ids[column]}_colorbar")  # 设置色条的独立SVG标识。
    colorbar = figure.colorbar(
        spots, cax=colorbar_axis, orientation="vertical", extend="neither"
    )  # 竖向展示完整表达范围。
    colorbar.solids.set_rasterized(False)  # 保留色条为可编辑矢量对象。
    colorbar.solids.set_edgecolor("face")  # 消除SVG色块间的渲染细缝。
    colorbar.outline.set_linewidth(0.5)  # 使用细边框匹配窄色条。
    colorbar.ax.tick_params(
        labelsize=10, width=0.5, length=2.5, pad=3
    )  # 缩短刻度并保留清晰的数值标签。
    colorbar.set_label(label, labelpad=7)  # 在色条右侧注明对应表达尺度。

for axis in axes:  # 为三幅图叠加同一组参考TLS边界。
    axis.contour(
        boundary_x,
        boundary_y,
        tls_mask.astype(float),
        levels=[0.5],
        colors=[TLS_COLOR],
        linewidths=1.05,
        zorder=4,
    )  # 将蓝色TLS轮廓合并进所属空间图的位图。

legend_axis = figure.add_axes(
    axes[0].get_position().bounds, zorder=10
)  # 在左图内建立独立的矢量图例图层。
legend_axis.set_gid("he_legend")  # 保留图例的独立SVG标识。
legend_axis.set_axis_off()  # 隐藏图例图层的坐标轴。
legend_axis.legend(
    handles=[Line2D([0], [0], color=TLS_COLOR, linewidth=1.6, label="TLS boundary")],
    loc="upper left",
    fontsize=12,
    handlelength=1.2,
    handletextpad=0.4,
    borderaxespad=0.25,
    borderpad=0.25,
    frameon=True,
    fancybox=False,
    facecolor="white",
    edgecolor="none",
    framealpha=0.8,
)  # 参照示例在H&E左上角放置浅色底的TLS图例。
figure.suptitle("P01", fontsize=14, y=1 - 0.06 / figure_height).set_gid(
    "patient_title"
)  # 在紧凑顶部留白中保留患者标题。

svg_buffer = BytesIO()  # 在内存中接收正式SVG。
figure.savefig(
    svg_buffer, format="svg", dpi=300
)  # 以300dpi栅格化空间图，同时保留文字、图例和色条为矢量。
svg_root = etree.fromstring(svg_buffer.getvalue())  # 解析导出的SVG结构。
figure_group = svg_root.xpath("//*[@id='figure_1']")[0]  # 定位顶层图形分组。
for group_id in [
    "he_image",
    "rna_image",
    "protein_image",
    "rna_colorbar",
    "protein_colorbar",
    "he_legend",
    "patient_title",
]:  # 展平混合栅格导出产生的坐标轴嵌套。
    figure_group.append(
        svg_root.xpath(f"//*[@id='{group_id}']")[0]
    )  # 将各面板和注释放到同一分组层级。
for panel_id, annotation_id in [
    ("he", "he_legend"),
    ("rna", "rna_colorbar"),
    ("protein", "protein_colorbar"),
]:  # 将每幅空间图与所属图例或色条组合。
    panel_group = etree.Element(
        "{http://www.w3.org/2000/svg}g", id=f"panel_{panel_id}"
    )  # 创建可独立移动和缩放的面板分组。
    image_group = svg_root.xpath(f"//*[@id='{panel_id}_image']")[0]  # 定位当前面板的栅格图层。
    image_group.addprevious(panel_group)  # 在原有绘制位置插入面板分组。
    panel_group.append(image_group)  # 将空间图加入独立分组。
    panel_group.append(
        svg_root.xpath(f"//*[@id='{annotation_id}']")[0]
    )  # 将所属图例或色条加入同一分组。
svg_path = RESULTS_DIR / "cd8_rna_protein_tls_p01.svg"  # 复用唯一正式输出路径。
svg_path.write_bytes(
    etree.tostring(svg_root, encoding="utf-8", xml_declaration=True)
)  # 覆盖保存更新排版后的SVG。
plt.close(figure)  # 释放已导出的绘图对象。
