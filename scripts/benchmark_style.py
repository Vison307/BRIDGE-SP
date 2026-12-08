from common import mpl, sns  # Share the Matplotlib configuration and Seaborn theme.

sns.set_theme(style="whitegrid", context="talk")  # Preserve the original panel theme.

PANEL_HEIGHT_WIDTH_RATIO = 0.618  # Fix the data-area aspect ratio of protein box plots.
BAR_PANEL_HEIGHT_WIDTH_RATIO = 0.45  # Keep cross-sample bar panels compact.

IN_SAMPLE_DATASETS = ["challenge_train", "188374", "xenium"]  # 设置同域指标读取和绘图顺序。

TARGET_METHODS = {
    "ours-no_he_prompt_in_sc_he_projection_neck_spatial_bias": "BRIDGE-SP",
    "ours-no_he_no_he_prompt_in_sc_he_projection_neck_spatial_bias": "BRIDGE-SP (w/o HE)",
}

PLOT_METHOD_DISPLAY = {
    "ElasticNet": "ElasticNet",
    "cTPNet": "cTPNet",
    "SPIDER": "SPIDER",
    "DGAT": "DGAT",
    "NicheTrans-new": "NicheTrans",
    "NicheTrans_HE-new": "NicheTrans (HE)",
    "Nicheformer": "Nicheformer",
    "Nicheformer-zero": "Nicheformer (MLP)",
    "SToFM": "SToFM",
    "SToFM-zero": "SToFM (MLP)",
    "ours-no_he_no_he_prompt_in_sc_he_projection_neck_spatial_bias": "BRIDGE-SP (w/o HE)",
    "ours-no_he_prompt_in_sc_he_projection_neck_spatial_bias": "BRIDGE-SP",
}
PLOT_METHOD_ORDER = list(PLOT_METHOD_DISPLAY)
PLOT_METHOD_COLORS = {
    "ElasticNet": "#8dd3c7",
    "cTPNet": "#ffffb3",
    "SPIDER": "#bebada",
    "DGAT": "#fb8072",
    "NicheTrans-new": "#80b1d3",
    "NicheTrans_HE-new": "#fdb462",
    "Nicheformer": "#b3de69",
    "Nicheformer-zero": "#fccde5",
    "SToFM": "#d9d9d9",
    "SToFM-zero": "#bc80bd",
    "ours-no_he_no_he_prompt_in_sc_he_projection_neck_spatial_bias": "#80b1d3",
    "ours-no_he_prompt_in_sc_he_projection_neck_spatial_bias": "#fb8072",
}

METRICS = ["SCC", "PCC", "Moran_BV"]
METRIC_LABELS = {"SCC": "SCC", "PCC": "PCC", "Moran_BV": "Moran's BV"}
METRIC_FILE_STEMS = {"SCC": "scc", "PCC": "pcc", "Moran_BV": "moran_bv"}


def format_p_value(p_value: float) -> str:
    """
    输入参数:
        p_value (float): 统计检验得到的 P-value。
    返回值:
        str: 图中使用的 P-value 标注文本。
    函数作用:
        统一 P-value 文本格式。
    """
    if p_value < 0.001:
        return "p<0.001"
    return f"p={p_value:.3f}"


def format_delta_ci_p_value(
    statistic_label: str, metric: str, delta: float, ci_low: float, ci_high: float, p_value: float
) -> str:
    """
    输入参数:
        statistic_label (str): "median" 或 "Top10"，表示当前 delta 的汇总统计量。
        metric (str): SCC、PCC 或 Moran_BV。
        delta (float): target 方法相较于最优 baseline 的 paired delta statistic。
        ci_low (float): paired bootstrap 95% CI 下界。
        ci_high (float): paired bootstrap 95% CI 上界。
        p_value (float): 统计检验得到的 P-value。
    返回值:
        str: 图中横线使用的 delta、95% CI 和 P-value 标注文本。
    函数作用:
        统一横线标注文本格式。
    """
    return f"Δ {statistic_label} {METRIC_LABELS[metric]}={delta:.3f}[{ci_low:.3f},{ci_high:.3f}], {format_p_value(p_value)}"


def rasterize_non_text(fig: mpl.figure.Figure) -> None:
    """
    输入参数:
        fig (matplotlib.figure.Figure): 需要保存为 SVG 的 Matplotlib Figure。
    返回值:
        None。
    函数作用:
        将图中的非文字元素栅格化，保留 SVG 文字为可编辑文本。
    """
    for ax in fig.axes:
        ax.patch.set_rasterized(True)
        for patch in ax.patches:
            patch.set_rasterized(True)
        for line in ax.lines:
            # 跳过需要在 SVG 中保留为独立矢量对象的线。
            if line.get_label() != "_vector_comparison":
                line.set_rasterized(True)
        for collection in ax.collections:
            collection.set_rasterized(True)
        for image in ax.images:
            image.set_rasterized(True)
        for spine in ax.spines.values():
            spine.set_rasterized(True)
        for line in ax.get_xgridlines() + ax.get_ygridlines():
            line.set_rasterized(True)
        for tick in ax.xaxis.get_major_ticks() + ax.yaxis.get_major_ticks():
            tick.tick1line.set_rasterized(True)
            tick.tick2line.set_rasterized(True)
