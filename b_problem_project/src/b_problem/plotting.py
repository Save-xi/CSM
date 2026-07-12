from __future__ import annotations

from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd


# 采用低饱和、色盲友好的固定语义配色；同时配合线型和标记保证灰度可辨。
COLORS = {
    "blue": "#4477AA",
    "cyan": "#66AACC",
    "green": "#228833",
    "orange": "#CCBB44",
    "vermillion": "#CC6677",
    "purple": "#AA3377",
    "gray": "#777777",
    "dark": "#333333",
    "light": "#E9EEF2",
    "lighter": "#F6F8FA",
}


def configure_style() -> str:
    """配置适合中文数学建模论文最终版面的统一绘图样式。"""

    explicit_fonts = [
        Path("C:/Windows/Fonts/NotoSansSC-VF.ttf"),
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
    ]
    for font_path in explicit_fonts:
        if font_path.exists():
            try:
                font_manager.fontManager.addfont(str(font_path))
            except (OSError, RuntimeError):
                continue
    available = {font.name for font in font_manager.fontManager.ttflist}
    candidates = [
        "Microsoft YaHei",
        "Noto Sans SC",
        "Noto Sans CJK SC",
        "Source Han Sans CN",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    font = next((name for name in candidates if name in available), "DejaVu Sans")
    plt.rcParams.update(
        {
            "font.family": font,
            "font.size": 8.5,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "axes.linewidth": 0.8,
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "legend.fontsize": 7.8,
            "legend.frameon": False,
            "legend.handlelength": 2.2,
            "lines.linewidth": 1.4,
            "lines.markersize": 4.5,
            "patch.linewidth": 0.7,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "figure.constrained_layout.use": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.fontset": "stix",
        }
    )
    return font


def _save(fig: plt.Figure, path: Path) -> None:
    """以同一文件名主干同时保存 PNG、SVG 和 PDF。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    stem = path.with_suffix("")
    common = {
        "bbox_inches": "tight",
        "pad_inches": 0.04,
        "facecolor": "white",
    }
    fig.savefig(stem.with_suffix(".png"), dpi=300, **common)
    fig.savefig(stem.with_suffix(".svg"), **common)
    fig.savefig(stem.with_suffix(".pdf"), **common)
    plt.close(fig)


def _major_grid(ax: plt.Axes, axis: str = "y") -> None:
    """只保留稀疏的主网格，避免网格压过数据。"""

    ax.grid(axis=axis, which="major", color="#D8DDE2", lw=0.55, alpha=0.75)
    ax.set_axisbelow(True)


def _panel_label(ax: plt.Axes, label: str, text: str) -> None:
    """在组合图中添加中文子图标题。"""

    ax.text(
        0.0,
        1.025,
        f"（{label}）{text}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.8,
        fontweight="semibold",
        color=COLORS["dark"],
    )


def _box(
    ax: plt.Axes,
    center: tuple[float, float],
    size: tuple[float, float],
    text: str,
    facecolor: str,
    edgecolor: str = COLORS["dark"],
    fontsize: float = 8.0,
) -> None:
    """绘制一个固定位置的圆角流程框。"""

    x, y = center
    width, height = size
    patch = FancyBboxPatch(
        (x - width / 2, y - height / 2),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=0.9,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, zorder=3)


def _arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    connectionstyle: str = "arc3,rad=0",
) -> None:
    """绘制位于流程框下方的有向连线。"""

    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=8,
            linewidth=0.9,
            color=COLORS["gray"],
            connectionstyle=connectionstyle,
            shrinkA=2,
            shrinkB=2,
            zorder=1,
        )
    )


def plot_overall_modeling_framework(path: Path) -> None:
    """绘制四问之间的数据、模型与验证关系。"""

    configure_style()
    fig, ax = plt.subplots(figsize=(6.3, 3.45))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _box(ax, (0.12, 0.72), (0.19, 0.14), "题设数据\n质量、成本与工序", COLORS["lighter"])
    _box(ax, (0.38, 0.82), (0.22, 0.14), "问题一：序贯抽样\n双证据过程与截尾设计", "#E5F1EC", COLORS["green"])
    _box(ax, (0.38, 0.52), (0.22, 0.14), "次品率证据\n与质量状态", "#EEF2F6", COLORS["blue"])
    _box(ax, (0.67, 0.72), (0.22, 0.14), "问题二：双零件闭环\n马尔可夫奖励模型", "#E8EFF6", COLORS["blue"])
    _box(ax, (0.67, 0.42), (0.22, 0.14), "问题三：多工序装配\n树形动态规划与全枚举", "#F6F0DF", COLORS["orange"])
    _box(ax, (0.89, 0.57), (0.18, 0.17), "问题四：参数不确定性\nBeta 后验与场景优化", "#F3E8EE", COLORS["purple"], 7.6)
    _box(ax, (0.60, 0.14), (0.28, 0.13), "交叉验证与敏感性分析\n策略稳定性、误差与适用边界", COLORS["lighter"])

    _arrow(ax, (0.215, 0.74), (0.265, 0.79))
    _arrow(ax, (0.215, 0.69), (0.27, 0.55))
    _arrow(ax, (0.38, 0.75), (0.38, 0.60))
    _arrow(ax, (0.49, 0.55), (0.56, 0.68))
    _arrow(ax, (0.49, 0.50), (0.56, 0.45))
    _arrow(ax, (0.78, 0.70), (0.80, 0.62))
    _arrow(ax, (0.78, 0.45), (0.80, 0.52))
    _arrow(ax, (0.85, 0.49), (0.70, 0.20), "arc3,rad=0.08")
    _arrow(ax, (0.67, 0.35), (0.62, 0.21))
    _arrow(ax, (0.67, 0.65), (0.58, 0.21), "arc3,rad=0.18")
    _save(fig, path)


def plot_sampling_boundaries(boundaries: pd.DataFrame, path: Path) -> None:
    configure_style()
    fig, ax = plt.subplots(figsize=(6.3, 3.45))
    n = boundaries["n"].to_numpy(dtype=float)
    accept = boundaries["accept_max_defects"].to_numpy(dtype=float)
    reject = boundaries["reject_min_defects"].to_numpy(dtype=float)
    ymax = max(float(np.nanmax(reject)) * 1.08, 1.0)

    ax.fill_between(
        n,
        0,
        accept,
        step="post",
        color=COLORS["green"],
        alpha=0.10,
        where=np.isfinite(accept),
    )
    ax.fill_between(
        n,
        reject,
        ymax,
        step="post",
        color=COLORS["vermillion"],
        alpha=0.09,
        where=np.isfinite(reject),
    )
    ax.step(
        n,
        accept,
        where="post",
        color=COLORS["green"],
        lw=1.6,
        label="接收上界 $c_n$",
    )
    ax.step(
        n,
        reject,
        where="post",
        color=COLORS["vermillion"],
        lw=1.6,
        ls="--",
        label="拒收下界 $r_n$",
    )
    ax.plot(
        n,
        0.10 * n,
        color=COLORS["gray"],
        ls=":",
        lw=1.1,
        label="标称期望 $0.1n$",
    )

    annotation_offsets = {
        43: ((8, 7), (8, 7)),
        100: ((8, 7), (8, 7)),
        700: ((-48, 8), (-48, -14)),
    }
    for sample_n in (43, 100, 700):
        row = boundaries.loc[boundaries["n"] == sample_n]
        if row.empty:
            continue
        accept_value = float(row.iloc[0]["accept_max_defects"])
        reject_value = float(row.iloc[0]["reject_min_defects"])
        for value, color, marker, offset in (
            (accept_value, COLORS["green"], "o", annotation_offsets[sample_n][0]),
            (reject_value, COLORS["vermillion"], "^", annotation_offsets[sample_n][1]),
        ):
            if not np.isfinite(value):
                continue
            ax.scatter(sample_n, value, color=color, marker=marker, s=22, zorder=5)
            ax.annotate(
                f"({sample_n}, {value:.0f})",
                (sample_n, value),
                xytext=offset,
                textcoords="offset points",
                color=color,
                fontsize=7.2,
            )
    ax.axvline(700, color=COLORS["dark"], lw=0.8, ls=":")
    ax.text(690, ymax * 0.98, "$N_{\\max}=700$", ha="right", va="top", fontsize=7.5)
    ax.text(400, 40, "继续抽样", color=COLORS["gray"], fontsize=8)
    ax.set_xlim(1, 710)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("累计检测件数 $n$")
    ax.set_ylabel("累计次品数 $S_n$")
    _major_grid(ax, "both")
    ax.legend(ncol=3, loc="upper left")
    _save(fig, path)


def plot_sampling_oc_asn(curve: pd.DataFrame, fixed_n: int, path: Path) -> None:
    configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.85))
    x = 100.0 * curve["true_rate"].to_numpy(dtype=float)

    axes[0].plot(
        x,
        curve["accept_probability"],
        color=COLORS["green"],
        ls="-",
        label="接收",
    )
    axes[0].plot(
        x,
        curve["reject_probability"],
        color=COLORS["vermillion"],
        ls="--",
        label="拒收",
    )
    axes[0].plot(
        x,
        curve["unresolved_probability"],
        color=COLORS["gray"],
        ls=":",
        label="证据不足",
    )
    axes[0].set(xlabel="真实次品率（%）", ylabel="概率", ylim=(-0.02, 1.02))
    axes[0].legend(loc="upper right")
    _major_grid(axes[0], "y")
    _panel_label(axes[0], "a", "操作特性")

    axes[1].plot(
        x,
        curve["average_sample_number"],
        color=COLORS["blue"],
        label="序贯平均样本量",
    )
    axes[1].axhline(
        fixed_n,
        color=COLORS["orange"],
        ls="--",
        lw=1.2,
        label=f"统一固定抽样 {fixed_n} 件",
    )
    axes[1].set(xlabel="真实次品率（%）", ylabel="平均检测件数")
    _major_grid(axes[1], "y")
    _panel_label(axes[1], "b", "平均样本量")

    reference_styles = {
        5: (COLORS["green"], ":"),
        10: (COLORS["dark"], "--"),
        15: (COLORS["vermillion"], ":"),
    }
    asn_values = curve["average_sample_number"].to_numpy(dtype=float)
    for rate, (color, linestyle) in reference_styles.items():
        for ax in axes:
            ax.axvline(rate, color=color, ls=linestyle, lw=0.8, alpha=0.85)
        index = int(np.argmin(np.abs(x - rate)))
        value = float(asn_values[index])
        axes[1].scatter(rate, value, color=color, s=20, zorder=4)
        offset = (3, 7) if rate != 10 else (3, -14)
        axes[1].annotate(
            f"{rate}%：{value:.0f}件",
            (rate, value),
            xytext=offset,
            textcoords="offset points",
            color=color,
            fontsize=7.0,
        )
    axes[1].legend(loc="upper right")
    _save(fig, path)


def plot_sampling_sensitivity(frame: pd.DataFrame, path: Path) -> None:
    configure_style()
    plot = frame.sort_values("delta").reset_index(drop=True)
    x = 100.0 * plot["delta"].to_numpy(dtype=float)
    cap = plot["minimum_common_cap"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(6.3, 3.25))
    ax.plot(x, cap, marker="o", color=COLORS["blue"], label="序贯最大截尾量")
    ax.plot(
        x,
        plot["fixed_accept_n"],
        marker="s",
        ls="--",
        color=COLORS["green"],
        label="固定接收抽样量",
    )
    ax.plot(
        x,
        plot["fixed_reject_n"],
        marker="^",
        ls="-.",
        color=COLORS["vermillion"],
        label="固定拒收抽样量",
    )
    reference = cap[-1] * (x[-1] / x) ** 2
    ax.plot(
        x,
        reference,
        color=COLORS["gray"],
        ls=":",
        lw=1.1,
        label="$\\delta^{-2}$ 参考趋势",
    )
    for x_value, y_value in zip(x, cap):
        ax.annotate(
            f"{y_value:.0f}",
            (x_value, y_value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=7,
            color=COLORS["blue"],
        )
    ax.set_yscale("log")
    ax.set_yticks([200, 500, 1000, 2000, 4000])
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_xticks(x)
    ax.set_xlabel("容忍带半宽 $\\delta$（百分点）")
    ax.set_ylabel("检测件数（对数刻度）")
    _major_grid(ax, "both")
    ax.legend(ncol=2, loc="upper right")
    _save(fig, path)


def plot_q2_strategy_matrix(strategy: pd.DataFrame, path: Path) -> None:
    configure_style()
    labels = [
        "检测\n新购件1",
        "检测\n新购件2",
        "检测\n成品",
        "拆解\n不合格品",
        "检测\n回收件1",
        "检测\n回收件2",
    ]
    matrix = strategy[[f"bit_{index}" for index in range(6)]].to_numpy(dtype=float)
    cmap = matplotlib.colors.ListedColormap([COLORS["lighter"], "#AFC6DA"])
    fig, ax = plt.subplots(figsize=(6.3, 3.35))
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = int(matrix[row, column])
            if value:
                ax.scatter(
                    column,
                    row,
                    s=34,
                    marker="o",
                    color=COLORS["dark"],
                    linewidths=0,
                    zorder=3,
                )
            else:
                ax.plot(
                    [column - 0.075, column + 0.075],
                    [row, row],
                    color=COLORS["gray"],
                    lw=1.0,
                    solid_capstyle="round",
                    zorder=3,
                )
    ax.set_xticks(range(6), labels)
    ax.set_yticks(range(len(strategy)), [f"情形{value}" for value in strategy["case"]])
    ax.axvline(1.5, color="white", lw=2.2)
    ax.axvline(3.5, color="white", lw=2.2)
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(len(strategy) - 0.5, -0.5)
    ax.grid(False)
    legend_handles = [
        Line2D([], [], marker="o", ls="none", color=COLORS["dark"], markersize=5, label="执行"),
        Line2D([], [], marker="_", ls="none", color=COLORS["gray"], markersize=8, label="不执行"),
    ]
    ax.legend(
        handles=legend_handles,
        ncol=2,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.01),
        handletextpad=0.35,
        columnspacing=1.0,
    )
    for spine in ax.spines.values():
        spine.set_visible(False)
    _save(fig, path)


def plot_q2_profit_landscape(all_policies: pd.DataFrame, path: Path) -> None:
    """保留旧输出的兼容图；正文更适合使用最优策略证据图。"""

    configure_style()
    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    cases = sorted(all_policies["case"].unique())
    groups = [
        all_policies.loc[
            (all_policies["case"] == case) & all_policies["proper"],
            "expected_profit",
        ].to_numpy()
        for case in cases
    ]
    box = ax.boxplot(groups, patch_artist=True, showfliers=False, widths=0.58)
    for patch in box["boxes"]:
        patch.set(facecolor="#DCE7F0", edgecolor=COLORS["blue"], alpha=0.9)
    for median in box["medians"]:
        median.set(color=COLORS["vermillion"], lw=1.4)
    ax.set_xticks(range(1, len(groups) + 1), [f"情形{i}" for i in cases])
    ax.set_ylabel("单位合格交付期望利润（元）")
    _major_grid(ax, "y")
    _save(fig, path)


def plot_q2_cost_breakdown(
    frame: pd.DataFrame,
    path: Path,
    profit_frame: pd.DataFrame | None = None,
) -> None:
    """以四类经济含义清晰的成本绘制横向堆叠条。"""

    configure_style()
    plot = frame.sort_values("case").reset_index(drop=True).copy()
    plot["材料与装配"] = plot["purchase"] + plot["assembly"]
    plot["检验"] = (
        plot["new_component_inspection"]
        + plot["recovered_component_inspection"]
        + plot["final_inspection"]
    )
    plot["拆解"] = plot["disassembly"]
    plot["调换损失"] = plot["exchange_loss"]
    categories = ["材料与装配", "检验", "拆解", "调换损失"]
    palette = [COLORS["blue"], COLORS["cyan"], COLORS["orange"], COLORS["vermillion"]]
    y = np.arange(len(plot))
    left = np.zeros(len(plot))
    fig, ax = plt.subplots(figsize=(6.3, 3.45))
    for label, color in zip(categories, palette):
        values = plot[label].to_numpy(dtype=float)
        ax.barh(y, values, left=left, label=label, color=color, height=0.62)
        left += values
    profit_lookup: dict[int, float] = {}
    if profit_frame is not None:
        profit_lookup = {
            int(row["case"]): float(row["expected_profit"])
            for _, row in profit_frame.iterrows()
        }
    for index, (case, total) in enumerate(zip(plot["case"], left)):
        suffix = ""
        if int(case) in profit_lookup:
            suffix = f"；利润 {profit_lookup[int(case)]:.2f}"
        ax.text(
            total + max(left) * 0.012,
            index,
            f"成本 {total:.2f}{suffix}",
            va="center",
            fontsize=7.2,
            color=COLORS["dark"],
        )
    ax.set_yticks(y, [f"情形{value}" for value in plot["case"]])
    ax.invert_yaxis()
    ax.set_xlabel("单位合格交付期望成本（元）")
    ax.set_xlim(0, max(left) * 1.35)
    _major_grid(ax, "x")
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0.0, 1.01))
    _save(fig, path)


def plot_validation(frame: pd.DataFrame, path: Path, title: str = "") -> None:
    """保留原解析值—仿真值散点图文件，供既有论文排版兼容。"""

    del title
    configure_style()
    fig, ax = plt.subplots(figsize=(3.2, 3.0))
    x = frame["analytic_profit"].to_numpy(dtype=float)
    y = frame["simulated_profit"].to_numpy(dtype=float)
    error = 1.96 * frame["profit_standard_error"].to_numpy(dtype=float)
    ax.errorbar(
        x,
        y,
        yerr=error,
        fmt="o",
        color=COLORS["blue"],
        ecolor=COLORS["gray"],
        capsize=2.5,
    )
    low = min(x.min(), (y - error).min()) - 0.35
    high = max(x.max(), (y + error).max()) + 0.35
    ax.plot([low, high], [low, high], ls="--", color=COLORS["vermillion"], lw=1.0)
    if len(frame) > 1:
        for _, row in frame.iterrows():
            label = str(row.get("label", row.get("case", "")))
            ax.annotate(
                label,
                (row["analytic_profit"], row["simulated_profit"]),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=6.8,
            )
    ax.set(
        xlim=(low, high),
        ylim=(low, high),
        xlabel="解析期望利润（元）",
        ylabel="蒙特卡洛均值（元）",
    )
    ax.set_aspect("equal", adjustable="box")
    _major_grid(ax, "both")
    _save(fig, path)


def plot_validation_standardized_residuals(frame: pd.DataFrame, path: Path) -> None:
    """将问题二和问题三统一为可直接检验的标准化仿真残差图。"""

    configure_style()
    plot = frame.reset_index(drop=True).copy()
    residual = (
        plot["simulated_profit"].to_numpy(dtype=float)
        - plot["analytic_profit"].to_numpy(dtype=float)
    ) / plot["profit_standard_error"].to_numpy(dtype=float)
    labels = plot["label"].astype(str).tolist()
    x = np.arange(len(plot))
    colors = [
        COLORS["orange"] if "问题3" in label else COLORS["blue"] for label in labels
    ]
    markers = ["s" if "问题3" in label else "o" for label in labels]
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    ax.axhspan(-1.96, 1.96, color=COLORS["light"], alpha=0.65, zorder=0)
    ax.axhline(0, color=COLORS["dark"], lw=0.9)
    ax.axhline(1.96, color=COLORS["gray"], lw=0.9, ls="--")
    ax.axhline(-1.96, color=COLORS["gray"], lw=0.9, ls="--")
    for index, (value, color, marker) in enumerate(zip(residual, colors, markers)):
        ax.vlines(index, 0, value, color=color, lw=1.0, alpha=0.75)
        ax.scatter(index, value, color=color, marker=marker, s=28, zorder=3)
        ax.annotate(
            f"{value:+.2f}",
            (index, value),
            xytext=(0, 5 if value >= 0 else -10),
            textcoords="offset points",
            ha="center",
            fontsize=7,
            color=color,
        )
    ax.set_xticks(x, labels)
    ax.set_ylabel("标准化残差 $z=(\\bar{X}_{MC}-\\Pi)/SE$")
    ax.set_ylim(-2.25, 2.25)
    _major_grid(ax, "y")
    ax.text(
        len(plot) - 0.6,
        1.96,
        "95%界限",
        ha="right",
        va="bottom",
        fontsize=7,
        color=COLORS["gray"],
    )
    _save(fig, path)


def plot_assembly_tree(path: Path) -> None:
    """用固定几何布局绘制装配树，避免自动网络布局的不稳定性。"""

    configure_style()
    fig, ax = plt.subplots(figsize=(6.3, 3.55))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    component_y = np.linspace(0.88, 0.12, 8)
    semi_y = [0.77, 0.50, 0.23]
    component_centers = [(0.13, float(y)) for y in component_y]
    semi_centers = [(0.55, y) for y in semi_y]
    final_center = (0.88, 0.50)
    groups = [(0, 1, 2), (3, 4, 5), (6, 7)]

    for semi_index, component_indices in enumerate(groups):
        for component_index in component_indices:
            _arrow(
                ax,
                (0.215, component_centers[component_index][1]),
                (0.455, semi_centers[semi_index][1]),
            )
        _arrow(ax, (0.645, semi_centers[semi_index][1]), (0.805, final_center[1]))

    for index, center in enumerate(component_centers, start=1):
        _box(ax, center, (0.17, 0.073), f"零配件{index}", "#E3ECF4", COLORS["blue"], 7.6)
    for index, center in enumerate(semi_centers, start=1):
        _box(ax, center, (0.19, 0.09), f"半成品{index}", "#F4EFD9", COLORS["orange"], 8.0)
    _box(ax, final_center, (0.14, 0.11), "成品", "#E3F0E8", COLORS["green"], 8.3)

    ax.text(0.13, 0.98, "零配件层", ha="center", va="top", fontsize=8.5, fontweight="semibold")
    ax.text(0.55, 0.98, "半成品层", ha="center", va="top", fontsize=8.5, fontweight="semibold")
    ax.text(0.88, 0.98, "成品层", ha="center", va="top", fontsize=8.5, fontweight="semibold")
    _save(fig, path)


def _positive_costs(frame: pd.DataFrame) -> pd.DataFrame:
    """筛除零成本项目并按贡献降序排列。"""

    plot = frame.loc[frame["cost"] > 1e-10, ["item", "cost"]].copy()
    return plot.sort_values("cost", ascending=False).reset_index(drop=True)


def plot_q3_cost_breakdown(frame: pd.DataFrame, path: Path) -> None:
    configure_style()
    plot = _positive_costs(frame).sort_values("cost")
    total = float(plot["cost"].sum())
    fig, ax = plt.subplots(figsize=(3.25, 3.05))
    ax.barh(plot["item"], plot["cost"], color=COLORS["blue"])
    for index, value in enumerate(plot["cost"]):
        ax.text(
            value + total * 0.012,
            index,
            f"{value:.2f}（{100 * value / total:.1f}%）",
            va="center",
            fontsize=6.8,
        )
    ax.set_xlabel("单位合格交付期望成本（元）")
    ax.set_xlim(0, plot["cost"].max() * 1.32)
    _major_grid(ax, "x")
    _save(fig, path)


def _top_policy_loss(frame: pd.DataFrame, count: int = 5) -> pd.DataFrame:
    """计算利润前若干策略相对最优策略的损失。"""

    top = frame.loc[frame["proper"]].nlargest(count, "expected_profit").copy()
    best = float(top["expected_profit"].max())
    top["loss"] = best - top["expected_profit"].astype(float)
    top["rank"] = [f"第{i}名" for i in range(1, len(top) + 1)]
    return top.reset_index(drop=True)


def _draw_policy_loss(ax: plt.Axes, frame: pd.DataFrame) -> None:
    """在给定坐标轴绘制利润前五策略的相对最优损失。"""

    top = _top_policy_loss(frame)
    y = np.arange(len(top))
    values = top["loss"].to_numpy(dtype=float)
    colors = [COLORS["green"]] + [COLORS["cyan"]] * (len(top) - 1)
    ax.barh(y, values, color=colors, height=0.58)
    for index, value in enumerate(values):
        ax.text(
            value + max(values.max(), 0.1) * 0.025,
            index,
            f"{value:.4f}",
            va="center",
            fontsize=7,
        )
    ax.set_yticks(y, top["rank"])
    ax.invert_yaxis()
    ax.set_xlabel("相对最优利润损失 $\\Delta\\Pi$（元）")
    ax.set_xlim(0, max(values.max() * 1.24, 0.2))
    _major_grid(ax, "x")


def plot_q3_top_policies(frame: pd.DataFrame, path: Path) -> None:
    """重制旧前十策略图，以相对损失替代不可读的完整位串。"""

    configure_style()
    fig, ax = plt.subplots(figsize=(3.25, 3.05))
    _draw_policy_loss(ax, frame)
    _save(fig, path)


def plot_q3_optimality_evidence(
    cost_frame: pd.DataFrame,
    policy_frame: pd.DataFrame,
    path: Path,
) -> None:
    """组合展示最优策略的成本解释与全枚举最优间隔。"""

    configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.25), gridspec_kw={"width_ratios": [1.15, 1]})
    costs = _positive_costs(cost_frame).sort_values("cost")
    total = float(costs["cost"].sum())
    axes[0].barh(costs["item"], costs["cost"], color=COLORS["blue"])
    for index, value in enumerate(costs["cost"]):
        axes[0].text(
            value + total * 0.01,
            index,
            f"{value:.2f}\n{100 * value / total:.1f}%",
            va="center",
            fontsize=6.5,
        )
    axes[0].set_xlabel("单位合格交付成本（元）")
    axes[0].set_xlim(0, costs["cost"].max() * 1.25)
    _major_grid(axes[0], "x")
    _panel_label(axes[0], "a", "最优策略成本构成")

    _draw_policy_loss(axes[1], policy_frame)
    _panel_label(axes[1], "b", "利润前五策略的最优间隔")
    _save(fig, path)


def _posterior_label(parameter: str) -> str:
    """把内部参数标识转换为中文论文标签。"""

    q2 = re.fullmatch(r"case(\d+)_component(\d+)", parameter)
    if q2:
        return f"情形{q2.group(1)}·零件{q2.group(2)}"
    q2_product = re.fullmatch(r"case(\d+)_product", parameter)
    if q2_product:
        return f"情形{q2_product.group(1)}·成品"
    component = re.fullmatch(r"C(\d+)", parameter)
    if component:
        return f"零配件{component.group(1)}"
    semi = re.fullmatch(r"S(\d+)", parameter)
    if semi:
        return f"半成品{semi.group(1)}"
    if parameter == "F":
        return "成品"
    return parameter


def plot_posterior_intervals(frame: pd.DataFrame, path: Path, title: str = "") -> None:
    """绘制精简的参数后验区间，并保留旧文件名供论文兼容。"""

    del title
    configure_style()
    numeric = [
        "nominal_rate",
        "posterior_mean",
        "credible_lower_95",
        "credible_upper_95",
    ]
    plot = frame.reset_index(drop=True).copy()
    # 完全相同的区间只保留一行并标注参数数量，避免重复信息占满版面。
    grouped_rows: list[dict[str, float | str]] = []
    for _, group in plot.groupby(numeric, sort=False, dropna=False):
        first = group.iloc[0]
        if len(group) == 1:
            label = _posterior_label(str(first["parameter"]))
        else:
            label = f"题设{100 * float(first['nominal_rate']):.0f}%（{len(group)}项参数）"
        grouped_rows.append({"parameter": label, **{key: float(first[key]) for key in numeric}})
    compact = pd.DataFrame(grouped_rows)
    y = np.arange(len(compact))
    mean = 100.0 * compact["posterior_mean"].to_numpy(dtype=float)
    lower = 100.0 * compact["credible_lower_95"].to_numpy(dtype=float)
    upper = 100.0 * compact["credible_upper_95"].to_numpy(dtype=float)
    nominal = 100.0 * compact["nominal_rate"].to_numpy(dtype=float)
    fig_height = max(2.25, 0.31 * len(compact) + 0.9)
    fig, ax = plt.subplots(figsize=(4.0, fig_height))
    ax.errorbar(
        mean,
        y,
        xerr=[mean - lower, upper - mean],
        fmt="o",
        color=COLORS["blue"],
        ecolor=COLORS["gray"],
        capsize=2.5,
        label="后验均值与95%可信区间",
    )
    ax.scatter(nominal, y, marker="x", color=COLORS["vermillion"], label="题设点值")
    ax.set_yticks(y, compact["parameter"])
    ax.invert_yaxis()
    ax.set_xlabel("次品率（%）")
    _major_grid(ax, "x")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=1)
    _save(fig, path)


def plot_q2_posterior_profit_intervals(
    frame: pd.DataFrame,
    path: Path,
    nominal_frame: pd.DataFrame | None = None,
) -> None:
    """绘制六种情形后验利润区间与场景最优概率。"""

    configure_style()
    plot = frame.sort_values("case").reset_index(drop=True)
    y = np.arange(len(plot))
    mean = plot["posterior_mean_profit"].to_numpy(dtype=float)
    lower = plot["profit_q05"].to_numpy(dtype=float)
    upper = plot["profit_q95"].to_numpy(dtype=float)
    probability = plot["posterior_optimal_probability"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(6.3, 3.3))
    ax.errorbar(
        mean,
        y,
        xerr=[mean - lower, upper - mean],
        fmt="o",
        color=COLORS["blue"],
        ecolor=COLORS["gray"],
        capsize=3,
        label="后验均值与5%—95%区间",
    )
    if nominal_frame is not None:
        nominal_lookup = {
            int(row["case"]): float(row["expected_profit"])
            for _, row in nominal_frame.iterrows()
        }
        nominal = np.array([nominal_lookup[int(case)] for case in plot["case"]])
        ax.scatter(
            nominal,
            y,
            marker="x",
            color=COLORS["vermillion"],
            label="题设点值下利润",
            zorder=4,
        )
    text_x = float(upper.max()) + max(float(upper.max() - lower.min()), 1.0) * 0.04
    for index, value in enumerate(probability):
        ax.text(
            text_x,
            index,
            f"场景最优 {100 * value:.1f}%",
            va="center",
            fontsize=7.2,
            color=COLORS["dark"],
        )
    ax.set_yticks(y, [f"情形{case}" for case in plot["case"]])
    ax.invert_yaxis()
    ax.set_xlabel("单位合格交付期望利润（元）")
    ax.set_xlim(float(lower.min()) - 0.5, text_x + 3.4)
    _major_grid(ax, "x")
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.01))
    _save(fig, path)


def plot_posterior_profit(
    samples: np.ndarray,
    path: Path,
    title: str = "",
    *,
    nominal_value: float | None = None,
    lower_tail_mean: float | None = None,
) -> None:
    """绘制后验利润密度并标注所有关键风险统计量。"""

    del title
    configure_style()
    values = np.asarray(samples, dtype=float)
    mean = float(np.mean(values))
    q05, median, q95 = (float(value) for value in np.quantile(values, [0.05, 0.50, 0.95]))
    if lower_tail_mean is None:
        lower_tail_mean = float(np.mean(values[values <= q05]))
    fig, ax = plt.subplots(figsize=(6.3, 3.35))
    ax.hist(
        values,
        bins=24,
        density=True,
        color="#C9DAE8",
        edgecolor="white",
        linewidth=0.6,
    )
    ax.axvspan(values.min(), q05, color=COLORS["vermillion"], alpha=0.14, label="下侧5%区域")
    ax.axvline(q05, color=COLORS["vermillion"], ls="--", label=f"5%分位 {q05:.2f}")
    ax.axvline(q95, color=COLORS["vermillion"], ls="--", label=f"95%分位 {q95:.2f}")
    ax.axvline(median, color=COLORS["gray"], ls=":", label=f"中位数 {median:.2f}")
    ax.axvline(mean, color=COLORS["blue"], lw=1.6, label=f"后验均值 {mean:.2f}")
    ax.axvline(
        lower_tail_mean,
        color=COLORS["purple"],
        ls="-.",
        label=f"下侧5%均值 {lower_tail_mean:.2f}",
    )
    if nominal_value is not None:
        ax.axvline(
            nominal_value,
            color=COLORS["dark"],
            ls=(0, (4, 2)),
            label=f"题设点值利润 {nominal_value:.2f}",
        )
    ax.set_xlabel("单位合格交付期望利润（元）")
    ax.set_ylabel("后验密度")
    _major_grid(ax, "y")
    ax.legend(ncol=2, loc="upper left")
    _save(fig, path)
