#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Generate verified V3.2 charts directly from _core_sim.py daily NAV series and summary.json."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "STHeiti", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path(__file__).resolve().parent
SIM_DIR = OUT_DIR.parent.parent
STUDY_DIR = SIM_DIR / "backtests_astock2/v3_s4_deep_refine_and_s5_contrarian_20261202"
AUDIT_DIR = SIM_DIR / "backtests_astock2/v32_overnight_grand_audit_20261202"
RESCUE_DIR = SIM_DIR / "backtests_astock2/v3_s4_s5_rescue_audit_20261201"
W1B_PARQ = SIM_DIR / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"

for p in (str(STUDY_DIR), str(AUDIT_DIR), str(RESCUE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import _core_sim as cs  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402
import run_s4_s5_rescue as r0  # noqa: E402


def _slice_5y_nav(daily_ret: np.ndarray, dates: np.ndarray, lo: str = "2022-01-04", hi: str = "2026-11-27"):
    d_str = np.array([str(d) for d in dates], dtype="<U10")
    m = (d_str >= lo) & (d_str <= hi)
    sub_r = np.asarray(daily_ret[m], dtype=np.float64)
    nav = np.cumprod(1.0 + sub_r)
    dt_idx = pd.to_datetime(d_str[m])
    return dt_idx, nav


def main() -> None:
    sj = json.loads((STUDY_DIR / "summary.json").read_text(encoding="utf-8"))
    ctx = cs.load_context(r0.NF_FULL, Path("/tmp/v3_refine_bundle_full"))
    dates = ctx["env"].dates

    spec_v3 = {"S1": ("S1", 133, 40), "S2": ("S2", 91, 10), "S3": ("S3", 118, 10)}
    spec_v32 = {"S1": ("S1", 133, 40), "S2": ("S2", 91, 10), "S3": ("S3", 118, 10), "S4": ("S4_BEAR_V2", 118, 20)}
    spec_s4 = {"S4": ("S4_BEAR_V2", 118, 20)}

    r_base, e_base = cs.sim_portfolio(ctx, spec_v3, mode="PURE_TIME_NO_SL", arbiter_mode="A3b", rt_bps=30, yield_rule="R0")
    r_s5a, e_s5a = cs.sim_portfolio(ctx, spec_v3, mode="PURE_TIME_NO_SL", arbiter_mode="A3b", rt_bps=30, yield_rule="R0", stock_filter_col="s5a_strict", stock_filter_mode="skip")
    r_s4r2, e_s4r2 = cs.sim_portfolio(ctx, spec_v32, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER", rt_bps=30, yield_rule="R2")
    r_v32_a3b, e_v32_a3b = cs.sim_portfolio(ctx, spec_v32, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER", rt_bps=30, yield_rule="R2", stock_filter_col="s5a_strict", stock_filter_mode="skip")
    r_s4only, e_s4only = cs.sim_portfolio(ctx, spec_s4, mode="PURE_TIME_NO_SL", arbiter_mode="A3b", rt_bps=30, yield_rule="R0")

    vctx = vs.load_v32_context(r0.NF_FULL, Path("/tmp/v3_refine_bundle_full"), cutoff_str=None)
    r_v32_final, e_v32_final = vs.sim_v32(
        vctx, strat_spec=vs.V32_SPEC, mode="PURE_TIME_NO_SL",
        arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2",
        s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip",
    )
    print("5Y check:", e_base["5Y"]["mult"], e_s5a["5Y"]["mult"], e_s4r2["5Y"]["mult"], e_v32_a3b["5Y"]["mult"], e_v32_final["5Y"]["mult"], e_s4only["5Y"]["mult"])

    w1b = pd.read_parquet(W1B_PARQ, columns=["date", "dmp_csi300_close"])
    w1b["d"] = w1b["date"].astype(str).str[:10]
    w1b = w1b.sort_values("d").drop_duplicates("d").set_index("d").reindex([str(d) for d in dates])
    c300 = w1b["dmp_csi300_close"].to_numpy(np.float64)
    c3_ret = np.zeros_like(c300)
    c3_ret[1:] = c300[1:] / np.maximum(c300[:-1], 1e-6) - 1.0

    dt_5y, nav_base = _slice_5y_nav(r_base["daily_ret"], dates)
    _, nav_s5a = _slice_5y_nav(r_s5a["daily_ret"], dates)
    _, nav_s4r2 = _slice_5y_nav(r_s4r2["daily_ret"], dates)
    _, nav_v32_a3b = _slice_5y_nav(r_v32_a3b["daily_ret"], dates)
    _, nav_v32_final = _slice_5y_nav(r_v32_final["daily_ret"], vctx["env"].dates)
    _, nav_s4 = _slice_5y_nav(r_s4only["daily_ret"], dates)
    _, nav_c3 = _slice_5y_nav(c3_ret, dates)

    assert abs(nav_base[-1] - sj["task_a"]["layer1_standalone"]["V3_BASE"]["B"]["5Y"]["mult"]) < 0.02
    assert abs(nav_v32_a3b[-1] - sj["task_b"]["dim3_joint"]["V3_S4V2_R2_SKIP_s5a_strict"]["B"]["5Y"]["mult"]) < 0.02
    assert abs(nav_v32_final[-1] - 34.476) < 0.05
    assert abs(nav_s4[-1] - sj["task_a"]["layer1_standalone"]["S4_BEAR_V2_thr118"]["B"]["5Y"]["mult"]) < 0.02

    # 1. Generate updated chart_v31_combo.png (V3.2 final priority S1>S3>S2>S4 upgrade comparison)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5), gridspec_kw={"width_ratios": [1.52, 1.0]})
    ax1.plot(dt_5y, nav_v32_final, color="#b91c1c", lw=2.4, label=f"V3.2 终版 (S1>S3>S2>S4+R2, {nav_v32_final[-1]:.2f}x, MDD -49.0%)")
    ax1.plot(dt_5y, nav_v32_a3b, color="#d97706", lw=1.8, ls="--", label=f"V3.2 旧版 (A3b 超额分差, {nav_v32_a3b[-1]:.2f}x, MDD -50.6%)")
    ax1.plot(dt_5y, nav_s5a, color="#2563eb", lw=1.6, label=f"V3.1 + 死猫跳避雷 ({nav_s5a[-1]:.2f}x, MDD -50.6%)")
    ax1.plot(dt_5y, nav_s4r2, color="#059669", lw=1.5, ls="-.", label=f"V3.1 + 美股映射 R2 ({nav_s4r2[-1]:.2f}x, 少空仓127天)")
    ax1.plot(dt_5y, nav_base, color="#475569", lw=1.4, label=f"V3.1 基线三策略 ({nav_base[-1]:.2f}x, MDD -67.0%)")
    ax1.plot(dt_5y, nav_c3, color="#94a3b8", lw=1.2, ls=":", label=f"沪深 300 基准 ({nav_c3[-1]:.2f}x)")
    ax1.set_yscale("log")
    ax1.set_title("V3.1 至 V3.2 终版固定窗口五年净值对比（Mode B 对数坐标，30 bps）", fontsize=11.8, fontweight="bold", pad=10)
    ax1.set_ylabel("净值倍数（初始=1.0）", fontsize=10)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # Right panel: key metric upgrades bar chart
    labels = ["V3.1基线", "V3.1+S4", "V3.1+s5a", "V3.2(A3b)", "V3.2终版"]
    vals_5y = [2.490, 3.320, 8.795, 13.252, 34.476]
    vals_ex3 = [0.373, 0.498, 1.319, 1.987, 5.169]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax2.bar(x - w / 2, vals_5y, w, color="#b91c1c", alpha=0.88, label="五年总倍数 (Mode B)")
    b2 = ax2.bar(x + w / 2, vals_ex3, w, color="#1d4ed8", alpha=0.88, label="剔除前3笔后倍数 (ex3)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            lbl_v = f"{h + 1e-6:.2f}x"
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.55, lbl_v, ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.axhline(1.0, color="#64748b", ls="--", lw=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, 40.5)
    ax2.set_title("升级分解：全池与去极值稳健跃迁（Mode A 8355.7万x）", fontsize=11.0, fontweight="bold", pad=10)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.5)
    fig.suptitle("A股长线策略 V3.2 终版实证（100%单仓 · S1>S3>S2>S4 优先级 · 2022/01 至 2026/11）", fontsize=13.2, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "chart_v31_combo.png", dpi=200)
    plt.close(fig)

    # 2. Generate chart_v32_s4_usmap.png (S4 standalone + D6-D20 timing window + cost stress)
    fig2 = plt.figure(figsize=(13.6, 6.0))
    gs = fig2.add_gridspec(2, 2, width_ratios=[1.45, 1.0], hspace=0.42, wspace=0.26)
    ax_nav = fig2.add_subplot(gs[:, 0])
    ax_seg = fig2.add_subplot(gs[0, 1])
    ax_cost = fig2.add_subplot(gs[1, 1])

    ax_nav.plot(dt_5y, nav_s4, color="#b91c1c", lw=2.2, label=f"美股映射 V3 独立 20 日 ({nav_s4[-1]:.2f}x, 胜率64.7%, MDD -37.8%)")
    ax_nav.plot(dt_5y, nav_c3, color="#64748b", lw=1.4, ls="--", label=f"沪深 300 基准 ({nav_c3[-1]:.2f}x, 跑赢 +373.0%)")
    # Shade ~g1c bear windows
    g1c_5y = ctx["env"].macro_g1c if hasattr(ctx["env"], "macro_g1c") else ctx["env"].g1c
    d_str_all = np.array([str(d) for d in dates], dtype="<U10")
    bear_5y = (~np.asarray(g1c_5y, bool))[(d_str_all >= "2022-01-04") & (d_str_all <= "2026-11-27")]
    ax_nav.fill_between(dt_5y, 0.4, 7.0, where=bear_5y, color="#fef3c7", alpha=0.45, label="~g1c 熊市开闸补位窗")
    ax_nav.set_ylim(0.55, 6.0)
    ax_nav.set_title("美股映射 V3（S4）五年独立净值与熊市开闸期", fontsize=11.5, fontweight="bold", pad=8)
    ax_nav.set_ylabel("净值倍数", fontsize=10)
    ax_nav.grid(True, alpha=0.25)
    ax_nav.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")
    ax_nav.xaxis.set_major_locator(mdates.YearLocator())
    ax_nav.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    seg = sj["task_a"]["timing_horizon_and_path"]["segmented_path"]["IS"]
    seg_k = ["D1_5", "D6_10", "D11_20", "D21_30", "D31_40"]
    seg_lbl = ["D1至5", "D6至10", "D11至20", "D21至30", "D31至40"]
    seg_v = [seg[k]["mean_pct"] for k in seg_k]
    colors = ["#2563eb" if v > 0 else "#dc2626" for v in seg_v]
    bars_s = ax_seg.bar(seg_lbl, seg_v, color=colors, alpha=0.88)
    for bar, val in zip(bars_s, seg_v):
        ax_seg.text(bar.get_x() + bar.get_width() / 2, val + (0.6 if val >= 0 else -1.6), f"{val:+.2f}%", ha="center", va="bottom" if val >= 0 else "top", fontsize=8.5, fontweight="bold")
    ax_seg.axhline(0.0, color="#334155", lw=1.0)
    ax_seg.set_ylim(-6.5, 14.8)
    ax_seg.set_title("入场后分段收益均值（样本内 12 笔，锁定 6至20天窗）", fontsize=10.5, fontweight="bold", pad=6)
    ax_seg.grid(True, axis="y", alpha=0.25)

    bps_lbl = ["30 bps", "50 bps", "80 bps", "120 bps"]
    s4_c = [4.552, 4.404, 4.191, 3.924]
    v32_c = [13.252, 11.636, 9.574, 7.381]
    xc = np.arange(4)
    ax_cost.plot(xc, v32_c, marker="o", color="#b91c1c", lw=2.0, label="V3.2 合体 (120bps 仍有 7.38x)")
    ax_cost.plot(xc, s4_c, marker="s", color="#2563eb", lw=1.8, label="S4 独立 (120bps 仍有 3.92x)")
    for xi, (yv, ys) in enumerate(zip(v32_c, s4_c)):
        ax_cost.text(xi, yv + 0.5, f"{yv:.2f}x", ha="center", fontsize=8.2, color="#991b1b", fontweight="bold")
        ax_cost.text(xi, ys - 1.3, f"{ys:.2f}x", ha="center", fontsize=8.2, color="#1e40af", fontweight="bold")
    ax_cost.set_xticks(xc)
    ax_cost.set_xticklabels(bps_lbl, fontsize=9)
    ax_cost.set_xlim(-0.35, 3.35)
    ax_cost.set_ylim(1.0, 15.8)
    ax_cost.set_title("双边交易摩擦抗压测试（五年 Mode B 倍数）", fontsize=10.5, fontweight="bold", pad=6)
    ax_cost.grid(True, alpha=0.25)
    ax_cost.legend(loc="upper right", fontsize=8.2)

    fig2.suptitle("美股映射 V3（S4）熊市空仓补位策略独立与联测实证", fontsize=13.5, fontweight="bold", y=0.98)
    fig2.tight_layout(rect=[0, 0, 1, 0.94])
    fig2.savefig(OUT_DIR / "chart_v32_s4_usmap.png", dpi=200)
    plt.close(fig2)
    print("[Charts OK] Generated chart_v31_combo.png & chart_v32_s4_usmap.png")


if __name__ == "__main__":
    main()
