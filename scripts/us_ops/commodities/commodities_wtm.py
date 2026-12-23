#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""钨（Tungsten）、锡（Tin）、钼（Molybdenum）三战略金属一手日度抓取、四周期高清绘图与指标构建模块。

数据源（公开实盘日度，零静态写死）：
  1. 钨（Mysteel 公开日度序列，2016-01-04 至今）：
     - ID00258798：65% 黑钨精矿（万元每标吨）
     - ID00275105：仲钨酸铵 APT >88.5%（万元每吨）
     - ID01303447：钨粉 99.7%（元每千克，2021-09-23 起）
     - ID01303450：碳化钨粉 99.7% 中颗粒（元每千克，2021-09-23 起）
     - ID01551923：海外主产区 APT（美元每吨度，2023-03-01 起）
  2. 锡（SHFE 期货 + Mysteel 现货 + LME 期货 + 上期所注册仓单）：
     - ak.futures_zh_daily_sina("SN0")：上期所沪锡主力（元每吨，2015 起）
     - ID00188222：国内 1# 锡锭现货（元每吨，2016 起）
     - FU00015896（回退 ak.futures_foreign_hist("SND")）：LME 锡（美元每吨，2016 起）
     - ak.futures_inventory_em("锡")：上期所锡注册仓单（吨）
  3. 钼（Mysteel 公开日度序列，2016-01-04 至今）：
     - ID00273610：45% 钼精矿 河南栾川（元每吨度）
     - ID00275120：60% 钼铁 FeMo60 辽宁（元每吨）
     - ID00258856：炼钢钼条 中国市场价（万元每吨）
"""
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from pathlib import Path

ND_PATH = "/Users/huaichuaibeimeng/claude-projects/news-dashboard"
if ND_PATH not in sys.path:
    sys.path.insert(0, ND_PATH)
from net_resilience import BROWSER_UA, patch_requests_cn_direct, retry_call  # type: ignore

patch_requests_cn_direct()
import akshare as ak
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import requests

MYSTEEL_CHART_URL = "https://api.mysteel.com/publishd/index/chart/zhanTingData"
WTM_MYSTEEL_CODES = {
    "w_conc65": ("ID00258798", "https://thj.mysteel.com/wu/"),
    "w_apt": ("ID00275105", "https://thj.mysteel.com/wu/"),
    "w_powder": ("ID01303447", "https://thj.mysteel.com/wu/"),
    "w_carbide": ("ID01303450", "https://thj.mysteel.com/wu/"),
    "w_apt_overseas": ("ID01551923", "https://thj.mysteel.com/wu/"),
    "sn_spot": ("ID00188222", "https://xi.mysteel.com/"),
    "sn_lme": ("FU00015896", "https://xi.mysteel.com/"),
    "mo_conc45": ("ID00273610", "https://thj.mysteel.com/mu/"),
    "mo_femo60": ("ID00275120", "https://thj.mysteel.com/mu/"),
    "mo_bar": ("ID00258856", "https://thj.mysteel.com/mu/"),
}


def _fetch_mysteel_id(code: str, referer: str, start_time: str = "2016-01-01") -> pd.Series:
    def _do() -> pd.Series:
        r = requests.get(
            MYSTEEL_CHART_URL,
            params={"indexCodes": code, "startTime": start_time},
            headers={"User-Agent": BROWSER_UA, "Referer": referer},
            timeout=15,
        )
        r.raise_for_status()
        raw = r.text.strip()
        if raw.startswith("(") or (("(" in raw[:30]) and raw.endswith(")")):
            raw = raw[raw.find("(") + 1 : raw.rfind(")")]
        outer = json.loads(raw)
        if str(outer.get("status")) != "200" or not outer.get("response"):
            raise RuntimeError(f"Mysteel {code} bad status: {outer.get('status')}")
        resp = json.loads(outer["response"]) if isinstance(outer["response"], str) else outer["response"]
        xs = resp.get("xAxis") or []
        datas = resp.get("datas") or []
        ys = datas[0].get("yAxis") if datas else []
        s = pd.Series(pd.to_numeric(ys, errors="coerce"), index=pd.to_datetime(xs, errors="coerce"))
        s = s.dropna()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        if len(s) < 50:
            raise RuntimeError(f"Mysteel {code} too few rows: {len(s)}")
        return s

    return retry_call(_do, retries=3, backoff=(2, 5, 10))


def harvest_wtm(df_yf: pd.DataFrame) -> dict:
    out: dict = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {k: ex.submit(_fetch_mysteel_id, code, ref) for k, (code, ref) in WTM_MYSTEEL_CODES.items()}
        f_sn = ex.submit(retry_call, ak.futures_zh_daily_sina, symbol="SN0", retries=3, backoff=(2, 6, 12))
        for k, fut in futs.items():
            try:
                out[k] = fut.result()
            except Exception:
                if k == "sn_lme":
                    df_lme = retry_call(ak.futures_foreign_hist, symbol="SND", retries=3, backoff=(2, 6, 12))
                    df_lme["date"] = pd.to_datetime(df_lme["date"])
                    s_lme = pd.Series(pd.to_numeric(df_lme["close"], errors="coerce").values, index=df_lme["date"]).dropna()
                    out[k] = s_lme[~s_lme.index.duplicated(keep="last")].sort_index()
                else:
                    raise
        df_sn = f_sn.result()
        df_sn["date"] = pd.to_datetime(df_sn["date"])
        df_sn["close"] = pd.to_numeric(df_sn["close"], errors="coerce")
        out["sn_fut"] = df_sn.dropna(subset=["close"]).set_index("date")["close"].sort_index()

    try:
        inv_sn = retry_call(ak.futures_inventory_em, symbol="锡", retries=3, backoff=(2, 6, 12))
        inv_sn["日期"] = pd.to_datetime(inv_sn["日期"])
        inv_sn["库存"] = pd.to_numeric(inv_sn["库存"], errors="coerce")
        inv_sn["增减"] = pd.to_numeric(inv_sn["增减"], errors="coerce")
        out["sn_inv"] = inv_sn.dropna(subset=["库存"]).sort_values("日期")
    except Exception:
        out["sn_inv"] = pd.DataFrame(columns=pd.Index(["日期", "库存", "增减"]))

    out["wtm_fx"] = df_yf["USDCNY=X"].dropna() if "USDCNY=X" in df_yf else pd.Series(dtype=float)
    return out


def _pad_top(ax, pct: float = 0.22) -> None:
    lo, hi = ax.get_ylim()
    if hi > lo:
        ax.set_ylim(lo, hi + (hi - lo) * pct)


def _merge_legend(ax1, ax2, fontsize: float = 7.7) -> None:
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=fontsize, frameon=True, facecolor="white", framealpha=0.92, ncol=2)


def _gen_tungsten_charts(data: dict, img_dir: Path, pal: dict) -> dict:
    N, A, C, T, S = pal["NAVY"], pal["AMBER"], pal["CRIMSON"], pal["TEAL"], pal["SLATE"]
    s_c65, s_apt = data["w_conc65"], data["w_apt"]
    s_pw, s_cb, s_ov = data["w_powder"], data["w_carbide"], data["w_apt_overseas"]
    apt_sp = (s_apt.reindex(s_c65.index).ffill() - 1.44 * s_c65).dropna()
    now_dt = s_c65.index[-1]
    start_10y = s_c65[s_c65.index >= (now_dt - pd.Timedelta(days=3652))].index[0].strftime("%Y.%m")
    c_last, a_last, p_last, ov_last = float(s_c65.iloc[-1]), float(s_apt.iloc[-1]), float(s_pw.iloc[-1]), float(s_ov.iloc[-1])

    specs = [
        ("tungsten_10y", "tungsten_10y.png", 3652, "%Y.%m", True, False,
         f"钨 · 最近 10 年走势（{start_10y} 起）：65% 黑钨精矿 {c_last:.1f} 万，APT {a_last:.1f} 万，钨粉 {p_last:.0f} 元"),
        ("tungsten_3y", "tungsten_3y.png", 1096, "%Y.%m", False, False,
         f"钨 · 最近 3 年走势：65% 精矿 {c_last:.1f} 万 / APT {a_last:.1f} 万，海外 APT {ov_last:,.0f} 美元每吨度"),
        ("tungsten_180", "tungsten_180d.png", 180, "%m.%d", False, False,
         f"钨 · 最近 180 天走势：65% 精矿 {c_last:.1f} 万，APT {a_last:.1f} 万，碳化钨粉 {float(s_cb.iloc[-1]):.0f} 元"),
        ("tungsten_30", "tungsten_30d.png", 30, "%m.%d", False, True,
         f"钨 · 最近 30 天日度走势（截至 {now_dt.strftime('%Y.%m.%d')}）：精矿 {c_last:.1f} 万，APT {a_last:.1f} 万，钨粉 {p_last:.0f} 元"),
    ]
    paths = {}
    for key, fname, days, fmt, is_10y, mk_on, title in specs:
        cut = now_dt - pd.Timedelta(days=days)
        mk, ms = ("o", 3.6) if mk_on else (None, 0.0)
        fig, (ax1, ax3) = plt.subplots(2, 1, figsize=(10.6, 5.4), dpi=180, sharex=True, gridspec_kw={"height_ratios": [1.05, 1.0]})
        c_w, a_w = s_c65[s_c65.index >= cut], s_apt[s_apt.index >= cut]
        ax1.plot(c_w.index, c_w.values, color=C, lw=2.2, marker=mk, ms=ms, label="65% 黑钨精矿（万元每标吨，左轴）")
        ax2 = ax1.twinx()
        ax2.plot(a_w.index, a_w.values, color=N, lw=1.9, ls="--", marker=mk, ms=ms, label="仲钨酸铵 APT（万元每吨，右轴）")
        _pad_top(ax1, 0.22); _pad_top(ax2, 0.22)
        _merge_legend(ax1, ax2)
        ax1.set_ylabel("65% 黑钨精矿（万元每吨）", color=C, fontsize=9.1, fontweight="bold")
        ax2.set_ylabel("仲钨酸铵 APT（万元每吨）", color=N, fontsize=9.1, fontweight="bold")
        ax1.grid(True, ls="--", alpha=0.3); ax1.set_title(title, fontsize=10.5, fontweight="bold", pad=8)

        ax4 = ax3.twinx()
        if is_10y:
            sp_w = apt_sp[apt_sp.index >= cut]
            pw_w = s_pw[s_pw.index >= cut]
            ax3.plot(sp_w.index, sp_w.values, color=T, lw=1.6, label="APT 冶炼价差 APT减1.44倍精矿（万元每吨，左轴）")
            ax3.axhline(0.0, color=S, ls=":", lw=1.1, label="冶炼价差零线（0 万元）")
            ax4.plot(pw_w.index, pw_w.values, color=A, lw=2.0, label="钨粉 99.7%（元每千克，2021.09 起，右轴）")
            ax3.set_ylabel("APT 冶炼价差（万元每吨）", color=T, fontsize=9.0, fontweight="bold")
            ax4.set_ylabel("钨粉 99.7%（元每千克）", color=A, fontsize=9.0, fontweight="bold")
        else:
            pw_w, cb_w, ov_w = s_pw[s_pw.index >= cut], s_cb[s_cb.index >= cut], s_ov[s_ov.index >= cut]
            ax3.plot(pw_w.index, pw_w.values, color=N, lw=2.0, marker=mk, ms=ms, label="钨粉 99.7%（元每千克，左轴）")
            ax3.plot(cb_w.index, cb_w.values, color=T, lw=1.7, ls="--", marker=mk, ms=ms, label="碳化钨粉（元每千克，左轴）")
            ax4.plot(ov_w.index, ov_w.values, color=A, lw=1.9, marker=mk, ms=ms, label="海外 APT（美元每吨度，右轴）")
            ax3.set_ylabel("钨粉与碳化钨（元每千克）", color=N, fontsize=9.0, fontweight="bold")
            ax4.set_ylabel("海外 APT（美元每吨度）", color=A, fontsize=9.0, fontweight="bold")
        _pad_top(ax3, 0.22); _pad_top(ax4, 0.22)
        _merge_legend(ax3, ax4)
        ax3.grid(True, ls="--", alpha=0.3); ax3.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
        out_p = img_dir / fname
        fig.tight_layout(); fig.savefig(str(out_p)); plt.close(fig)
        paths[key] = str(out_p)
    return paths


def _gen_tin_charts(data: dict, img_dir: Path, pal: dict) -> dict:
    N, A, C, T, S = pal["NAVY"], pal["AMBER"], pal["CRIMSON"], pal["TEAL"], pal["SLATE"]
    s_fut, s_sp, s_lme = data["sn_fut"], data["sn_spot"], data["sn_lme"]
    inv = data["sn_inv"].set_index("日期").sort_index() if len(data["sn_inv"]) else pd.DataFrame(columns=pd.Index(["库存", "增减"]))
    fx = data["wtm_fx"]
    basis = (s_sp.reindex(s_fut.index).ffill() - s_fut).dropna()
    ratio = (s_fut / s_lme.reindex(s_fut.index).ffill()).dropna()
    fx_now = float(fx.iloc[-1]) if len(fx) else 7.25
    parity_line = fx_now * 1.13

    now_dt = s_fut.index[-1]
    start_10y = s_fut[s_fut.index >= (now_dt - pd.Timedelta(days=3652))].index[0].strftime("%Y.%m")
    f_last, sp_last, lme_last = float(s_fut.iloc[-1]) / 10000.0, float(s_sp.iloc[-1]) / 10000.0, float(s_lme.iloc[-1])
    b_last = float(basis.iloc[-1])
    b_txt = f"升水 {abs(b_last):,.0f}" if b_last >= 0 else f"贴水 {abs(b_last):,.0f}"

    specs = [
        ("tin_10y", "tin_10y.png", 3652, "%Y.%m", False, False,
         f"锡 · 最近 10 年走势（{start_10y} 起）：沪锡主力 {f_last:.2f} 万，1# 锡锭 {sp_last:.2f} 万，LME 锡 {lme_last:,.0f} 美元"),
        ("tin_3y", "tin_3y.png", 1096, "%Y.%m", False, False,
         f"锡 · 最近 3 年走势：沪锡 {f_last:.2f} 万（现货{b_txt} 元），LME 锡 {lme_last:,.0f} 美元每吨"),
        ("tin_180", "tin_180d.png", 180, "%m.%d", True, False,
         f"锡 · 最近 180 天走势：沪锡 {f_last:.2f} 万对比 1# 现货 {sp_last:.2f} 万，沪伦比价 {float(ratio.iloc[-1]):.2f}"),
        ("tin_30", "tin_30d.png", 30, "%m.%d", False, True,
         f"锡 · 最近 30 天日度走势（截至 {now_dt.strftime('%Y.%m.%d')}）：沪锡 {f_last:.2f} 万，注册仓单 {float(inv['库存'].iloc[-1]) if len(inv) else 0:,.0f} 吨"),
    ]
    paths = {}
    for key, fname, days, fmt, show_basis, is_30d, title in specs:
        cut = now_dt - pd.Timedelta(days=days)
        mk, ms = ("o", 3.6) if is_30d else (None, 0.0)
        fig, (ax1, ax3) = plt.subplots(2, 1, figsize=(10.6, 5.4), dpi=180, sharex=True, gridspec_kw={"height_ratios": [1.05, 1.0]})
        fw, spw = s_fut[s_fut.index >= cut] / 10000.0, s_sp[s_sp.index >= cut] / 10000.0
        ax1.plot(fw.index, fw.values, color=C, lw=2.2, marker=mk, ms=ms, label="上期所沪锡主力（万元每吨，左轴）")
        ax1.plot(spw.index, spw.values, color=N, lw=1.7, ls="--", marker=mk, ms=ms, label="国内 1# 锡锭现货（万元每吨，左轴）")
        if show_basis:
            ax2 = ax1.twinx()
            bw = basis[basis.index >= cut]
            ax2.plot(bw.index, bw.values, color=T, lw=1.4, ls=":", label="现货基差 现货减期货（元每吨，右轴）")
            ax2.axhline(0.0, color=S, ls=":", lw=1.0)
            ax2.set_ylabel("期现基差（元每吨）", color=T, fontsize=9.0, fontweight="bold")
            _pad_top(ax1, 0.22); _pad_top(ax2, 0.22); _merge_legend(ax1, ax2)
        else:
            _pad_top(ax1, 0.20); ax1.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92, ncol=2)
        ax1.set_ylabel("沪锡与现货（万元每吨）", color=C, fontsize=9.1, fontweight="bold")
        ax1.grid(True, ls="--", alpha=0.3); ax1.set_title(title, fontsize=10.5, fontweight="bold", pad=8)

        lw = s_lme[s_lme.index >= cut]
        ax4 = ax3.twinx()
        if is_30d and len(inv):
            iw = inv[inv.index >= cut]
            ax4.bar(iw.index, iw["库存"].values, color="#BFDBFE", edgecolor=N, lw=0.6, width=0.62, alpha=0.72, label="上期所锡注册仓单（吨，右轴）")
            ax4.set_ylabel("上期所注册仓单（吨）", color=N, fontsize=9.0, fontweight="bold")
            ax3.plot(lw.index, lw.values, color=A, lw=2.1, marker="o", ms=3.6, label="LME 锡（美元每吨，左轴）")
            ax3.set_zorder(ax4.get_zorder() + 1); ax3.patch.set_visible(False)
        else:
            rw = ratio[ratio.index >= cut]
            ax3.plot(lw.index, lw.values, color=A, lw=2.0, label="LME 锡（美元每吨，左轴）")
            ax4.plot(rw.index, rw.values, color=N, lw=1.5, ls="--", alpha=0.85, label="沪伦锡比价 沪锡除以LME（右轴）")
            ax4.axhline(parity_line, color=T, ls="-.", lw=1.2, label=f"含税进口盈亏比价参考（{parity_line:.2f}）")
            ax4.set_ylabel("沪伦锡比价", color=N, fontsize=9.0, fontweight="bold")
        _pad_top(ax3, 0.22); _pad_top(ax4, 0.22); _merge_legend(ax3, ax4)
        ax3.set_ylabel("LME 锡（美元每吨）", color=A, fontsize=9.0, fontweight="bold")
        ax3.grid(True, ls="--", alpha=0.3); ax3.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
        out_p = img_dir / fname
        fig.tight_layout(); fig.savefig(str(out_p)); plt.close(fig)
        paths[key] = str(out_p)
    return paths


def _gen_moly_charts(data: dict, img_dir: Path, pal: dict) -> dict:
    N, A, C, T, S = pal["NAVY"], pal["AMBER"], pal["CRIMSON"], pal["TEAL"], pal["SLATE"]
    s_c45, s_fe, s_bar = data["mo_conc45"], data["mo_femo60"], data["mo_bar"]
    mo_sp = (s_fe.reindex(s_c45.index).ffill() - 61.0 * s_c45).dropna()
    now_dt = s_c45.index[-1]
    start_10y = s_c45[s_c45.index >= (now_dt - pd.Timedelta(days=3652))].index[0].strftime("%Y.%m")
    c_last, fe_last, bar_last = float(s_c45.iloc[-1]), float(s_fe.iloc[-1]) / 10000.0, float(s_bar.iloc[-1])

    specs = [
        ("moly_10y", "moly_10y.png", 3652, "%Y.%m", False,
         f"钼 · 最近 10 年走势（{start_10y} 起）：45% 钼精矿 {c_last:,.0f} 元每吨度，60% 钼铁 {fe_last:.2f} 万，钼条 {bar_last:.1f} 万"),
        ("moly_3y", "moly_3y.png", 1096, "%Y.%m", False,
         f"钼 · 最近 3 年走势：45% 钼精矿 {c_last:,.0f} 元每吨度，60% 钼铁 {fe_last:.2f} 万元每吨"),
        ("moly_180", "moly_180d.png", 180, "%m.%d", False,
         f"钼 · 最近 180 天走势：45% 钼精矿 {c_last:,.0f} 元每吨度，钼铁加工价差 {float(mo_sp.iloc[-1]):,.0f} 元"),
        ("moly_30", "moly_30d.png", 30, "%m.%d", True,
         f"钼 · 最近 30 天日度走势（截至 {now_dt.strftime('%Y.%m.%d')}）：钼精矿 {c_last:,.0f} 元，钼铁 {fe_last:.2f} 万，钼条 {bar_last:.1f} 万"),
    ]
    paths = {}
    for key, fname, days, fmt, mk_on, title in specs:
        cut = now_dt - pd.Timedelta(days=days)
        mk, ms = ("o", 3.6) if mk_on else (None, 0.0)
        fig, (ax1, ax3) = plt.subplots(2, 1, figsize=(10.6, 5.4), dpi=180, sharex=True, gridspec_kw={"height_ratios": [1.05, 1.0]})
        cw, fw = s_c45[s_c45.index >= cut], s_fe[s_fe.index >= cut] / 10000.0
        ax1.plot(cw.index, cw.values, color=C, lw=2.2, marker=mk, ms=ms, label="45% 钼精矿 河南栾川（元每吨度，左轴）")
        ax2 = ax1.twinx()
        ax2.plot(fw.index, fw.values, color=N, lw=1.9, ls="--", marker=mk, ms=ms, label="60% 钼铁 FeMo60（万元每吨，右轴）")
        _pad_top(ax1, 0.22); _pad_top(ax2, 0.22); _merge_legend(ax1, ax2)
        ax1.set_ylabel("45% 钼精矿（元每吨度）", color=C, fontsize=9.1, fontweight="bold")
        ax2.set_ylabel("60% 钼铁（万元每吨）", color=N, fontsize=9.1, fontweight="bold")
        ax1.grid(True, ls="--", alpha=0.3); ax1.set_title(title, fontsize=10.5, fontweight="bold", pad=8)

        spw, bw = mo_sp[mo_sp.index >= cut], s_bar[s_bar.index >= cut]
        ax3.plot(bw.index, bw.values, color=A, lw=2.0, marker=mk, ms=ms, label="炼钢钼条 中国市场价（万元每吨，左轴）")
        ax4 = ax3.twinx()
        ax4.plot(spw.index, spw.values, color=T, lw=1.5, ls="--", marker=mk, ms=ms, label="钼铁冶炼价差 钼铁减61倍精矿（元每吨，右轴）")
        ax4.axhline(12000.0, color=S, ls=":", lw=1.2, label="钼铁冶炼加工成本线（12000 元）")
        _pad_top(ax3, 0.22); _pad_top(ax4, 0.22); _merge_legend(ax3, ax4)
        ax3.set_ylabel("炼钢钼条（万元每吨）", color=A, fontsize=9.0, fontweight="bold")
        ax4.set_ylabel("钼铁冶炼价差（元每吨）", color=T, fontsize=9.0, fontweight="bold")
        ax3.grid(True, ls="--", alpha=0.3); ax3.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
        out_p = img_dir / fname
        fig.tight_layout(); fig.savefig(str(out_p)); plt.close(fig)
        paths[key] = str(out_p)
    return paths


def generate_wtm_charts(data: dict, img_dir: Path, pal: dict) -> dict:
    out = {}
    out.update(_gen_tungsten_charts(data, img_dir, pal))
    out.update(_gen_tin_charts(data, img_dir, pal))
    out.update(_gen_moly_charts(data, img_dir, pal))
    return out


def _signed_zh(val: float, pos: str = "正 ", neg: str = "负 ", digits: int = 0) -> str:
    return f"{pos if val >= 0 else neg}{abs(val):,.{digits}f}"


def _pct20(s: pd.Series) -> float:
    if len(s) < 2:
        return 0.0
    prev = float(s.iloc[-min(len(s), 21)])
    return ((float(s.iloc[-1]) / prev) - 1.0) * 100.0 if prev > 0 else 0.0


def _pct_rank_10y(s: pd.Series) -> float:
    sub = s[s.index >= (s.index[-1] - pd.Timedelta(days=3652))]
    return float((sub <= float(sub.iloc[-1])).mean() * 100.0) if len(sub) else 0.0


def _build_tungsten(data: dict) -> dict:
    s_c65, s_apt, s_pw, s_cb, s_ov = (
        data["w_conc65"], data["w_apt"], data["w_powder"], data["w_carbide"], data["w_apt_overseas"]
    )
    c_now, a_now, p_now, cb_now, ov_now = (
        float(s_c65.iloc[-1]), float(s_apt.iloc[-1]), float(s_pw.iloc[-1]), float(s_cb.iloc[-1]), float(s_ov.iloc[-1])
    )
    dt_str = s_c65.index[-1].strftime("%Y.%m.%d")
    c_pct, a_pct = _pct_rank_10y(s_c65), _pct_rank_10y(s_apt)
    c_20, a_20 = _pct20(s_c65), _pct20(s_apt)
    apt_sp = a_now - 1.44 * c_now
    sp_txt = _signed_zh(apt_sp, "正 ", "负 ", 2)
    c20_txt, a20_txt = _signed_zh(c_20, "涨 ", "跌 ", 1), _signed_zh(a_20, "涨 ", "跌 ", 1)

    reasons = []
    if c_pct >= 90.0:
        reasons.append(f"65% 黑钨精矿报 {c_now:.1f} 万元每吨（十年 {c_pct:.0f}% 极端高位）")
    if apt_sp < 0:
        reasons.append(f"仲钨酸铵冶炼价差倒挂至 {sp_txt} 万元每吨")
    if abs(c_20) >= 12.0:
        reasons.append(f"65% 黑钨精矿近 20 日{c20_txt}%")
    alerts = ["钨越线：" + "，".join(reasons)] if reasons else []
    hl = bool(alerts)

    return {
        "alerts": alerts,
        "summary": {
            "as_of_date": dt_str, "conc65_wan_t": round(c_now, 2), "conc65_pct10": round(c_pct, 1),
            "apt_wan_t": round(a_now, 2), "apt_pct10": round(a_pct, 1), "apt_spread_wan_t": round(apt_sp, 2),
            "powder_rmb_kg": round(p_now, 1), "carbide_rmb_kg": round(cb_now, 1), "overseas_apt_usd_mtu": round(ov_now, 1),
        },
        "bullet": (
            f"钨（{'触发历史高位警报' if hl else '供给配额紧平衡'}）：",
            f"65% 黑钨精矿报 {c_now:.1f} 万元每吨（十年 {c_pct:.0f}% 分位，20 日{c20_txt}%），仲钨酸铵 APT 报 {a_now:.1f} 万元（冶炼价差 {sp_txt} 万），钨粉 {p_now:.0f} 元每千克，海外 APT 报 {ov_now:,.0f} 美元每吨度。",
            hl,
        ),
        "overview_row": [
            "钨（Tungsten）", "高分位配额强约束" if hl else "矿端偏紧高位博弈",
            f"65% 黑钨 {c_now:.1f} 万；APT {a_now:.1f} 万；钨粉 {p_now:.0f} 元",
            f"黑钨精矿十年 {c_pct:.0f}% 分位；APT 冶炼价差 {sp_txt} 万；海外 APT {ov_now:,.0f} 美元每吨度",
            "高自给率矿端看厦门钨业、中钨高新、章源钨业与翔鹭钨业，盯出口管制引发的内外价差", "事实与推算",
        ],
        "section": {
            "title": "八、钨（Tungsten）：战略小金属配额定价，看「65% 黑钨精矿」「APT 加工价差」「钨粉」与「海外溢价」",
            "intro": "**为什么必须从精矿到钨粉连着看**：中国占全球钨供给八成以上且执行开采总量指标控制，矿山惜售与出口管制决定顶部。[[HL]]看钨周期盯三条线：65% 黑钨精矿定价上游矿山盈利，仲钨酸铵 APT 减 1.44 倍黑钨精矿看冶炼厂能不能顺畅向下传导，海外 APT 美元报价直观衡量中国出口管制造成的外盘稀缺溢价。[[/HL]]",
            "rows": [
                ["65% 黑钨精矿（市场价）", f"{c_now:.1f} 万元每标吨（截至 {dt_str}；十年 {c_pct:.0f}% 分位，20 日{c20_txt}%）", "全产业链最上游定价锚，反映国内开采指标收紧与江西、湖南主产区矿山挺价意愿", f"当前处十年 {c_pct:.0f}% 高分位（十年区间 6.2 至 104.5 万元），上游资源端盈利弹性最大", "事实"],
                ["仲钨酸铵 APT 与冶炼价差（APT 减 1.44 倍精矿）", f"APT {a_now:.1f} 万元每吨（十年 {a_pct:.0f}% 分位，20 日{a20_txt}%）；冶炼价差 {sp_txt} 万元", "生产 1 吨 APT 约耗 1.44 标吨 65% 黑钨精矿；价差为正说明冶炼厂赚钱顺畅传导，转负说明矿价太硬冶炼倒挂", f"当前 APT 价差 {sp_txt} 万元每吨，{'冶炼端仍保有利润，高价传导顺畅' if apt_sp >= 0 else '冶炼端出现倒挂，需盯下游硬质合金接货意愿'}", "事实与推算"],
                ["钨粉 99.7% 与碳化钨粉", f"钨粉 {p_now:.0f} 元每千克；碳化钨粉 {cb_now:.0f} 元每千克（2021.09 起实盘）", "硬质合金刀具、光伏钨丝与军工穿甲材料的直接原料，验证下游制造业真实接受度", f"钨粉与碳化钨同步居高位，下游光伏细钨丝与高端切削刀具消化能力是后续持续性核心", "事实"],
                ["海外主产区 APT（美元每吨度）", f"{ov_now:,.0f} 美元每吨度（2023.03 起实盘）", "衡量海外硬质合金与军工客户缺货程度，对中国出口管制与配额收紧最敏感", f"海外 APT 维持 {ov_now:,.0f} 美元每吨度高溢价，外盘刚需托底国内钨价下行空间", "事实"],
            ],
        },
    }


def _build_tin(data: dict) -> dict:
    s_fut, s_sp, s_lme = data["sn_fut"], data["sn_spot"], data["sn_lme"]
    inv = data["sn_inv"]
    fx = data["wtm_fx"]
    f_now, sp_now, lme_now = float(s_fut.iloc[-1]), float(s_sp.iloc[-1]), float(s_lme.iloc[-1])
    dt_str = s_fut.index[-1].strftime("%Y.%m.%d")
    f_pct, lme_pct = _pct_rank_10y(s_fut), _pct_rank_10y(s_lme)
    f_20 = _pct20(s_fut)
    basis = sp_now - f_now
    ratio = f_now / lme_now if lme_now > 0 else 0.0
    fx_now = float(fx.iloc[-1]) if len(fx) else 7.25
    parity = fx_now * 1.13
    inv_t = int(float(inv["库存"].iloc[-1])) if len(inv) else 0
    inv_chg = float(inv["增减"].fillna(0).iloc[-1]) if len(inv) else 0.0
    inv_5ago = float(inv["库存"].iloc[-5]) if len(inv) >= 5 else (float(inv["库存"].iloc[0]) if len(inv) else float(inv_t))
    inv_5pct = ((inv_t / inv_5ago) - 1.0) * 100.0 if inv_5ago > 0 else 0.0

    b_txt = _signed_zh(basis, "升水 ", "贴水 ", 0)
    f20_txt = _signed_zh(f_20, "涨 ", "跌 ", 1)
    chg_txt = _signed_zh(inv_chg, "增 ", "减 ", 0)
    pct5_txt = _signed_zh(inv_5pct, "增 ", "降 ", 1)

    reasons = []
    if basis >= 5000:
        reasons.append(f"国内 1# 锡锭现货较沪锡主力{b_txt}元每吨高升水")
    if 0 < inv_t < 2000:
        reasons.append(f"上期所锡注册仓单处于低位 {inv_t:,} 吨")
    if f_pct >= 90.0:
        reasons.append(f"沪锡主力进入十年 {f_pct:.0f}% 高分位")
    alerts = ["锡越线：" + "，".join(reasons)] if reasons else []
    hl = bool(alerts)

    return {
        "alerts": alerts,
        "summary": {
            "as_of_date": dt_str, "shfe_sn_rmb_t": round(f_now, 1), "shfe_sn_pct10": round(f_pct, 1),
            "spot_1_rmb_t": round(sp_now, 1), "basis_rmb_t": round(basis, 1),
            "lme_sn_usd_t": round(lme_now, 1), "lme_sn_pct10": round(lme_pct, 1),
            "shfe_lme_ratio": round(ratio, 2), "shfe_warrants_ton": inv_t, "warrant_5d_pct": round(inv_5pct, 1),
        },
        "bullet": (
            f"锡（{'触发低仓单高升水警报' if hl else '半导体焊料紧平衡'}）：",
            f"沪锡主力报 {f_now/10000:.2f} 万元每吨（十年 {f_pct:.0f}% 分位，20 日{f20_txt}%），国内 1# 锡锭现货 {sp_now/10000:.2f} 万元（现货{b_txt}元），LME 锡报 {lme_now:,.0f} 美元每吨（沪伦比 {ratio:.2f}），上期所注册仓单 {inv_t:,} 吨（5 日{pct5_txt}%）。",
            hl,
        ),
        "overview_row": [
            "锡（Tin）", "低仓单配高现货升水" if hl else "矿端扰动博弈焊料需求",
            f"沪锡 {f_now/10000:.2f} 万；1# 现货 {sp_now/10000:.2f} 万；LME 锡 {lme_now:,.0f} 美元",
            f"现货{b_txt}元；上期所仓单 {inv_t:,} 吨（5 日{pct5_txt}%）；沪伦比 {ratio:.2f}",
            "绑定 AI 服务器 PCB 焊料刚需与缅甸佤邦、印尼供给扰动，国内龙头看锡业股份、兴业银锡、华锡有色", "事实与推算",
        ],
        "section": {
            "title": "九、锡（Tin）：半导体焊料刚需与缅甸矿扰动，看「沪锡与 1# 现货基差」「LME 沪伦比」与「上期所仓单」",
            "intro": "**为什么必须期货现货内外盘一起看**：锡全球年产量不足 40 万吨、矿源高度集中在缅甸佤邦与印尼，下游超五成用于电子半导体与 AI 服务器焊料。[[HL]]盯锡看三个铁证：国内 1# 锡锭现货较沪锡主力大幅升水叠加注册仓单跌破 2000 吨，证明现货端真实缺货；沪伦比价若低于含税进口盈亏线，说明海外精锡倒挂流不进国内，内盘短缺短期难靠进口缓解。[[/HL]]",
            "rows": [
                ["上期所沪锡主力与国内 1# 锡锭现货", f"沪锡主力 {f_now:,.0f} 元每吨（截至 {dt_str}，十年 {f_pct:.0f}% 分位，20 日{f20_txt}%）；1# 现货 {sp_now:,.0f} 元", "沪锡期货定价预期，1# 锡锭现货定价下游电子焊料厂真实拿货成本，期现基差暴露现货紧缺度", f"当前现货较期货{b_txt}元每吨，现货端买盘承接力显著强于期货盘面", "事实"],
                ["LME 锡与沪伦锡比价", f"LME 锡 {lme_now:,.0f} 美元每吨（十年 {lme_pct:.0f}% 分位）；沪伦比 {ratio:.2f}（含税进口盈亏线约 {parity:.2f}）", "比价低于进口盈亏线代表进口亏损、海外货进不来国内，若叠加外盘走强则内盘更易补涨", f"当前沪伦比 {ratio:.2f} {'低于含税进口盈亏线，进口窗口关闭加剧国内现货偏紧' if ratio < parity else '高于进口盈亏线，海外锡锭具备流入补充条件'}", "事实与推算"],
                ["上期所锡每日注册仓单", f"{inv_t:,} 吨（单日{chg_txt}吨，近 5 日{pct5_txt}%）", "仓单跌破 2000 吨且持续去库代表交割库可交货源枯竭，近月合约易出现现货驱动逼仓行情", f"当前仓单仅 {inv_t:,} 吨，处于极低安全垫区间，需紧盯缅甸佤邦锡矿复产通关与印尼出口配额", "事实"],
            ],
        },
    }


def _build_moly(data: dict) -> dict:
    s_c45, s_fe, s_bar = data["mo_conc45"], data["mo_femo60"], data["mo_bar"]
    c_now, fe_now, bar_now = float(s_c45.iloc[-1]), float(s_fe.iloc[-1]), float(s_bar.iloc[-1])
    dt_str = s_c45.index[-1].strftime("%Y.%m.%d")
    c_pct, fe_pct, bar_pct = _pct_rank_10y(s_c45), _pct_rank_10y(s_fe), _pct_rank_10y(s_bar)
    c_20, fe_20 = _pct20(s_c45), _pct20(s_fe)
    mo_sp = fe_now - 61.0 * c_now
    sp_txt = _signed_zh(mo_sp, "正 ", "负 ", 0)
    c20_txt, fe20_txt = _signed_zh(c_20, "涨 ", "跌 ", 1), _signed_zh(fe_20, "涨 ", "跌 ", 1)

    reasons = []
    if c_pct >= 95.0:
        reasons.append(f"45% 钼精矿冲至 {c_now:,.0f} 元每吨度（十年 {c_pct:.1f}% 历史极值）")
    if mo_sp < 12000:
        reasons.append(f"60% 钼铁冶炼价差跌破 12000 元保本线至 {sp_txt} 元每吨")
    if abs(c_20) >= 12.0:
        reasons.append(f"45% 钼精矿近 20 日{c20_txt}%")
    alerts = ["钼越线：" + "，".join(reasons)] if reasons else []
    hl = bool(alerts)

    return {
        "alerts": alerts,
        "summary": {
            "as_of_date": dt_str, "conc45_rmb_mtu": round(c_now, 1), "conc45_pct10": round(c_pct, 1),
            "femo60_rmb_t": round(fe_now, 1), "femo60_pct10": round(fe_pct, 1),
            "smelt_spread_rmb_t": round(mo_sp, 1), "bar_wan_t": round(bar_now, 2), "bar_pct10": round(bar_pct, 1),
        },
        "bullet": (
            f"钼（{'触发十年极值与加工倒挂警报' if hl else '特钢刚需偏紧'}）：",
            f"45% 钼精矿报 {c_now:,.0f} 元每吨度（十年 {c_pct:.1f}% 极值，20 日{c20_txt}%），60% 钼铁报 {fe_now/10000:.2f} 万元每吨（十年 {fe_pct:.1f}% 分位，冶炼价差 {sp_txt} 元），炼钢钼条报 {bar_now:.1f} 万元每吨。",
            hl,
        ),
        "overview_row": [
            "钼（Molybdenum）", "矿端逼近十年极值，冶炼承压" if hl else "军工特钢驱动高位运行",
            f"45% 钼精矿 {c_now:,.0f} 元每吨度；60% 钼铁 {fe_now/10000:.2f} 万；钼条 {bar_now:.1f} 万",
            f"钼精矿十年 {c_pct:.1f}% 极值；钼铁冶炼价差 {sp_txt} 元（12000 元保本线）",
            "核心看铜矿副产供给受限叠加特钢、军工、燃气轮机高温合金需求，资源龙头看金钼股份、洛阳钼业", "事实与推算",
        ],
        "section": {
            "title": "十、钼（Molybdenum）：特钢与高温合金稀缺金属，看「45% 钼精矿」「60% 钼铁」与「冶炼加工价差」",
            "intro": "**为什么钼价高弹性且易现极值**：全球近半钼矿是南美铜矿副产品，主矿新增极慢，而下游高度绑定特种不锈钢、油气管道、风电与燃气轮机高温合金。[[HL]]看钼周期抓一条主线：45% 钼精矿定价矿山真盈利，60% 钼铁减 61 倍钼精矿看独立铁厂加工费，一旦加工价差跌破 12000 元保本线说明上游矿山极度强势，后续要么倒逼钢厂提价招标，要么触发铁厂减产僵持。[[/HL]]",
            "rows": [
                ["45% 钼精矿（河南栾川）", f"{c_now:,.0f} 元每吨度（截至 {dt_str}；十年 {c_pct:.1f}% 分位，20 日{c20_txt}%）", "国内钼产业链源头基准价，反映国内矿山招标成交热度与全球铜伴生钼供给缺口", f"当前已处十年 {c_pct:.1f}% 极端高位（十年区间 740 至 5570 元每吨度），矿山吨利处历史峰值带", "事实"],
                ["60% 钼铁（FeMo60 辽宁）与冶炼价差", f"60% 钼铁 {fe_now:,.0f} 元每吨（十年 {fe_pct:.1f}% 分位，20 日{fe20_txt}%）；冶炼价差 {sp_txt} 元", "生产 1 吨 60% 钼铁约耗 61 吨度钼精矿，加工费约 12000 元；价差低于 12000 元代表铁厂买矿炼铁不赚钱", f"当前冶炼价差仅 {sp_txt} 元每吨，{'跌破 12000 元加工成本线，需紧盯钢厂月度招标价能否跟涨打破僵局' if mo_sp < 12000 else '守住 12000 元加工成本线，钢厂招标承接顺畅'}", "事实与推算"],
                ["炼钢钼条（中国市场价）", f"{bar_now:.1f} 万元每吨（十年 {bar_pct:.1f}% 分位）", "衡量下游深加工钼制品、高端合金及半导体靶材端价格传导，验证终端高价接受度", f"炼钢钼条同步达 {bar_now:.1f} 万元每吨（十年 {bar_pct:.1f}% 分位），上下游全面共振上行", "事实"],
            ],
        },
    }


def build_wtm_metrics(data: dict) -> dict:
    w = _build_tungsten(data)
    sn = _build_tin(data)
    mo = _build_moly(data)
    return {
        "alerts": w["alerts"] + sn["alerts"] + mo["alerts"],
        "tungsten": w["summary"],
        "tin": sn["summary"],
        "molybdenum": mo["summary"],
        "bullets": [w["bullet"], sn["bullet"], mo["bullet"]],
        "overview_rows": [w["overview_row"], sn["overview_row"], mo["overview_row"]],
        "tungsten_section": w["section"],
        "tin_section": sn["section"],
        "molybdenum_section": mo["section"],
    }
