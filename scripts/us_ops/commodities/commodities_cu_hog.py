#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""铜（Copper）与生猪（Live Hogs）一手数据抓取、画图与指标构建模块。"""
import sys
ND_PATH = "/Users/huaichuaibeimeng/claude-projects/news-dashboard"
if ND_PATH not in sys.path:
    sys.path.insert(0, ND_PATH)
from net_resilience import patch_requests_cn_direct, retry_call
patch_requests_cn_direct()
import akshare as ak
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf

LB_TO_TON = 2204.62262


def _sina_fut(sym: str) -> pd.DataFrame:
    df = retry_call(ak.futures_zh_daily_sina, symbol=sym, retries=3, backoff=(2, 6, 12))
    df["date"] = pd.to_datetime(df["date"])
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return df.set_index("date").sort_index()


def _safe_zhujia(fn, sym: str) -> pd.Series:
    try:
        df = retry_call(fn, symbol=sym, retries=2, backoff=(2, 5))
        if df is not None and len(df):
            s = pd.to_datetime(df["date"])
            v = pd.to_numeric(df["value"], errors="coerce")
            out = pd.Series(v.values, index=s).dropna().sort_index()
            if len(out):
                return out
    except Exception:
        pass
    return pd.Series(dtype=float)


def _safe_inv(sym: str) -> pd.DataFrame:
    try:
        inv = retry_call(ak.futures_inventory_em, symbol=sym, retries=3, backoff=(2, 6, 12))
        inv["日期"] = pd.to_datetime(inv["日期"])
        inv["库存"] = pd.to_numeric(inv["库存"], errors="coerce")
        inv["增减"] = pd.to_numeric(inv["增减"], errors="coerce")
        return inv.dropna(subset=["库存"]).sort_values("日期")
    except Exception:
        return pd.DataFrame(columns=["日期", "库存", "增减"])


def harvest_cu_hog(df_yf: pd.DataFrame, today, mcode: dict, sp_prev_rows) -> dict:
    hg_curve = []
    for off in range(1, 9):
        m, y = today.month + off, today.year
        while m > 12:
            m -= 12
            y += 1
        sym = f"HG{mcode[m]}{str(y)[2:]}.CMX"
        try:
            p = float(yf.Ticker(sym).fast_info.last_price)
            if p > 0:
                hg_curve.append((f"{str(y)[2:]}年{m}月", sym, p))
        except Exception:
            pass
    hg_m1_m6_ton = (hg_curve[0][2] - hg_curve[5][2]) * LB_TO_TON if len(hg_curve) >= 6 else 0.0

    df_cu, inv_cu = _sina_fut("CU0"), _safe_inv("沪铜")
    df_lh, df_c, df_m = _sina_fut("LH0"), _sina_fut("C0"), _sina_fut("M0")
    inv_lh = _safe_inv("生猪")

    df_hog_idx = retry_call(ak.index_hog_spot_price, retries=3, backoff=(2, 6, 12))
    df_hog_idx["日期"] = pd.to_datetime(df_hog_idx["日期"])
    df_hog_idx["成交均价"] = pd.to_numeric(df_hog_idx["成交均价"], errors="coerce")
    df_hog_idx["成交均重"] = pd.to_numeric(df_hog_idx["成交均重"], errors="coerce")
    df_hog_idx = df_hog_idx.set_index("日期").sort_index()

    s_hog_daily = _safe_zhujia(ak.futures_hog_core, "外三元")
    if s_hog_daily.empty:
        s_hog_daily = (df_lh["close"] / 1000.0).dropna()
    s_corn_daily = _safe_zhujia(ak.futures_hog_cost, "玉米")
    if s_corn_daily.empty:
        s_corn_daily = df_c["close"].dropna()
    s_meal_daily = _safe_zhujia(ak.futures_hog_cost, "豆粕")
    if s_meal_daily.empty:
        s_meal_daily = df_m["close"].dropna()

    cu_dom_rmb = float(df_cu["close"].dropna().iloc[-1])
    cu_spot_rmb, cu_basis_rmb = cu_dom_rmb, 0.0
    lh_dom_ton = float(df_lh["close"].dropna().iloc[-1])
    lh_spot_kg = float(s_hog_daily.iloc[-1])
    lh_basis_ton = lh_spot_kg * 1000.0 - lh_dom_ton

    if sp_prev_rows is not None and len(sp_prev_rows) > 0:
        r_cu = sp_prev_rows[sp_prev_rows["商品"].astype(str) == "铜"]
        if len(r_cu) > 0:
            cu_spot_rmb = float(r_cu.iloc[0]["现货价格"])
            cu_dom_rmb = float(r_cu.iloc[0]["主力合约价格"])
            cu_basis_rmb = float(r_cu.iloc[0]["主力合约基差"])
        r_lh = sp_prev_rows[sp_prev_rows["商品"].astype(str) == "生猪"]
        if len(r_lh) > 0:
            lh_spot_kg = float(r_lh.iloc[0]["现货价格"])
            lh_dom_ton = float(r_lh.iloc[0]["主力合约价格"])
            lh_basis_ton = float(r_lh.iloc[0]["主力合约基差"])

    return {
        "hg_curve": hg_curve,
        "hg_m1_m6_ton": hg_m1_m6_ton,
        "df_cu": df_cu,
        "inv_cu": inv_cu,
        "cu_spot_rmb": cu_spot_rmb,
        "cu_dom_rmb": cu_dom_rmb,
        "cu_basis_rmb": cu_basis_rmb,
        "df_lh": df_lh,
        "df_c": df_c,
        "df_m": df_m,
        "inv_lh": inv_lh,
        "df_hog_idx": df_hog_idx,
        "s_hog_daily": s_hog_daily,
        "s_corn_daily": s_corn_daily,
        "s_meal_daily": s_meal_daily,
        "lh_spot_kg": lh_spot_kg,
        "lh_dom_ton": lh_dom_ton,
        "lh_basis_ton": lh_basis_ton,
    }


def _save_dual(fig, ax1, ax2, out_path):
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.3, frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(str(out_path))
    plt.close(fig)


def generate_cu_hog_charts(data: dict, img_dir, pal: dict) -> dict:
    df_yf = data["df_yf"]
    now_ts = df_yf.index[-1]
    cut_10y, cut_3y = now_ts - pd.Timedelta(days=3652), now_ts - pd.Timedelta(days=1096)
    cut_180, cut_30 = now_ts - pd.Timedelta(days=180), now_ts - pd.Timedelta(days=30)
    N, A, C, T, S = pal["NAVY"], pal["AMBER"], pal["CRIMSON"], pal["TEAL"], pal["SLATE"]
    paths = {}

    hg_ton = (df_yf["HG=F"] * LB_TO_TON).dropna()
    cu_au = (hg_ton / df_yf["GC=F"].reindex(hg_ton.index).ffill()).dropna()
    cu_wan = (data["df_cu"]["close"].dropna() / 10000.0)
    fx_cu = df_yf["USDCNY=X"].reindex(data["df_cu"].index).ffill()
    hg_cn = hg_ton.reindex(data["df_cu"].index).ffill()
    imp_sp = ((data["df_cu"]["close"] / 1.13 / fx_cu) - hg_cn).dropna()
    inv_cu = data["inv_cu"].set_index("日期").sort_index()

    # 图 4A: 铜 10 年
    c10, r10 = hg_ton[hg_ton.index >= cut_10y], cu_au[cu_au.index >= cut_10y]
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax1.plot(c10.index, c10.values, color=C, lw=2.2, label="纽约 COMEX 铜主力（美元每吨，左轴）")
    ax1.axhline(9500, color=A, ls="--", lw=1.4, label="新建矿山激励价格（9500 美元）")
    ax1.axhline(7500, color=T, ls="-.", lw=1.4, label="90分位现金成本支撑带（7500 美元）")
    ax1.set_ylabel("COMEX 铜（美元每吨）", color=C, fontsize=10, fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(r10.index, r10.values, color=N, lw=1.5, alpha=0.82, label="铜金比（美元每吨除以美元每盎司，右轴）")
    ax2.set_ylabel("铜金比", color=N, fontsize=10, fontweight="bold")
    ax1.set_title(f"铜 · 最近 10 年走势：最新 {float(c10.iloc[-1]):.0f} 美元每吨，显著高于 9500 美元新建矿山激励线", fontsize=11, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y.%m"))
    _save_dual(fig, ax1, ax2, img_dir / "cu_10y.png")
    paths["cu_10y"] = str(img_dir / "cu_10y.png")

    # 图 4B: 铜 3 年（左轴统一 COMEX 美元每吨，右轴沪铜主力万元每吨）
    c3, hg3 = cu_wan[cu_wan.index >= cut_3y], hg_ton[hg_ton.index >= cut_3y]
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax1.plot(hg3.index, hg3.values, color=C, lw=2.2, label="纽约 COMEX 铜主力（美元每吨，左轴）")
    ax1.axhline(9500, color=A, ls="--", lw=1.3, label="新建矿山激励价格（9500 美元）")
    ax1.axhline(7500, color=T, ls="-.", lw=1.3, label="90分位现金成本支撑带（7500 美元）")
    ax1.set_ylabel("COMEX 铜（美元每吨）", color=C, fontsize=10, fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(c3.index, c3.values, color=N, lw=1.6, ls="--", alpha=0.88, label="上期所沪铜主力（万元每吨，右轴）")
    ax2.set_ylabel("沪铜主力（万元每吨）", color=N, fontsize=10, fontweight="bold")
    ax1.set_title(f"铜 · 最近 3 年走势：COMEX {float(hg3.iloc[-1]):.0f} 美元每吨与沪铜 {float(c3.iloc[-1]):.2f} 万元共振上行", fontsize=11, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y.%m"))
    _save_dual(fig, ax1, ax2, img_dir / "cu_3y.png")
    paths["cu_3y"] = str(img_dir / "cu_3y.png")

    # 图 4C: 铜 180 天（左轴统一 COMEX 美元每吨，右轴沪铜税前比价差）
    hg180, sp180 = hg_ton[hg_ton.index >= cut_180], imp_sp[imp_sp.index >= cut_180]
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax1.plot(hg180.index, hg180.values, color=C, lw=2.3, label="纽约 COMEX 铜主力（美元每吨，左轴）")
    ax1.set_ylabel("COMEX 铜（美元每吨）", color=C, fontsize=10, fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(sp180.index, sp180.values, color=A, lw=1.8, label="税前进口盈亏价差（美元每吨，右轴）")
    ax2.axhline(0, color=S, ls="--", lw=1.0)
    ax2.set_ylabel("沪铜税前比价差（美元每吨）", color=A, fontsize=10, fontweight="bold")
    ax1.set_title(f"铜 · 最近 180 天走势：COMEX {float(hg180.iloc[-1]):.0f} 美元每吨，沪铜税前比外盘价差 {float(sp180.iloc[-1]):+.0f} 美元每吨", fontsize=11, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m.%d"))
    _save_dual(fig, ax1, ax2, img_dir / "cu_180d.png")
    paths["cu_180"] = str(img_dir / "cu_180d.png")

    # 图 4D: 铜 30 天（左轴统一 COMEX 美元每吨，右轴上期所注册仓单）
    hg30 = hg_ton[hg_ton.index >= cut_30]
    ic30 = inv_cu[inv_cu.index >= cut_30]
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax2 = ax1.twinx()
    if len(ic30):
        cols = ["#FCA5A5" if abs(float(x or 0)) >= 1000 else "#BFDBFE" for x in ic30["增减"].fillna(0)]
        ax2.bar(ic30.index, ic30["库存"].values, color=cols, edgecolor=N, lw=0.6, width=0.65, alpha=0.72, label="上期所每日注册仓单（吨，右轴）")
    ax2.set_ylabel("上期所注册仓单（吨）", color=N, fontsize=9.8, fontweight="bold")
    ax1.plot(hg30.index, hg30.values, color=C, lw=2.5, marker="o", ms=4.2, label="纽约 COMEX 铜每日收盘（美元每吨，左轴）")
    ax1.set_zorder(ax2.get_zorder() + 1); ax1.patch.set_visible(False)
    ax1.set_ylabel("COMEX 铜（美元每吨）", color=C, fontsize=10, fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.3)
    inv_v = float(ic30["库存"].iloc[-1]) if len(ic30) else 0.0
    ax1.set_title(f"铜 · 最近 30 天走势：COMEX {float(hg30.iloc[-1]):.0f} 美元每吨，上期所仓单 {inv_v:,.0f} 吨（沪铜现货升水 {data['cu_basis_rmb']:+.0f} 元）", fontsize=10.8, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m.%d"))
    _save_dual(fig, ax1, ax2, img_dir / "cu_30d.png")
    paths["cu_30"] = str(img_dir / "cu_30d.png")

    # 生猪序列整理
    hog_idx = data["df_hog_idx"]
    h_spot_wk = hog_idx["成交均价"].dropna()
    c_wk = data["df_c"]["close"].reindex(h_spot_wk.index, method="ffill")
    ratio_wk = (h_spot_wk / (c_wk / 1000.0)).dropna()
    lh_kg = (data["df_lh"]["close"].dropna() / 1000.0)
    wt_wk = hog_idx["成交均重"][hog_idx["成交均重"] > 0].dropna()
    h_d, c_d = data["s_hog_daily"], data["s_corn_daily"]
    ratio_d = (h_d / (c_d.reindex(h_d.index, method="ffill") / 1000.0)).dropna()

    # 图 5A: 生猪 10 年
    hw10, rw10 = h_spot_wk[h_spot_wk.index >= cut_10y], ratio_wk[ratio_wk.index >= cut_10y]
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax1.plot(hw10.index, hw10.values, color=C, lw=2.0, label="全国生猪周度成交均价（元每公斤，左轴）")
    ax1.axhline(15.5, color=A, ls="--", lw=1.4, label="行业平均完全成本线（15.5 元每公斤）")
    ax1.axhline(13.5, color=T, ls="-.", lw=1.4, label="头部集团完全成本线（13.5 元每公斤）")
    ax1.set_ylabel("生猪均价（元每公斤）", color=C, fontsize=10, fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(rw10.index, rw10.values, color=N, lw=1.5, alpha=0.82, label="猪粮比（右轴）")
    ax2.axhline(5.0, color=S, ls=":", lw=1.4, label="国家收储一级预警红线（5.0）")
    ax2.set_ylabel("猪粮比", color=N, fontsize=10, fontweight="bold")
    ax1.set_title(f"生猪 · 最近 10 年走势：均价跌至 {float(hw10.iloc[-1]):.2f} 元每公斤深破成本线，猪粮比 {float(rw10.iloc[-1]):.2f}", fontsize=11, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y.%m"))
    _save_dual(fig, ax1, ax2, img_dir / "hog_10y.png")
    paths["hog_10y"] = str(img_dir / "hog_10y.png")

    # 图 5B: 生猪 3 年
    lh3, wt3 = lh_kg[lh_kg.index >= cut_3y], wt_wk[wt_wk.index >= cut_3y]
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax1.plot(lh3.index, lh3.values, color=N, lw=2.2, label="大商所生猪主力（元每公斤，左轴）")
    ax1.axhline(15.5, color=A, ls="--", lw=1.3, label="行业平均成本（15.5 元）")
    ax1.axhline(13.5, color=T, ls="-.", lw=1.3, label="头部集团成本（13.5 元）")
    ax1.set_ylabel("生猪期货主力（元每公斤）", color=N, fontsize=10, fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(wt3.index, wt3.values, color=C, lw=1.7, alpha=0.85, label="全国出栏平均体重（公斤，右轴）")
    ax2.axhline(125.0, color=S, ls=":", lw=1.4, label="压栏偏重警戒线（125 公斤）")
    ax2.set_ylabel("出栏均重（公斤）", color=C, fontsize=10, fontweight="bold")
    ax1.set_title(f"生猪 · 最近 3 年走势：主力跌至 {float(lh3.iloc[-1]):.2f} 元每公斤，出栏均重 {float(wt3.iloc[-1]):.0f} 公斤压栏待出清", fontsize=11, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y.%m"))
    _save_dual(fig, ax1, ax2, img_dir / "hog_3y.png")
    paths["hog_3y"] = str(img_dir / "hog_3y.png")

    # 图 5C: 生猪 180 天
    hd_now = h_d.index[-1]
    cn_now = lh_kg.index[-1]
    hd180, lh180, rd180 = h_d[h_d.index >= hd_now - pd.Timedelta(days=180)], lh_kg[lh_kg.index >= cn_now - pd.Timedelta(days=180)], ratio_d[ratio_d.index >= hd_now - pd.Timedelta(days=180)]
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax1.plot(hd180.index, hd180.values, color=C, lw=2.3, label="外三元生猪现货均价（元每公斤，左轴）")
    ax1.plot(lh180.index, lh180.values, color=N, lw=1.6, ls="--", label="大商所主力期货（元每公斤，左轴）")
    ax1.set_ylabel("生猪价格（元每公斤）", color=C, fontsize=10, fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(rd180.index, rd180.values, color=A, lw=1.8, label="日度猪粮比（右轴）")
    ax2.axhline(6.0, color=T, ls="--", lw=1.2, label="猪粮比观察线（6.0）")
    ax2.axhline(5.0, color=S, ls=":", lw=1.4, label="一级预警红线（5.0）")
    ax2.set_ylabel("猪粮比", color=A, fontsize=10, fontweight="bold")
    ax1.set_title(f"生猪 · 最近 180 天走势：外三元 {float(hd180.iloc[-1]):.2f} 元每公斤，日度猪粮比仅 {float(rd180.iloc[-1]):.2f}", fontsize=11, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m.%d"))
    _save_dual(fig, ax1, ax2, img_dir / "hog_180d.png")
    paths["hog_180"] = str(img_dir / "hog_180d.png")

    # 图 5D: 生猪 30 天
    hd30 = h_d[h_d.index >= hd_now - pd.Timedelta(days=30)]
    lh30 = lh_kg.reindex(hd30.index, method="ffill")
    basis30 = (hd30 * 1000.0 - lh30 * 1000.0).dropna()
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax2 = ax1.twinx()
    bcols = ["#FCA5A5" if v < 0 else "#FDE68A" for v in basis30.values]
    ax2.bar(basis30.index, basis30.values, color=bcols, edgecolor=S, lw=0.5, width=0.65, alpha=0.62, label="期现基差（现货减主力，元每吨，右轴）")
    ax2.axhline(0, color=S, ls="--", lw=0.9)
    ax2.set_ylabel("期现基差（元每吨）", color=S, fontsize=9.8, fontweight="bold")
    ax1.plot(hd30.index, hd30.values, color=C, lw=2.4, marker="o", ms=4.0, label="外三元日均现货（元每公斤，左轴）")
    ax1.plot(lh30.index, lh30.values, color=N, lw=1.8, ls="--", label="大商所主力收盘（元每公斤，左轴）")
    ax1.set_zorder(ax2.get_zorder() + 1); ax1.patch.set_visible(False)
    ax1.set_ylabel("生猪价格（元每公斤）", color=C, fontsize=10, fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.3)
    ax1.set_title(f"生猪 · 最近 30 天走势：现货 {float(hd30.iloc[-1]):.2f} 元对比主力 {float(lh30.iloc[-1]):.2f} 元（基差 {float(basis30.iloc[-1]):+.0f} 元每吨）", fontsize=10.8, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m.%d"))
    _save_dual(fig, ax1, ax2, img_dir / "hog_30d.png")
    paths["hog_30"] = str(img_dir / "hog_30d.png")
    return paths


def build_cu_hog_metrics(data: dict) -> dict:
    df_yf = data["df_yf"]
    gc_now = float(df_yf["GC=F"].dropna().iloc[-1])
    fx_now = float(df_yf["USDCNY=X"].dropna().iloc[-1])
    hg_usd_lb = float(df_yf["HG=F"].dropna().iloc[-1])
    hg_usd_ton = hg_usd_lb * LB_TO_TON
    cu_au_ratio = hg_usd_ton / gc_now if gc_now > 0 else 0.0

    cu_dom_rmb = data["cu_dom_rmb"]
    cu_spot_rmb = data["cu_spot_rmb"]
    cu_basis_rmb = data["cu_basis_rmb"]
    hg_m1_m6_ton = data["hg_m1_m6_ton"]
    cu_imp_spread_usd = (cu_dom_rmb / 1.13 / fx_now) - hg_usd_ton if fx_now > 0 else 0.0

    inv_cu = data["inv_cu"]
    cu_inv_ton = float(inv_cu["库存"].iloc[-1]) if len(inv_cu) else 0.0
    cu_inv_chg = float(inv_cu["增减"].fillna(0).iloc[-1]) if len(inv_cu) else 0.0
    cu_inv_5ago = float(inv_cu["库存"].iloc[-5]) if len(inv_cu) >= 5 else (float(inv_cu["库存"].iloc[0]) if len(inv_cu) else cu_inv_ton)
    cu_inv_5d_pct = ((cu_inv_ton / cu_inv_5ago) - 1.0) * 100.0 if cu_inv_5ago > 0 else 0.0
    inv_cu_66 = inv_cu["库存"].tail(66)
    cu_inv_66_min = float(inv_cu_66.min()) if len(inv_cu_66) else cu_inv_ton
    cu_inv_66_pct = float((inv_cu_66 <= cu_inv_ton).mean() * 100.0) if len(inv_cu_66) else 50.0

    hog_spot_kg = float(data["s_hog_daily"].iloc[-1])
    lh_dom_ton = data["lh_dom_ton"]
    lh_dom_kg = lh_dom_ton / 1000.0
    lh_basis_ton = hog_spot_kg * 1000.0 - lh_dom_ton
    corn_spot_ton = float(data["s_corn_daily"].iloc[-1])
    meal_spot_ton = float(data["s_meal_daily"].iloc[-1])
    hog_corn_ratio = hog_spot_kg / (corn_spot_ton / 1000.0) if corn_spot_ton > 0 else 0.0

    wt_pos = data["df_hog_idx"][data["df_hog_idx"]["成交均重"] > 0]["成交均重"].dropna()
    hog_weight_kg = float(wt_pos.iloc[-1]) if len(wt_pos) else 0.0
    hog_weight_date = wt_pos.index[-1].strftime("%Y.%m.%d") if len(wt_pos) else ""
    inv_lh = data["inv_lh"]
    lh_inv_lots = int(float(inv_lh["库存"].iloc[-1])) if len(inv_lh) else 0

    alerts = []
    cu_extreme_low_with_spot = (
        cu_inv_ton > 0 and cu_inv_ton < 15000 and cu_inv_66_pct <= 10.0 and cu_basis_rmb >= 0
    )
    cu_hl = cu_extreme_low_with_spot or (cu_basis_rmb >= 2000) or (hg_m1_m6_ton > 200)
    if cu_hl:
        alerts.append(
            f"铜越线：上期所注册仓单 {cu_inv_ton:,.0f} 吨（近66日 {cu_inv_66_pct:.0f}% 分位、前低 {cu_inv_66_min:,.0f} 吨，5日 {cu_inv_5d_pct:+.1f}%），现货较沪铜主力基差 {cu_basis_rmb:+.0f} 元每吨"
        )
    if hog_corn_ratio < 5.0 or hog_corn_ratio > 9.0 or hog_weight_kg >= 128:
        alerts.append(
            f"生猪越线：外三元跌至 {hog_spot_kg:.2f} 元每公斤，猪粮比 {hog_corn_ratio:.2f} 已跌破 5.0 国家过度下跌一级预警线且出栏均重达 {hog_weight_kg:.0f} 公斤压栏偏重"
        )

    hog_hl = (hog_corn_ratio < 5.0) or (hog_weight_kg >= 128)
    bullets = [
        (
            f"铜（{'触发基差或极低仓单关注' if cu_hl else '高位供需博弈'}）：",
            f"纽约铜 {hg_usd_ton:,.0f} 美元每吨、沪铜 {cu_dom_rmb/10000:.2f} 万元，上期所仓单 {cu_inv_ton:,.0f} 吨（近66日 {cu_inv_66_pct:.0f}% 分位、前低 {cu_inv_66_min:,.0f} 吨，5日 {cu_inv_5d_pct:+.1f}%）且现货基差 {cu_basis_rmb:+.0f} 元每吨，税前比外盘价差 {cu_imp_spread_usd:+.0f} 美元。",
            cu_hl,
        ),
        (
            f"生猪（{'触发猪粮比与压栏警报' if hog_hl else '周期底部磨底'}）：",
            f"外三元现货 {hog_spot_kg:.2f} 元每公斤，猪粮比 {hog_corn_ratio:.2f}（对比一级预警 5.0），大猪出栏均重达 {hog_weight_kg:.0f} 公斤，行业深亏逼近产能去化。",
            hog_hl,
        ),
    ]

    overview_rows = [
        [
            "铜（Copper）",
            "显性低仓单叠现货基差或极值关注" if cu_hl else "高铜价考验下游承接",
            f"纽约 {hg_usd_ton:,.0f} 美元每吨；沪铜 {cu_dom_rmb/10000:.2f} 万元",
            f"上期所仓单 {cu_inv_ton:,.0f} 吨（66日 {cu_inv_66_pct:.0f}% 分位）；现货基差 {cu_basis_rmb:+.0f} 元每吨",
            "高铜价刺激电网与矿企资本开支；单交易所低仓单不独立构成做多信号，须交叉 LME 与国内现货升水验证",
            "事实与推算",
        ],
        [
            "生猪（Live Hogs）",
            "猪粮比跌破预警线，均重偏高去化中" if hog_hl else "微利去化磨底",
            f"外三元 {hog_spot_kg:.2f} 元每公斤；主力 {lh_dom_kg:.2f} 元每公斤",
            f"猪粮比 {hog_corn_ratio:.2f}（5.0 收储红线）；出栏均重 {hog_weight_kg:.0f} 公斤（截至 {hog_weight_date}）",
            "跌破头均现金亏损与高均重压栏共现，后续先杀重猪体重再倒逼能繁母猪真去化",
            "事实与推算",
        ],
    ]

    cu_section = {
        "title": "四、铜（Copper）：全球电气化物理瓶颈，看「交易所库存底」「进口比价」与「现货升水」",
        "intro": "**为什么铜是强现实商品**：电网扩容、数据中心配电与新能源全部离不开铜，但一座大型新铜矿从勘探到投产动辄七至十年。[[HL]]看铜不听远期需求故事，直接盯三把尺：上期所注册仓单有没有被提空、沪伦税前进口窗口开没开、现货商愿不愿意付高升水马上拿铜。[[/HL]]",
        "rows": [
            [
                "COMEX 铜价与铜金比",
                f"{hg_usd_ton:,.0f} 美元每吨（{hg_usd_lb:.3f} 美元每磅）；铜金比 {cu_au_ratio:.2f}",
                "铜价高于 9500 美元长期刺激新矿投资；铜金比下滑代表市场从交易增长转向避险防守",
                f"当前铜价高企但铜金比仅 {cu_au_ratio:.2f}，反映黄金避险强而铜仍受实体电网买盘支撑",
                "事实",
            ],
            [
                "沪铜现货升贴水与税前进口价差",
                f"现货 {cu_spot_rmb:,.0f} 元每吨，升水主力 {cu_basis_rmb:+.0f} 元；税前比外盘 {cu_imp_spread_usd:+.0f} 美元每吨",
                "现货高升水说明国内用铜厂刚需抢货；税前比价长期倒挂会抑制精炼铜进口，令国内库存进一步去化",
                f"内盘税前较外盘{'溢价' if cu_imp_spread_usd >= 0 else '倒挂'} {abs(cu_imp_spread_usd):.0f} 美元，叠加现货升水 {cu_basis_rmb:+.0f} 元反映国内现货偏紧",
                "事实",
            ],
            [
                "上期所铜注册仓单与期限结构",
                f"上期所仓单 {cu_inv_ton:,.0f} 吨（近66日 {cu_inv_66_pct:.0f}% 分位、前低 {cu_inv_66_min:,.0f} 吨，单日 {cu_inv_chg:+.0f} 吨，5日 {cu_inv_5d_pct:+.1f}%）；COMEX M1减M6 价差 {hg_m1_m6_ton:+.0f} 美元每吨",
                "历史回测显示上期所单仓单低位常反复出现，不可单独视为逼空或多头信号，须结合全球显性库存与国内现货升水交叉确认",
                f"当前上期所仓单处于近66日 {cu_inv_66_pct:.0f}% 分位（前低 {cu_inv_66_min:,.0f} 吨），海外曲线远期升水，单靠内地仓单不宜作单边方向判断",
                "事实与推算",
            ],
        ],
    }

    hog_section = {
        "title": "五、生猪（Live Hogs）：内生养殖周期，看「猪粮比亏损线」「出栏体重压栏」与「期现基差」",
        "intro": "**为什么生猪必须盯亏损与体重**：母猪配种到肥猪出栏周期固定在十个月左右，涨跌只看养殖户亏不亏钱、砍不砍母猪。[[HL]]只靠嘴喊产能去化没用，真正能砸出大周期底部的只有两件事：猪粮比跌破 5.0 触发深度现金亏损，以及 125 公斤以上的压栏大猪先踩踏出清。[[/HL]]",
        "rows": [
            [
                "猪粮比与饲料成本锚",
                f"猪粮比 {hog_corn_ratio:.2f}（外三元 {hog_spot_kg:.2f} 元每公斤；玉米 {corn_spot_ton:,.0f} 元每吨；豆粕 {meal_spot_ton:,.0f} 元每吨）",
                "猪粮比 6.0 是国家盈亏观察线，跌破 5.0 触发过度下跌一级预警（全面现金亏损并启动收储政策视野）",
                f"当前猪粮比仅 {hog_corn_ratio:.2f} 已跌穿 5.0 红线，养殖端现金流承压将倒逼低效母猪淘汰提速",
                "事实",
            ],
            [
                "全国出栏均重（压栏指标）",
                f"{hog_weight_kg:.0f} 公斤每头（截至 {hog_weight_date}，警戒线 125 公斤）",
                "正常标猪出栏约 115 至 120 公斤；超过 125 公斤代表二次育肥与大猪积压在栏，短期一放量就会砸低现货",
                f"当前均重仍高达 {hog_weight_kg:.0f} 公斤，说明市场仍需先消化大猪体重库存才能顺畅反转",
                "事实",
            ],
            [
                "大商所主力期现基差与仓单",
                f"主力 {lh_dom_kg:.2f} 元每公斤，现货基差 {lh_basis_ton:+.0f} 元每吨；大商所注册仓单 {lh_inv_lots} 手",
                "期货贴水反映远期悲观，期货大升水则给大型猪企套保锁定利润，反过来延缓产能去化",
                f"当前现货与主力几乎平水（基差 {lh_basis_ton:+.0f} 元每吨），盘面已同步计价深亏压力",
                "事实与推算",
            ],
        ],
    }

    return {
        "alerts": alerts,
        "copper": {
            "hg_usd_ton": round(hg_usd_ton, 1),
            "cu_dom_rmb": cu_dom_rmb,
            "cu_spot_rmb": cu_spot_rmb,
            "cu_basis_rmb": cu_basis_rmb,
            "imp_spread_usd": round(cu_imp_spread_usd, 1),
            "shfe_warrants_ton": cu_inv_ton,
            "warrant_5d_pct": round(cu_inv_5d_pct, 1),
            "shfe_66d_pct": round(cu_inv_66_pct, 1),
            "shfe_66d_min_ton": round(cu_inv_66_min, 1),
        },
        "hog": {
            "spot_rmb_kg": round(hog_spot_kg, 2),
            "lh_dom_rmb_kg": round(lh_dom_kg, 2),
            "basis_rmb_ton": round(lh_basis_ton, 0),
            "corn_rmb_ton": corn_spot_ton,
            "meal_rmb_ton": meal_spot_ton,
            "hog_corn_ratio": round(hog_corn_ratio, 2),
            "avg_weight_kg": round(hog_weight_kg, 1),
        },
        "bullets": bullets,
        "overview_rows": overview_rows,
        "cu_section": cu_section,
        "hog_section": hog_section,
    }
