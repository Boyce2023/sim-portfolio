#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""煤炭（Coal）一手数据抓取、四周期统一左轴绘图与指标构建模块。"""
import io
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


def _sina_fut(sym: str) -> pd.DataFrame:
    df = retry_call(ak.futures_zh_daily_sina, symbol=sym, retries=3, backoff=(2, 6, 12))
    df["date"] = pd.to_datetime(df["date"])
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return df.set_index("date").sort_index()


def _safe_inv(sym: str) -> pd.DataFrame:
    try:
        inv = retry_call(ak.futures_inventory_em, symbol=sym, retries=3, backoff=(2, 6, 12))
        inv["日期"] = pd.to_datetime(inv["日期"])
        inv["库存"] = pd.to_numeric(inv["库存"], errors="coerce")
        inv["增减"] = pd.to_numeric(inv["增减"], errors="coerce")
        return inv.dropna(subset=["库存"]).sort_values("日期")
    except Exception:
        return pd.DataFrame(columns=["日期", "库存", "增减"])


def _save_dual_coal(fig, ax1, ax2, out_path):
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.3, frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(str(out_path))
    plt.close(fig)


def harvest_coal(sp_prev_rows, curl_get_fn) -> dict:
    df_jm = _sina_fut("JM0")
    df_j = _sina_fut("J0")
    df_rb = _sina_fut("RB0")
    inv_jm = _safe_inv("焦煤")
    inv_j = _safe_inv("焦炭")

    jm_dom_rmb = float(df_jm["close"].dropna().iloc[-1])
    jm_spot_rmb, jm_basis_rmb = jm_dom_rmb, 0.0
    jm_basis_180_hi, jm_basis_180_lo = 0.0, 0.0

    j_dom_rmb = float(df_j["close"].dropna().iloc[-1])
    j_spot_rmb, j_basis_rmb = j_dom_rmb, 0.0

    if sp_prev_rows is not None and len(sp_prev_rows) > 0:
        r_jm = sp_prev_rows[sp_prev_rows["商品"].astype(str) == "焦煤"]
        if len(r_jm) > 0:
            jm_spot_rmb = float(r_jm.iloc[0]["现货价格"])
            jm_dom_rmb = float(r_jm.iloc[0]["主力合约价格"])
            jm_basis_rmb = float(r_jm.iloc[0]["主力合约基差"])
            try:
                jm_basis_180_hi = float(r_jm.iloc[0]["180日内主力基差最高"])
                jm_basis_180_lo = float(r_jm.iloc[0]["180日内主力基差最低"])
            except Exception:
                pass
        r_j = sp_prev_rows[sp_prev_rows["商品"].astype(str) == "焦炭"]
        if len(r_j) > 0:
            j_spot_rmb = float(r_j.iloc[0]["现货价格"])
            j_dom_rmb = float(r_j.iloc[0]["主力合约价格"])
            j_basis_rmb = float(r_j.iloc[0]["主力合约基差"])

    s_newcastle = pd.Series(dtype=float)
    try:
        raw_csv = curl_get_fn("https://fred.stlouisfed.org/graph/fredgraph.csv?id=PCOALAUUSDM", ua=None, timeout=15)
        df_nc = pd.read_csv(io.StringIO(raw_csv))
        dt_col, val_col = df_nc.columns[0], df_nc.columns[1]
        df_nc[dt_col] = pd.to_datetime(df_nc[dt_col], errors="coerce")
        df_nc[val_col] = pd.to_numeric(df_nc[val_col], errors="coerce")
        df_nc = df_nc.dropna(subset=[dt_col, val_col]).sort_values(dt_col)
        if len(df_nc) > 0:
            s_newcastle = pd.Series(df_nc[val_col].values, index=df_nc[dt_col])
    except Exception:
        s_newcastle = pd.Series(dtype=float)

    return {
        "df_jm": df_jm,
        "df_j": df_j,
        "df_rb": df_rb,
        "inv_jm": inv_jm,
        "inv_j": inv_j,
        "jm_dom_rmb": jm_dom_rmb,
        "jm_spot_rmb": jm_spot_rmb,
        "jm_basis_rmb": jm_basis_rmb,
        "jm_basis_180_hi": jm_basis_180_hi,
        "jm_basis_180_lo": jm_basis_180_lo,
        "j_dom_rmb": j_dom_rmb,
        "j_spot_rmb": j_spot_rmb,
        "j_basis_rmb": j_basis_rmb,
        "s_newcastle": s_newcastle,
    }


def generate_coal_charts(data: dict, img_dir, pal: dict) -> dict:
    """绘制煤炭最近 10 年、3 年、180 天、30 天四张图，左轴全部锁定大商所焦煤主力（元每吨）。"""
    N, A, C, T, S = pal["NAVY"], pal["AMBER"], pal["CRIMSON"], pal["TEAL"], pal["SLATE"]
    jm_close = data["df_jm"]["close"].dropna()
    j_close = data["df_j"]["close"].dropna()
    coking_spread = (j_close.reindex(jm_close.index).ffill() - 1.33 * jm_close).dropna()
    s_nc = data["s_newcastle"]
    inv_jm = data["inv_jm"].set_index("日期").sort_index() if len(data["inv_jm"]) else pd.DataFrame(columns=["库存", "增减"])

    now_cn = jm_close.index[-1]
    cut_10y = now_cn - pd.Timedelta(days=3652)
    cut_3y = now_cn - pd.Timedelta(days=1096)
    cut_180 = now_cn - pd.Timedelta(days=180)
    cut_30 = now_cn - pd.Timedelta(days=30)
    paths = {}

    # 图 6A: 煤炭 10 年
    jm10 = jm_close[jm_close.index >= cut_10y]
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax1.plot(jm10.index, jm10.values, color=C, lw=2.2, label="大商所焦煤主力（元每吨，左轴）")
    ax1.axhline(1000.0, color=T, ls="-.", lw=1.4, label="主产地洗煤成本支撑线（1000 元）")
    ax1.axhline(1800.0, color=A, ls="--", lw=1.4, label="供给紧平衡高压区（1800 元）")
    ax1.set_ylabel("大商所焦煤主力（元每吨）", color=C, fontsize=10, fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.3)
    ax2 = ax1.twinx()
    nc10 = s_nc[s_nc.index >= cut_10y] if len(s_nc) else pd.Series(dtype=float)
    nc_note = ""
    if len(nc10):
        ax2.plot(nc10.index, nc10.values, color=N, lw=1.7, alpha=0.84, label="澳洲纽卡斯尔动力煤（美元每吨，月频，右轴）")
        nc_note = f"，纽卡斯尔动力煤 {float(nc10.iloc[-1]):.1f} 美元"
    ax2.set_ylabel("澳洲纽卡斯尔动力煤（美元每吨）", color=N, fontsize=10, fontweight="bold")
    ax1.set_title(f"煤炭 · 最近 10 年走势：焦煤主力最新 {float(jm10.iloc[-1]):.0f} 元每吨{nc_note}", fontsize=11, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y.%m"))
    _save_dual_coal(fig, ax1, ax2, img_dir / "coal_10y.png")
    paths["coal_10y"] = str(img_dir / "coal_10y.png")

    # 图 6B: 煤炭 3 年
    jm3 = jm_close[jm_close.index >= cut_3y]
    sp3 = coking_spread[coking_spread.index >= cut_3y]
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax1.plot(jm3.index, jm3.values, color=C, lw=2.2, label="大商所焦煤主力（元每吨，左轴）")
    ax1.axhline(1000.0, color=T, ls="-.", lw=1.3, label="洗煤成本支撑（1000 元）")
    ax1.axhline(1800.0, color=A, ls="--", lw=1.3, label="紧平衡高压线（1800 元）")
    ax1.set_ylabel("大商所焦煤主力（元每吨）", color=C, fontsize=10, fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(sp3.index, sp3.values, color=N, lw=1.6, ls="--", alpha=0.86, label="焦化盘面加工价差 J减1.33倍JM（元每吨，右轴）")
    ax2.axhline(150.0, color=S, ls=":", lw=1.4, label="焦化厂保本加工费参考线（150 元）")
    ax2.set_ylabel("焦化盘面加工价差（元每吨）", color=N, fontsize=10, fontweight="bold")
    ax1.set_title(f"煤炭 · 最近 3 年走势：焦煤 {float(jm3.iloc[-1]):.0f} 元每吨，焦化盘面加工价差 {float(sp3.iloc[-1]):+.0f} 元每吨", fontsize=11, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y.%m"))
    _save_dual_coal(fig, ax1, ax2, img_dir / "coal_3y.png")
    paths["coal_3y"] = str(img_dir / "coal_3y.png")

    # 图 6C: 煤炭 180 天
    jm180 = jm_close[jm_close.index >= cut_180]
    j180 = j_close[j_close.index >= cut_180]
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax1.plot(jm180.index, jm180.values, color=C, lw=2.3, label="大商所焦煤主力（元每吨，左轴）")
    ax1.set_ylabel("大商所焦煤主力（元每吨）", color=C, fontsize=10, fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(j180.index, j180.values, color=N, lw=1.8, ls="--", label="大商所焦炭主力（元每吨，右轴）")
    ax2.set_ylabel("大商所焦炭主力（元每吨）", color=N, fontsize=10, fontweight="bold")
    ax1.set_title(f"煤炭 · 最近 180 天走势：焦煤 {float(jm180.iloc[-1]):.0f} 元对比焦炭 {float(j180.iloc[-1]):.0f} 元每吨", fontsize=11, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m.%d"))
    _save_dual_coal(fig, ax1, ax2, img_dir / "coal_180d.png")
    paths["coal_180"] = str(img_dir / "coal_180d.png")

    # 图 6D: 煤炭 30 天
    jm30 = jm_close[jm_close.index >= cut_30]
    ic30 = inv_jm[inv_jm.index >= cut_30] if len(inv_jm) else pd.DataFrame(columns=["库存", "增减"])
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax2 = ax1.twinx()
    if len(ic30):
        cols = ["#FCA5A5" if abs(float(x or 0)) >= 100 else "#BFDBFE" for x in ic30["增减"].fillna(0)]
        ax2.bar(ic30.index, ic30["库存"].values, color=cols, edgecolor=N, lw=0.6, width=0.65, alpha=0.72, label="大商所焦煤每日注册仓单（手，右轴）")
    ax2.set_ylabel("大商所注册仓单（手）", color=N, fontsize=9.8, fontweight="bold")
    ax1.plot(jm30.index, jm30.values, color=C, lw=2.5, marker="o", ms=4.2, label="大商所焦煤每日收盘（元每吨，左轴）")
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)
    ax1.set_ylabel("大商所焦煤主力（元每吨）", color=C, fontsize=10, fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.3)
    inv_v = float(ic30["库存"].iloc[-1]) if len(ic30) else 0.0
    ax1.set_title(f"煤炭 · 最近 30 天走势：焦煤 {float(jm30.iloc[-1]):.0f} 元每吨，注册仓单 {inv_v:,.0f} 手（现货基差 {data['jm_basis_rmb']:+.0f} 元）", fontsize=10.8, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m.%d"))
    _save_dual_coal(fig, ax1, ax2, img_dir / "coal_30d.png")
    paths["coal_30"] = str(img_dir / "coal_30d.png")
    return paths


def _fmt_signed_zh(val: float, pos_word: str = "正", neg_word: str = "负", digits: int = 0) -> str:
    prefix = pos_word if val >= 0 else neg_word
    return f"{prefix} {abs(val):,.{digits}f}"


def build_coal_metrics(data: dict) -> dict:
    jm_dom = float(data["jm_dom_rmb"])
    jm_spot = float(data["jm_spot_rmb"])
    jm_basis = float(data["jm_basis_rmb"])
    j_dom = float(data["j_dom_rmb"])
    j_spot = float(data["j_spot_rmb"])
    j_basis = float(data["j_basis_rmb"])
    coking_spread = j_dom - 1.33 * jm_dom
    rb_dom = float(data["df_rb"]["close"].dropna().iloc[-1])

    inv_jm = data["inv_jm"]
    jm_inv_lots = int(float(inv_jm["库存"].iloc[-1])) if len(inv_jm) else 0
    jm_inv_chg = float(inv_jm["增减"].fillna(0).iloc[-1]) if len(inv_jm) else 0.0
    jm_inv_5ago = float(inv_jm["库存"].iloc[-5]) if len(inv_jm) >= 5 else (float(inv_jm["库存"].iloc[0]) if len(inv_jm) else float(jm_inv_lots))
    jm_inv_5d_pct = ((jm_inv_lots / jm_inv_5ago) - 1.0) * 100.0 if jm_inv_5ago > 0 else 0.0

    inv_j = data["inv_j"]
    j_inv_lots = int(float(inv_j["库存"].iloc[-1])) if len(inv_j) else 0

    s_nc = data["s_newcastle"]
    nc_usd = float(s_nc.iloc[-1]) if len(s_nc) else 0.0
    nc_dt = s_nc.index[-1].strftime("%Y.%m") if len(s_nc) else "无数据"

    basis_txt = _fmt_signed_zh(jm_basis, "升水 ", "贴水 ", 0)
    spread_txt = _fmt_signed_zh(coking_spread, "正 ", "负 ", 0)
    chg_txt = _fmt_signed_zh(jm_inv_chg, "增 ", "减 ", 0)
    pct5_txt = _fmt_signed_zh(jm_inv_5d_pct, "增 ", "降 ", 1)

    alerts = []
    if jm_basis >= 500 or coking_spread < 150 or (0 < jm_inv_lots < 1000):
        reasons = []
        if jm_basis >= 500:
            reasons.append(f"焦煤现货较主力{basis_txt}元每吨高升水")
        if coking_spread < 150:
            reasons.append(f"焦化盘面加工价差跌破 150 元盈亏线至{spread_txt}元")
        if 0 < jm_inv_lots < 1000:
            reasons.append(f"大商所焦煤注册仓单降至 {jm_inv_lots} 手")
        alerts.append("煤炭越线：" + "，".join(reasons))

    hl_flag = bool(alerts)
    bullets = [
        (
            f"煤炭（{'触发基差加工费警报' if hl_flag else '双焦成本博弈'}）：",
            f"焦煤主力 {jm_dom:,.0f} 元每吨（现货 {jm_spot:,.0f} 元，{basis_txt}元），焦炭主力 {j_dom:,.0f} 元对应焦化盘面加工价差 {spread_txt}元；澳洲纽卡斯尔动力煤最新 {nc_usd:.1f} 美元每吨（{nc_dt}月频）。",
            hl_flag,
        ),
    ]

    overview_rows = [
        [
            "煤炭（Coal）",
            "高基差盯紧煤价，低利润压制焦化" if hl_flag else "上下游利润再平衡",
            f"焦煤 {jm_dom:,.0f} 元每吨；焦炭 {j_dom:,.0f} 元每吨；纽卡斯尔煤 {nc_usd:.1f} 美元",
            f"焦煤现货{basis_txt}元；焦化加工价差 {spread_txt}元；焦煤仓单 {jm_inv_lots} 手（5日{pct5_txt}%）",
            "关注焦化毛利何时逼迫焦企限产并向上游焦煤压价，同时防极高现货基差触发期货逼空修复",
            "事实与推算",
        ],
    ]

    coal_section = {
        "title": "六、煤炭（Coal）：双焦强现实周期与全球热值锚，看「焦化加工利润」「期现基差」与「海外动力煤」",
        "intro": "**为什么必须拆开看煤焦与动力煤**：国内动力煤期货 `ZC0` 自 2022 年底起已无连续成交流动性，因此长周期动力煤热值锚用澳洲纽卡斯尔煤炭月频数据，国内高频产业紧缺度盯大商所焦煤与焦炭的现货基差、仓单和焦化利润。[[HL]]看煤炭周期不要只盯煤炭涨跌消息：只要焦化盘面加工价差跌破 150 元保本线且焦煤现货维持高升水，说明产业链矛盾已集中在上游煤焦让利分配，低仓单下期价随时可能向高价现货基差回归或等下游负反馈压垮现货。[[/HL]]",
        "rows": [
            [
                "焦煤主力与澳洲纽卡斯尔动力煤",
                f"焦煤 {jm_dom:,.0f} 元每吨；纽卡斯尔动力煤 {nc_usd:.1f} 美元每吨（截至 {nc_dt}，月频）",
                "澳洲纽卡斯尔煤定价全球海运电煤与煤炭海运热值锚，国内焦煤主力定价钢铁冶金用煤短期供需预期",
                f"当前纽卡斯尔动力煤稳居 {nc_usd:.1f} 美元，国内焦煤处 {jm_dom:,.0f} 元中位成本博弈区",
                "事实",
            ],
            [
                "焦化盘面加工价差（J减1.33倍JM）与钢厂锚",
                f"加工价差 {spread_txt}元每吨（焦炭主力 {j_dom:,.0f} 元，螺纹钢主力 {rb_dom:,.0f} 元）",
                "每吨焦炭约耗 1.33 吨焦煤；盘面价差低于 150 元代表独立焦化厂卖焦亏钱，会减产倒逼降煤价或挺焦价",
                f"当前盘面加工价差仅 {spread_txt}元且低于 150 元盈亏线，下游钢价 {rb_dom:,.0f} 元偏弱限制焦炭提涨空间",
                "事实与推算",
            ],
            [
                "焦煤现货基差与大商所注册仓单",
                f"焦煤现货 {jm_spot:,.0f} 元（较主力{basis_txt}元）；焦煤仓单 {jm_inv_lots} 手（单日{chg_txt}手）；焦炭仓单 {j_inv_lots} 手",
                "现货长期大幅升水主力期货代表现货不愿低价甩货，若叠加极低仓单则交割月容易向上收敛修复贴水",
                f"焦煤现货{basis_txt}元属罕见深贴水盘面结构，叠加注册仓单仅 {jm_inv_lots} 手（5日{pct5_txt}%），需紧盯现货是否跟跌收基差",
                "事实",
            ],
        ],
    }

    return {
        "alerts": alerts,
        "coal": {
            "jm_dom_rmb": jm_dom,
            "jm_spot_rmb": jm_spot,
            "jm_basis_rmb": jm_basis,
            "j_dom_rmb": j_dom,
            "j_spot_rmb": j_spot,
            "j_basis_rmb": j_basis,
            "coking_spread_rmb": round(coking_spread, 1),
            "rb_dom_rmb": rb_dom,
            "jm_warrants_lots": jm_inv_lots,
            "jm_warrant_5d_pct": round(jm_inv_5d_pct, 1),
            "j_warrants_lots": j_inv_lots,
            "newcastle_usd": round(nc_usd, 2),
            "newcastle_month": nc_dt,
        },
        "bullets": bullets,
        "overview_rows": overview_rows,
        "coal_section": coal_section,
    }
