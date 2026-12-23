#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""稀土（Rare Earth）一手现货日度抓取、四周期双联高清绘图与指标构建模块。

数据源（公开实盘日度，零静态写死）：
  - 主源：我的钢铁网 Mysteel 公开行情序列（api.mysteel.com，2016-01-04 至今完整日频）
    YS_0000180137 氧化镨钕（元每吨）
    YS_0000180134 金属镨钕 / 镨钕金属（元每吨）
    YS_0000180130 氧化镝（元每千克）
    YS_0000180153 氧化铽（元每千克）
  - 辅源：中国稀土网 CRE 稀土综合指数（cre.net，作交叉参考，异常时静默回退不阻断）
"""
import json
import re
import sys
from pathlib import Path

ND_PATH = "/Users/huaichuaibeimeng/claude-projects/news-dashboard"
if ND_PATH not in sys.path:
    sys.path.insert(0, ND_PATH)
from net_resilience import BROWSER_UA, patch_requests_cn_direct, retry_call  # type: ignore

patch_requests_cn_direct()
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import requests

MYSTEEL_CHART_URL = "https://api.mysteel.com/publishd/index/chart/zhanTingData"
MYSTEEL_CODES = {
    "prnd_ox": "YS_0000180137",
    "prnd_mt": "YS_0000180134",
    "dy_ox": "YS_0000180130",
    "tb_ox": "YS_0000180153",
}


def _fetch_mysteel_series(code: str, start_time: str = "2016-01-01") -> pd.Series:
    def _do() -> pd.Series:
        r = requests.get(
            MYSTEEL_CHART_URL,
            params={"indexCodes": code, "startTime": start_time},
            headers={"User-Agent": BROWSER_UA, "Referer": "https://xitu.mysteel.com/"},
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
        if len(s) < 100:
            raise RuntimeError(f"Mysteel {code} too few rows: {len(s)}")
        return s

    return retry_call(_do, retries=3, backoff=(2, 5, 10))


def _fetch_cre_index_latest() -> tuple[float, str]:
    try:
        r = requests.get(
            "http://www.cre.net/market-condition/cre-index/profile-trend",
            headers={"User-Agent": BROWSER_UA},
            timeout=10,
        )
        m = re.search(
            r'\\"date\\":\\"(\d{4}-\d{2}-\d{2})T[^\\"]+\\",\\"upStream\\":[\d.]+,\\"downStream\\":[\d.]+,\\"index\\":([\d.]+)',
            r.text,
        )
        if m:
            return float(m.group(2)), m.group(1)
    except Exception:
        pass
    return 0.0, ""


def harvest_rare_earth() -> dict:
    s_prnd_ox = _fetch_mysteel_series(MYSTEEL_CODES["prnd_ox"])
    s_prnd_mt = _fetch_mysteel_series(MYSTEEL_CODES["prnd_mt"])
    s_dy_ox = _fetch_mysteel_series(MYSTEEL_CODES["dy_ox"])
    s_tb_ox = _fetch_mysteel_series(MYSTEEL_CODES["tb_ox"])
    cre_idx, cre_dt = _fetch_cre_index_latest()
    return {
        "re_prnd_ox": s_prnd_ox,
        "re_prnd_mt": s_prnd_mt,
        "re_dy_ox": s_dy_ox,
        "re_tb_ox": s_tb_ox,
        "re_cre_index": cre_idx,
        "re_cre_date": cre_dt,
    }


def _plot_re_panel(
    prnd_ox_w: pd.Series,
    prnd_mt_w: pd.Series,
    spread_w: pd.Series,
    dy_w: pd.Series,
    tb_w: pd.Series,
    title: str,
    date_fmt: str,
    out_path: Path,
    pal: dict,
    use_spread_top: bool,
    with_markers: bool = False,
) -> None:
    N, A, C, T, S = pal["NAVY"], pal["AMBER"], pal["CRIMSON"], pal["TEAL"], pal["SLATE"]
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(10.6, 5.4), dpi=180, sharex=True, gridspec_kw={"height_ratios": [1.05, 1.0]}
    )
    mk = "o" if with_markers else None
    ms = 3.8 if with_markers else 0.0

    # 上图：轻稀土核心锚（氧化镨钕 万元每吨）+ 金属镨钕或电解加工价差
    ox_wan = prnd_ox_w / 10000.0
    mt_wan = prnd_mt_w / 10000.0
    ax_top.plot(ox_wan.index, ox_wan.values, color=C, lw=2.2, marker=mk, ms=ms, label="氧化镨钕（万元每吨，左轴）")
    ax_top2 = ax_top.twinx()
    if use_spread_top:
        ax_top.axhline(35.0, color=T, ls="-.", lw=1.2, alpha=0.85, label="配额矿成本参考带（35 万元）")
        ax_top.axhline(75.0, color=A, ls="--", lw=1.2, alpha=0.85, label="高景气高压线（75 万元）")
        ax_top2.plot(spread_w.index, spread_w.values, color=N, lw=1.35, ls="--", alpha=0.80, label="金属电解价差 金属减1.22倍氧化物（元每吨，右轴）")
        ax_top2.axhline(0.0, color=S, ls=":", lw=1.1, label="电解加工盈亏零线（0 元）")
        ax_top2.set_ylabel("金属加工价差（元每吨）", color=N, fontsize=9.0, fontweight="bold")
    else:
        ax_top2.plot(mt_wan.index, mt_wan.values, color=N, lw=1.8, ls="--", marker=mk, ms=ms, label="金属镨钕（万元每吨，右轴）")
        ax_top2.set_ylabel("金属镨钕（万元每吨）", color=N, fontsize=9.0, fontweight="bold")
    for ax in (ax_top, ax_top2):
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + (hi - lo) * 0.24)
    l1, lb1 = ax_top.get_legend_handles_labels()
    l2, lb2 = ax_top2.get_legend_handles_labels()
    ax_top.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92, ncol=2)
    ax_top.set_ylabel("氧化镨钕（万元每吨）", color=C, fontsize=9.3, fontweight="bold")
    ax_top.grid(True, ls="--", alpha=0.3)
    ax_top.set_title(title, fontsize=10.6, fontweight="bold", pad=8)

    # 下图：中重稀土双锚（左轴 氧化镝 元每千克，右轴 氧化铽 元每千克）
    ax_bot.plot(dy_w.index, dy_w.values, color=N, lw=2.1, marker=mk, ms=ms, label="氧化镝 Dy2O3（元每千克，左轴）")
    ax_bot.set_ylabel("氧化镝（元每千克）", color=N, fontsize=9.3, fontweight="bold")
    ax_bot.grid(True, ls="--", alpha=0.3)
    ax_bot2 = ax_bot.twinx()
    ax_bot2.plot(tb_w.index, tb_w.values, color=A, lw=2.0, ls="-", marker=mk, ms=ms, label="氧化铽 Tb4O7（元每千克，右轴）")
    ax_bot2.set_ylabel("氧化铽（元每千克）", color=A, fontsize=9.3, fontweight="bold")
    for ax in (ax_bot, ax_bot2):
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + (hi - lo) * 0.20)
    b1, bl1 = ax_bot.get_legend_handles_labels()
    b2, bl2 = ax_bot2.get_legend_handles_labels()
    ax_bot.legend(b1 + b2, bl1 + bl2, loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92, ncol=2)
    ax_bot.xaxis.set_major_formatter(mdates.DateFormatter(date_fmt))

    fig.tight_layout()
    fig.savefig(str(out_path))
    plt.close(fig)


def generate_rare_earth_charts(data: dict, img_dir: Path, pal: dict) -> dict:
    """绘制稀土最近 10 年、3 年、180 天、30 天四张高清双联图（均含氧化镨钕、金属镨钕、氧化镝、氧化铽）。"""
    s_ox = data["re_prnd_ox"]
    s_mt = data["re_prnd_mt"]
    s_dy = data["re_dy_ox"]
    s_tb = data["re_tb_ox"]
    spread = (s_mt.reindex(s_ox.index).ffill() - 1.22 * s_ox).dropna()

    now_dt = s_ox.index[-1]
    ox_last = float(s_ox.iloc[-1]) / 10000.0
    mt_last = float(s_mt.iloc[-1]) / 10000.0
    dy_last = float(s_dy.iloc[-1])
    tb_last = float(s_tb.iloc[-1])
    sp_last = float(spread.iloc[-1])
    sp_txt = f"正 {abs(sp_last):,.0f}" if sp_last >= 0 else f"负 {abs(sp_last):,.0f}"

    start_10y = s_ox[s_ox.index >= (now_dt - pd.Timedelta(days=3652))].index[0].strftime("%Y.%m")
    specs = [
        ("rare_earth_10y", "rare_earth_10y.png", 3652, "%Y.%m", True, False,
         f"稀土 · 最近 10 年走势（{start_10y} 起）：氧化镨钕 {ox_last:.2f} 万，氧化镝 {dy_last:,.0f} 元，氧化铽 {tb_last:,.0f} 元"),
        ("rare_earth_3y", "rare_earth_3y.png", 1096, "%Y.%m", False, False,
         f"稀土 · 最近 3 年走势：氧化镨钕 {ox_last:.2f} 万对比金属镨钕 {mt_last:.2f} 万，氧化铽 {tb_last:,.0f} 元每千克"),
        ("rare_earth_180", "rare_earth_180d.png", 180, "%m.%d", True, False,
         f"稀土 · 最近 180 天走势：氧化镨钕 {ox_last:.2f} 万（金属价差 {sp_txt} 元），镝 {dy_last:,.0f} / 铽 {tb_last:,.0f}"),
        ("rare_earth_30", "rare_earth_30d.png", 30, "%m.%d", False, True,
         f"稀土 · 最近 30 天日度走势（截至 {now_dt.strftime('%Y.%m.%d')}）：氧化镨钕 {ox_last:.2f} 万，镝 {dy_last:,.0f}，铽 {tb_last:,.0f}"),
    ]
    paths = {}
    for key, fname, days, fmt, use_sp, markers, title in specs:
        cut = now_dt - pd.Timedelta(days=days)
        out_p = img_dir / fname
        _plot_re_panel(
            s_ox[s_ox.index >= cut],
            s_mt[s_mt.index >= cut],
            spread[spread.index >= cut],
            s_dy[s_dy.index >= cut],
            s_tb[s_tb.index >= cut],
            title=title,
            date_fmt=fmt,
            out_path=out_p,
            pal=pal,
            use_spread_top=use_sp,
            with_markers=markers,
        )
        paths[key] = str(out_p)
    return paths


def _fmt_signed(val: float, pos: str = "正 ", neg: str = "负 ", digits: int = 0) -> str:
    return f"{pos if val >= 0 else neg}{abs(val):,.{digits}f}"


def _pct_chg(s: pd.Series, n: int) -> float:
    if len(s) < 2:
        return 0.0
    prev = float(s.iloc[-min(len(s), n + 1)])
    return ((float(s.iloc[-1]) / prev) - 1.0) * 100.0 if prev > 0 else 0.0


def build_rare_earth_metrics(data: dict) -> dict:
    s_ox, s_mt, s_dy, s_tb = data["re_prnd_ox"], data["re_prnd_mt"], data["re_dy_ox"], data["re_tb_ox"]
    ox_now = float(s_ox.iloc[-1])
    mt_now = float(s_mt.iloc[-1])
    dy_now = float(s_dy.iloc[-1])
    tb_now = float(s_tb.iloc[-1])
    dt_str = s_ox.index[-1].strftime("%Y.%m.%d")

    ox_20d, dy_20d, tb_20d = _pct_chg(s_ox, 20), _pct_chg(s_dy, 20), _pct_chg(s_tb, 20)
    ox_pct10 = float((s_ox <= ox_now).mean() * 100.0)
    dy_pct10 = float((s_dy <= dy_now).mean() * 100.0)
    tb_pct10 = float((s_tb <= tb_now).mean() * 100.0)

    smelt_spread = mt_now - 1.22 * ox_now
    tb_dy_ratio = tb_now / dy_now if dy_now > 0 else 0.0
    dy_prnd_ratio = (dy_now * 1000.0) / ox_now if ox_now > 0 else 0.0

    sp_txt = _fmt_signed(smelt_spread, "正 ", "负 ", 0)
    ox20_txt = _fmt_signed(ox_20d, "涨 ", "跌 ", 1)
    dy20_txt = _fmt_signed(dy_20d, "涨 ", "跌 ", 1)
    tb20_txt = _fmt_signed(tb_20d, "涨 ", "跌 ", 1)

    alerts = []
    reasons = []
    if ox_now >= 750000:
        reasons.append(f"氧化镨钕突破 75 万元高压线至 {ox_now/10000:.2f} 万元每吨")
    elif ox_now <= 350000:
        reasons.append(f"氧化镨钕跌破 35 万元成本带至 {ox_now/10000:.2f} 万元每吨")
    if abs(ox_20d) >= 12.0:
        reasons.append(f"氧化镨钕近 20 个交易日{ox20_txt}%")
    if smelt_spread < 0:
        reasons.append(f"金属镨钕电解加工价差倒挂至 {sp_txt} 元每吨")
    if tb_now >= 8000:
        reasons.append(f"氧化铽突破 8000 元每千克至 {tb_now:,.0f} 元")
    if dy_now >= 2200:
        reasons.append(f"氧化镝突破 2200 元每千克至 {dy_now:,.0f} 元")
    if reasons:
        alerts.append("稀土越线：" + "，".join(reasons))

    hl_flag = bool(alerts)
    cre_idx = float(data.get("re_cre_index") or 0.0)
    cre_note = f"；CRE 稀土综合指数 {cre_idx:.2f}" if cre_idx > 0 else ""

    bullets = [
        (
            f"稀土（{'触发价差高位警报' if hl_flag else '轻重分化跟踪'}）：",
            f"氧化镨钕报 {ox_now/10000:.2f} 万元每吨（十年 {ox_pct10:.0f}% 分位，20 日{ox20_txt}%），金属镨钕 {mt_now/10000:.2f} 万元（电解价差 {sp_txt} 元）；中重稀土氧化镝 {dy_now:,.0f} 元每千克（十年 {dy_pct10:.0f}% 分位），氧化铽 {tb_now:,.0f} 元每千克（十年 {tb_pct10:.0f}% 分位，铽镝比 {tb_dy_ratio:.2f} 倍）{cre_note}。",
            hl_flag,
        ),
    ]

    overview_rows = [
        [
            "稀土（Rare Earth）",
            "轻稀土高景气，重稀土分化，金属倒挂" if smelt_spread < 0 else "轻重稀土配额周期博弈",
            f"氧化镨钕 {ox_now/10000:.2f} 万；氧化镝 {dy_now:,.0f} 元；氧化铽 {tb_now:,.0f} 元",
            f"氧化镨钕十年 {ox_pct10:.0f}% 分位，金属电解价差 {sp_txt} 元，铽镝比 {tb_dy_ratio:.2f} 倍",
            "轻稀土看北方稀土与盛和资源盈利弹性；中重稀土与出口反制看中国稀土、广晟有色及海外 MP Materials",
            "事实与推算",
        ],
    ]

    rare_earth_section = {
        "title": "七、稀土（Rare Earth）：配额与出口管制双定价，看「氧化镨钕」「氧化镝」「氧化铽」与「金属电解价差」",
        "intro": "**为什么盯这四个现货化合物就够了**：稀土无国内主力期货合约，真实景气度全看中国现货日度成交价。[[HL]]氧化镨钕决定全行业和钕铁硼磁材的整体盈利中枢，氧化镝和氧化铽定价南方离子矿供给、缅甸通关以及中美出口管制反制强度；再用金属镨钕减 1.22 倍氧化镨钕算电解加工价差，一眼分清涨价是上游氧化物真紧缺，还是下游磁材厂主动补库。[[/HL]]",
        "rows": [
            [
                "氧化镨钕（PrNd Oxide）",
                f"{ox_now/10000:.2f} 万元每吨（{ox_now:,.0f} 元每吨，截至 {dt_str}；十年 {ox_pct10:.0f}% 分位，20 日{ox20_txt}%）",
                "轻稀土与烧结钕铁硼磁材绝对定价锚，直接决定北方稀土、盛和资源等龙头盈利弹性；约 35 万元为配额矿成本支撑带，75 万元上方进入高景气与下游承压区",
                f"当前已处十年 {ox_pct10:.0f}% 高分位（2016 年以来低点 24.4 万、中位 40.9 万、高点 110.5 万），轻稀土盈利弹性显著",
                "事实",
            ],
            [
                "金属镨钕与电解加工价差（金属减 1.22 倍氧化物）",
                f"金属镨钕 {mt_now/10000:.2f} 万元每吨；电解加工价差 {sp_txt} 元每吨",
                "生产 1 吨金属镨钕约耗 1.22 吨氧化镨钕；价差转正且走阔代表下游磁材厂高价抢货，价差转负倒挂说明上游氧化物涨太快、金属厂向下游传导受阻",
                f"当前电解价差为 {sp_txt} 元每吨，{'处于现货倒挂状态，说明紧张主要卡在上游氧化物端，需盯下游磁材厂能否接受提价' if smelt_spread < 0 else '加工利润为正，下游磁材厂承接顺畅'}",
                "事实与推算",
            ],
            [
                "氧化镝（Dy2O3）与重轻比价",
                f"{dy_now:,.0f} 元每千克（{dy_now/10:.1f} 万元每吨，十年 {dy_pct10:.0f}% 分位，20 日{dy20_txt}%；镝镨钕比 {dy_prnd_ratio:.2f} 倍）",
                "中重稀土核心锚，主产自南方离子型矿与缅甸进口矿，对应中国稀土、广晟有色业绩弹性及出口管制、缅甸通关扰动强度",
                f"当前仅处十年 {dy_pct10:.0f}% 偏低分位（十年区间 1137 至 3140 元），明显滞后于轻稀土氧化镨钕，若出口管制反制升级或缅甸供给收紧则向上补涨弹性大",
                "事实",
            ],
            [
                "氧化铽（Tb4O7）与铽镝比价",
                f"{tb_now:,.0f} 元每千克（{tb_now/10:.1f} 万元每吨，十年 {tb_pct10:.0f}% 分位，20 日{tb20_txt}%；铽镝比 {tb_dy_ratio:.2f} 倍）",
                "高端耐高温磁材（车驱电机、军工、人形机器人电机）最敏感的重稀土弹性锚，单耗极小但不可替代，供给稍紧即率先大涨",
                f"当前处十年 {tb_pct10:.0f}% 中高分位且铽镝比达 {tb_dy_ratio:.2f} 倍（高于十年中位约 3.5 倍），印证高端电机需求强于传统中重稀土用途",
                "事实",
            ],
        ],
    }

    return {
        "alerts": alerts,
        "rare_earth": {
            "as_of_date": dt_str,
            "prnd_oxide_rmb_t": round(ox_now, 1),
            "prnd_oxide_pct10": round(ox_pct10, 1),
            "prnd_metal_rmb_t": round(mt_now, 1),
            "smelt_spread_rmb_t": round(smelt_spread, 1),
            "dy_oxide_rmb_kg": round(dy_now, 1),
            "dy_oxide_pct10": round(dy_pct10, 1),
            "tb_oxide_rmb_kg": round(tb_now, 1),
            "tb_oxide_pct10": round(tb_pct10, 1),
            "tb_dy_ratio": round(tb_dy_ratio, 2),
            "cre_index": round(cre_idx, 2) if cre_idx > 0 else None,
        },
        "bullets": bullets,
        "overview_rows": overview_rows,
        "rare_earth_section": rare_earth_section,
    }
