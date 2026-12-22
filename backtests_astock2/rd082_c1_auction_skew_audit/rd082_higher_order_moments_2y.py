#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD082 Full 2Y (24m) Cross-Sectional Auction Microstructure & Higher-Order Moments Audit."""
from __future__ import annotations
import sys
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/rd082_c1_auction_skew_audit"))
from rd082_c1_mean_vs_median_2y import DAILY_PQ, SSOT_PQ, load_csi300, load_pools, _limit_up_thresh

OUT_DIR = Path(__file__).resolve().parent


def build_full_microstructure_table() -> pd.DataFrame:
    sig = pd.read_parquet(SSOT_PQ)
    pools = load_pools()
    csi = load_csi300()
    needed = sorted({c for nm in sig["l3_name_1"].unique() for c in pools.get(nm, [])})
    con = duckdb.connect(":memory:")
    c_in = ",".join(f"'{c}'" for c in needed)
    df = con.execute(f"""
        SELECT strftime(date, '%Y-%m-%d') AS dt, substr(ticker, 1, 6) AS code,
               open / NULLIF(qfq_factor, 0) AS aopen,
               close / NULLIF(qfq_factor, 0) AS aclose,
               volume, amount, close * oshare AS mcap
        FROM read_parquet('{DAILY_PQ}')
        WHERE date >= '2024-12-20' AND substr(ticker, 1, 6) IN ({c_in})
        ORDER BY code, dt
    """).df()
    all_dts = sorted(df["dt"].unique())
    dt_idx = {d: i for i, d in enumerate(all_dts)}
    by_code = {
        c: {
            r.dt: (float(r.aopen), float(r.aclose), float(r.volume), float(r.amount or 0.0), float(r.mcap or 0.0))
            for r in g.itertuples(index=False)
        }
        for c, g in df.groupby("code")
    }
    return _compute_all_days(sig, pools, by_code, all_dts, dt_idx, csi)


def _safe_spearman(x: list[float], y: list[float]) -> float:
    if len(x) < 4 or np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return np.nan
    val = spearmanr(x, y).statistic
    return float(val) if np.isfinite(val) else np.nan


def _compute_all_days(sig, pools, by_code, all_dts, dt_idx, csi) -> pd.DataFrame:
    recs = []
    for r in sig.itertuples(index=False):
        tdt, bdt = str(r.trade_date)[:10], str(r.buy_date)[:10]
        ti, bi = dt_idx.get(tdt), dt_idx.get(bdt)
        codes = pools.get(r.l3_name_1, [])
        if ti is None or bi is None or not codes:
            continue
        dt_d5 = all_dts[min(bi + 4, len(all_dts) - 1)]
        dt_d10 = all_dts[min(bi + 9, len(all_dts) - 1)]
        rows_stk, d1s, d5s, d10s = [], [], [], []
        for c in codes:
            cm = by_code.get(c, {})
            pb, bb = cm.get(tdt), cm.get(bdt)
            if not pb or not bb or pb[1] <= 0 or bb[0] <= 0 or bb[2] <= 0:
                continue
            gap = (bb[0] / pb[1] - 1.0) * 100.0
            t0_r = np.nan
            is_lu = False
            if ti > 0:
                ppb = cm.get(all_dts[ti - 1])
                if ppb and ppb[1] > 0:
                    t0_r = (pb[1] / ppb[1] - 1.0) * 100.0
                    is_lu = t0_r >= _limit_up_thresh(c)
            rows_stk.append((c, gap, t0_r, is_lu, pb[3], pb[4]))
            if gap < _limit_up_thresh(c):
                d1s.append((bb[1] / bb[0] - 1.0) * 100.0)
                b5, b10 = cm.get(dt_d5), cm.get(dt_d10)
                if b5 and b5[1] > 0: d5s.append((b5[1] / bb[0] - 1.0) * 100.0)
                if b10 and b10[1] > 0: d10s.append((b10[1] / bb[0] - 1.0) * 100.0)
        if len(rows_stk) < 4:
            continue
        rows_stk.sort(key=lambda x: x[1], reverse=True)
        arr = np.array([x[1] for x in rows_stk], dtype=float)
        n = len(arr)
        mu, sd = float(arr.mean()), float(arr.std(ddof=0))
        med = float(np.median(arr))
        q75, q25 = float(np.percentile(arr, 75)), float(np.percentile(arr, 25))
        iqr = q75 - q25
        skew3 = float(np.mean(((arr - mu) / sd) ** 3)) if sd > 1e-6 else 0.0
        kurt4 = float(np.mean(((arr - mu) / sd) ** 4) - 3.0) if sd > 1e-6 else 0.0
        bowley = float((q75 + q25 - 2 * med) / iqr) if iqr > 1e-6 else 0.0
        top1_lead = float(arr[0] - arr[1])
        rest_mu, rest_sd = float(arr[1:].mean()), float(arr[1:].std(ddof=0))
        top1_z = float((arr[0] - rest_mu) / (rest_sd + 0.5))
        pos = np.maximum(arr, 0.0)
        pos_sum = float(pos.sum())
        top1_pos_share = float(pos[0] / pos_sum) if pos_sum > 0.2 else 0.0
        hhi_pos = float(np.sum((pos / pos_sum) ** 2)) if pos_sum > 0.2 else 1.0
        n_eff_ratio = (1.0 / hhi_pos) / n if hhi_pos > 0 else 0.0
        mkt = float(r.mkt_t1_gap)
        mean_ex = mu - mkt
        snr = mean_ex / (sd + 0.5)
        mcaps = np.array([max(x[5], 0.0) for x in rows_stk], dtype=float)
        amts = np.array([max(x[4], 0.0) for x in rows_stk], dtype=float)
        mcap_gap = float(np.sum(arr * mcaps) / mcaps.sum()) if mcaps.sum() > 0 else mu
        amt_gap = float(np.sum(arr * amts) / amts.sum()) if amts.sum() > 0 else mu
        valid_t0 = [x for x in rows_stk if np.isfinite(x[2])]
        t0_mean = float(np.mean([x[2] for x in valid_t0])) if valid_t0 else np.nan
        t0_std = float(np.std([x[2] for x in valid_t0])) if valid_t0 else np.nan
        t0_t1_rho = _safe_spearman([x[2] for x in valid_t0], [x[1] for x in valid_t0])
        t0_top3 = sorted(valid_t0, key=lambda x: x[2], reverse=True)[:3]
        t0_top3_gap = float(np.mean([x[1] for x in t0_top3])) if t0_top3 else np.nan
        t0_top3_med = float(np.median([x[1] for x in t0_top3])) if t0_top3 else np.nan
        lu_gaps = [x[1] for x in rows_stk if x[3]]
        csi_b, csi_5, csi_10 = csi.get(bdt, (0, 0)), csi.get(dt_d5, (0, 0)), csi.get(dt_d10, (0, 0))
        c_d1 = (csi_b[1] / csi_b[0] - 1) * 100 if csi_b[0] > 0 else 0.0
        c_d5 = (csi_5[1] / csi_b[0] - 1) * 100 if csi_b[0] > 0 and csi_5[1] > 0 else 0.0
        c_d10 = (csi_10[1] / csi_b[0] - 1) * 100 if csi_b[0] > 0 and csi_10[1] > 0 else 0.0
        recs.append({
            "trade_date": tdt, "buy_date": bdt, "ym": r.ym, "yr": r.ym[:4], "has_zsxq": bool(r.has_zsxq),
            "l3_name": r.l3_name_1, "group": r.group_1, "pre_alert": bool(r.pre_alert),
            "rel_vr": float(r.rel_vr), "rel_vr_climax": bool(r.rel_vr_climax), "c1_buy": bool(r.c1_buy),
            "n_stk": n, "mean_ex": mean_ex, "med_ex": med - mkt, "std_gap": sd, "iqr_gap": iqr,
            "range_gap": float(arr[0] - arr[-1]), "snr": snr, "skew3": skew3, "kurt4": kurt4, "bowley": bowley,
            "top1_gap": float(arr[0]), "top1_lead": top1_lead, "top1_z": top1_z,
            "top1_pos_share": top1_pos_share, "hhi_pos": hhi_pos, "n_eff_ratio": n_eff_ratio,
            "n_ge2": int((arr >= 2.0).sum()), "n_ge1": int((arr >= 1.0).sum()),
            "pct_above_mean": float((arr > mu).mean()), "top23_ex": float(arr[1:3].mean() - mkt),
            "tail_min": float(arr[-1]), "mcap_gap_ex": mcap_gap - mkt, "mcap_minus_eq": mcap_gap - mu,
            "amt_gap_ex": amt_gap - mkt, "amt_minus_eq": amt_gap - mu,
            "t0_mean": t0_mean, "t0_std": t0_std, "t0_t1_rho": t0_t1_rho,
            "t0_top3_gap": t0_top3_gap, "t0_top3_med": t0_top3_med,
            "lu_cnt": len(lu_gaps), "lu_med_gap": float(np.median(lu_gaps)) if lu_gaps else np.nan,
            "d1": float(np.mean(d1s)) if d1s else np.nan, "d1_ex300": float(np.mean(d1s)) - c_d1 if d1s else np.nan,
            "d5": float(r.track_d5), "d5_ex300": float(np.mean(d5s)) - c_d5 if d5s else np.nan,
            "d10": float(r.track_d10), "d10_ex300": float(np.mean(d10s)) - c_d10 if d10s else np.nan,
            "max15": float(r.track_max15), "dd15": float(r.track_dd15),
        })
    return pd.DataFrame(recs)


def factor_scan(df: pd.DataFrame, title: str, cols: list[str]) -> None:
    print(f"\n==================== {title} (n={len(df)}) ====================")
    print(f"{'因子':<16} {'IC_D5':>6} {'25IC':>6} {'26IC':>6} | {'Q1_D5':>6} {'Q2_D5':>6} {'Q3_D5':>6} {'Q3-Q1':>6} | {'Q1_D10':>6} {'Q3_D10':>6} {'D10差':>6} | {'Q1_DD':>6} {'Q3_DD':>6} | {'月胜':>5}")
    for c in cols:
        s = df[[c, "d5", "d10", "d5_ex300", "dd15", "yr", "ym"]].dropna()
        if len(s) < 30 or s[c].nunique() < 4:
            continue
        ic = spearmanr(s[c], s["d5"]).statistic
        s25, s26 = s[s["yr"] == "2025"], s[s["yr"] == "2026"]
        ic25 = spearmanr(s25[c], s25["d5"]).statistic if len(s25) >= 15 else np.nan
        ic26 = spearmanr(s26[c], s26["d5"]).statistic if len(s26) >= 15 else np.nan
        q = pd.qcut(s[c].rank(method="first"), 3, labels=["Q1", "Q2", "Q3"])
        g = s.groupby(q, observed=False)
        q1_5, q2_5, q3_5 = g["d5"].mean().loc["Q1"], g["d5"].mean().loc["Q2"], g["d5"].mean().loc["Q3"]
        q1_10, q3_10 = g["d10"].mean().loc["Q1"], g["d10"].mean().loc["Q3"]
        q1_dd, q3_dd = g["dd15"].mean().loc["Q1"], g["dd15"].mean().loc["Q3"]
        # Monthly IC consistency (sign matches full IC)
        m_ok, m_tot = 0, 0
        for _, mg in s.groupby("ym"):
            if len(mg) >= 5 and mg[c].nunique() >= 3:
                mic = spearmanr(mg[c], mg["d5"]).statistic
                if np.isfinite(mic):
                    m_tot += 1
                    if (mic > 0) == (ic > 0):
                        m_ok += 1
        print(f"{c:<16} {ic:+6.3f} {ic25:+6.3f} {ic26:+6.3f} | {q1_5:+6.2f} {q2_5:+6.2f} {q3_5:+6.2f} {q3_5-q1_5:+6.2f} | {q1_10:+6.2f} {q3_10:+6.2f} {q3_10-q1_10:+6.2f} | {q1_dd:+6.2f} {q3_dd:+6.2f} | {m_ok:2d}/{m_tot:<2d}")


def bucket_report(df: pd.DataFrame, title: str, col: str, bins, labels) -> None:
    print(f"\n--- {title} ({col}) ---")
    s = df.dropna(subset=[col]).copy()
    s["b"] = pd.cut(s[col], bins=bins, labels=labels, include_lowest=True)
    for lb in labels:
        g = s[s["b"] == lb]
        if len(g) == 0:
            continue
        y25, y26 = g[g["yr"] == "2025"], g[g["yr"] == "2026"]
        print(
            f"  {str(lb):<22} n={len(g):3d} | D1={g['d1'].mean():+5.2f}% "
            f"| D5={g['d5'].mean():+5.2f}%(超300 {g['d5_ex300'].mean():+5.2f}%,胜{(g['d5']>0).mean()*100:4.1f}%) "
            f"| D10={g['d10'].mean():+5.2f}%(超300 {g['d10_ex300'].mean():+5.2f}%) "
            f"| DD={g['dd15'].mean():+5.2f}% | 25/26 D5={y25['d5'].mean() if len(y25) else np.nan:+5.2f}/{y26['d5'].mean() if len(y26) else np.nan:+5.2f}"
        )


def main() -> None:
    df = build_full_microstructure_table()
    df.to_parquet(OUT_DIR / "rd082_microstructure_2y.parquet", index=False)
    print(f"Built rd082_microstructure_2y.parquet: rows={len(df)} | c1_buy={df['c1_buy'].sum()}")

    cols = [
        "mean_ex", "med_ex", "std_gap", "iqr_gap", "range_gap", "snr",
        "skew3", "kurt4", "bowley", "top1_gap", "top1_lead", "top1_z",
        "top1_pos_share", "hhi_pos", "n_eff_ratio", "n_ge2", "n_ge1",
        "pct_above_mean", "top23_ex", "tail_min",
        "mcap_gap_ex", "mcap_minus_eq", "amt_gap_ex", "amt_minus_eq",
        "t0_mean", "t0_std", "t0_t1_rho", "t0_top3_gap", "t0_top3_med",
        "lu_cnt", "lu_med_gap",
    ]
    factor_scan(df, "ALL 474 DAYS (24m)", cols)
    factor_scan(df[df["c1_buy"]], "C1_BUY 263 DAYS (24m)", cols)

    c1 = df[df["c1_buy"]]
    bucket_report(c1, "1. 过+2%个股家数（0 vs 只有1只孤狼 vs 2-3只梯队 vs >=4只普高）", "n_ge2", [-1, 0, 1, 3, 99], ["0只(平开启动)", "只有1只孤狼(今天!)", "2至3只真梯队", ">=4只一致普高"])
    bucket_report(c1, "2. 截面标准差 std_gap（方差/波动性）", "std_gap", [-1, 1.0, 2.0, 3.0, 99], ["<1.0% 低离散", "1.0-2.0% 温和", "2.0-3.0% 较散(今2.28)", ">=3.0% 撕裂"])
    bucket_report(c1, "3. 三阶偏度 skew3", "skew3", [-99, 0.5, 1.5, 2.5, 99], ["<=0.5 对称/左偏", "0.5-1.5 轻右偏", "1.5-2.5 强右偏", ">=2.5 极度单点(今2.99)"])
    bucket_report(c1, "4. 四阶峰度 kurt4", "kurt4", [-99, 0.0, 3.0, 6.0, 99], ["<=0 平顶", "0-3 温和", "3-6 尖峰", ">=6 极端突刺(今8.1)"])
    bucket_report(c1, "5. 第1名领先第2名断层 top1_lead", "top1_lead", [-1, 1.0, 3.0, 5.0, 99], ["<1% 紧咬", "1-3% 正常领涨", "3-5% 明显领先", ">=5% 断层孤狼(今6.67)"])
    bucket_report(c1, "6. 第1名占全池正涨幅比例 top1_pos_share", "top1_pos_share", [-1, 0.25, 0.45, 0.60, 2], ["<25% 全面开花", "25-45% 梯队", "45-60% 偏集中", ">=60% 单票扛(今61%)"])
    bucket_report(c1, "7. 市值加权 vs 等权差 mcap_minus_eq（中军动不动）", "mcap_minus_eq", [-99, -0.5, -0.1, 0.2, 99], ["<-0.5% 纯小票拉(今-0.6)", "-0.5至-0.1% 小票略强", "-0.1至+0.2% 均衡", ">=+0.2% 中军领涨"])
    bucket_report(c1, "8. 成交额加权 vs 等权差 amt_minus_eq（昨日放量主战票动不动）", "amt_minus_eq", [-99, -0.5, 0.0, 0.5, 99], ["<-0.5% 主战票哑火", "-0.5至0% 偏弱", "0至+0.5% 正常", ">=+0.5% 核心承接强"])
    bucket_report(c1, "9. 昨日涨停股今日竞价中位溢价 lu_med_gap", "lu_med_gap", [-99, 0.5, 2.0, 5.0, 99], ["<+0.5% 昨板无溢价(今0.1)", "+0.5至+2% 弱溢价", "+2至+5% 健康溢价", ">=+5% 高潮抢筹"])
    bucket_report(c1, "10. 昨日涨幅前3名今日竞价均开 t0_top3_gap", "t0_top3_gap", [-99, 0.0, 1.5, 4.0, 99], ["<0% 昨强今核", "0至+1.5% 温和", "+1.5至+4% 强势延续", ">=+4% 过热加速"])
    bucket_report(c1, "11. 昨今池内涨幅秩相关 t0_t1_rho", "t0_t1_rho", [-2, 0.0, 0.3, 0.6, 2], ["<=0 高低切换", "0-0.3 弱延续", "0.3-0.6 健康延续", ">=0.6 强一致"])
    bucket_report(c1, "12. 池内最差核按钮深度 tail_min", "tail_min", [-99, -3.0, -1.5, -0.5, 99], ["<-3% 有大核按钮", "-3至-1.5% 局部砸盘", "-1.5至-0.5% 正常(今-1.1)", ">=-0.5% 全池无弱股"])


if __name__ == "__main__":
    main()
