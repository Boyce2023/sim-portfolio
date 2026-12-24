#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD088 Part 1: Build 2Y x 217-L3 Track Panel with 35+ Untapped Strict-PIT Factors (LHB/Quant/Margin/Fund/IR-QA/US/ZSXQ)."""
from __future__ import annotations
import json, sqlite3, sys
from collections import defaultdict
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import spearmanr

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = ROOT / "sim-portfolio/data"
RD086 = ROOT / "sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(RD086))
from rd086_p1_loader import COST_RT, POOLS_LIVE, limit_up_thresh, load_csi300, load_daily_bars
from rd086_p3_final_e2e_eval import load_id_map

# Map L1 track names -> US overnight benchmark tickers (all strictly PIT: US close T0 = CST T1 05:00!)
US_L1_MAP: dict[str, list[str]] = {
    "海外AI算力与光模块": ["NVDA", "AVGO", "ANET", "COHR", "LITE", "TSM"],
    "国产算力与华为昇腾": ["NVDA", "AMD", "TSM", "SMCI"],
    "半导体设备材料与先进封装": ["ASML", "AMAT", "LRCX", "KLAC", "TSM"],
    "存储芯片与国产IC": ["MU", "WDC", "NVDA", "AMD"],
    "DeepSeek与AI大模型应用": ["MSFT", "GOOGL", "META", "PLTR", "APP"],
    "消费电子果链与AI端侧": ["AAPL", "QCOM", "AVGO"],
    "量子计算与网络安全": ["CRWD", "PANW", "IONQ", "MSFT"],
    "人形机器人与具身智能": ["TSLA", "NVDA", "ISRG"],
    "商业航天与卫星互联网": ["RKLB", "ASTS", "LMT", "RTX"],
    "低空经济与eVTOL": ["JOBY", "ACHR", "TSLA"],
    "固态电池与锂电材料": ["TSLA", "ALB", "SQM"],
    "光伏与风电": ["FSLR", "ENPH", "GEV"],
    "储能与电网出海": ["VRT", "ETN", "GEV", "PWR", "CEG"],
    "可控核聚变与核电": ["CEG", "VST", "CCJ", "OKLO"],
    "创新药与CXO": ["LLY", "NVO", "AMGN", "TMO", "DHR"],
    "AI医疗医疗器械与脑机接口": ["ISRG", "TMO", "DHR", "UNH"],
    "黄金与白银贵金属": ["NEM", "GOLD", "SLV", "GLD"],
    "铜铝工业金属": ["FCX", "SCCO", "AA"],
    "稀土永磁与战略小金属": ["MP", "FCX", "ALB"],
    "煤炭油气与能源开采": ["XOM", "CVX", "COP", "SLB"],
    "军工装备": ["LMT", "RTX", "NOC", "GD"],
    "汽车整车与智能驾驶": ["TSLA", "GM", "F"],
}


def load_us_overnight_map() -> dict[str, dict[str, tuple[float, float]]]:
    """Load US ticker daily 1d & 5d close returns indexed by US date string."""
    p_all = DATA / "us_price_db/all_daily.parquet"
    if not p_all.exists():
        return {}
    need = sorted({t for ts in US_L1_MAP.values() for t in ts})
    df = (
        pl.scan_parquet(p_all)
        .filter((pl.col("ticker").is_in(need)) & (pl.col("date").cast(pl.String) >= "2024-11-15"))
        .select(["ticker", "date", "close"])
        .collect()
        .to_pandas()
    )
    df["dt"] = df["date"].astype(str).str[:10]
    df = df.sort_values(["ticker", "dt"])
    out: dict[str, dict[str, tuple[float, float]]] = {}
    for tk, g in df.groupby("ticker"):
        c = g["close"].to_numpy(dtype=float)
        dts = g["dt"].to_numpy()
        r1 = np.full(len(c), np.nan); r5 = np.full(len(c), np.nan)
        r1[1:] = (c[1:] / np.maximum(c[:-1], 1e-9) - 1.0) * 100.0
        r5[5:] = (c[5:] / np.maximum(c[:-5], 1e-9) - 1.0) * 100.0
        out[str(tk)] = {str(dts[i]): (float(r1[i]), float(r5[i])) for i in range(len(c))}
    return out


def build_panel() -> pd.DataFrame:
    l3_map = load_id_map(POOLS_LIVE)
    code_to_l3: dict[str, list[str]] = defaultdict(list)
    for lid, info in l3_map.items():
        for c in info["codes"]:
            code_to_l3[c].append(lid)
    pool_codes = sorted(code_to_l3.keys())

    # 1) Load stock_flow_chip_pit.parquet ONLY for pool_codes & >=2024-12-01 (fast, low RAM!)
    sfc_cols = [
        "date", "code6", "mkt", "is_st", "listed_days", "open", "high", "low", "close", "pre_close",
        "ret", "open_ret", "intraday_ret", "amt_yi", "turn_pct", "float_mv_yi", "real_free_mcap_yi",
        "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high", "dist_ma20", "dist_ma60",
        "amt_20d_mean", "is_zt", "is_yizi", "streak", "seal_ratio", "first_seal_hhmm", "reopen_cnt",
        "lhb_inst_net_1d_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_lasa_buy_pct", "lhb_north_net_yi",
        "rzjme_yi", "rz_amt_share", "fund_cnt_strict_pit", "fund_cnt_qoq", "fund_hold_pct_float", "top50_pm_curr_yr_cnt",
    ]
    sfc = (
        pl.scan_parquet(DATA / "feature_store/stock_flow_chip_pit.parquet")
        .select(sfc_cols)
        .filter((pl.col("date") >= "2024-12-01") & (pl.col("code6").is_in(pool_codes)) & (~pl.col("is_st")) & (pl.col("mkt") != "30cm") & (pl.col("listed_days") > 5))
        .collect(engine="streaming")
        .to_pandas()
    )
    # Market daily total amt for rel_vr & amt_share
    mkt_df = (
        pl.scan_parquet(DATA / "feature_store/stock_flow_chip_pit.parquet")
        .select(["date", "amt_yi", "open_ret"])
        .filter(pl.col("date") >= "2024-11-15")
        .group_by("date")
        .agg([pl.col("amt_yi").sum().alias("mkt_amt"), pl.col("open_ret").mean().alias("mkt_open_ret")])
        .sort("date")
        .collect(engine="streaming")
        .to_pandas()
    )
    mkt_df["mkt_vr"] = mkt_df["mkt_amt"] / mkt_df["mkt_amt"].rolling(20, min_periods=10).mean().shift(1)
    mkt_map = {str(r.date): (float(r.mkt_amt), float(r.mkt_vr or 1.0), float(r.mkt_open_ret or 0.0) * 100.0) for r in mkt_df.itertuples(index=False)}
    all_dts = sorted(sfc["date"].astype(str).unique().tolist())
    dt_idx = {d: i for i, d in enumerate(all_dts)}
    eval_dts = [d for d in all_dts if "2025-02-13" <= d <= "2026-12-14"]

    # 2) Load ZSXQ stock counts, Broker reports, IR Q&A, and US overnight
    zs_pq = DATA / "feature_store/zsxq_stock_pit_features.parquet"
    zs_df = pl.scan_parquet(zs_pq).filter(pl.col("trade_date") >= "2024-12-01").collect().to_pandas()
    zs_by_dc: dict[tuple[str, str], tuple[int, int, int]] = {}
    for r in zs_df.itertuples(index=False):
        c6 = str(r.code6).zfill(6)
        if c6 in code_to_l3:
            zs_by_dc[(str(r.trade_date)[:10], c6)] = (int(r.eod_indep_cnt or 0), int(r.eod_price_hike_cnt or 0), int(r.eod_order_cat_cnt or 0))

    # IR Q&A counts by (trade_date_avail, code6)
    con_ir = sqlite3.connect(f"file:{DATA / 'cninfo_ir_qa_5y_pit.db'}?mode=ro", uri=True)
    ir_rows = con_ir.execute("SELECT substr(trade_date_avail,1,10), sec_code FROM ir_qa WHERE trade_date_avail >= '2024-12-01'").fetchall()
    con_ir.close()
    ir_by_dl3: dict[tuple[str, str], int] = defaultdict(int)
    for d_av, sc in ir_rows:
        for lid in code_to_l3.get(str(sc).zfill(6), []):
            ir_by_dl3[(str(d_av), lid)] += 1

    # Broker reports (base + delta)
    rep1 = pl.scan_parquet(DATA / "a_broker_reports_5y_pit.parquet").select(["publish_date", "code", "is_first_coverage"]).filter(pl.col("publish_date") >= "2024-12-01").collect().to_pandas()
    rep2_p = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy/_live_cache/em_reports_delta.parquet"
    if rep2_p.exists():
        rep2 = pl.scan_parquet(rep2_p).select(["publish_date", "code", "is_first_coverage"]).filter(pl.col("publish_date") >= "2024-12-01").collect().to_pandas()
        rep = pd.concat([rep1, rep2], ignore_index=True)
    else:
        rep = rep1
    rep_by_dl3: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for r in rep.itertuples(index=False):
        d_s, c6 = str(r.publish_date)[:10], str(r.code or "").strip().zfill(6)
        for lid in code_to_l3.get(c6, []):
            rep_by_dl3[(d_s, lid)][0] += 1
            if r.is_first_coverage: rep_by_dl3[(d_s, lid)][1] += 1

    us_map = load_us_overnight_map()
    csi = load_csi300()

    # 3) Fast forward-return lookup from a_daily.parquet (qfq-adjusted!)
    bars_df, b_dts = load_daily_bars(pool_codes, date_min="2025-01-01")
    b_idx = {d: i for i, d in enumerate(b_dts)}
    by_code = {
        c: {r.dt: (float(r.aopen), float(r.aclose), float(r.volume)) for r in g.itertuples(index=False)}
        for c, g in bars_df.groupby("code")
    }

    # Index sfc by date for fast per-day aggregation
    sfc_by_dt = {str(d): g for d, g in sfc.groupby("date", sort=False)}
    # Precompute daily L3 ZSXQ / IR / Rep rolling sums
    lids = sorted(l3_map.keys())
    T = len(all_dts)
    K = len(lids)
    l2k = {l: i for i, l in enumerate(lids)}
    zq_m = np.zeros((T, K)); zq_cat_m = np.zeros((T, K)); ir_m = np.zeros((T, K)); rep_m = np.zeros((T, K)); rep_fc_m = np.zeros((T, K))
    for (d_s, c6), (ic, ph, oc) in zs_by_dc.items():
        ti = dt_idx.get(d_s)
        if ti is None: continue
        for lid in code_to_l3[c6]:
            k = l2k[lid]
            zq_m[ti, k] += ic; zq_cat_m[ti, k] += (ph + oc)
    for (d_s, lid), cnt in ir_by_dl3.items():
        ti = dt_idx.get(d_s)
        if ti is not None and lid in l2k: ir_m[ti, l2k[lid]] += cnt
    for (d_s, lid), (rc, fc) in rep_by_dl3.items():
        ti = dt_idx.get(d_s)
        if ti is not None and lid in l2k:
            rep_m[ti, l2k[lid]] += rc; rep_fc_m[ti, l2k[lid]] += fc

    # Rolling sums for ZSXQ, IR, Rep
    def _roll_sum(mat: np.ndarray, w: int) -> np.ndarray:
        cs = np.cumsum(mat, axis=0)
        out = cs.copy()
        out[w:] = cs[w:] - cs[:-w]
        return out
    zq_3 = _roll_sum(zq_m, 3); zq_20 = _roll_sum(zq_m, 20); zq_cat_3 = _roll_sum(zq_cat_m, 3)
    ir_10 = _roll_sum(ir_m, 10); ir_60 = _roll_sum(ir_m, 60)
    rep_5 = _roll_sum(rep_m, 5); rep_fc_5 = _roll_sum(rep_fc_m, 5)

    # Assemble 217-track x 449-day panel!
    recs = []
    for tdt in eval_dts:
        ti = dt_idx[tdt]
        if ti + 1 >= len(all_dts): continue
        bdt = all_dts[ti + 1]
        bi = b_idx.get(bdt)
        if bi is None or bi + 9 >= len(b_dts): continue
        dt5, dt10 = b_dts[bi + 4], b_dts[bi + 9]
        cb, c5, c10 = csi.get(bdt, (0, 0)), csi.get(dt5, (0, 0)), csi.get(dt10, (0, 0))
        if cb[0] <= 0 or c5[1] <= 0: continue
        cd5 = (c5[1] / cb[0] - 1) * 100.0
        cd10 = (c10[1] / cb[0] - 1) * 100.0 if c10[1] > 0 else np.nan

        g_t0 = sfc_by_dt.get(tdt)
        if g_t0 is None or g_t0.empty: continue
        t0_by_c = {str(r.code6): r for r in g_t0.itertuples(index=False)}
        mkt_amt, mkt_vr, _ = mkt_map.get(tdt, (15000.0, 1.0, 0.0))
        _, _, mkt_g_bdt = mkt_map.get(bdt, (15000.0, 1.0, 0.0))

        # Precompute US overnight return for each L1 on tdt (strictly PIT: US date <= tdt closes <= bdt 05:00 CST!)
        us_l1_r1, us_l1_r5 = {}, {}
        for l1_nm, tks in US_L1_MAP.items():
            v1, v5 = [], []
            for tk in tks:
                um = us_map.get(tk, {})
                # Most recent US trading date <= tdt (within 4 cal days)
                hit = um.get(tdt)
                if hit is None:
                    ts_td = pd.Timestamp(tdt)
                    for lag in (1, 2, 3, 4):
                        hit = um.get((ts_td - pd.Timedelta(days=lag)).strftime("%Y-%m-%d"))
                        if hit is not None: break
                if hit is not None:
                    if np.isfinite(hit[0]): v1.append(hit[0])
                    if np.isfinite(hit[1]): v5.append(hit[1])
            us_l1_r1[l1_nm] = float(np.mean(v1)) if v1 else 0.0
            us_l1_r5[l1_nm] = float(np.mean(v5)) if v5 else 0.0

        for k, lid in enumerate(lids):
            info = l3_map[lid]
            rs_t0 = [t0_by_c[c] for c in info["codes"] if c in t0_by_c]
            if len(rs_t0) < 4: continue
            rets = np.array([float(r.ret) * 100.0 for r in rs_t0], dtype=float)
            amts = np.array([float(r.amt_yi) for r in rs_t0], dtype=float)
            a20s = np.array([max(float(r.amt_20d_mean or 0.01), 0.01) for r in rs_t0], dtype=float)
            mcs = np.array([max(float(r.float_mv_yi or 0.0), 0.0) for r in rs_t0], dtype=float)
            vol_r20 = float(amts.sum() / max(a20s.sum(), 0.01))
            rel_vr = vol_r20 / max(mkt_vr, 0.2)
            amt_sum = max(float(amts.sum()), 0.01)

            # T1 auction + buyable forward D5/D10
            gs, g_mcs, d5s, d10s = [], [], [], []
            for r in rs_t0:
                c = str(r.code6)
                cm = by_code.get(c, {})
                pb, bb = cm.get(tdt), cm.get(bdt)
                if not pb or not bb or pb[1] <= 0 or bb[0] <= 0 or bb[2] <= 0: continue
                g = (bb[0] / pb[1] - 1.0) * 100.0
                gs.append(g); g_mcs.append(max(float(r.float_mv_yi or 0.0), 0.0))
                if g < limit_up_thresh(c):
                    b5, b10 = cm.get(dt5), cm.get(dt10)
                    if b5 and b5[1] > 0: d5s.append((b5[1] / bb[0] - 1.0) * 100.0)
                    if b10 and b10[1] > 0: d10s.append((b10[1] / bb[0] - 1.0) * 100.0)
            if len(gs) < 4 or not d5s: continue
            ga, gma = np.array(gs), np.array(g_mcs)
            g_mu = float(ga.mean())
            g_mc = float(np.sum(ga * gma) / gma.sum()) if gma.sum() > 0 else g_mu

            # LHB & Margin & Positioning
            inst_bps = sum(float(r.lhb_inst_net_1d_yi or 0) for r in rs_t0) / amt_sum * 10000.0
            youzi_bps = sum(float(r.lhb_youzi_net_yi or 0) for r in rs_t0) / amt_sum * 10000.0
            quant_bps = sum(float(r.lhb_quant_net_yi or 0) for r in rs_t0) / amt_sum * 10000.0
            north_bps = sum(float(r.lhb_north_net_yi or 0) for r in rs_t0) / amt_sum * 10000.0
            lasa_vals = [float(r.lhb_lasa_buy_pct) for r in rs_t0 if pd.notna(r.lhb_lasa_buy_pct) and float(r.lhb_lasa_buy_pct) > 0]
            rz_bps = sum(float(r.rzjme_yi or 0) for r in rs_t0) / amt_sum * 10000.0
            rz_sh = float(np.nanmean([float(r.rz_amt_share) for r in rs_t0 if pd.notna(r.rz_amt_share)] or [0.0]))
            f_hold = float(np.nanmean([float(r.fund_hold_pct_float) for r in rs_t0 if pd.notna(r.fund_hold_pct_float)] or [0.0]))
            f_qoq = float(np.nanmean([float(r.fund_cnt_qoq) for r in rs_t0 if pd.notna(r.fund_cnt_qoq)] or [0.0]))
            zt_rs = [r for r in rs_t0 if bool(r.is_zt)]
            early_seal = sum(1 for r in zt_rs if pd.notna(r.first_seal_hhmm) and float(r.first_seal_hhmm) <= 1030) / max(len(zt_rs), 1) if zt_rs else 0.0
            reopen_avg = float(np.mean([float(r.reopen_cnt or 0) for r in rs_t0]))

            recs.append({
                "tdt": tdt, "bdt": bdt, "yr": bdt[:4], "qtr": f"{bdt[:4]}Q{(int(bdt[5:7])-1)//3+1}",
                "lid": lid, "l3": info["l3"], "l1": info["l1"], "n": len(rs_t0),
                # Group 1: Price/Vol/Structure
                "t0_mean": float(rets.mean()), "t0_std": float(rets.std(ddof=0)),
                "t0_oc": float(np.mean([float(r.intraday_ret or 0) * 100 for r in rs_t0])),
                "r5": float(np.nanmean([float(r.ret_5d or 0) * 100 for r in rs_t0])),
                "r10": float(np.nanmean([float(r.ret_10d or 0) * 100 for r in rs_t0])),
                "r20": float(np.nanmean([float(r.ret_20d or 0) * 100 for r in rs_t0])),
                "r60": float(np.nanmean([float(r.ret_60d or 0) * 100 for r in rs_t0])),
                "dd20": float(np.nanmean([float(r.dd_from_20d_high or 0) * 100 for r in rs_t0])),
                "dist_ma20": float(np.nanmean([float(r.dist_ma20 or 0) * 100 for r in rs_t0])),
                "dist_ma60": float(np.nanmean([float(r.dist_ma60 or 0) * 100 for r in rs_t0])),
                "amt_sh": amt_sum / max(mkt_amt, 1.0) * 100.0, "vol_r20": vol_r20, "rel_vr": rel_vr,
                "turn_avg": float(np.nanmean([float(r.turn_pct or 0) for r in rs_t0])),
                "zt_pct": len(zt_rs) / len(rs_t0) * 100.0, "lu_cnt": len(zt_rs),
                "early_seal": early_seal, "reopen_avg": reopen_avg,
                # Group 2: Smart money / Quant / Margin / Positioning
                "inst_bps": inst_bps, "youzi_bps": youzi_bps, "quant_bps": quant_bps, "north_bps": north_bps,
                "lasa_pct": float(np.mean(lasa_vals)) if lasa_vals else 0.0,
                "rz_bps": rz_bps, "rz_sh": rz_sh, "f_hold": f_hold, "f_qoq": f_qoq,
                # Group 3: Catalyst / ZSXQ / IR-QA / Broker
                "zq_3d": float(zq_3[ti, k]), "zq_accel": float((zq_3[ti, k] / 3.0) / max(zq_20[ti, k] / 20.0, 0.2)),
                "zq_cat_3d": float(zq_cat_3[ti, k]),
                "ir_10d": float(ir_10[ti, k]), "ir_accel": float((ir_10[ti, k] / 10.0) / max(ir_60[ti, k] / 60.0, 0.05)),
                "rep_5d": float(rep_5[ti, k]), "rep_fc_5d": float(rep_fc_5[ti, k]),
                # Group 4: US Overnight Mapping
                "us_r1": us_l1_r1.get(info["l1"], 0.0), "us_r5": us_l1_r5.get(info["l1"], 0.0),
                # Group 5: 09:25 Live Auction Microstructure
                "t1_ex": g_mu - mkt_g_bdt, "ex1_ex": float(np.sort(ga)[:-1].mean()) - mkt_g_bdt,
                "std_gap": float(ga.std(ddof=0)), "mcap_minus_eq": g_mc - g_mu,
                "br_ge1": float((ga >= 1.0).mean()), "br_ge2": float((ga >= 2.0).mean()),
                "top2_gap": float(np.sort(ga)[-2]),
                # Targets
                "d5": float(np.mean(d5s)) - cd5 - COST_RT,
                "d10": (float(np.mean(d10s)) - cd10 - COST_RT) if d10s and np.isfinite(cd10) else np.nan,
            })

    pdf = pd.DataFrame(recs)
    pdf.to_parquet(OUT / "rd088_217track_2y_panel.parquet", index=False)
    print(f"Built panel: {len(pdf)} track-days ({pdf['bdt'].nunique()} days x ~{len(pdf)//max(pdf['bdt'].nunique(),1)} tracks)")

    # Cross-sectional daily IC scan across ALL 40 factors (2025 vs 2026!)
    fcols = [c for c in pdf.columns if c not in ("tdt", "bdt", "yr", "qtr", "lid", "l3", "l1", "n", "d5", "d10")]
    res = []
    for c in fcols:
        ics25, ics26, ic10s = [], [], []
        for (yr, _dt), grp in pdf.groupby(["yr", "bdt"], sort=False):
            sub = grp[[c, "d5", "d10"]].dropna(subset=[c, "d5"])
            if len(sub) < 50 or sub[c].nunique() < 4: continue
            v = spearmanr(sub[c], sub["d5"]).statistic
            if np.isfinite(v):
                (ics25 if yr == "2025" else ics26).append(float(v))
            s10 = sub.dropna(subset=["d10"])
            if len(s10) >= 50:
                v10 = spearmanr(s10[c], s10["d10"]).statistic
                if np.isfinite(v10): ic10s.append(float(v10))
        all_ic = ics25 + ics26
        if not all_ic: continue
        mu, sd = float(np.mean(all_ic)), float(np.std(all_ic, ddof=1))
        m25, m26 = float(np.mean(ics25)) if ics25 else 0.0, float(np.mean(ics26)) if ics26 else 0.0
        res.append((c, mu, mu / max(sd, 1e-6), m25, m26, float(np.mean(ic10s)) if ic10s else 0.0, m25 * m26 > 0))
    res.sort(key=lambda x: abs(x[2]), reverse=True)
    print("\n=== RD088 ALL 40-FACTOR DAILY CROSS-SECTIONAL IC ON 217 TRACKS (SORTED BY |IC_IR|, * = BOTH YEARS SAME SIGN) ===")
    for c, mu, ir, m25, m26, m10, ss in res:
        mk = "*" if ss else " "
        print(f"  {mk} {c:15s} | IC_D5={mu:+.4f} (IR={ir:+.3f}) | 25={m25:+.4f} 26={m26:+.4f} | IC_D10={m10:+.4f}")


if __name__ == "__main__":
    build_panel()
