#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD087 Part 1: Build 50+ strict-PIT T0/Overnight/09:25 Auction features on ALL 452 days of Packet V2."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD086 = ROOT / "sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit"
PROD = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod"
OUT = Path(__file__).resolve().parent
for _p in (RD086, PROD):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rd086_p1_loader import COST_RT, POOLS_LIVE, SSOT_PQ, limit_up_thresh, load_csi300, load_daily_bars
from rd086_p1_scoring import score_v2_from_arrays
from rd086_p3_final_e2e_eval import load_caches, load_id_map
import anti_corr_radar as acr


def _safe_rho(x: list[float], y: list[float]) -> float:
    if len(x) < 4 or np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return np.nan
    v = spearmanr(x, y).statistic
    return float(v) if np.isfinite(v) else np.nan


def main() -> None:
    new_map = load_id_map(POOLS_LIVE)
    _, v2_c = load_caches()
    ssot = pd.read_parquet(SSOT_PQ)
    ssot = ssot[ssot["has_zsxq"] == True].sort_values("trade_date")
    buy_map = {str(r.trade_date)[:10]: str(r.buy_date)[:10] for r in ssot.itertuples(index=False)}
    mkt_map = {str(r.trade_date)[:10]: float(r.mkt_t1_gap) for r in ssot.itertuples(index=False)}
    pkts_v2 = json.loads((RD086 / "_cache_rd086_packets_v2.json").read_text(encoding="utf-8"))
    dates = sorted(d for d in buy_map if d in v2_c)

    acr.L3_POOLS_JSON = POOLS_LIVE
    mats = acr.load_daily_matrices(start_date="2024-11-15")
    all_codes = sorted({c for v in new_map.values() for c in v["codes"]})
    csi = load_csi300()
    bars_df, all_dts = load_daily_bars(all_codes)
    dt_idx = {d: i for i, d in enumerate(all_dts)}
    by_code = {
        c: {r.dt: (float(r.aopen), float(r.ahigh), float(r.alow), float(r.aclose), float(r.volume), float(r.amount or 0), float(r.mcap or 0))
            for r in g.itertuples(index=False)}
        for c, g in bars_df.groupby("code")
    }

    # Build strictly PIT V2 ledger sequence for streak calculation
    v2_ledger: list[dict] = []
    recs: list[dict] = []
    for dt in dates:
        bdt, mkt_g = buy_map[dt], mkt_map[dt]
        bulls = v2_c[dt]["parsed"]["bullish_tracks"]
        nid = bulls[0]
        if nid not in new_map:
            continue
        info = new_map[nid]
        ti, bi = dt_idx.get(dt), dt_idx.get(bdt)
        if ti is None or bi is None:
            continue
        codes = info["codes"]
        dt5 = all_dts[min(bi + 4, len(all_dts) - 1)]
        dt10 = all_dts[min(bi + 9, len(all_dts) - 1)]
        dt15 = all_dts[min(bi + 14, len(all_dts) - 1)]
        cb, c5, c10, c15 = csi.get(bdt, (0, 0)), csi.get(dt5, (0, 0)), csi.get(dt10, (0, 0)), csi.get(dt15, (0, 0))
        cd1 = (cb[1] / cb[0] - 1) * 100 if cb[0] > 0 else 0.0
        cd5 = (c5[1] / cb[0] - 1) * 100 if cb[0] > 0 and c5[1] > 0 else 0.0
        cd10 = (c10[1] / cb[0] - 1) * 100 if cb[0] > 0 and c10[1] > 0 else 0.0
        cd15 = (c15[1] / cb[0] - 1) * 100 if cb[0] > 0 and c15[1] > 0 else 0.0

        stk_rows, d1s, d5s, d10s, d15s, m15s, dd15s = [], [], [], [], [], [], []
        r5s, r10s, r20s, vr20s = [], [], [], []
        for c in codes:
            cm = by_code.get(c, {})
            pb, bb = cm.get(dt), cm.get(bdt)
            if not pb or not bb or pb[3] <= 0 or bb[0] <= 0 or bb[4] <= 0:
                continue
            g = (bb[0] / pb[3] - 1.0) * 100.0
            th = limit_up_thresh(c)
            is_yz = (g >= th) or (bb[0] == bb[1] == bb[2] and g >= th - 0.5)
            t0_r, is_t0_lu, t0_oc = np.nan, False, (pb[3] / pb[0] - 1.0) * 100.0 if pb[0] > 0 else np.nan
            if ti > 0:
                ppb = cm.get(all_dts[ti - 1])
                if ppb and ppb[3] > 0:
                    t0_r = (pb[3] / ppb[3] - 1.0) * 100.0
                    is_t0_lu = t0_r >= th
            for k_lag, arr_r in ((5, r5s), (10, r10s), (20, r20s)):
                if ti >= k_lag:
                    pk = cm.get(all_dts[ti - k_lag])
                    if pk and pk[3] > 0: arr_r.append((pb[3] / pk[3] - 1.0) * 100.0)
            # 20d avg amount for T0 volume ratio
            a_hist = [cm[all_dts[ti - j]][5] for j in range(1, 21) if ti - j >= 0 and all_dts[ti - j] in cm and cm[all_dts[ti - j]][5] > 0]
            if len(a_hist) >= 10 and pb[5] > 0:
                vr20s.append(pb[5] / float(np.mean(a_hist)))
            stk_rows.append((c, g, is_yz, t0_r, is_t0_lu, t0_oc, pb[5], pb[6]))
            if not is_yz:
                d1s.append((bb[3] / bb[0] - 1.0) * 100.0)
                for lst, dh in ((d5s, dt5), (d10s, dt10), (d15s, dt15)):
                    bh = cm.get(dh)
                    if bh and bh[3] > 0: lst.append((bh[3] / bb[0] - 1.0) * 100.0)
                hi_r, lo_r = -999.0, 999.0
                for k in range(min(15, len(all_dts) - bi)):
                    bk = cm.get(all_dts[bi + k])
                    if bk and bk[3] > 0:
                        rk = (bk[3] / bb[0] - 1.0) * 100.0
                        if rk > hi_r: hi_r = rk
                        if rk < lo_r: lo_r = rk
                if hi_r > -900: m15s.append(hi_r); dd15s.append(lo_r)

        if len(stk_rows) < 4 or not d5s:
            v2_ledger.append({"trade_date": dt, "bullish": [{"l3": info["l3"], "l1": info["l1"]}]})
            continue

        stk_rows.sort(key=lambda x: x[1], reverse=True)
        gaps = np.array([x[1] for x in stk_rows], dtype=float)
        yzs = np.array([x[2] for x in stk_rows], dtype=bool)
        amts = np.array([max(x[6], 0.0) for x in stk_rows], dtype=float)
        mcs = np.array([max(x[7], 0.0) for x in stk_rows], dtype=float)
        vt0 = [x for x in stk_rows if np.isfinite(x[3])]
        t0_rets = np.array([x[3] for x in vt0], dtype=float)
        t0_std = float(t0_rets.std(ddof=0)) if len(t0_rets) else 0.0
        t0_mean = float(t0_rets.mean()) if len(t0_rets) else 0.0
        t0_oc_m = float(np.nanmean([x[5] for x in stk_rows]))
        lu_gs = [x[1] for x in stk_rows if x[4]]
        lu_cnt = len(lu_gs)
        lu_med = float(np.median(lu_gs)) if lu_gs else np.nan
        t0_top3 = sorted(vt0, key=lambda x: x[3], reverse=True)[:3]
        t0_top3_gap = float(np.mean([x[1] for x in t0_top3])) if t0_top3 else np.nan
        t0_bot3 = sorted(vt0, key=lambda x: x[3])[:3]
        t0_bot3_gap = float(np.mean([x[1] for x in t0_bot3])) if t0_bot3 else np.nan
        t0_t1_rho = _safe_rho([x[3] for x in vt0], [x[1] for x in vt0])

        r5_m = float(np.mean(r5s)) if r5s else 0.0
        r10_m = float(np.mean(r10s)) if r10s else 0.0
        r20_m = float(np.mean(r20s)) if r20s else 0.0
        vr20_m = float(np.mean(vr20s)) if vr20s else 1.0
        radar = acr.compute_eod_radar(mats, dt, info["l3"], info["l1"], ledger_rows=v2_ledger)
        sv2 = score_v2_from_arrays(gaps, mcs, t0_std, lu_cnt, (None if np.isnan(lu_med) else lu_med), r20_m)

        # Compute cross-sectional stats
        mu, sd = float(gaps.mean()), float(gaps.std(ddof=0))
        q75, q50, q25 = np.percentile(gaps, [75, 50, 25])
        iqr = float(q75 - q25)
        bow = float((q75 + q25 - 2 * q50) / iqr) if iqr > 1e-6 else 0.0
        pos = np.maximum(gaps, 0.0)
        top1_sh = float(pos[0] / pos.sum()) if pos.sum() > 0.2 else 0.0
        mc_gap = float(np.sum(gaps * mcs) / mcs.sum()) if mcs.sum() > 0 else mu
        amt_gap = float(np.sum(gaps * amts) / amts.sum()) if amts.sum() > 0 else mu
        # Smallest-3 vs largest-3 open gap spread
        by_mc = sorted(stk_rows, key=lambda x: x[7])
        sm3_gap = float(np.mean([x[1] for x in by_mc[:3]]))
        lg3_gap = float(np.mean([x[1] for x in by_mc[-3:]]))
        # Opposite group T1 open gap
        og_codes = mats["grp_to_codes"].get(radar["og1"], [])
        og_gs = [(by_code[c][bdt][0] / by_code[c][dt][3] - 1) * 100 for c in og_codes if c in by_code and dt in by_code[c] and bdt in by_code[c] and by_code[c][dt][3] > 0 and by_code[c][bdt][0] > 0]
        og_gap = float(np.mean(og_gs)) if og_gs else mkt_g

        # Packet V2 overnight features
        pv = pkts_v2.get(dt, {})
        txt = pv.get("packet_text", "")
        p3_txt = txt[txt.find("【三、"):] if "【三、" in txt else ""
        # Check if track name or L1 keywords appeared in overnight Part 3
        l3_kws = [w for w in (info["l3"][:3], info["l3"][-3:], info["l1"][:3]) if len(w) >= 2]
        ov_mention = int(any(w in p3_txt for w in l3_kws))

        recs.append({
            "trade_date": dt, "buy_date": bdt, "yr": bdt[:4], "qtr": f"{bdt[:4]}Q{(int(bdt[5:7])-1)//3+1}",
            "l3": info["l3"], "l1": info["l1"], "g1": radar["g1"], "og1": radar["og1"],
            "n_stk": len(gaps), "n_yizi": int(yzs.sum()), "has_yizi": int(yzs.any()),
            # Radar / T0 regime features
            "rel_vr": float(radar["rel_vr"]), "t0_vr": vr20_m, "mk_vr": float(radar["mk_vr"]),
            "mkt_amt_t": float(radar["mkt_amt_t"]), "st_l1": int(radar["st_l1"]), "st_l3": int(radar["st_l3"]),
            "w_sharp": int(radar["w_sharp"]), "bw_hit": int(radar["bw_hit"]),
            "bw_a_cnt": int(radar["bw_a_cnt"]), "bw_b_cnt": int(radar["bw_b_cnt"]),
            "og_ex1": float(radar["og_ex1"]), "opp_l3_ex1": float(radar["opp_l3_ex1"]),
            "og_spark_z": float(radar["og_spark_z"]),
            "t0_mean": t0_mean, "t0_std": t0_std, "t0_oc": t0_oc_m, "lu_cnt": lu_cnt, "lu_pct": lu_cnt / len(gaps) * 100.0,
            "r5_prev": r5_m, "r10_prev": r10_m, "r20_prev": r20_m,
            "ov_mention": ov_mention, "n_ov_flash": int(pv.get("n_ov_flash", 0)), "n_ov_zs": int(pv.get("n_ov_zs", 0)),
            # 09:25 Auction microstructure features
            "mkt_gap": mkt_g, "t1_gap": mu, "t1_ex": mu - mkt_g, "og_ex_gap": og_gap - mkt_g,
            "t1_minus_og": mu - og_gap, "ex_top1_ex": float(gaps[1:].mean()) - mkt_g,
            "med_ex": float(q50) - mkt_g, "std_gap": sd, "iqr_gap": iqr, "bowley": bow,
            "top1_gap": float(gaps[0]), "top2_gap": float(gaps[1]), "top1_lead": float(gaps[0] - gaps[1]),
            "top1_pos_share": top1_sh, "tail_min": float(gaps[-1]),
            "mcap_minus_eq": mc_gap - mu, "amt_minus_eq": amt_gap - mu, "sm3_minus_lg3": sm3_gap - lg3_gap,
            "br_mkt": float((gaps > mkt_g).mean()), "br_ge1": float((gaps >= 1.0).mean()), "br_ge2": float((gaps >= 2.0).mean()),
            "lu_med_gap": lu_med, "t0_top3_gap": t0_top3_gap, "t0_bot3_gap": t0_bot3_gap,
            "t0_top3_minus_bot3": t0_top3_gap - t0_bot3_gap, "t0_t1_rho": t0_t1_rho,
            "gap_vs_t0": mu - t0_mean,
            "old_v2_score": sv2["v2"], "old_v2_tier": sv2["tier"],
            # Targets (buyable-only, 120bps RT net ex CSI300)
            "d1": float(np.mean(d1s)) - cd1 - COST_RT, "d5": float(np.mean(d5s)) - cd5 - COST_RT,
            "d10": float(np.mean(d10s)) - cd10 - COST_RT, "d15": float(np.mean(d15s)) - cd15 - COST_RT if d15s else np.nan,
            "max15": float(np.mean(m15s)), "dd15": float(np.mean(dd15s)),
        })
        v2_ledger.append({"trade_date": dt, "bullish": [{"l3": new_map[x]["l3"], "l1": new_map[x]["l1"]} for x in bulls[:2] if x in new_map]})

    out_df = pd.DataFrame(recs)
    out_df.to_parquet(OUT / "rd087_v2_452d_features.parquet", index=False)
    print(f"Saved {len(out_df)} rows x {len(out_df.columns)} cols to rd087_v2_452d_features.parquet")


if __name__ == "__main__":
    main()
