#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w7a_step4_audits.py — 6-bin IS/VAL/VAULT monotonicity, paired horizon summary & 2024-12-31 trunc simulation check."""
from __future__ import annotations

import gc
from typing import Any

import numpy as np
import pandas as pd

from _w7a_common import CACHE_DIR, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO, compute_6bin_mono, gcol, load_unified_hub, pwl
from _w7a_graft_lib import build_w6b_queue, compute_base_scores, graft_delta, load_w7a_tags, patch_w7a_exit
from _w7a_step4_helpers import run_full_case


def compute_w6b_6bin_all_regimes(df_w6b: pd.DataFrame, hub: dict[str, Any], sc_base: np.ndarray, sc_graft: np.ndarray) -> dict[str, Any]:
    d2i, t2m, ao, ht, T = hub["d2i"], hub["t2m"], hub["ao"], hub["ht"], int(hub["T"])
    n = len(df_w6b)
    r10 = np.full(n, np.nan, dtype=np.float64)
    sds = df_w6b["t2_date"].astype(str).to_numpy()
    tks = df_w6b["ticker"].astype(str).to_numpy()
    ok_arr = df_w6b["w6b_ok"].to_numpy(bool)
    for i in range(n):
        if not ok_arr[i]:
            continue
        et = d2i.get(sds[i][:10], -1)
        m = t2m.get(tks[i], -1)
        if et < 0 or m < 0 or not ht[et, m] or ao[et, m] <= 0:
            continue
        xt = min(et + 10, T - 1)
        while xt < T - 1 and (not ht[xt, m] or not np.isfinite(ao[xt, m]) or ao[xt, m] <= 0):
            xt += 1
        if xt > et and ht[xt, m] and ao[xt, m] > 0:
            r10[i] = float(ao[xt, m] / ao[et, m] - 1.003)

    sd = df_w6b["sig_date"].astype(str).to_numpy()
    regs = {
        "IS": sd <= IS_HI,
        "VAL_EX924": (sd >= VAL_LO) & (sd <= VAL_HI) & ~((sd >= "2024-09-24") & (sd <= "2024-10-10")),
        "VAULT": sd >= VLT_LO,
        "OOS_VAL_VAULT": sd >= VAL_LO,
    }
    out = {}
    for nm, sc in [("W6B_Base", sc_base), ("W6B_G7_PolTech", sc_graft)]:
        out[nm] = {rn: compute_6bin_mono(sc[m], r10[m]) for rn, m in regs.items()}
    return out


def compute_paired_horizon_full(hub: dict[str, Any], siphon: dict[str, Any], tags: dict, dfs: dict[str, pd.DataFrame], bsc: dict[str, np.ndarray]) -> dict[str, Any]:
    import w5_sim_engine as sim_e
    d2i, t2m, ao, ht, T = hub["d2i"], hub["t2m"], hub["ao"], hub["ht"], int(hub["T"])
    TH = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0, "W6B": 59.0}
    H0 = {"S1": 15, "S2": 10, "S3": 10, "S4": 20, "W6B": 10}
    out = {}
    for fam, af, pr in [("W6B", ("W6B",), ("W6B",)), ("S2", ("S2",), ("S2",)), ("S3", ("S3",), ("S3",))]:
        q_v3 = {fam: sim_e.build_fam_queue_w5(dfs[fam.lower()].assign(sc_run=bsc[fam.lower()]), fam, hub, "sc_run", TH[fam], end_cutoff=VLT_HI)} if fam != "W6B" else {}
        sq = {"W6B": build_w6b_queue(dfs["w6b"], hub, bsc["w6b"], min_thr=59.0)} if fam == "W6B" else None
        res = sim_e.run_w5_sim(hub, siphon, q_v3, tags, sq, af, IS_LO, VLT_HI, 30.0, "fusion", TH, {"mode": "FIXED", "holds": H0}, {"mode": "FIXED"}, None, prio_order=pr)
        df_f = dfs[fam.lower()]
        dc = "sig_date" if fam == "W6B" else "date"
        kmap = {(str(r[dc])[:10], str(r["ticker"])): (float(r["pol_amp_tech_match"]), float(r["pol_amp_super_score"])) for _, r in df_f.iterrows()}
        recs = []
        for r in res["trades"].itertuples(index=False):
            et, m, pin = int(r.ent_t), t2m.get(str(r.ticker), -1), float(r.entry_adj_px)
            tm, sup = kmap.get((str(r.signal_date)[:10], str(r.ticker)), (0.0, 0.0))
            row = {"pol": (sup >= 3.0) or (tm > 0), "is_vlt": str(r.entry_date) >= VLT_LO}
            for h in (5, 10, 15, 20):
                xt = min(et + h, T - 1)
                while xt < T - 1 and (not ht[xt, m] or not np.isfinite(ao[xt, m]) or ao[xt, m] <= 0):
                    xt += 1
                row[f"r{h}"] = float(ao[xt, m] / pin - 1.003) * 100.0 if (m >= 0 and ht[xt, m] and ao[xt, m] > 0) else np.nan
            recs.append(row)
        rdf = pd.DataFrame(recs)
        res_f = {}
        for sub_nm, sub in [("ALL_21_26", rdf), ("VAULT_25_26", rdf[rdf["is_vlt"]])]:
            res_f[sub_nm] = {str(flg): {"n": int(len(g)), **{f"r{h}": round(float(g[f"r{h}"].mean()), 2) for h in (5, 10, 15, 20)}} for flg, g in sub.groupby("pol")}
        out[fam] = res_f
    return out


def verify_trunc_2024_sim(ref_curves: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """Run independent 2024-12-31 physically truncated simulation and verify max_diff == 0.0 on daily_ret."""
    patch_w7a_exit(True)
    hub_t, siph_t = load_unified_hub("2024-12-31")
    dfs_t = {f: pd.read_parquet(CACHE_DIR / f"s3p_trunc_{f}.parquet") for f in ("s1", "s2", "s3", "s4", "w6b")}
    tags_t = load_w7a_tags(hub_t, dfs_t)
    bsc_t = compute_base_scores(dfs_t, hub_t)
    d2i, t2m = hub_t["d2i"], hub_t["t2m"]
    TH0 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0, "W6B": 59.0}
    H0 = {"S1": 15, "S2": 10, "S3": 10, "S4": 20, "W6B": 10}

    m_pol = (dfs_t["s2"]["pol_amp_super_score"] >= 3.0) | (dfs_t["s2"]["pol_amp_tech_match"] > 0.0)
    h_s2_15 = {( "S2", d2i[str(dfs_t["s2"]["date"].iloc[i])[:10]], t2m[str(dfs_t["s2"]["ticker"].iloc[i])] ): 15
               for i in np.flatnonzero(m_pol)
               if str(dfs_t["s2"]["date"].iloc[i])[:10] in d2i and str(dfs_t["s2"]["ticker"].iloc[i]) in t2m}
    d_w6b_g7 = graft_delta(dfs_t["w6b"], "w6a_base", 1.00)
    d_w6b_pt = pwl(dfs_t["w6b"]["pol_amp_tech_match"], [0, 1.5, 4], [0, 1.5, 2.5])

    import w5_sim_engine as sim_e
    from _w7a_graft_lib import build_w6b_queue
    res_p1 = sim_e.run_w5_sim(
        hub_t, siph_t,
        {f: sim_e.build_fam_queue_w5(dfs_t[f.lower()].assign(sc_run=bsc_t[f.lower()]), f, hub_t, "sc_run", TH0[f], end_cutoff="2024-12-30") for f in ("S1", "S2", "S3", "S4")},
        tags_t, None, ("S1", "S2", "S3", "S4"), IS_LO, "2024-12-27", 30.0, "fusion", TH0, {"mode": "FIXED", "holds": H0}, {"mode": "FIXED", "per_sig_hold": h_s2_15}, None, prio_order=("S1", "S3", "S2", "S4"),
    )
    res_w6 = sim_e.run_w5_sim(
        hub_t, siph_t, {}, tags_t, {"W6B": build_w6b_queue(dfs_t["w6b"], hub_t, bsc_t["w6b"] + d_w6b_g7 + d_w6b_pt, min_thr=59.0)},
        ("W6B",), IS_LO, "2024-12-27", 30.0, "fusion", TH0, {"mode": "FIXED", "holds": H0}, {"mode": "FIXED"}, None, prio_order=("W6B",),
    )
    out = {}
    for nm, r_tr in [("HA6c_P1_PolH15_S2Only", res_p1), ("W6B_G7_PolTech", res_w6)]:
        dts_f, ret_f = ref_curves[nm]
        m_f = (dts_f >= IS_LO) & (dts_f <= "2024-12-27")
        m_t = (r_tr["dates"] >= IS_LO) & (r_tr["dates"] <= "2024-12-27")
        assert len(r_tr["daily_ret"][m_t]) == len(ret_f[m_f])
        mx = float(np.max(np.abs(r_tr["daily_ret"][m_t] - ret_f[m_f])))
        out[nm] = {"n_days": int(m_t.sum()), "max_daily_ret_diff": mx, "pass": mx <= 1e-12}
    del hub_t, siph_t, dfs_t; gc.collect()
    return out
