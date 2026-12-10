#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_q33_sw2_plateau_cross_strat.py — Q3.3: sw2_max_stk >=3/4/5 plateau (L1+L4) & cross-strategy (L2/1to2/2to3)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
MAR = CUR.parent
SIM = MAR.parent.parent
W2B_DIR = MAR / "wave2b_20cm_ablation_merge"
W2A_DIR = MAR / "wave2a_10cm_ladder_ablation"
W1C_DIR = MAR / "wave1c_abn_and_s4_refine"
S7B_DIR = SIM / "backtests_astock/rd_s42_zsxq_pit_theme_audit_20261207"
S42_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
ICE_DIR = SIM / "backtests_astock/rd_ice3_oldstrat_upgrade_20261209"

for _p in (CUR, W2B_DIR, W2A_DIR, W1C_DIR, S7B_DIR, S42_DIR, C_DIR, YF_DIR, ICE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _w2b_lib as w2b  # noqa: E402
import _w2a_common as wc  # noqa: E402
import _q32_helpers as qh  # noqa: E402
import _ice_lib as il  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import h6_mainline_height_and_guba_surge as h6m  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
import step4_merged_portfolio_comparison as s4_m  # noqa: E402
from _s7b_common import S42_BUNDLE_PKL, TRIB_PKL, REBUILD_PKL, load_daily_ashare  # noqa: E402
import _s9b_dual_lib as s9b  # noqa: E402
import _s42_pool_lib as spl  # noqa: E402
from step1_lo_factor_ablation import eval_1to2_variant, eval_2to3_variant  # noqa: E402
from step1_factor_and_exit_ablation import _eval_leg_var  # noqa: E402
from step2_q31_marginal_attribution import _select_20cm_rows, _combine_s43, _run_and_record  # noqa: E402


def _mk_5y_cands(df: pd.DataFrame, sc_arr: np.ndarray, km: np.ndarray, leg_nm: str, leg_rank: float = 1.0) -> pd.DataFrame:
    m = km & (sc_arr >= 70.0) & df["ret_use"].notna()
    s = df.loc[m].copy()
    if s.empty:
        return pd.DataFrame(columns=["dt", "exit_dt", "hhmm", "c6", "name", "ret_gross", "score", "tie_bps", "buy_ao", "leg", "leg_rank"])
    return pd.DataFrame({
        "dt": s["dt"].astype(str).str[:10], "exit_dt": s["ed_use"].astype(str).str[:10], "hhmm": 925,
        "c6": s["c6"].astype(str).str.zfill(6), "name": s["name"].astype(str),
        "ret_gross": (1.0 + s["ret_use"].astype(float)) / 0.997 - 1.0,
        "score": sc_arr[m].astype(float), "tie_bps": s["tie_bps"].fillna(0.0).astype(float),
        "buy_ao": s["adj_open"].astype(float), "leg": leg_nm, "leg_rank": leg_rank,
    })


def _eval_5y_uni(scope: str, scheme: str, parts: list[pd.DataFrame], w2b_pack: dict[str, Any], use_prio: bool = True) -> dict[str, Any]:
    m = pd.concat(parts, ignore_index=True)
    if use_prio:
        m = m.sort_values(["dt", "c6", "leg_rank", "score", "tie_bps"], ascending=[True, True, True, False, False], kind="mergesort")
        m = m.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)
        m["score"] = (4.0 - m["leg_rank"]) * 1000.0 + m["score"]
    else:
        m = m.sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort").drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)
    ev = w2b.calc_slot1_5y_metrics(m, w2b_pack["all_dts"], w2b_pack["adjc"], w2b_pack["csi300"], w2b_pack["csi1000"])
    row = {"scope": scope, "scheme": scheme}
    for ep in ("Y21_24", "Y2025", "IS_21_25", "OOS_2026", "LAST_2Y", "FULL_5Y"):
        for k, v in ev[ep].items():
            row[f"{ep}_{k}"] = v
    return row


def run_part_a_l1l4_plateau(w2b_pack: dict[str, Any], w3a_pack: dict[str, Any], assets: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit sw2_max_stk >= 3/4/5/6 plateau on 5Y L1/L4/L1+L4/L4>L2>L1 and 2025-2026 S4.3 scopes."""
    from step1_factor_and_exit_ablation import _l1_rescore
    l4, l1 = w2b_pack["l4"], w2b_pack["l1"]
    l2 = qh.attach_l2_seesaw_5y(w2b_pack["l2"])
    km4 = (~(l4["c1k_below"].fillna(False) & l4["old_ov"].fillna(False))).to_numpy(bool)
    sc4 = l4["old_score_uni"].to_numpy(float)
    km1 = (l1["old_elig_a"] | l1["old_elig_b"]).to_numpy(bool) & (~(l1["c1k_below"].fillna(False) & l1["old_ov"].fillna(False))).to_numpy(bool)
    sc1_orig = l1["old_score_uni"].to_numpy(float)
    sc1_noa2 = _l1_rescore(l1, "A2_ALL")
    sc2_raw, _, km2 = qh.compute_l2_live_5y(l2, w_us_bear=6.0, use_seesaw=True)
    sc2 = qh.apply_l2_c2_yield(l2, sc2_raw)
    sw4 = l4["sw2_max_stk"].fillna(0.0).to_numpy(float)
    sw1 = l1["sw2_max_stk"].fillna(0.0).to_numpy(float)

    rows_5y = []
    for thr in (None, 3, 4, 5, 6):
        lbl = "NoCap" if thr is None else f"sw2>={thr}"
        k4t = km4 if thr is None else (km4 & (sw4 < thr))
        k1t = km1 if thr is None else (km1 & (sw1 < thr))
        rows_5y.append({**_eval_leg_var("5Y_L4_Only", lbl, l4, sc4, k4t, w2b_pack), "scope": "5Y_L4_Only", "scheme": lbl})
        rows_5y.append({**_eval_leg_var("5Y_L1_Only", lbl, l1, sc1_orig, k1t, w2b_pack), "scope": "5Y_L1_Only", "scheme": lbl})
        rows_5y.append(_eval_5y_uni("5Y_L14_PrioL4>L1", lbl, [_mk_5y_cands(l4, sc4, k4t, "L4", 1.0), _mk_5y_cands(l1, sc1_orig, k1t, "L1", 2.0)], w2b_pack, True))
        rows_5y.append(_eval_5y_uni("5Y_L14_NoA2_PrioL4>L1", lbl, [_mk_5y_cands(l4, sc4, k4t, "L4", 1.0), _mk_5y_cands(l1, sc1_noa2, k1t, "L1", 2.0)], w2b_pack, True))
        rows_5y.append(_eval_5y_uni("5Y_3Leg_Prio421_L2Live", lbl, [_mk_5y_cands(l4, sc4, k4t, "L4", 1.0), _mk_5y_cands(l2, sc2, km2, "L2", 2.0), _mk_5y_cands(l1, sc1_orig, k1t, "L1", 3.0)], w2b_pack, True))
        rows_5y.append(_eval_5y_uni("5Y_3Leg_ScoreRaw_L2Live", lbl, [_mk_5y_cands(l4, sc4, k4t, "L4", 1.0), _mk_5y_cands(l2, sc2, km2, "L2", 2.0), _mk_5y_cands(l1, sc1_orig, k1t, "L1", 3.0)], w2b_pack, False))

    # 2025-2026 S4.3 plateau
    d30_9, d80_9 = w2b_pack["d30_9"].copy(), w2b_pack["d80_9"].copy()
    prio_9 = dict(s4.S42_PRIO)
    p421 = {"s_20cm_l4_v11": 1.0, "s_20cm_l2_inst": 2.0, "s_20cm_l1_lowopen": 3.0}
    rk_raw, rk_421 = s2b.make_custom_rank_key(prio_9, "s4_default", None), s2b.make_custom_rank_key(prio_9, "s4_default", p421)
    modes = w3a_pack["modes"]
    rows_s43, diffs_s43, lucks_s43 = [], [], []
    scopes = [
        ("TRUE_LIVE_S43", "on_disk", False, 0.0, 0.0, rk_raw),
        ("TRUE_LIVE_W1", "on_disk", True, 0.0, 0.0, rk_raw),
        ("LIVE_KPL_ZSXQ_FIXED", "kpl_zsxq_fixed", False, 0.0, 0.0, rk_raw),
        ("LIVE_W1_Prio421_W2DT6_688p4", "on_disk", True, 6.0, 4.0, rk_421),
        ("FIXED_W1_Prio421_W2DT6_688p4", "kpl_zsxq_fixed", True, 6.0, 4.0, rk_421),
    ]
    for scope, md, uw1, w2p, p688, rk in scopes:
        bk = None
        for thr in (None, 3, 4, 5, 6):
            lbl = "00_NoCap" if thr is None else f"sw2>={thr}_L1L4"
            s30 = _select_20cm_rows(modes[md]["d30"], uw1, False, thr, w2p, p688)
            s80 = _select_20cm_rows(modes[md]["d80"], uw1, False, thr, w2p, p688)
            x30, x80 = _combine_s43(d30_9, s30, uw1), _combine_s43(d80_9, s80, uw1)
            bk = _run_and_record(assets, scope, lbl, x30, x80, rk, bk, rows_s43, diffs_s43, lucks_s43, thr is not None)
    if diffs_s43:
        pd.DataFrame(diffs_s43).to_csv(CUR / "q33_plateau_s43_diffs.csv", index=False)
    return pd.DataFrame(rows_5y), pd.DataFrame(rows_s43)


def _bucket_stats(df: pd.DataFrame, dt_col: str, r80_col: str, grp_nm: str, scope_lbl: str) -> list[dict[str, Any]]:
    """Compute conditional sw2_max_stk bucket stats across 21-24 / 2025 / 2026 OOS / FULL 5Y."""
    out = []
    sw2 = df["sw2_max_stk"].fillna(0.0).to_numpy(float)
    r80 = df[r80_col].astype(float).to_numpy()
    dt = df[dt_col].astype(str).str[:10].to_numpy()
    buckets = [("sw2<3", sw2 < 3), ("sw2==3", sw2 == 3), ("sw2>=3", sw2 >= 3),
               ("sw2<4", sw2 < 4), ("sw2>=4", sw2 >= 4), ("sw2>=5", sw2 >= 5), ("ALL", np.ones(len(df), bool))]
    epochs = [("Y21_24", "2021-01-01", "2024-12-31"), ("Y2025", "2025-01-01", "2025-12-31"),
              ("OOS_2026", "2026-01-01", "2026-12-03"), ("FULL_5Y", "2021-01-01", "2026-12-03")]
    for bname, bm in buckets:
        rec: dict[str, Any] = {"strategy": grp_nm, "scope": scope_lbl, "bucket": bname}
        for ep, lo, hi in epochs:
            m = bm & (dt >= lo) & (dt <= hi) & np.isfinite(r80)
            vals = r80[m]
            rec[f"{ep}_n"] = int(len(vals))
            rec[f"{ep}_wr80%"] = round(float(np.mean(vals > 0) * 100.0), 1) if len(vals) else np.nan
            rec[f"{ep}_avg80%"] = round(float(np.mean(vals) * 100.0), 2) if len(vals) else np.nan
        out.append(rec)
    return out


def run_part_b_l2_and_s43(w2b_pack: dict[str, Any], w3a_pack: dict[str, Any], assets: dict[str, Any]) -> tuple[list[dict], pd.DataFrame, pd.DataFrame]:
    """Check sw2_max_stk siphon on L2 (5Y + S4.3) and on 10cm inside S4.3."""
    l2 = qh.attach_l2_seesaw_5y(w2b_pack["l2"])
    sc2_live, _, km2_l = qh.compute_l2_live_5y(l2, w_us_bear=6.0, use_seesaw=True)
    sc2_live = qh.apply_l2_c2_yield(l2, sc2_live)
    sc2_orig = qh.apply_l2_c2_yield(l2, l2["old_score_uni"].to_numpy(float))
    sw2_l2 = l2["sw2_max_stk"].fillna(0.0).to_numpy(float)

    bkt_rows: list[dict[str, Any]] = []
    bkt_rows.extend(_bucket_stats(l2, "dt", "ex_simple2_r80", "L2", "All_418_L2_Cands"))
    bkt_rows.extend(_bucket_stats(l2[km2_l & (sc2_live >= 70.0)], "dt", "ex_simple2_r80", "L2", "LiveSeesaw_Pass>=70"))
    bkt_rows.extend(_bucket_stats(l2[km2_l & (sc2_orig >= 70.0)], "dt", "ex_simple2_r80", "L2", "OrigC2_Pass>=70"))

    rows_5y_l2 = []
    for leg_nm, sc_a in [("5Y_L2_LiveSeesaw", sc2_live), ("5Y_L2_OrigC2", sc2_orig)]:
        for thr in (None, 3, 4, 5):
            lbl = "NoCap" if thr is None else f"sw2>={thr}"
            km_t = km2_l if thr is None else (km2_l & (sw2_l2 < thr))
            rows_5y_l2.append({**_eval_leg_var(leg_nm, lbl, l2, sc_a, km_t, w2b_pack), "scope": leg_nm, "scheme": lbl})

    # S4.3 portfolio check: sw2>=3/4/5 on L2, s_1to2, s_2to3
    h6_lu = {(str(r.sig_date)[:10], str(r.code6).zfill(6)): float(r.sw2_max_stk or 0.0) for r in w3a_pack["h6_full"].itertuples(index=False)}
    def _fill_sw2(df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["sw2_max_stk"] = [h6_lu.get((str(r.sig_date)[:10], str(r.code6).zfill(6)), float(getattr(r, "sw2_max_stk", 0.0) or 0.0)) for r in d.itertuples(index=False)]
        return d

    d30_9, d80_9 = _fill_sw2(w2b_pack["d30_9"]), _fill_sw2(w2b_pack["d80_9"])
    prio_9 = dict(s4.S42_PRIO)
    p421 = {"s_20cm_l4_v11": 1.0, "s_20cm_l2_inst": 2.0, "s_20cm_l1_lowopen": 3.0}
    rk_raw, rk_421 = s2b.make_custom_rank_key(prio_9, "s4_default", None), s2b.make_custom_rank_key(prio_9, "s4_default", p421)
    modes = w3a_pack["modes"]
    rows_s43, diffs_s43, lucks_s43 = [], [], []
    for scope, md, uw1, sw_l14, w2p, p688, rk in [
        ("S43_TRUE_LIVE", "on_disk", False, None, 0.0, 0.0, rk_raw),
        ("S43_FIXED_BASE", "kpl_zsxq_fixed", False, None, 0.0, 0.0, rk_raw),
        ("S43_FIXED_Combo_bcde", "kpl_zsxq_fixed", True, 4, 6.0, 4.0, rk_421),
    ]:
        bk = None
        base_20_30 = _select_20cm_rows(modes[md]["d30"], uw1, False, sw_l14, w2p, p688)
        base_20_80 = _select_20cm_rows(modes[md]["d80"], uw1, False, sw_l14, w2p, p688)
        x30_0, x80_0 = _combine_s43(d30_9, base_20_30, uw1), _combine_s43(d80_9, base_20_80, uw1)
        bk = _run_and_record(assets, scope, "00_BASE", x30_0, x80_0, rk, bk, rows_s43, diffs_s43, lucks_s43, False)
        for tgt_sid, tgt_lbl in [("s_20cm_l2_inst", "L2"), ("s_1to2", "1to2"), ("s_2to3", "2to3")]:
            for thr in (3, 4, 5):
                if tgt_sid == "s_20cm_l2_inst":
                    m30 = modes[md]["d30"][~((modes[md]["d30"]["sid"] == tgt_sid) & (modes[md]["d30"]["sw2_max_stk"].fillna(0) >= thr))]
                    m80 = modes[md]["d80"][~((modes[md]["d80"]["sid"] == tgt_sid) & (modes[md]["d80"]["sw2_max_stk"].fillna(0) >= thr))]
                    s30 = _select_20cm_rows(m30, uw1, False, sw_l14, w2p, p688)
                    s80 = _select_20cm_rows(m80, uw1, False, sw_l14, w2p, p688)
                    x30, x80 = _combine_s43(d30_9, s30, uw1), _combine_s43(d80_9, s80, uw1)
                else:
                    x30 = x30_0[~((x30_0["sid"] == tgt_sid) & (x30_0["sw2_max_stk"].fillna(0) >= thr))].copy()
                    x80 = x80_0[~((x80_0["sid"] == tgt_sid) & (x80_0["sw2_max_stk"].fillna(0) >= thr))].copy()
                _run_and_record(assets, scope, f"Gate_{tgt_lbl}_sw2>={thr}", x30, x80, rk, bk, rows_s43, diffs_s43, lucks_s43, True)
    return bkt_rows, pd.DataFrame(rows_5y_l2), pd.DataFrame(rows_s43)


def run_part_b_10cm_ladders(w2b_pack: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    """Evaluate sw2_max_stk >= 3/4/5 siphon effect on 5Y s_1to2 and s_2to3."""
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    ra_full = pickle.load(open(REBUILD_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    audit_tf = json.loads(spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf30_all = s4_m.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf80_all = s4_m.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080)
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf30_all.get("1to2", [])}
    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf80_all.get("1to2", [])}
    df_d18 = load_daily_ashare("2018-01-01", "2026-12-03")

    all_dts = w2b_pack["all_dts"]
    prev_m = {all_dts[i]: all_dts[i - 1] for i in range(1, len(all_dts))}
    ladd_rows, bkt_rows = [], []

    def _rec_10(strat: str, thr_lbl: str, ev: dict[str, Any]) -> dict[str, Any]:
        r = {"scope": f"5Y_{strat}", "scheme": thr_lbl}
        for ep, tag in [("P1_21_24", "Y21_24"), ("P2_2025", "Y2025"), ("P5_26_ALL", "OOS_2026"), ("P6_5Y", "FULL_5Y")]:
            m = ev[ep]
            r[f"{tag}_n"] = m["n"]; r[f"{tag}_wr80%"] = m["wr80"]; r[f"{tag}_avg80%"] = m["avg80"]
            r[f"{tag}_nav80x"] = m["nav80"]; r[f"{tag}_nav30x"] = m["nav30"]; r[f"{tag}_ex3_80x"] = m["ex3_x80"]
            r[f"{tag}_mdd80%"] = -m["mdd80"]; r[f"{tag}_cal80"] = m["cal80"]; r[f"{tag}_c300_ex80_pp"] = m["ex300_pp"]
        return r

    # 1) s_1to2
    d12 = pickle.load(open(W2A_DIR / "_cache/w2a_1to2_data.pkl", "rb"))
    hf12, tf12 = d12["df_h"], d12["df_tf"]
    mh12_sub = (hf12["common_ok"] & hf12["pass_l1"] & hf12["pass_l2"] & hf12["pass_ac"]).to_numpy(bool)
    mt12_sub = tf12["common_ok"].to_numpy(bool)
    p12 = pd.DataFrame([
        *[(prev_m.get(str(d)[:10], ""), str(c).zfill(6)) for d, c in zip(hf12.loc[mh12_sub, "d2_dt"], hf12.loc[mh12_sub, "c6"])],
        *[(str(d)[:10], str(c).zfill(6)) for d, c in zip(tf12.loc[mt12_sub, "sig_date"], tf12.loc[mt12_sub, "c6"])],
    ], columns=["sig_date", "code6"]).drop_duplicates()
    p12 = p12[p12["sig_date"] != ""].reset_index(drop=True)
    h6_12 = h6m.attach_h6a_sector_height(p12, all_dts)
    sw12_lu = {(str(r.sig_date)[:10], str(r.code6).zfill(6)): float(r.sw2_max_stk or 0.0) for r in h6_12.itertuples(index=False)}
    sw2_12h = np.array([sw12_lu.get((prev_m.get(str(d)[:10], ""), str(c).zfill(6)), 0.0) for d, c in zip(hf12["d2_dt"], hf12["c6"])])
    sw2_12t = np.array([sw12_lu.get((str(d)[:10], str(c).zfill(6)), 0.0) for d, c in zip(tf12["sig_date"], tf12["c6"])])

    sc_h0, sp_h0 = hf12["score_active"].to_numpy(float), hf12["sp_v"].to_numpy(float)
    nt3_h0 = sc_h0 - hf12["f_v18_t3"].to_numpy(float)
    sc_t0, sp_t0 = tf12["sc_kpl"].to_numpy(float), tf12["sp_kpl"].to_numpy(float)
    nt3_t0 = sc_t0 - tf12["f_v18_t3"].to_numpy(float)
    cok_h0, cok_t0 = hf12["common_ok"].copy(), tf12["common_ok"].copy()
    for thr in (None, 3, 4, 5):
        lbl = "NoCap" if thr is None else f"sw2>={thr}"
        hf12["common_ok"] = cok_h0 if thr is None else (cok_h0 & (sw2_12h < thr))
        tf12["common_ok"] = cok_t0 if thr is None else (cok_t0 & (sw2_12t < thr))
        ev12 = eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, sc_h0, sp_h0, nt3_h0, sc_t0, sp_t0, nt3_t0)
        ladd_rows.append(_rec_10("s_1to2", lbl, ev12))
        if thr is None:
            for nm_p, dfp in [("Picked", ev12["_picked"]), ("DailyTop1", ev12["_top1"])]:
                if not dfp.empty:
                    dfp = dfp.copy()
                    dfp["sw2_max_stk"] = [sw12_lu.get((prev_m.get(str(r.dt)[:10], ""), str(r.c6).zfill(6)), 0.0) for r in dfp.itertuples(index=False)]
                    bkt_rows.extend(_bucket_stats(dfp, "dt", "net_ret_080", "s_1to2", nm_p))
    hf12["common_ok"], tf12["common_ok"] = cok_h0, cok_t0

    # 2) s_2to3
    d23 = pickle.load(open(W2A_DIR / "_cache/w2a_2to3_data.pkl", "rb"))
    hf23, tf23 = d23["df_h"], d23["df_tf"]
    mh23 = (hf23["bmask"].to_numpy(bool) & (hf23["plate_sz"].to_numpy(int) < 15) & (hf23["base_sc"].to_numpy(float) >= 90.0))
    mt23 = (tf23["nonpsz_ok"].to_numpy(bool) & (tf23["plate_sz"].to_numpy(int) < 15) & (tf23["base_sc"].to_numpy(float) >= 90.0))
    p23 = pd.DataFrame([
        *[(str(d)[:10], str(c).zfill(6)) for d, c in zip(hf23.loc[mh23, "sig_date"], hf23.loc[mh23, "c6"])],
        *[(str(d)[:10], str(c).zfill(6)) for d, c in zip(tf23.loc[mt23, "sig_date"], tf23.loc[mt23, "c6"])],
    ], columns=["sig_date", "code6"]).drop_duplicates().reset_index(drop=True)
    h6_23 = h6m.attach_h6a_sector_height(p23, all_dts)
    sw23_lu = {(str(r.sig_date)[:10], str(r.code6).zfill(6)): float(r.sw2_max_stk or 0.0) for r in h6_23.itertuples(index=False)}
    sw2_23h = np.array([sw23_lu.get((str(d)[:10], str(c).zfill(6)), 0.0) for d, c in zip(hf23["sig_date"], hf23["c6"])])
    sw2_23t = np.array([sw23_lu.get((str(d)[:10], str(c).zfill(6)), 0.0) for d, c in zip(tf23["sig_date"], tf23["c6"])])

    sc23_h0, sc23_t0 = hf23["base_sc"].to_numpy(float), tf23["base_sc"].to_numpy(float)
    for thr in (None, 3, 4, 5):
        lbl = "NoCap" if thr is None else f"sw2>={thr}"
        emh = None if thr is None else (sw2_23h < thr)
        emt = None if thr is None else (sw2_23t < thr)
        ev23 = eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, sc23_h0, sc23_t0, 15, emh, emt)
        ladd_rows.append(_rec_10("s_2to3", lbl, ev23))
        if thr is None:
            for nm_p, dfp in [("Picked", ev23["_picked"]), ("DailyTop1", ev23["_top1"])]:
                if not dfp.empty:
                    dfp = dfp.copy()
                    dfp["sw2_max_stk"] = [sw23_lu.get((prev_m.get(str(r.dt)[:10], ""), str(r.c6).zfill(6)), 0.0) for r in dfp.itertuples(index=False)]
                    bkt_rows.extend(_bucket_stats(dfp, "dt", "net_ret_080", "s_2to3", nm_p))
    return ladd_rows, bkt_rows


def main() -> None:
    t0 = time.time()
    assets = ydl.load_all_assets()
    w2b_pack = pickle.load(open(W2B_DIR / "_cache_w2b.pkl", "rb"))
    w3a_pack = pickle.load(open(CUR / "_cache_w3a_live_parity.pkl", "rb"))

    p5, ps43 = run_part_a_l1l4_plateau(w2b_pack, w3a_pack, assets)
    bkt_l2, r5_l2, cs_s43 = run_part_b_l2_and_s43(w2b_pack, w3a_pack, assets)
    r5_10, bkt_10 = run_part_b_10cm_ladders(w2b_pack)

    plat_5y = pd.concat([p5, r5_l2, pd.DataFrame(r5_10)], ignore_index=True)
    plat_5y.to_csv(CUR / "q33_sw2_plateau_5y.csv", index=False)
    ps43.to_csv(CUR / "q33_sw2_plateau_s43.csv", index=False)
    pd.DataFrame([*bkt_l2, *bkt_10]).to_csv(CUR / "q33_cross_strat_buckets.csv", index=False)
    cs_s43.to_csv(CUR / "q33_cross_strat_s43.csv", index=False)
    print(f"[Wave3A Step4 ALL DONE in {time.time() - t0:.1f}s]")
    c5 = ["scope", "scheme", "Y21_24_n", "Y21_24_nav80x", "Y2025_n", "Y2025_nav80x", "OOS_2026_n", "OOS_2026_nav80x", "FULL_5Y_n", "FULL_5Y_nav80x", "FULL_5Y_ex3_80x", "FULL_5Y_mdd80%", "FULL_5Y_cal80"]
    print("\n=== Q3.3 5Y PLATEAU & CROSS-STRAT ===")
    print(plat_5y[c5].to_string(index=False))
    cs = ["scope", "scheme", "drop_n", "add_n", "pure_bridge_adds", "25_80x", "26_80x", "26_ex3x", "2Y_80x", "2Y_ex3x", "2Y_mdd", "2Y_cal"]
    print("\n=== Q3.3 S4.3 L1+L4 PLATEAU ===")
    print(ps43[cs].to_string(index=False))
    print("\n=== Q3.3 S4.3 CROSS-STRAT (L2/1to2/2to3) ===")
    print(cs_s43[cs].to_string(index=False))


if __name__ == "__main__":
    main()
