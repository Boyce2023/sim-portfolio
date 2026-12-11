#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_audit_and_json.py — Param neighborhood perturbation, active-PIT check & raw 5m extreme audit."""
from __future__ import annotations

import json
import pickle
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

from _l3_common import (  # noqa: E402
    CACHE_DIR, JW_DIR, MAIN_5M_PQ, OUT_DIR, SCALE_80_TO_120, SPLITS_A, SPLITS_B, calc_zt_px,
)
from _l3_entry_rules import _causal_fill, _eval_dip_conf, _eval_dip_limit, eval_all_rules_for_bar  # noqa: E402
from _l3_joint_helpers import calc_120_d15, install_line3_hooks, make_line3_rank_key  # noqa: E402
from _l3_sim_helpers import calc_leg_split_d15, rescale_single_trade, sim_untrig_activated_exit  # noqa: E402

if str(JW_DIR) not in sys.path:
    sys.path.insert(0, str(JW_DIR))
import _jw_common as jwc  # noqa: E402
import _jw_assembler as jwa  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402


def _eval_custom_rule_on_df(df_sub: pd.DataFrame, bars: dict, sfc: dict, rule_tag: str, fn) -> dict[str, Any]:
    dmap, stk, cal_all = sfc["daily_map"], sfc["stk"], sfc["cal_all"]
    fills, miss_zt, miss_nf = [], [], []
    for r in df_sub.itertuples(index=False):
        bd, c6, sid = str(r.buy_date)[:10], str(r.code6).zfill(6), str(r.sid)
        is_ut = bool(r.is_untrig)
        arr, dm = bars[(c6, bd)], dmap[(c6, bd)]
        zt_cut = calc_zt_px(float(dm[4]), bool(r.is_20cm)) - 0.005
        info = fn(arr, float(dm[4]), float(dm[0]), bool(r.is_20cm), zt_cut)
        if info["status"] != "FILL":
            rec_m = {"buy_date": bd, "code6": c6, "sid": sid, "orig_net_ret_080": np.nan if is_ut else float(r.net_ret)}
            (miss_zt if info["status"] == "MISSED_ZT" else miss_nf).append(rec_m)
            continue
        npx = float(info["buy_px"])
        if not is_ut:
            p0 = json.loads(r.mtm_pairs_json) if isinstance(r.mtm_pairs_json, str) else r.mtm_pairs_json
            r080, r120, n_pairs = rescale_single_trade(float(r.orig_entry_px), npx, float(r.net_ret), p0)
            ed_s, eh_i, orig_r = str(r.exit_date)[:10], int(r.exit_hhmm), float(r.net_ret)
        else:
            ex = sim_untrig_activated_exit(stk[c6], bd, npx, "X2_ZTRide_ElseT1Cut")
            if ex is None:
                continue
            r080, r120, n_pairs = float(ex["net_ret_080"]), float(ex["net_ret_120"]), ex["mtm_080"]
            ed_s, eh_i, orig_r = str(ex["exit_date"])[:10], int(ex["exit_hhmm"]), np.nan
        mtm120 = [[p[0], float(p[1]) * SCALE_80_TO_120 if i == len(n_pairs) - 1 else float(p[1])] for i, p in enumerate(n_pairs)]
        fills.append({
            "buy_date": bd, "buy_hhmm": int(info["buy_hhmm"]), "exit_date": ed_s, "exit_hhmm": eh_i,
            "code6": c6, "sid": sid, "score": float(r.score), "orig_net_ret_080": orig_r,
            "net_ret_080": r080, "net_ret_120": r120, "mtm_080": n_pairs, "mtm_120": mtm120,
        })

    all_sp = SPLITS_A + [s for s in SPLITS_B if s[0] != "26_OOS"] + [("ALL", "2021-01-01", "2026-12-10")]
    dts = df_sub["buy_date"].astype(str).str[:10]
    n_by_sp = {lbl: int(((dts >= lo) & (dts <= hi)).sum()) for lbl, lo, hi in all_sp}
    sp = calc_leg_split_d15(pd.DataFrame(fills), pd.DataFrame(miss_zt), pd.DataFrame(miss_nf), n_by_sp, cal_all, sfc["hs300_map"], all_sp)
    out = {"sid": str(df_sub["sid"].iloc[0]), "param_rule": rule_tag}
    for lbl, _, _ in all_sp:
        for k in ("pool_n", "n", "fill_rate%", "miss_zt_rate%", "wr%", "avg80%", "avg120%", "slot_80x", "slot_120x", "paired_fill_delta80%"):
            out[f"{lbl}_{k}"] = sp[lbl][k]
    return out


def _brk_pct(arr: np.ndarray, open_px: float, zt_cut: float, pct: float, conf: bool) -> dict[str, Any]:
    trig = round(open_px * (1.0 + pct), 2)
    for t in range(24):
        if conf:
            if float(arr[t, 4]) >= trig:
                return _causal_fill(arr, t, zt_cut)
        else:
            if float(arr[t, 1]) < zt_cut and float(arr[t, 2]) >= trig:
                fp = max(float(arr[t, 1]), trig)
                return {"status": "MISSED_ZT" if fp >= zt_cut else "FILL", "buy_hhmm": int(arr[t, 0]), "buy_px": fp}
    return {"status": "MISSED_NOFILL", "buy_hhmm": 0, "buy_px": np.nan}


def _run_param_perturb(both: pd.DataFrame, bars: dict, sfc: dict) -> pd.DataFrame:
    rows = []
    duli = both[both["sid"] == "s_duli_20cm"].copy()
    for d in (0.005, 0.010, 0.015, 0.020, 0.025, 0.030):
        rows.append(_eval_custom_rule_on_df(duli, bars, sfc, f"DipLim_{d*100:.1f}%", lambda a, pc, op, i20, zc, _d=d: _eval_dip_limit(a, op, zc, _d, 46)))
        rows.append(_eval_custom_rule_on_df(duli, bars, sfc, f"DipConf_{d*100:.1f}%", lambda a, pc, op, i20, zc, _d=d: _eval_dip_conf(a, op, zc, _d, 46)))

    l4 = both[both["sid"] == "s_20cm_l4_v11"].copy()
    for p in (0.005, 0.010, 0.015, 0.020, 0.025):
        rows.append(_eval_custom_rule_on_df(l4, bars, sfc, f"BrkOpLim_+{p*100:.1f}%", lambda a, pc, op, i20, zc, _p=p: _brk_pct(a, op, zc, _p, False)))
        rows.append(_eval_custom_rule_on_df(l4, bars, sfc, f"BrkOpConf_+{p*100:.1f}%", lambda a, pc, op, i20, zc, _p=p: _brk_pct(a, op, zc, _p, True)))

    for sid_b in ("s_1to2", "s_3to4", "s_high"):
        sub_b = both[both["sid"] == sid_b].copy()
        for t_idx, lbl in [(0, "Delay_0935"), (1, "Delay_0940"), (2, "Delay_0945")]:
            rows.append(_eval_custom_rule_on_df(sub_b, bars, sfc, lbl, lambda a, pc, op, i20, zc, _t=t_idx: _causal_fill(a, _t, zc)))
        for d in (0.005, 0.010, 0.015):
            rows.append(_eval_custom_rule_on_df(sub_b, bars, sfc, f"DipLim_{d*100:.1f}%", lambda a, pc, op, i20, zc, _d=d: _eval_dip_limit(a, op, zc, _d, 46)))
    return pd.DataFrame(rows)


def _run_duli_joint_grid(base: dict, b2: pd.DataFrame, b3: pd.DataFrame, bars: dict, sfc: dict) -> pd.DataFrame:
    dmap, rp = sfc["daily_map"], base["raw_pit"]
    rk2 = make_line3_rank_key(jwc, base["pm_h"], base["sp_h"], False)
    rk3 = make_line3_rank_key(jwc, base["pm_l"], base["sp_l"], False)
    out = []
    restore = install_line3_hooks(fe, base["px20"])
    try:
        for d in (0.010, 0.015, 0.020, 0.025):
            for mode in ("BlockDay", "DropMissed"):
                rows3 = []
                for r in b3.to_dict("records"):
                    rn = dict(r)
                    rn["_entry_ratio"], rn["_fg_sub_map"] = 1.0, {}
                    if str(r["sid"]) == "s_duli_20cm":
                        bd, c6 = str(r["buy_date"])[:10], str(r["code6"]).zfill(6)
                        dm = dmap[(c6, bd)]
                        zc = calc_zt_px(float(dm[4]), True) - 0.005
                        info = _eval_dip_limit(bars[(c6, bd)], float(dm[0]), zc, d, 46)
                        if info["status"] == "FILL":
                            p0 = json.loads(r["mtm_pairs_json"])
                            r080, _, n_pairs = rescale_single_trade(float(r["orig_entry_px"]), float(info["buy_px"]), float(r["net_ret"]), p0)
                            rn["buy_hhmm"], rn["net_ret"], rn["mtm_pairs_json"] = int(info["buy_hhmm"]), r080, json.dumps(n_pairs)
                            rn["_entry_ratio"] = float(r["orig_entry_px"]) / float(info["buy_px"])
                        elif mode == "DropMissed":
                            continue
                        else:
                            rn["is_untrig"], rn["net_ret"], rn["mtm_pairs_json"], rn["exit_date"], rn["exit_hhmm"] = True, 0.0, "[]", bd, 1500
                    rows3.append(rn)
                r3 = fe.run_daybyday_forward_mirror(base["assets"], pd.DataFrame(rows3), rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
                m3 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2026-12-03")
                m26 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2026-01-01", "2026-12-03")
                c3_120 = calc_120_d15(r3, "2025-02-13", "2026-12-03")
                c26_120 = calc_120_d15(r3, "2026-01-01", "2026-12-03")
                out.append({"dip_pct": f"-{d*100:.1f}%", "miss_mode": mode, "m3_80x": m3["nav_80x"], "m3_120x": c3_120["nav_120x"], "oos26_80x": m26["nav_80x"], "oos26_120x": c26_120["nav_120x"], "oos26_n": m26["n"], "oos26_mdd%": m26["mdd%"]})
    finally:
        restore()
    return pd.DataFrame(out)


def _run_active_cal_pit_check(both: pd.DataFrame, st2: dict, sfc: dict) -> pd.DataFrame:
    act_keys = {(str(r.buy_date)[:10], str(r.code6), str(r.sid)) for r in both[both["in_active_cal"]].itertuples(index=False)}
    sub_pool = both[both["in_active_cal"] & (~both["is_untrig"])]
    all_sp = SPLITS_A + [s for s in SPLITS_B if s[0] != "26_OOS"] + [("ALL", "2021-01-01", "2026-12-10")]
    dts = sub_pool["buy_date"].astype(str).str[:10]
    n_by_sp = {lbl: int(((dts >= lo) & (dts <= hi)).sum()) for lbl, lo, hi in all_sp}
    rows = []
    for rl in ["R0_BASE", "R1a_Delay_0935", "R1b_Delay_0945", "R1c_Delay_1030", "R2a_DipLimit_1pct", "R2b_DipLimit_2pct", "R2d_Dip2_Fallback1030", "R3a_Confirm_RedVWAP", "R3b_Confirm_1040", "R3c_Confirm_1345", "R4_ToOpen925", "R4a_Brk_Op15_Lim", "R4a_Brk_Op15_Conf"]:
        df_f, df_zt, df_nf = st2["rule_cache"][(rl, False)]
        sf = df_f[df_f.apply(lambda r: (str(r.buy_date)[:10], str(r.code6), str(r.sid)) in act_keys, axis=1)] if not df_f.empty else df_f
        szt = df_zt[df_zt.apply(lambda r: (str(r.buy_date)[:10], str(r.code6), str(r.sid)) in act_keys, axis=1)] if not df_zt.empty else df_zt
        snf = df_nf[df_nf.apply(lambda r: (str(r.buy_date)[:10], str(r.code6), str(r.sid)) in act_keys, axis=1)] if not df_nf.empty else df_nf
        sp = calc_leg_split_d15(sf, szt, snf, n_by_sp, sfc["cal_all"], sfc["hs300_map"], all_sp)
        rows.append({
            "rule": rl, "pool_n": sp["ALL"]["pool_n"], "fill_n": sp["ALL"]["n"], "fill_rate%": sp["ALL"]["fill_rate%"],
            "miss_zt%": sp["ALL"]["miss_zt_rate%"], "wr%": sp["ALL"]["wr%"], "avg80%": sp["ALL"]["avg80%"],
            "ALL_slot_80x": sp["ALL"]["slot_80x"], "21_23_IS_80x": sp["21_23_IS"]["slot_80x"],
            "24_25_VAL_80x": sp["24_25_VAL"]["slot_80x"], "26_OOS_80x": sp["26_OOS"]["slot_80x"],
        })
    return pd.DataFrame(rows)


def _load_raw_pq_map(pairs: set[tuple[str, str]]) -> dict[tuple[str, str], tuple[str, pd.DataFrame]]:
    from _l3_5m_loader import LOCAL_5M_PQ_SOURCES
    srcs = list(LOCAL_5M_PQ_SOURCES) + [("missing_gap", CACHE_DIR / "missing_gap_5m.parquet")]
    out: dict[tuple[str, str], tuple[str, pd.DataFrame]] = {}
    for sn, sp in srcs:
        if not sp.exists() or len(out) >= len(pairs):
            continue
        cols = pq.ParquetFile(sp).schema_arrow.names
        c_col = "c6" if "c6" in cols else "code6"
        d_col = "date" if "date" in cols else "dt"
        h_col = "hhmm_int" if "hhmm_int" in cols else "hhmm"
        df = pd.read_parquet(sp, columns=[c_col, d_col, h_col, "open", "high", "low", "close"])
        df["c6"] = df[c_col].astype(str).str.slice(0, 6).str.zfill(6)
        df["bd"] = df[d_col].astype(str).str[:10]
        rem = pairs - set(out.keys())
        df = df[df.set_index(["c6", "bd"]).index.isin(rem)]
        if df.empty:
            continue
        df["hh_i"] = pd.to_numeric(df[h_col].astype(str).str.replace(":", "", regex=False), errors="coerce").fillna(0).astype(int)
        for (c6, bd), g in df.sort_values(["c6", "bd", "hh_i"]).groupby(["c6", "bd"], sort=False):
            out[(c6, bd)] = (sn, g.reset_index(drop=True))
    return out


def _run_extreme_parquet_audit(both: pd.DataFrame, bars: dict, sfc: dict, st2: dict) -> pd.DataFrame:
    dmap = sfc["daily_map"]
    df_f_935, df_zt_935, _ = st2["rule_cache"][("R1a_Delay_0935", False)]
    df_f_dip2, df_zt_dip2, _ = st2["rule_cache"][("R2b_DipLimit_2pct", False)]
    df_f_l4, _, _ = st2["rule_cache"][("R4a_Brk_Op15_Lim", False)]

    # Top 5 biggest MISSED_ZT winners on R1a_Delay_0935 + Top 5 on R2b_DipLimit_2pct + Top 5 biggest Dip2 fills (incl s_duli_20cm) + Top 5 L4 BrkOp15 fills
    m935 = df_zt_935.sort_values("orig_net_ret_080", ascending=False).head(5).assign(audit_grp="MISS_ZT_0935", rule="R1a_Delay_0935")
    mdip = df_zt_dip2.sort_values("orig_net_ret_080", ascending=False).head(5).assign(audit_grp="MISS_ZT_DIP2", rule="R2b_DipLimit_2pct")
    f_duli = df_f_dip2[df_f_dip2["sid"] == "s_duli_20cm"].sort_values("net_ret_080", ascending=False).head(5).assign(audit_grp="FILL_DULI_DIP2", rule="R2b_DipLimit_2pct")
    f_l4 = df_f_l4[df_f_l4["sid"] == "s_20cm_l4_v11"].sort_values("net_ret_080", ascending=False).head(5).assign(audit_grp="FILL_L4_BRK15", rule="R4a_Brk_Op15_Lim")

    cands = []
    for sub_df, is_fill in [(m935, False), (mdip, False), (f_duli, True), (f_l4, True)]:
        for r in sub_df.itertuples(index=False):
            c6 = str(r.code6).split("|")[0].strip().zfill(6)
            bd = str(r.buy_date)[:10]
            cands.append((r.audit_grp, r.rule, r.sid, c6, bd, is_fill, r))

    pq_map = _load_raw_pq_map({(x[3], x[4]) for x in cands})
    rows = []
    for grp, rl, sid, c6, bd, is_fill, r in cands:
        dm = dmap[(c6, bd)]
        zt_px = calc_zt_px(float(dm[4]), bool(c6.startswith(("300", "301", "688", "689"))))
        src, g = pq_map.get((c6, bd), ("cache_5m", None))
        arr = bars[(c6, bd)]
        bar0_op = float(g.loc[0, "open"]) if g is not None else float(arr[0, 1])
        bar1_op = float(g.loc[1, "open"]) if g is not None else float(arr[1, 1])
        if not is_fill:
            px_diff = round(abs(float(dm[0]) - bar0_op), 6)
            rows.append({"audit_grp": grp, "rule": rl, "sid": sid, "buy_date": bd, "code6": c6, "name": getattr(r, "name", ""), "src": src, "sfc_open": float(dm[0]), "zt_px": zt_px, "raw_bar0_open": bar0_op, "raw_bar1_open": bar1_op, "calc_buy_px": np.nan, "px_diff": px_diff, "orig_ret80%": round(float(r.orig_net_ret_080) * 100, 2), "new_ret80%": 0.0})
        else:
            bh = int(r.buy_hhmm)
            row_pq = g[g["hh_i"] == bh].iloc[0] if (g is not None and not g[g["hh_i"] == bh].empty) else None
            if rl == "R2b_DipLimit_2pct":
                lim = round(float(dm[0]) * 0.98, 2)
                raw_ref = min(float(row_pq["open"]) if row_pq is not None else float(arr[arr[:, 0] == bh][0, 1]), lim)
            else:
                trig = round(float(dm[0]) * 1.015, 2)
                raw_ref = max(float(row_pq["open"]) if row_pq is not None else float(arr[arr[:, 0] == bh][0, 1]), trig)
            px_diff = round(abs(float(r.buy_px) - raw_ref), 6)
            assert px_diff <= 1e-6, f"Raw 5m mismatch {c6} {bd}: {r.buy_px} vs {raw_ref}"
            rows.append({"audit_grp": grp, "rule": rl, "sid": sid, "buy_date": bd, "code6": c6, "name": r.name, "src": src, "sfc_open": float(dm[0]), "zt_px": zt_px, "raw_bar0_open": bar0_op, "raw_bar1_open": bar1_op, "calc_buy_px": round(float(r.buy_px), 4), "px_diff": px_diff, "orig_ret80%": round(float(r.orig_net_ret_080) * 100, 2), "new_ret80%": round(float(r.net_ret_080) * 100, 2)})
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    print("[Step 4] Loading caches...", flush=True)
    pkg = pickle.load(open(CACHE_DIR / "s45_line3_cache.pkl", "rb"))
    st2 = pickle.load(open(CACHE_DIR / "step2_replaced_trades.pkl", "rb"))
    base = jwa.load_joint_base()
    both = pd.concat([pkg["b2"], pkg["b3"]], ignore_index=True)

    p_df = _run_param_perturb(both, pkg["bars"], pkg["sfc"])
    p_df.to_csv(OUT_DIR / "step4_param_perturb.csv", index=False)
    dj_df = _run_duli_joint_grid(base, pkg["b2"], pkg["b3"], pkg["bars"], pkg["sfc"])
    dj_df.to_csv(OUT_DIR / "step4_duli_joint_grid.csv", index=False)
    act_df = _run_active_cal_pit_check(both, st2, pkg["sfc"])
    act_df.to_csv(OUT_DIR / "step4_active_cal_pit_check.csv", index=False)
    ext_df = _run_extreme_parquet_audit(both, pkg["bars"], pkg["sfc"], st2)
    ext_df.to_csv(OUT_DIR / "step4_extreme_10_parquet_audit.csv", index=False)

    g0 = pd.read_csv(OUT_DIR / "gate0_coverage_audit.csv")
    s3 = pd.read_csv(OUT_DIR / "step3_joint_portfolio_results.csv")
    out_json = {
        "verdict": "FAIL_REJECT_ALL_5M_ENTRY_REPLACEMENTS__KEEP_S45_NATIVE_ENTRIES",
        "parity": pkg["parity"],
        "gate0_coverage": g0.to_dict("records"),
        "active_cal_pit_check": act_df.to_dict("records"),
        "s_duli_20cm_joint_grid": dj_df.to_dict("records"),
        "step4_param_perturb": p_df.to_dict("records"),
        "step4_extreme_parquet_audit": ext_df.to_dict("records"),
        "step3_joint_portfolio": s3.to_dict("records"),
    }
    (OUT_DIR / "line3_5m_entry_metrics.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Step 4 DONE in {time.time()-t0:.1f}s] max_px_diff={ext_df['px_diff'].max():.6f}", flush=True)


if __name__ == "__main__":
    main()
