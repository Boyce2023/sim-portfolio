#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5_h11_zb_rate_thermometer.py — H11: Prior-day mkt_zb_rate & mkt_zt thermometer orthogonal to VetoL4_Ice>=3."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w3b_lib as w3  # noqa: E402


def _group_stats(df: pd.DataFrame, ret_col: str) -> dict[str, Any]:
    r = df[ret_col].to_numpy(float) if not df.empty else np.array([])
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return {"n": 0, "wr80%": 0.0, "avg80%": 0.0, "bl7%": 0.0, "nav80_x": 1.0, "ex3_x": 1.0}
    ex3 = float(np.prod(1.0 + np.sort(r)[:-3])) if len(r) > 3 else 1.0
    return {
        "n": int(len(r)),
        "wr80%": round(float((r > 0).mean() * 100.0), 1),
        "avg80%": round(float(r.mean() * 100.0), 2),
        "bl7%": round(float((r <= -0.07).mean() * 100.0), 1),
        "nav80_x": round(float(np.prod(1.0 + r)), 2),
        "ex3_x": round(ex3, 2),
    }


def run_h11() -> None:
    t0 = time.time()
    dm = w3.il.build_or_load_ice_table()
    dm["date"] = dm["date"].astype(str).str[:10]
    cal = sorted(dm["date"].tolist())
    prev_m = {cal[i]: cal[i - 1] for i in range(1, len(cal))}
    dm_idx = dm.set_index("date")[["mkt_zb_rate", "mkt_zt", "mkt_dt", "mkt_ice_3d_max", "mkt_ice_flag"]]

    # Part A: 5Y unified_all11 stratified by strict t-1 market zb_rate & zt
    uni = pd.read_parquet(w3.ABN_DIR / "unified_all11_with_abn.parquet")
    uni["buy_date"] = uni["buy_date"].astype(str).str[:10]
    uni["t1_mkt_dt"] = uni["buy_date"].map(prev_m).fillna(uni["sig_date"].astype(str).str[:10])
    uni = uni.merge(dm_idx, left_on="t1_mkt_dt", right_index=True, how="left")

    # Also define coarse groups: 10cm_ladder vs 20cm vs s_high
    def _grp(s: str) -> str:
        if s in ("s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_5ban"):
            return "GRP_10cm_Ladder"
        if s.startswith("s_20cm_") or s == "s_duli_20cm":
            return "GRP_20cm"
        return f"GRP_{s}"

    uni["grp"] = uni["strategy"].map(_grp)
    conds_5y = [
        ("ALL", pd.Series(True, index=uni.index)),
        ("ZB_ge40", uni["mkt_zb_rate"] >= 0.40),
        ("ZB_ge45", uni["mkt_zb_rate"] >= 0.45),
        ("ZB_ge50", uni["mkt_zb_rate"] >= 0.50),
        ("ZB_lt40", uni["mkt_zb_rate"] < 0.40),
        ("ZB_ge45_IceLt3", (uni["mkt_zb_rate"] >= 0.45) & (uni["mkt_ice_3d_max"] < 3)),
        ("ZT_le25", uni["mkt_zt"] <= 25),
        ("ZT_le25_IceLt3", (uni["mkt_zt"] <= 25) & (uni["mkt_ice_3d_max"] < 3)),
        ("ZT_le30", uni["mkt_zt"] <= 30),
        ("Ice3d_ge3", uni["mkt_ice_3d_max"] >= 3),
    ]
    rows_5y = []
    for col_key in ("strategy", "grp"):
        for k_val in sorted(uni[col_key].unique()):
            sub_k = uni[uni[col_key] == k_val]
            for cnm, cm in conds_5y:
                st = _group_stats(sub_k[cm.loc[sub_k.index]], "ret_80")
                st.update({"level": col_key, "name": k_val, "cond": cnm})
                rows_5y.append(st)
    pd.DataFrame(rows_5y).to_csv(w3.OUT_DIR / "h11_5y_stratified.csv", index=False)

    # Part B: Post-W1 (after VetoL4_Ice>=3 + A1..A4) 2025-2026 candidate stratification & S4.3 integration
    bundle = w3.w2c.load_s43_base_bundle()
    b30_t0, b80_t0, bp_t0 = bundle["w1_t0"]
    b80_t0 = b80_t0.copy()
    b80_t0["t1_mkt_dt"] = b80_t0["buy_date"].astype(str).str[:10].map(prev_m).fillna(b80_t0["sig_date"].astype(str).str[:10])
    b80_t0 = b80_t0.merge(dm_idx, left_on="t1_mkt_dt", right_index=True, how="left")
    b80_t0["grp"] = b80_t0["sid"].map(_grp)

    post_w1_rows = []
    for k_val in sorted(b80_t0["sid"].unique()) + sorted(b80_t0["grp"].unique()):
        sub_k = b80_t0[(b80_t0["sid"] == k_val) | (b80_t0["grp"] == k_val)]
        sub_k = sub_k[sub_k["buy_date"] >= "2025-01-02"]
        for cnm, cm in [
            ("ALL_PostW1", pd.Series(True, index=sub_k.index)),
            ("ZB_ge40", sub_k["mkt_zb_rate"] >= 0.40),
            ("ZB_ge45", sub_k["mkt_zb_rate"] >= 0.45),
            ("ZB_ge50", sub_k["mkt_zb_rate"] >= 0.50),
            ("ZT_le25", sub_k["mkt_zt"] <= 25),
            ("ZT_le30", sub_k["mkt_zt"] <= 30),
            ("ZB_ge45_or_ZT_le25", (sub_k["mkt_zb_rate"] >= 0.45) | (sub_k["mkt_zt"] <= 25)),
        ]:
            st = _group_stats(sub_k[cm], "net_ret")
            st.update({"name": k_val, "cond": cnm})
            post_w1_rows.append(st)
    pd.DataFrame(post_w1_rows).to_csv(w3.OUT_DIR / "h11_post_w1_stratified.csv", index=False)

    s43_rows, s43_diffs = [], []
    for scope in ("w1_9", "w1_t0"):
        b30, b80, bp = bundle[scope]
        rk = w3.s2b.make_custom_rank_key(bp, "s4_default", None)
        b30_m = b30.assign(t1_mkt_dt=b30["buy_date"].astype(str).str[:10].map(prev_m)).merge(dm_idx, left_on="t1_mkt_dt", right_index=True, how="left")
        b80_m = b80.assign(t1_mkt_dt=b80["buy_date"].astype(str).str[:10].map(prev_m)).merge(dm_idx, left_on="t1_mkt_dt", right_index=True, how="left")
        r0_30, r0_80 = w3.s2b.run_9strat_slot_sim(bundle["assets"], b30_m, b80_m, rk, "2025-01-02", "2026-12-03")
        s43_rows.append(w3.eval_s43_curve_ext(r0_30, r0_80, scope, "00_BASE"))
        base_keys = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in r0_80["tdf"].itertuples(index=False)}

        def _m(df_x: pd.DataFrame, vnm: str) -> pd.Series:
            zb = df_x["mkt_zb_rate"].fillna(0.0)
            zt = df_x["mkt_zt"].fillna(999.0)
            is_10 = df_x["sid"].isin(["s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_5ban"])
            is_20 = df_x["sid"].isin(["s_20cm_l1_lowopen", "s_20cm_l2_inst", "s_20cm_l4_v11", "s_duli_20cm"])
            is_sh = df_x["sid"] == "s_high"
            is_off = is_10 | is_20 | is_sh
            if vnm == "Veto20cm_ZB40": return is_20 & (zb >= 0.40)
            if vnm == "Veto20cm_ZB45": return is_20 & (zb >= 0.45)
            if vnm == "Veto20cm_ZB50": return is_20 & (zb >= 0.50)
            if vnm == "Veto20cm_ZT25": return is_20 & (zt <= 25)
            if vnm == "Veto10cm_ZB45": return is_10 & (zb >= 0.45)
            if vnm == "Veto10cm_ZB50": return is_10 & (zb >= 0.50)
            if vnm == "Veto10cm_ZT25": return is_10 & (zt <= 25)
            if vnm == "VetosHigh_ZB45": return is_sh & (zb >= 0.45)
            if vnm == "VetoOff_ZB45": return is_off & (zb >= 0.45)
            if vnm == "VetoOff_ZB50": return is_off & (zb >= 0.50)
            if vnm == "VetoOff_ZT25": return is_off & (zt <= 25)
            if vnm == "VetoL1L4_ZB45": return df_x["sid"].isin(["s_20cm_l1_lowopen", "s_20cm_l4_v11"]) & (zb >= 0.45)
            return pd.Series(False, index=df_x.index)

        for vnm in ("Veto20cm_ZB40", "Veto20cm_ZB45", "Veto20cm_ZB50", "Veto20cm_ZT25", "Veto10cm_ZB45", "Veto10cm_ZB50", "Veto10cm_ZT25", "VetosHigh_ZB45", "VetoOff_ZB45", "VetoOff_ZB50", "VetoOff_ZT25", "VetoL1L4_ZB45"):
            m30, m80 = _m(b30_m, vnm), _m(b80_m, vnm)
            r30, r80 = w3.s2b.run_9strat_slot_sim(bundle["assets"], b30_m[~m30].copy(), b80_m[~m80].copy(), rk, "2025-01-02", "2026-12-03")
            ck = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in r80["tdf"].itertuples(index=False)}
            dr, ad = sorted(set(base_keys) - set(ck)), sorted(set(ck) - set(base_keys))
            s43_rows.append(w3.eval_s43_curve_ext(r30, r80, scope, vnm, {"blk_cands": int(m80[b80_m["buy_date"] >= "2025-01-02"].sum()), "drop_n": len(dr), "add_n": len(ad)}))
            for k in dr:
                s43_diffs.append({"scope": scope, "scheme": vnm, "act": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": base_keys[k][0], "ret80%": base_keys[k][1]})
            for k in ad:
                s43_diffs.append({"scope": scope, "scheme": vnm, "act": "ADD", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": ck[k][0], "ret80%": ck[k][1]})
    pd.DataFrame(s43_rows).to_csv(w3.OUT_DIR / "h11_s43_veto_results.csv", index=False)
    pd.DataFrame(s43_diffs).to_csv(w3.OUT_DIR / "h11_s43_veto_diffs.csv", index=False)
    print(f"[H11 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    run_h11()
