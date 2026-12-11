#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_gate5_s45_comp.py — Gate 5 S4.5 P14 empty-cash complement audit for Track 1 & Track 2."""
from __future__ import annotations

import json, pickle, sys, time
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _cb_common import CACHE_DIR, JW_DIR, OUT_DIR
from run_track1_laiwuying import _spec_masks as _c_masks, _prep_df as _c_prep
from run_track2_paofu import _spec_masks as _b_masks, _prep_df as _b_prep

sys.path.insert(0, str(JW_DIR))
import _jw_assembler as jwa, _jw_common as jwc, _jw_eval as jwe  # noqa: E402


def _to_fm_df(df: pd.DataFrame, sid: str, rk_col: str, ice_map: dict[str, int], busy_dts: set[str]) -> pd.DataFrame:
    sub = df[~df["buy_date"].isin(busy_dts)].copy()
    if sub.empty:
        return pd.DataFrame()
    sub = sub.sort_values(["buy_date", rk_col, "code6"], ascending=[True, False, True]).drop_duplicates("buy_date", keep="first")
    return pd.DataFrame({
        "buy_date": sub["buy_date"].astype(str).str[:10], "buy_hhmm": 925,
        "exit_date": sub["exit_date"].astype(str).str[:10], "exit_hhmm": sub["exit_hhmm"].astype(int),
        "code6": sub["code6"].astype(str).str.zfill(6), "name": sub["name"].astype(str),
        "sid": sid, "strategy": sid.replace("s_", ""), "tier": sid, "leg": sid,
        "score": sub[rk_col].fillna(0.0).astype(float), "net_ret": sub["net_ret"].astype(float),
        "is_untrig": False, "mtm_pairs_json": [json.dumps(m) for m in sub["mtm"]],
        "tie_amt_bps": sub["t1_amt_yi"].fillna(0.0).astype(float),
        "sig_date": sub["t1_date"].astype(str).str[:10],
        "space_10d100_t1": sub["space_10d100_t1"].astype(float), "space_30d200_t1": sub["space_30d200_t1"].astype(float),
        "reg_letter_10d": sub["t1_reg_letter_10d"].fillna(0.0).astype(float),
        "zdjk_active": sub["t1_zdjk_any"].astype(bool),
        "mkt_ice_3d_max": [int(ice_map.get(str(d)[:10], 0)) for d in sub["t1_date"]],
        "is_wide": False, "k_wide": 0, "k_nec": 0, "wide_tags": "",
    })


def _fg_busy_and_sig_days(v_df: pd.DataFrame, tdf: pd.DataFrame) -> set[str]:
    dts = set(v_df.loc[~v_df["is_untrig"].fillna(False), "buy_date"].astype(str).str[:10])
    if not tdf.empty:
        fg = tdf[tdf["sid"] == "s_fangong"]
        for r in fg.itertuples(index=False):
            dts.update(pd.date_range(r.buy_date, r.exit_date).strftime("%Y-%m-%d").tolist())
    return dts


def main() -> None:
    t0 = time.time()
    pkg = pickle.load(open(CACHE_DIR / "_enriched_pools.pkl", "rb"))
    base = jwa.load_joint_base()
    rp = base["raw_pit"]
    c5 = {"G_A4_18", "L4_F05_sr", "L4_F08_yz20", "L2_rk_slope", "S34_pos20_50"}
    v2_b, v3_b = jwa.assemble_joint_dfs(base, c5, set(), sh_cb_mode="CB_thresh5_preW1")
    r_base, _, ctx_b = jwe.eval_joint_portfolio("00_S45_List1_Narrow", base, base["assets"], v2_b, v3_b, "arch_a")
    base["b_h80"], base["rb_h80"] = v2_b, ctx_b["r2"]
    base["b_l80"], base["rb_l80"] = v3_b, ctx_b["r3"]
    r_base, _, ctx_b = jwe.eval_joint_portfolio("00_S45_List1_Narrow", base, base["assets"], v2_b, v3_b, "arch_a")
    b_dts2, b_dts3 = _fg_busy_and_sig_days(v2_b, ctx_b["r2"]["tdf"]), _fg_busy_and_sig_days(v3_b, ctx_b["r3"]["tdf"])
    dr2_b, dr3_b = ctx_b["r2"]["dr"], ctx_b["r3"]["dr"]

    c_dict = {nm: (pkg["sup_c"].loc[m].copy(), rk) for nm, m, rk in _c_masks(pkg["sup_c"])}
    b_dict = {nm: (pkg["sup_b1"].loc[m].copy(), rk) for nm, m, rk in _b_masks(pkg["sup_b1"])}
    tests = [
        ("T1_C00_E1", "s_w1_c", _c_prep(c_dict["C00_BASE_P99_ar18_12_amt8_op315"][0], "E1", "80"), c_dict["C00_BASE_P99_ar18_12_amt8_op315"][1]),
        ("T1_C00_E3", "s_w1_c", _c_prep(c_dict["C00_BASE_P99_ar18_12_amt8_op315"][0], "E3", "80"), c_dict["C00_BASE_P99_ar18_12_amt8_op315"][1]),
        ("T1_C17_op21_E1", "s_w1_c", _c_prep(c_dict["C17_op_m2_p1"][0], "E1", "80"), c_dict["C17_op_m2_p1"][1]),
        ("T2_B00_E1", "s_w1_b1", _b_prep(b_dict["B00_BASE_f5_top10nb_rk80_amt8_op1025"][0], "E1", "80"), b_dict["B00_BASE_f5_top10nb_rk80_amt8_op1025"][1]),
        ("T2_B00_E3", "s_w1_b1", _b_prep(b_dict["B00_BASE_f5_top10nb_rk80_amt8_op1025"][0], "E3", "80"), b_dict["B00_BASE_f5_top10nb_rk80_amt8_op1025"][1]),
        ("T2_B08_yoy_E3", "s_w1_b1", _b_prep(b_dict["B08_fund_yoy_pos"][0], "E3", "80"), b_dict["B08_fund_yoy_pos"][1]),
        ("T2_B15_op03_E3", "s_w1_b1", _b_prep(b_dict["B15_op_0_p3"][0], "E3", "80"), b_dict["B15_op_0_p3"][1]),
    ]

    rows = [dict(r_base, leg_added_m2=0, leg_added_m3=0, corr_m2=1.0, corr_m3=1.0)]
    for tg, sid, df_leg, rk_col in tests:
        pm2 = {**base["pm_h"], sid: 14.0}
        pm3 = {**base["pm_l"], sid: 14.0}
        add2 = _to_fm_df(df_leg[df_leg["buy_date"] <= "2024-12-31"], sid, rk_col, rp["ice_3d_max"], b_dts2)
        add3 = _to_fm_df(df_leg[df_leg["buy_date"] >= "2025-01-01"], sid, rk_col, rp["ice_3d_max"], b_dts3)
        v2_x = pd.concat([v2_b, add2], ignore_index=True) if not add2.empty else v2_b
        v3_x = pd.concat([v3_b, add3], ignore_index=True) if not add3.empty else v3_b
        r_x, _, ctx_x = jwe.eval_joint_portfolio(tg, base, base["assets"], v2_x, v3_x, "arch_a", pm2, pm3)
        t2, t3 = ctx_x["r2"]["tdf"], ctx_x["r3"]["tdf"]
        n_m2 = int((t2["sid"] == sid).sum()) if not t2.empty else 0
        n_m3 = int((t3["sid"] == sid).sum()) if not t3.empty else 0
        c_m2 = float(np.corrcoef(dr2_b, ctx_x["r2"]["dr"])[0, 1])
        c_m3 = float(np.corrcoef(dr3_b, ctx_x["r3"]["dr"])[0, 1])
        solo_c2 = float(np.corrcoef(dr2_b, ctx_x["r2"]["dr"] - dr2_b)[0, 1]) if np.std(ctx_x["r2"]["dr"] - dr2_b) > 1e-12 else 0.0
        solo_c3 = float(np.corrcoef(dr3_b, ctx_x["r3"]["dr"] - dr3_b)[0, 1]) if np.std(ctx_x["r3"]["dr"] - dr3_b) > 1e-12 else 0.0
        rows.append({**r_x, "leg_added_m2": n_m2, "leg_added_m3": n_m3, "corr_m2": round(c_m2, 4), "corr_m3": round(c_m3, 4), "diff_corr_m2": round(solo_c2, 4), "diff_corr_m3": round(solo_c3, 4)})
    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "gate5_s45_complement.csv", index=False)
    print(f"[Gate5 DONE in {time.time()-t0:.1f}s]")
    print(out_df[["tag", "m2_80x", "m2_stCasc_80x", "m2_stTop1_80x", "m2_mdd%", "m3_80x", "m3_stCasc_80x", "m3_stTop1_80x", "m3_mdd%", "oos26_80x", "oos26_mdd%", "leg_added_m2", "leg_added_m3", "corr_m2", "corr_m3"]].to_string(index=False))


if __name__ == "__main__":
    main()
