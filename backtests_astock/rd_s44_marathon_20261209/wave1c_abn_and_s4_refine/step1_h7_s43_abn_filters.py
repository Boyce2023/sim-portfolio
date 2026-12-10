#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_h7_s43_abn_filters.py — H7: 4 abnormal filters ablation + VetoL4_Ice>=3 interaction on S4.3 (9-strat & +Tier0)."""
from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _wave1c_lib as wlib  # noqa: E402
import _ice_lib as il  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step3b_part2_sim as s3b  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4  # noqa: E402
import step5_forward_mirror_daybyday_c2 as s5  # noqa: E402

OFFENSIVE_10 = {
    "s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_5ban",
    "s_20cm_l1_lowopen", "s_20cm_l2_inst", "s_20cm_l4_v11", "s_duli_20cm",
}


def build_filter_mask(df: pd.DataFrame, rules: list[str], use_veto_l4: bool) -> pd.Series:
    drop = pd.Series(False, index=df.index)
    is_off = df["sid"].isin(OFFENSIVE_10)
    sd = df["sig_date"].astype(str).str[:10]
    c6 = df["code6"].astype(str).str.zfill(6)

    if use_veto_l4:
        drop |= (df["sid"] == "s_20cm_l4_v11") & (df["mkt_ice_3d_max"] >= 3)
    for r in rules:
        if r == "A1_zdjk":
            drop |= df["zdjk_active"].fillna(False).astype(bool)
        elif r == "A1_zdjk_incl_json":
            drop |= df["zdjk_active"].fillna(False).astype(bool) | df["zdjk_json_same_dt"].fillna(False).astype(bool)
        elif r == "A2_letter_all":
            drop |= df["reg_letter_10d"].fillna(0) > 0
        elif r == "A2_letter_261015":
            drop |= (df["reg_letter_10d"].fillna(0) > 0) & (sd >= "2026-10-15")
        elif r == "A3_10d100_le0":
            drop |= is_off & (df["space_10d100_t1"].fillna(100.0) <= 0.0)
        elif r == "A3_10d100_le0_no5b":
            drop |= (is_off & (df["sid"] != "s_5ban")) & (df["space_10d100_t1"].fillna(100.0) <= 0.0)
        elif r == "A4_30d200_le10":
            drop |= is_off & (df["space_30d200_t1"].fillna(200.0) <= 10.0)
        elif r == "A4_30d200_le15":
            drop |= is_off & (df["space_30d200_t1"].fillna(200.0) <= 15.0)
        elif r == "A4_30d200_le20":
            drop |= is_off & (df["space_30d200_t1"].fillna(200.0) <= 20.0)
        elif r == "A5_sh10_261015":
            drop |= is_off & (sd >= "2026-10-15") & c6.str.startswith("60") & (df["space_10d100_t1"].fillna(100.0) <= 20.0) & (df["reg_risk_10d"].fillna(0) > 0)
        elif r == "A5_sh10_allperiod":
            drop |= is_off & c6.str.startswith("60") & (df["space_10d100_t1"].fillna(100.0) <= 20.0) & (df["reg_risk_10d"].fillna(0) > 0)
    return drop


def _attach_t0_with_abn(df_t0: pd.DataFrame, sid: str, score_col: str, dm: pd.DataFrame, lo: str, hi: str, is_080: bool) -> pd.DataFrame:
    sub = df_t0[(df_t0["buy_date"] >= lo) & (df_t0["buy_date"] <= hi)].copy()
    if sub.empty:
        return pd.DataFrame()
    if is_080:
        sub["net_ret"] = sub["net_ret_080"]
        sub["mtm_pairs_json"] = sub["mtm_pairs_080_json"]
    recs = s3b._prep_t0_records(sub, sid, score_col, lo, hi)
    out = pd.DataFrame(recs)
    abn_cols = ["space_10d100_t1", "space_30d200_t1", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "zdjk_json_same_dt", "sig_date"]
    for c in abn_cols:
        out[c] = sub[c].values
    im = out[["sig_date"]].merge(dm[["date", "mkt_ice_3d_max"]], left_on="sig_date", right_on="date", how="left")
    out["mkt_ice_3d_max"] = im["mkt_ice_3d_max"].fillna(0).to_numpy(int)
    return out


def eval_windows(r30: dict, r80: dict, scope: str, tag: str, extra: dict[str, Any]) -> dict[str, Any]:
    wins = [
        ("25", "2025-01-02", "2025-12-31"),
        ("26a", "2026-01-01", "2026-09-30"),
        ("26b", "2026-10-15", "2026-12-03"),
        ("26", "2026-01-01", "2026-12-03"),
        ("26h2", "2026-07-01", "2026-12-03"),
        ("2Y", "2025-01-02", "2026-12-03"),
    ]
    row: dict[str, Any] = {"scope": scope, "scheme": tag, **extra}
    for wn, lo, hi in wins:
        m80 = wlib.calc_nav_metrics(r80["dr"], r80["c300"], r80["tdf"], r80["cal"], lo, hi)
        row[f"{wn}_n"] = m80["n"]
        row[f"{wn}_80x"] = m80["nav_x"]
        row[f"{wn}_c300x"] = m80["c300_x"]
        row[f"{wn}_ex300x"] = m80["ex300_x"]
        row[f"{wn}_ex3x"] = m80["ex3_x"]
        row[f"{wn}_mdd"] = m80["mdd%"]
        row[f"{wn}_cal"] = m80["calmar"]
        row[f"{wn}_wr"] = m80["wr%"]
    m30_2y = wlib.calc_nav_metrics(r30["dr"], r30["c300"], r30["tdf"], r30["cal"], "2025-01-02", "2026-12-03")
    m30_26 = wlib.calc_nav_metrics(r30["dr"], r30["c300"], r30["tdf"], r30["cal"], "2026-01-01", "2026-12-03")
    row["26_30x"] = m30_26["nav_x"]
    row["2Y_30x"] = m30_2y["nav_x"]
    return row


def main() -> None:
    t0 = time.time()
    assets = ydl.load_all_assets()
    dm = il.build_or_load_ice_table()
    enr = pickle.load(open(wlib.CACHE_DIR / "s41_enriched_with_abn.pkl", "rb"))
    cal_full = [str(d)[:10] for d in assets["cal_full"]]
    prev_m = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}

    def _prep_base(df_in: pd.DataFrame) -> pd.DataFrame:
        d = s5.apply_live_c2(s5.attach_live_helper_daybyday(df_in, prev_m), 8.0)
        for col in ("space_10d100_t1", "space_30d200_t1", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "zdjk_json_same_dt"):
            d[col] = df_in.loc[d.index, col].values if len(d) == len(df_in) else np.nan
        # Re-merge cleanly by (sid, buy_date, code6)
        mcols = ["sid", "buy_date", "code6", "space_10d100_t1", "space_30d200_t1", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "zdjk_json_same_dt"]
        src = df_in[mcols].drop_duplicates(["sid", "buy_date", "code6"])
        d = d.drop(columns=[c for c in mcols[3:] if c in d.columns]).merge(src, on=["sid", "buy_date", "code6"], how="left")
        im = d[["sig_date"]].merge(dm[["date", "mkt_ice_3d_max"]], left_on="sig_date", right_on="date", how="left")
        d["mkt_ice_3d_max"] = im["mkt_ice_3d_max"].fillna(0).to_numpy(int)
        return d

    d30_9, d80_9 = _prep_base(enr["df30_9"]), _prep_base(enr["df80_9"])
    d5_sz = enr["df_5b"][enr["df_5b"]["actionable_sz_avoid_sw"]].copy()
    d5_a10 = enr["df_5b"][enr["df_5b"]["actionable_all10_avoid_sw"]].copy()
    dd20 = enr["df_d20"][enr["df_d20"]["l6b_switch_on"]].copy()

    t0_sz_30 = pd.concat([_attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", False),
                          _attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", False)], ignore_index=True)
    t0_sz_80 = pd.concat([_attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", True),
                          _attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", True)], ignore_index=True)
    t0_a10_30 = pd.concat([_attach_t0_with_abn(d5_a10, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", False),
                           _attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", False)], ignore_index=True)
    t0_a10_80 = pd.concat([_attach_t0_with_abn(d5_a10, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", True),
                           _attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", True)], ignore_index=True)

    d30_t0sz, d80_t0sz = pd.concat([d30_9, t0_sz_30], ignore_index=True), pd.concat([d80_9, t0_sz_80], ignore_index=True)
    d30_t0a10, d80_t0a10 = pd.concat([d30_9, t0_a10_30], ignore_index=True), pd.concat([d80_9, t0_a10_80], ignore_index=True)
    prio_9 = dict(s4.S42_PRIO)
    prio_t0 = {**s4.S42_PRIO, "s_5ban": 0.1, "s_duli_20cm": 0.2}

    specs = [
        ("00_BASE", [], False),
        ("01_A1_zdjk", ["A1_zdjk"], False),
        ("02_A1_zdjk_incl_json", ["A1_zdjk_incl_json"], False),
        ("03_A2_letter_all", ["A2_letter_all"], False),
        ("04_A2_letter_261015", ["A2_letter_261015"], False),
        ("05_A3_10d100_le0", ["A3_10d100_le0"], False),
        ("06_A3_10d100_le0_no5b", ["A3_10d100_le0_no5b"], False),
        ("07_A4_30d200_le10", ["A4_30d200_le10"], False),
        ("08_A4_30d200_le15", ["A4_30d200_le15"], False),
        ("09_A4_30d200_le20", ["A4_30d200_le20"], False),
        ("10_A5_sh10_261015", ["A5_sh10_261015"], False),
        ("11_A5_sh10_allperiod", ["A5_sh10_allperiod"], False),
        ("12_C_A1_A2all_A3_A415", ["A1_zdjk", "A2_letter_all", "A3_10d100_le0", "A4_30d200_le15"], False),
        ("13_C_A1_A2p5_A3_A415", ["A1_zdjk", "A2_letter_261015", "A3_10d100_le0", "A4_30d200_le15"], False),
        ("14_C_A1_A2all_A3no5b_A415", ["A1_zdjk", "A2_letter_all", "A3_10d100_le0_no5b", "A4_30d200_le15"], False),
        ("15_VetoL4_Ice3_ONLY", [], True),
        ("16_VetoL4_p_A1_A2all_A3_A415", ["A1_zdjk", "A2_letter_all", "A3_10d100_le0", "A4_30d200_le15"], True),
        ("17_VetoL4_p_A1_A2p5_A3_A415", ["A1_zdjk", "A2_letter_261015", "A3_10d100_le0", "A4_30d200_le15"], True),
        ("18_VetoL4_p_A3_ONLY", ["A3_10d100_le0"], True),
        ("19_VetoL4_p_A4_le15_ONLY", ["A4_30d200_le15"], True),
        ("20_VetoL4_p_A1_A2all_A3_A415_A5all", ["A1_zdjk", "A2_letter_all", "A3_10d100_le0", "A4_30d200_le15", "A5_sh10_allperiod"], True),
    ]

    rows, diff_rows = [], []
    for scope, src30, src80, pmap in [
        ("S43_9Strat", d30_9, d80_9, prio_9),
        ("S43_WithTier0_SZ", d30_t0sz, d80_t0sz, prio_t0),
        ("S43_WithTier0_All10", d30_t0a10, d80_t0a10, prio_t0),
    ]:
        rk = s2b.make_custom_rank_key(pmap, "s4_default", None)
        base_keys = None
        for tag, rules, vl4 in specs:
            if scope == "S43_WithTier0_All10" and tag not in ("00_BASE", "02_A1_zdjk_incl_json", "05_A3_10d100_le0", "12_C_A1_A2all_A3_A415", "15_VetoL4_Ice3_ONLY", "16_VetoL4_p_A1_A2all_A3_A415"):
                continue
            m30 = build_filter_mask(src30, rules, vl4)
            m80 = build_filter_mask(src80, rules, vl4)
            x30, x80 = src30[~m30].copy(), src80[~m80].copy()
            r30, r80 = s2b.run_9strat_slot_sim(assets, x30, x80, rk, lo_dt="2025-01-02", hi_dt="2026-12-03")
            ck = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in r80["tdf"].itertuples(index=False)}
            if base_keys is None:
                base_keys = ck
            dropped, added = sorted(set(base_keys) - set(ck)), sorted(set(ck) - set(base_keys))
            rows.append(eval_windows(r30, r80, scope, tag, {"blk_cands": int(m80[src80["buy_date"] >= "2025-01-02"].sum()), "drop_n": len(dropped), "add_n": len(added)}))
            for k in dropped:
                diff_rows.append({"scope": scope, "scheme": tag, "act": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": base_keys[k][0], "ret80%": base_keys[k][1]})
            for k in added:
                diff_rows.append({"scope": scope, "scheme": tag, "act": "ADD", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": ck[k][0], "ret80%": ck[k][1]})

    res_df = pd.DataFrame(rows)
    res_df.to_csv(wlib.OUT_DIR / "h7_abn_filter_ablation.csv", index=False)
    pd.DataFrame(diff_rows).to_csv(wlib.OUT_DIR / "h7_trade_diffs.csv", index=False)
    print(f"[H7 DONE in {time.time()-t0:.1f}s]")
    print(res_df[res_df["scope"].isin(["S43_9Strat", "S43_WithTier0_SZ"])][["scope", "scheme", "blk_cands", "25_80x", "26_80x", "26_ex300x", "26_ex3x", "2Y_80x", "2Y_ex300x", "2Y_mdd", "2Y_cal", "2Y_30x"]].to_string(index=False))


if __name__ == "__main__":
    main()
