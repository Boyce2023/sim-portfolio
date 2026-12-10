#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_abn12_sub_audit.py — Standalone 5Y, SubSolo 2Y, and M4 verification for s_abn12 wide bands & k=1."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

import _jw_common as jwc  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_assembler as jwa  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402


def eval_abn12_suite(
    base: dict[str, Any], rm_main_80: dict[str, Any], main_lbl: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    m80 = base["abn12_m80"].copy()
    rp, assets, prev_all, zdjk_fn = base["raw_pit"], base["assets"], base["prev_all"], base["zdjk_fn"]
    cal_5y = [d for d in base["cal_all"] if "2021-01-04" <= d <= "2026-12-03"]
    cal_2y = base["cal_l"]
    rk_sub = s2b.make_custom_rank_key({"s_abn12": 1.0, "s_duli_4b": 2.0}, "s4_default", None)
    d4_80 = base["d4_80"]

    m_s3 = (m80["t1_min_abn_space"] > 0) & (m80["t1_min_abn_space"] <= 12.0) & (m80["t1_real_turn_pct"] > 35.0) & m80["open_ret"].between(-0.03, 0.03)
    op, rt, sp, ds = m80["open_ret"], m80["t1_real_turn_pct"], m80["t1_min_abn_space"], m80["t1_days_since_last_zt"]
    w_zone_raw = (sp > 0) & (sp <= 15.0) & (rt > 30.0) & op.between(-0.045, 0.04)
    k_cnt = (~op.between(-0.03, 0.03)).astype(int) + (rt <= 35.0).astype(int) + (sp > 12.0).astype(int)

    schemes = [
        ("00_BASE_S3Pure_3.0", m_s3),
        ("01_ABN_Green_3.5", (sp > 0) & (sp <= 12.0) & (rt > 35.0) & op.between(-0.035, 0.035)),
        ("02_ABN_Yellow_45_40_Comp_k1", m_s3 | (w_zone_raw & (ds <= 2) & (rt >= 45.0) & (sp <= 10.0))),
        ("03_ABN_Yellow_35_Comp_k1", m_s3 | (op.between(-0.035, 0.035) & (rt > 35.0) & (sp > 0) & (sp <= 12.0)) | (w_zone_raw & (ds <= 2) & (rt >= 45.0) & (sp <= 10.0))),
        ("04_ABN_Raw_45_40_PureOpen_k1", (sp > 0) & (sp <= 12.0) & (rt > 35.0) & op.between(-0.045, 0.04)),
        ("05_ABN_LooseZone_k_eq1", m_s3 | (w_zone_raw & (k_cnt == 1))),
        ("06_ABN_LooseZone_k_le2", m_s3 | (w_zone_raw & (k_cnt <= 2))),
        ("07_ABN_LooseZone_k_ALL", m_s3 | w_zone_raw),
    ]

    rows, trade_diffs = [], []
    base_5y_keys = None
    for nm, mask in schemes:
        s80 = m80[mask].copy()
        r80_5y = fe.run_daybyday_forward_mirror(assets, s80, rk_sub, cal_5y, prev_all, rp["hs300_map"], "080", zdjk_fn=zdjk_fn, apply_u1_zdjk=True)
        p2122 = fe.calc_full_d15_metrics(r80_5y["dr"], r80_5y["dr"], r80_5y["c300"], r80_5y["tdf"], r80_5y["cal"], "2021-01-04", "2022-12-31")
        p2324 = fe.calc_full_d15_metrics(r80_5y["dr"], r80_5y["dr"], r80_5y["c300"], r80_5y["tdf"], r80_5y["cal"], "2023-01-01", "2024-12-31")
        p2124 = fe.calc_full_d15_metrics(r80_5y["dr"], r80_5y["dr"], r80_5y["c300"], r80_5y["tdf"], r80_5y["cal"], "2021-01-04", "2024-12-31")
        p25 = fe.calc_full_d15_metrics(r80_5y["dr"], r80_5y["dr"], r80_5y["c300"], r80_5y["tdf"], r80_5y["cal"], "2025-01-01", "2025-12-31")
        p26 = fe.calc_full_d15_metrics(r80_5y["dr"], r80_5y["dr"], r80_5y["c300"], r80_5y["tdf"], r80_5y["cal"], "2026-01-01", "2026-12-03")
        pall = fe.calc_full_d15_metrics(r80_5y["dr"], r80_5y["dr"], r80_5y["c300"], r80_5y["tdf"], r80_5y["cal"], "2021-01-04", "2026-12-03")

        sub80 = pd.concat([s80, d4_80], ignore_index=True)
        m4 = fe.run_m4_buyflat_cap100(assets, rm_main_80, rm_main_80, sub80, sub80, cal_2y, prev_all, rp["hs300_map"], zdjk_fn, w_s=0.25)
        solo2 = fe.calc_full_d15_metrics(m4["sub_solo_80"]["dr"], m4["sub_solo_80"]["dr"], m4["sub_solo_80"]["c300"], m4["sub_solo_80"]["tdf"], m4["cal"], "2025-02-13", "2026-12-03")
        m4_st = fe.calc_full_d15_metrics(m4["strict0925_80"], m4["strict0925_80"], m4["c300"], m4["strict0925_tdf"], m4["cal"], "2025-02-13", "2026-12-03")
        m4_st26 = fe.calc_full_d15_metrics(m4["strict0925_80"], m4["strict0925_80"], m4["c300"], m4["strict0925_tdf"], m4["cal"], "2026-01-01", "2026-12-03")
        m4_dy = fe.calc_full_d15_metrics(m4["daily_80"], m4["daily_80"], m4["c300"], m4["daily_tdf"], m4["cal"], "2025-02-13", "2026-12-03")
        m4_pl = fe.calc_full_d15_metrics(m4["poslock_80"], m4["poslock_80"], m4["c300"], m4["poslock_tdf"], m4["cal"], "2025-02-13", "2026-12-03")

        tdf5 = r80_5y["tdf"]
        cur_k = {(r.buy_date, r.code6): (r.name, float(r.net_ret)) for r in tdf5.itertuples(index=False)} if not tdf5.empty else {}
        if base_5y_keys is None:
            base_5y_keys = cur_k
        else:
            for k in sorted(set(base_5y_keys) - set(cur_k)):
                trade_diffs.append({"main_acct": main_lbl, "scheme": nm, "kind": "DROP_5Y", "buy_date": k[0], "code6": k[1], "name": base_5y_keys[k][0], "ret80%": round(base_5y_keys[k][1] * 100, 2)})
            for k in sorted(set(cur_k) - set(base_5y_keys)):
                trade_diffs.append({"main_acct": main_lbl, "scheme": nm, "kind": "ADD_5Y", "buy_date": k[0], "code6": k[1], "name": cur_k[k][0], "ret80%": round(cur_k[k][1] * 100, 2)})

        rows.append({
            "main_acct": main_lbl, "scheme": nm, "raw_n": int(len(s80)),
            "s5y_n": pall["n"], "s5y_wr%": pall["wr%"], "s5y_80x": pall["nav_80x"], "s5y_mdd%": pall["mdd%"],
            "s21_22_80x": p2122["nav_80x"], "s23_24_80x": p2324["nav_80x"], "s21_24_80x": p2124["nav_80x"],
            "s25_80x": p25["nav_80x"], "s26_n": p26["n"], "s26_80x": p26["nav_80x"], "s26_wr%": p26["wr%"],
            "sub2y_n": solo2["n"], "sub2y_80x": solo2["nav_80x"], "sub2y_mdd%": solo2["mdd%"],
            "m4_dy_2y_80x": m4_dy["nav_80x"], "m4_pl_2y_80x": m4_pl["nav_80x"],
            "m4_st_2y_80x": m4_st["nav_80x"], "m4_st_26_80x": m4_st26["nav_80x"], "m4_st_mdd%": m4_st["mdd%"],
        })
    return pd.DataFrame(rows), pd.DataFrame(trade_diffs)


def main() -> None:
    import json
    import _jw_eval as jwe  # noqa: E402
    import _jw_builders_t2 as jb2  # noqa: E402
    t0 = time.time()
    base = jwa.load_joint_base()
    rp = base["raw_pit"]

    # 1. BASE M3 main curve
    v2_b, v3_b = jwa.assemble_joint_dfs(base)
    rk_b = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    r3_b = fe.run_daybyday_forward_mirror(
        base["assets"], v3_b, rk_b, base["cal_l"], base["prev_all"], rp["hs300_map"], "080",
        zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True,
        mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
    )
    df_a, df_da = eval_abn12_suite(base, r3_b, "M3_BASE")

    # 2. ArchC_Core main curve (read from core_wide_split.json if exists)
    split_p = jwc.JW_DIR / "core_wide_split.json"
    if split_p.exists():
        sp = json.loads(split_p.read_text(encoding="utf-8"))
        mf, wf = set(sp["core_main"]), set(sp["clean_wide_pool"])
    else:
        mf = {"G_A4_18", "L4_F05_sr", "L4_F08_yz20", "L2_rk_slope", "S34_pos20_50", "S12_open_hi85", "S12_to_hi20", "S12_mon_lead15", "S12_mcap_lo30_yz120", "L2_thr695"}
        wf = {"L1_thr690", "L2_thr685", "SH_thr86", "SH_op2_green75", "SH_lock_slope", "FG_dd60_m5", "S12_sp40", "S12_amt_15_20", "S34_prev_to_8_32", "S34_mkt_zt_30_90", "S45_px_d4_25", "S23_sar30"}
    _, v3_c = jwa.assemble_joint_dfs(base, main_flags=mf, wide_flags=wf, k_cap=1)
    r3_c = fe.run_daybyday_forward_mirror(
        base["assets"], v3_c, rk_b, base["cal_l"], base["prev_all"], rp["hs300_map"], "080",
        zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True,
        mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
    )
    df_b, df_db = eval_abn12_suite(base, r3_c, "ArchC_Final")

    out = pd.concat([df_a, df_b], ignore_index=True)
    out.to_csv(jwc.JW_DIR / "abn12_joint_audit.csv", index=False)
    pd.concat([df_da, df_db], ignore_index=True).to_csv(jwc.JW_DIR / "abn12_trade_diffs.csv", index=False)
    print(f"[Step2 abn12 DONE in {time.time()-t0:.1f}s] rows={len(out)}")


if __name__ == "__main__":
    main()
