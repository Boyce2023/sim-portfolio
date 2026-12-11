#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_gate5_joint_s45.py — Gate 5 Joint S4.5 Day-by-Day Forward-Mirror + Exact stripCasc/stripTop1."""
from __future__ import annotations

import json
import sys
import time
from typing import Any, Callable

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _breadth_common import JW_DIR, OUT_DIR, SIM, calc_trade_anatomy, fee80_to_120
from _breadth_legs import load_breadth_lu

if str(JW_DIR) not in sys.path:
    sys.path.insert(0, str(JW_DIR))

import _jw_common as jwc  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_assembler as jwa  # noqa: E402
import _jw_builders_t1 as jb1  # noqa: E402
import _jw_builders_t2 as jb2  # noqa: E402
import _jw_builders_t3 as jb3  # noqa: E402
import _jw_eval as jwe  # noqa: E402
import _t1_patcher_1to2 as pat12  # noqa: E402
import _t1_patchers as pat  # noqa: E402


def _build_12_with_keep(base: dict[str, Any], mflags: set[str], wflags: set[str], a4_thr: float, keep_s: pd.Series) -> pd.DataFrame:
    eh = base["d12"]["df_h"]["d2_dt"].astype(str).str[:10].map(keep_s).fillna(True).to_numpy(bool)
    et = base["d12"]["df_tf"]["dt"].astype(str).str[:10].map(keep_s).fillna(True).to_numpy(bool)
    b_pk, b_ut = jb1._eval_s12_cached(base, set())
    m_pk, m_ut = pat12._eval_1to2_raw(base["d12"], **jb1._s12_kwargs(base["d12"], mflags), extra_h=eh, extra_t=et)
    nar = jb2.apply_custom_a34(jb1._s12_diff_patch(base, b_pk, b_ut, m_pk, m_ut), 0.0, a4_thr)
    nar["is_wide"], nar["k_wide"], nar["k_nec"], nar["wide_tags"] = False, 0, 0, ""
    if not wflags:
        return nar
    uflags = mflags | wflags
    u_pk, u_ut = pat12._eval_1to2_raw(base["d12"], **jb1._s12_kwargs(base["d12"], uflags), extra_h=eh, extra_t=et)
    nk = set(zip(nar["buy_date"].astype(str).str[:10], nar["code6"].astype(str).str.zfill(6))) if not nar.empty else set()
    nd = set(nar["buy_date"].astype(str).str[:10]) if not nar.empty else set()
    chg = {k for k in (set(m_pk) & set(u_pk)) if abs(u_pk[k]["net_ret_080"] - m_pk[k]["net_ret_080"]) > 1e-8 or u_pk[k]["buy_hhmm"] != m_pk[k]["buy_hhmm"]}
    wpk = {k: v for k, v in u_pk.items() if ((k not in m_pk) or (k in chg)) and k not in nk and k[0] not in nd}
    wut = {k: v for k, v in u_ut.items() if k not in m_ut and k not in nk and k[0] not in nd}
    wdf = jb2.apply_custom_a34(jb1._s12_pk_to_df80(base, wpk, wut), 0.0, a4_thr)
    if wdf.empty:
        return nar
    loo = {w: pat12._eval_1to2_raw(base["d12"], **jb1._s12_kwargs(base["d12"], uflags - {w}), extra_h=eh, extra_t=et) for w in sorted(wflags)}
    tags, kh, kn = [], [], []
    for rec in wdf.itertuples(index=False):
        k = (str(rec.buy_date)[:10], str(rec.code6).zfill(6))
        necs = [w for w in sorted(wflags) if (k not in loo[w][1] if bool(rec.is_untrig) else k not in loo[w][0])]
        zh = [w for w in sorted(wflags) if jb1._s12_flag_hit(base["d12"], k[0], k[1], w)]
        hs = sorted(set(necs) | set(zh)) or sorted(wflags)
        tags.append("|".join(hs)); kh.append(len(hs)); kn.append(max(1, len(necs)))
    wdf["is_wide"], wdf["k_wide"], wdf["k_nec"], wdf["wide_tags"] = True, kh, kn, tags
    return pd.concat([nar, wdf], ignore_index=True)


def _assemble_s45_with_breadth(
    base: dict[str, Any], main_flags: set[str], wide_flags: set[str],
    sh_cb_mode: str, k_cap: int | None, keep_s: pd.Series | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if keep_s is None:
        return jwa.assemble_joint_dfs(base, main_flags, wide_flags, sh_cb_mode=sh_cb_mode, k_cap=k_cap)
    a4_thr = 20.0 if ("G_A4_20" in main_flags) else (18.0 if ("G_A4_18" in main_flags) else 15.0)
    orig_23, orig_34 = pat._pick_2to3_table, pat.build_3to4_override
    b23_base = jb1._s23_eval(base, set())

    def _w23(p23, sc_h, sc_t, open_lo, open_hi, psz_max, sv_max, thr, sv_all_years, extra_h, extra_t):
        eh = p23["df_h"]["dt"].astype(str).str[:10].map(keep_s).fillna(True).to_numpy(bool)
        et = p23["df_tf"]["dt"].astype(str).str[:10].map(keep_s).fillna(True).to_numpy(bool)
        return orig_23(p23, sc_h, sc_t, open_lo, open_hi, psz_max, sv_max, thr, sv_all_years, eh, et)

    def _w34(ctx, df34, pe34_fake_ut, sc_vec=None, thr=90.0, extra_mask=None):
        em = df34["dt"].astype(str).str[:10].map(keep_s).fillna(True).to_numpy(bool)
        return orig_34(ctx, df34, pe34_fake_ut, sc_vec=sc_vec, thr=thr, extra_mask=em)

    pat._pick_2to3_table, pat.build_3to4_override = _w23, _w34
    try:
        d12 = _build_12_with_keep(base, jwa._split_pfx(main_flags, "S12_"), jwa._split_pfx(wide_flags, "S12_"), a4_thr, keep_s)
        s23_m, s23_w = jwa._split_pfx(main_flags, "S23_"), jwa._split_pfx(wide_flags, "S23_")
        m23_pk = jb1._s23_eval(base, s23_m)
        nar23 = jb2.apply_custom_a34(jb1._s23_diff_patch(base, b23_base, m23_pk), 0.0, a4_thr)
        nar23["is_wide"], nar23["k_wide"], nar23["k_nec"], nar23["wide_tags"] = False, 0, 0, ""
        d23 = nar23 if not s23_w else jb1.build_2to3_joint(base, s23_m | {"_B"}, s23_w, 0.0, a4_thr)
        d34 = jb1.build_3to4_joint(base, jwa._split_pfx(main_flags, "S34_") | {"_B"}, jwa._split_pfx(wide_flags, "S34_"), 0.0, a4_thr)
    finally:
        pat._pick_2to3_table, pat.build_3to4_override = orig_23, orig_34

    d45 = jb1.build_4to5_joint(base, jwa._split_pfx(main_flags, "S45_"), jwa._split_pfx(wide_flags, "S45_"), 0.0, a4_thr)
    dsh = jb2.build_shigh_joint(base, jwa._split_pfx(main_flags, "SH_"), jwa._split_pfx(wide_flags, "SH_"), sh_cb_mode, 0.0, a4_thr)
    dfg = jb2.build_fangong_joint(base, jwa._split_pfx(main_flags, "FG_"), jwa._split_pfx(wide_flags, "FG_"), use_pack_narrow=True)
    ot2 = jb2.apply_custom_a34(base["pack_other_m2"], 0.0, a4_thr)
    ot3 = jb2.apply_custom_a34(base["pack_other_m3"], 0.0, a4_thr)
    for ot in (ot2, ot3):
        if not ot.empty:
            ot["is_wide"], ot["k_wide"], ot["k_nec"], ot["wide_tags"] = False, 0, 0, ""
    m20 = {f for f in main_flags if f.startswith(("L1_", "L2_", "L4_"))}
    w20 = {f for f in wide_flags if f.startswith(("L1_", "L2_", "L4_"))}
    c21 = jb3.build_20cm_joint(base, False, m20, w20, 0.0, a4_thr, k_cap=k_cap, k_col="k_wide")
    c25 = jb3.build_20cm_joint(base, True, m20, w20, 0.0, a4_thr, k_cap=k_cap, k_col="k_wide")
    parts = [d12, d23, d34, d45, dsh, dfg]
    v2 = pd.concat([df[df["buy_date"] < "2025-01-01"] for df in parts if not df.empty] + [ot2, c21], ignore_index=True)
    v3 = pd.concat([df[df["buy_date"] >= "2025-01-01"] for df in parts if not df.empty] + [ot3, c25], ignore_index=True)
    if k_cap is not None:
        v2 = v2[(~v2["is_wide"].fillna(False)) | (v2["k_wide"].fillna(1) <= k_cap)].copy()
        v3 = v3[(~v3["is_wide"].fillna(False)) | (v3["k_wide"].fillna(1) <= k_cap)].copy()
    v2 = v2[v2["buy_date"].astype(str).str[:10].map(keep_s).fillna(True).to_numpy(bool)].reset_index(drop=True)
    v3 = v3[v3["buy_date"].astype(str).str[:10].map(keep_s).fillna(True).to_numpy(bool)].reset_index(drop=True)
    return v2, v3


def eval_one_s45(
    base: dict[str, Any], b2: pd.DataFrame, t2_b: pd.DataFrame, b3: pd.DataFrame, t3_b: pd.DataFrame,
    v2: pd.DataFrame, v3: pd.DataFrame, arch_lbl: str, gate_lbl: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rp = base["raw_pit"]
    rk2 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    r2 = fe.run_daybyday_forward_mirror(base["assets"], v2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    r3 = fe.run_daybyday_forward_mirror(base["assets"], v3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])

    m2 = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2021-11-16", "2024-12-31")
    m2123 = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2021-11-16", "2023-12-31")
    m24 = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2024-01-01", "2024-12-31")
    m3 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2026-12-03")
    m25 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2025-12-31")
    m26 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2026-01-01", "2026-12-03")

    lk2 = jwe._strip_luck_joint(base["assets"], b2, t2_b, v2, r2["tdf"], rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], False, False, rp["mkt_amt_t"], rp["ice_3d_max"], False)
    lk3 = jwe._strip_luck_joint(base["assets"], b3, t3_b, v3, r3["tdf"], rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], True, True, rp["mkt_amt_t"], rp["ice_3d_max"], True)

    dr2 = np.array([lk2["b_keys"][k][1] for k in lk2["dr_list"]], dtype=float)
    dr3 = np.array([lk3["b_keys"][k][1] for k in lk3["dr_list"]], dtype=float)
    dr26 = np.array([lk3["b_keys"][k][1] for k in lk3["dr_list"] if k[0] >= "2026-01-01"], dtype=float)
    a_m2, a_m3, a_26 = calc_trade_anatomy(dr2), calc_trade_anatomy(dr3), calc_trade_anatomy(dr26)
    r120_m2 = float(np.prod(1.0 + fee80_to_120(r2["tdf"]["net_ret"].to_numpy(float)))) if not r2["tdf"].empty else 1.0
    r120_m3 = float(np.prod(1.0 + fee80_to_120(r3["tdf"]["net_ret"].to_numpy(float)))) if not r3["tdf"].empty else 1.0
    t26 = r3["tdf"][r3["tdf"]["buy_date"] >= "2026-01-01"] if not r3["tdf"].empty else pd.DataFrame()
    r120_26 = float(np.prod(1.0 + fee80_to_120(t26["net_ret"].to_numpy(float)))) if not t26.empty else 1.0

    row = {
        "arch": arch_lbl, "gate": gate_lbl,
        "m2_n": m2["n"], "m2_wr%": m2["wr%"], "m2_plr": m2["plr"], "m2_80x": m2["nav_80x"], "m2_120x": round(r120_m2, 2), "m2_ex300x": m2["geo_ex300_x"], "m2_mdd%": m2["mdd%"], "m2_cal": m2["calmar"],
        "m2_stCasc_80x": lk2["stripCasc_80x"], "m2_stTop1_80x": lk2["stripTop1_80x"],
        "m2_drop_n": a_m2["n"], "m2_drop_wr%": a_m2["wr%"], "m2_drop_mean%": a_m2["mean%"], "m2_casc_n": lk2["casc_n"],
        "y21_23_80x": m2123["nav_80x"], "y24_80x": m24["nav_80x"], "y25_80x": m25["nav_80x"],
        "m3_n": m3["n"], "m3_wr%": m3["wr%"], "m3_plr": m3["plr"], "m3_80x": m3["nav_80x"], "m3_120x": round(r120_m3, 2), "m3_ex300x": m3["geo_ex300_x"], "m3_mdd%": m3["mdd%"], "m3_cal": m3["calmar"],
        "m3_stCasc_80x": lk3["stripCasc_80x"], "m3_stTop1_80x": lk3["stripTop1_80x"],
        "m3_drop_n": a_m3["n"], "m3_drop_wr%": a_m3["wr%"], "m3_drop_mean%": a_m3["mean%"], "m3_casc_n": lk3["casc_n"],
        "oos26_n": m26["n"], "oos26_wr%": m26["wr%"], "oos26_plr": m26["plr"], "oos26_80x": m26["nav_80x"], "oos26_120x": round(r120_26, 2), "oos26_ex300x": m26["geo_ex300_x"], "oos26_mdd%": m26["mdd%"],
        "oos26_stCasc_80x": lk3["stripCasc_26x"] if np.isfinite(lk3["stripCasc_26x"]) else m26["nav_80x"],
        "oos26_drop_n": a_26["n"], "oos26_drop_wr%": a_26["wr%"], "oos26_drop_mean%": a_26["mean%"],
    }
    diffs = []
    for ep, lk in [("M2", lk2), ("M3", lk3)]:
        for k in lk["dr_list"]:
            diffs.append({"arch": arch_lbl, "gate": gate_lbl, "epoch": ep, "kind": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": lk["b_keys"][k][0], "ret80%": round(lk["b_keys"][k][1] * 100, 2)})
        for kd, lst in [("SWAP", lk["swaps"]), ("UNLOCK", lk["unlocks"]), ("CASCADE", lk["cascs"])]:
            for k in lst:
                diffs.append({"arch": arch_lbl, "gate": gate_lbl, "epoch": ep, "kind": kd, "buy_date": k[0], "sid": k[1], "code6": k[2], "name": lk["v_keys"][k][0], "ret80%": round(lk["v_keys"][k][1] * 100, 2)})
    return row, diffs


def main() -> None:
    t0 = time.time()
    base = jwa.load_joint_base()
    b_lu = load_breadth_lu()
    rules = json.loads(open(SIM / "data/s45_wide_band_rules.json").read())
    l1 = {x["id"] for x in rules["list1_direct_main_upgrades"]}
    l2 = {x["id"] for x in rules["list2_wide_fallback_pool_k1"]}
    sp = json.loads((JW_DIR / "core_wide_split.json").read_text())
    core8, cw17 = set(sp["core_main"]), set(sp["clean_wide_pool"])

    gates: list[tuple[str, Callable[[pd.DataFrame], pd.Series] | None]] = [
        ("00_BASE", None),
        ("V_lt25", lambda d: d["t1_adv_pct"] >= 25.0),
        ("V_lt30", lambda d: d["t1_adv_pct"] >= 30.0),
        ("V_lt35", lambda d: d["t1_adv_pct"] >= 35.0),
        ("V_lt37", lambda d: d["t1_adv_pct"] >= 37.0),
        ("V_lt40", lambda d: d["t1_adv_pct"] >= 40.0),
        ("V_lt45", lambda d: d["t1_adv_pct"] >= 45.0),
        ("V_2d_lt37", lambda d: ~((d["t1_adv_pct"] < 37.0) & (d["t2_adv_pct"] < 37.0))),
        ("V_3dma_lt40", lambda d: ~(d["t1_adv_3d_ma"] < 40.0)),
        ("V_2d_lt35", lambda d: ~((d["t1_adv_pct"] < 35.0) & (d["t2_adv_pct"] < 35.0))),
        ("V_1d_drop35", lambda d: ~((d["t1_adv_pct"] < 35.0) & (d["t2_adv_pct"] >= 50.0))),
        ("REV_ge70", lambda d: d["t1_adv_pct"] < 70.0),
    ]
    archs = [
        ("S45_List1_Narrow", l1, set(), "CB_thresh5_preW1", None, gates),
        ("S45_ArchC_Full_k1", l1, l2, "CB_thresh5_preW1", 1, gates[:9]),
        ("ArchC_Final_k1", core8, cw17, "pack_BASE", 1, [gates[0], gates[2], gates[3], gates[4], gates[5], gates[7], gates[8]]),
    ]

    all_rows, all_diffs = [], []
    rp = base["raw_pit"]
    rk2 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    b_idx = b_lu.set_index("buy_date")

    for albl, mf, wf, shcb, kc, g_list in archs:
        b2, b3 = _assemble_s45_with_breadth(base, mf, wf, shcb, kc, None)
        rb2 = fe.run_daybyday_forward_mirror(base["assets"], b2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
        rb3 = fe.run_daybyday_forward_mirror(base["assets"], b3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
        for glbl, gfn in g_list:
            ks = None if gfn is None else gfn(b_idx).reindex(base["cal_all"]).fillna(True)
            v2, v3 = (b2, b3) if ks is None else _assemble_s45_with_breadth(base, mf, wf, shcb, kc, ks)
            row, diffs = eval_one_s45(base, b2, rb2["tdf"], b3, rb3["tdf"], v2, v3, albl, glbl)
            all_rows.append(row)
            all_diffs.extend(diffs)
            print(f"[{albl:18s}|{glbl:12s}] M2={row['m2_80x']:9.2f}x(stC {row['m2_stCasc_80x']:9.2f}) M3={row['m3_80x']:10.2f}x(stC {row['m3_stCasc_80x']:10.2f}) 26OOS={row['oos26_80x']:6.2f}x", flush=True)

    pd.DataFrame(all_rows).to_csv(OUT_DIR / "gate5_joint_s45_breadth.csv", index=False)
    pd.DataFrame(all_diffs).to_csv(OUT_DIR / "gate5_joint_s45_diffs.csv", index=False)
    print(f"[Gate 5 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
