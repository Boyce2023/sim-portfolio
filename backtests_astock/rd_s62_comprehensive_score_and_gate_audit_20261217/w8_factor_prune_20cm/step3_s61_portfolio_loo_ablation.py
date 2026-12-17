#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_s61_portfolio_loo_ablation.py — Inject every 20cm LOO factor drop into S6.1 + Luck-Strip."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from _w8_common import CACHE_DIR, OUT_DIR, SD_L1, SD_L2, SD_L4, THR_L1, apply_l4_s5_e02, pwl
import _w8_s61_helper as sh  # noqa: E402
import step3_portfolio_ablation as p3  # noqa: E402


def _l4_variants(df4: pd.DataFrame) -> list[tuple[str, str, pd.DataFrame]]:
    sc0 = df4["score"].to_numpy(float)
    km = df4["gates_active"].to_numpy(bool)
    items = [
        ("L4_F01_open_gap", df4["f_op"].to_numpy(float) / SD_L4 * 10.0),
        ("L4_F02_rfm_le20", df4["f_rfm"].to_numpy(float) / SD_L4 * 10.0),
        ("L4_F03_dist3d30_ge10", df4["f_dist3"].to_numpy(float) / SD_L4 * 10.0),
        ("L4_F04_zt60d_ge2", df4["f_zt60"].to_numpy(float) / SD_L4 * 10.0),
        ("L4_F05_seal_pen_S45", df4["f_sr_s45"].to_numpy(float) / SD_L4 * 10.0),
        ("L4_F06_inst_pos", df4["f_inst"].to_numpy(float) / SD_L4 * 10.0),
        ("L4_F07_mkt10_zt", df4["f_m10"].to_numpy(float) / SD_L4 * 10.0),
        ("L4_F08_yizi20_pen_S45", df4["f_yz20_s45"].to_numpy(float) / SD_L4 * 10.0),
        ("L4_F09_monday_pen", df4["f_mon"].to_numpy(float) / SD_L4 * 10.0),
        ("L4_P1_short", df4["p1_d"].to_numpy(float)),
        ("L4_B1_250pen", -df4["b1_pen"].to_numpy(float)),
    ]
    out = []
    for nm, cv in items:
        d = df4.copy()
        if nm == "L4_F05_seal_pen_S45":
            v_no = 70.0 + d["f_op"] + d["f_rfm"] + d["f_dist3"] + d["f_zt60"] + d["f_inst"] + d["f_m10"] + d["f_yz20_s45"] + d["f_mon"]
            d["score"] = 70.0 + (v_no - 76.0) / SD_L4 * 10.0 + d["p1_d"] - d["b1_pen"]
        else:
            d["score"] = sc0 - cv
        out.append((nm, "s_20cm_l4_v11", apply_l4_s5_e02(d[km].copy(), apply_e02=True)))
    out.append(("L4_S5_E02_mainop", "s_20cm_l4_v11", apply_l4_s5_e02(df4[km].copy(), apply_e02=False)))
    no_b2 = df4["gate_a1_a4"].to_numpy(bool) & df4["margin_elig"].to_numpy(bool) & (df4["sw2_max_stk"] < 4) & (df4["mkt_ice_3d_max"] < 3) & (~df4["is_ov_veto"])
    out.append(("L4_GATE_B2_trad_bio", "s_20cm_l4_v11", apply_l4_s5_e02(df4[no_b2].copy(), apply_e02=True)))
    return out


def _l2_variants(df2: pd.DataFrame) -> list[tuple[str, str, pd.DataFrame]]:
    sc_pre = df2["score_pre_c2"].to_numpy(float)
    km = df2["gates_active"].to_numpy(bool)
    c2_el = df2["l2_c2_yield_elig"].fillna(False).to_numpy(bool)
    items = [
        ("L2_B_kpl_mon", df2["sc_b_kpl_mon"].to_numpy(float) / SD_L2 * 10.0),
        ("L2_B_kpl_spb", df2["sc_b_kpl_spb"].to_numpy(float) / SD_L2 * 10.0),
        ("L2_B_air", df2["sc_b_air"].to_numpy(float) / SD_L2 * 10.0),
        ("L2_C_micro", df2["sc_c_micro"].to_numpy(float) / SD_L2 * 10.0),
        ("L2_C_open", df2["sc_c_op"].to_numpy(float) / SD_L2 * 10.0),
        ("L2_D_old", df2["sc_d_old"].to_numpy(float) / SD_L2 * 10.0),
        ("L2_D_core_S45", df2["sc_d_core"].to_numpy(float) / SD_L2 * 10.0),
        ("L2_D_inst", df2["sc_d_inst"].to_numpy(float) / SD_L2 * 10.0),
        ("L2_D_zsxq", df2["sc_d_zsxq"].to_numpy(float) / SD_L2 * 10.0),
        ("L2_dP1_short", df2["d_p1"].to_numpy(float)),
        ("L2_dP2_10to20", df2["d_p2"].to_numpy(float)),
        ("L2_dP3a_fund4y", df2["d_p3a"].to_numpy(float)),
        ("L2_dQuad1", df2["d_quad1"].to_numpy(float)),
        ("L2_dNolead", df2["d_nolead"].to_numpy(float)),
    ]
    out = []
    for nm, cv in items:
        d = df2.copy()
        sp = sc_pre - cv
        d["score"] = np.where((sp >= 70.0) & c2_el, np.maximum(70.01, sp - 5.0), sp)
        out.append((nm, "s_20cm_l2_inst", d[km & (sp >= 70.0)].copy()))
    d_ny = df2.copy(); d_ny["score"] = sc_pre
    out.append(("L2_C2_rank_yield", "s_20cm_l2_inst", d_ny[km & (sc_pre >= 70.0)].copy()))
    d_nt = df2.copy(); d_nt["l2_tiebreak_bonus"] = 0.0
    out.append(("L2_ZSXQ_tiebreak", "s_20cm_l2_inst", d_nt[km & (sc_pre >= 70.0)].copy()))
    out.append(("L2_GATE_C2_fund8", "s_20cm_l2_inst", df2[df2["gate_a1_a4"].to_numpy(bool) & (sc_pre >= 70.0)].copy()))
    return out


def _l1_variants(df1: pd.DataFrame) -> list[tuple[str, str, pd.DataFrame]]:
    from step2_single_leg_loo_ablation import _l1_score_drop
    km = df1["gates_active"].to_numpy(bool)
    keys = [
        ("L1_A_op", "a_op"), ("L1_A_sr", "a_sr"), ("L1_A_zt60", "a_zt60"), ("L1_A_yz20", "a_yz20"),
        ("L1_B_d10st", "b_d10st"), ("L1_B_d10op", "b_d10op"), ("L1_B_pcnt", "b_pcnt"),
        ("L1_B_pr1", "b_pr1"), ("L1_B_op", "b_op"), ("L1_B_amt", "b_amt"), ("L1_B_demine", "b_demine"),
        ("L1_yz20_both", "yz20_both"), ("L1_KPL_mon", "k_mon_pts"), ("L1_dP1_short", "d_p1"), ("L1_dP2_siph", "d_p2_siph"),
    ]
    out = []
    for nm, dk in keys:
        d = df1.copy()
        d["score"] = _l1_score_drop(df1, dk)
        out.append((nm, "s_20cm_l1_lowopen", d[km & (d["score"] >= 70.0)].copy()))
    return out


def inject_20cm_pools(ctx: dict[str, Any], sub_map: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sids = set(sub_map.keys())
    def _one(pool: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
        cols = list(pool.columns)
        keep = pool[~pool["sid"].isin(sids)].copy()
        parts = [keep] + [sh.to_s61_rows(sd[(sd["buy_date"] >= lo) & (sd["buy_date"] <= hi)], sid, cols) for sid, sd in sub_map.items()]
        return pd.concat(parts, ignore_index=True)
    return _one(ctx["v2_b"], "2021-11-16", "2024-12-31"), _one(ctx["v3_b"], "2025-02-13", str(ctx["cal_l"][-1])), _one(ctx["v3_e"], "2026-01-05", str(ctx["cal_26"][-1]))


def eval_s61_variant(ctx: dict[str, Any], tag: str, v2f: pd.DataFrame, v3f: pd.DataFrame, vef: pd.DataFrame, ref_pack: dict[str, Any] | None = None) -> tuple[list[dict], list[dict], dict]:
    cal_h, cal_l, cal_26, prev_all = ctx["cal_h"], ctx["cal_l"], ctx["cal_26"], ctx["prev_all"]
    stk_map, rk_fn, hs300_map, zdjk_fn, mkt_amt_t = ctx["stk_map"], ctx["rk_fn"], ctx["hs300_map"], ctx["zdjk_fn"], ctx["mkt_amt_t"]
    t2_abn, t2_ext = ctx["t2_abn"], ctx["t2_ext"]
    hi_l, hi_e = str(cal_l[-1]), str(cal_26[-1])
    r2_80 = p3.run_s6_forward_mirror(v2f, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 80.0, 30.0, "plan_A")
    r3_80 = p3.run_s6_forward_mirror(v3f, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    r2_120 = p3.run_s6_forward_mirror(v2f, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
    r3_120 = p3.run_s6_forward_mirror(v3f, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    re_80 = p3.run_s6_forward_mirror(vef, t2_ext, stk_map, rk_fn, cal_26, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    re_120 = p3.run_s6_forward_mirror(vef, t2_ext, stk_map, rk_fn, cal_26, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    lk2 = p3.strip_luck_vs_ref(ref_pack["v2"], ref_pack["r2"]["tdf"], v2f, t2_abn, r2_120, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, "plan_A", ref_t2_df=t2_abn) if ref_pack else None
    lk3 = p3.strip_luck_vs_ref(ref_pack["v3"], ref_pack["r3"]["tdf"], v3f, t2_abn, r3_120, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t, ref_t2_df=t2_abn) if ref_pack else None
    lke = p3.strip_luck_vs_ref(ref_pack["ve"], ref_pack["re"]["tdf"], vef, t2_ext, re_120, stk_map, rk_fn, cal_26, prev_all, hs300_map, 120.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t, ref_t2_df=t2_ext) if ref_pack else None

    cal5, c3_5 = np.concatenate([r2_120["cal"], r3_120["cal"]]), np.concatenate([r2_120["c300"], r3_120["c300"]])
    dr80, dr120 = np.concatenate([r2_80["dr"], r3_80["dr"]]), np.concatenate([r2_120["dr"], r3_120["dr"]])
    tdf = pd.concat([r2_120["tdf"], r3_120["tdf"]], ignore_index=True)
    wins = [("M2_IS", "2021-11-16", "2024-12-31"), ("M3_OOS", "2025-02-13", hi_l), ("2026", "2026-01-01", hi_l), ("2026H2", "2026-07-01", hi_l), ("5Y", "2021-11-16", hi_l)]
    rows = []
    for wn, lo, hi in wins:
        p80, p120 = p3._compute_perf(cal5, dr80, c3_5, lo, hi), p3._compute_perf(cal5, dr120, c3_5, lo, hi)
        st = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)]
        rs = np.sort(st["net_ret"].to_numpy(float)) if len(st) else np.array([])
        top2_f = float(np.prod(1.0 + rs[-2:])) if len(rs) > 2 else 1.0
        casc_nav = p120["nav"]
        if lk2 is not None:
            if wn == "M2_IS":
                rc = lk2["res_casc"]; casc_nav = p3._compute_perf(rc["cal"], rc["dr"], rc["c300"], lo, hi)["nav"]
            elif wn in ("M3_OOS", "2026", "2026H2"):
                rc = lk3["res_casc"]; casc_nav = p3._compute_perf(rc["cal"], rc["dr"], rc["c300"], lo, hi)["nav"]
            else:
                c5 = np.concatenate([lk2["res_casc"]["cal"], lk3["res_casc"]["cal"]])
                d5 = np.concatenate([lk2["res_casc"]["dr"], lk3["res_casc"]["dr"]])
                x5 = np.concatenate([lk2["res_casc"]["c300"], lk3["res_casc"]["c300"]])
                casc_nav = p3._compute_perf(c5, d5, x5, lo, hi)["nav"]
        dew = p3._dew_stats(v2f, v3f, t2_abn, lo, hi, 120.0)
        rows.append({"variant": tag, "window": wn, "n_tr": len(st), "wr120%": round((st["net_ret"] > 0).mean() * 100, 1) if len(st) else 0.0,
                     "nav_80x": p80["nav"], "nav_120x": p120["nav"], "casc_120x": casc_nav, "exTop2_120x": round(p120["nav"] / max(top2_f, 1e-9), 4),
                     "mdd_120%": p120["mdd%"], "calmar120": p120["calmar"], "ex300_120pp": p120["ex300_pp"], **dew})
    pe80, pe120 = p3._compute_perf(re_80["cal"], re_80["dr"], re_80["c300"], "2026-01-05", hi_e), p3._compute_perf(re_120["cal"], re_120["dr"], re_120["c300"], "2026-01-05", hi_e)
    rse = np.sort(re_120["tdf"]["net_ret"].to_numpy(float)) if len(re_120["tdf"]) else np.array([])
    ce_nav = p3._compute_perf(lke["res_casc"]["cal"], lke["res_casc"]["dr"], lke["res_casc"]["c300"], "2026-01-05", hi_e)["nav"] if lke else pe120["nav"]
    rows.append({"variant": tag, "window": "Ext26", "n_tr": len(re_120["tdf"]), "wr120%": round((re_120["tdf"]["net_ret"] > 0).mean() * 100, 1),
                 "nav_80x": pe80["nav"], "nav_120x": pe120["nav"], "casc_120x": ce_nav,
                 "exTop2_120x": round(pe120["nav"] / max(float(np.prod(1.0 + rse[-2:])) if len(rse) > 2 else 1.0, 1e-9), 4),
                 "mdd_120%": pe120["mdd%"], "calmar120": pe120["calmar"], "ex300_120pp": pe120["ex300_pp"], **p3._dew_stats(v2f, vef, t2_ext, "2026-01-05", hi_e, 120.0)})
    diffs = []
    if lk2 is not None:
        for ep, lk in (("M2", lk2), ("M3", lk3), ("Ext26", lke)):
            diffs.append({"variant": tag, "epoch": ep, "drop_n": lk["drop_n"], "add_n": lk["add_n"], "casc_n": lk["casc_n"],
                          "dropped": "; ".join(f"{k[0]}|{k[1]}|{k[2]}({lk['b_keys'][k][0]}:{lk['b_keys'][k][1]*100:+.1f}%)" for k in lk["dr"]),
                          "added": "; ".join(f"{k[0]}|{k[1]}|{k[2]}({lk['v_keys'][k][0]}:{lk['v_keys'][k][1]*100:+.1f}%)" for k in lk["ad"])})
    return rows, diffs, {"v2": v2f, "v3": v3f, "ve": vef, "r2": r2_120, "r3": r3_120, "re": re_120}


def main() -> None:
    t0 = time.time()
    df4 = pd.read_parquet(CACHE_DIR / "l4_5y_pool.parquet")
    df2 = pd.read_parquet(CACHE_DIR / "l2_5y_pool.parquet")
    df1 = pd.read_parquet(CACHE_DIR / "l1_5y_pool.parquet")
    extra_c = set(df4["code6"]) | set(df2["code6"]) | set(df1["code6"])
    ctx = sh.load_s61_context(use_oh3=False, extra_codes=extra_c)

    b4 = apply_l4_s5_e02(df4[df4["gates_active"]].copy(), apply_e02=True)
    b2 = df2[df2["gates_active"] & (df2["score_pre_c2"] >= 70.0)].copy()
    b1 = df1[df1["gates_active"] & (df1["score"] >= 70.0)].copy()
    base_sub = {"s_20cm_l4_v11": b4, "s_20cm_l2_inst": b2, "s_20cm_l1_lowopen": b1}
    base_sig = {k: sorted(zip(v["buy_date"], v["code6"], (v["score"] + (v["l2_tiebreak_bonus"].fillna(0.0) if k == "s_20cm_l2_inst" else 0.0)).round(3))) for k, v in base_sub.items()}

    rows_p0, _, _ = eval_s61_variant(ctx, "P0_S61_OrigCache", ctx["v2_b"], ctx["v3_b"], ctx["v3_e"], None)
    v2_rb, v3_rb, ve_rb = inject_20cm_pools(ctx, base_sub)
    rows_rb, _, ref_pack = eval_s61_variant(ctx, "00_REBUILT_BASE", v2_rb, v3_rb, ve_rb, None)
    all_rows, all_diffs = rows_p0 + rows_rb, []

    variants = _l4_variants(df4) + _l2_variants(df2) + _l1_variants(df1)
    for tag, sid, sub_df in variants:
        sig = sorted(zip(sub_df["buy_date"], sub_df["code6"], (sub_df["score"] + (sub_df["l2_tiebreak_bonus"].fillna(0.0) if sid == "s_20cm_l2_inst" else 0.0)).round(3)))
        if sig == base_sig[sid]:
            for r in rows_rb:
                all_rows.append({**r, "variant": tag})
            for ep in ("M2", "M3", "Ext26"):
                all_diffs.append({"variant": tag, "epoch": ep, "drop_n": 0, "add_n": 0, "casc_n": 0, "dropped": "", "added": ""})
            print(f"[{tag:24s}] EXACT_ZERO_DIFF vs 00_REBUILT_BASE", flush=True)
            continue
        cur_sub = {**base_sub, sid: sub_df}
        v2f, v3f, vef = inject_20cm_pools(ctx, cur_sub)
        rw, df_l, _ = eval_s61_variant(ctx, tag, v2f, v3f, vef, ref_pack)
        all_rows.extend(rw); all_diffs.extend(df_l)
        m2r = next(r for r in rw if r["window"] == "M2_IS")
        m3r = next(r for r in rw if r["window"] == "M3_OOS")
        e26 = next(r for r in rw if r["window"] == "Ext26")
        print(f"[{tag:24s}] M2={m2r['nav_120x']:8.1f}x(casc={m2r['casc_120x']:8.1f}x) | M3={m3r['nav_120x']:8.1f}x(casc={m3r['casc_120x']:8.1f}x) | Ext26={e26['nav_120x']:6.1f}x(casc={e26['casc_120x']:6.1f}x)", flush=True)

    pd.DataFrame(all_rows).to_csv(OUT_DIR / "w8_s61_portfolio_loo.csv", index=False)
    pd.DataFrame(all_diffs).to_csv(OUT_DIR / "w8_s61_portfolio_diffs.csv", index=False)
    print(f"[Step3 DONE in {time.time()-t0:.1f}s] rows={len(all_rows)}")


if __name__ == "__main__":
    main()
