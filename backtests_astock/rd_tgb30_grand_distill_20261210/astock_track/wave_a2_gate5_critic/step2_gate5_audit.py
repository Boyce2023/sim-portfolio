#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_gate5_audit.py — Gate 5 Wave 5B Forward-Mirror + Luck-Strip Audit across all survivors & L1 controls."""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _common_critic as cc  # noqa: E402
import _gate5_builder as gb  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _fm_pit_audit as pa  # noqa: E402
import _w4a_builder as wb  # noqa: E402
import run_wave5b_audit as w5  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
from _s7b_common import S42_BUNDLE_PKL  # noqa: E402


def _make_delta_fn(lu: dict, fn: Callable[[dict[str, Any]], float]) -> Callable[[pd.DataFrame], np.ndarray]:
    def _df(df: pd.DataFrame) -> np.ndarray:
        dc = "dt" if "dt" in df.columns else "buy_date"
        ccol = "c6" if "c6" in df.columns else "code6"
        return np.array([fn(lu.get((str(d)[:10], str(c).zfill(6)), {})) for d, c in zip(df[dc], df[ccol])], dtype=float)
    return _df


def _eval_var_epoch(
    tag: str, ep: str, is_live: bool, cal_use: list[str], lo: str, hi: str,
    b80: pd.DataFrame, rb80: dict, v30: pd.DataFrame, v80: pd.DataFrame,
    pm: dict, sp: dict | None, assets: dict, prev_all: dict, raw_pit: dict, zdjk_fn: Any,
    diff_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    rk = s2b.make_custom_rank_key(pm, "s4_default", sp)
    kw = dict(zdjk_fn=zdjk_fn, apply_u1_zdjk=is_live, apply_u6_5ban_amt=is_live,
              mkt_amt_map=raw_pit["mkt_amt_t"], ice_3d_map=raw_pit["ice_3d_max"])
    rv80 = fe.run_daybyday_forward_mirror(assets, v80, rk, cal_use, prev_all, raw_pit["hs300_map"], "080", **kw)
    met = fe.calc_full_d15_metrics(rv80["dr"], rv80["dr"], rv80["c300"], rv80["tdf"], rv80["cal"], lo, hi)
    met26 = fe.calc_full_d15_metrics(rv80["dr"], rv80["dr"], rv80["c300"], rv80["tdf"], rv80["cal"], "2026-01-01", "2026-12-03") if is_live else {}
    met25 = fe.calc_full_d15_metrics(rv80["dr"], rv80["dr"], rv80["c300"], rv80["tdf"], rv80["cal"], "2025-02-13", "2025-12-31") if is_live else {}

    b_keys = {(r.buy_date, r.sid, r.code6): (r.name, float(r.net_ret)) for r in rb80["tdf"].itertuples(index=False)}
    v_keys = {(r.buy_date, r.sid, r.code6): (r.name, float(r.net_ret)) for r in rv80["tdf"].itertuples(index=False)}
    b_pool = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6))
              for r in b80[~b80["is_untrig"].fillna(False)].itertuples(index=False)}
    dr = sorted(set(b_keys) - set(v_keys))
    ad = sorted(set(v_keys) - set(b_keys))
    dr_dts = {k[0] for k in dr}
    swaps, unlocks, cascs = [], [], []
    for k in ad:
        if k[0] in dr_dts:
            swaps.append(k)
        elif k[1] == "s_abn12" or (k not in b_pool):
            unlocks.append(k)
        else:
            cascs.append(k)
    for k in dr:
        diff_rows.append({"tag": tag, "epoch": ep, "kind": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": b_keys[k][0], "ret80%": round(b_keys[k][1] * 100, 2)})
    for kind, lst in [("SWAP", swaps), ("UNLOCK", unlocks), ("CASCADE", cascs)]:
        for k in lst:
            diff_rows.append({"tag": tag, "epoch": ep, "kind": kind, "buy_date": k[0], "sid": k[1], "code6": k[2], "name": v_keys[k][0], "ret80%": round(v_keys[k][1] * 100, 2)})

    drop_x = float(np.prod([1.0 + b_keys[k][1] for k in dr])) if dr else 1.0
    dir_ad = swaps + unlocks
    dir_x = float(np.prod([1.0 + v_keys[k][1] for k in dir_ad])) if dir_ad else 1.0
    casc_x = float(np.prod([1.0 + v_keys[k][1] for k in cascs])) if cascs else 1.0
    lk = w5._strip_luck_forward(assets, b80, rb80["tdf"], v30, v80, rv80["tdf"], pm, sp, cal_use, prev_all,
                               raw_pit["hs300_map"], zdjk_fn, is_live, is_live, raw_pit["mkt_amt_t"])
    strip_26x, strip_mdd = met26.get("nav_80x", np.nan), met["mdd%"]
    if cascs:
        bset = set(cascs)
        m8 = pd.Series(list(zip(v80["buy_date"].astype(str), v80["sid"].astype(str), v80["code6"].astype(str)))).isin(bset).to_numpy(bool)
        rs80 = fe.run_daybyday_forward_mirror(assets, v80[~m8], rk, cal_use, prev_all, raw_pit["hs300_map"], "080", **kw)
        ms = fe.calc_full_d15_metrics(rs80["dr"], rs80["dr"], rs80["c300"], rs80["tdf"], rs80["cal"], lo, hi)
        strip_mdd = ms["mdd%"]
        if is_live:
            ms26 = fe.calc_full_d15_metrics(rs80["dr"], rs80["dr"], rs80["c300"], rs80["tdf"], rs80["cal"], "2026-01-01", "2026-12-03")
            strip_26x = ms26["nav_80x"]

    return {
        "tag": tag, "epoch": ep, "n": met["n"], "wr%": met["wr%"], "nav80x": met["nav_80x"], "mdd%": met["mdd%"],
        "calmar": met["calmar"], "y25_80x": met25.get("nav_80x", np.nan), "oos26_80x": met26.get("nav_80x", np.nan),
        "oos26_mdd%": met26.get("mdd%", np.nan), "drop_n": len(dr), "add_n": len(ad),
        "swap_n": len(swaps), "unlock_n": len(unlocks), "casc_n": len(cascs),
        "drop_comp_x": round(drop_x, 3), "dir_add_comp_x": round(dir_x, 3),
        "direct_net_mult": round(dir_x / max(drop_x, 1e-9), 3), "casc_comp_x": round(casc_x, 3),
        "stripCasc_80x": lk["stripCascade_80x"], "stripCasc_mdd%": strip_mdd, "stripCasc_26x": strip_26x,
        "stripTop1_80x": lk["stripTop1_80x"], "stripAllNonSame_80x": lk["stripAllNonSameDt_80x"],
    }


def main() -> None:
    t0 = time.time()
    raw_pit = pa.recompute_causal_sfc_tables()
    zdjk_fn = pa.make_strict_zdjk_checker(pa.load_zdjk_records())
    comp = wb.load_w4a_bundle()
    assets, cal_all = comp["assets"], raw_pit["cal_all"]
    prev_all = {cal_all[i]: cal_all[i - 1] for i in range(1, len(cal_all))}
    enr = pa.enrich_missing_pit_features([
        comp["pack"]["d30_9"], comp["pack"]["d80_9"], pd.DataFrame(comp["o34_d"][0]),
        pd.DataFrame(comp["o34_d"][1]), pd.DataFrame(comp["o45_h"][0]), pd.DataFrame(comp["o45_h"][1]),
    ], prev_all, raw_pit["ice_3d_max"])
    comp["pack"]["d30_9"], comp["pack"]["d80_9"] = enr[0], enr[1]
    comp["o34_d"] = (enr[2].to_dict("records"), enr[3].to_dict("records"))
    comp["o45_h"] = (enr[4].to_dict("records"), enr[5].to_dict("records"))

    d34 = pickle.load(open(cc.W2A_DIR / "_cache/w2a_3to4_data.pkl", "rb"))
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    print(f"[Boot loaded in {time.time() - t0:.1f}s]", flush=True)

    # Target pairs for factor lookup
    w3_d80 = comp["w3a"]["modes"]["kpl_zsxq_fixed"]["d80"]
    tpairs = (
        set(zip(comp["pack"]["l1"]["dt"].astype(str).str[:10], comp["pack"]["l1"]["c6"].astype(str).str.zfill(6)))
        | set(zip(comp["pack"]["l4"]["dt"].astype(str).str[:10], comp["pack"]["l4"]["c6"].astype(str).str.zfill(6)))
        | set(zip(w3_d80["buy_date"].astype(str).str[:10], w3_d80["code6"].astype(str).str.zfill(6)))
        | set(zip(d34["df_all"]["dt"].astype(str).str[:10], d34["df_all"]["c6"].astype(str).str.zfill(6)))
    )
    _, lus = cc.build_lu_all(["F009", "F011", "F013", "F014", "F015", "F016", "F018", "F019"], target_pairs=tpairs)
    print(f"[Factors loaded in {time.time() - t0:.1f}s]", flush=True)

    # Base pools + baseline forward-mirror runs
    cal_h = [d for d in cal_all if "2021-11-16" <= d <= "2024-12-31"]
    cal_l = [d for d in assets["cal_full"] if "2025-02-13" <= d <= "2026-12-03"]
    cfg_h = wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False)
    cfg_l = wb.cfg_full(s6_u5_abn12_p14=False)
    b_h30, pm_h, sp_h = w5._build_2124_df(comp, cfg_h, "030", "2021-11-16")
    b_h80, _, _ = w5._build_2124_df(comp, cfg_h, "080", "2021-11-16")
    b_l30, pm_l, sp_l = wb.build_step_dfs(comp, cfg_l, "TrackB_Tier0_SZ", "030")
    b_l80, _, _ = wb.build_step_dfs(comp, cfg_l, "TrackB_Tier0_SZ", "080")
    non20_h30 = b_h30[~b_h30["sid"].isin(wb.RANGLU_SIDS)].copy()
    non20_h80 = b_h80[~b_h80["sid"].isin(wb.RANGLU_SIDS)].copy()
    non20_l30 = b_l30[~b_l30["sid"].isin(wb.RANGLU_SIDS)].copy()
    non20_l80 = b_l80[~b_l80["sid"].isin(wb.RANGLU_SIDS)].copy()

    rb_h80 = fe.run_daybyday_forward_mirror(assets, b_h80, s2b.make_custom_rank_key(pm_h, "s4_default", sp_h), cal_h, prev_all, raw_pit["hs300_map"], "080", ice_3d_map=raw_pit["ice_3d_max"])
    rb_l80 = fe.run_daybyday_forward_mirror(assets, b_l80, s2b.make_custom_rank_key(pm_l, "s4_default", sp_l), cal_l, prev_all, raw_pit["hs300_map"], "080", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=raw_pit["mkt_amt_t"], ice_3d_map=raw_pit["ice_3d_max"])

    def _filt20(df20: pd.DataFrame) -> pd.DataFrame:
        is_l14 = df20["sid"].isin(["s_20cm_l1_lowopen", "s_20cm_l4_v11"]).to_numpy(bool)
        d = df20[~(is_l14 & (df20["sw2_max_stk"].fillna(0.0).to_numpy(float) >= 4.0))].copy()
        return d[~h7.build_filter_mask(d, wb.W1_RULES, True)].copy()

    # Build scenario specs: (tag, mode, fn_or_thr)
    specs = [
        ("00_BASE_S44", "L1", (None, 70.0, None)),
        ("CTRL_L1_THR69.5", "L1", (None, 69.5, None)),
        ("CTRL_L1_THR68.0", "L1", (None, 68.0, None)),
        ("CTRL_L1_THR67.0", "L1", (None, 67.0, None)),
        ("CTRL_L1_THR65.0", "L1", (None, 65.0, None)),
        ("F011:L1_REV_-3", "L1", (_make_delta_fn(lus["F011"], lambda d: -3.0 * float(d.get("theme_struct_sig", 0.0))), 70.0, None)),
        ("F011:L1_REV_-5", "L1", (_make_delta_fn(lus["F011"], lambda d: -5.0 * float(d.get("theme_struct_sig", 0.0))), 70.0, None)),
        ("F019:L1_POS_+3", "L1", (_make_delta_fn(lus["F019"], lambda d: 3.0 if float(d.get("t1_rz_overheat", 0.0)) >= 1.0 else 0.0), 70.0, None)),
        ("F019:L1_POS_+6", "L1", (_make_delta_fn(lus["F019"], lambda d: 6.0 if float(d.get("t1_rz_overheat", 0.0)) >= 1.0 else 0.0), 70.0, None)),
        ("F019:L1_POS_+9", "L1", (_make_delta_fn(lus["F019"], lambda d: 9.0 if float(d.get("t1_rz_overheat", 0.0)) >= 1.0 else 0.0), 70.0, None)),
        ("F014:L1_POS_+3", "L1", (_make_delta_fn(lus["F014"], lambda d: 3.0 if float(d.get("dt20_clearing_turn", 0.0)) >= 1.0 else 0.0), 70.0, None)),
        ("F015:L1_POS_+3", "L1", (_make_delta_fn(lus["F015"], lambda d: 3.0 if float(d.get("div_wts_open", 0.0)) >= 1.0 else (-3.0 if float(d.get("div_overheat_gt6", 0.0)) >= 1.0 else 0.0)), 70.0, None)),
        ("F015:L1_POS_+5", "L1", (_make_delta_fn(lus["F015"], lambda d: 5.0 if float(d.get("div_wts_open", 0.0)) >= 1.0 else (-5.0 if float(d.get("div_overheat_gt6", 0.0)) >= 1.0 else 0.0)), 70.0, None)),
        ("F009:L1_POS_+5", "L1", (_make_delta_fn(lus["F009"], lambda d: 5.0 if float(d.get("mkt_space_ratio", 0.0)) >= 0.15 else 0.0), 70.0, None)),
        ("F013:L1_POS_+5", "L1", (_make_delta_fn(lus["F013"], lambda d: 5.0 if float(d.get("abn_neg_eco", 0.0)) >= 1.0 else 0.0), 70.0, None)),
        ("F016:L1_POS_+6", "L1", (_make_delta_fn(lus["F016"], lambda d: 6.0 if float(d.get("t1_lasa_hi12", 0.0)) >= 1.0 else 0.0), 70.0, None)),
        ("F018:L4_REV_-3", "L1", (None, 70.0, _make_delta_fn(lus["F018"], lambda d: -3.0 if float(d.get("t1_blowoff_4x", 0.0)) >= 1.0 else 0.0))),
        ("F018:L4_REV_-6", "L1", (None, 70.0, _make_delta_fn(lus["F018"], lambda d: -6.0 if float(d.get("t1_blowoff_4x", 0.0)) >= 1.0 else 0.0))),
        ("F016:3to4_REV_-8", "34", _make_delta_fn(lus["F016"], lambda d: -8.0 if float(d.get("t1_lasa_hi12", 0.0)) >= 1.0 else 0.0)),
        ("F016:3to4_REV_-12", "34", _make_delta_fn(lus["F016"], lambda d: -12.0 if float(d.get("t1_lasa_hi12", 0.0)) >= 1.0 else 0.0)),
        ("F016:3to4_REV_VETO", "34", _make_delta_fn(lus["F016"], lambda d: -999.0 if float(d.get("t1_lasa_hi12", 0.0)) >= 1.0 else 0.0)),
    ]

    df20_h30_base = b_h30[b_h30["sid"].isin(wb.RANGLU_SIDS)].copy()
    df20_h80_base = b_h80[b_h80["sid"].isin(wb.RANGLU_SIDS)].copy()
    df20_l30_base = b_l30[b_l30["sid"].isin(wb.RANGLU_SIDS)].copy()
    df20_l80_base = b_l80[b_l80["sid"].isin(wb.RANGLU_SIDS)].copy()

    rows, diff_rows = [], []
    for tag, mode, arg in specs:
        if mode == "L1":
            l1_fn, l1_thr, l4_fn = arg
            if l1_fn is None and l1_thr == 70.0 and l4_fn is None:
                vh30, vh80, vl30, vl80 = b_h30, b_h80, b_l30, b_l80
            else:
                vh30 = pd.concat([non20_h30, _filt20(gb.build_2124_20cm_custom(comp, 0.0030, "2021-11-16", l1_fn, l1_thr, l4_fn))], ignore_index=True)
                vh80 = pd.concat([non20_h80, _filt20(gb.build_2124_20cm_custom(comp, 0.0080, "2021-11-16", l1_fn, l1_thr, l4_fn))], ignore_index=True)
                vl30 = pd.concat([non20_l30, gb.build_2526_20cm_custom(comp, "030", l1_fn, l1_thr, l4_fn)], ignore_index=True)
                vl80 = pd.concat([non20_l80, gb.build_2526_20cm_custom(comp, "080", l1_fn, l1_thr, l4_fn)], ignore_index=True)
        else:
            o30, o80 = gb.build_3to4_custom(comp, d34, s42, prev_all, raw_pit["ice_3d_max"], arg)
            o30 = o30[~h7.build_filter_mask(o30, wb.W1_RULES, True)].copy()
            o80 = o80[~h7.build_filter_mask(o80, wb.W1_RULES, True)].copy()
            vh30 = pd.concat([non20_h30[non20_h30["sid"] != "s_3to4"], o30[o30["buy_date"] < "2025-01-01"], df20_h30_base], ignore_index=True)
            vh80 = pd.concat([non20_h80[non20_h80["sid"] != "s_3to4"], o80[o80["buy_date"] < "2025-01-01"], df20_h80_base], ignore_index=True)
            vl30 = pd.concat([non20_l30[non20_l30["sid"] != "s_3to4"], o30, df20_l30_base], ignore_index=True)
            vl80 = pd.concat([non20_l80[non20_l80["sid"] != "s_3to4"], o80, df20_l80_base], ignore_index=True)

        rows.append(_eval_var_epoch(tag, "M2_Hist9S", False, cal_h, "2021-11-16", "2024-12-31", b_h80, rb_h80, vh30, vh80, pm_h, sp_h, assets, prev_all, raw_pit, zdjk_fn, diff_rows))
        rows.append(_eval_var_epoch(tag, "M3_Live2Y", True, cal_l, "2025-02-13", "2026-12-03", b_l80, rb_l80, vl30, vl80, pm_l, sp_l, assets, prev_all, raw_pit, zdjk_fn, diff_rows))
        print(f"  done {tag}: Hist9S={rows[-2]['nav80x']}x(strip={rows[-2]['stripCasc_80x']}x) | Live2Y={rows[-1]['nav80x']}x(26={rows[-1]['oos26_80x']}x,strip={rows[-1]['stripCasc_80x']}x)", flush=True)

    df_res = pd.DataFrame(rows)
    df_diff = pd.DataFrame(diff_rows)
    df_res.to_csv(cc.OUT_DIR / "gate5_wave5b_results.csv", index=False)
    df_diff.to_csv(cc.OUT_DIR / "gate5_trade_diffs.csv", index=False)
    print(f"\n[Gate5 DONE in {time.time() - t0:.1f}s]")
    for ep in ("M2_Hist9S", "M3_Live2Y"):
        print(f"\n=== GATE 5 SUMMARY: {ep} ===")
        sub = df_res[df_res["epoch"] == ep]
        cols = ["tag", "n", "wr%", "nav80x", "mdd%", "y25_80x", "oos26_80x", "drop_n", "add_n", "swap_n", "unlock_n", "casc_n", "direct_net_mult", "stripCasc_80x", "stripCasc_mdd%", "stripCasc_26x"]
        print(sub[cols].to_string(index=False))


if __name__ == "__main__":
    main()
