#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_gate5_f020_f037.py — Full Wave 5B Gate 5 Audit for 8 astock3 candidates + L1 uniform controls."""
from __future__ import annotations

import json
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

import _a3_common as ac  # noqa: E402
import _a3_builder as ab  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _fm_pit_audit as pa  # noqa: E402
import _w4a_builder as wb  # noqa: E402
import run_wave5b_audit as w5  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
import step1_lo_factor_ablation as s1  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
from _s7b_common import S42_BUNDLE_PKL, TRIB_PKL  # noqa: E402


def _make_delta_fn(lu: dict, fn: Callable[[dict[str, Any]], float]) -> Callable[[pd.DataFrame], np.ndarray]:
    def _df(df: pd.DataFrame) -> np.ndarray:
        dc = "d2_dt" if ("d2_dt" in df.columns and "dt" not in df.columns) else ("dt" if "dt" in df.columns else "buy_date")
        cc = "c6" if "c6" in df.columns else "code6"
        return np.array([fn(lu.get((str(d)[:10], str(c).zfill(6)), {})) for d, c in zip(df[dc], df[cc])], dtype=float)
    return _df


def _ret_stats(rets: list[float]) -> tuple[float, float]:
    if not rets:
        return np.nan, np.nan
    a = np.asarray(rets, dtype=float)
    return round(float(a.mean() * 100.0), 2), round(float((a > 0).mean() * 100.0), 1)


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
    b_pool = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)) for r in b80[~b80["is_untrig"].fillna(False)].itertuples(index=False)}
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

    dir_ad = swaps + unlocks
    dr_rets = [b_keys[k][1] for k in dr]
    ad_rets = [v_keys[k][1] for k in ad]
    dir_rets = [v_keys[k][1] for k in dir_ad]
    drop_x = float(np.prod([1.0 + x for x in dr_rets])) if dr_rets else 1.0
    dir_x = float(np.prod([1.0 + x for x in dir_rets])) if dir_rets else 1.0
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
            strip_26x = fe.calc_full_d15_metrics(rs80["dr"], rs80["dr"], rs80["c300"], rs80["tdf"], rs80["cal"], "2026-01-01", "2026-12-03")["nav_80x"]

    dr_avg, dr_wr = _ret_stats(dr_rets)
    ad_avg, ad_wr = _ret_stats(ad_rets)
    da_avg, da_wr = _ret_stats(dir_rets)
    return {
        "tag": tag, "epoch": ep, "n": met["n"], "wr%": met["wr%"], "nav80x": met["nav_80x"], "mdd%": met["mdd%"],
        "calmar": met["calmar"], "bl7%": met.get("big_loss_lt7%", np.nan), "y25_80x": met25.get("nav_80x", np.nan),
        "oos26_n": met26.get("n", np.nan), "oos26_80x": met26.get("nav_80x", np.nan), "oos26_mdd%": met26.get("mdd%", np.nan),
        "oos26_wr%": met26.get("wr%", np.nan), "drop_n": len(dr), "drop_avg%": dr_avg, "drop_wr%": dr_wr,
        "add_n": len(ad), "add_avg%": ad_avg, "add_wr%": ad_wr,
        "direct_add_n": len(dir_ad), "direct_add_avg%": da_avg, "direct_add_wr%": da_wr,
        "swap_n": len(swaps), "unlock_n": len(unlocks), "casc_n": len(cascs),
        "drop_comp_x": round(drop_x, 3), "dir_add_comp_x": round(dir_x, 3), "direct_net_mult": round(dir_x / max(drop_x, 1e-9), 3),
        "casc_comp_x": round(casc_x, 3), "stripCasc_80x": lk["stripCascade_80x"],
        "stripCasc_mdd%": strip_mdd, "stripCasc_26x": strip_26x, "stripTop1_80x": lk["stripTop1_80x"],
    }


def _build_specs(lus: dict[str, dict]) -> list[tuple[str, str, Any]]:
    f20 = _make_delta_fn(lus["F020"], lambda d: 1.0 if float(d.get("mkt_ldr_fail_t1", 0.0)) >= 1.0 else 0.0)
    f25 = _make_delta_fn(lus["F025"], lambda d: 1.0 if float(d.get("rebound_1b_gap4", 0.0)) >= 1.0 else 0.0)
    f27 = _make_delta_fn(lus["F027"], lambda d: 1.0 if float(d.get("t1_dormant_dredge", 0.0)) >= 1.0 else 0.0)
    f29 = _make_delta_fn(lus["F029"], lambda d: 1.0 if float(d.get("t2_ho_dump_before_zt", 0.0)) >= 1.0 else 0.0)
    f31 = _make_delta_fn(lus["F031"], lambda d: 1.0 if float(d.get("t1_mem_gene4", 0.0)) >= 1.0 else 0.0)
    f34 = _make_delta_fn(lus["F034"], lambda d: 1.0 if float(d.get("t1_yizi_leak_vol", 0.0)) >= 1.0 else 0.0)
    f36 = _make_delta_fn(lus["F036"], lambda d: 1.0 if float(d.get("t1_yizi_hot15", 0.0)) >= 1.0 else 0.0)
    f37 = _make_delta_fn(lus["F037"], lambda d: 1.0 if float(d.get("t1_no_inst_hi_px", 0.0)) >= 1.0 else 0.0)
    sc = lambda fn, w: (lambda df: fn(df) * w)
    specs: list[tuple[str, str, Any]] = [
        ("00_BASE_S44", "20", (None, 70.0, None, None)),
        ("CTRL_L1_THR67.0", "20", (None, 67.0, None, None)),
        ("CTRL_L1_THR65.0", "20", (None, 65.0, None, None)),
        ("CTRL_L1_THR61.0", "20", (None, 61.0, None, None)),
    ]
    for w in (3.0, 6.0, 9.0):
        specs.append((f"F020:L1_POS_+{int(w)}", "20", (sc(f20, w), 70.0, None, None)))
    for w in (-4.0, -8.0, -12.0, -999.0):
        lbl = "VETO" if w < -900 else str(int(w))
        specs.append((f"F037:3to4_REV_{lbl}", "34", sc(f37, w)))
    for w in (-3.0, -4.0, -5.0, -6.0, -7.0, -8.0, -9.0, -999.0):
        lbl = "VETO" if w < -900 else str(int(w))
        specs.append((f"F029:L4_REV_{lbl}", "20", (None, 70.0, None, sc(f29, w))))
    for w in (-6.0, -9.0, -999.0):
        lbl = "VETO" if w < -900 else str(int(w))
        specs.append((f"F029:L2_REV_{lbl}", "20", (None, 70.0, sc(f29, w), None)))
    for w4, w2 in [(-3.0, -6.0), (-6.0, -6.0), (-6.0, -9.0), (-3.0, -999.0), (-6.0, -999.0)]:
        l2 = "VETO" if w2 < -900 else str(int(w2))
        specs.append((f"F029:L4_{int(w4)}_L2_{l2}", "20", (None, 70.0, sc(f29, w2), sc(f29, w4))))
    for w in (-4.0, -8.0, -12.0, -999.0):
        lbl = "VETO" if w < -900 else str(int(w))
        specs.append((f"F036:2to3_REV_{lbl}", "23", sc(f36, w)))
    for w in (-3.0, -6.0, -9.0, -999.0):
        lbl = "VETO" if w < -900 else str(int(w))
        specs.append((f"F025:L2_REV_{lbl}", "20", (None, 70.0, sc(f25, w), None)))
    for w in (15.0, 30.0, 45.0):
        specs.append((f"F027:1to2_POS_+{int(w)}", "12", sc(f27, w)))
    for w in (3.0, 6.0, 9.0):
        specs.append((f"F034:L2_POS_+{int(w)}", "20", (None, 70.0, sc(f34, w), None)))
    for w in (-3.0, -6.0, -9.0, -999.0):
        lbl = "VETO" if w < -900 else str(int(w))
        specs.append((f"F031:L4_REV_{lbl}", "20", (None, 70.0, None, sc(f31, w))))
    return specs


def _judge_rows(df_res: pd.DataFrame) -> pd.DataFrame:
    b2 = df_res[(df_res["tag"] == "00_BASE_S44") & (df_res["epoch"] == "M2_Hist9S")].iloc[0]
    b3 = df_res[(df_res["tag"] == "00_BASE_S44") & (df_res["epoch"] == "M3_Live2Y")].iloc[0]
    out = []
    for tag, grp in df_res.groupby("tag", sort=False):
        r2 = grp[grp["epoch"] == "M2_Hist9S"].iloc[0]
        r3 = grp[grp["epoch"] == "M3_Live2Y"].iloc[0]
        r2_ok = (r2["nav80x"] >= b2["nav80x"]) and (r2["stripCasc_80x"] >= b2["nav80x"]) and (abs(r2["mdd%"]) <= abs(b2["mdd%"]) + 1.0)
        r3_ok = (r3["nav80x"] >= b3["nav80x"]) and (r3["stripCasc_80x"] >= b3["nav80x"]) and (abs(r3["mdd%"]) <= abs(b3["mdd%"]) + 1.0) and (r3["oos26_80x"] >= b3["oos26_80x"]) and (r3["stripCasc_26x"] >= b3["oos26_80x"])
        strict_gain = (r2["stripCasc_80x"] > b2["nav80x"]) or (r3["stripCasc_80x"] > b3["nav80x"])
        both_strict = (r2["stripCasc_80x"] > b2["nav80x"]) and (r3["stripCasc_80x"] > b3["nav80x"])
        v = "BASE" if tag == "00_BASE_S44" else ("PASS_BOTH" if (r2_ok and r3_ok and both_strict) else ("PASS_ONE_NOREG" if (r2_ok and r3_ok and strict_gain) else "FAIL"))
        for _, rr in grp.iterrows():
            d = rr.to_dict(); d["gate5_verdict"] = v; out.append(d)
    return pd.DataFrame(out)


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

    d12 = pickle.load(open(ac.W2A_DIR / "_cache/w2a_1to2_data.pkl", "rb"))
    d23 = pickle.load(open(ac.W2A_DIR / "_cache/w2a_2to3_data.pkl", "rb"))
    d34 = pickle.load(open(ac.W2A_DIR / "_cache/w2a_3to4_data.pkl", "rb"))
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    audit_tf = json.loads(s1.spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in s1.s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030).get("1to2", [])}
    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in s1.s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080).get("1to2", [])}

    w3_d80 = comp["w3a"]["modes"]["kpl_zsxq_fixed"]["d80"]
    tpairs = (
        set(zip(comp["pack"]["l1"]["dt"].astype(str).str[:10], comp["pack"]["l1"]["c6"].astype(str).str.zfill(6)))
        | set(zip(comp["pack"]["l2"]["dt"].astype(str).str[:10], comp["pack"]["l2"]["c6"].astype(str).str.zfill(6)))
        | set(zip(comp["pack"]["l4"]["dt"].astype(str).str[:10], comp["pack"]["l4"]["c6"].astype(str).str.zfill(6)))
        | set(zip(w3_d80["buy_date"].astype(str).str[:10], w3_d80["code6"].astype(str).str.zfill(6)))
        | set(zip(d34["df_all"]["dt"].astype(str).str[:10], d34["df_all"]["c6"].astype(str).str.zfill(6)))
        | set(zip(d12["df_h"]["d2_dt"].astype(str).str[:10], d12["df_h"]["c6"].astype(str).str.zfill(6)))
        | set(zip(d12["df_tf"]["dt"].astype(str).str[:10], d12["df_tf"]["c6"].astype(str).str.zfill(6)))
        | set(zip(d23["df_h"]["dt"].astype(str).str[:10], d23["df_h"]["c6"].astype(str).str.zfill(6)))
        | set(zip(d23["df_tf"]["dt"].astype(str).str[:10], d23["df_tf"]["c6"].astype(str).str.zfill(6)))
        | set(zip(comp["pack"]["d80_9"]["buy_date"].astype(str).str[:10], comp["pack"]["d80_9"]["code6"].astype(str).str.zfill(6)))
    )
    _, lus = ac.build_lu_all(list(ac.PLUGINS.keys()), target_pairs=tpairs)
    print(f"[Boot + Factors ready in {time.time() - t0:.1f}s]", flush=True)

    cal_h = [d for d in cal_all if "2021-11-16" <= d <= "2024-12-31"]
    cal_l = [d for d in assets["cal_full"] if "2025-02-13" <= d <= "2026-12-03"]
    b_h30, pm_h, sp_h = w5._build_2124_df(comp, wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False), "030", "2021-11-16")
    b_h80, _, _ = w5._build_2124_df(comp, wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False), "080", "2021-11-16")
    b_l30, pm_l, sp_l = wb.build_step_dfs(comp, wb.cfg_full(s6_u5_abn12_p14=False), "TrackB_Tier0_SZ", "030")
    b_l80, _, _ = wb.build_step_dfs(comp, wb.cfg_full(s6_u5_abn12_p14=False), "TrackB_Tier0_SZ", "080")
    rb_h80 = fe.run_daybyday_forward_mirror(assets, b_h80, s2b.make_custom_rank_key(pm_h, "s4_default", sp_h), cal_h, prev_all, raw_pit["hs300_map"], "080", ice_3d_map=raw_pit["ice_3d_max"])
    rb_l80 = fe.run_daybyday_forward_mirror(assets, b_l80, s2b.make_custom_rank_key(pm_l, "s4_default", sp_l), cal_l, prev_all, raw_pit["hs300_map"], "080", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=raw_pit["mkt_amt_t"], ice_3d_map=raw_pit["ice_3d_max"])
    non20_h30, non20_h80 = b_h30[~b_h30["sid"].isin(wb.RANGLU_SIDS)].copy(), b_h80[~b_h80["sid"].isin(wb.RANGLU_SIDS)].copy()
    non20_l30, non20_l80 = b_l30[~b_l30["sid"].isin(wb.RANGLU_SIDS)].copy(), b_l80[~b_l80["sid"].isin(wb.RANGLU_SIDS)].copy()
    df20_h30_b, df20_h80_b = b_h30[b_h30["sid"].isin(wb.RANGLU_SIDS)].copy(), b_h80[b_h80["sid"].isin(wb.RANGLU_SIDS)].copy()
    df20_l30_b, df20_l80_b = b_l30[b_l30["sid"].isin(wb.RANGLU_SIDS)].copy(), b_l80[b_l80["sid"].isin(wb.RANGLU_SIDS)].copy()
    def _f20(df20):
        is14 = df20["sid"].isin(["s_20cm_l1_lowopen", "s_20cm_l4_v11"]).to_numpy(bool)
        d = df20[~(is14 & (df20["sw2_max_stk"].fillna(0.0).to_numpy(float) >= 4.0))].copy()
        return d[~h7.build_filter_mask(d, wb.W1_RULES, True)].copy()
    def _swap_sid(base_df, rep_df, sid):
        return pd.concat([base_df[base_df["sid"] != sid], rep_df], ignore_index=True)

    rows, diff_rows = [], []
    for tag, mode, arg in _build_specs(lus):
        if mode == "20":
            l1_fn, l1_thr, l2_fn, l4_fn = arg
            if l1_fn is None and l1_thr == 70.0 and l2_fn is None and l4_fn is None:
                vh30, vh80, vl30, vl80 = b_h30, b_h80, b_l30, b_l80
            else:
                vh30 = pd.concat([non20_h30, _f20(ab.build_2124_20cm_custom(comp, 0.0030, "2021-11-16", l1_fn, l1_thr, l2_fn, l4_fn))], ignore_index=True)
                vh80 = pd.concat([non20_h80, _f20(ab.build_2124_20cm_custom(comp, 0.0080, "2021-11-16", l1_fn, l1_thr, l2_fn, l4_fn))], ignore_index=True)
                vl30 = pd.concat([non20_l30, ab.build_2526_20cm_custom(comp, "030", l1_fn, l1_thr, l2_fn, l4_fn)], ignore_index=True)
                vl80 = pd.concat([non20_l80, ab.build_2526_20cm_custom(comp, "080", l1_fn, l1_thr, l2_fn, l4_fn)], ignore_index=True)
        else:
            sid_t = {"34": "s_3to4", "23": "s_2to3", "12": "s_1to2"}[mode]
            if mode == "34":
                o30, o80 = ab.build_3to4_custom(comp, d34, s42, prev_all, raw_pit["ice_3d_max"], arg)
            elif mode == "23":
                o30, o80 = ab.build_2to3_custom(comp, d23, s42, p_trib, prev_all, raw_pit["ice_3d_max"], arg, arg)
            else:
                o30, o80 = ab.build_1to2_custom(comp, d12, s42, p_trib, tf30_12, tf80_12, prev_all, raw_pit["ice_3d_max"], arg, arg)
            o30 = o30[~h7.build_filter_mask(o30, wb.W1_RULES, True)].copy()
            o80 = o80[~h7.build_filter_mask(o80, wb.W1_RULES, True)].copy()
            vh30, vh80 = _swap_sid(b_h30, o30[o30["buy_date"] < "2025-01-01"], sid_t), _swap_sid(b_h80, o80[o80["buy_date"] < "2025-01-01"], sid_t)
            vl30, vl80 = _swap_sid(b_l30, o30, sid_t), _swap_sid(b_l80, o80, sid_t)
        rows.append(_eval_var_epoch(tag, "M2_Hist9S", False, cal_h, "2021-11-16", "2024-12-31", b_h80, rb_h80, vh30, vh80, pm_h, sp_h, assets, prev_all, raw_pit, zdjk_fn, diff_rows))
        rows.append(_eval_var_epoch(tag, "M3_Live2Y", True, cal_l, "2025-02-13", "2026-12-03", b_l80, rb_l80, vl30, vl80, pm_l, sp_l, assets, prev_all, raw_pit, zdjk_fn, diff_rows))
        print(f"  done {tag}: M2={rows[-2]['nav80x']}x(st={rows[-2]['stripCasc_80x']}x) | M3={rows[-1]['nav80x']}x(26={rows[-1]['oos26_80x']}x,st={rows[-1]['stripCasc_80x']}x)", flush=True)

    df_res = _judge_rows(pd.DataFrame(rows))
    df_res.to_csv(CUR / "gate5_f020_f037_results.csv", index=False)
    pd.DataFrame(diff_rows).to_csv(CUR / "gate5_f020_f037_trade_diffs.csv", index=False)
    print(f"\n[Wave A3 Gate5 DONE in {time.time() - t0:.1f}s]", flush=True)
    for ep in ("M2_Hist9S", "M3_Live2Y"):
        print(f"\n=== {ep} ===")
        sub = df_res[df_res["epoch"] == ep]
        cols = ["tag", "n", "wr%", "nav80x", "mdd%", "bl7%", "oos26_80x", "drop_n", "add_n", "direct_add_n", "casc_n", "direct_net_mult", "stripCasc_80x", "stripCasc_26x", "gate5_verdict"]
        print(sub[cols].to_string(index=False))


if __name__ == "__main__":
    main()
