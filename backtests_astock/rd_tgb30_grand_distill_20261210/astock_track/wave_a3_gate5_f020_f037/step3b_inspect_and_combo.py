#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3b_inspect_and_combo.py — Inspect exact drop_n/add_n trades, 2026 OOS legs, and survivor combo/LOO ablation."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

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
import step2_gate5_f020_f037 as g5  # noqa: E402
from _s7b_common import S42_BUNDLE_PKL, TRIB_PKL  # noqa: E402


def summarize_diffs() -> None:
    res = pd.read_csv(CUR / "gate5_f020_f037_results.csv")
    diffs = pd.read_csv(CUR / "gate5_f020_f037_trade_diffs.csv")
    print("=== SURVIVORS & KEY VARIANTS TRADE-BY-TRADE DIFFS ===")
    for tag, grp in res.groupby("tag", sort=False):
        v = grp["gate5_verdict"].iloc[0]
        if v == "BASE":
            continue
        sub = diffs[diffs["tag"] == tag]
        if sub.empty and tag.startswith(("F025", "F027", "F034", "F036", "F037", "F020")):
            print(f"\n[{tag}] ({v}) -> 0 portfolio trade changes in BOTH epochs")
            continue
        if v in ("PASS_BOTH", "PASS_ONE_NOREG") or tag in (
            "CTRL_L1_THR67.0", "CTRL_L1_THR65.0", "CTRL_L1_THR61.0",
            "F020:L1_POS_+3", "F020:L1_POS_+9",
            "F037:3to4_REV_-12", "F037:3to4_REV_VETO",
            "F029:L4_REV_-3", "F029:L4_REV_-6", "F029:L2_REV_-6", "F029:L2_REV_-9", "F029:L2_REV_VETO", "F029:L4_-6_L2_-6",
            "F036:2to3_REV_-8", "F036:2to3_REV_-12",
            "F025:L2_REV_-3", "F025:L2_REV_-6", "F025:L2_REV_VETO",
            "F027:1to2_POS_+30", "F027:1to2_POS_+45",
            "F034:L2_POS_+3", "F034:L2_POS_+6", "F034:L2_POS_+9",
            "F031:L4_REV_-3", "F031:L4_REV_-6",
        ):
            r2 = grp[grp["epoch"] == "M2_Hist9S"].iloc[0]
            r3 = grp[grp["epoch"] == "M3_Live2Y"].iloc[0]
            print(f"\n[{tag}] ({v}) M2={r2['nav80x']}x(st={r2['stripCasc_80x']}x,mdd={r2['mdd%']}%) M3={r3['nav80x']}x(26={r3['oos26_80x']}x,st={r3['stripCasc_80x']}x,st26={r3['stripCasc_26x']}x,mdd={r3['mdd%']}%)")
            for ep in ("M2_Hist9S", "M3_Live2Y"):
                se = sub[sub["epoch"] == ep]
                if not se.empty:
                    print(f"  {ep} diffs ({len(se)}):")
                    for r in se.to_dict("records"):
                        print(f"    {r['kind']:7s} {r['buy_date']} {r['sid']:16s} {str(r['code6']).zfill(6)} {r['name']:8s} {r['ret80%']:+.2f}%")


def _pick_survivors(res: pd.DataFrame) -> list[str]:
    m3 = res[(res["epoch"] == "M3_Live2Y") & (res["gate5_verdict"].isin(["PASS_BOTH", "PASS_ONE_NOREG"]))].copy()
    if m3.empty:
        return []
    m2 = res[(res["epoch"] == "M2_Hist9S")].set_index("tag")["stripCasc_80x"].to_dict()
    m3["fid"] = m3["tag"].str.split(":").str[0]
    m3["m2_st"] = m3["tag"].map(m2)
    m3["score_sel"] = np.log(m3["stripCasc_80x"]) + np.log(m3["m2_st"])
    chosen = []
    for fid, g in m3.groupby("fid", sort=False):
        chosen.append(str(g.sort_values("score_sel", ascending=False).iloc[0]["tag"]))
    return chosen


def run_combo_loo() -> None:
    res = pd.read_csv(CUR / "gate5_f020_f037_results.csv")
    surv_tags = _pick_survivors(res)
    print("\n=== GATE 5 SURVIVOR TAGS CHOSEN FOR COMBO/LOO ===", surv_tags, flush=True)
    if len(surv_tags) < 1:
        return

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
    )
    _, lus = ac.build_lu_all(list(ac.PLUGINS.keys()), target_pairs=tpairs)
    spec_map = {t: (m, a) for t, m, a in g5._build_specs(lus)}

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
    def _f20(df20):
        is14 = df20["sid"].isin(["s_20cm_l1_lowopen", "s_20cm_l4_v11"]).to_numpy(bool)
        d = df20[~(is14 & (df20["sw2_max_stk"].fillna(0.0).to_numpy(float) >= 4.0))].copy()
        return d[~h7.build_filter_mask(d, wb.W1_RULES, True)].copy()
    def _comb_fn(fns):
        if not fns: return None
        return lambda df: np.sum([fn(df) for fn in fns], axis=0)

    def _eval_subset(cname: str, tags: list[str]) -> list[dict[str, Any]]:
        l1_fns, l2_fns, l4_fns, f34, f23, f12 = [], [], [], [], [], []
        for t in tags:
            m, a = spec_map[t]
            if m == "20":
                if a[0] is not None: l1_fns.append(a[0])
                if a[2] is not None: l2_fns.append(a[2])
                if a[3] is not None: l4_fns.append(a[3])
            elif m == "34": f34.append(a)
            elif m == "23": f23.append(a)
            elif m == "12": f12.append(a)
        vh30 = pd.concat([non20_h30, _f20(ab.build_2124_20cm_custom(comp, 0.0030, "2021-11-16", _comb_fn(l1_fns), 70.0, _comb_fn(l2_fns), _comb_fn(l4_fns)))], ignore_index=True)
        vh80 = pd.concat([non20_h80, _f20(ab.build_2124_20cm_custom(comp, 0.0080, "2021-11-16", _comb_fn(l1_fns), 70.0, _comb_fn(l2_fns), _comb_fn(l4_fns)))], ignore_index=True)
        vl30 = pd.concat([non20_l30, ab.build_2526_20cm_custom(comp, "030", _comb_fn(l1_fns), 70.0, _comb_fn(l2_fns), _comb_fn(l4_fns))], ignore_index=True)
        vl80 = pd.concat([non20_l80, ab.build_2526_20cm_custom(comp, "080", _comb_fn(l1_fns), 70.0, _comb_fn(l2_fns), _comb_fn(l4_fns))], ignore_index=True)
        for sid_t, flist, bfn in [
            ("s_3to4", f34, lambda fn: ab.build_3to4_custom(comp, d34, s42, prev_all, raw_pit["ice_3d_max"], fn)),
            ("s_2to3", f23, lambda fn: ab.build_2to3_custom(comp, d23, s42, p_trib, prev_all, raw_pit["ice_3d_max"], fn, fn)),
            ("s_1to2", f12, lambda fn: ab.build_1to2_custom(comp, d12, s42, p_trib, tf30_12, tf80_12, prev_all, raw_pit["ice_3d_max"], fn, fn)),
        ]:
            if flist:
                o30, o80 = bfn(_comb_fn(flist))
                o30 = o30[~h7.build_filter_mask(o30, wb.W1_RULES, True)].copy()
                o80 = o80[~h7.build_filter_mask(o80, wb.W1_RULES, True)].copy()
                vh30 = pd.concat([vh30[vh30["sid"] != sid_t], o30[o30["buy_date"] < "2025-01-01"]], ignore_index=True)
                vh80 = pd.concat([vh80[vh80["sid"] != sid_t], o80[o80["buy_date"] < "2025-01-01"]], ignore_index=True)
                vl30 = pd.concat([vl30[vl30["sid"] != sid_t], o30], ignore_index=True)
                vl80 = pd.concat([vl80[vl80["sid"] != sid_t], o80], ignore_index=True)
        dr_l = []
        r2 = g5._eval_var_epoch(cname, "M2_Hist9S", False, cal_h, "2021-11-16", "2024-12-31", b_h80, rb_h80, vh30, vh80, pm_h, sp_h, assets, prev_all, raw_pit, zdjk_fn, dr_l)
        r3 = g5._eval_var_epoch(cname, "M3_Live2Y", True, cal_l, "2025-02-13", "2026-12-03", b_l80, rb_l80, vl30, vl80, pm_l, sp_l, assets, prev_all, raw_pit, zdjk_fn, dr_l)
        return [r2, r3]

    crows = []
    crows.extend(_eval_subset("COMBO_ALL", surv_tags))
    if len(surv_tags) >= 2:
        for i, t in enumerate(surv_tags):
            crows.extend(_eval_subset(f"LOO_DROP_{t}", [x for j, x in enumerate(surv_tags) if j != i]))
    dc = pd.DataFrame(crows)
    dc.to_csv(CUR / "gate5_survivor_combo_loo.csv", index=False)
    print("\n=== SURVIVOR COMBO & LOO ABLATION ===")
    print(dc[["tag", "epoch", "n", "wr%", "nav80x", "mdd%", "y25_80x", "oos26_80x", "stripCasc_80x", "stripCasc_26x"]].to_string(index=False))


if __name__ == "__main__":
    summarize_diffs()
    run_combo_loo()
