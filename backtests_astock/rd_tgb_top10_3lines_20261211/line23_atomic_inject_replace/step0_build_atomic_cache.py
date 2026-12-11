#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_build_atomic_cache.py — Extract all S4.5 passed + near-threshold pools & attach strict PIT features."""
from __future__ import annotations

import json
import pickle
import sys
import time
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _atomic_common import CACHE_DIR, JW_DIR, RULES_JSON, SIM, T1_DIR, T3_DIR
from _atomic_pit_loader import attach_pit_features, load_strict_pit_tables

for _p in (JW_DIR, T1_DIR, T3_DIR, SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _jw_assembler as jwa  # noqa: E402
import _jw_builders_t3 as jb3  # noqa: E402
import _jw_eval as jwe  # noqa: E402
import _t3_bucket_lib as tbl  # noqa: E402


def _extract_1to2_pool(cj: dict[str, Any]) -> pd.DataFrame:
    d12 = cj["d12"]
    hf, tf = d12["df_h"], d12["df_tf"]
    hc, tcm, tf30, tf80 = d12["h_cache"], d12["tf_cache"], d12["tf30_12"], d12["tf80_12"]
    rows = []
    mh = hf["common_ok"] & hf["pass_l1"] & hf["pass_l2"] & hf["pass_l3"] & hf["pass_nd"] & hf["pass_ac"] & (hf["d1_seal_tightness"] >= 37.0) & (hf["sp_v"] >= 45.0) & hf["open_in_win"]
    for idx in np.flatnonzero(mh):
        r = hf.iloc[idx]
        bd, c6, sc = str(r["d2_dt"])[:10], str(r["c6"]).zfill(6), float(r["score_active"])
        do_dir = bool(int(r["gap_days"]) >= 3 and sc >= 310.0 and float(r["buy_open_lead"]) >= 0.025)
        sm = hc.get((bd, c6, do_dir)) or hc.get((bd, c6, False))
        if sm is None:
            continue
        rows.append({
            "buy_date": bd, "sig_date": str(r["dt_str"])[:10], "code6": c6, "name": str(r["name"]),
            "sid": "s_1to2", "score": sc, "thr": float(r["thr_vec"]), "gap": sc - float(r["thr_vec"]),
            "net_ret_080": float(sm["net_ret_080"]), "open_pct": float(r["d2_o_pct"]),
            "is_untrig": False, "is_tf": False,
            **{c: float(r[c]) for c in hf.columns if c.startswith(("f_sp_", "f_sq_", "f_auc_", "f_v18_", "f_v20_", "f_q_", "f_d_", "f_bon_", "f_yizi"))},
        })
    mt = tf["common_ok"] & tf["pass_l1"] & tf["pass_l2"] & tf["pass_ac"] & tf["p_tight"] & tf["o_ok"] & tf["pass_l3"] & tf["pass_nd"] & (tf["sp_kpl"] >= 45.0)
    for idx in np.flatnonzero(mt):
        r = tf.iloc[idx]
        bd, c6, sc = str(r["dt"])[:10], str(r["c6"]).zfill(6), float(r["sc_kpl"])
        do_dir = bool(bool(r["is_monday"]) and sc >= 310.0 and float(r["open_lead"]) >= 0.025)
        k = (bd, c6)
        r80 = np.nan
        if k in tf30 and do_dir == bool(r["is_direct_o"]):
            t3 = tf30[k]
            if not bool(t3.get("is_untrig", False)):
                r80 = float(tf80.get(k, (1.0 + float(t3["net_ret"])) / 0.997 * 0.992 - 1.0))
        else:
            sm = tcm.get((bd, c6, do_dir)) or tcm.get((bd, c6, False))
            if sm is not None:
                r80 = float(sm["net_ret_080"])
        if not np.isfinite(r80):
            continue
        rows.append({
            "buy_date": bd, "sig_date": str(r["sig_date"])[:10], "code6": c6, "name": str(r["name"]),
            "sid": "s_1to2", "score": sc, "thr": float(r["thr_vec"]), "gap": sc - float(r["thr_vec"]),
            "net_ret_080": r80, "open_pct": float(r["open_pct"]),
            "is_untrig": False, "is_tf": True,
            **{c: float(r[c]) for c in tf.columns if c.startswith(("f_sp_", "f_sq_", "f_auc_", "f_v18_", "f_v20_", "f_q_", "f_d_", "f_bon_", "f_yizi"))},
        })
    return pd.DataFrame(rows)


def _extract_2to3_pool(cj: dict[str, Any]) -> pd.DataFrame:
    parts = []
    for is_tf, df in [(False, cj["p23"]["df_h"]), (True, cj["p23"]["df_tf"])]:
        m = (~df["w1_veto"].fillna(False)) & df["open_pct"].between(-0.065, 0.025) & (df["plate_sz"] < 15) & df["net_ret_080"].notna()
        m &= (df["space_10d100_t1"].fillna(100.0) > 0.0) & (df["space_30d200_t1"].fillna(200.0) > 18.0)
        m &= ~((df["dt"].astype(str) >= "2025-01-01") & (df["sv_org_60d"] >= 20))
        if is_tf:
            m &= df["core_gate"].fillna(False)
        sub = df.loc[m].copy()
        out = pd.DataFrame({
            "buy_date": sub["dt"].astype(str).str[:10], "sig_date": sub["sig_date"].astype(str).str[:10],
            "code6": sub["c6"].astype(str).str.zfill(6), "name": sub["name"].astype(str),
            "sid": "s_2to3", "score": sub["base_sc"].astype(float), "thr": 90.0,
            "gap": sub["base_sc"].astype(float) - 90.0, "net_ret_080": sub["net_ret_080"].astype(float),
            "open_pct": sub["open_pct"].astype(float), "is_untrig": False, "is_tf": is_tf,
            "f23_plate_sz": sub["plate_sz"].astype(float),
            "f23_d2_low_pct": sub["d2_low_pct"].astype(float),
            "f23_d2_real_turn": sub["d2_real_turn"].astype(float),
            "f23_d2_sar": sub["d2_seal_amt_ratio"].astype(float),
            "f23_pos20": sub["pos_20d_d0"].astype(float),
            "f23_xq": sub["xq_cnt_tot"].astype(float),
            "f23_lock": sub["lock_top10"].astype(float),
            "f23_seal_sec": sub["d2_seal_sec_causal"].astype(float),
            "f23_sv_org_60d": sub["sv_org_60d"].astype(float),
        })
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def _extract_3to4_pool(cj: dict[str, Any]) -> pd.DataFrame:
    df = cj["p34"]["trig_cache"][0.065].copy()
    sc = (df["base_sc"] - df["f_T17_to_out"] - df["f_U01_pos20"] + np.where(df["pos20_d0"] <= 0.50, 5.0, 0.0)).to_numpy(float)
    df["sc45"] = sc
    m = df["bmask"].fillna(False) & df["can_buy"].fillna(False) & df["net_ret_080"].notna()
    sub = df.loc[m].copy()
    out = pd.DataFrame({
        "buy_date": sub["dt"].astype(str).str[:10], "sig_date": sub["sig_date"].astype(str).str[:10],
        "code6": sub["c6"].astype(str).str.zfill(6), "name": sub["name"].astype(str),
        "sid": "s_3to4", "score": sub["sc45"].astype(float), "thr": 90.0,
        "gap": sub["sc45"].astype(float) - 90.0, "net_ret_080": sub["net_ret_080"].astype(float),
        "open_pct": sub["open_pct"].astype(float), "is_untrig": False, "is_tf": sub["is_tf"].astype(bool),
    })
    for c in sub.columns:
        if c.startswith(("f_T", "f_U")):
            out[c] = sub[c].to_numpy(float)
    out["f_U01_pos20"] = np.where(sub["pos20_d0"] <= 0.50, 5.0, 0.0)
    return out


def _extract_4to5_pool(cj: dict[str, Any], prev_all: dict[str, str]) -> pd.DataFrame:
    df = cj["p45"].copy()
    sc = (df["base_sc"] - (df["f45_lhb_lh3"] + df["f45_left_obc_turn"] + 0.5 * df["f45_lhb_quant_sell"])).to_numpy(float)
    df["sc45"] = sc
    m = df["in_base_pool"].fillna(False) & df["can_buy"].fillna(False) & df["net_ret_080"].notna()
    sub = df.loc[m].copy()
    out = pd.DataFrame({
        "buy_date": sub["dt"].astype(str).str[:10],
        "sig_date": sub["dt"].astype(str).str[:10].map(prev_all).fillna(""),
        "code6": sub["c6"].astype(str).str.zfill(6), "name": sub["name"].astype(str),
        "sid": "s_4to5", "score": sub["sc45"].astype(float), "thr": 114.0,
        "gap": sub["sc45"].astype(float) - 114.0, "net_ret_080": sub["net_ret_080"].astype(float),
        "open_pct": sub["open_pct"].astype(float), "is_untrig": False, "is_tf": sub["is_tf"].astype(bool),
    })
    for c in sub.columns:
        if c.startswith("f45_"):
            out[c] = sub[c].to_numpy(float)
    return out


def _extract_shigh_pool(cj: dict[str, Any]) -> pd.DataFrame:
    hv = cj["sh_hv"].copy()
    op2 = hv["op2"].to_numpy(float)
    veto = (
        hv["s_reg"].fillna(False) | hv["tox"].fillna(False) | (hv["ex_reg5"].fillna(0) >= 2)
        | (hv["lh1"].fillna(0) >= 3) | hv["us_drop_veto"].fillna(False) | hv["early_launch_veto"].fillna(False)
        | (hv["d1_to"] > 35.0) | hv["zdjk_active"].fillna(False) | (hv["reg_letter_10d"].fillna(0) > 0)
        | (op2 > 0.045) | (op2 < -0.065)
        | (hv["space_10d100_t1"].fillna(100.0) <= 0.0) | (hv["space_30d200_t1"].fillna(200.0) <= 18.0)
    )
    sub = hv[hv["sim_ok"].fillna(False) & (~veto) & (~hv["is_untrig"].fillna(False)) & hv["net_ret_080"].notna()].copy()
    out = pd.DataFrame({
        "buy_date": sub["buy_date"].astype(str).str[:10], "sig_date": sub["d1"].astype(str).str[:10],
        "code6": sub["code6"].astype(str).str.zfill(6), "name": sub["name"].astype(str),
        "sid": "s_high", "score": sub["base_v51"].astype(float), "thr": 88.0,
        "gap": sub["base_v51"].astype(float) - 88.0, "net_ret_080": sub["net_ret_080"].astype(float),
        "open_pct": sub["op2"].astype(float), "is_untrig": False, "is_tf": False,
    })
    for c in sub.columns:
        if c.startswith("f_"):
            out[c] = sub[c].to_numpy(float)
    return out


def _extract_20cm_pools(cj: dict[str, Any]) -> dict[str, pd.DataFrame]:
    out_map: dict[str, list[pd.DataFrame]] = {"s_20cm_l4_v11": [], "s_20cm_l2_inst": [], "s_20cm_l1_lowopen": []}
    for is_live, df_all in [(False, cj["d21_80"]), (True, cj["d25_80"])]:
        for sid in ("s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"):
            sub = df_all[df_all["sid"] == sid].copy().reset_index(drop=True)
            a_ok = tbl.w1_ok_mask(sub) & (sub["space_10d100_t1"].fillna(100.0).to_numpy(float) > 0.0) & (sub["space_30d200_t1"].fillna(200.0).to_numpy(float) > 18.0)
            if sid == "s_20cm_l4_v11":
                _, sc = jb3._eval_leg(sub, sid, is_live, {"L4_F05_sr", "L4_F08_yz20"})
                elig = a_ok & sub["l4_open_ok"].fillna(True).to_numpy(bool) & (sub["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0) & (sub["mkt_ice_3d_max"].fillna(0).to_numpy(int) < 3) & (~sub["is_ov_veto"].fillna(False).to_numpy(bool))
            elif sid == "s_20cm_l2_inst":
                _, sc = jb3._eval_leg(sub, sid, is_live, {"L2_rk_slope"})
                c2_ok = sub["l2_c2_ok"].to_numpy(bool) if (not is_live) else (sub["fund_same_chg"].fillna(0.0).to_numpy(float) < 8.0)
                elig = a_ok & c2_ok
            else:
                _, sc = jb3._eval_leg(sub, sid, is_live, set())
                elig = a_ok & (sub["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
                if is_live:
                    elig &= ~sub["is_ov_veto"].fillna(False).to_numpy(bool)
            s_sub = sub.loc[elig].copy()
            s_sub["score"] = sc[elig]
            s_sub["thr"] = 70.0
            s_sub["gap"] = s_sub["score"] - 70.0
            s_sub["net_ret_080"] = s_sub["net_ret"].astype(float)
            s_sub["is_tf"] = is_live
            out_map[sid].append(s_sub)
    return {k: pd.concat(v, ignore_index=True) for k, v in out_map.items()}


def main() -> None:
    t0 = time.time()
    base = jwa.load_joint_base()
    rules = json.loads(RULES_JSON.read_text(encoding="utf-8"))
    l1 = {x["id"] for x in rules["list1_direct_main_upgrades"]}
    v2_n, v3_n = jwa.assemble_joint_dfs(base, l1, set(), sh_cb_mode="CB_thresh5_preW1")
    base["b_h80"], base["b_l80"] = v2_n, v3_n
    r_b, _, ctx_b = jwe.eval_joint_portfolio("00_List1_Narrow_BASE", base, base["assets"], v2_n, v3_n, "arch_a")
    assert round(r_b["m2_80x"], 2) == 25294.93 and round(r_b["m3_80x"], 2) == 121352.46 and round(r_b["oos26_80x"], 2) == 474.67, f"BASE MISMATCH: {r_b}"
    s45_passed = pd.concat([v2_n[~v2_n["is_untrig"].fillna(False)], v3_n[~v3_n["is_untrig"].fillna(False)]], ignore_index=True)
    s45_passed["net_ret_080"] = s45_passed["net_ret"].astype(float)
    s45_exec = pd.concat([ctx_b["r2"]["tdf"], ctx_b["r3"]["tdf"]], ignore_index=True)
    s45_exec["net_ret_080"] = s45_exec["net_ret"].astype(float)
    bh_ref = pd.concat([base["b_h80"][~base["b_h80"]["is_untrig"].fillna(False)], base["b_l80"][~base["b_l80"]["is_untrig"].fillna(False)]], ignore_index=True)
    bh_ref["net_ret_080"] = bh_ref["net_ret"].astype(float)

    leg_pools = {
        "s_1to2": _extract_1to2_pool(base),
        "s_2to3": _extract_2to3_pool(base),
        "s_3to4": _extract_3to4_pool(base),
        "s_4to5": _extract_4to5_pool(base, base["prev_all"]),
        "s_high": _extract_shigh_pool(base),
        **_extract_20cm_pools(base),
    }

    need_pairs: set[tuple[str, str]] = set()
    for df in [s45_passed, s45_exec, bh_ref, *leg_pools.values()]:
        bd = df["buy_date"].astype(str).str[:10]
        sd = bd.map(base["prev_all"]).fillna("")
        if "sig_date" in df.columns:
            sdr = df["sig_date"].astype(str).str[:10]
            sd = np.where(pd.Series(sd).str.len() == 10, sd, sdr)
        for s_d, c6 in zip(sd, df["code6"].astype(str).str.zfill(6)):
            if s_d and "|" not in c6:
                need_pairs.add((str(s_d), str(c6)))

    t1_sub, mb_lu, t2_ctx = load_strict_pit_tables(need_pairs)
    s45_passed = attach_pit_features(s45_passed, base["prev_all"], t1_sub, mb_lu, t2_ctx)
    s45_exec = attach_pit_features(s45_exec, base["prev_all"], t1_sub, mb_lu, t2_ctx)
    for k in list(leg_pools.keys()):
        leg_pools[k] = attach_pit_features(leg_pools[k], base["prev_all"], t1_sub, mb_lu, t2_ctx)

    pkg = {
        "base_metrics": r_b,
        "s45_passed": s45_passed,
        "s45_exec": s45_exec,
        "leg_pools": leg_pools,
        "t1_sub": t1_sub,
        "mb_lu": mb_lu,
        "t2_ctx": t2_ctx,
    }
    pickle.dump(pkg, open(CACHE_DIR / "_atomic_pools_cache.pkl", "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Step 0 DONE in {time.time()-t0:.1f}s] s45_passed={len(s45_passed)} s45_exec={len(s45_exec)} pairs={len(need_pairs)}")
    for k, df in leg_pools.items():
        print(f"  {k:18s}: total={len(df):4d} pass(gap>=0)={(df['gap']>=0).sum():4d} near[-15,0)={df['gap'].between(-15, -1e-6).sum():4d} near[0,15]={df['gap'].between(0, 15).sum():4d} t1_cov={df['t1_amt_yi'].notna().mean()*100:.1f}%")


if __name__ == "__main__":
    main()
