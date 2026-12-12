#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_partB_10cm_replace.py — Part B.3: 10cm factor overlap with old_sw2_leader_180 & 1-for-1 D15 replacement."""
from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
W2A = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
S7B = SIM / "backtests_astock/rd_s42_zsxq_pit_theme_audit_20261207"
for _p in (OUT_DIR, W2A, S7B, SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _w2a_common as wc  # noqa: E402
from _s7b_common import S42_BUNDLE_PKL  # noqa: E402


def _eval_10cm(df: pd.DataFrame, strat: str, var: str, sc_arr: np.ndarray, extra_mask: np.ndarray, thr: float | np.ndarray, cal: list[str], c300: np.ndarray, sort_fn: Any) -> dict[str, Any]:
    m = extra_mask & (sc_arr >= thr)
    sub = df.loc[m].copy()
    sub["_sc_use"] = sc_arr[m]
    sub["sort_key_extra"] = sort_fn(sub)
    if "buy_hhmm" not in sub.columns:
        sub["buy_hhmm"] = 925
    ev = wc.eval_single_slot_d15(sub, strat, cal, c300)
    row: dict[str, Any] = {"row_type": "SLOT1_D15", "strategy": strat, "variant": var}
    for ep, _, _ in wc.EPOCHS:
        short = {"P1_21_24": "21_24", "P2_2025": "25", "P3_26_01_09": "26a", "P4_26_1015": "26b", "P5_26_ALL": "26", "P6_5Y": "5Y"}[ep]
        for k, v in ev[ep].items():
            if short in ("26a", "26b") and k not in ("n", "wr80", "avg80", "nav80"):
                continue
            row[f"{short}_{k}"] = v
    return row


def _overlap_stats(df: pd.DataFrame, strat: str, fac_defs: list[tuple[str, np.ndarray]]) -> list[dict[str, Any]]:
    rows = []
    old = df["old_sw2_leader_180"].to_numpy(bool)
    ret = df["net_ret_080"].to_numpy(float) * 100.0
    nt = df["sector_super"].eq("NonTech_CMC").to_numpy(bool)
    for nm, cond in fac_defs:
        c = cond.astype(bool)
        if c.sum() < 3 or (~c).sum() < 3:
            continue
        r_corr = float(np.corrcoef(c.astype(float), old.astype(float))[0, 1])
        rows.append({
            "row_type": "OVERLAP", "strategy": strat, "variant": nm,
            "n_hit": int(c.sum()), "pct_pool": round(float(c.mean() * 100.0), 1),
            "old_rate_when_hit%": round(float(old[c].mean() * 100.0), 1),
            "old_rate_when_miss%": round(float(old[~c].mean() * 100.0), 1),
            "corr_w_old_sw2": round(r_corr, 4),
            "avg80_hit_old%": round(float(ret[c & old].mean()), 2) if (c & old).any() else np.nan,
            "avg80_hit_fresh%": round(float(ret[c & (~old)].mean()), 2) if (c & (~old)).any() else np.nan,
            "avg80_hit_old_NonTech%": round(float(ret[c & old & nt].mean()), 2) if (c & old & nt).any() else np.nan,
            "avg80_hit_fresh_NonTech%": round(float(ret[c & (~old) & nt].mean()), 2) if (c & (~old) & nt).any() else np.nan,
        })
    return rows


def run_1to2(d12: pd.DataFrame, cal: list[str], c300: np.ndarray) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sfc = pd.read_parquet(SIM / "data/feature_store/stock_flow_chip_pit.parquet", columns=["date", "code6", "zt_cnt_20d"])
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    dts_s = sorted(sfc["date"].unique())
    pm = {dts_s[i]: dts_s[i - 1] for i in range(1, len(dts_s))}
    d12 = d12.copy()
    d12["d0"] = d12["sig_date"].map(pm)
    m_z = d12[["d0", "c6"]].merge(sfc.rename(columns={"date": "d0", "code6": "c6"}), on=["d0", "c6"], how="left")
    zt20 = m_z["zt_cnt_20d"].fillna(0).to_numpy(int)
    d12["f_zt_cnt_pre20"] = zt20
    # Compute exact zt20_dd20 sub-component inside f_sq_pos_blk so we can replace/ablate it cleanly
    dd20 = d12["dd20_d0"].fillna(0.90).to_numpy(float)
    cb60 = d12["clean_brk60"].astype(bool).to_numpy()
    zt20_sub = np.where(~cb60 & (zt20 >= 1) & (dd20 <= 0.86), 22.0, np.where(~cb60 & (zt20 >= 1) & (dd20 > 0.92), -20.0, 0.0))

    ov = _overlap_stats(d12, "1to2", [
        ("dd20<=0.82", dd20 <= 0.82), ("dd20<=0.86", dd20 <= 0.86), ("clean_brk60", cb60),
        ("f_zt_cnt_pre20>=1", zt20 >= 1), ("zt20>=1 & dd20<=0.86(+22)", (~cb60) & (zt20 >= 1) & (dd20 <= 0.86)),
        ("f_d_ov(-10)", d12["f_d_ov"].to_numpy(float) < 0), ("pos20<=0.40", d12["pos20_d0"].to_numpy(float) <= 0.40),
        ("f_sq_pos_blk>=30", d12["f_sq_pos_blk"].to_numpy(float) >= 30.0), ("pass_s45_base", d12["pass_s45_base"].to_numpy(bool)),
    ])

    sc0 = d12["s45_score"].to_numpy(float)
    thr = d12["thr_vec"].to_numpy(float)
    m_sp = (d12["sp_score"].to_numpy(float) >= 45.0)
    old = d12["old_sw2_leader_180"].to_numpy(bool)
    nt = d12["sector_super"].eq("NonTech_CMC").to_numpy(bool)
    fr_act = (~old) & d12["active_sw2_180"].to_numpy(bool)
    dov = d12["f_d_ov"].to_numpy(float)
    pb = d12["f_sq_pos_blk"].to_numpy(float)
    sfn = lambda s: [(float(x), 0.0) for x in s["sv_off"]]

    vars12 = [
        ("00_BASE_S45", sc0, m_sp),
        ("DROP_f_d_ov", sc0 - dov, m_sp),
        ("DROP_f_sq_pos_blk", sc0 - pb, m_sp),
        ("DROP_zt20_dd20_sub", sc0 - np.where(zt20_sub > 0, zt20_sub, 0.0), m_sp),
        ("REPL_dov_with_old_sw2_-25", sc0 - dov - np.where(old, 25.0, 0.0), m_sp),
        ("REPL_dov_with_old_sw2_NonTech_-25", sc0 - dov - np.where(old & nt, 25.0, 0.0), m_sp),
        ("REPL_dov_with_old_sw2_NonTech_-12", sc0 - dov - np.where(old & nt, 12.0, 0.0), m_sp),
        ("REPL_dov_with_sector_rot(NT_old-12/ActFr+8)", sc0 - dov + np.where(fr_act, 8.0, np.where(old & nt, -12.0, 0.0)), m_sp),
        ("REPL_dov_with_fresh_active_sw2_+15/-15", sc0 - dov + np.where(fr_act, 15.0, np.where(old, -15.0, 0.0)), m_sp),
        ("REPL_zt20sub_with_old_sw2_-25", sc0 - np.where(zt20_sub > 0, zt20_sub, 0.0) - np.where(old, 25.0, 0.0), m_sp),
        ("REPL_zt20sub_with_fresh_act_+22", sc0 - np.where(zt20_sub > 0, zt20_sub, 0.0) + np.where(fr_act, 22.0, 0.0), m_sp),
        ("VETO_old_sw2_ALL", sc0, m_sp & (~old)),
        ("VETO_old_sw2_NonTech", sc0, m_sp & (~(old & nt))),
    ]
    res = [_eval_10cm(d12, "1to2", nm, sc, mk, thr, cal, c300, sfn) for nm, sc, mk in vars12]
    return ov, res


def run_2to3(d23: pd.DataFrame, cal: list[str], c300: np.ndarray) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    d = d23[d23["bmask"].astype(bool) & (d23["plate_sz"].astype(int) < 15)].copy().reset_index(drop=True)
    p43 = d["f_P4_3"].to_numpy(float)
    p24 = d["f_P2_4"].to_numpy(float)
    p42 = d["f_P4_2"].to_numpy(float)
    p21 = d["f_P2_1"].to_numpy(float)
    old = d["old_sw2_leader_180"].to_numpy(bool)
    nt = d["sector_super"].eq("NonTech_CMC").to_numpy(bool)
    tm = d["sector_super"].eq("Tech_Mfg").to_numpy(bool)
    fr_act = (~old) & d["active_sw2_180"].to_numpy(bool)
    ov = _overlap_stats(d, "2to3", [
        ("f_P4_3_pos20<=0.40(+6)", p43 > 0), ("f_P2_4_plate3b_suppressed(<0)", p24 < 0),
        ("f_P2_4_plate3b_boost(>0)", p24 > 0), ("f_P4_2_weak(+6)", p42 > 0),
        ("f_P4_2_heavy(-16)", p42 <= -10), ("f_P2_1_warm(>0)", p21 > 0),
        ("f_U5_first_yz(-6)", d["f_U5"].to_numpy(float) < 0), ("pass_s45_base", d["s45_score"].to_numpy(float) >= 90.0),
    ])

    sc0 = d["s45_score"].to_numpy(float)
    mk0 = np.ones(len(d), dtype=bool)
    sfn = lambda s: [(-float(op), -float(ps)) for op, ps in zip(s["open_pct"], s["plate_sz"])]
    vars23 = [
        ("00_BASE_S45", sc0, mk0),
        ("DROP_f_P4_3", sc0 - p43, mk0),
        ("DROP_f_P2_4", sc0 - p24, mk0),
        ("REPL_P4_3_with_fresh_active_sw2_+6", sc0 - p43 + np.where(fr_act, 6.0, 0.0), mk0),
        ("REPL_P4_3_with_old_sw2_-8", sc0 - p43 - np.where(old, 8.0, 0.0), mk0),
        ("REPL_P4_3_with_sector_old(NT-10/TM+4)", sc0 - p43 + np.where(old & nt, -10.0, np.where(old & tm, 4.0, 0.0)), mk0),
        ("REPL_P2_4_with_sector_old(NT-10/TM+4)", sc0 - p24 + np.where(old & nt, -10.0, np.where(old & tm, 4.0, 0.0)), mk0),
        ("KEEP_P43_ADD_old_sw2_NonTech_-8", sc0 - np.where(old & nt, 8.0, 0.0), mk0),
        ("VETO_old_sw2_ALL", sc0, ~old),
        ("VETO_old_sw2_NonTech", sc0, ~(old & nt)),
    ]
    res = [_eval_10cm(d, "2to3", nm, sc, mk, 90.0, cal, c300, sfn) for nm, sc, mk in vars23]
    return ov, res


def run_3to4_and_4to5(d34: pd.DataFrame, d45: pd.DataFrame, cal: list[str], c300: np.ndarray) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ov, res = [], []
    # 3to4
    u01 = d34["f_U01_pos20_s45"].to_numpy(float)
    old34 = d34["old_sw2_leader_180"].to_numpy(bool)
    nt34 = d34["sector_super"].eq("NonTech_CMC").to_numpy(bool)
    tm34 = d34["sector_super"].eq("Tech_Mfg").to_numpy(bool)
    ov.extend(_overlap_stats(d34, "3to4", [
        ("f_U01_pos20_s45<=0.50(+5)", u01 > 0), ("f_T06_elo115(+4)", d34["f_T06_elo115"].to_numpy(float) > 0),
        ("f_T09_seal_early(+4)", d34["f_T09_seal_early"].to_numpy(float) > 0), ("pass_s45_base", d34["pass_s45_base"].to_numpy(bool)),
    ]))
    sc34 = d34["s45_score"].to_numpy(float)
    bm34 = d34["bmask"].to_numpy(bool)
    sfn34 = lambda s: [(-int(bh), float(pt)) for bh, pt in zip(s["buy_hhmm"], s["prio_tie"])]
    for nm, sc, mk in [
        ("00_BASE_S45", sc34, bm34),
        ("DROP_f_U01_pos20_s45", sc34 - u01, bm34),
        ("REPL_U01_with_sector_old(NT-10/TM+6)", sc34 - u01 + np.where(old34 & nt34, -10.0, np.where(old34 & tm34, 6.0, 0.0)), bm34),
        ("REPL_U01_with_fresh_or_Tech_+5", sc34 - u01 + np.where((~old34) | tm34, 5.0, 0.0), bm34),
        ("KEEP_U01_sector_rot(NT-10/TM+6)", sc34 + np.where(old34 & nt34, -10.0, np.where(old34 & tm34, 6.0, 0.0)), bm34),
        ("VETO_old_sw2_NonTech", sc34, bm34 & (~(old34 & nt34))),
    ]:
        res.append(_eval_10cm(d34, "3to4", nm, sc, mk, 90.0, cal, c300, sfn34))

    # 4to5
    p3b = d45["f45_env_plate_3b"].to_numpy(float)
    old45 = d45["old_sw2_leader_180"].to_numpy(bool)
    nt45 = d45["sector_super"].eq("NonTech_CMC").to_numpy(bool)
    tm45 = d45["sector_super"].eq("Tech_Mfg").to_numpy(bool)
    ov.extend(_overlap_stats(d45, "4to5", [
        ("f45_env_plate_3b(<0)", p3b < 0), ("f45_env_f47_reb(>0)", d45["f45_env_f47_reb"].to_numpy(float) > 0),
        ("f45_f49_chip(>0)", d45["f45_f49_chip"].to_numpy(float) > 0), ("pass_s45_base", d45["pass_s45_base"].to_numpy(bool)),
    ]))
    sc45 = d45["s45_score"].to_numpy(float)
    mk45 = np.ones(len(d45), dtype=bool)
    sfn45 = lambda s: [(0.0, 0.0)] * len(s)
    for nm, sc, mk in [
        ("00_BASE_S45", sc45, mk45),
        ("DROP_f45_env_plate_3b", sc45 - p3b, mk45),
        ("REPL_plate3b_with_sector_old(NT-10/TM+6)", sc45 - p3b + np.where(old45 & nt45, -10.0, np.where(old45 & tm45, 6.0, 0.0)), mk45),
        ("KEEP_3b_sector_rot(NT-10/TM+6)", sc45 + np.where(old45 & nt45, -10.0, np.where(old45 & tm45, 6.0, 0.0)), mk45),
        ("VETO_old_sw2_NonTech", sc45, ~(old45 & nt45)),
    ]:
        res.append(_eval_10cm(d45, "4to5", nm, sc, mk, 114.0, cal, c300, sfn45))
    return ov, res


def main() -> None:
    t0 = time.time()
    data = pickle.load(open(CACHE_DIR / "all_8strats_raw.pkl", "rb"))
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    cal, c300 = s42["cal"], s42["c300"]

    ov12, r12 = run_1to2(data["1to2"], cal, c300)
    ov23, r23 = run_2to3(data["2to3"], cal, c300)
    ov345, r345 = run_3to4_and_4to5(data["3to4"], data["4to5"], cal, c300)

    df = pd.DataFrame(r12 + r23 + r345 + ov12 + ov23 + ov345)
    df.to_csv(OUT_DIR / "partB_10cm_proxy_replace.csv", index=False)
    print(f"[partB_10cm_proxy_replace.csv saved ({len(df)} rows) in {time.time()-t0:.1f}s]")

    print("\n=== OVERLAP WITH old_sw2_leader_180 ===")
    mo = df["row_type"] == "OVERLAP"
    print(df.loc[mo, ["strategy", "variant", "n_hit", "pct_pool", "old_rate_when_hit%", "old_rate_when_miss%", "corr_w_old_sw2", "avg80_hit_old%", "avg80_hit_fresh%", "avg80_hit_old_NonTech%", "avg80_hit_fresh_NonTech%"]].to_string(index=False))

    print("\n=== 10CM D15 1-SLOT ABLATION & 1-FOR-1 REPLACEMENTS ===")
    md = df["row_type"] == "SLOT1_D15"
    cols = ["strategy", "variant", "21_24_n", "21_24_nav80", "25_n", "25_nav80", "26_n", "26_nav80", "5Y_n", "5Y_wr80", "5Y_avg80", "5Y_nav80", "5Y_ex3_x80", "5Y_mdd80", "5Y_ex300_pp"]
    print(df.loc[md, cols].to_string(index=False))


if __name__ == "__main__":
    main()
