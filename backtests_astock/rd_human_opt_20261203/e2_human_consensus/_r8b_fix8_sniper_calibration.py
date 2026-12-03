#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r8b_fix8_sniper_calibration.py — Strictly <= 2025-06-30 ONLY (ZERO VAULT!).
Probes the fixed-stop (`FIX6..FIX10`) + monster-ride exit plateau on `sc_deep_v2`
across CAL_EX924, CAL_NOOCT, 24H1, 24H2_EX924, 25H1, and inspects the remaining losers.
Zero yfinance (D12).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OLD500 = SIM / "backtests_astock/rd_500vec_20261203/e2_monster_500vec"
WORK_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_consensus"
CACHE_DIR = WORK_DIR / "_cache"

sys.path.insert(0, str(OLD500))
sys.path.insert(0, str(WORK_DIR))
from _hub_500vec import load_price_hub
from _exits_500vec import build_sell_helpers, eval_d15_modern, _defer_close, _try_tp
from _r8_sniper_deep_forge_24_25h1 import compute_sc_deep_v2, sim_arm_trail


def sim_tp_fixed_stop(
    sh: dict[str, Any], df_sub: pd.DataFrame, col_pfx: str,
    tp: float = 0.15, hard_stop: float = 0.08, stall_day: int = 7, stall_floor: float = 1.02, max_hold: int = 10,
    zt_unlock_tp: float | None = None,
) -> pd.DataFrame:
    out = df_sub.copy().reset_index(drop=True)
    T = sh["T"]; ht, ac, is_zt, sc, ma5 = sh["ht"], sh["ac"], sh["is_zt"], sh["sellable_close"], sh["ma5"]
    rets, exs, rsns = np.full(len(out), np.nan), np.full(len(out), -1, dtype=np.int32), [""] * len(out)
    for i in range(len(out)):
        bti = int(out["ti_hub"].iat[i]); j = int(out["j_hub"].iat[i])
        if bti + 1 >= T: continue
        p_in = float(ac[bti, j])
        if not (np.isfinite(p_in) and p_in > 0): continue
        stop_px = p_in * (1.0 - hard_stop)
        max_tr = min(bti + max_hold, T - 1)
        had_zt = False; pk_c = p_in; done = False
        for tr in range(bti + 1, max_tr + 1):
            if not ht[tr, j]: continue
            cv = float(ac[tr, j]); pk_c = max(pk_c, cv)
            cur_tp = (zt_unlock_tp if (zt_unlock_tp is not None and had_zt) else tp)
            hit, px_h = _try_tp(sh, tr, j, p_in * (1.0 + cur_tp))
            if hit:
                exs[i], rets[i], rsns[i] = tr, float(px_h / p_in - 1.0), "TP_ZT" if had_zt else f"TP{int(round(tp*100))}"
                done = True; break
            if is_zt[tr, j] and tr < T - 1:
                had_zt = True; continue
            d_h = tr - bti; rsn = ""
            m5v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else cv
            if cv < stop_px:
                rsn = f"STOP_{int(round(hard_stop*100))}"
            elif zt_unlock_tp is not None and had_zt and (cv < m5v or cv <= pk_c * 0.91):
                rsn = "ZT_TRAIL"
            elif (not had_zt) and stall_day > 0 and d_h >= stall_day and cv < p_in * stall_floor:
                rsn = f"STALL_{stall_day}D"
            elif tr == max_tr:
                rsn = f"MAX_{max_hold}D"
            if rsn:
                if sc[tr, j]:
                    exs[i], rets[i], rsns[i] = tr, float(cv / p_in - 1.0), rsn
                else:
                    ex_i, ex_p = _defer_close(sh, tr + 1, j, T)
                    exs[i], rets[i], rsns[i] = ex_i, float(ex_p / p_in - 1.0), rsn + "_DEF"
                done = True; break
        if not done:
            ex_i, ex_p = _defer_close(sh, max_tr, j, T)
            exs[i], rets[i], rsns[i] = ex_i, float(ex_p / p_in - 1.0), "END"
    out[f"{col_pfx}_ex"] = exs; out[f"{col_pfx}_ret"] = rets; out[f"{col_pfx}_rsn"] = rsns
    return out


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(CACHE_DIR / "wide_pool_enriched_20250630.parquet")
    assert df["date"].max() <= "2025-06-30"
    hub = load_price_hub(end_cutoff="2025-06-30")
    d = hub["d"]; sh = build_sell_helpers(d, strict_dt_close=True)
    df["sc_deep_v2"], _ = compute_sc_deep_v2(df)

    sub = df[df["sc_deep_v2"] >= 70.0].copy().reset_index(drop=True)
    for nm, tp, stp, sd, mh, ztu in [
        ("TP15_F6", 0.15, 0.06, 7, 10, None),
        ("TP15_F7", 0.15, 0.07, 7, 10, None),
        ("TP15_F8", 0.15, 0.08, 7, 10, None),
        ("TP15_F9", 0.15, 0.09, 7, 10, None),
        ("TP15_F10", 0.15, 0.10, 7, 10, None),
        ("TP18_F8_D8", 0.18, 0.08, 8, 12, None),
        ("TP20_F8_D8", 0.20, 0.08, 8, 12, None),
        ("ZTU15_28_F8", 0.15, 0.08, 7, 12, 0.28),
        ("ZTU16_30_F8", 0.16, 0.08, 8, 13, 0.30),
    ]:
        sub = sim_tp_fixed_stop(sh, sub, nm, tp=tp, hard_stop=stp, stall_day=sd, max_hold=mh, zt_unlock_tp=ztu)
    sub = sim_arm_trail(sh, sub, "A14_TR5_F8", arm_h=0.14, trail_dd=0.05, tp_cap=0.28, stop_mode="fixed", hard_stop=0.08, stall_day=7, max_hold=12)

    periods = {
        "IS_20_23": ("2020-08-24", "2023-12-31", None),
        "CAL_EX924": ("2024-01-01", "2025-06-30", "short"),
        "CAL_NOOCT": ("2024-01-01", "2025-06-30", "short"), # we'll filter date directly below for true NOOCT
        "Y24H1": ("2024-01-01", "2024-06-30", None),
        "Y24H2_EX924": ("2024-07-01", "2024-12-31", "short"),
        "Y25H1": ("2025-01-01", "2025-06-30", None),
    }

    print("=== 1. STOP & EXIT PLATEAU ON sc_deep_v2 >= 74 & >= 78 (CAL_EX924) ===")
    for thr in (72, 74, 76, 78, 82, 85):
        for ex in ("TP15_F6", "TP15_F7", "TP15_F8", "TP15_F9", "TP15_F10", "TP18_F8_D8", "ZTU15_28_F8", "ZTU16_30_F8", "A14_TR5_F8"):
            ev = eval_d15_modern(sub[sub["sc_deep_v2"] >= thr], f"{ex}_ret", f"{ex}_ex", "sc_deep_v2", d["dates"], d["csi300_c"], periods, costs_bps=(30,))
            c1 = ev["CAL_EX924"]["costs"]["30bps"]["s1"]
            c2 = ev["CAL_EX924"]["costs"]["30bps"]["s2"]
            h1, h2, h3 = ev["Y24H1"]["costs"]["30bps"]["s1"], ev["Y24H2_EX924"]["costs"]["30bps"]["s1"], ev["Y25H1"]["costs"]["30bps"]["s1"]
            # Check NOOCT S1 cleanly by excluding Oct 14..31
            nooct_m = ~((sub["date"] >= "2024-10-11") & (sub["date"] <= "2024-10-31"))
            ev_no = eval_d15_modern(sub[(sub["sc_deep_v2"] >= thr) & nooct_m], f"{ex}_ret", f"{ex}_ex", "sc_deep_v2", d["dates"], d["csi300_c"], {"CAL_EX924": periods["CAL_EX924"]}, costs_bps=(30,))
            no1 = ev_no["CAL_EX924"]["costs"]["30bps"]["s1"]
            print(f"  >={thr} {ex:12s} | CAL_S1:n={c1['n']:2d} wr={c1['wr_pct']:5.1f}% m={c1['mean_pct']:+5.2f}% md={c1['med_pct']:+5.2f}% plr={c1['plr']:4.2f} {c1['mult']:5.2f}x(ex3={c1['ex3_mult']:4.2f}x) mdd={c1['mdd_pct']:4.1f}% | S2:{c2['mult']:4.2f}x | NOOCT:{no1['mult']:4.2f}x(wr={no1['wr_pct']:4.1f}%) | {h1['mult']:4.2f}/{h2['mult']:4.2f}/{h3['mult']:4.2f}")

    # Inspect exact trades of >=74 TP15_F8 in CAL_EX924!
    print("\n=== 2. ALL TRADES OF sc_deep_v2 >= 74 TP15_F8 IN CAL_EX924 ===")
    s74 = sub[(sub["sc_deep_v2"] >= 74) & (sub["date"] >= "2024-01-01") & ~((sub["date"] >= "2024-09-24") & (sub["date"] <= "2024-10-10"))].sort_values(["buy_ti_hub", "sc_deep_v2", "amt_t_yi", "code"], ascending=[True, False, False, False])
    sf = -1; trs = []
    for r in s74.itertuples(index=False):
        bti = int(r.buy_ti_hub)
        if bti >= sf:
            eti = int(r.TP15_F8_ex)
            if eti < 0: continue
            sf = eti + 1
            j = int(r.j_hub)
            mx10 = float(np.nanmax(sh["ah"][bti + 1 : min(bti + 11, sh["T"]), j]) / sh["ac"][bti, j] - 1.0)
            trs.append({
                "dt": r.date, "ex_dt": str(d["dates"][eti]), "code": r.code, "sc": round(r.sc_deep_v2, 1),
                "dd": round(r.dd_t*100, 1), "dma20": round(r.dist_ma20*100, 1), "w": r.w_days,
                "rt": round(r.cs_real_turn, 1), "vpk": round(r.vpk, 2), "r1": round(r.r1_t*100, 1),
                "zt20": int(r.d8_mkt_zt20), "zb3": round(r.zb3*100, 1), "pe": int(r.d6_pe_pos_flag), "old2": int(r.ng_old_monster_2y),
                "rsn": r.TP15_F8_rsn, "net30": round(((1.0 + r.TP15_F8_ret)*0.997 - 1.0)*100, 2),
                "ztu_net30": round(((1.0 + r.ZTU15_28_F8_ret)*0.997 - 1.0)*100, 2) if pd.notna(r.ZTU15_28_F8_ret) else np.nan,
                "mx10": round(mx10*100, 1),
            })
    tdf = pd.DataFrame(trs)
    print(tdf.to_string(index=False))
    print(f"\n[Done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
