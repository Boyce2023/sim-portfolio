#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_cache.py — Build F5A context + strictly PIT fund/PM candidate table."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209"))

import fund_pit_lib as fpl  # noqa: E402
import run_block1_l47_joint as rb1  # noqa: E402
import l47_common as c2  # noqa: E402
import pol_t2_common as p2c  # noqa: E402
import step2_s2_zsxq as s2  # noqa: E402
import rolling_pit_bt_lib as rpit  # noqa: E402
import us_chain_split_lib as ulib  # noqa: E402
from l43_sim_engine import _eval_exit_l43  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def sim_fixed_hold(px: dict, ent_ti: np.ndarray, jj: np.ndarray, hold_d: int, rt_bps: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    T = int(px["T"])
    c_buy, c_sell = p2c.calc_fee_rates(rt_bps)
    rets = np.full(len(ent_ti), np.nan, dtype=np.float64)
    ex300 = np.full(len(ent_ti), np.nan, dtype=np.float64)
    ht, ao, so, ac, c3 = px["ht"], px["ao"], px["sellable_open"], px["ac_ff"], px["c300_c"]
    for i in range(len(ent_ti)):
        et, m = int(ent_ti[i]), int(jj[i])
        if et < 1 or et + hold_d >= T or m < 0 or not ht[et, m]:
            continue
        p_in = float(ao[et, m])
        if not np.isfinite(p_in) or p_in <= 0:
            continue
        ex_px, ex_t, last_ac = np.nan, min(T - 1, et + hold_d), p_in
        for t in range(et + 1, T):
            if t >= et + hold_d and ht[t, m] and so[t, m] and np.isfinite(ao[t, m]) and ao[t, m] > 0:
                ex_px = float(ao[t, m]); ex_t = t; break
            if ht[t, m] and np.isfinite(ac[t, m]) and ac[t, m] > 0:
                last_ac = float(ac[t, m])
        if not np.isfinite(ex_px):
            ex_px = last_ac; ex_t = T - 1
        r = (ex_px * (1.0 - c_sell)) / (p_in * (1.0 + c_buy)) - 1.0
        bench = float(c3[max(0, ex_t - 1)] / max(c3[et - 1], 1e-9) - 1.0)
        rets[i] = r
        ex300[i] = r - bench
    return rets, ex300


def sim_l47_single(b: dict, ent_ti: np.ndarray, jj: np.ndarray, hd: np.ndarray, rt_bps: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]
    T = int(px["T"])
    c_buy, c_sell = p2c.calc_fee_rates(rt_bps)
    rets = np.full(len(ent_ti), np.nan, dtype=np.float64)
    ex300 = np.full(len(ent_ti), np.nan, dtype=np.float64)
    ht, ao, so, ac, c3 = px["ht"], px["ao"], px["sellable_open"], px["ac_ff"], px["c300_c"]
    for i in range(len(ent_ti)):
        et, m, hb = int(ent_ti[i]), int(jj[i]), int(hd[i])
        if et < 1 or et >= T - 1 or m < 0 or not ht[et, m]:
            continue
        p_in = float(ao[et, m])
        if not np.isfinite(p_in) or p_in <= 0:
            continue
        pos = {"m": m, "ent_t": et, "px_in": p_in, "last_ac": p_in, "peak_close": 0.0, "b2_ext": False, "H_base": hb}
        pending, ex_px, ex_t = False, np.nan, T - 1
        for t in range(et, T):
            if pending and ht[t, m] and so[t, m] and np.isfinite(ao[t, m]) and ao[t, m] > 0:
                ex_px = float(ao[t, m]); ex_t = t; break
            if ht[t, m] and np.isfinite(ac[t, m]) and ac[t, m] > 0:
                pos["last_ac"] = float(ac[t, m])
            if not pending:
                trig, _ = _eval_exit_l43(pos, t, px, ma5, ctx43, max_sc, p2c.E0_EXIT)
                if trig:
                    pending = True
        if not np.isfinite(ex_px):
            ex_px = float(pos["last_ac"]); ex_t = T - 1
        r = (ex_px * (1.0 - c_sell)) / (p_in * (1.0 + c_buy)) - 1.0
        bench = float(c3[max(0, ex_t - 1)] / max(c3[et - 1], 1e-9) - 1.0)
        rets[i] = r
        ex300[i] = r - bench
    return rets, ex300


def main() -> None:
    t0 = time.time()
    cutoff = c2.VLT_HI
    tm = pd.read_parquet(ulib.DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    _, (f5a_ctx, f5a_pctx, f5a_zf) = rb1.build_f5a_pair(cutoff, "full")
    b = f5a_ctx["b"]
    df, px = b["df"], b["px"]
    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_cfg = c2.build_pf_specs()["PF7b_PM0_CounterGate"]
    sc0, tr0, _, br0, hd0 = c2.apply_l47_scheme(f5a_ctx, f5a_pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc0 = s2.apply_zsxq_overlay(sc0, br0, f5a_zf, rpit.ZCFG)

    # Verify baseline F5A 828.79x / OOS 6.81x
    qd0 = p2c.build_l45_queue(b, sc0, tr0, int(sp["cfg"].get("top_k", 999)), sp, f5a_ctx["rmaps"], cutoff, hd_arr=hd0, br_arr=br0)
    vf = lambda top: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in rpit.CONS_SW1)
    r30 = rpit.run_l47_sim_h4(f5a_ctx, qd0, c2.IS_LO, cutoff, 30.0, 95.0, vf, None)
    mf = p2c.slice_d15_metrics(r30, c2.IS_LO, cutoff, True)
    mv = p2c.slice_d15_metrics(r30, c2.VLT_LO, cutoff, True)
    print(f"[Parity] F5A FULL_30x={mf['mult']:.2f}x VLT_30x={mv['mult']:.2f}x (expect 828.79 / 6.81)")
    assert abs(mf["mult"] - 828.79) < 0.05 and abs(mv["mult"] - 6.81) < 0.05

    cal, codes = px["dates"], px["codes"]
    T = int(px["T"])
    sf_mats = fpl.load_sf_chip_mats(cal, codes, cutoff)
    fh_mats = fpl.build_fh_daily_mats(cal, codes, sf_mats["active"], sf_mats["rfm"], cutoff)
    pm_mats = fpl.build_pm_daily_mats(cal, codes, cutoff)

    # Extract all branch-eligible candidates (sc0 > -1e8) OR code in {688257, 688795}
    c6 = df["code6"].astype(str).str.zfill(6).to_numpy()
    special = np.isin(c6, ["688257", "688795"]) & (sc0 > -1e8)
    mask = (sc0 > -1e8) | special
    idx = np.flatnonzero(mask)
    print(f"Eligible rows (sc0 > -1e8): {len(idx)}, sc>=85: {(sc0>=85).sum()}, sc>=95: {(sc0>=95).sum()}")

    ti = np.clip(df["sig_ti"].to_numpy(np.int32)[idx], 0, T - 1)
    ent_ti = ti + 1
    jj = df["j"].to_numpy(np.int32)[idx]
    m_arr = np.array([px["c2m"].get(str(c), -1) for c in c6[idx]], dtype=np.int32)
    valid_et = (ent_ti < T - 1) & (m_arr >= 0)
    buy_ok = np.zeros(len(idx), dtype=bool)
    gap_pct = np.zeros(len(idx), dtype=np.float64)
    ve = np.flatnonzero(valid_et)
    et_v, m_v = ent_ti[ve], m_arr[ve]
    ok_px = px["ht"][et_v, m_v] & px["buyable_open"][et_v, m_v] & np.isfinite(px["ao"][et_v, m_v]) & (px["ao"][et_v, m_v] > 0)
    ve_ok = ve[ok_px]
    buy_ok[ve_ok] = True
    p_v = px["ao"][ent_ti[ve_ok], m_arr[ve_ok]].astype(np.float64)
    pp_v = px["pac"][ent_ti[ve_ok], m_arr[ve_ok]].astype(np.float64)
    gap_pct[ve_ok] = np.where(np.isfinite(pp_v) & (pp_v > 0), np.round((p_v / pp_v - 1.0) * 100.0, 2), 0.0)

    r10, e10 = sim_fixed_hold(px, ent_ti, m_arr, 10, 30.0)
    r15, e15 = sim_fixed_hold(px, ent_ti, m_arr, 15, 30.0)
    rl47, el47 = sim_l47_single(b, ent_ti, m_arr, hd0[idx], 30.0)

    ds_i = df["date"].astype(str).to_numpy()[idx]
    sw1_i = np.array([sw1_map.get(str(c), "") for c in c6[idx]])
    rot_veto = (br0[idx] == "ROT") & np.isin(sw1_i, list(rpit.CONS_SW1))
    is_924 = (ds_i >= "2024-09-24") & (ds_i <= "2024-10-10")

    out = pd.DataFrame({
        "date": ds_i,
        "entry_date": np.where(ent_ti < T, cal[np.minimum(ent_ti, T - 1)], ""),
        "code6": c6[idx],
        "name": df["name"].astype(str).to_numpy()[idx],
        "sw1": sw1_i,
        "sw2": df["sw2"].astype(str).to_numpy()[idx],
        "sig_ti": ti, "ent_ti": ent_ti, "m": m_arr,
        "sc0": sc0[idx], "tier": tr0[idx], "branch": br0[idx], "hold_days": hd0[idx],
        "buy_ok": buy_ok, "gap_pct": gap_pct,
        "gap_ok": (gap_pct >= -2.0) & (gap_pct <= 4.5),
        "rot_veto": rot_veto, "is_924": is_924,
        "pass95": (sc0[idx] >= 95.0) & buy_ok & (gap_pct >= -2.0) & (gap_pct <= 4.5) & (~rot_veto) & (~is_924),
        "ret_t10": r10, "ex300_t10": e10,
        "ret_t15": r15, "ex300_t15": e15,
        "ret_l47": rl47, "ex300_l47": el47,
        "ret_1d": df["ret"].to_numpy(np.float32)[idx],
        "ret_20d": df["ret_20d"].to_numpy(np.float32)[idx],
        "stk_amt_mkt_bps": df["stk_amt_mkt_bps"].to_numpy(np.float32)[idx],
        "real_turn_20d": df["real_turn_20d"].to_numpy(np.float32)[idx],
        "listed_days": df["listed_days"].to_numpy(np.float32)[idx],
        "w10_fc": df["fund_cnt"].to_numpy(np.float32)[idx],
        "w10_fc_yoy": df["fund_cnt_yoy"].to_numpy(np.float32)[idx],
        "w10_fyl": df["fund_yoy_log"].to_numpy(np.float32)[idx],
        "w45_full_fc": f5a_ctx["w45"]["full_fc"][idx],
        "w45_pm1_cnt": f5a_ctx["w45"]["pm1_cnt"][idx],
        "rfm_yi": sf_mats["rfm"][ti, jj],
        "fmv_yi": sf_mats["fmv"][ti, jj],
        "amt20_yi": sf_mats["amt20"][ti, jj],
        "turn20_pct": sf_mats["turn20"][ti, jj],
        "is_full_regime": fh_mats["is_full_regime"][ti],
        "pm_q_is_13": pm_mats["pm_q_is_13"][ti],
    })
    for k in (
        "fc_cur", "fc_cur_pct_mkt", "fc_yoy", "fc_yoy_log", "hp_cur", "hp_cur_pct_mkt", "hp_yoy",
        "mv_cur_yi", "mv_rfm_cur", "mv_rfm_cur_pct_mkt", "sh_yoy_log", "sh_yoy_pct",
        "new_inst_cur", "yoy_new_cur", "em_chg_pct",
        "fc_full", "fc_full_pct_mkt", "fc_full_yoy_log", "hp_full", "hp_full_yoy", "mv_full_yi", "mv_rfm_full",
    ):
        out[k] = fh_mats[k][ti, jj]
    for k in ("pm_hold", "pm_new", "pm_ha", "pm_nh", "pm_sum_w", "pm_max_w", "pm_wchg_pp", "pm_wchg_net"):
        out[k] = pm_mats[k][ti, jj]

    out_pq = OUT_DIR / "cand_pool_f5a.parquet"
    out.to_parquet(out_pq, index=False)
    print(f"Saved {out_pq} ({len(out)} rows) in {time.time() - t0:.1f}s")

    # Quick check on 688257 & 688795
    sp_df = out[out["code6"].isin(["688257", "688795"])]
    print(f"\n688257/688795 in eligible pool: {len(sp_df)} rows")
    if not sp_df.empty:
        cols_p = ["date", "code6", "name", "sc0", "branch", "tier", "pass95", "stk_amt_mkt_bps", "fc_cur", "fc_yoy", "mv_rfm_cur", "pm_hold", "ret_t10"]
        print(sp_df[cols_p].tail(20).to_string())


if __name__ == "__main__":
    main()
