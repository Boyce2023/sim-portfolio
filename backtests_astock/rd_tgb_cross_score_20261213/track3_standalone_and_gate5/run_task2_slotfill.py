#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_task2_slotfill.py — Task 2: Plug top TGB standalone strategies as lowest-priority S4.5+F061 empty-slot filler."""
from __future__ import annotations

import json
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
OUT_DIR = SIM / "backtests_astock/rd_tgb_cross_score_20261213/track3_standalone_and_gate5"
LINE23_DIR = SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace"
OLD_T3_DIR = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track3_gate5_and_standalone"
for _p in (OUT_DIR, LINE23_DIR, OLD_T3_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _atomic_common import calc_120bps_daily_nav  # noqa: E402
from _atomic_joint_engine import assemble_with_hooks, init_s45_context  # noqa: E402
from run_partA_gate5 import _l4_f061_hook, _strict_code_luck, attach_tags_to_ctx_pit  # noqa: E402
from _pit_tags import build_sfc_pit_master  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_common as jwc  # noqa: E402
import _jw_eval as jwe  # noqa: E402


def compute_s45_busy_and_idle(b3: pd.DataFrame, rb3: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    """Identify exact dates where S4.5+F061 holds a position OR emits any eligible signal."""
    cal_l = [str(d)[:10] for d in rb3["cal"]]
    d2i = {d: i for i, d in enumerate(cal_l)}
    rp = base["raw_pit"]
    zdjk_fn, mkt_amt = base["zdjk_fn"], rp["mkt_amt_t"]
    prev_all = base["prev_all"]

    busy_or_sig = set()
    held_days = np.zeros(len(cal_l), dtype=bool)
    for r in rb3["tdf"].itertuples(index=False):
        i0, i1 = d2i.get(str(r.buy_date)[:10]), d2i.get(str(r.exit_date)[:10])
        if i0 is not None and i1 is not None:
            for ti in range(i0, i1 + 1):
                busy_or_sig.add(cal_l[ti])
                held_days[ti] = True

    sig_days = set()
    for r in b3.itertuples(index=False):
        bd = str(r.buy_date)[:10]
        if bd not in d2i:
            continue
        bh = int(r.buy_hhmm)
        sd_raw = getattr(r, "sig_date", "")
        prev_td = prev_all.get(bd, "")
        sd = str(sd_raw)[:10] if (sd_raw is not None and pd.notna(sd_raw) and str(sd_raw)[:4].isdigit()) else prev_td
        zd_sig = sd if bh < 1450 else (prev_td if prev_td else sd)
        if zdjk_fn is not None and zdjk_fn(zd_sig, bd, str(r.code6)):
            continue
        if str(r.sid) == "s_5ban" and mkt_amt.get(sd, 0.0) >= 2.2:
            continue
        busy_or_sig.add(bd)
        sig_days.add(bd)

    idle_stats = {}
    for w_nm, lo, hi in [("M3_Live2Y", "2025-02-13", "2026-12-03"), ("LongWin", "2025-12-16", "2026-12-03"), ("DenseWin", "2026-10-19", "2026-12-03")]:
        w_dts = [d for d in cal_l if lo <= d <= hi]
        idle_n = sum(1 for d in w_dts if d not in busy_or_sig)
        dr0_n = sum(1 for i, d in enumerate(cal_l) if lo <= d <= hi and rb3["dr"][i] == 0.0)
        idle_stats[w_nm] = {"days": len(w_dts), "idle_no_pos_no_sig": idle_n, "dr_zero_days": dr0_n}
    return {"busy_or_sig": busy_or_sig, "idle_stats": idle_stats}


def format_tgb_filler_df(pool: pd.DataFrame, busy_or_sig: set[str], tag: str) -> pd.DataFrame:
    """Filter TGB pool strictly to idle S4.5 days and format for _fm_daybyday_engine."""
    sub = pool[(pool["buy_date"] >= "2025-02-13") & (pool["buy_date"] <= "2026-12-03") & (~pool["buy_date"].isin(busy_or_sig))].copy()
    if sub.empty:
        return pd.DataFrame()
    sub["_rk"] = sub.groupby("buy_date").cumcount()
    return pd.DataFrame({
        "buy_date": sub["buy_date"].astype(str),
        "buy_hhmm": sub["buy_hhmm"].astype(int),
        "exit_date": sub["exit_date"].astype(str),
        "exit_hhmm": sub["exit_hhmm"].astype(int),
        "code6": sub["code6"].astype(str).str.zfill(6),
        "name": sub["stock_name"].astype(str),
        "sid": "s_tgb_fill",
        "strategy": "tgb_fill",
        "tier": "tgb_fill",
        "score": 10000.0 - sub["_rk"].to_numpy(float),
        "net_ret": sub["net_ret_80"].to_numpy(float),
        "is_untrig": False,
        "mtm_pairs_json": [json.dumps(m) for m in sub["mtm80"]],
        "tie_amt_bps": sub["t1_amt_yi"].to_numpy(float),
        "sig_date": sub["sig_date"].astype(str),
        "is_wide": True, "k_wide": 1, "k_nec": 1, "wide_tags": tag,
    })


def _run_code_strip_m3(base: dict[str, Any], v3: pd.DataFrame, rk3: Any, blk_dc: list[tuple[str, str]], lo: str, hi: str) -> float:
    rp = base["raw_pit"]
    bset = set(blk_dc)
    m_dc = pd.Series(list(zip(v3["buy_date"].astype(str).str[:10], v3["code6"].astype(str).str.zfill(6)))).isin(bset).to_numpy(bool)
    rs = fe.run_daybyday_forward_mirror(
        base["assets"], v3[~m_dc], rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080",
        zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True,
        mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
    )
    return fe.calc_full_d15_metrics(rs["dr"], rs["dr"], rs["c300"], rs["tdf"], rs["cal"], lo, hi)["nav_80x"]


def eval_slotfill_one(
    ctx: dict[str, Any], b3: pd.DataFrame, rb3: dict,
    inj_df: pd.DataFrame, tag: str,
) -> dict[str, Any]:
    """Run S4.5+F061 forward mirror with TGB empty-slot filler and compute D15 + displacement."""
    base = ctx["base"]
    rp = base["raw_pit"]
    pm_l = {**base["pm_l"], "s_tgb_fill": 25.0}
    rk3 = jwc.make_joint_rank_key(pm_l, base["sp_l"], "arch_a")
    v3 = pd.concat([b3, inj_df], ignore_index=True) if not inj_df.empty else b3.copy()
    r3 = fe.run_daybyday_forward_mirror(
        base["assets"], v3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080",
        zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True,
        mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
    )
    m3 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2026-12-03")
    m26 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2026-01-01", "2026-12-03")
    mlw = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-12-16", "2026-12-03")
    mdw = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2026-10-19", "2026-12-03")
    m3_120, _ = calc_120bps_daily_nav(r3, "2025-02-13", "2026-12-03")
    lw_120, _ = calc_120bps_daily_nav(r3, "2025-12-16", "2026-12-03")
    dw_120, _ = calc_120bps_daily_nav(r3, "2026-10-19", "2026-12-03")

    lk3 = jwe._strip_luck_joint(
        base["assets"], b3, rb3["tdf"], v3, r3["tdf"], rk3, base["cal_l"], base["prev_all"],
        rp["hs300_map"], base["zdjk_fn"], True, True, rp["mkt_amt_t"], rp["ice_3d_max"], True,
    )
    pos_adds = [k for k in sorted(lk3["ad_list"], key=lambda x: lk3["v_keys"][x][1], reverse=True) if lk3["v_keys"][k][1] > 0]
    casc_dc = [(k[0], k[2]) for k in lk3["cascs"]]
    top1_dc = [(k[0], k[2]) for k in pos_adds[:1]]
    m3_st_casc = _run_code_strip_m3(base, v3, rk3, casc_dc, "2025-02-13", "2026-12-03") if casc_dc else m3["nav_80x"]
    m3_st_top1 = _run_code_strip_m3(base, v3, rk3, top1_dc, "2025-02-13", "2026-12-03") if top1_dc else m3["nav_80x"]
    c26 = [(k[0], k[2]) for k in lk3["cascs"] if k[0] >= "2026-01-01"]
    oos26_st_casc = _run_code_strip_m3(base, v3, rk3, c26, "2026-01-01", "2026-12-03") if c26 else m26["nav_80x"]

    tdf = r3["tdf"]
    ft = tdf[tdf["sid"] == "s_tgb_fill"]
    f_rets = ft["net_ret"].to_numpy(float) if not ft.empty else np.zeros(0)
    disp_rets = np.array([lk3["b_keys"][k][1] for k in lk3["dr_list"]], dtype=float)
    casc_s45_n = sum(1 for k in lk3["ad_list"] if k[1] != "s_tgb_fill")
    return {
        "tag": tag,
        "filler_n": int(len(ft)),
        "filler_wr%": round(float((f_rets > 0).mean() * 100.0), 1) if len(f_rets) else 0.0,
        "filler_avg%": round(float(f_rets.mean() * 100.0), 2) if len(f_rets) else 0.0,
        "filler_comp_x": round(float(np.prod(1.0 + f_rets)), 4) if len(f_rets) else 1.0,
        "displaced_s45_n": int(lk3["drop_n"]),
        "casc_s45_add_n": int(casc_s45_n),
        "displaced_s45_avg%": round(float(disp_rets.mean() * 100.0), 2) if len(disp_rets) else 0.0,
        "displaced_s45_comp_x": round(float(np.prod(1.0 + disp_rets)), 4) if len(disp_rets) else 1.0,
        "m3_n": m3["n"], "m3_80x": m3["nav_80x"], "m3_120x": m3_120, "m3_mdd%": m3["mdd%"],
        "m3_stCasc_80x": m3_st_casc, "m3_stTop1_80x": m3_st_top1,
        "oos26_80x": m26["nav_80x"], "oos26_stCasc_80x": oos26_st_casc,
        "lw_n": mlw["n"], "lw_80x": mlw["nav_80x"], "lw_120x": lw_120, "lw_mdd%": mlw["mdd%"],
        "dw_n": mdw["n"], "dw_80x": mdw["nav_80x"], "dw_120x": dw_120, "dw_mdd%": mdw["mdd%"],
    }


def main() -> None:
    t0 = time.time()
    sfc_df, _, maps = build_sfc_pit_master()
    ctx = init_s45_context()
    ctx["pit"] = attach_tags_to_ctx_pit(ctx, sfc_df, maps)
    base, rp = ctx["base"], ctx["base"]["raw_pit"]
    _, b3 = assemble_with_hooks(ctx, _l4_f061_hook())
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    rb3 = fe.run_daybyday_forward_mirror(base["assets"], b3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])

    info = compute_s45_busy_and_idle(b3, rb3, base)
    print(f"[Task 2 Idle Cash Days] {info['idle_stats']}", flush=True)
    base_row = eval_slotfill_one(ctx, b3, rb3, pd.DataFrame(), "00_BASE_S45_F061")
    assert abs(base_row["m3_80x"] - 142154.45) < 0.5 and abs(base_row["oos26_80x"] - 501.05) < 0.5, f"Baseline mismatch: {base_row}"

    with open(OUT_DIR / "_standalone_top_pools.pkl", "rb") as fh:
        pools = pickle.load(fh)
    rows = [base_row]
    for tg, pool in list(pools.items())[:15]:
        inj = format_tgb_filler_df(pool, info["busy_or_sig"], tg)
        r = eval_slotfill_one(ctx, b3, rb3, inj, tg)
        rows.append(r)
        print(f"[{tg:42s}] fill={r['filler_n']:2d}(wr {r['filler_wr%']:4.1f}%|avg {r['filler_avg%']:+5.2f}%) disp={r['displaced_s45_n']:2d}({r['displaced_s45_comp_x']:5.3f}x) -> M3={r['m3_80x']:10.2f}(stC {r['m3_stCasc_80x']:10.2f}|120 {r['m3_120x']:9.2f}) LW={r['lw_80x']:7.2f} DW={r['dw_80x']:5.2f}", flush=True)

    pd.DataFrame(rows).to_csv(OUT_DIR / "empty_slot_filler_s45.csv", index=False)
    print(f"[Task 2 DONE in {time.time()-t0:.1f}s] saved empty_slot_filler_s45.csv", flush=True)


if __name__ == "__main__":
    main()
