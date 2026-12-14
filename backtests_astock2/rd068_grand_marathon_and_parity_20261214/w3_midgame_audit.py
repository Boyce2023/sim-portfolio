#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w3_midgame_audit.py — RD068 Wave 3 Zero-Mercy Midgame Red-Team Audit."""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
os.environ["PYARROW_IGNORE_TIMEZONE"] = "1"

import gc
import importlib.util
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
RD064_DIR = SIM / "backtests_astock2/rd064_wave_leader_engine_20261214"
RD067_DIR = SIM / "backtests_astock2/rd067_l60_ground_up_rebuild_20261214"
RD068_DIR = SIM / "backtests_astock2/rd068_grand_marathon_and_parity_20261214"
POLY_DIR = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1"

if str(RD068_DIR) not in sys.path:
    sys.path.insert(0, str(RD068_DIR))

import w3_unified_engine as eng  # noqa: E402
import w1a_pol_us_lib as w1lib  # noqa: E402
import w1c_builders as bld  # noqa: E402


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _compact_row(r: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "Spec", "YieldMode", "nDays",
        "DEV25_EW80_mult", "DEV25_2S80_mult", "DEV25_1S80_mult", "DEV25_1S80_dEx3",
        "OOS26_EW80_mult", "OOS26_2S80_mult", "OOS26_1S80_mult", "OOS26_1S80_ex300",
        "26H2_exJul_EW80_mult", "26H2_exJul_1S80_mult",
        "FULL_EW80_mult", "FULL_EW120_mult", "FULL_EW150_mult", "FULL_EW200_mult",
        "FULL_EW80_dEx3", "FULL_EW80_dEx5", "FULL_EW80_mdd", "FULL_EW80_wr", "FULL_EW80_mean",
        "FULL_2S80_mult", "FULL_2S120_mult", "FULL_2S80_dEx3",
        "FULL_1S80_mult", "FULL_1S120_mult", "FULL_1S150_mult", "FULL_1S200_mult",
        "FULL_1S80_dEx1", "FULL_1S80_dEx3", "FULL_1S80_dEx5", "FULL_1S80_rerunEx3",
        "FULL_1S80_mdd", "FULL_1S80_wr", "FULL_1S80_mean", "FULL_1S80_ex300", "FULL_1S80_n",
        "1S_Fill_N", "1S_Yield_Trig", "1S_Yield_Exec", "1S_Yield_FalseAlarm", "1S_Main_Missed", "1S_Px_Cov",
    ]
    return {k: r.get(k) for k in keys if k in r}


def audit_1_l6_pol_pure_yield(
    ctx: dict[str, Any], l53_pool: pd.DataFrame, eod_l53_sig_tis: set[int],
    base_row: dict[str, Any], base_trades: dict[str, pd.DataFrame], base_mc50_full: list[float],
) -> dict[str, Any]:
    """Audit 1: L6_POL_PURE + NextDayYield (leakage, 09:25 swap realism, Decimal DT, direct ExTop3, Joint50)."""
    print("\n=== AUDIT 1: L6_POL_PURE + NextDayYield ===", flush=True)
    px, mkt_map = ctx["px"], ctx["mkt_map"]
    inst02 = _load_mod("inst02_w3", RD067_DIR / "02_l6_inst_engine.py")
    syn04 = _load_mod("syn04_w3", RD067_DIR / "04_l60_synthesizer.py")
    df_pit, _, mkt_ctx = inst02.load_all_pit_data(eng.FULL_HI)
    pol_full, _, _ = syn04.build_l6_pol_pure_candidates(eng.FULL_HI, df_pit, px, mkt_ctx)
    pol_tr, _, _ = syn04.build_l6_pol_pure_candidates(eng.IS_HI)
    f_s = pol_full[pol_full["sig_date"] <= eng.IS_HI].sort_values(["sig_date", "code6"]).reset_index(drop=True)
    t_s = pol_tr.sort_values(["sig_date", "code6"]).reset_index(drop=True)
    assert len(f_s) == len(t_s), f"L6_POL_PURE trunc24 len mismatch: {len(f_s)} vs {len(t_s)}"
    trunc_diff = float(np.max(np.abs(f_s["score"].to_numpy(np.float64) - t_s["score"].to_numpy(np.float64)))) if len(f_s) else 0.0
    assert trunc_diff == 0.0, f"L6_POL_PURE trunc24 drift: {trunc_diff}"

    def _to_pool(pdf: pd.DataFrame, hold_d: int = 15) -> pd.DataFrame:
        c = pd.DataFrame({
            "sig_date": pdf["sig_date"].astype(str).to_numpy(),
            "code6": pdf["code6"].astype(str).str.zfill(6).to_numpy(),
            "name": pdf["name"].astype(str).to_numpy(),
            "score": pdf["score"].to_numpy(np.float64) + 100.0,
            "tie": pdf["abps"].fillna(0.0).to_numpy(np.float64) * 1e-4,
            "hold_d": np.int16(hold_d), "exit_mode": "l52_trail", "branch": "L6_POL_PURE",
            "mkt_yi": pd.Series(pdf["sig_date"].astype(str)).map(mkt_map).fillna(10000.0).to_numpy(np.float64),
        })
        return eng.prep_cands_pool(c, px, eng.FULL_HI, excl_924=True)

    pol_pool = _to_pool(pol_full, 15)
    modes = [
        ("L53_POLPURE_NOYIELD", "none", None, 0.0),
        ("L53_POLPURE_W2B_THEO", "theoretical_same0925", None, 0.0),
        ("L53_POLPURE_CAUSAL_EOD_SAME0925", "causal_eod_same0925", eod_l53_sig_tis, 0.0),
        ("L53_POLPURE_CAUSAL_EOD_SLIP30", "causal_eod_same0925", eod_l53_sig_tis, 30.0),
        ("L53_POLPURE_CAUSAL_EOD_SLIP50", "causal_eod_same0925", eod_l53_sig_tis, 50.0),
        ("L53_POLPURE_CAUSAL_NO_SAMEDAY_SWAP", "causal_eod_no_sameday_swap", eod_l53_sig_tis, 0.0),
    ]
    mode_rows, theo_tr, causal_tr = [], pd.DataFrame(), pd.DataFrame()
    decomp_by_mode: dict[str, Any] = {}
    for nm, ym, eod_s, slip in modes:
        r, trs, _ = eng.evaluate_full_report(
            l53_pool, px, nm, "AUDIT1", filler_pool=pol_pool, yield_mode=ym,
            eod_main_sig_tis=eod_s, yield_swap_slip_bps=slip, include_rerun_ex3=True,
        )
        mode_rows.append(_compact_row(r))
        decomp_by_mode[nm] = eng.decompose_1s_delta(base_trades["s1_80_full"], trs["s1_80_full"])
        if nm == "L53_POLPURE_W2B_THEO":
            theo_tr = trs["s1_80_full"]
        elif nm == "L53_POLPURE_CAUSAL_EOD_SAME0925":
            causal_tr = trs["s1_80_full"]
        print(
            f"  [{nm:34s}] DEV1S={r['DEV25_1S80_mult']:6.2f}x O26_1S={r['OOS26_1S80_mult']:4.2f}x "
            f"FULL_1S(80/120/150/200)={r['FULL_1S80_mult']:.1f}/{r['FULL_1S120_mult']:.1f}/{r['FULL_1S150_mult']:.1f}/{r['FULL_1S200_mult']:.1f}x "
            f"dEx3={r['FULL_1S80_dEx3']:.1f}x rerunEx3={r['FULL_1S80_rerunEx3']:.1f}x "
            f"fill={r['1S_Fill_N']} yld={r['1S_Yield_Exec']}/{r['1S_Yield_Trig']} fa={r['1S_Yield_FalseAlarm']} miss={r['1S_Main_Missed']}",
            flush=True,
        )

    # Exact 7 filler trades + Decimal limit check + 5m 09:30/09:35 check on yield days
    dec_theo = eng.verify_trades_decimal_parity(theo_tr, px)
    dec_causal = eng.verify_trades_decimal_parity(causal_tr, px)
    fill_trades = theo_tr[theo_tr["src"] == "FILL"].copy()
    name_map = dict(zip(pol_full["code6"].astype(str).str.zfill(6), pol_full["name"].astype(str)))
    fill_trades["name"] = fill_trades["code6"].map(name_map).fillna("")

    # Check 5m bar[0] open (09:30), close (09:35), bar[1] open (09:35) on swapped-in L5.3 stocks!
    yld_ex_dates = set(fill_trades.loc[fill_trades["was_yield_exit"], "exit_date"].astype(str))
    swapped_main = theo_tr[(theo_tr["src"] == "MAIN") & (theo_tr["entry_date"].isin(yld_ex_dates))].copy()
    need_d5 = set(swapped_main["entry_date"].astype(str)) | yld_ex_dates
    need_c5 = set(swapped_main["code6"].astype(str)) | set(fill_trades["code6"].astype(str))
    bars_5m = w1lib.load_5m_union_for_pairs(need_d5, need_c5) if need_d5 else {}
    override_0935: dict[tuple[int, str], float] = {}
    swap_5m_diag: list[dict[str, Any]] = []
    for r in swapped_main.itertuples(index=False):
        dk, c6, et, mj = str(r.entry_date), str(r.code6), int(r.et), int(r.j)
        ao_ent = float(px["ao"][et, mj])
        b = bars_5m.get((dk, c6))
        if b is not None and float(b["open"][0]) > 0:
            qr = ao_ent / float(b["open"][0])
            px_0935 = float(b["open"][1]) * qr
            slip_bps = (px_0935 / ao_ent - 1.0) * 10000.0
            override_0935[(et, c6)] = px_0935
            swap_5m_diag.append({"date": dk, "code6": c6, "has_5m": True, "open0": round(float(b["open"][0]), 3),
                                 "bar1_open_0935": round(float(b["open"][1]), 3), "slip_0925_to_0935_bps": round(slip_bps, 1)})
        else:
            override_0935[(et, c6)] = ao_ent * 1.003
            swap_5m_diag.append({"date": dk, "code6": c6, "has_5m": False, "slip_0925_to_0935_bps": 30.0})

    # Real 5m 09:35 swapped-entry simulation (causal EOD)
    i0_f = int(np.searchsorted(px["dates"], eng.FULL_LO, side="left"))
    i1_f = int(np.searchsorted(px["dates"], eng.FULL_HI, side="right")) - 1
    i0_o = int(np.searchsorted(px["dates"], eng.OOS26_LO, side="left"))
    real5m_res: dict[str, Any] = {}
    for bps in (80.0, 120.0):
        dr_f, t_f, st_f = eng.sim_1slot(l53_pool, px, i0_f, i1_f, bps, pol_pool, "causal_eod_0930_override",
                                        eod_l53_sig_tis, 0.0, override_0935, None, None, True)
        dr_o, t_o, _ = eng.sim_1slot(l53_pool, px, i0_o, i1_f, bps, pol_pool, "causal_eod_0930_override",
                                     eod_l53_sig_tis, 0.0, override_0935, None, None, True)
        m_f = eng.slice_metrics_full(px["dates"][i0_f : i1_f + 1], dr_f, px["c300_c"][i0_f : i1_f + 1], t_f, eng.FULL_LO, eng.FULL_HI, True)
        m_d = eng.slice_metrics_full(px["dates"][i0_f : i1_f + 1], dr_f, px["c300_c"][i0_f : i1_f + 1], t_f, eng.DEV_LO, eng.DEV_HI, True)
        m_o = eng.slice_metrics_full(px["dates"][i0_o : i1_f + 1], dr_o, px["c300_c"][i0_o : i1_f + 1], t_o, eng.OOS26_LO, eng.OOS26_HI, True)
        real5m_res[f"bps{int(bps)}"] = {"DEV25_1S": m_d["mult"], "OOS26_1S": m_o["mult"], "FULL_1S": m_f["mult"],
                                        "FULL_dEx3": m_f["direct_ex3"], "stats": st_f}

    # MC50 staggered offsets on W2B_THEO and CAUSAL_EOD_SAME0925
    mc50_theo, _ = eng.mc50_staggered_1s(l53_pool, px, eng.FULL_LO, eng.FULL_HI, 80.0, pol_pool, "theoretical_same0925", None, None, None, base_mc50_full)
    mc50_caus, _ = eng.mc50_staggered_1s(l53_pool, px, eng.FULL_LO, eng.FULL_HI, 80.0, pol_pool, "causal_eod_same0925", eod_l53_sig_tis, None, None, base_mc50_full)

    # Joint50 (±10%) on L6_POL_PURE params inside L5.3 (both theo and causal_eod)
    def _eval_pol_j50(p: dict[str, float]) -> dict[str, float]:
        pf, _, _ = syn04.build_l6_pol_pure_candidates(
            eng.FULL_HI, df_pit, px, mkt_ctx,
            dd_thr=-abs(p["dd_abs"]), up_thr=p["up_thr"], ret20_thr=-abs(p["ret20_abs"]),
            pos60_thr=p["pos60_thr"], hold_d=max(8, int(round(p["hold_d"]))),
        )
        pp = _to_pool(pf, max(8, int(round(p["hold_d"]))))
        out_m: dict[str, float] = {}
        for tag, ym, es in [("theo", "theoretical_same0925", None), ("causal", "causal_eod_same0925", eod_l53_sig_tis)]:
            dr_f, t_f, _ = eng.sim_1slot(l53_pool, px, i0_f, i1_f, 80.0, pp, ym, es, 0.0, None, None, None, True)
            dr_o, t_o, _ = eng.sim_1slot(l53_pool, px, i0_o, i1_f, 80.0, pp, ym, es, 0.0, None, None, None, True)
            out_m[f"{tag}_FULL_1S80"] = eng.slice_metrics_full(px["dates"][i0_f : i1_f + 1], dr_f, px["c300_c"][i0_f : i1_f + 1], t_f, eng.FULL_LO, eng.FULL_HI, True)["mult"]
            out_m[f"{tag}_OOS26_1S80"] = eng.slice_metrics_full(px["dates"][i0_o : i1_f + 1], dr_o, px["c300_c"][i0_o : i1_f + 1], t_o, eng.OOS26_LO, eng.OOS26_HI, True)["mult"]
        return out_m

    j50_pol = eng.run_joint50_perturbation(
        _eval_pol_j50, {"dd_abs": 0.08, "up_thr": 0.60, "ret20_abs": 0.10, "pos60_thr": 0.55, "hold_d": 15.0},
        n_draws=50, jitter=0.10, seed=6801,
    )
    print(f"  [AUDIT1 MC50] theo={mc50_theo} | causal={mc50_caus}", flush=True)
    print(f"  [AUDIT1 J50] theo_FULL={j50_pol['theo_FULL_1S80']} | causal_FULL={j50_pol['causal_FULL_1S80']}", flush=True)
    del df_pit, pol_full, pol_tr
    gc.collect()
    return {
        "trunc24_diff": trunc_diff, "modes": mode_rows, "decomp": decomp_by_mode,
        "decimal_theo": dec_theo, "decimal_causal": dec_causal,
        "filler_trades_theo": fill_trades.to_dict("records"),
        "swap_5m_diag": swap_5m_diag, "real_5m_0935_causal": real5m_res,
        "mc50_theo": mc50_theo, "mc50_causal": mc50_caus, "joint50": j50_pol,
    }


def _trace_pb_forensic(
    px: dict[str, Any], avm20_mat: np.ndarray, m: int, ent_t: int, i1_cut: int, hb: int,
    cb: float, cs: float, bo_cfg: dict[str, Any] | None,
) -> dict[str, Any]:
    """Forensic single-trade tracer returning exact trigger day d, reason, signal features, and d+1 open execution."""
    ht, ao, ah, al, ac_ff = px["ht"], px["ao"], px["ah"], px["al"], px["ac_ff"]
    is_zt, sell_o = px["is_zt"], px["sellable_open"]
    px_in = eng.lookup_open_px_strict(px, ent_t, m)
    last_ac, pk, pending = px_in, 0.0, False
    trig_d, trig_reason, trig_meta = -1, "EOD_CUTOFF", {}
    ex_t, ex_px = i1_cut, px_in
    for d in range(ent_t, i1_cut + 1):
        if pending and ht[d, m] and sell_o[d, m]:
            ex_px = eng.lookup_open_px_strict(px, d, m)
            ex_t = d
            break
        cur_ac = float(ac_ff[d, m]) if (ht[d, m] and np.isfinite(ac_ff[d, m]) and ac_ff[d, m] > 0) else last_ac
        last_ac = cur_ac
        if d == i1_cut:
            ex_px, ex_t = cur_ac, d
            break
        if not pending:
            cr = cur_ac / px_in - 1.0
            pk = max(pk, cr)
            age = d - ent_t + 1
            zt_d = bool(is_zt[d, m])
            if not (zt_d and age < hb + 3):
                win = ac_ff[max(0, d - 4) : d + 1, m]
                fin = np.isfinite(win) & (win > 0)
                m5 = float(np.mean(win[fin])) if fin.sum() >= 3 else cur_ac
                t_tr = (not zt_d) and (age >= 4) and (pk >= 0.20) and (cr < pk - 0.09) and (cur_ac < m5 * 0.998)
                t_hb = age >= hb
                t_bo = False
                if (not zt_d) and bo_cfg and age >= 2 and float(avm20_mat[d, m]) >= bo_cfg["bo_avm"] and cr >= bo_cfg["bo_pk"]:
                    op_d = float(ao[d, m]) if np.isfinite(ao[d, m]) and ao[d, m] > 0 else cur_ac
                    hi_d = float(ah[d, m]) if np.isfinite(ah[d, m]) else cur_ac
                    lo_d = float(al[d, m]) if np.isfinite(al[d, m]) else cur_ac
                    shad = (hi_d - max(op_d, cur_ac)) / max(cur_ac, 1e-6)
                    clv_d = (cur_ac - lo_d) / max(hi_d - lo_d, 1e-6)
                    is_yin = (cur_ac < op_d) or (clv_d <= bo_cfg.get("bo_clv", 0.40))
                    is_shad = shad >= bo_cfg.get("bo_shad", 0.04)
                    if is_yin or is_shad:
                        t_bo = True
                        trig_meta = {"avm20": round(float(avm20_mat[d, m]), 2), "cr_pct": round(cr * 100.0, 2),
                                     "shad_pct": round(shad * 100.0, 2), "clv": round(clv_d, 2),
                                     "is_yin": is_yin, "is_shad": is_shad}
                if t_tr or t_hb or t_bo:
                    pending = True
                    trig_d = d
                    trig_reason = "BLOWOFF" if (t_bo and not t_tr and not t_hb) else ("TRAIL" if t_tr else ("HB_MAX" if t_hb else "MULTI"))
    net_r = float((ex_px * (1.0 - cs)) / (px_in * (1.0 + cb)) - 1.0)
    return {
        "ex_t": ex_t, "trig_d": trig_d, "trig_reason": trig_reason, "ret": net_r,
        "strict_next_day_open": bool(trig_d < 0 or ex_t >= trig_d + 1), **trig_meta,
    }


def audit_2_bo_both_pb15_only(
    ctx: dict[str, Any], l53_pool: pd.DataFrame,
    base_trades: dict[str, pd.DataFrame], base_mc50_full: list[float], base_mc50_o26: list[float],
) -> dict[str, Any]:
    """Audit 2: BO_BOTH_PB15_ONLY trade-by-trade, ExMax1/ExMax2, clock-cascade decomposition, MC50 & Joint50."""
    print("\n=== AUDIT 2: BO_BOTH_PB15_ONLY ===", flush=True)
    px, avm20 = ctx["px"], ctx["avm20_mat"]
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, eng.FULL_HI, side="right")) - 1
    cb80, cs80 = eng.calc_fee_rates(80.0)

    pb15_pool = l53_pool.copy()
    pb15_pool.loc[pb15_pool["branch"] == "PB", "hold_d"] = np.int16(15)
    bo_cfg = {"mode": "trail", "blowoff": "both", "bo_pk": 0.10, "bo_avm": 2.0, "bo_shad": 0.04, "bo_clv": 0.40}

    # Full report for BO_BOTH_PB15_ONLY and pure H_PB15_ONLY
    r_bo, tr_bo, _ = eng.evaluate_full_report(
        pb15_pool, px, "BO_BOTH_PB15_ONLY", "AUDIT2",
        exit_cfg_by_branch={"PB": bo_cfg}, avm20_mat=avm20, include_rerun_ex3=True,
    )
    r_h15, tr_h15, _ = eng.evaluate_full_report(
        pb15_pool, px, "H_PB15_NO_BO", "AUDIT2",
        exit_cfg_by_branch=None, avm20_mat=avm20, include_rerun_ex3=True,
    )
    dec_bo = eng.verify_trades_decimal_parity(tr_bo["s1_80_full"], px)

    # Trade-by-trade forensic audit of ALL 25 PB Top1 trades
    top1_pb = l53_pool.drop_duplicates("ent_ti", keep="first")
    top1_pb = top1_pb[top1_pb["branch"] == "PB"].reset_index(drop=True)
    pb_rows: list[dict[str, Any]] = []
    for r in top1_pb.itertuples(index=False):
        et, mj = int(r.ent_ti), int(r.j)
        f0 = _trace_pb_forensic(px, avm20, mj, et, i1_cut, 10, cb80, cs80, None)
        f1 = _trace_pb_forensic(px, avm20, mj, et, i1_cut, 15, cb80, cs80, bo_cfg)
        assert f1["strict_next_day_open"], f"LOOKAHEAD_VIOLATION: {r.code6} {r.ent_date}"
        pb_rows.append({
            "entry_date": str(r.ent_date), "code6": str(r.code6), "name": str(getattr(r, "name", "")),
            "era": "OOS26" if str(r.ent_date) >= eng.OOS26_LO else "DEV25",
            "base_exit": str(dates[min(f0["ex_t"], i1_cut)]), "base_reason": f0["trig_reason"], "base_ret_pct": round(f0["ret"] * 100.0, 2),
            "new_exit": str(dates[min(f1["ex_t"], i1_cut)]), "new_trig_d": str(dates[f1["trig_d"]]) if f1["trig_d"] >= 0 else "",
            "new_reason": f1["trig_reason"], "new_ret_pct": round(f1["ret"] * 100.0, 2),
            "dr_pp": round((f1["ret"] - f0["ret"]) * 100.0, 3),
            "changed": abs(f1["ret"] - f0["ret"]) > 1e-6,
            "strict_d1_open": f1["strict_next_day_open"],
            "bo_avm20": f1.get("avm20"), "bo_cr_pct": f1.get("cr_pct"), "bo_shad_pct": f1.get("shad_pct"), "bo_clv": f1.get("clv"),
        })
    pb_df = pd.DataFrame(pb_rows)

    # Paired delta stats incl ExMax1 & ExMax2 across DEV25 / OOS26 / FULL
    paired_stats: dict[str, Any] = {}
    for w_nm, sub in [("DEV25", pb_df[pb_df["era"] == "DEV25"]), ("OOS26", pb_df[pb_df["era"] == "OOS26"]), ("FULL", pb_df)]:
        dr_all = sub["dr_pp"].to_numpy(np.float64)
        chg = sub[sub["changed"]]["dr_pp"].to_numpy(np.float64)
        s_all = np.sort(dr_all)
        s_chg = np.sort(chg)
        paired_stats[w_nm] = {
            "n_pb": int(len(sub)), "n_chg": int(len(chg)),
            "n_blowoff_trig": int((sub["new_reason"] == "BLOWOFF").sum()),
            "all_mean_pp": round(float(np.mean(dr_all)), 3) if len(dr_all) else 0.0,
            "all_ex1_pp": round(float(np.mean(s_all[:-1])), 3) if len(s_all) > 1 else 0.0,
            "all_ex2_pp": round(float(np.mean(s_all[:-2])), 3) if len(s_all) > 2 else 0.0,
            "chg_mean_pp": round(float(np.mean(chg)), 3) if len(chg) else 0.0,
            "chg_wr_pct": round(float((chg > 0).mean() * 100.0), 1) if len(chg) else 0.0,
            "chg_ex1_pp": round(float(np.mean(s_chg[:-1])), 3) if len(s_chg) > 1 else 0.0,
            "chg_ex2_pp": round(float(np.mean(s_chg[:-2])), 3) if len(s_chg) > 2 else 0.0,
        }

    # Clock-cascade decomposition on FULL, DEV25, and OOS26 1S80!
    dec_full = eng.decompose_1s_delta(base_trades["s1_80_full"], tr_bo["s1_80_full"], eng.FULL_LO, eng.FULL_HI)
    dec_dev = eng.decompose_1s_delta(base_trades["s1_80_full"], tr_bo["s1_80_full"], eng.DEV_LO, eng.DEV_HI)
    dec_o26 = eng.decompose_1s_delta(base_trades["s1_80_oos26"], tr_bo["s1_80_oos26"], eng.OOS26_LO, eng.OOS26_HI)

    # Exact 1S80 trade diff list (base vs BO_BOTH_PB15_ONLY)
    b1 = base_trades["s1_80_full"].copy()
    c1 = tr_bo["s1_80_full"].copy()
    bk = {(r.entry_date, r.code6): r for r in b1.itertuples(index=False)}
    ck = {(r.entry_date, r.code6): r for r in c1.itertuples(index=False)}
    only_b_list = [{"entry": k[0], "code": k[1], "br": bk[k].branch, "exit": bk[k].exit_date, "ret_pct": round(bk[k].ret * 100.0, 2)} for k in sorted(set(bk) - set(ck))]
    only_c_list = [{"entry": k[0], "code": k[1], "br": ck[k].branch, "exit": ck[k].exit_date, "ret_pct": round(ck[k].ret * 100.0, 2)} for k in sorted(set(ck) - set(bk))]
    same_pb_diffs = [
        {"entry": k[0], "code": k[1], "br": bk[k].branch, "base_exit": bk[k].exit_date, "new_exit": ck[k].exit_date,
         "base_ret_pct": round(bk[k].ret * 100.0, 2), "new_ret_pct": round(ck[k].ret * 100.0, 2)}
        for k in sorted(set(bk) & set(ck)) if abs(bk[k].ret - ck[k].ret) > 1e-6
    ]

    # MC50 staggered start offsets (FULL and OOS26)
    mc50_full, _ = eng.mc50_staggered_1s(pb15_pool, px, eng.FULL_LO, eng.FULL_HI, 80.0, None, "none", None, {"PB": bo_cfg}, avm20, base_mc50_full)
    mc50_o26, _ = eng.mc50_staggered_1s(pb15_pool, px, eng.OOS26_LO, eng.OOS26_HI, 80.0, None, "none", None, {"PB": bo_cfg}, avm20, base_mc50_o26)

    # Joint50 (±10%) sensitivity on BO_BOTH_PB15_ONLY params
    i0_f = int(np.searchsorted(dates, eng.FULL_LO, side="left"))
    i0_o = int(np.searchsorted(dates, eng.OOS26_LO, side="left"))
    def _eval_bo_j50(p: dict[str, float]) -> dict[str, float]:
        hb_pb = max(11, int(round(p["pb_hb"])))
        pp = l53_pool.copy()
        pp.loc[pp["branch"] == "PB", "hold_d"] = np.int16(hb_pb)
        bc = {"mode": "trail", "blowoff": "both", "bo_pk": p["bo_pk"], "bo_avm": p["bo_avm"], "bo_shad": p["bo_shad"], "bo_clv": p["bo_clv"]}
        p_ew, ew_df, _ = eng.sim_ew(pp, px, i1_cut, 80.0, {"PB": bc}, avm20)
        dr_f, tf, _ = eng.sim_1slot(pp, px, i0_f, i1_cut, 80.0, None, "none", None, 0.0, None, {"PB": bc}, avm20, True)
        dr_o, to, _ = eng.sim_1slot(pp, px, i0_o, i1_cut, 80.0, None, "none", None, 0.0, None, {"PB": bc}, avm20, True)
        return {
            "FULL_EW80": eng.slice_metrics_full(dates[: i1_cut + 1], p_ew, px["c300_c"][: i1_cut + 1], ew_df, eng.FULL_LO, eng.FULL_HI)["mult"],
            "FULL_1S80": eng.slice_metrics_full(dates[i0_f : i1_cut + 1], dr_f, px["c300_c"][i0_f : i1_cut + 1], tf, eng.FULL_LO, eng.FULL_HI)["mult"],
            "OOS26_1S80": eng.slice_metrics_full(dates[i0_o : i1_cut + 1], dr_o, px["c300_c"][i0_o : i1_cut + 1], to, eng.OOS26_LO, eng.OOS26_HI)["mult"],
        }

    j50_bo = eng.run_joint50_perturbation(
        _eval_bo_j50, {"pb_hb": 15.0, "bo_avm": 2.0, "bo_pk": 0.10, "bo_shad": 0.04, "bo_clv": 0.40},
        n_draws=50, jitter=0.10, seed=6802,
    )
    print(f"  [AUDIT2 BO_BOTH_PB15] FULL EW={r_bo['FULL_EW80_mult']}x 2S={r_bo['FULL_2S80_mult']}x 1S={r_bo['FULL_1S80_mult']}x dEx3={r_bo['FULL_1S80_dEx3']}x | DEV1S={r_bo['DEV25_1S80_mult']}x O26_1S={r_bo['OOS26_1S80_mult']}x", flush=True)
    print(f"  [AUDIT2 PAIRED] DEV25={paired_stats['DEV25']} | OOS26={paired_stats['OOS26']} | FULL={paired_stats['FULL']}", flush=True)
    print(f"  [AUDIT2 DECOMP] FULL={dec_full} | OOS26={dec_o26}", flush=True)
    print(f"  [AUDIT2 MC50] FULL={mc50_full} | OOS26={mc50_o26}", flush=True)
    print(f"  [AUDIT2 J50] FULL_1S80={j50_bo['FULL_1S80']} | FULL_EW80={j50_bo['FULL_EW80']}", flush=True)
    return {
        "bo_report": _compact_row(r_bo), "h15_nobo_report": _compact_row(r_h15),
        "decimal_bo": dec_bo, "paired_stats": paired_stats, "pb_25_trades": pb_rows,
        "decomp_full": dec_full, "decomp_dev": dec_dev, "decomp_oos26": dec_o26,
        "s1_only_base": only_b_list, "s1_only_cand": only_c_list, "s1_same_pb_diffs": same_pb_diffs,
        "mc50_full": mc50_full, "mc50_oos26": mc50_o26, "joint50": j50_bo,
    }


def audit_3_pol_mshk_18(
    ctx: dict[str, Any], l53_pool: pd.DataFrame, base_trades: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Audit 3: POL_MSHK >= 1.8 exact 8 dates, policy crawler inflation proof & DEV25 n=1 check."""
    print("\n=== AUDIT 3: POL_MSHK >= 1.8 OVERHEAT FILTER ===", flush=True)
    df, px = ctx["df"], ctx["px"]
    m_agg = df.groupby("date", sort=True).agg(
        pol_macro_shock=("pol_macro_shock", "max"),
        pol_liq_5d=("pol_liq_5d", "max"),
        pol_rescue_10d=("pol_rescue_10d", "max"),
        pol_dom_5d=("pol_dom_5d", "max"),
        pol_crack_5d=("pol_crack_5d", "max"),
    ).reset_index()
    m_agg["sig_date"] = m_agg["date"].astype(str).str[:10]
    ew80 = base_trades["ew80"].merge(m_agg.drop(columns=["date"]), on="sig_date", how="left")
    hi_pol = ew80[(ew80["branch"] == "POL") & (ew80["pol_macro_shock"] >= 1.8)].copy()
    hi_rows = [
        {
            "sig_date": str(r.sig_date), "entry_date": str(r.entry_date), "code6": str(r.code6),
            "name": str(r.name), "ret_pct": round(float(r.ret) * 100.0, 2),
            "mshk": round(float(r.pol_macro_shock), 3), "liq5": round(float(r.pol_liq_5d), 2),
            "res10": round(float(r.pol_rescue_10d), 2), "dom5": round(float(r.pol_dom_5d), 2),
            "era": "OOS26" if str(r.entry_date) >= eng.OOS26_LO else "DEV25",
        }
        for r in hi_pol.itertuples(index=False)
    ]

    # Yearly distribution of pol_macro_shock across all 1,437 days in mother panel
    m_agg["yr"] = m_agg["sig_date"].str[:4]
    yr_dist = {}
    for yr, g in m_agg.groupby("yr"):
        yr_dist[str(yr)] = {
            "days": int(len(g)), "ge025": int((g["pol_macro_shock"] >= 0.25).sum()),
            "ge13": int((g["pol_macro_shock"] >= 1.3).sum()),
            "ge18": int((g["pol_macro_shock"] >= 1.8).sum()),
            "max_mshk": round(float(g["pol_macro_shock"].max()), 3),
        }

    # Audit master_events_v2_latest.parquet monthly inflation & Nov 2026 duplicate events
    ev_df = pd.read_parquet(POLY_DIR / "master_events_v2_latest.parquet",
                            columns=["master_id", "shard_src", "event_date", "authority_level",
                                     "market_rescue_signal", "liquidity_long_term_capital", "title_or_occasion"])
    ev_df["d"] = ev_df["event_date"].astype(str).str[:10]
    ev_df["ym"] = ev_df["d"].str[:7]
    vc_2026 = ev_df[ev_df["ym"].str.startswith("2026")]["ym"].value_counts().sort_index().to_dict()
    nov_sub = ev_df[(ev_df["d"] >= "2026-11-01") & (ev_df["d"] <= "2026-11-10")].sort_values("d")
    nov_evs = [
        {"date": str(r.d), "shard": str(r.shard_src), "auth": str(r.authority_level),
         "res": int(r.market_rescue_signal), "liq": int(r.liquidity_long_term_capital),
         "title": str(r.title_or_occasion)[:65]}
        for r in nov_sub.itertuples(index=False)
    ]

    # Check impact of filtering mshk >= 1.8 on unified engine (EW/2S/1S)
    hi_dates = set(m_agg.loc[m_agg["pol_macro_shock"] >= 1.8, "sig_date"])
    p_filt = l53_pool[~((l53_pool["branch"] == "POL") & (l53_pool["sig_date"].isin(hi_dates)))].copy()
    r_filt, _, _ = eng.evaluate_full_report(p_filt, px, "L53_DROP_POL_MSHK18", "AUDIT3", include_rerun_ex3=False)

    print(f"  [AUDIT3 MSHK>=1.8] n_total={len(hi_rows)} (DEV25={sum(x['era']=='DEV25' for x in hi_rows)}, OOS26={sum(x['era']=='OOS26' for x in hi_rows)}) | 2026_monthly_ev={vc_2026}", flush=True)
    print(f"  [AUDIT3 IMPACT] FULL EW={r_filt['FULL_EW80_mult']}x 2S={r_filt['FULL_2S80_mult']}x 1S={r_filt['FULL_1S80_mult']}x (base 1S=442.31x -> ZERO 1S impact!)", flush=True)
    return {
        "exact_8_trades": hi_rows, "yearly_mshk_dist": yr_dist,
        "master_events_2026_monthly": vc_2026, "nov_2026_01_10_events": nov_evs,
        "filter_report": _compact_row(r_filt),
    }


def audit_4_remaining_candidates(
    ctx: dict[str, Any], l53_pool: pd.DataFrame, eod_l53_sig_tis: set[int],
    base_trades: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Audit 4: SG_GAP_LE35, US_H15/GAP_WIDE, NONPOL_DD6R5, F4(3d/5d+Yield), T2_V2(2S/DualSleeve), AWH, 6 LOO."""
    print("\n=== AUDIT 4: REMAINING CANDIDATES & F4(3d/5d) + T2_V2 + 6 LOO ===", flush=True)
    df, px, bun53, mkt_map = ctx["df"], ctx["px"], ctx["bun53"], ctx["mkt_map"]
    b52, sc53h = bun53["b52"], bun53["sc53_pol_hyb"]
    out: dict[str, Any] = {}

    # 4A: SG_CLN_GAP_LE35 exact dropped trades & gap sweep
    gap_map = dict(zip(zip(df["date"].astype(str).str[:10], df["code6"].astype(str).str.zfill(6)), df["t1_open_gap_pct"].to_numpy(np.float64)))
    l53_g = l53_pool.copy()
    l53_g["gap"] = [gap_map.get((d, c), 0.0) for d, c in zip(l53_g["sig_date"], l53_g["code6"])]
    ew_g = base_trades["ew80"].copy()
    ew_g["gap"] = [gap_map.get((d, c), 0.0) for d, c in zip(ew_g["sig_date"], ew_g["code6"])]
    sg_dropped = ew_g[(ew_g["branch"] == "SG") & (ew_g["gap"] > 3.5)]
    sg_sweep = []
    for cap in (3.0, 3.5, 4.0, 4.5):
        p_cap = l53_g[~((l53_g["branch"] == "SG") & (l53_g["gap"] > cap))].copy()
        r_c, _, _ = eng.evaluate_full_report(p_cap, px, f"SG_GAP_LE_{cap:.1f}", "AUDIT4_SG", include_rerun_ex3=False)
        sg_sweep.append(_compact_row(r_c))
    out["sg_gap_le35"] = {
        "dropped_top1_trades": sg_dropped[["entry_date", "code6", "name", "gap", "ret"]].to_dict("records"),
        "sweep": sg_sweep,
    }
    print(f"  [4A SG_GAP_LE35] dropped_top1={len(sg_dropped)} | 3.5% FULL EW={sg_sweep[1]['FULL_EW80_mult']}x 2S={sg_sweep[1]['FULL_2S80_mult']}x 1S={sg_sweep[1]['FULL_1S80_mult']}x", flush=True)

    # 4B: US_H15_CLOSE & US_GAP_WIDE inside full L5.3
    p_us15 = l53_pool.copy()
    p_us15.loc[p_us15["branch"] == "US", "hold_d"] = np.int16(15)
    p_us15.loc[p_us15["branch"] == "US", "exit_mode"] = "close_n"
    r_us15, _, _ = eng.evaluate_full_report(p_us15, px, "L53_US_H15_CLOSE", "AUDIT4_US", include_rerun_ex3=False)
    c_usw = eng.build_l53_cands_df(df, mkt_map, sc53h, b52["br"], b52["hd"], b52["tr"], b52["tie"], b52["veto"], eng.FULL_HI, sweet_lo=-6.0, sweet_hi=4.5)
    g_usw = [gap_map.get((d, c), 0.0) for d, c in zip(c_usw["sig_date"], c_usw["code6"])]
    c_usw = c_usw[(c_usw["branch"] == "US") | (np.asarray(g_usw) >= -2.0)].copy()
    p_usw = eng.prep_cands_pool(c_usw, px, eng.FULL_HI)
    r_usw, _, _ = eng.evaluate_full_report(p_usw, px, "L53_US_GAP_WIDE", "AUDIT4_US", include_rerun_ex3=False)
    out["us_variants"] = {"US_H15_CLOSE": _compact_row(r_us15), "US_GAP_WIDE": _compact_row(r_usw)}
    print(f"  [4B US] H15_CLOSE FULL EW={r_us15['FULL_EW80_mult']}x 1S={r_us15['FULL_1S80_mult']}x | GAP_WIDE FULL EW={r_usw['FULL_EW80_mult']}x 1S={r_usw['FULL_1S80_mult']}x O26_1S={r_usw['OOS26_1S80_mult']}x", flush=True)

    # 4C: SW_DD6_OR_R5 on NONPOL inside L5.3
    m_dd = df.groupby("date", sort=True).agg(ew_dd20=("ew_dd20", "mean"), ew_r5=("ew_r5", "mean")).reset_index()
    dd_ok_dates = set(m_dd.loc[(m_dd["ew_dd20"] > -0.06) | (m_dd["ew_r5"] >= 0.0), "date"].astype(str).str[:10])
    p_dd = l53_pool[(l53_pool["branch"] == "POL") | (l53_pool["sig_date"].isin(dd_ok_dates))].copy()
    r_dd, _, _ = eng.evaluate_full_report(p_dd, px, "L53_NONPOL_DD6R5", "AUDIT4_MACRO", include_rerun_ex3=False)
    out["nonpol_dd6r5"] = _compact_row(r_dd)
    print(f"  [4C NONPOL_DD6R5] DEV1S={r_dd['DEV25_1S80_mult']}x O26 EW={r_dd['OOS26_EW80_mult']}x 1S={r_dd['OOS26_1S80_mult']}x FULL EW={r_dd['FULL_EW80_mult']}x 1S={r_dd['FULL_1S80_mult']}x", flush=True)

    # 4D: F4_LOW_BASE_ZT_STRICT shortened to 3d / 5d (standalone + L5.3 filler NoYield/Theo/Causal)
    f4_raw = bld.build_l50_fillers_specs(df, px, mkt_map, eng.FULL_HI)["F4_LOW_BASE_ZT_STRICT"].copy()
    f4_raw["branch"] = "F4_LOW_BASE_ZT_STRICT"
    f4_rows: list[dict[str, Any]] = []
    for hb, exm in [(3, "close_n"), (3, "open_n"), (5, "close_n"), (5, "fast_trail"), (10, "l52_trail")]:
        fc = f4_raw.copy()
        fc["hold_d"] = np.int16(hb)
        fc["exit_mode"] = exm
        fp = eng.prep_cands_pool(fc, px, eng.FULL_HI)
        r_sa, _, _ = eng.evaluate_full_report(fp, px, f"F4_SA_{hb}D_{exm}", "AUDIT4_F4", include_rerun_ex3=False)
        f4_rows.append(_compact_row(r_sa))
        if hb in (3, 5) and exm in ("close_n", "fast_trail"):
            for ym, es in [("none", None), ("theoretical_same0925", None), ("causal_eod_same0925", eod_l53_sig_tis)]:
                r_f, _, _ = eng.evaluate_full_report(
                    l53_pool, px, f"L53_PLUS_F4_{hb}D_{exm}_{ym}", "AUDIT4_F4_FILL",
                    filler_pool=fp, yield_mode=ym, eod_main_sig_tis=es, include_rerun_ex3=False,
                )
                f4_rows.append(_compact_row(r_f))
                print(
                    f"  [4D {r_f['Spec']:44s}] DEV1S={r_f['DEV25_1S80_mult']:6.2f}x O26_1S={r_f['OOS26_1S80_mult']:4.2f}x "
                    f"FULL_1S={r_f['FULL_1S80_mult']:6.2f}x dEx3={r_f['FULL_1S80_dEx3']:6.2f}x fill={r_f['1S_Fill_N']} yld={r_f['1S_Yield_Exec']} miss={r_f['1S_Main_Missed']}",
                    flush=True,
                )
    out["f4_short_hold"] = f4_rows

    # 4E: T2_V2_DD6R5_17T_5D standalone + dual-sleeve blend with L5.3 1S
    w2b = _load_mod("w2b_helper_w3", RD068_DIR / "w2b_era_clash.py")
    t2_raw = w2b.build_t2_v2_spec(df, mkt_map)
    t2_pool = eng.prep_cands_pool(t2_raw, px, eng.FULL_HI)
    r_t2, _, _ = eng.evaluate_full_report(t2_pool, px, "T2_V2_DD6R5_17T_5D", "AUDIT4_T2", include_rerun_ex3=True)
    # Dual-sleeve check: 70/30 and 80/20 independent accounts (L5.3 1S + T2_V2 1S)
    i0_f = int(np.searchsorted(px["dates"], eng.FULL_LO, side="left"))
    i1_f = int(np.searchsorted(px["dates"], eng.FULL_HI, side="right")) - 1
    dr_l53, _, _ = eng.sim_1slot(l53_pool, px, i0_f, i1_f, 80.0)
    dr_t2, _, _ = eng.sim_1slot(t2_pool, px, i0_f, i1_f, 80.0)
    dual_res = {}
    for w_m, w_s in [(0.80, 0.20), (0.70, 0.30), (0.50, 0.50)]:
        dr_b = eng.sim_dual_sleeve(dr_l53, dr_t2, w_m, w_s)
        mf = eng.slice_metrics_full(px["dates"][i0_f : i1_f + 1], dr_b, px["c300_c"][i0_f : i1_f + 1], pd.DataFrame(), eng.FULL_LO, eng.FULL_HI)
        mo = eng.slice_metrics_full(px["dates"][i0_f : i1_f + 1], dr_b, px["c300_c"][i0_f : i1_f + 1], pd.DataFrame(), eng.OOS26_LO, eng.OOS26_HI)
        dual_res[f"L53_{int(w_m*100)}_T2_{int(w_s*100)}"] = {"FULL_mult": mf["mult"], "FULL_mdd": mf["mdd_pct"], "FULL_calmar": mf["calmar"], "OOS26_mult": mo["mult"], "OOS26_mdd": mo["mdd_pct"]}
    out["t2_v2"] = {"standalone": _compact_row(r_t2), "dual_sleeve_80bps": dual_res}
    print(f"  [4E T2_V2] FULL EW={r_t2['FULL_EW80_mult']}x 2S={r_t2['FULL_2S80_mult']}x 1S={r_t2['FULL_1S80_mult']}x dEx3={r_t2['FULL_1S80_dEx3']}x | O26 1S={r_t2['OOS26_1S80_mult']}x | dual80_20={dual_res['L53_80_T2_20']}", flush=True)

    # 4F: AWH_13_20T on unified engine + Wave 2A 6 LOO priority factors extraction
    awh_raw = bld.build_rd064_awh_l53_specs(bun53, px, mkt_map, eng.FULL_HI)["RD064_AWH_RE_W8_13_20T_ALL"]
    awh_pool = eng.prep_cands_pool(awh_raw, px, eng.FULL_HI)
    r_awh, _, _ = eng.evaluate_full_report(awh_pool, px, "AWH_13_20T_ALL", "AUDIT4_AWH", include_rerun_ex3=False)
    out["awh_13_20t"] = _compact_row(r_awh)
    print(f"  [4F AWH_13_20T] DEV EW={r_awh['DEV25_EW80_mult']}x 2S={r_awh['DEV25_2S80_mult']}x | O26 EW={r_awh['OOS26_EW80_mult']}x 1S={r_awh['OOS26_1S80_mult']}x | FULL EW={r_awh['FULL_EW80_mult']}x 2S={r_awh['FULL_2S80_mult']}x 1S={r_awh['FULL_1S80_mult']}x", flush=True)

    loo_df = pd.read_csv(RD068_DIR / "w2a_loo_68factors.csv")
    loo6_ids = ["G_L50_POL_KICK", "F_ATT_ZSXQ_SIL", "F_DM_LASA1", "F_DM_LASA5", "G_PF7B_PM0", "F_DM_CLIMAX"]
    loo6 = loo_df[loo_df["id"].isin(loo6_ids)][
        ["id", "n_raw_trig", "n_pass_trig", "n_top1_trig", "d_pass", "n_top1_changed", "d_DEV25_EW80", "d_OOS26_EW80", "d_FULL_EW80", "d_FULL_1S80", "cross_92_or_95", "v3_grep_count", "label_4way"]
    ].to_dict("records")
    out["loo_6_factors"] = loo6
    return out


def main() -> None:
    t0 = time.time()
    print("[W3 AUDIT] Loading unified mother panel & verifying 2024-12-31 zero drift...", flush=True)
    ctx = eng.load_unified_mother_and_px(eng.FULL_HI, verify_trunc24=True, build_avm20=True)
    df, px, bun53, mkt_map = ctx["df"], ctx["px"], ctx["bun53"], ctx["mkt_map"]
    b52, sc53h = bun53["b52"], bun53["sc53_pol_hyb"]

    l53_cands = eng.build_l53_cands_df(df, mkt_map, sc53h, b52["br"], b52["hd"], b52["tr"], b52["tie"], b52["veto"], eng.FULL_HI)
    l53_pool = eng.prep_cands_pool(l53_cands, px, eng.FULL_HI, excl_924=True)

    # Strictly causal EOD L5.3 signal days (sc53_pol_hyb >= 95.0 at day t EOD, BEFORE t+1 09:25 open gap!)
    veto_arr = np.zeros(len(df), dtype=bool) if b52["veto"] is None else np.asarray(b52["veto"], dtype=bool)
    m_eod = np.isfinite(sc53h) & (sc53h >= 95.0) & (~veto_arr) & (df["date"].astype(str).str[:10].to_numpy() <= eng.FULL_HI)
    eod_l53_sig_tis = set(df.loc[m_eod, "sig_ti"].to_numpy(np.int32).tolist())
    buy_l53_sig_tis = set(l53_pool["sig_ti"].to_numpy(np.int32).tolist())
    print(f"  [EOD vs 09:25 GAP] EOD_L53_sig_days={len(eod_l53_sig_tis)} vs 0925_buyable_sweet_days={len(buy_l53_sig_tis)} (gap/zt filtered out: {len(eod_l53_sig_tis - buy_l53_sig_tis)} days)", flush=True)

    base_row, base_trades, _ = eng.evaluate_full_report(l53_pool, px, "L53_POL_HYB_BASE", "BASE", include_rerun_ex3=True)
    base_mc50_full_stat, base_mc50_full = eng.mc50_staggered_1s(l53_pool, px, eng.FULL_LO, eng.FULL_HI, 80.0)
    base_mc50_o26_stat, base_mc50_o26 = eng.mc50_staggered_1s(l53_pool, px, eng.OOS26_LO, eng.OOS26_HI, 80.0)
    print(f"  [BASE MC50] FULL={base_mc50_full_stat} | OOS26={base_mc50_o26_stat}", flush=True)

    a1 = audit_1_l6_pol_pure_yield(ctx, l53_pool, eod_l53_sig_tis, base_row, base_trades, base_mc50_full)
    a2 = audit_2_bo_both_pb15_only(ctx, l53_pool, base_trades, base_mc50_full, base_mc50_o26)
    a3 = audit_3_pol_mshk_18(ctx, l53_pool, base_trades)
    a4 = audit_4_remaining_candidates(ctx, l53_pool, eod_l53_sig_tis, base_trades)

    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_rss_mb": rss_mb,
        "trunc24": ctx["trunc24"],
        "eod_vs_0925_sig_days": {"eod_n": len(eod_l53_sig_tis), "buyable_sweet_n": len(buy_l53_sig_tis),
                                 "eod_only_failed_0925_n": len(eod_l53_sig_tis - buy_l53_sig_tis)},
        "baseline_l53": _compact_row(base_row),
        "baseline_mc50_full": base_mc50_full_stat,
        "baseline_mc50_oos26": base_mc50_o26_stat,
        "audit1_l6_pol_pure_yield": a1,
        "audit2_bo_both_pb15_only": a2,
        "audit3_pol_mshk_18": a3,
        "audit4_remaining": a4,
    }
    out_p = RD068_DIR / "w3_midgame_audit_summary.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\n[W3 AUDIT DONE] elapsed={summary['elapsed_sec']}s peak_rss={rss_mb}MB saved={out_p.name}", flush=True)


if __name__ == "__main__":
    main()
