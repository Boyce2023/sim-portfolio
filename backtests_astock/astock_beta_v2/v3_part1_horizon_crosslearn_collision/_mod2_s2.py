#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Module 2 Worker for S2 (轮动): Cross-Learning Ablation strictly locked on 2021-2024 -> blind 2025-2026.
Tests:
  - S2_V21_BASE
  - S2_LEARN_INST_FLOOR_ALL (sw2_inst_lead3_t1 >= 0.0 hard floor on Scenario A too)
  - S2_LEARN_US_MAPPING (us_bkt60 >= 0.10 (+6) / < 0 (-6) + us_scis60 >= 0.10 (+4))
  - S2_LEARN_NO_BE (remove BE_17 breakeven guard)
  - S2_LEARN_30D_SPLIT (at day 30, if peak_h < +40% exit, else hold up to 60d)
  - S2_LEARN_POL_BOOST (+6 when llm_is_hard_action_rescue_5d > 0 or S1_EOD_ge60_w > 0)
  - S2_LEARN_COMBO (strictly combines 2021-2024 winners only)
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _common_v3p1 as cm  # noqa: E402

SIM = cm.SIM
V2_ROOT = cm.V2_ROOT
COMMON_DIR = SIM / "backtests_astock/astock_beta_v1/common"
for _p in (str(V2_ROOT / "s2_rotation_card_v21"), str(V2_ROOT / "s2_rotation_card"), str(COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import s2_v2_engine as s2e  # noqa: E402
import s2_v21_cache as c21  # noqa: E402
import s2_v21_engine as e21  # noqa: E402


def _sim_s2(env: dict, sc: np.ndarray, funnel: np.ndarray, use_be: bool = True, dyn_30d_split: bool = False) -> pd.DataFrame:
    dates, T = env["dates"], env["T"]
    i_lo = max(0, int(np.searchsorted(dates, cm.TUNE_START, side="left")))
    i_hi = T - 1
    env_allow = env[e21.BEAR_GATE_NAME] & env["rebound_ok"]
    ao, ac, ah, pac, ht = env["ao"], env["ac"], env["ah"], env["pac"], env["ht"]
    ma20, ma20_sl5 = env["ma20"], env["ma20_sl5"]
    buy_d, sell_d, gov = env["buy_d"], env["sell_d"], env["gov"]
    r1, r20 = env["r1"], env["r20"]
    tie = (env["sw2_el"] + 0.1 * np.clip(np.nan_to_num(env["h_lead"], nan=0.0), -1, 2)).astype(np.float32)
    c_buy, c_sell = s2e.cost_pair(30)

    cash, pos, last_exit = 1.0, None, -99
    trades = []

    def _rec(p: dict, ex_t: int, ex_px: float, proc: float, rsn: str) -> None:
        trades.append({
            "ticker": str(env["tickers"][p["j"]]),
            "signal_date": str(dates[p["sig_t"]]),
            "entry_date": str(dates[p["ent_t"]]),
            "exit_date": str(dates[ex_t]),
            "hold_days": int(ex_t - p["ent_t"]),
            "entry_adj_px": float(p["px_in"]),
            "exit_adj_px": float(ex_px),
            "ret_pct": round((proc / p["cb"] - 1.0) * 100.0, 2),
            "peak_held_pct": round(float(p["peak_h"]) * 100.0, 2),
            "exit_reason": rsn,
        })

    for t in range(max(1, i_lo + 1), i_hi + 1):
        if pos is not None and pos["pending"]:
            j = pos["j"]
            if ht[t, j] and sell_d[t, j] and np.isfinite(ao[t, j]) and ao[t, j] > 0:
                ex_px = float(ao[t, j])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                _rec(pos, t, ex_px, proc, pos["reason"])
                cash = proc; pos = None; last_exit = t

        if pos is None and (t - last_exit >= 1):
            ts = t - 1
            if bool(env_allow[ts]):
                c_idx = np.flatnonzero(funnel[ts] & buy_d[t] & np.isfinite(ao[t]) & (ao[t] > 0))
                if len(c_idx) > 0:
                    sv, tv = sc[ts, c_idx], tie[ts, c_idx]
                    ord_i = np.lexsort((-tv, -sv))
                    for ii in ord_i[:min(len(ord_i), e21.DEFER_TOP_N)]:
                        if int(sv[ii]) < e21.ENTRY_THRESHOLD:
                            break
                        jc = int(c_idx[ii])
                        if ht[t, jc] and pac[t, jc] > 0:
                            gap = float(ao[t, jc] / pac[t, jc] - 1.0)
                            r20v = float(r20[ts, jc]) if np.isfinite(r20[ts, jc]) else 0.0
                            if gap > 0.08 or (r20v > 0.0 and gap > 0.05):
                                continue
                            px = float(ao[t, jc]); cb = cash; sh = (cb / (1.0 + c_buy)) / px; cash = 0.0
                            ent_b = bool(np.isfinite(ma20[ts, jc]) and ac[ts, jc] < ma20[ts, jc])
                            pos = {
                                "j": jc, "sig_t": ts, "ent_t": t, "px_in": px, "cb": cb, "sh": sh,
                                "last_ac": px, "peak_ret": 0.0, "peak_h": 0.0, "pending": False, "reason": "",
                                "recl": not ent_b, "just_entered": True,
                            }
                            break

        if pos is not None:
            j = pos["j"]
            cur_ac = float(ac[t, j]) if (ht[t, j] and np.isfinite(ac[t, j]) and ac[t, j] > 0) else pos["last_ac"]
            cur_ah = float(ah[t, j]) if (ht[t, j] and np.isfinite(ah[t, j]) and ah[t, j] > 0) else cur_ac
            pos["last_ac"] = cur_ac
            cur_ret = cur_ac / pos["px_in"] - 1.0
            pos["peak_ret"] = max(pos["peak_ret"], cur_ret)
            pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
            if pos["just_entered"]:
                pos["peak_h"] = max(pos["peak_h"], cur_ret)
            pos["just_entered"] = False
            if np.isfinite(ma20[t, j]) and cur_ac >= float(ma20[t, j]):
                pos["recl"] = True
            if not pos["pending"]:
                held = t - pos["ent_t"] + 1
                trig, rsn = False, ""
                if bool(gov[t, j]):
                    trig, rsn = True, "EXIT_GOV_VETO"
                elif use_be and pos["peak_ret"] >= e21.BREAKEVEN_PEAK_RET and cur_ret <= e21.BREAKEVEN_BUF_RET:
                    trig, rsn = True, "EXIT_PROFIT_BREAKEVEN"
                elif pos["peak_ret"] >= e21.CLIMAX_PEAK_RET:
                    rl_v, xq_v = float(env["ret_lag"][t, j]), float(env["xq_5v60"][t, j])
                    r20_v, ar_v, up1_v, r1_v = float(r20[t, j]), float(env["amtr20"][t, j]), float(env["upsh1"][t, j]), float(r1[t, j])
                    if (np.isfinite(rl_v) and rl_v >= 0.85 and xq_v >= 2.5) or (np.isfinite(r20_v) and r20_v >= 0.35 and ar_v >= 2.2 and up1_v >= 0.35 and r1_v < 0):
                        trig, rsn = True, "EXIT_CLIMAX_CROWD"
                if not trig:
                    m20_v, m20s_v = float(ma20[t, j]), float(ma20_sl5[t, j])
                    if held >= e21.MIN_HOLD_DAYS and pos["recl"] and np.isfinite(m20_v) and cur_ac < m20_v and np.isfinite(m20s_v) and m20s_v < 0.0:
                        trig, rsn = True, "EXIT_MA20_SLOPE_NEG"
                    elif (not pos["recl"]) and held >= 15 and np.isfinite(m20_v) and cur_ac < m20_v:
                        trig, rsn = True, "EXIT_SCENB_NO_RECLAIM"
                    elif dyn_30d_split and held == 30 and pos["peak_h"] < 0.40:
                        trig, rsn = True, "EXIT_DYN30_SPLIT_LT40"
                    elif held >= e21.MAX_HOLD_DAYS:
                        trig, rsn = True, f"EXIT_MAX_{e21.MAX_HOLD_DAYS}D"
                if trig:
                    pos["pending"] = True; pos["reason"] = rsn

    if pos is not None:
        ex_px = pos["last_ac"]
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        _rec(pos, i_hi, ex_px, proc, "HOLDING_OPEN_EOD")

    return cm.attach_mfe_from_cache(pd.DataFrame(trades))


def _export_s2_signals(env: dict, sc: np.ndarray, sA: np.ndarray, sB: np.ndarray, fnl: np.ndarray, out_p: Path) -> None:
    sigs = {}
    tie = (env["sw2_el"] + 0.1 * np.clip(np.nan_to_num(env["h_lead"], nan=0.0), -1, 2)).astype(np.float32)
    for t in range(env["T"]):
        if not bool(env["g1c"][t] and env["rebound_ok"][t]):
            continue
        c_idx = np.flatnonzero(fnl[t] & (sc[t] >= e21.ENTRY_THRESHOLD))
        if len(c_idx) > 0:
            sv, tv = sc[t, c_idx], tie[t, c_idx]
            ord_i = np.lexsort((-tv, -sv))
            sigs[str(env["dates"][t])] = [{
                "ticker": str(env["tickers"][int(c_idx[ii])]),
                "score": int(sv[ii]),
                "r20": float(env["r20"][t, int(c_idx[ii])]) if np.isfinite(env["r20"][t, int(c_idx[ii])]) else 0.0,
                "sA": bool(sA[t, int(c_idx[ii])]),
                "sB": bool(sB[t, int(c_idx[ii])]),
            } for ii in ord_i[:5]]
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"sigs_by_date": sigs}, ensure_ascii=False), encoding="utf-8")


def run_s2_mod2(out_json: Path, best_sig_out: Path | None = None) -> None:
    t0 = time.time()
    env = c21.load_s2_v21_env(cm.CACHE_NF_FULL, V2_ROOT / "s2_rotation_card/_cache_v2_extra", cutoff_date=cm.CUTOFF_DATE)
    dates = env["dates"].copy()
    sc_base, sA_base, sB_base = e21.compute_scorecard_v21(env)
    fnl_base, _, _ = s2e.build_funnel(env, e21.K1_TOP, e21.K2_TOP, use_rot_gate=True)

    # US cross-market mapping delta (strictly from S3 cache, same (T, N))
    ub_mm = np.load(cm.S3_EXTRA_FULL / "us_bkt60.npy", mmap_mode="r")
    us_mm = np.load(cm.S3_EXTRA_FULL / "us_scis60.npy", mmap_mode="r")
    ub = np.array(ub_mm, dtype=np.float32)
    us = np.array(us_mm, dtype=np.float32)
    cm.close_mm(ub_mm); cm.close_mm(us_mm)
    us_delta = np.zeros(sc_base.shape, dtype=np.int16)
    us_delta[np.isfinite(ub) & (ub >= 0.10)] += 6
    us_delta[np.isfinite(ub) & (ub < 0.0)] -= 6
    us_delta[np.isfinite(us) & (us >= 0.10)] += 4
    del ub, us

    # Policy Big Model boost (+6 when hard action 5d > 0 or S1_EOD>=60 > 0)
    pol_d = cm.load_w1b_pol_boost(dates, cm.CUTOFF_DATE)
    pol_delta = np.zeros(sc_base.shape, dtype=np.int16)
    pol_delta[pol_d["pol_any"], :] = 6

    # Hard inst floor mask on ALL scenarios
    fnl_inst = fnl_base & np.isfinite(env["sw2_inst_lead3_t1"]) & (env["sw2_inst_lead3_t1"] >= 0.0)

    tr_base = _sim_s2(env, sc_base, fnl_base, use_be=True, dyn_30d_split=False)
    st_b_is = cm.north_star_metrics(tr_base, dates, cm.TUNE_START, cm.TUNE_END)
    assert st_b_is["n_trades"] == 22 and st_b_is["mfe60_ge40_pct"] == 45.45, f"S2 Mod2 parity fail: {st_b_is}"

    specs = [
        ("S2_V21_BASE", "S2 V2.1锁定基准", sc_base, fnl_base, True, False, True),
        ("S2_LEARN_INST_FLOOR_ALL", "学主升浪: 全情境强加三层机构先导>=0硬底线", sc_base, fnl_inst, True, False, False),
        ("S2_LEARN_US_MAPPING", "学主升浪: 叠加美股映射(bkt60>=10%+6/<0-6, scis60>=10%+4)", (sc_base + us_delta).astype(np.int16), fnl_base, True, False, False),
        ("S2_LEARN_NO_BE", "学买点效率: 移除+17%保本线(BE_17->OFF)", sc_base, fnl_base, False, False, False),
        ("S2_LEARN_30D_SPLIT", "动态30日分流: 第30日未达+40%提前退场释放槽位", sc_base, fnl_base, True, True, False),
        ("S2_LEARN_POL_BOOST", "学政策大模型: 硬救市5日或S1_EOD>=60加+6", (sc_base + pol_delta).astype(np.int16), fnl_base, True, False, False),
    ]

    rows = []
    single_is = {}
    for vid, desc, sc_m, fnl_m, u_be, d30, is_b in specs:
        tr_v = tr_base if is_b else _sim_s2(env, sc_m, fnl_m, use_be=u_be, dyn_30d_split=d30)
        row = cm.make_comparison_row({
            "strategy": "S2_轮动", "variant_id": vid, "description": desc, "is_v21_baseline": is_b,
        }, tr_v, dates)
        rows.append(row)
        if not is_b:
            single_is[vid] = row

    def _wins_21_24(r: dict) -> bool:
        if (r["is_21_24_n_trades"] or 0) < 18:
            return False
        if (r["is_21_24_flop20_lt5_pct"] or 99) > st_b_is["flop20_lt5_pct"] + 7.5 and (r["is_21_24_mfe60_ge40_pct"] or 0) <= st_b_is["mfe60_ge40_pct"]:
            return False
        # Strictly improves true-dragon hit rate OR keeps >= base hit rate with higher annual dragons / velocity & <= flop+2pp
        if (r["is_21_24_mfe60_ge40_pct"] or 0) > st_b_is["mfe60_ge40_pct"] + 0.5:
            return True
        if (r["is_21_24_mfe60_ge40_pct"] or 0) >= st_b_is["mfe60_ge40_pct"] and (
            (r["is_21_24_annual_dragons_60d40"] or 0) > st_b_is["annual_dragons_60d40"]
            or (r["is_21_24_mean_mfe60_pct"] or 0) > st_b_is["mean_mfe60_pct"] + 1.0
        ) and (r["is_21_24_flop20_lt5_pct"] or 99) <= st_b_is["flop20_lt5_pct"] + 2.0:
            return True
        return False

    win_inst = _wins_21_24(single_is["S2_LEARN_INST_FLOOR_ALL"])
    win_us = _wins_21_24(single_is["S2_LEARN_US_MAPPING"])
    win_nobe = _wins_21_24(single_is["S2_LEARN_NO_BE"])
    win_d30 = _wins_21_24(single_is["S2_LEARN_30D_SPLIT"])
    win_pol = _wins_21_24(single_is["S2_LEARN_POL_BOOST"])
    winners_list = [k for k, ok in [("INST_FLOOR_ALL", win_inst), ("US_MAPPING", win_us), ("NO_BE", win_nobe), ("30D_SPLIT", win_d30), ("POL_BOOST", win_pol)] if ok]

    sc_c = sc_base.copy()
    if win_us:
        sc_c = (sc_c + us_delta).astype(np.int16)
    if win_pol:
        sc_c = (sc_c + pol_delta).astype(np.int16)
    fnl_c = fnl_inst if win_inst else fnl_base
    tr_combo = _sim_s2(env, sc_c, fnl_c, use_be=(not win_nobe), dyn_30d_split=win_d30)
    combo_desc = f"21-24严格优胜组合({'+'.join(winners_list) if winners_list else 'NONE->维持V2.1基准'})"
    rows.append(cm.make_comparison_row({
        "strategy": "S2_轮动", "variant_id": "S2_LEARN_COMBO", "description": combo_desc, "is_v21_baseline": False,
    }, tr_combo, dates))

    if best_sig_out is not None:
        _export_s2_signals(env, sc_c, sA_base, sB_base, fnl_c, best_sig_out)

    del sc_base, sA_base, sB_base, fnl_base, fnl_inst, us_delta, pol_delta, sc_c, fnl_c
    c21.close_s2_v21_env(env)
    gc.collect()
    out_json.write_text(json.dumps({
        "rows": rows, "combo_winners_21_24": winners_list,
        "combo_cfg": {"use_be": not win_nobe, "dyn_30d_split": win_d30},
        "rss_mb": cm.rss_mb(), "elapsed_sec": round(time.time() - t0, 1),
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    best_p = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    run_s2_mod2(Path(sys.argv[1]), best_p)
