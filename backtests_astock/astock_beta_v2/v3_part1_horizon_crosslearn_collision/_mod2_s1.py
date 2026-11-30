#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Module 2 Worker for S1 (政策): Cross-Learning Ablation strictly locked on 2021-2024 -> blind 2025-2026.
Tests:
  - S1_V21_BASE
  - S1_LEARN_NO_PM_PEN (remove heavy mutual-fund penalty fh>120: -6 -> 0)
  - S1_LEARN_POL_2RULE (add minimal 2-rule Policy LLM: +8 hard action 5d, +6 S1_EOD>=60)
  - S1_LEARN_UPGRADE_TO_S3 (at day 15-20, peak>=25% & close>=MA20 & slope>0 -> extend to S3 trend exit up to 60d)
  - S1_LEARN_UPGRADE_TO_S3_GRET25 (sensitivity check using close ret>=25% at day 15-20)
  - S1_LEARN_COMBO (strictly combines 2021-2024 winners only)
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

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
for _p in (
    str(V2_ROOT / "s1_policy_card_v21"), str(V2_ROOT / "s1_policy_card"),
    str(SIM / "backtests_astock/astock_beta_v1/s1_policy_card"), str(COMMON_DIR),
    str(SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot_nofin"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import nofin_cache_builder as ncb  # noqa: E402
import s1_card_data as scd  # noqa: E402
import run_s1_scorecard_v2 as s1v2  # noqa: E402
import s1_v21_exits as s1x  # noqa: E402


def _score_s1_day(env: scd.S1CardEnv, pos180_mm: np.ndarray, t: int, pol_day_pts: int, no_pm_pen: bool) -> list[dict]:
    cands, _ = s1v2.score_day_candidates_v2(env, pos180_mm, t, allow_bj=False)
    if not cands:
        return []
    fh = np.asarray(env.mm["fund_cnt"][t], dtype=np.float64)
    pm_m4 = np.asarray(env.mm["pm_max4q"][t], dtype=np.float64)
    dd120 = np.asarray(env.mm["dd120"][t], dtype=np.float64)
    out = []
    for c in cands:
        j = int(c["j"])
        delta = pol_day_pts
        if no_pm_pen:
            is_wash_lo = (fh[j] <= 50 and pm_m4[j] <= 4 and np.isfinite(dd120[j]) and dd120[j] <= -0.30) or (fh[j] <= 80 and np.isfinite(dd120[j]) and dd120[j] <= -0.30)
            if (not is_wash_lo) and fh[j] > 120:
                delta += 6
        if delta != 0:
            nc = dict(c)
            nc["score"] = int(c["score"]) + delta
            tk = c["tie_key"]
            nc["tie_key"] = (nc["score"], tk[1], tk[2], tk[3], tk[4])
            out.append(nc)
        else:
            out.append(c)
    if no_pm_pen:
        out.sort(key=lambda x: x["tie_key"], reverse=True)
    return out


def _run_s1_trade_ext(env: scd.S1CardEnv, t_cur: int, cand: dict, ent_px: float, t_end: int, cost_buy: float, cost_sell: float, upgrade_mode: str) -> tuple:
    """Run S1 trade with optional day 15-20 S3 trend upgrade up to 60d."""
    base_fn = s1x.make_exit_fn("X0_V2_BASE", scale=1.0)
    if upgrade_mode == "none":
        return s1x.run_single_trade(env, t_cur, cand, ent_px, t_end, cost_buy, cost_sell, base_fn, max_hold=20)

    best_j = cand["j"]
    ent_t = t_cur + 1
    cl_ent = float(env.mm["adj_c_ff"][ent_t, best_j])
    prev_val = cl_ent
    peak_c = max(ent_px, cl_ent)
    hi_0 = float(env.mm["adj_high"][ent_t, best_j])
    peak_h = max(ent_px, hi_0 if np.isfinite(hi_0) else cl_ent)
    j_last = int(env.last_idx[best_j]) if env.last_idx[best_j] >= 0 else t_end
    state = {"below_ma5_streak": 0, "below_ma10_streak": 0, "max_hold": 20, "extended": False}
    cur = ent_t
    ex_t, reason = None, None
    daily_rets = [(ent_t, (cl_ent / ent_px) * (1.0 - cost_buy) - 1.0)]

    limit_t = min(ent_t + state["max_hold"], t_end, j_last)
    while cur < limit_t:
        hd = cur - ent_t
        cur_c = float(env.mm["adj_c_ff"][cur, best_j])
        cur_h = float(env.mm["adj_high"][cur, best_j])
        if not np.isfinite(cur_h):
            cur_h = cur_c
        peak_c = max(peak_c, cur_c)
        peak_h = max(peak_h, cur_h)
        g_ret = cur_c / ent_px - 1.0
        peak_gc = peak_c / ent_px - 1.0
        peak_gh = peak_h / ent_px - 1.0
        dd_c = cur_c / peak_c - 1.0
        dd_h = cur_c / peak_h - 1.0
        r1_c = float(env.mm["ret_1d"][cur, best_j])
        m5 = float(env.mm["ma5"][cur, best_j])
        m10 = float(env.mm["ma10"][cur, best_j])
        m20 = float(env.mm["ma20"][cur, best_j])
        m20_slp = float(env.mm["ma20_slope_5d"][cur, best_j])
        s2_c = int(env.mm["sw_l2"][cur, best_j])
        xs = float(env.mm["xq_surge_5v60"][cur, best_j])
        x5 = int(env.mm["xq_cnt_5d"][cur, best_j])
        g1 = float(env.mm["gb_surge_1v60"][cur, best_j])
        ge = float(env.mm["gb_euph_ratio_5d"][cur, best_j])
        aspk_c = float(env.mm["amt_spk"][cur, best_j])
        ush_c = float(env.mm["upper_shadow_pct"][cur, best_j])
        rp_c = float(env.mm["sw2_ret_pct_t1"][cur, s2_c])

        trig = None
        if env.is_gov_blocked(cur, best_j, 0):
            trig = "NOFIN_GOV_EXIT"
        else:
            if (not state["extended"]) and (14 <= hd <= 19):
                surge_ok = (peak_gh >= 0.25) if upgrade_mode == "peak25" else (g_ret >= 0.25)
                if surge_ok and np.isfinite(m20) and cur_c >= m20 and np.isfinite(m20_slp) and m20_slp > 0:
                    state["extended"] = True
                    state["max_hold"] = 60
                    limit_t = min(ent_t + 60, t_end, j_last)

            if state["extended"]:
                if hd >= 1 and peak_gh >= 0.15 and g_ret <= 0.0:
                    trig = "BREAKEVEN_GUARD_S3"
                elif np.isfinite(m20) and np.isfinite(m20_slp) and cur_c < m20 and m20_slp < 0.0:
                    trig = "MA20_SLOPE_NEG_S3"
                elif peak_gc >= 0.40 and (
                    (xs >= 2.5 and x5 >= 3)
                    or (np.isfinite(aspk_c) and aspk_c >= 2.5 and np.isfinite(ush_c) and ush_c >= 0.04 and r1_c < 0.0)
                ):
                    trig = "CLIMAX_CIRCUIT_S3"
            else:
                trig = base_fn(
                    hd=hd, cur_c=cur_c, g_ret=g_ret, peak_gc=peak_gc, peak_gh=peak_gh, dd_c=dd_c, dd_h=dd_h,
                    r1_c=r1_c, m5=m5, m10=m10, m20_slp=m20_slp,
                    xs=xs, x5=x5, g1=g1, ge=ge, aspk_c=aspk_c, ush_c=ush_c, rp_c=rp_c, state=state,
                )

        if trig is not None:
            et = cur + 1
            while et < min(t_end, j_last) and not bool(env.mm["sellable_open"][et, best_j]):
                cx = float(env.mm["adj_c_ff"][et, best_j])
                daily_rets.append((et, cx / prev_val - 1.0))
                prev_val = cx
                et += 1
            ex_t = min(et, t_end)
            ex_px = float(env.mm["adj_open"][ex_t, best_j]) if bool(env.mm["sellable_open"][ex_t, best_j]) else float(env.mm["adj_c_ff"][ex_t, best_j])
            daily_rets.append((ex_t, (ex_px / prev_val) * (1.0 - cost_sell) - 1.0))
            reason = trig
            break
        nxt = cur + 1
        if nxt < limit_t:
            cn = float(env.mm["adj_c_ff"][nxt, best_j])
            daily_rets.append((nxt, cn / prev_val - 1.0))
            prev_val = cn
        cur = nxt

    if ex_t is None:
        et = limit_t
        while et < min(t_end, j_last) and not bool(env.mm["sellable_open"][et, best_j]):
            cx = float(env.mm["adj_c_ff"][et, best_j])
            daily_rets.append((et, cx / prev_val - 1.0))
            prev_val = cx
            et += 1
        ex_t = min(et, t_end)
        ex_px = float(env.mm["adj_open"][ex_t, best_j]) if bool(env.mm["sellable_open"][ex_t, best_j]) else float(env.mm["adj_c_ff"][ex_t, best_j])
        daily_rets.append((ex_t, (ex_px / prev_val) * (1.0 - cost_sell) - 1.0))
        reason = "EXIT_S3_MAX_60D" if state["extended"] else "EXIT_PRY_20D_WIN"

    net_r = (ex_px / ent_px) * (1.0 - cost_buy) * (1.0 - cost_sell) - 1.0
    return ex_t, ex_px, net_r, reason, peak_gc, peak_gh, daily_rets


def run_s1_mod2(out_json: Path, best_sig_out: Path | None = None) -> None:
    t0 = time.time()
    pos_p = s1v2.ensure_pos180_cache(s1v2.BASE_CACHE_DIR, s1v2.EXTRA_CACHE_DIR, V2_ROOT / "s1_policy_card_v21/_cache_v21_extra")
    env = scd.S1CardEnv(s1v2.BASE_CACHE_DIR, s1v2.EXTRA_CACHE_DIR)
    pos_mm = np.load(pos_p, mmap_mode="r")
    dates = env.dates_ev
    pol_d = cm.load_w1b_pol_boost(dates, cm.CUTOFF_DATE)
    pol_pts_vec = np.where(pol_d["hard_action_5d"], 8, 0) + np.where(pol_d["s1_eod_ge60"], 6, 0)

    t_start = int(np.searchsorted(dates, cm.TUNE_START, side="left"))
    t_end = int(np.searchsorted(dates, cm.CUTOFF_DATE, side="right")) - 1
    sched = env.macro["sched_valve"]
    active_tcs = [tc for tc in range(t_start, t_end) if sched[tc] != 0 and env.macro["w1_exempt"][tc] > 0]
    c_buy, c_sell = s1v2.cost_pair(30)

    def _run_cfg(no_pm_pen: bool = False, use_pol_2rule: bool = False, upgrade_mode: str = "none") -> tuple[pd.DataFrame, dict]:
        dc = {}
        for tc in active_tcs:
            ppts = int(pol_pts_vec[tc]) if use_pol_2rule else 0
            cs = _score_s1_day(env, pos_mm, tc, ppts, no_pm_pen)
            pass_cands = [c for c in cs if c["score"] >= s1v2.ENTRY_THRESHOLD]
            if pass_cands:
                dc[tc] = pass_cands
        trades = []
        t_cur = t_start
        last_sig = -999
        while t_cur < t_end:
            if t_cur not in dc or (t_cur - last_sig < 8):
                t_cur += 1
                continue
            passing = dc[t_cur]
            ent_t = t_cur + 1
            picked = None
            for cand in passing[:3]:
                j = cand["j"]
                if not bool(env.mm["buyable_open"][t_cur, j]):
                    continue
                ao_e = float(env.mm["adj_open"][ent_t, j])
                ac_t = float(env.mm["adj_c_ff"][t_cur, j])
                if not (np.isfinite(ao_e) and ao_e > 0 and np.isfinite(ac_t) and ac_t > 0):
                    continue
                gap = ao_e / ac_t - 1.0
                if gap > 0.08 or (cand["r20"] > 0.0 and gap > 0.05):
                    continue
                picked = (cand, ao_e)
                break
            if picked is None:
                t_cur += 1
                continue
            cand, ent_px = picked
            ex_t, ex_px, net_r, reason, _, pk_gh, _ = _run_s1_trade_ext(
                env, t_cur, cand, ent_px, t_end, c_buy, c_sell, upgrade_mode
            )
            trades.append({
                "ticker": str(env.tickers[cand["j"]]),
                "signal_date": str(dates[t_cur]),
                "entry_date": str(dates[ent_t]),
                "exit_date": str(dates[ex_t]),
                "hold_days": int(ex_t - ent_t),
                "entry_adj_px": float(ent_px),
                "exit_adj_px": float(ex_px),
                "ret_pct": round(float(net_r) * 100.0, 2),
                "peak_held_pct": round(float(pk_gh) * 100.0, 2),
                "exit_reason": reason,
            })
            last_sig = t_cur
            t_cur = (ex_t - 1) if (ex_t - 1 > t_cur) else (t_cur + 1)
        tr_df = cm.attach_mfe_from_cache(pd.DataFrame(trades))
        return tr_df, dc

    tr_base, _ = _run_cfg()
    st_b_is = cm.north_star_metrics(tr_base, dates, cm.TUNE_START, cm.TUNE_END)
    assert st_b_is["n_trades"] == 9 and st_b_is["mfe60_ge40_pct"] == 44.44, f"S1 Mod2 parity fail: {st_b_is}"

    specs = [
        ("S1_V21_BASE", "S1 V2.1锁定基准", False, False, "none", True),
        ("S1_LEARN_NO_PM_PEN", "学轮动/极性: 移除公募重仓-6扣分(fh>120->0)", True, False, "none", False),
        ("S1_LEARN_POL_2RULE", "学政策大模型: +8硬救市5日 +6 S1_EOD>=60", False, True, "none", False),
        ("S1_LEARN_UPGRADE_TO_S3", "学主升浪: 第15-20日峰值>=25%且MA20多头转S3趋势卖点至60日", False, False, "peak25", False),
        ("S1_LEARN_UPGRADE_TO_S3_GRET25", "学主升浪(对照): 第15-20日收盘浮盈>=25%且MA20多头转S3至60日", False, False, "gret25", False),
    ]

    rows = []
    single_is = {}
    for vid, desc, npp, p2r, upg, is_b in specs:
        tr_v, _ = (tr_base, {}) if is_b else _run_cfg(npp, p2r, upg)
        row = cm.make_comparison_row({
            "strategy": "S1_政策", "variant_id": vid, "description": desc, "is_v21_baseline": is_b,
        }, tr_v, dates)
        rows.append(row)
        if not is_b:
            single_is[vid] = row

    # Strict 2021-2024 winner selection (NEVER peeks 2025-2026)
    def _wins_21_24(r: dict) -> bool:
        if (r["is_21_24_n_trades"] or 0) < 8:
            return False
        if (r["is_21_24_flop20_lt5_pct"] or 99) > st_b_is["flop20_lt5_pct"] + 2.0:
            return False
        return (
            (r["is_21_24_mfe60_ge40_pct"] or 0) > st_b_is["mfe60_ge40_pct"]
            or (
                (r["is_21_24_mfe60_ge40_pct"] or 0) == st_b_is["mfe60_ge40_pct"]
                and (
                    (r["is_21_24_mfe60_ge40_vol2x_pct"] or 0) > st_b_is["mfe60_ge40_vol2x_pct"]
                    or (r["is_21_24_mean_mfe60_pct"] or 0) > st_b_is["mean_mfe60_pct"] + 1.0
                )
            )
        )

    win_npp = _wins_21_24(single_is["S1_LEARN_NO_PM_PEN"])
    win_p2r = _wins_21_24(single_is["S1_LEARN_POL_2RULE"])
    win_upg = _wins_21_24(single_is["S1_LEARN_UPGRADE_TO_S3"])
    winners_list = [k for k, ok in [("NO_PM_PEN", win_npp), ("POL_2RULE", win_p2r), ("UPGRADE_TO_S3", win_upg)] if ok]
    upg_mode = "peak25" if win_upg else "none"
    tr_combo, dc_combo = _run_cfg(win_npp, win_p2r, upg_mode)
    combo_desc = f"21-24严格优胜组合({'+'.join(winners_list) if winners_list else 'NONE->维持V2.1基准'})"
    rows.append(cm.make_comparison_row({
        "strategy": "S1_政策", "variant_id": "S1_LEARN_COMBO", "description": combo_desc, "is_v21_baseline": False,
    }, tr_combo, dates))

    if best_sig_out is not None:
        sigs_out = {
            str(dates[tc]): [{
                "ticker": str(env.tickers[c["j"]]),
                "score": int(c["score"]), "champ_pts": int(c["champ_pts"]), "r20": float(c["r20"]),
            } for c in cs[:5]]
            for tc, cs in dc_combo.items()
        }
        best_sig_out.parent.mkdir(parents=True, exist_ok=True)
        best_sig_out.write_text(json.dumps({"sigs_by_date": sigs_out}, ensure_ascii=False), encoding="utf-8")

    ncb._close_mm(pos_mm)
    env.close()
    out_json.write_text(json.dumps({
        "rows": rows, "combo_winners_21_24": winners_list,
        "combo_cfg": {"no_pm_pen": win_npp, "pol_2rule": win_p2r, "upgrade_mode": upg_mode},
        "rss_mb": cm.rss_mb(), "elapsed_sec": round(time.time() - t0, 1),
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    best_p = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    run_s1_mod2(Path(sys.argv[1]), best_p)
