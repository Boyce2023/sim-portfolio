#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_part2_s2.py
S2 (Sub-Sector Rotation V2.1) memory-lean worker for Module 1 (Top-20 attribution),
Module 2 (Inst20/Inst50 holding gap & missed-rocket autopsy), and
Module 3 (2021-2024 locked ranking/re-weighting optimization + 2025-2026 zero-peek blind test).
Streams one rule/variant at a time so Peak RSS stays well below 1.8 GB.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
for _p in (str(THIS_DIR), str(THIS_DIR.parent / "s2_rotation_card_v21"), str(THIS_DIR.parent / "s2_rotation_card")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _part2_common as cm  # noqa: E402
import s2_v2_engine as s2e  # noqa: E402
import s2_v21_cache as c21  # noqa: E402
import s2_v21_engine as e21  # noqa: E402

S2_EXTRA_FULL = cm.S2_V2_DIR / "_cache_v2_extra"


def _collect_s2_top20_obs(
    env: dict,
    sc: np.ndarray,
    tie: np.ndarray,
    sA_f: np.ndarray,
    sB_f: np.ndarray,
    pool_mask: np.ndarray,
    ts_list: list[int],
    fh_mm: np.ndarray,
    tier_step: int = 0,
    rerank_mat: np.ndarray | None = None,
    include_rules: bool = True,
) -> pd.DataFrame:
    T = env["T"]
    rows: list[dict] = []
    pairs: list[tuple[int, int]] = []
    for ts in ts_list:
        ent_t = ts + 1
        if ent_t >= T:
            continue
        c_idx = np.flatnonzero(pool_mask[ts] & env["buy_d"][ent_t] & np.isfinite(env["ao"][ent_t]) & (env["ao"][ent_t] > 0))
        if len(c_idx) == 0:
            continue
        sv, tv = sc[ts, c_idx], tie[ts, c_idx]
        if tier_step > 0 and rerank_mat is not None:
            ord_i = np.lexsort((-tv, -rerank_mat[ts, c_idx], -(sv // tier_step)))[:20]
        else:
            ord_i = np.lexsort((-tv, -sv))[:20]
        js = c_idx[ord_i]
        mfe_d = cm.compute_forward_mfe_vx(
            ent_t, ts, js, env["ht"], env["ao"], env["ah"], env["ac"], env["amt_y"], env["a20"], T, horizons=(30, 60)
        )
        sig_ds = str(env["dates"][ts])
        for k_i, j in enumerate(js):
            m30 = float(mfe_d["mfe30"][k_i])
            m60 = float(mfe_d["mfe60"][k_i])
            vx60 = float(mfe_d["vx60"][k_i])
            i3v = float(env["sw2_inst_lead3_t1"][ts, j])
            pairs.append((ts, int(j)))
            rows.append({
                "signal_date": sig_ds, "j": int(j), "ticker": str(env["tickers"][j]),
                "rank": k_i + 1, "score": int(sc[ts, j]), "tie": float(tie[ts, j]),
                "mfe30": round(m30, 3), "mfe60": round(m60, 3), "vol_x_60": round(vx60, 3),
                "td60": int(m60 >= 40.0 and vx60 >= 2.0),
                "amt20_yi": float(env["a20"][ts, j]),
                "fh_cnt": float(fh_mm[ts, j]) if np.isfinite(fh_mm[ts, j]) else 0.0,
                "sw2_inst_lead3_t1": i3v if np.isfinite(i3v) else np.nan,
                "pos180": float(env["pos180"][ts, j]) if np.isfinite(env["pos180"][ts, j]) else np.nan,
            })
    if include_rules and pairs:
        bds = e21.point_breakdowns_v21(env, pairs, sA_f, sB_f)
        for r, bd in zip(rows, bds):
            r.update(bd)
    return pd.DataFrame(rows)


def simulate_s2_custom(
    env: dict,
    sc: np.ndarray,
    tie: np.ndarray,
    funnel: np.ndarray,
    pit_names: dict,
    d_lo: str = cm.TUNE_START,
    d_hi: str | None = None,
    thr: int = e21.ENTRY_THRESHOLD,
    tier_step: int = 0,
    rerank_mat: np.ndarray | None = None,
) -> pd.DataFrame:
    """Bit-exact S2 V2.1 simulator with optional tiered re-ranking & custom tie matrix."""
    dates, T = env["dates"], env["T"]
    i_lo = max(0, int(np.searchsorted(dates, d_lo, side="left")))
    i_hi = min(T - 1, (int(np.searchsorted(dates, d_hi, side="right")) - 1) if d_hi is not None else (T - 1))

    env_allow = env[e21.BEAR_GATE_NAME] & env["rebound_ok"]
    ao, ac, ah, pac, ht = env["ao"], env["ac"], env["ah"], env["pac"], env["ht"]
    ma20, ma20_sl5 = env["ma20"], env["ma20_sl5"]
    buy_d, sell_d, gov = env["buy_d"], env["sell_d"], env["gov"]
    r1, r20, amt_y, a20 = env["r1"], env["r20"], env["amt_y"], env["a20"]
    cost_buy, cost_sell = s2e.cost_pair(30)

    cash, pos, last_exit = 1.0, None, -99
    trades: list[dict] = []

    def _rec_trade(p: dict, ex_t: int, ex_px: float, proc: float, rsn: str) -> None:
        ts, j = p["sig_t"], p["j"]
        sig_ds = str(dates[ts])
        c6 = str(env["codes"][j])
        nm = cm.lookup_pit_name(c6, sig_ds, pit_names, str(env["tickers"][j]))
        mfe_d = cm.compute_forward_mfe_vx(p["ent_t"], ts, np.array([j]), ht, ao, ah, ac, amt_y, a20, T, horizons=(20, 30, 40, 60))
        trades.append({
            "sig_t": int(ts), "j": int(j), "ticker": str(env["tickers"][j]), "code": c6, "name": nm,
            "sw1": env["sw1_names"][int(env["sw1"][ts, j])], "sw2": env["sw2_names"][int(env["sw2"][ts, j])],
            "signal_date": sig_ds, "entry_date": str(dates[p["ent_t"]]), "exit_date": str(dates[ex_t]),
            "year": int(sig_ds[:4]), "hold_days": int(ex_t - p["ent_t"]),
            "pick_rank": int(p["rank"]), "score": int(p["sc"]), "exit_reason": rsn,
            "entry_adj_px": float(p["px_in"]), "exit_adj_px": float(ex_px),
            "ret": float(proc / p["cb"] - 1.0), "ret_pct": round((proc / p["cb"] - 1.0) * 100.0, 2),
            "mfe_h_20": round(float(mfe_d["mfe20"][0]), 2), "mfe_h_30": round(float(mfe_d["mfe30"][0]), 2),
            "mfe_h_40": round(float(mfe_d["mfe40"][0]), 2), "mfe_h_60": round(float(mfe_d["mfe60"][0]), 2),
            "vol_x_40": round(float(mfe_d["vx40"][0]), 2), "vol_x_60": round(float(mfe_d["vx60"][0]), 2),
        })

    for t in range(max(1, i_lo + 1), i_hi + 1):
        if pos is not None and pos["pending"]:
            j = pos["j"]
            if ht[t, j] and sell_d[t, j] and np.isfinite(ao[t, j]) and ao[t, j] > 0:
                ex_px = float(ao[t, j])
                proc = pos["sh"] * ex_px * (1.0 - cost_sell)
                _rec_trade(pos, t, ex_px, proc, pos["reason"])
                cash = proc; pos = None; last_exit = t

        if pos is None and (t - last_exit >= 1):
            ts = t - 1
            if bool(env_allow[ts]):
                c_idx = np.flatnonzero(funnel[ts] & buy_d[t] & np.isfinite(ao[t]) & (ao[t] > 0))
                if len(c_idx) > 0:
                    sv, tv = sc[ts, c_idx], tie[ts, c_idx]
                    if tier_step > 0 and rerank_mat is not None:
                        ord_i = np.lexsort((-tv, -rerank_mat[ts, c_idx], -(sv // tier_step)))
                    else:
                        ord_i = np.lexsort((-tv, -sv))
                    for rk_i, ii in enumerate(ord_i[:min(len(ord_i), e21.DEFER_TOP_N)], start=1):
                        if int(sv[ii]) < thr:
                            break
                        jc = int(c_idx[ii])
                        if ht[t, jc] and pac[t, jc] > 0:
                            gap = float(ao[t, jc] / pac[t, jc] - 1.0)
                            r20v = float(r20[ts, jc]) if np.isfinite(r20[ts, jc]) else 0.0
                            if gap > 0.08 or (r20v > 0.0 and gap > 0.05):
                                continue
                            px = float(ao[t, jc]); cb = cash; sh = (cb / (1.0 + cost_buy)) / px; cash = 0.0
                            ent_b = bool(np.isfinite(ma20[ts, jc]) and ac[ts, jc] < ma20[ts, jc])
                            pos = {
                                "j": jc, "sig_t": ts, "ent_t": t, "px_in": px, "cb": cb, "sh": sh,
                                "last_ac": px, "peak_ret": 0.0, "pending": False, "reason": "",
                                "recl": not ent_b, "sc": int(sv[ii]), "rank": rk_i,
                            }
                            break

        if pos is not None:
            j = pos["j"]
            cur_ac = float(ac[t, j]) if (ht[t, j] and np.isfinite(ac[t, j]) and ac[t, j] > 0) else pos["last_ac"]
            pos["last_ac"] = cur_ac
            cur_ret = cur_ac / pos["px_in"] - 1.0
            pos["peak_ret"] = max(pos["peak_ret"], cur_ret)
            if np.isfinite(ma20[t, j]) and cur_ac >= float(ma20[t, j]):
                pos["recl"] = True
            if not pos["pending"]:
                held = t - pos["ent_t"] + 1
                trig, rsn = False, ""
                if bool(gov[t, j]):
                    trig, rsn = True, "EXIT_GOV_VETO"
                elif pos["peak_ret"] >= e21.BREAKEVEN_PEAK_RET and cur_ret <= e21.BREAKEVEN_BUF_RET:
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
                    elif held >= e21.MAX_HOLD_DAYS:
                        trig, rsn = True, f"EXIT_MAX_{e21.MAX_HOLD_DAYS}D"
                if trig:
                    pos["pending"] = True; pos["reason"] = rsn

    if pos is not None:
        j = pos["j"]; ex_px = pos["last_ac"]
        proc = pos["sh"] * ex_px * (1.0 - cost_sell)
        _rec_trade(pos, i_hi, ex_px, proc, "HOLDING_OPEN_EOD")

    return pd.DataFrame(trades)


def _build_s2_variant_mats(env: dict, sc_base: np.ndarray, sA_f: np.ndarray, sB_f: np.ndarray, fh_mm: np.ndarray, vid: str) -> tuple[np.ndarray, np.ndarray, int, np.ndarray | None]:
    """Stream ONLY the requested S2 variant matrices on demand and drop temporaries immediately."""
    T, N = env["T"], env["N"]
    tie_base = (env["sw2_el"] + 0.1 * np.clip(np.nan_to_num(env["h_lead"], nan=0.0), -1, 2)).astype(np.float32)

    def _r4_half() -> np.ndarray:
        a = np.zeros((T, N), dtype=np.int8)
        with s2e._stream_npy(env, "br_fc_30d.npy", is_extra=True) as bfc, s2e._stream_npy(env, "f_br_cov_accel.npy") as bacc:
            a[np.isfinite(bacc) & (bacc >= 1.5)] = 2
            a[bfc >= 1] = 4
            a[bfc >= 2] = 6
        return a

    def _r7_boost() -> np.ndarray:
        hl = env["h_lead"]
        fin_h = np.isfinite(hl)
        a = np.zeros((T, N), dtype=np.int8)
        a[fin_h & (hl < 0.0)] = -4
        a[fin_h & (hl < -0.50)] = -8
        a[fin_h & (hl >= 0.30)] = 6
        a[fin_h & (hl >= 0.90)] = 10
        with s2e._stream_npy(env, "rk_wave_tier_w25.npy", is_extra=True) as rkw, s2e._stream_npy(env, "rk_20cm_elastic.npy", is_extra=True) as rk20:
            mw = rkw >= 0.90
            a[(~mw) & (rk20 >= 0.90)] += 5
            a[mw] += 7
        return a

    def _r10_nolhasa() -> np.ndarray:
        a = np.zeros((T, N), dtype=np.int8)
        a[(env["pos180"] >= 0.70) & (env["amtr20"] >= 2.2) & (env["upsh1"] >= 0.35) & (env["r1"] < 0)] = -14
        return a

    def _tie_inst_lowfh() -> np.ndarray:
        r7 = e21.compute_single_rule_v21(env, "R7_inst_theme", sA_f, sB_f)
        out = (
            env["sw2_el"] + 0.25 * np.clip(np.nan_to_num(env["h_lead"], nan=0.0), -1.0, 2.0)
            + 0.05 * r7.astype(np.float32) - 0.001 * np.clip(np.nan_to_num(fh_mm, nan=0.0), 0.0, 300.0)
        ).astype(np.float32)
        del r7
        return out

    if vid == "S2_V21_BASE":
        return sc_base, tie_base, 0, None
    if vid == "S2_OPT1_HALVE_R4_BROKER":
        r4o = e21.compute_single_rule_v21(env, "R4_broker", sA_f, sB_f)
        r4n = _r4_half()
        sc_v = (sc_base - r4o + r4n).astype(np.int16)
        del r4o, r4n
        return sc_v, tie_base, 0, None
    if vid == "S2_OPT2_BOOST_R7_INST":
        r7o = e21.compute_single_rule_v21(env, "R7_inst_theme", sA_f, sB_f)
        r7n = _r7_boost()
        sc_v = (sc_base - r7o + r7n).astype(np.int16)
        del r7o, r7n
        return sc_v, tie_base, 0, None
    if vid == "S2_OPT3_DROP_R10_LHASA":
        r10o = e21.compute_single_rule_v21(env, "R10_lhb_climax", sA_f, sB_f)
        r10n = _r10_nolhasa()
        sc_v = (sc_base - r10o + r10n).astype(np.int16)
        del r10o, r10n
        return sc_v, tie_base, 0, None
    if vid == "S2_OPT4_STRICT_PM_CROWD":
        r12o = e21.compute_single_rule_v21(env, "R12_pm_crowd", sA_f, sB_f)
        with s2e._stream_npy(env, "pm_prev4q_max.npy") as pmp4:
            r12n = np.zeros((T, N), dtype=np.int8)
            r12n[(pmp4 >= 2) | (fh_mm >= 100)] = -6
            r12n[(pmp4 >= 3) | (fh_mm >= 200)] = -12
        sc_v = (sc_base - r12o + r12n).astype(np.int16)
        del r12o, r12n
        return sc_v, tie_base, 0, None
    if vid == "S2_OPT5_RERANK_TIER4_R7_R5":
        r7 = e21.compute_single_rule_v21(env, "R7_inst_theme", sA_f, sB_f)
        r5 = e21.compute_single_rule_v21(env, "R5_fund", sA_f, sB_f)
        rr = (r7.astype(np.int16) + r5.astype(np.int16))
        del r7, r5
        return sc_base, tie_base, 4, rr
    if vid == "S2_OPT6_TIE_INST_LOWFH":
        del tie_base
        return sc_base, _tie_inst_lowfh(), 0, None
    if vid == "S2_OPT7_COMBO_2124":
        del tie_base
        sc_v = sc_base.copy()
        for rk_o, fn_n in (("R4_broker", _r4_half), ("R7_inst_theme", _r7_boost), ("R10_lhb_climax", _r10_nolhasa)):
            ro = e21.compute_single_rule_v21(env, rk_o, sA_f, sB_f)
            rn = fn_n()
            sc_v[:] = sc_v - ro + rn
            del ro, rn
        return sc_v, _tie_inst_lowfh(), 0, None
    raise ValueError(vid)


def run_s2_all(out_dir: Path) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    env = c21.load_s2_v21_env(cm.CACHE_NF_FULL, S2_EXTRA_FULL, cutoff_date=cm.CUTOFF_DATE)
    pit_names = cm.load_pit_names(cm.CUTOFF_DATE)
    T, N = env["T"], env["N"]
    d2i = {str(d): i for i, d in enumerate(env["dates"])}

    sc_base, sA_f, sB_f = e21.compute_scorecard_v21(env, require_sb_inst_floor=True, no_kpl_bonus=True, balanced_sb=True)
    fnl_base, _, _ = s2e.build_funnel(env, e21.K1_TOP, e21.K2_TOP, use_rot_gate=True)
    tie_base = (env["sw2_el"] + 0.1 * np.clip(np.nan_to_num(env["h_lead"], nan=0.0), -1, 2)).astype(np.float32)

    ac, ma20, ma60, p180, dd60, dd120, r1, r3 = env["ac"], env["ma20"], env["ma60"], env["pos180"], env["dd60"], env["dd120"], env["r1"], env["r3"]
    cand_a = (ac > ma20) & np.isfinite(p180) & (p180 >= 0.45) & (p180 <= 0.90)
    cand_b = (ma20 < ma60) & ((dd60 <= -0.20) | (dd120 <= -0.30)) & ((r1 >= 0.03) | (r3 >= 0.04)) & (env["amtr20"] >= 1.2) & (p180 < 0.65)
    stock_hard = env["elig"] & (cand_a | cand_b)

    fh_mm = np.load(cm.CACHE_NF_FULL / "fh_cnt.npy", mmap_mode="r")[env["i0"]:env["i_end"]]
    pm_mm = np.load(cm.CACHE_NF_FULL / "pm_prev4q_max.npy", mmap_mode="r")[env["i0"]:env["i_end"]]

    tr_ref = pd.read_csv(cm.S2_V21_DIR / "trades_2021_2026.csv")
    tr_sim_base = simulate_s2_custom(env, sc_base, tie_base, fnl_base, pit_names, cm.TUNE_START, None, e21.ENTRY_THRESHOLD)
    assert len(tr_sim_base) == len(tr_ref) == 31, f"S2 parity len mismatch: {len(tr_sim_base)} vs {len(tr_ref)}"
    assert list(tr_sim_base["ticker"]) == list(tr_ref["ticker"]) and list(tr_sim_base["signal_date"]) == list(tr_ref["signal_date"]), "S2 parity trade mismatch!"

    # --- MODULE 1 ---
    td_ts = [d2i[str(d)] for d in tr_sim_base["signal_date"]]
    last_t, ck_ts = -999, []
    for ts in range(T - 1):
        if bool(env[e21.BEAR_GATE_NAME][ts] & env["rebound_ok"][ts]) and fnl_base[ts].sum() >= 10 and (ts - last_t >= 20):
            ck_ts.append(ts); last_t = ts

    obs_td = _collect_s2_top20_obs(env, sc_base, tie_base, sA_f, sB_f, fnl_base, td_ts, fh_mm)
    obs_ck_fnl = _collect_s2_top20_obs(env, sc_base, tie_base, sA_f, sB_f, fnl_base, ck_ts, fh_mm)
    obs_ck_brd = _collect_s2_top20_obs(env, sc_base, tie_base, sA_f, sB_f, stock_hard, ck_ts, fh_mm)

    extra_cols = ["score", "tie", "amt20_yi", "fh_cnt", "sw2_inst_lead3_t1", "pos180"]
    m1_rows = (
        cm.summarize_top20_table(obs_td, "S2_轮动", "TRADE_DAYS_FUNNEL", e21.RULE_ORDER, extra_cols)
        + cm.summarize_top20_table(obs_ck_fnl, "S2_轮动", "CKPT_20D_FUNNEL", e21.RULE_ORDER, extra_cols)
        + cm.summarize_top20_table(obs_ck_brd, "S2_轮动", "CKPT_20D_BROAD", e21.RULE_ORDER, extra_cols)
    )
    del obs_td, obs_ck_fnl, obs_ck_brd
    gc.collect()

    # --- MODULE 2 ---
    def _classify_s2(ts: int, ent_t: int, bj: int, our_j: int) -> dict:
        if bj == our_j:
            return {"bucket": "0_CAPTURED_TOP1", "score": int(sc_base[ts, bj]), "rank_funnel": 1, "rank_broad": 1, "detail": "已捕获为本期第一顺位"}
        c_brd = np.flatnonzero(stock_hard[ts] & env["buy_d"][ent_t] & np.isfinite(env["ao"][ent_t]) & (env["ao"][ent_t] > 0))
        ord_brd = np.lexsort((-tie_base[ts, c_brd], -sc_base[ts, c_brd]))
        rk_brd = {int(c_brd[ii]): r for r, ii in enumerate(ord_brd, 1)}.get(bj, -1)

        c_fnl = np.flatnonzero(fnl_base[ts] & env["buy_d"][ent_t] & np.isfinite(env["ao"][ent_t]) & (env["ao"][ent_t] > 0))
        ord_fnl = np.lexsort((-tie_base[ts, c_fnl], -sc_base[ts, c_fnl]))
        rk_fnl = {int(c_fnl[ii]): r for r, ii in enumerate(ord_fnl, 1)}.get(bj, -1)

        sc_v = int(sc_base[ts, bj])
        buy_ok = bool(env["buy_d"][ent_t, bj])
        pac_v = float(env["pac"][ent_t, bj])
        gap_pct = (float(env["ao"][ent_t, bj]) / pac_v - 1.0) * 100.0 if pac_v > 0 else 0.0
        r20_v = float(env["r20"][ts, bj]) if np.isfinite(env["r20"][ts, bj]) else 0.0
        gap_blk = bool(gap_pct > 8.0 or (r20_v > 0.0 and gap_pct > 5.0))
        in_hard, in_fnl = bool(stock_hard[ts, bj]), bool(fnl_base[ts, bj])
        p18_v = float(p180[ts, bj]) if np.isfinite(p180[ts, bj]) else -1.0
        ab20 = bool(np.isfinite(ma20[ts, bj]) and ac[ts, bj] > ma20[ts, bj])
        sw2_nm = env["sw2_names"][int(env["sw2"][ts, bj])]
        bd_p = e21.point_breakdowns_v21(env, [(ts, bj)], sA_f, sB_f)[0]
        bd_str = f"sc={sc_v},R4={bd_p['R4_broker']:+d},R7={bd_p['R7_inst_theme']:+d},R10={bd_p['R10_lhb_climax']:+d},R11={bd_p['R11_sec_heat']:+d},R12={bd_p['R12_pm_crowd']:+d}"
        if not buy_ok:
            return {"bucket": "D_HARD_FILTER_BLOCKED", "score": sc_v, "rank_funnel": rk_fnl, "rank_broad": rk_brd, "detail": f"次日一字涨停不可买; {bd_str}"}
        if in_fnl and 1 <= rk_fnl <= 20:
            if rk_fnl <= 3 and gap_blk:
                return {"bucket": "D_HARD_FILTER_BLOCKED", "score": sc_v, "rank_funnel": rk_fnl, "rank_broad": rk_brd, "detail": f"漏斗第{rk_fnl}名但高开{gap_pct:+.1f}%触红线被跳过; {bd_str}"}
            return {"bucket": "A_IN_TOP20_RANK_OR_THR", "score": sc_v, "rank_funnel": rk_fnl, "rank_broad": rk_brd, "detail": f"漏斗第{rk_fnl}名(门槛95); {bd_str}"}
        if in_fnl and rk_fnl > 20:
            return {"bucket": "B_IN_FUNNEL_BELOW_TOP20", "score": sc_v, "rank_funnel": rk_fnl, "rank_broad": rk_brd, "detail": f"漏斗第{rk_fnl}名跌出前20; {bd_str}"}
        if in_hard and not in_fnl:
            return {"bucket": "C_SECTOR_FUNNEL_MISS", "score": sc_v, "rank_funnel": -1, "rank_broad": rk_brd, "detail": f"SW2[{sw2_nm}]未进前3或rot闸门(全池排#{rk_brd}); {bd_str}"}
        reasons = []
        if not ab20:
            reasons.append("收盘低于MA20")
        if not (0.45 <= p18_v <= 0.90):
            reasons.append(f"pos180={p18_v:.2f}越界[0.45,0.90]")
        if not reasons:
            reasons.append("未达情境A/B硬结构")
        return {"bucket": "D_HARD_FILTER_BLOCKED", "score": sc_v, "rank_funnel": -1, "rank_broad": rk_brd, "detail": f"{'且'.join(reasons)}; SW2[{sw2_nm}]; {bd_str}"}

    tr_5y = tr_sim_base[tr_sim_base["signal_date"] >= cm.FIVE_Y_START].copy().reset_index(drop=True)
    gap_df_s2 = cm.eval_inst_leader_gaps(
        tr_5y, 30, env["dates"], env["tickers"], env["codes"], env["sw1"], env["sw2"],
        env["sw1_names"], env["sw2_names"], env["elig"], fh_mm, pm_mm, env["ht"], env["sell_d"],
        env["ao"], env["ah"], env["ac"], env["amt_y"], env["a20"], pit_names, _classify_s2,
    )
    del stock_hard
    gc.collect()

    # --- MODULE 3 ---
    variants_meta = [
        ("S2_V21_BASE", "V2.1锁定基准(T95)", 95),
        ("S2_OPT1_HALVE_R4_BROKER", "减半R4券商首覆(+6/+4/+2)+21至24校准门槛", None),
        ("S2_OPT2_BOOST_R7_INST", "强化R7三层机构先手与弹性(+10/+6/+7)+21至24校准门槛", None),
        ("S2_OPT3_DROP_R10_LHASA", "取消R10拉萨席位扣分(仅留高位放量长上影)+21至24校准门槛", None),
        ("S2_OPT4_STRICT_PM_CROWD", "加严R12公募拥挤阈值(fh>=100扣6/200扣12)+21至24校准门槛", None),
        ("S2_OPT5_RERANK_TIER4_R7_R5", "纯重排(T95不变): 4分同档内按R7+R5优先排序", 95),
        ("S2_OPT6_TIE_INST_LOWFH", "纯平分抢位升级(T95不变): 强化先手+R7并轻量扣fh", 95),
        ("S2_OPT7_COMBO_2124", "组合(减半R4+强化R7+删R10拉萨+低拥挤抢位)+21至24校准门槛", None),
    ]

    ablation_rows: list[dict] = []
    for vid, vdesc, fixed_thr in variants_meta:
        sc_v, tie_v, t_step, rr_mat = _build_s2_variant_mats(env, sc_base, sA_f, sB_f, fh_mm, vid)
        if fixed_thr is not None:
            cal_thr = fixed_thr
            cal_note = f"fixed={cal_thr}"
        else:
            best_key, cal_thr, grid_info = None, 95, []
            for th_try in range(89, 103):
                tr_try = simulate_s2_custom(env, sc_v, tie_v, fnl_base, pit_names, cm.TUNE_START, cm.TUNE_END, th_try, t_step, rr_mat)
                ns_try = cm.summarize_north_star(tr_try, cm.TUNE_START, cm.TUNE_END)
                nt = ns_try["n_trades"]
                if 18 <= nt <= 26:
                    key = (ns_try["mfe60_ge40_vol2x_pct"], ns_try["med_mfe60_pct"], -abs(nt - 22))
                    grid_info.append((th_try, nt))
                    if best_key is None or key > best_key:
                        best_key = key; cal_thr = th_try
            cal_note = f"21_24_cal_T{cal_thr} from {len(grid_info)} valid grid pts"

        tr_full_v = simulate_s2_custom(env, sc_v, tie_v, fnl_base, pit_names, cm.TUNE_START, None, cal_thr, t_step, rr_mat)
        td_v = [d2i[str(d)] for d in tr_full_v["signal_date"]]
        obs_td_v = _collect_s2_top20_obs(env, sc_v, tie_v, sA_f, sB_f, fnl_base, td_v, fh_mm, t_step, rr_mat, include_rules=False)
        obs_ck_v = _collect_s2_top20_obs(env, sc_v, tie_v, sA_f, sB_f, fnl_base, ck_ts, fh_mm, t_step, rr_mat, include_rules=False)
        t20_td_sum = {r["period"]: r for r in cm.summarize_top20_table(obs_td_v, "S2", "TD", [], []) if r["record_kind"] == "RANK_SUMMARY"}
        t20_ck_sum = {r["period"]: r for r in cm.summarize_top20_table(obs_ck_v, "S2", "CK", [], []) if r["record_kind"] == "RANK_SUMMARY"}

        tr_5y_v = tr_full_v[tr_full_v["signal_date"] >= cm.FIVE_Y_START].copy().reset_index(drop=True)
        gap_v = cm.eval_inst_leader_gaps(
            tr_5y_v, 30, env["dates"], env["tickers"], env["codes"], env["sw1"], env["sw2"],
            env["sw1_names"], env["sw2_names"], env["elig"], fh_mm, pm_mm, env["ht"], env["sell_d"],
            env["ao"], env["ah"], env["ac"], env["amt_y"], env["a20"], pit_names,
            lambda ts_x, ent_x, bj_x, oj_x: {"bucket": "NA", "score": 0, "rank_funnel": -1, "rank_broad": -1, "detail": ""},
        )
        if sc_v is not sc_base:
            del sc_v
        if tie_v is not tie_base:
            del tie_v
        if rr_mat is not None:
            del rr_mat
        del obs_td_v, obs_ck_v
        gc.collect()

        for seg_nm, p_t20, d0, d1 in [
            ("IS_2021_2024", "2021_2024", cm.TUNE_START, cm.TUNE_END),
            ("OOS_2025_2026", "2025_2026", cm.BLIND_START, cm.CUTOFF_DATE),
            ("FIVE_Y_2022_2026", "2022_2026", cm.FIVE_Y_START, cm.CUTOFF_DATE),
        ]:
            ns = cm.summarize_north_star(tr_full_v, d0, d1)
            td_s = t20_td_sum.get(p_t20, {})
            ck_s = t20_ck_sum.get(p_t20, {})
            g_sub = gap_v[(gap_v["signal_date"] >= d0) & (gap_v["signal_date"] <= d1)] if not gap_v.empty else pd.DataFrame()
            ablation_rows.append({
                "strategy": "S2_轮动", "variant_id": vid, "description": vdesc,
                "thr": cal_thr, "cal_note": cal_note, "segment": seg_nm,
                **ns,
                "td_top20_rho_rank_mfe60": td_s.get("mean_rho_rank_mfe60"),
                "td_top20_rho_score_mfe60": td_s.get("mean_rho_score_mfe60"),
                "td_top5_minus_r6_20_med_mfe60_pp": td_s.get("top5_minus_r6_20_med_mfe60_pp"),
                "ck_top20_rho_rank_mfe60": ck_s.get("mean_rho_rank_mfe60"),
                "ck_top5_minus_r6_20_td60_pp": ck_s.get("top5_minus_r6_20_td60_pp"),
                "inst20_hold_med_gap_top1_pp": round(float(g_sub["inst20_hold_gap_top1_mfe_pp"].median()), 2) if len(g_sub) else None,
                "inst20_hold_med_pctile": round(float(g_sub["inst20_hold_our_mfe_pctile"].median()), 2) if len(g_sub) else None,
                "inst50_hold_med_gap_top1_pp": round(float(g_sub["inst50_hold_gap_top1_mfe_pp"].median()), 2) if len(g_sub) else None,
            })

    cm.close_mm(fh_mm); cm.close_mm(pm_mm)
    del sc_base, tie_base, fnl_base, sA_f, sB_f
    c21.close_s2_v21_env(env)
    gc.collect()

    pd.DataFrame(m1_rows).to_csv(out_dir / "s2_top20_attr.csv", index=False, encoding="utf-8-sig")
    gap_df_s2.to_csv(out_dir / "inst_leader_gap_s2.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ablation_rows).to_csv(out_dir / "s2_opt_ablation.csv", index=False, encoding="utf-8-sig")
    meta = {"rss_mb": cm.rss_mb(), "elapsed_sec": round(time.time() - t0, 1), "n_5y_trades": int(len(gap_df_s2))}
    (out_dir / "s2_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    assert meta["rss_mb"] < 1800.0, f"S2 worker RSS exceeded 1.8 GB: {meta['rss_mb']}"
    print(f"[S2 Worker] Done in {meta['elapsed_sec']}s RSS={meta['rss_mb']} MB")


if __name__ == "__main__":
    run_s2_all(Path(sys.argv[1]))
