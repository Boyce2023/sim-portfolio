#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Core causal 10:30 zero-miss overflow simulator, deadzone portrait, and 4-gate verifier for W3."""
from __future__ import annotations

import sys
import numpy as np
import pandas as pd

from _q3_sim_lib import Q3Env, NF_DIR, TRD_DAYS_YEAR
from _q3_sim_engine import eval_d15_windows

assert "yfinance" not in sys.modules, "D12 VIOLATION"

C_BUY = 0.0015
C_SELL = 0.0015


class W3Env(Q3Env):
    """Extends Q3Env with RD049 PIT states, 2D traffic lights, and limit-up flags."""

    def __init__(self):
        super().__init__()
        import _rd049_common as cm49

        nf_d2i = {d: i for i, d in enumerate(self.dates_nf)}
        nf_idx = np.array([nf_d2i[d] for d in self.cal], dtype=np.int32)
        self.zt_flag = np.array(np.load(NF_DIR / "zt_flag.npy", mmap_mode="r")[nf_idx], dtype=bool)

        reg49 = pd.read_parquet(
            "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/"
            "rd049_traffic_light_granular_20261126/_cache/rd049_daily_regime_pit.parquet"
        )
        reg49["trade_date"] = pd.to_datetime(reg49["trade_date"]).dt.strftime("%Y-%m-%d")
        reg49_2d = cm49.build_2d_states(reg49)
        new_cols = ["trade_date"] + [c for c in reg49_2d.columns if c not in self.df.columns and c != "trade_date"]
        self.panel = self.df.merge(
            reg49_2d[new_cols].drop_duplicates("trade_date"),
            left_on="date", right_on="trade_date", how="left",
        )


def build_deadzone_catalog(env: W3Env) -> list[tuple[str, str, str, np.ndarray]]:
    """Return ordered list of (id, category_cn, rule_desc, bool_mask) strictly PIT T-1/09:25."""
    m = env.panel
    dsp = m["days_since_pol_sig"].to_numpy()
    mt_prev = m["mt_gate_prev"].fillna(False).to_numpy(bool)
    dd_prev = m["v22_dd_prev"].to_numpy(float)
    hs20 = m["hs_r20_t1"].to_numpy(float)

    return [
        ("01a_Pol_T1_2", "1.政策底首日及头两天", "days_since_pol_sig in [1,2]", (dsp >= 1) & (dsp <= 2)),
        ("01b_Pol_Win10", "1b.政策底后10日窗", "days_since_pol_sig in [1,10]", (dsp >= 1) & (dsp <= 10)),
        ("02_Pol_W2_7_11", "2.政策底第2周减速期", "days_since_pol_sig in [7,11]", (dsp >= 7) & (dsp <= 11)),
        ("03_20cm_Fuse16", "3.20cm熔断窗口", "mkt20_zt_cnt_t1 >= 16", (m["mkt20_zt_cnt_t1"] >= 16).to_numpy(bool)),
        ("04a_Apr_Earn", "4a.4月年报雷期", "L1_is_earn_apr == 1", (m["L1_is_earn_apr"] == 1).to_numpy(bool)),
        ("04b_Any_Earn", "4b.全财报窗口", "L1_is_earn_any == 1", (m["L1_is_earn_any"] == 1).to_numpy(bool)),
        ("04c_Jan_Earn", "4c.1月年报预告窗", "L1_is_earn_win == 1", (m["L1_is_earn_win"] == 1).to_numpy(bool)),
        ("05a_PreHol2", "5a.节前避险窗", "L1_is_pre_hol2 == 1", (m["L1_is_pre_hol2"] == 1).to_numpy(bool)),
        ("05b_MonthEnd3", "5b.月末3天窗口", "L1_is_month_end3 == 1", (m["L1_is_month_end3"] == 1).to_numpy(bool)),
        ("06a_MT_Gate", "6a.大盘站上MA60", "mt_gate_prev == True", mt_prev),
        ("06b_LargeGtSmall", "6b.大盘强于小盘", "L1_smb_20d_t1 < 0", (m["L1_smb_20d_t1"] < 0).to_numpy(bool)),
        ("06c_CSI300_20d_3p", "6c.沪深300近20日涨>3%", "hs_r20_t1 > 3.0", (hs20 > 3.0)),
        ("07a_MaxBrd_le3", "7a.冰点连板<=3", "L1_max_board_t1 <= 3", (m["L1_max_board_t1"] <= 3).to_numpy(bool)),
        ("07b_ZT_lt35", "7b.冰点涨停<35", "L1_zt_cnt_t1 < 35", (m["L1_zt_cnt_t1"] < 35).to_numpy(bool)),
        ("07c_DT_ge30", "7c.冰点跌停>=30", "L1_dt_cnt_t1 >= 30", (m["L1_dt_cnt_t1"] >= 30).to_numpy(bool)),
        ("08a_Nuke_ge25", "8a.核按钮率>=25%", "hb2_nuke_rate_t1 >= 0.25", (m["hb2_nuke_rate_t1"] >= 0.25).to_numpy(bool)),
        ("08b_Damian_ge30", "8b.断板大面率>=30%", "L1_duanban_damian_t1 >= 30", (m["L1_duanban_damian_t1"] >= 30).to_numpy(bool)),
        ("08c_ZB3d_ge40", "8c.3日炸板率>=40%", "zb_rate_3d_t1 >= 40", (m["zb_rate_3d_t1"] >= 40).to_numpy(bool)),
        ("08d_Light_L3_L4", "8d.RD049黄灯主跌L3/L4", "light_5 in {L3, L4}", m["light_5"].isin(["L3_浅黄预警", "L4_深黄主跌"]).to_numpy(bool)),
        ("09a_ZT_ge120", "9a.极度过热涨停>=120", "L1_zt_cnt_t1 >= 120", (m["L1_zt_cnt_t1"] >= 120).to_numpy(bool)),
        ("09b_Overheat", "9b.过热退潮(ZT>=120或ZB>=45%)", "ZT>=120 | ZB>=45%", ((m["L1_zt_cnt_t1"] >= 120) | (m["L1_zb_rate_t1"] >= 45)).to_numpy(bool)),
        ("10a_Streak_ge2", "10a.短线连续空仓>=2天", "v22_empty_streak_prev >= 2", (m["v22_empty_streak_prev"] >= 2).to_numpy(bool)),
        ("10b_Streak_ge3", "10b.短线连续空仓>=3天", "v22_empty_streak_prev >= 3", (m["v22_empty_streak_prev"] >= 3).to_numpy(bool)),
        ("10c_Streak_ge5", "10c.短线连续空仓>=5天", "v22_empty_streak_prev >= 5", (m["v22_empty_streak_prev"] >= 5).to_numpy(bool)),
        ("11a_V22_DD8", "11a.短线回撤<=-8%", "v22_dd_prev <= -0.08", dd_prev <= -0.08),
        ("11b_V22_DD10", "11b.短线回撤<=-10%", "v22_dd_prev <= -0.10", dd_prev <= -0.10),
        ("12_ALL_DAYS", "12.全市场兜底基线", "True (all days)", np.ones(env.T, dtype=bool)),
        ("Ex_LowAmt25", "全市场扫描:极度缩量<25%分位", "mkt_amt_pct_3y_t1 < 0.25", (m["mkt_amt_pct_3y_t1"] < 0.25).to_numpy(bool)),
        ("Ex_JanCal", "全市场扫描:1月日历", "month == 01", (m["date"].str.slice(5, 7) == "01").to_numpy(bool)),
        ("Ex_ZT_pct60_25", "全市场扫描:60日涨停低位<0.25", "L1_zt_pct60_t1 < 0.25", (m["L1_zt_pct60_t1"] < 0.25).to_numpy(bool)),
        ("Ex_0925_DT7", "全市场扫描:早盘跌停>=7", "mkt_0925_dt_cnt >= 7", (m["mkt_0925_dt_cnt"] >= 7).to_numpy(bool)),
        ("Union_DD10_HS3", "组合:短线DD10或沪深300_20d>3%", "(v22_dd<=-10%) | (hs_r20>3%)", (dd_prev <= -0.10) | (hs20 > 3.0)),
    ]


def scan_deadzone_portrait(env: W3Env, catalog: list) -> list[dict]:
    """Compute baseline empty rate, remaining empty duration, and V3 conditional returns."""
    m = env.panel
    empty = (~m["v22_held"]).to_numpy(bool)
    rem_empty = np.zeros(env.T, dtype=int)
    cur = 0
    for i in range(env.T - 1, -1, -1):
        cur = (cur + 1) if empty[i] else 0
        rem_empty[i] = cur

    rows = []
    for dz_id, cn, desc, mask in catalog:
        n_tot = int(mask.sum())
        me = mask & empty
        n_emp = int(me.sum())
        emp_rate = n_emp / max(n_tot, 1) * 100.0
        rem_mean = float(rem_empty[me].mean()) if n_emp else 0.0
        v3_stats = {}
        for vn, hcol, rcol in [
            ("POLICY", "pol_held", "pol_ret"),
            ("ROTATION", "rot_held", "rot_ret"),
            ("MAINTREND", "mt_held", "mt_ret"),
        ]:
            hm = m[hcol].to_numpy(bool) & me
            ra = m[rcol].to_numpy(float)[me]
            cum = (float(np.prod(1.0 + ra)) - 1.0) * 100.0 if n_emp else 0.0
            ann = (float(np.prod(1.0 + ra)) ** (TRD_DAYS_YEAR / n_emp) - 1.0) * 100.0 if n_emp else 0.0
            v3_stats[vn] = {
                "held_days": int(hm.sum()),
                "held_pct": round(float(hm.sum() / max(n_emp, 1) * 100.0), 1),
                "cum_pct": round(cum, 2),
                "ann_pct": round(ann, 1),
            }
        dual_hm = (m["s1_held"].to_numpy(bool) | m["mt_held"].to_numpy(bool)) & me
        ra_d = m["v3_dual_ret"].to_numpy(float)[me]
        v3_stats["DUAL_V3"] = {
            "held_days": int(dual_hm.sum()),
            "held_pct": round(float(dual_hm.sum() / max(n_emp, 1) * 100.0), 1),
            "cum_pct": round((float(np.prod(1.0 + ra_d)) - 1.0) * 100.0, 2) if n_emp else 0.0,
            "ann_pct": round((float(np.prod(1.0 + ra_d)) ** (TRD_DAYS_YEAR / n_emp) - 1.0) * 100.0, 1) if n_emp else 0.0,
        }
        rows.append({
            "id": dz_id, "category_cn": cn, "rule": desc,
            "n_days": n_tot, "n_empty_days": n_emp,
            "empty_rate_pct": round(emp_rate, 2),
            "lift_vs_base_pp": round(emp_rate - float(empty.mean() * 100.0), 2),
            "mean_rem_empty_days": round(rem_mean, 2),
            "v3": v3_stats,
        })
    return rows


def _pick_v3_cands(env: W3Env, t: int, v3_mode: str, entry_mode: str, forbid_zt_day: bool) -> dict:
    allow_mid = (entry_mode == "MIDHOLD_BOARD")

    def _valid(info: dict | None) -> dict | None:
        if info is None:
            return None
        if (not allow_mid) and (not info["is_fresh_entry"]):
            return None
        pm = info["m"]
        if not (env.buy_ok[t, pm] and np.isfinite(env.ao[t, pm]) and env.ao[t, pm] > 0 and np.isfinite(env.ac[t, pm]) and env.ac[t, pm] > 0):
            return None
        if forbid_zt_day and env.zt_flag[t, pm]:
            return None
        return info

    if v3_mode in ("POLICY", "ROTATION", "MAINTREND", "SLOT1", "COMB_A3B"):
        c = _valid(env.v3_sched[v3_mode].get(t))
        return {0: (c, 1.0)} if c is not None else {}
    if v3_mode == "DUAL_50_50":
        out = {}
        c0 = _valid(env.v3_sched["SLOT1"].get(t))
        c1 = _valid(env.v3_sched["MAINTREND"].get(t))
        if c0 is not None:
            out[0] = (c0, 0.5)
        if c1 is not None:
            out[1] = (c1, 0.5)
        return out
    if v3_mode == "DUAL_DYN_100":
        c0 = _valid(env.v3_sched["SLOT1"].get(t))
        c1 = _valid(env.v3_sched["MAINTREND"].get(t))
        if c0 is not None and c1 is not None:
            return {0: (c0, 0.5), 1: (c1, 0.5)}
        if c0 is not None:
            return {0: (c0, 1.0)}
        if c1 is not None:
            return {1: (c1, 1.0)}
        return {}
    return {}


def sim_1030_zero_miss(
    env: W3Env,
    v3_mode: str,
    trigger_mask: np.ndarray | None = None,
    entry_mode: str = "MIDHOLD_BOARD",
    buy_px_mode: str = "mid",
    preempt_px_mode: str = "mid",
    forbid_zt_day: bool = True,
    extra_buy_slip: float = 0.0,
    exit_on_mask_off: bool = False,
    use_live_dd_thresh: float | None = None,
    skip_campaigns: set | None = None,
) -> dict:
    """10:30 AM zero-miss overflow into V3 + any-day subjective sell to return 100% cash to V22."""
    T = env.T
    if trigger_mask is None:
        trigger_mask = np.ones(T, dtype=bool)
    cash = 1.0
    v22_pos = None
    v22_eq = 0.0
    v3_slots: dict[int, dict] = {}
    daily_ret = np.zeros(T, dtype=np.float64)
    v3_trades = []
    v22_taken = 0
    v22_missed = 0
    v3_held_days = 0
    eq_peak = 1.0
    prev_eod = 1.0

    for t in range(T):
        prev_eq = v22_eq if v22_pos is not None else (cash + sum(p["sh"] * p["last_ac"] for p in v3_slots.values()))
        live_dd = prev_eod / eq_peak - 1.0
        trig_today = (live_dd <= use_live_dd_thresh) if use_live_dd_thresh is not None else bool(trigger_mask[t])

        exited_v22 = False
        bought_v22 = False

        # 1. 09:25 Open: V3 natural exits, deferred preemption, or deadzone-off exits (T+1 cleared: entry_idx < t)
        for s in list(v3_slots.keys()):
            pos = v3_slots[s]
            if pos["entry_idx"] < t and (pos["pending_preempt"] or t >= pos["v3_exit_idx"] or (exit_on_mask_off and not trig_today)):
                pm = pos["m"]
                if env.sell_ok[t, pm] and np.isfinite(env.ao[t, pm]) and env.ao[t, pm] > 0:
                    proc = pos["sh"] * float(env.ao[t, pm]) * (1.0 - C_SELL)
                    cash += proc
                    rsn = "PREEMPT_DEFER" if pos["pending_preempt"] else ("V3_NATURAL_EXIT" if t >= pos["v3_exit_idx"] else "DEADZONE_OFF")
                    v3_trades.append({
                        "camp": pos["camp"], "slot": s, "strat": pos["strat"], "code6": pos["code6"], "name": pos["name"],
                        "entry_date": env.cal[pos["entry_idx"]], "exit_date": env.cal[t],
                        "hold_days": t - pos["entry_idx"], "ret": proc / pos["cb"] - 1.0, "reason": rsn,
                    })
                    del v3_slots[s]

        # 2. Overnight V22 position update & exit
        if v22_pos is not None:
            v22_eq *= (1.0 + v22_pos["steps"][t])
            if t == v22_pos["ei"]:
                cash = v22_eq
                v22_taken += 1
                v22_pos = None
                v22_eq = 0.0
                exited_v22 = True
                tr_n = env.v22_by_buy.get(t)
                if tr_n is not None:
                    v22_eq = cash * (1.0 + tr_n["steps"][t])
                    bought_v22 = True
                    if t == tr_n["ei"]:
                        cash = v22_eq
                        v22_taken += 1
                        v22_eq = 0.0
                    else:
                        v22_pos = tr_n
                        cash = 0.0
                    exited_v22 = False

        # 3. 09:25 ~ 10:10 V22 Trigger (100% Priority -> subjectively sell V3 immediately)
        tr_v22 = env.v22_by_buy.get(t) if (v22_pos is None and not exited_v22) else None
        if tr_v22 is not None:
            bought_v22 = True
            if len(v3_slots) == 0:
                v22_eq = cash * (1.0 + tr_v22["steps"][t])
                if t == tr_v22["ei"]:
                    cash = v22_eq
                    v22_taken += 1
                    v22_eq = 0.0
                else:
                    v22_pos = tr_v22
                    cash = 0.0
            else:
                can_all = all(
                    (p["entry_idx"] < t and env.sell_ok[t, p["m"]] and np.isfinite(env.ao[t, p["m"]]) and env.ao[t, p["m"]] > 0)
                    for p in v3_slots.values()
                )
                if can_all:
                    is_intra = (tr_v22["buy_hhmm"] > 925.0)
                    for s_k in list(v3_slots.keys()):
                        p = v3_slots.pop(s_k)
                        pm = p["m"]
                        if (not is_intra) or preempt_px_mode == "open":
                            px_out = float(env.ao[t, pm])
                        elif preempt_px_mode == "mid":
                            px_out = 0.5 * (float(env.ao[t, pm]) + float(env.ac[t, pm]))
                        else:
                            px_out = min(float(env.ao[t, pm]), float(env.ac[t, pm]))
                        proc = p["sh"] * px_out * (1.0 - C_SELL)
                        cash += proc
                        v3_trades.append({
                            "camp": p["camp"], "slot": s_k, "strat": p["strat"], "code6": p["code6"], "name": p["name"],
                            "entry_date": env.cal[p["entry_idx"]], "exit_date": env.cal[t],
                            "hold_days": t - p["entry_idx"], "ret": proc / p["cb"] - 1.0,
                            "reason": "PREEMPT_INTRA" if is_intra else "PREEMPT_OPEN",
                        })
                    v22_eq = cash * (1.0 + tr_v22["steps"][t])
                    if t == tr_v22["ei"]:
                        cash = v22_eq
                        v22_taken += 1
                        v22_eq = 0.0
                    else:
                        v22_pos = tr_v22
                        cash = 0.0
                else:
                    v22_missed += 1
                    for p in v3_slots.values():
                        p["pending_preempt"] = True

        # 4. 10:30 AM Zero-Miss Entry into V3 ONLY after 0 V22 confirmed today
        free_1030 = (v22_pos is None) and (not bought_v22) and (not exited_v22)
        if (
            v3_mode != "NONE"
            and free_1030
            and not any(p["pending_preempt"] for p in v3_slots.values())
            and trig_today
        ):
            cands = _pick_v3_cands(env, t, v3_mode, entry_mode, forbid_zt_day)
            if cands:
                cur_eq = cash + sum(p["sh"] * p["last_ac"] for p in v3_slots.values())
                for s_idx, (info, frac) in cands.items():
                    if s_idx in v3_slots or cash <= 1e-9:
                        continue
                    if any(p["code6"] == info["code6"] for p in v3_slots.values()):
                        continue
                    camp = (info["strat"], info["entry_date"], info["code6"])
                    if skip_campaigns and camp in skip_campaigns:
                        continue
                    alloc = min(cash, cur_eq * frac) if frac < 0.999 else cash
                    if alloc <= 1e-9:
                        continue
                    pm = info["m"]
                    if buy_px_mode == "open":
                        px_in = float(env.ao[t, pm])
                    elif buy_px_mode == "mid":
                        px_in = 0.5 * (float(env.ao[t, pm]) + float(env.ac[t, pm]))
                    else:
                        px_in = float(env.ac[t, pm])
                    px_in *= (1.0 + extra_buy_slip)
                    sh = (alloc * (1.0 - C_BUY)) / px_in
                    cash -= alloc
                    v3_slots[s_idx] = {
                        "camp": camp, "strat": info["strat"], "code6": info["code6"], "name": info["name"],
                        "m": pm, "entry_idx": t, "v3_exit_idx": info["exit_idx"],
                        "cb": alloc, "sh": sh, "last_ac": px_in, "pending_preempt": False,
                    }

        # 5. EOD MTM
        if v3_slots:
            v3_held_days += 1
            for p in v3_slots.values():
                pm = p["m"]
                if np.isfinite(env.ac[t, pm]) and env.ac[t, pm] > 0:
                    p["last_ac"] = float(env.ac[t, pm])
        end_eq = v22_eq if v22_pos is not None else (cash + sum(p["sh"] * p["last_ac"] for p in v3_slots.values()))
        daily_ret[t] = end_eq / max(prev_eq, 1e-12) - 1.0
        prev_eod = end_eq
        if end_eq > eq_peak:
            eq_peak = end_eq

    for s_k, p in v3_slots.items():
        proc = p["sh"] * p["last_ac"] * (1.0 - C_SELL)
        v3_trades.append({
            "camp": p["camp"], "slot": s_k, "strat": p["strat"], "code6": p["code6"], "name": p["name"],
            "entry_date": env.cal[p["entry_idx"]], "exit_date": env.cal[T - 1],
            "hold_days": (T - 1) - p["entry_idx"], "ret": proc / p["cb"] - 1.0, "reason": "OPEN_EOD",
        })
    return {
        "daily_ret": daily_ret, "v22_taken": v22_taken, "v22_missed": v22_missed,
        "v3_held_days": v3_held_days, "v3_trades": v3_trades,
    }


def summarize_trades(trades: list[dict]) -> dict:
    """Compute trade-level hold duration, 1-day churn stats, win rate, and P&L distribution."""
    if not trades:
        return {"n": 0, "wr_pct": 0.0, "mean_pct": 0.0, "med_pct": 0.0, "mean_hold": 0.0, "h1_cnt": 0, "h1_pct": 0.0, "h1_mean_pct": 0.0}
    r = np.array([t["ret"] for t in trades], dtype=float)
    h = np.array([t["hold_days"] for t in trades], dtype=int)
    h1 = r[h == 1]
    return {
        "n": int(len(r)),
        "wr_pct": round(float((r > 0).mean() * 100.0), 2),
        "mean_pct": round(float(r.mean() * 100.0), 2),
        "med_pct": round(float(np.median(r) * 100.0), 2),
        "p10_pct": round(float(np.percentile(r, 10) * 100.0), 2),
        "p90_pct": round(float(np.percentile(r, 90) * 100.0), 2),
        "mean_hold": round(float(h.mean()), 2),
        "h1_cnt": int((h == 1).sum()),
        "h1_pct": round(float((h == 1).mean() * 100.0), 1),
        "h1_mean_pct": round(float(h1.mean() * 100.0), 2) if len(h1) else 0.0,
    }


def run_four_gates(env: W3Env, base_m: dict, name: str, v3_mode: str, mask: np.ndarray | None,
                   entry_mode: str = "MIDHOLD_BOARD", use_live_dd: float | None = None) -> dict:
    """Verify candidate across all 4 iron gates: time split, ExCamp1/3, slippage stress, yearly."""
    r_op = sim_1030_zero_miss(env, v3_mode, mask, entry_mode, "open", "open", True, 0.0, False, use_live_dd)
    r_md = sim_1030_zero_miss(env, v3_mode, mask, entry_mode, "mid", "mid", True, 0.0, False, use_live_dd)
    r_cl = sim_1030_zero_miss(env, v3_mode, mask, entry_mode, "close", "worst_oc", True, 0.0, False, use_live_dd)
    r_50 = sim_1030_zero_miss(env, v3_mode, mask, entry_mode, "close", "worst_oc", True, 0.005, False, use_live_dd)

    m_op = eval_d15_windows(env, r_op["daily_ret"], base_m)
    m_md = eval_d15_windows(env, r_md["daily_ret"], base_m)
    m_cl = eval_d15_windows(env, r_cl["daily_ret"], base_m)
    m_50 = eval_d15_windows(env, r_50["daily_ret"], base_m)

    tdf = pd.DataFrame(r_md["v3_trades"])
    if not tdf.empty:
        camp_mult = tdf.groupby("camp")["ret"].apply(lambda s: float(np.prod(1.0 + s))).sort_values(ascending=False)
        top1_c = {camp_mult.index[0]}
        top3_c = set(camp_mult.index[:3])
        r_e1 = sim_1030_zero_miss(env, v3_mode, mask, entry_mode, "mid", "mid", True, 0.0, False, use_live_dd, top1_c)
        r_e3 = sim_1030_zero_miss(env, v3_mode, mask, entry_mode, "mid", "mid", True, 0.0, False, use_live_dd, top3_c)
        ex1_ratio = eval_d15_windows(env, r_e1["daily_ret"], base_m)["FULL_5Y"]["nav_ratio_vs_v22"]
        ex3_ratio = eval_d15_windows(env, r_e3["daily_ret"], base_m)["FULL_5Y"]["nav_ratio_vs_v22"]
        top_camps = [{"strat": k[0], "entry_date": k[1], "code": k[2], "mult": round(float(v), 4)} for k, v in camp_mult.head(3).items()]
    else:
        ex1_ratio = ex3_ratio = 1.0
        top_camps = []

    gate1_ok = (m_md["FULL_5Y"]["nav_ratio_vs_v22"] > 1.0)
    gate2_ok = (m_md["IS"]["nav_ratio_vs_v22"] > 1.0 and m_md["OOS"]["nav_ratio_vs_v22"] > 1.0 and m_md["Y2025_2026"]["nav_ratio_vs_v22"] >= 1.0)
    gate3_ok = (ex1_ratio > 1.0 and ex3_ratio > 1.0 and len(r_md["v3_trades"]) >= 3)
    gate4_ok = (m_cl["FULL_5Y"]["nav_ratio_vs_v22"] > 1.0 and m_50["FULL_5Y"]["nav_ratio_vs_v22"] > 1.0 and m_50["OOS"]["nav_ratio_vs_v22"] > 1.0)

    return {
        "name": name, "v3_mode": v3_mode, "entry_mode": entry_mode,
        "v22_taken": r_md["v22_taken"], "v22_missed": r_md["v22_missed"],
        "v3_held_days": r_md["v3_held_days"], "trade_stats": summarize_trades(r_md["v3_trades"]),
        "ratios": {
            "open": m_op["FULL_5Y"]["nav_ratio_vs_v22"],
            "mid": m_md["FULL_5Y"]["nav_ratio_vs_v22"],
            "mid_IS": m_md["IS"]["nav_ratio_vs_v22"],
            "mid_OOS": m_md["OOS"]["nav_ratio_vs_v22"],
            "mid_Y25_26": m_md["Y2025_2026"]["nav_ratio_vs_v22"],
            "close": m_cl["FULL_5Y"]["nav_ratio_vs_v22"],
            "close_50bp": m_50["FULL_5Y"]["nav_ratio_vs_v22"],
            "close_50bp_OOS": m_50["OOS"]["nav_ratio_vs_v22"],
            "ExCamp1": ex1_ratio,
            "ExCamp3": ex3_ratio,
            "yearly_mid": {y: m_md[y]["nav_ratio_vs_v22"] for y in ("Y2022", "Y2023", "Y2024", "Y2025", "Y2026")},
        },
        "windows_mid": m_md,
        "top3_campaigns": top_camps,
        "gates": {"G1_FULL": gate1_ok, "G2_TIME": gate2_ok, "G3_EXCAMP": gate3_ok, "G4_SLIP": gate4_ok, "ALL_PASS": bool(gate1_ok and gate2_ok and gate3_ok and gate4_ok)},
        "trades_sample": [
            {**t, "camp": f"{t['camp'][0]}:{t['camp'][1]}:{t['camp'][2]}", "ret_pct": round(t["ret"] * 100.0, 2)}
            for t in r_md["v3_trades"]
        ],
    }
