#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s1_factor_health_2020_2024.py
Single-item & coarse-threshold health check STRICTLY on 2020-01-01 .. 2024-12-31.
ZERO 2025-2026 lookahead. Evaluates 10d/20d win rate, P/L ratio, excess return,
and True Dragon (top 5% contemporaneous buyable pool) hit rate across discrete bins.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s1_card_data as scd  # noqa: E402

COST_BUY = 0.00125
COST_SELL = 0.00175


def compute_buyable_pool_fwd_thresh(env: scd.S1CardEnv, t_sig: int, horizon: int, t_cap: int) -> tuple[np.ndarray, float]:
    """Return net forward return for all stocks from t_sig+1 open to min(t_sig+1+horizon, t_cap) open, plus top5% threshold."""
    ent_t = t_sig + 1
    ex_t = min(ent_t + horizon, t_cap)
    ao_e = np.asarray(env.mm["adj_open"][ent_t], dtype=np.float64)
    sell_x = np.asarray(env.mm["sellable_open"][ex_t], dtype=bool)
    ao_x = np.asarray(env.mm["adj_open"][ex_t], dtype=np.float64)
    ac_x = np.asarray(env.mm["adj_c_ff"][ex_t], dtype=np.float64)
    px_x = np.where(sell_x & np.isfinite(ao_x) & (ao_x > 0), ao_x, ac_x)

    pool_ok = (
        env.non_bj
        & (~np.asarray(env.mm["is_st"][t_sig], dtype=bool))
        & (np.asarray(env.mm["days_listed"][t_sig]) >= 120)
        & (np.asarray(env.mm["amt20_yi"][t_sig]) >= 2.0)
        & (np.asarray(env.mm["raw_close"][t_sig]) >= 1.2)
        & np.asarray(env.mm["buyable_open"][t_sig], dtype=bool)
        & np.isfinite(ao_e) & (ao_e > 0)
        & np.isfinite(px_x) & (px_x > 0)
    )
    net_r = np.full(env.N, np.nan, dtype=np.float64)
    net_r[pool_ok] = (px_x[pool_ok] / ao_e[pool_ok]) * (1.0 - COST_BUY) * (1.0 - COST_SELL) - 1.0
    valid_r = net_r[pool_ok]
    top5_thr = float(np.percentile(valid_r, 95.0)) if len(valid_r) >= 20 else np.nan
    return net_r, top5_thr


def main() -> None:
    env = scd.S1CardEnv()
    dates = env.dates_ev
    t_start = int(np.searchsorted(dates, "2020-01-01", side="left"))
    t_end = int(np.searchsorted(dates, "2024-12-31", side="right")) - 1
    assert str(dates[t_end]) <= "2024-12-31"

    sched = env.macro["sched_valve"]
    trig_days = [t for t in range(t_start, t_end - 22) if sched[t] == 1 and env.macro["w1_exempt"][t] > 0]
    print(f"[HealthCheck 2020-2024] sched_valve days={len(trig_days)} ({dates[trig_days[0]]}..{dates[trig_days[-1]]})")

    rows = []
    for t in trig_days:
        ds = str(dates[t])
        yr = int(ds[:4])
        r1 = np.asarray(env.mm["ret_1d"][t], dtype=np.float64)
        st = np.asarray(env.mm["is_st"][t], dtype=bool)
        dl = np.asarray(env.mm["days_listed"][t], dtype=np.int32)
        amt20 = np.asarray(env.mm["amt20_yi"][t], dtype=np.float64)
        rcl = np.asarray(env.mm["raw_close"][t], dtype=np.float64)
        b_open = np.asarray(env.mm["buyable_open"][t], dtype=bool)
        trap150 = np.asarray(env.mm["zt_150yi_trap_5d"][t], dtype=np.int8)

        base_elig = (
            env.non_bj & (~st) & (dl >= 120) & (amt20 >= 2.0) & (rcl >= 1.2)
            & b_open & np.isfinite(r1) & (r1 >= 0.04) & (trap150 == 0)
        )
        cjs = np.array([j for j in np.flatnonzero(base_elig) if not env.is_gov_blocked(t, int(j), 20)], dtype=np.int32)
        if not len(cjs):
            continue

        f10, thr10 = compute_buyable_pool_fwd_thresh(env, t, 10, t_end)
        f20, thr20 = compute_buyable_pool_fwd_thresh(env, t, 20, t_end)

        s1_id = np.asarray(env.mm["sw_l1"][t], dtype=np.int32)
        s2_id = np.asarray(env.mm["sw_l2"][t], dtype=np.int32)
        sw1_sh = np.asarray(env.mm["sw1_amt_sh"][t], dtype=np.float64)[s1_id]
        sw1_r5 = np.asarray(env.mm["sw1_r5"][t], dtype=np.float64)[s1_id]
        sw1_r1 = np.asarray(env.mm["sw1_r1"][t], dtype=np.float64)[s1_id]
        sw2_sh = np.asarray(env.mm["sw2_amt_sh"][t], dtype=np.float64)[s2_id]
        sw2_nliq = np.asarray(env.mm["sw2_n_liq"][t], dtype=np.int32)[s2_id]
        sw2_r5 = np.asarray(env.mm["sw2_r5"][t], dtype=np.float64)[s2_id]
        sw2_r1 = np.asarray(env.mm["sw2_r1"][t], dtype=np.float64)[s2_id]

        # Sector ranks among liquid sectors on day t
        s1_sh_all = np.asarray(env.mm["sw1_amt_sh"][t], dtype=np.float64)
        s1_r5_all = np.asarray(env.mm["sw1_r5"][t], dtype=np.float64)
        s1_r1_all = np.asarray(env.mm["sw1_r1"][t], dtype=np.float64)
        ok_s1 = s1_sh_all >= 0.05
        top_s1_r5 = set(np.argsort(np.where(ok_s1, s1_r5_all, -1e9))[::-1][:5].tolist())
        top_s1_r1 = set(np.argsort(np.where(ok_s1, s1_r1_all, -1e9))[::-1][:5].tolist())

        s2_sh_all = np.asarray(env.mm["sw2_amt_sh"][t], dtype=np.float64)
        s2_nl_all = np.asarray(env.mm["sw2_n_liq"][t], dtype=np.int32)
        s2_r5_all = np.asarray(env.mm["sw2_r5"][t], dtype=np.float64)
        s2_r1_all = np.asarray(env.mm["sw2_r1"][t], dtype=np.float64)
        ok_s2 = (s2_sh_all >= 0.015) & (s2_nl_all >= 8)
        top_s2_r5 = set(np.argsort(np.where(ok_s2, s2_r5_all, -1e9))[::-1][:10].tolist())
        top_s2_r1 = set(np.argsort(np.where(ok_s2, s2_r1_all, -1e9))[::-1][:10].tolist())

        has_fl = int(env.mm["sw2_flash_avail_t1"][t]) > 0
        inst_l3 = np.asarray(env.mm["sw2_inst_lead3_t1"][t], dtype=np.float64)[s2_id]
        gold20 = np.asarray(env.mm["sw2_gold_20d_t1"][t], dtype=np.float64)[s2_id]
        br_fc = np.asarray(env.mm["sw2_br_fc_sh_t1"][t], dtype=np.float64)[s2_id]
        br_z60 = np.asarray(env.mm["sw2_br_z60_t1"][t], dtype=np.float64)[s2_id]
        ret_pct = np.asarray(env.mm["sw2_ret_pct_t1"][t], dtype=np.float64)[s2_id]

        dd60 = np.asarray(env.mm["dd60"][t], dtype=np.float64)
        dd120 = np.asarray(env.mm["dd120"][t], dtype=np.float64)
        r20 = np.asarray(env.mm["ret_20d"][t], dtype=np.float64)
        pos120 = np.asarray(env.mm["pos_120d"][t], dtype=np.float64)
        pos250 = np.asarray(env.mm["pos_250d"][t], dtype=np.float64)
        aspk = np.asarray(env.mm["amt_spk"][t], dtype=np.float64)
        clv = np.asarray(env.mm["clv"][t], dtype=np.float64)
        ush = np.asarray(env.mm["upper_shadow_pct"][t], dtype=np.float64)
        mr40 = np.asarray(env.mm["mr40"][t], dtype=np.float64)
        zt250 = np.asarray(env.mm["zt_cnt_250d"][t], dtype=np.float64)
        us_r20 = env.get_us_r20_row(t, s1_id, s2_id)
        us_scis = us_r20 - r20
        pm_na = np.asarray(env.mm["pm_new_or_add"][t], dtype=np.float64)
        pm_wc = np.asarray(env.mm["pm_weight_chg_pp"][t], dtype=np.float64)
        pm_h = np.asarray(env.mm["pm_n_hold"][t], dtype=np.float64)
        pm_m4 = np.asarray(env.mm["pm_max4q"][t], dtype=np.float64)
        fh_cnt = np.asarray(env.mm["fund_cnt"][t], dtype=np.float64)
        xq_sg = np.asarray(env.mm["xq_surge_5v60"][t], dtype=np.float64)
        gb_eu = np.asarray(env.mm["gb_euph_ratio_5d"][t], dtype=np.float64)

        day_mean10 = float(np.nanmean(f10[cjs]))
        day_mean20 = float(np.nanmean(f20[cjs]))

        for j in cjs:
            if not (np.isfinite(f10[j]) and np.isfinite(f20[j])):
                continue
            rows.append({
                "t": t, "date": ds, "year": yr, "j": int(j),
                "f10": float(f10[j]), "f20": float(f20[j]),
                "ex10": float(f10[j] - day_mean10), "ex20": float(f20[j] - day_mean20),
                "drg10": int(f10[j] >= thr10) if np.isfinite(thr10) else 0,
                "drg20": int(f20[j] >= thr20) if np.isfinite(thr20) else 0,
                "dd60": float(dd60[j]), "dd120": float(dd120[j]), "r20": float(r20[j]),
                "pos120": float(pos120[j]), "pos250": float(pos250[j]),
                "is_20cm": int(env.is_20cm[j]), "r1": float(r1[j]),
                "clv": float(clv[j]), "ush": float(ush[j]), "aspk": float(aspk[j]),
                "mr40": float(mr40[j]), "zt250": float(zt250[j]),
                "us_scis": float(us_scis[j]), "amt20": float(amt20[j]),
                "cap_gate": int(sw1_sh[j] >= 0.05 and sw2_sh[j] >= 0.015 and sw2_nliq[j] >= 8),
                "in_top_s1_r5": int(int(s1_id[j]) in top_s1_r5),
                "in_top_s1_r1": int(int(s1_id[j]) in top_s1_r1),
                "in_top_s2_r5": int(int(s2_id[j]) in top_s2_r5),
                "in_top_s2_r1": int(int(s2_id[j]) in top_s2_r1),
                "has_fl": int(has_fl),
                "inst_l3": float(inst_l3[j]) if has_fl else np.nan,
                "gold20": float(gold20[j]) if has_fl else np.nan,
                "br_fc": float(br_fc[j]) if yr >= 2021 else np.nan,
                "br_z60": float(br_z60[j]) if yr >= 2021 else np.nan,
                "ret_pct": float(ret_pct[j]) if yr >= 2021 else np.nan,
                "pm_na": float(pm_na[j]), "pm_wc": float(pm_wc[j]),
                "pm_h": float(pm_h[j]), "pm_m4": float(pm_m4[j]), "fh_cnt": float(fh_cnt[j]),
                "xq_sg": float(xq_sg[j]) if yr >= 2021 else np.nan,
                "gb_eu": float(gb_eu[j]) if yr >= 2021 else np.nan,
                "sw2_r1": float(sw2_r1[j]), "sw2_r5": float(sw2_r5[j]),
            })

    df = pd.DataFrame(rows)
    print(f"[HealthCheck] Total eligible (t, j) obs in 2020-2024: {len(df)} across {df['date'].nunique()} days")

    def summarize_mask(label: str, m: pd.Series) -> dict:
        sub = df[m]
        n = len(sub)
        if n < 15:
            return {"label": label, "n": n}
        # Equal-day-weighted stats so high-breadth days don't dominate
        dg = sub.groupby("date")[["f10", "f20", "ex10", "ex20", "drg10", "drg20"]].mean()
        w10 = sub["f10"] > 0
        w20 = sub["f20"] > 0
        pl10 = float(sub.loc[w10, "f10"].mean() / abs(sub.loc[~w10, "f10"].mean())) if w10.any() and (~w10).any() else 99.0
        pl20 = float(sub.loc[w20, "f20"].mean() / abs(sub.loc[~w20, "f20"].mean())) if w20.any() and (~w20).any() else 99.0
        return {
            "label": label,
            "n_obs": int(n),
            "n_days": int(len(dg)),
            "wr10": round(float(w10.mean() * 100.0), 1),
            "pl10": round(pl10, 2),
            "ex10_day": round(float(dg["ex10"].mean() * 100.0), 2),
            "drg10": round(float(dg["drg10"].mean() * 100.0), 1),
            "wr20": round(float(w20.mean() * 100.0), 1),
            "pl20": round(pl20, 2),
            "ex20_day": round(float(dg["ex20"].mean() * 100.0), 2),
            "drg20": round(float(dg["drg20"].mean() * 100.0), 1),
            "mean20": round(float(dg["f20"].mean() * 100.0), 2),
        }

    checks = [
        ("ALL_ELIG_BASE", pd.Series(True, index=df.index)),
        # 1. Oversold depth
        ("dd60 <= -0.25", df["dd60"] <= -0.25),
        ("dd60 <= -0.35", df["dd60"] <= -0.35),
        ("dd60 <= -0.45", df["dd60"] <= -0.45),
        ("dd60 > -0.15 (shallow)", df["dd60"] > -0.15),
        ("dd120 <= -0.35", df["dd120"] <= -0.35),
        ("dd120 <= -0.50", df["dd120"] <= -0.50),
        ("r20 <= -0.15", df["r20"] <= -0.15),
        ("r20 <= -0.25", df["r20"] <= -0.25),
        ("r20 > 0.0 (already up)", df["r20"] > 0.0),
        # 2. Pivot position (pos120 / pos250)
        ("pos120 < 0.30 (deep)", df["pos120"] < 0.30),
        ("pos120 0.30-0.55", (df["pos120"] >= 0.30) & (df["pos120"] < 0.55)),
        ("pos120 0.55-0.85 (right)", (df["pos120"] >= 0.55) & (df["pos120"] <= 0.85)),
        ("pos120 > 0.85 (high)", df["pos120"] > 0.85),
        ("pos250 < 0.30", df["pos250"] < 0.30),
        ("pos250 0.55-0.85", (df["pos250"] >= 0.55) & (df["pos250"] <= 0.85)),
        ("pos250 > 0.85", df["pos250"] > 0.85),
        # 3. Ignition intensity & 20cm
        ("is_20cm == 1", df["is_20cm"] == 1),
        ("is_20cm == 0 (10cm)", df["is_20cm"] == 0),
        ("r1 in [0.04, 0.08)", (df["r1"] >= 0.04) & (df["r1"] < 0.08)),
        ("r1 in [0.08, 0.14)", (df["r1"] >= 0.08) & (df["r1"] < 0.14)),
        ("r1 >= 0.14 (20cm big)", df["r1"] >= 0.14),
        ("is_20cm & r1 >= 0.195 (20cm ZT)", (df["is_20cm"] == 1) & (df["r1"] >= 0.195)),
        ("is_20cm==0 & r1 >= 0.095 (10cm ZT)", (df["is_20cm"] == 0) & (df["r1"] >= 0.095)),
        ("clv >= 0.80 (strong close)", df["clv"] >= 0.80),
        ("ush >= 0.035 (long upper shadow)", df["ush"] >= 0.035),
        # 4. Volume spike
        ("aspk < 1.1 (quiet)", df["aspk"] < 1.1),
        ("aspk in [1.1, 2.5)", (df["aspk"] >= 1.1) & (df["aspk"] < 2.5)),
        ("aspk in [2.5, 3.5)", (df["aspk"] >= 2.5) & (df["aspk"] < 3.5)),
        ("aspk >= 3.5 (blowoff)", df["aspk"] >= 3.5),
        # 5. Familiar / prev leader (250d)
        ("mr40 >= 0.40", df["mr40"] >= 0.40),
        ("mr40 >= 0.60", df["mr40"] >= 0.60),
        ("mr40 >= 1.00", df["mr40"] >= 1.00),
        ("mr40 < 0.25 (weak hist)", df["mr40"] < 0.25),
        ("zt250 >= 2", df["zt250"] >= 2),
        ("zt250 >= 4", df["zt250"] >= 4),
        # 6. US mapping scissors
        ("us_scis >= 0.15", df["us_scis"] >= 0.15),
        ("us_scis >= 0.25", df["us_scis"] >= 0.25),
        ("us_scis >= 0.35", df["us_scis"] >= 0.35),
        ("us_scis < 0.0", df["us_scis"] < 0.0),
        # 7. Capacity funnel & SW2 inst heat
        ("cap_gate == 1 (SW1>=5% & SW2>=1.5% & n>=8)", df["cap_gate"] == 1),
        ("cap_gate == 0", df["cap_gate"] == 0),
        ("cap_gate & in_top_s1_r5 & in_top_s2_r5", (df["cap_gate"] == 1) & (df["in_top_s1_r5"] == 1) & (df["in_top_s2_r5"] == 1)),
        ("cap_gate & in_top_s2_r1", (df["cap_gate"] == 1) & (df["in_top_s2_r1"] == 1)),
        ("inst_l3 >= 0.05 (21+)", df["inst_l3"] >= 0.05),
        ("inst_l3 >= 0.15 (21+)", df["inst_l3"] >= 0.15),
        ("inst_l3 < -0.05 (21+)", df["inst_l3"] < -0.05),
        ("gold20 >= 1 (21+)", df["gold20"] >= 1),
        ("br_z60 >= 0.5 (21+)", df["br_z60"] >= 0.5),
        ("ret_pct >= 0.85 (retail crowd 21+)", df["ret_pct"] >= 0.85),
        # 8. Top50 PM new/add (small score only)
        ("pm_na >= 1", df["pm_na"] >= 1),
        ("pm_wc > 0.0", df["pm_wc"] > 0.0),
        ("pm_h >= 1", df["pm_h"] >= 1),
        # 9. Scenario A (old dragon still strong) vs Scenario B (switch to light chip)
        ("ScenA_OldDragon_BigCap (mr40>=0.6 & amt20>=8)", (df["mr40"] >= 0.60) & (df["amt20"] >= 8.0)),
        ("ScenA_OldDragon_SecLead (mr40>=0.6 & r1>=0.08 & cap)", (df["mr40"] >= 0.60) & (df["r1"] >= 0.08) & (df["cap_gate"] == 1)),
        ("ScenB_LightChip_Deep (fh<=50 & pm_m4<=4 & dd120<=-0.35)", (df["fh_cnt"] <= 50) & (df["pm_m4"] <= 4) & (df["dd120"] <= -0.35)),
        ("ScenB_LightChip_QuietXQ (fh<=30 & xq_sg<1.2 & dd60<=-0.25)", (df["fh_cnt"] <= 30) & (df["xq_sg"] < 1.2) & (df["dd60"] <= -0.25)),
        # 10. Anti-crowding penalties
        ("xq_sg >= 2.5 (crowd 21+)", df["xq_sg"] >= 2.5),
        ("gb_eu >= 0.40 (euph 21+)", df["gb_eu"] >= 0.40),
        ("amt20 >= 10.0 (large liq)", df["amt20"] >= 10.0),
    ]

    res = [summarize_mask(lbl, m) for lbl, m in checks]
    out_df = pd.DataFrame(res)
    out_df.to_csv(scd.CARD_DIR / "_health_check_2020_2024.csv", index=False)
    print(out_df.to_string(index=False))
    env.close()


if __name__ == "__main__":
    main()
