#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_round1_anatomy.py — Round 1: Modern Ecology Baseline Anatomy (Strictly IS: 2020-08-24 .. 2023-12-31).
Never touches VAL or VAULT. Logs Round 1 findings into rounds_ledger.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _modern_hub import CACHE_DIR, WORK_DIR, load_modern_hub
from _exits_10r import IS_SUBPERIODS, build_sell_helpers, eval_d15_modern, simulate_exits_batch

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"


def _trace_s1_trades(df_sub: pd.DataFrame, ret_col: str, ex_col: str, rank_col: str, rsn_col: str, rt_bps: float = 30.0) -> pd.DataFrame:
    sub = df_sub.dropna(subset=[ret_col, rank_col]).copy()
    sub = sub[sub[ex_col] >= 0].sort_values(["buy_ti", rank_col, "amt_t_yi", "code"], ascending=[True, False, False, False])
    slot_free = -1
    c = rt_bps / 10000.0
    taken = []
    for r in sub.itertuples(index=False):
        b_ti = int(r.buy_ti)
        if b_ti < slot_free:
            continue
        ex_ti = int(getattr(r, ex_col))
        g_ret = float(getattr(r, ret_col))
        n_ret = (1.0 + g_ret) * (1.0 - c) - 1.0
        slot_free = ex_ti + 1
        taken.append({
            "ti": int(r.ti), "buy_ti": b_ti, "ex_ti": ex_ti, "j": int(r.j),
            "date": str(r.date), "code": str(r.code), "name": str(r.name), "sw2": str(r.sw2),
            "is_20": int(r.is_20), "score": float(getattr(r, rank_col)),
            "amt_t_yi": float(r.amt_t_yi), "turn_pct_t": float(r.turn_pct_t),
            "vol_ratio_pk": float(r.vol_ratio_pk), "ret1_t": float(r.ret1_t),
            "m_high_board": int(r.m_high_board), "m_trend_monster": int(r.m_trend_monster),
            "m_big_capacity": int(r.m_big_capacity), "m_leader_plate": int(r.m_leader_plate),
            "mkt_dt_tot_t": int(r.mkt_dt_tot_t), "mkt_zhaban_rate_t": float(r.mkt_zhaban_rate_t),
            "mkt_max_str_t": int(r.mkt_max_str_t), "mkt_ew_ret_t": float(r.mkt_ew_ret_t),
            "hold_days": ex_ti - b_ti, "exit_rsn": str(getattr(r, rsn_col)),
            "gross_ret": g_ret, "net_ret": n_ret,
        })
    return pd.DataFrame(taken)


def main() -> None:
    hub = load_modern_hub(use_cache=True)
    d = hub["d"]
    dates, csi = d["dates"], d["csi300_c"]
    ah, ac, ht = d["adj_high"], d["adj_close"], d["has_trade"]
    sh_strict = build_sell_helpers(d, strict_dt_close=True)

    df = pd.read_parquet(CACHE_DIR / "modern_candidates.parquet")
    # STRICT IS LOCK: 2020-08-24 .. 2023-12-31 ONLY!
    df_is = df[(df["date"] >= "2020-08-24") & (df["date"] <= "2023-12-31") & (df["true_veto_eod"] == 0) & (df["is_v2_eod"] == 1)].copy()
    df_is["buy_ti"] = df_is["ti"]

    w90 = df_is[df_is["sc_wide_12f"] >= 90].copy()
    w85 = df_is[df_is["sc_wide_12f"] >= 85].copy()

    ev90 = eval_d15_modern(w90, "v2_X_TP15_ret", "v2_X_TP15_ex", "sc_wide_12f", dates, csi, IS_SUBPERIODS, costs_bps=(30, 50, 80, 100))
    print("=== ROUND 1: V2 BASELINE REPLICATION IN MODERN IS (2020-08-24 .. 2023-12-31) ===")
    for k, v in ev90.items():
        if v.get("days", 0) == 0:
            continue
        c30 = v["costs"]["30bps"]
        s1 = c30["s1"]
        print(f"  {k:10s} (CSI={v['csi300_mult']:.2f}x): EW={c30['ew_mult']:.2f}x(d={c30['ew_days']},ex3={c30['ew_ex3_mult']:.2f}x) | S1={s1['mult']:.2f}x(n={s1['n']},wr={s1['wr_pct']}%,plr={s1['plr']:.2f},mdd={s1['mdd_pct']}%,hold={s1['avg_hold']}d,ex3={s1['ex3_mult']:.2f}x) | S2={c30['s2']['mult']:.2f}x")

    # Trace actual S1 trades and compute 20d/30d MFE + uncapped exit comparison
    ldg = _trace_s1_trades(w90, "v2_X_TP15_ret", "v2_X_TP15_ex", "sc_wide_12f", "v2_X_TP15_rsn", rt_bps=30.0)
    w90_ext = simulate_exits_batch(sh_strict, ldg, ["X_WAVE2_TRAIL", "X_ASYM_PRO_A"], is_eod=True)
    mfe20, mfe30, mae10 = [], [], []
    for r in ldg.itertuples(index=False):
        b_ti, j = int(r.buy_ti), int(r.j)
        p_in = float(ac[b_ti, j])
        h20 = np.nanmax(ah[b_ti + 1 : min(len(dates), b_ti + 21), j])
        h30 = np.nanmax(ah[b_ti + 1 : min(len(dates), b_ti + 31), j])
        l10 = np.nanmin(d["adj_low"][b_ti + 1 : min(len(dates), b_ti + 11), j])
        mfe20.append(float(h20 / p_in - 1.0))
        mfe30.append(float(h30 / p_in - 1.0))
        mae10.append(float(l10 / p_in - 1.0))
    ldg["mfe20"] = mfe20
    ldg["mfe30"] = mfe30
    ldg["mae10"] = mae10
    ldg["w2tr_ret"] = w90_ext["eod_X_WAVE2_TRAIL_ret"].to_numpy()
    ldg["proa_ret"] = w90_ext["eod_X_ASYM_PRO_A_ret"].to_numpy()

    # Bottleneck 1: TP15 truncation analysis
    tp_trades = ldg[ldg["exit_rsn"] == "TP15"]
    n_tp = len(tp_trades)
    n_mfe30_ge30 = int((tp_trades["mfe30"] >= 0.30).sum())
    n_mfe30_ge50 = int((tp_trades["mfe30"] >= 0.50).sum())
    n_mfe30_ge80 = int((tp_trades["mfe30"] >= 0.80).sum())
    print("\n--- Bottleneck 1: X_TP15 Truncation on IS S1 Trades ---")
    print(f"  Total S1 trades (IS 2020.08-2023): {len(ldg)} | Hit TP15: {n_tp} ({n_tp/len(ldg)*100:.1f}%)")
    print(f"  Among {n_tp} TP15 exits: MFE_30d >= +30%: {n_mfe30_ge30} | >= +50%: {n_mfe30_ge50} | >= +80%: {n_mfe30_ge80}")
    print(f"  TP15 avg net_ret on winners: {tp_trades['net_ret'].mean()*100:.2f}% vs avg MFE20={tp_trades['mfe20'].mean()*100:.2f}%, MFE30={tp_trades['mfe30'].mean()*100:.2f}%")
    print(f"  Top truncated monsters in IS:")
    for r in tp_trades.sort_values("mfe30", ascending=False).head(8).itertuples(index=False):
        print(f"    {r.date} {r.code} {r.name:6s} | TP15={r.net_ret*100:+5.1f}% ({r.hold_days}d) | MFE20={r.mfe20*100:+5.1f}% MFE30={r.mfe30*100:+5.1f}% | Uncapped_ProA={r.proa_ret*100:+5.1f}%")

    # Bottleneck 2: Turnover & idle/dead hold anatomy
    is_ti0 = int(np.searchsorted(dates, "2020-08-24"))
    is_ti1 = int(np.searchsorted(dates, "2023-12-31", side="right")) - 1
    tot_is_days = is_ti1 - is_ti0 + 1
    occ_days = int(ldg["hold_days"].sum())
    rsn_grp = ldg.groupby("exit_rsn").agg(n=("net_ret", "count"), mean_pct=("net_ret", lambda x: x.mean()*100), avg_hold=("hold_days", "mean"), tot_days=("hold_days", "sum"))
    print("\n--- Bottleneck 2: Turnover, Capital Utilization & Exit Reason Breakdown ---")
    print(f"  IS trading days={tot_is_days} | Occupied days={occ_days} ({occ_days/tot_is_days*100:.1f}%) | Avg hold={ldg['hold_days'].mean():.2f}d | Annualized S1 trades={len(ldg)/(tot_is_days/242):.1f}/yr")
    print(rsn_grp.to_string())
    n_cand_90 = len(w90)
    n_cand_85 = len(w85)
    n_days_90 = w90["date"].nunique()
    n_days_85 = w85["date"].nunique()
    print(f"  Signal availability: >=90 had {n_cand_90} rows on {n_days_90} days (S1 captured {len(ldg)}); >=85 had {n_cand_85} rows on {n_days_85} days")

    # Bottleneck 3: Loser anatomy
    losers = ldg[ldg["net_ret"] <= 0]
    print("\n--- Bottleneck 3: Loser Anatomy in IS S1 ---")
    print(f"  Losers: {len(losers)}/{len(ldg)} | avg loss={losers['net_ret'].mean()*100:.2f}% | avg hold={losers['hold_days'].mean():.2f}d")
    for lbl, mask in [
        ("amt < 1.0yi", ldg["amt_t_yi"] < 1.0),
        ("amt 1.0-1.5yi", (ldg["amt_t_yi"] >= 1.0) & (ldg["amt_t_yi"] < 1.5)),
        ("amt >= 1.5yi", ldg["amt_t_yi"] >= 1.5),
        ("10cm", ldg["is_20"] == 0),
        ("20cm", ldg["is_20"] == 1),
        ("mkt_dt >= 25", ldg["mkt_dt_tot_t"] >= 25),
        ("mkt_zb >= 0.35", ldg["mkt_zhaban_rate_t"] >= 0.35),
        ("ret1 < 0 (red)", ldg["ret1_t"] < 0),
    ]:
        s = ldg[mask]
        if len(s) > 0:
            print(f"    {lbl:16s}: n={len(s):2d} | wr={(s['net_ret']>0).mean()*100:5.1f}% | mean={s['net_ret'].mean()*100:+6.2f}% | hold={s['hold_days'].mean():.1f}d")

    print("  Worst 6 losers:")
    for r in losers.sort_values("net_ret").head(6).itertuples(index=False):
        print(f"    {r.date} {r.code} {r.name:6s} | ret={r.net_ret*100:+6.2f}% ({r.hold_days}d, {r.exit_rsn}) | amt={r.amt_t_yi:.2f}yi | dt={r.mkt_dt_tot_t} zb={r.mkt_zhaban_rate_t:.2f}")

    # Save Round 1 to rounds_ledger.json
    r1_rec = {
        "round": 1,
        "name": "Modern Ecology Baseline Anatomy (IS 2020-08-24..2023-12-31)",
        "is_20_23": ev90["IS_20_23"]["costs"]["30bps"],
        "is_21_23": ev90["IS_21_23"]["costs"]["30bps"],
        "yearly_is": {k: ev90[k]["costs"]["30bps"]["s1"] for k in ("Y2020H2", "Y2021", "Y2022", "Y2023") if ev90[k].get("days", 0) > 0},
        "bottlenecks": {
            "tp15_truncation": {
                "tp15_count": n_tp,
                "mfe30_ge_30pct": n_mfe30_ge30,
                "mfe30_ge_50pct": n_mfe30_ge50,
                "mfe30_ge_80pct": n_mfe30_ge80,
                "tp15_avg_net_pct": round(float(tp_trades["net_ret"].mean() * 100), 2),
                "tp15_avg_mfe30_pct": round(float(tp_trades["mfe30"].mean() * 100), 2),
            },
            "turnover": {
                "tot_is_days": tot_is_days,
                "occupied_days": occ_days,
                "occ_pct": round(occ_days / tot_is_days * 100, 1),
                "avg_hold": round(float(ldg["hold_days"].mean()), 2),
                "max_10d_trades": int((ldg["exit_rsn"].str.startswith("MAX_")).sum()),
                "max_10d_avg_ret_pct": round(float(ldg[ldg["exit_rsn"].str.startswith("MAX_")]["net_ret"].mean() * 100), 2) if (ldg["exit_rsn"].str.startswith("MAX_")).any() else None,
            },
            "loser_concentration": {
                "amt_lt_1yi_n": int((ldg["amt_t_yi"] < 1.0).sum()),
                "amt_lt_1yi_mean_pct": round(float(ldg[ldg["amt_t_yi"] < 1.0]["net_ret"].mean() * 100), 2) if (ldg["amt_t_yi"] < 1.0).any() else None,
                "amt_ge_1_5yi_n": int((ldg["amt_t_yi"] >= 1.5).sum()),
                "amt_ge_1_5yi_mean_pct": round(float(ldg[ldg["amt_t_yi"] >= 1.5]["net_ret"].mean() * 100), 2) if (ldg["amt_t_yi"] >= 1.5).any() else None,
                "red_candle_n": int((ldg["ret1_t"] < 0).sum()),
                "red_candle_mean_pct": round(float(ldg[ldg["ret1_t"] < 0]["net_ret"].mean() * 100), 2) if (ldg["ret1_t"] < 0).any() else None,
            },
        },
        "diagnosis": "1) X_TP15 cuts off +30%..+100% Wave-2 fat tail; 2) Dead/stalled holds occupy slot up to 10d and >=90 narrows annual trades to ~15/yr; 3) Small-amt (<1yi), 20cm, and red-candle/high-DT market days concentrate losses.",
    }
    ledger = {"rounds": [r1_rec]}
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Round 1 Logged] -> {LEDGER_PATH}")


if __name__ == "__main__":
    main()
