#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_verification_gates.py — Rigorous 6-Gate Verification, Year-by-Year Breakdown,
T+1 Timestamp Legality Audit, Preempt-Swap Counterfactual, and Raw K-Line Extrema Audit.
Zero yfinance (D12). Read-only on a_daily / a_delisted_daily parquets.
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

WORK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK_DIR))
import _data_hub as dh  # noqa: E402
import _fusion_engine as fe  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def export_step1_step2_csvs() -> None:
    s1 = json.loads((WORK_DIR / "step1_results.json").read_text(encoding="utf-8"))
    rows1 = []
    for k, grp in s1["standalone"].items():
        for win in ("FULL_ALN", "V33_6Y", "IS", "OOS", "VAULT", "Y2026"):
            if win not in grp:
                continue
            m = grp[win]
            rows1.append({
                "strategy": k,
                "window": win,
                "n_trades": m["n"],
                "wr_pct": m["wr_pct"],
                "mean_ret_pct": m["mean_pct"],
                "med_ret_pct": m["med_pct"],
                "mult": m["mult"],
                "ret_pct": m["ret_pct"],
                "ex3_mult": m["ex3_mult"],
                "mdd_pct": m["mdd_pct"],
                "bps_per_day": m["bps_per_day"],
                "avg_hold_days": m["avg_hold_days"],
                "plr": m["plr"],
                "csi300_ret_pct": m["csi300_ret_pct"],
                "excess_csi300_pp": m["excess_csi300_pp"],
            })
    pd.DataFrame(rows1).to_csv(WORK_DIR / "standalone_7metrics.csv", index=False, encoding="utf-8-sig")

    s2 = json.loads((WORK_DIR / "step2_results.json").read_text(encoding="utf-8"))
    rows2 = []
    for sec in ("mode_b_aligned", "mode_b_modern2020"):
        for trk, grp in s2[sec].items():
            for cname, sv in grp.items():
                d6 = sv["6Y"]
                dis = sv["IS"]
                doos = sv["OOS"]
                dv = sv["VAULT"]
                col = sv.get("collision", {})
                f120 = s2["friction_check"].get(trk, {}).get(cname, {}).get("120bps", {})
                f50 = s2["friction_check"].get(trk, {}).get(cname, {}).get("50bps", {})
                rows2.append({
                    "scope": sec,
                    "compliance": trk,
                    "arch_name": cname,
                    "full_mult": d6["mult"],
                    "full_n": d6["n"],
                    "full_wr_pct": d6["wr_pct"],
                    "full_mdd_pct": d6["mdd_pct"],
                    "full_ex3_mult": d6["ex3_mult"],
                    "full_bps_day": d6["bps_per_day"],
                    "full_avg_hd": d6["avg_hold_days"],
                    "full_excess_csi300_pp": d6["excess_csi300_pp"],
                    "is_mult": dis["mult"],
                    "is_wr_pct": dis["wr_pct"],
                    "oos_mult": doos["mult"],
                    "oos_wr_pct": doos["wr_pct"],
                    "oos_excess_csi300_pp": doos["excess_csi300_pp"],
                    "vault_mult": dv["mult"],
                    "y2026_mult": sv["Y2026"]["mult"],
                    "mult_50bps": f50.get("6Y", {}).get("mult", np.nan),
                    "mult_120bps": f120.get("6Y", {}).get("mult", np.nan),
                    "oos_120bps": f120.get("OOS", {}).get("mult", np.nan),
                    "displaced_v3_n": col.get("displaced_v3_n", 0),
                    "displaced_v3_mult": col.get("displaced_v3_mult", 1.0),
                    "preempt_swaps": col.get("n_swaps", 0),
                    "by_strat": json.dumps(d6.get("by_strat", {}), ensure_ascii=False),
                })
    pd.DataFrame(rows2).to_csv(WORK_DIR / "fusion_comparison.csv", index=False, encoding="utf-8-sig")


def load_raw_kline_map(tickers: set[str]) -> dict[tuple[str, str], dict]:
    """Read raw OHLC + qfq + amount directly from a_daily & a_delisted_daily for audited tickers."""
    raw_map: dict[tuple[str, str], dict] = {}
    tlist = sorted(tickers)
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "qfq_factor"]
    for p in (dh.AD_PARQ, dh.DELIST_PARQ):
        tbl = pq.read_table(p, columns=cols, filters=[("ticker", "in", tlist)])
        df = tbl.to_pandas()
        if df.empty:
            continue
        df["date_s"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df = df.sort_values(["ticker", "date_s"], kind="mergesort").reset_index(drop=True)
        # Compute prev close per ticker for raw pct_chg
        df["prev_close"] = df.groupby("ticker")["close"].shift(1)
        df["prev_qfq"] = df.groupby("ticker")["qfq_factor"].shift(1)
        for r in df.itertuples(index=False):
            key = (str(r.ticker), str(r.date_s))
            if key in raw_map:
                continue
            q = float(r.qfq_factor) if (pd.notna(r.qfq_factor) and r.qfq_factor > 0) else 1.0
            pqf = float(r.prev_qfq) if (pd.notna(r.prev_qfq) and r.prev_qfq > 0) else q
            pc_adj = float(r.prev_close) / pqf if pd.notna(r.prev_close) else np.nan
            c_adj = float(r.adj_close) if (pd.notna(r.adj_close) and r.adj_close > 0) else (float(r.close) / q)
            pct_chg = ((c_adj / pc_adj) - 1.0) * 100.0 if (np.isfinite(pc_adj) and pc_adj > 0) else np.nan
            raw_map[key] = {
                "open": float(r.open),
                "high": float(r.high),
                "low": float(r.low),
                "close": float(r.close),
                "qfq": q,
                "open_adj": float(r.open) / q,
                "high_adj": float(r.high) / q,
                "low_adj": float(r.low) / q,
                "close_adj": c_adj,
                "amount": float(r.amount) if pd.notna(r.amount) else 0.0,
                "volume": float(r.volume) if pd.notna(r.volume) else 0.0,
                "pct_chg": pct_chg,
            }
    return raw_map


def check_t_plus_1_and_sequence(trades: pd.DataFrame, model_name: str, allow_same_day: bool = False) -> dict:
    if trades.empty:
        return {"model": model_name, "n_trades": 0, "t0_sell_violations": 0, "seq_violations": 0}
    t0_sell = 0
    bad_timing = 0
    seq_viol = 0
    prev_ex_t = -1
    prev_ex_hhmm = 0
    for r in trades.itertuples(index=False):
        if r.ex_t <= r.ent_t or r.hold_days < 1:
            t0_sell += 1
        if r.entry_hhmm == 925 and r.ent_t <= r.sig_t:
            bad_timing += 1
        if r.entry_hhmm == 1455 and r.ent_t != r.sig_t:
            bad_timing += 1
        if prev_ex_t >= 0:
            if r.ent_t < prev_ex_t:
                seq_viol += 1
            elif r.ent_t == prev_ex_t:
                # Only legal same-day transition without T+0 cash violation is 09:25 open sell -> 09:25 open buy
                # (unless allow_same_day=True for 09:25->14:55 diagnostic)
                if not (prev_ex_hhmm == 925 and (r.entry_hhmm == 925 or allow_same_day)):
                    seq_viol += 1
        prev_ex_t = r.ex_t
        prev_ex_hhmm = r.exit_hhmm
    return {
        "model": model_name,
        "n_trades": int(len(trades)),
        "t0_sell_violations": int(t0_sell),
        "bad_entry_timing": int(bad_timing),
        "seq_capital_violations": int(seq_viol),
        "all_legal": bool(t0_sell == 0 and bad_timing == 0 and seq_viol == 0),
    }


def main() -> None:
    t0 = time.time()
    export_step1_step2_csvs()

    hub = dh.build_or_load_px_hub("2026-12-02", use_cache=True)
    with open(dh.CACHE_DIR / "v33_signals.pkl", "rb") as f:
        v3_data = pickle.load(f)
    v3_sigs, v3_tags = v3_data["sigs"], v3_data["v3_tags"]
    e3_df = pd.read_parquet(dh.CACHE_DIR / "e3_scored_pool.parquet")
    e2_df = pd.read_parquet(dh.CACHE_DIR / "e2_scored_pool.parquet")

    qs = {
        "e3_orig_eod": fe.build_swing_queues(e3_df, hub, "E3", "he_r2_score_orig", 82.0, "tie_h1", "EOD"),
        "e3_zf_eod": fe.build_swing_queues(e3_df, hub, "E3", "he_r2_score_zf", 82.0, "tie_h1", "EOD"),
        "e3_zf_t1o": fe.build_swing_queues(e3_df, hub, "E3", "he_r2_score_zf", 82.0, "tie_h1", "OPEN"),
        "e2_orig_eod": fe.build_swing_queues(e2_df, hub, "E2", "sc_orig", 82.0, "amt_t_yi", "EOD"),
        "e2_orig_t1o": fe.build_swing_queues(e2_df, hub, "E2", "sc_orig", 82.0, "amt_t_yi", "OPEN"),
        "e2_zf_t1o": fe.build_swing_queues(e2_df, hub, "E2", "sc_nopreann", 82.0, "amt_t_yi", "OPEN"),
        "e2_pzf_t1o": fe.build_swing_queues(e2_df, hub, "E2", "sc_purezf", 82.0, "amt_t_yi", "OPEN"),
        "e2_pzf_eod": fe.build_swing_queues(e2_df, hub, "E2", "sc_purezf", 82.0, "amt_t_yi", "EOD"),
    }

    key_specs = [
        ("BASE_V33", dict(v3_fams=("S1", "S2", "S3", "S4"), arch="BASELINE")),
        ("B8_E2_ORIG_T1O_YV3", dict(v3_fams=("S1", "S2", "S3", "S4"), e2_q=qs["e2_orig_t1o"], arch="ARCH_B", prio_order=("E2",), yield_swing_to=("S1", "S3", "S2"))),
        ("B8_E2_NOPRE_T1O_YV3", dict(v3_fams=("S1", "S2", "S3", "S4"), e2_q=qs["e2_zf_t1o"], arch="ARCH_B", prio_order=("E2",), yield_swing_to=("S1", "S3", "S2"))),
        ("B8_E2_PUREZF_T1O_YV3", dict(v3_fams=("S1", "S2", "S3", "S4"), e2_q=qs["e2_pzf_t1o"], arch="ARCH_B", prio_order=("E2",), yield_swing_to=("S1", "S3", "S2"))),
        ("B9_E3_ZF_T1O_YV3", dict(v3_fams=("S1", "S2", "S3", "S4"), e3_q=qs["e3_zf_t1o"], arch="ARCH_B", prio_order=("E3",), yield_swing_to=("S1", "S3", "S2"))),
        ("B7_BOTH_PUREZF_T1O_YV3", dict(v3_fams=("S1", "S2", "S3", "S4"), e3_q=qs["e3_zf_t1o"], e2_q=qs["e2_pzf_t1o"], arch="ARCH_B", prio_order=("E3", "E2"), yield_swing_to=("S1", "S3", "S2"))),
        ("B2b_E2_PUREZF_EOD_YV3", dict(v3_fams=("S1", "S2", "S3", "S4"), e2_q=qs["e2_pzf_eod"], arch="ARCH_B", prio_order=("E2",), yield_swing_to=("S1", "S3", "S2"))),
        ("A2s_E2_PUREZF_EOD_SCORET", dict(v3_fams=("S1", "S2", "S3", "S4"), e2_q=qs["e2_pzf_eod"], arch="ARCH_A", prio_order=("E2",), eod_v3_guard="SCORE_T")),
        ("B3_BOTH_ZF_EOD_YS1S3", dict(v3_fams=("S1", "S2", "S3", "S4"), e3_q=qs["e3_zf_eod"], e2_q=qs["e2_orig_eod"], arch="ARCH_B", prio_order=("E3", "E2"), yield_swing_to=("S1", "S3"))),
        ("D4b_NOS4_E2_PUREZF_T1O", dict(v3_fams=("S1", "S2", "S3"), e2_q=qs["e2_pzf_t1o"], arch="ARCH_B", prio_order=("E2",), yield_swing_to=("S1", "S3", "S2"))),
        ("C1_PUREZF_S1S3E3E2S2S4", dict(v3_fams=("S1", "S2", "S3", "S4"), e3_q=qs["e3_zf_t1o"], e2_q=qs["e2_pzf_t1o"], arch="ARCH_C", prio_order=("S1", "S3", "E3", "E2", "S2", "S4"))),
    ]

    # 1. Year-by-year breakdown (Aligned 2021..2026 + Modern 2020)
    yr_rows = []
    res_aligned: dict[str, dict] = {}
    res_modern: dict[str, dict] = {}
    seq_audits = []
    for cname, kw in key_specs:
        ra = fe.run_single_slot_sim(hub, v3_sigs, v3_tags, "2021-01-04", "2026-11-27", "PURE_TIME_NO_SL", rt_bps=30, **kw)
        rm = fe.run_single_slot_sim(hub, v3_sigs, v3_tags, "2020-08-24", "2026-12-01", "PURE_TIME_NO_SL", rt_bps=30, **kw)
        res_aligned[cname] = ra
        res_modern[cname] = rm
        seq_audits.append(check_t_plus_1_and_sequence(ra["trades"], f"{cname}_ALIGNED"))
        seq_audits.append(check_t_plus_1_and_sequence(rm["trades"], f"{cname}_MODERN"))
        # 2020 Aug-Dec from modern
        m20 = fe.compute_7metrics(rm, "2020-08-24", "2020-12-31")
        yr_rows.append({"model": cname, "year": "2020(Aug-Dec)", **m20})
        for y in range(2021, 2027):
            hi_y = "2026-11-27" if y == 2026 else f"{y}-12-31"
            my = fe.compute_7metrics(ra, f"{y}-01-01", hi_y)
            yr_rows.append({"model": cname, "year": str(y), **my})
    pd.DataFrame(yr_rows).to_csv(WORK_DIR / "yearly_breakdown.csv", index=False, encoding="utf-8-sig")

    # 2. Extrema Top-5 wins & Top-5 losses + All Preempt Swaps raw K-line Audit
    audit_frames = []
    for tag, r_obj, strat_filter in [
        ("BASE_V33", res_aligned["BASE_V33"]["trades"], None),
        ("B8_E2_PUREZF_T1O_YV3", res_aligned["B8_E2_PUREZF_T1O_YV3"]["trades"], ["E2"]),
        ("B9_E3_ZF_T1O_YV3", res_aligned["B9_E3_ZF_T1O_YV3"]["trades"], ["E3"]),
        ("B2b_E2_PUREZF_EOD_YV3", res_aligned["B2b_E2_PUREZF_EOD_YV3"]["trades"], ["E2"]),
        ("B8_E2_PUREZF_MOD2020", res_modern["B8_E2_PUREZF_T1O_YV3"]["trades"], ["E2"]),
    ]:
        sub = r_obj[r_obj["strat"].isin(strat_filter)].copy() if strat_filter else r_obj.copy()
        if sub.empty:
            continue
        top5 = sub.sort_values("ret", ascending=False).head(5).assign(audit_group=f"{tag}_TOP5_WIN")
        bot5 = sub.sort_values("ret", ascending=True).head(5).assign(audit_group=f"{tag}_TOP5_LOSS")
        audit_frames.extend([top5, bot5])
    # Add all swaps from B8_E2_PUREZF_T1O_YV3 & B7_BOTH_PUREZF_T1O_YV3
    for tag in ("B8_E2_PUREZF_T1O_YV3", "B7_BOTH_PUREZF_T1O_YV3"):
        tr = res_aligned[tag]["trades"]
        swp_tr = tr[tr["exit_reason"].str.startswith("YIELD_0925_TO_")].copy()
        if not swp_tr.empty:
            audit_frames.append(swp_tr.assign(audit_group=f"{tag}_SWAPS"))

    audit_df = pd.concat(audit_frames, ignore_index=True)
    raw_map = load_raw_kline_map(set(audit_df["ticker"].astype(str)))

    kline_rows = []
    for r in audit_df.itertuples(index=False):
        tk = str(r.ticker)
        m = hub["t2m"][tk]
        b_id = int(hub["board_id"][m])
        lim_pct = 20.0 if b_id in (2, 3) else 10.0
        ksig = raw_map.get((tk, str(r.signal_date)), {})
        kent = raw_map.get((tk, str(r.entry_date)), {})
        kex = raw_map.get((tk, str(r.exit_date)), {})

        ent_exp_px = kent.get("open_adj" if r.entry_hhmm == 925 else "close_adj", np.nan)
        ent_px_diff = abs(float(ent_exp_px) - float(r.entry_adj_px)) if np.isfinite(ent_exp_px) else np.nan
        if r.exit_hhmm == 925:
            ex_exp_px = kex.get("open_adj", np.nan)
            ex_px_ok = np.isfinite(ex_exp_px) and abs(ex_exp_px - r.exit_adj_px) < 1e-3
        elif r.exit_hhmm in (1500, 1455):
            ex_exp_px = kex.get("close_adj", np.nan)
            ex_px_ok = np.isfinite(ex_exp_px) and abs(ex_exp_px - r.exit_adj_px) < 1e-3
        else:
            # 1430 intraday TP hit: must lie cleanly inside [low_adj, high_adj]
            lo_a, hi_a = kex.get("low_adj", np.nan), kex.get("high_adj", np.nan)
            ex_exp_px = hi_a
            ex_px_ok = np.isfinite(lo_a) and (lo_a - 1e-3 <= r.exit_adj_px <= hi_a + 1e-3)

        ent_one_line_zt = bool(
            kent.get("pct_chg", 0.0) >= (lim_pct - 0.15)
            and abs(kent.get("high", 0.0) - kent.get("low", 1.0)) < 1e-6
        )
        ex_one_line_dt = bool(
            kex.get("pct_chg", 0.0) <= -(lim_pct - 0.15)
            and abs(kex.get("high", 0.0) - kex.get("low", 1.0)) < 1e-6
        )
        sig_st = bool(hub["is_st"][r.sig_t, m])
        ent_st = bool(hub["is_st"][r.ent_t, m])
        last_d = str(hub["dates"][int(hub["last_idx"][m])]) if hub["last_idx"][m] >= 0 else ""
        t_plus_1_ok = (r.ex_t > r.ent_t) and ((r.ent_t == r.sig_t + 1) if r.entry_hhmm == 925 else (r.ent_t == r.sig_t))

        kline_rows.append({
            "audit_group": r.audit_group,
            "strat": r.strat,
            "ticker": tk,
            "name": r.name,
            "signal_date": r.signal_date,
            "entry_date": r.entry_date,
            "entry_hhmm": r.entry_hhmm,
            "exit_date": r.exit_date,
            "exit_hhmm": r.exit_hhmm,
            "hold_days": r.hold_days,
            "ret_pct": r.ret_pct,
            "exit_reason": r.exit_reason,
            "sim_entry_adj": round(float(r.entry_adj_px), 4),
            "raw_entry_adj": round(float(ent_exp_px), 4) if np.isfinite(ent_exp_px) else np.nan,
            "entry_px_diff": round(float(ent_px_diff), 6) if np.isfinite(ent_px_diff) else np.nan,
            "sim_exit_adj": round(float(r.exit_adj_px), 4),
            "raw_exit_ok": bool(ex_px_ok),
            "entry_amt_wan": round(kent.get("amount", 0.0) / 1e4, 1),
            "entry_pct_chg": round(kent.get("pct_chg", 0.0), 2),
            "exit_pct_chg": round(kex.get("pct_chg", 0.0), 2),
            "ent_one_line_zt_illusion": ent_one_line_zt,
            "ex_one_line_dt_lock": ex_one_line_dt,
            "pit_is_st": bool(sig_st or ent_st),
            "last_bar_date": last_d,
            "delist_safe": bool(last_d == "" or str(r.exit_date) <= last_d),
            "t_plus_1_ok": bool(t_plus_1_ok),
        })
    kdf = pd.DataFrame(kline_rows)
    kdf.to_csv(WORK_DIR / "extrema_kline_audit.csv", index=False, encoding="utf-8-sig")

    # 3. Preempt Swap Counterfactual (for B8_E2_PUREZF_T1O_YV3: what if the swap hadn't happened?)
    b8_res = res_aligned["B8_E2_PUREZF_T1O_YV3"]
    b8_tr = b8_res["trades"]
    # Compare B8_E2_PUREZF_T1O_YV3 (6Y=51.06x) vs exact same E2_PUREZF_T1O with NO yield (A5=10.74x) vs yield S1/S3 only
    r_a5_pzf = fe.run_single_slot_sim(hub, v3_sigs, v3_tags, "2021-01-04", "2026-11-27", "PURE_TIME_NO_SL", rt_bps=30, e2_q=qs["e2_pzf_t1o"], arch="ARCH_A", prio_order=("E2",))
    r_ys1s3_pzf = fe.run_single_slot_sim(hub, v3_sigs, v3_tags, "2021-01-04", "2026-11-27", "PURE_TIME_NO_SL", rt_bps=30, e2_q=qs["e2_pzf_t1o"], arch="ARCH_B", prio_order=("E2",), yield_swing_to=("S1", "S3"))

    swap_rows = []
    for sw in b8_res["preempt_swaps"]:
        dt = sw["date"]
        # Find the E2 trade that exited on dt and the V3 trade that entered on dt
        e2_leg = b8_tr[(b8_tr["exit_date"] == dt) & (b8_tr["strat"] == "E2")]
        v3_leg = b8_tr[(b8_tr["entry_date"] == dt) & (b8_tr["strat"] == sw["to_strat"])]
        r_e2 = float(e2_leg["ret"].iloc[0]) if not e2_leg.empty else 0.0
        r_v3 = float(v3_leg["ret"].iloc[0]) if not v3_leg.empty else 0.0
        comb = ((1.0 + r_e2) * (1.0 + r_v3) - 1.0) * 100.0
        # Counterfactual: what would E2_PUREZF have done standalone from same signal_date?
        swap_rows.append({
            "swap_date": dt,
            "sold_e2_code": sw["sold_code"],
            "e2_leg_ret_pct": round(r_e2 * 100.0, 2),
            "to_v3_strat": sw["to_strat"],
            "to_v3_code": sw["to_code"],
            "v3_leg_ret_pct": round(r_v3 * 100.0, 2),
            "combined_chain_pct": round(comb, 2),
        })

    # 4. E2 ex-top3 E2-trade ablation across NOPREANN & PURE_ZF
    ex3_e2_checks = {}
    for trk_lbl, col_k in [("ORIG", "e2_orig_t1o"), ("NOPREANN", "e2_zf_t1o"), ("PURE_ZF", "e2_pzf_t1o")]:
        q2 = qs[col_k]
        rf = fe.run_single_slot_sim(hub, v3_sigs, v3_tags, "2021-01-04", "2026-11-27", "PURE_TIME_NO_SL", rt_bps=30, e2_q=q2, arch="ARCH_B", prio_order=("E2",), yield_swing_to=("S1", "S3", "S2"))
        e2_only = rf["trades"][rf["trades"]["strat"] == "E2"].sort_values("ret", ascending=False)
        top3_sd = set(e2_only.head(3)["signal_date"].tolist())
        q2_minus3 = {t: [c for c in lst if str(hub["dates"][c["sig_t"]]) not in top3_sd] for t, lst in q2.items()}
        r_m3 = fe.run_single_slot_sim(hub, v3_sigs, v3_tags, "2021-01-04", "2026-11-27", "PURE_TIME_NO_SL", rt_bps=30, e2_q=q2_minus3, arch="ARCH_B", prio_order=("E2",), yield_swing_to=("S1", "S3", "S2"))
        ex3_e2_checks[trk_lbl] = {
            "full_6y": fe.compute_7metrics(rf, "2021-01-04", "2026-11-27")["mult"],
            "minus_top3_e2_6y": fe.compute_7metrics(r_m3, "2021-01-04", "2026-11-27")["mult"],
            "minus_top3_e2_oos": fe.compute_7metrics(r_m3, "2025-01-01", "2026-11-27")["mult"],
            "top3_e2_signal_dates": sorted(top3_sd),
        }

    # Summarize gate assertions
    n_k_err = int((kdf["entry_px_diff"] > 1e-3).sum() + (~kdf["raw_exit_ok"]).sum() + kdf["ent_one_line_zt_illusion"].sum() + kdf["pit_is_st"].sum() + (~kdf["delist_safe"]).sum() + (~kdf["t_plus_1_ok"]).sum())
    n_ldt_ex = int(kdf["ex_one_line_dt_lock"].sum())
    n_seq_err = sum(0 if x["all_legal"] else 1 for x in seq_audits)

    gates_summary = {
        "n_kline_rows_audited": int(len(kdf)),
        "kline_hard_errors": n_k_err,
        "exit_one_line_dt_locks": n_ldt_ex,
        "sequence_t1_checks": seq_audits,
        "sequence_hard_errors": int(n_seq_err),
        "preempt_yield_ablation_purezf": {
            "A5_NoYield_6Y": fe.compute_7metrics(r_a5_pzf, "2021-01-04", "2026-11-27")["mult"],
            "B_Yield_S1S3_6Y": fe.compute_7metrics(r_ys1s3_pzf, "2021-01-04", "2026-11-27")["mult"],
            "B8_Yield_S1S3S2_6Y": fe.compute_7metrics(b8_res, "2021-01-04", "2026-11-27")["mult"],
            "swaps_detail": swap_rows,
        },
        "ex_top3_e2_ablation": ex3_e2_checks,
        "rss_mb": dh.rss_mb(),
    }
    (WORK_DIR / "step3_gates.json").write_text(json.dumps(gates_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== STEP 3 GATES SUMMARY ===")
    print(f"  K-line audited rows: {len(kdf)} | hard_errors={n_k_err} | ex_limit_down_locks={n_ldt_ex}")
    print(f"  Sequence T+1 checks: {len(seq_audits)} models | hard_errors={n_seq_err}")
    print("  Preempt Yield Ablation (PURE_ZF):", gates_summary["preempt_yield_ablation_purezf"])
    print("  Ex-Top3 E2 Ablation:", ex3_e2_checks)
    print(f"  [Step 3 Complete in {time.time()-t0:.1f}s] RSS={dh.rss_mb()} MB")


if __name__ == "__main__":
    main()
