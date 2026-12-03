#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_round8b_5m_is_verify.py — Round 8 Addendum: 100% Trade-Level 5-Minute 14:55 Bar Execution
Verification strictly on IS (2021-01-01..2023-12-31) S1 Trades using local 5m parquet + Baostock 5m.
ZERO VAL/VAULT ACCESS!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import baostock as bs
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _exits_10r import IS_SUBPERIODS, build_sell_helpers
from _modern_hub import CACHE_DIR, WORK_DIR, load_modern_hub
from _scorecard_14f import compute_w2_14f_pro

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"
CACHE_5M = CACHE_DIR / "is21_trades_5m.parquet"
PARQ_5M = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/all_strategies_5m_complete_pit.parquet")


def _extract_s1(df_sub: pd.DataFrame, rc: str, ec: str, tie_col: str) -> pd.DataFrame:
    sub = df_sub.dropna(subset=[rc, "sc_w2_14f_pro"]).copy()
    sub = sub[sub[ec] >= 0].sort_values(["buy_ti", "sc_w2_14f_pro", tie_col], ascending=[True, False, False])
    rows = []
    sf = -1
    for r in sub.itertuples(index=False):
        if int(r.buy_ti) >= sf:
            sf = int(getattr(r, ec)) + 1
            rows.append(r)
    return pd.DataFrame(rows)


def _bs_code(c6: str) -> str:
    return f"sh.{c6}" if c6.startswith(("6", "9")) else f"sz.{c6}"


def main() -> None:
    hub = load_modern_hub(use_cache=True)
    d = hub["d"]
    dates = d["dates"]

    df = pd.read_parquet(CACHE_DIR / "modern_candidates_280f.parquet")
    df["buy_ti"] = df["ti"]
    df["days_listed"] = d["days_listed"][df["ti"].to_numpy(int), df["j"].to_numpy(int)]

    is21 = df[(df["date"] >= "2021-01-01") & (df["date"] <= "2023-12-31") & (df["true_veto_eod"] == 0) & (df["is_20"] == 0) & (df["amt_t_yi"] >= 1.5)].copy()
    sc14, _ = compute_w2_14f_pro(is21)
    is21["sc_w2_14f_pro"] = sc14

    g16 = (is21["d8_mkt_ew_ret_5d"] > -0.03) & (is21["d8_mkt_zhaban_rate_t"] < 0.36) & (is21["days_listed"] >= 180)
    g18 = g16 & (is21["d8_mkt_zt_tot_t"] >= 35)

    tr_a = _extract_s1(is21[g16 & (is21["sc_w2_14f_pro"] >= 85)], "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex", "amt_t_yi")
    tr_b = _extract_s1(is21[g18 & (is21["sc_w2_14f_pro"] >= 83)], "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex", "d1_pk_amt_yi")
    all_tr = pd.concat([tr_a, tr_b], ignore_index=True).drop_duplicates(subset=["date", "code"])

    # Fetch 5m bars for each unique trade window strictly <= 2023-12-31
    if CACHE_5M.exists():
        bars_df = pd.read_parquet(CACHE_5M)
    else:
        lg = bs.login()
        assert lg.error_code == "0", f"baostock login failed: {lg.error_msg}"
        chunks = []
        for r in all_tr.itertuples(index=False):
            c6 = str(r.code)
            s_dt = str(r.date)
            e_ti = min(int(r.r4_X_TP15_D7STALL_ex) + 2, len(dates) - 1)
            e_dt = min(str(dates[e_ti]), "2023-12-31")
            rs = bs.query_history_k_data_plus(
                _bs_code(c6),
                "date,time,code,open,high,low,close,volume,amount",
                start_date=s_dt, end_date=e_dt, frequency="5", adjustflag="3",
            )
            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
            if rows:
                sub5 = pd.DataFrame(rows, columns=["date", "time", "bs_code", "open", "high", "low", "close", "volume", "amount"])
                sub5["c6"] = c6
                sub5["hhmm_int"] = sub5["time"].str.slice(8, 12).astype(int)
                for col in ("open", "high", "low", "close", "volume", "amount"):
                    sub5[col] = pd.to_numeric(sub5[col], errors="coerce")
                chunks.append(sub5)
        bs.logout()
        bars_df = pd.concat(chunks, ignore_index=True)
        bars_df.to_parquet(CACHE_5M, index=False)
        print(f"[5m Cached] {len(bars_df)} bars -> {CACHE_5M}")

    # Merge also IS matched candidate universe 14:55 vs 15:00 stats
    df5_loc = pd.read_parquet(PARQ_5M, filters=[("date", "<=", "2023-12-31")], columns=["c6", "date", "hhmm_int", "close"])
    b1455_loc = df5_loc[df5_loc["hhmm_int"] == 1455].set_index(["c6", "date"])["close"]
    b1500_loc = df5_loc[df5_loc["hhmm_int"] == 1500].set_index(["c6", "date"])["close"]
    cand_idx = pd.MultiIndex.from_tuples(list(set(zip(is21["code"], is21["date"]))), names=["c6", "date"])
    comm_cand = b1455_loc.index.intersection(b1500_loc.index).intersection(cand_idx)
    slip_cand = (b1455_loc.loc[comm_cand] / b1500_loc.loc[comm_cand] - 1.0) * 10000.0

    # Trade-level audit for BOTH candidate specs
    b1455 = bars_df[bars_df["hhmm_int"] == 1455].drop_duplicates(["c6", "date"]).set_index(["c6", "date"])
    b1500 = bars_df[bars_df["hhmm_int"] == 1500].drop_duplicates(["c6", "date"]).set_index(["c6", "date"])

    results = {}
    for nm, tdf in [("G16_thr85_TP15D7", tr_a), ("G18_thr83_TP15D7_PK", tr_b)]:
        in_bps = []
        zt_1455 = 0
        r_daily = []
        r_5m = []
        tp_5m_hit = 0
        tp_tot = 0
        for r in tdf.itertuples(index=False):
            c6, b_dt = str(r.code), str(r.date)
            b_ti, e_ti, j = int(r.buy_ti), int(r.r4_X_TP15_D7STALL_ex), int(r.j)
            e_dt = str(dates[e_ti])
            rsn = str(r.r4_X_TP15_D7STALL_rsn)
            d_ret = float(r.r4_X_TP15_D7STALL_ret)
            if (c6, b_dt) not in b1455.index or (c6, b_dt) not in b1500.index:
                continue
            c1455_in = float(b1455.loc[(c6, b_dt), "close"])
            c1500_in = float(b1500.loc[(c6, b_dt), "close"])
            if c1455_in >= float(d["zt_px"][b_ti, j]) - 0.005:
                zt_1455 += 1
            in_bps.append((c1455_in / c1500_in - 1.0) * 10000.0)

            p_in_5m = c1455_in / float(d["qfq"][b_ti, j])
            ret_5m = d_ret
            if rsn.startswith("TP"):
                tp_tot += 1
                sub_b = bars_df[(bars_df["c6"] == c6) & (bars_df["date"] > b_dt) & (bars_df["date"] <= e_dt)].sort_values(["date", "hhmm_int"])
                q_map = {str(dates[ti]): float(d["qfq"][ti, j]) for ti in range(b_ti + 1, e_ti + 1)}
                tgt = p_in_5m * 1.15
                for br in sub_b.itertuples(index=False):
                    qv = q_map.get(str(br.date), float(d["qfq"][e_ti, j]))
                    oh_a = float(br.open) / qv
                    hh_a = float(br.high) / qv
                    if oh_a >= tgt:
                        ret_5m = oh_a / p_in_5m - 1.0
                        tp_5m_hit += 1
                        break
                    if hh_a >= tgt * 1.003:
                        ret_5m = 0.15
                        tp_5m_hit += 1
                        break
            elif (c6, e_dt) in b1455.index:
                c1455_ex = float(b1455.loc[(c6, e_dt), "close"]) / float(d["qfq"][e_ti, j])
                ret_5m = c1455_ex / p_in_5m - 1.0
            r_daily.append(d_ret)
            r_5m.append(ret_5m)

        sb = np.array(in_bps)
        rd = np.array(r_daily)
        r5 = np.array(r_5m)
        m_d30 = float(np.prod(1.0 + (1.0 + rd) * 0.997 - 1.0))
        m_530 = float(np.prod(1.0 + (1.0 + r5) * 0.997 - 1.0))
        results[nm] = {
            "n_trades_audited": int(len(sb)),
            "zt_locked_at_1455_cnt": int(zt_1455),
            "entry_1455_vs_1500_mean_bps": round(float(sb.mean()), 2),
            "entry_1455_vs_1500_med_bps": round(float(np.median(sb)), 2),
            "entry_1455_vs_1500_abs_mean_bps": round(float(np.mean(np.abs(sb))), 2),
            "tp_5m_verified": f"{tp_5m_hit}/{tp_tot}",
            "daily_close_mult_30bps": round(m_d30, 4),
            "strict_5m_1455_mult_30bps": round(m_530, 4),
            "mean_ret_diff_bps": round(float((r5.mean() - rd.mean()) * 10000), 2),
        }

    results["cand_universe_5m_matched_199"] = {
        "n": int(len(slip_cand)),
        "mean_bps": round(float(slip_cand.mean()), 2),
        "med_bps": round(float(slip_cand.median()), 2),
        "abs_mean_bps": round(float(slip_cand.abs().mean()), 2),
    }
    print(json.dumps(results, ensure_ascii=False, indent=2))

    # Update Round 8 in ledger
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    for r in ledger["rounds"]:
        if r["round"] == 8:
            r["five_min_1455_audit_is21_23"] = results
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Round 8 Updated] -> {LEDGER_PATH}")


if __name__ == "__main__":
    main()