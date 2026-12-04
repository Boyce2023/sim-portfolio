#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_gate5_raw_trunc.py — Independent Death Gate 5 Audit:
Raw a_daily/a_delisted_daily/Table1 audit for all 87 C2d trades + 2024-12-31 physical truncation check.
"""
from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 VIOLATION"

CRITIC_DIR = Path(__file__).resolve().parent
if str(CRITIC_DIR) not in sys.path:
    sys.path.insert(0, str(CRITIC_DIR))

import _critic_common as cc  # noqa: E402


def audit_raw_trades(trades_map: dict[str, pd.DataFrame]) -> dict[str, Any]:
    DATA_DIR = cc.SIM_DIR / "data"
    A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
    A_DELIST_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
    T1_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"

    need_tickers, need_codes, need_dates = set(), set(), set()
    for df_t in trades_map.values():
        df_t["code"] = df_t["code"].astype(str).str.zfill(6)
        need_tickers.update(df_t["ticker"].astype(str).tolist())
        need_codes.update(df_t["code"].astype(str).tolist())
        need_dates.update(df_t["signal_date"].astype(str).tolist())
        need_dates.update(df_t["entry_date"].astype(str).tolist())
        need_dates.update(df_t["exit_date"].astype(str).tolist())

    cols_px = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    parts = [ds.dataset(A_DAILY_PQ).scanner(columns=cols_px, filter=ds.field("ticker").isin(sorted(need_tickers)) & (ds.field("date") <= pd.Timestamp("2026-12-02"))).to_table().to_pandas()]
    parts[0]["dl"] = 0
    if A_DELIST_PQ.exists():
        raw_del = ds.dataset(A_DELIST_PQ).scanner(columns=cols_px, filter=ds.field("ticker").isin(sorted(need_tickers)) & (ds.field("date") <= pd.Timestamp("2026-12-02"))).to_table().to_pandas()
        if not raw_del.empty:
            raw_del["dl"] = 1
            parts.append(raw_del)
    raw = pd.concat(parts, ignore_index=True)
    raw["dt"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    raw = raw.sort_values(["ticker", "dt", "dl"], kind="mergesort").drop_duplicates(["ticker", "dt"], keep="first").reset_index(drop=True)
    raw["adj_u"] = np.where(raw["adj_close"].notna() & (raw["adj_close"] > 0), raw["adj_close"], raw["close"])
    raw["scale"] = raw["adj_u"] / raw["close"]
    raw["adj_open"] = raw["open"] * raw["scale"]
    raw = raw.sort_values(["ticker", "dt"]).reset_index(drop=True)
    raw["prev_adj_close"] = raw.groupby("ticker")["adj_u"].shift(1)
    px_map = {
        (str(r.ticker), str(r.dt)): {
            "open": float(r.open), "high": float(r.high), "low": float(r.low),
            "adj_open": float(r.adj_open), "adj_close": float(r.adj_u),
            "prev_adj_close": float(r.prev_adj_close) if pd.notna(r.prev_adj_close) else np.nan,
            "volume": float(r.volume) if pd.notna(r.volume) else 0.0,
        }
        for r in raw.itertuples(index=False)
    }
    del raw, parts
    gc.collect()

    t1 = ds.dataset(T1_PQ).scanner(
        columns=["date", "code6", "is_st", "is_yizi", "is_dt"],
        filter=ds.field("code6").isin(sorted(need_codes)) & ds.field("date").isin(sorted(need_dates)),
    ).to_table().to_pandas()
    t1_map = {(str(r.code6).zfill(6), str(r.date)[:10]): {"is_st": bool(r.is_st), "is_yizi": bool(r.is_yizi), "is_dt": bool(r.is_dt)} for r in t1.itertuples(index=False)}
    del t1
    gc.collect()

    c_buy, c_sell = 0.00125, 0.00175
    audit_res = {}
    for nm, df_t in trades_map.items():
        max_px_err, max_ret_err = 0.0, 0.0
        viol = {"st": 0, "susp": 0, "yizi_buy": 0, "dt_sell": 0, "same_day": 0}
        bad_rows = []
        prev_ex = ""
        for idx, r in enumerate(df_t.itertuples(index=False)):
            tk, c6 = str(r.ticker), str(r.code).zfill(6)
            sd, ed, xd = str(r.signal_date), str(r.entry_date), str(r.exit_date)
            if prev_ex and ed <= prev_ex:
                viol["same_day"] += 1
                bad_rows.append({"idx": idx, "issue": "SAME_DAY", "tk": tk, "ed": ed, "prev_ex": prev_ex})
            prev_ex = xd
            pe, px = px_map.get((tk, ed)), px_map.get((tk, xd))
            if pe is None or px is None or pe["volume"] <= 0 or px["volume"] <= 0 or pe["open"] <= 0 or px["open"] <= 0:
                viol["susp"] += 1
                bad_rows.append({"idx": idx, "issue": "SUSP_OR_MISSING", "tk": tk, "ed": ed, "xd": xd})
                continue
            raw_in = pe["adj_open"]
            raw_ex = px["adj_close"] if str(r.exit_reason) == "HOLDING_OPEN_EOD" else px["adj_open"]
            raw_ret = (raw_ex * (1.0 - c_sell)) / (raw_in * (1.0 + c_buy)) - 1.0
            e_px = max(abs(raw_in - float(r.entry_adj_px)) / max(raw_in, 1e-9), abs(raw_ex - float(r.exit_adj_px)) / max(raw_ex, 1e-9))
            e_rt = abs(raw_ret - float(r.ret))
            max_px_err = max(max_px_err, e_px)
            max_ret_err = max(max_ret_err, e_rt)

            ts, te, tx = t1_map.get((c6, sd)), t1_map.get((c6, ed)), t1_map.get((c6, xd))
            if (ts and ts["is_st"]) or (te and te["is_st"]):
                viol["st"] += 1
                bad_rows.append({"idx": idx, "issue": "ST", "tk": tk, "sd": sd, "ed": ed})
            lim = 0.20 if c6.startswith(("30", "688", "689")) else 0.10
            if te and te["is_yizi"]:
                viol["yizi_buy"] += 1
                bad_rows.append({"idx": idx, "issue": "T1_YIZI_BUY", "tk": tk, "ed": ed})
            elif np.isfinite(pe["prev_adj_close"]) and pe["prev_adj_close"] > 0:
                if abs(pe["high"] - pe["low"]) <= 1e-4 and (pe["adj_open"] / pe["prev_adj_close"] - 1.0) >= lim - 0.005:
                    viol["yizi_buy"] += 1
                    bad_rows.append({"idx": idx, "issue": "RAW_YIZI_BUY", "tk": tk, "ed": ed})
            if str(r.exit_reason) != "HOLDING_OPEN_EOD":
                if np.isfinite(px["prev_adj_close"]) and px["prev_adj_close"] > 0:
                    if abs(px["high"] - px["low"]) <= 1e-4 and (px["adj_open"] / px["prev_adj_close"] - 1.0) <= -(lim - 0.005):
                        viol["dt_sell"] += 1
                        bad_rows.append({"idx": idx, "issue": "RAW_DT_SELL", "tk": tk, "xd": xd})
        audit_res[nm] = {
            "n_trades": int(len(df_t)),
            "max_rel_px_err": float(max_px_err),
            "max_ret_err": float(max_ret_err),
            **viol,
            "bad_rows": bad_rows,
            "passed": (max_px_err < 1e-6 and max_ret_err < 1e-6 and sum(viol.values()) == 0),
        }
    return audit_res


def audit_truncation_20241231() -> dict[str, Any]:
    # 1. Run full environment up to 2024-12-31 AND full 2026-12-02
    hub_f, siphon_f, dfs_f, tags_f, slim_f = cc.load_critic_env("full")
    sc_p1_f = cc.compute_scores(dfs_f, use_s3_ps4=False, use_s4_dm=False)
    sc_c2_f = cc.compute_scores(dfs_f, use_s3_ps4=True, use_s4_dm=True)
    q_p1_f = cc.build_queues(dfs_f, hub_f, sc_p1_f)
    q_c2_f = cc.build_queues(dfs_f, hub_f, sc_c2_f)

    r_full_p1 = cc.run_param_harv_sim(hub_f, siphon_f, q_p1_f, tags_f, slim_f, cc.IS_LO, cc.VLT_HI, 30.0, cc.THRS0, False)
    r_full_c2d = cc.run_param_harv_sim(hub_f, siphon_f, q_c2_f, tags_f, slim_f, cc.IS_LO, cc.VLT_HI, 30.0, cc.THRS0, True)

    r_win24_p1 = cc.run_param_harv_sim(hub_f, siphon_f, q_p1_f, tags_f, slim_f, cc.IS_LO, "2024-12-31", 30.0, cc.THRS0, False)
    r_win24_c2d = cc.run_param_harv_sim(hub_f, siphon_f, q_c2_f, tags_f, slim_f, cc.IS_LO, "2024-12-31", 30.0, cc.THRS0, True)

    ref_s3_pairs = dict(zip(
        zip(dfs_f["S3"].loc[dfs_f["S3"]["date"].astype(str) <= "2024-12-31", "date"].astype(str),
            dfs_f["S3"].loc[dfs_f["S3"]["date"].astype(str) <= "2024-12-31", "ticker"].astype(str)),
        sc_c2_f["S3"][dfs_f["S3"]["date"].astype(str) <= "2024-12-31"].tolist(),
    ))
    ref_s4_pairs = dict(zip(
        zip(dfs_f["S4"].loc[dfs_f["S4"]["date"].astype(str) <= "2024-12-31", "date"].astype(str),
            dfs_f["S4"].loc[dfs_f["S4"]["date"].astype(str) <= "2024-12-31", "ticker"].astype(str)),
        sc_c2_f["S4"][dfs_f["S4"]["date"].astype(str) <= "2024-12-31"].tolist(),
    ))
    m_24 = r_full_c2d["dates"] <= "2024-12-31"
    ref_dr = {
        "P1": {"full_pre24": r_full_p1["daily_ret"][m_24][:-1].copy(), "win24": r_win24_p1["daily_ret"].copy(), "tr_full": r_full_p1["trades"].copy()},
        "C2d": {"full_pre24": r_full_c2d["daily_ret"][m_24][:-1].copy(), "win24": r_win24_c2d["daily_ret"].copy(), "tr_full": r_full_c2d["trades"].copy()},
    }
    del hub_f, siphon_f, dfs_f, tags_f, slim_f
    gc.collect()

    # 2. Load strictly truncated <= 2024-12-31 environment
    hub_t, siphon_t, dfs_t, tags_t, slim_t = cc.load_critic_env("trunc")
    sc_p1_t = cc.compute_scores(dfs_t, use_s3_ps4=False, use_s4_dm=False)
    sc_c2_t = cc.compute_scores(dfs_t, use_s3_ps4=True, use_s4_dm=True)

    s3_sc_diff = max(abs(float(v) - float(ref_s3_pairs[(str(d), str(tk))])) for d, tk, v in zip(dfs_t["S3"]["date"], dfs_t["S3"]["ticker"], sc_c2_t["S3"]))
    s4_sc_diff = max(abs(float(v) - float(ref_s4_pairs[(str(d), str(tk))])) for d, tk, v in zip(dfs_t["S4"]["date"], dfs_t["S4"]["ticker"], sc_c2_t["S4"]))

    q_p1_t = cc.build_queues(dfs_t, hub_t, sc_p1_t, end_cutoff="2024-12-31")
    q_c2_t = cc.build_queues(dfs_t, hub_t, sc_c2_t, end_cutoff="2024-12-31")
    r_tr_p1 = cc.run_param_harv_sim(hub_t, siphon_t, q_p1_t, tags_t, slim_t, cc.IS_LO, "2024-12-31", 30.0, cc.THRS0, False)
    r_tr_c2d = cc.run_param_harv_sim(hub_t, siphon_t, q_c2_t, tags_t, slim_t, cc.IS_LO, "2024-12-31", 30.0, cc.THRS0, True)

    trunc_diffs = {}
    for nm, r_t in [("P1", r_tr_p1), ("C2d", r_tr_c2d)]:
        same_win_diff = float(np.max(np.abs(r_t["daily_ret"] - ref_dr[nm]["win24"])))
        pre_term_diff = float(np.max(np.abs(r_t["daily_ret"][:-1] - ref_dr[nm]["full_pre24"])))
        tr_t = r_t["trades"][r_t["trades"]["exit_date"] <= "2024-12-30"]
        tr_f = ref_dr[nm]["tr_full"][ref_dr[nm]["tr_full"]["exit_date"] <= "2024-12-30"]
        tr_ret_diff = float(np.max(np.abs(tr_t["ret"].to_numpy() - tr_f["ret"].to_numpy()))) if len(tr_t) == len(tr_f) else 999.0
        trunc_diffs[nm] = {
            "n_days": int(len(r_t["dates"])),
            "same_horizon_969d_dr_diff": same_win_diff,
            "vs_full_pre_terminal_968d_dr_diff": pre_term_diff,
            "closed_trades_le_20241230_n": int(len(tr_t)),
            "closed_trades_max_ret_diff": tr_ret_diff,
        }

    return {
        "cutoff": "2024-12-31",
        "s3_dm_puresafe4_score_diff": s3_sc_diff,
        "s4_dm_poison_score_diff": s4_sc_diff,
        "models": trunc_diffs,
        "passed": bool(s3_sc_diff == 0.0 and s4_sc_diff == 0.0 and all(v["same_horizon_969d_dr_diff"] <= 1e-12 and v["vs_full_pre_terminal_968d_dr_diff"] <= 1e-12 and v["closed_trades_max_ret_diff"] <= 1e-12 for v in trunc_diffs.values())),
    }


def main() -> None:
    t0 = time.time()
    # Build fresh trades_map for P1 and C2d
    hub, siphon, dfs, tags, slim_ctx = cc.load_critic_env("full")
    sc_p1 = cc.compute_scores(dfs, use_s3_ps4=False, use_s4_dm=False)
    sc_c2 = cc.compute_scores(dfs, use_s3_ps4=True, use_s4_dm=True)
    r_p1 = cc.run_param_harv_sim(hub, siphon, cc.build_queues(dfs, hub, sc_p1), tags, slim_ctx, use_harv=False)
    r_c2d = cc.run_param_harv_sim(hub, siphon, cc.build_queues(dfs, hub, sc_c2), tags, slim_ctx, use_harv=True)
    trades_map = {"P1": r_p1["trades"].copy(), "C2d": r_c2d["trades"].copy()}
    del hub, siphon, dfs, tags, slim_ctx, r_p1, r_c2d
    gc.collect()

    raw_audit = audit_raw_trades(trades_map)
    trunc_audit = audit_truncation_20241231()

    # Run verify_astock_rd_gate.py on Wave 5 directory
    gate_cmd = [sys.executable, str(cc.SIM_DIR / "scripts/verify_astock_rd_gate.py"), str(cc.W5_DIR)]
    gp = subprocess.run(gate_cmd, capture_output=True, text=True)

    payload = {
        "gate5_raw_parquet_audit": raw_audit,
        "gate5_truncation_20241231": trunc_audit,
        "wave5_rd_gate_exit": int(gp.returncode),
        "wave5_rd_gate_stdout": gp.stdout.strip(),
        "rss_mb": cc.rss_mb(),
        "elapsed_s": round(time.time() - t0, 2),
    }
    (cc.CRITIC_DIR / "_tmp_g5.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Gate 5 Complete] C2d_raw_pass={raw_audit['C2d']['passed']} (px_err={raw_audit['C2d']['max_rel_px_err']:.2e}, ret_err={raw_audit['C2d']['max_ret_err']:.2e}) | trunc_pass={trunc_audit['passed']} | rd_gate_exit={gp.returncode} | RSS={cc.rss_mb()} MB")
    assert cc.rss_mb() <= 1800.0


if __name__ == "__main__":
    main()
