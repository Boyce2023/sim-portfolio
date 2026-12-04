#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step6a_audit.py — Multi-Phase Isolated Audits (Raw Parquet + 2024-12-31 Truncation + Size Guard) with Peak RSS <= 1500 MB."""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from _w7b_common import CACHE_DIR, DATA_DIR, FULL_START, IS_LO, STOCK_PQ, W7B_DIR, load_parquet_smart, rss_mb
from _w7b_scorecard import compute_w7b_pillars
from _w7b_sim import precompute_swing_outcomes, run_single_slot_w7b
from _w7b_merge_helper import build_p1_v3_queues, build_w7b_swing_queue, load_p1_base, run_w7b_merged_sim

assert "yfinance" not in sys.modules, "D12 VIOLATION"

BASE_V3_TH = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
TMP_AUD = Path("/tmp/w7b_audit_tmp")


def phase_raw() -> None:
    TMP_AUD.mkdir(parents=True, exist_ok=True)
    a_daily = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
    a_delist = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
    tr_map = {
        "trades_standalone_best": pd.read_csv(W7B_DIR / "trades_standalone_best.csv"),
        "trades_merged_best": pd.read_csv(W7B_DIR / "trades_merged_best.csv"),
        "trades_p1_base": pd.read_csv(W7B_DIR / "trades_p1_base.csv"),
    }
    need_tickers, need_codes, need_dates = set(), set(), set()
    for df_t in tr_map.values():
        df_t["code"] = df_t["code"].astype(str).str.zfill(6)
        need_tickers.update(df_t["ticker"].astype(str).tolist())
        need_codes.update(df_t["code"].astype(str).tolist())
        sd_col = "signal_date" if "signal_date" in df_t.columns else "sig_date"
        need_dates.update(df_t[sd_col].astype(str).tolist())
        need_dates.update(df_t["entry_date"].astype(str).tolist())
        need_dates.update(df_t["exit_date"].astype(str).tolist())

    cols_px = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    t_set = set(need_tickers)
    parts = []
    for p_path, dl_flag in [(a_daily, 0), (a_delist, 1)]:
        if not p_path.exists():
            continue
        for bi, batch in enumerate(pq.ParquetFile(p_path).iter_batches(batch_size=180_000, columns=cols_px)):
            b = batch.to_pandas()
            del batch
            b = b[b["ticker"].astype(str).isin(t_set)]
            if not b.empty:
                b["dt"] = pd.to_datetime(b["date"]).dt.strftime("%Y-%m-%d")
                b = b[b["dt"] <= "2026-12-02"]
                if not b.empty:
                    b["dl"] = dl_flag
                    parts.append(b)
            if bi % 10 == 9:
                pa.default_memory_pool().release_unused()
    pa.default_memory_pool().release_unused()
    raw = pd.concat(parts, ignore_index=True)
    raw = raw.sort_values(["ticker", "dt", "dl"], kind="mergesort").drop_duplicates(["ticker", "dt"], keep="first").reset_index(drop=True)
    raw["adj_u"] = np.where(raw["adj_close"].notna() & (raw["adj_close"] > 0), raw["adj_close"], raw["close"])
    raw["adj_open"] = raw["open"] * (raw["adj_u"] / raw["close"])
    raw = raw.sort_values(["ticker", "dt"]).reset_index(drop=True)
    raw["prev_adj_close"] = raw.groupby("ticker")["adj_u"].shift(1)
    px_map = {
        (str(r.ticker), str(r.dt)): {
            "high": float(r.high), "low": float(r.low), "adj_open": float(r.adj_open),
            "adj_close": float(r.adj_u), "prev_adj_close": float(r.prev_adj_close) if pd.notna(r.prev_adj_close) else np.nan,
            "volume": float(r.volume) if pd.notna(r.volume) else 0.0,
        }
        for r in raw.itertuples(index=False)
    }
    del raw, parts; gc.collect()

    t1 = ds.dataset(STOCK_PQ).scanner(
        columns=["date", "code6", "is_st", "is_yizi"],
        filter=ds.field("code6").isin(sorted(need_codes)) & ds.field("date").isin(sorted(need_dates)),
    ).to_table().to_pandas()
    t1_map = {(str(r.code6).zfill(6), str(r.date)[:10]): {"is_st": bool(r.is_st), "is_yizi": bool(r.is_yizi)} for r in t1.itertuples(index=False)}
    del t1; gc.collect()

    c_buy, c_sell = 0.00125, 0.00175
    out_audit: dict[str, Any] = {}
    for nm, df_t in tr_map.items():
        sd_col = "signal_date" if "signal_date" in df_t.columns else "sig_date"
        pin_col = "entry_adj_px" if "entry_adj_px" in df_t.columns else "p_in"
        pex_col = "exit_adj_px" if "exit_adj_px" in df_t.columns else "p_ex"
        max_px_err, max_ret_err = 0.0, 0.0
        viol = {"st": 0, "susp": 0, "yizi_buy": 0, "dt_sell": 0, "same_day": 0}
        prev_ex_t, prev_ex_d = -999, ""
        for r in df_t.itertuples(index=False):
            tk, c6 = str(r.ticker), str(r.code).zfill(6)
            sd, ed, xd = str(getattr(r, sd_col)), str(r.entry_date), str(r.exit_date)
            ent_t, ex_t = int(r.ent_t), int(r.ex_t)
            if prev_ex_t >= 0 and (ent_t <= prev_ex_t or ed <= prev_ex_d):
                viol["same_day"] += 1
            prev_ex_t, prev_ex_d = ex_t, xd
            pe, px = px_map.get((tk, ed)), px_map.get((tk, xd))
            if pe is None or px is None or pe["volume"] <= 0 or px["volume"] <= 0:
                viol["susp"] += 1
                continue
            raw_in = pe["adj_open"]
            raw_ex = px["adj_close"] if str(r.exit_reason) == "HOLDING_OPEN_EOD" else px["adj_open"]
            raw_ret = (raw_ex * (1.0 - c_sell)) / (raw_in * (1.0 + c_buy)) - 1.0
            max_px_err = max(max_px_err, abs(raw_in - float(getattr(r, pin_col))) / max(raw_in, 1e-9), abs(raw_ex - float(getattr(r, pex_col))) / max(raw_ex, 1e-9))
            max_ret_err = max(max_ret_err, abs(raw_ret - float(r.ret)))
            ts, te = t1_map.get((c6, sd)), t1_map.get((c6, ed))
            if (ts and ts["is_st"]) or (te and te["is_st"]):
                viol["st"] += 1
            if te and te["is_yizi"]:
                viol["yizi_buy"] += 1
            lim = 0.20 if c6.startswith(("30", "688", "689")) else 0.10
            if str(r.exit_reason) != "HOLDING_OPEN_EOD" and np.isfinite(px["prev_adj_close"]) and px["prev_adj_close"] > 0:
                if abs(px["high"] - px["low"]) <= 1e-4 and (px["adj_open"] / px["prev_adj_close"] - 1.0) <= -(lim - 0.005):
                    viol["dt_sell"] += 1
        out_audit[nm] = {"n": int(len(df_t)), "max_rel_px_err": max_px_err, "max_ret_err": max_ret_err, **viol}
        assert max_px_err < 1e-6 and max_ret_err < 1e-6 and sum(viol.values()) == 0
    (TMP_AUD / "raw.json").write_text(json.dumps({"raw_audit": out_audit, "rss_mb": rss_mb()}, indent=2), encoding="utf-8")
    print(f"[raw] PASS max_px_err={max(v['max_rel_px_err'] for v in out_audit.values()):.2e} RSS={rss_mb()} MB", flush=True)


def phase_trunc_pool(tag: str) -> None:
    locked = json.loads((W7B_DIR / "r9_locked_params.json").read_text(encoding="utf-8"))
    t1_cfg, t2_cfg = locked["track1_standalone"], locked["track2_merged_joint_s3"]
    pfx = "isval" if tag == "iv" else "trunc2024"
    pool = load_parquet_smart(CACHE_DIR / f"pool_{pfx}.parquet")
    fwd = load_parquet_smart(CACHE_DIR / f"fwd_{pfx}.parquet")
    cal = pd.read_parquet(CACHE_DIR / ("cal_full.parquet" if tag == "iv" else "cal_trunc2024.parquet"))
    sc_b = compute_w7b_pillars(pool, "MODE_B", True, t1_cfg["weights"])
    sc_a = compute_w7b_pillars(pool, "MODE_A", True, t2_cfg["weights"])
    pool["sc_b"], pool["tie_b"] = sc_b["sc_w7b"], sc_b["tie_w7b"]
    pool["sc_a"], pool["tie_a"] = sc_a["sc_w7b"], sc_a["tie_w7b"]

    out_b = precompute_swing_outcomes(pool, fwd, "MODE_B", t1_cfg["exit_cfg"])
    r_t1 = run_single_slot_w7b(pool, fwd, out_b, cal, "sc_b", float(t1_cfg["min_score"]), "tie_b", np.ones(len(pool), bool), IS_LO, "2024-12-27", 30.0)
    out_a = precompute_swing_outcomes(pool, fwd, "MODE_A", t2_cfg["exit_cfg"])

    m27 = pool["sig_date"].astype(str) <= "2024-12-27"
    pool.loc[m27, ["sig_date", "ticker", "sc_b", "sc_a"]].to_parquet(TMP_AUD / f"scores_{tag}.parquet", index=False)
    keep_cols = ["sig_date", "t1_date", "t2_date", "ticker", "code6", "name", "best_sub_id", "t1_op_ret", "t2_op_ret", "amt_yi", "is_20cm", "pol_macro_amp", "sc_a", "tie_a"]
    mk = m27 & out_a["ok"].to_numpy(bool) & (pool["sc_a"] >= 66.0)
    pool.loc[mk, keep_cols].reset_index(drop=True).to_parquet(TMP_AUD / f"wslim_{tag}.parquet", index=False)
    out_a.loc[mk].reset_index(drop=True).to_parquet(TMP_AUD / f"oslim_{tag}.parquet", index=False)
    np.savez(TMP_AUD / f"t1_{tag}.npz", dates=np.asarray(r_t1["dates"], dtype="U10"), dr=r_t1["daily_ret"])
    (TMP_AUD / f"rss_t1_{tag}.txt").write_text(str(rss_mb()), encoding="utf-8")
    print(f"[trunc_{tag}] scores={int(m27.sum())} slim={int(mk.sum())} RSS={rss_mb()} MB", flush=True)


def phase_trunc_t2(tag: str) -> None:
    locked = json.loads((W7B_DIR / "r9_locked_params.json").read_text(encoding="utf-8"))
    t2_cfg = locked["track2_merged_joint_s3"]
    w_iv = pd.read_parquet(TMP_AUD / "wslim_iv.parquet")
    w_tr = pd.read_parquet(TMP_AUD / "wslim_tr.parquet")
    req_tks = sorted(set(w_iv["ticker"].astype(str)).union(set(w_tr["ticker"].astype(str))))
    w_df = w_iv if tag == "iv" else w_tr
    o_df = pd.read_parquet(TMP_AUD / f"oslim_{tag}.parquet")

    cutoff = "2026-12-02" if tag == "iv" else "2024-12-31"
    p1 = load_p1_base(cutoff, req_w7b_tickers=req_tks, include_vault=False)
    v3 = build_p1_v3_queues(p1, BASE_V3_TH)
    qw = build_w7b_swing_queue(w_df, o_df, p1["hub"], "sc_a", "tie_a", float(t2_cfg["min_score"]), "MODE_A")
    th2 = {**BASE_V3_TH, "W7B": float(t2_cfg["min_score"])}
    sim = run_w7b_merged_sim(p1, v3, qw, ("S1", "S2", "S3", "S4", "W7B"), FULL_START, "2024-12-31", 30.0, th2, 15, t2_cfg["exit_cfg"], t2_cfg["arb_mode"], t2_cfg["arb_params"], int(t2_cfg["swing_min_flat_days"]))
    np.savez(TMP_AUD / f"t2_{tag}.npz", dates=np.asarray(sim["dates"], dtype="U10"), dr=sim["daily_ret"])
    (TMP_AUD / f"rss_t2_{tag}.txt").write_text(str(rss_mb()), encoding="utf-8")
    print(f"[trunc_t2_{tag}] n_days={len(sim['dates'])} RSS={rss_mb()} MB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "raw", "pool_iv", "pool_tr", "t2_iv", "t2_tr"])
    args = ap.parse_args()
    if args.phase == "raw": return phase_raw()
    if args.phase == "pool_iv": return phase_trunc_pool("iv")
    if args.phase == "pool_tr": return phase_trunc_pool("tr")
    if args.phase == "t2_iv": return phase_trunc_t2("iv")
    if args.phase == "t2_tr": return phase_trunc_t2("tr")

    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    for ph in ("raw", "pool_iv", "pool_tr", "t2_iv", "t2_tr"):
        p = subprocess.run([sys.executable, __file__, "--phase", ph], cwd=str(W7B_DIR), env=env, check=False)
        if p.returncode != 0:
            raise SystemExit(p.returncode)

    raw_j = json.loads((TMP_AUD / "raw.json").read_text(encoding="utf-8"))
    s_iv = pd.read_parquet(TMP_AUD / "scores_iv.parquet")
    s_tr = pd.read_parquet(TMP_AUD / "scores_tr.parquet")
    pb_iv = dict(zip(zip(s_iv["sig_date"].astype(str), s_iv["ticker"].astype(str)), s_iv["sc_b"].astype(float)))
    pa_iv = dict(zip(zip(s_iv["sig_date"].astype(str), s_iv["ticker"].astype(str)), s_iv["sc_a"].astype(float)))
    diff_b = max(abs(float(v) - pb_iv[(str(d), str(t))]) for d, t, v in zip(s_tr["sig_date"], s_tr["ticker"], s_tr["sc_b"]))
    diff_a = max(abs(float(v) - pa_iv[(str(d), str(t))]) for d, t, v in zip(s_tr["sig_date"], s_tr["ticker"], s_tr["sc_a"]))

    t1_iv, t1_tr = np.load(TMP_AUD / "t1_iv.npz", allow_pickle=False), np.load(TMP_AUD / "t1_tr.npz", allow_pickle=False)
    assert list(t1_iv["dates"]) == list(t1_tr["dates"])
    diff_t1_dr = float(np.max(np.abs(t1_iv["dr"] - t1_tr["dr"])))

    t2_iv, t2_tr = np.load(TMP_AUD / "t2_iv.npz", allow_pickle=False), np.load(TMP_AUD / "t2_tr.npz", allow_pickle=False)
    assert list(t2_iv["dates"]) == list(t2_tr["dates"])
    diff_t2_dr = float(np.max(np.abs(t2_iv["dr"] - t2_tr["dr"])))

    rss_phases = {
        "raw": raw_j["rss_mb"],
        "pool_iv": float((TMP_AUD / "rss_t1_iv.txt").read_text()),
        "pool_tr": float((TMP_AUD / "rss_t1_tr.txt").read_text()),
        "t2_iv": float((TMP_AUD / "rss_t2_iv.txt").read_text()),
        "t2_tr": float((TMP_AUD / "rss_t2_tr.txt").read_text()),
    }
    max_rss = max(rss_phases.values())
    assert max_rss <= 1500.0, f"Peak RSS exceeded 1500 MB: {rss_phases}"

    big_outside = []
    for root, _, files in os.walk(W7B_DIR):
        rel = Path(root).relative_to(W7B_DIR)
        in_cold = any(p in ("_cache", "cold_data") for p in rel.parts)
        for fn in files:
            sz = (Path(root) / fn).stat().st_size / (1024 * 1024)
            if sz >= 50.0 and not in_cold:
                big_outside.append((str(rel / fn), round(sz, 2)))
    assert not big_outside, f"Files >=50MB outside _cache: {big_outside}"

    max_diff = float(max(diff_b, diff_a, diff_t1_dr, diff_t2_dr))
    assert max_diff <= 1e-12
    payload = {
        "raw_audit": raw_j["raw_audit"],
        "truncation_audit": {
            "cutoff": "2024-12-31", "rows_checked": int(len(s_tr)),
            "mode_b_score_max_diff": float(diff_b), "mode_a_score_max_diff": float(diff_a),
            "track1_daily_ret_max_diff": float(diff_t1_dr), "track2_daily_ret_max_diff": float(diff_t2_dr),
            "max_diff": max_diff, "passed": True,
        },
        "rss_by_phase_mb": rss_phases,
        "peak_rss_mb": max_rss,
        "big_files_outside_cache": big_outside,
    }
    (W7B_DIR / "r10_audit_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[AUDIT ALL PASS] trunc_max_diff={max_diff:.2e} max_rss={max_rss:.1f} MB (phases={rss_phases})", flush=True)


if __name__ == "__main__":
    main()
