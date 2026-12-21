#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_audit_astock_top1_in_tracks.py — Backtest astock #1 in target sectors vs track EW."""
from __future__ import annotations

import os, pickle, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import numpy as np
import pandas as pd
from _w2_astock_pools import load_astock_raw_pool
from _w2_data_loader import STRAT_SCALE, W2_PKL, load_market_ctx
from _w2_step2_helpers import build_signal_rows, run_selector
from _w2_summary_lib import summarize_strategy


def main() -> None:
    t0 = time.time()
    ctx = load_market_ctx()
    raw_pool = load_astock_raw_pool()
    w2_pool = pickle.load(open(W2_PKL, "rb"))["pool"].copy()
    w2_pool["norm_margin"] = [
        (float(r.score) - float(r.thr)) / STRAT_SCALE[r.sid] for r in w2_pool.itertuples(index=False)
    ]

    # Pre-index pools by sig_date and buyable on T+1 open
    c2j, d2i, bm = ctx["c2j"], ctx["d2i"], ctx["buyable_m"]
    def _index_pool(df_p: pd.DataFrame) -> dict[str, pd.DataFrame]:
        out = {}
        for sd, g in df_p.groupby("sig_date"):
            if sd not in d2i:
                continue
            ti = d2i[sd]
            if ti + 1 >= bm.shape[0]:
                continue
            keep = [c in c2j and bm[ti + 1, c2j[c]] for c in g["code6"]]
            sub = g.loc[keep].copy()
            if not sub.empty:
                out[sd] = sub
        return out

    raw_by_dt = _index_pool(raw_pool)
    w2_by_dt = _index_pool(w2_pool)

    # Index PIT tape features for ZT and Youzi fallback
    df_tape = ctx["df"]
    tape_2y = df_tape[df_tape["trade_date"] >= "2025-01-01"].copy()
    tape_2y["yz_quick"] = (
        tape_2y["zt_cnt_60d"].fillna(0.0).clip(upper=10.0) * 1.5
        + tape_2y["vr_5d"].fillna(1.0).clip(upper=5.0) * 1.0
        + tape_2y["rush_5d"].fillna(0.0).clip(-0.5, 1.0) * 5.0
    )
    tape_by_dt = {}
    for sd, g in tape_2y.groupby("trade_date"):
        if sd not in d2i or d2i[sd] + 1 >= bm.shape[0]:
            continue
        ti = d2i[sd]
        keep = [c in c2j and bm[ti + 1, c2j[c]] for c in g["code6"]]
        sub = g.loc[keep].copy()
        if not sub.empty:
            tape_by_dt[sd] = sub

    l3_sets = {k: set(v) for k, v in ctx["l3_codes"].items()}
    all_rows, native_rows = [], []

    for scope, mode in [("ZSXQ_FULL15", "Top1"), ("ALL_FULL15", "Top1"), ("C1_ZSXQ_FULL15", "Top1"), ("ZSXQ_FULL15", "Top3"), ("ALL_OPENED", "Top1")]:
        sigs = build_signal_rows(ctx, scope, mode)
        yr_cnt = {
            "2Y": len({r["trade_date"] for r in sigs}),
            "2025": len({r["trade_date"] for r in sigs if r["ym"].startswith("2025")}),
            "2026": len({r["trade_date"] for r in sigs if r["ym"].startswith("2026")}),
        }
        def _pick_pool(sr, pmap, only_pass=False, only_fail=False, sort_col="norm_margin"):
            g = pmap.get(sr["trade_date"])
            if g is None: return None
            sub = g[g["code6"].isin(l3_sets[sr["l3_id"]])]
            if only_pass: sub = sub[sub["is_pass"] if "is_pass" in sub else sub["is_pass_base"]]
            if only_fail: sub = sub[~(sub["is_pass"] if "is_pass" in sub else sub["is_pass_base"])]
            if sub.empty: return None
            top = sub.sort_values(sort_col, ascending=False).iloc[0]
            return [top["code6"]]

        def _pick_youzi_fb(sr):
            g = tape_by_dt.get(sr["trade_date"])
            if g is None: return None
            sub = g[g["code6"].isin(l3_sets[sr["l3_id"]])]
            if sub.empty: return None
            return [sub.sort_values("yz_quick", ascending=False).iloc[0]["code6"]]

        def _pick_zt_all(sr, ew=False):
            g = tape_by_dt.get(sr["trade_date"])
            if g is None: return None
            sub = g[(g["code6"].isin(l3_sets[sr["l3_id"]])) & (g["is_zt"] == 1)]
            if sub.empty: return None
            if ew: return sub["code6"].tolist()
            # Prefer astock raw norm_margin if available, else yz_quick
            rp = raw_by_dt.get(sr["trade_date"])
            if rp is not None:
                rsub = rp[rp["code6"].isin(set(sub["code6"]))]
                if not rsub.empty:
                    return [rsub.sort_values("norm_margin", ascending=False).iloc[0]["code6"]]
            return [sub.sort_values("yz_quick", ascending=False).iloc[0]["code6"]]

        specs = [
            ("00_TRACK_EW", lambda sr: ctx["l3_codes"][sr["l3_id"]]),
            ("A1_ASTOCK_PASS_TOP1", lambda sr: _pick_pool(sr, raw_by_dt, only_pass=True)),
            ("A2_ASTOCK_RAW_TOP1_MARGIN", lambda sr: _pick_pool(sr, raw_by_dt)),
            ("A2_FAIL_ONLY_TOP1", lambda sr: _pick_pool(sr, raw_by_dt, only_fail=True) if _pick_pool(sr, raw_by_dt, only_pass=True) is None else None),
            ("A2b_ASTOCK_RAW_TOP1_RATIO", lambda sr: _pick_pool(sr, raw_by_dt, sort_col="ratio_score")),
            ("A2c_W2_STRICT_TOP1", lambda sr: _pick_pool(sr, w2_by_dt)),
            ("A3_HYBRID_RAW_OR_TRACK", lambda sr: _pick_pool(sr, raw_by_dt) or ctx["l3_codes"][sr["l3_id"]]),
            ("A4_ANY_ZT_TOP1", lambda sr: _pick_zt_all(sr, ew=False)),
            ("A4b_ANY_ZT_EW", lambda sr: _pick_zt_all(sr, ew=True)),
            ("A5_HYBRID_RAW_OR_YOUZI", lambda sr: _pick_pool(sr, raw_by_dt) or _pick_youzi_fb(sr)),
        ]
        for sname, fn in specs:
            recs, _ = run_selector(ctx, sigs, fn)
            for row in summarize_strategy(f"{scope}_{mode}|{sname}", recs, yr_cnt):
                row["scope"] = scope; row["mode"] = mode; row["strat"] = sname
                all_rows.append(row)
        # Native astock exit check on ZSXQ_FULL15 Top1
        if scope == "ZSXQ_FULL15" and mode == "Top1":
            for label, only_p, only_f in [("PASS", True, False), ("RAW_ALL", False, False), ("FAIL_ONLY", False, True)]:
                vals, trk_m15, trk_d5 = [], [], []
                for sr in sigs:
                    g = raw_by_dt.get(sr["trade_date"])
                    if g is None: continue
                    sub = g[g["code6"].isin(l3_sets[sr["l3_id"]])]
                    if only_p: sub = sub[sub["is_pass"]]
                    if only_f:
                        if sub["is_pass"].any(): continue
                    if sub.empty: continue
                    top = sub.sort_values("norm_margin", ascending=False).iloc[0]
                    vals.append(float(top["native_net120"]) * 100.0)
                if vals:
                    a = np.array(vals)
                    native_rows.append({"group": label, "n": len(a), "wr": round(float(np.mean(a>0)*100),1),
                                        "mean_120": round(float(np.mean(a)),2), "med_120": round(float(np.median(a)),2)})

    out_df = pd.DataFrame(all_rows)
    out_df.to_csv(CUR / "w2_task2_astock_top1_summary.csv", index=False)
    pd.DataFrame(native_rows).to_csv(CUR / "w2_task2_astock_native_exits.csv", index=False)
    print(f"[Step 2 DONE in {time.time()-t0:.1f}s] rows={len(out_df)}")
    # Print concise key table
    sub = out_df[(out_df["scope"]=="ZSXQ_FULL15") & (out_df["mode"]=="Top1") & (out_df["year"]=="2Y") & (out_df["bps"]==120) & (out_df["horizon"].isin(["max15","d5","live"]))]
    print(sub[["strat","horizon","n_days","cov_pct","wr","mean","med","ex_trk","ex_hs","m_beat","m_tot","rot1_nav","rot1_mdd"]].to_string(index=False))
    print("\nNative astock exit returns (120bps):")
    print(pd.DataFrame(native_rows).to_string(index=False))


if __name__ == "__main__":
    main()
