#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_blind_oos_and_audit.py — Single Blind 2026 OOS evaluation, paired exits, recall, L5.1/S4.4 audit."""
from __future__ import annotations

import os
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/monster_19_grand_study_20261211/stage2_fullmarket_backtest")
sys.path.insert(0, str(OUT_DIR))

from m_px_hub import load_px_hub, calc_fee_rates  # noqa: E402
from m_pit_hub import load_pit_mats, load_name_and_sw2_maps  # noqa: E402
from m_exec_eval import CUTOFF_924_HI, CUTOFF_924_LO, build_pool_by_ent, eval_ew_pool, eval_k_slot, eval_paired_exits, eval_full_d15, slice_metrics  # noqa: E402
from m_track_specs import build_track_dfs, score_frozen_a, score_frozen_b, score_frozen_c  # noqa: E402
from m_l51_s44_bridge import load_l51_baseline, load_s44_series, audit_integration  # noqa: E402

EXIT_LISTS = {
    "TrackA": (["FIX_5D", "FIX_10D", "NON_ZT", "MA5_BRK", "ZT_MA5", "THICK_20_10_H20", "THICK_20_10_H30"], "FIX_5D"),
    "TrackB": (["FIX_5D", "FIX_10D", "FIX_15D", "MA5_BRK", "MA10_BRK", "THICK_20_10_H20", "WAVE_MA10_H25"], "FIX_10D"),
    "TrackC": (["FIX_10D", "FIX_15D", "FIX_20D", "MA5_BRK", "MA10_BRK", "THICK_20_10_H20", "L41_E0_20D", "THICK_20_10_H30"], "FIX_15D"),
}


def compute_true_ex_topn(px: dict, df: pd.DataFrame, pool: dict[int, list[int]], ex: str, i1_cut: int, vecs: dict[str, Any]) -> list[dict[str, Any]]:
    dates, c300 = px["dates"][: i1_cut + 1], px["c300_c"][: i1_cut + 1]
    jj = df["j"].to_numpy(np.int32)
    wins = [
        ("IS_21_23", "2021-01-04", "2023-12-31", True),
        ("VAL_24_25_EX924", "2024-01-01", "2025-12-31", True),
        ("OOS_26_FULL", "2026-01-01", str(dates[i1_cut]), True),
        ("FULL_21_26_EX924", "2021-01-04", str(dates[i1_cut]), True),
    ]
    out: list[dict[str, Any]] = []
    for bps in (80, 120):
        dr1_f, _, tr1_f = eval_ew_pool(px, df, pool, ex, float(bps), i1_cut, 1, True)
        dr2_f, _, tr2_f = eval_k_slot(px, df, pool, ex, float(bps), 2, 0, i1_cut, True)
        drs_f, _, trs_f = eval_k_slot(px, df, pool, ex, float(bps), 1, 0, i1_cut, True)
        for wnm, lo, hi, ex924 in wins:
            i0_w = int(np.searchsorted(dates, lo, side="left")) if wnm in ("VAL_24_25_EX924", "OOS_26_FULL") else 0
            pairs = [("EW_Top1", tr1_f), ("2Slot", tr2_f if i0_w == 0 else eval_k_slot(px, df, pool, ex, float(bps), 2, i0_w, i1_cut, ex924)[2]), ("Act_1S", trs_f if i0_w == 0 else eval_k_slot(px, df, pool, ex, float(bps), 1, i0_w, i1_cut, ex924)[2])]
            for pnm, tdf in pairs:
                if tdf.empty:
                    out.append({"bps": bps, "Window": wnm, "Port": pnm, "true_ex3_mult": 1.0, "true_ex5_mult": 1.0})
                    continue
                ed = tdf["entry_date"].astype(str)
                mt = (ed >= lo) & (ed <= hi) & (~((ed >= CUTOFF_924_LO) & (ed <= CUTOFF_924_HI)))
                sub = tdf[mt]
                res_k = {}
                for k_drop in (3, 5):
                    if len(sub) <= k_drop:
                        res_k[k_drop] = 1.0
                        continue
                    top_k = sub.nlargest(k_drop, "ret")
                    drop = set(zip(top_k["ent_t"].astype(int), top_k["m"].astype(int)))
                    p2 = {et: [r for r in rs if (et, int(jj[r])) not in drop] for et, rs in pool.items()}
                    p2 = {et: rs for et, rs in p2.items() if rs}
                    if pnm == "EW_Top1":
                        dr_d, hf_d, tr_d = eval_ew_pool(px, df, p2, ex, float(bps), i1_cut, 1, ex924)
                        res_k[k_drop] = slice_metrics(dates, dr_d, hf_d, c300, tr_d, lo, hi, ex924)["mult"]
                    else:
                        ks = 2 if pnm == "2Slot" else 1
                        dr_d, hf_d, tr_d = eval_k_slot(px, df, p2, ex, float(bps), ks, i0_w, i1_cut, ex924)
                        res_k[k_drop] = slice_metrics(dates[i0_w : i1_cut + 1], dr_d, hf_d, c300[i0_w : i1_cut + 1], tr_d, lo, hi, ex924)["mult"]
                out.append({"bps": bps, "Window": wnm, "Port": pnm, "true_ex3_mult": res_k[3], "true_ex5_mult": res_k[5]})
    return out


def roster_recall_audit(tr_pool: pd.DataFrame, tr_top1: pd.DataFrame, tr_2s: pd.DataFrame, tr_1s: pd.DataFrame) -> dict[str, Any]:
    roster = json.loads(Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/monster_stocks_2019_2025_buwen_roster.json").read_text())["stocks"]
    post21 = [s for s in roster if s["year"] >= 2021 and s["code6"] != "830799"]
    hits_pool, hits_top1, hits_2s, hits_1s = [], [], [], []
    for s in post21:
        c6, yr, nm = s["code6"], s["year"], s["name"]
        d0, d1 = f"{yr}-01-01", f"{yr+1}-06-30"
        for src, lst in [(tr_pool, hits_pool), (tr_top1, hits_top1), (tr_2s, hits_2s), (tr_1s, hits_1s)]:
            if src.empty:
                continue
            sub = src[(src["code6"] == c6) & (src["entry_date"] >= d0) & (src["entry_date"] <= d1)]
            if len(sub):
                best = sub.loc[sub["ret"].idxmax()]
                lst.append({
                    "code6": c6, "name": nm, "n_entries": int(len(sub)),
                    "best_entry": str(best["entry_date"]), "best_exit": str(best["exit_date"]),
                    "best_ret_pct": round(float(best["ret"]) * 100.0, 2), "reason": str(best["reason"]),
                    "first_entry": str(sub.iloc[0]["entry_date"]), "first_ret_pct": round(float(sub.iloc[0]["ret"]) * 100.0, 2),
                })
    return {
        "pool_n": len(hits_pool), "top1_n": len(hits_top1), "2slot_n": len(hits_2s), "1slot_n": len(hits_1s),
        "pool_hits": hits_pool, "top1_hits": hits_top1, "2slot_hits": hits_2s, "1slot_hits": hits_1s,
    }


def top10_oos26_catches(tr_pool: pd.DataFrame, tr_top1: pd.DataFrame) -> dict[str, Any]:
    def _top(tdf: pd.DataFrame) -> list[dict[str, Any]]:
        if tdf.empty:
            return []
        sub = tdf[tdf["entry_date"] >= "2026-01-01"].sort_values("ret", ascending=False).head(10)
        return [{
            "entry_date": str(r["entry_date"]), "exit_date": str(r["exit_date"]),
            "code6": str(r["code6"]), "name": str(r["name"]),
            "ret_80bps_pct": round(float(r["ret"]) * 100.0, 2), "days": int(r["days"]), "reason": str(r["reason"]),
        } for _, r in sub.iterrows()]
    return {"pool_top10": _top(tr_pool), "top1_top10": _top(tr_top1)}


def scan_2026_top_gainers(px: dict, pit: dict, tr_by_track: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    """Identify 2026 live big movers (ex-new listings) and check which tracks caught them."""
    dates = px["dates"]
    i0 = int(np.searchsorted(dates, "2026-01-01", side="left"))
    i1 = len(dates) - 1
    ac, ld, rfm = px["ac_ff"], pit["listed_days"], pit["rfm_yi"]
    c6_name, _ = load_name_and_sw2_maps("2026-12-10")
    cands = []
    for m in range(px["N"]):
        if ld[i0, m] < 60 or not np.isfinite(ac[i0, m]) or ac[i0, m] <= 0:
            continue
        seg = ac[i0 : i1 + 1, m]
        if not np.isfinite(seg).any():
            continue
        p_max = float(np.nanmax(seg))
        p_min = float(np.nanmin(seg[: max(1, int(np.nanargmax(seg)) + 1)]))
        gain = p_max / max(p_min, 1e-6) - 1.0
        if gain >= 1.5:
            pk_t = i0 + int(np.nanargmax(seg))
            cands.append((gain, str(px["codes"][m]), c6_name.get(str(px["codes"][m]), ""), str(dates[pk_t]), float(rfm[i0, m])))
    cands.sort(reverse=True)
    out = []
    for gain, c6, nm, pk_dt, r0 in cands[:15]:
        caught_by = []
        for tk, tdf in tr_by_track.items():
            sub = tdf[(tdf["code6"] == c6) & (tdf["entry_date"] >= "2026-01-01")]
            if len(sub):
                caught_by.append(f"{tk}({sub.iloc[0]['entry_date']},{sub['ret'].max()*100:+.1f}%)")
        out.append({"code6": c6, "name": nm, "max_run_pct": round(gain * 100.0, 1), "peak_date": pk_dt, "rfm_jan26": round(r0, 1), "caught_by": caught_by})
    return out


def main() -> None:
    t0 = time.time()
    specs = json.loads((OUT_DIR / "frozen_monster_specs.json").read_text())["tracks"]
    px = load_px_hub("2026-12-10", with_tech=True)
    pit = load_pit_mats("2026-12-10")
    dates = px["dates"]
    i1_full = len(dates) - 1
    l51_data = load_l51_baseline(px, end_date="2026-12-02")
    s44_data = load_s44_series(px)
    i1_1202 = int(l51_data["i1_cut_1202"])

    dfs = build_track_dfs(px, pit, len(dates), "2026-12-10", specs)
    scorers = {"TrackA": score_frozen_a, "TrackB": score_frozen_b, "TrackC": score_frozen_c}

    summary: dict[str, Any] = {"l51_baseline": l51_data["metrics_check"], "tracks": {}}
    pool_trades_map: dict[str, pd.DataFrame] = {}

    for tk in ("TrackA", "TrackB", "TrackC"):
        cfg, df = specs[tk], dfs[tk]
        ex = cfg["exit_mode"]
        m, sc, tie = scorers[tk](df, cfg)
        pool_full = build_pool_by_ent(df, m, sc, tie, i1_full)
        pool_1202 = build_pool_by_ent(df, m, sc, tie, i1_1202)
        rows_d15, vecs = eval_full_d15(tk, df, pool_full, ex, px, i1_full, include_oos=True)
        true_ex = compute_true_ex_topn(px, df, pool_full, ex, i1_full, vecs)

        ex_list, ex_base = EXIT_LISTS[tk]
        paired_df = eval_paired_exits(tk, df, pool_full, px, i1_full, ex_list, ex_base, top1_only=True)
        recall = roster_recall_audit(vecs["tr_pool_80"], vecs["tr_ew1_80"], vecs["tr_2s_80"], vecs["tr_1s_80"])
        top26 = top10_oos26_catches(vecs["tr_pool_80"], vecs["tr_ew1_80"])
        pool_trades_map[tk] = vecs["tr_pool_80"]

        dr_1202, _, tr_ew1_1202 = eval_ew_pool(px, df, pool_1202, ex, 80.0, i1_1202, 1, True)
        _, _, tr_pool_1202 = eval_ew_pool(px, df, pool_1202, ex, 80.0, i1_1202, 999, True)
        integ = audit_integration(tk, px, df, pool_1202, dr_1202, tr_ew1_1202, tr_pool_1202, ex, l51_data, s44_data)

        # Save per-track trade ledger CSV (all 4 ports @80bps)
        ledgers = []
        for pnm, k_t in [("EW_Pool", "tr_pool_80"), ("EW_Top1", "tr_ew1_80"), ("2Slot", "tr_2s_80"), ("Act_1S", "tr_1s_80")]:
            tdf = vecs[k_t].copy()
            if not tdf.empty:
                tdf["port"] = pnm
                ledgers.append(tdf)
        csv_p = OUT_DIR / f"{tk.lower()}_trades_80bps.csv"
        pd.concat(ledgers, ignore_index=True).to_csv(csv_p, index=False) if ledgers else pd.DataFrame().to_csv(csv_p, index=False)

        summary["tracks"][tk] = {
            "spec": cfg, "nD_full": len(pool_full),
            "d15": rows_d15, "true_ex_topn": true_ex,
            "paired_exits": paired_df.to_dict(orient="records"),
            "roster_recall": recall, "top10_oos26": top26, "integration": integ,
            "ledger_csv": str(csv_p),
        }
        rdf = pd.DataFrame(rows_d15)
        s80 = rdf[(rdf["bps"] == 80) & (rdf["Port"] == "EW_Top1")].set_index("Window")["mult"]
        s120 = rdf[(rdf["bps"] == 120) & (rdf["Port"] == "EW_Top1")].set_index("Window")["mult"]
        print(f"\n=== {tk} ({cfg['name']}) BLIND OOS + FULL ===")
        print(f"  EW_Top1 80bps : IS={s80['IS_21_23']:.3f}x VAL={s80['VAL_24_25_EX924']:.3f}x OOS26_1202={s80['OOS_26_1202']:.3f}x OOS26={s80['OOS_26_FULL']:.3f}x FULL={s80['FULL_21_26_EX924']:.3f}x")
        print(f"  EW_Top1 120bps: IS={s120['IS_21_23']:.3f}x VAL={s120['VAL_24_25_EX924']:.3f}x OOS26_1202={s120['OOS_26_1202']:.3f}x OOS26={s120['OOS_26_FULL']:.3f}x FULL={s120['FULL_21_26_EX924']:.3f}x")
        print(f"  Recall(13): Pool={recall['pool_n']}/13 | Top1={recall['top1_n']}/13 | 2S={recall['2slot_n']}/13 | 1S={recall['1slot_n']}/13")
        print(f"  Corr80(all/act): vs L5.1=({integ['corr_l51_all_80bps']:+.3f}/{integ['corr_l51_act_80bps']:+.3f}) ovlpTop1={integ['overlap_top1_vs_l51_top1']} | vs S4.4=({integ['corr_s44_all_80bps']:+.3f}/{integ['corr_s44_act_80bps']:+.3f}) ovlpTop1={integ['overlap_top1_vs_s44']}")

    summary["live_2026_top15_gainers"] = scan_2026_top_gainers(px, pit, pool_trades_map)
    (OUT_DIR / "stage2_core_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved stage2_core_results.json | Elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
