#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_strategy_smash_and_synergy.py — Task 1: All 8 Strategies Correlation & Homology/Synergy Matrix."""
from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from _w7a_common import (
    CACHE_DIR, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, W6A_DIR, W6B_DIR, WORK_DIR,
    load_unified_hub, rss_mb, slice_d15_metrics,
)
from _w7a_strategies import run_all_8_canonical_and_p1


def _attach_sw2(df: pd.DataFrame, hub: dict[str, Any], siphon: dict[str, Any], dcol: str = "signal_date") -> pd.DataFrame:
    d2i, c2m, T = hub["d2i"], hub["c2m"], len(hub["dates"])
    sw2_vocab = siphon.get("sw2_vocab", [])
    sw2_mat = hub.get("sw2")
    out = df.copy()
    out["code"] = out["code"].astype(str).str.zfill(6)
    if "sw2" not in out.columns:
        out["sw2"] = ""
    sw_res = []
    for r in out.itertuples(index=False):
        sv = str(getattr(r, "sw2", ""))
        if not sv or sv in ("未知", "nan", ""):
            st = d2i.get(str(getattr(r, dcol)), -1)
            m = c2m.get(str(r.code).zfill(6), -1)
            if 0 <= st < T and m >= 0 and sw2_mat is not None and m < sw2_mat.shape[1]:
                si = int(sw2_mat[st, m])
                if 0 <= si < len(sw2_vocab):
                    sv = str(sw2_vocab[si])
        sw_res.append(sv)
    out["sw2"] = sw_res
    return out


def _load_swing_elig_pools(hub: dict[str, Any], siphon: dict[str, Any], elig_pools: dict[str, pd.DataFrame]) -> None:
    if not (CACHE_DIR / "elig_w6b_iv.parquet").exists() or not (CACHE_DIR / "elig_w6a_iv.parquet").exists():
        subprocess.run([sys.executable, str(WORK_DIR / "_w7a_prep_swing_iv.py")], check=True)
    for k, fn in [("W6B_FirstBoard", "elig_w6b_iv.parquet"), ("W6A_Spiral", "elig_w6a_iv.parquet"),
                  ("E2_ERBO", "elig_erbo_iv.parquet"), ("E3_CM20", "elig_20cm_iv.parquet")]:
        elig_pools[k] = _attach_sw2(pd.read_parquet(CACHE_DIR / fn), hub, siphon)
    gc.collect()


def _date_sets(df: pd.DataFrame, d2w: dict[str, int], win: int = 0) -> tuple[dict[int, set[str]], dict[int, set[str]]]:
    stk_by_t, sec_by_t = {}, {}
    if df.empty:
        return stk_by_t, sec_by_t
    for r in df.itertuples(index=False):
        t0 = d2w.get(str(r.signal_date), -1)
        if t0 < 0:
            continue
        c6, sw = str(r.code).zfill(6), str(getattr(r, "sw2", ""))
        for dt in range(-win, win + 1):
            ti = t0 + dt
            if ti >= 0:
                stk_by_t.setdefault(ti, set()).add(c6)
                if sw and sw not in ("未知", "nan", ""):
                    sec_by_t.setdefault(ti, set()).add(sw)
    return stk_by_t, sec_by_t


def _calc_overlap(df_a: pd.DataFrame, df_b: pd.DataFrame, d2w: dict[str, int], win: int = 0) -> tuple[float, float]:
    if df_a.empty or df_b.empty:
        return 0.0, 0.0
    sb, secb = _date_sets(df_b, d2w, win=win)
    stk_hits, sec_hits = 0, 0
    for r in df_a.itertuples(index=False):
        t0 = d2w.get(str(r.signal_date), -1)
        if t0 < 0:
            continue
        if str(r.code).zfill(6) in sb.get(t0, set()):
            stk_hits += 1
        sw = str(getattr(r, "sw2", ""))
        if sw and sw in secb.get(t0, set()):
            sec_hits += 1
    return round(stk_hits / len(df_a) * 100.0, 2), round(sec_hits / len(df_a) * 100.0, 2)


def main() -> None:
    t0 = time.time()
    if not (CACHE_DIR / "elig_w6b_iv.parquet").exists() or not (CACHE_DIR / "v33_ref_tag_pairs.parquet").exists():
        subprocess.run([sys.executable, str(WORK_DIR / "_w7a_prep_swing_iv.py")], check=True)
    hub, siphon = load_unified_hub(VLT_HI)
    strats, p1_res, elig_pools = run_all_8_canonical_and_p1(hub, siphon, VLT_HI)
    _load_swing_elig_pools(hub, siphon, elig_pools)
    names = list(strats.keys())

    dates = p1_res["dates"]
    d2w = {str(d): i for i, d in enumerate(dates)}
    m_iv = dates <= VAL_HI
    p1_held = p1_res["held_frac"] > 0.5
    p1_tr_iv = p1_res["trades"][p1_res["trades"]["entry_date"] <= VAL_HI].copy()

    sa_summary = {}
    for nm in names:
        r = strats[nm]
        m_is, m_vx = slice_d15_metrics(r, IS_LO, IS_HI), slice_d15_metrics(r, VAL_LO, VAL_HI, exclude_924=True)
        m_iv_s, m_full = slice_d15_metrics(r, IS_LO, VAL_HI), slice_d15_metrics(r, IS_LO, VLT_HI)
        tr_iv = r["trades"][r["trades"]["entry_date"] <= VAL_HI].copy()
        held_iv = (r["held_frac"] > 0.5) & m_iv

        idle_trades, overlap_trades, steal_count, steal_p1_mult = [], [], 0, 1.0
        for row in tr_iv.itertuples(index=False):
            et, xt = d2w.get(str(row.entry_date), -1), d2w.get(str(row.exit_date), -1)
            if et < 0 or xt <= et:
                continue
            if (not bool(p1_held[et])) and (not bool(p1_held[et:xt].any())):
                idle_trades.append(float(row.ret))
            else:
                overlap_trades.append(float(row.ret))
            if not bool(p1_held[et]):
                for pr in p1_tr_iv.itertuples(index=False):
                    pet = d2w.get(str(pr.entry_date), -1)
                    if et <= pet <= xt:
                        steal_count += 1
                        steal_p1_mult *= (1.0 + float(pr.ret))
                        break

        ep_iv = elig_pools[nm][elig_pools[nm]["signal_date"] <= VAL_HI]
        sa_summary[nm] = {
            "is_mult": m_is["mult"], "is_n": m_is["n"], "val_ex924": m_vx["mult"], "val_n": m_vx["n"],
            "iv_mult": m_iv_s["mult"], "full_mult_ref": m_full["mult"], "full_n_ref": m_full["n"],
            "full_mdd": m_full["mdd_pct"], "full_calmar": m_full["calmar"], "pct_held_iv": round(float(held_iv.sum() / m_iv.sum() * 100.0), 2),
            "elig_signals_iv": int(len(ep_iv)),
            "iv_pure_idle_n": len(idle_trades), "iv_pure_idle_mult": round(float(np.prod(1.0 + np.array(idle_trades))), 3) if idle_trades else 1.0,
            "iv_overlap_n": len(overlap_trades), "iv_steal_p1_cnt": steal_count, "iv_steal_p1_mult_lost": round(float(steal_p1_mult), 3),
            "iv_corr_with_p1": round(float(np.corrcoef(r["daily_ret"][m_iv], p1_res["daily_ret"][m_iv])[0, 1]), 4),
        }

    all_sw2 = sorted({str(s) for df in elig_pools.values() for s in df["sw2"].unique() if str(s) not in ("", "未知", "nan")})
    rows = []
    for a in names:
        ra, tra_iv = strats[a]["daily_ret"][m_iv], strats[a]["trades"][strats[a]["trades"]["entry_date"] <= VAL_HI]
        epa_iv = elig_pools[a][elig_pools[a]["signal_date"] <= VAL_HI]
        ha = strats[a]["held_frac"][m_iv] > 0.5
        va = np.array([(epa_iv["sw2"] == s).sum() for s in all_sw2], dtype=np.float64)
        for b in names:
            rb, trb_iv = strats[b]["daily_ret"][m_iv], strats[b]["trades"][strats[b]["trades"]["entry_date"] <= VAL_HI]
            epb_iv = elig_pools[b][elig_pools[b]["signal_date"] <= VAL_HI]
            hb = strats[b]["held_frac"][m_iv] > 0.5
            vb = np.array([(epb_iv["sw2"] == s).sum() for s in all_sw2], dtype=np.float64)
            sec_cos = float(np.dot(va, vb) / max(1e-9, np.linalg.norm(va) * np.linalg.norm(vb)))
            corr_all = float(np.corrcoef(ra, rb)[0, 1]) if (np.std(ra) > 0 and np.std(rb) > 0) else 0.0
            both_h = ha & hb
            corr_act = float(np.corrcoef(ra[both_h], rb[both_h])[0, 1]) if both_h.sum() >= 10 and np.std(ra[both_h]) > 0 and np.std(rb[both_h]) > 0 else np.nan
            same_dir = float(((ra[both_h] * rb[both_h]) > 0).mean() * 100.0) if both_h.sum() >= 5 else np.nan
            tr_stk0, tr_sec0 = _calc_overlap(tra_iv, trb_iv, d2w, win=0)
            tr_stk3, tr_sec3 = _calc_overlap(tra_iv, trb_iv, d2w, win=1)
            pl_stk0, pl_sec0 = _calc_overlap(epa_iv, epb_iv, d2w, win=0)
            pl_stk3, pl_sec3 = _calc_overlap(epa_iv, epb_iv, d2w, win=1)
            pair_agree = [1.0 if (float(r1.ret) > 0) == (float(r2.ret) > 0) else 0.0
                          for r1 in tra_iv.itertuples(index=False) for r2 in trb_iv.itertuples(index=False)
                          if abs(d2w.get(str(r1.entry_date), -99) - d2w.get(str(r2.entry_date), 99)) <= 2]
            rows.append({
                "strat_a": a, "strat_b": b, "daily_ret_corr_iv": round(corr_all, 4),
                "both_held_days_iv": int(both_h.sum()), "both_held_ret_corr_iv": round(corr_act, 4) if np.isfinite(corr_act) else None,
                "daily_winloss_same_dir_pct": round(same_dir, 2) if np.isfinite(same_dir) else None,
                "trade_winloss_agree_3d_pct": round(float(np.mean(pair_agree) * 100.0), 2) if len(pair_agree) >= 3 else None,
                "hold_overlap_pct_of_a": round(float(both_h.sum() / max(1, ha.sum()) * 100.0), 2),
                "exec_0d_stock_ov_pct": tr_stk0, "exec_3d_stock_ov_pct": tr_stk3, "exec_0d_sector_ov_pct": tr_sec0, "exec_3d_sector_ov_pct": tr_sec3,
                "pool_0d_stock_ov_pct": pl_stk0, "pool_3d_stock_ov_pct": pl_stk3, "pool_0d_sector_ov_pct": pl_sec0, "pool_3d_sector_ov_pct": pl_sec3,
                "sector_cosine_sim": round(sec_cos, 4), "a_iv_pure_idle_mult": sa_summary[a]["iv_pure_idle_mult"],
                "a_iv_steal_p1_cnt": sa_summary[a]["iv_steal_p1_cnt"], "a_iv_steal_p1_lost": sa_summary[a]["iv_steal_p1_mult_lost"],
            })

    pd.DataFrame(rows).to_csv(WORK_DIR / "strategy_synergy_matrix.csv", index=False)
    (CACHE_DIR / "step1_synergy_summary.json").write_text(json.dumps({"standalone_summary": sa_summary, "p1_iv_mult": slice_d15_metrics(p1_res, IS_LO, VAL_HI)["mult"]}, indent=2, ensure_ascii=False))
    print(f"[Step 1 Done in {time.time()-t0:.1f}s] Peak RSS={rss_mb()} MB")
    assert rss_mb() <= 1500.0, f"RSS > 1500 MB: {rss_mb()}"


if __name__ == "__main__":
    main()
