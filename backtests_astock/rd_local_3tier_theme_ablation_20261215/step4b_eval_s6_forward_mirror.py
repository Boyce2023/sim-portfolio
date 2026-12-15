#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4b_eval_s6_forward_mirror.py — Full S6.0 (Arch2b_T9a_Gold_pA_BestW4) 8-arm ablation."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _s6_env as se  # noqa: E402
import _s6_arm_builder as sab  # noqa: E402

ARMS = [
    "0_Baseline_KPL",
    "1a_Coarse_SW1",
    "1b_Coarse_LocalChain",
    "2_Mid_SW2",
    "3a_Fine_SW3",
    "3b_Fine_LocalPrimary",
    "4a_Hybrid_KPL_SW2",
    "4b_Hybrid_KPL_SW3",
]


def _trade_stats(tdf: pd.DataFrame, lo: str, hi: str) -> dict[str, Any]:
    if tdf is None or tdf.empty:
        return {"n": 0, "n_t1": 0, "n_t2": 0, "wr%": 0.0, "plr": 0.0, "avg%": 0.0, "exTop1_avg%": 0.0}
    sub = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)]
    if sub.empty:
        return {"n": 0, "n_t1": 0, "n_t2": 0, "wr%": 0.0, "plr": 0.0, "avg%": 0.0, "exTop1_avg%": 0.0}
    r = sub["net_ret"].to_numpy(float)
    n_t2 = int(sub["is_tier2"].fillna(False).sum()) if "is_tier2" in sub.columns else 0
    pos, neg = r[r > 0], r[r < 0]
    plr = float(pos.mean() / abs(neg.mean())) if (len(pos) > 0 and len(neg) > 0) else (99.0 if len(pos) > 0 else 0.0)
    ex1 = float(np.delete(r, int(np.argmax(r))).mean() * 100.0) if (len(r) > 1 and np.max(r) > 0) else float(r.mean() * 100.0)
    return {
        "n": int(len(r)), "n_t1": int(len(r) - n_t2), "n_t2": n_t2,
        "wr%": round(float(np.mean(r > 0) * 100.0), 2),
        "plr": round(plr, 2), "avg%": round(float(np.mean(r) * 100.0), 3),
        "exTop1_avg%": round(ex1, 3),
    }


def _sid_breakdown(tdf: pd.DataFrame, lo: str, hi: str) -> dict[str, dict[str, Any]]:
    if tdf is None or tdf.empty:
        return {}
    sub = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)]
    out = {}
    for sid, grp in sub.groupby("sid", sort=True):
        r = grp["net_ret"].to_numpy(float)
        out[str(sid)] = {
            "n": int(len(r)), "wr%": round(float(np.mean(r > 0) * 100.0), 1),
            "avg%": round(float(np.mean(r) * 100.0), 2),
            "comp_x": round(float(np.prod(1.0 + r)), 3),
        }
    return out


def _collect_tdf_diffs(
    tdf0: pd.DataFrame, tdfa: pd.DataFrame, base_pool: pd.DataFrame, ep: str,
) -> dict[str, Any]:
    _map = lambda d: {
        (str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)): (str(r.name), float(r.net_ret), str(r.exit_date)[:10])
        for r in d.itertuples(index=False)
    } if (d is not None and not d.empty) else {}
    m0, ma = _map(tdf0), _map(tdfa)
    pool0 = {
        (str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6))
        for r in base_pool[~base_pool["is_untrig"].fillna(False)].itertuples(index=False)
    }
    dr = sorted(set(m0) - set(ma))
    ad = sorted(set(ma) - set(m0))
    dr_dts = {k[0] for k in dr}
    dropped = [{"dt": k[0], "sid": k[1], "c6": k[2], "name": m0[k][0], "ret80%": round(m0[k][1] * 100.0, 2)} for k in dr]
    added = []
    for k in ad:
        kd = "SWAP" if k[0] in dr_dts else ("UNLOCK" if k not in pool0 else "CASCADE")
        added.append({"dt": k[0], "sid": k[1], "c6": k[2], "name": ma[k][0], "ret80%": round(ma[k][1] * 100.0, 2), "kind": kd})
    ex_mod = [
        {"dt": k[0], "sid": k[1], "c6": k[2], "name": ma[k][0], "b_ret%": round(m0[k][1] * 100.0, 2), "a_ret%": round(ma[k][1] * 100.0, 2)}
        for k in sorted(set(m0) & set(ma))
        if abs(m0[k][1] - ma[k][1]) > 1e-6 or m0[k][2] != ma[k][2]
    ]
    return {
        "epoch": ep,
        "base_n": len(m0), "arm_n": len(ma), "kept_n": len(set(m0) & set(ma)),
        "drop_n": len(dropped), "drop_avg%": round(float(np.mean([x["ret80%"] for x in dropped])), 2) if dropped else 0.0,
        "drop_by_sid": dict(Counter(x["sid"] for x in dropped)),
        "add_n": len(added), "add_avg%": round(float(np.mean([x["ret80%"] for x in added])), 2) if added else 0.0,
        "add_by_sid": dict(Counter(x["sid"] for x in added)),
        "add_by_kind": dict(Counter(x["kind"] for x in added)),
        "exit_mod_n": len(ex_mod),
        "dropped_sample": dropped[:15],
        "added_sample": sorted(added, key=lambda x: x["ret80%"])[:8] + sorted(added, key=lambda x: -x["ret80%"])[:8],
        "exit_mod_sample": ex_mod[:10],
    }


def main() -> None:
    t0 = time.time()
    caches = {
        "s1": pickle.load(open(OUT_DIR / "_cache/s1_1to2_pools.pkl", "rb")),
        "s2": pickle.load(open(OUT_DIR / "_cache/s2_ladder_pools.pkl", "rb")),
        "s4d": pickle.load(open(OUT_DIR / "_cache/s4_20cm_deltas.pkl", "rb")),
        "spb": pickle.load(open(OUT_DIR / "_cache/s4_l1_spb_by_arm.pkl", "rb")),
        "sh_pelo": pickle.load(open(OUT_DIR / "_cache/s4_shigh_f_pelo_by_arm.pkl", "rb")),
    }
    env = se.load_s6_full_env(caches)
    l4_mgn = sab.load_l4_margin_map(env["base"])

    from _w4d_eval_engine import compute_perf_stats, run_unified_forward_mirror, strip_luck_vs_base
    base, rp = env["base"], env["base"]["raw_pit"]
    cal_h, cal_l, hi_l = env["cal_h"], env["cal_l"], env["cal_l"][-1]
    prev_all, hs300 = base["prev_all"], rp["hs300_map"]

    def _run_pair(v2_d, v3_d, t2_d, ym: str, fb: float):
        r2 = run_unified_forward_mirror(base["assets"], v2_d, t2_d, env["stk_map"], env["rk_h"], cal_h, prev_all, hs300, fee_bps=fb, yield_mode=ym, n_slots=1)
        r3 = run_unified_forward_mirror(base["assets"], v3_d, t2_d, env["stk_map"], env["rk_l"], cal_l, prev_all, hs300, fee_bps=fb, yield_mode=ym, n_slots=1, zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=rp["mkt_amt_t"])
        return r2, r3

    r2_s5b80, r3_s5b80 = _run_pair(env["v2_s5base"], env["v3_s5base"], None, "no_yield", 80.0)
    r2_s5b120, r3_s5b120 = _run_pair(env["v2_s5base"], env["v3_s5base"], None, "no_yield", 120.0)
    r2_kpl80 = r3_kpl80 = None
    rows, diffs_out = [], {}

    for arm in ARMS:
        ta = time.time()
        v2, v3, st_info = sab.build_arm_s6_pools(env, caches, arm, l4_mgn)
        r2_80, r3_80 = _run_pair(v2, v3, env["t2_abn"], "plan_A", 80.0)
        r2_120, r3_120 = _run_pair(v2, v3, env["t2_abn"], "plan_A", 120.0)
        if arm == "0_Baseline_KPL":
            p_chk = {
                "M2_80": compute_perf_stats(r2_80["cal"], r2_80["dr"], r2_80["c300"], "2021-11-16", "2024-12-31")["nav"],
                "M3_80": compute_perf_stats(r3_80["cal"], r3_80["dr"], r3_80["c300"], "2025-02-13", hi_l)["nav"],
                "M2_120": compute_perf_stats(r2_120["cal"], r2_120["dr"], r2_120["c300"], "2021-11-16", "2024-12-31")["nav"],
                "M3_120": compute_perf_stats(r3_120["cal"], r3_120["dr"], r3_120["c300"], "2025-02-13", hi_l)["nav"],
            }
            assert abs(p_chk["M2_80"] - 47304.8212) < 1e-2 and abs(p_chk["M3_80"] - 161438.0437) < 1e-2, f"Parity failed: {p_chk}"
            assert abs(p_chk["M2_120"] - 22766.6807) < 1e-2 and abs(p_chk["M3_120"] - 92804.8931) < 1e-2, f"Parity120 failed: {p_chk}"
            r2_kpl80, r3_kpl80 = r2_80, r3_80

        lk2_80 = strip_luck_vs_base(base["assets"], env["v2_s5base"], r2_s5b80["tdf"], v2, env["t2_abn"], r2_80, env["stk_map"], env["rk_h"], cal_h, prev_all, hs300, 80.0, "plan_A", 1)
        lk3_80 = strip_luck_vs_base(base["assets"], env["v3_s5base"], r3_s5b80["tdf"], v3, env["t2_abn"], r3_80, env["stk_map"], env["rk_l"], cal_l, prev_all, hs300, 80.0, "plan_A", 1, zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=rp["mkt_amt_t"])
        lk2_120 = strip_luck_vs_base(base["assets"], env["v2_s5base"], r2_s5b120["tdf"], v2, env["t2_abn"], r2_120, env["stk_map"], env["rk_h"], cal_h, prev_all, hs300, 120.0, "plan_A", 1)
        lk3_120 = strip_luck_vs_base(base["assets"], env["v3_s5base"], r3_s5b120["tdf"], v3, env["t2_abn"], r3_120, env["stk_map"], env["rk_l"], cal_l, prev_all, hs300, 120.0, "plan_A", 1, zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=rp["mkt_amt_t"])
        lk2_kpl = strip_luck_vs_base(base["assets"], env["v2_gold"], r2_kpl80["tdf"], v2, env["t2_abn"], r2_80, env["stk_map"], env["rk_h"], cal_h, prev_all, hs300, 80.0, "plan_A", 1)
        lk3_kpl = strip_luck_vs_base(base["assets"], env["v3_gold"], r3_kpl80["tdf"], v3, env["t2_abn"], r3_80, env["stk_map"], env["rk_l"], cal_l, prev_all, hs300, 80.0, "plan_A", 1, zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=rp["mkt_amt_t"])

        cal5 = np.concatenate([r2_80["cal"], r3_80["cal"]])
        c3_5 = np.concatenate([r2_80["c300"], r3_80["c300"]])
        dr5_80, dr5_120 = np.concatenate([r2_80["dr"], r3_80["dr"]]), np.concatenate([r2_120["dr"], r3_120["dr"]])
        tdf5 = pd.concat([r2_80["tdf"], r3_80["tdf"]], ignore_index=True)

        wins = [
            ("M2_21_24", r2_80["cal"], r2_80["dr"], r2_120["dr"], r2_80["c300"], r2_80["tdf"], "2021-11-16", "2024-12-31", lk2_80, lk2_120, lk2_kpl),
            ("P2_2025", r3_80["cal"], r3_80["dr"], r3_120["dr"], r3_80["c300"], r3_80["tdf"], "2025-02-13", "2025-12-31", None, None, None),
            ("P3_2026_OOS", r3_80["cal"], r3_80["dr"], r3_120["dr"], r3_80["c300"], r3_80["tdf"], "2026-01-01", hi_l, None, None, None),
            ("P4_26H2", r3_80["cal"], r3_80["dr"], r3_120["dr"], r3_80["c300"], r3_80["tdf"], "2026-07-01", hi_l, None, None, None),
            ("M3_25_26", r3_80["cal"], r3_80["dr"], r3_120["dr"], r3_80["c300"], r3_80["tdf"], "2025-02-13", hi_l, lk3_80, lk3_120, lk3_kpl),
            ("ALL_5Y", cal5, dr5_80, dr5_120, c3_5, tdf5, "2021-11-16", hi_l, None, None, None),
        ]
        m_row_print = {}
        for wn, wc_cal, wdr80, wdr120, wc3, wtdf, lo, hi, lk80, lk120, lkk in wins:
            p80 = compute_perf_stats(wc_cal, wdr80, wc3, lo, hi)
            p120 = compute_perf_stats(wc_cal, wdr120, wc3, lo, hi)
            ts = _trade_stats(wtdf, lo, hi)
            row = {
                "arm": arm, "window": wn, **ts,
                "nav80x": p80["nav"], "nav120x": p120["nav"],
                "mdd80%": p80["mdd%"], "mdd120%": p120["mdd%"],
                "sharpe80": p80["sharpe"], "calmar80": p80["calmar"],
                "c300_x": p80["c300_x"], "ex300_80x": p80["ex300_x"],
                "ex300_80pp": p80["ex300_pp"], "ex300_120pp": p120["ex300_pp"],
                "stripCasc_80x": lk80["stripCasc_120x"] if lk80 else np.nan,
                "stripCasc_120x": lk120["stripCasc_120x"] if lk120 else np.nan,
                "stripAddTop1_80x": lk80["stripAddTop1_120x"] if lk80 else np.nan,
                "port_exTop1_80x": lk80["port_exTop1_120x"] if lk80 else np.nan,
                "vsS5b_drop_n": lk80["drop_n"] if lk80 else np.nan,
                "vsS5b_add_n": lk80["add_n"] if lk80 else np.nan,
                "vsS5b_casc_n": lk80["casc_n"] if lk80 else np.nan,
                "vsKPL_stCasc80x": lkk["stripCasc_120x"] if lkk else np.nan,
                "vsKPL_drop_n": lkk["drop_n"] if lkk else np.nan,
                "vsKPL_add_n": lkk["add_n"] if lkk else np.nan,
                "vsKPL_swap_n": lkk["swap_n"] if lkk else np.nan,
                "vsKPL_unlock_n": lkk["unlock_n"] if lkk else np.nan,
                "vsKPL_casc_n": lkk["casc_n"] if lkk else np.nan,
            }
            rows.append(row)
            m_row_print[wn] = row

        diffs_out[arm] = {
            "pool_counts": st_info,
            "M2_diff_vs_KPL": _collect_tdf_diffs(r2_kpl80["tdf"], r2_80["tdf"], env["v2_gold"], "M2"),
            "M3_diff_vs_KPL": _collect_tdf_diffs(r3_kpl80["tdf"], r3_80["tdf"], env["v3_gold"], "M3"),
            "sid_M2": _sid_breakdown(r2_80["tdf"], "2021-11-16", "2024-12-31"),
            "sid_M3": _sid_breakdown(r3_80["tdf"], "2025-02-13", hi_l),
            "sid_26OOS": _sid_breakdown(r3_80["tdf"], "2026-01-01", hi_l),
        }
        print(f"  {arm:21s} | M2={m_row_print['M2_21_24']['nav80x']:8.1f}x(stC={m_row_print['M2_21_24']['stripCasc_80x']:8.1f}x) | M3={m_row_print['M3_25_26']['nav80x']:9.1f}x(stC={m_row_print['M3_25_26']['stripCasc_80x']:9.1f}x,mdd={m_row_print['M3_25_26']['mdd80%']:5.2f}%) | 26OOS={m_row_print['P3_2026_OOS']['nav80x']:6.1f}x H2={m_row_print['P4_26H2']['nav80x']:5.2f}x ({time.time()-ta:.1f}s)", flush=True)
        del v2, v3, r2_80, r3_80, r2_120, r3_120
        gc.collect()

    pd.DataFrame(rows).to_csv(OUT_DIR / "step4_s6_summary.csv", index=False)
    with open(OUT_DIR / "step4_s6_diffs.json", "w", encoding="utf-8") as f:
        json.dump(diffs_out, f, ensure_ascii=False, indent=2)
    print(f"[Step4b S6.0 DONE in {time.time()-t0:.1f}s] Saved step4_s6_summary.csv & step4_s6_diffs.json", flush=True)


if __name__ == "__main__":
    main()
