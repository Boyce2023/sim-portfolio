#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_v3_eval.py — D15 evaluator, 200x random sort, CSCV PBO, and S5.0 overlap checker."""
from __future__ import annotations

import itertools, os, pickle, sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import _v3_common as vc  # noqa: E402
import _w3_sub_and_exits as w3s  # noqa: E402
import _opt_lib as ol  # noqa: E402


def load_overlap_refs() -> dict[str, set[tuple[str, str]]]:
    refs: dict[str, set[tuple[str, str]]] = {}
    with open(vc.RD1_W3 / "s5_p13_baseline_cache.pkl", "rb") as f:
        s5c = pickle.load(f)
    s5_exec = s5c["r3_clean"]["tdf"]
    refs["s5_exec"] = set(zip(s5_exec["buy_date"].astype(str).str[:10], s5_exec["code6"].astype(str).str.zfill(6)))
    s5_all = pd.concat([s5c["v2_p13"], s5c["v3_clean"]], ignore_index=True)
    s5_trig = s5_all[~s5_all["is_untrig"].fillna(False)]
    refs["s5_all"] = set(zip(s5_trig["buy_date"].astype(str).str[:10], s5_trig["code6"].astype(str).str.zfill(6)))

    c30 = pd.read_parquet(vc.TRANS_DIR / "core30_ma5_trades.parquet")
    refs["core30"] = set(zip(c30["buy_date"].astype(str).str[:10], c30["code6"].astype(str).str.zfill(6)))

    d20 = pd.read_parquet(vc.TRANS_DIR / "duli20cm_trades.parquet")
    refs["duli20cm"] = set(zip(d20["buy_date"].astype(str).str[:10], d20["code6"].astype(str).str.zfill(6)))

    d4b = pd.read_parquet(vc.TRANS_DIR / "duli4b_trades.parquet")
    refs["duli4b"] = set(zip(d4b["buy_date"].astype(str).str[:10], d4b["code6"].astype(str).str.zfill(6)))

    u_sub = pd.read_parquet(vc.W3_SUBOPT / "subacct_unified_ledger.parquet")
    for sid, tag in [("A1_S4Pure_b35", "s4_pure"), ("A2_C3_AbnCtrl_A14", "c3_a14"), ("D1_M5b_exS4_A14_T1", "m5b_base"), ("R_C1_DeepDip_GE13T", "r_c1")]:
        sub = u_sub[u_sub["subacct_id"] == sid]
        refs[tag] = set(zip(sub["buy_date"].astype(str).str[:10], sub["code6"].astype(str).str.zfill(6)))
    return refs


def eval_windows_v3(
    df: pd.DataFrame, cal: list[str], c3_ret: dict[str, float],
    windows: list[tuple[str, str, str]], n_slots: int = 1, run_rand_on: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    d = ol.norm_ledger(df)
    out: dict[str, dict[str, Any]] = {}
    run_set = run_rand_on or set()
    for wname, lo, hi in windows:
        m, dr80 = ol.eval_full_window(d, cal, c3_ret, lo, hi, n_slots=n_slots, run_rand=(wname in run_set))
        c3x = float(m["c300_x"])
        m["ex300_80_pp"] = round((float(m["nav_80x"]) - c3x) * 100.0, 2)
        m["ex300_120_pp"] = round((float(m["nav_120x"]) - c3x) * 100.0, 2)
        m["ex300_150_pp"] = round((float(m["nav_150x"]) - c3x) * 100.0, 2)
        m["ex300_200_pp"] = round((float(m["nav_200x"]) - c3x) * 100.0, 2)
        cal_w = [x for x in cal if lo <= x <= hi]
        sub_w = d[(d["buy_date"] >= lo) & (d["buy_date"] <= hi)]
        pk = w3s.pick_nslot_fifo(sub_w, n_slots=n_slots, lock_same_stock=True)
        _, mdd150, _ = w3s._daily_mtm_nav_mdd(pk, cal_w, n_slots, 150.0)
        m["mdd_150%"] = round(mdd150, 2)
        if len(pk) > 3:
            r120 = pk["net_ret_120"].to_numpy(float)
            idx_desc = np.argsort(-r120)
            st3_120, _, _ = w3s._daily_mtm_nav_mdd(pk.drop(pk.index[idx_desc[:3]]), cal_w, n_slots, 120.0)
            m["exTop3_120x"] = round(st3_120, 4)
        else:
            m["exTop3_120x"] = 1.0
        out[wname] = m
    return out


def compute_cscv_pbo(variant_daily_curves: list[np.ndarray], n_slices: int = 8) -> float:
    """Compute CSCV PBO across candidate variants on equal-length daily return matrix (T x M)."""
    if len(variant_daily_curves) < 2:
        return 0.0
    mat = np.column_stack(variant_daily_curves)  # T x M
    T, M = mat.shape
    blk = T // n_slices
    if blk < 5:
        return 0.0
    mat = mat[: blk * n_slices, :]
    slices = [mat[i * blk : (i + 1) * blk, :] for i in range(n_slices)]
    half = n_slices // 2
    all_idx = set(range(n_slices))
    overfit_cnt = total = 0
    for is_comb in itertools.combinations(range(n_slices), half):
        oos_comb = sorted(all_idx - set(is_comb))
        is_m = np.vstack([slices[i] for i in is_comb])
        oos_m = np.vstack([slices[i] for i in oos_comb])
        is_perf = np.prod(1.0 + is_m, axis=0) - 1.0
        oos_perf = np.prod(1.0 + oos_m, axis=0) - 1.0
        best_j = int(np.argmax(is_perf))
        rank_oos = float((oos_perf <= oos_perf[best_j]).sum()) / float(M)
        if rank_oos < 0.5:
            overfit_cnt += 1
        total += 1
    return round(overfit_cnt / max(total, 1), 4)
