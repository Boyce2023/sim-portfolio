#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w6_audit_and_report.py: Wave 6A Raw Price Audit, 2024-12-31 Physical Truncation Audit & Report Builder."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
pa.set_memory_pool(pa.system_memory_pool())
sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION"

WORK_DIR = Path(__file__).resolve().parent
COEV_DIR = WORK_DIR.parent
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"
W3B_DIR = COEV_DIR / "wave3b_cliff_hold_exit_opt"
W3_DIR = COEV_DIR / "wave3_six_strategy_grand_showdown"
W5_DIR = COEV_DIR / "wave5_single_relaxed_merged_strict"

for _p in (str(WORK_DIR), str(W2B_DIR), str(W3B_DIR), str(W3_DIR), str(W5_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import step0_q8_cube_and_t2_engine as s0  # noqa: E402
import step3_r1_to_r9_coevolution as s3  # noqa: E402
import w6_sim_lib as w6  # noqa: E402

CACHE_DIR = WORK_DIR / "_cache"
TRUNC_HI = "2024-12-31"
ANCHORS = ["2025-05-01", "2025-06-01", "2025-06-15", "2025-07-01", "2025-07-15", "2025-08-01"]


def run_raw_parquet_audit(trade_dfs: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Stream raw a_daily.parquet + a_delisted_daily.parquet + Table 1 to verify every trade price & flag."""
    need_pairs: set[tuple[str, str]] = set()
    for tr in trade_dfs.values():
        if tr.empty:
            continue
        for r in tr.itertuples(index=False):
            c6 = str(r.code).zfill(6)
            need_pairs.add((str(r.entry_date)[:10], c6))
            need_pairs.add((str(r.exit_date)[:10], c6))
    need_codes = {c for _, c in need_pairs}
    need_dates = {d for d, _ in need_pairs}

    raw_px: dict[tuple[str, str], tuple[float, float]] = {}
    px_cols = ["date", "ticker", "open", "close", "adj_close", "volume"]
    for src_p in (s0.AD_PARQ, s0.DELIST_PARQ):
        if not src_p.exists():
            continue
        pf = pq.ParquetFile(src_p)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=px_cols, use_threads=False)
            b = tbl.to_pandas()
            del tbl
            pa.default_memory_pool().release_unused()
            b["dt"] = pd.to_datetime(b["date"]).dt.strftime("%Y-%m-%d")
            b["c6"] = b["ticker"].astype(str).str[:6]
            b = b[b["dt"].isin(need_dates) & b["c6"].isin(need_codes)]
            if b.empty:
                continue
            for r in b.itertuples(index=False):
                k = (str(r.dt), str(r.c6))
                if k not in need_pairs or k in raw_px:
                    continue
                cl = float(r.close) if np.isfinite(r.close) else np.nan
                adj = float(r.adj_close) if (np.isfinite(r.adj_close) and r.adj_close > 0) else cl
                op = float(r.open) if np.isfinite(r.open) else np.nan
                if np.isfinite(cl) and cl > 0 and np.isfinite(op) and op > 0 and np.isfinite(adj) and adj > 0:
                    raw_px[k] = (op * (adj / cl), adj)
            del b
            gc.collect()

    t1_flags: dict[tuple[str, str], dict[str, Any]] = {}
    pf1 = pq.ParquetFile(s0.TABLE1_PARQ)
    t1_c = ["date", "code6", "is_st", "is_yizi", "is_dt", "open_ret", "high", "low"]
    for rg in range(pf1.num_row_groups):
        tbl = pf1.read_row_group(rg, columns=t1_c, use_threads=False)
        b = tbl.to_pandas()
        del tbl
        pa.default_memory_pool().release_unused()
        b["dt"] = b["date"].astype(str)
        b["c6"] = b["code6"].astype(str).str.zfill(6)
        b = b[b["dt"].isin(need_dates) & b["c6"].isin(need_codes)]
        for r in b.itertuples(index=False):
            k = (str(r.dt), str(r.c6))
            if k in need_pairs:
                t1_flags[k] = {
                    "is_st": bool(r.is_st) if pd.notna(r.is_st) else False,
                    "is_yizi": bool(r.is_yizi) if pd.notna(r.is_yizi) else False,
                    "is_dt": bool(r.is_dt) if pd.notna(r.is_dt) else False,
                    "open_ret": float(r.open_ret) if pd.notna(r.open_ret) else 0.0,
                }
        del b
        gc.collect()

    c_buy, c_sell = w6.calc_fee_rates(30.0)
    out: dict[str, Any] = {}
    for nm, tr in trade_dfs.items():
        if tr.empty:
            out[nm] = {"n": 0, "max_rel_px_err": 0.0, "max_ret_err": 0.0, "violations": {}, "passed": True}
            continue
        max_px_err, max_ret_err = 0.0, 0.0
        viol = {"missing_px": 0, "st_buy": 0, "yizi_buy": 0, "same_day_swap": 0, "ldt_sell": 0}
        prev_ex = -999
        for r in tr.itertuples(index=False):
            c6 = str(r.code).zfill(6)
            ed, xd = str(r.entry_date)[:10], str(r.exit_date)[:10]
            if int(r.ent_t) <= prev_ex:
                viol["same_day_swap"] += 1
            prev_ex = int(r.ex_t)
            ke, kx = (ed, c6), (xd, c6)
            if ke not in raw_px or kx not in raw_px:
                viol["missing_px"] += 1
                continue
            raw_in = raw_px[ke][0]
            is_hold_eod = str(getattr(r, "exit_reason", "")) in ("HOLDING_OPEN_EOD", "OPEN_HOLDING")
            raw_out = raw_px[kx][1] if is_hold_eod else raw_px[kx][0]
            e_in = abs(float(r.entry_adj_px) - raw_in) / max(raw_in, 1e-9)
            e_out = abs(float(r.exit_adj_px) - raw_out) / max(raw_out, 1e-9)
            max_px_err = max(max_px_err, e_in, e_out)
            raw_ret = (raw_out * (1.0 - c_sell)) / (raw_in * (1.0 + c_buy)) - 1.0
            max_ret_err = max(max_ret_err, abs(float(r.ret) - raw_ret))
            fe = t1_flags.get(ke, {})
            if fe.get("is_st"):
                viol["st_buy"] += 1
            if fe.get("is_yizi"):
                viol["yizi_buy"] += 1
            if not is_hold_eod:
                fx = t1_flags.get(kx, {})
                lim = 0.20 if c6.startswith(("300", "301", "688", "689")) else 0.10
                if fx.get("is_dt") and fx.get("open_ret", 0.0) <= -(lim - 0.004):
                    viol["ldt_sell"] += 1
        ok = (max_px_err < 1e-6) and (max_ret_err < 1e-6) and (sum(viol.values()) == 0)
        out[nm] = {
            "n": int(len(tr)),
            "max_rel_px_err": float(f"{max_px_err:.3e}"),
            "max_ret_err": float(f"{max_ret_err:.3e}"),
            "violations": viol,
            "passed": bool(ok),
        }
        assert ok, f"Raw audit failed for {nm}: {out[nm]}"
    return out


def extract_ref_tag_pairs() -> list[tuple[str, str]]:
    """Extract positive (date, ticker) pairs from ref_tags and release ro_hub before loading w3b_hub."""
    import wave2b_engine as w2be  # noqa: E402

    w2b_hub, _, ref_tags = w2be.load_ro_hub_and_ref()
    t0_h, m0_h = int(w2b_hub["T"]), int(w2b_hub["M"])
    dates0, tickers0 = w2b_hub["dates"], w2b_hub["tickers"]
    pairs = [
        (str(dates0[ts0]), str(tickers0[m0]))
        for (ts0, m0), v in ref_tags.items()
        if v and 0 <= ts0 < t0_h and 0 <= m0 < m0_h
    ]
    del w2b_hub, ref_tags
    gc.collect()
    return pairs


def build_tags_from_pairs(
    ref_pairs: list[tuple[str, str]],
    hub: dict[str, Any],
    v3_dfs: dict[str, pd.DataFrame],
) -> dict[tuple[int, int], bool]:
    """Map pre-extracted ref pairs onto target hub and merge native s5a_strict tags."""
    import wave2b_engine as w2be  # noqa: E402

    d2i, t2m = hub["d2i"], hub["t2m"]
    tags: dict[tuple[int, int], bool] = {}
    for ds, tk in ref_pairs:
        t1 = d2i.get(ds, -1)
        m1 = t2m.get(tk, -1)
        if t1 >= 0 and m1 >= 0:
            tags[(t1, m1)] = True
    return w2be.extend_tags_from_dfs(tags, hub, v3_dfs)


def run_truncation_20241231_audit(locked: dict[str, Any], trunc_ref: dict[str, Any]) -> dict[str, Any]:
    """Build strictly <= 2024-12-31 physical cube, pool, and hub, verifying max_diff == 0.0 vs full run."""
    import w3b_engine as eng  # noqa: E402
    import wave2b_engine as w2be  # noqa: E402
    import wave2b_coev_harness as harn  # noqa: E402
    import run_s2_wave2b_10rounds as rs2  # noqa: E402
    import run_s4_wave2b_10rounds as rs4  # noqa: E402
    import w5_sim_engine as sim_e  # noqa: E402

    import subprocess  # noqa: E402
    ref_pairs = extract_ref_tag_pairs()
    cube_tr_p = CACHE_DIR / "exec_cube_2024-12-31.npz"
    if not cube_tr_p.exists():
        subprocess.run([sys.executable, str(WORK_DIR / "step0_q8_cube_and_t2_engine.py"), "--cutoff", TRUNC_HI], check=True)

    min_thr = min(float(locked["standalone_thr"]), float(locked["merge_spec"]["thr_m"]))
    pool_tr_p = CACHE_DIR / "_tmp_pool_trunc2024.parquet"
    if not pool_tr_p.exists():
        cmd_p = (
            f"import json, sys; sys.path.insert(0, {repr(str(WORK_DIR))}); "
            f"import step3_r1_to_r9_coevolution as s3; "
            f"lk = json.load(open({repr(str(CACHE_DIR / 'r1_r9_locked.json'))})); "
            f"s3._stream_and_build_pool({repr(TRUNC_HI)}, s3.Path({repr(str(pool_tr_p))}), "
            f"full_unfiltered_recipe=lk['recipe'], full_thr={min_thr - 2.0})"
        )
        subprocess.run([sys.executable, "-c", cmd_p], check=True)
    pool_tr = pd.read_parquet(pool_tr_p)

    # 1. Standalone <= 2024-12-31 physical truncation check
    npz_t = np.load(cube_tr_p, allow_pickle=False)
    need_k = ("cal", "codes", "ao", "ac", "ac_ff", "ah", "al", "ht", "buyable_open", "sellable_open", "is_zt", "c300_c")
    cube_tr = {k: npz_t[k] for k in need_k}
    npz_t.close()
    sc_tr, _, _ = w6.score_from_recipe(pool_tr, locked["recipe"], 1.0)
    sim_st_tr = w6.run_greenfield_sim(
        pool_tr, cube_tr, sc_tr, locked["standalone_thr"], locked["standalone_hold"],
        "2021-01-04", TRUNC_HI, 30.0, False, locked["standalone_exit"], None,
    )
    dr_st_full = np.asarray(trunc_ref["standalone"]["daily_ret"], dtype=np.float64)
    st_pre_diff = float(np.max(np.abs(sim_st_tr["daily_ret"][:-1] - dr_st_full[:-1])))
    assert st_pre_diff <= 1e-12, f"Standalone trunc drift: {st_pre_diff}"
    del cube_tr, sim_st_tr
    gc.collect()

    # 2. Merged V3.4 P1 + SPIRAL_SWING <= 2024-12-31 physical truncation check
    hub_tr, siphon_tr = eng.load_w3b_hub_and_siphon(TRUNC_HI)
    dfs_tr = {f: pd.read_parquet(W2B_DIR / "_cache" / f"trunc_{f.lower()}_20241231.parquet") for f in ("S1", "S2", "S3", "S4")}
    dfs_tr["S1"] = w2be.recompute_s1_buyable_post_1127(dfs_tr["S1"], hub_tr)
    tags_tr = build_tags_from_pairs(ref_pairs, hub_tr, dfs_tr)
    del ref_pairs
    gc.collect()
    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    dfs_tr["S1"]["sc_orig"] = sim_e.gcol(dfs_tr["S1"], "sc_C_sector_leader", np.nan)
    dfs_tr["S2"]["sc_2b"] = harn.score_from_terms(dfs_tr["S2"], "sc_orig", s2_t, 1.0)
    dfs_tr["S3"]["sc_orig"] = sim_e.gcol(dfs_tr["S3"], "score", np.nan)
    dfs_tr["S4"]["sc_2b"] = harn.score_from_terms(dfs_tr["S4"], "orig_sc", s4_t, 1.0)
    th0 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    sc_cols = {"S1": "sc_orig", "S2": "sc_2b", "S3": "sc_orig", "S4": "sc_2b"}
    q_v3_tr = {f: sim_e.build_fam_queue_w5(dfs_tr[f], f, hub_tr, sc_cols[f], th0[f], end_cutoff=TRUNC_HI) for f in ("S1", "S2", "S3", "S4")}
    del dfs_tr
    gc.collect()

    extend_hub_from_cube_npz(hub_tr, cube_tr_p, pool_tr["code6"].astype(str).str.zfill(6).unique())
    ms = locked["merge_spec"]
    sq_tr = {"SPIRAL": build_spiral_queue(pool_tr, sc_tr, float(ms["thr_m"]) - 2.0, hub_tr)}
    holds_m = {"S1": 15, "S2": 10, "S3": 10, "S4": 20, "SPIRAL": int(ms["hold_m"])}
    sim_mg_tr = sim_e.run_w5_sim(
        hub_tr, siphon_tr, q_v3_tr, tags_tr, sq_tr, ("S1", "S2", "S3", "S4", "SPIRAL"),
        "2021-01-04", TRUNC_HI, 30.0, "fusion", {**th0, "SPIRAL": float(ms["thr_m"])},
        {"mode": "FIXED", "holds": holds_m}, {"mode": "FIXED"}, None,
        prio_order=("S1", "S3", "S2", "S4", "SPIRAL"),
        idle_fill_fams=("SPIRAL",), swing_min_flat_days=int(ms["min_flat"]),
    )
    dr_mg_full = np.asarray(trunc_ref["merged"]["daily_ret"], dtype=np.float64)
    mg_pre_diff = float(np.max(np.abs(sim_mg_tr["daily_ret"][:-1] - dr_mg_full[:-1])))
    assert mg_pre_diff <= 1e-12, f"Merged trunc drift: {mg_pre_diff}"

    pool_tr_p.unlink(missing_ok=True)
    cube_tr_p.unlink(missing_ok=True)
    return {
        "cutoff": TRUNC_HI,
        "standalone_pre_terminal_diff": st_pre_diff,
        "merged_pre_terminal_diff": mg_pre_diff,
        "max_diff": max(st_pre_diff, mg_pre_diff),
        "n_days_checked": int(len(dr_st_full) - 1),
        "passed": True,
    }


def extend_hub_from_cube_npz(hub: dict[str, Any], cube_npz_path: Path, active_codes: Any) -> None:
    """Extend hub arrays one key at a time for any code in active_codes missing from w3b_px_hub."""
    missing = sorted(set(str(c).zfill(6) for c in active_codes) - set(hub["c2m"].keys()))
    if not missing:
        return
    npz_ext = np.load(cube_npz_path, allow_pickle=False)
    T_h, M_h = hub["T"], hub["M"]
    M_new = M_h + len(missing)
    c2j_cube = {str(c): j for j, c in enumerate(npz_ext["codes"])}
    hub_d_to_cube_t = {str(d): t for t, d in enumerate(npz_ext["cal"])}
    ext_t_h = [t for t, d in enumerate(hub["dates"]) if str(d) in hub_d_to_cube_t]
    ext_t_c = [hub_d_to_cube_t[str(hub["dates"][t])] for t in ext_t_h]
    for k_arr, shape_fill, dtype in [
        ("ht", False, bool), ("ao", np.nan, np.float32), ("ah", np.nan, np.float32),
        ("al", np.nan, np.float32), ("ac_ff", np.nan, np.float32), ("is_zt", False, bool),
        ("sellable_open_e", False, bool), ("buyable_open_e", False, bool),
    ]:
        old = hub.pop(k_arr)
        new_arr = np.full((T_h, M_new), shape_fill, dtype=dtype)
        new_arr[:, :M_h] = old
        del old
        cube_k = {"sellable_open_e": "sellable_open", "buyable_open_e": "buyable_open"}.get(k_arr, k_arr)
        c_mat = npz_ext[cube_k]
        for idx_new, mc in enumerate(missing):
            jc = c2j_cube.get(mc, -1)
            if jc >= 0:
                new_arr[ext_t_h, M_h + idx_new] = c_mat[ext_t_c, jc]
        del c_mat
        hub[k_arr] = new_arr
        gc.collect()
    npz_ext.close()
    hub["board_id"] = np.r_[hub["board_id"], np.array([3 if c.startswith(("688", "689")) else (2 if c.startswith(("300", "301")) else 1) for c in missing], dtype=np.int8)]
    hub["codes"] = np.r_[hub["codes"], np.array(missing, dtype="<U6")]
    new_tks = np.array([f"{c}.{'SH' if c.startswith(('60', '68')) else 'SZ'}" for c in missing], dtype=str)
    hub["tickers"] = np.r_[hub["tickers"], new_tks]
    for idx_new, mc in enumerate(missing):
        hub["c2m"][mc] = M_h + idx_new
        hub["t2m"][f"{mc}.{'SH' if mc.startswith(('60', '68')) else 'SZ'}"] = M_h + idx_new
    hub["M"] = M_new


def build_spiral_queue(pool: pd.DataFrame, sc_arr: np.ndarray, thr_q: float, hub: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    """Build strictly causal T+1 09:25 queue for SPIRAL_SWING sorted by score then stk_turn_ratio_20d."""
    d2i_h, c2m_h, T_h = hub["d2i"], hub["c2m"], hub["T"]
    m_ok = np.isfinite(sc_arr) & (sc_arr >= float(thr_q))
    sub_p = pool.loc[m_ok, ["date", "code6", "stk_turn_ratio_20d", "t1_open_gap"]].copy()
    sub_p["sc"] = sc_arr[m_ok]
    sub_p = sub_p.sort_values(["date", "sc", "stk_turn_ratio_20d", "code6"], ascending=[True, False, False, True], kind="mergesort")
    q: dict[int, list[dict[str, Any]]] = {}
    for ds, grp in sub_p.groupby("date", sort=False):
        sig_t = d2i_h.get(str(ds), -1)
        ent_t = sig_t + 1
        if sig_t < 0 or ent_t >= T_h - 1:
            continue
        lst = []
        for rk, r in enumerate(grp.head(5).itertuples(index=False), 1):
            m_idx = c2m_h.get(str(r.code6).zfill(6), -1)
            if m_idx < 0 or not hub["buyable_open_e"][ent_t, m_idx]:
                continue
            px_e = float(hub["ao"][ent_t, m_idx])
            if np.isfinite(px_e) and px_e > 0:
                lst.append({
                    "m": int(m_idx), "code": str(r.code6).zfill(6), "ticker": str(hub["tickers"][m_idx]),
                    "sig_t": int(sig_t), "ent_t": int(ent_t), "score": float(r.sc),
                    "tie": float(r.stk_turn_ratio_20d), "rank": rk, "buy_mode": "OPEN",
                    "p_in": px_e, "name": str(r.code6).zfill(6), "sw2": "SPIRAL",
                    "gap_pct": round(float(r.t1_open_gap) * 100.0, 2), "d1_amt_yi": 0.0,
                    "is_20": bool(int(hub["board_id"][m_idx]) in (2, 3)),
                })
        if lst:
            q[int(ent_t)] = lst
    return q
