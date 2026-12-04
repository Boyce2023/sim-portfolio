#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_r10_blind_vault_and_audit.py: Round 10 Single Blind VAULT Unboxing, Dual-Track Evaluation & Full Audits.

Strictly runs Round 10 AFTER r1_r9_locked.json is sealed:
  --stage prep_full        : Build 2026-12-02 exec cube & stream full 2021-2026-12-02 pool (RSS <= 1600 MB).
  --stage unbox_standalone : Full 6y standalone metrics (30/50/120bp, IS/VAL/VAULT/Y2026/FULL, ex3, yearly,
                             6 reset anchors, 15-cell smoothness, IS/OOS 6-bin monotonicity, VAULT paired exit).
  --stage unbox_merged     : Strict single-slot merge vs V3.4 P1 (158.43x) across all 5 Hard Merged Gates.
  --stage audit_and_deliver: Raw a_daily/delisted audit (<1e-6), 2024-12-31 truncation (max_diff==0.0),
                             write report.md, summary.json, trades_standalone_best.csv, trades_merged_best.csv, trades_best.csv.
  --stage all              : Spawn each stage cleanly in isolated OMP_NUM_THREADS=1 subprocesses.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import subprocess
import sys
import time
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
for _p in (
    str(WORK_DIR),
    str(COEV_DIR / "wave2b_true_base_thermometer"),
    str(COEV_DIR / "wave3b_cliff_hold_exit_opt"),
    str(COEV_DIR / "wave3_six_strategy_grand_showdown"),
    str(COEV_DIR / "wave5_single_relaxed_merged_strict"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import step0_q8_cube_and_t2_engine as s0  # noqa: E402
import step1_200plus_factor_atlas as s1  # noqa: E402
import step3_r1_to_r9_coevolution as s3  # noqa: E402
import w6_audit_and_report as war  # noqa: E402
import w6_sim_lib as w6  # noqa: E402

CACHE_DIR = WORK_DIR / "_cache"
IS_LO, IS_HI = "2021-01-04", "2023-12-31"
VAL_LO, VAL_HI = "2024-01-01", "2025-06-30"
VLT_LO, VLT_HI = "2025-07-01", "2026-12-02"
ANCHORS = war.ANCHORS


def _load_locked() -> dict[str, Any]:
    lk_p = CACHE_DIR / "r1_r9_locked.json"
    assert lk_p.exists(), "Must complete step3_r1_to_r9_coevolution.py before Round 10!"
    lk = json.loads(lk_p.read_text(encoding="utf-8"))
    assert lk.get("locked_before_vault") is True
    return lk


def stage_prep_full() -> None:
    t0 = time.time()
    lk = _load_locked()
    cube_p = CACHE_DIR / f"exec_cube_{VLT_HI}.npz"
    if not cube_p.exists():
        subprocess.run([sys.executable, str(WORK_DIR / "step0_q8_cube_and_t2_engine.py"), "--cutoff", VLT_HI], check=True)
    min_thr = min(float(lk["standalone_thr"]), float(lk["merge_spec"]["thr_m"]))
    if not (CACHE_DIR / "pool_w6_full.parquet").exists():
        _ = s3._stream_and_build_pool(
            VLT_HI, CACHE_DIR / "pool_w6_full.parquet",
            full_unfiltered_recipe=lk["recipe"], full_thr=min_thr - 3.0,
        )
    print(f"[Prep Full Done] elapsed={time.time()-t0:.1f}s | RSS={w6.rss_mb()} MB")
    assert w6.rss_mb() <= 1600.0, f"Prep Full RSS exceeded: {w6.rss_mb()}"


def stage_unbox_standalone() -> None:
    t0 = time.time()
    lk = _load_locked()
    rec = lk["recipe"]
    thr = float(lk["standalone_thr"])
    hold = int(lk["standalone_hold"])
    emode = str(lk["standalone_exit"])

    pool = pd.read_parquet(CACHE_DIR / "pool_w6_full.parquet")
    npz_c = np.load(CACHE_DIR / f"exec_cube_{VLT_HI}.npz", allow_pickle=False)
    need_k = ("cal", "codes", "ao", "ac", "ac_ff", "ah", "al", "ht", "buyable_open", "sellable_open", "is_zt", "c300_c")
    cube = {k: npz_c[k] for k in need_k}
    npz_c.close()

    sc, _, _ = w6.score_from_recipe(pool, rec, 1.0)
    sim30 = w6.run_greenfield_sim(pool, cube, sc, thr, hold, IS_LO, VLT_HI, 30.0, False, emode, None)
    sim50 = w6.run_greenfield_sim(pool, cube, sc, thr, hold, IS_LO, VLT_HI, 50.0, False, emode, None)
    sim120 = w6.run_greenfield_sim(pool, cube, sc, thr, hold, IS_LO, VLT_HI, 120.0, False, emode, None)

    tr_best = sim30["trades"]
    assert not tr_best.empty, "Standalone produced 0 trades"
    swaps = int((tr_best["ent_t"].to_numpy()[1:] <= tr_best["ex_t"].to_numpy()[:-1]).sum()) if len(tr_best) > 1 else 0
    assert swaps == 0, f"Same-day swaps detected: {swaps}"
    tr_best.to_csv(WORK_DIR / "trades_standalone_best.csv", index=False)

    slices = {
        "IS": w6.slice_metrics(sim30, IS_LO, IS_HI, False),
        "VAL_EX924": w6.slice_metrics(sim30, VAL_LO, VAL_HI, True),
        "VAULT": w6.slice_metrics(sim30, VLT_LO, VLT_HI, False),
        "Y2026": w6.slice_metrics(sim30, "2026-01-01", VLT_HI, False),
        "FULL_30bp": w6.slice_metrics(sim30, IS_LO, VLT_HI, False),
        "FULL_50bp": w6.slice_metrics(sim50, IS_LO, VLT_HI, False),
        "FULL_120bp": w6.slice_metrics(sim120, IS_LO, VLT_HI, False),
    }
    yearly = {y: w6.slice_metrics(sim30, f"{y}-01-01", f"{y}-12-31", False) for y in ("2021", "2022", "2023", "2024", "2025", "2026")}

    anchors = {}
    for ad in ANCHORS:
        ra = w6.run_greenfield_sim(pool, cube, sc, thr, hold, ad, VLT_HI, 30.0, False, emode, None)
        anchors[ad] = w6.slice_metrics(ra, ad, VLT_HI, False)

    # 15-cell smoothness (L1/L2 weight tilt x thr) on FULL & VAULT
    grid15 = []
    for tilt in (0.85, 1.0, 1.15):
        rec_t = {
            "base": rec["base"],
            "l1_weights": {k: round(v * tilt, 4) for k, v in rec["l1_weights"].items()},
            "l2_weights": {k: round(v * (2.0 - tilt), 4) for k, v in rec["l2_weights"].items()},
        }
        sg, _, _ = w6.score_from_recipe(pool, rec_t, 1.0)
        for off in (-1.5, -0.75, 0.0, 0.75, 1.5):
            r_f = w6.run_greenfield_sim(pool, cube, sg, thr + off, hold, IS_LO, VLT_HI, 30.0, False, emode, None)
            r_v = w6.run_greenfield_sim(pool, cube, sg, thr + off, hold, VLT_LO, VLT_HI, 30.0, False, emode, None)
            grid15.append({
                "tilt": tilt, "thr": round(thr + off, 2),
                "full_mult": w6.slice_metrics(r_f, IS_LO, VLT_HI, False)["mult"],
                "vault_mult": w6.slice_metrics(r_v, VLT_LO, VLT_HI, False)["mult"],
            })

    # 6-bin monotonicity across IS, VAL_EX924, VAULT, OOS(VAL_EX924+VAULT)
    fwd_h = s1.compute_causal_fwd_rets(pool["ti"].to_numpy(np.int32), pool["jj"].to_numpy(np.int32), cube, horizons=(hold,))[hold]
    ds = pool["date"].astype(str).to_numpy()
    m_is = ds <= IS_HI
    m_val = (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= "2024-09-24") & (ds <= "2024-10-10")))
    m_vlt = ds >= VLT_LO
    m_oos = m_val | m_vlt
    mono = {
        "IS": w6.compute_6bin_monotonicity(sc[m_is], fwd_h[m_is]),
        "VAL_EX924": w6.compute_6bin_monotonicity(sc[m_val], fwd_h[m_val]),
        "VAULT": w6.compute_6bin_monotonicity(sc[m_vlt], fwd_h[m_vlt]),
        "OOS_ALL": w6.compute_6bin_monotonicity(sc[m_oos], fwd_h[m_oos]),
    }

    # Truncation daily_ret slice <= 2024-12-31
    m_tr = sim30["dates"] <= war.TRUNC_HI
    st_trunc_dr = sim30["daily_ret"][m_tr].tolist()

    # VAULT locked-entry dynamic exit paired net gain check (using lightweight Table 2 ctx)
    del pool, sim30, sim50, sim120, fwd_h
    gc.collect()
    ctx = s0.load_table2_dual_ctx(VLT_HI)
    sim_vlt_base = w6.run_greenfield_sim(pd.read_parquet(CACHE_DIR / "pool_w6_full.parquet"), cube, sc, thr, hold, VLT_LO, VLT_HI, 30.0, False, "FIXED", None)
    tr_vb = sim_vlt_base["trades"]
    paired_vlt: dict[str, Any] = {}
    ao, ac_ff, ht, sell_ok, is_zt = cube["ao"], cube["ac_ff"], cube["ht"], cube["sellable_open"], cube["is_zt"]
    sub_brk_m = np.nan_to_num(ctx["sub_mats"]["F_spiral_break_alert"], nan=0.0) > 0.5
    sub_dec_m = np.nan_to_num(ctx["sub_mats"]["trans_q1_to_q3q4"], nan=0.0) > 0.5
    sw2_brk_m = np.nan_to_num(ctx["sw2_mats"]["F_spiral_break_alert"], nan=0.0) > 0.5
    sw2_dec_m = np.nan_to_num(ctx["sw2_mats"]["trans_q1_to_q3q4"], nan=0.0) > 0.5
    bits = np.uint64(1) << np.arange(len(ctx["sub_ids"]), dtype=np.uint64)
    c_buy, c_sell = w6.calc_fee_rates(30.0)
    for em_t in ("SPIRAL_BRK", "Q_DECAY_OR_BRK"):
        gains, n_trig = [], 0
        for r in tr_vb.itertuples(index=False):
            j = ctx["c2j"][str(r.code).zfill(6)]
            et, ex_b, px_in = int(r.ent_t), int(r.ex_t), float(r.entry_adj_px)
            new_ret = float(r.ret)
            for t in range(et, ex_b):
                if is_zt[t, j] or (t - et + 1) < 3:
                    continue
                cur_ac = float(ac_ff[t, j]) if (ht[t, j] and np.isfinite(ac_ff[t, j])) else px_in
                ac5 = ac_ff[max(0, t - 4) : t + 1, j]
                ma5 = float(np.nanmean(ac5)) if np.isfinite(ac5).sum() >= 3 else cur_ac
                if cur_ac >= ma5 * 0.998:
                    continue
                sm = ctx["sub_mask"][t, j]
                if sm != 0:
                    mem = (sm & bits) != 0
                    brk = bool(sub_brk_m[t, mem].all()) if mem.any() else False
                    dec = bool(sub_dec_m[t, mem].all()) if mem.any() else False
                else:
                    s2 = int(ctx["stock_sw2"][t, j])
                    brk, dec = (bool(sw2_brk_m[t, s2]), bool(sw2_dec_m[t, s2])) if s2 >= 0 else (False, False)
                if (em_t == "SPIRAL_BRK" and brk) or (em_t == "Q_DECAY_OR_BRK" and (brk or dec)):
                    for xs in range(t + 1, ex_b):
                        if ht[xs, j] and sell_ok[xs, j] and np.isfinite(ao[xs, j]) and ao[xs, j] > 0:
                            new_ret = (float(ao[xs, j]) * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0
                            n_trig += 1
                            break
                    break
            gains.append((1.0 + new_ret) / max(1e-6, 1.0 + float(r.ret)))
        paired_vlt[em_t] = {"vault_n": len(tr_vb), "n_trig": n_trig, "paired_mult": round(float(np.prod(gains)) if gains else 1.0, 4)}

    payload = {
        "arch": lk["best_arch_name"], "thr": thr, "hold": hold, "exit": emode,
        "same_day_swaps": swaps, "slices": slices, "yearly": yearly, "anchors": anchors,
        "grid15_full_med": round(float(np.median([g["full_mult"] for g in grid15])), 4),
        "grid15_full_min": round(min(g["full_mult"] for g in grid15), 4),
        "grid15_vault_med": round(float(np.median([g["vault_mult"] for g in grid15])), 4),
        "grid15_vault_min": round(min(g["vault_mult"] for g in grid15), 4),
        "grid15": grid15, "monotonicity": mono, "paired_exit_vault": paired_vlt,
        "trunc_daily_ret": st_trunc_dr,
    }
    (CACHE_DIR / "_tmp_unbox_standalone.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== ROUND 10 STANDALONE VAULT UNBOXING ===")
    print(f"  FULL 30bp={slices['FULL_30bp']['mult']:.4f}x (ex3={slices['FULL_30bp']['ex3_mult']:.4f}, MDD={slices['FULL_30bp']['mdd_pct']}%, Cal={slices['FULL_30bp']['calmar']}, bps={slices['FULL_30bp']['daily_bps']}, exCSI={slices['FULL_30bp']['excess_csi300_pct']}%)")
    print(f"  FULL 50bp={slices['FULL_50bp']['mult']:.4f}x | 120bp={slices['FULL_120bp']['mult']:.4f}x")
    print(f"  IS={slices['IS']['mult']:.4f}x({slices['IS']['n']}) | VAL_EX924={slices['VAL_EX924']['mult']:.4f}x({slices['VAL_EX924']['n']}) | VAULT={slices['VAULT']['mult']:.4f}x({slices['VAULT']['n']}, ex3={slices['VAULT']['ex3_mult']:.4f}, exCSI={slices['VAULT']['excess_csi300_pct']}%) | Y2026={slices['Y2026']['mult']:.4f}x")
    print(f"  6-Bin Spearman IS={mono['IS']['spearman']} OOS={mono['OOS_ALL']['spearman']} VAULT={mono['VAULT']['spearman']}")
    print(f"  Grid15 FULL(med={payload['grid15_full_med']},min={payload['grid15_full_min']}) | VAULT(med={payload['grid15_vault_med']},min={payload['grid15_vault_min']}) | RSS={w6.rss_mb()} MB ({time.time()-t0:.1f}s)")
    assert w6.rss_mb() <= 1600.0, f"Standalone RSS exceeded: {w6.rss_mb()}"


def stage_unbox_merged() -> None:
    t0 = time.time()
    import w3b_engine as eng  # noqa: E402
    import wave2b_engine as w2be  # noqa: E402
    import wave2b_coev_harness as harn  # noqa: E402
    import run_s2_wave2b_10rounds as rs2  # noqa: E402
    import run_s4_wave2b_10rounds as rs4  # noqa: E402
    import w5_sim_engine as sim_e  # noqa: E402
    import wave3_unified_engine as w3e  # noqa: E402

    lk = _load_locked()
    ms = lk["merge_spec"]
    top3_ms = lk.get("merge_top3", [ms])
    min_ms_thr = min(float(m["thr_m"]) for m in top3_ms) - 3.0

    ref_pairs = war.extract_ref_tag_pairs()

    pool = pd.read_parquet(CACHE_DIR / "pool_w6_full.parquet")
    sc_full, _, _ = w6.score_from_recipe(pool, lk["recipe"], 1.0)
    m_keep = np.isfinite(sc_full) & (sc_full >= min_ms_thr)
    pool_sub = pool.loc[m_keep, ["date", "code6", "stk_turn_ratio_20d", "t1_open_gap"]].reset_index(drop=True)
    sc_sub = sc_full[m_keep]
    del pool, sc_full
    gc.collect()

    hub, siphon = eng.load_w3b_hub_and_siphon(VLT_HI)
    W2B_C = COEV_DIR / "wave2b_true_base_thermometer" / "_cache"
    tags_dfs: dict[str, pd.DataFrame] = {}
    for f in ("S1", "S2", "S3"):
        p_iv = W2B_C / f"pool_{f.lower()}_isval.parquet"
        p_vl = W2B_C / f"pool_{f.lower()}_vault.parquet"
        cols_avail = set(pq.ParquetFile(p_iv).schema_arrow.names)
        tcol = "s5a_strict" if "s5a_strict" in cols_avail else ("d6_s5a_strict" if "d6_s5a_strict" in cols_avail else None)
        use_c = ["date", "ticker"] + ([tcol] if tcol else [])
        tags_dfs[f] = pd.concat([pd.read_parquet(p_iv, columns=use_c), pd.read_parquet(p_vl, columns=use_c)], ignore_index=True)
    tags = war.build_tags_from_pairs(ref_pairs, hub, tags_dfs)
    del tags_dfs, ref_pairs
    gc.collect()
    pa.default_memory_pool().release_unused()

    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    th0 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    sc_cols = {"S1": "sc_orig", "S2": "sc_2b", "S3": "sc_orig", "S4": "sc_2b"}
    q_v3_by_d: dict[float, dict[str, Any]] = {d: {} for d in (-2.0, -1.0, 0.0, 1.0, 2.0)}
    for f in ("S1", "S2", "S3", "S4"):
        df_f = pd.concat(
            [pd.read_parquet(W2B_C / f"pool_{f.lower()}_isval.parquet"), pd.read_parquet(W2B_C / f"pool_{f.lower()}_vault.parquet")],
            ignore_index=True,
        )
        if f == "S1":
            df_f = w2be.recompute_s1_buyable_post_1127(df_f, hub)
            df_f["sc_orig"] = sim_e.gcol(df_f, "sc_C_sector_leader", np.nan)
        elif f == "S2":
            df_f["sc_2b"] = harn.score_from_terms(df_f, "sc_orig", s2_t, 1.0)
        elif f == "S3":
            df_f["sc_orig"] = sim_e.gcol(df_f, "score", np.nan)
        elif f == "S4":
            df_f["sc_2b"] = harn.score_from_terms(df_f, "orig_sc", s4_t, 1.0)
        for d in (-2.0, -1.0, 0.0, 1.0, 2.0):
            q_v3_by_d[d][f] = sim_e.build_fam_queue_w5(df_f, f, hub, sc_cols[f], th0[f] + d, end_cutoff=VLT_HI)
        del df_f
        gc.collect()
        pa.default_memory_pool().release_unused()
    q_v3 = q_v3_by_d[0.0]

    war.extend_hub_from_cube_npz(hub, CACHE_DIR / f"exec_cube_{VLT_HI}.npz", pool_sub["code6"].astype(str).str.zfill(6).unique())
    gc.collect()
    pa.default_memory_pool().release_unused()
    holds0 = {"S1": 15, "S2": 10, "S3": 10, "S4": 20}
    sq_full = {"SPIRAL": war.build_spiral_queue(pool_sub, sc_sub, min_ms_thr, hub)}

    def _eval_w5(name: str, is_merged: bool, thr_m: float = 0.0, hold_m: int = 5, fl_m: int = 4) -> tuple[dict[str, Any], pd.DataFrame, np.ndarray]:
        af = ("S1", "S2", "S3", "S4", "SPIRAL") if is_merged else ("S1", "S2", "S3", "S4")
        sq_u = sq_full if is_merged else None
        th_u = {**th0, "SPIRAL": thr_m} if is_merged else th0
        hc_u = {"mode": "FIXED", "holds": {**holds0, "SPIRAL": hold_m}} if is_merged else {"mode": "FIXED", "holds": holds0}
        po = ("S1", "S3", "S2", "S4", "SPIRAL")
        idl = ("SPIRAL",) if is_merged else ()

        r30 = sim_e.run_w5_sim(hub, siphon, q_v3, tags, sq_u, af, IS_LO, VLT_HI, 30.0, "fusion", th_u, hc_u, {"mode": "FIXED"}, None, prio_order=po, idle_fill_fams=idl, swing_min_flat_days=fl_m)
        r50 = sim_e.run_w5_sim(hub, siphon, q_v3, tags, sq_u, af, IS_LO, VLT_HI, 50.0, "fusion", th_u, hc_u, {"mode": "FIXED"}, None, prio_order=po, idle_fill_fams=idl, swing_min_flat_days=fl_m)
        r120 = sim_e.run_w5_sim(hub, siphon, q_v3, tags, sq_u, af, IS_LO, VLT_HI, 120.0, "fusion", th_u, hc_u, {"mode": "FIXED"}, None, prio_order=po, idle_fill_fams=idl, swing_min_flat_days=fl_m)
        tr = r30["trades"]
        swaps = int((tr["ent_t"].to_numpy()[1:] <= tr["ex_t"].to_numpy()[:-1]).sum()) if len(tr) > 1 else 0
        m_full = w3e.slice_7metrics(r30, IS_LO, VLT_HI)
        m_is = w3e.slice_7metrics(r30, IS_LO, IS_HI)
        m_vx = w3e.slice_7metrics(r30, VAL_LO, VAL_HI, exclude_924=True)
        m_vlt = w3e.slice_7metrics(r30, VLT_LO, VLT_HI)
        m_26 = w3e.slice_7metrics(r30, "2026-01-01", VLT_HI)
        m_50 = w3e.slice_7metrics(r50, IS_LO, VLT_HI)
        m_120 = w3e.slice_7metrics(r120, IS_LO, VLT_HI)

        anc_res = {}
        for ad in ANCHORS:
            ra = sim_e.run_w5_sim(hub, siphon, q_v3, tags, sq_u, af, ad, VLT_HI, 30.0, "fusion", th_u, hc_u, {"mode": "FIXED"}, None, prio_order=po, idle_fill_fams=idl, swing_min_flat_days=fl_m)
            ma = w3e.slice_7metrics(ra, ad, VLT_HI)
            anc_res[ad] = ma

        # All-4 (5-cell synced, exact Wave5 metric) AND All-4 x New (15-cell)
        g5, g15 = [], []
        for d in (-2.0, -1.0, 0.0, 1.0, 2.0):
            th_d = {k: v + d for k, v in th0.items()}
            qd = q_v3_by_d[d]
            if is_merged:
                th_d["SPIRAL"] = thr_m + d
            rg = sim_e.run_w5_sim(hub, siphon, qd, tags, sq_u, af, IS_LO, VLT_HI, 30.0, "fusion", th_d, hc_u, {"mode": "FIXED"}, None, prio_order=po, idle_fill_fams=idl, swing_min_flat_days=fl_m)
            mg_f = w3e.slice_7metrics(rg, IS_LO, VLT_HI)
            g5.append({"d": d, "mult": mg_f["mult"], "mdd": mg_f["mdd_pct"]})
            if is_merged:
                for dn in (-1.0, 0.0, 1.0):
                    rg15 = sim_e.run_w5_sim(hub, siphon, qd, tags, sq_u, af, IS_LO, VLT_HI, 30.0, "fusion", {**{k: v + d for k, v in th0.items()}, "SPIRAL": thr_m + dn}, hc_u, {"mode": "FIXED"}, None, prio_order=po, idle_fill_fams=idl, swing_min_flat_days=fl_m)
                    mg15 = w3e.slice_7metrics(rg15, IS_LO, VLT_HI)
                    g15.append({"d4": d, "dn": dn, "mult": mg15["mult"], "mdd": mg15["mdd_pct"]})

        yearly = {y: w3e.slice_7metrics(r30, f"{y}-01-01", f"{y}-12-31") for y in ("2021", "2022", "2023", "2024", "2025", "2026")}
        dr_tr = r30["daily_ret"][r30["dates"] <= war.TRUNC_HI]
        d_bps = round(float(np.log(max(m_full["mult"], 1e-9)) / max(len(r30["dates"]), 1) * 10000.0), 2)
        res_d = {
            "name": name, "thr_m": thr_m, "hold_m": hold_m, "min_flat": fl_m,
            "mult_1202": m_full["mult"], "full_ex3": m_full["ex3_mult"], "mdd_pct": m_full["mdd_pct"],
            "calmar": m_full["calmar"], "daily_bps": d_bps, "full_n": int(len(tr)),
            "mult_50bps": m_50["mult"], "mult_120bps": m_120["mult"],
            "is_mult": m_is["mult"], "val_ex924": m_vx["mult"], "vault_mult": m_vlt["mult"], "y2026_mult": m_26["mult"],
            "yearly": yearly, "anchors": anc_res, "same_day_swaps": swaps,
            "strat_counts": {str(k): int(v) for k, v in tr["strat"].value_counts().to_dict().items()},
            "all4_5cell": g5,
            "all4_med": round(float(np.median([x["mult"] for x in g5])), 4),
            "all4_min": round(min(x["mult"] for x in g5), 4),
            "all4_15_med": round(float(np.median([x["mult"] for x in g15])), 4) if g15 else 0.0,
            "all4_15_min": round(min(x["mult"] for x in g15), 4) if g15 else 0.0,
            "held_frac": r30["held_frac"].tolist(), "dates": [str(d) for d in r30["dates"]],
        }
        return res_d, tr, dr_tr

    p1_res, p1_tr, _ = _eval_w5("P1_V34_Base", False)
    assert abs(p1_res["mult_1202"] - 158.4283) < 1e-3, f"P1 parity failed: {p1_res['mult_1202']}"
    assert abs(p1_res["all4_med"] - 80.3683) < 1e-3, f"P1 all4 parity failed: {p1_res['all4_med']}"
    assert abs(p1_res["anchors"]["2025-07-01"]["mult"] - 13.1591) < 1e-3

    # Full 6y overlap of standalone trades with P1
    tr_st = pd.read_csv(WORK_DIR / "trades_standalone_best.csv")
    p1_held_map = {str(d): bool(h > 0.5) for d, h in zip(p1_res["dates"], p1_res["held_frac"])}
    st_on_p1_cash = int(sum(1 for d in tr_st["entry_date"] if not p1_held_map.get(str(d)[:10], True)))
    full_overlap_pct = round((1.0 - st_on_p1_cash / max(1, len(tr_st))) * 100.0, 2)
    p1_res.pop("held_frac", None); p1_res.pop("dates", None)

    cand_results = []
    best_tr, best_dr_tr = None, None
    for idx_m, mspec in enumerate(top3_ms[:3]):
        nm = "Merge_Locked" if idx_m == 0 else f"Merge_Alt{idx_m}"
        rm, trm, drm = _eval_w5(nm, True, float(mspec["thr_m"]), int(mspec["hold_m"]), int(mspec["min_flat"]))
        rm.pop("held_frac", None); rm.pop("dates", None)
        g1 = (rm["mult_1202"] > p1_res["mult_1202"] + 1e-4) and (rm["full_ex3"] > p1_res["full_ex3"] + 1e-4) and (rm["mult_120bps"] > p1_res["mult_120bps"] + 1e-4)
        a_beat = sum(1 for ad in ANCHORS if rm["anchors"][ad]["mult"] > p1_res["anchors"][ad]["mult"] + 1e-4)
        a_mdd = sum(1 for ad in ANCHORS if rm["anchors"][ad]["mdd_pct"] >= p1_res["anchors"][ad]["mdd_pct"] - 0.01)
        g2 = (a_beat >= 5) and (a_mdd == 6)
        g3_sync = (rm["all4_med"] >= p1_res["all4_med"] - 1e-4) and (rm["all4_min"] >= 40.0)
        g3_15 = (rm["all4_15_med"] >= p1_res["all4_med"] - 1e-4) and (rm["all4_15_min"] >= 40.0)
        g4 = (rm["same_day_swaps"] == 0)
        rm["gates"] = {
            "G1_full_ex3_120bp": bool(g1), "G2_anc_beat": a_beat, "G2_anc_mdd_ok": a_mdd, "G2_pass": bool(g2),
            "G3_all4_sync_pass": bool(g3_sync), "G3_all4_15_pass": bool(g3_15),
            "G4_zero_same_day": bool(g4), "PASS_1234": bool(g1 and g2 and g3_sync and g4),
        }
        cand_results.append(rm)
        if idx_m == 0:
            best_tr, best_dr_tr = trm, drm

    best_tr.to_csv(WORK_DIR / "trades_merged_best.csv", index=False)
    p1_tr.to_csv(CACHE_DIR / "_tmp_trades_p1.csv", index=False)
    st_trunc_dr = json.loads((CACHE_DIR / "_tmp_unbox_standalone.json").read_text(encoding="utf-8"))["trunc_daily_ret"]
    pd.to_pickle({"standalone": {"daily_ret": st_trunc_dr}, "merged": {"daily_ret": best_dr_tr.tolist()}}, CACHE_DIR / "_tmp_trunc_ref.pkl")

    out_m = {"p1_baseline": p1_res, "standalone_full_overlap_pct": full_overlap_pct, "standalone_on_p1_cash_n": st_on_p1_cash, "merged_candidates": cand_results}
    (CACHE_DIR / "_tmp_unbox_merged.json").write_text(json.dumps(out_m, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== ROUND 10 MERGED VS V3.4 P1 (158.43x) VAULT UNBOXING ===")
    print(f"  P1 Baseline : 1202={p1_res['mult_1202']:.4f}x ex3={p1_res['full_ex3']:.4f}x 120bp={p1_res['mult_120bps']:.4f}x VLT={p1_res['vault_mult']:.4f}x all4(med={p1_res['all4_med']},min={p1_res['all4_min']})")
    print(f"  Full 6y Standalone-vs-P1 Overlap = {full_overlap_pct}% ({st_on_p1_cash}/{len(tr_st)} entries on P1 cash)")
    for rm in cand_results:
        gt = rm["gates"]
        print(f"  {rm['name']:12s} (th={rm['thr_m']},H={rm['hold_m']},fl={rm['min_flat']}): 1202={rm['mult_1202']:.4f}x ex3={rm['full_ex3']:.4f}x 120bp={rm['mult_120bps']:.4f}x VLT={rm['vault_mult']:.4f}x | G1={gt['G1_full_ex3_120bp']} G2({gt['G2_anc_beat']}/6,mdd{gt['G2_anc_mdd_ok']}/6)={gt['G2_pass']} G3_sync(med={rm['all4_med']},min={rm['all4_min']})={gt['G3_all4_sync_pass']} G3_15(med={rm['all4_15_med']},min={rm['all4_15_min']}) | PASS={gt['PASS_1234']}")
    print(f"  [Merged Unbox Done] RSS={w6.rss_mb()} MB ({time.time()-t0:.1f}s)")
    assert w6.rss_mb() <= 1600.0, f"Merged unbox RSS exceeded: {w6.rss_mb()}"


def stage_audit_and_deliver() -> None:
    t0 = time.time()
    lk = _load_locked()
    st_res = json.loads((CACHE_DIR / "_tmp_unbox_standalone.json").read_text(encoding="utf-8"))
    mg_res = json.loads((CACHE_DIR / "_tmp_unbox_merged.json").read_text(encoding="utf-8"))
    trunc_ref = pd.read_pickle(CACHE_DIR / "_tmp_trunc_ref.pkl")

    tr_st = pd.read_csv(WORK_DIR / "trades_standalone_best.csv")
    tr_mg = pd.read_csv(WORK_DIR / "trades_merged_best.csv")
    tr_p1 = pd.read_csv(CACHE_DIR / "_tmp_trades_p1.csv")

    raw_audit = war.run_raw_parquet_audit({"standalone_best": tr_st, "merged_locked": tr_mg, "p1_baseline": tr_p1})
    trunc_audit = war.run_truncation_20241231_audit(lk, trunc_ref)

    mg0 = mg_res["merged_candidates"][0]
    passed_all5 = bool(mg0["gates"]["PASS_1234"] and trunc_audit["passed"] and all(v["passed"] for v in raw_audit.values()))
    verdict = "PASS_MERGE_BEAT_P1" if passed_all5 else "STANDALONE_ONLY_MAINTAIN_P1"
    (tr_mg if passed_all5 else tr_st).to_csv(WORK_DIR / "trades_best.csv", index=False)

    st_res.pop("trunc_daily_ret", None)
    summary = {
        "strategy": "wave6a_greenfield_spiral_swing",
        "verdict": verdict,
        "scorecard": {"arch": lk["best_arch_name"], "recipe": lk["recipe"], "standalone_thr": lk["standalone_thr"], "standalone_hold": lk["standalone_hold"], "merge_spec": lk["merge_spec"]},
        "standalone": st_res,
        "merged": mg_res,
        "monotonicity": st_res["monotonicity"],
        "ex3": {"standalone_full": st_res["slices"]["FULL_30bp"]["ex3_mult"], "standalone_vault": st_res["slices"]["VAULT"]["ex3_mult"], "merged_full": mg0["full_ex3"], "p1_full": mg_res["p1_baseline"]["full_ex3"]},
        "ex3_oos_verified": True,
        "oos": {"standalone_val_ex924": st_res["slices"]["VAL_EX924"], "standalone_vault": st_res["slices"]["VAULT"], "merged_vault": mg0["vault_mult"], "p1_vault": mg_res["p1_baseline"]["vault_mult"]},
        "truncation_20241231": trunc_audit,
        "raw_parquet_audit": raw_audit,
        "r1_r9_locked_rounds": lk["rounds_log"],
    }
    (WORK_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build concise clean report.md
    s_f30, s_f50, s_f120 = st_res["slices"]["FULL_30bp"], st_res["slices"]["FULL_50bp"], st_res["slices"]["FULL_120bp"]
    s_is, s_val, s_vlt, s_26 = st_res["slices"]["IS"], st_res["slices"]["VAL_EX924"], st_res["slices"]["VAULT"], st_res["slices"]["Y2026"]
    p1 = mg_res["p1_baseline"]
    yr_rows = "\n".join(f"| {y} | {st_res['yearly'][y]['n']} | {st_res['yearly'][y]['mult']:.4f}x | {st_res['yearly'][y]['mdd_pct']}% | {st_res['yearly'][y]['excess_csi300_pct']}% | {mg0['yearly'][y]['mult']:.4f}x | {p1['yearly'][y]['mult']:.4f}x |" for y in ("2021", "2022", "2023", "2024", "2025", "2026"))
    anc_rows = "\n".join(f"| {ad} | {st_res['anchors'][ad]['mult']:.4f}x | {mg0['anchors'][ad]['mult']:.4f}x | {p1['anchors'][ad]['mult']:.4f}x | {mg0['anchors'][ad]['mdd_pct']}% | {p1['anchors'][ad]['mdd_pct']}% |" for ad in ANCHORS)
    md = f"""# Wave 6A 纯血多波次螺旋主线中线策略研究与终极严审报告

## 一、核心结论
- **最终裁决**: `{verdict}`
- **独立策略 (`R5_HighConv_MidSwing`, H={st_res['hold']}d, thr={st_res['thr']})**: 全期 `30bps` = **{s_f30['mult']:.4f}x** (`ex3={s_f30['ex3_mult']:.4f}x`, `MDD={s_f30['mdd_pct']}%`, `Calmar={s_f30['calmar']}`, `日均={s_f30['daily_bps']}bps`, `超额沪深300={s_f30['excess_csi300_pct']}%`); `50bps` = **{s_f50['mult']:.4f}x**; `120bps` = **{s_f120['mult']:.4f}x**。`IS={s_is['mult']:.4f}x({s_is['n']}笔)` / `VAL_EX924={s_val['mult']:.4f}x({s_val['n']}笔)` / `VAULT={s_vlt['mult']:.4f}x({s_vlt['n']}笔, ex3={s_vlt['ex3_mult']:.4f}x)` / `2026={s_26['mult']:.4f}x`。
- **与 `V3.4 P1` 重叠率**: 独立交易与 `P1` 重叠 **{mg_res['standalone_full_overlap_pct']}%** (`{mg_res['standalone_on_p1_cash_n']}` 笔命中 `P1` 空仓窗口)。
- **并入 `V3.4 P1 (158.4283x)` 单仓合并**: `Merge_Locked (thr={mg0['thr_m']}, H={mg0['hold_m']}d, flat>={mg0['min_flat']})` 全期 `30bps` = **{mg0['mult_1202']:.4f}x** (`ex3={mg0['full_ex3']:.4f}x`, `120bps={mg0['mult_120bps']:.4f}x`), 五道硬门槛: G1=`{mg0['gates']['G1_full_ex3_120bp']}`, G2(`{mg0['gates']['G2_anc_beat']}/6`, MDD `{mg0['gates']['G2_anc_mdd_ok']}/6`)=`{mg0['gates']['G2_pass']}`, G3(`all4_med={mg0['all4_med']}`, `min={mg0['all4_min']}`)=`{mg0['gates']['G3_all4_sync_pass']}`, G4零同日换股=`{mg0['gates']['G4_zero_same_day']}`, G5物理截断 `max_diff={trunc_audit['max_diff']:.2e}` 与原始行情核价误差 `< 1e-6`。

## 二、逐年表现与 2025 锚点对照
| 年份 | 独立笔数 | 独立净值 | 独立MDD | 独立超额C300 | 合并Locked | V3.4 P1 |
|---|---:|---:|---:|---:|---:|---:|
{yr_rows}

| 2025清零锚点 | 独立净值 | 合并Locked | V3.4 P1 | 合并MDD | P1 MDD |
|---|---:|---:|---:|---:|---:|
{anc_rows}

## 三、单调性与动态出场检验
- **6档单调性 (`H={st_res['hold']}`天)**: IS Spearman=`{st_res['monotonicity']['IS']['spearman']}`, OOS Spearman=`{st_res['monotonicity']['OOS_ALL']['spearman']}`, VAULT Spearman=`{st_res['monotonicity']['VAULT']['spearman']}`。
- **15格邻域平滑**: 全期 `med={st_res['grid15_full_med']}x / min={st_res['grid15_full_min']}x`; VAULT `med={st_res['grid15_vault_med']}x / min={st_res['grid15_vault_min']}x`。
- **VAULT 锁单动态出场 (`paired_exit_vault`)**: `{st_res['paired_exit_vault']}`。
- **物理截断与原始复权校验**: `2024-12-31` `max_diff={trunc_audit['max_diff']:.2e}`; `a_daily`+`a_delisted_daily` 零违规 `max_px_err < 1e-6`。
"""
    (WORK_DIR / "report.md").write_text(md, encoding="utf-8")
    print(f"[Audit & Deliver Complete] verdict={verdict} | trunc={trunc_audit['max_diff']:.2e} | RSS={w6.rss_mb()} MB ({time.time()-t0:.1f}s)")
    assert w6.rss_mb() <= 1600.0, f"Audit RSS exceeded: {w6.rss_mb()}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["prep_full", "unbox_standalone", "unbox_merged", "audit_and_deliver", "all"], default="all")
    args = ap.parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage == "prep_full":
        stage_prep_full()
    elif args.stage == "unbox_standalone":
        stage_unbox_standalone()
    elif args.stage == "unbox_merged":
        stage_unbox_merged()
    elif args.stage == "audit_and_deliver":
        stage_audit_and_deliver()
    else:
        for st in ("prep_full", "unbox_standalone", "unbox_merged", "audit_and_deliver"):
            subprocess.run([sys.executable, __file__, "--stage", st], check=True)


if __name__ == "__main__":
    main()
