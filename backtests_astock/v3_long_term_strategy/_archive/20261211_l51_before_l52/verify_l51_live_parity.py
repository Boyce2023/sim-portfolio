#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Verify 100% mathematical parity between live L5.1 scoring and L51_CORE_CLEAN backtest."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import gc
import resource
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
V3_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
OV_DIR = ROOT / "sim-portfolio/backtests_astock2/l47_zsxq_theme_upgrade_20261207"
sys.path.insert(0, str(V3_DIR))
sys.path.insert(0, str(L50_DIR))
sys.path.insert(0, str(OV_DIR))

import build_zsxq_pit_theme_overlay as bov
import l41_live_engine as l41
import l46_rules as l46
import l48_attention_rules as l48
import l50_referee as ref
import stage4_l50_modules as s4m

assert "yfinance" not in sys.modules, "D12 violation"

# 6 live-week dates + 2 real historical NONPOL_VOL1D_FIRST_SPIKE trigger dates (2025-04-01, 2025-11-10)
TARGET_DATES = [
    "2025-04-01", "2025-11-10",
    "2026-11-25", "2026-11-26", "2026-11-30", "2026-12-01", "2026-12-03", "2026-12-08",
]
MASTER_PQ = L50_DIR / "l50_master_panel_2021_2026.parquet"
SANITY_PQ = L50_DIR / "l50_sanity_20261208.parquet"
CUTOFF = "2026-12-08"


def _build_one_ov(args: tuple[str, str]) -> str:
    d, out_s = args
    bov.build_overlay(as_of=d, k_thr=3, min_share=0.15, out_overlay=Path(out_s), out_master_shadow=None)
    return out_s


def _compute_true_avm_pair(df: pd.DataFrame, px: dict) -> tuple[np.ndarray, np.ndarray]:
    amt_m, ht_m = px["amt_yi"], px["ht"]
    ti_arr = df["sig_ti"].to_numpy(np.int32)
    jj_arr = df["j"].to_numpy(np.int32)
    cur_v = np.full(len(df), np.nan, dtype=np.float64)
    prv_v = np.full(len(df), np.nan, dtype=np.float64)
    for jv in np.unique(jj_arr):
        m_j = jj_arr == jv
        tr_pos = np.flatnonzero(ht_m[:, int(jv)])
        if not len(tr_pos):
            continue
        am_s = amt_m[tr_pos, int(jv)].astype(np.float64)
        cs = np.concatenate(([0.0], np.cumsum(am_s)))
        idx = np.arange(len(am_s))
        lo = np.maximum(0, idx - 19)
        avm_s = am_s / np.maximum((cs[idx + 1] - cs[lo]) / (idx - lo + 1), 0.05)
        r_idx = np.flatnonzero(m_j)
        pos_k = np.searchsorted(tr_pos, ti_arr[r_idx])
        ok = (pos_k < len(tr_pos)) & (tr_pos[np.minimum(pos_k, len(tr_pos) - 1)] == ti_arr[r_idx])
        cur_v[r_idx[ok]] = avm_s[pos_k[ok]]
        ok_p = ok & (pos_k >= 1)
        prv_v[r_idx[ok_p]] = avm_s[pos_k[ok_p] - 1]
    return cur_v, prv_v


def _load_bt_truth() -> dict[str, pd.DataFrame]:
    m_dates = [d for d in TARGET_DATES if d <= "2026-12-02"]
    s_dates = [d for d in TARGET_DATES if d > "2026-12-02"]
    m_df = pd.read_parquet(MASTER_PQ, filters=[("date", "in", m_dates)])
    s_df = pd.read_parquet(SANITY_PQ, filters=[("date", "in", s_dates)])
    df = pd.concat([m_df, s_df], ignore_index=True)
    px = ref._get_px(CUTOFF)
    bun = s4m.build_pit_bundle(df, px, CUTOFF)
    out = s4m.apply_spec(df, bun, "L5_CORE_CLEAN")
    avm_c, avm_p = _compute_true_avm_pair(df, px)
    sc = out["sc"].copy()
    br = out["br"]
    v1d = (br != "POL") & np.isfinite(avm_p) & (avm_p < 1.5) & (avm_c >= 1.8)
    sc[(sc >= 95.0) & v1d] = -1e9
    df["l51_sc"] = sc
    df["l51_br"] = br
    df["l51_veto"] = out["veto"]
    by_d: dict[str, pd.DataFrame] = {}
    for d in TARGET_DATES:
        sub = df[(df["date"].astype(str) == d) & (df["l51_sc"] >= 95.0) & (~df["l51_veto"].astype(bool))].copy()
        sub = sub.sort_values(["l51_sc", "code6"], ascending=[False, True]).reset_index(drop=True)
        by_d[d] = sub
    del m_df, s_df, df, px, bun, out
    ref._PX_CACHE.clear()
    gc.collect()
    return by_d


def main() -> None:
    bt_by_d = _load_bt_truth()
    ov_paths: dict[str, Path] = {}
    todo: list[tuple[str, str]] = []
    for d in TARGET_DATES:
        ymd = d.replace("-", "")
        existing = Path(f"/tmp/ov_{ymd}.parquet")
        if d == CUTOFF and l46.ZSXQ_THEME_OVERLAY_PQ.exists():
            ov_paths[d] = l46.ZSXQ_THEME_OVERLAY_PQ
        elif existing.exists():
            ov_paths[d] = existing
        else:
            p = Path(f"/tmp/l51_ov_{ymd}.parquet")
            ov_paths[d] = p
            if not p.exists():
                todo.append((d, str(p)))
    if todo:
        print(f"[ov] building {len(todo)} missing PIT overlays...", flush=True)
        with ProcessPoolExecutor(max_workers=min(3, len(todo))) as ex:
            list(ex.map(_build_one_ov, todo))

    env = l41.build_l41_env(as_of_date=CUTOFF, eval_dates=TARGET_DATES)
    aux = l46.build_l46_aux_ctx(env, CUTOFF)
    l48_ctx = l48.build_l48_ctx(CUTOFF)
    assert l48_ctx.get("sv") and l48_ctx.get("bt"), "Missing sv or bt index"

    all_ok, max_diff, total_v1d_fired = True, 0.0, 0
    print("\nDate       | Live N | BT N | V1D | Live Top1/Top2                  | BT Top1/Top2                    | MaxDiff  | Match")
    print("-" * 122)
    for d in TARGET_DATES:
        res = l46.score_l46_date(env, d, apply_t1_open_filter=False, aux=aux, spec=l46.FROZEN_L51_SPEC, overlay_pq=ov_paths[d], l48_ctx=l48_ctx)
        assert res["n_code6_ties"] == 0, f"{d}: ties={res['n_code6_ties']}"
        lp = sorted([r for r in res["passed"] if float(r["score"]) >= 95.0], key=lambda x: (-float(x["score"]), str(x["code"])))
        assert all(str(r.get("branch")) != "ROT" for r in lp), f"{d}: ROT leak!"
        v1d_blk = (res.get("l50_meta") or {}).get("nonpol_vol1d_blocked") or []
        total_v1d_fired += len(v1d_blk)
        bt = bt_by_d[d]

        l_map = {str(r["code"]).zfill(6): (float(r["score"]), str(r["branch"]), str(r["name"])) for r in lp}
        b_map = {str(r.code6).zfill(6): (float(r.l51_sc), str(r.l51_br), str(r.name)) for r in bt.itertuples(index=False)}
        same_set = set(l_map) == set(b_map)
        d_diff = max([abs(l_map[c][0] - b_map[c][0]) for c in (set(l_map) & set(b_map))], default=0.0)
        max_diff = max(max_diff, d_diff)

        def _fmt(items: list[tuple[str, str, float]]) -> str:
            return "Cash" if not items else " / ".join(f"{c} {n}({sc:.2f})" for c, n, sc in items[:2])

        l_top = _fmt([(str(r["code"]).zfill(6), str(r["name"]), float(r["score"])) for r in lp])
        b_top = _fmt([(str(r.code6).zfill(6), str(r.name), float(r.l51_sc)) for r in bt.itertuples(index=False)])
        top2_eq = [(str(r["code"]).zfill(6), round(float(r["score"]), 4)) for r in lp[:2]] == [
            (str(r.code6).zfill(6), round(float(r.l51_sc), 4)) for r in bt.iloc[:2].itertuples(index=False)
        ]
        ok = same_set and top2_eq and (d_diff < 1e-4)
        all_ok = all_ok and ok
        print(f"{d} | {len(lp):6d} | {len(bt):4d} | {len(v1d_blk):3d} | {l_top:<31s} | {b_top:<31s} | {d_diff:8.5f} | {'PASS' if ok else 'FAIL'}")
        if v1d_blk:
            print("   -> VOL1D BLOCKED:", [(x["code"], x["name"], x["branch"], x["avm20"], x["prev_avm20"]) for x in v1d_blk])
        if not ok:
            print(f"   DIFF {d}: only_live={sorted(set(l_map)-set(b_map))} only_bt={sorted(set(b_map)-set(l_map))}")

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    print(f"\nMax score diff: {max_diff:.6f} | Total VOL1D blocked: {total_v1d_fired} | Peak RSS: {rss_mb:.1f} MB")
    assert all_ok and total_v1d_fired >= 2, f"Parity check failed (all_ok={all_ok}, v1d_fired={total_v1d_fired})"
    print("L51_PARITY_ALL_PASS")


if __name__ == "__main__":
    main()
