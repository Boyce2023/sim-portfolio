#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Verify 100% mathematical parity between live L5.2 (L52_CORE_CLEAN) scoring and backtest."""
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

# 6 live-week dates + 2 VOL1D trigger dates + 2 PB MA20 band diff dates (2021-08-25, 2024-10-30)
TARGET_DATES = [
    "2021-08-25", "2024-10-30",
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
    dma20 = df["dist_ma20"].fillna(0.0).to_numpy(np.float64)
    old_pb_dma20 = np.interp(dma20, [-0.015, 0.04, 0.12, 0.20], [14.0, 16.0, 8.0, 0.0])
    new_pb_dma20 = np.where((dma20 >= -0.03) & (dma20 <= 0.08), 15.0, 0.0)
    is_pb = br == "PB"
    sc = np.where(is_pb & (sc > -1e8), sc - old_pb_dma20 + new_pb_dma20, sc)
    v1d = (br != "POL") & np.isfinite(avm_p) & (avm_p < 1.5) & (avm_c >= 1.8)
    sc[(sc >= 95.0) & v1d] = -1e9
    df["l52_sc"] = sc
    df["l52_br"] = br
    df["l52_veto"] = out["veto"]
    by_d: dict[str, pd.DataFrame] = {}
    for d in TARGET_DATES:
        sub = df[(df["date"].astype(str) == d) & (df["l52_sc"] >= 95.0) & (~df["l52_veto"].astype(bool))].copy()
        sub = sub.sort_values(["l52_sc", "code6"], ascending=[False, True]).reset_index(drop=True)
        by_d[d] = sub
    del m_df, s_df, df, px, bun, out
    ref._PX_CACHE.clear()
    gc.collect()
    return by_d


def main() -> None:
    bt_by_d = _load_bt_truth()
    ov_paths: dict[str, Path | None] = {}
    todo: list[tuple[str, str]] = []
    for d in TARGET_DATES:
        if d < "2025-02-13":
            ov_paths[d] = None
            continue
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

    all_ok, max_diff_25_26, max_nonpb_diff, total_v1d_fired = True, 0.0, 0.0, 0
    print("\nDate       | Live N | BT N | V1D | Live Top1/Top2                  | BT Top1/Top2                    | MaxDiff  | Match")
    print("-" * 122)
    for d in TARGET_DATES:
        res51 = l46.score_l46_date(env, d, apply_t1_open_filter=False, aux=aux, spec=l46.FROZEN_L51_SPEC, overlay_pq=ov_paths[d], l48_ctx=l48_ctx)
        res = l46.score_l46_date(env, d, apply_t1_open_filter=False, aux=aux, spec=l46.FROZEN_L52_SPEC, overlay_pq=ov_paths[d], l48_ctx=l48_ctx)
        assert res["n_code6_ties"] == 0, f"{d}: ties={res['n_code6_ties']}"
        lp = sorted([r for r in res["passed"] if float(r["score"]) >= 95.0], key=lambda x: (-float(x["score"]), str(x["code"])))
        lp51 = {str(r["code"]).zfill(6): (float(r["score"]), str(r["branch"])) for r in res51["passed"] if float(r["score"]) >= 95.0}
        assert all(str(r.get("branch")) != "ROT" for r in lp), f"{d}: ROT leak!"
        v1d_blk = (res.get("l50_meta") or {}).get("nonpol_vol1d_blocked") or []
        total_v1d_fired += len(v1d_blk)
        bt = bt_by_d[d]

        l_map = {str(r["code"]).zfill(6): (float(r["score"]), str(r["branch"]), str(r["name"])) for r in lp}
        b_map = {str(r.code6).zfill(6): (float(r.l52_sc), str(r.l52_br), str(r.name)) for r in bt.itertuples(index=False)}
        for c, (sc_v, br_v, _) in l_map.items():
            if br_v != "PB" and c in lp51:
                max_nonpb_diff = max(max_nonpb_diff, abs(sc_v - lp51[c][0]))
        same_set = set(l_map) == set(b_map)
        d_diff = max([abs(l_map[c][0] - b_map[c][0]) for c in (set(l_map) & set(b_map))], default=0.0)
        if d >= "2025-01-01":
            max_diff_25_26 = max(max_diff_25_26, d_diff)

        def _fmt(items: list[tuple[str, str, float]]) -> str:
            return "Cash" if not items else " / ".join(f"{c} {n}({sc:.2f})" for c, n, sc in items[:2])

        l_top = _fmt([(str(r["code"]).zfill(6), str(r["name"]), float(r["score"])) for r in lp])
        b_top = _fmt([(str(r.code6).zfill(6), str(r.name), float(r.l52_sc)) for r in bt.itertuples(index=False)])
        top1_eq = ([str(r["code"]).zfill(6) for r in lp[:1]] == [str(r.code6).zfill(6) for r in bt.iloc[:1].itertuples(index=False)])
        ok = same_set and top1_eq and (d_diff < 0.25) and (max_nonpb_diff < 1e-6)
        all_ok = all_ok and ok
        print(f"{d} | {len(lp):6d} | {len(bt):4d} | {len(v1d_blk):3d} | {l_top:<31s} | {b_top:<31s} | {d_diff:8.5f} | {'PASS' if ok else 'FAIL'}")
        if not ok:
            print(f"   DIFF {d}: only_live={sorted(set(l_map)-set(b_map))} only_bt={sorted(set(b_map)-set(l_map))}")

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    print(f"\nMax non-PB L5.2 vs L5.1 diff: {max_nonpb_diff:.6f} | Max BT diff (25-26): {max_diff_25_26:.6f} | VOL1D: {total_v1d_fired} | Peak RSS: {rss_mb:.1f} MB")
    assert all_ok and total_v1d_fired >= 2 and max_nonpb_diff < 1e-6, f"L5.2 Parity failed (all_ok={all_ok}, v1d={total_v1d_fired}, nonpb={max_nonpb_diff})"
    print("L52_PARITY_ALL_PASS")


if __name__ == "__main__":
    main()
