#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Verify 100% mathematical parity between live L5.0 scoring and L5_CORE_CLEAN backtest."""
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

TARGET_DATES = ["2026-11-25", "2026-11-26", "2026-11-30", "2026-12-01", "2026-12-03", "2026-12-08"]
MASTER_PQ = L50_DIR / "l50_master_panel_2021_2026.parquet"
SANITY_PQ = L50_DIR / "l50_sanity_20261208.parquet"
CUTOFF = "2026-12-08"


def _build_one_ov(args: tuple[str, str]) -> str:
    d, out_s = args
    bov.build_overlay(as_of=d, k_thr=3, min_share=0.15, out_overlay=Path(out_s), out_master_shadow=None)
    return out_s


def _load_bt_truth() -> dict[str, pd.DataFrame]:
    m_df = pd.read_parquet(MASTER_PQ, filters=[("date", "in", ["2026-11-25", "2026-11-26", "2026-11-30", "2026-12-01"])])
    s_df = pd.read_parquet(SANITY_PQ, filters=[("date", "in", ["2026-12-03", "2026-12-08"])])
    df = pd.concat([m_df, s_df], ignore_index=True)
    px = ref._get_px(CUTOFF)
    bun = s4m.build_pit_bundle(df, px, CUTOFF)
    out = s4m.apply_spec(df, bun, "L5_CORE_CLEAN")
    df["l5_sc"] = out["sc"]
    df["l5_br"] = out["br"]
    df["l5_veto"] = out["veto"]
    by_d: dict[str, pd.DataFrame] = {}
    for d in TARGET_DATES:
        sub = df[(df["date"].astype(str) == d) & (df["l5_sc"] >= 95.0) & (~df["l5_veto"].astype(bool))].copy()
        sub = sub.sort_values(["l5_sc", "code6"], ascending=[False, True]).reset_index(drop=True)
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
            p = Path(f"/tmp/l50_ov_{ymd}.parquet")
            ov_paths[d] = p
            if not p.exists():
                todo.append((d, str(p)))
    if todo:
        print(f"[ov] building {len(todo)} missing PIT overlays in parallel...", flush=True)
        with ProcessPoolExecutor(max_workers=min(3, len(todo))) as ex:
            list(ex.map(_build_one_ov, todo))

    env = l41.build_l41_env(as_of_date=CUTOFF, eval_dates=TARGET_DATES)
    aux = l46.build_l46_aux_ctx(env, CUTOFF)
    l48_ctx = l48.build_l48_ctx(CUTOFF)
    for key, label in (("sv", "inst_survey"), ("bt", "block_trade"), ("zsxq", "zsxq"), ("brok", "research_report")):
        obj = l48_ctx.get(key) or {}
        print(f"[ctx] {label}: ok={bool(obj)} max_d={obj.get('max_d') or obj.get('max_date') or obj.get('last_d')}")
    assert l48_ctx.get("sv") and l48_ctx.get("bt"), "Missing sv or bt index in l48_ctx"

    all_ok = True
    max_diff = 0.0
    print("\nDate       | Live N | BT N | Live Top1/Top2                  | BT Top1/Top2                    | MaxDiff  | Match")
    print("-" * 116)
    for d in TARGET_DATES:
        res = l46.score_l46_date(env, d, apply_t1_open_filter=False, aux=aux, spec=l46.FROZEN_L50_SPEC, overlay_pq=ov_paths[d], l48_ctx=l48_ctx)
        assert res["n_code6_ties"] == 0, f"{d}: ties={res['n_code6_ties']}"
        lp = sorted([r for r in res["passed"] if float(r["score"]) >= 95.0], key=lambda x: (-float(x["score"]), str(x["code"])))
        assert all(str(r.get("branch")) != "ROT" for r in lp), f"{d}: ROT leak!"
        bt = bt_by_d[d]

        l_map = {str(r["code"]).zfill(6): (float(r["score"]), str(r["branch"]), str(r["name"])) for r in lp}
        b_map = {str(r.code6).zfill(6): (float(r.l5_sc), str(r.l5_br), str(r.name)) for r in bt.itertuples(index=False)}
        same_set = set(l_map) == set(b_map)
        d_diff = 0.0
        for c in set(l_map) & set(b_map):
            d_diff = max(d_diff, abs(l_map[c][0] - b_map[c][0]))
        max_diff = max(max_diff, d_diff)

        def _fmt(items: list[tuple[str, str, float]]) -> str:
            if not items:
                return "Cash"
            return " / ".join(f"{c} {n}({sc:.2f})" for c, n, sc in items[:2])

        l_top = _fmt([(str(r["code"]).zfill(6), str(r["name"]), float(r["score"])) for r in lp])
        b_top = _fmt([(str(r.code6).zfill(6), str(r.name), float(r.l5_sc)) for r in bt.itertuples(index=False)])
        top2_eq = [(str(r["code"]).zfill(6), round(float(r["score"]), 4)) for r in lp[:2]] == [
            (str(r.code6).zfill(6), round(float(r.l5_sc), 4)) for r in bt.iloc[:2].itertuples(index=False)
        ]
        ok = same_set and top2_eq and (d_diff < 1e-4)
        all_ok = all_ok and ok
        print(f"{d} | {len(lp):6d} | {len(bt):4d} | {l_top:<31s} | {b_top:<31s} | {d_diff:8.5f} | {'PASS' if ok else 'FAIL'}")
        if not ok:
            only_l = sorted(set(l_map) - set(b_map))
            only_b = sorted(set(b_map) - set(l_map))
            print(f"  DIFF detail {d}: only_live={[(c, l_map[c]) for c in only_l[:5]]} only_bt={[(c, b_map[c]) for c in only_b[:5]]}")
            for c in sorted(set(l_map) & set(b_map)):
                if abs(l_map[c][0] - b_map[c][0]) >= 1e-4:
                    print(f"  SCORE DIFF {d} {c} {l_map[c][2]}: live={l_map[c][0]:.5f} vs bt={b_map[c][0]:.5f}")
            lw = (res.get("l50_meta") or {}).get("pol_lone_wolf_blocked") or []
            if lw:
                print(f"  live POL lone wolf blocked: {lw}")

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    print(f"\nMax score diff across all matched passed rows: {max_diff:.6f} | Peak RSS: {rss_mb:.1f} MB")
    assert all_ok, "Parity mismatch detected!"
    print("PARITY_ALL_PASS")


if __name__ == "__main__":
    main()
