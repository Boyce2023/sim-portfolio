#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""build_final_deliverables.py — Run Wave 4 Top-14 deep audit, pairwise ortho, 3 switch bundles & export final deliverables."""
from __future__ import annotations

import json
import sys
import time
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _era_bundle_eval import TOP_SPECS, build_raw_delta_mask
from _era_common import INJ_DIR, apply_regime_switch
from _era_engines import load_all_engines
from _era_feature_hub import EraFeatureHub
from _era_runner_lib import extract_marginal_trades

BUNDLES = {
    "PKG1_Core4_PureSwitch": {
        "desc": "4策略各1条最硬正交因子(零同策略叠加风险): 2to3(E01) + 3to4(E05) + L4(E02) + L1(E04)",
        "members": ["E01", "E05", "E02", "E04"],
    },
    "PKG2_Core5_SW_F013": {
        "desc": "4策略5条强增厚组合(L4换静态申万匹配+L1补F013异动负反馈): 2to3(E01) + 3to4(E05) + L4(E03) + L1(E04+E06)",
        "members": ["E01", "E05", "E03", "E04", "E06"],
    },
    "PKG3_MultiDim_Full8": {
        "desc": "5大物理维度全覆盖8条组合(D1+D2+D3+D4+D5): 2to3(E01+E07) + 3to4(E05) + L4(E02+E08+E10) + L1(E04+E06)",
        "members": ["E01", "E07", "E05", "E02", "E08", "E10", "E04", "E06"],
    },
}


def _eval_bundle(
    b_members: list[str],
    spec_by_id: dict[str, dict[str, Any]],
    raw_cache: dict[str, tuple[np.ndarray, np.ndarray | None]],
    engines: dict[str, Any],
) -> dict[str, Any]:
    by_strat: dict[str, list[str]] = {}
    for mid in b_members:
        by_strat.setdefault(spec_by_id[mid]["strategy"], []).append(mid)
    out: dict[str, Any] = {}
    for trk in ("ALL_TIME", "AMT_12T", "AMT_13T", "AMT_14T", "ERA_2025P"):
        legs: dict[str, Any] = {}
        for sn, mids in by_strat.items():
            eng = engines[sn]
            d_sum = np.zeros(eng.n_rows, dtype=float)
            km_all: np.ndarray | None = None
            for mid in mids:
                d_i, km_i = raw_cache[mid]
                d_sum = d_sum + d_i
                if km_i is not None:
                    km_all = km_i.copy() if km_all is None else (km_all & km_i)
            d_tr, km_tr = apply_regime_switch(d_sum, km_all, eng.dts_buy, eng.mkt_amt_t1, trk)
            m, pk = eng.eval_variant(d_tr, km_tr)
            bm = eng.base_metrics
            legs[sn] = {
                "members": mids,
                "r21q3": round(m["21_24Q3_nav80"] / max(bm["21_24Q3_nav80"], 1e-9), 4),
                "r24q4": round(m["24Q4_nav80"] / max(bm["24Q4_nav80"], 1e-9), 4),
                "r25": round(m["2025_nav80"] / max(bm["2025_nav80"], 1e-9), 4),
                "r26": round(m["2026_nav80"] / max(bm["2026_nav80"], 1e-9), 4),
                "r26h2": round(m["26H2_nav80"] / max(bm["26H2_nav80"], 1e-9), 4),
                "st1m_25": m["2025_st1_marg_ratio"], "st1m_26": m["2026_st1_marg_ratio"],
                "chg_5y": int(m["5Y_drop_n"]) + int(m["5Y_add_n"]),
                "metrics": m,
            }
        # Geometric product across included legs (diagnostic equal-weight leg gain index)
        out[trk] = {
            "legs": legs,
            "leg_geo_21q3": round(float(np.prod([v["r21q3"] for v in legs.values()])), 4),
            "leg_geo_24q4": round(float(np.prod([v["r24q4"] for v in legs.values()])), 4),
            "leg_geo_25": round(float(np.prod([v["r25"] for v in legs.values()])), 4),
            "leg_geo_26": round(float(np.prod([v["r26"] for v in legs.values()])), 4),
            "leg_geo_26h2": round(float(np.prod([v["r26h2"] for v in legs.values()])), 4),
        }
    return out


def main() -> None:
    t0 = time.time()
    needed_strats = sorted({s["strategy"] for s in TOP_SPECS})
    engines, _ = load_all_engines(needed_strats)
    buy_k, sig_k = set(), set()
    for eng in engines.values():
        buy_k.update(zip(eng.dts_buy.tolist(), eng.c6s.tolist()))
        sig_k.update(zip(eng.dts_sig.tolist(), eng.c6s.tolist()))
    hub = EraFeatureHub(buy_k, sig_k)
    print(f"[Final] Loaded {len(engines)} engines & hub in {time.time()-t0:.1f}s", flush=True)

    spec_by_id = {s["rank_id"]: s for s in TOP_SPECS}
    raw_cache: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    vec_cache: dict[str, np.ndarray] = {}
    top_details: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    for sp in TOP_SPECS:
        eng = engines[sp["strategy"]]
        bm = eng.base_metrics
        d0, km0, vraw, qst = build_raw_delta_mask(sp, eng, hub)
        raw_cache[sp["rank_id"]] = (d0, km0)
        vec_cache[sp["rank_id"]] = vraw
        ortho = eng.check_ortho(vraw)
        tracks: dict[str, Any] = {}
        marg_13t: list[dict[str, Any]] = []
        for trk in ("ALL_TIME", "AMT_11T", "AMT_12T", "AMT_13T", "AMT_14T", "AMT_15T", "ERA_2025P"):
            dt, kmt = apply_regime_switch(d0, km0, eng.dts_buy, eng.mkt_amt_t1, trk)
            m, pk = eng.eval_variant(dt, kmt)
            tracks[trk] = m
            if trk == "AMT_13T":
                marg_13t = extract_marginal_trades(eng.base_pk, pk, eng)
        m13, mall, m14, m25p = tracks["AMT_13T"], tracks["ALL_TIME"], tracks["AMT_14T"], tracks["ERA_2025P"]
        top_details.append({
            **sp, "q_stats_21_24": qst, "ortho": ortho, "base": bm,
            "tracks": tracks, "marginal_trades_13t": marg_13t,
        })
        csv_rows.append({
            "rank_id": sp["rank_id"], "cid": sp["cid"], "strategy": sp["strategy"],
            "mechanism": sp["mechanism"], "origin": sp["origin"], "source": sp["source"],
            "col": sp["col"], "rule": f"{sp['mode']}({sp['w']:+.0f})" if sp["w"] else sp["mode"],
            "q25_21_24": round(qst["q25"], 4), "q75_21_24": round(qst["q75"], 4),
            "max_abs_r": ortho["max_abs_r"], "max_r_col": ortho["max_r_col"],
            "ALL_21Q3_r": round(mall["21_24Q3_nav80"] / max(bm["21_24Q3_nav80"], 1e-9), 4),
            "T13_21Q3_r": round(m13["21_24Q3_nav80"] / max(bm["21_24Q3_nav80"], 1e-9), 4),
            "T14_21Q3_r": round(m14["21_24Q3_nav80"] / max(bm["21_24Q3_nav80"], 1e-9), 4),
            "T13_24Q4_r": round(m13["24Q4_nav80"] / max(bm["24Q4_nav80"], 1e-9), 4),
            "T13_2025_r": round(m13["2025_nav80"] / max(bm["2025_nav80"], 1e-9), 4),
            "T13_2026_r": round(m13["2026_nav80"] / max(bm["2026_nav80"], 1e-9), 4),
            "T13_26H2_r": round(m13["26H2_nav80"] / max(bm["26H2_nav80"], 1e-9), 4),
            "T14_2025_r": round(m14["2025_nav80"] / max(bm["2025_nav80"], 1e-9), 4),
            "T14_2026_r": round(m14["2026_nav80"] / max(bm["2026_nav80"], 1e-9), 4),
            "E25P_2025_r": round(m25p["2025_nav80"] / max(bm["2025_nav80"], 1e-9), 4),
            "E25P_2026_r": round(m25p["2026_nav80"] / max(bm["2026_nav80"], 1e-9), 4),
            "T13_st1m_25": m13["2025_st1_marg_ratio"], "T13_st1m_26": m13["2026_st1_marg_ratio"],
            "T13_25_wr80": m13["2025_wr80"], "T13_26_wr80": m13["2026_wr80"],
            "T13_25_bl80": m13["2025_bl80"], "T13_26_bl80": m13["2026_bl80"],
            "T13_25_dew80": m13["2025_dew80"], "T13_26_dew80": m13["2026_dew80"],
            "T13_5Y_drop_n": m13["5Y_drop_n"], "T13_5Y_add_n": m13["5Y_add_n"],
            "T13_2526_chg": int(m13["2025_drop_n"] + m13["2025_add_n"] + m13["2026_drop_n"] + m13["2026_add_n"]),
        })
        print(
            f"  {sp['rank_id']:4s} {sp['cid']:24s} ({sp['strategy']:10s}) | ALL21Q3:{mall['21_24Q3_nav80']/bm['21_24Q3_nav80']:.2f}"
            f" | 13T: 21Q3={m13['21_24Q3_nav80']/bm['21_24Q3_nav80']:.2f} 24Q4={m13['24Q4_nav80']/bm['24Q4_nav80']:.2f}"
            f" 25={m13['2025_nav80']/bm['2025_nav80']:.2f}(st1m={m13['2025_st1_marg_ratio']:.2f})"
            f" 26={m13['2026_nav80']/bm['2026_nav80']:.2f}(st1m={m13['2026_st1_marg_ratio']:.2f})"
            f" 26H2={m13['26H2_nav80']/bm['26H2_nav80']:.2f} | 14T_21Q3={m14['21_24Q3_nav80']/bm['21_24Q3_nav80']:.2f}"
            f" chg={m13['5Y_drop_n']}/{m13['5Y_add_n']}",
            flush=True,
        )

    # Pairwise correlation among Top-14 on the same strategy
    pairwise_ortho: list[dict[str, Any]] = []
    for i in range(len(TOP_SPECS)):
        for j in range(i + 1, len(TOP_SPECS)):
            a, b = TOP_SPECS[i], TOP_SPECS[j]
            if a["strategy"] != b["strategy"]:
                continue
            va, vb = vec_cache[a["rank_id"]], vec_cache[b["rank_id"]]
            m = np.isfinite(va) & np.isfinite(vb)
            r = float(np.corrcoef(va[m], vb[m])[0, 1]) if (m.sum() > 20 and np.std(va[m]) > 1e-12 and np.std(vb[m]) > 1e-12) else 0.0
            pairwise_ortho.append({"strategy": a["strategy"], "a": a["rank_id"], "b": b["rank_id"], "corr": round(r, 4)})

    # Evaluate 3 bundled liquidity-switch packages
    bundle_res: dict[str, Any] = {}
    print("\n=== BUNDLED LIQUIDITY-SWITCH PACKAGES ===", flush=True)
    for bnm, bcfg in BUNDLES.items():
        br = _eval_bundle(bcfg["members"], spec_by_id, raw_cache, engines)
        bundle_res[bnm] = {"desc": bcfg["desc"], "members": bcfg["members"], "tracks": br}
        for trk in ("ALL_TIME", "AMT_12T", "AMT_13T", "AMT_14T", "ERA_2025P"):
            t = br[trk]
            print(f"  {bnm:22s} {trk:9s} | LegGeo 21Q3:{t['leg_geo_21q3']:.3f} 24Q4:{t['leg_geo_24q4']:.3f} 25:{t['leg_geo_25']:.3f} 26:{t['leg_geo_26']:.3f} 26H2:{t['leg_geo_26h2']:.3f}", flush=True)

    # Load wave 1..3 counts for full audit provenance
    wave_counts = {}
    for w in ("wave1_results.json", "wave2_results.json", "wave3_results.json"):
        p = INJ_DIR / w
        if p.exists():
            arr = json.loads(p.read_text(encoding="utf-8"))
            wave_counts[w] = {"n_tested": len(arr), "n_amt13t_pass": sum(1 for x in arr if x["tracks"]["AMT_13T"]["judge"]["pass"])}

    # Export CSV & JSON
    pd.DataFrame(csv_rows).to_csv(INJ_DIR / "era_top_candidates.csv", index=False)
    out_json = {
        "audit_date": "2026-12-14",
        "protocol": "S4.5+F061 8-strategy true score-table injection, 80bps round-trip, strictly <=2024-12-31 PIT quantiles, universal T9 bare-shift check, zero financial/valuation factors",
        "wave_counts": wave_counts,
        "baselines_5era": {s: engines[s].base_metrics for s in engines},
        "top_candidates": top_details,
        "pairwise_same_strategy_corr": pairwise_ortho,
        "bundles": bundle_res,
    }
    (INJ_DIR / "era_injector_results.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Final DONE in {time.time()-t0:.1f}s] Saved era_injector_results.json & era_top_candidates.csv", flush=True)


if __name__ == "__main__":
    main()
