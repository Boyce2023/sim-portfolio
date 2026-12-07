#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Run full 5Y & 2Y mainline + supply-chain sub-node correlation & lead-lag study."""
from __future__ import annotations
import json, os, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from node_builder import build_curated_nodes
from corr_engine import DATA_DIR, OUT_DIR, load_return_panel, build_excess_returns, compute_pair_table
from plot_heatmap import cluster_and_plot

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def main() -> None:
    t0 = time.time()
    snap = pd.read_parquet(os.path.join(DATA_DIR, "a_concept_live_snapshot_20261127.parquet"))
    cb = pd.read_parquet(os.path.join(DATA_DIR, "a_concept_business_pit.parquet"))
    ret, valid_tickers = load_return_panel()
    nodes, meta_df, audit = build_curated_nodes(snap, cb, valid_tickers)
    fam_map = dict(zip(meta_df["node_name"], meta_df["family"]))

    e1, e5 = build_excess_returns(ret, nodes)
    e1_5y = e1.loc["2021-12-01":"2026-12-04"]
    e1_2y = e1.loc["2024-12-01":"2026-12-04"]
    e5_5y = e5.loc["2021-12-01":"2026-12-04"]
    e5_2y = e5.loc["2024-12-01":"2026-12-04"]

    c2y = e1_2y.corr().round(4)
    c5y = e1_5y.corr().round(4)
    c2y.to_csv(os.path.join(OUT_DIR, "mainline_subchain_corr_2y.csv"))
    c5y.to_csv(os.path.join(OUT_DIR, "mainline_subchain_corr_5y.csv"))

    pairs = compute_pair_table(e1_2y, e1_5y, e5_2y, e5_5y, nodes, fam_map)
    # Intra-chain + key AI/PCB/Power cross-chain pairs
    ai_hw_bridge = {"CPO概念", "光通信模块", "链_光芯片", "铜缆高速连接", "液冷服务器", "链_数据中心电源HVDC",
                    "链_柴发发电机组", "链_燃气轮机", "AI芯片", "算力概念", "计算机设备", "PCB", "印制电路板",
                    "链_覆铜板(CCL)", "链_电子布与玻纤", "链_PCB铜箔", "链_PCB设备", "高带宽内存", "存储芯片"}
    intra = pairs[pairs["same_family"] | (pairs["node_a"].isin(ai_hw_bridge) & pairs["node_b"].isin(ai_hw_bridge))].copy()
    intra = intra.sort_values(["same_family", "corr_1d_2y"], ascending=[False, False])
    intra.to_csv(os.path.join(OUT_DIR, "intra_chain_pairs_detail.csv"), index=False)

    # Cross-mainline seesaw (most negative 2y & 5y) + low-overlap cross-family co-movers
    seesaw = pairs.sort_values("corr_1d_2y", ascending=True).head(60)
    cross_comove = pairs[(~pairs["same_family"]) & (pairs["jaccard_pct"] < 20.0)].sort_values("corr_1d_2y", ascending=False).head(60)
    shifts = pairs.assign(abs_d=pairs["delta_corr_1d_2y_vs_5y"].abs()).sort_values("abs_d", ascending=False).head(40)
    seesaw_out = pd.concat([seesaw.assign(section="SEESAW_NEG"), cross_comove.assign(section="CROSS_COMOVE_LOW_OVERLAP")], ignore_index=True)
    seesaw_out.to_csv(os.path.join(OUT_DIR, "cross_mainline_seesaw.csv"), index=False)

    meta_out = cluster_and_plot(c2y, meta_df, os.path.join(OUT_DIR, "mainline_subchain_2y_heatmap.png"))
    meta_out.to_csv(os.path.join(OUT_DIR, "node_catalog_meta.csv"), index=False)

    # Lead-lag highlights (|asym_1d| >= 0.04 or |asym_5d| >= 0.04 and |corr_1d_2y| >= 0.30)
    ll = pairs[pairs["corr_1d_2y"].abs() >= 0.30].copy()
    ll["abs_ll1"] = ll["lead_asym_1d_2y"].abs()
    ll["abs_ll5"] = ll["lead_asym_5d_2y"].abs()

    pcb_pairs = pairs[(pairs["node_a"].isin({"PCB", "印制电路板", "链_覆铜板(CCL)", "链_电子布与玻纤", "链_PCB铜箔", "链_PCB设备"})) &
                      (pairs["node_b"].isin({"PCB", "印制电路板", "链_覆铜板(CCL)", "链_电子布与玻纤", "链_PCB铜箔", "链_PCB设备"}))]
    summary = {
        "study_disclaimer": "STATIC_SNAPSHOT_20261127_ATLAS_ONLY_NO_5Y_BACKTEST",
        "windows": {"5y": ["2021-12-01", "2026-12-04", int(len(e1_5y))], "2y": ["2024-12-01", "2026-12-04", int(len(e1_2y))]},
        "board_audit": audit,
        "pcb_chain_pairs": pcb_pairs[["node_a","node_b","jaccard_pct","overlap_min_pct","corr_1d_2y","corr_1d_5y","corr_5d_2y","co_surge_b_gt1_2y_pct","co_crash_b_lt1_2y_pct","lead_asym_1d_2y","lead_asym_5d_2y"]].to_dict("records"),
        "top_15_intra_chain": intra[intra["same_family"] & (intra["jaccard_pct"] < 50)].head(15)[["node_a","node_b","jaccard_pct","overlap_min_pct","corr_1d_2y","corr_1d_5y","corr_5d_2y","co_surge_b_gt1_2y_pct","lead_asym_1d_2y"]].to_dict("records"),
        "top_15_cross_comove_low_overlap": cross_comove.head(15)[["node_a","node_b","jaccard_pct","overlap_min_pct","corr_1d_2y","corr_1d_5y","corr_5d_2y","lead_asym_1d_2y"]].to_dict("records"),
        "top_15_seesaw_2y": seesaw.head(15)[["node_a","node_b","corr_1d_2y","corr_1d_5y","corr_5d_2y","corr_5d_5y","mean_b_on_a_surge_2y_pct"]].to_dict("records"),
        "top_15_5y_to_2y_shifts": shifts.head(15)[["node_a","node_b","corr_1d_5y","corr_1d_2y","delta_corr_1d_2y_vs_5y","jaccard_pct"]].to_dict("records"),
        "top_12_lead_lag_1d": ll.sort_values("abs_ll1", ascending=False).head(12)[["node_a","node_b","corr_1d_2y","lead_1d_a_to_b_2y","lead_1d_b_to_a_2y","lead_asym_1d_2y","next_day_b_after_a_surge_2y_pct","next_day_a_after_b_surge_2y_pct"]].to_dict("records"),
        "top_12_lead_lag_5d": ll.sort_values("abs_ll5", ascending=False).head(12)[["node_a","node_b","corr_5d_2y","lead_5d_a_to_b_2y","lead_5d_b_to_a_2y","lead_asym_5d_2y"]].to_dict("records"),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(OUT_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"DONE in {summary['elapsed_sec']}s | nodes={audit['total_curated_nodes']} | pairs={len(pairs)}")


if __name__ == "__main__":
    main()
