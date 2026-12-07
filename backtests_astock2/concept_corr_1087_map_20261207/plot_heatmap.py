#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Cluster and plot 2Y excess-return correlation heatmap for curated mainline nodes."""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, leaves_list, fcluster
from scipy.spatial.distance import squareform


def cluster_and_plot(corr_2y: pd.DataFrame, meta_df: pd.DataFrame, out_png: str) -> pd.DataFrame:
    plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Arial Unicode MS", "Heiti TC"]
    plt.rcParams["axes.unicode_minus"] = False

    c = corr_2y.fillna(0.0).copy()
    np.fill_diagonal(c.values, 1.0)
    dist = np.clip(1.0 - c.values, 0.0, 2.0)
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(dist, checks=False), method="average")
    order = leaves_list(Z)
    cl_ids = fcluster(Z, t=10, criterion="maxclust")

    ordered_names = [c.index[i] for i in order]
    c_ord = c.loc[ordered_names, ordered_names]

    cl_map = {c.index[i]: int(cl_ids[i]) for i in range(len(c.index))}
    meta_out = meta_df.copy()
    meta_out["cluster_id_2y"] = meta_out["node_name"].map(cl_map)

    n = len(ordered_names)
    fig, ax = plt.subplots(figsize=(22, 20), dpi=180)
    im = ax.imshow(c_ord.values, cmap="RdBu_r", vmin=-0.75, vmax=0.95, aspect="auto")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(ordered_names, rotation=90, fontsize=7.5)
    ax.set_yticklabels(ordered_names, fontsize=7.5)

    ax.set_title(
        f"A股核心主线与产业链细分节点 2Y 超额收益相关性聚类图谱（共 {n} 个干净节点）\n"
        "口径: 日频等权超额收益 E(t)=R_node(t)-R_ew_mkt(t) | 区间: 2024-12-01 至 2026-12-04（静态快照结构映射）",
        fontsize=14, pad=16, fontweight="bold",
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
    cbar.set_label("2Y 日超额收益相关系数", fontsize=11)
    plt.tight_layout()
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return meta_out
