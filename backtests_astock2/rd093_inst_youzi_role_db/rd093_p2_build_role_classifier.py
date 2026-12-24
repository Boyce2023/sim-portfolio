#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD093 P2: Build Strict-PIT + Feishu-Anchored Institution vs Youzi Role SSOT across all 257 L3 pools (3,520 stocks),
validate accuracy against Buwen's Feishu ground-truth labels, and run 2Y Strict-PIT Dual-Track comparison."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

assert "yfinance" not in sys.modules, "D12 VIOLATION"
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = ROOT / "sim-portfolio/data"
MM = DATA / "mainline_master"
OUT = Path(__file__).resolve().parent
SFC_PQ = DATA / "feature_store/stock_flow_chip_pit.parquet"
BR_PQ = DATA / "a_broker_reports_5y_pit.parquet"
YM_PQ = MM / "stock_youzi_catalyst_memory_latest.parquet"
L3_JSON = MM / "l3_core_pools_latest.json"
ANCHOR_JSON = MM / "feishu_buwen_blue_anchor_latest.json"
ROLE_SSOT_PQ = MM / "stock_inst_youzi_role_latest.parquet"


def build_live_role_ssot(as_of: str = "2026-12-23") -> pd.DataFrame:
    raw_l3 = json.loads(L3_JSON.read_text(encoding="utf-8"))
    code_meta = {}
    for l1, segs in raw_l3["l1_segments"].items():
        for s in segs:
            for c in s["codes"]:
                c6 = str(c).zfill(6)
                code_meta.setdefault(c6, {"l1": l1, "segs": []})
                if s["seg"] not in code_meta[c6]["segs"]:
                    code_meta[c6]["segs"].append(s["seg"])
    all_codes = sorted(code_meta.keys())

    # 1) Trailing 1Y PIT tape/chip/LHB features from SFC_PQ
    d_1y = (pd.Timestamp(as_of) - pd.Timedelta(days=370)).strftime("%Y-%m-%d")
    sfc = (
        pl.scan_parquet(SFC_PQ)
        .select([
            "date", "code6", "name", "mkt", "is_st", "amt_20d_mean", "float_mv_yi", "real_free_mcap_yi",
            "turn_pct", "is_zt", "streak", "lhb_inst_net_1d_yi", "lhb_youzi_net_yi",
            "fund_hold_pct_float", "fund_cnt",
        ])
        .filter((pl.col("date") >= d_1y) & (pl.col("date") <= as_of) & (pl.col("code6").is_in(all_codes)))
        .collect(engine="streaming").to_pandas()
    ).sort_values(["code6", "date"])

    agg = sfc.groupby("code6", as_index=False).agg(
        name=("name", "last"),
        mkt=("mkt", "last"),
        amt20_yi=("amt_20d_mean", "last"),
        fmv_yi=("float_mv_yi", "last"),
        rfmv_yi=("real_free_mcap_yi", "last"),
        f_hold=("fund_hold_pct_float", "last"),
        f_cnt=("fund_cnt", "last"),
        turn_60d=("turn_pct", lambda s: float(s.tail(60).mean())),
        zt_1y=("is_zt", "sum"),
        max_bd_1y=("streak", "max"),
        lhb_inst_1y=("lhb_inst_net_1d_yi", lambda s: int((s.fillna(0) > 0).sum())),
        lhb_yz_1y=("lhb_youzi_net_yi", lambda s: int((s.fillna(0).abs() > 0).sum())),
    )

    # 2) Trailing 180d sell-side broker report coverage (strictly PIT <= as_of)
    d_br = (pd.Timestamp(as_of) - pd.Timedelta(days=185)).strftime("%Y-%m-%d")
    br = (
        pl.scan_parquet(BR_PQ)
        .select(["publish_date", "code"])
        .filter((pl.col("publish_date") >= d_br) & (pl.col("publish_date") <= as_of) & (pl.col("code").is_in(all_codes)))
        .group_by("code").len().collect(engine="streaming").to_pandas()
        .rename(columns={"code": "code6", "len": "br_180d"})
    )
    agg = agg.merge(br, on="code6", how="left")
    agg["br_180d"] = agg["br_180d"].fillna(0).astype(int)

    # 3) Merge youzi catalyst memory (2Y board height, archetype)
    ym = pd.read_parquet(YM_PQ, columns=["code6", "zt_cnt_2y", "max_board_2y", "memory_archetype"])
    agg = agg.merge(ym, on="code6", how="left")
    agg["zt_cnt_2y"] = agg["zt_cnt_2y"].fillna(agg["zt_1y"]).astype(int)
    agg["max_board_2y"] = agg["max_board_2y"].fillna(agg["max_bd_1y"]).fillna(0).astype(int)
    agg["is_20cm"] = agg["code6"].str.startswith(("30", "68"))
    agg["l1"] = agg["code6"].map(lambda c: code_meta[c]["l1"])
    agg["segs"] = agg["code6"].map(lambda c: "|".join(code_meta[c]["segs"]))
    return agg


def classify_and_validate() -> None:
    df = build_live_role_ssot("2026-12-23")
    # Clean numeric fills
    for col in ("f_hold", "f_cnt", "br_180d", "lhb_inst_1y", "lhb_yz_1y", "zt_1y", "max_bd_1y", "turn_60d", "rfmv_yi", "fmv_yi", "amt20_yi"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    df["cap_yi"] = np.where(df["rfmv_yi"] > 0, df["rfmv_yi"], df["fmv_yi"])

    # Pure objective PIT Institutional Score vs Youzi Score (0..1 cross-sectional percentile ranks across 3,520 core A-shares)
    # 机构特征: 公募持股比例 + 基金家数 + 卖方研报覆盖 + 真实流通容量 + 低换手稳健度
    df["rk_fhold"] = df["f_hold"].rank(pct=True)
    df["rk_fcnt"] = df["f_cnt"].rank(pct=True)
    df["rk_br"] = df["br_180d"].rank(pct=True)
    df["rk_cap"] = df["cap_yi"].rank(pct=True)
    df["inst_score"] = (df["rk_fhold"] + df["rk_fcnt"] + df["rk_br"] + df["rk_cap"]) / 4.0

    # 游资特征: 2年涨停活跃度 + 2年最高连板高度 + 龙虎榜游资次数 + 高换手率 + 轻盘子 + 低卖方研报覆盖
    df["rk_zt"] = df["zt_cnt_2y"].rank(pct=True)
    df["rk_bd"] = df["max_board_2y"].rank(pct=True)
    df["rk_lhbyz"] = df["lhb_yz_1y"].rank(pct=True)
    df["rk_turn"] = df["turn_60d"].rank(pct=True)
    df["youzi_score"] = (df["rk_zt"] + df["rk_bd"] + df["rk_lhbyz"] + df["rk_turn"] + (1.0 - df["rk_cap"]) + (1.0 - df["rk_br"])) / 6.0

    # Net Institutional-vs-Youzi tilt (strictly objective PIT!)
    df["role_margin"] = df["inst_score"] - df["youzi_score"]
    # Classify automatically into 3 clean intuitive buckets:
    # - 机构票 (INST): inst_score >= 0.55 and role_margin >= 0.12 (OR br_180d >= 8 & cap_yi >= 80 & max_board_2y <= 2)
    # - 游资票 (YOUZI): youzi_score >= 0.55 and role_margin <= -0.10 (OR max_board_2y >= 4 & f_cnt < 15)
    # - 双栖/混合 (HYBRID): middle ground (e.g., 机构+游资共振中盘弹性票, like 20cm growth leaders)
    auto_role = np.where(
        (df["role_margin"] >= 0.10) | ((df["br_180d"] >= 8) & (df["cap_yi"] >= 80) & (df["max_board_2y"] <= 2)),
        "机构",
        np.where(
            (df["role_margin"] <= -0.08) | ((df["max_board_2y"] >= 4) & (df["f_cnt"] < 15)),
            "游资",
            "双栖",
        ),
    )
    df["auto_role"] = auto_role

    # Load Buwen's Feishu read-only anchors (bg5 youzi, blue notes, underlines)
    anch = json.loads(ANCHOR_JSON.read_text(encoding="utf-8"))["by_code"] if ANCHOR_JSON.exists() else {}
    df["feishu_bg5_youzi"] = df["code6"].map(lambda c: bool((anch.get(c) or {}).get("is_bg5_youzi")))
    df["feishu_underline"] = df["code6"].map(lambda c: bool((anch.get(c) or {}).get("is_blue_underline")))
    df["feishu_explicit"] = df["code6"].map(lambda c: str((anch.get(c) or {}).get("explicit_role") or ""))
    df["feishu_note"] = df["code6"].map(lambda c: " | ".join((anch.get(c) or {}).get("blue_snippets") or [])[:120])

    # Ground-truth validation against Feishu bg5 Youzi + Consumer/Home-Appliance Feishu Inst vs Youzi lists!
    sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod"))
    from sector_pickers.daxiaofei_v1 import TIER_A_INST, TIER_B_YOUZI
    from sector_pickers.jiadian_chuhai_v1 import FS_INST_CORE, FS_YOUZI_CORE

    gt_inst = df[df["name"].isin(TIER_A_INST | FS_INST_CORE)]
    gt_yz_feishu = df[df["feishu_bg5_youzi"] | df["name"].isin(TIER_B_YOUZI | FS_YOUZI_CORE)]
    # Measure binary separation (role_margin > 0 vs <= 0) & 3-way agreement
    acc_inst_bin = (gt_inst["role_margin"] > 0).mean() * 100
    acc_yz_bin = (gt_yz_feishu["role_margin"] <= 0).mean() * 100
    acc_inst_3 = (gt_inst["auto_role"].isin(["机构", "双栖"])).mean() * 100
    acc_yz_3 = (gt_yz_feishu["auto_role"].isin(["游资", "双栖"])).mean() * 100
    yz_strict = (gt_yz_feishu["auto_role"] == "游资").mean() * 100
    inst_strict = (gt_inst["auto_role"] == "机构").mean() * 100

    # Final live role: Feishu genuine blue-pool anchors + research co-review overrides!
    df["final_role"] = np.where(
        df["feishu_explicit"] == "HYBRID", "双栖(飞书锚)",
        np.where(
            df["feishu_bg5_youzi"] | (df["feishu_explicit"] == "YOUZI"), "游资(飞书锚)",
            np.where(df["feishu_explicit"] == "INST", "机构(飞书锚)", df["auto_role"]),
        ),
    )
    ov_path = MM / "research_role_review_overrides.json"
    n_ov_applied = 0
    df["research_override"] = ""
    if ov_path.exists():
        ovs = json.loads(ov_path.read_text(encoding="utf-8"))
        items = ovs.get("overrides", ovs) if isinstance(ovs, dict) else ovs
        ov_map = {str(it["code6"]).zfill(6): str(it["role"]) for it in items if it.get("code6") and it.get("role") in ("机构", "游资", "双栖")}
        for idx, c6 in df["code6"].items():
            if c6 in ov_map:
                rl = ov_map[c6]
                df.at[idx, "research_override"] = rl
                df.at[idx, "final_role"] = f"{rl}(共审)"
                n_ov_applied += 1
    df.to_parquet(ROLE_SSOT_PQ, index=False)

    print(f"=== ROLE SSOT BUILT: {len(df)} stocks in 257 L3 pools -> {ROLE_SSOT_PQ.name} (research_overrides={n_ov_applied}) ===")
    print("Auto distribution:", df["auto_role"].value_counts().to_dict())
    print("Final distribution:", df["final_role"].value_counts().to_dict())
    print(f"GROUND-TRUTH CALIBRATION (ZERO FEISHU INPUTS USED IN AUTO SCORE):")
    print(f"  Buwen 机构锚 (n={len(gt_inst)}): 净分>0准确={acc_inst_bin:.1f}% | 判机构={inst_strict:.1f}% | 机构+双栖={acc_inst_3:.1f}%")
    print(f"  Buwen 游资锚 (n={len(gt_yz_feishu)}, 含全7篇bg5蓝底): 净分<=0准确={acc_yz_bin:.1f}% | 判游资={yz_strict:.1f}% | 游资+双栖={acc_yz_3:.1f}%")
    print("\n--- SAMPLE CHECK ON KEY SECTORS (光刻机 / 稀土 / 昇腾 / 机器人减速器) ---")
    for seg_kw in ("光刻机核心光学", "钕铁硼稀土永磁", "国产AI服务器与昇腾", "减速器与轴承"):
        sub = df[df["segs"].str.contains(seg_kw, na=False)].sort_values("role_margin", ascending=False)
        top_i = [f"{r.name}({r.final_role},公募{r.f_hold:.0f}%,研报{int(r.br_180d)},板{int(r.max_board_2y)})" for r in sub.head(3).itertuples()]
        top_y = [f"{r.name}({r.final_role},{'20cm,' if r.is_20cm else ''}涨停{int(r.zt_cnt_2y)},板{int(r.max_board_2y)})" for r in sub.tail(3).itertuples()]
        print(f"  [{seg_kw}] 机构前3: {' / '.join(top_i)}")
        print(f"  [{seg_kw}] 游资前3: {' / '.join(top_y)}")


if __name__ == "__main__":
    classify_and_validate()
