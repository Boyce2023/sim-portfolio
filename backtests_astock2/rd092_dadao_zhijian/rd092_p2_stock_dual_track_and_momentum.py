#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD092 P2: Buwen's Dual-Track Stock Picking (近期涨幅 + 机构票/游资20cm票分轨) 2Y Strict-PIT Backtest."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

assert "yfinance" not in sys.modules, "D12 VIOLATION"
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
DATA = ROOT / "sim-portfolio/data"
RD089 = ROOT / "sim-portfolio/backtests_astock2/rd089_clean_3stage_upgrade"
RD086 = ROOT / "sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit"
for _p in (OUT, RD086, RD089):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rd086_p1_loader import clustered_t

TECH_KW = ("算力", "半导体", "存储", "AI", "消费电子", "量子", "网安", "软件", "通信", "光模块", "机器人")


def eval_picks(picks_df: pd.DataFrame, base_pool: pd.DataFrame, lbl: str) -> str:
    """Evaluate day-track average Top-K vs same-day-track equal-weight pool."""
    if picks_df.empty: return f"  {lbl:42s} | n=  0"
    g = picks_df.groupby(["tdt", "l3", "buy_date", "yr", "qtr"], as_index=False)[["d1", "d5", "d10", "max15"]].mean()
    m = g.merge(base_pool, on=["tdt", "l3"], suffixes=("", "_p"))
    m["ex5"] = m["d5"] - m["d5_p"]; m["ex10"] = m["d10"] - m["d10_p"]
    d5, t5 = clustered_t(m, "d5"); ex5, tex5 = clustered_t(m, "ex5"); ex10, tex10 = clustered_t(m, "ex10")
    y25 = m[m.yr == "2025"]["ex5"].mean(); y26 = m[m.yr == "2026"]["ex5"].mean()
    y25_10 = m[m.yr == "2025"]["ex10"].mean(); y26_10 = m[m.yr == "2026"]["ex10"].mean()
    return (f"  {lbl:42s} | n={len(m):3d} | D5={d5:+5.2f}% | 超池D5={ex5:+5.2f}%(t={tex5:+4.2f}, 25:{y25:+.2f}/26:{y26:+.2f}) "
            f"| 超池D10={ex10:+5.2f}%(t={tex10:+4.2f}, 25:{y25_10:+.2f}/26:{y26_10:+.2f})")


def main() -> None:
    sp = pd.read_parquet(RD089 / "rd089_stock_panel_v3_enriched.parquet")
    sp["buy_date"] = sp["bdt"].astype(str).str[:10]
    sp["yr"] = sp["buy_date"].str[:4]
    sp["qtr"] = sp["yr"] + "Q" + (((sp["buy_date"].str[5:7].astype(int) - 1) // 3) + 1).astype(str)
    sp["is_tech"] = sp["l1"].astype(str).apply(lambda s: any(k in s for k in TECH_KW))
    sp["is_20cm"] = sp["code"].astype(str).str.startswith(("30", "68"))
    # Merge rank_core5 S+/S/B flag for #1 track using cached daily core5 from rd092_p1 if available, or compute cleanly from sfc!
    sfc_extra = (
        pl.scan_parquet(DATA / "feature_store/stock_flow_chip_pit.parquet")
        .select(["date", "code6", "ret_10d", "turn_pct", "fund_cnt"])
        .filter((pl.col("date") >= "2025-01-01") & (pl.col("code6").is_in(sp["code"].unique().tolist())))
        .collect(engine="streaming").to_pandas()
        .rename(columns={"date": "tdt", "code6": "code"})
    )
    sp = sp.merge(sfc_extra, on=["tdt", "code"], how="left")
    sp["r10"] = sp["ret_10d"].fillna(sp["r5"] / 100.0) * 100.0

    # Within-pool relative features (strictly PIT <= trade_date + 09:25 gap)
    grp = sp.groupby(["tdt", "l3"])
    sp["r5_rel"] = sp["r5"] - grp["r5"].transform("mean")
    sp["r10_rel"] = sp["r10"] - grp["r10"].transform("mean")
    sp["r20_rel"] = sp["r20"] - grp["r20"].transform("mean")
    sp["r60_rel"] = sp["r60"] - grp["r60"].transform("mean")
    sp["gap_rel"] = sp["gap"] - grp["gap"].transform("mean")
    sp["rk_fhold"] = grp["f_hold"].transform(lambda s: s.fillna(0).rank(pct=True))
    sp["rk_fmv"] = grp["fmv"].transform(lambda s: s.fillna(0).rank(pct=True))
    sp["rk_amt"] = grp["amt20"].transform(lambda s: s.fillna(0).rank(pct=True))
    sp["rk_turn"] = grp["turn_pct"].transform(lambda s: s.fillna(0).rank(pct=True))
    sp["rk_r20"] = grp["r20"].transform(lambda s: s.fillna(0).rank(pct=True))
    sp["rk_r10"] = grp["r10"].transform(lambda s: s.fillna(0).rank(pct=True))
    sp["rk_r5"] = grp["r5"].transform(lambda s: s.fillna(0).rank(pct=True))
    sp["rk_r60"] = grp["r60"].transform(lambda s: s.fillna(0).rank(pct=True))
    sp["rk_gap"] = grp["gap"].transform(lambda s: s.fillna(0).rank(pct=True))
    sp["rk_vr5"] = grp["vr_5"].transform(lambda s: s.fillna(1).rank(pct=True))
    sp["rk_act60"] = grp["act_60"].transform(lambda s: s.fillna(s.median()).rank(pct=True))
    sp["rk_lu20"] = grp["lu_20"].transform(lambda s: s.fillna(0).rank(pct=True))
    sp["rk_asym40"] = grp["asym_40"].transform(lambda s: s.fillna(s.median()).rank(pct=True))
    sp["rk_asym120"] = grp["asym_120"].transform(lambda s: s.fillna(s.median()).rank(pct=True))
    sp["rk_asym_acc"] = grp["asym_acc"].transform(lambda s: s.fillna(s.median()).rank(pct=True))
    sp.to_parquet(OUT / "_tmp_sp_enriched.parquet", index=False)
    print(f"Prepared enriched stock panel: {len(sp)} rows, {sp[['tdt','l3']].drop_duplicates().shape[0]} day-tracks")



def run_stock_tests() -> None:
    sp = pd.read_parquet(OUT / "_tmp_sp_enriched.parquet")
    tp_p = OUT / "_tmp_track_panel.parquet"
    if tp_p.exists():
        tp = pd.read_parquet(tp_p)[["tdt", "seg", "c5", "ml_rank", "l1_rk"]].rename(columns={"seg": "l3"})
        sp = sp.merge(tp, on=["tdt", "l3"], how="left")
    else:
        sp["c5"] = np.nan; sp["ml_rank"] = np.nan; sp["l1_rk"] = np.nan

    base_all = sp.groupby(["tdt", "l3"], as_index=False)[["d5", "d10"]].mean()

    def _run_suite(sub: pd.DataFrame, title: str) -> None:
        base = sub.groupby(["tdt", "l3"], as_index=False)[["d5", "d10"]].mean()
        print(f"\n================ {title} (day-tracks={len(base)}) ================")
        # 1) Single-factor momentum / elasticity / gap / 20cm / Inst truth check (Top-3 per day-track)
        for col, asc, lbl in [
            ("r5", False, "单因子: 近5日涨幅最高 Top3 (强动量)"),
            ("r5", True, "单因子: 近5日涨幅最低 Top3 (短回调)"),
            ("r10", False, "单因子: 近10日涨幅最高 Top3 (强动量)"),
            ("r10", True, "单因子: 近10日涨幅最低 Top3"),
            ("r20", False, "单因子: 近20日涨幅最高 Top3 (近期趋势)"),
            ("r20", True, "单因子: 近20日涨幅最低 Top3 (低位补涨)"),
            ("r60", False, "单因子: 近60日涨幅最高 Top3 (中期龙头)"),
            ("gap", False, "单因子: 09:25竞价高开最高 Top3"),
            ("vr_5", False, "单因子: 昨5日量比最高 Top3 (点火放量)"),
            ("act_60", True, "单因子: 60日大涨天数最少 Top3 (generic核心)"),
            ("asym_40", False, "单因子: 近40日涨多跌少弹性王 Top3"),
            ("asym_acc", False, "单因子: 近1-2月新晋转强 Top3"),
            ("f_hold", False, "单因子: 公募持仓最高 Top3 (机构票)"),
            ("is_20cm", False, "单因子: 优先20cm创业/科创 Top3"),
        ]:
            s = sub.dropna(subset=[col])
            t3 = s.sort_values(["tdt", "l3", col], ascending=[True, True, asc]).groupby(["tdt", "l3"]).head(3)
            print(eval_picks(t3, base, lbl))

        # 2) Current generic_v1 baseline
        g_sc = np.where(
            sub["is_tech"],
            ((1 - sub["rk_act60"]) + (1 - sub["rk_lu20"]) + sub["rk_vr5"] + sub["rk_fhold"]) / 4.0,
            ((1 - sub["rk_act60"]) + (1 - sub["rk_lu20"]) + (1 - sub["rk_amt"]) + sub["rk_vr5"] + sub["rk_fhold"]) / 5.0,
        )
        t3_gen = sub.assign(_sc=g_sc).sort_values(["tdt", "l3", "_sc"], ascending=[True, True, False]).groupby(["tdt", "l3"]).head(3)
        print(eval_picks(t3_gen, base, "【现网基准】generic_v1 Top3"))

        # 3) Buwen's Dual-Track Framework: Split Pool into [机构票] vs [游资/20cm票]!
        # Clean PIT definitions:
        # - 机构票: f_hold > 0 (or top 50% f_hold in pool) AND amt20 >= 1.5亿 & fmv >= 30亿 (liquid inst name)
        # - 游资票: 20cm OR (amt20 >= 0.8亿 & not top-cap heavy dinosaur, active high-elasticity)
        inst_rows_mom, inst_rows_low, inst_rows_vr = [], [], []
        yz_rows_20_mom, yz_rows_20_vr, yz_rows_gap = [], [], []
        dual_A, dual_B, dual_C, dual_D = [], [], [], []
        for (dt, l3), gdt in sub.groupby(["tdt", "l3"], sort=False):
            if len(gdt) < 4: continue
            inst_p = gdt[(gdt["rk_fhold"] >= 0.5) & (gdt["amt20"] >= 1.2) & (gdt["fmv"] >= 25.0)]
            if inst_p.empty: inst_p = gdt.sort_values(["rk_fhold", "rk_amt"], ascending=False).head(max(2, len(gdt)//2))
            yz_p = gdt[(gdt["is_20cm"]) & (gdt["amt20"] >= 0.6)]
            if yz_p.empty: yz_p = gdt[(gdt["rk_fhold"] < 0.5) & (gdt["amt20"] >= 0.6)]
            if yz_p.empty: yz_p = gdt

            # Inside 机构票: test 近期强势(r20+r10) vs 温和放量未过热(vr5+低act60) vs 弹性不跌(asym40+vr5)
            i_mom = inst_p.assign(_s=inst_p["rk_r20"] + inst_p["rk_r10"]).sort_values("_s", ascending=False).iloc[0]
            i_low = inst_p.assign(_s=(1 - inst_p["rk_act60"]) + inst_p["rk_vr5"]).sort_values("_s", ascending=False).iloc[0]
            i_el = inst_p.assign(_s=inst_p["rk_asym40"] + inst_p["rk_vr5"]).sort_values("_s", ascending=False).iloc[0]
            inst_rows_mom.append(i_mom); inst_rows_low.append(i_low); inst_rows_vr.append(i_el)

            # Inside 游资/20cm票: test 近期强动量(r20+gap) vs 20cm放量点火(vr5+低lu20) vs 竞价领涨(gap+r10)
            y_mom = yz_p.assign(_s=yz_p["rk_r20"] + yz_p["rk_gap"]).sort_values("_s", ascending=False).iloc[0]
            y_vr = yz_p.assign(_s=yz_p["rk_vr5"] + (1 - yz_p["rk_lu20"]) + (1 - yz_p["rk_act60"])).sort_values("_s", ascending=False).iloc[0]
            y_gap = yz_p.assign(_s=yz_p["rk_gap"] + yz_p["rk_r10"]).sort_values("_s", ascending=False).iloc[0]
            yz_rows_20_mom.append(y_mom); yz_rows_20_vr.append(y_vr); yz_rows_gap.append(y_gap)

            # Dual-Track combos (2 stocks: 1 Inst + 1 Youzi/20cm)
            dual_A.extend([i_mom, y_mom])        # 双轨纯强动量: 强趋势机构 + 强20cm游资
            dual_B.extend([i_el, y_vr])          # 双轨弹性点火: 高弹性机构 + 未连板放量20cm
            dual_C.extend([i_low, y_vr])         # 双轨起势低拥挤: 刚放量机构 + 刚放量20cm
            # Dual-Track + 近期弹性加速 (Buwen: 涨得多跌得少 + 近期强 + 机构/20cm各1)
            i_b = inst_p.assign(_s=inst_p["rk_asym_acc"] + inst_p["rk_vr5"] + inst_p["rk_r20"]).sort_values("_s", ascending=False).iloc[0]
            y_b = yz_p.assign(_s=yz_p["rk_asym_acc"] + yz_p["rk_vr5"] + (1 - yz_p["rk_lu20"])).sort_values("_s", ascending=False).iloc[0]
            dual_D.extend([i_b, y_b])

        print(eval_picks(pd.DataFrame(inst_rows_mom), base, "单轨-机构票(近期涨幅r10+r20最强 1只)"))
        print(eval_picks(pd.DataFrame(inst_rows_vr), base, "单轨-机构票(近40日弹性+放量最强 1只)"))
        print(eval_picks(pd.DataFrame(inst_rows_low), base, "单轨-机构票(未过热+放量点火 1只)"))
        print(eval_picks(pd.DataFrame(yz_rows_20_mom), base, "单轨-20cm游资(近期涨幅+竞价最强 1只)"))
        print(eval_picks(pd.DataFrame(yz_rows_20_vr), base, "单轨-20cm游资(未过热+放量点火 1只)"))
        print(eval_picks(pd.DataFrame(yz_rows_gap), base, "单轨-20cm游资(09:25竞价+10日最强 1只)"))
        print(eval_picks(pd.DataFrame(dual_A), base, "【双轨A】1强动量机构 + 1强动量20cm游资"))
        print(eval_picks(pd.DataFrame(dual_B), base, "【双轨B】1高弹性机构 + 1刚放量20cm游资"))
        print(eval_picks(pd.DataFrame(dual_C), base, "【双轨C】1低拥挤放量机构 + 1刚放量20cm"))
        print(eval_picks(pd.DataFrame(dual_D), base, "【双轨D】1新晋转强机构 + 1新晋转强20cm"))

    _run_suite(sp, "ALL V3 #1-#3 全部样本")
    _run_suite(sp[sp["trk_rank"] == 1], "仅 V3 #1 赛道")
    _run_suite(sp[(sp["trk_rank"] == 1) & (sp["c5"] >= 0.65)], "仅 V3 #1 的 S+/S 主升浪日 (c5>=0.65)")
    _run_suite(sp[(sp["trk_rank"] == 1) & (sp["ml_rank"] <= 60)], "仅 V3 #1 属于持续主线日 (ml_rank<=60)")


if __name__ == "__main__":
    main()
    run_stock_tests()
