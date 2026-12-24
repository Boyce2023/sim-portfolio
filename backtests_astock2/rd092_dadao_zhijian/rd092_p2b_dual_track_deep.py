#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD092 P2B: Deep Robustness & Outlier Audit of Buwen's Dual-Track Stock Picker (Inst + 20cm Youzi)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
OUT = Path(__file__).resolve().parent
RD086 = OUT.parents[1] / "backtests_astock2/rd086_outlier_and_feed_audit"
if str(RD086) not in sys.path:
    sys.path.insert(0, str(RD086))
from rd086_p1_loader import clustered_t


def audit(picks_df: pd.DataFrame, base: pd.DataFrame, lbl: str) -> str:
    g = picks_df.groupby(["tdt", "l3", "buy_date", "yr", "qtr", "is_tech"], as_index=False)[["d1", "d5", "d10", "max15"]].mean()
    m = g.merge(base, on=["tdt", "l3"], suffixes=("", "_p"))
    m["ex5"] = m["d5"] - m["d5_p"]; m["ex10"] = m["d10"] - m["d10_p"]
    ex5, t5 = clustered_t(m, "ex5"); ex10, t10 = clustered_t(m, "ex10")
    med5 = m["ex5"].median(); med10 = m["ex10"].median()
    dt5 = m.sort_values("ex5").iloc[:-5]["ex5"].mean() if len(m) > 10 else ex5
    dt10 = m.sort_values("ex10").iloc[:-5]["ex10"].mean() if len(m) > 10 else ex10
    qp5 = int((m.groupby("qtr")["ex5"].mean() > 0).sum()); qt = int(m["qtr"].nunique())
    qp10 = int((m.groupby("qtr")["ex10"].mean() > 0).sum())
    tk5 = m[m.is_tech]["ex5"].mean(); ntk5 = m[~m.is_tech]["ex5"].mean()
    tk10 = m[m.is_tech]["ex10"].mean(); ntk10 = m[~m.is_tech]["ex10"].mean()
    return (f"  {lbl:34s} | n={len(m):3d} | D5超池={ex5:+5.2f}%(t={t5:+4.2f},med={med5:+.2f},去5={dt5:+.2f},Q={qp5}/{qt},科{tk5:+.2f}/非{ntk5:+.2f}) "
            f"| D10超池={ex10:+5.2f}%(t={t10:+4.2f},med={med10:+.2f},去5={dt10:+.2f},Q={qp10}/{qt},科{tk10:+.2f}/非{ntk10:+.2f})")


def main() -> None:
    sp = pd.read_parquet(OUT / "_tmp_sp_enriched.parquet")
    tp = pd.read_parquet(OUT / "_tmp_track_panel.parquet")[["tdt", "seg", "c5", "ml_rank"]].rename(columns={"seg": "l3"})
    sp = sp.merge(tp, on=["tdt", "l3"], how="left")

    # Build clean candidate rules (2-3 simple factors max, zero magic weights)
    for sub_lbl, sub in [
        ("ALL V3 #1-#3 (1320场)", sp),
        ("仅 V3 #1 (443场)", sp[sp["trk_rank"] == 1]),
        ("仅 V3 #1 S+/S 主升日 (76场)", sp[(sp["trk_rank"] == 1) & (sp["c5"] >= 0.65)]),
    ]:
        base = sub.groupby(["tdt", "l3"], as_index=False)[["d5", "d10"]].mean()
        print(f"\n=== {sub_lbl} ===")
        # generic_v1
        g_sc = np.where(
            sub["is_tech"],
            ((1 - sub["rk_act60"]) + (1 - sub["rk_lu20"]) + sub["rk_vr5"] + sub["rk_fhold"]) / 4.0,
            ((1 - sub["rk_act60"]) + (1 - sub["rk_lu20"]) + (1 - sub["rk_amt"]) + sub["rk_vr5"] + sub["rk_fhold"]) / 5.0,
        )
        gen = sub.assign(_s=g_sc).sort_values(["tdt", "l3", "_s"], ascending=[True, True, False]).groupby(["tdt", "l3"]).head(3)
        print(audit(gen, base, "现网 generic_v1 Top3"))

        r_inst_el, r_inst_el2, r_yz_20low, r_yz_20el, r_dt2, r_dt3_a, r_dt3_b, r_dt3_c = [], [], [], [], [], [], [], []
        for (_, _), gdt in sub.groupby(["tdt", "l3"], sort=False):
            if len(gdt) < 4: continue
            # 机构票池: 公募前一半 & 容量>=25亿 & 均额>=1.2亿
            inst_p = gdt[(gdt["rk_fhold"] >= 0.5) & (gdt["amt20"] >= 1.2) & (gdt["fmv"] >= 25.0)]
            if len(inst_p) < 2:
                inst_p = gdt.sort_values(["rk_fhold", "rk_amt"], ascending=False).head(max(2, len(gdt) // 2))
            # 20cm/游资池: 优先20cm且均额>=0.6亿, 否则池内非机构高活性票
            yz_p = gdt[(gdt["is_20cm"]) & (gdt["amt20"] >= 0.6)]
            if yz_p.empty:
                yz_p = gdt[(gdt["rk_fhold"] < 0.5) & (gdt["amt20"] >= 0.6)]
            if yz_p.empty:
                yz_p = gdt

            # Inst scoring: (1) asym_40 + vr_5; (2) asym_40 + vr_5 + low r20 (未过热)
            i1 = inst_p.assign(_s=inst_p["rk_asym40"] + inst_p["rk_vr5"]).sort_values("_s", ascending=False)
            i2 = inst_p.assign(_s=inst_p["rk_asym40"] + inst_p["rk_vr5"] + (1 - inst_p["rk_r20"])).sort_values("_s", ascending=False)
            r_inst_el.append(i1.iloc[0]); r_inst_el2.append(i2.iloc[0])

            # 20cm Youzi scoring: (1) 未过热(低r20+低act60)+放量vr5; (2) asym40+vr5+低lu20
            y1 = yz_p.assign(_s=(1 - yz_p["rk_r20"]) + (1 - yz_p["rk_act60"]) + yz_p["rk_vr5"]).sort_values("_s", ascending=False)
            y2 = yz_p.assign(_s=yz_p["rk_asym40"] + yz_p["rk_vr5"] + (1 - yz_p["rk_lu20"])).sort_values("_s", ascending=False)
            r_yz_20low.append(y1.iloc[0]); r_yz_20el.append(y2.iloc[0])

            # Pick deduplicated 2-stock & 3-stock dual-track combos
            c_i1 = i1.iloc[0]["code"]; c_y1 = y1.iloc[0]["code"]
            y1_alt = y1[y1["code"] != c_i1]
            y1_pick = y1_alt.iloc[0] if not y1_alt.empty else y1.iloc[0]
            r_dt2.extend([i1.iloc[0], y1_pick])

            # 3-stock A: 1高弹性机构 + 1刚放量未过热20cm + 1第二名弹性机构
            used = {i1.iloc[0]["code"], y1_pick["code"]}
            rem_i = i1[~i1["code"].isin(used)]
            third_a = rem_i.iloc[0] if not rem_i.empty else gdt[~gdt["code"].isin(used)].iloc[0]
            r_dt3_a.extend([i1.iloc[0], y1_pick, third_a])

            # 3-stock B: 1高弹性未透支机构(i2) + 1刚放量20cm(y1) + 1第二名20cm/游资
            y1_b_alt = y1[y1["code"] != i2.iloc[0]["code"]]
            yb1 = y1_b_alt.iloc[0] if not y1_b_alt.empty else y1.iloc[0]
            used_b = {i2.iloc[0]["code"], yb1["code"]}
            rem_y = y1[~y1["code"].isin(used_b)]
            third_b = rem_y.iloc[0] if not rem_y.empty else gdt[~gdt["code"].isin(used_b)].iloc[0]
            r_dt3_b.extend([i2.iloc[0], yb1, third_b])

            # 3-stock C: 2高弹性机构(i1 top2) + 1刚放量20cm(y1 top1) -> clean institutional anchor + 1 20cm spear!
            # Wait: r_dt3_a IS 2高弹性机构 + 1 20cm! Let's make C = 1高弹性机构(i2) + 1高弹性20cm(y2) + 1刚放量未透支20cm(y1)!
            y2_alt = y2[y2["code"] != i2.iloc[0]["code"]]
            yc1 = y2_alt.iloc[0] if not y2_alt.empty else y2.iloc[0]
            used_c = {i2.iloc[0]["code"], yc1["code"]}
            rem_c = y1[~y1["code"].isin(used_c)]
            third_c = rem_c.iloc[0] if not rem_c.empty else gdt[~gdt["code"].isin(used_c)].iloc[0]
            r_dt3_c.extend([i2.iloc[0], yc1, third_c])

        print(audit(pd.DataFrame(r_inst_el), base, "单轨机构1(近40日弹性+放量 1只)"))
        print(audit(pd.DataFrame(r_inst_el2), base, "单轨机构2(近40日弹性+放量+未过热)"))
        print(audit(pd.DataFrame(r_yz_20low), base, "单轨20cm1(未过热+放量点火 1只)"))
        print(audit(pd.DataFrame(r_yz_20el), base, "单轨20cm2(近40日弹性+放量+未连板)"))
        print(audit(pd.DataFrame(r_dt2), base, "双轨2只(1弹性机构 + 1放量20cm)"))
        print(audit(pd.DataFrame(r_dt3_a), base, "双轨3只A(2弹性机构 + 1放量20cm)"))
        print(audit(pd.DataFrame(r_dt3_b), base, "双轨3只B(1未过热弹性机构 + 2放量20cm)"))
        print(audit(pd.DataFrame(r_dt3_c), base, "双轨3只C(1未过热机构+1弹性20cm+1放量20cm)"))


if __name__ == "__main__":
    main()
