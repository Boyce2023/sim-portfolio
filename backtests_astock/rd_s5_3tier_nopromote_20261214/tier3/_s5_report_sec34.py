#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s5_report_sec34.py — Section 3 & 4 table builders for s5_tier3_summary.md."""
from __future__ import annotations

from typing import Any
from _s5_report_fmt import fm, fp, md_table

TRACK_COLS = [
    ("ALL_TIME", "全天候"), ("AMT_12T", ">=1.2T"), ("AMT_13T", ">=1.3T"),
    ("AMT_14T", ">=1.4T"), ("AMT_17T", ">=1.7T"), ("AMT_20T", ">=2.0T"),
    ("T3_PROG_05_10_15", "三档0.5/1.0/1.5"), ("T3_PROG_05_10_10", "三档0.5/1.0/1.0"),
]


def _cell(pf: dict[str, Any]) -> str:
    w8, mg = pf["w8"], pf["marg"]
    p1a = w8["P1a_21_24Q3"]["nav_80x"]
    m3 = w8["M3_Live2Y"]["nav_80x"]
    stc = pf["stCasc_80x"]["M3_Live2Y"]
    ex1 = w8["M3_Live2Y"]["exTop1_dew%"]
    dlr = mg["M3"]["drop_loss_ratio"]
    return f"{fm(p1a,0,'')}/{fm(m3/1000,1,'K')}({fm(stc/1000,1,'K')})/{fp(ex1,2)}/{dlr}"


def build_sec3_table(s3: dict[str, Any]) -> str:
    indiv = s3["indiv_scan"]
    cids = [
        ("ANC (2to3)", "G1_ANC_2to3_auth_nf_p10"),
        ("E01 (2to3)", "G1_E01_2to3_kpl_foc_p10"),
        ("REF3 (2to3)", "G1_REF3_2to3_kpl_c20_p10"),
        ("E02 (L4)", "G1_E02_L4_mainop_r8"),
        ("E03_r5 (L4)", "G1_E03_L4_sw_match_r5"),
        ("E10 (L4)", "G1_E10_L4_quant_p3"),
        ("1to2 S1c", "G2_1to2_S1c_exit0935"),
        ("2to3 reopen0", "G2_2to3_reopen0_p10"),
        ("4to5 youzi", "G2_4to5_youzi_neg_p8"),
    ]
    rows = []
    for name, cid in cids:
        tmap = indiv[cid]["tracks"]
        rows.append([name] + [_cell(tmap[t]["portfolio"]) for t, _ in TRACK_COLS])
    return md_table(
        ["独立候选"] + [lbl for _, lbl in TRACK_COLS], rows, set(),
    )


def build_sec4_tables(s3: dict[str, Any]) -> tuple[str, str]:
    indiv = s3["indiv_scan"]
    g5_specs = [
        ("1. E02 (L4老主营反向扣8)", "G1_E02_L4_mainop_r8", "T3_PROG_05_10_15", "主选：>=2.0T放大1.5x多抓晶科能源(-3.51%)"),
        ("2. ANC (2to3非财务正宗分扣10)", "G1_ANC_2to3_auth_nf_p10", "AMT_12T", "主选：1.2T至1.4T平滑高原，0级联"),
        ("3. E03_r5 (L4申万匹配反向扣5)", "G1_E03_L4_sw_match_r5", "AMT_17T", "高弹性备选：去级联仍增，含1笔万邦医药级联"),
        ("4. E01 (2to3开盘啦聚焦度扣10)", "G1_E01_2to3_kpl_foc_p10", "AMT_12T", "复活主选：不顶位根除抢槽，1.2T砍嘉美"),
        ("5. E10 (L4量化净比扣3)", "G1_E10_L4_quant_p3", "T3_PROG_05_10_10", "辅助主选：0级联，严禁放大至1.5x"),
        ("6. 1to2 S1c (清洗硬伤次日09:35走)", "G2_1to2_S1c_exit0935", "ALL_TIME", "全天候出场提效，零负作用"),
        ("7. 2to3 reopen0 (零炸板扣10)", "G2_2to3_reopen0_p10", "ALL_TIME", "5年砍5笔100%亏损，P1a升至11,058x"),
        ("8. REF3 (2to3相关性>=q75扣10)", "G1_REF3_2to3_kpl_c20_p10", "AMT_13T", "复活辅助：1.3T至1.8T稳砍青松建化(-2.73%)"),
        ("备选补丁: 4to5 youzi_neg (<1.3T)", "G2_4to5_youzi_neg_p8", "ALL_TIME", "低量补丁：仅<1.3T砍中基健康(-16.42%)"),
        ("对照组: E03硬门 (单腿WR高)", "G1_E03_L4_sw_match_veto", "AMT_13T", "反面对照：单腿WR 76.5%但误砍8/12赢单"),
    ]
    rows5 = []
    for lbl, cid, trk, role in g5_specs:
        tv = indiv[cid]["tracks"][trk]
        pf, sb = tv["portfolio"], tv["single"]["M3"]
        w8, mg, st, s1 = pf["w8"], pf["marg"], pf["stCasc_80x"], pf["stTop1_marg_80x"]
        rows5.append([
            lbl, trk,
            fm(w8["P1a_21_24Q3"]["nav_80x"], 1, "x"),
            f"{fm(w8['Y3_24_26']['nav_80x'], 2, 'x')} ({fp(w8['Y3_24_26']['exTop1_dew%'], 2)})",
            fm(w8["P3_2026_OOS"]["nav_80x"], 1, "x"), fm(w8["P4_26H2"]["nav_80x"], 2, "x"),
            f"{fm(w8['M3_Live2Y']['nav_80x'], 1, 'x')} / {fm(w8['M3_Live2Y']['nav_120x'], 1, 'x')}",
            f"{fm(st['M3_Live2Y'], 1, 'x')} / {fm(s1['M3'], 1, 'x')}",
            f"{fm(w8['M3_Live2Y']['wr%'],1,'%')} / {fp(w8['M3_Live2Y']['exTop1_dew%'],3)} / {fp(w8['M3_Live2Y']['median%'],2)}",
            f"{mg['M3']['drop_loss_ratio']} ({fp(mg['M3']['drop_mean%'],2)})",
            f"{fm(sb['nav_80x'],2,'x')} / {fm(sb['wr%'],1,'%')}", role,
        ])
    t5 = md_table(
        ["候选", "推荐开关", "P1a", "Y3 (exTop1)", "2026 OOS", "26H2", "M3 80x / 120x", "M3 stC / st1", "M3 WR / ex1 / med", "M3 砍单(均益)", "单腿M3/WR", "定位"],
        rows5, set(range(2, 9)),
    )

    b_picks = [
        ("基线 S4.5+F061", None, None),
        ("组1 BND4_Lean3_Ortho (ANC+E02+S1c)", "BND4_Lean3_Ortho", "T3_PROG_05_10_15__NO_PROMOTE"),
        ("组2 BND1_TIERED_HYBRID (5件套分档)", "BND1_TIERED_HYBRID", "TIERED_CUSTOM__NO_PROMOTE"),
        ("组3 BND2_TIERED_HYBRID (7件套分档)", "BND2_TIERED_HYBRID", "TIERED_CUSTOM__NO_PROMOTE"),
        ("组4 BND3_HighElastic_E03_8 (8件套>=1.7T)", "BND3_HighElastic_E03_8", "AMT_17T__NO_PROMOTE"),
    ]
    rows6 = []
    for lbl, bn, rk in b_picks:
        pf = s3["base_port"] if bn is None else s3["bundles"][bn]["runs"][rk]["portfolio"]
        w8, mg, st, s1, lk = pf["w8"], pf["marg"], pf["stCasc_80x"], pf["stTop1_marg_80x"], pf["luck_n"]
        m3, y3 = w8["M3_Live2Y"], w8["Y3_24_26"]
        rows6.append([
            lbl,
            fm(w8["P1a_21_24Q3"]["nav_80x"], 1, "x"), fm(w8["P1b_24Q4_924"]["nav_80x"], 2, "x"),
            f"{fm(y3['nav_80x'], 2, 'x')} (stC {fm(st['Y3_24_26'], 2, 'x')})",
            f"{fp(y3['exTop1_dew%'], 3)} / {fp(y3['median%'], 2)}",
            fm(w8["P2_2025"]["nav_80x"], 1, "x"),
            f"{fm(w8['P3_2026_OOS']['nav_80x'], 1, 'x')} ({fm(w8['P3_2026_OOS']['wr%'], 1, '%')})",
            f"{fm(w8['P4_26H2']['nav_80x'], 2, 'x')} ({fm(w8['P4_26H2']['wr%'], 1, '%')})",
            f"{fm(m3['nav_80x'], 1, 'x')} ({fm(m3['nav_120x'], 1, 'x')})",
            f"{fm(st['M3_Live2Y'], 1, 'x')} / {fm(s1['M3'], 1, 'x')}",
            f"{fm(m3['wr%'],1,'%')} / {fp(m3['exTop1_dew%'],3)} / {fp(m3['median%'],2)}",
            f"{fm(m3['mdd_80%'],2,'%')} / {lk['M3']['casc']} / {mg['M3']['drop_loss_ratio']}",
        ])
    t6 = md_table(
        ["组合方案", "P1a", "P1b", "Y3 (stC)", "Y3 ex1/med", "2025", "2026 OOS(WR)", "26H2(WR)", "M3 80x(120x)", "M3 stC/st1", "M3 WR/ex1/med", "M3 MDD/级联/亏比"],
        rows6, set(range(1, 11)),
    )
    return t5, t6
