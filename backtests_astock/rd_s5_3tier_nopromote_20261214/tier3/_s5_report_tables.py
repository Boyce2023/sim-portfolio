#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s5_report_tables.py — Section 1 & 2 table builders for s5_tier3_summary.md."""
from __future__ import annotations

from typing import Any
from _s5_report_fmt import fm, fp, md_table

WIN_LABELS = [
    ("P1a_21_24Q3", "P1a(21至24Q3)"), ("P1b_24Q4_924", "P1b(24Q4)"),
    ("Y3_24_26", "Y3(24至26)"), ("P2_2025", "P2(2025)"),
    ("P3_2026_OOS", "P3(2026 OOS)"), ("P4_26H2", "P4(26H2)"),
    ("M2_Hist9S", "M2(历史9S)"), ("M3_Live2Y", "M3(近2年实盘)"),
]
BUCK_LABELS = [
    ("B1_lt1.3T", "<1.3T"), ("B2_1.3_1.7T", "[1.3T, 1.7T)"),
    ("B3_1.7_2.0T", "[1.7T, 2.0T)"), ("B4_ge2.0T", ">=2.0T"),
]
SID_CN = {
    "s_1to2": "1to2", "s_2to3": "2to3", "s_3to4": "3to4", "s_4to5": "4to5",
    "s_5ban": "5ban", "s_20cm_l1_lowopen": "L1", "s_20cm_l2_inst": "L2",
    "s_20cm_l4_v11": "L4", "s_duli_20cm": "独立20cm", "s_fangong": "反攻", "s_high": "高位",
}


def build_sec1_tables(base: dict[str, Any]) -> tuple[str, str]:
    rows1 = []
    for wk, lbl in WIN_LABELS:
        w = base["windows_8"][wk]
        rows1.append([
            lbl, str(w["tdays"]), str(w["n"]), fm(w["wr%"], 1, "%"),
            fp(w["dew_avg%"], 3), fp(w["exTop1_dew%"], 3), fp(w["median%"], 2),
            fm(w["plr"], 2), fm(w["mdd_80%"], 2, "%"), fm(w["nav_80x"], 2, "x"),
            fm(w["nav_120x"], 2, "x"), fm(w["geo_ex300_80x"], 2, "x"),
        ])
    t1 = md_table(
        ["窗口", "交易日", "笔数", "WR", "DEW", "exTop1_DEW", "median", "PLR", "MDD", "80x", "120x", "HS300超额"],
        rows1, set(range(1, 12)),
    )
    rows2 = []
    for sc_lbl, sc_key in [("M3(近2年)", "buckets_m3"), ("Y3(24至26)", "buckets_y3"), ("5Y(全样本)", "buckets_5y")]:
        bmap = base[sc_key]
        for bk, blbl in BUCK_LABELS:
            b = bmap[bk]
            bys = sorted(
                ((k, v) for k, v in b["by_sid"].items() if v.get("n", 0) > 0),
                key=lambda x: x[1]["avg%"],
            )
            weak = "；".join(f"{SID_CN.get(k, k)} {v['n']}笔/{v['wr%']}%/{fp(v['avg%'], 1)}" for k, v in bys[:2])
            strong = "；".join(f"{SID_CN.get(k, k)} {v['n']}笔/{v['wr%']}%/{fp(v['avg%'], 1)}" for k, v in bys[-2:][::-1])
            rows2.append([
                f"{sc_lbl} {blbl}", str(b["cal_tdays"]), str(b["n"]), fm(b["wr%"], 1, "%"),
                fp(b["dew_avg%"], 3), fp(b["exTop1_dew%"], 3), fp(b["median%"], 2),
                fm(b["mdd_80%"], 2, "%"), fm(b["nav_80x"], 2, "x"), fm(b["trade_ex300_80x"], 2, "x"),
                weak, strong,
            ])
    t2 = md_table(
        ["区间与成交额档位", "交易日", "笔数", "WR", "DEW", "exTop1_DEW", "median", "MDD", "80x(笔链)", "HS300超额", "拖后腿策略", "领跑策略"],
        rows2, set(range(1, 10)),
    )
    return t1, t2


def build_sec2_table(s2_rows: list[dict[str, str]], s3: dict[str, Any]) -> str:
    idx2 = {(r["cid"], r["mode"], r["track"]): r for r in s2_rows}
    indiv = s3["indiv_scan"]
    picks = [
        ("ANC (2to3非财务正宗分<=40.72扣10)", "G1_ANC_2to3_auth_nf_p10", "ALL_TIME", "ALL_TIME", "P1a增至1.2T起0损；全期Y3 ex1升"),
        ("E01 (2to3开盘啦聚焦度<=0.50扣10)", "G1_E01_2to3_kpl_foc_p10", "AMT_13T", "AMT_13T", "REORDER抢占神剑崩；不顶位救活"),
        ("REF3 (2to3营收Top1相关性>=q75扣10)", "G1_REF3_2to3_kpl_c20_p10", "AMT_13T", "AMT_13T", "REORDER抢占神剑崩；不顶位+1.3T救活"),
        ("E07 (2to3基金家数<=q25扣5)", "G1_E07_2to3_fund_cnt_p5", "AMT_13T", "AMT_13T", "不顶位仍真砍盈利单(dlr 0/1)，淘汰"),
        ("E02 (L4老主营匹配反向扣8)", "G1_E02_L4_mainop_r8", "AMT_13T", "AMT_13T", "1.0x过关；>=2.0T放大1.5x更强"),
        ("E03 (L4申万匹配==1反向扣5)", "G1_E03_L4_sw_match_r5", "AMT_13T", "AMT_13T", "M3高弹性，含1笔万邦医药级联"),
        ("E03硬门 (L4申万匹配==1直接否决)", "G1_E03_L4_sw_match_veto", "AMT_13T", "AMT_13T", "单腿WR高但误砍8/12赢单，淘汰"),
        ("E10 (L4量化净比<=q25扣3)", "G1_E10_L4_quant_p3", "AMT_13T", "AMT_13T", "0级联有效；禁放大1.5x"),
        ("E05对照 (3to4机构强买硬否决)", "G1_E05_CTRL_3to4_inst_vh", "AMT_13T", "AMT_13T", "砍单3赢3亏+6级联幻觉，淘汰"),
        ("1to2 S1c (清洗硬伤次日09:35弱走)", "G2_1to2_S1c_exit0935", "ALL_TIME", "ALL_TIME", "纯出场提效，P1a与M3双升"),
        ("1to2 S2c (清洗硬伤取消M1豁免)", "G2_1to2_S2c_exitM1off", "ALL_TIME", "ALL_TIME", "温和提效，P1a增至9210x"),
        ("1to2 S2c买门 (清洗毒丸买入硬剔)", "G2_1to2_S2c_buy_tox", "AMT_13T", "AMT_13T", "误杀大牛且级联乱序，淘汰"),
        ("2to3 reopen0 (非一字零炸板扣10)", "G2_2to3_reopen0_p10", "ALL_TIME", "ALL_TIME", "5年砍5笔100%全亏，P1a破1.1万倍"),
        ("2to3 turn_lt8 (换手<8%扣10)", "G2_2to3_turn_lt8_p10", "ALL_TIME", "ALL_TIME", "误砍*ST皇庭与华远控股，淘汰"),
        ("3to4 mr_surge (行业放量<1.0否决)", "G2_3to4_mrsurge_lt10_veto", "AMT_13T", "AMT_13T", "依赖7级联且多砍真金，淘汰"),
        ("4to5 youzi_neg (游资净卖<0扣8)", "G2_4to5_youzi_neg_p8", "ALL_TIME", "ALL_TIME", "仅<1.3T砍中基健康(-16.42%)"),
        ("4to5 lasa_ge5 (拉萨买占比>=5%扣8)", "G2_4to5_lasa_ge5_p8", "AMT_13T", "AMT_13T", "误砍+13.69%赢单，淘汰"),
        ("4to5 ma60_hi (MA60偏离>=75%扣8)", "G2_4to5_ma60_hi_p8", "AMT_13T", "AMT_13T", "误砍+30.94%大牛，淘汰"),
    ]
    rows = []
    for name, cid, tr_np, tr_ro, note in picks:
        ro = idx2.get((cid, "REORDER", tr_ro), {})
        if cid in indiv:
            tv = indiv[cid]["tracks"][tr_np]
            pf, sb = tv["portfolio"], tv["single"]["M3"]
            w8, mg, st = pf["w8"], pf["marg"], pf["stCasc_80x"]
            m3_np, stc_np = fm(w8["M3_Live2Y"]["nav_80x"], 1, "x"), fm(st["M3_Live2Y"], 1, "x")
            wr_np, ex1_np, med_np = fm(w8["M3_Live2Y"]["wr%"], 1, "%"), fp(w8["M3_Live2Y"]["exTop1_dew%"], 3), fp(w8["M3_Live2Y"]["median%"], 2)
            dlr_np, sm3_np = f"{mg['M3']['drop_loss_ratio']} ({fp(mg['M3']['drop_mean%'], 2)})", f"{fm(sb['nav_80x'], 2, 'x')}/{fm(sb['wr%'], 1, '%')}({sb['drop_loss_ratio']})"
        else:
            np_r = idx2[(cid, "NO_PROMOTE", tr_np)]
            m3_np, stc_np = fm(np_r["M3_80x"], 1, "x"), fm(np_r["M3_stC"], 1, "x")
            wr_np, ex1_np, med_np = fm(np_r["M3_wr"], 1, "%"), fp(np_r["M3_ex1dew"], 3), fp(np_r["M3_med"], 2)
            dlr_np, sm3_np = f"{np_r['M3_dlr']} ({fp(np_r['M3_dmean'], 2)})", f"{fm(np_r['s_M3_80x'], 2, 'x')}/{fm(np_r['s_M3_wr'], 1, '%')}({np_r['s_M3_dlr']})"
        m3_ro_s = f"{fm(ro.get('M3_80x'), 1, 'x')} / stC {fm(ro.get('M3_stC'), 1, 'x')}" if ro else "无"
        rows.append([name, tr_np, m3_ro_s, f"{m3_np} / stC {stc_np}", wr_np, ex1_np, med_np, dlr_np, sm3_np, note])
    return md_table(
        ["候选规则", "展示档", "传统REORDER M3", "不顶位NO_PROMOTE M3", "M3 WR", "M3 exTop1_DEW", "M3 median", "M3砍单亏比(均益)", "单腿M3/WR(亏比)", "结论"],
        rows, {2, 3, 4, 5, 6},
    )
