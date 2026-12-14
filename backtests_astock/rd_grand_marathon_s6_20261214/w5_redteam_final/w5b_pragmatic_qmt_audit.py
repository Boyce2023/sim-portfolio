#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w5b_pragmatic_qmt_audit.py — Wave 5 Red Team B independent audit:
QMT 21.6W live feasibility, T9a 13-factor fuse audit, A2 vs A3, V3.0 gate & 17-strategy disposition.
Strictly read-only on all production files, SQLite, and caches. Zero yfinance, zero financial factors.
"""
from __future__ import annotations

import os, sys
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import json, re, pickle, time
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w5_redteam_final"
QMT_EXEC = SIM / "qmt/v25_modular/dist/s4_bigqmt_autojson_executor.py"
EMITTER = SIM / "scripts/v231_auto_signal_json_emitter.py"
ABN_SCAN = SIM / "scripts/fast_s44_abn12_today.py"
W4D_CACHE = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation/w4d_master_cache.pkl"
W4D_LIVE4 = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation/w4d_live4_metrics.csv"
W4D_ARCH = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation/w4d_arch_showdown_matrix.csv"
W3_BASE = SIM / "backtests_astock/rd_subacct_v3_opt_20261214"
W2A_34 = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation/_cache/w2a_3to4_data.pkl"
W2C_SH = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2c_high_special_ablation_merge/_cache/shigh_119_sim.pkl"


def _find_lines(path: Path, pattern: str, encoding: str = "utf-8") -> list[tuple[int, str]]:
    rx = re.compile(pattern)
    out = []
    with open(path, encoding=encoding, errors="replace") as f:
        for i, ln in enumerate(f, 1):
            if rx.search(ln):
                out.append((i, ln.rstrip()))
    return out


def audit_qmt_code() -> dict[str, Any]:
    """Programmatic code-level audit of QMT executor, emitter, and live scanners."""
    res: dict[str, Any] = {}
    res["dispatch_092530_gates"] = _find_lines(QMT_EXEC, r"hhmmss < 92530", "gbk")
    res["autojson_092500_gates"] = _find_lines(QMT_EXEC, r"(?:hms|hhmmss) < 92500", "gbk")
    res["swap_gate_093000"] = _find_lines(QMT_EXEC, r"if BUY_SWAP_INCREMENTAL and hhmmss >= 93000", "gbk")
    res["sell_0925_cut_block"] = _find_lines(QMT_EXEC, r"SELL_0925_CUT_BELOW > 0\.0|is_20cm_yield_pre|_calc_yield_20cm_preopen_sell_px", "gbk")
    res["pre_bury_block"] = _find_lines(QMT_EXEC, r"09:26黄金预埋|if hhmmss < 93000:", "gbk")[:6]
    res["emitter_ranglu_set"] = _find_lines(EMITTER, r"RANGLU_20CM_STRATEGIES =|SELL_0925_CUT_BELOW.*= 9999", "utf-8")
    res["abn_scanner_mkt_filter"] = _find_lines(ABN_SCAN, r'isin\(\["SH10", "SZ10"\]\)|ds_zt.*between', "utf-8")
    res["has_fast_y5_script"] = (SIM / "scripts/fast_y5_today.py").exists()
    res["has_fast_c3_script"] = (SIM / "scripts/fast_c3_today.py").exists()
    res["has_fast_y4a_script"] = (SIM / "scripts/fast_y4a_today.py").exists()
    res["has_fast_m5b_script"] = (SIM / "scripts/fast_m5b_today.py").exists()
    res["has_fast_c1_script"] = (SIM / "scripts/fast_c1_today.py").exists()
    return res


def audit_yield_handover_and_slippage(mc: dict[str, Any]) -> dict[str, Any]:
    """Audit every Tier-2 yield event in Arch2b (A2) and Arch3b (A3): OPEN_DIRECT vs BREAKOUT + chase stress."""
    out: dict[str, Any] = {}
    for nm in ("Arch2b_T9a_Gold_pA_BestW4", "Arch3b_T9a_Dual_pA_BestW4"):
        d = mc["stored"][nm]
        ep_res = {}
        for ep, res_k, tdf_k in (("M2", "res2", "tdf2"), ("M3", "res3", "tdf3")):
            tdf = d[tdf_k].copy()
            t2_set = {"Abn_1s", "Y5_2s", "S4_Pure", "C3_A14", "Y5_GE13T"}
            t2_trades = tdf[tdf["strategy"].isin(t2_set)].copy()
            ye_all = d[res_k]["yield_events"]
            ye_t2 = [e for e in ye_all if e.get("from") in t2_set]
            details = []
            open_direct_n = 0
            breakout_n = 0
            untrig_n = 0
            for ev in ye_t2:
                dt = str(ev["dt"])[:10]
                inc = tdf[tdf["buy_date"].astype(str) == dt]
                if inc.empty:
                    untrig_n += 1
                    kind, inc_desc, inc_ret = "UNTRIG_COND", "NONE(intraday_untrig)", 0.0
                else:
                    r0 = inc.iloc[0]
                    bhh = int(r0.get("buy_hhmm", 925))
                    kind = "OPEN_DIRECT_0925" if bhh <= 925 else f"BREAKOUT_{bhh}"
                    if bhh <= 925:
                        open_direct_n += 1
                    else:
                        breakout_n += 1
                    inc_desc = f"{r0['strategy']}:{r0['code6']}({r0['name']})"
                    inc_ret = float(r0["net_ret"])
                details.append({
                    "dt": dt, "from": ev["from"], "code6": ev["code6"], "to_signal": ev["to"],
                    "incoming_type": kind, "incoming_trade": inc_desc, "incoming_ret80_pct": round(inc_ret * 100, 2),
                })
            # Stress test: if OPEN_DIRECT_0925 misses 09:26 pre-bury and suffers extra chase slippage at 09:30
            base_m3_120 = float(np.prod(1.0 + d["dr3"][120])) if ep == "M3" else float(np.prod(1.0 + d["dr2"][120]))
            stress = {}
            if ep == "M3":
                for extra_bps in (50, 150, 250):
                    mult = (1.0 - extra_bps / 10000.0) ** open_direct_n
                    stress[f"open_direct_extra_{extra_bps}bps_nav120x"] = round(base_m3_120 * mult, 2)
                # Worst case: miss 1 biggest OPEN_DIRECT incoming winner due to >3.5% spike at 09:30
                od_rets = [x["incoming_ret80_pct"] / 100.0 for x in details if x["incoming_type"] == "OPEN_DIRECT_0925" and x["incoming_ret80_pct"] > 0]
                if od_rets:
                    max_od = max(od_rets)
                    stress["miss_top1_open_direct_nav120x"] = round(base_m3_120 / (1.0 + max_od), 2)
                    stress["top1_open_direct_ret_pct"] = round(max_od * 100.0, 2)
            ep_res[ep] = {
                "t2_total_trades": int(len(t2_trades)),
                "t2_yield_events": int(len(ye_t2)),
                "open_direct_handovers": open_direct_n,
                "breakout_handovers": breakout_n,
                "untrig_cond_handovers": untrig_n,
                "stress": stress,
                "details": details,
            }
        out[nm] = ep_res
    return out


def audit_t9a_13_factors() -> list[dict[str, Any]]:
    """Inspect real pool fire rates and threshold crossings for T9a (13F) + T9b (14th F)."""
    d34 = pickle.load(open(W2A_34, "rb"))["df_all"]
    sc34_base = (d34["base_sc"] - d34["f_T17_to_out"] - d34["f_U01_pos20"]) + np.where(d34["pos20_d0"] <= 0.50, 5.0, 0.0)
    hv = pickle.load(open(W2C_SH, "rb"))
    hv_ok = hv[hv["sim_ok"].astype(bool)].copy()
    veto0 = (
        (hv_ok["op2"] > 0.045) | (hv_ok["op2"] < -0.065) | hv_ok["s_reg"].fillna(False).astype(bool)
        | hv_ok["tox"].fillna(False).astype(bool) | (hv_ok["ex_reg5"].fillna(0) >= 2)
        | (hv_ok["lh1"].fillna(0) >= 3) | hv_ok["us_drop_veto"].fillna(False).astype(bool)
        | hv_ok["early_launch_veto"].fillna(False).astype(bool) | (hv_ok["d1_to"].fillna(0.0) > 35.0)
        | hv_ok["zdjk_active"].fillna(False).astype(bool) | (hv_ok["reg_letter_10d"].fillna(0) > 0)
        | (hv_ok["space_10d100_t1"].fillna(100.0) <= 0.0) | (hv_ok["space_30d200_t1"].fillna(200.0) <= 18.0)
    )
    nv = hv_ok[~veto0]

    def _s34_stat(col: str) -> tuple[int, int]:
        nz = int((d34[col] != 0).sum())
        sc_no = sc34_base - d34[col]
        cr = int(((sc34_base < 90.0) & (sc_no >= 90.0)).sum())
        return nz, cr

    t15_nz, t15_cr = _s34_stat("f_T15_peers_nuke")
    t18_nz, t18_cr = _s34_stat("f_T18_csi_drop")
    t21_nz, t21_cr = _s34_stat("f_T21_lh3")
    sw_prom = int(((nv["base_v51"] >= 88) & (nv["base_v51"] < 96) & nv["in_pion_sweet"].fillna(False)).sum())

    return [
        {"strat": "s_1to2", "factor": "f_sp_nbad", "pts": "-35", "pool_nz": 0, "cross_thr": 0, "verdict": "真可删(生产已删)", "reason": "上游pass_ac已硬剔notice_bad，不可达死代码"},
        {"strat": "s_1to2", "factor": "f_bon_tp_ir", "pts": "+5", "pool_nz": 0, "cross_thr": 0, "verdict": "真可删(生产已删)", "reason": "正向加分且5年零差异，非风控保险丝"},
        {"strat": "s_3to4", "factor": "f_T15_peers_nuke", "pts": "-10", "pool_nz": t15_nz, "cross_thr": t15_cr, "verdict": "慎删(保留作风控保险丝)", "reason": "同题材队友核按钮(均开<-1.5%)扣10分；396池实触发4次并拦过2次90分线"},
        {"strat": "s_3to4", "factor": "f_T18_csi_drop", "pts": "-8", "pool_nz": t18_nz, "cross_thr": t18_cr, "verdict": "慎删(保留作风控保险丝)", "reason": "沪深300昨跌>=2%或5日<=-3%扣8分；396池实触发29次并拦过6次90分线"},
        {"strat": "s_3to4", "factor": "f_T21_lh3", "pts": "-5", "pool_nz": t21_nz, "cross_thr": t21_cr, "verdict": "慎删(保留作风控保险丝)", "reason": "拉萨扎堆>=3家扣5分；396池实触发10次并拦过2次90分线"},
        {"strat": "s_high", "factor": "f_qu1", "pts": "+4", "pool_nz": int((nv["f_qu1"] != 0).sum()), "cross_thr": 0, "verdict": "真可删", "reason": "量化+拉萨<=1正向加分，5年零改单，非下跌保险丝"},
        {"strat": "s_high", "factor": "f_lh_heavy", "pts": "-10", "pool_nz": int((nv["f_lh_heavy"] != 0).sum()), "cross_thr": 0, "verdict": "慎删(保留作风控保险丝)", "reason": "首阴拉萨买额>=20%重度散户接盘扣10分；与硬门lh1>=3不完全重合(1-2家大额拉萨)"},
        {"strat": "s_high", "factor": "f_day_surf", "pts": "-6", "pool_nz": int((nv["f_day_surf"] != 0).sum()), "cross_thr": 0, "verdict": "慎删(保留作风控保险丝)", "reason": "首阴前一日游游资买入扣6分，无硬门兜底，属典型防砸盘保险丝"},
        {"strat": "s_high", "factor": "sweet_bonus", "pts": "+6(升S)", "pool_nz": sw_prom, "cross_thr": sw_prom, "verdict": "慎删(W2A漏测全仓S档)", "reason": "决定原分88-95甜区票能否升S>=96压制09:25直买；实触发3次且W2A Step3未接入全仓检验"},
        {"strat": "s_high", "factor": "f_kpl_theme", "pts": "+3/-5", "pool_nz": int((nv["f_kpl_theme"] != 0).sum()), "cross_thr": 1, "verdict": "真可删", "reason": "老股新旧题材打分噪声，删后单腿增厚+8.05%，全仓M2净增M3零改单"},
        {"strat": "s_high", "factor": "f_top_locked", "pts": "+5", "pool_nz": int((nv["f_top_locked"] != 0).sum()), "cross_thr": 1, "verdict": "真可删", "reason": "格局锁仓正向加分，删后甩掉M2拖累单且非下跌防线"},
        {"strat": "s_20cm_l2_inst", "factor": "A_bounce", "pts": "+w", "pool_nz": 0, "cross_thr": 0, "verdict": "真可删", "reason": "美股科技反抽正向加分，5年零影响，且保留了A_bear熊市防线"},
        {"strat": "s_20cm_l1_lowopen", "factor": "KPL_spb", "pts": "-4", "pool_nz": 0, "cross_thr": 1, "verdict": "真可删", "reason": "单腿增厚+14.4%、全仓零改动，KPL_flk/mon已覆盖题材退潮"},
        {"strat": "s_high(T9b第14项)", "factor": "f_n_zt", "pts": "+10/-10", "pool_nz": int((nv["f_n_zt"] != 0).sum()), "cross_thr": 3, "verdict": "严禁删(T9b已证伪)", "reason": "全市场涨停过热计数，删后在2026-09-28漏出空档踩雷澳弘电子-16.61%"},
    ]


def _max_consec_loss(arr: np.ndarray) -> int:
    c = m = 0
    for x in arr:
        if x < 0:
            c += 1
            if c > m:
                m = c
        else:
            c = 0
    return m


def audit_arch_realistic_2y(mc: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute realistic 2Y live metrics (M3: 2025-02-13..2026-12-03, ~1.81y) without 5Y compounding fantasy."""
    arch_df = pd.read_csv(W4D_ARCH).set_index("arch_id")
    targets = [
        ("Arch0_S5_Base", "现役S5.0纯单仓(基线)"),
        ("Arch1a_S5_T9a_L2M30", "S5.0+安全减法+L2_M30"),
        ("Arch2b_T9a_Gold_pA_BestW4", "S6单仓A2: 主仓+第2层仅控异动V3(plan_A)"),
        ("Arch3b_T9a_Dual_pA_BestW4", "S6单仓A3: 主仓+第2层控异动>Y5(plan_A)"),
        ("Arch7a_Pure_2Slot_Base", "2槽半仓基线"),
        ("Arch7d_Pure_2Slot_T9a_Gold_pA", "2槽半仓+A2控异动"),
    ]
    rows = []
    for aid, label in targets:
        d = mc["stored"][aid]
        dr3_120 = d["dr3"][120]
        cal3 = d["res3"]["cal"]
        tdf3 = d["tdf3"]
        s = pd.Series(dr3_120, index=pd.to_datetime(cal3))
        m_ret = (1.0 + s).resample("ME").prod() - 1.0
        rets120 = (1.0 + tdf3["net_ret"].to_numpy(float)) * (0.988 / 0.992) - 1.0
        ex1_avg = float(np.sort(rets120)[:-1].mean() * 100.0) if len(rets120) > 1 else 0.0
        ex3_avg = float(np.sort(rets120)[:-3].mean() * 100.0) if len(rets120) > 3 else 0.0
        ar = arch_df.loc[aid]
        rows.append({
            "arch_id": aid, "label": label,
            "m3_n": int(len(tdf3)), "m3_wr120_pct": round(float((rets120 > 0).mean() * 100.0), 1),
            "m3_avg120_pct": round(float(rets120.mean() * 100.0), 2),
            "m3_ex1_avg120_pct": round(ex1_avg, 2), "m3_ex3_avg120_pct": round(ex3_avg, 2),
            "m3_med120_pct": round(float(np.median(rets120) * 100.0), 2),
            "m3_max_cl": _max_consec_loss(rets120),
            "m3_mo_wr": f"{int((m_ret > 0).sum())}/{len(m_ret)}({(m_ret > 0).mean()*100:.1f}%)",
            "m3_worst_mo_pct": round(float(m_ret.min() * 100.0), 2),
            "m3_worst_mo_dt": m_ret.idxmin().strftime("%Y-%m"),
            "m3_med_mo_pct": round(float(m_ret.median() * 100.0), 2),
            "m3_mdd120_pct": float(ar["M3_mdd120%"]),
            "m2_damage_pct": round((float(ar["M2_120x"]) / float(arch_df.loc["Arch1a_S5_T9a_L2M30", "M2_120x"]) - 1.0) * 100.0, 2),
            "m3_casc_n": int(ar["M3_casc_n"]),
            "m3_120x": round(float(ar["M3_120x"]), 1), "m3_150x": round(float(ar["M3_150x"]), 1),
            "m3_200x": round(float(ar["M3_200x"]), 1), "m3_rand150_p10": round(float(ar["M3_rand150_p10"]), 1),
        })
    return rows


def build_feasibility_csv(arch_rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Build 17-strategy + 6 S6-architecture live QMT feasibility & V3.0 disposition matrix."""
    live4 = pd.read_csv(W4D_LIVE4).set_index("strategy_id")
    sub_meta = {}
    for sid, rel in (
        ("AbnCombo_V3", "track2_abn_m5b/abn_combo/summary.json"),
        ("Y5_V3", "track1_y4a_y5/y5/summary.json"),
        ("Y4a_V3", "track1_y4a_y5/y4a/summary.json"),
        ("M5b_V3", "track2_abn_m5b/m5b/summary.json"),
        ("C1_V3", "track3_20cm_4b/c1_deepdip/summary.json"),
        ("Duli20cm_V3", "track3_20cm_4b/duli20cm/summary.json"),
        ("Duli4b_V3", "track3_20cm_4b/duli4b/summary.json"),
    ):
        g = json.loads((W3_BASE / rel).read_text(encoding="utf-8")).get("gate_v3", {})
        sub_meta[sid] = (g.get("tuned_dof", ""), g.get("n_trades", ""), round(float(g.get("n_over_dof", 0.0)), 2))

    specs = [
        ("s_5ban", "MAIN_10", "KEEP_L1_MAIN", "2026年7月起有效([1.3T,2.2T))", "READY_LIVE", "fast_five_board_today.py已接入", "零改造(原生OPEN_DIRECT)", "T-1成交越界停开;近20笔胜率<55%或连亏4笔停机"),
        ("s_3to4", "MAIN_10", "KEEP_L1_MAIN", "5年常驻(2021.11起)", "READY_LIVE", "live_3to4_v40_engine.py已接入", "零改造(慎删T15/T18/T21风控保险丝)", "近25笔胜率<50%或去Top1均益<+1.0%或连亏4笔停机"),
        ("s_high", "MAIN_10", "TRIM_FACTORS", "5年常驻(2021.11起)", "READY_LIVE", "fast_high_dragon_today.py已接入", "低(仅删f_qu1/f_kpl_theme/f_top_locked;留f_lh_heavy/f_day_surf/sweet_bonus/f_n_zt)", "近25笔胜率<50%或均益转负停机"),
        ("s_2to3", "MAIN_10", "KEEP_L1_MAIN", "5年常驻(2021.11起)+S5三档", "READY_LIVE", "fast_2to3_today.py已接入", "零改造(保留f_P4_3/f_U5)", "近25笔胜率<48%或连亏4笔停机"),
        ("s_4to5", "MAIN_10", "KEEP_L1_MAIN", "5年常驻(2021.11起)", "READY_LIVE", "fast_4to5_today.py已接入", "零改造", "近20笔胜率<50%或去Top1均益转负停机"),
        ("s_1to2", "MAIN_10", "TRIM_FACTORS", "5年常驻(2021.11起)+S5 S1c", "READY_LIVE", "fast_1to2_today.py已接入(f_sp_nbad/f_bon_tp_ir生产已删)", "零改造(死因子已清理)", "近25笔胜率<55%或120bps均益<+1.0%停机"),
        ("s_fangong", "MAIN_10", "KEEP_L1_MAIN", "5年常驻(2021.11起,仅熊市)", "READY_LIVE", "fast_fangong_today.py已接入", "零改造(M3零触发无害)", "近10笔胜率<50%或均益转负停机"),
        ("s_20cm_l4_v11", "MAIN_10", "KEEP_L1_MAIN", "5年常驻(2021.11起)+S5 E02", "READY_LIVE", "fast_20cm_ranglu_today.py已接入", "零改造(保持20cm让路首顺位)", "近25笔胜率<55%或去Top1均益<+0.5%停机"),
        ("s_20cm_l2_inst", "MAIN_10", "UPGRADE_L1_MAIN", "5年常驻(2021.11起)", "NEEDS_EMITTER_10L", "fast_20cm_ranglu_today.py已接入;删A_bounce", "极低(QMT原生支持SELL_0925_CUT_BELOW,仅发射器加10行设pre_close*0.97;实为09:30成交)", "近25笔胜率<50%或120bps均益转负停机"),
        ("s_20cm_l1_lowopen", "MAIN_10", "TRIM_FACTORS", "5年常驻(低频观察,5年5笔)", "READY_LIVE", "fast_20cm_ranglu_today.py删KPL_spb", "极低(保留不换槽,半年无触发再退役)", "连续半年0笔或近10笔均益<+0.5%退役"),
        ("AbnCombo_V3", "V3_SUB_7", "PROMOTE_L2_YIELD", "2025.01起有效(>=1.3T)", "NEEDS_SCANNER_C3_20CM", "现有fast_s44_abn12仅10cm S4_Pure,缺C3_A14(含20cm)与emitter让路接线", "中(补C3_A14扫描+emitter把s_abn12加入让路集;09:30边卖边买会错失09:26预埋)", "T-1<1.3T停开;近20笔胜率<50%或连亏4笔停机"),
        ("Y5_V3", "V3_SUB_7", "KEEP_L3_SUB", "2025.01起有效(>=1.1T副仓)", "MISSING_SCANNER", "缺fast_y5_today.py(需日线+T-1连板晋级率+A14,零盘前延迟字段)", "中(新建盘前脚本;不进主仓第2层防M2-11.9%拖累与2025-10回撤放大)", "T-1<1.1T停开;近25笔胜率<42%或均益<+0.5%或MDD-20%停机"),
        ("Y4a_V3", "V3_SUB_7", "KEEP_L3_SUB", "5年常驻(2021.11起)", "MISSING_SCANNER", "缺fast_y4a_today.py(纯日线+A14,盘前100%可算)", "中(仅50万+开2号副仓后开发,严禁进第2层让路)", "近25笔胜率<45%或去Top1转负或MDD-20%停机"),
        ("M5b_V3", "V3_SUB_7", "KEEP_L3_SUB", "5年常驻(2021.11起)", "MISSING_SCANNER", "缺fast_m5b_today.py(需T-1龙虎榜游资锚5000万+A14)", "中(仅50万+开2号副仓后开发,严禁进第2层让路)", "近20笔均益转负且连亏4笔或MDD-18%停机"),
        ("C1_V3", "V3_SUB_7", "KEEP_L3_SUB", "2025.01起有效(>=1.3T且跌停>=10)", "MISSING_SCANNER", "缺fast_c1_today.py(纯日线+T-1跌停家数+A14)", "中(仅50万+副仓启用;第2层单票依赖陇神戎发已证伪)", "T-1<1.3T或跌停<10停开;连亏5笔或近20笔<-1.5%停机"),
        ("Duli20cm_V3", "V3_SUB_7", "KEEP_L3_SUB", "2026.07起有效(>=1.7T+L6b)", "READY_LIVE_SUB", "dual_core_temp_radar.py已上线(需同步V3窄开盘[-2%,+8%]与D1-3%弱切)", "低(副仓小权重<=10%,2Y去前3均益仅+0.11%,禁进主仓)", "T-1<1.7T或L6b关停开;连亏4笔或MDD-15%停机"),
        ("Duli4b_V3", "V3_SUB_7", "WATCH_ZERO_CASH", "2026.10起观察([1.3T,1.85T))", "READY_PAPER", "duli_4b_tail_scanner.py已上线(14:55尾盘扫描)", "零改造(纸盘观察,n/dof=2.0不达标,严禁真金)", "严禁实盘资金;连续2笔亏损即复核"),
    ]
    rows = []
    for sid, grp, tag, eff, qmt_st, data_gap, mod_cost, stop in specs:
        l4 = live4.loc[sid] if sid in live4.index else None
        dof, n_all, ndof = sub_meta.get(sid, ("LEGACY", int(l4["n_window"]) if l4 is not None else "", "LEGACY"))
        rows.append({
            "item_type": "STRATEGY_17", "id": sid, "group": grp, "final_tag": tag,
            "effective_period": eff, "qmt_readiness": qmt_st, "tuned_dof": dof, "n_total": n_all, "n_per_dof": ndof,
            "live25_wr120_pct": float(l4["wr_120%"]) if l4 is not None else np.nan,
            "live25_avg120_pct": float(l4["avg_120%"]) if l4 is not None else np.nan,
            "live25_ex1_120_pct": float(l4["ex1_avg_120%"]) if l4 is not None else np.nan,
            "excess_vs_raw_80pp": float(l4["excess_vs_raw_80pp"]) if l4 is not None else np.nan,
            "data_and_script_gap": data_gap, "qmt_mod_difficulty": mod_cost, "red_light_stop": stop,
        })
    for ar in arch_rows:
        aid = ar["arch_id"]
        tag = "RECOMMEND_21W_PRIMARY" if aid == "Arch2b_T9a_Gold_pA_BestW4" else (
            "OPTIONAL_HIGH_BETA_21W" if aid == "Arch3b_T9a_Dual_pA_BestW4" else (
                "CLEAN_FALLBACK_NO_L2" if aid == "Arch1a_S5_T9a_L2M30" else "REJECT_OR_BASELINE"
            )
        )
        rows.append({
            "item_type": "S6_ARCH", "id": aid, "group": "PORTFOLIO_ARCH", "final_tag": tag,
            "effective_period": "M3实盘近2年(2025.02至2026.12)", "qmt_readiness": "NEEDS_C3_YIELD_WIRE" if "Gold" in aid or "Dual" in aid else "READY_LIVE",
            "tuned_dof": "PORTFOLIO", "n_total": ar["m3_n"], "n_per_dof": ar["m3_mo_wr"],
            "live25_wr120_pct": ar["m3_wr120_pct"], "live25_avg120_pct": ar["m3_avg120_pct"],
            "live25_ex1_120_pct": ar["m3_ex1_avg120_pct"], "excess_vs_raw_80pp": ar["m3_mdd120_pct"],
            "data_and_script_gap": f"worstMo={ar['m3_worst_mo_pct']}%({ar['m3_worst_mo_dt']}), maxCL={ar['m3_max_cl']}, M2_dmg={ar['m2_damage_pct']}%",
            "qmt_mod_difficulty": f"120x={ar['m3_120x']} | 150x={ar['m3_150x']} | 200x={ar['m3_200x']} | rand150_p10={ar['m3_rand150_p10']}",
            "red_light_stop": "组合滚动20笔胜率<45%或连亏6笔或回撤触-28%停机",
        })
    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "w5b_live_qmt_feasibility.csv", index=False)
    return df


def main() -> None:
    t0 = time.time()
    qmt = audit_qmt_code()
    mc = pickle.load(open(W4D_CACHE, "rb"))
    yld = audit_yield_handover_and_slippage(mc)
    f13 = audit_t9a_13_factors()
    arch_rows = audit_arch_realistic_2y(mc)
    feas_df = build_feasibility_csv(arch_rows)

    print("=== [1] QMT CODE AUDIT ===")
    for k, v in qmt.items():
        print(f"  {k}: {v[:3] if isinstance(v, list) else v}")

    print("\n=== [2] TIER-2 YIELD HANDOVER & 09:26 PRE-BURY MISS STRESS ===")
    for nm, epd in yld.items():
        for ep, d in epd.items():
            if d["t2_total_trades"] == 0:
                continue
            print(f"  {nm} {ep}: t2_trades={d['t2_total_trades']}, yield={d['t2_yield_events']} (OPEN_DIRECT={d['open_direct_handovers']}, BREAKOUT={d['breakout_handovers']}, UNTRIG={d['untrig_cond_handovers']})")
            if d["stress"]:
                print(f"    stress: {d['stress']}")
            for x in d["details"]:
                print(f"    {x['dt']} {x['from']:8s}({x['code6']}) -> {x['to_signal']:14s} | {x['incoming_type']:16s} | {x['incoming_trade']} ({x['incoming_ret80_pct']:+.2f}%)")

    print("\n=== [3] T9a 13+1 FACTORS FUSE AUDIT ===")
    for r in f13:
        print(f"  {r['strat']:17s} {r['factor']:18s} pts={r['pts']:7s} nz={r['pool_nz']:2d} cr={r['cross_thr']:2d} -> {r['verdict']}")

    print("\n=== [4] REALISTIC 2Y ARCH METRICS ===")
    for r in arch_rows:
        print(f"  {r['arch_id']:30s} n={r['m3_n']:3d} wr={r['m3_wr120_pct']:4.1f}% avg={r['m3_avg120_pct']:+5.2f}% ex1={r['m3_ex1_avg120_pct']:+5.2f}% ex3={r['m3_ex3_avg120_pct']:+5.2f}% maxCL={r['m3_max_cl']} mo={r['m3_mo_wr']} worstMo={r['m3_worst_mo_pct']:+6.2f}% mdd={r['m3_mdd120_pct']}% M2_dmg={r['m2_damage_pct']:+6.2f}% p10={r['m3_rand150_p10']}")

    print(f"\n[w5b_pragmatic_qmt_audit DONE in {time.time()-t0:.1f}s] csv_rows={len(feas_df)}")


if __name__ == "__main__":
    main()
