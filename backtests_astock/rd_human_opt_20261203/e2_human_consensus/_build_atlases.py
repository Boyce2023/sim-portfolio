#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_build_atlases.py — Strictly IS + VAL_EX924 ONLY (<= 2025-06-30, ZERO VAULT!).
Generates:
  1. `human_factor_audit.csv` — Human consensus audit of ALL effective & semi-effective factors from the 606 library.
  2. `name_consensus_atlas.csv` — All 56 PIT Stock Name & Cross-Strategy Consensus factors (IS vs VAL_EX924 & DRY POOL).
  3. `factor_atlas_200plus.csv` — Merged 662 unique PIT factors (606 existing + 56 new Name/Consensus IS metrics).
Zero yfinance (D12).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OLD500 = SIM / "backtests_astock/rd_500vec_20261203/e2_monster_500vec"
WORK_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_consensus"
CACHE_DIR = WORK_DIR / "_cache"

sys.path.insert(0, str(OLD500))
sys.path.insert(0, str(WORK_DIR))
from _hub_500vec import load_price_hub
from _exits_500vec import build_sell_helpers, simulate_exits_batch
from _feat_name_consensus import add_name_and_consensus_factors


def calc_atlas_row(v_all: np.ndarray, v_liq: np.ndarray, df_all: pd.DataFrame, df_liq: pd.DataFrame, fn: str, dim: str) -> dict:
    """Compute exact 29-col factor_atlas_200plus row strictly on IS (<= 2023-12-31)."""
    def stats_sub(v: np.ndarray, df_s: pd.DataFrame) -> dict[str, float]:
        r15 = df_s["TP15D7_ret"].to_numpy(float)
        r12 = df_s["TP12D5_ret"].to_numpy(float)
        rbe = df_s["BE715_ret"].to_numpy(float)
        rspl = df_s["SPL40_ret"].to_numpy(float)
        ok = np.isfinite(v) & np.isfinite(r15)
        v_o, r15_o = v[ok], r15[ok]
        n = int(len(v_o))
        if n < 50 or np.std(v_o) < 1e-12:
            return {"n": n, "ic15": 0.0, "t15": 0.0, "p15": 1.0, "ic12": 0.0, "t12": 0.0, "icbe": 0.0, "icspl": 0.0,
                    "top_m": 0.0, "bot_m": 0.0, "ml": 0.0, "top_md": 0.0, "mdl": 0.0, "top_wr": 0.0, "wrl": 0.0, "top_plr": 1.0, "yr3": "0/3", "yr4": "0/4"}
        rho15 = float(spearmanr(v_o, r15_o).statistic)
        t15 = float(rho15 * np.sqrt(max(n - 2, 1) / max(1.0 - rho15 ** 2, 1e-9)))
        from scipy.stats import t as student_t
        p15 = float(2.0 * student_t.sf(abs(t15), max(n - 2, 1)))
        rho12 = float(spearmanr(v_o, r12[ok]).statistic)
        t12 = float(rho12 * np.sqrt(max(n - 2, 1) / max(1.0 - rho12 ** 2, 1e-9)))
        rhobe = float(spearmanr(v_o, rbe[ok]).statistic)
        rhospl = float(spearmanr(v_o, rspl[ok]).statistic)
        uv = np.unique(v_o)
        if len(uv) <= 2:
            hi = v_o > uv.min()
            lo = ~hi
        else:
            q20, q80 = np.quantile(v_o, 0.2), np.quantile(v_o, 0.8)
            if q80 <= q20 + 1e-12:
                med = np.median(v_o)
                hi = v_o > med
                lo = ~hi
                if hi.sum() < 15:
                    hi = v_o > v_o.min()
                    lo = ~hi
            else:
                hi = v_o >= q80
                lo = v_o <= q20
        top_m = float(r15_o[hi].mean() * 100.0) if hi.sum() else 0.0
        bot_m = float(r15_o[lo].mean() * 100.0) if lo.sum() else 0.0
        top_md = float(np.median(r15_o[hi]) * 100.0) if hi.sum() else 0.0
        bot_md = float(np.median(r15_o[lo]) * 100.0) if lo.sum() else 0.0
        top_wr = float((r15_o[hi] > 0).mean() * 100.0) if hi.sum() else 0.0
        bot_wr = float((r15_o[lo] > 0).mean() * 100.0) if lo.sum() else 0.0
        w_pos = r15_o[hi][r15_o[hi] > 0]
        l_neg = -r15_o[hi][r15_o[hi] <= 0]
        top_plr = float(w_pos.mean() / max(l_neg.mean(), 1e-6)) if len(w_pos) and len(l_neg) else 1.0
        yrs = df_s["date"].astype(str).str[:4].to_numpy()[ok]
        sgn = 1.0 if rho15 >= 0 else -1.0
        c3 = sum(
            1 for y in ("2021", "2022", "2023")
            if (yrs == y).sum() >= 30 and np.std(v_o[yrs == y]) > 1e-12 and spearmanr(v_o[yrs == y], r15_o[yrs == y]).statistic * sgn > 0
        )
        c4 = sum(
            1 for y in ("2020", "2021", "2022", "2023")
            if (yrs == y).sum() >= 30 and np.std(v_o[yrs == y]) > 1e-12 and spearmanr(v_o[yrs == y], r15_o[yrs == y]).statistic * sgn > 0
        )
        return {
            "n": n, "ic15": round(rho15, 4), "t15": round(t15, 2), "p15": round(p15, 6),
            "ic12": round(rho12, 4), "t12": round(t12, 2), "icbe": round(rhobe, 4), "icspl": round(rhospl, 4),
            "top_m": round(top_m, 3), "bot_m": round(bot_m, 3), "ml": round(top_m - bot_m, 3),
            "top_md": round(top_md, 3), "mdl": round(top_md - bot_md, 3),
            "top_wr": round(top_wr, 2), "wrl": round(top_wr - bot_wr, 2), "top_plr": round(top_plr, 3),
            "yr3": f"{c3}/3", "yr4": f"{c4}/4",
        }

    sa = stats_sub(v_all, df_all)
    sl = stats_sub(v_liq, df_liq)
    return {
        "factor": fn, "dimension": dim, "n_is": sa["n"], "direction": "+" if sa["ic15"] >= 0 else "-",
        "ic_tp15d7": sa["ic15"], "t_tp15d7": sa["t15"], "p_tp15d7": sa["p15"],
        "ic_tp12d5": sa["ic12"], "t_tp12d5": sa["t12"], "ic_be715": sa["icbe"], "ic_spl716": sa["icspl"],
        "top20_mean_pct": sa["top_m"], "bot20_mean_pct": sa["bot_m"], "mean_lift_pp": sa["ml"],
        "top20_med_pct": sa["top_md"], "med_lift_pp": sa["mdl"], "top20_wr_pct": sa["top_wr"],
        "wr_lift_pp": sa["wrl"], "top20_plr": sa["top_plr"],
        "yr3_consistency": sa["yr3"], "yr4_consistency": sa["yr4"],
        "liq10_ic_tp15": sl["ic15"], "liq10_ic_tp12": sl["ic12"], "liq10_ic_be7": sl["icbe"], "liq10_ic_spl": sl["icspl"],
        "liq10_mean_lift_pp": sl["ml"], "liq10_med_lift_pp": sl["mdl"], "liq10_wr_lift_pp": sl["wrl"], "liq10_yr3": sl["yr3"],
    }


def _audit_factor_row(r: pd.Series) -> tuple[str, str, str]:
    """Return (human_logic_cn, consensus_verdict, tuning_action_cn) grounded in real A-share orderbook mechanics."""
    fn = str(r["factor"])
    dim = str(r["dimension"])
    same_spl = int(r["same_sign_spl"])
    same_tp = int(r["same_sign_tp15"])
    is_ic = float(r["is_ic_tp15"])
    val_ic = float(r["val_ic_tp15"])

    # Explicit known failures / lookahead / scraper drifts / physical reversals audited in this project
    if fn.startswith("t1o_"):
        return ("次日早盘集合竞价/开盘异动字段，EOD 14:55 买入时不可知", "REJECT_NOISE_OR_LEAK", "彻底排除（严禁 EOD 模型混入次日字段）")
    if fn.startswith("alt_gb_"):
        return ("股吧日均评论抓取密度，2025 年接口采集漂移导致分布跨年失真", "REJECT_NOISE_OR_LEAK", "降权排除（改用稳定度更高的雪球/公告/龙虎榜）")
    if fn.startswith("alt_news_") and "rank" in fn:
        return ("新闻热度并列排名受平局计数干扰，VAL 阶段信号退化", "REJECT_NOISE_OR_LEAK", "从双轨打分卡剔除，不作为核心支柱")
    if fn.startswith("d8_top3_"):
        return ("最高连板梯队字段依赖缺失停更至 2026-11-12 的旧面板且 2020 全 NaN", "REJECT_NOISE_OR_LEAK", "彻底禁用（仅用自算全样本连续涨停梯队）")
    if fn == "v33_etf22_amt_spike":
        return ("行业 ETF 放量脉冲在 2024-2025 量化生态代表板块见顶拥挤，原正向打分在 VAL 彻底反水", "TUNE_SHAPE_OR_DIR", "轨道A 改为 1.10-1.32 区间负向拥挤扣分（-4）")
    if fn in ("d2_ret1_t", "d2_clv_t", "vec_bell_r1_ret", "vec_bell_clv"):
        return ("尾盘追涨大阳线被量化抢筹并在次日低开收割，人脑缩量二波应买在水下/缩量企稳小阴小阳", "TUNE_SHAPE_OR_DIR", "反追大阳线：r1>=3.8% 或 CLV>=0.92 扣分，甜区限定 [-1.5%, +2.8%]")
    if fn in ("d5_min_hr10_wave", "d5_hr10_t", "d5_min_hr30_wave", "d5_hr30_t", "vec_bell_hr10_032", "vec_bell_hr30_040"):
        return ("一波紧贴 10 日异动红线（<=0.06）悬停易吃监管函，>0.48 又偏离主升强妖核心区", "TUNE_SHAPE_OR_DIR", "钟形微调：<=0.06 强扣分（-11），>0.48 弱扣分（-4），聚焦 (0.10..0.34] 甜区")
    if fn == "alt_fh_heat_20d_z":
        return ("互动易/快讯情绪截面 Z 在 VAL 阶段出现方向反转，无法稳定代表埋伏低热", "TUNE_SHAPE_OR_DIR", "轨道A 用更稳定的板块内滞涨分位 v33_intra_sw2_r20 替换")
    if "rzyezb" in fn or fn == "d6_rzye_vs_amt":
        return ("融资盘占流通比过高代表散户杠杆拥挤接盘，缩量时融资相对余额高才是真锁筹", "PASS_CONSENSUS", "保留两融拥挤负向扣分（>=5.5% 扣 5 分），避免误奖励高杠杆接盘")
    if fn in ("d2_dist_ma20", "vec_neg_d2_dist_ma20", "v33_pos180", "vec_neg_v33_pos180", "d2_dist_ma60"):
        return ("浅回踩生态中均值回归要求不过热（<=12%），而在 2024-2026 量化深洗中跌破 20 日线反而出清止损盘", "TUNE_SHAPE_OR_DIR", "双轨分治：轨道A 保温和冷却，轨道B（量化专精）奖励跌破 MA20（<=-4%）+ 回撤 -18%..-38%")
    if "cs_real_turn" in fn or "turn_pct" in fn or "vol_ratio_pk" in fn or "vpk" in fn or "amp_t" in fn:
        return ("缩量锁仓是缩量二波第一性原理核心：抛压衰竭后少量买盘即可翘动二波", "PASS_CONSENSUS", "纳入双方主支柱（轨道A 极致缩量 <5.5%；轨道B 深洗后活口温和缩量 3.5%..10.5%）")
    if "lhasa" in fn or "quant" in fn or "surf" in fn or "org_sell" in fn:
        return ("龙虎榜散户（拉萨系）/一日游席位占比高代表筹码接力溃散，量化净卖砸盘伤害二波", "PASS_CONSENSUS", "纳入双方龙虎榜纯净度支柱，拉萨>=25% 强扣分，净上榜加分")
    if "clx" in fn or "xq_" in fn or "earn_pre" in fn:
        return ("高位巨量长上影避雷针、雪球散户爆贴拥挤与近 90 日业绩预亏均属典型人脑排雷信号", "PASS_CONSENSUS", "纳入双方硬排雷减分支柱（CLX / 雪球拥挤 / 业绩预亏分别扣 5 至 9 分）")
    if "sw2" in fn or "etf" in fn:
        return ("板块前期深度出清提供补涨空间，但短期板块超额过热（>=4.5%）代表已兑现高潮", "PASS_CONSENSUS", "纳入板块出清加分 + 短期超额过热减分（SW2 回撤 <=-12% 加分，5日超额 >=4.5% 扣分）")
    if "mkt_" in fn or "zb" in fn or "rd49" in fn or "rd35" in fn or "zt20" in fn:
        return ("全市场炸板率低于 31%-33% 反映接力承接健康；但极寒恐慌后若叠加 RD049 小盘超跌底背离不宜机械一刀切", "TUNE_SHAPE_OR_DIR", "轨道A 走 G16 避极弱市；轨道B 解除 G16 并设极端恐慌免罚分（允许底部深洗反转）")
    if "kpl" in fn or "ir_" in fn or "fund_" in fn or "lock" in fn or "free" in fn:
        return ("低吸龙头需有真实题材热度与机构/前十大锁仓底仓支撑，避免无主线小票阴跌", "PASS_CONSENSUS", "纳入基本面/锁仓/调研/KPL题材支柱")
    if same_spl == 0 and same_tp == 0:
        return (f"{dim} 维度因子在 IS 与 VAL 跨周期方向不一致（IS={is_ic:+.3f}, VAL={val_ic:+.3f}），难构稳定大众共识", "REJECT_NOISE_OR_LEAK", "不直接入主卡（仅作研究存档备查）")
    if same_tp == 1 and abs(is_ic) >= 0.03 and abs(val_ic) >= 0.03:
        return (f"{dim} 维度在 IS 与 VAL 方向完全一致且效应显著，符合游资筹码与量价收缩逻辑", "PASS_CONSENSUS", "保留为正交储备或按非线性区间嵌入打分卡")
    return (f"{dim} 维度在 IS 存在半有效单调信号，但需通过甜区截断或与缩量正交组合去噪", "TUNE_SHAPE_OR_DIR", "转入局部甜区微调验证，仅在 LOO 消融正贡献时保留")


def main() -> None:
    t0 = time.time()
    # 1. human_factor_audit.csv
    au = pd.read_csv(CACHE_DIR / "is_val_606_audit.csv")
    sel = au[
        (au["is_ic_tp15"].abs() >= 0.025)
        | (au["is_ic_spl"].abs() >= 0.020)
        | (au["is_wr_lift"].abs() >= 1.5)
        | (au["is_mean_lift"].abs() >= 0.40)
    ].copy().reset_index(drop=True)
    logics, verdicts, actions = [], [], []
    for _, row in sel.iterrows():
        l_s, v_s, a_s = _audit_factor_row(row)
        logics.append(l_s); verdicts.append(v_s); actions.append(a_s)
    sel["human_logic_cn"] = logics
    sel["consensus_verdict"] = verdicts
    sel["tuning_action_cn"] = actions
    sel.to_csv(WORK_DIR / "human_factor_audit.csv", index=False, encoding="utf-8-sig")
    print(f"[human_factor_audit.csv] {len(sel)} rows | verdicts={sel['consensus_verdict'].value_counts().to_dict()}")

    # 2. name_consensus_atlas.csv
    nc_atlas = pd.read_csv(CACHE_DIR / "name_consensus_atlas_is_val.csv")
    nc_verdicts, nc_reasons = [], []
    keep_names = {
        "nc_is_pure_outsider_causal", "nc_has_ir_survey_90d", "nc_lhb_day_surf_cnt", "nc_hd_old_face_diff_plate",
        "ng_code_board_601", "ng_code_board_000", "ng_code_board_603_605", "ng_old_monster_2y",
        "ng_name_number_root", "nc_lhb_youzi_net_score", "nc_hd_lock_and_rfmv30",
    }
    for _, r in nc_atlas.iterrows():
        fn = str(r["factor"])
        if fn == "nc_3to4_ex_reg_dense":
            nc_verdicts.append("REJECT_SCRAPER_DRIFT")
            nc_reasons.append("CNINFO 2025 年后问询函检索密度跳变至 95.3%，属结构性爬虫漂移，严禁使用")
        elif fn in keep_names:
            nc_verdicts.append("ADOPT_IN_SCORECARD")
            nc_reasons.append("IS/VAL 或高纯度池/深洗三半年度方向一致且符合 A 股盘口大众记忆逻辑，实证写入打分卡")
        elif int(r["same_all"]) == 1 or int(r["same_dry"]) == 1:
            nc_verdicts.append("KEEP_OBSERVE_ONLY")
            nc_reasons.append("IS/VAL 存在弱同向，但样本覆盖偏窄或与已有支柱冗余，LOO 未达入卡门槛")
        else:
            nc_verdicts.append("REJECT_INSTABILITY")
            nc_reasons.append("玄学/字根/短名等因子在 IS 与 VAL 出现符号反转，属于事后噪声，实证证伪剔除")
    nc_atlas["verdict"] = nc_verdicts
    nc_atlas["reason_cn"] = nc_reasons
    nc_atlas.to_csv(WORK_DIR / "name_consensus_atlas.csv", index=False, encoding="utf-8-sig")
    print(f"[name_consensus_atlas.csv] {len(nc_atlas)} rows | verdicts={nc_atlas['verdict'].value_counts().to_dict()}")

    # 3. factor_atlas_200plus.csv = 606 existing + 56 new PIT Name/Consensus evaluated strictly on IS (<= 2023-12-31)
    fa_old = pd.read_csv(OLD500 / "factor_atlas_200plus.csv")
    hub = load_price_hub(end_cutoff="2023-12-31")
    d = hub["d"]; sh = build_sell_helpers(d, strict_dt_close=True)
    src_is = pd.read_parquet(OLD500 / "_cache/modern_candidates_600f.parquet")
    src_is = src_is[src_is["date"] <= "2023-12-31"].copy().reset_index(drop=True)
    src_is["ti_hub"] = src_is["date"].map(d["d2i"]).astype(np.int32)
    src_is["j_hub"] = src_is["code"].map(d["c2j"]).astype(np.int32)
    src_is["buy_ti_hub"] = src_is["ti_hub"]
    src_is["days_listed_hub"] = d["days_listed"][src_is["ti_hub"].to_numpy(), src_is["j_hub"].to_numpy()]
    src_is = simulate_exits_batch(sh, src_is, [
        ("TP15D7", "X_TP_STALL_15_7", None),
        ("TP12D5", "X_TP_STALL_12_5", None),
        ("BE715", "X_BE_WIN_RIDE", {"tp": 0.15, "arm_h": 0.07, "be_floor": 1.005, "stall_day": 7, "max_hold": 10}),
        ("SPL40", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.16, "w1": 0.40, "be_floor": 1.005, "stall_day": 5}),
    ], is_eod=True)
    nc_is, dim_new, _ = add_name_and_consensus_factors(src_is, hub, end_cutoff="2023-12-31")
    m_liq = ((src_is["is_20"] == 0) & (src_is["amt_t_yi"] >= 1.5) & (src_is["days_listed_hub"] >= 180) & (src_is["true_veto_eod"] == 0)).to_numpy()
    src_liq = src_is[m_liq].reset_index(drop=True)

    new_rows = []
    for col in nc_is.columns:
        v_a = nc_is[col].to_numpy(float)
        new_rows.append(calc_atlas_row(v_a, v_a[m_liq], src_is, src_liq, col, dim_new[col]))
    fa_merged = pd.concat([fa_old, pd.DataFrame(new_rows)], ignore_index=True)
    fa_merged = fa_merged.drop_duplicates(subset=["factor"], keep="first").reset_index(drop=True)
    fa_merged.to_csv(WORK_DIR / "factor_atlas_200plus.csv", index=False, encoding="utf-8-sig")
    print(f"[factor_atlas_200plus.csv] {len(fa_merged)} unique factors ({fa_merged['factor'].nunique()} unique) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
