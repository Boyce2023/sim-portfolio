#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5_final_checks_and_side_by_side.py — Deep check of REV_ACCEL_YOY / BIZ_PURE / CSRC_EX60 + Track A vs B side-by-side table."""
from __future__ import annotations

import os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"

OUT = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
TPOOL_PKL = SIM / "backtests_astock/rd_task1_mainwave_nearmiss_20261222/_cache/t1_tagged_pools.pkl"
W2_DIR = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system"
sys.path.insert(0, str(OUT))
sys.path.insert(0, str(W2_DIR))
from _eval_helpers import WINDOWS, build_s62_ctx, d15_stats, hs300_trade_excess, load_all_ssot_trades, load_s62_ssot, run_s62_5y  # noqa: E402
from _w2_common import STRAT_SCALE  # noqa: E402
from _s62_ssot_lib import p3  # noqa: E402
from _nm_s62_sim import run_shadow_1slot  # noqa: E402


def _attach(df: pd.DataFrame, pit: pd.DataFrame, pa: dict) -> pd.DataFrame:
    d = df.copy()
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    bd, sd = d["buy_date"].astype(str).str[:10], d["sig_date"].astype(str).str[:10]
    p_prev = bd.map(lambda x: str(pa.get(x, x))[:10])
    d["pit_date"] = np.where(sd < bd, sd, p_prev)
    pcols = [c for c in pit.columns if c not in ("src", "buy_date", "sig_date")]
    return d.merge(pit[pcols], on=["code6", "pit_date"], how="left")


def _strat_fe(df: pd.DataFrame, mk: pd.Series) -> tuple[float, float]:
    d = df.copy()
    d["f"] = mk.reindex(d.index).fillna(False).astype(int)
    d["r"] = d["net_ret_120"].astype(float)
    rdm = d["r"] - d.groupby("strategy")["r"].transform("mean")
    fdm = d["f"] - d.groupby("strategy")["f"].transform("mean")
    den = float((fdm ** 2).sum())
    if den < 1e-6: return (np.nan, np.nan)
    b = float((fdm * rdm).sum() / den)
    res = rdm - b * fdm
    se = float(np.sqrt((res ** 2).sum() / max(1, len(d) - d["strategy"].nunique() - 1) / den))
    return (round(b * 100, 2), round(b / se, 2) if se > 1e-9 else np.nan)


def main() -> None:
    t0 = time.time()
    pkg = load_s62_ssot(verify_sha=True)
    ctx = build_s62_ctx(pkg)
    pa = pkg["prev_all"]
    pit = pd.read_parquet(OUT / "pit_features_keyed.parquet")
    pit["code6"] = pit["code6"].astype(str).str.zfill(6)
    pit["pit_date"] = pit["pit_date"].astype(str).str[:10]

    tr = _attach(load_all_ssot_trades(pkg), pit, pa)
    trig = tr[~tr["is_untrig"].fillna(False).astype(bool)].copy().reset_index(drop=True)

    # 1. Exact perturbation on REV_ACCEL_YOY + BIZ_TOP1 + CSRC_EX60 + IS_LOSS (FE + 3-win)
    print("=== 1. PERTURBATION OF 3-WINDOW CONSISTENT STRICT-PIT TRAITS ===")
    ptests = [
        ("rev_accel_yoy>0", trig["pit_rev_accel_yoy"] > 0),
        ("rev_accel_yoy>10", trig["pit_rev_accel_yoy"] > 10),
        ("rev_accel_yoy>20", trig["pit_rev_accel_yoy"] > 20),
        ("rev_accel_yoy>30", trig["pit_rev_accel_yoy"] > 30),
        ("rev_accel_yoy<-10", trig["pit_rev_accel_yoy"] < -10),
        ("biz_top1>=0.7", trig["pit_biz_top1_pct"] >= 0.7),
        ("biz_top1>=0.8", trig["pit_biz_top1_pct"] >= 0.8),
        ("biz_top1>=0.9", trig["pit_biz_top1_pct"] >= 0.9),
        ("biz_top1<0.5", trig["pit_biz_top1_pct"] < 0.5),
        ("csrc_ex60<0.1", trig["pit_csrc_excorr_60d"] < 0.1),
        ("csrc_ex60<0.2", trig["pit_csrc_excorr_60d"] < 0.2),
        ("csrc_ex60>=0.4", trig["pit_csrc_excorr_60d"] >= 0.4),
        ("csrc_ex20>=0.4", trig["pit_csrc_excorr_20d"] >= 0.4),
        ("csrc_ex120>=0.4", trig["pit_csrc_excorr_120d"] >= 0.4),
        ("COMBO_REV10_BIZ05_CSRC01", (trig["pit_rev_accel_yoy"] > 10) & (trig["pit_biz_top1_pct"] >= 0.5) & (trig["pit_csrc_excorr_60d"].fillna(1) >= 0.1)),
        ("COMBO_BAD_BIZlt05_OR_CSRC01", (trig["pit_biz_top1_pct"] < 0.5) | (trig["pit_csrc_excorr_60d"] < 0.1)),
        ("is_loss_diag", trig["pit_is_loss"] == 1),
    ]
    p_rows = []
    for nm, mk in ptests:
        b_all, t_all = _strat_fe(trig, mk)
        ws = {}
        for wn, lo, hi in WINDOWS[:3]:
            sw = trig[(trig["buy_date"] >= lo) & (trig["buy_date"] <= hi)]
            ws[wn] = _strat_fe(sw, mk.reindex(sw.index).fillna(False))[0]
        sa = d15_stats(trig[mk], "net_ret_120")
        p_rows.append({"trait": nm, "n": sa["n"], "wr%": sa["wr%"], "mean%": sa["mean%"], "ew%": sa["ew_day%"], "fe_ALL": b_all, "fe_t": t_all, "fe_Dev1": ws["Dev1_21_24"], "fe_Dev2": ws["Dev2_25"], "fe_OOS": ws["OOS_26"]})
    pdf = pd.DataFrame(p_rows)
    pdf.to_csv(OUT / "step5_pit_survivor_perturbation.csv", index=False)
    print(pdf.to_string(index=False))

    # 2. Per-strategy breakdown of REV_ACCEL_YOY>10 and BIZ_TOP1<0.5 and CSRC_EX60<0.1 (ALL 14!)
    print("\n=== 2. ALL 14 STRATEGIES: REV_ACCEL_YOY>10 | BIZ<0.5 | CSRC<0.1 | LOSS ===")
    s_rows = []
    for s in sorted(trig["strategy"].unique()):
        sd = trig[trig["strategy"] == s]
        def _dm(mk):
            if mk.sum() < 2 or (~mk).sum() < 2: return f"n={int(mk.sum())}"
            return f"{(sd.loc[mk,'net_ret_120'].mean()-sd.loc[~mk,'net_ret_120'].mean())*100:+.1f}({int(mk.sum())}/{int((~mk).sum())})"
        s_rows.append({
            "strategy": s, "n": len(sd), "mean%": round(sd["net_ret_120"].mean()*100, 2),
            "rev_yoy_acc>10": _dm(sd["pit_rev_accel_yoy"] > 10),
            "biz_pure<0.5": _dm(sd["pit_biz_top1_pct"] < 0.5),
            "csrc_ex60<0.1": _dm(sd["pit_csrc_excorr_60d"] < 0.1),
            "is_loss": _dm(sd["pit_is_loss"] == 1),
        })
    sdf = pd.DataFrame(s_rows)
    sdf.to_csv(OUT / "step5_all14_survivors_diff.csv", index=False)
    print(sdf.to_string(index=False))

    # 3. S6.2 single-slot portfolio ablation for REV_ACCEL_YOY & COMBO
    v2_m, v3_m, t2_m = _attach(pkg["v2_s62"], pit, pa), _attach(pkg["v3_s62"], pit, pa), _attach(pkg["t2_m3_s62"], pit, pa)
    def _run_xprio(f2, f3, lbl):
        v2c, v3c = pkg["v2_s62"].copy(), pkg["v3_s62"].copy()
        v2c["_rkf"], v3c["_rkf"] = f2.astype(int), f3.astype(int)
        prio = {**p3.S45_PRIO, "s_duli_kayidong": 0.2}
        def rk_fn(r, dt="", m=None):
            sid, bh, sc = str(r["sid"]), int(r["buy_hhmm"]), float(r["score"])
            tier, tie = str(r.get("tier", sid)), -float(r.get("tie_amt_bps", 0.0) or 0.0)
            pv, is_w = float(prio[sid]), (1 if bool(r.get("is_wide", False)) else 0)
            grp = 0.0 if pv < 10.0 else pv
            if sid in p3.RANGLU_SIDS: mid, ph = float(p3.S45_SUB[sid]), 0
            elif sid in ("s_4to5", "s_fangong"): mid, ph = pv, 0
            else: mid, ph = pv, (0 if (bh == 925 or tier in p3.T1_S_TIERS) else 1)
            ldr = 0 if pv < 1.0 else 1
            return (is_w, grp, ldr, ph, -int(r.get("_rkf", 0)), mid, -sc, bh, tie)
        return {"variant": lbl, **run_s62_5y(v2c, v3c, pkg["t2_m3_s62"], pkg, {**ctx, "rk": rk_fn}, fee_bps=120.0)}

    a_rows = [{"variant": "00_S62_LIVE_BASE", **run_s62_5y(pkg["v2_s62"], pkg["v3_s62"], pkg["t2_m3_s62"], pkg, ctx, 120.0)}]
    for nm, fn in [
        ("Veto_REV_ACC_YOY_lt_m10", lambda a: ~(a["pit_rev_accel_yoy"] < -10)),
        ("Veto_REV_ACC_YOY_lt_m20", lambda a: ~(a["pit_rev_accel_yoy"] < -20)),
        ("Veto_REV_ACC_YOY_lt_m30", lambda a: ~(a["pit_rev_accel_yoy"] < -30)),
        ("Veto_BIZ_lt05_AND_CSRC_lt01", lambda a: ~((a["pit_biz_top1_pct"] < 0.5) & (a["pit_csrc_excorr_60d"] < 0.1))),
    ]:
        f2, f3, ft = fn(v2_m).to_numpy(bool), fn(v3_m).to_numpy(bool), fn(t2_m).to_numpy(bool)
        a_rows.append({"variant": nm, **run_s62_5y(pkg["v2_s62"].loc[f2].reset_index(drop=True), pkg["v3_s62"].loc[f3].reset_index(drop=True), pkg["t2_m3_s62"].loc[ft].reset_index(drop=True), pkg, ctx, 120.0)})
    for rnm, rfn in [
        ("XPrio_REV_ACC_YOY_gt10", lambda a: a["pit_rev_accel_yoy"].fillna(-999) > 10),
        ("XPrio_REV_ACC_YOY_gt20", lambda a: a["pit_rev_accel_yoy"].fillna(-999) > 20),
        ("XPrio_CSRC_EX60_ge04", lambda a: a["pit_csrc_excorr_60d"].fillna(-9) >= 0.4),
        ("XPrio_COMBO_REV10_BIZ05", lambda a: (a["pit_rev_accel_yoy"].fillna(-999) > 10) & (a["pit_biz_top1_pct"].fillna(0) >= 0.5)),
    ]:
        a_rows.append(_run_xprio(rfn(v2_m).to_numpy(), rfn(v3_m).to_numpy(), rnm))
    # Also test exact count of changed trades for XPrio_REV_ACC_YOY_gt10 and Veto_RFM_ge150
    adf = pd.DataFrame(a_rows)
    adf.to_csv(OUT / "step5_survivor_s62_ablation.csv", index=False)
    print("\n=== 3. SURVIVORS S6.2 ABLATION ===")
    print(adf[["variant","n_M2","wr_M2%","nav_M2","mdd_M2%","n_25","nav_25","n_26","nav_26","n_M3","nav_M3","trim2_M3","mdd_M3%"]].to_string(index=False))

    # 4. Near-miss strategy mix + REV_ACC_YOY>10 rescue check
    tp = _attach(pickle.load(open(TPOOL_PKL, "rb"))["tpool"].assign(buy_date=lambda x: x["buy_date"].astype(str).str[:10], sig_date=lambda x: x["sig_date"].astype(str).str[:10], exit_date=lambda x: x["exit_date"].astype(str).str[:10]), pit, pa)
    r3 = p3.run_s6_forward_mirror(pkg["v3_s62"], pkg["t2_m3_s62"], ctx["stk_map"], ctx["rk"], pkg["cal_m3"], pa, ctx["hs300_map"], 120.0, 30.0, "plan_A", zdjk_fn=ctx["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=ctx["mkt_amt_t"])
    busy = {d for rr in r3["tdf"].itertuples(index=False) for d in pkg["cal_m3"] if str(rr.buy_date)[:10] <= d < str(rr.exit_date)[:10]}
    scales = tp["sid"].map(STRAT_SCALE).fillna(100.0).to_numpy(float)
    near8 = (tp["score_fjoint"].to_numpy(float) < tp["thr"].to_numpy(float)) & (tp["score_fjoint"].to_numpy(float) + 0.08 * scales >= tp["thr"].to_numpy(float)) & (~tp["is_untrig"].fillna(False).to_numpy(bool)) & np.isfinite(tp["net_ret_120"].to_numpy(float))
    sub = tp.loc[near8 & (~tp["buy_date"].isin(busy)).to_numpy(bool)].copy()
    print("\n=== 4. NEARMISS EMPTY-SLOT (margin<=8%) STRATEGY MIX & SURVIVORS ===")
    print("  by sid:", sub.groupby("sid")["net_ret_120"].agg(["count", lambda x: round((x>0).mean()*100,1), lambda x: round(x.mean()*100,2)]).rename(columns={"<lambda_0>":"wr%","<lambda_1>":"mean%"}).to_string())
    for lbl, mk in [
        ("REV_ACC_YOY>10", sub["pit_rev_accel_yoy"] > 10),
        ("REV_ACC_YOY>20", sub["pit_rev_accel_yoy"] > 20),
        ("BIZ_PURE>=0.8", sub["pit_biz_top1_pct"] >= 0.8),
        ("CSRC_EX60>=0.4", sub["pit_csrc_excorr_60d"] >= 0.4),
        ("COMBO_REV10_BIZ07", (sub["pit_rev_accel_yoy"] > 10) & (sub["pit_biz_top1_pct"] >= 0.7)),
        ("COMBO_ALL3", (sub["pit_rev_accel_yoy"] > 10) & (sub["pit_biz_top1_pct"] >= 0.7) & (sub["pit_csrc_excorr_60d"] >= 0.3)),
    ]:
        sa = d15_stats(sub[mk], "net_ret_120")
        s25 = d15_stats(sub[mk & (sub["buy_date"] < "2026-01-01")], "net_ret_120")
        s26 = d15_stats(sub[mk & (sub["buy_date"] >= "2026-01-01")], "net_ret_120")
        print(f"  {lbl:20s}: ALL n={sa['n']:2d} wr={sa['wr%']}% m={sa['mean%']}% | 25 n={s25['n']:2d} m={s25['mean%']}% | 26 n={s26['n']:2d} m={s26['mean%']}%")

    # 5. Side-by-side Track A vs Track B verdict table
    sbs = pd.DataFrame([
        {"dimension": "池归属过滤 (EXCLUDED/MICRO/NOT_IN_V4 vs PIT_KPL/RFM)", "track_a_v4": "EXCL(12) 全为other_done_seg 25均值+17.9%，剔除致M3 346k→126k；NOT_IN_V4(262)剔除致M2 61k→662", "track_b_pit": "RFM<15/20/25/30 剔除全线崩盘(M2 61k→1.7k..60，M3→16.8k..4.4k)；NO_KPL_250d剔除M2→44.8k/M3→328.6k", "verdict": "NO-GO (双重否决：剔除池外/微盘严重杀收益)"},
        {"dimension": "资金风格 (游资连板 vs 白马大中军)", "track_a_v4": "游资连板 raw +5.59pp (q=0.0003) 看似神效，但Dev1 FE -3.22/Dev2 +12.42/OOS +1.40(全期FE t=0.99)", "track_b_pit": "RFM>=150 仅FE -1.72pp (t=-0.74)，剔除M3 +9.5%但M2 -5.7%/2026 -6.8%；250d KPL频次raw +4.08pp(q=0.0002)但控制策略FE后反转-1.21pp(t=-0.82)", "verdict": "HINDSIGHT ILLUSION + 策略混淆 (NO-GO做硬门禁)"},
        {"dimension": "概念超额相关性 (ex_corr_60 vs PIT_KPL/CSRC_excorr)", "track_a_v4": "V4 ex_corr>=0.65 反倒低收益(+4.31% vs 0.3-0.5 +9.40%)，控制策略FE后+0.33pp(t=0.26)无信号", "track_b_pit": "KPL_MAX60 25年反转(Dev1 -4.37/Dev2 +9.20/OOS -4.15)；CSRC_EX60<0.1 三窗均负(FE -2.56, t=-1.79)但硬剔除致M2 61k→25.7k/M3→33.1k", "verdict": "KPL为噪音/幻觉；CSRC脱钩有弱负向但硬剔除伤复利(仅观察)"},
        {"dimension": "主营业务纯度 (V4单挂/双挂 vs PIT_biz_top1_pct)", "track_a_v4": "单挂(+6.56%)略优于双挂(+3.63%, p=0.056)；CORE+DUAL FE +2.36pp但硬剔除与跨策略提权全损S6.2", "track_b_pit": "biz_top1<0.5 三窗均负(FE -2.82pp, t=-2.01: Dev1 -0.46/Dev2 -6.00/OOS -3.72)；>=0.8 三窗均正(FE +2.08pp, t=+1.85)", "verdict": "REAL_IN_PIT_SOFT (真弱正信号，但硬剔除损仓位利用率，仅适合评分/观察)"},
        {"dimension": "营收增速与加速 (f26.yoy vs PIT_YSTZ/accel_yoy)", "track_a_v4": "f26.yoy>=50%反而偏低(+4.09% vs 20-50% +7.38%)，静态截面无单调性", "track_b_pit": "绝对rev_yoy无正信号(<0% +6.75% vs >=50% +4.70%)；但同比加速度YSTZ_accel_yoy>10pp FE +2.91pp(t=2.60)三窗全正(Dev1 +3.65/Dev2 +1.94/OOS +2.87)", "verdict": "REAL_IN_PIT_SOFT (唯一t>2.5且三窗同向的真PIT基本面信号，待测评分/二槽)"},
        {"dimension": "亏损非ST与扭亏 (is_loss / turnaround)", "track_a_v4": "亏损(+7.80%)优于盈利(+5.54%)；扭亏仅+3.03%", "track_b_pit": "亏损非ST FE +2.84pp(t=2.36, q=0.030, 三窗全正)；扭亏反降(-2.32pp, t=-1.18)", "verdict": "铁律印证：严禁因亏损屏蔽非ST A股；扭亏无正向Alpha"},
        {"dimension": "边缘救回 (margin<=8% 空仓日捞票)", "track_a_v4": "CORE+DUAL空仓日73笔 WR 30.1% 均值-2.54% (影子盘0.16x)，全线毁S6.2", "track_b_pit": "所有PIT筛选(高相关/高增速/高纯度/扭亏/高机构)空仓日均值全为负(-1.15%至-6.72%)", "verdict": "NO-GO (彻底证伪用V4或基本面捞边缘票)"},
    ])
    sbs.to_csv(OUT / "side_by_side_v4_vs_pit.csv", index=False)
    print(f"[DONE Step 5] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
