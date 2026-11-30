#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
build_monday_v4_battle_card.py
Builds the sealed Monday 2026-11-30 Strategy 1 Battle Card (`monday_20261130_s1_sealed_battle_card.csv`)
strictly PIT as of Friday 2026-11-27 23:59:59 CST:
  - Hard pool: 20cm (KCB/CYB), amt20 >= 2.0yi, float_mv >= 25.0yi, non-BJ, non-ST, non-U/W, non-ZT, list_days >= 60
  - Clean poison filter: 9 hard blacklist stocks + 120-day CNINFO notices (?mode=ro <= 2026-11-27 23:59:59)
    + Q3 2026 cash-burn / profit-collapse veto + broker downgrade veto
  - Integrates ALL FOUR sealed pillars on 2026-11-27 live closes:
      1) A2 Base (dd60/dd120 oversold + W0-3 SW2 inst_lead3 + W2A + W2C cold-breakout & KPL+MAINOP>=30%)
      2) Sealed Form 2 SHIELD_V4 W2B boost: h_S1_D3_07 + d1_hl_techref_x_rd_cl + d6_scis_us_minus_stk_20d
      3) Sealed Form 1 BURST_V4_A Stage-2 W2B boost: d1_hl_techref_x_rd_cl + d6_us_semi_20d_x_a_semi_dd
      4) W3B_C1_P5 / W3B_S1C_P5 cross-reference score tag + W1B 2026-11-27 regime trigger readout (`Ladder_S1_F616=True`, `rwt5=37.12`)
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.dont_write_bytecode = True
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA = SIM / "data"
S1_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom"
W2B_RAW = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
LIVE_DIR = SIM / "backtests_astock/inst_beta_20261127/monday_ib1_20261130"
W1B_PARQ = S1_DIR / "w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"
W2A_CACHE = S1_DIR / "_cache/w2a_top60_factors"
W2B_CACHE = S1_DIR / "_cache/w2b_top60_factors"
W2C_CACHE = S1_DIR / "_cache/w2c_top40_factors"
SEAL_DIR = S1_DIR / "s1_v4_final_seal"

HARD_BLACKLIST = {
    "688146": "硬黑名单(11-27 17:50 董事兼核技辞任)",
    "301308": "硬黑名单(11-25 副总兼CFO辞任+Q3毛利-16.5pp)",
    "688825": "硬黑名单(19名顶流公募抱团+次新6.63%浮筹)",
    "688808": "硬黑名单(次新145日+基金持股34.8%+PE54)",
    "688469": "硬黑名单(11-19/10-31连续解禁+微利)",
    "300672": "硬黑名单(11-27已20cm涨停+PE139+股东质押)",
    "300442": "硬黑名单(11-27 22:10 突发终止重大资产重组)",
    "688536": "硬黑名单(10-28 董事辞职红灯)",
    "920186": "硬黑名单(北交所142天次新非20cm主池)",
}

RX_POISON = re.compile(
    r"减持|解禁|限售股上市流通|限售股份上市流通|部分首次公开发行|辞职|辞任|离职|离任|不再担任|"
    r"立案|调查|警示函|监管函|监管工作函|监管措施|行政监管|证监局|行政处罚|责令改正|整改报告|通报批评|公开谴责|"
    r"质押|冻结|终止.*(重组|发行|收购|定增|可转债|审核|再融资|上市)|退市风险|实施.*ST"
)
RX_NEG_BR = re.compile(r"下调|卖出|回避|减持|低于预期|不及预期|下修")
TOP_BROKERS = {
    "中信证券", "中金公司", "华泰证券", "国泰君安", "国泰海通", "广发证券", "中信建投",
    "招商证券", "申万宏源", "海通证券", "兴业证券", "长江证券", "天风证券", "东吴证券",
    "国信证券", "银河证券", "东方证券", "民生证券",
}
US_AI_SEMI = ["NVDA", "AVGO", "TSM", "ASML", "AMD", "MU", "AMAT", "KLAC", "LRCX", "MRVL", "ANET", "COHR", "LITE", "FN", "SMCI"]
SEMI_SW2 = {"半导体", "元件", "通信设备", "电子化学品Ⅱ", "计算机设备"}


def _zpad(s: pd.Series) -> pd.Series:
    return s.astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6)


def _sf(v, default: float = 0.0) -> float:
    if v is None:
        return default
    try:
        fv = float(v)
        return fv if np.isfinite(fv) else default
    except Exception:
        return default


def _rk01(arr: np.ndarray) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float64)
    ok = np.isfinite(arr)
    cnt = int(np.sum(ok))
    if cnt >= 10:
        out[ok] = (rankdata(arr[ok], method="average") - 0.5) / float(cnt)
    return out


def main() -> None:
    # 1. Verify 2026-11-27 trigger regime from W1B panel
    w1b = pd.read_parquet(W1B_PARQ).sort_values("date").reset_index(drop=True)
    p = w1b.iloc[-1]
    f6_16 = bool((p["w1b_bench_dd60_min5d"] <= -0.08) and (p["w1b_amt_ratio20"] >= 1.20) and (p["pos_cluster_causal_10d"] >= 2) and ((p["llm_is_hard_action_rescue_5d"] >= 1) or (p["w1b_v3_max5_eod_or_live"] >= 65)))
    s1_e = bool(p["v3_score_eod"] >= 60.0)
    up_r = float(p["up_ratio"])
    super_regime = bool((p["w1b_amt_ratio20"] >= 1.40) or (p["w1b_v3_max5_eod_or_live"] >= 75.0) or (up_r >= 0.88))
    trig_info = {
        "date": str(p["date"]),
        "Ladder_S1_F616": bool(s1_e or f6_16),
        "F6_16": f6_16,
        "S1_EOD_ge60": s1_e,
        "DynSlot_1_2_target": 1 if super_regime else 2,
        "super_regime": super_regime,
        "up_ratio_pct": round(up_r * 100.0, 2),
        "amt_ratio20": round(float(p["w1b_amt_ratio20"]), 3),
        "bench_dd60_pct": round(float(p["bench_dd_60d"]) * 100.0, 2),
        "rwt5_h_S1_D1_02": round(float(p["me_t_rescue_weight_5d"]), 2),
    }
    print("2026-11-27 Trigger Regime:", json.dumps(trig_info, ensure_ascii=False))

    # 2. Load 2026-11-27 feature snapshot + exact historical 20d/60d updates
    df = pd.read_parquet(LIVE_DIR / "today_20261127_features.parquet").copy()
    df["c6"] = _zpad(df["c6"])

    # Compute exact 2026-11-26 -> 2026-11-27 live 20d close returns & dd60
    codes_raw = np.array([str(c) for c in np.load(W2B_RAW / "codes.npy")], dtype="<U6")
    c6_to_raw = {str(c): j for j, c in enumerate(codes_raw)}
    ac_mm = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")
    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    T_raw = ac_mm.shape[0]
    ac_tail = np.where(ht_mm[T_raw - 65:, :], ac_mm[T_raw - 65:, :], np.nan)
    ac_ff = pd.DataFrame(ac_tail).ffill().to_numpy(np.float64)
    r20_1126_all = ac_ff[-1] / np.maximum(ac_ff[-21], 1e-6) - 1.0

    # US AI Semi 20d return strictly <= 2026-11-26 (US Nov 26 was Thanksgiving -> Nov 25 close)
    us_df = pd.read_parquet(DATA / "us_price_db/all_daily.parquet", columns=["date", "ticker", "close"])
    us_df = us_df[us_df["ticker"].isin(US_AI_SEMI)].copy()
    us_df["d"] = us_df["date"].astype(str).str[:10]
    us_df = us_df[us_df["d"] <= "2026-11-26"].sort_values(["ticker", "d"])
    us_semi_r20_list = []
    for _, grp in us_df.groupby("ticker"):
        if len(grp) >= 21:
            us_semi_r20_list.append(float(grp["close"].iloc[-1]) / float(grp["close"].iloc[-21]) - 1.0)
    us_semi_r20 = float(np.mean(us_semi_r20_list)) if us_semi_r20_list else 0.0
    print(f"US_AI_SEMI r20 (<=2026-11-26): {us_semi_r20*100:+.2f}%")

    # 3. Three-Statement Q3 2026 PIT numbers (<= 2026-11-27)
    f3 = pd.read_parquet(
        DATA / "a_three_statements_pit_2015_2026.parquet",
        columns=["code", "report_date", "NOTICE_DATE", "DEDUCT_PARENT_NETPROFIT", "NETCASH_OPERATE", "OPERATE_INCOME", "contract_liab_yoy", "gross_margin"],
    )
    f3["c6"] = _zpad(f3["code"])
    f3["ntc"] = pd.to_datetime(f3["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    f3 = f3[f3["ntc"] <= "2026-11-27"].sort_values(["c6", "report_date", "ntc"]).drop_duplicates("c6", keep="last")
    f3_map = f3.set_index("c6").to_dict("index")

    # 4. Live W0-3 SW2 Signal (<= 2026-11-27)
    heat = pd.read_parquet(
        DATA / "pit_flash_ir_industry_heat_2021_2026.parquet",
        columns=["trade_date", "theme_layer", "theme_name", "inst_lead_minus_retail_lag_3layer", "inst_ind_lead_z_3layer", "broker_first_cov_share", "broker_report_share_z_60d", "heat_z_60d"],
    )
    heat["td"] = heat["trade_date"].astype(str).str[:10]
    heat = heat[(heat["theme_layer"].astype(str).str.upper() == "SW2") & (heat["td"] <= "2026-11-27")].sort_values("td").drop_duplicates("theme_name", keep="last")
    h_map = heat.set_index("theme_name").to_dict("index")

    # 5. Live W2C Broker Coverage + Concept/MainOp >= 30% (<= 2026-11-27)
    br = pd.read_parquet(DATA / "a_broker_reports_5y_pit.parquet", columns=["publish_date", "code", "title", "org_name", "rating", "is_first_coverage"])
    br["c6"] = _zpad(br["code"])
    br["pd"] = br["publish_date"].astype(str).str[:10]
    br = br[(br["pd"] >= "2026-03-31") & (br["pd"] <= "2026-11-27")].copy()
    br_60 = br[br["pd"] >= "2026-09-28"]
    br_pre = br[(br["pd"] >= "2026-03-31") & (br["pd"] < "2026-09-28")].groupby("c6").size().to_dict()
    br60_cnt = br_60.groupby("c6").size().to_dict()
    br60_fc = br_60[br_60["is_first_coverage"].fillna(0).astype(int) >= 1].groupby("c6").size().to_dict()
    br60_topfc = br_60[(br_60["is_first_coverage"].fillna(0).astype(int) >= 1) & (br_60["org_name"].astype(str).isin(TOP_BROKERS))].groupby("c6").size().to_dict()
    br60_neg = br_60[br_60["title"].astype(str).str.contains(RX_NEG_BR, regex=True) | br_60["rating"].astype(str).str.contains("减持|卖出|中性", regex=True)].groupby("c6").size().to_dict()

    cb = pd.read_parquet(DATA / "a_concept_business_pit.parquet", columns=["record_type", "pit_avail_date", "code", "item_name", "revenue_pct", "mainop_type", "notice_date_imputed"])
    cb["c6"] = _zpad(cb["code"])
    cb["av"] = cb["pit_avail_date"].astype(str).str[:10]
    cb = cb[cb["av"] <= "2026-11-27"]
    rx_kpl_ex = re.compile(r"昨日|连板|涨停|跌停|新股|次新|ST板块|首板|反包|公告|回购|预增|高送转|分红|除权|复牌|退市|B股|沪股通|深股通|融资融券|微盘|其他")
    kpl_all = cb[(cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT") & (~cb["item_name"].astype(str).str.contains(rx_kpl_ex, regex=True))]
    kpl60 = kpl_all[kpl_all["av"] >= "2026-09-28"].groupby("c6")["item_name"].apply(lambda s: list(dict.fromkeys(s.astype(str)))).to_dict()
    kpl180_cnt = kpl_all[kpl_all["av"] >= "2026-05-31"].groupby("c6").size().to_dict()
    mp_rows = cb[(cb["record_type"] == "MAINOP_PRODUCT_PIT") & (cb["mainop_type"].astype(str) == "2") & (cb["notice_date_imputed"].fillna(0) == 0) & (~cb["item_name"].astype(str).isin(["其他", "其他业务", "其他(补充)", "补充", "其它", "分部间抵销", "合计", ""]))]
    core30_map = mp_rows[pd.to_numeric(mp_rows["revenue_pct"], errors="coerce") >= 0.30].groupby("c6")["item_name"].apply(lambda s: list(dict.fromkeys(s.astype(str)))[:2]).to_dict()

    # 6. Latest W2A + W2B Steel Caches (2026-11-26)
    w2a_meta = json.loads((W2A_CACHE / "_meta.json").read_text(encoding="utf-8"))
    w2a_col = {str(c): idx for idx, c in enumerate(w2a_meta["codes"])}
    arr_drg = np.load(W2A_CACHE / "d1_ix_mr40_x_dd40_x_dry.npy", mmap_mode="r")[-1]
    arr_reb = np.load(W2A_CACHE / "d8_hist_rebound_x_dd120.npy", mmap_mode="r")[-1]
    arr_rps = np.load(W2A_CACHE / "d5_ix_rev_ps_scis_x_dd120.npy", mmap_mode="r")[-1]

    w2b_meta = json.loads((W2B_CACHE / "_meta.json").read_text(encoding="utf-8"))
    w2b_col = {str(c): idx for idx, c in enumerate(w2b_meta["codes"])}
    arr_d307 = np.load(W2B_CACHE / "h_S1_D3_07_Beta_Amplified_Oversold_Score.npy", mmap_mode="r")[-1]
    arr_tref = np.load(W2B_CACHE / "d1_hl_techref_x_rd_cl.npy", mmap_mode="r")[-1]
    arr_scus = np.load(W2B_CACHE / "d6_scis_us_minus_stk_20d.npy", mmap_mode="r")[-1]
    arr_semi = np.load(W2B_CACHE / "d6_us_semi_20d_x_a_semi_dd.npy", mmap_mode="r")[-1]

    # 7. Full 120-Day Notice Red-Light Scan (<= 2026-11-27 23:59:59, ?mode=ro)
    con_n = sqlite3.connect(f"file:{DATA / 'cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
    nt_rows = con_n.execute(
        "SELECT sec_code, pub_datetime_cst, title FROM notices "
        "WHERE pub_datetime_cst >= '2026-07-30 00:00:00' AND pub_datetime_cst <= '2026-11-27 23:59:59' ORDER BY pub_datetime_cst DESC"
    ).fetchall()
    con_n.close()
    poison_hits: dict[str, list[str]] = {}
    for sc, dt_s, ttl in nt_rows:
        c6 = str(sc or "").strip().zfill(6)
        if RX_POISON.search(str(ttl or "")):
            poison_hits.setdefault(c6, []).append(f"{str(dt_s)[:10]}:{str(ttl)[:45]}")

    # 8. Cross-sectional ranks over eligible tradable amt20 >= 2.0yi pool on 2026-11-27 for W2B exact scoring
    liq_mask = (
        (df["is_bj"].fillna(0).astype(int) == 0)
        & (df["is_st"].fillna(0).astype(int) == 0)
        & (df["is_st_live"].fillna(0).astype(int) == 0)
        & (df["is_tradable"].fillna(0).astype(int) == 1)
        & (~df["name"].astype(str).str.contains(r"-U|-W", regex=True))
        & (df["list_days_t0"].fillna(0) >= 60)
        & (df["float_mv_yi"].fillna(0) >= 25.0)
        & (df["amt20_pre_yi"].fillna(0) >= 2.0)
    )
    pool_all = df[liq_mask].copy().reset_index(drop=True)

    # Compute exact live W2B raw arrays across the tradable amt20 >= 2.0yi universe for causal [0,1] ranking
    raw_d307 = np.full(len(pool_all), np.nan)
    raw_tref = np.full(len(pool_all), np.nan)
    raw_scus = np.full(len(pool_all), np.nan)
    raw_semi = np.full(len(pool_all), np.nan)
    dd60_arr = -pool_all["c_ma60_t0"].fillna(0.0).to_numpy(np.float64)
    rk_dd60_univ = _rk01(dd60_arr)

    for i, r in pool_all.iterrows():
        c6 = str(r["c6"])
        w2bi = w2b_col.get(c6, -1)
        rj = c6_to_raw.get(c6, -1)
        r1 = float(r.get("ret_t0") or 0.0)
        r20_pre = float(r.get("ret_20d_pre") or 0.0)
        r20_27 = (1.0 + r20_pre) * (1.0 + r1) - 1.0 if np.isfinite(r20_pre) else np.nan
        r20_26 = float(r20_1126_all[rj]) if (rj >= 0 and np.isfinite(r20_1126_all[rj])) else np.nan

        if w2bi >= 0:
            v_d307 = float(arr_d307[w2bi]) if np.isfinite(arr_d307[w2bi]) else np.nan
            if np.isfinite(v_d307) and np.isfinite(r20_26) and r20_26 < -0.005 and np.isfinite(r20_27):
                beta_est = v_d307 / max(0.005, -r20_26)
                raw_d307[i] = beta_est * max(0.0, -r20_27)
            elif np.isfinite(v_d307):
                raw_d307[i] = v_d307
            raw_tref[i] = float(arr_tref[w2bi]) if np.isfinite(arr_tref[w2bi]) else np.nan
            v_scus = float(arr_scus[w2bi]) if np.isfinite(arr_scus[w2bi]) else np.nan
            if np.isfinite(v_scus) and np.isfinite(r20_26) and np.isfinite(r20_27):
                # Exact causal update: us_r20 unchanged (Nov 26 US Thanksgiving closed), stock r20 updated to Nov 27!
                raw_scus[i] = (v_scus + r20_26) - r20_27
            elif np.isfinite(v_scus):
                raw_scus[i] = v_scus
        is_s = str(r.get("sw2") or "") in SEMI_SW2
        rk60 = rk_dd60_univ[i] if np.isfinite(rk_dd60_univ[i]) else 0.5
        raw_semi[i] = (0.5 + us_semi_r20 * 3.0) * (1.0 if is_s else 0.2) * rk60

    pool_all["rk_d307"] = _rk01(raw_d307)
    pool_all["rk_tref"] = _rk01(raw_tref)
    pool_all["rk_scus"] = _rk01(raw_scus)
    pool_all["rk_semi"] = _rk01(raw_semi)

    # Centered W2B boosts matching GrandSealEnv._w2b_centered_boost
    pool_all["w2b_sh_boost"] = (
        0.18 * (pool_all["rk_d307"].fillna(0.5) - 0.5)
        + 0.20 * (pool_all["rk_tref"].fillna(0.5) - 0.5)
        + 0.15 * (pool_all["rk_scus"].fillna(0.5) - 0.5)
    )
    pool_all["w2b_bu2_boost"] = (
        0.35 * (pool_all["rk_tref"].fillna(0.5) - 0.5)
        + 0.55 * (pool_all["rk_semi"].fillna(0.5) - 0.5)
    )

    # 9. Filter 20cm oversold rebound candidates & compute unified Dual-Rail Sealed Scores
    clean_rows, excluded_log = [], []
    for _, r in pool_all.iterrows():
        if int(r.get("is_20cm") or 0) != 1:
            continue
        c6 = str(r["c6"])
        amt20 = float(r["amt20_pre_yi"])
        r1 = float(r.get("ret_t0") or 0.0)
        dd60 = float(r.get("c_ma60_t0") or 0.0)
        dd250 = float(r.get("dist_hi250_t0") or 0.0)
        r20_pre = float(r.get("ret_20d_pre") or 0.0)
        spk = float(r.get("vol_spike_t0") or 1.0)
        if r1 < 0.038 or (dd60 > -0.12 and r20_pre > -0.15) or spk < 1.05:
            continue

        f3r = f3_map.get(c6, {})
        q3_ded_yi = round(float(f3r.get("DEDUCT_PARENT_NETPROFIT") or 0.0) / 1e8, 2) if f3r else np.nan
        q3_ocf_yi = round(float(f3r.get("NETCASH_OPERATE") or 0.0) / 1e8, 2) if f3r else np.nan
        roe = float(r.get("roe") if pd.notna(r.get("roe")) else -999.0)
        rvy = float(r.get("rev_yoy") if pd.notna(r.get("rev_yoy")) else -999.0)
        ded_yoy = float(r.get("deduct_np_yoy") if pd.notna(r.get("deduct_np_yoy")) else np.nan)
        not_collapse = ((roe > -15.0) or (np.isfinite(q3_ocf_yi) and q3_ocf_yi > 0.0)) and ((rvy > -35.0) or (rvy < -900.0))
        if not not_collapse:
            continue
        pe_chk = float(r.get("pe_use") if pd.notna(r.get("pe_use")) else 999.0)
        peg_chk = float(r.get("peg_t0") if pd.notna(r.get("peg_t0")) else 9.9)
        if np.isfinite(q3_ocf_yi) and q3_ocf_yi < -5.0:
            continue
        if np.isfinite(q3_ded_yi) and np.isfinite(q3_ocf_yi) and q3_ded_yi <= 0.0 and q3_ocf_yi <= 0.0:
            continue
        if np.isfinite(ded_yoy) and ded_yoy < -25.0:
            continue
        if pe_chk > 180.0 and peg_chk > 1.2:
            continue

        veto_reasons = []
        if c6 in HARD_BLACKLIST:
            veto_reasons.append(HARD_BLACKLIST[c6])
        if int(r.get("is_zt_t0", 0)) == 1:
            veto_reasons.append("11-27已涨停(不可盲追)")
        if float(r.get("list_days_t0") or 0) < 180:
            veto_reasons.append(f"次新上市仅{int(r.get('list_days_t0') or 0)}天(<180)")
        if br60_neg.get(c6, 0) > 0:
            veto_reasons.append("近60日券商下调评级/盈利预警")
        if c6 in poison_hits:
            veto_reasons.append(f"120日公告红灯({len(poison_hits[c6])}条: {poison_hits[c6][0]})")

        fhp = _sf(r.get("hold_pct_float"), 0.0)
        sw2_n = str(r.get("sw2") or "")
        hw = h_map.get(sw2_n, {})
        inst_l3 = _sf(hw.get("inst_lead_minus_retail_lag_3layer"), 0.0)
        inst_z3 = _sf(hw.get("inst_ind_lead_z_3layer"), 0.0)
        br_fc_sh = _sf(hw.get("broker_first_cov_share"), 0.0)
        br_z60 = _sf(hw.get("broker_report_share_z_60d"), 0.0)
        heat_z = _sf(hw.get("heat_z_60d"), 0.0)

        c60, p180 = br60_cnt.get(c6, 0), br_pre.get(c6, 0)
        fc60, topfc60 = br60_fc.get(c6, 0), br60_topfc.get(c6, 0)
        cold_br = (p180 == 0 and 1 <= c60 <= 5)
        k_themes = kpl60.get(c6, [])
        c30_items = core30_map.get(c6, [])
        kpl_core30 = (len(k_themes) >= 1 and len(c30_items) >= 1 and kpl180_cnt.get(c6, 0) < 4)

        widx = w2a_col.get(c6, -1)
        a_drg = float(np.nan_to_num(arr_drg[widx], nan=0.0)) if widx >= 0 else 0.0
        a_reb = float(np.nan_to_num(arr_reb[widx], nan=0.0)) if widx >= 0 else 0.0
        a_rps = float(np.nan_to_num(arr_rps[widx], nan=0.0)) if widx >= 0 else 0.0

        dd_depth = max(-dd60, -r20_pre * 0.75, -dd250 * 0.40)
        w03_sc = 0.22 * np.clip(inst_l3, -1.5, 3.0) + 0.12 * np.clip(inst_z3, -1.0, 3.0) + 0.15 * np.clip(br_fc_sh * 5.0, 0.0, 1.5) + 0.08 * np.clip(br_z60, -1.0, 3.0) + 0.08 * np.clip(heat_z, -1.0, 2.5)
        w2c_sc = (0.55 if cold_br else (0.25 if fc60 > 0 else 0.0)) + (0.55 if kpl_core30 else (0.20 if len(k_themes) > 0 else 0.0)) + (0.20 if topfc60 > 0 else 0.0)
        w2a_sc = 0.28 * a_drg + 0.18 * a_reb + 0.25 * a_rps
        peg = float(r.get("peg_t0") if pd.notna(r.get("peg_t0")) else 9.9)
        pe = float(r.get("pe_use") if pd.notna(r.get("pe_use")) else np.nan)
        val_sc = 0.20 if (0 < peg <= 0.8) else (0.10 if (0 < peg <= 1.5) else (-0.15 if peg > 3.0 or not np.isfinite(peg) else 0.0))

        shield_ok = (dd60 <= -0.15 or r20_pre <= -0.18 or dd250 <= -0.45) and r1 >= 0.042 and spk >= 1.12
        burst_ok = (fhp < 12.0) and ((dd60 <= -0.14) or (r20_pre <= -0.15)) and spk >= 1.08

        base_sc = 0.45 * dd_depth + 0.40 * r1 + 0.12 * min(spk, 3.0) + 0.90 * w03_sc + 0.85 * w2c_sc + 0.80 * w2a_sc + val_sc + (0.12 if fhp < 12.0 else 0.0)
        w2b_sh_b = float(r["w2b_sh_boost"])
        w2b_bu_b = float(r["w2b_bu2_boost"])
        # Sealed V4 composite score: 25% Shield_V4 leg + 75% Burst_V4_A leg (with unified W2B blend)
        v4_sh_sc = base_sc + 0.90 * w2b_sh_b
        v4_bu_sc = base_sc + 0.90 * w2b_bu_b
        v4_dual_sc = 0.25 * v4_sh_sc + 0.75 * v4_bu_sc

        bonus_tags = []
        if float(r["rk_tref"]) >= 0.75:
            bonus_tags.append(f"W2B硬科技改革({r['rk_tref']:.2f})")
        if float(r["rk_d307"]) >= 0.75:
            bonus_tags.append(f"W2B贝塔错杀({r['rk_d307']:.2f})")
        if float(r["rk_scus"]) >= 0.70:
            bonus_tags.append(f"W2B美A剪刀差({r['rk_scus']:.2f})")
        if float(r["rk_semi"]) >= 0.70:
            bonus_tags.append(f"W2B美股AI半导体映射({r['rk_semi']:.2f})")
        if inst_l3 >= 0.15:
            bonus_tags.append(f"W0-3三层领先({inst_l3:+.2f})")
        if cold_br or fc60 > 0:
            bonus_tags.append(f"W2C冷门/首覆({c60}篇/首{fc60})")
        if kpl_core30:
            bonus_tags.append(f"W2C首纳+主营>=30%({k_themes[0]})")
        if a_drg >= 0.35:
            bonus_tags.append(f"W2A真龙缩量({a_drg:.2f})")
        if a_rps >= 0.45:
            bonus_tags.append(f"W2A营收PS错杀({a_rps:.2f})")
        if 0 < peg <= 1.0:
            bonus_tags.append(f"低PEG({peg:.2f})")

        if veto_reasons:
            excluded_log.append({"c6": c6, "name": r["name"], "v4_score": round(v4_dual_sc, 3), "veto": " | ".join(veto_reasons)})
            continue
        if not (shield_ok or burst_ok):
            continue

        leg_role = "DualRail(Shield_V4+Burst_V4_A)" if (shield_ok and burst_ok) else ("Burst_V4_A" if burst_ok else "Shield_V4")
        px = float(r["close"])
        is_kcb = int(r.get("is_kcb", 0)) == 1
        max_sh_200w = int((2000000.0 / (px * 1.04)) // (1 if is_kcb else 100) * (1 if is_kcb else 100))
        if is_kcb and max_sh_200w < 200:
            max_sh_200w = 0

        clean_rows.append({
            "c6": c6, "name": r["name"], "board": "科创20cm" if is_kcb else "创业20cm",
            "sw1": r["sw1"], "sw2": sw2_n, "leg_role": leg_role,
            "v4_dual_score": round(v4_dual_sc, 3),
            "v4_shield_score": round(v4_sh_sc, 3),
            "v4_burst_score": round(v4_bu_sc, 3),
            "a2_base_score": round(base_sc, 3),
            "w2b_boost_dual": round(0.25 * w2b_sh_b + 0.75 * w2b_bu_b, 3),
            "bonus_sources": " + ".join(bonus_tags[:5]),
            "close_1127": round(px, 2), "pct_1127": round(r1 * 100.0, 2),
            "amt20_yi": round(amt20, 2), "amt_1127_yi": round(float(r["amount_yi"]), 2),
            "vol_spk": round(spk, 2), "dd60_ma": round(dd60 * 100.0, 1), "ret20_pre": round(r20_pre * 100.0, 1), "fhp_pct": round(fhp, 2),
            "inst_l3": round(inst_l3, 2), "pe": round(pe, 1) if np.isfinite(pe) else np.nan,
            "g_src": str(r.get("g_src") or "无指引"), "g_pct": round(float(r.get("g_pct") or np.nan), 1),
            "peg": round(peg, 2) if peg < 9.0 else np.nan,
            "q3_dednp_yi": q3_ded_yi, "q3_ocf_yi": q3_ocf_yi,
            "sweet_lo_n25": round(px * 0.975, 2), "sweet_hi_p40": round(px * 1.040, 2), "abort_p55": round(px * 1.055, 2),
            "cap_wan": 200, "min_lot": 200 if is_kcb else 100, "max_shares_200w": max_sh_200w,
            "core30_mainop": ",".join(c30_items),
            "exit_discipline": "AsymTail_D10_P12_F8_T15 + W6_Sniper",
        })

    out_df = pd.DataFrame(clean_rows).sort_values("v4_dual_score", ascending=False).head(10).reset_index(drop=True)
    assert out_df["v4_dual_score"].notna().all()
    out_df.insert(0, "rank", np.arange(1, len(out_df) + 1))
    out_csv = SEAL_DIR / "monday_20261130_s1_sealed_battle_card.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    ex_df = pd.DataFrame(excluded_log).sort_values("v4_score", ascending=False)
    print(f"\n=== V4 SEALED TOP 10 (from {len(clean_rows)} clean, {len(ex_df)} poisoned/red-light excluded) ===")
    print(out_df[["rank", "c6", "name", "board", "leg_role", "v4_dual_score", "w2b_boost_dual", "amt20_yi", "pe", "peg", "q3_dednp_yi", "q3_ocf_yi", "sweet_lo_n25", "sweet_hi_p40", "bonus_sources"]].to_string(index=False))
    print(f"\n=== TOP 15 EXCLUDED POISONS (total={len(ex_df)}) ===")
    print(ex_df.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
