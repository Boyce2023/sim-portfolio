#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""build_monday_battle_card.py: Builds clean 2026-11-30 Strategy 1 Cross-Domain Final Battle Card (amt20>=2亿, <=2026-11-27 23:59)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import re
import sqlite3
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA = SIM / "data"
S1_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom"
A2M_DIR = S1_DIR / "a2_crossdomain_master"
LIVE_DIR = SIM / "backtests_astock/inst_beta_20261127/monday_ib1_20261130"

HARD_BLACKLIST = {
    "688146": "Research Wave3 硬毒药(11-27 17:50 董事/核技辞任)",
    "301308": "Research Wave3 硬毒药(11-25 副总/CFO辞任+Q3毛利-16.5pp)",
    "688825": "Research Wave3 硬毒药(19名Top50拥挤+6.63%浮筹)",
    "688808": "次新145日+基金34.8%极端拥挤+PE54",
    "688469": "近期11-19/10-31连续解禁+微利",
    "300672": "11-27已20cm涨停不可盲追+PE139",
    "300442": "11-27 22:10突发终止重大资产重组",
    "688536": "10-28董事辞职红灯",
    "920186": "北交所142天次新非20cm主池",
}

RX_POISON = re.compile(
    r"减持|解禁|限售股上市流通|限售股份上市流通|部分首次公开发行|辞职|辞任|离职|离任|不再担任|"
    r"立案|调查|警示函|监管函|监管工作函|监管措施|行政监管|证监局|行政处罚|责令改正|整改报告|通报批评|公开谴责|"
    r"质押|冻结|终止.*(重组|发行|收购|定增|可转债|审核|再融资|上市)|退市风险|实施.*ST"
)
RX_NEG_BR = re.compile(r"下调|卖出|回避|减持|低于预期|不及预期|下修")
TOP_BROKERS = {"中信证券", "中金公司", "华泰证券", "国泰君安", "国泰海通", "广发证券", "中信建投", "招商证券", "申万宏源", "海通证券", "兴业证券", "长江证券", "天风证券", "东吴证券", "国信证券", "银河证券", "东方证券", "民生证券"}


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


def main() -> None:
    df = pd.read_parquet(LIVE_DIR / "today_20261127_features.parquet").copy()
    df["c6"] = _zpad(df["c6"])

    # 1. Exact Q3 2026 / latest Three-Statement numbers (NOTICE_DATE <= 2026-11-27)
    f3 = pd.read_parquet(
        DATA / "a_three_statements_pit_2015_2026.parquet",
        columns=["code", "report_date", "NOTICE_DATE", "DEDUCT_PARENT_NETPROFIT", "NETCASH_OPERATE", "OPERATE_INCOME", "contract_liab_yoy", "gross_margin"],
    )
    f3["c6"] = _zpad(f3["code"])
    f3["ntc"] = pd.to_datetime(f3["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    f3 = f3[f3["ntc"] <= "2026-11-27"].sort_values(["c6", "report_date", "ntc"]).drop_duplicates("c6", keep="last")
    f3_map = f3.set_index("c6").to_dict("index")

    # 2. Live W0-3 3-layer SW2 Signal (<= 2026-11-27)
    heat = pd.read_parquet(
        DATA / "pit_flash_ir_industry_heat_2021_2026.parquet",
        columns=["trade_date", "theme_layer", "theme_name", "inst_lead_minus_retail_lag_3layer", "inst_ind_lead_z_3layer", "broker_first_cov_share", "broker_report_share_z_60d", "heat_z_60d", "inst_lead_pct_rank"],
    )
    heat["td"] = heat["trade_date"].astype(str).str[:10]
    heat = heat[(heat["theme_layer"].astype(str).str.upper() == "SW2") & (heat["td"] <= "2026-11-27")].sort_values("td").drop_duplicates("theme_name", keep="last")
    h_map = heat.set_index("theme_name").to_dict("index")

    # 3. Live W2C Broker Coverage Signals (<= 2026-11-27)
    br = pd.read_parquet(
        DATA / "a_broker_reports_5y_pit.parquet",
        columns=["publish_date", "code", "title", "org_name", "rating", "is_first_coverage"],
    )
    br["c6"] = _zpad(br["code"])
    br["pd"] = br["publish_date"].astype(str).str[:10]
    br = br[(br["pd"] >= "2026-03-31") & (br["pd"] <= "2026-11-27")].copy()
    br_60 = br[br["pd"] >= "2026-09-28"]
    br_pre = br[(br["pd"] >= "2026-03-31") & (br["pd"] < "2026-09-28")].groupby("c6").size().to_dict()
    br60_cnt = br_60.groupby("c6").size().to_dict()
    br60_fc = br_60[br_60["is_first_coverage"].fillna(0).astype(int) >= 1].groupby("c6").size().to_dict()
    br60_topfc = br_60[(br_60["is_first_coverage"].fillna(0).astype(int) >= 1) & (br_60["org_name"].astype(str).isin(TOP_BROKERS))].groupby("c6").size().to_dict()
    br60_neg = br_60[br_60["title"].astype(str).str.contains(RX_NEG_BR, regex=True) | br_60["rating"].astype(str).str.contains("减持|卖出|中性", regex=True)].groupby("c6").size().to_dict()

    # 4. Live W2C Concept & MainOp >= 30% (<= 2026-11-27)
    cb = pd.read_parquet(
        DATA / "a_concept_business_pit.parquet",
        columns=["record_type", "pit_avail_date", "code", "item_name", "revenue_pct", "mainop_type"],
    )
    cb["c6"] = _zpad(cb["code"])
    cb["av"] = cb["pit_avail_date"].astype(str).str[:10]
    cb = cb[cb["av"] <= "2026-11-27"]
    kpl60 = cb[(cb["record_type"] == "kpl_concept") & (cb["av"] >= "2026-09-28")].groupby("c6")["item_name"].apply(lambda s: list(dict.fromkeys(s.astype(str)))).to_dict()
    kpl180_cnt = cb[(cb["record_type"] == "kpl_concept") & (cb["av"] >= "2026-05-31")].groupby("c6").size().to_dict()
    core30_map = cb[(cb["record_type"] == "mainop") & (pd.to_numeric(cb["revenue_pct"], errors="coerce") >= 30.0)].groupby("c6")["item_name"].apply(lambda s: list(dict.fromkeys(s.astype(str)))[:2]).to_dict()

    # 5. Latest W2A Steel Cache Row (2026-11-26 baseline)
    w2a_meta = json.loads((S1_DIR / "_cache/w2a_top60_factors/_meta.json").read_text()) if (S1_DIR / "_cache/w2a_top60_factors/_meta.json").exists() else None
    w2a_col = {str(c): idx for idx, c in enumerate(w2a_meta["codes"])}
    arr_drg = np.load(S1_DIR / "_cache/w2a_top60_factors/d1_ix_mr40_x_dd40_x_dry.npy", mmap_mode="r")[-1]
    arr_reb = np.load(S1_DIR / "_cache/w2a_top60_factors/d8_hist_rebound_x_dd120.npy", mmap_mode="r")[-1]
    arr_rps = np.load(S1_DIR / "_cache/w2a_top60_factors/d5_ix_rev_ps_scis_x_dd120.npy", mmap_mode="r")[-1]

    # 6. Full 120-Day Notice Red-Light Scan (<= 2026-11-27 23:59:59, ?mode=ro)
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

    # 7. Score All Eligible 20cm Stocks + Audit Excluded Candidates
    clean_rows, excluded_log = [], []
    for _, r in df.iterrows():
        c6 = str(r["c6"])
        if int(r.get("is_bj", 0)) == 1 or int(r.get("is_st", 0)) == 1 or int(r.get("is_st_live", 0)) == 1 or int(r.get("is_tradable", 0)) == 0:
            continue
        if int(r.get("is_20cm", 0)) != 1:
            continue
        amt20 = float(r.get("amt20_pre_yi") or 0.0)
        if amt20 < 2.0:
            continue
        r1 = float(r.get("ret_t0") or 0.0)
        dd60 = float(r.get("c_ma60_t0") or 0.0)
        dd250 = float(r.get("dist_hi250_t0") or 0.0)
        r20_pre = float(r.get("ret_20d_pre") or 0.0)
        spk = float(r.get("vol_spike_t0") or 1.0)
        # Require true recent oversold matching Strategy 1 backtest (dd60 <= -12% or ret20_pre <= -15%)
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
        # Live buy-side quality guard: avoid >200x PE junk or extreme cash-burn / profit collapse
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

        # Check poisons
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
        cold_br = (p180 == 0 and c60 >= 1 and c60 <= 5)
        k_themes = kpl60.get(c6, [])
        c30_items = core30_map.get(c6, [])
        kpl_core30 = (len(k_themes) >= 1 and len(c30_items) >= 1 and kpl180_cnt.get(c6, 0) < 4)

        widx = w2a_col.get(c6, -1)
        a_drg = float(np.nan_to_num(arr_drg[widx], nan=0.0)) if widx >= 0 else 0.0
        a_reb = float(np.nan_to_num(arr_reb[widx], nan=0.0)) if widx >= 0 else 0.0
        a_rps = float(np.nan_to_num(arr_rps[widx], nan=0.0)) if widx >= 0 else 0.0

        # Compute exact Cross-Domain Champion Scores (Shield + Burst_CD4_Pruned)
        dd_depth = max(-dd60, -r20_pre * 0.75, -dd250 * 0.40)
        w03_sc = (
            0.22 * np.clip(inst_l3, -1.5, 3.0)
            + 0.12 * np.clip(inst_z3, -1.0, 3.0)
            + 0.15 * np.clip(br_fc_sh * 5.0, 0.0, 1.5)
            + 0.08 * np.clip(br_z60, -1.0, 3.0)
            + 0.08 * np.clip(heat_z, -1.0, 2.5)
        )
        w2c_sc = (0.55 if cold_br else (0.25 if fc60 > 0 else 0.0)) + (0.55 if kpl_core30 else (0.20 if len(k_themes) > 0 else 0.0)) + (0.20 if topfc60 > 0 else 0.0)
        w2a_sc = 0.28 * a_drg + 0.18 * a_reb + 0.25 * a_rps
        # Fund/PEG sanity boost (strictly G1/G3)
        peg = float(r.get("peg_t0") if pd.notna(r.get("peg_t0")) else 9.9)
        pe = float(r.get("pe_use") if pd.notna(r.get("pe_use")) else np.nan)
        val_sc = (0.20 if (0 < peg <= 0.8) else (0.10 if (0 < peg <= 1.5) else (-0.15 if peg > 3.0 or not np.isfinite(peg) else 0.0)))

        shield_ok = (dd60 <= -0.15 or r20_pre <= -0.18 or dd250 <= -0.45) and r1 >= 0.042 and spk >= 1.12
        burst_ok = (fhp < 12.0) and ((dd60 <= -0.14) or (r20_pre <= -0.15)) and spk >= 1.08
        tot_sc = 0.45 * dd_depth + 0.40 * r1 + 0.12 * min(spk, 3.0) + 0.90 * w03_sc + 0.85 * w2c_sc + 0.80 * w2a_sc + val_sc
        if fhp < 12.0:
            tot_sc += 0.12  # low institutional crowd preference from Burst leg

        bonus_tags = []
        if inst_l3 >= 0.15:
            bonus_tags.append(f"W0-3三层领先({inst_l3:+.2f})")
        if cold_br or fc60 > 0:
            bonus_tags.append(f"W2C冷门/首覆({c60}篇/首{fc60})")
        if kpl_core30:
            bonus_tags.append(f"W2C首纳+主营>=30%({k_themes[0]})")
        elif k_themes:
            bonus_tags.append(f"KPL新概念({k_themes[0]})")
        if a_drg >= 0.35:
            bonus_tags.append(f"W2A真龙缩量({a_drg:.2f})")
        if a_rps >= 0.45:
            bonus_tags.append(f"W2A营收PS错杀({a_rps:.2f})")
        if 0 < peg <= 1.0:
            bonus_tags.append(f"低PEG({peg:.2f})")
        if not bonus_tags:
            bonus_tags.append("W0-3行业+20cm超跌放量")

        if veto_reasons:
            excluded_log.append({"c6": c6, "name": r["name"], "score": round(tot_sc, 3), "veto": " | ".join(veto_reasons)})
            continue

        if not (shield_ok or burst_ok):
            continue

        leg_role = "DualRail(Shield+Burst)" if (shield_ok and burst_ok) else ("Burst_CD4_Pruned" if burst_ok else "Shield_D20_W03")
        px = float(r["close"])
        is_kcb = int(r.get("is_kcb", 0)) == 1
        max_shares_200w = int((2000000.0 / (px * 1.04)) // (1 if is_kcb else 100) * (1 if is_kcb else 100))
        if is_kcb and max_shares_200w < 200:
            max_shares_200w = 0

        clean_rows.append({
            "c6": c6, "name": r["name"], "board": "科创20cm" if is_kcb else "创业20cm", "sw1": r["sw1"], "sw2": sw2_n,
            "leg_role": leg_role, "cd_score": round(tot_sc, 3),
            "bonus_sources": " + ".join(bonus_tags),
            "close_1127": round(px, 2), "pct_1127": round(r1 * 100.0, 2), "amt20_yi": round(amt20, 2), "amt_1127_yi": round(float(r["amount_yi"]), 2),
            "vol_spk": round(spk, 2), "dd60_ma": round(dd60 * 100.0, 1), "ret20_pre": round(r20_pre * 100.0, 1), "fhp_pct": round(fhp, 2),
            "inst_l3": round(inst_l3, 2), "pe": round(pe, 1) if np.isfinite(pe) else np.nan, "g_src": str(r.get("g_src") or "无指引"),
            "g_pct": round(float(r.get("g_pct") or np.nan), 1), "peg": round(peg, 2) if peg < 9.0 else np.nan,
            "q3_dednp_yi": q3_ded_yi, "q3_ocf_yi": q3_ocf_yi,
            "sweet_lo_n25": round(px * 0.975, 2), "sweet_hi_p40": round(px * 1.040, 2), "abort_p55": round(px * 1.055, 2),
            "cap_wan": 200, "min_lot": 200 if is_kcb else 100, "max_shares_200w": max_shares_200w,
            "core30_mainop": ",".join(c30_items), "exit_discipline": "AsymTail_D10_P12_F8_T15 + W6_Sniper(浮盈>=15%见雪球/阴线滞涨/板块P95逃顶)",
        })

    out_df = pd.DataFrame(clean_rows).sort_values("cd_score", ascending=False).head(10).reset_index(drop=True)
    assert out_df["cd_score"].notna().all(), "NaN cd_score detected!"
    out_df.insert(0, "rank", np.arange(1, len(out_df) + 1))
    out_df.to_csv(A2M_DIR / "monday_20261130_s1_final_battle_card.csv", index=False)

    ex_df = pd.DataFrame(excluded_log).sort_values("score", ascending=False)
    print(f"=== CLEAN TOP 10 (from {len(clean_rows)} passed, {len(ex_df)} poisoned/red-light excluded) ===")
    print(out_df[["rank", "c6", "name", "board", "leg_role", "cd_score", "amt20_yi", "pe", "peg", "q3_dednp_yi", "q3_ocf_yi", "sweet_lo_n25", "sweet_hi_p40", "bonus_sources"]].to_string(index=False))
    print("\n=== TOP EXCLUDED POISONS / RED-LIGHT STOCKS ===")
    print(ex_df.head(20).to_string(index=False))


if __name__ == "__main__":
    import json
    main()
