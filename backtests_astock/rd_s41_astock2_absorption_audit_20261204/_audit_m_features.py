#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_audit_m_features.py — Strictly T-1 PIT feature builders for M1(W2C), M2(W4B1), M3(B1+B2+ThemeMaster), M4(ZSXQ)."""
from __future__ import annotations

import bisect
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
OUT_DIR = Path(__file__).resolve().parent

RE_TRAD = re.compile(
    r"(?:生态|园林|百货|纺织|农|牧|城建|商贸|食品|实业|水泥|建设|贸易|地产|酒店|旅游|置业|建工|水务|环保|市政|燃气|供热|港务|高速|物流|包装|纸业|化纤|酒|物业)"
)
RE_BIO = re.compile(r"(?:生物|基因|生命)")

GOOD_CHAINS = frozenset({"海外链", "国内链", "政策主题", "双向联动", "算租/算力"})
OLD_BAD_CHAINS = frozenset({
    "边缘避坑", "弱市游资", "非科技防守", "传统消费", "传统公用",
    "煤炭", "银行", "环保", "建筑装饰", "纺织服饰", "农林牧渔",
    "食品饮料", "商贸零售", "房地产", "美容护理", "钢铁", "公用事业",
})
OLD_BAD_THEMES = frozenset({"传统电力_低波避坑", "消费_游资避坑", "边缘避坑_冷门小票"})


def attach_t1_price_and_sw2_features(keys_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute strictly T-1 (sig_date = prev trading day < dt) W2C & B1 features from stock_flow_chip_pit.parquet + sw_2021_pit_clean.
    Required columns in keys_df: dt (buy_date), c6 (6-digit code).
    """
    fc = pd.read_parquet(
        DATA_DIR / "feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "adj_close", "ret", "ret_20d", "is_zt", "streak", "is_st"],
        filters=[("date", ">=", "2021-01-01"), ("date", "<=", "2026-12-04")],
    ).sort_values(["code6", "date"], kind="mergesort")
    cal_all = sorted(fc["date"].unique().tolist())
    d2i = {d: i for i, d in enumerate(cal_all)}
    prev_map = {cal_all[i]: cal_all[i - 1] for i in range(1, len(cal_all))}

    # Map buy_date -> sig_date (strictly T-1)
    kdf = keys_df[["dt", "c6"]].copy()
    kdf["dt"] = kdf["dt"].astype(str).str[:10]
    kdf["c6"] = kdf["c6"].astype(str).str.zfill(6)
    kdf["sig_dt"] = kdf["dt"].map(prev_map)
    assert kdf["sig_dt"].notna().all() and (kdf["sig_dt"] < kdf["dt"]).all(), "PIT sig_dt violation!"

    # SW2 PIT mapping (for rk20 at sig_dt)
    sw = pd.read_parquet(DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet")
    sw["st"] = sw["start_date"].astype(str).str[:10]
    sw["ed"] = sw["end_date"].fillna("9999-12-31").astype(str).str[:10]
    sw_cw = sw[sw["st"] <= "2021-12-31"]
    sw21 = sw_cw[sw_cw["is_sw2021"] & sw_cw["sw2"].notna()].sort_values(["code", "st"]).drop_duplicates("code", keep="first")[["code", "sw2"]].rename(columns={"sw2": "sw2_21"})
    sw14 = sw_cw[~sw_cw["is_sw2021"]].sort_values(["code", "st"]).drop_duplicates("code", keep="last")[["code", "industry_code"]]
    cw = sw14.merge(sw21, on="code", how="inner").groupby(["industry_code", "sw2_21"]).size().reset_index(name="n").sort_values(
        ["industry_code", "n", "sw2_21"], ascending=[True, False, True]
    ).drop_duplicates("industry_code", keep="first")
    ic2sw2 = dict(zip(cw["industry_code"].astype(str), cw["sw2_21"].astype(str)))
    sw_intervals: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for r in sw.itertuples(index=False):
        s2 = str(r.sw2) if pd.notna(r.sw2) else ic2sw2.get(str(r.industry_code), "")
        if s2:
            sw_intervals[str(r.code).zfill(6)].append((str(r.st), str(r.ed), s2))
    # Build strictly PIT SW2 lookup at sig_dt
    def _pit_sw2(c6: str, sdt: str) -> str:
        ivs = sw_intervals.get(c6)
        if not ivs:
            return ""
        best = ""
        for st_s, ed_s, s2 in ivs:
            if st_s <= sdt <= ed_s:
                best = s2
        return best

    need_sigs = set(kdf["sig_dt"].unique())
    fc_sig = fc[fc["date"].isin(need_sigs) & (~fc["is_st"].eq(True))].copy()
    fc_sig["sw2"] = [_pit_sw2(c, d) for c, d in zip(fc_sig["code6"], fc_sig["date"])]
    fc_sig["rk20"] = fc_sig[fc_sig["sw2"] != ""].groupby(["date", "sw2"])["ret_20d"].rank(pct=True)
    rk_map = {(r.date, r.code6): float(r.rk20) for r in fc_sig[["date", "code6", "rk20"]].dropna().itertuples(index=False)}
    del fc_sig

    # Per-stock W2C (prior_wave_amp, dd_pk60) + B1 (b1_250) on target stocks only
    target_c6 = set(kdf["c6"].unique())
    fc_t = fc[fc["code6"].isin(target_c6)].copy()
    del fc

    req_by_c6: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for idx, (sdt, c6) in enumerate(zip(kdf["sig_dt"], kdf["c6"])):
        req_by_c6[c6].append((idx, sdt))

    n = len(kdf)
    pwa_arr = np.zeros(n, dtype=np.float32)
    dd60_arr = np.zeros(n, dtype=np.float32)
    rk20_arr = np.full(n, 0.5, dtype=np.float32)
    b1_250_arr = np.zeros(n, dtype=np.float32)
    b1_120_arr = np.zeros(n, dtype=np.float32)
    r20_t1_arr = np.zeros(n, dtype=np.float32)
    r5_t1_arr = np.zeros(n, dtype=np.float32)
    rt20_t1_arr = np.zeros(n, dtype=np.float32)

    for c6, grp in fc_t.groupby("code6", sort=False):
        dts = grp["date"].to_numpy()
        ac = pd.to_numeric(grp["adj_close"], errors="coerce").to_numpy(np.float64)
        ret = pd.to_numeric(grp["ret"], errors="coerce").fillna(0.0).to_numpy(np.float64)
        r20 = pd.to_numeric(grp["ret_20d"], errors="coerce").fillna(0.0).to_numpy(np.float64)
        is_zt = grp["is_zt"].fillna(False).to_numpy(bool)
        stk = pd.to_numeric(grp["streak"], errors="coerce").fillna(0).to_numpy(np.int32)
        m = len(dts)
        pac = np.empty(m, dtype=np.float64)
        pac[0] = ac[0] / (1.0 + ret[0]) if (1.0 + ret[0]) > 0 else ac[0]
        pac[1:] = ac[:-1]
        is_20 = c6.startswith(("30", "688", "689"))
        sp_thr = 0.15 if is_20 else 0.095
        r20_prior = np.zeros(m, dtype=np.float64)
        r20_prior[1:] = r20[:-1]
        iso_sp = (is_zt | (ret >= sp_thr)) & (r20_prior < 0.25) & (stk <= 2)

        s_ac = pd.Series(ac)
        pk60 = s_ac.rolling(60, min_periods=10).max().to_numpy()
        pk_prior = s_ac.shift(10).rolling(50, min_periods=5).max().to_numpy()
        mn_prior = s_ac.shift(10).rolling(70, min_periods=10).min().to_numpy()
        pwa_v = np.where(mn_prior > 0, pk_prior / mn_prior - 1.0, 0.0)
        dd_v = np.where(pk60 > 0, ac / pk60 - 1.0, 0.0)
        dt_to_pos = {d: i for i, d in enumerate(dts)}

        for orig_i, sdt in req_by_c6[c6]:
            pos = dt_to_pos.get(sdt)
            if pos is None:
                pos = int(np.searchsorted(dts, sdt, side="right")) - 1
            if pos < 0:
                continue
            pwa_arr[orig_i] = float(np.nan_to_num(pwa_v[pos], nan=0.0))
            dd60_arr[orig_i] = float(np.nan_to_num(dd_v[pos], nan=0.0))
            rk20_arr[orig_i] = float(rk_map.get((sdt, c6), 0.5))
            r20_t1_arr[orig_i] = float(np.nan_to_num(r20[pos], nan=0.0))
            if pos >= 5 and ac[pos - 5] > 0:
                r5_t1_arr[orig_i] = float(ac[pos] / ac[pos - 5] - 1.0)
            # B1 over [max(1, pos-250) .. pos-1], checking fade up to pos (strictly <= sig_date)
            lo = max(1, pos - 250)
            sp_days = np.flatnonzero(iso_sp[lo:pos]) + lo
            c250 = c120 = 0
            last_s = -999
            for s in sp_days:
                if s - last_s < 8:
                    continue
                hi_u = min(pos + 1, s + 11)
                if hi_u <= s + 1:
                    continue
                p0, p1 = float(pac[s]), float(ac[s])
                if p1 <= p0:
                    continue
                sub_ac = ac[s + 1 : hi_u]
                if np.any((sub_ac > 0) & (sub_ac <= p0 + 0.30 * (p1 - p0))):
                    c250 += 1
                    if s >= pos - 120:
                        c120 += 1
                    last_s = int(s)
            b1_250_arr[orig_i] = float(c250)
            b1_120_arr[orig_i] = float(c120)

    w2c_cont = (
        np.clip((pwa_arr - 0.25) / 0.30, 0.0, 1.0)
        * np.clip((-dd60_arr - 0.03) / 0.12, 0.0, 1.0)
        * np.clip((0.90 - rk20_arr) / 0.25, 0.0, 1.0)
    ).astype(np.float32)
    w2c_hard = ((pwa_arr >= 0.35) & (dd60_arr <= -0.05) & (rk20_arr < 0.85))
    return pd.DataFrame({
        "sig_dt": kdf["sig_dt"],
        "pwa": pwa_arr, "dd_pk60": dd60_arr, "rk20": rk20_arr,
        "w2c_cont": w2c_cont, "w2c_hard": w2c_hard,
        "b1_250": b1_250_arr, "b1_120": b1_120_arr,
        "r20_t1": r20_t1_arr, "r5_t1": r5_t1_arr,
    }, index=keys_df.index)


def attach_t1_w4b1_and_name_theme_features(keys_df: pd.DataFrame, sig_dt_series: pd.Series) -> pd.DataFrame:
    """
    Strictly T-1 PIT (< sig_dt) W4B1 (semi-annual/annual full holdings + Top50 active PM, excl ETFs),
    B2_Clean (PIT name + bio<15), and local_stock_theme_master flags.
    """
    kdf = pd.DataFrame({"dt": keys_df["dt"].astype(str).str[:10], "sig_dt": sig_dt_series.astype(str).str[:10], "c6": keys_df["c6"].astype(str).str.zfill(6)})
    assert (kdf["sig_dt"] < kdf["dt"]).all(), "PIT violation: sig_dt must be < dt"
    target_c6 = set(kdf["c6"].unique())
    n = len(kdf)

    # 1) Full-holdings mutual fund counts (H1/FY rm in {6, 12}, strictly pit_avail_date < sig_dt)
    fh = pd.read_parquet(
        DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet",
        columns=["code", "report_date", "pit_avail_date", "fund_cnt", "hold_pct_float"],
    )
    fh["c6"] = fh["code"].astype(str).str[:6].str.zfill(6)
    fh["avail"] = fh["pit_avail_date"].astype(str).str[:10]
    fh["rdate"] = fh["report_date"].astype(str).str[:10]
    fh["rm"] = pd.to_datetime(fh["rdate"]).dt.month
    fh = fh[fh["rm"].isin([6, 12]) & fh["c6"].isin(target_c6)].sort_values(["c6", "avail", "rdate"])
    fh_map = {
        c: (
            g["avail"].to_numpy("<U10"),
            np.nan_to_num(g["fund_cnt"].to_numpy(np.float32), nan=0.0),
            np.nan_to_num(g["hold_pct_float"].to_numpy(np.float32), nan=0.0),
        )
        for c, g in fh.groupby("c6", sort=False)
    }
    full_fc = np.zeros(n, dtype=np.float32)
    full_hp = np.zeros(n, dtype=np.float32)
    ds_all = kdf["sig_dt"].to_numpy("<U10")
    c6_all = kdf["c6"].to_numpy()
    for i in range(n):
        rec = fh_map.get(c6_all[i])
        if rec is not None:
            ix = int(np.searchsorted(rec[0], ds_all[i], side="left")) - 1
            if ix >= 0:
                assert rec[0][ix] < ds_all[i], "PIT full_fc violation!"
                full_fc[i] = rec[1][ix]
                full_hp[i] = rec[2][ix]

    # 2) Top50 Active Equity PM (excl ETFs), unlocked (year+1)-01-01 <= sig_dt & pit_avail_date < sig_dt
    ros = pd.read_parquet(DATA_DIR / "top50_pm_roster_by_year_2016_2026.parquet", columns=["year", "fund_code"])
    ros["fund_code"] = ros["fund_code"].astype(str).str.zfill(6)
    ros_by_yr = {int(y): set(g["fund_code"]) for y, g in ros.groupby("year")}
    fund_min_unlock = {fc: f"{int(y) + 1}-01-01" for fc, y in ros.groupby("fund_code")["year"].min().items()}

    pm = pd.read_parquet(
        DATA_DIR / "top50_pm_holdings_2016_2026_pit.parquet",
        columns=["fund_code", "report_date", "pit_avail_date", "stock_code", "is_ashare", "is_new_or_heavy_add", "is_new_entry"],
    )
    pm = pm[pm["is_ashare"].astype(bool)].copy()
    pm["fund_code"] = pm["fund_code"].astype(str).str.zfill(6)
    pm["c6"] = pm["stock_code"].astype(str).str[:6].str.zfill(6)
    pm["avail"] = pm["pit_avail_date"].astype(str).str[:10]
    pm["rdate"] = pm["report_date"].astype(str).str[:10]
    pm["unlock"] = pm["fund_code"].map(fund_min_unlock).fillna("2099-12-31")
    pm_meta = pm[["fund_code", "avail", "rdate", "unlock"]].drop_duplicates().sort_values(["fund_code", "rdate"])
    pm = pm[pm["c6"].isin(target_c6)].copy()
    pm_by_c6 = {
        c: (
            g["fund_code"].to_numpy(),
            g["rdate"].to_numpy(),
            g["is_new_or_heavy_add"].fillna(False).to_numpy(bool),
            g["is_new_entry"].fillna(False).to_numpy(bool),
        )
        for c, g in pm.groupby("c6", sort=False)
    }
    day_cache: dict[str, tuple[set[str], dict[str, str]]] = {}
    for d in sorted(set(ds_all)):
        yr = int(d[:4])
        p1 = ros_by_yr.get(yr - 1, set())
        sub_m = pm_meta[(pm_meta["avail"] < d) & (pm_meta["unlock"] <= d)]
        lat = sub_m.groupby("fund_code")["rdate"].max().to_dict() if not sub_m.empty else {}
        day_cache[d] = (p1, lat)

    pm1_cnt = np.zeros(n, dtype=np.float32)
    pm1_nh = np.zeros(n, dtype=np.float32)
    pm1_new = np.zeros(n, dtype=np.float32)
    for i in range(n):
        rec = pm_by_c6.get(c6_all[i])
        if rec is None:
            continue
        p1, lat = day_cache[ds_all[i]]
        fcs, rds, nhs, nws = rec
        c1 = nh1 = nw1 = 0
        for k in range(len(fcs)):
            fc_k = fcs[k]
            if lat.get(fc_k) == rds[k] and fc_k in p1:
                c1 += 1
                if nhs[k]:
                    nh1 += 1
                if nws[k]:
                    nw1 += 1
        pm1_cnt[i], pm1_nh[i], pm1_new[i] = float(c1), float(nh1), float(nw1)

    # T-1 fmv & rt20 for act_sizable
    fc_flow = pd.read_parquet(
        DATA_DIR / "feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "float_mv_yi", "turn_20d_mean"],
        filters=[("date", ">=", "2021-10-01"), ("date", "<=", "2026-12-04")],
    )
    fc_flow = fc_flow[fc_flow["code6"].isin(target_c6)].drop_duplicates(["date", "code6"])
    m_fl = kdf[["sig_dt", "c6"]].merge(fc_flow, left_on=["sig_dt", "c6"], right_on=["date", "code6"], how="left")
    fmv_t1 = pd.to_numeric(m_fl["float_mv_yi"], errors="coerce").fillna(50.0).to_numpy(np.float32)
    rt20_t1 = pd.to_numeric(m_fl["turn_20d_mean"], errors="coerce").fillna(3.0).to_numpy(np.float32)

    pm_nhr = (pm1_nh / np.log1p(np.maximum(full_fc, 1.0))).astype(np.float32)
    pm_cr = (pm1_cnt / np.log1p(np.maximum(full_fc, 1.0))).astype(np.float32)
    act_pure = np.clip(0.60 * np.clip(pm_nhr / 0.40, 0.0, 1.0) + 0.40 * np.clip(pm_cr / 0.55, 0.0, 1.0), 0.0, 1.0).astype(np.float32)
    act_sizable = (act_pure * np.clip((fmv_t1 - 60.0) / 100.0, 0.0, 1.0) * np.clip((rt20_t1 - 1.8) / 2.2, 0.0, 1.0)).astype(np.float32)

    # 3) B2_Clean PIT name (cninfo + zt_tape + concept_business <= sig_dt, strictly ?mode=ro)
    nm_ev: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    con_cn = sqlite3.connect(f"file:{DATA_DIR / 'cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
    for sc_c, pub_s, nm_s in con_cn.execute("SELECT sec_code, substr(pub_datetime_cst,1,10), sec_name FROM notices"):
        c6 = str(sc_c or "").zfill(6)
        if c6 in target_c6 and nm_s:
            nm_ev[c6].append((str(pub_s), 2, str(nm_s).strip().replace(" ", "")))
    con_cn.close()
    con_zt = sqlite3.connect(f"file:{DATA_DIR / 'zt_micro_tape_5y_pit.db'}?mode=ro", uri=True)
    for dt_s, sc_c, nm_s in con_zt.execute("SELECT trade_date, sec_code, sec_name FROM zt_micro_tape"):
        c6 = str(sc_c or "").zfill(6)
        if c6 in target_c6 and nm_s:
            nm_ev[c6].append((str(dt_s)[:10], 1, str(nm_s).strip().replace(" ", "")))
    con_zt.close()
    cb = pd.read_parquet(DATA_DIR / "a_concept_business_pit.parquet", columns=["pit_avail_date", "code", "name"])
    cb["c6"] = cb["code"].astype(str).str[:6].str.zfill(6)
    cb["dt"] = cb["pit_avail_date"].astype(str).str[:10]
    cb = cb[cb["c6"].isin(target_c6)]
    for c6, dt_s, nm_s in zip(cb["c6"], cb["dt"], cb["name"]):
        if nm_s:
            nm_ev[c6].append((dt_s, 3, str(nm_s).strip().replace(" ", "")))
    nm_sorted = {
        c6: ([x[0] for x in sorted(lst, key=lambda y: (y[0], y[1]))], [x[2] for x in sorted(lst, key=lambda y: (y[0], y[1]))])
        for c6, lst in nm_ev.items()
    }

    # 4) local_stock_theme_master.parquet
    tm = pd.read_parquet(DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "name", "primary_theme", "chain", "source"])
    tm["c6"] = tm["code6"].astype(str).str.zfill(6)
    tm_map = {r.c6: (str(r.name), str(r.primary_theme), str(r.chain), str(r.source)) for r in tm.itertuples(index=False)}

    b2_trad = np.zeros(n, dtype=bool)
    b2_biosm = np.zeros(n, dtype=bool)
    tm_good = np.zeros(n, dtype=bool)
    tm_bad = np.zeros(n, dtype=bool)
    tm_3char_cold = np.zeros(n, dtype=bool)
    for i in range(n):
        c6 = c6_all[i]
        rec = nm_sorted.get(c6)
        nm = ""
        if rec is not None:
            ix = bisect.bisect_right(rec[0], ds_all[i]) - 1
            if ix >= 0:
                nm = rec[1][ix]
        if not nm and c6 in tm_map:
            nm = tm_map[c6][0]
        cnm = re.sub(r"^(?:XD|XR|DR|\*?ST|S)", "", nm)
        b2_trad[i] = bool(RE_TRAD.search(cnm))
        b2_biosm[i] = bool(RE_BIO.search(cnm)) and (full_fc[i] < 15.0)

        tinfo = tm_map.get(c6)
        if tinfo is not None:
            _, pth, ch, src = tinfo
            is_g = (src in ("buwen_override", "buwen_knowledge", "sw3_rule") or ch in GOOD_CHAINS) and (pth not in OLD_BAD_THEMES) and (ch not in OLD_BAD_CHAINS)
            is_b = (ch in OLD_BAD_CHAINS) or (pth in OLD_BAD_THEMES)
            tm_good[i] = is_g
            tm_bad[i] = is_b
            # Cold 3-char garbage: 3-char clean name AND NOT good theme AND (old_bad or full_fc < 5)
            tm_3char_cold[i] = (len(cnm) == 3) and (not is_g) and (is_b or full_fc[i] < 5.0)

    return pd.DataFrame({
        "full_fc": full_fc, "full_hp": full_hp,
        "pm1_cnt": pm1_cnt, "pm1_nh": pm1_nh, "pm1_new": pm1_new,
        "act_pure": act_pure, "act_sizable": act_sizable,
        "crowd350_zero_pm": (full_fc > 350.0) & (pm1_nh == 0),
        "fmv_t1": fmv_t1, "rt20_t1": rt20_t1,
        "b2_trad": b2_trad, "b2_biosm": b2_biosm, "b2_clean": b2_trad | b2_biosm,
        "tm_good": tm_good, "tm_bad": tm_bad, "tm_3char_cold": tm_3char_cold,
        "tm_bad_or_b2": tm_bad | b2_trad | b2_biosm,
    }, index=keys_df.index)


def audit_zsxq_keyword_collisions(pool_c6: set[str] | None = None) -> pd.DataFrame:
    """
    Audit ALL A-share tickers in zsxq_pit_backtest.parquet & zsxq_structured_events_pit.parquet
    for generic-noun, brokerage-name, or media/data-terminal keyword collisions.
    """
    zp = pd.read_parquet(DATA_DIR / "cold_data/zsxq_media/zsxq_pit_backtest.parquet", columns=["tickers", "orig_text", "ocr_text", "clean_text"])
    tm = pd.read_parquet(DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "name", "sw1", "sw2", "primary_theme"])
    tm["c6"] = tm["code6"].astype(str).str.zfill(6)
    nm_map = dict(zip(tm["c6"], tm["name"]))
    sw2_map = dict(zip(tm["c6"], tm["sw2"]))

    txt_all = (zp["orig_text"].fillna("") + " " + zp["ocr_text"].fillna("") + " " + zp["clean_text"].fillna("")).tolist()
    tks_list = zp["tickers"].fillna("").tolist()
    cnt_tot, cnt_code = Counter(), Counter()
    for tks_s, txt in zip(tks_list, txt_all):
        if not tks_s:
            continue
        for tk in tks_s.split(","):
            tk = tk.strip()
            if tk:
                cnt_tot[tk] += 1
                if tk in txt:
                    cnt_code[tk] += 1

    # Rules for deterministic collision detection:
    # 1) Confirmed generic industry/concept nouns (e.g., 300024 机器人, 000591 太阳能, 600536 中国软件, etc. where code_pct < 1.5% and tot >= 100)
    # 2) Brokerage / securities / futures firms cited as research report sources (sw2 in {'证券Ⅱ','多元金融'} or name ends with 证券/期货/投行 & code_pct < 2.5%)
    # 3) Financial media / data terminal names cited as data sources (300059 东方财富, 300033 同花顺, 301299 卓创资讯, 601519 大智慧, 300803 指南针)
    media_codes = {"300059", "300033", "301299", "601519", "300803", "603189"}
    generic_noun_names = {"机器人", "太阳能", "中国软件", "中国卫星", "人工智能", "新天地", "力星股份", "电科蓝天"}

    rows = []
    for tk, tot in cnt_tot.most_common():
        if tot < 30:
            continue
        nm = str(nm_map.get(tk, "?"))
        sw2 = str(sw2_map.get(tk, "?"))
        hc = cnt_code[tk]
        code_pct = hc / tot * 100.0
        reason = ""
        if nm in generic_noun_names or (tot >= 500 and code_pct < 0.5 and sw2 not in ("证券Ⅱ",)):
            reason = "generic_noun_collision"
        elif tk in media_codes:
            reason = "media_terminal_citation"
        elif sw2 in ("证券Ⅱ", "多元金融") and tot >= 80 and code_pct < 2.5:
            reason = "broker_research_header_citation"
        elif tot >= 100 and code_pct < 1.0:
            reason = "low_code_match_suspect"
        if reason:
            rows.append({
                "code6": tk, "name": nm, "sw2": sw2,
                "zsxq_mentions": int(tot), "code_in_text_cnt": int(hc),
                "code_match_pct": round(code_pct, 2),
                "in_audit_pool": (tk in pool_c6) if pool_c6 is not None else False,
                "collision_type": reason,
            })
    return pd.DataFrame(rows)
