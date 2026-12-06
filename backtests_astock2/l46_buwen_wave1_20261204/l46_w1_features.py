#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l46_w1_features.py — Strictly PIT (<= sig_date, <= cutoff) B1..B5 feature builder for L4.6 Wave 1."""
from __future__ import annotations

import bisect
import re
import sqlite3
import time
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from l46_w1_common import DATA_DIR, US_DB
from _w8_policy_us_lib import load_us_chain_ctx

RE_REG_START = re.compile(
    r"^(?:上海|北京|深圳|广东|浙江|江苏|四川|重庆|山东|福建|湖南|湖北|安徽|河南|河北|陕西|江西|辽宁|吉林|黑龙江|"
    r"云南|贵州|新疆|西藏|海南|广西|山西|内蒙|宁夏|青海|甘肃|苏州|杭州|南京|武汉|成都|西安|青岛|宁波|厦门|珠海|天津)"
)
RE_TRAD = re.compile(
    r"(?:生态|园林|百货|纺织|农|牧|城建|商贸|食品|实业|水泥|建设|贸易|地产|酒店|旅游|置业|建工|水务|环保|市政|燃气|供热|港务|高速|物流|包装|纸业|化纤|酒|物业)"
)
RE_BIO = re.compile(r"(?:生物|基因|生命)")
RE_ORTHO = re.compile(
    r"(?:芯片|半导|微电子|光电|新材|医药|药业|制药|医疗|器械|^中国|^中[航电煤石油铁车建交船核铝粮海通材矿工化]|^国[投电发网安新能])"
)


def _load_pit_names(cand_codes: set[str], cutoff: str) -> dict[str, tuple[list[str], list[str]]]:
    nm_ev: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    con_cn = sqlite3.connect(f"file:{DATA_DIR / 'cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
    for sc_c, pub_s, nm_s in con_cn.execute(
        "SELECT sec_code, substr(pub_datetime_cst,1,10), sec_name FROM notices WHERE pub_datetime_cst <= ?",
        (cutoff + " 15:00:00",),
    ):
        c6 = str(sc_c or "").zfill(6)
        if c6 in cand_codes and nm_s:
            nm_ev[c6].append((str(pub_s), 2, str(nm_s).strip().replace(" ", "")))
    con_cn.close()

    con_zt = sqlite3.connect(f"file:{DATA_DIR / 'zt_micro_tape_5y_pit.db'}?mode=ro", uri=True)
    for dt_s, sc_c, nm_s in con_zt.execute(
        "SELECT trade_date, sec_code, sec_name FROM zt_micro_tape WHERE trade_date <= ?", (cutoff,)
    ):
        c6 = str(sc_c or "").zfill(6)
        if c6 in cand_codes and nm_s:
            nm_ev[c6].append((str(dt_s)[:10], 1, str(nm_s).strip().replace(" ", "")))
    con_zt.close()

    cb = pd.read_parquet(DATA_DIR / "a_concept_business_pit.parquet", columns=["pit_avail_date", "code", "name"])
    cb["c6"] = cb["code"].astype(str).str[:6].str.zfill(6)
    cb["dt"] = cb["pit_avail_date"].astype(str).str[:10]
    cb = cb[(cb["dt"] <= cutoff) & cb["c6"].isin(cand_codes)]
    for c6, dt, nm_s in zip(cb["c6"], cb["dt"], cb["name"]):
        if nm_s:
            nm_ev[c6].append((dt, 3, str(nm_s).strip().replace(" ", "")))

    return {
        c6: ([x[0] for x in sorted(lst, key=lambda y: (y[0], y[1]))], [x[2] for x in sorted(lst, key=lambda y: (y[0], y[1]))])
        for c6, lst in nm_ev.items()
    }


def _load_us_regime_series(cal: np.ndarray, cutoff: str) -> dict[str, np.ndarray]:
    cal_l = [str(d) for d in cal if str(d) <= cutoff]
    cal_df = pd.DataFrame({"us_max_ts": pd.to_datetime(cal_l) - pd.Timedelta(days=1)})
    out: dict[str, np.ndarray] = {}
    for folder, tk in [("benchmarks", "QQQ"), ("sectors", "SOXX"), ("sectors", "SMH")]:
        b = pd.read_parquet(US_DB / folder / f"{tk}.parquet").reset_index()
        dc = "date" if "date" in b.columns else ("Date" if "Date" in b.columns else b.columns[0])
        sdt = pd.to_datetime(b[dc])
        if isinstance(sdt.dtype, pd.DatetimeTZDtype):
            sdt = sdt.dt.tz_localize(None)
        b["us_ts"] = sdt
        b = b[b["us_ts"] <= pd.Timestamp(cutoff)].sort_values("us_ts")
        pxc = "adj_close" if "adj_close" in b.columns else "close"
        ac = b[pxc].astype(float)
        b["r20"] = ac / ac.shift(20) - 1.0
        b["r60"] = ac / ac.shift(60) - 1.0
        b["dd60"] = ac / ac.rolling(60, min_periods=1).max() - 1.0
        m = pd.merge_asof(cal_df, b[["us_ts", "r20", "r60", "dd60"]], left_on="us_max_ts", right_on="us_ts", direction="backward")
        for col in ("r20", "r60", "dd60"):
            out[f"{tk}_{col}"] = m[col].fillna(0.0).to_numpy(np.float32)
    return out


def build_wave1_features(b: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Build strictly causal <= sig_date (<= cutoff) B1..B5 feature dict aligned to b['df']."""
    t0 = time.time()
    px, df, ctx43 = b["px"], b["df"], b["ctx43"]
    T, N = int(px["T"]), int(px["N"])
    ht, ac, pac, is_zt, bid, amt = px["ht"], px["ac_ff"], px["pac"], px["is_zt"], px["board_id"], px["amt_yi"]

    ti_all = df["sig_ti"].to_numpy(np.int32)
    jj_all = df["j"].to_numpy(np.int32)
    ds_all = df["date"].astype(str).to_numpy()
    c6_all = df["code6"].astype(str).str.zfill(6).to_numpy()
    n_rows = len(df)
    m_work = (b["sc0"] >= 85.0) & (ti_all >= 0) & (ti_all < T)
    work_idx = np.flatnonzero(m_work)

    # B1: YouziSpikeFade (isolated non-mainwave spike followed by >=70% fade within 10d)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret1 = np.where(ht & (pac > 0) & (ac > 0), ac / pac - 1.0, 0.0)
    spike_thr = np.where(bid >= 2, 0.15, 0.095)[None, :]
    is_spike = ht & (is_zt | (ret1 >= spike_thr))
    r20_prior = np.zeros((T, N), dtype=np.float32)
    r20_prior[21:] = np.where(ac[1:-20] > 0, ac[20:-1] / np.maximum(ac[:-21], 1e-6) - 1.0, 0.0)
    streak_m = np.zeros((T, N), dtype=np.int16)
    streak_m[0] = is_zt[0].astype(np.int16)
    for t in range(1, T):
        streak_m[t] = np.where(is_zt[t], streak_m[t - 1] + 1, 0)
    iso_sp = is_spike & (r20_prior < 0.25) & (streak_m <= 2)

    b1_250 = np.zeros(n_rows, dtype=np.float32)
    b1_120 = np.zeros(n_rows, dtype=np.float32)
    for i in work_idx:
        t, j = int(ti_all[i]), int(jj_all[i])
        lo = max(1, t - 250)
        sp_days = np.flatnonzero(iso_sp[lo:t, j]) + lo
        c250, c120, last_s = 0, 0, -999
        for s in sp_days:
            if s - last_s < 8:
                continue
            hi_u = min(t + 1, s + 11)
            if hi_u <= s + 1:
                continue
            p0, p1 = float(pac[s, j]), float(ac[s, j])
            if p1 <= p0:
                continue
            sub_ac = ac[s + 1 : hi_u, j]
            if np.any((sub_ac > 0) & (sub_ac <= p0 + 0.30 * (p1 - p0))):
                c250 += 1
                if s >= t - 120:
                    c120 += 1
                last_s = s
        b1_250[i], b1_120[i] = float(c250), float(c120)

    # B2: Strict PIT Name Orthodoxy & 2Y Monster Memory
    nm_sorted = _load_pit_names(set(c6_all[work_idx]), cutoff)
    r20_mat = np.zeros((T, N), dtype=np.float32)
    r20_mat[20:] = ac[20:] / np.maximum(ac[:-20], 1e-6) - 1.0
    m_2y = pd.DataFrame(((streak_m >= 4) | (r20_mat >= 0.80)).astype(np.float32)).rolling(500, min_periods=1).max().to_numpy()
    fc_all = pd.to_numeric(df["fund_cnt"], errors="coerce").fillna(0.0).to_numpy(np.float32)

    b2_reg = np.zeros(n_rows, dtype=np.float32)
    b2_trad = np.zeros(n_rows, dtype=np.float32)
    b2_biosm = np.zeros(n_rows, dtype=np.float32)
    b2_oldm2y = np.zeros(n_rows, dtype=np.float32)
    b2_ortho = np.zeros(n_rows, dtype=np.float32)
    for i in work_idx:
        rec = nm_sorted.get(c6_all[i])
        nm = ""
        if rec is not None:
            ix = bisect.bisect_right(rec[0], ds_all[i]) - 1
            if ix >= 0:
                nm = rec[1][ix]
        cnm = re.sub(r"^(?:XD|XR|DR|\*?ST|S)", "", nm)
        b2_reg[i] = float(bool(RE_REG_START.search(cnm)))
        b2_trad[i] = float(bool(RE_TRAD.search(cnm)))
        b2_biosm[i] = float(bool(RE_BIO.search(cnm)) and (fc_all[i] < 15.0))
        b2_oldm2y[i] = float(m_2y[max(0, int(ti_all[i]) - 20), int(jj_all[i])] > 0.5)
        b2_ortho[i] = float(bool(RE_ORTHO.search(cnm)))

    # B3: SW2 Subleader Exempt (amt5 >= 15亿 & (SW2 Top1 or >= 4x SW2 median) & active turnover)
    amt5 = pd.DataFrame(amt).rolling(5, min_periods=1).mean().to_numpy(np.float32)
    sw2_m = ctx43["stock_sw2"]
    sw2_med5 = np.full((T, ctx43["K2"]), np.nan, dtype=np.float32)
    sw2_max5 = np.full((T, ctx43["K2"]), np.nan, dtype=np.float32)
    for t in range(T):
        sk = sw2_m[t]
        val_m = ht[t] & (sk >= 0) & (sk != ctx43["unk_k"]) & (amt5[t] > 0)
        if val_m.any():
            s_df = pd.DataFrame({"k": sk[val_m], "a": amt5[t, val_m]}).groupby("k")["a"]
            sw2_med5[t, s_df.median().index.to_numpy()] = s_df.median().to_numpy(np.float32)
            sw2_max5[t, s_df.max().index.to_numpy()] = s_df.max().to_numpy(np.float32)
    row_sk = sw2_m[np.clip(ti_all, 0, T - 1), jj_all]
    vk = (ti_all >= 0) & (ti_all < T) & (row_sk >= 0) & (row_sk != ctx43["unk_k"])
    b3_amt5 = np.zeros(n_rows, dtype=np.float32)
    b3_med5 = np.full(n_rows, 999.0, dtype=np.float32)
    b3_max5 = np.full(n_rows, 999.0, dtype=np.float32)
    b3_amt5[vk] = amt5[ti_all[vk], jj_all[vk]]
    b3_med5[vk] = sw2_med5[ti_all[vk], row_sk[vk]]
    b3_max5[vk] = sw2_max5[ti_all[vk], row_sk[vk]]
    rturn = pd.to_numeric(df["real_turn"], errors="coerce").fillna(0.0).to_numpy(np.float32)
    b3_sub15 = vk & (b3_amt5 >= 15.0) & ((b3_amt5 >= b3_max5 - 1e-4) | (b3_amt5 >= 4.0 * b3_med5)) & (rturn >= 3.0)

    # B4: US Tech Regime (local us_price_db strictly us_dt <= sig_date - 1 day)
    ux = _load_us_regime_series(px["dates"], cutoff)
    _ = load_us_chain_ctx(px["dates"], cutoff)
    ti_c = np.clip(ti_all, 0, T - 1)

    # B5: Turnover / Overextended / Causal 09:25 gap from px
    ent_all = np.minimum(ti_c + 1, T - 1)
    p_in = px["ao"][ent_all, jj_all]
    p_pv = px["pac"][ent_all, jj_all]
    with np.errstate(divide="ignore", invalid="ignore"):
        gap_px = np.where((p_in > 0) & (p_pv > 0), (p_in / p_pv - 1.0) * 100.0, 0.0).astype(np.float32)

    print(f"[Wave1Features] Built B1..B5 strictly PIT features in {time.time()-t0:.2f}s (cutoff={cutoff}).")
    return {
        "b1_250": b1_250, "b1_120": b1_120,
        "b2_reg": b2_reg, "b2_trad": b2_trad, "b2_biosm": b2_biosm, "b2_oldm2y": b2_oldm2y, "b2_ortho": b2_ortho,
        "b3_sub15": b3_sub15, "b3_amt5": b3_amt5,
        "soxx_r20": ux["SOXX_r20"][ti_c], "soxx_r60": ux["SOXX_r60"][ti_c],
        "soxx_dd60": ux["SOXX_dd60"][ti_c], "qqq_r20": ux["QQQ_r20"][ti_c],
        "smh_r20": ux["SMH_r20"][ti_c],
        "rt20": pd.to_numeric(df["real_turn_20d"], errors="coerce").fillna(0.0).to_numpy(np.float32),
        "rturn": rturn,
        "r60": pd.to_numeric(df["ret_60d"], errors="coerce").fillna(0.0).to_numpy(np.float32),
        "r20": pd.to_numeric(df["ret_20d"], errors="coerce").fillna(0.0).to_numpy(np.float32),
        "avm20": pd.to_numeric(df["stk_amt_vs_ma20"], errors="coerce").fillna(1.0).to_numpy(np.float32),
        "gap_px": gap_px, "fc": fc_all,
        "us_cid": pd.to_numeric(df["us_cid"], errors="coerce").fillna(-1.0).to_numpy(np.float32),
    }
