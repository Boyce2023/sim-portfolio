#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t4_features.py — Strictly PIT features for Track 4 Directions A, B, C, D."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
T1_FAM_CACHE = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track1_family_gate01234/_cache"
T2_CACHE = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track2_existing_factor_antimasking/_cache"
W2A_CACHE = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation/_cache"
T3_DIR = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track3_gate5_and_standalone"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
KPL_JL = SIM / "data/kpl_plates_2018_2026_merged.jsonl"
ZT_DB = SIM / "data/zt_micro_tape_5y_pit.db"

if str(T3_DIR) not in sys.path:
    sys.path.insert(0, str(T3_DIR))

from _pit_tags import build_sfc_pit_master, query_pit_tags_for_pairs  # noqa: E402

NON_KPL_EXACT = {
    "其他", "公告", "ST板块", "ST摘帽", "摘帽", "次新股", "新股与次新股",
    "业绩增长", "业绩预增", "高送转", "股份回购", "回购", "增持", "无",
}
NON_KPL_SUBSTR = (
    "ST板块", "ST摘帽", "次新股", "业绩增长", "业绩预增", "季报增长",
    "半年报增长", "中报增长", "年报增长", "高送", "回购", "北交所",
)


def split_kpl_plate(raw: str) -> list[str]:
    out: list[str] = []
    for part in re.split(r"[,+、，；;]", str(raw or "")):
        p = re.sub(r"[（(].*?[）)]", "", part).strip()
        if len(p) >= 2 and p not in NON_KPL_EXACT and not any(k in p for k in NON_KPL_SUBSTR) and p not in out:
            out.append(p)
    return out


def build_kpl_wave_index(dates: list[str], cutoff: str = "2026-12-10") -> dict[str, Any]:
    """Build strictly PIT daily KPL+ZT_DB plate lookup by (di, c6) up to cutoff."""
    d2i = {d: i for i, d in enumerate(dates)}
    by_c6_di: dict[str, list[tuple[int, set[str]]]] = defaultdict(list)
    tmp_map: dict[tuple[str, int], set[str]] = defaultdict(set)

    with open(KPL_JL, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            obj = json.loads(ln)
            dt_s = str(obj.get("date", ""))[:10]
            if dt_s > cutoff or dt_s not in d2i:
                continue
            di = int(d2i[dt_s])
            for pl in obj.get("plates", []):
                pls = split_kpl_plate(str(pl.get("plate", "")))
                for st in pl.get("stocks", []):
                    c6 = str(st[0]).split(".")[0].zfill(6)
                    if pls:
                        tmp_map[(c6, di)].update(pls)
                    if len(st) > 2 and st[2]:
                        extra = split_kpl_plate(str(st[2]))
                        if extra:
                            tmp_map[(c6, di)].update(extra)

    conn = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
    zt_df = pd.read_sql_query(
        "SELECT trade_date, sec_code, plate_name FROM zt_micro_tape WHERE trade_date <= ?",
        conn, params=(cutoff,),
    )
    conn.close()
    for r in zt_df.itertuples(index=False):
        dt_s = str(r.trade_date)[:10]
        if dt_s not in d2i or not r.plate_name:
            continue
        c6 = str(r.sec_code).zfill(6)
        di = int(d2i[dt_s])
        if (c6, di) not in tmp_map:
            pls = split_kpl_plate(str(r.plate_name))
            if pls:
                tmp_map[(c6, di)].update(pls)

    for (c6, di), pset in tmp_map.items():
        by_c6_di[c6].append((di, pset))
    for c6 in by_c6_di:
        by_c6_di[c6].sort(key=lambda x: x[0])
    return {"d2i": d2i, "by_c6_di": by_c6_di}


def _check_kpl_same_wave(
    c6: str, di_sig: int,
    kpl_idx: dict[str, Any],
    arr_3b: np.ndarray | None,
) -> tuple[bool, bool, list[str], list[str]]:
    """Strictly causal (<= di_sig) check whether current wave [di_sig-10, di_sig] KPL plates match prior >=3B wave [di_sig-180, di_sig-15]."""
    recs = kpl_idx["by_c6_di"].get(c6)
    if not recs or di_sig < 0 or arr_3b is None or len(arr_3b) == 0:
        return False, False, [], []
    # Current wave plates: prefer exact di_sig if present, else union over [di_sig-10, di_sig]
    exact_cur: set[str] = set()
    recent_cur: set[str] = set()
    for d_k, pset in recs:
        if d_k == di_sig:
            exact_cur.update(pset)
        if di_sig - 10 <= d_k <= di_sig:
            recent_cur.update(pset)
    cur_set = exact_cur if exact_cur else recent_cur
    if not cur_set:
        return False, False, [], []

    # Prior >=3B dates strictly in [di_sig-180, di_sig-15]
    lo_3b = int(np.searchsorted(arr_3b, di_sig - 180, side="left"))
    hi_3b = int(np.searchsorted(arr_3b, di_sig - 15, side="right"))
    if hi_3b <= lo_3b:
        return False, False, sorted(cur_set), []
    prior_3b_dis = arr_3b[lo_3b:hi_3b]
    prior_set: set[str] = set()
    for d_k, pset in recs:
        if d_k > di_sig - 15:
            continue
        # Match KPL tags within +-3 trading days around any prior >=3B date (strictly <= di_sig-15)
        if np.any((d_k >= prior_3b_dis - 3) & (d_k <= np.minimum(di_sig - 15, prior_3b_dis + 3))):
            prior_set.update(pset)
    overlap = bool(cur_set & prior_set)
    # Also check strict exact-day-only match on prior_3b_dis without +-3 pad
    exact_prior: set[str] = set()
    p3_set = set(prior_3b_dis.tolist())
    for d_k, pset in recs:
        if d_k in p3_set:
            exact_prior.update(pset)
    overlap_strict = bool(cur_set & exact_prior)
    return overlap, overlap_strict, sorted(cur_set), sorted(prior_set)


def attach_track4_pit_features(ctx: dict[str, Any]) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Attach all Track 4 PIT tags onto ctx['pit'] plus auxiliary 1to2/2to3 features on base."""
    sfc_df, dates, maps = build_sfc_pit_master()
    kpl_idx = build_kpl_wave_index(dates, cutoff="2026-12-10")

    # Load R10a_sub_old_15_180 & R10b_kpl_old_15_180 from Track 1 parquet (strictly <= sig_date)
    p10 = pd.read_parquet(
        T1_FAM_CACHE / "pit_old_leader_10f.parquet",
        columns=["date", "code6", "R10a_sub_old_15_180", "R10b_kpl_old_15_180", "R1_sw2_old_top_15_180"],
    )
    p10["date"] = p10["date"].astype(str).str[:10]
    p10["code6"] = p10["code6"].astype(str).str.zfill(6)
    p10_map = {
        (r.date, r.code6): (int(r.R10a_sub_old_15_180), int(r.R10b_kpl_old_15_180))
        for r in p10.itertuples(index=False)
    }

    # Build zt20_dd20_bon22 on d12 df_h and df_tf via strict d0 (prior trading day before sig_date)
    sfc_zt = pd.read_parquet(SFC_PQ, columns=["date", "code6", "zt_cnt_20d"])
    sfc_zt["date"] = sfc_zt["date"].astype(str).str[:10]
    sfc_zt["code6"] = sfc_zt["code6"].astype(str).str.zfill(6)
    dts_s = sorted(sfc_zt["date"].unique())
    pm_sfc = {dts_s[i]: dts_s[i - 1] for i in range(1, len(dts_s))}

    base = ctx["base"]
    for leg_k, sd_col, dd_col in [("df_h", "dt_str", "f_dd20_d0"), ("df_tf", "sig_date", "dd20_d0")]:
        df12 = base["d12"][leg_k]
        d0_s = df12[sd_col].astype(str).str[:10].map(pm_sfc)
        m_z = pd.DataFrame({
            "d0": d0_s.to_numpy(),
            "c6": df12["c6"].astype(str).str.zfill(6).to_numpy(),
        }).merge(sfc_zt.rename(columns={"date": "d0", "code6": "c6"}), on=["d0", "c6"], how="left")
        zt20 = m_z["zt_cnt_20d"].fillna(0).to_numpy(int)
        dd20 = df12[dd_col].fillna(0.90).to_numpy(float)
        cb60 = df12["clean_brk60"].astype(bool).to_numpy()
        bon22 = (~cb60) & (zt20 >= 1) & (dd20 <= 0.86)
        ctx["pit"]["12h" if leg_k == "df_h" else "12t"]["zt20_dd20_bon22"] = bon22

    # Verify & attach f_P4_3 on 23h and 23t (exact match to pos_20d_d0 <= 0.40 -> 6.0)
    import pickle
    w23 = pickle.load(open(W2A_CACHE / "w2a_2to3_data.pkl", "rb"))
    for leg_k, p_k in [("df_h", "23h"), ("df_tf", "23t")]:
        df23 = base["p23"][leg_k]
        w_df = w23[leg_k][["dt", "c6", "f_P4_3"]].drop_duplicates(["dt", "c6"]).copy()
        w_df["c6"] = w_df["c6"].astype(str).str.zfill(6)
        m_p43 = pd.DataFrame({
            "dt": df23["dt"].astype(str).str[:10].to_numpy(),
            "c6": df23["c6"].astype(str).str.zfill(6).to_numpy(),
        }).merge(w_df, on=["dt", "c6"], how="left")
        fb_p43 = np.where(df23["pos_20d_d0"].fillna(0.50).to_numpy(float) <= 0.40, 6.0, 0.0)
        p43_vec = m_p43["f_P4_3"].fillna(pd.Series(fb_p43)).to_numpy(float)
        assert np.allclose(p43_vec, fb_p43), f"f_P4_3 parity mismatch on {leg_k}"
        ctx["pit"][p_k]["f_P4_3"] = p43_vec

    # Attach _pit_tags + R10 + dynamic same-theme KPL match to ALL 9 ctx['pit'] tables
    d2i = maps["d2i"]
    c_3b = maps["code_3b_di"]
    ptags: dict[str, pd.DataFrame] = {}
    for k, pdf in ctx["pit"].items():
        tg = query_pit_tags_for_pairs(pdf, sfc_df, maps, sig_col="sig_date", code_col="code6")
        comb = pd.concat([pdf.reset_index(drop=True), tg.reset_index(drop=True)], axis=1)
        sds = comb["sig_date"].astype(str).str[:10].to_numpy()
        c6s = comb["code6"].astype(str).str.zfill(6).to_numpy()

        r10a_v = np.zeros(len(comb), dtype=np.int8)
        r10b_v = np.zeros(len(comb), dtype=np.int8)
        kpl_ov = np.zeros(len(comb), dtype=bool)
        kpl_ov_str = np.zeros(len(comb), dtype=bool)
        for i, (sd, c6) in enumerate(zip(sds, c6s)):
            if "|" in c6 or sd not in d2i:
                continue
            ra, rb = p10_map.get((sd, c6), (0, 0))
            r10a_v[i] = ra
            r10b_v[i] = rb
            ov, ov_s, _, _ = _check_kpl_same_wave(c6, int(d2i[sd]), kpl_idx, c_3b.get(c6))
            kpl_ov[i] = ov
            kpl_ov_str[i] = ov_s

        comb["R10a_sub_old"] = r10a_v == 1
        comb["R10b_kpl_old"] = r10b_v == 1
        comb["dyn_old_kpl_or_sub"] = comb["R10a_sub_old"] | comb["R10b_kpl_old"]
        comb["same_kpl_wave"] = kpl_ov
        comb["same_kpl_wave_strict"] = kpl_ov_str
        comb["old_3b_15_180"] = (comb["gap_self_3b"] >= 15) & (comb["gap_self_3b"] <= 180)
        comb["old_sw2_top_15_180"] = comb["old_sw2_top_15_180"].to_numpy(bool)

        # Direction B variants: consumption / CMC + prior leader + same dynamic theme
        is_pc = comb["is_pure_consume"].to_numpy(bool)
        is_cmc = comb["is_cmc"].to_numpy(bool)
        old_sw2 = comb["old_sw2_top_15_180"].to_numpy(bool)
        old_3b = comb["old_3b_15_180"].to_numpy(bool)

        comb["same_thm_pc_sw2_kpl"] = is_pc & old_sw2 & kpl_ov
        comb["same_thm_cmc_sw2_kpl"] = is_cmc & old_sw2 & kpl_ov
        comb["same_thm_pc_3b_kpl"] = is_pc & old_3b & kpl_ov
        comb["same_thm_cmc_3b_kpl"] = is_cmc & old_3b & kpl_ov
        comb["same_thm_pc_r10b"] = is_pc & comb["R10b_kpl_old"].to_numpy(bool)
        comb["same_thm_cmc_r10b"] = is_cmc & comb["R10b_kpl_old"].to_numpy(bool)
        comb["same_thm_pc_kpl_or_sub"] = is_pc & old_3b & (kpl_ov | comb["R10a_sub_old"].to_numpy(bool))
        comb["same_thm_cmc_kpl_or_sub"] = is_cmc & old_3b & (kpl_ov | comb["R10a_sub_old"].to_numpy(bool))

        # Direction A same-theme split pos_blk tags
        comb["old_sw2_same_kpl"] = old_sw2 & (kpl_ov | comb["R10b_kpl_old"].to_numpy(bool))
        comb["old_3b_same_kpl"] = old_3b & (kpl_ov | comb["R10b_kpl_old"].to_numpy(bool))

        ptags[k] = comb

    ctx["pit"] = ptags
    return sfc_df, dates, {"maps": maps, "kpl_idx": kpl_idx, "p10_map": p10_map}
