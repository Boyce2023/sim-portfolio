#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l47_m2_theme_fix.py — Pure static M2 merge for cnt==1 themes & W4A fine_sub_buw recompute."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data")
OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_missed_wave1_macro_theme_20261204")

# Pure static business / SW3 / SW2 merge for the 17 cnt==1 buwen_override/knowledge themes
# Note: 688981 (国内链_晶圆代工) already shares eff_th with 6 sw3_raw 集成电路制造 stocks -> eff_cnt=7
OV_17_STATIC_MERGE: dict[str, str] = {
    "002340": "电池化学品",
    "300345": "硅料硅片",
    "300378": "横向通用软件",
    "300413": "影视动漫制作",
    "300426": "影视动漫制作",
    "300686": "消费电子零部件及组装",
    "301282": "海外链_PCB",
    "301626": "消费电子零部件及组装",
    "600563": "海外链_电容电感",
    "601991": "火力发电",
    "603186": "海外链_PCB",
    "603259": "医疗研发外包",
    "603288": "调味发酵品Ⅲ",
    "688027": "通信终端及配件",
    "688378": "光学元件",
    "688661": "国内链_半导体材料",
    "688981": "国内链_晶圆代工",
}

# Pure static SW2-peer merge for the 10 sw3_raw cnt==1 themes
SW3_10_STATIC_MERGE: dict[str, str] = {
    "000615": "医美耗材",
    "000681": "门户网站",
    "002064": "涤纶",
    "002616": "火力发电",
    "002716": "黄金",
    "300979": "其他纺织",
    "600093": "金融控股",
    "600684": "物业管理",
    "603533": "门户网站",
    "688339": "电池化学品",
}


def build_m2_test_parquets() -> dict[str, Any]:
    """Write strictly static M2 test copies in OUT_DIR (never modifying DATA_DIR)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    thm = pd.read_parquet(DATA_DIR / "local_stock_theme_master.parquet").copy()
    thm["c6"] = thm["code6"].astype(str).str.zfill(6)
    tax = json.loads((DATA_DIR / "buwen_theme_taxonomy.json").read_text(encoding="utf-8"))
    sw3_rules = tax.get("sw3_default_map", {})

    def _eff(df_in: pd.DataFrame) -> pd.Series:
        return df_in.apply(
            lambda r: str(r["primary_theme"])
            if r["source"] in ("buwen_override", "buwen_knowledge")
            else str(sw3_rules[r["sw3"]]["theme"]) if r["sw3"] in sw3_rules else str(r["sw3"]),
            axis=1,
        )

    thm_17 = thm.copy()
    rows_map: list[dict[str, Any]] = []
    for c6, tgt in OV_17_STATIC_MERGE.items():
        m = thm_17["c6"] == c6
        if m.any():
            r0 = thm_17.loc[m].iloc[0]
            rows_map.append({
                "group": "OV_17", "code6": c6, "name": r0["name"], "sw2": r0["sw2"], "sw3": r0["sw3"],
                "old_primary": r0["primary_theme"], "new_primary": tgt, "source": r0["source"],
            })
            thm_17.loc[m, "primary_theme"] = tgt

    thm_26 = thm_17.copy()
    for c6, tgt in SW3_10_STATIC_MERGE.items():
        m = thm_26["c6"] == c6
        if m.any():
            r0 = thm_26.loc[m].iloc[0]
            rows_map.append({
                "group": "SW3_10", "code6": c6, "name": r0["name"], "sw2": r0["sw2"], "sw3": r0["sw3"],
                "old_primary": r0["primary_theme"], "new_primary": tgt, "source": "buwen_override_static",
            })
            thm_26.loc[m, "primary_theme"] = tgt
            thm_26.loc[m, "source"] = "buwen_override"

    p17 = OUT_DIR / "local_stock_theme_master_m2_17.parquet"
    p26 = OUT_DIR / "local_stock_theme_master_m2_26.parquet"
    thm_17.drop(columns=["c6"]).to_parquet(p17, index=False)
    thm_26.drop(columns=["c6"]).to_parquet(p26, index=False)
    pd.DataFrame(rows_map).to_csv(OUT_DIR / "m2_theme_merge_map.csv", index=False)

    vc_orig = _eff(thm).value_counts()
    vc_17 = _eff(thm_17).value_counts()
    vc_26 = _eff(thm_26).value_counts()
    return {
        "p17": p17, "p26": p26,
        "cnt1_orig": int((vc_orig == 1).sum()),
        "cnt1_after17": int((vc_17 == 1).sum()),
        "cnt1_after26": int((vc_26 == 1).sum()),
    }


def recompute_fine_sub_buw(ctx: dict[str, Any], master_pq: Path, cutoff: str) -> np.ndarray:
    """Recompute W4A_Spread fine_sub_buw strictly PIT <= cutoff using test master parquet copy."""
    b, w4a = ctx["b"], ctx["w4a"]
    px, df = b["px"], b["df"]
    T, N = int(px["T"]), int(px["N"])
    ht, ac = px["ht"], px["ac_ff"]
    dates = px["dates"]
    codes = [str(c).zfill(6) for c in px["codes"]]
    c2j = {c: j for j, c in enumerate(codes)}

    tax = json.loads((DATA_DIR / "buwen_theme_taxonomy.json").read_text(encoding="utf-8"))
    sw3_rules = tax.get("sw3_default_map", {})
    master = pd.read_parquet(master_pq, columns=["code6", "primary_theme", "source"])
    ov_map = {
        str(r.code6).zfill(6): str(r.primary_theme)
        for r in master[master["source"].isin(["buwen_override", "buwen_knowledge"])].itertuples(index=False)
    }

    sw_df = pd.read_parquet(DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet")
    sw = sw_df[sw_df["start_date"].astype(str) <= cutoff].copy()
    sw["end_s"] = sw["end_date"].fillna("9999-12-31").astype(str)
    sw["st_s"] = sw["start_date"].astype(str)

    sw_cw = sw[sw["st_s"] <= "2021-12-31"]
    sw21 = sw_cw[sw_cw["is_sw2021"] & sw_cw["sw3"].notna()].sort_values(["code", "st_s"]).drop_duplicates("code", keep="first")[["code", "sw3"]].rename(columns={"sw3": "sw3_21"})
    sw14 = sw_cw[~sw_cw["is_sw2021"]].sort_values(["code", "st_s"]).drop_duplicates("code", keep="last")[["code", "industry_code"]]
    cw = sw14.merge(sw21, on="code", how="inner").groupby(["industry_code", "sw3_21"]).size().reset_index(name="cnt").sort_values(
        ["industry_code", "cnt", "sw3_21"], ascending=[True, False, True]
    ).drop_duplicates("industry_code", keep="first")
    ic_to_sw3 = dict(zip(cw["industry_code"].astype(str), cw["sw3_21"].astype(str)))

    sw3_list = sorted(sw["sw3"].dropna().unique().tolist())
    def _map_buw(s3: str) -> str:
        return str(sw3_rules[s3]["theme"]) if s3 in sw3_rules else s3

    th_list = sorted(set(ov_map.values()) | {_map_buw(s3) for s3 in sw3_list})
    th2k = {s: i for i, s in enumerate(th_list)}
    KT = len(th_list)

    stock_th = np.full((T, N), -1, dtype=np.int16)
    for r in sw.itertuples(index=False):
        j = c2j.get(str(r.code).zfill(6))
        if j is None:
            continue
        s3 = str(r.sw3) if pd.notna(r.sw3) else ic_to_sw3.get(str(r.industry_code), "")
        if not s3:
            continue
        kt = th2k.get(_map_buw(s3), -1)
        i0 = max(0, int(np.searchsorted(dates, str(r.st_s), side="left")))
        i1 = min(T - 1, int(np.searchsorted(dates, str(r.end_s), side="right")) - 1)
        if i1 >= i0 and kt >= 0:
            stock_th[i0 : i1 + 1, j] = kt

    for c6, pth in ov_map.items():
        j = c2j.get(c6)
        if j is not None and pth in th2k:
            stock_th[:, j] = th2k[pth]

    ac_c = np.where(ht & (ac > 0), ac, np.nan)
    r20_m = np.full((T, N), np.nan, dtype=np.float32)
    r20_m[20:] = ac_c[20:] / np.maximum(ac_c[:-20], 1e-6) - 1.0

    th_rk20 = np.full((T, KT), 0.5, dtype=np.float32)
    for t in range(20, T):
        kt = stock_th[t]
        ok = ht[t] & (~px["is_st"][t]) & (kt >= 0) & np.isfinite(r20_m[t])
        if ok.any():
            kv = kt[ok]
            cnt = np.bincount(kv, minlength=KT)
            r20_g = np.where(cnt >= 2, np.bincount(kv, weights=r20_m[t, ok], minlength=KT) / np.maximum(cnt, 1), 0.0)
            act = cnt >= 2
            if act.sum() >= 5:
                th_rk20[t, act] = pd.Series(r20_g[act]).rank(pct=True).to_numpy(np.float32)

    ti = w4a["ti"]
    jj = df["j"].to_numpy(np.int32)
    k_th = stock_th[ti, jj]
    has_th = k_th >= 0
    r_th_rk20 = np.where(has_th, th_rk20[ti, np.maximum(k_th, 0)], 0.5).astype(np.float32)
    has_sub = b["proj"]["has_sub"]
    r_sub_rk20 = w4a["r_sub_rk20"]
    return np.where(has_sub & has_th, 0.5 * r_sub_rk20 + 0.5 * r_th_rk20, np.where(has_th, r_th_rk20, r_sub_rk20)).astype(np.float32)
