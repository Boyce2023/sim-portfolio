#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Strictly PIT auxiliary matrix builders: Margin, Fundamentals, Preannounce, Tox/Reg, LHB/Youzi, KPL, Concept."""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _hub_aux import (
    CACHE_DIR, CLEAN_LHB_PARQ, CNINFO_DB, CONCEPT_PARQ, FUND_PARQ, KPL_JSONL,
    KPL_META_EXCLUDE, LHB_CAT_NAMES, MARGIN_PARQ, PRE_PARQ, REG_EXC, REG_INC,
    REG_TOX_PARQ, RE_INST, RE_LHASA, RE_QUANT, RE_YOUZI, THS_YOUZI_PARQ,
    TOX_STRICT_RE, build_sw2_and_flash,
)
from _hub_loader import EVAL_END, build_core_panel


def _apply_step_events(T: int, N: int, dates: np.ndarray, c2j: dict[str, int], df: pd.DataFrame, code_col: str, dt_col: str, val_cols: list[str]) -> dict[str, np.ndarray]:
    sub = df.copy()
    sub["_c6"] = sub[code_col].astype(str).str.zfill(6)
    sub["_j"] = sub["_c6"].map(c2j)
    sub["_dt"] = pd.to_datetime(sub[dt_col]).dt.strftime("%Y-%m-%d")
    sub = sub.dropna(subset=["_j", "_dt"]).sort_values(["_j", "_dt"], kind="mergesort")
    sub = sub.drop_duplicates(["_j", "_dt"], keep="last")
    # Strictly available ONLY on trading day strictly AFTER notice date!
    ti_arr = np.searchsorted(dates, sub["_dt"].to_numpy(dtype=str), side="right")
    ok = ti_arr < T
    ti_arr = ti_arr[ok].astype(np.int32)
    j_arr = sub.loc[ok, "_j"].to_numpy(dtype=np.int32)
    out = {}
    for vc in val_cols:
        m = np.full((T, N), np.nan, dtype=np.float32)
        m[ti_arr, j_arr] = pd.to_numeric(sub.loc[ok, vc], errors="coerce").to_numpy(dtype=np.float32)
        out[vc] = pd.DataFrame(m).ffill().to_numpy(dtype=np.float32)
    return out


def build_aux_panel(d: dict[str, Any], max_date: str = EVAL_END, use_cache: bool = True) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = max_date.replace("-", "")
    npz_path = CACHE_DIR / f"aux_panel_{tag}.npz"
    meta_path = CACHE_DIR / f"aux_meta_{tag}.json"
    if use_cache and npz_path.exists() and meta_path.exists():
        t0 = time.time()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        z = np.load(npz_path, allow_pickle=False)
        out: dict[str, Any] = {k: z[k] for k in z.files}
        out["sw2_names"] = meta["sw2_names"]
        out["unk2"] = int(meta["unk2"])
        print(f"[AuxPanel Hit] {npz_path.name} loaded in {time.time()-t0:.2f}s.")
        return out

    t0 = time.time()
    T, N, dates, d2i, c2j = d["T"], d["N"], d["dates"], d["d2i"], d["c2j"]
    swf = build_sw2_and_flash(d, max_date)

    # 1. Margin strictly by pit_avail_date <= max_date
    mg = pd.read_parquet(MARGIN_PARQ, columns=["pit_avail_date", "code", "rzye", "rzmre", "rzjme", "rqye", "rzyezb"])
    mg["dt"] = mg["pit_avail_date"].astype(str).str[:10]
    mg = mg[(mg["dt"] >= dates[0]) & (mg["dt"] <= max_date)].copy()
    mg["ti"] = mg["dt"].map(d2i)
    mg["j"] = mg["code"].astype(str).str.zfill(6).map(c2j)
    mg = mg.dropna(subset=["ti", "j"])
    mti, mj = mg["ti"].to_numpy(np.int32), mg["j"].to_numpy(np.int32)
    def mk_mg(col: str, div: float = 1.0, lim: int = 3) -> np.ndarray:
        m = np.full((T, N), np.nan, dtype=np.float32)
        m[mti, mj] = (mg[col].to_numpy(np.float32) / div)
        return pd.DataFrame(m).ffill(limit=lim).to_numpy(dtype=np.float32)
    rzye_yi = mk_mg("rzye", 1e8, 3)
    rzmre_yi = mk_mg("rzmre", 1e8, 1)
    rzjme_yi = mk_mg("rzjme", 1e8, 1)
    rqye_yi = mk_mg("rqye", 1e8, 3)
    rzyezb = mk_mg("rzyezb", 1.0, 3)
    del mg

    # 2. Fundamentals strictly NOTICE_DATE < trade_date
    fd = pd.read_parquet(FUND_PARQ, columns=["SECURITY_CODE", "NOTICE_DATE", "WEIGHTAVG_ROE", "YSTZ", "SJLTZ", "XSMLL", "MGJYXJJE"])
    fd = fd[pd.to_datetime(fd["NOTICE_DATE"]).dt.strftime("%Y-%m-%d") <= max_date]
    f_mats = _apply_step_events(T, N, dates, c2j, fd, "SECURITY_CODE", "NOTICE_DATE", ["WEIGHTAVG_ROE", "YSTZ", "SJLTZ", "XSMLL", "MGJYXJJE"])
    del fd

    # 3. Earnings preannounce bull/bear 30d strictly NOTICE_DATE < trade_date
    ep = pd.read_parquet(PRE_PARQ, columns=["SECURITY_CODE", "NOTICE_DATE", "PREDICT_TYPE"])
    ep["dt"] = pd.to_datetime(ep["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    ep = ep[(ep["dt"] >= "2019-01-01") & (ep["dt"] <= max_date)].copy()
    ep["j"] = ep["SECURITY_CODE"].astype(str).str.zfill(6).map(c2j)
    ep = ep.dropna(subset=["j"])
    e_ti = np.searchsorted(dates, ep["dt"].to_numpy(dtype=str), side="right")
    ok_e = e_ti < T
    pre_b = np.zeros((T, N), dtype=np.float32)
    pre_s = np.zeros((T, N), dtype=np.float32)
    pt = ep.loc[ok_e, "PREDICT_TYPE"].astype(str).to_numpy()
    ej = ep.loc[ok_e, "j"].to_numpy(np.int32)
    eti = e_ti[ok_e].astype(np.int32)
    bull_m = np.isin(pt, ["预增", "扭亏", "略增", "续盈"])
    bear_m = np.isin(pt, ["首亏", "续亏", "增亏", "预减", "略减"])
    pre_b[eti[bull_m], ej[bull_m]] = 1.0
    pre_s[eti[bear_m], ej[bear_m]] = 1.0
    pre_bull_30d = pd.DataFrame(pre_b).rolling(30, min_periods=1).max().to_numpy(dtype=np.float32)
    pre_bear_30d = pd.DataFrame(pre_s).rolling(30, min_periods=1).max().to_numpy(dtype=np.float32)
    del ep

    # 4. Toxic & Regulatory notices strictly <= trade_date 14:50
    tox_hit = np.zeros((T, N), dtype=np.float32)
    reg_hit = np.zeros((T, N), dtype=np.float32)
    cn_hit = np.zeros((T, N), dtype=np.float32)
    cutoff_arr = np.array([f"{dt} 14:50:00" for dt in dates], dtype=str)
    con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    tox_d, reg_d, cn_d = defaultdict(list), defaultdict(list), defaultdict(list)
    max_ts = f"{max_date} 14:50:00"
    for c6, pub_cst, title in con.execute("SELECT sec_code, pub_datetime_cst, title FROM notices WHERE pub_datetime_cst <= ?", (max_ts,)):
        ps = str(pub_cst or "")[:19]
        if ps < "2019-01-01":
            continue
        c6z = str(c6).zfill(6)
        if c6z not in c2j:
            continue
        ts = str(title or "")
        cn_d[c6z].append(ps)
        if TOX_STRICT_RE.search(ts):
            tox_d[c6z].append(ps)
        if any(w in ts for w in REG_INC) and not any(w in ts for w in REG_EXC):
            reg_d[c6z].append(ps)
    con.close()
    rtx = pd.read_parquet(REG_TOX_PARQ, columns=["sec_code", "pub_datetime_cst", "title"])
    for r in rtx.itertuples(index=False):
        ps = str(r.pub_datetime_cst or "")[:19]
        if ps < "2019-01-01" or ps > max_ts:
            continue
        c6z = str(r.sec_code).zfill(6)
        if c6z not in c2j:
            continue
        ts = str(r.title or "")
        if TOX_STRICT_RE.search(ts):
            tox_d[c6z].append(ps)
        if any(w in ts for w in REG_INC) and not any(w in ts for w in REG_EXC):
            reg_d[c6z].append(ps)
    del rtx
    for src_d, mat in ((tox_d, tox_hit), (reg_d, reg_hit), (cn_d, cn_hit)):
        for c6z, lst in src_d.items():
            j = c2j[c6z]
            tis = np.searchsorted(cutoff_arr, np.array(sorted(set(lst)), dtype=str), side="left")
            tis = tis[tis < T]
            if len(tis):
                np.add.at(mat[:, j], tis, 1.0)
    tox_7d = pd.DataFrame(tox_hit).rolling(7, min_periods=1).sum().to_numpy(dtype=np.float32)
    tox_30d = pd.DataFrame(tox_hit).rolling(30, min_periods=1).sum().to_numpy(dtype=np.float32)
    tox_90d = pd.DataFrame(tox_hit).rolling(90, min_periods=1).sum().to_numpy(dtype=np.float32)
    reg_30d = pd.DataFrame(reg_hit).rolling(30, min_periods=1).sum().to_numpy(dtype=np.float32)
    cn_5d = pd.DataFrame(cn_hit).rolling(5, min_periods=1).sum().to_numpy(dtype=np.float32)

    # 5. LHB + THS Youzi strictly shifted +1 day (visible starting day t+1, zero intraday leak!)
    lhb = pd.read_parquet(CLEAN_LHB_PARQ, columns=["date", "stock_code", "is_three", "TRADE_ID", "OPERATEDEPT_NAME", "BUY", "SELL", "NET", "side"])
    lhb["dt"] = lhb["date"].astype(str).str[:10]
    lhb = lhb[(lhb["dt"] >= dates[0]) & (lhb["dt"] < max_date) & (~lhb["OPERATEDEPT_NAME"].astype(str).isin(LHB_CAT_NAMES))].copy()
    lhb["ti_src"] = lhb["dt"].map(d2i)
    lhb["j"] = lhb["stock_code"].astype(str).str.zfill(6).map(c2j)
    lhb = lhb.dropna(subset=["ti_src", "j"])
    lhb["ti_eff"] = lhb["ti_src"].astype(np.int32) + 1
    lhb = lhb[lhb["ti_eff"] < T]
    lhb["j"] = lhb["j"].astype(np.int32)
    dept = lhb["OPERATEDEPT_NAME"].astype(str)
    lhb["is_lh"] = dept.str.contains(RE_LHASA, na=False)
    lhb["is_in"] = dept.str.contains(RE_INST, na=False)
    lhb["is_q"] = dept.str.contains(RE_QUANT, na=False)
    lhb["bv"] = lhb["BUY"].fillna(0.0); lhb["sv"] = lhb["SELL"].fillna(0.0); lhb["nv"] = lhb["NET"].fillna(lhb["bv"] - lhb["sv"])
    lhb_flag = np.zeros((T, N), dtype=np.float32)
    lhb_inst = np.zeros((T, N), dtype=np.float32)
    lhb_lhasa = np.zeros((T, N), dtype=np.float32)
    lhb_quant = np.zeros((T, N), dtype=np.float32)
    lhb_tot = np.zeros((T, N), dtype=np.float32)
    for (ti_e, j_v), g in lhb.groupby(["ti_eff", "j"], sort=False):
        lhb_flag[ti_e, j_v] = 1.0
        tb = float(g.loc[g["side"] == "B", "bv"].sum())
        lhb_lhasa[ti_e, j_v] = float(g.loc[(g["side"] == "B") & g["is_lh"], "bv"].sum()) / tb if tb > 0 else 0.0
        lhb_inst[ti_e, j_v] = float(g.loc[g["is_in"], "nv"].sum()) / 1e8
        lhb_quant[ti_e, j_v] = float(g.loc[g["is_q"], "nv"].sum()) / 1e8
        lhb_tot[ti_e, j_v] = float(g["nv"].sum()) / 1e8
    del lhb
    ths = pd.read_parquet(THS_YOUZI_PARQ, columns=["date", "stock_code", "cap_inflow", "org_inflow", "capital_icons_str"])
    ths["dt"] = ths["date"].astype(str).str[:10]
    ths = ths[(ths["dt"] >= dates[0]) & (ths["dt"] < max_date)].copy()
    ths["ti_e"] = ths["dt"].map(d2i) + 1
    ths["j"] = ths["stock_code"].astype(str).str.zfill(6).map(c2j)
    ths = ths.dropna(subset=["ti_e", "j"])
    ths = ths[ths["ti_e"] < T]
    ths_fam = np.zeros((T, N), dtype=np.float32)
    ths_cap = np.zeros((T, N), dtype=np.float32)
    for r in ths.itertuples(index=False):
        ti_e, j_v = int(r.ti_e), int(r.j)
        ths_cap[ti_e, j_v] = 0.0 if pd.isna(r.cap_inflow) else float(r.cap_inflow) / 1e8
        if RE_YOUZI.search(str(r.capital_icons_str or "")):
            ths_fam[ti_e, j_v] = 1.0
    del ths

    # 6. KPL plates + Concept business (< trade_date)
    kpl_cnt = np.zeros((T, N), dtype=np.float32)
    kpl_top3 = np.zeros((T, N), dtype=np.float32)
    with open(KPL_JSONL, encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            dt_s = str(o["date"])[:10]
            if dt_s > max_date or dt_s not in d2i:
                continue
            ti_k = d2i[dt_s]
            pl_list = [pl for pl in o.get("plates", []) if str(pl.get("plate", "")).strip() not in KPL_META_EXCLUDE and pl.get("stocks")]
            pl_list.sort(key=lambda x: -len(x["stocks"]))
            for rk, pl in enumerate(pl_list, 1):
                cnt_p = float(len(pl["stocks"]))
                for s in pl["stocks"]:
                    j_v = c2j.get(str(s[0]).strip().zfill(6)) if s and s[0] else None
                    if j_v is not None:
                        if cnt_p > kpl_cnt[ti_k, j_v]:
                            kpl_cnt[ti_k, j_v] = cnt_p
                        if rk <= 3:
                            kpl_top3[ti_k, j_v] = 1.0
    cb = pd.read_parquet(CONCEPT_PARQ, columns=["record_type", "pit_avail_date", "code", "gross_margin"])
    cb = cb[cb["pit_avail_date"].astype(str).str[:10] <= max_date].copy()
    cb["j"] = cb["code"].astype(str).str.zfill(6).map(c2j)
    cb = cb.dropna(subset=["j"])
    cb["ti"] = np.searchsorted(dates, cb["pit_avail_date"].astype(str).str[:10].to_numpy(dtype=str), side="right")
    cb = cb[cb["ti"] < T]
    cb_add = np.zeros((T, N), dtype=np.float32)
    cb_ir = np.zeros((T, N), dtype=np.float32)
    m_add = cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT"
    m_ir = cb["record_type"] == "IR_REPORT_CONCEPT_MENTION_PIT"
    cb_add[cb.loc[m_add, "ti"].to_numpy(np.int32), cb.loc[m_add, "j"].to_numpy(np.int32)] = 1.0
    cb_ir[cb.loc[m_ir, "ti"].to_numpy(np.int32), cb.loc[m_ir, "j"].to_numpy(np.int32)] = 1.0
    del cb

    arrays: dict[str, Any] = {
        "sw2": swf["sw2"], "sw2_n": swf["sw2_n"], "sw2_ew": swf["sw2_ew"], "sw2_up": swf["sw2_up"],
        "sw2_disp": swf["sw2_disp"], "sw2_zt": swf["sw2_zt"], "sw2_zt5": swf["sw2_zt5"],
        "sw2_r3": swf["sw2_r3"], "sw2_r5": swf["sw2_r5"], "sw2_r10": swf["sw2_r10"], "sw2_rank_r5": swf["sw2_rank_r5"],
        **{f"fs_{k}": v for k, v in swf["flash_sw2"].items()},
        **{f"fr_{k}": v for k, v in swf["flash_reg"].items()},
        "rzye_yi": rzye_yi, "rzmre_yi": rzmre_yi, "rzjme_yi": rzjme_yi, "rqye_yi": rqye_yi, "rzyezb": rzyezb,
        "roe_pit": f_mats["WEIGHTAVG_ROE"], "ystz_pit": f_mats["YSTZ"], "sjltz_pit": f_mats["SJLTZ"],
        "xsmll_pit": f_mats["XSMLL"], "mgjyxjje_pit": f_mats["MGJYXJJE"],
        "pre_bull_30d": pre_bull_30d, "pre_bear_30d": pre_bear_30d,
        "tox_7d": tox_7d, "tox_30d": tox_30d, "tox_90d": tox_90d, "reg_30d": reg_30d, "cn_5d": cn_5d,
        "lhb_flag": lhb_flag, "lhb_inst": lhb_inst, "lhb_lhasa": lhb_lhasa, "lhb_quant": lhb_quant,
        "lhb_tot": lhb_tot, "ths_fam": ths_fam, "ths_cap": ths_cap,
        "kpl_cnt": kpl_cnt, "kpl_top3": kpl_top3,
        "cb_add_90d": pd.DataFrame(cb_add).rolling(90, min_periods=1).max().to_numpy(dtype=np.float32),
        "cb_ir_30d": pd.DataFrame(cb_ir).rolling(30, min_periods=1).max().to_numpy(dtype=np.float32),
    }
    np.savez(npz_path, **arrays)
    meta_path.write_text(json.dumps({"sw2_names": swf["sw2_names"], "unk2": swf["unk2"]}), encoding="utf-8")
    print(f"[AuxPanel Built] saved {npz_path.name} in {time.time()-t0:.1f}s.")
    arrays.update({"sw2_names": swf["sw2_names"], "unk2": swf["unk2"]})
    return arrays


if __name__ == "__main__":
    d = build_core_panel(use_cache=True)
    a = build_aux_panel(d, use_cache=False)
    print("Aux keys:", len(a), "sw2_ew shape:", a["sw2_ew"].shape)
