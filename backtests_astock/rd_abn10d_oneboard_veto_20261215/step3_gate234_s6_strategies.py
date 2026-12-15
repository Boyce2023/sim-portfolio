#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_gate234_s6_strategies.py — Gate 2/3/4 across all 13 S6.0 strategies + dropped-trade dissection."""
from __future__ import annotations

import gc
import json
import os
import pickle
import sys
import time
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_abn10d_oneboard_veto_20261215"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
ABN_PQ = OUT_DIR / "sfc_abn_spaces_2021_2026.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"
W4D_CACHE = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation/w4d_s5_plus_cache.pkl"
S5_CACHE = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_p13_baseline_cache.pkl"
W2A_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
W2C_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2c_high_special_ablation_merge"
RD_V3 = SIM / "backtests_astock/rd_subacct_v3_opt_20261214"


def _zt_px(pc: float, is_20: bool, is_st: bool) -> float:
    if not (np.isfinite(pc) and pc > 0):
        return np.nan
    mult = Decimal("1.05") if is_st else (Decimal("1.20") if is_20 else Decimal("1.10"))
    return float((Decimal(str(round(pc, 4))) * mult).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _load_lookups(codes: set[str]) -> tuple[dict[tuple[str, str], tuple[float, float]], dict[tuple[str, str], dict[str, Any]]]:
    clean = sorted({c.zfill(6) for c in codes if c.strip().isdigit()})
    abn = pq.read_table(ABN_PQ, columns=["date", "code6", "sp10", "sp30"], filters=[("code6", "in", clean)]).to_pandas()
    abn_lu = {(str(r.date)[:10], str(r.code6).zfill(6)): (float(r.sp10), float(r.sp30)) for r in abn.itertuples(index=False)}
    del abn

    cols = ["date", "code6", "mkt", "is_st", "high", "close", "pre_close", "is_zt", "zdjk_active", "reg_letter_10d"]
    sfc = pq.read_table(SFC_PQ, columns=cols, filters=[("code6", "in", clean)]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc_lu: dict[tuple[str, str], dict[str, Any]] = {}
    for r in sfc.itertuples(index=False):
        is20 = str(r.mkt) == "20cm"
        is_st = bool(r.is_st)
        pc = float(r.pre_close or 0.0)
        hi = float(r.high or 0.0)
        seal = bool(r.is_zt)
        lim = 0.05 if is_st else (0.20 if is20 else 0.10)
        zpx = _zt_px(pc, is20, is_st)
        hit = bool(seal or (pc > 0 and np.isfinite(zpx) and hi >= zpx - 0.011 and (hi / pc - 1.0) >= (lim - 0.006)))
        sfc_lu[(r.date, r.code6)] = {
            "seal": seal, "hit_zt": hit, "zb": bool(hit and (not seal)),
            "zdjk": bool(r.zdjk_active), "letter": int(r.reg_letter_10d or 0),
        }
    del sfc
    gc.collect()
    return abn_lu, sfc_lu


def _attach_abn_and_seal(df: pd.DataFrame, abn_lu: dict, sfc_lu: dict, sig_col: str = "sig_date") -> pd.DataFrame:
    out = df.copy().reset_index(drop=True)
    sp10_v, sp30_v, seal_v, hit_v, zb_v = [], [], [], [], []
    for r in out.itertuples(index=False):
        sd = str(getattr(r, sig_col))[:10]
        bd = str(r.buy_date)[:10]
        parts = [p.strip().zfill(6) for p in str(r.code6).split("|") if p.strip()]
        s10s = [abn_lu[(sd, p)][0] for p in parts if (sd, p) in abn_lu]
        s30s = [abn_lu[(sd, p)][1] for p in parts if (sd, p) in abn_lu]
        sp10_v.append(min(s10s) if s10s else np.nan)
        sp30_v.append(min(s30s) if s30s else np.nan)
        sf_b = [sfc_lu.get((bd, p), {}) for p in parts]
        seal_v.append(all(x.get("seal", False) for x in sf_b) if sf_b else False)
        hit_v.append(any(x.get("hit_zt", False) for x in sf_b) if sf_b else False)
        zb_v.append(any(x.get("zb", False) for x in sf_b) if sf_b else False)
    out["sp10_ex"] = sp10_v
    out["sp30_ex"] = sp30_v
    out["buy_seal"] = seal_v
    out["buy_hit_zt"] = hit_v
    out["buy_zb"] = zb_v
    return out


def _single_slot_sim(sub: pd.DataFrame, cal: list[str], ret_col: str = "net_ret") -> dict[str, Any]:
    if sub.empty:
        return {"n_slot": 0, "nav_all": 1.0, "nav_2124": 1.0, "nav_25": 1.0, "nav_26": 1.0, "nav_26h2": 1.0, "mdd_all%": 0.0}
    s = sub.sort_values(["buy_date", "score", "code6"], ascending=[True, False, True], kind="mergesort").drop_duplicates("buy_date", keep="first")
    taken, cur_ed = [], ""
    for r in s.itertuples(index=False):
        bd = str(r.buy_date)[:10]
        if not cur_ed or bd > cur_ed:
            taken.append(r)
            cur_ed = str(r.exit_date)[:10]
    tdf = pd.DataFrame(taken)
    if tdf.empty:
        return {"n_slot": 0, "nav_all": 1.0, "nav_2124": 1.0, "nav_25": 1.0, "nav_26": 1.0, "nav_26h2": 1.0, "mdd_all%": 0.0}
    d2i = {d: i for i, d in enumerate(cal)}
    dr = np.zeros(len(cal), dtype=float)
    has_mtm = "mtm_pairs_json" in tdf.columns
    for r in tdf.itertuples(index=False):
        if has_mtm and pd.notna(r.mtm_pairs_json) and str(r.mtm_pairs_json).strip():
            segs = json.loads(r.mtm_pairs_json) if isinstance(r.mtm_pairs_json, str) else r.mtm_pairs_json
            for ds, m in segs:
                i_d = d2i.get(str(ds)[:10])
                if i_d is not None:
                    dr[i_d] = float(m) - 1.0
        else:
            i_d = d2i.get(str(r.exit_date)[:10])
            if i_d is not None:
                dr[i_d] = float(getattr(r, ret_col))

    def _win(lo: str, hi: str) -> tuple[float, float]:
        idx = [i for i, d in enumerate(cal) if lo <= d <= hi]
        if not idx:
            return 1.0, 0.0
        eq = np.cumprod(1.0 + dr[idx])
        pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
        return round(float(eq[-1]), 4), round(float(np.min(eq / pk - 1.0) * 100.0), 2)

    n_all, m_all = _win(cal[0], cal[-1])
    n_21, _ = _win("2021-01-04", "2024-12-31")
    n_25, _ = _win("2025-01-01", "2025-12-31")
    n_26, _ = _win("2026-01-01", cal[-1])
    n_26h2, _ = _win("2026-07-01", cal[-1])
    return {"n_slot": len(tdf), "nav_all": n_all, "nav_2124": n_21, "nav_25": n_25, "nav_26": n_26, "nav_26h2": n_26h2, "mdd_all%": m_all}


def _collect_s6_strategies() -> tuple[dict[str, tuple[str, bool, pd.DataFrame]], list[str]]:
    w4d = pickle.load(open(W4D_CACHE, "rb"))
    s5c = pickle.load(open(S5_CACHE, "rb"))
    cal = sorted(set(s5c["cal_h"]) | set(s5c["cal_l"]) | set(pd.date_range("2021-01-04", "2026-12-14").strftime("%Y-%m-%d")))
    # Better: use exact SFC calendar from IDX_JSON
    idx_raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))
    cal = sorted(d for d in idx_raw["sh000300"].keys() if "2021-01-04" <= d <= "2026-12-14")

    v2, v3 = w4d["v2_plus_a"].copy(), w4d["v3_plus_a"].copy()
    v2["ep"], v3["ep"] = "M2", "M3"
    m10 = pd.concat([v2, v3], ignore_index=True)
    m10["sig_date"] = m10["sig_date"].astype(str).str[:10]
    m10["buy_date"] = m10["buy_date"].astype(str).str[:10]
    m10["exit_date"] = m10["exit_date"].astype(str).str[:10]
    m10["code6"] = m10["code6"].astype(str).str.zfill(6)
    m10 = m10[~m10["is_untrig"].fillna(False)].copy()
    m10["gross_ret"] = (1.0 + m10["net_ret"].astype(float)) / 0.992 - 1.0
    m10["ret_80"] = m10["net_ret"].astype(float)
    m10["ret_120"] = (1.0 + m10["gross_ret"]) * 0.988 - 1.0

    # Role classification per prompt
    roles_main = [
        ("s_1to2", "连板追高/打板", False),
        ("s_2to3", "连板追高/打板", False),
        ("s_3to4", "连板追高/打板", False),
        ("s_4to5", "连板追高/打板", False),
        ("s_5ban", "连板追高/打板", False),
        ("s_20cm_l4_v11", "连板追高/打板(20cm)", True),
        ("s_20cm_l2_inst", "连板追高/打板(20cm)", True),
        ("s_20cm_l1_lowopen", "连板追高/打板(20cm)", True),
        ("s_high", "低吸/首阴/反攻", False),
        ("s_fangong", "低吸/首阴/反攻", True),
    ]
    out: dict[str, tuple[str, bool, pd.DataFrame]] = {}
    for sid, rgrp, is20 in roles_main:
        sub = m10[m10["sid"] == sid].copy()
        if "exit_reason" not in sub.columns:
            sub["exit_reason"] = ""
        out[sid] = (rgrp, is20, sub)

    # Load s_duli_20cm, s_duli_4b, s_abn12
    def _prep_v3(path: Path, sid_name: str, mtm_80: bool = True) -> pd.DataFrame:
        d = pd.read_parquet(path).copy()
        d["sid"] = sid_name
        d["code6"] = d["code6"].astype(str).str.zfill(6)
        d["buy_date"] = d["buy_date"].astype(str).str[:10]
        d["sig_date"] = d["sig_date"].astype(str).str[:10]
        d["exit_date"] = d["exit_date"].astype(str).str[:10]
        d["ret_80"] = d["net_ret_080"].astype(float)
        d["ret_120"] = d["net_ret_120"].astype(float)
        d["net_ret"] = d["ret_80"]
        if "score" not in d.columns:
            d["score"] = 0.0
        if "exit_reason" not in d.columns:
            d["exit_reason"] = ""
        if "space_10d100_t1" not in d.columns:
            d["space_10d100_t1"] = np.nan
        return d

    d20 = _prep_v3(RD_V3 / "track3_20cm_4b/duli20cm/opt_trades.parquet", "s_duli_20cm")
    d20["score"] = d20["rank_score"].astype(float)
    out["s_duli_20cm"] = ("连板追高/打板(20cm)", True, d20)

    d4b = _prep_v3(RD_V3 / "track3_20cm_4b/duli4b/opt_trades.parquet", "s_duli_4b")
    out["s_duli_4b"] = ("低吸/首阴/尾盘(豁免对照)", False, d4b)

    abn = _prep_v3(RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet", "s_abn12")
    out["s_abn12"] = ("控异动低吸(明确豁免)", False, abn)
    return out, cal


def _run_rank2_and_ortho(abn_lu: dict, sfc_lu: dict) -> None:
    """Check Rank #2 replacement in W2A/shigh/unified_all11 & Gate 4 orthogonality."""
    # 1. Rank #2 check on days where Rank #1 is hit by sp10_ex <= thr
    w4d = pickle.load(open(W4D_CACHE, "rb"))
    m10 = pd.concat([w4d["v2_plus_a"], w4d["v3_plus_a"]], ignore_index=True)
    m10 = m10[~m10["is_untrig"].fillna(False)].copy()
    m10["sig_date"] = m10["sig_date"].astype(str).str[:10]
    m10["buy_date"] = m10["buy_date"].astype(str).str[:10]
    m10["code6"] = m10["code6"].astype(str).str.zfill(6)
    m10 = _attach_abn_and_seal(m10, abn_lu, sfc_lu)

    u11 = pd.read_parquet(SIM / "backtests_astock/rd_abnormal_timeline_all11_20261209/unified_all11_with_abn.parquet")
    u11["sig_date"] = u11["sig_date"].astype(str).str[:10]
    u11["buy_date"] = u11["buy_date"].astype(str).str[:10]
    u11["code6"] = u11["code6"].astype(str).str.zfill(6)
    u11_c = u11[u11["is_pass"].fillna(True) & (u11["strategy"] != "s_fangong")].copy()

    # Load exact sp10/sp30 for u11_c + w2a
    extra_codes = set(u11_c["code6"])
    w2a_dfs = {}
    for sname, fn, key in [("2to3", "w2a_2to3_data.pkl", "df_h"), ("3to4", "w2a_3to4_data.pkl", "df_all"), ("4to5", "w2a_4to5_data.pkl", "df_all")]:
        d = pickle.load(open(W2A_DIR / "_cache" / fn, "rb"))
        df_w = d[key].copy()
        df_w["c6"] = df_w["c6"].astype(str).str.zfill(6)
        extra_codes.update(df_w["c6"])
        w2a_dfs[sname] = (df_w, d.get("atom_cols", []))

    sh = pickle.load(open(W2C_DIR / "_cache/shigh_119_sim.pkl", "rb")).copy()
    sh["c6"] = sh["code6" if "code6" in sh.columns else "code"].astype(str).str.zfill(6)
    sh["sd"] = sh["sig_date" if "sig_date" in sh.columns else "d1"].astype(str).str[:10]
    extra_codes.update(sh["c6"])

    abn_x = pq.read_table(ABN_PQ, columns=["date", "code6", "sp10", "sp30"], filters=[("code6", "in", sorted(extra_codes))]).to_pandas()
    lu_x = {(str(r.date)[:10], str(r.code6).zfill(6)): (float(r.sp10), float(r.sp30)) for r in abn_x.itertuples(index=False)}
    del abn_x

    # Check Rank #2 availability in u11_c on days where S6.0 rk1 is cut (10cm <=15%, 20cm <=24%)
    rk2_rows = []
    for r in m10.itertuples(index=False):
        is20 = str(r.sid).startswith("s_20cm")
        thr_hi = 24.0 if is20 else 15.0
        if pd.notna(r.sp10_ex) and float(r.sp10_ex) <= thr_hi:
            same_day = u11_c[(u11_c["strategy"] == r.sid) & (u11_c["buy_date"] == r.buy_date) & (u11_c["code6"] != r.code6)]
            alts = []
            for ar in same_day.itertuples(index=False):
                s10, s30 = lu_x.get((ar.sig_date, ar.code6), (np.nan, np.nan))
                alts.append(f"{ar.code6}({ar.name}:sp10={s10:.1f}%,r80={ar.ret_80*100:+.1f}%)")
            rk2_rows.append({
                "buy_date": r.buy_date, "sid": r.sid, "rk1_code": r.code6, "rk1_name": r.name,
                "rk1_sp10": round(float(r.sp10_ex), 2), "rk1_ret80%": round(float(r.net_ret) * 100.0, 2),
                "n_rank2_cands": len(alts), "rank2_details": " | ".join(alts),
            })
    pd.DataFrame(rk2_rows).to_csv(OUT_DIR / "gate2_rank2_replacement_check.csv", index=False)

    # Gate 4 Orthogonality: (1) vs A3/A4/A1/A2 in u11_c and in m10; (2) vs atom_cols in w2a & shigh
    ortho_rows = []
    # In S6.0 m10 (excl fangong)
    m10_s = m10[m10["sid"] != "s_fangong"].copy()
    is20_m = m10_s["sid"].str.startswith("s_20cm").to_numpy(bool)
    veto_1b = np.where(is20_m, m10_s["sp10_ex"] <= 20.0, m10_s["sp10_ex"] <= 10.0)
    a4_near = (m10_s["sp30_ex"] <= 25.0).to_numpy(bool)
    a4_strict = (m10_s["sp30_ex"] <= 18.0).to_numpy(bool)
    for nm, bvec in [("A4_strict_le18", a4_strict), ("A4_near_le25", a4_near), ("A2_reg_letter", m10_s["reg_letter_10d"].fillna(0).to_numpy() > 0)]:
        inter = int((veto_1b & bvec).sum())
        union = int((veto_1b | bvec).sum())
        corr = float(np.corrcoef(veto_1b.astype(float), bvec.astype(float))[0, 1]) if bvec.std() > 0 else 0.0
        ortho_rows.append({"scope": "S6_Main_Pool", "atom_col": nm, "n_veto1b": int(veto_1b.sum()), "n_other": int(bvec.sum()), "inter": inter, "jaccard": round(inter / max(union, 1), 4), "corr": round(corr, 4)})

    # In W2A 2to3 / 3to4 / 4to5 vs atom_cols & A4
    for sname, (df_w, acols) in w2a_dfs.items():
        sd_col = "sig_date" if "sig_date" in df_w.columns else None
        if sd_col is None:
            continue
        sp10_w = np.array([lu_x.get((str(sd)[:10], str(c).zfill(6)), (100.0, 200.0))[0] for sd, c in zip(df_w[sd_col], df_w["c6"])])
        sp30_w = np.array([lu_x.get((str(sd)[:10], str(c).zfill(6)), (100.0, 200.0))[1] for sd, c in zip(df_w[sd_col], df_w["c6"])])
        v_w = (sp10_w > 0.0) & (sp10_w <= 10.0)
        a4_w = sp30_w <= 18.0
        inter_a4 = int((v_w & a4_w).sum())
        ortho_rows.append({"scope": f"W2A_{sname}", "atom_col": "A4_sp30<=18", "n_veto1b": int(v_w.sum()), "n_other": int(a4_w.sum()), "inter": inter_a4, "jaccard": round(inter_a4 / max(int((v_w | a4_w).sum()), 1), 4), "corr": round(float(np.corrcoef(v_w.astype(float), a4_w.astype(float))[0, 1]) if (v_w.std() > 0 and a4_w.std() > 0) else 0.0, 4)})
        for col in acols:
            if col not in df_w.columns:
                continue
            av = pd.to_numeric(df_w[col], errors="coerce").fillna(0.0).to_numpy(float)
            if v_w.std() < 1e-12 or av.std() < 1e-12:
                continue
            r = float(np.corrcoef(v_w.astype(float), av)[0, 1])
            ab = av != 0.0
            inter = int((v_w & ab).sum())
            union = int((v_w | ab).sum())
            ortho_rows.append({"scope": f"W2A_{sname}", "atom_col": col, "n_veto1b": int(v_w.sum()), "n_other": int(ab.sum()), "inter": inter, "jaccard": round(inter / max(union, 1), 4), "corr": round(r, 4)})

    pd.DataFrame(ortho_rows).sort_values(["scope", "corr"], key=lambda s: s.abs() if s.name == "corr" else s, ascending=[True, False]).to_csv(OUT_DIR / "gate4_orthogonality.csv", index=False)


def main() -> None:
    t0 = time.time()
    strats, cal = _collect_s6_strategies()
    codes: set[str] = set()
    for _, _, df in strats.values():
        for c6_raw in df["code6"].astype(str):
            for p in c6_raw.split("|"):
                if p.strip().isdigit():
                    codes.add(p.strip().zfill(6))

    abn_lu, sfc_lu = _load_lookups(codes)

    plateau_rows, drop_rows = [], []
    for sid, (rgrp, is20, df_raw) in strats.items():
        df = _attach_abn_and_seal(df_raw, abn_lu, sfc_lu)
        # Apply active A3>0 & A4>18 reference vs baseline
        thrs = [0.0, 6.0, 8.0, 10.0, 12.0, 15.0, 16.0, 20.0, 24.0] if is20 else [0.0, 6.0, 8.0, 10.0, 12.0, 15.0]
        base_m = _single_slot_sim(df, cal, "ret_80")
        base_120 = _single_slot_sim(df, cal, "ret_120")

        # Export all marginal dropped trades up to max threshold (24% for 20cm, 15% for 10cm)
        max_thr = 24.0 if is20 else 15.0
        marg_drop = df[df["sp10_ex"].fillna(100.0) <= max_thr].sort_values(["buy_date", "code6"])
        for r in marg_drop.itertuples(index=False):
            drop_rows.append({
                "strategy": sid, "role_group": rgrp, "mkt": "20cm" if is20 else "10cm",
                "buy_date": r.buy_date, "sig_date": r.sig_date, "exit_date": r.exit_date,
                "code6": r.code6, "name": r.name,
                "sp10_exact": round(float(r.sp10_ex), 2), "sp30_exact": round(float(r.sp30_ex), 2),
                "sp10_cache": round(float(r.space_10d100_t1), 2) if (hasattr(r, "space_10d100_t1") and pd.notna(r.space_10d100_t1)) else np.nan,
                "buy_hit_zt": bool(r.buy_hit_zt), "buy_zt_sealed": bool(r.buy_seal), "buy_zb": bool(r.buy_zb),
                "ret_80bps%": round(float(r.ret_80) * 100.0, 2), "ret_120bps%": round(float(r.ret_120) * 100.0, 2),
                "exit_reason": str(getattr(r, "exit_reason", "") or ""),
            })

        for thr in thrs:
            label = "00_BASE" if thr == 0.0 else f"VETO_sp10<={int(thr)}%"
            if thr == 0.0:
                kept = df
                dropped = df.iloc[0:0]
            else:
                m_drop = df["sp10_ex"].fillna(100.0) <= thr
                kept = df[~m_drop]
                dropped = df[m_drop]
            sm = _single_slot_sim(kept, cal, "ret_80")
            sm120 = _single_slot_sim(kept, cal, "ret_120")
            dr80 = dropped["ret_80"].to_numpy(float) * 100.0
            kr80 = kept["ret_80"].to_numpy(float) * 100.0
            plateau_rows.append({
                "strategy": sid, "role_group": rgrp, "mkt": "20cm" if is20 else "10cm",
                "variant": label, "thr%": thr,
                "n_cand": len(kept), "drop_n": len(dropped),
                "drop_seal_n": int(dropped["buy_seal"].sum()) if len(dropped) else 0,
                "drop_zb_n": int(dropped["buy_zb"].sum()) if len(dropped) else 0,
                "drop_wr%": round(float((dr80 > 0).mean() * 100.0), 1) if len(dr80) else np.nan,
                "drop_avg80%": round(float(dr80.mean()), 2) if len(dr80) else np.nan,
                "drop_med80%": round(float(np.median(dr80)), 2) if len(dr80) else np.nan,
                "drop_max80%": round(float(dr80.max()), 2) if len(dr80) else np.nan,
                "drop_min80%": round(float(dr80.min()), 2) if len(dr80) else np.nan,
                "keep_wr%": round(float((kr80 > 0).mean() * 100.0), 1) if len(kr80) else np.nan,
                "keep_avg80%": round(float(kr80.mean()), 2) if len(kr80) else np.nan,
                "slot_n": sm["n_slot"], "nav80_2124": sm["nav_2124"], "nav80_25": sm["nav_25"],
                "nav80_26": sm["nav_26"], "nav80_26h2": sm["nav_26h2"], "nav80_5Y": sm["nav_all"],
                "mdd80_5Y%": sm["mdd_all%"], "nav120_5Y": sm120["nav_all"],
                "base_nav80_5Y": base_m["nav_all"], "base_nav120_5Y": base_120["nav_all"],
            })

    pd.DataFrame(plateau_rows).to_csv(OUT_DIR / "gate23_strategy_plateau.csv", index=False)
    pd.DataFrame(drop_rows).to_csv(OUT_DIR / "gate2_dropped_trades_detail.csv", index=False)
    _run_rank2_and_ortho(abn_lu, sfc_lu)
    print(f"[Gate2/3/4 DONE in {time.time()-t0:.1f}s] plateau={len(plateau_rows)}, dropped_rows={len(drop_rows)}", flush=True)


if __name__ == "__main__":
    main()
