#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l44b_paired.py — Top-1 Paired-Diff & Trade-Diff audit helpers (anti-slot-domino)."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from l44b_common import B1_SPEC, CUTOFF_924_HI, CUTOFF_924_LO, EX_C6, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO
from w10_sim_engine import eval_single_signal_exit


def compute_top1_paired_diff(
    px: dict[str, Any], df: pd.DataFrame, ds: np.ndarray, tie: np.ndarray, gap: np.ndarray,
    sc_e0: np.ndarray, hd_e0: np.ndarray, br_e0: np.ndarray,
    sc_new: np.ndarray, hd_new: np.ndarray, br_new: np.ndarray,
    include_vault: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compare daily Top-1 picks of challenger vs E0 on every signal day using exact E0 exit."""
    thr, lo_g, hi_g = float(B1_SPEC["thr"]), float(B1_SPEC["min_gap"]), float(B1_SPEC["max_gap"])
    g_ok = np.isfinite(gap) & (gap >= lo_g) & (gap <= hi_g)
    m_e0 = g_ok & np.isfinite(sc_e0) & (sc_e0 >= thr)
    m_nw = g_ok & np.isfinite(sc_new) & (sc_new >= thr)
    if not include_vault:
        m_e0 &= ds <= VAL_HI
        m_nw &= ds <= VAL_HI

    def _top1_df(msk: np.ndarray, sc_v: np.ndarray, hd_v: np.ndarray, br_v: np.ndarray) -> pd.DataFrame:
        if not msk.any():
            return pd.DataFrame(columns=["ds", "ent", "jj", "hd", "br", "code", "sc"])
        sub = pd.DataFrame({
            "ds": ds[msk], "sc": sc_v[msk], "tie": tie[msk],
            "ent": df["sig_ti"].to_numpy(np.int32)[msk] + 1,
            "jj": df["j"].to_numpy(np.int32)[msk],
            "hd": hd_v[msk], "br": br_v[msk],
            "code": df["code6"].astype(str).str.zfill(6).to_numpy()[msk],
        })
        return sub.sort_values(["ds", "sc", "tie", "code"], ascending=[True, False, False, True], kind="mergesort").groupby("ds", sort=True).first().reset_index()

    t_old = _top1_df(m_e0, sc_e0, hd_e0, br_e0)
    t_new = _top1_df(m_nw, sc_new, hd_new, br_new)
    mg = pd.merge(t_old, t_new, on="ds", how="outer", suffixes=("_o", "_n")).sort_values("ds").reset_index(drop=True)
    if not include_vault:
        mg = mg[mg["ds"] <= VAL_HI].reset_index(drop=True)

    has_o = mg["jj_o"].notna().to_numpy()
    has_n = mg["jj_n"].notna().to_numpy()
    ro = np.zeros(len(mg), dtype=np.float64)
    rn = np.zeros(len(mg), dtype=np.float64)
    if has_o.any():
        ro_s, _ = eval_single_signal_exit(px, mg.loc[has_o, "ent_o"].to_numpy(np.int32), mg.loc[has_o, "jj_o"].to_numpy(np.int32), mg.loc[has_o, "hd_o"].to_numpy(np.int16), EX_C6)
        ro[has_o] = np.nan_to_num(ro_s, nan=0.0)
    if has_n.any():
        rn_s, _ = eval_single_signal_exit(px, mg.loc[has_n, "ent_n"].to_numpy(np.int32), mg.loc[has_n, "jj_n"].to_numpy(np.int32), mg.loc[has_n, "hd_n"].to_numpy(np.int16), EX_C6)
        rn[has_n] = np.nan_to_num(rn_s, nan=0.0)
    mg["ret_o"] = ro; mg["ret_n"] = rn; mg["diff"] = rn - ro
    same_pick = has_o & has_n & (mg["jj_o"].fillna(-1).to_numpy(np.int32) == mg["jj_n"].fillna(-2).to_numpy(np.int32))
    mg["changed"] = ~same_pick

    def _sl(msk: np.ndarray) -> dict[str, Any]:
        if not msk.any():
            return {"n_days": 0, "n_chg": 0, "better": 0, "worse": 0, "chg_wr_pct": 0.0, "d_all_bps": 0.0, "d_chg_pct": 0.0, "d_chg_ex1_pct": 0.0, "old_chg_pct": 0.0, "new_chg_pct": 0.0, "old_wr_chg": 0.0, "new_wr_chg": 0.0}
        d_sub = mg.loc[msk, "diff"].to_numpy(float)
        chg_m = msk & mg["changed"].to_numpy()
        n_chg = int(chg_m.sum())
        dc = mg.loc[chg_m, "diff"].to_numpy(float)
        oc = mg.loc[chg_m, "ret_o"].to_numpy(float)
        nc = mg.loc[chg_m, "ret_n"].to_numpy(float)
        ex1 = float(np.mean(np.delete(dc, np.argmax(dc)))) if n_chg > 1 else (float(np.mean(dc)) if n_chg else 0.0)
        return {
            "n_days": int(msk.sum()), "n_chg": n_chg,
            "better": int((dc > 1e-6).sum()), "worse": int((dc < -1e-6).sum()),
            "chg_wr_pct": round(float((dc > 1e-6).mean() * 100.0), 2) if n_chg else 0.0,
            "d_all_bps": round(float(np.mean(d_sub) * 1e4), 2),
            "d_chg_pct": round(float(np.mean(dc) * 100.0), 3) if n_chg else 0.0,
            "d_chg_ex1_pct": round(ex1 * 100.0, 3),
            "old_chg_pct": round(float(np.mean(oc) * 100.0), 3) if n_chg else 0.0,
            "new_chg_pct": round(float(np.mean(nc) * 100.0), 3) if n_chg else 0.0,
            "old_wr_chg": round(float((oc > 0).mean() * 100.0), 2) if n_chg else 0.0,
            "new_wr_chg": round(float((nc > 0).mean() * 100.0), 2) if n_chg else 0.0,
        }

    ds_m = mg["ds"].astype(str).to_numpy()
    m_is = (ds_m >= IS_LO) & (ds_m <= IS_HI)
    m_val = (ds_m >= VAL_LO) & (ds_m <= VAL_HI) & (~((ds_m >= CUTOFF_924_LO) & (ds_m <= CUTOFF_924_HI)))
    m_iv = m_is | m_val
    out = {"is": _sl(m_is), "val_ex924": _sl(m_val), "iv": _sl(m_iv)}
    if include_vault:
        m_vlt = (ds_m >= VLT_LO) & (ds_m <= VLT_HI)
        out["vault"] = _sl(m_vlt)
    return out, mg
