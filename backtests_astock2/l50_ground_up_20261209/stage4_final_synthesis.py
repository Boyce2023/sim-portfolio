#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""stage4_final_synthesis.py — Combine L5_CORE_CLEAN + F2/F4, test NPOL2 ordering, & emit D15 summary."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
if str(OUT) not in sys.path:
    sys.path.insert(0, str(OUT))

import l50_referee as ref
import l50_referee_ext as rext
from l50_px_builder import load_l50_px
import stage3_architectures as s3
import stage4_l50_modules as s4a
import stage4_orthogonal_fillers as s4b


def _make_empty_fill(df: pd.DataFrame, core: dict[str, Any], fsp: dict[str, Any]) -> dict[str, Any]:
    gap = df["t1_open_gap_pct"].to_numpy()
    buy_std = (df["buyable_t1o"].to_numpy() == 1) & (gap >= -2.0) & (gap <= 4.5)
    c_sc, c_hd, c_tr, c_tie = core["sc"], core["hd"], core["tr"], core["tie"]
    core_ok = (c_sc >= 95.0) & buy_std
    core_dates = set(df.loc[core_ok, "date"].astype(str))
    m_empty = ~df["date"].astype(str).isin(core_dates).to_numpy()
    f_sc = fsp["sc"]
    m_f = m_empty & (f_sc >= 95.0) & (gap >= fsp["slo"]) & (gap <= fsp["shi"])
    sc = np.where(core_ok, c_sc, np.where(m_f, f_sc, -1e9))
    hd = np.where(core_ok, c_hd, fsp["hd"]).astype(np.int16)
    tr = np.where(core_ok, c_tr, 0).astype(np.int32)
    tie = np.where(core_ok, c_tie, 0.0 if fsp["tie"] is None else fsp["tie"]).astype(np.float64)
    er = None if fsp["er"] is None else np.where(core_ok, np.nan, fsp["er"])
    ed = None if fsp["ed"] is None else np.where(core_ok, -1, fsp["ed"]).astype(np.int16)
    return {
        "sc": sc, "hd": hd, "tr": tr, "tie": tie, "veto": None,
        "slo": min(-2.0, fsp["slo"]), "shi": max(4.5, fsp["shi"]), "er": er, "ed": ed,
    }


def _apply_core_pre_npol2(df: pd.DataFrame, bun: dict[str, Any]) -> dict[str, Any]:
    """Same as L5_CORE_CLEAN, except n_pol>=2 is checked BEFORE microcap strict_kick & unclamping."""
    dates = df["date"].astype(str).to_numpy()
    sc48 = df["sc_l48"].to_numpy(np.float64)
    if (sc48 > -1e8).sum() == 0:
        sc_raw = bun["sc_l48_recon_clamped"].copy()
        br = bun["br_recon"].copy()
        tr, hd, tie = bun["tr_recon"].copy(), bun["hd_recon"].copy(), bun["tie_recon"].copy()
        sc_raw = np.where(br == "ROT", -1e9, sc_raw)
        keep_d = df["date"].isin(df.loc[(br == "POL") & (sc_raw >= 95.0), "date"].value_counts().loc[lambda s: s >= 2].index).to_numpy()
        sc = np.where((br == "POL") & (sc_raw >= 95.0) & (~keep_d), -1e9, bun["sc_l48_recon_unclamped"].copy())
        sc = np.where(br == "ROT", -1e9, sc)
    else:
        base = s4a._compute_base_l5_c0(df, bun, keep_rot=False)
        sc, br, tr, hd, tie = base["sc"].copy(), base["br"], base["tr"], base["hd"], base["tie"]
    amt_yi = df["amt_yi"].to_numpy(np.float64)
    abps = df["abps"].to_numpy(np.float64)
    b_cnt = df["brok_cnt_90d"].to_numpy(np.float64)
    fc_full = df["fund_full_cnt"].to_numpy(np.float64)
    zsxq_win = dates >= "2025-05-15"
    z_gap, z_c30 = df["zsxq_gap"].to_numpy(np.float64), df["zsxq_cnt30"].to_numpy(np.float64)
    strict_kick = (abps < 3.5) & (((b_cnt == 0.0) & (fc_full < 30.0)) | (zsxq_win & ((z_gap > 14.0) | (z_c30 < 3.0))))
    sc = np.where((br == "POL") & strict_kick, -1e9, sc)
    sc[(br == "POL") & (sc >= 95.0) & (amt_yi > 180.0)] -= 3.0
    sv30 = (bun["sv_org_30d"] >= 20) | (bun["sv_cnt_30d"] >= 2)
    sc[(br == "US") & (sc >= 88.0) & sv30] += 4.0
    sc[(br == "POL") & (sc >= 95.0) & (bun["bt_inst_rfm_pct_60d"] > 0.5)] += 3.0
    sil = zsxq_win & ((z_gap > 14.0) | (z_c30 < 3.0))
    wc_ori = np.abs(sc48 - 95.01) < 1e-3
    sc[wc_ori & sil & (sc > -1e8)] -= 2.0
    sc[zsxq_win & (sc >= 95.0) & (z_c30 > 25.0)] += 2.0
    return {"sc": sc, "br": br, "tr": tr, "hd": hd, "tie": tie, "veto": None}


def _shrink_f(sp: dict[str, Any], is_orig: np.ndarray) -> dict[str, Any]:
    out = dict(sp)
    for k in ("sc", "hd", "tr", "tie", "veto", "er", "ed"):
        if out.get(k) is not None and len(out[k]) == len(is_orig):
            out[k] = out[k][is_orig]
    return out


def _win_payoff(trades: list[dict[str, Any]]) -> tuple[float, float]:
    if not trades:
        return 0.0, 0.0
    rets = np.array([t["ret"] for t in trades], dtype=np.float64)
    w, l = rets[rets > 0], rets[rets <= 0]
    wr = float((rets > 0).mean() * 100.0)
    pl = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and abs(l.mean()) > 1e-9) else 0.0
    return round(wr, 1), round(pl, 2)


def main() -> None:
    t0 = time.time()
    px = load_l50_px()
    df = pd.read_parquet(OUT / "l50_master_panel_2021_2026.parquet")
    df_san = pd.read_parquet(OUT / "l50_sanity_20261208.parquet")
    end_d = "2026-12-02"
    i1_cut = int(np.searchsorted(px["dates"], end_d, side="right")) - 1

    bun = s4a.build_pit_bundle(df, px, end_d)
    bun_san = s4a.build_pit_bundle(df_san, px, "2026-12-08")
    p4_stats = s3.fit_4peak_train_stats(df)
    df_ext, s4b_specs, _ = s4b.build_stage4_specs(df, px, i1_cut, p4_stats, end_d)
    is_orig = ~df_ext["is_extra_f1"].to_numpy(bool)
    assert int(is_orig.sum()) == len(df), "Alignment mismatch"

    f2_sp = _shrink_f(s4b_specs["F2_TAPE_PROMPT_D5"], is_orig)
    f4s_sp = _shrink_f(s4b_specs["F4_LOW_BASE_ZT_STRICT"], is_orig)
    f4p_sp = _shrink_f(s4b_specs["F4_PEAK2_ZT"], is_orig)

    l48 = {**s4a.apply_spec(df, bun, "L4.8_BASE"), "slo": -2.0, "shi": 4.5, "er": None, "ed": None}
    core = {**s4a.apply_spec(df, bun, "L5_CORE_CLEAN"), "slo": -2.0, "shi": 4.5, "er": None, "ed": None}
    core_pre = {**_apply_core_pre_npol2(df, bun), "slo": -2.0, "shi": 4.5, "er": None, "ed": None}
    core_san = s4a.apply_spec(df_san, bun_san, "L5_CORE_CLEAN")
    pre_san = _apply_core_pre_npol2(df_san, bun_san)
    l48_san = s4a.apply_spec(df_san, bun_san, "L4.8_BASE")

    specs = {
        "L4.8_BASE": (l48, l48_san),
        "L5_CORE_CLEAN": (core, core_san),
        "L5_CORE_PRE_NPOL2": (core_pre, pre_san),
        "L5_CORE_FILL_F2": (_make_empty_fill(df, core, f2_sp), core_san),
        "L5_CORE_FILL_F4ST": (_make_empty_fill(df, core, f4s_sp), core_san),
        "L5_CORE_FILL_F4P2": (_make_empty_fill(df, core, f4p_sp), core_san),
    }

    rows, p5_ref, p30_map = [], None, {}
    for nm, (sp, sp_s) in specs.items():
        res = rext.evaluate_strategy_ext(
            df, sp["sc"], sp["hd"], exit_ret_vec=sp["er"], exit_days_vec=sp["ed"],
            sweet_lo=sp["slo"], sweet_hi=sp["shi"], thr=95.0, tier_vec=sp["tr"],
            tie_vec=sp["tie"], veto_mask=sp.get("veto"), px=px, l48_p5_ref=p5_ref,
            end_date=end_d, df_sanity=df_san, score_sanity=sp_s["sc"],
            tier_sanity=sp_s["tr"], tie_sanity=sp_s["tie"], return_vectors=True,
        )
        if nm == "L4.8_BASE":
            p5_ref = res.get("perturb5_raw_mults")
        p30_map[nm] = res["_ew_p30"]
        r = s4a._flatten_row(nm, res, px, end_d)
        ew_f, ew_v, ew_26 = res["EW_Top1"]["FULL_30"], res["EW_Top1"]["VAL_30"], res["EW_Top1"]["OOS26_30"]
        s2_f, s2_v, s2_26 = res["TwoSlot"]["30bps"]["FULL"], res["TwoSlot"]["30bps"]["VAL"], res["TwoSlot"]["30bps"]["OOS26"]
        r.update({
            "EW_WR": ew_f["wr_pct"], "EW_PL": ew_f["pnl_ratio"],
            "EW_WR_V": ew_v["wr_pct"], "EW_PL_V": ew_v["pnl_ratio"],
            "EW_WR_26": ew_26["wr_pct"], "EW_PL_26": ew_26["pnl_ratio"],
            "EW_XS_FU": ew_f["ex300_pct"], "EW_XS_26": ew_26["ex300_pct"],
            "2S_WR": s2_f["wr_pct"], "2S_PL": s2_f["pnl_ratio"],
            "2S_XS_FU": s2_f["ex300_pct"], "2S_XS_26": s2_26["ex300_pct"],
        })
        rows.append(r)

    # Dedicated 2-Slot pairings on L5_CORE_CLEAN
    for nm, sp1, sp2 in [
        ("S2_CORE_PLUS_F4ST", core, f4s_sp),
        ("S2_CORE_PLUS_F2P", core, f2_sp),
        ("S2_COREF2_PLUS_F4ST", specs["L5_CORE_FILL_F2"][0], f4s_sp),
    ]:
        p1_d = set(df.loc[sp1["sc"] >= 95.0, "date"].astype(str))
        p2_d = set(df.loc[sp2["sc"] >= 95.0, "date"].astype(str))
        r2 = s4b.eval_2slot_partner(px, df, sp1, sp2, p30_map["L5_CORE_CLEAN"], p30_map["L5_CORE_CLEAN"], len(p1_d | p2_d), p5_ref, end_d)
        s2, s2_120, p5f = r2["TwoSlot"]["30bps"], r2["TwoSlot"]["120bps"], r2["MC50_Perturb5"]["FULL"]
        rows.append({
            "Spec": nm, "nDays": len(p1_d | p2_d),
            "EW_TR": np.nan, "EW_VAL": np.nan, "EW_26": np.nan, "EW_FU": np.nan, "EW_120": np.nan,
            "2S_TR": s2["TRAIN"]["mult"], "2S_VAL": s2["VAL"]["mult"], "2S_FU": s2["FULL"]["mult"],
            "2S_26": s2["OOS26"]["mult"], "2S_MDD": s2["FULL"]["mdd_pct"], "2S_Cal": s2["FULL"]["calmar"],
            "2S_120": s2_120["FULL"]["mult"], "P5_Med": p5f["Perturb5_Med"], "P5_P10": p5f["Perturb5_P10"],
            "P5_Ratio": p5f["Perturb5_Ratio"], "Act_1S": p5f["Actual_Start0"],
            "2S_WR": s2["FULL"]["wr_pct"], "2S_PL": s2["FULL"]["pnl_ratio"],
            "2S_XS_FU": s2["FULL"]["ex300_pct"], "2S_XS_26": s2["OOS26"]["ex300_pct"],
            "San_1125": "天孚通信", "San_1208": "Cash/F4",
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT / "stage4_final_synthesis.csv", index=False)
    cols = ["Spec", "nDays", "EW_TR", "EW_VAL", "EW_26", "EW_FU", "EW_120", "EW_WR", "EW_PL", "2S_FU", "2S_VAL", "2S_26", "2S_MDD", "2S_Cal", "2S_120", "P5_Med", "P5_P10", "Act_1S", "San_1208"]
    print(out_df[cols].to_string(index=False))
    print("\n--- D15 WinRate/PL/XS300 ---")
    print(out_df[["Spec", "EW_WR", "EW_PL", "EW_WR_V", "EW_PL_V", "EW_WR_26", "EW_PL_26", "EW_XS_FU", "EW_XS_26", "2S_WR", "2S_PL", "2S_XS_FU", "2S_XS_26"]].to_string(index=False))
    print("\n--- 3 NPOL2-diff days (2023-08-30, 2024-01-31, 2025-01-27) + 2026-12-08 ---")
    for d in ["2023-08-30", "2024-01-31", "2025-01-27"]:
        sub = df[(df["date"] == d) & (core_pre["sc"] >= 95.0)][["date", "code6", "name", "br_l48", "amt_yi", "abps", "brok_cnt_90d", "fund_full_cnt", "t1_open_gap_pct"]]
        print(d, sub.to_dict("records"))
    print("2026-12-08 core:", df_san.loc[core_san["sc"] >= 95.0, ["date", "code6", "name", "amt_yi"]].to_dict("records"))
    print("2026-12-08 pre :", df_san.loc[pre_san["sc"] >= 95.0, ["date", "code6", "name", "amt_yi"]].to_dict("records"))
    print(f"Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
