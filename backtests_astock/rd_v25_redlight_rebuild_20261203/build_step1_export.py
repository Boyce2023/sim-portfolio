#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
build_step1_export.py — Finalize & export clean 20cm_Lite & ML-strip candidate pools
(pre-11/12 + True-Future 11/12..12/03 + trunc2024 <= 12/31) with full MTM pairs
at 30bps & 80bps for Step 4 V25.0 single-slot integration, plus Q4/TF trade forensic inspection.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
DEEP_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_intraday_sell_deepening_20261203")
for _p in (OUT_DIR, DEEP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import intraday_sell_engine as ise  # noqa: E402
from step1_20cm_rebuild import (  # noqa: E402
    build_candidate_features_20cm,
    compute_cscv_pbo_is,
    eval_score_cliff_and_mono,
    select_20cm_slot,
    sim_20cm_simple_exit,
    summarize_epochs,
)


def attach_tf_exits_full(df_tf: pd.DataFrame, tf_data: dict[str, Any]) -> pd.DataFrame:
    if df_tf.empty:
        return df_tf
    cache_sim = {
        "cal_5y": tf_data["cal_w"],
        "max_dt": tf_data["cal_w"][-1],
        "daily_by_code": tf_data["daily_by_code"],
        "b5m": tf_data["b5m"],
        "b1m": tf_data["b1m"],
        "sh_map": {}, "sz_map": {},
        "mkt_regime": tf_data["mkt_regime_t1"],
        "states_3to4": {}, "states_4to5": {}, "dira_tight80_keys": set(), "tape_map": {},
    }
    cal_set = set(tf_data["cal_w"])
    cfg20_v25 = {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}
    cols_out: dict[str, list] = {
        "v25_net_ret_030": [], "v25_net_ret_080": [], "v25_exit_date": [], "v25_exit_hhmm": [], "v25_exit_reason": [],
        "v25_mtm_030": [], "v25_mtm_080": [],
        "simp_net_ret_030": [], "simp_net_ret_080": [], "simp_exit_date": [], "simp_exit_hhmm": [],
        "simp_mtm_030": [], "simp_mtm_080": [],
    }
    for row in df_tf.to_dict("records"):
        r30 = ise.sim_trade_causal(row, "20cm", cache_sim, cfg20_v25, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=True)
        r80 = ise.sim_trade_causal(row, "20cm", cache_sim, cfg20_v25, fee_rt=0.0080, cal_set=cal_set, strict_base_t1=True)
        cols_out["v25_net_ret_030"].append(float(r30["net_ret"]))
        cols_out["v25_net_ret_080"].append(float(r80["net_ret"]))
        cols_out["v25_exit_date"].append(r30["exit_date"])
        cols_out["v25_exit_hhmm"].append(int(r30["exit_hhmm"]))
        cols_out["v25_exit_reason"].append(r30["exit_reason"])
        cols_out["v25_mtm_030"].append(r30["mtm_pairs_json"])
        cols_out["v25_mtm_080"].append(r80["mtm_pairs_json"])

        s30 = sim_20cm_simple_exit(row, cache_sim, fee_rt=0.0030, tp_cap=None, cal_set=cal_set)
        s80 = sim_20cm_simple_exit(row, cache_sim, fee_rt=0.0080, tp_cap=None, cal_set=cal_set)
        cols_out["simp_net_ret_030"].append(float(s30["net_ret"]))
        cols_out["simp_net_ret_080"].append(float(s80["net_ret"]))
        cols_out["simp_exit_date"].append(s30["exit_date"])
        cols_out["simp_exit_hhmm"].append(int(s30["exit_hhmm"]))
        cols_out["simp_mtm_030"].append(s30["mtm_pairs_json"])
        cols_out["simp_mtm_080"].append(s80["mtm_pairs_json"])

    out = df_tf.copy()
    for k, v in cols_out.items():
        out[k] = v
    return out


def main() -> None:
    t0 = time.time()
    b_full = pickle.load(open(CACHE_DIR / "rebuild_assets_full.pkl", "rb"))
    b_tr = pickle.load(open(CACHE_DIR / "rebuild_assets_trunc2024.pkl", "rb"))
    df20_h = b_full["df20_hist"].copy()
    df20_tr = b_tr["df20_hist"].copy()
    df20_tf = attach_tf_exits_full(b_full["df20_tf"].copy(), b_full["tf_data"])
    raw_20 = b_full["raw_pools"]["20cm"].copy()

    # Add Simple2 + ensure V25 mtm exists for df20_h & df20_tr
    cfg20_v25 = {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}
    for df_tgt, assets_tgt in [(df20_h, b_full["c_assets_aug"]), (df20_tr, b_tr["c_assets_aug"])]:
        cal_s = set(assets_tgt["cal_5y"])
        s30, s80, sed, seh, sm30, sm80 = [], [], [], [], [], []
        vm30, vm80 = [], []
        for row in df_tgt.to_dict("records"):
            sr30 = sim_20cm_simple_exit(row, assets_tgt, fee_rt=0.0030, tp_cap=None, cal_set=cal_s)
            sr80 = sim_20cm_simple_exit(row, assets_tgt, fee_rt=0.0080, tp_cap=None, cal_set=cal_s)
            s30.append(float(sr30["net_ret"]))
            s80.append(float(sr80["net_ret"]))
            sed.append(sr30["exit_date"])
            seh.append(int(sr30["exit_hhmm"]))
            sm30.append(sr30["mtm_pairs_json"])
            sm80.append(sr80["mtm_pairs_json"])
            if "v25_mtm_030" not in df_tgt.columns:
                vr30 = ise.sim_trade_causal(row, "20cm", assets_tgt, cfg20_v25, fee_rt=0.0030, cal_set=cal_s, strict_base_t1=True)
                vr80 = ise.sim_trade_causal(row, "20cm", assets_tgt, cfg20_v25, fee_rt=0.0080, cal_set=cal_s, strict_base_t1=True)
                vm30.append(vr30["mtm_pairs_json"])
                vm80.append(vr80["mtm_pairs_json"])
        df_tgt["simp_net_ret_030"] = s30
        df_tgt["simp_net_ret_080"] = s80
        df_tgt["simp_exit_date"] = sed
        df_tgt["simp_exit_hhmm"] = seh
        df_tgt["simp_mtm_030"] = sm30
        df_tgt["simp_mtm_080"] = sm80
        if "v25_mtm_030" not in df_tgt.columns:
            df_tgt["v25_mtm_030"] = vm30
            df_tgt["v25_mtm_080"] = vm80

    df20_pre11 = df20_h[df20_h["buy_date"] <= "2026-11-11"].copy()
    cc = sorted(set(df20_pre11.columns) & set(df20_tf.columns))
    df20_comb = pd.concat([df20_pre11[cc], df20_tf[cc]], ignore_index=True).sort_values(["buy_date", "c6"]).reset_index(drop=True)

    X_c = build_candidate_features_20cm(df20_comb)
    X_tr = build_candidate_features_20cm(df20_tr)
    df_is = df20_tr[df20_tr["buy_date"].between("2021-11-16", "2024-12-31")].sort_values(["buy_date", "c6"]).reset_index(drop=True)
    X_is = build_candidate_features_20cm(df_is)
    cal_is = [d for d in b_tr["cal_5y"] if d <= "2024-12-31"]

    def _mk_spec(name: str, cols: list[str], thr: float, tgrid: list[float], ex_mode: str, dof_tot: int, ml_cnt: int = 0) -> dict[str, Any]:
        sc_c = np.where(X_c["gap_no_nuke_ge8"] == 1.0, sum(X_c[c] for c in cols), -99.0)
        sc_tr = np.where(X_tr["gap_no_nuke_ge8"] == 1.0, sum(X_tr[c] for c in cols), -99.0)
        sc_is = np.where(X_is["gap_no_nuke_ge8"] == 1.0, sum(X_is[c] for c in cols), -99.0)
        return {
            "name": name, "cols": cols, "thr": thr, "tgrid": tgrid, "ex_mode": ex_mode,
            "dof": dof_tot, "ml_rules": ml_cnt,
            "sc_c": sc_c, "sc_tr": sc_tr, "sc_is": sc_is,
        }

    # Include Orig, NoML_WithThm_80, and our 20cm_Lite finalists
    specs = [
        _mk_spec("Lite_Pure5F_Simple2", ["zt60d_ge2", "no_yizi20_0925", "mkt10_gt55", "seal_lt10", "gap_sweet_7_3"], 4.0, [1.0, 2.0, 3.0, 4.0, 5.0], "Simple2", 10),
        _mk_spec("Lite_Pure5F_V25Exit", ["zt60d_ge2", "no_yizi20_0925", "mkt10_gt55", "seal_lt10", "gap_sweet_7_3"], 4.0, [1.0, 2.0, 3.0, 4.0, 5.0], "V25Exit", 16),
        _mk_spec("Lite_ISL1_4F_Simple2", ["mkt10_gt70", "m1_pion_nosiph", "seal_lt10", "no_yizi20_0925"], 3.0, [1.0, 2.0, 3.0, 4.0], "Simple2", 9),
        _mk_spec("Lite_5F_NoNuke_Simple2", ["zt60d_ge2", "no_yizi20_0925", "mkt10_gt70", "rfm_le20", "seal_lt10"], 3.0, [1.0, 2.0, 3.0, 4.0, 5.0], "Simple2", 10),
        _mk_spec("Lite_5F_NoNuke_V25Exit", ["zt60d_ge2", "no_yizi20_0925", "mkt10_gt70", "rfm_le20", "seal_lt10"], 3.0, [1.0, 2.0, 3.0, 4.0, 5.0], "V25Exit", 16),
    ]
    # Also export 20cm_NoML_WithThm_80 & 20cm_V25_Orig_59DOF
    orig_sc_c = np.where(df20_comb["buy_date"] < "2023-01-03", df20_comb["orig_score"], df20_comb["stack_c50"]) + df20_comb["delta_thm"]
    orig_thr_c = np.where(df20_comb["buy_date"] < "2023-01-03", 82.0, 80.0)
    orig_sc_tr = np.where(df20_tr["buy_date"] < "2023-01-03", df20_tr["orig_score"], df20_tr["stack_c50"]) + df20_tr["delta_thm"]
    orig_thr_tr = np.where(df20_tr["buy_date"] < "2023-01-03", 82.0, 80.0)

    specs.extend([
        {
            "name": "20cm_NoML_WithThm_80", "cols": ["F01..F09+Thm"], "thr": 80.0,
            "tgrid": [76.0, 78.0, 80.0, 82.0, 84.0], "ex_mode": "V25Exit", "dof": 31, "ml_rules": 0,
            "sc_c": (df20_comb["orig_score"] + df20_comb["delta_thm"]).to_numpy(float),
            "sc_tr": (df20_tr["orig_score"] + df20_tr["delta_thm"]).to_numpy(float),
            "sc_is": (df_is["orig_score"] + df_is["delta_thm"]).to_numpy(float),
        },
        {
            "name": "20cm_V25_Orig_59DOF", "cols": ["F01..F09+Thm+ML28"], "thr": orig_thr_c,
            "tgrid": [76.0, 78.0, 80.0, 82.0, 84.0], "ex_mode": "V25Exit", "dof": 59, "ml_rules": 28,
            "sc_c": orig_sc_c, "sc_tr": orig_sc_tr, "sc_tr_thr": orig_thr_tr,
            "sc_is": (np.where(df_is["buy_date"] < "2023-01-03", df_is["orig_score"], df_is["stack_c50"]) + df_is["delta_thm"]).astype(float),
        },
    ])

    exports = {}
    summary_final = {}
    for sp in specs:
        nm = sp["name"]
        ex_mode = sp["ex_mode"]
        r30c = "simp_net_ret_030" if ex_mode == "Simple2" else "v25_net_ret_030"
        r80c = "simp_net_ret_080" if ex_mode == "Simple2" else "v25_net_ret_080"
        exc = "simp_exit_date" if ex_mode == "Simple2" else "v25_exit_date"
        ehc = "simp_exit_hhmm" if ex_mode == "Simple2" else "v25_exit_hhmm"
        m30c = "simp_mtm_030" if ex_mode == "Simple2" else "v25_mtm_030"
        m80c = "simp_mtm_080" if ex_mode == "Simple2" else "v25_mtm_080"

        thr_c = sp["thr"]
        m_c = sp["sc_c"] >= thr_c
        sub = df20_comb[m_c].copy()
        sub["score"] = sp["sc_c"][m_c]
        sub["net_ret_030"] = sub[r30c].astype(float)
        sub["net_ret_080"] = sub[r80c].astype(float)
        sub["exit_date"] = sub[exc].astype(str).str[:10]
        sub["exit_hhmm"] = sub[ehc].astype(int)
        sub["mtm_030"] = sub[m30c]
        sub["mtm_080"] = sub[m80c]
        sub["code6"] = sub["c6"].astype(str).str.zfill(6)
        sub["buy_hhmm"] = 925
        sub["strategy"] = "20cm"
        sub["tier"] = "20cm_S(>=82)"  # maps into sim.S2C_MAP prio=6 cleanly!
        sub["is_untrig"] = False

        sl = select_20cm_slot(sub, "score")
        ep30 = summarize_epochs(sl, raw_20, ret_col="net_ret_030")
        ep80 = summarize_epochs(sl, raw_20, ret_col="net_ret_080")

        # Truncation drift check
        thr_tr = sp.get("sc_tr_thr", sp["thr"])
        m_tr = sp["sc_tr"] >= thr_tr
        sub_tr = df20_tr[m_tr].copy()
        sub_tr["score"] = sp["sc_tr"][m_tr]
        sub_tr["net_ret_030"] = sub_tr[r30c].astype(float)
        sub_tr["exit_date"] = sub_tr[exc].astype(str).str[:10]
        sub_tr["exit_hhmm"] = sub_tr[ehc].astype(int)
        sub_tr["mtm_030"] = sub_tr[m30c]
        sub_tr["code6"] = sub_tr["c6"].astype(str).str.zfill(6)
        sub_tr["buy_hhmm"] = 925
        sub_tr["strategy"] = "20cm"
        sub_tr["tier"] = "20cm_S(>=82)"
        sub_tr["is_untrig"] = False
        sl_tr = select_20cm_slot(sub_tr, "score")

        sl_tr_cl = sl_tr[sl_tr["exit_date"] <= "2024-12-16"].sort_values(["buy_date", "code6"]).reset_index(drop=True)
        sl_fl_cl = sl[sl["exit_date"] <= "2024-12-16"].sort_values(["buy_date", "code6"]).reset_index(drop=True)
        drift = 0.0
        if len(sl_tr_cl) != len(sl_fl_cl) or list(zip(sl_tr_cl["buy_date"], sl_tr_cl["code6"])) != list(zip(sl_fl_cl["buy_date"], sl_fl_cl["code6"])):
            drift = 999.0
        elif len(sl_tr_cl) > 0:
            drift = float(np.max(np.abs(sl_tr_cl["net_ret_030"].to_numpy(float) - sl_fl_cl["net_ret_030"].to_numpy(float))))

        exports[nm] = {"slot": sl, "slot_tr": sl_tr, "pool": sub, "pool_tr": sub_tr}
        summary_final[nm] = {
            "dof": sp["dof"], "ml_blackbox_rules": sp["ml_rules"], "n_trades_slot": int(len(sl)),
            "n_over_dof": round(len(sl) / sp["dof"], 2),
            "slot_epochs_030": ep30, "slot_epochs_080": ep80, "truncation_drift": round(drift, 10),
            "q4_tf_trades": sl[sl["buy_date"] >= "2026-10-01"][["buy_date", "code6", "name", "score", "exit_date", "net_ret_030"]].to_dict("records"),
        }
        print(f"  {nm:26s} | n={len(sl):3d} DOF={sp['dof']:2d} N/D={len(sl)/sp['dof']:5.2f} | Q4+TF trades:")
        for tr_r in summary_final[nm]["q4_tf_trades"]:
            print(f"    {tr_r['buy_date']} {tr_r['code6']} {tr_r['name']} sc={tr_r['score']} -> {tr_r['exit_date']} {tr_r['net_ret_030']*100:+6.2f}%")

    with open(CACHE_DIR / "step1_20cm_export.pkl", "wb") as f:
        pickle.dump(exports, f, protocol=pickle.HIGHEST_PROTOCOL)
    (CACHE_DIR / "step1_20cm_finalists.json").write_text(json.dumps(summary_final, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Export DONE in {time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main()
