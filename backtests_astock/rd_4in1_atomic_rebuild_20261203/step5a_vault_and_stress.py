#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step5a_vault_and_stress.py — Step 5A Main Runner (Single-Shot VAULT Unbox + 50x Joint MC + 20k Blind Draw)
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT_DIR))

import atomic_core_lib as ac  # noqa: E402
import eval_lib as ev  # noqa: E402
import step5a_helpers as h5  # noqa: E402


def main() -> None:
    frozen = json.loads((OUT_DIR / "frozen_params.json").read_text(encoding="utf-8"))
    params = frozen["entry_params"]

    df_tr = pd.read_parquet(OUT_DIR / "_cache/univ_trunc2024.parquet")
    df_tr = df_tr[(df_tr["buy_date"] >= "2021-11-16") & df_tr["dly_ret_030"].notna()].copy().reset_index(drop=True)
    df_f = pd.read_parquet(OUT_DIR / "_cache/univ_full.parquet")
    df_f = df_f[(df_f["buy_date"] >= "2021-11-16") & df_f["dly_ret_030"].notna()].copy().reset_index(drop=True)
    base_f = df_f[df_f["hygiene_ok"]].copy()

    # 1. Exact 2024-12-31 physical truncation drift check (on <= 2024-12-16)
    sc_tr = ac.score_unified_4in1(df_tr, params)
    sc_f = ac.score_unified_4in1(df_f, params)
    m_tr16 = df_tr["buy_date"] <= "2024-12-16"
    m_f16 = df_f["buy_date"] <= "2024-12-16"
    trunc_drift = float(np.max(np.abs(sc_tr.loc[m_tr16, "base_score"].to_numpy() - sc_f.loc[m_f16, "base_score"].to_numpy())))

    md_f = pd.concat([df_f[["buy_date", "c6", "name", "prev_streak", "hygiene_ok", "open_ret", "dly_ret_030", "dly_ret_080", "dly_exit_date", "dly_exit_hhmm", "dly_exit_reason"]], sc_f], axis=1)
    el_f = md_f[md_f["eligible"]].copy()
    sl_f = ev.sim_single_slot(el_f)

    # Zero same-day 09:25 swap assertion
    for i in range(1, len(sl_f)):
        assert str(sl_f.iloc[i]["buy_date"])[:10] > str(sl_f.iloc[i - 1]["dly_exit_date"])[:10], "SAME-DAY SWAP VIOLATION!"
    lot_f = ev.audit_zero_code6_lottery(el_f)
    px_audit = h5._verify_prices_adaily(sl_f)

    csi = h5._load_csi300()
    d_max = str(df_f["buy_date"].max())[:10]
    slices = {}
    for nm, lo, hi, ex in [
        ("IS_21_23", "2021-11-16", "2023-12-31", False),
        ("VAL_EX924", "2024-01-01", "2024-12-31", True),
        ("VAULT_2025_2026", "2025-01-01", d_max, False),
        ("VAULT_2025", "2025-01-01", "2025-12-31", False),
        ("VAULT_2026", "2026-01-01", d_max, False),
        ("FULL_21_26", "2021-11-16", d_max, False),
    ]:
        m = ev.calc_slice_metrics(el_f, sl_f, base_f, "dly_ret_030", "dly_ret_080", lo, hi, ex)
        cr = h5._csi_ret(csi, lo, hi)
        m["csi300_ret_pct"] = round(cr, 2)
        m["slot_vs_csi300_pp"] = round((m["slot_mult"] - 1.0) * 100.0 - cr, 2)
        slices[nm] = m

    # Rolling last-25 trades WR & mean
    last25 = sl_f.tail(25)["dly_ret_030"].to_numpy(float)
    rolling_25 = {"n": len(last25), "wr_pct": round(float(np.mean(last25 > 0) * 100.0), 1), "mean_pct": round(float(np.mean(last25) * 100.0), 2)}

    # Spearman monotonicity on FULL & VAULT gated pool
    g_v = md_f[md_f["hygiene_ok"] & (md_f["smooth_gate"] >= 0.55) & (md_f["buy_date"] >= "2025-01-01")].copy()
    g_v["q"] = pd.qcut(g_v["base_score"], 5, labels=False)
    sp_vault = float(g_v.groupby("q")["dly_ret_030"].mean().corr(pd.Series(range(5)), method="spearman"))
    g_all = md_f[md_f["hygiene_ok"] & (md_f["smooth_gate"] >= 0.55)].copy()
    g_all["q"] = pd.qcut(g_all["base_score"], 5, labels=False)
    sp_full = float(g_all.groupby("q")["dly_ret_030"].mean().corr(pd.Series(range(5)), method="spearman"))

    # Threshold cliff on FULL & VAULT (+/-0.05, +/-0.10)
    cl_rows = []
    for dt in (-0.10, -0.05, 0.0, 0.05, 0.10):
        pp = {k: (v + dt if k.startswith("thr_") else v) for k, v in params.items()}
        sc_c = ac.score_unified_4in1(df_f, pp)
        el_c = pd.concat([df_f[["buy_date", "dly_ret_030"]], sc_c[["eligible"]]], axis=1)
        el_c = el_c[el_c["eligible"]]
        v_c = el_c[el_c["buy_date"] >= "2025-01-01"]
        ew_f = float(el_c.groupby("buy_date")["dly_ret_030"].mean().mean() * 100.0) if len(el_c) else 0.0
        ew_v = float(v_c.groupby("buy_date")["dly_ret_030"].mean().mean() * 100.0) if len(v_c) else 0.0
        cl_rows.append((dt, ew_f, ew_v))
    max_cliff_full = max(abs(cl_rows[i + 1][1] - cl_rows[i][1]) for i in range(len(cl_rows) - 1))
    max_cliff_vault = max(abs(cl_rows[i + 1][2] - cl_rows[i][2]) for i in range(len(cl_rows) - 1))

    # 3. 50x Neutral +/-10% JOINT Monte Carlo Perturbation (ALL 14 params simultaneously!)
    rng = np.random.default_rng(20261203)
    mc_full_mults, mc_vault_mults, mc_vault_ew, mc_beat_csi, mc_beat_base = [], [], [], [], []
    csi_v_mult = 1.0 + h5._csi_ret(csi, "2025-01-01", d_max) / 100.0
    base_v_ew = slices["VAULT_2025_2026"]["base_ew_pct"]
    for _ in range(50):
        pj = {k: float(v * (1.0 + rng.uniform(-0.10, 0.10))) for k, v in params.items()}
        # Keep open bounds well-ordered if perturbed
        if pj["trend_open_lo"] >= pj["trend_open_hi"] - 0.01:
            pj["trend_open_lo"] = pj["trend_open_hi"] - 0.02
        if pj["div_open_lo"] >= pj["div_open_hi"] - 0.01:
            pj["div_open_lo"] = pj["div_open_hi"] - 0.02
        sc_m = ac.score_unified_4in1(df_f, pj)
        md_m = pd.concat([df_f[["buy_date", "c6", "dly_ret_030", "dly_exit_date"]], sc_m[["eligible", "sort_score", "tiebreak"]]], axis=1)
        el_m = md_m[md_m["eligible"]]
        sl_m = ev.sim_single_slot(el_m)
        sl_mv = sl_m[sl_m["buy_date"] >= "2025-01-01"]
        el_mv = el_m[el_m["buy_date"] >= "2025-01-01"]
        fm = float(np.prod(1.0 + sl_m["dly_ret_030"].to_numpy(float))) if len(sl_m) else 1.0
        vm = float(np.prod(1.0 + sl_mv["dly_ret_030"].to_numpy(float))) if len(sl_mv) else 1.0
        vew = float(el_mv.groupby("buy_date")["dly_ret_030"].mean().mean() * 100.0) if len(el_mv) else -99.0
        mc_full_mults.append(fm); mc_vault_mults.append(vm); mc_vault_ew.append(vew)
        mc_beat_csi.append(vm > csi_v_mult)
        mc_beat_base.append(vew > base_v_ew)

    nom_fm, nom_vm = slices["FULL_21_26"]["slot_mult"], slices["VAULT_2025_2026"]["slot_mult"]
    mc_res = {
        "n_trials": 50,
        "full_mult_median": round(float(np.median(mc_full_mults)), 3),
        "full_retention_ratio": round(float(np.median(mc_full_mults) / max(nom_fm, 1e-6)), 3),
        "vault_mult_median": round(float(np.median(mc_vault_mults)), 3),
        "vault_retention_ratio": round(float(np.median(mc_vault_mults) / max(nom_vm, 1e-6)), 3),
        "vault_ew_median_pct": round(float(np.median(mc_vault_ew)), 2),
        "pct_beat_csi300_vault": round(float(np.mean(mc_beat_csi)), 3),
        "pct_beat_base_vault": round(float(np.mean(mc_beat_base)), 3),
        "pct_positive_vault": round(float(np.mean(np.array(mc_vault_mults) > 1.0)), 3),
    }

    # 4. 20,000x Random Blind Draw from same-date/same-streak hygiene pool (VAULT & FULL)
    pool_lu = {}
    for (bd, st), grp in base_f.groupby(["buy_date", "prev_streak"]):
        pool_lu[(bd, int(st))] = grp["dly_ret_030"].to_numpy(float)
    def _blind20k(sub_sl: pd.DataFrame) -> dict:
        arrays = [pool_lu[(r.buy_date, int(r.prev_streak))] for r in sub_sl.itertuples() if (r.buy_date, int(r.prev_streak)) in pool_lu]
        if not arrays:
            return {"n_matched": 0, "p_value": 1.0}
        obs = float(sub_sl["dly_ret_030"].mean() * 100.0)
        rng2 = np.random.default_rng(42)
        draws = np.zeros(20000, dtype=np.float64)
        for arr in arrays:
            draws += arr[rng2.integers(0, len(arr), size=20000)]
        draws = (draws / len(arrays)) * 100.0
        return {"n_matched": len(arrays), "obs_mean_pct": round(obs, 2), "blind_mean_pct": round(float(draws.mean()), 2),
                "blind_p95_pct": round(float(np.quantile(draws, 0.95)), 2), "p_value": round(float(np.mean(draws >= obs)), 5)}

    blind_full = _blind20k(sl_f)
    blind_vault = _blind20k(sl_f[sl_f["buy_date"] >= "2025-01-01"])

    # Export trades_best.csv (required by verify_astock_rd_gate.py)
    t_out = sl_f.rename(columns={"c6": "code6", "dly_exit_date": "exit_date", "dly_ret_030": "net_ret", "dly_ret_080": "net_ret_080"}).copy()
    t_out["strategy"] = "4in1_S" + t_out["prev_streak"].astype(str)
    t_out["score"] = t_out["sort_score"].round(4)
    t_out.to_csv(OUT_DIR / "trades_best.csv", index=False)

    out = {
        "data_as_of_date": d_max,
        "truncation_drift": trunc_drift,
        "price_audit_adaily": px_audit,
        "code6_lottery_full": lot_f,
        "spearman_5q": {"full": round(sp_full, 3), "vault": round(sp_vault, 3)},
        "max_cliff_step005_pp": {"full": round(max_cliff_full, 2), "vault": round(max_cliff_vault, 2)},
        "slices": slices,
        "rolling_last25": rolling_25,
        "vault_streak_counts_slot": sl_f[sl_f["buy_date"] >= "2025-01-01"]["prev_streak"].value_counts().sort_index().to_dict(),
        "full_streak_counts_slot": sl_f["prev_streak"].value_counts().sort_index().to_dict(),
        "anchors_2025": h5._anchors_2025(sl_f, csi),
        "mc50_joint_pm10": mc_res,
        "blind_draw_20k": {"full": blind_full, "vault": blind_vault},
    }
    (OUT_DIR / "step5a_vault_stress.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
