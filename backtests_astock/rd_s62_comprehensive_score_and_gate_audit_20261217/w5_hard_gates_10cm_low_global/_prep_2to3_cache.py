#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_prep_2to3_cache.py — Build unfiltered 5Y+TF 2to3 pool cache (open/psz/reg/C2/S5/A1-A4)."""
from __future__ import annotations

import os, pickle, sqlite3, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
QUAR = Path("/Users/huaichuaibeimeng/buwen-data/_quarantine/20261214/backtest_caches/backtests_astock")
OUT_DIR = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w5_hard_gates_10cm_low_global"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

for _p in (
    SIM / "backtests_astock/rd_s42_zsxq_pit_theme_audit_20261207",
    SIM / "backtests_astock/rd_era_divergence_2025_2026_20261214/injector",
    SIM / "backtests_astock/rd_era_divergence_2025_2026_20261214/gate5_critic",
    SIM / "scripts",
    str(OUT_DIR),
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _s7b_common as s7c  # noqa: E402
import _s7b_eval_2to3 as e23  # noqa: E402
from _s7b_kpl_trackers import build_tracker_2to3  # noqa: E402
from _era_feature_hub import EraFeatureHub  # noqa: E402
import astock_attention_pit_helper as att_helper  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402


def load_unfiltered_factors_c(df_d: pd.DataFrame, max_dt: str = "2026-11-11") -> pd.DataFrame:
    v10_dir = SIM / "backtests_astock/clean_2to3_v10_20261117/data_pit"
    raw_all = pd.read_parquet(v10_dir / "clean_2to3_5y.parquet")
    wa = pd.read_parquet(v10_dir / "factors_a.parquet")
    wb = pd.read_parquet(v10_dir / "factors_b.parquet")
    wc = pd.read_parquet(v10_dir / "factors_c.parquet")
    base = raw_all[raw_all["buyable_open"] & (~raw_all["prev_is_yizi"]) & (~raw_all["has_tox_90d"])].copy()
    wc_cols = [c for c in wc.columns if c not in ("code", "buy_date") and c not in base.columns]
    df = (
        base.merge(wa, on=["code", "buy_date"], how="inner")
        .merge(wb, on=["code", "buy_date"], how="inner")
        .merge(wc[["code", "buy_date"] + wc_cols], on=["code", "buy_date"], how="inner")
    )
    for col in ("buy_date", "sig_date", "d1_date"):
        df[col] = df[col].astype(str).str[:10]
    df["code"] = df["code"].astype(str).str.zfill(6)
    df = df[(df["buy_date"] >= "2021-11-16") & (df["buy_date"] <= max_dt)].copy().reset_index(drop=True)

    tape_sec = {}
    con = sqlite3.connect(f"file:{SIM / 'data/zt_micro_tape_5y_pit.db'}?mode=ro", uri=True)
    for td, sc, fst in con.execute("SELECT trade_date, sec_code, first_seal_time FROM zt_micro_tape WHERE trade_date <= ?", (max_dt,)):
        sv = e23._time_to_sec(str(fst or ""))
        if sv is not None:
            tape_sec[(str(td)[:10], str(sc)[:6].zfill(6))] = sv
    con.close()
    yizi_map = {(r.dt_str, r.c6): bool(r.is_yizi) for r in df_d[df_d["dt_str"] >= "2021-10-01"][["dt_str", "c6", "is_yizi"]].itertuples(index=False)}
    df["d2_seal_sec_causal"] = [tape_sec.get((sd, c6), np.nan) for sd, c6 in zip(df["sig_date"], df["code"])]
    df["d1_is_yizi_causal"] = [yizi_map.get((d1, c6), False) for d1, c6 in zip(df["d1_date"], df["code"])]
    return df


def main() -> None:
    t0 = time.time()
    s42 = pickle.load(open(SIM / "backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204/_cache/s42_pools_bundle.pkl", "rb"))
    ra_full = pickle.load(open(QUAR / "rd_v25_redlight_rebuild_20261203/_cache/rebuild_assets_full.pkl", "rb"))
    p23_pool = pickle.load(open(SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm/_cache/pool_2to3.pkl", "rb"))
    df_d18 = s7c.load_daily_ashare("2018-01-01", "2026-12-03")
    tr23 = build_tracker_2to3(s7c.KPL_OLD, df_d18, "2026-12-03")
    pref = load_unfiltered_factors_c(df_d18, "2026-11-11")
    res_n = e23._compute_2to3_nonplate_and_plate(pref, tr23)

    p23_raw = ra_full["c_v22"]["pools_ext"]["2to3"].copy().reset_index(drop=True)
    vc23 = ra_full["c_v22"]["other5_variants"]["2to3"]["m2_pair_cold45_d15"]
    p23_raw["base_sc"] = np.asarray(vc23["score"], dtype=float)
    p23_raw["base_mask"] = np.asarray(vc23["mask"], dtype=bool) if vc23["mask"] is not None else True
    p23_raw["dt"] = p23_raw["buy_date"].astype(str).str[:10]; p23_raw["c6"] = p23_raw["code"].astype(str).str.zfill(6)
    p23_raw = p23_raw[p23_raw["dt"] <= "2026-11-11"]
    orig_lu = {(str(r.dt), str(r.c6)): (float(r.orig_score), float(r.base_sc) - float(r.orig_score), bool(r.base_mask), float(r.plate_sz)) for r in p23_raw.itertuples(index=False)}

    pref["calc_base"] = (res_n["non_plate_pts"] + res_n["plate_pts"]).to_numpy(float)
    pref["plate_kpl"] = res_n["plate"].values
    pref["psz_kpl"] = np.where(pref["plate_kpl"] == "其他", pref["plate_sz"].to_numpy(int), res_n["plate_sz"].values)
    in_orig = np.array([(r.buy_date, r.code) in orig_lu for r in pref.itertuples(index=False)], dtype=bool)
    pref["ml_d"] = [orig_lu.get((r.buy_date, r.code), (0.0, 0.0, True, 0.0))[1] for r in pref.itertuples(index=False)]
    pref["bmask"] = [orig_lu.get((r.buy_date, r.code), (0.0, 0.0, True, 0.0))[2] for r in pref.itertuples(index=False)]
    pref["base_sc"] = [orig_lu[(r.buy_date, r.code)][0] if (r.buy_date, r.code) in orig_lu else r.calc_base for r in pref.itertuples(index=False)]
    extra_cold = (~in_orig) & (pref["mkt_zt_prev"] < 45) & (pref["base_sc"] >= 75.0)
    if extra_cold.any():
        pref.loc[extra_cold, "ml_d"] = e23._compute_d23_ml_for_extra(pref[extra_cold])
    pref["score"] = pref["base_sc"] + pref["ml_d"]

    # Simulate ALL rows with score >= 85 (covers any open/psz/reg/S5/C2 unlock)
    need_sim = pref[pref["score"] >= 85.0].copy()
    need_sim["sim_sc"] = need_sim["score"]
    dbc = ra_full["c_assets_aug"]["daily_by_code"]
    in_dbc = np.array([(r.code in dbc and r.buy_date in dbc[r.code]["d2i"]) for r in need_sim.itertuples(index=False)], dtype=bool)
    print(f"[2to3 sim] total={len(need_sim)} in_dbc={int(in_dbc.sum())} missing_dbc={int((~in_dbc).sum())}", flush=True)
    sim_map = e23._sim_new_hist_2to3_rows(need_sim[in_dbc], ra_full, s42["pools"]["1to2"]["cal_5y_v22"])
    for r in need_sim[~in_dbc].itertuples(index=False):
        r0 = float(r.ret_opn_f30) if pd.notna(r.ret_opn_f30) else (float(r.ret_opn_cc) if pd.notna(r.ret_opn_cc) else 0.0)
        ed = str(r.exit_dt_f30 if pd.notna(r.ret_opn_f30) else r.exit_dt_cc)[:10]
        eh = int(r.exit_hh_f30 if pd.notna(r.ret_opn_f30) else r.exit_hh_cc)
        sim_map[(r.buy_date, r.code)] = {
            "exit_dt": ed, "buy_hhmm": 925, "exit_hhmm": eh,
            "net_ret_030": r0 - 0.0030, "net_ret_080": r0 - 0.0080, "mtm_pairs_030": None,
        }

    # Attach sv_org_60d, w1_veto_a18, ANC, REF3, and t1_* for simulated hist + df_tf
    dft = p23_pool["df_tf"].copy()
    p23_h_meta = p23_pool["df_h"][["dt", "c6", "sv_org_60d", "w1_veto_a18", "space_10d100_t1", "space_30d200_t1", "reg_letter_10d", "zdjk_active", "t1_max_dt", "t1_dt_cnt", "t1_wave1_dt", "t1_wave2_dt"]].drop_duplicates(["dt", "c6"])
    need_sim = need_sim.merge(p23_h_meta, left_on=["buy_date", "code"], right_on=["dt", "c6"], how="left")

    miss_sv = need_sim[need_sim["sv_org_60d"].isna()]
    sv_extra = {}
    for sd, grp in miss_sv.groupby("sig_date"):
        sv_extra[sd] = att_helper.load_2to3_survey_org60(str(sd), grp["code"].tolist())
    need_sim["sv_org_60d"] = [float(r.sv_org_60d) if pd.notna(r.sv_org_60d) else float(sv_extra.get(r.sig_date, {}).get(r.code, 0)) for r in need_sim.itertuples(index=False)]

    # Compute w1_veto_a18 for missing rows using SFC + sfc_abn
    abn = pq.read_table(SIM / "backtests_astock/rd_abn10d_oneboard_veto_20261215/sfc_abn_spaces_2021_2026.parquet",
                        filters=[("code6", "in", sorted(set(need_sim["code"])))]).to_pandas()
    abn["date"] = abn["date"].astype(str).str[:10]; abn["code6"] = abn["code6"].astype(str).str.zfill(6)
    sfc = pq.read_table(SIM / "data/feature_store/stock_flow_chip_pit.parquet",
                        columns=["date", "code6", "reg_letter_10d", "zdjk_active"],
                        filters=[("code6", "in", sorted(set(need_sim["code"]))), ("date", ">=", "2021-10-01")]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]; sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    need_sim = need_sim.merge(abn[["date", "code6", "sp10", "sp30"]], left_on=["sig_date", "code"], right_on=["date", "code6"], how="left")
    need_sim = need_sim.merge(sfc[["date", "code6", "reg_letter_10d", "zdjk_active"]].rename(columns={"reg_letter_10d": "rl10", "zdjk_active": "zd"}),
                              left_on=["sig_date", "code"], right_on=["date", "code6"], how="left", suffixes=("", "_s"))
    w1_calc = (need_sim["sp10"].fillna(100.0) <= 0.0) | (need_sim["sp30"].fillna(200.0) <= 18.0) | (need_sim["rl10"].fillna(0) > 0) | (need_sim["zd"].fillna(0) > 0)
    need_sim["w1_veto_a18"] = np.where(need_sim["w1_veto_a18"].notna(), need_sim["w1_veto_a18"].astype(bool), w1_calc)

    # EraFeatureHub ANC & REF3 for both hist & tf
    buy_k = set(zip(need_sim["buy_date"], need_sim["code"])) | set(zip(dft["dt"].astype(str).str[:10], dft["c6"].astype(str).str.zfill(6)))
    sig_k = set(zip(need_sim["sig_date"], need_sim["code"])) | set(zip(dft["sig_date"].astype(str).str[:10], dft["c6"].astype(str).str.zfill(6)))
    hub = EraFeatureHub(buy_k, sig_k)
    need_sim["anc_nf"] = hub.get_vector("auth", "auth_tape_nonfin_score", need_sim["buy_date"].to_numpy(), need_sim["sig_date"].to_numpy(), need_sim["code"].to_numpy())
    need_sim["ref3_c20"] = hub.get_vector("auth", "rev_top1_kpl_corr_20d", need_sim["buy_date"].to_numpy(), need_sim["sig_date"].to_numpy(), need_sim["code"].to_numpy())
    dft["anc_nf"] = hub.get_vector("auth", "auth_tape_nonfin_score", dft["dt"].astype(str).str[:10].to_numpy(), dft["sig_date"].astype(str).str[:10].to_numpy(), dft["c6"].astype(str).str.zfill(6).to_numpy())
    dft["ref3_c20"] = hub.get_vector("auth", "rev_top1_kpl_corr_20d", dft["dt"].astype(str).str[:10].to_numpy(), dft["sig_date"].astype(str).str[:10].to_numpy(), dft["c6"].astype(str).str.zfill(6).to_numpy())

    pickle.dump({"hist_cand": need_sim, "sim_map": sim_map, "df_tf": dft}, open(CACHE_DIR / "w5_2to3_pref_cache.pkl", "wb"))
    print(f"[2to3 CACHE DONE] hist_cand={len(need_sim)} sim_map={len(sim_map)} dft={len(dft)} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
