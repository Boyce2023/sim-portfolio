#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_dir1_empty_fill_and_rd052.py — Direction 1 Audit:
  - Experiment A: 20cm [76, 80) + RD051 good-pattern Pos6 empty-fill (A1/A2/A3) + 20cm>=80 scumbag veto check (A4)
  - Experiment B: Suboptimal bands across 2to3 / 1to2 / 3to4 / pry / 4to5 (B1..B5) Pos6 empty-fill + B_COMBO
  - Experiment C: Qualified empty-fill expansion + RD052 (3to4/pry/4to5 CBL1 5m ZT exit)
  - 030bps main + 050bps stress + 2024-12-31 physical truncation zero-leakage proof.
Zero yfinance (D12). Read-only on production scripts/caches.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
if CUR_DIR not in sys.path:
    sys.path.insert(0, CUR_DIR)

import _broad_win_common as bw  # noqa: E402
import _p5_engine as p5  # noqa: E402
import _v22_engine as v22  # noqa: E402

OUT_DIR = bw.OUT_DIR
os.makedirs(OUT_DIR, exist_ok=True)
CACHE_45_SUB = f"{OUT_DIR}/_cache_4to5_sub_110_113.pkl"


def build_or_load_4to5_sub(max_date: str = "2026-11-16", force: bool = False) -> dict:
    """Build 4to5 suboptimal band [110, 114) (SJ & Fix) with E4_DtDefer and exact MTM JSON."""
    if (not force) and max_date == "2026-11-16" and os.path.exists(CACHE_45_SUB):
        with open(CACHE_45_SUB, "rb") as f:
            return pickle.load(f)

    if bw.P1A not in sys.path:
        sys.path.insert(0, bw.P1A)
    RD048_W1A = f"{bw.SIM}/backtests_astock2/rd048_4small_gems_polish_integration_20261126/wave1a_gem1_gem3"
    if RD048_W1A not in sys.path:
        sys.path.insert(0, RD048_W1A)
    import _p1a_common as cm1a
    import run_dirB_3to4_to_4to5 as dirB

    bench_df, sh2, sz2, _, _ = cm1a.load_bench_and_indices(max_dt=max_date)
    cal_dts = bench_df["trade_date"].tolist()
    df_e = pd.read_parquet(f"{dirB.P3_DIR}/w2_4to5_enriched_master.parquet")
    df_e = df_e[df_e["buy_date"].astype(str).str[:10] <= max_date].copy().reset_index(drop=True)
    with open(f"{bw.SIM}/backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_all_codes.json") as f:
        holders = json.load(f)
    holders = {c6: [rec for rec in lst if str(rec[0])[:10] <= max_date] for c6, lst in holders.items()}

    df_tox_all = pd.read_parquet(f"{bw.SIM}/data/pit_reg_tox_notices_5y_complete.parquet")
    df_tox_all = df_tox_all[df_tox_all["pub_datetime_cst"].astype(str) <= max_date + " 23:59:59"].copy()
    df_real_tox = df_tox_all[df_tox_all["title"].astype(str).str.contains(dirB.TOX_RE)].copy()
    df_strict_tox = df_tox_all[df_tox_all["title"].astype(str).str.contains(dirB.TOX_STRICT_RE)].copy()

    sc_cols = [
        "dt", "c6", "open", "high", "low", "close", "open_pct", "ret_1d",
        "is_zt", "hit_zt", "is_yizi_zt", "is_dt", "is_yizi_dt", "is_st_pit", "is_20cm",
        "prev_streak", "streak", "turn_pct", "real_turn_pct_t1", "lock_top10_pct_pre",
        "free_mcap_yi_t1", "amount_yi_t1", "hr10d_space_t1", "hr30d_space_t1",
        "tox_reg_30d_pre", "abn_notice_30d_pre", "d1_open_board_cnt_t1",
        "d1_first_seal_hhmm_t1", "lhb_on_t1", "lhb_inst_net_yi_t1", "lhb_lhasa_share_t1",
        "lhb_has_quant_t1", "kpl_in_t1", "kpl_zt3_t1",
    ]
    flt_sc = ((ds.field("prev_streak") >= 4) | (ds.field("dt") >= "2026-11-08")) & (ds.field("dt") <= max_date)
    sc_ds = ds.dataset(f"{bw.WAVE1}/stock_day_core_features_pit.parquet", format="parquet")
    df_sc = pd.concat([b.to_pandas() for b in sc_ds.scanner(columns=sc_cols, filter=flt_sc, batch_size=65536).to_batches()], ignore_index=True)
    df_sc["dt"] = df_sc["dt"].astype(str)
    df_sc["c6"] = df_sc["c6"].astype(str)

    codes_needed = set(df_e["code"].astype(str).str.zfill(6))
    if max_date >= "2026-11-10":
        codes_needed |= set(df_sc[(df_sc["dt"] >= "2026-11-10") & (df_sc["dt"] <= max_date) & (df_sc["prev_streak"] == 4) & (~df_sc["is_st_pit"]) & (~df_sc["is_20cm"])]["c6"].astype(str).str.zfill(6))

    df_hyd = pd.concat([b.to_pandas() for b in sc_ds.scanner(
        columns=["dt", "c6", "kpl_in_t1", "kpl_zt3_t1", "real_turn_pct_t1", "lock_top10_pct_pre", "d1_first_seal_hhmm_t1"],
        filter=ds.field("c6").isin(sorted(codes_needed)) & (ds.field("dt") <= max_date),
        batch_size=65536,
    ).to_batches()], ignore_index=True).drop_duplicates(["dt", "c6"])
    df_hyd["dt"] = df_hyd["dt"].astype(str)
    df_hyd["c6"] = df_hyd["c6"].astype(str)

    df_mk = pd.read_parquet(f"{bw.WAVE1}/market_daily_all_new_factors_pit.parquet")
    df_mk = df_mk[df_mk["trade_date"] <= max_date].copy()
    b6_codes = set(df_e[df_e["B6_auc_sweet_2_7_bought"] == 1]["code"].astype(str).str.zfill(6))
    if max_date >= "2026-11-10":
        b6_codes |= set(df_sc[(df_sc["dt"] >= "2026-11-10") & (df_sc["dt"] <= max_date) & (df_sc["prev_streak"] == 4) & (~df_sc["is_st_pit"]) & (~df_sc["is_20cm"])]["c6"].astype(str).str.zfill(6))

    rich_bars = dirB.load_daily_bars_rich(b6_codes, max_dt=max_date)
    bar_lu = {(c, cb["dts"][i]): (float(cb["open"][i]), float(cb["close"][i]), float(cb["adjf"][i])) for c, cb in rich_bars.items() for i in range(len(cb["dts"]))}
    b5m = cm1a.load_merged_5m_bars(b6_codes, max_dt=max_date)

    if max_date >= "2026-11-10":
        df_ext = dirB.build_extension_20261110_20261124(list(df_e.columns), df_sc, df_mk, holders, df_real_tox, rich_bars, cal_dts, max_dt=max_date)
        if not df_ext.empty:
            df_e = pd.concat([df_e, df_ext], ignore_index=True)

    df_e["code6"] = df_e["code"].astype(str).str.zfill(6)
    df_e = df_e.merge(df_hyd.rename(columns={"dt": "buy_date", "c6": "code6"}), on=["buy_date", "code6"], how="left")
    df_e["kpl_in_t1"] = df_e["kpl_in_t1"].fillna(0)
    df_e["prev_real_to"] = df_e["prev_real_to"].fillna(df_e["real_turn_pct_t1"]).fillna(20.0)
    df_e["lock_top10"] = np.where(df_e["lock_top10_pct_pre"].notna() & (df_e["lock_top10_pct_pre"] > 0), df_e["lock_top10_pct_pre"], df_e["lock_top10"])
    df_e["fixed_score"] = [dirB.score_fixed_4to5(r.to_dict(), holders, df_real_tox)[0] for _, r in df_e.iterrows()]
    df_e["strict_score"] = [dirB.score_fixed_4to5(r.to_dict(), holders, df_strict_tox)[0] for _, r in df_e.iterrows()]
    df_e["buy_price_val"] = df_e["B6_auc_sweet_2_7_px"].fillna(0.0).astype(float)

    b6 = df_e[df_e["B6_auc_sweet_2_7_bought"] == 1].copy().reset_index(drop=True)
    b6["exit_date"] = b6["exdt_B6_auc_sweet_2_7_E4_F61_high_dragon_handoff"].astype(str)
    b6["ret_E4_020"] = b6["ret_B6_auc_sweet_2_7_E4_F61_high_dragon_handoff"].astype(float)
    b6["ret_E4_030"] = dirB.convert_fee_arr(b6["ret_E4_020"].to_numpy(float), 0.0020, 0.0030)
    b6 = b6[b6["exit_date"] <= max_date].copy().reset_index(drop=True)
    b6 = dirB.build_pos20_d0_and_xq_pit(b6, rich_bars, max_dt=max_date)
    risk_ctx = dirB.build_daily_7factor_hold_map(b6_codes, df_mk, df_sc, rich_bars, max_dt=max_date)
    hold_states = dirB.compute_4to5_hold_states(b6, rich_bars, risk_ctx, max_dt=max_date)

    res_out = {}
    for k, msk, scol in [
        ("SJ110_113", b6["strict_score"].between(110, 113).to_numpy(bool), "strict_score"),
        ("Fix110_113", b6["fixed_score"].between(110, 113).to_numpy(bool), "fixed_score"),
    ]:
        r = dirB.eval_4to5_variant(k, "SUB_4TO5", k, b6, msk, "E4_DtDefer", rich_bars, b5m, sh2, sz2, hold_states, bench_df, cal_dts, bar_lu, max_date, score_col=scol)
        rdf = r["raw_df"].copy()
        if not rdf.empty:
            rdf["mtm_pairs_json"] = cm1a.build_mtm_pairs(rdf, cal_dts, bar_lu, ret_col="net_ret", px_col="buy_price")
            rdf["net_ret_080"] = cm1a.convert_fee(rdf["net_ret_020"].to_numpy(float), 0.0020, 0.0080)
            rdf["buy_price_val"] = rdf["buy_price"].astype(float)
        res_out[k] = rdf

    if max_date == "2026-11-16":
        with open(CACHE_45_SUB, "wb") as f:
            pickle.dump(res_out, f, protocol=pickle.HIGHEST_PROTOCOL)
    del df_sc, df_mk, rich_bars, b5m, hold_states, b6
    gc.collect()
    return res_out


def build_a4_veto_sim(c_p2: dict, raw_4to5: pd.DataFrame, rd051_feat: pd.DataFrame, veto_mode: str, fee_mode: str) -> dict:
    """Run Experiment A4: V22 with RD051 scumbag veto inside 20cm >= 80."""
    c_mod = {**c_p2, "pools_ext": {k: v.copy() for k, v in c_p2["pools_ext"].items()}}
    d20 = c_mod["pools_ext"]["20cm"]
    f20 = rd051_feat[rd051_feat["strategy"] == "20cm"][["c6", "bd", "same_scene_n", "same_scene_damian_rate", "same_scene_ret_eb_m5"]].copy()
    d20["c6"] = d20["code"].astype(str).str.zfill(6)
    d20["bd"] = d20["buy_date"].astype(str).str[:10]
    m_df = d20[["c6", "bd"]].merge(f20, on=["c6", "bd"], how="left")
    n_ss = m_df["same_scene_n"].fillna(0).to_numpy(float)
    dm_ss = m_df["same_scene_damian_rate"].fillna(0.0).to_numpy(float)
    eb_m5 = m_df["same_scene_ret_eb_m5"].fillna(0.0).to_numpy(float)

    if veto_mode == "A4_veto_n3_dm40":
        bad = (n_ss >= 3) & (dm_ss >= 0.40)
    elif veto_mode == "A4_veto_n2_dm40":
        bad = (n_ss >= 2) & (dm_ss >= 0.40)
    elif veto_mode == "A4_veto_dm40_all":
        bad = (n_ss >= 1) & (dm_ss >= 0.40)
    elif veto_mode == "A4_veto_n3_dm40_negEB":
        bad = (n_ss >= 3) & (dm_ss >= 0.40) & (eb_m5 < 0.0)
    else:
        bad = np.zeros(len(d20), dtype=bool)

    d20["can_buy_hygiene"] = d20["can_buy_hygiene"].fillna(True).to_numpy(bool) & (~bad)
    mp = p5.build_p5_master_pool(c_mod, raw_4to5, fee_mode=fee_mode, use_pass_top1=False)
    return p5.run_priority_sim(mp, bw.base_v22_rank_fn(), c_mod["cal_5y"], allow_untrig=True)


def run_truncation_proof_dir1(rd051_feat: pd.DataFrame, ev6: pd.DataFrame) -> dict:
    """Physical 2024-12-31 truncation zero-leakage proof across Base, A3, B4, C."""
    print("[Dir1 Truncation] Rebuilding strictly <= 2024-12-31 caches ...", flush=True)
    import step2_truncation_proof as trp
    with open(f"{bw.RD038}/_cache/rd038_master_cache.pkl", "rb") as f:
        cache_full = pickle.load(f)
    reg_trunc = trp.s0.build_regime_table(end_cutoff="2024-12-31")
    reg2_trunc = v22.cm49.build_2d_states(reg_trunc, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
    cache_trunc = trp.build_trunc_master_cache(cache_full)
    c_p2_tr = v22.apply_v22_modifications(cache_trunc, reg2_trunc, use_p2=True, use_dirA=False)
    with open(f"{bw.P3}/_cache/v22_dirb_ledgers_trunc2024.pkl", "rb") as f:
        raw45_tr = pickle.load(f)["ledgers"]["SJ114_E4_DtDefer"]["raw"].copy()

    sub45_tr = build_or_load_4to5_sub(max_date="2024-12-31", force=True)
    rd051_tr = rd051_feat[rd051_feat["ed"] <= "2024-12-31"].copy()
    sub_pools_tr = bw.extract_suboptimal_pools(c_p2_tr, cache_trunc, rd051_tr, fee_mode="030", max_dt="2024-12-31", df_4to5_sub=sub45_tr["SJ110_113"])
    mp_tr = p5.build_p5_master_pool(c_p2_tr, raw45_tr, fee_mode="030", use_pass_top1=False)
    rd52_tr = bw.build_rd052_zt_maps(ev6, max_dt="2024-12-31", strats_only={"3to4", "pry", "4to5"})["030"]

    # Compare vs full horizon runs
    assets = p5.load_p5_raw_assets()
    c_p2_fu = assets["c_p2"]
    sub45_fu = build_or_load_4to5_sub(max_date="2026-11-16", force=False)
    sub_pools_fu = bw.extract_suboptimal_pools(c_p2_fu, assets["cache_base"], rd051_feat, fee_mode="030", max_dt="2026-11-16", df_4to5_sub=sub45_fu["SJ110_113"])
    mp_fu = p5.build_p5_master_pool(c_p2_fu, assets["raw_4to5"], fee_mode="030", use_pass_top1=False)
    rd52_fu = bw.build_rd052_zt_maps(ev6, max_dt="2026-11-16", strats_only={"3to4", "pry", "4to5"})["030"]

    idx_fu = {d: i for i, d in enumerate(c_p2_fu["cal_5y"])}
    idx_tr = {d: i for i, d in enumerate(c_p2_tr["cal_5y"])}

    def _run_pair(tag: str, pool_key: str | None, use_rd52: bool, a4_veto: bool = False):
        if a4_veto:
            sf = build_a4_veto_sim(c_p2_fu, assets["raw_4to5"], rd051_feat, "A4_veto_n3_dm40", "030")
            st = build_a4_veto_sim(c_p2_tr, raw45_tr, rd051_tr, "A4_veto_n3_dm40", "030")
        else:
            mf, mt = mp_fu, mp_tr
            ef = sub_pools_fu[pool_key] if pool_key else pd.DataFrame()
            et = sub_pools_tr[pool_key] if pool_key else pd.DataFrame()
            if use_rd52:
                mf, _ = bw.apply_rd052_to_master_df(mf, rd52_fu, idx_fu)
                mt, _ = bw.apply_rd052_to_master_df(mt, rd52_tr, idx_tr)
                if not ef.empty:
                    ef, _ = bw.apply_rd052_to_master_df(ef, rd52_fu, idx_fu)
                if not et.empty:
                    et, _ = bw.apply_rd052_to_master_df(et, rd52_tr, idx_tr)
            sf = bw.run_empty_fill_pos6(mf, ef, c_p2_fu["cal_5y"])
            st = bw.run_empty_fill_pos6(mt, et, c_p2_tr["cal_5y"])

        df_f = sf["trades_df"][sf["trades_df"]["exit_date"] <= "2024-12-31"].sort_values(["buy_date", "code"]).reset_index(drop=True)
        df_t = st["trades_df"][st["trades_df"]["exit_date"] <= "2024-12-31"].sort_values(["buy_date", "code"]).reset_index(drop=True)
        assert len(df_f) == len(df_t), f"Trunc count mismatch {tag}: {len(df_f)} vs {len(df_t)}"
        assert list(zip(df_f["buy_date"], df_f["code"], df_f["strategy"])) == list(zip(df_t["buy_date"], df_t["code"], df_t["strategy"]))
        ret_d = float(np.max(np.abs(df_f["net_ret"].to_numpy(float) - df_t["net_ret"].to_numpy(float)))) if len(df_f) else 0.0
        last_ex = str(df_f["exit_date"].max())
        pos_c = [i for i, d in enumerate(c_p2_tr["cal_5y"]) if d <= last_ex]
        mtm_d = float(np.max(np.abs(sf["dr_5y"][pos_c] - st["dr_5y"][pos_c])))
        assert ret_d == 0.0 and mtm_d == 0.0, f"Leakage on {tag}: ret={ret_d}, mtm={mtm_d}"
        return {"n_le_2024": int(len(df_f)), "max_ret_diff": ret_d, "max_mtm_diff": mtm_d, "pass": True}

    proofs = {}
    for nm, pk, r52, a4 in [
        ("BASE", None, False, False),
        ("A1_20cm_hyb_76_79", "20cm_hyb_76_79", False, False),
        ("A3_20cm_hyb_76_79_rd051", "20cm_hyb_76_79_dm40_eb0", False, False),
        ("A4_veto_n3_dm40", None, False, True),
        ("B4_pry_p2_150_164", "pry_p2_150_164", False, False),
        ("B4_pry_p2_155_164", "pry_p2_155_164", False, False),
        ("C_B4_150_plus_RD052", "pry_p2_150_164", True, False),
        ("C_BASE_plus_RD052", None, True, False),
    ]:
        proofs[nm] = _run_pair(nm, pk, r52, a4)
        print(f"  TRUNC {nm:25s}: n={proofs[nm]['n_le_2024']}, max_diff=0.0 [PASS]", flush=True)
    return proofs


def main():
    t0 = time.time()
    print("[Dir 1] Loading assets, RD051 features, and RD052 events ...", flush=True)
    assets = p5.load_p5_raw_assets()
    c_p2 = assets["c_p2"]
    c_base = assets["cache_base"]
    raw_4to5 = assets["raw_4to5"]
    cal_5y = c_p2["cal_5y"]
    idx_5y = {d: i for i, d in enumerate(cal_5y)}

    rd051_feat = pd.read_parquet(f"{bw.RD051}/rd051_self_pattern_features_pit.parquet")
    ev6 = pd.read_parquet(f"{bw.RD052}/rd052_exit_scorecard_events.parquet")
    sub45 = build_or_load_4to5_sub(max_date="2026-11-16")

    results_030 = {}
    results_050 = {}
    csv_rows = []

    def _add_csv_row(exp_id: str, fee: str, ev: dict):
        mq = ev["monthly_quarterly"]
        da = ev.get("diff_audit", {})
        add_is = da.get("added_stats", {}).get("IS_2123", {})
        add_oos = da.get("added_stats", {}).get("OOS_2426", {})
        add_all = da.get("added_stats", {}).get("FULL_5Y", {})
        w5 = ev["windows"]["FULL_5Y"]
        wis = ev["windows"]["IS_2123"]
        woos = ev["windows"]["OOS_2426"]
        wwf = ev["windows"]["WF_2326"]
        w25 = ev["windows"]["Y2025_2026"]
        w26 = ev["windows"]["Y2026"]
        wh2 = ev["windows"]["Y2026_H2"]
        csv_rows.append({
            "exp_id": exp_id, "group": ev["group"], "fee": fee,
            "n": w5["n"], "tpy": w5["trades_per_year"], "wr": w5["wr_pct"], "plr": w5["plr"], "mean": w5["mean_pct"],
            "nav_5y": w5["nav"], "ex5_5y": w5["ex_top5_nav"], "mdd_5y": w5["daily_mdd_pct"], "sh_5y": w5["daily_sharpe"], "cal_5y": w5["daily_calmar"],
            "ex_csi_5y": w5["excess_csi300_pp"],
            "nav_is": wis["nav"], "wr_is": wis["wr_pct"], "mdd_is": wis["daily_mdd_pct"],
            "nav_oos": woos["nav"], "wr_oos": woos["wr_pct"], "mdd_oos": woos["daily_mdd_pct"], "sh_oos": woos["daily_sharpe"],
            "nav_wf": wwf["nav"], "nav_2526": w25["nav"], "nav_2026": w26["nav"], "mdd_2026": w26["daily_mdd_pct"], "nav_26h2": wh2["nav"],
            "m60_pos_cnt": mq["m60_2112_2611"]["pos_cnt"], "m60_pos_pct": mq["m60_2112_2611"]["pos_pct"],
            "m61_pos_cnt": mq["m61_all_cal"]["pos_cnt"], "m61_pos_pct": mq["m61_all_cal"]["pos_pct"],
            "q20_pos_cnt": mq["q20_22q1_26q4"]["pos_cnt"], "q20_pos_pct": mq["q20_22q1_26q4"]["pos_pct"],
            "n_added": da.get("n_added", 0), "n_removed": da.get("n_removed", 0),
            "add_wr_all": add_all.get("wr_pct"), "add_mean_all": add_all.get("mean_pct"),
            "add_n_is": add_is.get("n"), "add_wr_is": add_is.get("wr_pct"), "add_mean_is": add_is.get("mean_pct"),
            "add_n_oos": add_oos.get("n"), "add_wr_oos": add_oos.get("wr_pct"), "add_mean_oos": add_oos.get("mean_pct"),
            "p_5y": ev["paired_vs_base"].get("FULL_5Y", {}).get("paired_perm_p_2sided"),
            "p_oos": ev["paired_vs_base"].get("OOS_2426", {}).get("paired_perm_p_2sided"),
        })

    for fm in ("030", "050"):
        print(f"\n[Dir 1 | fee={fm}bps] Running Baseline, Exp A, Exp B, Exp C ...", flush=True)
        mp_base = p5.build_p5_master_pool(c_p2, raw_4to5, fee_mode=fm, use_pass_top1=False)
        sim_base = p5.run_priority_sim(mp_base, bw.base_v22_rank_fn(), cal_5y, allow_untrig=True)
        ev_base = bw.evaluate_full_suite("BASE_V22_1S", "0_BASE", sim_base, c_p2, base_sim_ref=sim_base)

        pools_sub = bw.extract_suboptimal_pools(c_p2, c_base, rd051_feat, fee_mode=fm, df_4to5_sub=sub45["SJ110_113"])
        rd52_34p_map = bw.build_rd052_zt_maps(ev6, strats_only={"3to4", "pry", "4to5"})[fm]
        rd52_all_map = bw.build_rd052_zt_maps(ev6, strats_only=None)[fm]

        exp_dict = {"BASE_V22_1S": ev_base}
        _add_csv_row("BASE_V22_1S", fm, ev_base)

        # --- Experiment A1..A3 ---
        exp_a_specs = [
            ("A1_20cm_hyb_76_79", "A_20CM_POS6", "20cm_hyb_76_79"),
            ("A1_20cm_orig_76_79", "A_20CM_POS6", "20cm_orig_76_79"),
            ("A2_20cm_hyb_78_79", "A_20CM_POS6", "20cm_hyb_78_79"),
            ("A2_20cm_orig_78_79", "A_20CM_POS6", "20cm_orig_78_79"),
            ("A3a_20cm_hyb_76_79_dm40_eb0", "A_20CM_RD051", "20cm_hyb_76_79_dm40_eb0"),
            ("A3b_20cm_hyb_76_79_eb0", "A_20CM_RD051", "20cm_hyb_76_79_eb0"),
            ("A3c_20cm_hyb_76_79_noscum3", "A_20CM_RD051", "20cm_hyb_76_79_noscum3"),
            ("A3d_20cm_hyb_76_79_noscum1", "A_20CM_RD051", "20cm_hyb_76_79_noscum1"),
        ]
        for eid, grp, pkey in exp_a_specs:
            edf = pools_sub[pkey]
            sim = bw.run_empty_fill_pos6(mp_base, edf, cal_5y)
            ev = bw.evaluate_full_suite(eid, grp, sim, c_p2, base_sim_ref=sim_base, standalone_df=edf)
            exp_dict[eid] = ev
            _add_csv_row(eid, fm, ev)

        # --- Experiment A4: 20cm >= 80 internal RD051 scumbag veto ---
        for a4_nm in ("A4_veto_n3_dm40", "A4_veto_n2_dm40", "A4_veto_dm40_all"):
            sim = build_a4_veto_sim(c_p2, raw_4to5, rd051_feat, a4_nm, fm)
            ev = bw.evaluate_full_suite(a4_nm, "A4_20CM_GE80_VETO", sim, c_p2, base_sim_ref=sim_base)
            exp_dict[a4_nm] = ev
            _add_csv_row(a4_nm, fm, ev)

        # --- Experiment B1..B5 ---
        exp_b_specs = [
            ("B1_2to3_v21_84_89", "B1_2TO3", "2to3_v21_84_89"),
            ("B1_2to3_v21_86_89", "B1_2TO3", "2to3_v21_86_89"),
            ("B1_2to3_orig_84_89", "B1_2TO3", "2to3_orig_84_89"),
            ("B1_2to3_orig_86_89", "B1_2TO3", "2to3_orig_86_89"),
            ("B2_1to2_hyg_285_3047", "B2_1TO2", "1to2_hyg_285_3047"),
            ("B2_1to2_hyg_295_3047", "B2_1TO2", "1to2_hyg_295_3047"),
            ("B2_1to2_sim_295_3047", "B2_1TO2", "1to2_sim_295_3047"),
            ("B3_3to4_p2_84_89", "B3_3TO4", "3to4_p2_84_89"),
            ("B3_3to4_p2_86_89", "B3_3TO4", "3to4_p2_86_89"),
            ("B3_3to4_base_84_89", "B3_3TO4", "3to4_base_84_89"),
            ("B3_3to4_base_86_89", "B3_3TO4", "3to4_base_86_89"),
            ("B4_pry_p2_150_164", "B4_PRY", "pry_p2_150_164"),
            ("B4_pry_p2_155_164", "B4_PRY", "pry_p2_155_164"),
            ("B4_pry_base_150_164", "B4_PRY", "pry_base_150_164"),
            ("B4_pry_base_155_164", "B4_PRY", "pry_base_155_164"),
            ("B5_4to5_sj_110_113", "B5_4TO5_NEG", "4to5_sj_110_113"),
        ]
        qualified_b_keys = []
        for eid, grp, pkey in exp_b_specs:
            edf = pools_sub[pkey]
            sim = bw.run_empty_fill_pos6(mp_base, edf, cal_5y)
            ev = bw.evaluate_full_suite(eid, grp, sim, c_p2, base_sim_ref=sim_base, standalone_df=edf)
            exp_dict[eid] = ev
            _add_csv_row(eid, fm, ev)

            # Check Admission Gate: standalone 1-slot AND raw IS & OOS both positive & WR >= 55% & MDD <= base MDD
            ss_is = ev["standalone_pool_stats"]["single_slot"]["IS_2123"]
            ss_oo = ev["standalone_pool_stats"]["single_slot"]["OOS_2426"]
            ss_all = ev["standalone_pool_stats"]["single_slot"]["FULL_5Y"]
            mdd_ok = ev["windows"]["FULL_5Y"]["daily_mdd_pct"] <= ev_base["windows"]["FULL_5Y"]["daily_mdd_pct"] + 0.01
            qual = (ss_is["mean_pct"] > 0 and ss_oo["mean_pct"] > 0 and ss_all["wr_pct"] >= 55.0 and mdd_ok)
            ev["passes_b_admission_gate"] = bool(qual)
            if qual:
                qualified_b_keys.append((eid, pkey))

        # --- Also check B4 placed right after pry>=165 (same priority tier 3 vs Pos6) and B_COMBO ---
        if qualified_b_keys:
            print(f"  [Admission Gate PASSED @ {fm}bps]: {[x[0] for x in qualified_b_keys]}", flush=True)
        # B_COMBO: since only B4 (pry_p2_150_164 / 155_164) qualifies, test B4_pry_p2_150_164 as B_COMBO_Best
        # AND test B4_pry_p2_150_164 placed at rank 3.5 (after pry>=165, before 2to3) vs Pos6 (rank 950)
        edf_150 = pools_sub["pry_p2_150_164"]
        df_b_rk35 = mp_base.copy()
        df_b_rk35["_rk_ov"] = bw.base_v22_rank_fn()(df_b_rk35)
        df_e_rk35 = edf_150.copy()
        df_e_rk35["_rk_ov"] = 3  # after pry (3), wait use scaled *10 -> 35!
        df_b_rk35["_rk_ov"] = df_b_rk35["_rk_ov"] * 10
        df_e_rk35["_rk_ov"] = 35
        comb_35 = pd.concat([df_b_rk35, df_e_rk35], ignore_index=True)
        sim_b4_rk35 = p5.run_priority_sim(comb_35, lambda d: d["_rk_ov"].to_numpy(int), cal_5y, allow_untrig=True)
        ev_b4_rk35 = bw.evaluate_full_suite("B4_pry_p2_150_164_AfterPry", "B_COMBO", sim_b4_rk35, c_p2, base_sim_ref=sim_base, standalone_df=edf_150)
        exp_dict["B4_pry_p2_150_164_AfterPry"] = ev_b4_rk35
        _add_csv_row("B4_pry_p2_150_164_AfterPry", fm, ev_b4_rk35)

        # --- Experiment C: Qualified empty-fill + RD052 (only 3to4 / pry / 4to5 CBL1 5m ZT) ---
        mp_rd52_34p, n_mod_base = bw.apply_rd052_to_master_df(mp_base, rd52_34p_map, idx_5y)
        mp_rd52_all, n_mod_all = bw.apply_rd052_to_master_df(mp_base, rd52_all_map, idx_5y)

        # C0: Base + RD052 (3to4/pry/4to5) vs Base + RD052 (all strats control)
        sim_c0 = p5.run_priority_sim(mp_rd52_34p, bw.base_v22_rank_fn(), cal_5y, allow_untrig=True)
        ev_c0 = bw.evaluate_full_suite("C0_BASE_plus_RD052_34PRY45", "C_RD052", sim_c0, c_p2, base_sim_ref=sim_base)
        ev_c0["n_rd052_pool_mod"] = n_mod_base
        exp_dict["C0_BASE_plus_RD052_34PRY45"] = ev_c0
        _add_csv_row("C0_BASE_plus_RD052_34PRY45", fm, ev_c0)

        sim_c0_all = p5.run_priority_sim(mp_rd52_all, bw.base_v22_rank_fn(), cal_5y, allow_untrig=True)
        ev_c0_all = bw.evaluate_full_suite("C0_CTRL_BASE_plus_RD052_ALL", "C_RD052", sim_c0_all, c_p2, base_sim_ref=sim_base)
        exp_dict["C0_CTRL_BASE_plus_RD052_ALL"] = ev_c0_all
        _add_csv_row("C0_CTRL_BASE_plus_RD052_ALL", fm, ev_c0_all)

        # C1 / C2: B4_pry_p2_150_164 & B4_pry_p2_155_164 + RD052 (3to4/pry/4to5)
        for cid, pkey in [("C1_B4_pry150_plus_RD052", "pry_p2_150_164"), ("C2_B4_pry155_plus_RD052", "pry_p2_155_164")]:
            edf = pools_sub[pkey]
            edf_m, _ = bw.apply_rd052_to_master_df(edf, rd52_34p_map, idx_5y)
            sim_c = bw.run_empty_fill_pos6(mp_rd52_34p, edf_m, cal_5y)
            ev_c = bw.evaluate_full_suite(cid, "C_RD052", sim_c, c_p2, base_sim_ref=sim_base, standalone_df=edf_m)
            exp_dict[cid] = ev_c
            _add_csv_row(cid, fm, ev_c)

        if fm == "030":
            results_030 = exp_dict
        else:
            results_050 = exp_dict

    trunc_proofs = run_truncation_proof_dir1(rd051_feat, ev6)

    out_json = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "fee_030": results_030,
        "fee_050": results_050,
        "truncation_proof_20241231": trunc_proofs,
    }
    with open(f"{OUT_DIR}/dir1_empty_fill_rd052.json", "w", encoding="utf-8") as f:
        json.dump(bw.sanitize_json(out_json), f, ensure_ascii=False, indent=2)
    df_csv = pd.DataFrame(csv_rows)
    df_csv.to_csv(f"{OUT_DIR}/dir1_empty_fill_rd052.csv", index=False, encoding="utf-8-sig")

    print(f"\n[DONE Dir 1 in {time.time()-t0:.1f}s] Saved dir1_empty_fill_rd052.json & .csv")
    print("\n=== DIR 1 SUMMARY @ 030bps ===")
    sub_c = df_csv[df_csv["fee"] == "030"][[
        "exp_id", "n", "wr", "mean", "nav_5y", "mdd_5y", "sh_5y", "nav_is", "nav_oos", "nav_2026",
        "m60_pos_cnt", "q20_pos_cnt", "n_added", "n_removed", "add_wr_is", "add_mean_is", "add_wr_oos", "add_mean_oos"
    ]]
    print(sub_c.to_string(index=False))


if __name__ == "__main__":
    main()
