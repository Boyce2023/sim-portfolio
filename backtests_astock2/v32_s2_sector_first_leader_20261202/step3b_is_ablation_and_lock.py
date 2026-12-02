#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3b_is_ablation_and_lock.py
Strictly IS (<= 2024-12-31) mechanism ablation:
1) Isolates stock-level ldr_boost vs SW2 two-stage vs KPL PIT dual-track contribution.
2) Verifies lightweight S1 extension (no 20-array mmap spike) keeps Peak RSS << 1500 MB with 100% V3.3 parity.
3) Inspects IS yearly stability, Mode A, ex_top3, and IS neighborhood plateau to LOCK representatives for OOS.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import resource
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_s2_sector_first_leader_20261202"
S1_DIR = SIM / "backtests_astock2/v32_policy_v3_drawdown_stratification_20261202"
for _p in (str(OUT_DIR), str(S1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _s2_lib as s2l  # noqa: E402
import _core_sim as cs  # noqa: E402
import _s1_strat_lib as s1l  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402

assert not any(m in sys.modules for m in ("yf" + "inance", "ak" + "share"))


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def extend_ctx_s1_lightweight(ctx: dict, nf_dir: Path, s1_need: pd.DataFrame, cutoff_str: str | None = None) -> None:
    """Lightweight S1 extension: only extends extra S1 tickers & syncs precomputed s5a_strict (0 extra 20-array mmap)."""
    env = ctx["env"]
    dates_all = np.load(nf_dir / "dates.npy").astype("<U10")
    i0 = int(np.searchsorted(dates_all, "2021-01-04", side="left"))
    i1 = (int(np.searchsorted(dates_all, cutoff_str, side="right")) - 1) if cutoff_str else (len(dates_all) - 1)
    sl = slice(i0, i1 + 1)
    dates = dates_all[sl]
    tickers_all = np.load(nf_dir / "tickers.npy").astype(str)
    codes_all = np.load(nf_dir / "codes.npy").astype(str)
    bt_all = np.load(nf_dir / "board_type.npy").astype(np.int8)
    t2j_all = {str(tk): j for j, tk in enumerate(tickers_all)}
    tk2m = {str(tk): m for m, tk in enumerate(env.tickers)}
    d2ts = {str(d): i for i, d in enumerate(env.dates)}

    extra = sorted({str(tk) for tk in s1_need["ticker"].unique() if str(tk) in t2j_all and str(tk) not in tk2m})
    if extra:
        cs._extend_env_tickers(env, nf_dir, sl, dates, tickers_all, codes_all, bt_all, t2j_all, tk2m, extra)

    v3_tags = ctx["v3_tags"]
    for r in s1_need[["date", "ticker", "s5a_strict"]].itertuples(index=False):
        ts = d2ts.get(str(r.date))
        m = tk2m.get(str(r.ticker))
        if ts is None or m is None:
            continue
        key = (ts, m)
        if key not in v3_tags:
            v3_tags[key] = {"s5a_strict": bool(r.s5a_strict)}


IS_WIN = (("IS", "2021-01-04", "2024-12-31"),)


def main() -> None:
    print(f"[Step3b-IS] Start RSS={rss_mb()} MB")
    # Load only columns required for S2 families
    need_s2_cols = [
        "ts", "j", "date", "ticker", "name", "sw2", "sw2_id", "sw2_lcnt",
        "sc_orig", "tie_orig", "rk_wave", "buyable_next", "gap_pct", "s5a_strict",
        "sw2_el", "sw2_rk_el", "sw2_rk_r1", "sw2_rk_r5", "sw2_rk_r20",
        "sw2_d5", "sw2_d20", "sw2_zt5", "sw2_zt1_cnt", "sw2_inst_l3",
        "sw2_streak", "sw2_sh_ratio", "sw2_r5", "sw2_r20", "sw2_dd40_min10", "sw2_pab20",
        "r1", "r5", "r20", "pos180", "brk180", "amt20v60", "amtr20", "ac_gt_ma20",
        "intra_r1_rk", "intra_r5_rk", "intra_r20_rk", "intra_brk180_rk", "fh_sq", "fh_cnt",
        "kpl_best_5d_rk", "kpl_best_1d_rk", "kpl_best_rot_rk", "kpl_best_1d_cnt",
        "kpl_best_5d_cnt", "kpl_best_20d_cnt", "kpl_best_5d_days", "kpl_best_accel",
        "kpl_in_5d", "kpl_intra_r5_rk", "kpl_intra_brk_rk",
    ]
    df_raw = pd.read_parquet(OUT_DIR / "s2_elig_trunc_kpl.parquet", columns=need_s2_cols)
    assert str(df_raw["date"].max()) <= "2024-12-31"
    df_feat = s2l.compute_s2_families(df_raw)

    # Extra mechanism ablation columns strictly inside IS
    sc0 = df_feat["sc_orig"].to_numpy(np.int64)
    valid_sw2 = (df_feat["sw2"].astype(str) != "未知").to_numpy(bool) & (df_feat["sw2_lcnt"].to_numpy(np.int32) >= 5)
    brk180 = np.nan_to_num(df_feat["brk180"].to_numpy(np.float64), nan=0.5)
    pos180 = np.nan_to_num(df_feat["pos180"].to_numpy(np.float64), nan=0.5)
    r20 = np.nan_to_num(df_feat["r20"].to_numpy(np.float64), nan=0.0)
    ac_gt_ma20 = df_feat["ac_gt_ma20"].to_numpy(bool)
    intra_r5 = np.nan_to_num(df_feat["intra_r5_rk"].to_numpy(np.float64), nan=0.5)
    rk_r20 = df_feat["sw2_rk_r20"].to_numpy(np.int32)
    streak = np.nan_to_num(df_feat["sw2_streak"].to_numpy(np.float64), nan=0.0)
    b_rk = df_feat["B_sec_rk"].to_numpy(np.int32)
    kpl_rot_rk = df_feat["kpl_best_rot_rk"].to_numpy(np.int32)
    kpl_1d_cnt = df_feat["kpl_best_1d_cnt"].to_numpy(np.int32)
    kpl_accel = df_feat["kpl_best_accel"].to_numpy(np.float64)

    ldr_brk = np.where(brk180 >= 0.92, 6, np.where(brk180 >= 0.86, 3, 0))
    ldr_pos = np.where(ac_gt_ma20 & (pos180 <= 0.88), 4, np.where(pos180 > 0.94, -4, 0))
    ldr_fresh = np.where((intra_r5 >= 0.65) & (r20 <= 0.45), 4, np.where(r20 > 0.70, -4, 0))
    ldr_boost = ldr_brk + ldr_pos + ldr_fresh
    b_anti_s3 = np.where((rk_r20 <= 5) & (streak >= 2), -12, 0)
    kpl_rot_hot = (kpl_rot_rk <= 8) & (kpl_1d_cnt >= 2) & (kpl_accel >= 0.90)

    # Ablations to dissect E3_dual_rot = sc0 + e3_gate + ldr_boost + b_anti_s3:
    df_feat["sc_ABL_stock_ldr_only"] = sc0 + ldr_boost
    df_feat["sc_ABL_B14_antiS3_ldr"] = sc0 + np.where(valid_sw2 & (b_rk <= 14), 5, -40) + ldr_boost + b_anti_s3
    df_feat["sc_ABL_KPLrot_ldr"] = sc0 + np.where(kpl_rot_hot, 5, -40) + ldr_boost
    df_feat["sc_ABL_E3_noLdr"] = sc0 + np.where(valid_sw2 & (b_rk <= 14) & kpl_rot_hot, 8, np.where(valid_sw2 & ((b_rk <= 8) | kpl_rot_hot), 2, -40)) + b_anti_s3
    df_feat["sc_ABL_E3_noAntiS3"] = sc0 + np.where(valid_sw2 & (b_rk <= 14) & kpl_rot_hot, 8, np.where(valid_sw2 & ((b_rk <= 8) | kpl_rot_hot), 2, -40)) + ldr_boost
    df_feat["sc_ABL_E3_pure_gate"] = np.where(valid_sw2 & ((b_rk <= 8) | (b_rk <= 14) & kpl_rot_hot) & ~((rk_r20 <= 5) & (streak >= 2)), sc0, -999)

    del df_raw
    gc.collect()

    cand_cols = [
        "sc_orig", "sc_D1_cold30", "sc_D4_cold35", "sc_A1_sw2el", "sc_A2_sub",
        "sc_B_top10", "sc_B_top10_antiS3", "sc_C_top14", "sc_E1_pure_top8", "sc_E1_kpl_top8",
        "sc_E2_dual_soft", "sc_E3_dual_rot",
        "sc_ABL_stock_ldr_only", "sc_ABL_B14_antiS3_ldr", "sc_ABL_KPLrot_ldr",
        "sc_ABL_E3_noLdr", "sc_ABL_E3_noAntiS3", "sc_ABL_E3_pure_gate",
    ]
    keep_mask = np.zeros(len(df_feat), dtype=bool)
    for c in cand_cols:
        keep_mask |= (df_feat[c].to_numpy(np.int64) >= 87)
    keep_cols = ["ts", "j", "date", "ticker", "name", "sw2", "buyable_next", "gap_pct", "s5a_strict", "tie_orig", "tie_sec"] + cand_cols
    cand_df = df_feat.loc[keep_mask, keep_cols].copy().reset_index(drop=True)
    del df_feat, keep_mask
    gc.collect()
    print(f"[Step3b-IS] cand_df rows={len(cand_df)}, RSS={rss_mb()} MB")

    # S1 strictly IS
    s1_raw = pd.read_parquet(S1_DIR / "s1_policy_candidates.parquet")
    s1_is = s1_raw[s1_raw["date"] <= "2024-12-31"].copy()
    del s1_raw
    s1_is = s1l.compute_candidate_scores(s1_is)
    s1_need = s1_is[(s1_is["sc_C_sector_leader"] >= 125) | (s1_is["score_v3"] >= 133)].copy().reset_index(drop=True)
    del s1_is
    gc.collect()

    ctx_t = vs.load_v32_context(s2l.NF_TRUNC, s2l.BD_TRUNC, cutoff_str="2024-12-31")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        extend_ctx_s1_lightweight(ctx_t, s2l.NF_TRUNC, s1_need, cutoff_str="2024-12-31")
        s2l.extend_ctx_with_s2_candidates(ctx_t, s2l.NF_TRUNC, cand_df, cutoff_str="2024-12-31")
    print(f"[Step3b-IS] ctx_t extended (lightweight), RSS={rss_mb()} MB")

    s1_c125_sigs = s1l.build_s1_sigs_from_df(ctx_t, s1_need, "sc_C_sector_leader", 125, 5)
    del s1_need
    gc.collect()

    # Verify V3.3 exact parity with lightweight extension!
    ovr_check = dict(ctx_t["sigs"])
    ovr_check["S1"] = s1_c125_sigs
    sp_check = dict(vs.V32_SPEC)
    sp_check["S1"] = ("S1", 125, 40)
    r_chk, _ = vs.sim_v32(
        ctx_t, strat_spec=sp_check, mode="PURE_TIME_NO_SL",
        arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip",
        sigs_override=ovr_check,
    )
    w_chk = s2l.eval_windows(ctx_t["env"], r_chk, IS_WIN)["IS"]
    assert w_chk["n_trades"] == 53 and abs(w_chk["mult"] - 5.342) < 0.002, f"V33 parity fail: {w_chk}"
    print(f"[Step3b-IS] V33_C125 parity OK: {w_chk['n_trades']} trades, mult={w_chk['mult']} (RSS={rss_mb()} MB)")

    specs = [
        ("ORIG", "S2_ORIG", "sc_orig", "tie_orig", 91),
        ("D", "D1_cold30_89", "sc_D1_cold30", "tie_orig", 89),
        ("D", "D4_cold35_89", "sc_D4_cold35", "tie_orig", 89),
        ("A", "A1_sw2el_95", "sc_A1_sw2el", "tie_orig", 95),
        ("A", "A2_sub_99", "sc_A2_sub", "tie_orig", 99),
        ("B", "B_top10_97", "sc_B_top10", "tie_orig", 97),
        ("B", "B_top10_antiS3_95", "sc_B_top10_antiS3", "tie_orig", 95),
        ("B", "B_top10_antiS3_97", "sc_B_top10_antiS3", "tie_orig", 97),
        ("C", "C_top14_97", "sc_C_top14", "tie_orig", 97),
        ("E_KPL", "E1_pure_top8_91", "sc_E1_pure_top8", "tie_sec", 91),
        ("E_KPL", "E1_kpl_top8_103", "sc_E1_kpl_top8", "tie_sec", 103),
        ("E_DUAL", "E2_dual_soft_95", "sc_E2_dual_soft", "tie_sec", 95),
        ("E_DUAL", "E2_dual_soft_97", "sc_E2_dual_soft", "tie_sec", 97),
        ("E_DUAL", "E3_dual_rot_99", "sc_E3_dual_rot", "tie_sec", 99),
        ("E_DUAL", "E3_dual_rot_101", "sc_E3_dual_rot", "tie_sec", 101),
        ("E_DUAL", "E3_dual_rot_101_tieorig", "sc_E3_dual_rot", "tie_orig", 101),
        ("E_DUAL", "E3_dual_rot_103", "sc_E3_dual_rot", "tie_sec", 103),
        # Mechanism ablations!
        ("ABL", "ABL_stock_ldr_only_95", "sc_ABL_stock_ldr_only", "tie_orig", 95),
        ("ABL", "ABL_stock_ldr_only_97", "sc_ABL_stock_ldr_only", "tie_orig", 97),
        ("ABL", "ABL_stock_ldr_only_99", "sc_ABL_stock_ldr_only", "tie_orig", 99),
        ("ABL", "ABL_B14_antiS3_ldr_97", "sc_ABL_B14_antiS3_ldr", "tie_orig", 97),
        ("ABL", "ABL_B14_antiS3_ldr_99", "sc_ABL_B14_antiS3_ldr", "tie_orig", 99),
        ("ABL", "ABL_B14_antiS3_ldr_99_tiesec", "sc_ABL_B14_antiS3_ldr", "tie_sec", 99),
        ("ABL", "ABL_KPLrot_ldr_99", "sc_ABL_KPLrot_ldr", "tie_sec", 99),
        ("ABL", "ABL_KPLrot_ldr_101", "sc_ABL_KPLrot_ldr", "tie_sec", 101),
        ("ABL", "ABL_E3_noLdr_93", "sc_ABL_E3_noLdr", "tie_sec", 93),
        ("ABL", "ABL_E3_noLdr_95", "sc_ABL_E3_noLdr", "tie_sec", 95),
        ("ABL", "ABL_E3_noAntiS3_101", "sc_ABL_E3_noAntiS3", "tie_sec", 101),
        ("ABL", "ABL_E3_pure_gate_89", "sc_ABL_E3_pure_gate", "tie_sec", 89),
        ("ABL", "ABL_E3_pure_gate_91", "sc_ABL_E3_pure_gate", "tie_sec", 91),
    ]

    rows = []
    for fam, nm, col, tie_col, thr in specs:
        s2_sigs = ctx_t["sigs"]["S2"] if nm == "S2_ORIG" else s2l.build_s2_sigs_from_df(ctx_t, cand_df, col, tie_col, thr, top_k=12)
        n_sig_days = sum(
            1 for ts, lst in s2_sigs.items()
            if any(c["score"] >= thr and c["buyable_next"] and not ctx_t["v3_tags"].get((ts, c["m"]), {}).get("s5a_strict", False) for c in lst)
        )
        ovr_s2 = dict(ctx_t["sigs"])
        ovr_s2["S2"] = s2_sigs
        ovr_v33 = dict(ovr_s2)
        ovr_v33["S1"] = s1_c125_sigs

        # Mode B Standalone, V3.2, V3.3
        r_sa, _ = vs.sim_v32(ctx_t, strat_spec={"S2": ("S2", thr, 10)}, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S2",), s5a_mode="skip", sigs_override=ovr_s2)
        w_sa = s2l.eval_windows(ctx_t["env"], r_sa, IS_WIN)["IS"]

        sp_v32 = dict(vs.V32_SPEC); sp_v32["S2"] = ("S2", thr, 10)
        r_v32, _ = vs.sim_v32(ctx_t, strat_spec=sp_v32, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr_s2)
        w_v32 = s2l.eval_windows(ctx_t["env"], r_v32, IS_WIN)["IS"]

        sp_v33 = dict(sp_v32); sp_v33["S1"] = ("S1", 125, 40)
        r_v33, _ = vs.sim_v32(ctx_t, strat_spec=sp_v33, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr_v33)
        w_v33 = s2l.eval_windows(ctx_t["env"], r_v33, IS_WIN)["IS"]

        # Mode A Standalone
        r_ma, _ = vs.sim_v32(ctx_t, strat_spec={"S2": ("S2", thr, 10)}, mode="TRAIL_3_5", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S2",), s5a_mode="skip", sigs_override=ovr_s2)
        w_ma = s2l.eval_windows(ctx_t["env"], r_ma, IS_WIN)["IS"]

        # IS yearly standalone mults
        tr_sa = r_sa["trades"]
        yr_info = []
        for yr in ("2021", "2022", "2023", "2024"):
            sub_y = tr_sa[(tr_sa["signal_date"] >= f"{yr}-01-01") & (tr_sa["signal_date"] <= f"{yr}-12-31")]
            ym = float(np.prod(1.0 + sub_y["ret"].to_numpy(np.float64))) if not sub_y.empty else 1.0
            yr_info.append(f"{yr[2:]}:{ym:.2f}x({len(sub_y)})")

        rows.append({
            "fam": fam, "variant": nm, "sig_d": n_sig_days,
            "sa_n": w_sa["n_trades"], "sa_mult": w_sa["mult"], "sa_mdd": w_sa["mdd_pct"],
            "sa_wr": w_sa["win_rate_pct"], "sa_ex3": w_sa["ex_top3_mult"],
            "v32_mult": w_v32["mult"], "v32_mdd": w_v32["mdd_pct"],
            "v33_mult": w_v33["mult"], "v33_mdd": w_v33["mdd_pct"], "v33_ex3": w_v33["ex_top3_mult"],
            "ma_n": w_ma["n_trades"], "ma_mult": w_ma["mult"],
            "yr_sa": " ".join(yr_info),
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "step3b_is_ablation.csv", index=False)
    print("\n=== IS ABLATION & STABILITY TABLE ===")
    print(out_df.to_string(index=False))
    print(f"\n[Step3b-IS] Peak RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
