#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w7a_prep_step3_pools.py — Build compact, strictly causal Step 3 pools (`--mode iv|trunc|full`, <1350 MB RSS)."""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from _w7a_common import CACHE_DIR, VAL_HI, VLT_HI, W2B_DIR, W3B_DIR, W4A_DIR, W4B_DIR, W6B_DIR, assert_no_fwd, rss_mb
from _w7a_policy_amp import load_causal_policy_context, score_policy_amplifier_for_df

for _p in (str(W4A_DIR), str(W4B_DIR), str(W6B_DIR), str(W4B_DIR.parent / "wave2_astock_thermometer/track_erbo_thermo")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import table2_pit_bridge as tb  # noqa: E402
from _wave6b_scorecard import compute_wave6b_scorecard  # noqa: E402
import wave4b_features as w4f  # noqa: E402
from readout_erbo import compute_erbo_readouts, get_erbo_gate  # noqa: E402

S14_KEEP = [
    "date", "ticker", "code", "name", "sw2", "buyable_next", "gap_pct", "pol_sc", "r1", "amt20_yi", "j",
    "tie_orig", "orig_pass_gate", "sc_C_sector_leader", "sc_orig", "score", "orig_sc", "s5a_strict", "d6_s5a_strict",
    "d11_pm_hold", "d3_lhasa_max_10d", "thm_m1_early_no_siphon", "thm_m1x_20cm_1d", "t1o_m2_dead_any_sw2", "t1o_lhb_t0_lhasa",
    "d2_hr30_t", "d4_sw2_r20", "d1_pos180", "d2_is_20cm", "d8_xq_cs_5d", "thm_cs_same_theme_promo2", "thm_m2_sw2_news_minus_px",
    "t1o_m4_mkt_yizi", "t1o_us_drop_x_low_open", "t1o_us_1d_ret",
    "d1_ret1", "d1_ret3", "d1_ret5", "d1_ret10", "d1_ret20", "d1_ret60", "d1_clv", "d1_amp_5d", "d1_bias_ma20", "d1_bias_ma60",
    "d1_pos60", "d1_pos120", "d1_pos750", "d1_dd20", "d1_amt_vs_ma20", "d1_vol_compress", "d1_real_turn", "d1_real_free_mcap",
    "d1_clx_mine", "d2_zt_cnt_5d", "d2_zt_cnt_20d", "d2_zt_cnt_60d", "d2_days_listed", "d3_lhb_clean_inst", "d3_margin_rzjme_vs_amt",
    "d3_margin_elig", "d4_c_sec_score", "d4_c_sec_rank", "d4_sw2_dd120", "d5_inst3_t1", "d6_us_scissor_20d", "d6_us_scissor_60d",
    "d6_us_chain_ex20", "d6_us_chain_r60", "d7_kpl_in20d", "d9_mkt_ew_ret", "d9_bj_ew_r5", "d9_v33_policy_sc",
    "d10_csrk_d1_real_turn", "d10_csrk_d2_hr10_t", "thm_m1_zt_1d", "thm_u3_stage_climax", "thm_st_seal_fmv_ratio", "thm_t0_us_s4_1d",
    "thm_m2_dead_any_sw2",
    "t2_sub_cnt", "t2_bsub_ex5_prior", "t2_bsub_ex10_prior", "t2_dual_ex10_prior", "t2_dual_waves10", "t2_max_waves10",
    "t2_scis_waves10", "t2_bsub_q1_streak", "t2_la_bsub_q1_streak", "t2_la_bsub_q1q2_streak", "t2_bsub_trans_q1_q34",
    "t2_dual_trans_12_brk", "t2_la_bsub_trans_12_brk", "t2_bsub_brk", "t2_any_brk", "t2_q1q2_nobrk", "t2_bsub_t4", "t2_sw2_t4",
    "t2_dual_t4", "t2_scis_t4", "t2_bsub_t4_chg3", "t2_la_sw2_t4_chg3", "t2_bsub_sp1", "t2_dual_sp2", "t2_sw2_sp2",
    "t2_dual_sp2_bps", "t2_bsub_el20_2d", "t2_dual_el20_2d", "t2_bsub_bcn08", "t2_bsub_bcn08_net", "t2_sw2_bcn05", "t2_bsub_bcn05",
    "t2_dual_rel_10d", "t2_dual_diff_new5", "t2_sw2_bc_up5", "t2_bsub_bc_up2", "t2_sw2_early_cnt", "t2_bsub_early_r",
    "t2_dual_early_r", "t2_dual_amt_sh", "t2_bsub_amt_surge", "t2_scis_amt_surge", "t2_scis_rel_5d", "t2_bsub_ext_zt_sh",
    "t2_dual_ext_zt_sh", "t2_bsub_ext_yizi_cnt", "t2_bsub_ir_z60", "t2_sw2_news_z5", "t2_sw2_news_z7", "t2_dual_news_z5",
    "t2_sw2_other_top1_yz", "t2_bsub_other_top1_r1", "t2_bsub_us_ret1", "t2_bsub_us_dec", "t2_sw2_us_dec",
    "t2_mkt_q1_cnt", "t2_la_mkt_q2_cnt", "t2_mkt_q3_cnt", "t2_mkt_top1_vs_5_gap",
    "t1_ret_60d", "t1_dist_ma20", "t1_dist_ma60", "t1_zt_cnt_60d", "t1_turn_20d_mean", "t1_turn_pct",
    "t1_fund_hold_pct_float", "t1_fund_cnt", "t1_top50_pm_cnt", "t1_listed_days", "t1_lhb_inst_net_1d_yi", "t1_amt_20d_mean",
    "pol_amp_macro_5d", "pol_amp_macro_10d", "pol_amp_s1_win10", "pol_amp_s1_win15", "pol_amp_tech_match", "pol_amp_crack_5d", "pol_amp_super_score",
]

W6B_KEEP = [
    "sig_date", "t2_date", "code6", "ticker", "name", "best_sub_id", "amt_yi", "is_20cm", "t1_eod_ok", "t2_buyable_open",
    "t1_cl_ret", "t1_intraday_ret", "t2_op_ret", "t1_is_zt", "t1_op_vs_ma5", "t1_op_vs_lim", "dist_ma20", "dist_ma60",
    "ret_5d_ex_t0", "ret_20d_ex_t0", "ret_60d_ex_t0", "up_days_5d", "prev_pos_60d_box", "pos_60d_box", "pos_120d_box",
    "pos_20d_box", "ma20_slope_5d", "ma5_gt_ma10", "ma10_gt_ma20", "ma_bull_align", "prev_turn", "real_turn_pct",
    "real_turn_20d", "vol_contraction_3v20", "amt_ratio_20d", "turn_ratio_20d", "stk_fmv_mkt_ratio", "stk_seal_to_fmv_pct",
    "stk_amt_mkt_bps", "days_since_prev_zt", "top50_pm_cnt", "fund_hold_pct_float", "lhb_lasa_5d_max", "mkt_up_ratio",
    "t2_sub_cnt", "t2_bsub_sp1", "t2_dual_sp2", "t2_bsub_sp2", "t2_dual_ext_zt_sh", "t2_bsub_ext_zt_sh",
    "t2_bsub_ext_yizi_cnt", "t2_bcn_rel_net_mkt_bps_max", "t2_bcn_rel_mkt_2d_max", "t2_bsub_other_top1_r1",
    "t2_bsub_t4_chg3", "t2_bsub_t4", "t2_sw2_t4", "t2_dual_t4", "t2_scis_t4", "t2_dual_trans_12_brk", "t2_bsub_brk",
    "t2_bsub_q1_streak", "t2_bsub_trans_q1_q34", "t2_dual_ex10_prior", "t2_bsub_ex10_prior", "t2_bsub_ex5_prior",
    "t2_bsub_early_r", "t2_sw2_news_z7", "t2_sw2_news_z5", "t2_dual_news_z5", "t2_bsub_theme_r1", "t2_sw2_other_top1_r1",
    "t2_bsub_el20_2d", "t2_dual_el20_2d", "t2_dual_rel_10d", "t2_dual_waves10", "t2_scis_waves10", "t2_la_mkt_q2_cnt",
    "t2_mkt_q3_cnt", "t2_mkt_top1_vs_5_gap", "t2_bsub_us_ret1", "t2_bsub_us_dec", "t2_sw2_us_dec",
    "ix_rel_lag_5d", "ix_rel_lag_10d", "ix_sp_x_lowpos60", "ix_inst_lead_clean",
    "pol_amp_macro_5d", "pol_amp_macro_10d", "pol_amp_s1_win10", "pol_amp_s1_win15", "pol_amp_tech_match", "pol_amp_crack_5d", "pol_amp_super_score",
    "sc_w6b_base", "sc_w6b_08", "sc_w6b_12", "w6b_ok", "w6b_p_in",
]

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["iv", "trunc", "full"])
    ap.add_argument("--part", default="all", choices=["all", "s14w6b", "erbo"])
    args = ap.parse_args()
    cutoff = {"iv": VAL_HI, "trunc": "2024-12-31", "full": VLT_HI}[args.mode]

    cal = np.array(pd.read_parquet(W6B_DIR / ("_cache/cal_trunc2024.parquet" if args.mode == "trunc" else "_cache/cal_full.parquet"))["date"].astype(str).tolist(), dtype="<U10")
    cal = cal[cal <= cutoff]

    if args.part in ("all", "s14w6b"):
        pol_ctx = load_causal_policy_context(cal, cutoff=cutoff)
        raw_dfs, pairs = {}, set()
        s14_set = set(S14_KEEP)
        for fam in ("s1", "s2", "s3", "s4"):
            p_iv = W2B_DIR / f"_cache/pool_{fam}_isval.parquet"
            avail = set(pq.ParquetFile(p_iv).schema_arrow.names)
            rc = sorted(s14_set & avail)
            if args.mode == "trunc":
                df = pd.read_parquet(W2B_DIR / f"_cache/trunc_{fam}_20241231.parquet", columns=rc)
            elif args.mode == "iv":
                df = pd.read_parquet(p_iv, columns=rc)
            else:
                df = pd.concat([pd.read_parquet(p_iv, columns=rc),
                                pd.read_parquet(W2B_DIR / f"_cache/pool_{fam}_vault.parquet", columns=rc)], ignore_index=True)
            assert_no_fwd(df)
            df = df[df["date"].astype(str) <= cutoff].sort_values(["date", "ticker"]).reset_index(drop=True)
            raw_dfs[fam] = df
            pairs.update(zip(df["date"].astype(str), df["ticker"].astype(str).str[:6]))
        t1_df = tb.load_table1_for_candidates(pairs, cutoff=cutoff)
        gc.collect()
        tb_ctx = tb.load_table2_context(cutoff)
        for fam in ("s1", "s2", "s3", "s4"):
            df = raw_dfs.pop(fam)
            pa = score_policy_amplifier_for_df(df, pol_ctx, date_col="date", sector_col="sw2")
            df = pd.concat([df, pa], axis=1)
            enriched = tb.attach_table2_features(df, tb_ctx, t1_df=t1_df, date_col="date")
            keep = [c for c in dict.fromkeys(S14_KEEP) if c in enriched.columns]
            out = enriched[keep].copy()
            assert_no_fwd(out)
            out.to_parquet(CACHE_DIR / f"s3p_{args.mode}_{fam}.parquet", index=False)
            print(f"  [S3P {args.mode} {fam}] rows={len(out)} cols={out.shape[1]} RSS={rss_mb()} MB", flush=True)
            del df, pa, enriched, out; gc.collect()
        del raw_dfs, tb_ctx, t1_df; gc.collect()

        frz = json.loads((W6B_DIR / "round_9_frozen_params.json").read_text())
        w6b_avail = set(pq.ParquetFile(W6B_DIR / "_cache/pool_isval.parquet").schema_arrow.names)
        w6b_rc = sorted((set(W6B_KEEP) | {"t1_eod_ok", "t2_buyable_open"}) & w6b_avail)
        if args.mode == "trunc":
            pw = pd.read_parquet(W6B_DIR / "_cache/pool_trunc2024.parquet", columns=w6b_rc)
            fw = pd.read_parquet(W6B_DIR / "_cache/fwd_trunc2024.parquet", columns=["f_ht_2", "f_ao_2"])
        elif args.mode == "iv":
            pw = pd.read_parquet(W6B_DIR / "_cache/pool_isval.parquet", columns=w6b_rc)
            fw = pd.read_parquet(W6B_DIR / "_cache/fwd_isval.parquet", columns=["f_ht_2", "f_ao_2"])
        else:
            pw = pd.concat([pd.read_parquet(W6B_DIR / "_cache/pool_isval.parquet", columns=w6b_rc),
                            pd.read_parquet(W6B_DIR / "_cache/pool_vault.parquet", columns=w6b_rc)], ignore_index=True)
            fw = pd.concat([pd.read_parquet(W6B_DIR / "_cache/fwd_isval.parquet", columns=["f_ht_2", "f_ao_2"]),
                            pd.read_parquet(W6B_DIR / "_cache/fwd_vault.parquet", columns=["f_ht_2", "f_ao_2"])], ignore_index=True)
        m_w = pw["sig_date"].astype(str).to_numpy() <= cutoff
        pw, fw = pw.loc[m_w].reset_index(drop=True), fw.loc[m_w].reset_index(drop=True)
        pw["sc_w6b_base"] = compute_wave6b_scorecard(pw, frz["params"]).astype(np.float32)
        pw["sc_w6b_08"] = compute_wave6b_scorecard(pw, {**frz["params"], "w_wash": round(frz["params"]["w_wash"] * 0.8, 2)}).astype(np.float32)
        pw["sc_w6b_12"] = compute_wave6b_scorecard(pw, {**frz["params"], "w_wash": round(frz["params"]["w_wash"] * 1.2, 2)}).astype(np.float32)
        pw["w6b_p_in"] = pd.to_numeric(fw["f_ao_2"], errors="coerce").to_numpy(np.float32)
        pw["w6b_ok"] = (pw["t1_eod_ok"].to_numpy(bool) & pw["t2_buyable_open"].to_numpy(bool) & (fw["f_ht_2"].to_numpy(int) == 1) & np.isfinite(pw["w6b_p_in"]) & (pw["w6b_p_in"] > 0))
        pa_w = score_policy_amplifier_for_df(pw, pol_ctx, date_col="sig_date", sector_col="best_sub_id")
        for c in pa_w.columns:
            pw[c] = pa_w[c].to_numpy(np.float32)
        pw = pw[[c for c in dict.fromkeys(W6B_KEEP) if c in pw.columns]].copy()
        assert_no_fwd(pw)
        pw.to_parquet(CACHE_DIR / f"s3p_{args.mode}_w6b.parquet", index=False)
        print(f"  [S3P {args.mode} w6b] rows={len(pw)} cols={pw.shape[1]} RSS={rss_mb()} MB", flush=True)
        del pw, fw, pol_ctx; gc.collect()

    if args.part in ("all", "erbo"):
        all_e = set(pq.ParquetFile(W3B_DIR / "_cache/pool_erbo_is.parquet").schema_arrow.names)
        need_e = {
            "sig_date", "code", "ticker", "pit_name", "best_theme", "t1_buyable_open", "t1o_gap_pct",
            "d1_amt_yi", "d1_fmv_yi", "d1_bias_ma20", "d1_pos60", "d1_real_turn", "d1_clv", "d2_hr30_t",
            "d3_lhasa_max_10d", "d4_c_sec_score", "d6_us_scissor_20d",
            "w1a_sc_final", "w1a_sc_t1o", "w1a_sc_inst", "w1a_sc_inst_t1o", "w1a_tie_coev",
            "thm_cs_in_fangong_5d", "thm_m3_awake_strict", "thm_m2_sw2_flash_rk5", "thm_m2_dead_any_sw2",
            "thm_t0_auc_peer_nuke", "thm_st_zt20_cnt_t", "thm_st_yest_zt20_prem", "thm_st_zb20_rate_t",
            "thm_fn_stk_20d_days", "t1o_us_s4_5d", "t1o_m4_peer_nuke", "t1o_m4_peer_yizi_cnt",
            "t1o_m4_peer_overheat_gt45", "t1o_fn_stale_rehash", "t1o_fn_stk_24h_denial", "t1o_us_drop_lt3",
        }
        light_e = sorted(need_e & all_e)
        parts = [pd.read_parquet(W3B_DIR / "_cache/pool_erbo_is.parquet", columns=light_e),
                 pd.read_parquet(W3B_DIR / "_cache/pool_erbo_val.parquet", columns=light_e)]
        if args.mode == "full":
            parts.append(pd.read_parquet(W3B_DIR / "_cache/pool_erbo_vault.parquet", columns=light_e))
        de = pd.concat(parts, ignore_index=True)
        de = de.loc[:, ~de.columns.duplicated()]
        de = de[de["sig_date"].astype(str) <= cutoff].sort_values(["sig_date", "code"]).reset_index(drop=True)
        ctx_e = w4f.Wave4BFeatureContext(cutoff=cutoff, max_date_load=cutoff)
        sfc_use = ["dist_ma20", "dist_ma60", "lhb_inst_net_yi", "lhb_lasa_buy_pct", "fund_cnt", "top50_pm_cnt", "ret_60d"]
        fe = ctx_e.attach_to_pool(de[["sig_date", "code"]], include_sfc=True, sfc_cols=sfc_use)
        del ctx_e; gc.collect()
        miss_c = [c for c in de.columns if c not in fe.columns]
        fe_full = pd.concat([fe, de[miss_c].reset_index(drop=True)], axis=1)
        del fe; gc.collect()
        ro = compute_erbo_readouts(fe_full)
        pol_ctx = load_causal_policy_context(cal, cutoff=cutoff)
        pa_e = score_policy_amplifier_for_df(de, pol_ctx, date_col="sig_date", sector_col="best_theme")
        keep_fe = [c for c in ("mr_scis_t4", "mr_scis_t2", "mr_scis_rel5", "mr_scis_amtsrg", "mr_bsub_q1_streak",
                               "mr_bsub_tr_q1_to_q34", "mr_dual_F_up_dn_spread_ratio_2d", "mr_dual_theme_rel_10d",
                               "mr_max_el20_2d", "mr_max_b08_2d", "mr_max_b05_2d", "mr_any_brk", "mr_any_brk_rec",
                               "mr_any_q2q1", "mr_bsub_F_us_decouple_signal", "mr_bsub_ex_10d_prior",
                               "sfc_dist_ma20", "sfc_dist_ma60", "sfc_lhb_inst_net_yi", "sfc_lhb_lasa_buy_pct",
                               "sfc_fund_cnt", "sfc_top50_pm_cnt", "sfc_ret_60d") if c in fe_full.columns]
        out_e = pd.concat([de[["sig_date", "code", "ticker", "pit_name", "best_theme", "t1_buyable_open", "t1o_gap_pct", "d1_amt_yi", "d1_fmv_yi", "d1_bias_ma20", "d1_pos60", "d1_real_turn", "d1_clv", "d2_hr30_t", "d3_lhasa_max_10d", "d4_c_sec_score", "d6_us_scissor_20d"]],
                           ro[["sc_inst_t1o", "tie_thermo", "delta_erbo_primary", "sc_w4b_erbo_base"]],
                           fe_full[keep_fe], pa_e], axis=1)
        out_e["erbo_gate"] = get_erbo_gate(de)
        out_e.to_parquet(CACHE_DIR / f"s3p_{args.mode}_erbo.parquet", index=False)
        print(f"  [S3P {args.mode} erbo] rows={len(out_e)} cols={out_e.shape[1]} RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
