#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_chain_luck_and_s3_check.py — Exact counterfactual stripping of 6.25/6.29 chain luck & S3 merge check."""
from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path

import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _wave1c_lib as wlib  # noqa: E402
import _ice_lib as il  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import s5_s43_integration as s5i  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4  # noqa: E402
import step5_forward_mirror_daybyday_c2 as s5  # noqa: E402


def main() -> None:
    t0 = time.time()
    assets = ydl.load_all_assets()
    dm = il.build_or_load_ice_table()
    enr = pickle.load(open(wlib.CACHE_DIR / "s41_enriched_with_abn.pkl", "rb"))
    df_abn = pd.read_parquet(wlib.HD_DIR / "_cache/p1_abn12_trades_full.parquet")
    px_bundle = pickle.load(open(wlib.HD_DIR / "_cache/hd_px_dict.pkl", "rb"))
    cal_full = [str(d)[:10] for d in assets["cal_full"]]
    prev_m = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}

    def _prep(df_in: pd.DataFrame) -> pd.DataFrame:
        d = s5.apply_live_c2(s5.attach_live_helper_daybyday(df_in, prev_m), 8.0)
        mcols = ["sid", "buy_date", "code6", "space_10d100_t1", "space_30d200_t1", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "zdjk_json_same_dt"]
        src = df_in[mcols].drop_duplicates(["sid", "buy_date", "code6"])
        d = d.drop(columns=[c for c in mcols[3:] if c in d.columns]).merge(src, on=["sid", "buy_date", "code6"], how="left")
        im = d[["sig_date"]].merge(dm[["date", "mkt_ice_3d_max"]], left_on="sig_date", right_on="date", how="left")
        d["mkt_ice_3d_max"] = im["mkt_ice_3d_max"].fillna(0).to_numpy(int)
        return d

    d30_9, d80_9 = _prep(enr["df30_9"]), _prep(enr["df80_9"])
    d5_sz = enr["df_5b"][enr["df_5b"]["actionable_sz_avoid_sw"]].copy()
    dd20 = enr["df_d20"][enr["df_d20"]["l6b_switch_on"]].copy()
    d30_t0 = pd.concat([d30_9, h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", False),
                        h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", False)], ignore_index=True)
    d80_t0 = pd.concat([d80_9, h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", True),
                        h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", True)], ignore_index=True)

    win_rules = ["A1_zdjk", "A2_letter_all", "A3_10d100_le0", "A4_30d200_le15"]
    m_s4_pure = (df_abn["t1_min_abn_space"] > 0) & (df_abn["t1_reg_letter_10d"] == 0) & df_abn["t1_days_since_last_zt"].between(1, 2) & (df_abn["t1_real_turn_pct"] > 35.0) & df_abn["open_ret"].between(-0.03, 0.03)
    m_s3_pure = (df_abn["t1_min_abn_space"] > 0) & (df_abn["t1_reg_letter_10d"] == 0) & (df_abn["t1_real_turn_pct"] > 35.0) & df_abn["open_ret"].between(-0.03, 0.03)

    variants = [
        ("S4_Pure", df_abn[m_s4_pure]),
        ("S4_NoChain0625", df_abn[m_s4_pure & ~((df_abn["buy_d"] == "2026-06-25") & (df_abn["code6"] == "600397"))]),
        ("S4_NoZFKJ_20cm", df_abn[m_s4_pure]),
        ("S3_Pure", df_abn[m_s3_pure]),
        ("S3_NoChain0625", df_abn[m_s3_pure & ~((df_abn["buy_d"] == "2026-06-25") & (df_abn["code6"] == "600397"))]),
    ]

    rows = []
    for scope, raw30, raw80, base_prio in [
        ("S43_9Strat", d30_9, d80_9, dict(s4.S42_PRIO)),
        ("S43_WithTier0_SZ", d30_t0, d80_t0, {**s4.S42_PRIO, "s_5ban": 0.1, "s_duli_20cm": 0.2}),
    ]:
        m_v_30, m_v_80 = h7.build_filter_mask(raw30, win_rules, True), h7.build_filter_mask(raw80, win_rules, True)
        b30_f, b80_f = raw30[~m_v_30].copy(), raw80[~m_v_80].copy()
        rk_b = s2b.make_custom_rank_key(base_prio, "s4_default", None)
        rf_30, rf_80 = s2b.run_9strat_slot_sim(assets, b30_f, b80_f, rk_b, "2025-01-02", "2026-12-03")
        rows.append(h7.eval_windows(rf_30, rf_80, scope, "01_BASE_VetoL4_AbnA1to4", {"abn_n": 0}))
        # Also baseline without 2026-06-29 正帆科技
        nz30 = b30_f[~((b30_f["buy_date"] == "2026-06-29") & (b30_f["code6"] == "688596"))]
        nz80 = b80_f[~((b80_f["buy_date"] == "2026-06-29") & (b80_f["code6"] == "688596"))]
        rnz_30, rnz_80 = s2b.run_9strat_slot_sim(assets, nz30, nz80, rk_b, "2025-01-02", "2026-12-03")
        rows.append(h7.eval_windows(rnz_30, rnz_80, scope, "01b_BASE_No0629ZFKJ", {"abn_n": 0}))

        for vnm, vdf in variants:
            a30 = s5i.build_abn_s4_records(vdf, px_bundle, cal_full, "zt_ride_93", 0.0030)
            a80 = s5i.build_abn_s4_records(vdf, px_bundle, cal_full, "zt_ride_93", 0.0080)
            src30, src80 = (nz30, nz80) if vnm == "S4_NoZFKJ_20cm" else (b30_f, b80_f)
            d30_m, d80_m = pd.concat([src30, a30], ignore_index=True), pd.concat([src80, a80], ignore_index=True)
            for p_lbl, p_val in [("P14", 14.0), ("P5.5", 5.5), ("P2.5", 2.5)]:
                rk_m = s2b.make_custom_rank_key({**base_prio, "s_abn12": p_val}, "s4_default", None)
                r30, r80 = s2b.run_9strat_slot_sim(assets, d30_m, d80_m, rk_m, "2025-01-02", "2026-12-03")
                abn_taken = int((r80["tdf"]["sid"] == "s_abn12").sum())
                rows.append(h7.eval_windows(r30, r80, scope, f"{vnm}__{p_lbl}", {"abn_n": abn_taken}))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(wlib.OUT_DIR / "h8_chain_luck_and_s3.csv", index=False)
    print(f"[step3 DONE in {time.time()-t0:.1f}s]")
    print(out_df[["scope", "scheme", "abn_n", "25_80x", "26a_80x", "26b_80x", "26_80x", "26_ex300x", "26_ex3x", "2Y_80x", "2Y_cal"]].to_string(index=False))


if __name__ == "__main__":
    main()
