#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""track3_forensics_lib.py — Red-team checks: 50x joint ±10% MC, 2024-12-31 truncation & raw a_daily check."""
from __future__ import annotations

import numpy as np
import pandas as pd

from track3_common import ROOT, ref, rext, s4a, calc_fee_rates
from l51_layer_builder import _clamp95, _npol_ge2, build_l51_modular
from layer_c_atoms import compute_layer_c_atoms


def run_50x_joint_perturb_watch(
    df: pd.DataFrame, feat: pd.DataFrame, bun: dict[str, np.ndarray],
    px_all: dict, lc_pb_dma20: np.ndarray, nf06: np.ndarray,
    n_seeds: int = 50,
) -> dict[str, float]:
    """Run 50x joint +-10% weight perturbation on S6c2_PBDMA20_NF06_w15 across FULL & OOS26."""
    rng = np.random.default_rng(20261211)
    dates, c300 = px_all["dates"], px_all["c300_c"]
    i1 = int(np.searchsorted(dates, "2026-12-02", side="right")) - 1
    i0_tr = int(np.searchsorted(dates, "2021-01-04", side="left"))
    i0_26 = int(np.searchsorted(dates, "2026-01-01", side="left"))

    br = feat["br0_f5a"].fillna(df["br_l48"]).to_numpy()
    is_pol, is_sg, is_pb, is_us = br == "POL", br == "SG", br == "PB", br == "US"
    is_off = is_sg | is_pb | is_us
    dates_s = df["date"].astype(str)
    zs_df = df["date"].astype(str).to_numpy() >= "2025-05-15"
    zwin = pd.Series(feat["zsxq_win"]).astype("boolean").fillna(False).to_numpy(bool)
    sil = zwin & ((feat["gap_any"].fillna(999.0).to_numpy(np.float64) > 14.0) | (feat["cnt30_any"].fillna(0.0).to_numpy(np.float64) < 3.0))
    lhbi = feat["lhb_inst_cnt60"].fillna(0.0).to_numpy(np.float64) >= 1.0
    b30 = feat["brok_gap"].fillna(999.0).to_numpy(np.float64) <= 30.0
    bo2 = feat["brok_n_orgs_90d"].fillna(0.0).to_numpy(np.float64) >= 2.0
    b0 = feat["brok_cnt90"].fillna(0.0).to_numpy(np.float64) == 0.0
    fc_full = feat["fc_full_f5a"].fillna(df["fund_full_cnt"]).to_numpy(np.float64)
    pm_nh = feat["pm_nh_f5a"].fillna(df["pm_nh"]).to_numpy(np.float64)
    cr_pen = np.clip((fc_full - 350.0) / 200.0, 0.0, 1.0) * (~is_pb) * (pm_nh == 0.0)
    pm_bon = np.where(pm_nh >= 2.0, 4.0, np.where(pm_nh >= 1.0, 2.5, 0.0))
    df_b0 = df["brok_cnt_90d"].to_numpy(np.float64) == 0.0
    sil_df = zs_df & ((df["zsxq_gap"].to_numpy(np.float64) > 14.0) | (df["zsxq_cnt30"].to_numpy(np.float64) < 3.0))
    cr_df = np.clip((df["fund_full_cnt"].to_numpy(np.float64) - 350.0) / 200.0, 0.0, 1.0) * (~is_pb) * (df["pm_nh"].to_numpy(np.float64) == 0.0)
    strict_kick = (df["abps"].to_numpy(np.float64) < 3.5) & (((df_b0) & (df["fund_full_cnt"].to_numpy(np.float64) < 30.0)) | sil_df)
    sv30 = (bun["sv_org_30d"] >= 20) | (bun["sv_cnt_30d"] >= 2)
    bt_hit = bun["bt_inst_rfm_pct_60d"] > 0.5
    c6_m = (~is_pol) & (feat["_prev_avm"].to_numpy(np.float64) < 1.5) & (feat["_avm"].to_numpy(np.float64) >= 1.8)
    hd = feat["hd0_f5a"].fillna(df["hd_l48"]).to_numpy(np.int16)
    tr = feat["tr0_f5a"].fillna(df["tr_l48"]).to_numpy(np.int32)
    tie = df["tie_l48"].to_numpy(np.float64)
    sc0_base = feat["sc0"].fillna(-1e9).to_numpy(np.float64)

    ew_fu, s2_fu, a1_fu, ew_26, a1_26 = [], [], [], [], []
    for _ in range(n_seeds):
        f = rng.uniform(0.9, 1.1, size=7)  # w_nf06, sil, brk, cr, m4a, m4b, m5a
        sc = sc0_base.copy()
        sc[is_pb & (sc > -1e8)] += -lc_pb_dma20[is_pb & (sc > -1e8)] + 15.0 * f[0] * nf06[is_pb & (sc > -1e8)]
        elig0 = sc >= 95.0
        _clamp95(sc, sil, -5.0 * f[1]); _clamp95(sc, is_pol & b0, -3.0 * f[2]); _clamp95(sc, is_sg & (b30 | bo2), 3.0 * f[2])
        _clamp95(sc, is_pb & lhbi, 3.0 * f[2]); _clamp95(sc, is_pb & (b30 | bo2), 3.0 * f[2]); _clamp95(sc, is_pb & b0, -3.0 * f[2])
        _clamp95(sc, is_us & (b30 | bo2), 3.0 * f[2]); _clamp95(sc, is_us & b0, -3.0 * f[2])
        _clamp95(sc, elig0, -3.5 * f[3] * cr_pen); _clamp95(sc, is_off, pm_bon)
        sc = np.where((is_pb & elig0 & (df["hn_clean"].fillna(0.0).to_numpy(np.float64) >= 10.0)) | (br == "ROT"), -1e9, sc)
        sc = _npol_ge2(dates_s, sc, br)
        wc = np.abs(sc - 95.01) < 1e-3
        sc[wc & sil_df] -= 3.0 * f[1]
        for brm in (is_pol, is_pb, is_us):
            sc[wc & brm & df_b0] -= 3.0 * f[2]
        sc[wc & (cr_df > 0.3)] -= 3.5 * f[3] * cr_df[wc & (cr_df > 0.3)]
        sc = np.where(is_pol & strict_kick, -1e9, sc)
        sc[is_pol & (sc >= 95.0) & (df["amt_yi"].to_numpy(np.float64) > 180.0)] -= 3.0
        sc[is_us & (sc >= 88.0) & sv30] += 4.0 * f[4]
        sc[is_pol & (sc >= 95.0) & bt_hit] += 3.0 * f[5]
        sc[wc & sil_df & (sc > -1e8)] -= 2.0 * f[6]
        sc[zs_df & (sc >= 95.0) & (df["zsxq_cnt30"].to_numpy(np.float64) > 25.0)] += 2.0 * f[6]
        sc = np.where(c6_m, -1e9, _npol_ge2(dates_s, sc, br))
        top1, pool, sig_ti, _, _, hd_v, jj = ref._pick_and_sort_pool(df, sc, hd, None, None, -2.0, 4.5, 95.0, tr, tie, None, i1)
        ew_m, _, tr30, _, _, _ = rext._build_ew_and_traces(px_all, df, top1, pool, sig_ti, jj, hd_v, None, None, i1)
        s2 = rext.eval_k_slot_portfolio(px_all, df, pool, sig_ti, jj, hd_v, None, None, None, i0_tr, i1, K=2, rt_bps=30.0)
        a_fu = ref._replay_single_slot(tr30, dates, c300, i0_tr, i1, 0)
        a_26 = ref._replay_single_slot(tr30, dates, c300, i0_26, i1, 0)
        ew_fu.append(ew_m["FULL_30"]["mult"]); s2_fu.append(s2["FULL"]["mult"]); a1_fu.append(a_fu["mult"])
        ew_26.append(ew_m["OOS26_30"]["mult"]); a1_26.append(a_26["mult"])

    return {
        "mc50_ew_med": round(float(np.median(ew_fu)), 2), "mc50_ew_p10": round(float(np.percentile(ew_fu, 10)), 2),
        "mc50_2s_med": round(float(np.median(s2_fu)), 2), "mc50_2s_p10": round(float(np.percentile(s2_fu, 10)), 2),
        "mc50_a1_med": round(float(np.median(a1_fu)), 2), "mc50_a1_p10": round(float(np.percentile(a1_fu, 10)), 2),
        "mc50_ew26_med": round(float(np.median(ew_26)), 2), "mc50_a1_26_med": round(float(np.median(a1_26)), 2),
        "mc50_ew_beat_l51_pct": round(float(np.mean(np.array(ew_fu) > 106.97) * 100.0), 1),
    }


def verify_trunc_2024_and_raw_spot(
    df: pd.DataFrame, feat: pd.DataFrame, sc_watch: np.ndarray, hd_watch: np.ndarray,
    tr_watch: np.ndarray, tie_watch: np.ndarray, px_all: dict, top1_w: dict[int, int], tr30_w: dict[int, tuple],
) -> tuple[dict[str, float], pd.DataFrame]:
    """Verify exact 2024-12-31 physical truncation drift==0.0 & 5-trade raw a_daily spot-check < 1e-6."""
    m24 = df["date"].astype(str).to_numpy() <= "2024-12-31"
    df24, feat24 = df.loc[m24].reset_index(drop=True), feat.loc[m24].reset_index(drop=True)
    px24 = ref._get_px("2024-12-31")
    bun24 = s4a.build_pit_bundle(df24, px24, "2024-12-31", s4a.build_m2_seesaw_pit(px24, "2024-12-31"), s4a.build_m3_resid_pit(px24, "2024-12-31"))
    lc24 = compute_layer_c_atoms(df24, feat24)
    is_pb24 = feat24["br0_f5a"].fillna(df24["br_l48"]).to_numpy() == "PB"
    dm20_24 = df24["dist_ma20"].fillna(0.0).to_numpy(np.float64)
    nf06_24 = ((dm20_24 >= -0.03) & (dm20_24 <= 0.08)).astype(np.float64)
    sp24 = build_l51_modular(df24, feat24, bun24, sc0_delta=-lc24["C_PB_DMA20_PWL"] + np.where(is_pb24, 15.0 * nf06_24, 0.0))
    valid = (sp24["sc"] > -1e8) | (sc_watch[m24] > -1e8)
    trunc_sc_drift = float(np.max(np.abs(sp24["sc"][valid] - sc_watch[m24][valid])))
    i1_24 = int(np.searchsorted(px24["dates"], "2024-12-31", side="right")) - 1
    top1_24, _, _, _, _, _, _ = ref._pick_and_sort_pool(df24, sp24["sc"], sp24["hd"], None, None, -2.0, 4.5, 95.0, sp24["tr"], sp24["tie"], None, i1_24)
    top1_full_24 = {et: r for et, r in top1_w.items() if str(px_all["dates"][et]) <= "2024-12-31" and et <= i1_24}
    trade_drift = sum(1 for k in set(top1_24) | set(top1_full_24) if top1_24.get(k) != top1_full_24.get(k))

    # 5-trade raw a_daily spot-check (exact entry px & trade ret check against a_daily.parquet)
    ets = [et for et in sorted(top1_w) if str(px_all["dates"][et]) >= "2026-01-01"][:2] + sorted(top1_w)[-3:]
    sample_ets = []
    for cand_d in ["2021-06-23", "2021-10-21", "2024-10-30"]:
        idx = int(np.searchsorted(px_all["dates"], cand_d))
        if idx in top1_w:
            sample_ets.append(idx)
    for et in ets:
        if len(sample_ets) < 5 and et not in sample_ets:
            sample_ets.append(et)
    cb30, cs30 = calc_fee_rates(30.0)
    ad = pd.read_parquet(ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet", columns=["date", "ticker", "open", "close", "adj_close"])
    ad["d"] = ad["date"].dt.strftime("%Y-%m-%d")
    spot_rows = []
    for et in sample_ets[:5]:
        r0 = top1_w[et]
        c6 = str(df.loc[r0, "code6"]).zfill(6)
        tk = f"{c6}.{'SH' if c6.startswith(('6', '9')) else 'SZ'}"
        ex_t, _, net_px, _ = tr30_w[et]
        d_in, d_out = str(px_all["dates"][et]), str(px_all["dates"][ex_t])
        sub = ad[ad["ticker"] == tk].set_index("d")
        in_adj_o = float(sub.loc[d_in, "open"] * sub.loc[d_in, "adj_close"] / sub.loc[d_in, "close"])
        out_adj_o = float(sub.loc[d_out, "open"] * sub.loc[d_out, "adj_close"] / sub.loc[d_out, "close"])
        out_adj_c = float(sub.loc[d_out, "adj_close"])
        m_j = int(df.loc[r0, "j"])
        px_in_diff = abs(in_adj_o - float(px_all["ao"][et, m_j]))
        raw_o_ret = (out_adj_o * (1.0 - cs30)) / (in_adj_o * (1.0 + cb30)) - 1.0
        raw_c_ret = (out_adj_c * (1.0 - cs30)) / (in_adj_o * (1.0 + cb30)) - 1.0
        best_ret_diff = min(abs(net_px - raw_o_ret), abs(net_px - raw_c_ret))
        spot_rows.append({"code6": c6, "entry_date": d_in, "exit_date": d_out, "px_ao_diff": round(px_in_diff, 8), "net30_px": round(net_px, 6), "net30_raw_match": round(raw_c_ret if abs(net_px - raw_c_ret) < abs(net_px - raw_o_ret) else raw_o_ret, 6), "ret_diff": round(best_ret_diff, 8)})
    return {"trunc_2024_sc_drift": trunc_sc_drift, "trunc_2024_trade_drift": int(trade_drift), "spot_max_ao_diff": max(r["px_ao_diff"] for r in spot_rows), "spot_max_ret_diff": max(r["ret_diff"] for r in spot_rows)}, pd.DataFrame(spot_rows)
