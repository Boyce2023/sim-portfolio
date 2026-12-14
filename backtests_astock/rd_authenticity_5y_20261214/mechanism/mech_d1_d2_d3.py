#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Mechanism Dims 1, 2, 3: Monster Killing, Proxy Mismatch (6 families), Ladder x Regime x Surge-Day."""
from __future__ import annotations
import json, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mech_loader as ml  # noqa: E402

def make_filters(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Six distinct authenticity proxy groups (Inst = negative control ONLY; zero financial metrics)."""
    return {
        # (A) Negative control: traditional institutional / broker coverage
        "NEG_CTRL_fund_ge5": (df["fund_cnt_pit"].fillna(0) >= 5).to_numpy(),
        "NEG_CTRL_brok_ge1": (df["broker_org_cnt_180d"].fillna(0) >= 1).to_numpy(),
        "NEG_CTRL_inst_top50": (df["auth_inst_trad_score"].fillna(-1) >= df["auth_inst_trad_score"].median()).to_numpy(),
        # (B) Buwen Layer 1: Main business non-financial match
        "L1_mainbiz_match": (df["mainbiz_match_kpl"].fillna(0) >= 1).to_numpy(),
        "L1_mainop_match": (df["mainop_match_kpl"].fillna(0) >= 1).to_numpy(),
        "L1_sw_match": (df["sw_match_kpl"].fillna(0) >= 1).to_numpy(),
        "L1_sw2_purity_ge15": (df["sw2_purity_in_theme"].fillna(0) >= 0.15).to_numpy(),
        # (C) Buwen Layer 2: Cross-industry dynamic revealed pricing
        "L2_kpl_rk60_top5": (df["target_kpl_corr_rank_60d"].fillna(999) <= 5).to_numpy(),
        "L2_kpl_pct60_ge70": (df["target_kpl_corr_pct_60d"].fillna(0) >= 0.70).to_numpy(),
        "L2_regime_shift": (df["revealed_regime_shift"].fillna(0) >= 1).to_numpy(),
        "L12_orthodox_union": (df["is_orthodox_union"].fillna(0) >= 1).to_numpy(),
        # (D) Tape surge-day sync (astock2 style)
        "TAPE_corr60_ge020": (df["tape_corr_60d"].fillna(-1) >= 0.20).to_numpy(),
        "TAPE_top15_ex_ge1": (df["tape_top15_ex_ret"].fillna(-99) >= 1.0).to_numpy(),
        "TAPE_sync_ge_med": (df["tape_main_up_sync_score"].fillna(-99) >= df["tape_main_up_sync_score"].median()).to_numpy(),
        "TAPE_not_neg_corr": (df["tape_corr_60d"].fillna(0.2) >= 0.05).to_numpy(),
        # (E) KPL theme tenure & focus
        "KPL_old_cnt180_ge1": (df["kpl_theme_cnt_180d"].fillna(0) >= 1).to_numpy(),
        "KPL_focus_ge05": (df["kpl_theme_focus_180d"].fillna(0) >= 0.5).to_numpy(),
        # (F) Hard falsification / cold-water exclusion (KEEP non-falsified)
        "ANTI_no_hard_falsify": (df["hard_falsify_flag"].fillna(0) == 0).to_numpy(),
        "ANTI_no_coldwater_90": (df["ir_neg_coldwater_90d"].fillna(0) == 0).to_numpy(),
        "ANTI_no_abn_clarify": (df["notice_abn_clarify_90d"].fillna(0) == 0).to_numpy(),
        "ANTI_not_double_fringe": (~((df["is_orthodox_union"].fillna(1) == 0) & (df["tape_corr_60d"].fillna(0.2) < 0.10))).to_numpy(),
        # (G) Composite non-financial
        "COMP_nonfin_ge_q25": (df["auth_tape_nonfin_score"].fillna(0) >= df["auth_tape_nonfin_score"].quantile(0.25)).to_numpy(),
    }

def main() -> None:
    pools, led, cal10, c300 = ml.load_enriched_pools_and_ledgers()
    pack20 = pickle.load(open(ml.W2B / "_cache_w2b.pkl", "rb"))
    dim12_rows, dim3_rows = [], []

    for st in ("1to2", "2to3", "3to4", "4to5", "20cm_L4", "20cm_L2", "20cm_L1"):
        df = pools[st].copy()
        base = ml.eval_slot_fast(df, st, cal10, c300, pack20)
        b_pk = base["_picked"]
        bk = set(zip(b_pk["dt"], b_pk["c6"])) if not b_pk.empty else set()
        b_r = b_pk["net_ret_080"].to_numpy(float) if not b_pk.empty else np.array([])
        b_ex5 = float(np.prod(1.0 + np.sort(b_r)[:-5])) if len(b_r) > 5 else 1.0
        filters = make_filters(df)

        for fname, mask in filters.items():
            # Dimension 1 + 2: Hard filter on passing pool + monster killing audit + ex-Top5 counterfactual
            sub = df.loc[mask].copy()
            ev = ml.eval_slot_fast(sub, st, cal10, c300, pack20)
            pk = ev["_picked"]
            vk = set(zip(pk["dt"], pk["c6"])) if not pk.empty else set()
            drop_df = b_pk[b_pk.apply(lambda r: (r["dt"], r["c6"]) in (bk - vk), axis=1)] if not b_pk.empty else pd.DataFrame()
            add_df = pk[pk.apply(lambda r: (r["dt"], r["c6"]) in (vk - bk), axis=1)] if not pk.empty else pd.DataFrame()
            v_r = pk["net_ret_080"].to_numpy(float) if not pk.empty else np.array([])
            v_ex5 = float(np.prod(1.0 + np.sort(v_r)[:-5])) if len(v_r) > 5 else 1.0
            k_mon20 = int((drop_df["net_ret_080"] >= 0.20).sum()) if not drop_df.empty else 0
            k_mon30 = int((drop_df["net_ret_080"] >= 0.30).sum()) if not drop_df.empty else 0
            k_names = ",".join(drop_df.nlargest(3, "net_ret_080")["name"].astype(str).tolist()) if not drop_df.empty else ""
            # Unbiased pool DEW split (keep vs drop)
            dk = ml.dew_stats(df.loc[mask])
            dd = ml.dew_stats(df.loc[~mask])
            dim12_rows.append({
                "strat": st, "proxy": fname,
                "base_5Y": base["5Y"], "new_5Y": ev["5Y"], "ratio_5Y": round(ev["5Y"] / max(base["5Y"], 1e-6), 3),
                "base_ex5": round(b_ex5, 3), "new_ex5": round(v_ex5, 3), "ratio_ex5": round(v_ex5 / max(b_ex5, 1e-6), 3),
                "base_21_24": base["21_24"], "new_21_24": ev["21_24"],
                "base_25": base["25"], "new_25": ev["25"], "base_26": base["26"], "new_26": ev["26"],
                "base_n": base["n"], "new_n": ev["n"], "drop_n": len(drop_df), "add_n": len(add_df),
                "drop_avg80": round(float(drop_df["net_ret_080"].mean() * 100), 2) if not drop_df.empty else np.nan,
                "add_avg80": round(float(add_df["net_ret_080"].mean() * 100), 2) if not add_df.empty else np.nan,
                "killed_mon20": k_mon20, "killed_mon30": k_mon30, "top_killed": k_names,
                "pool_keep_n": dk["n"], "pool_keep_dew": dk["dew_pct"],
                "pool_drop_n": dd["n"], "pool_drop_dew": dd["dew_pct"],
                "dew_spread_pp": round(dk["dew_pct"] - dd["dew_pct"], 2) if (pd.notna(dk["dew_pct"]) and pd.notna(dd["dew_pct"])) else np.nan,
            })

            # Dimension 3: Regime (21-24 vs 25-26) & Sector Surge-Day (plate_sz>=5 vs 2..4 vs 1) splits on passing pool
            if fname in ("NEG_CTRL_brok_ge1", "NEG_CTRL_fund_ge5", "L1_mainbiz_match", "L2_kpl_rk60_top5",
                         "L12_orthodox_union", "TAPE_corr60_ge020", "TAPE_top15_ex_ge1", "TAPE_not_neg_corr",
                         "KPL_old_cnt180_ge1", "ANTI_no_hard_falsify", "ANTI_not_double_fringe"):
                for reg_nm, rm in [("21_24", df["dt"] <= "2024-12-31"), ("25_26", df["dt"] >= "2025-01-01")]:
                    sub_r = df.loc[rm]
                    m_r = mask[rm.to_numpy()]
                    sk, sd = ml.dew_stats(sub_r.loc[m_r]), ml.dew_stats(sub_r.loc[~m_r])
                    dim3_rows.append({"strat": st, "proxy": fname, "slice_type": "regime", "slice": reg_nm,
                                      "keep_n": sk["n"], "keep_dew": sk["dew_pct"], "drop_n": sd["n"], "drop_dew": sd["dew_pct"],
                                      "spread_pp": round(sk["dew_pct"] - sd["dew_pct"], 2) if pd.notna(sk["dew_pct"]) and pd.notna(sd["dew_pct"]) else np.nan})
                if "plate_sz" in df.columns:
                    psz = df["plate_sz"].fillna(-1).to_numpy(float)
                    for sl_nm, sm in [("surge_ge5", psz >= 5), ("mid_2_4", (psz >= 2) & (psz <= 4)), ("solo_1", psz == 1)]:
                        sub_s = df.loc[sm]
                        m_s = mask[sm]
                        sk, sd = ml.dew_stats(sub_s.loc[m_s]), ml.dew_stats(sub_s.loc[~m_s])
                        dim3_rows.append({"strat": st, "proxy": fname, "slice_type": "sector_day", "slice": sl_nm,
                                          "keep_n": sk["n"], "keep_dew": sk["dew_pct"], "drop_n": sd["n"], "drop_dew": sd["dew_pct"],
                                          "spread_pp": round(sk["dew_pct"] - sd["dew_pct"], 2) if pd.notna(sk["dew_pct"]) and pd.notna(sd["dew_pct"]) else np.nan})

    pd.DataFrame(dim12_rows).to_csv(ml.OUT / "dim12_monster_and_proxy.csv", index=False)
    pd.DataFrame(dim3_rows).to_csv(ml.OUT / "dim3_ladder_regime_sector.csv", index=False)
    print(f"DONE dim12={len(dim12_rows)} dim3={len(dim3_rows)}")

if __name__ == "__main__":
    main()
