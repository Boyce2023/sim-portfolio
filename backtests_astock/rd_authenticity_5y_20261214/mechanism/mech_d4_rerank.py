#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Mechanism Dim 4: Non-destructive integration (Same-Day Rerank, Surge-Day Conditional, Anti-Fake Penalty)."""
from __future__ import annotations
import pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mech_loader as ml  # noqa: E402

def _build_auth_signals(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """All strictly non-financial authenticity / anti-fake signals."""
    ortho = df["is_orthodox_union"].fillna(0).to_numpy(float)
    sync = df["tape_main_up_sync_score"].fillna(0).to_numpy(float)
    # Standardize sync to [0, 1]
    q10, q90 = np.nanpercentile(sync, 10), np.nanpercentile(sync, 90)
    sync_01 = np.clip((sync - q10) / max(q90 - q10, 1e-6), 0.0, 1.0)
    corr60 = df["tape_corr_60d"].fillna(0.2).to_numpy(float)
    hf = df["hard_falsify_flag"].fillna(0).to_numpy(float)
    cw90 = df["ir_neg_coldwater_90d"].fillna(0).to_numpy(float)
    mbiz = df["mainbiz_match_kpl"].fillna(0).to_numpy(float)
    rk60 = df["target_kpl_corr_rank_60d"].fillna(50).to_numpy(float)
    nonfin = df["auth_tape_nonfin_score"].fillna(0).to_numpy(float)
    nf10, nf90 = np.nanpercentile(nonfin, 10), np.nanpercentile(nonfin, 90)
    nonfin_01 = np.clip((nonfin - nf10) / max(nf90 - nf10, 1e-6), 0.0, 1.0)
    # Pure double-fringe fake flag (like 000030): NOT orthodox AND weak/negative corr60 < 0.10
    dbl_fringe = ((ortho == 0) & (corr60 < 0.10)).astype(float)
    # Extreme fake: double fringe OR hard falsify OR coldwater90
    ext_fake = np.clip(dbl_fringe + hf + cw90, 0.0, 1.0)
    return {
        "ortho": ortho, "sync_01": sync_01, "nonfin_01": nonfin_01,
        "dbl_fringe": dbl_fringe, "ext_fake": ext_fake, "hf": hf, "cw90": cw90,
        "corr60": corr60, "mbiz": mbiz, "rk60": rk60,
    }

def main() -> None:
    pools, _, cal10, c300 = ml.load_enriched_pools_and_ledgers()
    pack20 = pickle.load(open(ml.W2B / "_cache_w2b.pkl", "rb"))
    rows = []

    for st in ("1to2", "2to3", "3to4", "4to5", "20cm_L4", "20cm_L2", "20cm_L1"):
        df = pools[st].copy().reset_index(drop=True)
        base = ml.eval_slot_fast(df, st, cal10, c300, pack20)
        b_pk = base["_picked"]
        bk = set(zip(b_pk["dt"], b_pk["c6"])) if not b_pk.empty else set()
        sig = _build_auth_signals(df)
        sc0 = df["_sc_use"].to_numpy(float)
        psz = df["plate_sz"].fillna(-1).to_numpy(float) if "plate_sz" in df.columns else np.full(len(df), -1.0)
        # Scale factor: 10cm scores ~100-350, 20cm scores ~70-100
        w_big = 200.0 if not st.startswith("20cm_") else 50.0
        w_med = 15.0 if not st.startswith("20cm_") else 5.0

        variants = [
            # 4A: Pure Same-Day Rerank (NO candidates dropped, only re-order multi-candidate days!)
            ("4A_Rerank_Orthodox_Tiebreak", df.assign(_sc_use=sc0 + sig["ortho"] * w_med)),
            ("4A_Rerank_Orthodox_Dominant", df.assign(_sc_use=sc0 + sig["ortho"] * w_big)),
            ("4A_Rerank_TapeSync_Med", df.assign(_sc_use=sc0 + sig["sync_01"] * w_med)),
            ("4A_Rerank_TapeSync_Dom", df.assign(_sc_use=sc0 + sig["sync_01"] * w_big)),
            ("4A_Rerank_NonFin_Med", df.assign(_sc_use=sc0 + sig["nonfin_01"] * w_med)),
            ("4A_Rerank_AntiFake_Demote", df.assign(_sc_use=sc0 - sig["ext_fake"] * w_big)),
            ("4A_Rerank_DblFringe_Demote", df.assign(_sc_use=sc0 - sig["dbl_fringe"] * w_big)),
            # 4B: Asymmetric Anti-Fake Veto ONLY on extreme fakes (zero touch on normal/small dark horses)
            ("4B_Veto_ExtFake_AllDays", df.loc[sig["ext_fake"] == 0].copy()),
            ("4B_Veto_DblFringe_AllDays", df.loc[sig["dbl_fringe"] == 0].copy()),
            ("4B_Veto_NegCorr005_AllDays", df.loc[sig["corr60"] >= 0.05].copy()),
            ("4B_Veto_HardFalsify_AllDays", df.loc[sig["hf"] == 0].copy()),
            ("4B_Veto_ColdWater90_AllDays", df.loc[sig["cw90"] == 0].copy()),
        ]
        # 4C: Surge-Day Conditional Anti-Fake (ONLY on plate_sz >= 5 crowded sector surge days like 000030!)
        if "plate_sz" in df.columns:
            variants.extend([
                ("4C_SurgeDay_Veto_NonOrtho", df.loc[~((psz >= 5) & (sig["ortho"] == 0))].copy()),
                ("4C_SurgeDay_Veto_DblFringe", df.loc[~((psz >= 5) & (sig["dbl_fringe"] == 1))].copy()),
                ("4C_SurgeDay_Veto_ExtFake", df.loc[~((psz >= 5) & (sig["ext_fake"] == 1))].copy()),
                ("4C_SurgeDay_Veto_CorrLt015", df.loc[~((psz >= 5) & (sig["corr60"] < 0.15))].copy()),
            ])

        for vname, vdf in variants:
            ev = ml.eval_slot_fast(vdf, st, cal10, c300, pack20)
            pk = ev["_picked"]
            vk = set(zip(pk["dt"], pk["c6"])) if not pk.empty else set()
            drop_df = b_pk[b_pk.apply(lambda r: (r["dt"], r["c6"]) in (bk - vk), axis=1)] if not b_pk.empty else pd.DataFrame()
            add_df = pk[pk.apply(lambda r: (r["dt"], r["c6"]) in (vk - bk), axis=1)] if not pk.empty else pd.DataFrame()
            rows.append({
                "strat": st, "variant": vname,
                "base_5Y": base["5Y"], "new_5Y": ev["5Y"], "ratio_5Y": round(ev["5Y"] / max(base["5Y"], 1e-6), 3),
                "base_21_24": base["21_24"], "new_21_24": ev["21_24"],
                "base_25": base["25"], "new_25": ev["25"], "base_26": base["26"], "new_26": ev["26"],
                "base_mdd": base["mdd"], "new_mdd": ev["mdd"],
                "drop_n": len(drop_df), "add_n": len(add_df),
                "drop_avg80": round(float(drop_df["net_ret_080"].mean() * 100), 2) if not drop_df.empty else np.nan,
                "add_avg80": round(float(add_df["net_ret_080"].mean() * 100), 2) if not add_df.empty else np.nan,
            })

    pd.DataFrame(rows).to_csv(ml.OUT / "dim4_rerank_and_antifake.csv", index=False)
    print(f"DONE dim4 rows={len(rows)}")

if __name__ == "__main__":
    main()
