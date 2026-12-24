#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD089 Stage 2C: Full 452-Day Head-to-Head Evaluation of V2 vs V3 vs V3.2 + Native Zero-Overfit S/A/B."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import spearmanr

assert "yfinance" not in sys.modules
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD086 = ROOT / "sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit"
RD087 = ROOT / "sim-portfolio/backtests_astock2/rd087_v2_native_s_tier"
RD088 = ROOT / "sim-portfolio/backtests_astock2/rd088_track_selection_leap"
OUT = Path(__file__).resolve().parent
for _p in (RD086, RD087, RD088, OUT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rd086_p1_loader import POOLS_LIVE, clustered_t
from rd086_p3_final_e2e_eval import load_id_map
from rd088_p3_v3_full_eval import build_v3_features, fmt, score_v4
from rd089_p2_native_sab_oos import add_rank_models, build_panel_ranks


def load_jsonl(p: Path) -> dict[str, dict]:
    out = {}
    for ln in p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            if r.get("trade_date") and r.get("parsed"):
                out[r["trade_date"]] = r
    return out


def main() -> None:
    panel = pd.read_parquet(RD088 / "rd088_217track_2y_panel.parquet")
    uni_d5 = panel.groupby("bdt")["d5"].mean().to_dict()
    p_rk = build_panel_ranks(panel)

    # Build V3.2 features cleanly (reuse build_v3_features, save to rd089_v32_452d_features.parquet!)
    v32_pq = OUT / "rd089_v32_452d_features.parquet"
    if v32_pq.exists():
        df32 = pd.read_parquet(v32_pq)
    else:
        # Temporarily redirect build_v3_features save or just copy back
        v3_bak = (RD088 / "rd088_v3_452d_features.parquet").read_bytes()
        df32 = build_v3_features(load_jsonl(OUT / "rd089_v32_ai_cache.jsonl"), panel)
        df32.to_parquet(v32_pq, index=False)
        (RD088 / "rd088_v3_452d_features.parquet").write_bytes(v3_bak)

    df3 = pd.read_parquet(RD088 / "rd088_v3_452d_features.parquet")
    df2 = pd.read_parquet(RD087 / "rd087_v2_452d_features.parquet").merge(
        panel[["tdt", "l3", "lasa_pct", "rz_bps", "amt_sh", "us_r5", "ir_10d"]],
        left_on=["trade_date", "l3"], right_on=["tdt", "l3"], how="left",
    )
    df2["ex_uni"] = df2["d5"] - df2["buy_date"].map(uni_d5)
    df2 = score_v4(df2)

    print("=== 1. STAGE-1 NAKED #1 TRACK SELECTION (V2 vs V3 vs V3.2, LIVE 217 POOLS) ===")
    for tag, d in (("V2   (Clean Overnight, Old Cols)", df2), ("V3   (New Facts + Prompt Hard Bans)", df3), ("V3.2 (Full Facts, ZERO Hard Bans)", df32)):
        print(fmt(d, tag))
        print(f"       traps: climax(vr>=3)={(d.rel_vr>=3).mean()*100:4.1f}% | crowd(amt>=3%)={(d.amt_sh>=3).mean()*100:4.1f}% | lasa>=15%={(d.lasa_pct>=15).mean()*100:4.1f}%")

    # Paired diffs
    for a_lbl, da, b_lbl, db in (("V3.2", df32, "V2", df2), ("V3.2", df32, "V3", df3)):
        pr = da[["trade_date", "buy_date", "yr", "l3", "d5", "d10"]].merge(db[["trade_date", "l3", "d5", "d10"]], on="trade_date", suffixes=("_a", "_b"))
        pr["diff5"] = pr["d5_a"] - pr["d5_b"]
        dm, tm = clustered_t(pr, "diff5")
        print(f"  PAIRED {a_lbl}-{b_lbl} (n={len(pr)}, chg={(pr.l3_a!=pr.l3_b).mean()*100:.1f}%): D5={dm:+.2f}%(t={tm:+.2f}) | 25={pr[pr.yr=='2025'].diff5.mean():+.2f}% 26={pr[pr.yr=='2026'].diff5.mean():+.2f}%")

    # Merge panel ranks for ALL THREE & run zero-overfit native S/A/B comparison!
    keep = ["trade_date", "buy_date", "yr", "qtr", "l3", "d1", "d5", "d10", "max15", "dd15", "ex_uni", "v4_sc"]
    m2 = add_rank_models(df2[keep].merge(p_rk, left_on=["trade_date", "l3"], right_on=["tdt", "l3"], how="inner"))
    m3 = add_rank_models(df3[keep].merge(p_rk, left_on=["trade_date", "l3"], right_on=["tdt", "l3"], how="inner"))
    m32 = add_rank_models(df32[keep].merge(p_rk, left_on=["trade_date", "l3"], right_on=["tdt", "l3"], how="inner"))

    print("\n=== 2. V3.2 TOP-15 NATIVE SINGLE-FACTOR IC (2025 vs 2026 SAME-SIGN CHECK) ===")
    cands = ["f_qoq", "top2_gap", "ex1_ex", "t1_ex", "br_ge2", "std_gap", "r60", "turn_avg", "rel_vr", "t0_std", "us_r5", "ir_10d", "amt_sh", "lasa_pct", "rz_bps", "rk_top2_gap", "rk_ex1_ex", "rk_f_qoq", "rk_r60", "rk_rel_vr", "rk_us_r5"]
    rows = []
    for f in cands:
        s = m32[[f, "d5", "d10", "yr"]].dropna()
        if len(s) < 100 or s[f].nunique() < 2: continue
        ic = spearmanr(s[f], s["d5"]).statistic
        i25 = spearmanr(s[s.yr == "2025"][f], s[s.yr == "2025"]["d5"]).statistic
        i26 = spearmanr(s[s.yr == "2026"][f], s[s.yr == "2026"]["d5"]).statistic
        i10 = spearmanr(s[f], s["d10"]).statistic
        rows.append((f, ic, i25, i26, i10, i25 * i26 > 0))
    print(pd.DataFrame(rows, columns=["feat", "ic5", "i25", "i26", "ic10", "same"]).sort_values("ic5", key=abs, ascending=False).head(15).to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    print("\n=== 3. ZERO-OVERFIT NATIVE S/A/B HEAD-TO-HEAD (V2 vs V3 vs V3.2) ===")
    for col in ("rank_core5", "rank_3p"):
        print(f"\n  --- Scorecard: {col} ---")
        for tag, m in (("V2  ", m2), ("V3  ", m3), ("V3.2", m32)):
            sub = m[m[f"{col}_wf"].notna()]
            print(fmt(m[m[col] >= 0.70], f"{tag} ZeroTrain S+ (>=0.70)"))
            print(fmt(sub[sub[f"{col}_wf"] >= 0.88], f"{tag} StrictWF  S+ (Top12%)"))
            print(fmt(sub[sub[f"{col}_wf"] >= 0.75], f"{tag} StrictWF  S  (Top25%)"))
            print(fmt(sub[(sub[f"{col}_wf"] >= 0.50) & (sub[f"{col}_wf"] < 0.75)], f"{tag} StrictWF  A  (25-50%)"))
            print(fmt(sub[sub[f"{col}_wf"] < 0.50], f"{tag} StrictWF  B  (Bot50%)"))

    print("\n=== 4. REFERENCE: V4 SCORECARD ON V2 vs V3 vs V3.2 ===")
    for tag, d in (("V2  ", df2), ("V3  ", df3), ("V3.2", df32)):
        print(fmt(d[d["v4_sc"] >= 3], f"{tag} V4 S+ (>=+3)"))
        print(fmt(d[d["v4_sc"] >= 2], f"{tag} V4 S  (>=+2)"))


if __name__ == "__main__":
    main()
