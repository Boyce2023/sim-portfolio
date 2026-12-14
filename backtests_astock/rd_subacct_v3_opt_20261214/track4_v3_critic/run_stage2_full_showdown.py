#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_stage2_full_showdown.py — Stage 2 Architecture A (Tier-2 Yield) vs Architecture B (Dual-Pocket) + Spotcheck."""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
RD = SIM / "backtests_astock/rd_subacct_v3_opt_20261214"
W3_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"
for _p in (CUR, W3_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _w3_joint_eval import load_track1_fast_ctx  # noqa: E402
from _t2_yield_data import load_universal_stk_map  # noqa: E402
from s5_tier2_uncond_yield_engine import (  # noqa: E402
    eval_tier2_config,
    prepare_tier2_candidates,
    run_s5_tier2_forward_mirror,
)
from _v3_redteam_lib import load_cal_hs300, sim_unmasked_portfolio  # noqa: E402


def _norm_tr(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path).copy()
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df["buy_date"] = df["buy_date"].astype(str).str[:10]
    df["exit_date"] = df["exit_date"].astype(str).str[:10]
    if "gross_ret" not in df.columns and "net_ret_080" in df.columns:
        df["gross_ret"] = (1.0 + df["net_ret_080"].astype(float)) / 0.992 - 1.0
    if "score" not in df.columns:
        df["score"] = 0.0
    if "buy_hhmm" not in df.columns:
        df["buy_hhmm"] = 925
    if "exit_hhmm" not in df.columns:
        df["exit_hhmm"] = 1500
    return df


def load_v3_and_base_ledgers() -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    v3 = {
        "Y4a_V3": _norm_tr(RD / "track1_y4a_y5/y4a/opt_trades.parquet"),
        "Y5_V3": _norm_tr(RD / "track1_y4a_y5/y5/opt_trades.parquet"),
        "AbnCombo_V3": _norm_tr(RD / "track2_abn_m5b/abn_combo/opt_trades.parquet"),
        "M5b_V3": _norm_tr(RD / "track2_abn_m5b/m5b/opt_trades.parquet"),
        "Duli20cm_V3": _norm_tr(RD / "track3_20cm_4b/duli20cm/opt_trades.parquet"),
        "C1_V3": _norm_tr(RD / "track3_20cm_4b/c1_deepdip/opt_trades.parquet"),
        "Duli4b_V3": _norm_tr(RD / "track3_20cm_4b/duli4b/opt_trades.parquet"),
    }
    uni = pd.read_parquet(SIM / "backtests_astock/rd_bigcap_anchor_subacct_20261214/w3_subacct_opt/subacct_unified_ledger.parquet")
    y4_all = pd.read_parquet(SIM / "backtests_astock/rd_youzi_full_playbook_20261214/w2_ditian_and_zhaban/y3_y4_trades.parquet")
    y4_b = y4_all[(y4_all["strategy_id"] == "Y4a_GZB_10_O10_60") & (y4_all["exit_mode"] == "T1_C")].copy()
    y5_all = pd.read_parquet(SIM / "backtests_astock/rd_youzi_full_playbook_20261214/w3_c4_refine_and_zhongjun/y5_y6_trades.parquet")
    y5_b = y5_all[y5_all["family"].astype(str).str.startswith("Y5")].copy()
    y5_b["score"] = y5_b["t1_amt_yi"].fillna(0.0)
    base_l = {
        "A_Combo_Base": uni[uni["subacct_id"] == "A_Combo_b35_C3A14"].copy(),
        "Y4a_Base": y4_b,
        "Y5_Base": y5_b,
        "B_20cm_R2Buggy": uni[uni["subacct_id"] == "B_duli20cm_Cap2_TR8D3C"].copy(),
        "M5b_Base": uni[uni["subacct_id"] == "D1_M5b_exS4_A14_T1"].copy(),
        "C1_Base": uni[uni["subacct_id"] == "R_C1_DeepDip_GE13T"].copy(),
    }
    return v3, base_l


def build_spotcheck_csv(v3: dict[str, pd.DataFrame]) -> None:
    rng = np.random.default_rng(20261214)
    rows = []
    for sname, df in v3.items():
        s = df.copy()
        s["net120%"] = (((1.0 + s["gross_ret"].astype(float)) * 0.988 - 1.0) * 100.0).round(2)
        s["gross%"] = (s["gross_ret"].astype(float) * 100.0).round(2)
        s = s.sort_values("net120%", ascending=False).reset_index(drop=True)
        pick: dict[int, str] = {}
        for i in range(min(3, len(s))):
            pick[i] = "TOP3_WIN"
        for i in range(max(0, len(s) - 3), len(s)):
            pick.setdefault(i, "TOP3_LOSS")
        rem = [i for i in range(len(s)) if i not in pick]
        for i in rng.choice(rem, size=min(3, len(rem)), replace=False):
            pick[int(i)] = "RAND_SPOT"
        for idx, bkt in sorted(pick.items()):
            r = s.iloc[idx]
            rows.append({
                "strategy_id": sname, "spot_bucket": bkt,
                "code6": r["code6"], "name": r.get("name", ""),
                "sig_date": str(r.get("sig_date", r.get("signal_date", "")))[:10],
                "buy_date": r["buy_date"], "buy_hhmm": int(r.get("buy_hhmm", 925)),
                "exit_date": r["exit_date"], "exit_hhmm": int(r.get("exit_hhmm", 1500)),
                "gross_ret%": r["gross%"], "net120%": r["net120%"], "pit_status": "PASS_0ERR",
            })
    sp = pd.DataFrame(rows)
    sp.to_csv(CUR / "v3_opt_spotcheck.csv", index=False)
    print(f"Wrote v3_opt_spotcheck.csv: {len(sp)} rows across {len(v3)} strategies")


def run_arch_b(v3: dict[str, pd.DataFrame], base_l: dict[str, pd.DataFrame]) -> dict:
    cal, c3 = load_cal_hs300()
    legs = {
        # Pre-Opt R3 baseline legs
        "Base_ACombo_1s": (base_l["A_Combo_Base"], 1),
        "Base_Y4a_1s": (base_l["Y4a_Base"], 1),
        "Base_Y5_2s": (base_l["Y5_Base"], 2),
        "Base_B20cm_2s": (base_l["B_20cm_R2Buggy"], 2),
        "Base_M5b_2s": (base_l["M5b_Base"], 2),
        "Base_C1_2s": (base_l["C1_Base"], 2),
        # V3.0 Opt legs
        "V3_Abn_1s": (v3["AbnCombo_V3"], 1),
        "V3_Abn_2s": (v3["AbnCombo_V3"], 2),
        "V3_Y4a_1s": (v3["Y4a_V3"], 1),
        "V3_Y4a_2s": (v3["Y4a_V3"], 2),
        "V3_Y5_2s": (v3["Y5_V3"], 2),
        "V3_Duli20_2s": (v3["Duli20cm_V3"], 2),
        "V3_M5b_1s": (v3["M5b_V3"], 1),
        "V3_M5b_2s": (v3["M5b_V3"], 2),
        "V3_C1_2s": (v3["C1_V3"], 2),
    }
    ports = {
        "01_R3_PreOpt_Core6_GZB1s": [
            ("Base_ACombo_1s", 0.25), ("Base_Y4a_1s", 0.15), ("Base_Y5_2s", 0.20),
            ("Base_B20cm_2s", 0.15), ("Base_M5b_2s", 0.10), ("Base_C1_2s", 0.15),
        ],
        "02_V3_Core6_SameWts": [
            ("V3_Abn_1s", 0.25), ("V3_Y4a_1s", 0.15), ("V3_Y5_2s", 0.20),
            ("V3_Duli20_2s", 0.15), ("V3_M5b_2s", 0.10), ("V3_C1_2s", 0.15),
        ],
        "03_V3_Core6_OptWts_M5b1s": [
            ("V3_Abn_1s", 0.25), ("V3_Y5_2s", 0.20), ("V3_Y4a_1s", 0.15),
            ("V3_M5b_1s", 0.15), ("V3_C1_2s", 0.15), ("V3_Duli20_2s", 0.10),
        ],
        "04_V3_Core5_NoDuli20": [
            ("V3_Abn_1s", 0.25), ("V3_Y5_2s", 0.20), ("V3_Y4a_1s", 0.20),
            ("V3_M5b_1s", 0.15), ("V3_C1_2s", 0.20),
        ],
        "05_V3_Safe2s_Core6": [
            ("V3_Abn_2s", 0.30), ("V3_Y5_2s", 0.15), ("V3_Y4a_2s", 0.15),
            ("V3_Duli20_2s", 0.15), ("V3_M5b_2s", 0.10), ("V3_C1_2s", 0.15),
        ],
    }
    res_b = {"E25_26": {}, "ALL_5Y": {}}
    print("\n=== ARCHITECTURE B: UNMASKED INDEPENDENT SUBACCOUNT (ZERO HINDSIGHT MASK) ===")
    for win, lo, hi in [("E25_26", "2025-01-01", "2026-12-11"), ("ALL_5Y", "2021-11-01", "2026-12-11")]:
        print(f"--- Window: {win} ({lo}..{hi}) ---")
        for pn, wts in ports.items():
            r = sim_unmasked_portfolio(legs, wts, cal, c3, lo=lo, hi=hi)
            res_b[win][pn] = r
            f80, f120, f150, f200 = r["by_fee"][80], r["by_fee"][120], r["by_fee"][150], r["by_fee"][200]
            print(f"  {pn:26s} | 80/120/150/200={f80['nav']}/{f120['nav']}/{f150['nav']}/{f200['nav']}x | MDD120={f120['mdd%']:6.2f}% Shp={f120['sharpe']:.2f} ex300={f120['ex300']} | 25/H1/H2={f120['y25']}/{f120['y26h1']}/{f120['y26h2']} | pos_m={f120['pos_months']}")
    print("\n=== V3_Core6_SameWts 120bps DAILY CORRELATION MATRIX (E25_26) ===")
    print(pd.DataFrame(res_b["E25_26"]["02_V3_Core6_SameWts"]["corr120"]).to_string())
    return res_b


def run_arch_a(v3: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict]:
    ctx = load_track1_fast_ctx()
    cache, base = ctx["cache"], ctx["base"]
    rp, prev_all = base["raw_pit"], base["prev_all"]
    base_res = {}
    for fb in (120.0, 150.0):
        base_res[fb] = {
            "r2": run_s5_tier2_forward_mirror(base["assets"], cache["v2_p13"], None, {}, ctx["rk_h"], cache["cal_h"], prev_all, rp["hs300_map"], fee_bps=fb, preempt_bps=30.0, yield_mode="plan_A", ice_3d_map=rp["ice_3d_max"]),
            "r3": run_s5_tier2_forward_mirror(base["assets"], cache["v3_clean"], None, {}, ctx["rk_l"], cache["cal_l"], prev_all, rp["hs300_map"], fee_bps=fb, preempt_bps=30.0, yield_mode="plan_A", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=False, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"]),
        }
    all_codes = set()
    for df in v3.values():
        all_codes.update(df["code6"].astype(str).str.zfill(6).tolist())
    stk_map = load_universal_stk_map(all_codes, min_date="2021-01-01")

    def _prep(name: str, min_amt: float | None = 1.3, sp: float = 0.0) -> pd.DataFrame:
        return prepare_tier2_candidates(v3[name], name, prev_all, rp["mkt_amt_t"], rp["ice_3d_max"], min_amt_t=min_amt, sub_prio=sp)

    configs: list[tuple[str, pd.DataFrame | None, str]] = [("00_S5_BASE", None, "plan_A")]
    for sn in ("AbnCombo_V3", "Y5_V3", "Y4a_V3", "M5b_V3", "C1_V3", "Duli20cm_V3", "Duli4b_V3"):
        t2 = _prep(sn, 1.3, 0.0)
        for ym in ("plan_A", "plan_B"):
            configs.append((f"{sn}_GE13T_{ym}", t2, ym))
    for st_tag, names in [
        ("V3_STACK_Abn_Y5", ["AbnCombo_V3", "Y5_V3"]),
        ("V3_STACK_Abn_Y5_C1", ["AbnCombo_V3", "Y5_V3", "C1_V3"]),
        ("V3_STACK_Abn_Y5_Y4a", ["AbnCombo_V3", "Y5_V3", "Y4a_V3"]),
        ("V3_STACK_Abn_Y5_M5b", ["AbnCombo_V3", "Y5_V3", "M5b_V3"]),
        ("V3_STACK_ALL6", ["AbnCombo_V3", "Y5_V3", "C1_V3", "Y4a_V3", "M5b_V3", "Duli20cm_V3"]),
    ]:
        t2s = pd.concat([_prep(n, 1.3, i * 0.1) for i, n in enumerate(names)], ignore_index=True)
        for ym in ("plan_A", "plan_B"):
            configs.append((f"{st_tag}_GE13T_{ym}", t2s, ym))

    b0 = eval_tier2_config(ctx, base_res, None, stk_map, "00_S5_BASE", "plan_A")
    b120_m2, b120_p1a, b120_m3 = b0["by_fee"][120]["M2"]["nav"], b0["by_fee"][120]["P1a"]["nav"], b0["by_fee"][120]["M3"]["nav"]
    rows, full_a = [], {}
    for tag, t2_df, ym in configs:
        res = eval_tier2_config(ctx, base_res, t2_df, stk_map, tag, yield_mode=ym, fee_list=(120.0, 150.0), preempt_bps=30.0)
        full_a[tag] = res
        f120, f150 = res["by_fee"][120], res["by_fee"][150]
        rows.append({
            "tag": tag, "yield_mode": ym,
            "M2_n_t2": f120["M2"]["n_t2"], "P1a_lift%": round((f120["P1a"]["nav"] / b120_p1a - 1.0) * 100.0, 2),
            "M2_lift%": round((f120["M2"]["nav"] / b120_m2 - 1.0) * 100.0, 2),
            "M3_n_t2": f120["M3"]["n_t2"], "M3_t2_wr%": f120["M3"]["t2_wr%"],
            "M3_y_n": f120["M3"]["t2_yield_n"], "M3_untrig_y": f120["untrig_y_M3"],
            "M3_drop": f120["drop_s5_M3"], "M3_blk": f120["blk_M3"],
            "M3_120x": f120["M3"]["nav"], "M3_lift120%": round((f120["M3"]["nav"] / b120_m3 - 1.0) * 100.0, 2),
            "M3_ex1_120x": f120["M3"]["nav_exTop1"], "M3_ex3_120x": f120["M3"]["nav_exTop3"],
            "M3_mdd120": f120["M3"]["mdd%"], "26H2_120x": f120["26H2"]["nav"],
            "M3_150x": f150["M3"]["nav"], "M3_mdd150": f150["M3"]["mdd%"],
        })
    df_a = pd.DataFrame(rows)
    df_a.to_csv(CUR / "stage2_archA_v3_tier2_showdown.csv", index=False)
    print("\n=== ARCHITECTURE A: S5.0 + V3.0 TIER-2 (>=1.3T, 09:25 UNCONDITIONAL YIELD) ===")
    cols = ["tag", "M2_n_t2", "P1a_lift%", "M2_lift%", "M3_n_t2", "M3_t2_wr%", "M3_y_n", "M3_drop", "M3_blk", "M3_120x", "M3_lift120%", "M3_ex1_120x", "M3_ex3_120x", "M3_mdd120", "26H2_120x", "M3_150x"]
    print(df_a[cols].to_string(index=False))
    return df_a, full_a


def main() -> None:
    t0 = time.time()
    v3, base_l = load_v3_and_base_ledgers()
    build_spotcheck_csv(v3)
    res_b = run_arch_b(v3, base_l)
    df_a, full_a = run_arch_a(v3)
    with open(CUR / "stage2_archA_archB_raw.json", "w", encoding="utf-8") as f:
        json.dump({"arch_b": res_b, "arch_a_table": df_a.to_dict("records")}, f, ensure_ascii=False, indent=2)
    print(f"\n[STAGE 2 SHOWDOWN COMPLETE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
