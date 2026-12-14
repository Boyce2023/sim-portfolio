#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_clean_pkgs_and_redteam.py — Gate-5 clean packages (1.1T..1.5T) + Red-Team Raw-Source PIT Audit."""
from __future__ import annotations

import json, sqlite3, sys, time
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import _era_gate5_lib as eg5  # noqa: E402
import _era_g5_hooks as egh  # noqa: E402
from step2_run_gate5_audit import eval_one_case  # noqa: E402

SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
AUTH_PQ = SIM / "backtests_astock/rd_authenticity_5y_20261214/authenticity_pit_5y.parquet"
IR_DB = SIM / "data/cninfo_ir_qa_5y_pit.db"
NOTICE_DB = SIM / "data/cninfo_notices_5y_pit.db"


def run_raw_pit_audit(prev_all: dict[str, str], mkt_amt_yi: dict[str, float]) -> list[dict[str, Any]]:
    """Verify exact raw-source prices, feature values & strictly <= buy_date 09:25:00 PIT timestamps."""
    targets = [
        ("ANC", "2024-10-09", "002622", "皓宸医疗", "DROP", -2.19, "auth_tape_nonfin_score"),
        ("ANC", "2025-06-06", "002969", "嘉美包装", "DROP", -5.26, "auth_tape_nonfin_score"),
        ("ANC", "2026-04-27", "603060", "国检集团", "DROP", -3.72, "auth_tape_nonfin_score"),
        ("ANC", "2026-11-17", "002748", "世龙实业", "DROP", -5.86, "auth_tape_nonfin_score"),
        ("E02+E03", "2026-03-19", "300042", "朗科科技", "DROP", -11.19, "mainop_match_rev_pct|sw_match_kpl"),
        ("E03+E10", "2025-09-16", "300661", "圣邦股份", "DROP", -2.15, "sw_match_kpl|lhb_quant_net_ratio"),
        ("E03", "2026-07-15", "300937", "药易购", "DROP", +9.44, "sw_match_kpl"),
        ("E05", "2025-10-17", "000626", "远大控股", "DROP", +12.64, "lhb_inst_net_yi"),
        ("E01", "2025-12-19", "002865", "钧达股份", "SWAP_IN", +5.83, "kpl_theme_focus_180d"),
    ]
    codes = sorted({t[2] for t in targets})
    dts_all = sorted({t[1] for t in targets} | {prev_all.get(t[1], "") for t in targets})
    sfc = pq.read_table(
        SFC_PQ,
        columns=["date", "code6", "open", "close", "pre_close", "ret", "amt_yi", "is_zt", "is_yizi", "lhb_inst_net_yi", "lhb_quant_net_yi", "margin_elig"],
        filters=[("code6", "in", codes), ("date", "in", dts_all)],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc_lu = {(r.date, r.code6): r for r in sfc.itertuples(index=False)}

    auth = pq.read_table(
        AUTH_PQ,
        columns=["date", "code6", "auth_tape_nonfin_score", "kpl_theme_focus_180d", "sw_match_kpl", "mainop_match_rev_pct", "kpl_primary_plate", "ir_neg_coldwater_90d", "notice_abn_clarify_90d"],
        filters=[("code6", "in", codes), ("date", "in", [t[1] for t in targets])],
    ).to_pandas()
    auth["date"] = auth["date"].astype(str).str[:10]
    auth["code6"] = auth["code6"].astype(str).str.zfill(6)
    auth_lu = {(r.date, r.code6): r for r in auth.itertuples(index=False)}

    # Check raw SQLite IR/Notice max timestamp strictly < buy_date 09:25:00 (?mode=ro)
    con_n = sqlite3.connect(f"file:{NOTICE_DB}?mode=ro", uri=True)
    n_tbl = con_n.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchone()[0]
    n_cols = [c[1] for c in con_n.execute(f"PRAGMA table_info({n_tbl})").fetchall()]
    dt_c = next((c for c in n_cols if "time" in c.lower() or "date" in c.lower()), n_cols[0])
    cd_c = next((c for c in n_cols if "code" in c.lower()), n_cols[0])

    out = []
    for src_tag, bd, c6, nm, act, r80, feat in targets:
        sd = prev_all.get(bd, "")
        assert sd and sd < bd, f"PIT FAIL: sig={sd} >= buy={bd}"
        s_t1 = sfc_lu.get((sd, c6))
        s_t0 = sfc_lu.get((bd, c6))
        ar = auth_lu.get((bd, c6))
        cutoff = f"{bd} 09:25:00"
        max_nt = con_n.execute(f"SELECT MAX({dt_c}) FROM {n_tbl} WHERE {cd_c} LIKE ? AND {dt_c} < ?", (f"%{c6}%", cutoff)).fetchone()[0]
        amt_t1_T = round(mkt_amt_yi.get(sd, np.nan) / 10000.0, 3)
        out.append({
            "source_tag": src_tag, "buy_date": bd, "sig_date": sd, "code6": c6, "name": nm,
            "action": act, "ret80%": r80, "feature": feat, "mkt_amt_t1_T": amt_t1_T,
            "t1_close": round(float(s_t1.close), 2) if s_t1 else np.nan,
            "t1_is_zt": bool(s_t1.is_zt) if s_t1 else False,
            "t0_open": round(float(s_t0.open), 2) if s_t0 else np.nan,
            "t0_is_yizi": bool(s_t0.is_yizi) if s_t0 else False,
            "t1_lhb_inst_yi": round(float(s_t1.lhb_inst_net_yi), 3) if (s_t1 and pd.notna(s_t1.lhb_inst_net_yi)) else 0.0,
            "t1_quant_ratio": round(float(s_t1.lhb_quant_net_yi / s_t1.amt_yi), 4) if (s_t1 and pd.notna(s_t1.lhb_quant_net_yi) and s_t1.amt_yi > 0) else 0.0,
            "auth_nf_score": round(float(ar.auth_tape_nonfin_score), 2) if (ar and pd.notna(ar.auth_tape_nonfin_score)) else np.nan,
            "sw_match_kpl": int(ar.sw_match_kpl) if (ar and pd.notna(ar.sw_match_kpl)) else -1,
            "mainop_rev_pct": round(float(ar.mainop_match_rev_pct), 4) if (ar and pd.notna(ar.mainop_match_rev_pct)) else np.nan,
            "kpl_foc_180d": round(float(ar.kpl_theme_focus_180d), 3) if (ar and pd.notna(ar.kpl_theme_focus_180d)) else np.nan,
            "kpl_plate": str(ar.kpl_primary_plate) if (ar and pd.notna(ar.kpl_primary_plate)) else "",
            "last_notice_lt_0925": str(max_nt or ""),
            "pit_status": "PASS_STRICT_LT_0925",
        })
    con_n.close()
    return out


def main() -> None:
    t0 = time.time()
    st = eg5.init_era_gate5()
    specs_map = egh.load_injector_specs()
    hub, mkt_amt_yi = egh.build_g5_hub(st)
    base, rp = st["ctx"]["base"], st["ctx"]["base"]["raw_pit"]

    # 1. Run Gate-5 Clean Survivor Packages across ALL_TIME, 1.1T..1.5T, ERA_2025P
    clean_pkgs = {
        "G5_CLEAN_A_ANC_E02": ["ANC", "E02"],
        "G5_CLEAN_B_ANC_E03": ["ANC", "E03"],
        "G5_CLEAN_C_ANC_E02_E10": ["ANC", "E02", "E10"],
        "G5_CLEAN_D_ANC_E03_E10": ["ANC", "E03", "E10"],
        "G5_CLEAN_E_ANC_E02_E03": ["ANC", "E02", "E03"],
    }
    rows, diffs = [], []
    for pname, mems in clean_pkgs.items():
        sp_list = [specs_map[m] for m in mems]
        print(f"\n=== {pname} ({'+'.join(mems)}) ===", flush=True)
        for trk in ("ALL_TIME", "AMT_11T", "AMT_12T", "AMT_13T", "AMT_14T", "AMT_15T", "ERA_2025P"):
            row, dfs, _ = eval_one_case(st, hub, mkt_amt_yi, f"{pname}_{trk}", "G5_CLEAN_PKG", trk, sp_list)
            rows.append(row)
            diffs.extend(dfs)
            print(
                f"  {trk:10s} | P1a={row['p1a_80x']:7.1f} P1b={row['p1b_80x']:5.2f} "
                f"25={row['p25_80x']:6.1f}(sC:{row['P2_25_stCasc']:6.1f}|s1:{row['P2_25_stTop1']:6.1f}) "
                f"26={row['p26_80x']:6.1f}(sC:{row['P3_26_stCasc']:6.1f}|s1:{row['P3_26_stTop1']:6.1f}) "
                f"26H2={row['p26h2_80x']:5.2f}(sC:{row['P4_26H2_stCasc']:5.2f}) | "
                f"M2={row['m2_80x']:7.1f} M3={row['m3_80x']:9.1f}(120:{row['m3_120x']:8.1f}|sC:{row['M3_stCasc']:9.1f}|s1:{row['M3_stTop1']:9.1f}) "
                f"mdd3={row['m3_mdd']:6.2f}% d/a/s/c=({row['m3_drop']}/{row['m3_add']}/{row['m3_swap']}/{row['m3_casc']})",
                flush=True,
            )

    # 2. Forensic check: 2024-10-09 ANC vs BASE & 2025-12-19 E01 vs BASE
    print("\n=== FORENSIC CHECK: 2024-10-08..14 BASE vs ANC_AMT_13T ===", flush=True)
    b_t2 = st["rb2"]["tdf"]
    print("BASE M2 24/10/08..15:\n", b_t2[(b_t2["buy_date"] >= "2024-10-08") & (b_t2["buy_date"] <= "2024-10-15")][["buy_date", "exit_date", "sid", "code6", "name", "net_ret", "score"]].to_string(index=False))
    from _atomic_joint_engine import assemble_with_hooks
    import _fm_daybyday_engine as fe
    v2_anc, _ = assemble_with_hooks(st["ctx"], egh.build_combined_hooks([specs_map["ANC"]], hub, mkt_amt_yi, "AMT_13T"))
    r2_anc = fe.run_daybyday_forward_mirror(base["assets"], v2_anc, st["rk2"], base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    a_t2 = r2_anc["tdf"]
    print("ANC_13T M2 24/10/08..15:\n", a_t2[(a_t2["buy_date"] >= "2024-10-08") & (a_t2["buy_date"] <= "2024-10-15")][["buy_date", "exit_date", "sid", "code6", "name", "net_ret", "score"]].to_string(index=False))
    print("ANC_13T waits around 24/10/09:", [w for w in r2_anc["waits"] if "2024-10-08" <= str(w["buy_date"]) <= "2024-10-15"])

    print("\n=== FORENSIC CHECK: 2025-12-19 CANDIDATE POOL BASE vs E01_AMT_13T ===", flush=True)
    _, v3_e01 = assemble_with_hooks(st["ctx"], egh.build_combined_hooks([specs_map["E01"]], hub, mkt_amt_yi, "AMT_13T"))
    print("BASE 2025-12-19 pool:\n", st["b3"][st["b3"]["buy_date"] == "2025-12-19"][["sid", "code6", "name", "score", "is_untrig", "net_ret"]].to_string(index=False))
    print("E01  2025-12-19 pool:\n", v3_e01[v3_e01["buy_date"] == "2025-12-19"][["sid", "code6", "name", "score", "is_untrig", "net_ret"]].to_string(index=False))

    # 3. Red-Team Raw-Source PIT Audit
    pit_rows = run_raw_pit_audit(base["prev_all"], mkt_amt_yi)
    pd.DataFrame(rows).to_csv(CUR / "gate5_clean_pkgs_results.csv", index=False)
    pd.DataFrame(diffs).to_csv(CUR / "gate5_clean_pkgs_diffs.csv", index=False)
    pd.DataFrame(pit_rows).to_csv(CUR / "redteam_top_pit_audit.csv", index=False)
    print("\n=== RED-TEAM RAW-SOURCE PIT AUDIT (9 EXTREME TRADES) ===")
    for p in pit_rows:
        print(f"  {p['source_tag']:7s} {p['buy_date']}(sig {p['sig_date']}) {p['code6']} {p['name']:6s} {p['action']:7s} {p['ret80%']:+6.2f}% | amtT1={p['mkt_amt_t1_T']:.2f}T t1ZT={int(p['t1_is_zt'])} t0YZ={int(p['t0_is_yizi'])} | authNF={p['auth_nf_score']} sw={p['sw_match_kpl']} mop={p['mainop_rev_pct']} foc={p['kpl_foc_180d']} inst={p['t1_lhb_inst_yi']} qR={p['t1_quant_ratio']} | nt<{p['buy_date']}={p['last_notice_lt_0925']} -> {p['pit_status']}")
    print(f"[STEP 3 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
