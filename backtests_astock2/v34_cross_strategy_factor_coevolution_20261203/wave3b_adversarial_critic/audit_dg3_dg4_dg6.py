#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Independent Adversarial Audit: Death Gates 3, 4, and 6."""
from __future__ import annotations

import json
import pickle
import resource
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION"

AUDIT_DIR = Path(__file__).resolve().parent
COEV_DIR = AUDIT_DIR.parent
W3B_DIR = COEV_DIR / "wave3b_cliff_hold_exit_opt"
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"
ROOT = COEV_DIR.parent.parent
DATA_DIR = ROOT / "data"

AD_PARQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
DELIST_PARQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
VAL_PARQ = DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet"
ST_UNIV_JSON = DATA_DIR / "st_universe.json"
SW_PARQ = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"
ZT_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _round2(x: float) -> float:
    return float(np.floor(x * 100.0 + 0.5 + 1e-9) / 100.0)


def _lim_rate(ticker: str, dt: str, is_st: bool) -> float:
    if is_st:
        c = ticker[:6]
        if c.startswith(("300", "301", "688", "689")):
            return 0.20
        return 0.05 if dt < "2026-07-06" else 0.10
    c = ticker[:6]
    if c.startswith(("688", "689")):
        return 0.20
    if c.startswith(("300", "301")) and dt >= "2020-08-24":
        return 0.20
    return 0.10


def audit_dg4_raw_trades() -> dict[str, Any]:
    print("\n================ [DEATH GATE 4] RAW PARQUET & SQLITE RO AUDIT (ALL 91 TRADES) ================")
    tr = pd.read_csv(W3B_DIR / "trades_best.csv")
    need_tks = set(tr["ticker"].astype(str).unique())

    # Load raw price rows ONLY for these tickers
    parts = []
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "turn", "qfq_factor"]
    for p in (AD_PARQ, DELIST_PARQ):
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=300_000, columns=cols):
            b = batch.to_pandas()
            b = b[b["ticker"].isin(need_tks)]
            if not b.empty:
                b["ds"] = pd.to_datetime(b["date"]).dt.strftime("%Y-%m-%d")
                parts.append(b)
    raw_px = pd.concat(parts, ignore_index=True).sort_values(["ticker", "ds"]).drop_duplicates(["ticker", "ds"], keep="first").reset_index(drop=True)

    # Compute previous trading close for each ticker
    raw_px["prev_close_raw"] = raw_px.groupby("ticker")["close"].shift(1)
    raw_px["prev_adj_close"] = raw_px.groupby("ticker")["adj_close"].shift(1)
    px_map = {(r.ticker, r.ds): r for r in raw_px.itertuples(index=False)}

    # Load PIT ST status from a_valuation_isst_pit_2015_2026.parquet & st_universe.json
    st_parts = []
    pfv = pq.ParquetFile(VAL_PARQ)
    for batch in pfv.iter_batches(batch_size=300_000, columns=["date", "ticker", "isST"]):
        b = batch.to_pandas()
        b = b[b["ticker"].isin(need_tks)]
        if not b.empty:
            b["ds"] = pd.to_datetime(b["date"]).dt.strftime("%Y-%m-%d")
            st_parts.append(b[["ticker", "ds", "isST"]])
    st_df = pd.concat(st_parts, ignore_index=True).drop_duplicates(["ticker", "ds"])
    st_map = {(r.ticker, r.ds): int(r.isST) if pd.notna(r.isST) else 0 for r in st_df.itertuples(index=False)}
    st_codes_1126 = set()
    if ST_UNIV_JSON.exists():
        st_j = json.loads(ST_UNIV_JSON.read_text(encoding="utf-8"))
        st_codes_1126 = {str(x)[-6:].zfill(6) for x in st_j.get("codes", [])}

    # Check read-only zt_micro_tape_5y_pit.db for presence on entry_date / signal_date
    zt_db_hits = 0
    if ZT_DB.exists():
        con = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
        for r in tr.itertuples(index=False):
            c6 = str(r.code).zfill(6)
            cnt = con.execute("SELECT COUNT(*) FROM zt_micro_tape WHERE trade_date=? AND sec_code=?", (str(r.signal_date), c6)).fetchone()[0]
            zt_db_hits += int(cnt > 0)
        con.close()

    c_buy, c_sell = 0.00125, 0.00175
    issues = []
    max_entry_px_rel_err = 0.0
    max_exit_px_rel_err = 0.0
    max_ret_diff = 0.0
    qfq_vs_adj_max_diff = 0.0
    st_entries = []
    zt_one_entries = []
    zt_open_entries = []
    dt_one_exits = []
    dt_open_exits = []
    halt_violations = []
    boundary_2024 = []

    for idx, r in enumerate(tr.itertuples(index=False)):
        tk = str(r.ticker)
        c6 = str(r.code).zfill(6)
        ed = str(r.entry_date)
        xd = str(r.exit_date)
        re_ = px_map.get((tk, ed))
        rx_ = px_map.get((tk, xd))
        if re_ is None or rx_ is None:
            issues.append(f"Row {idx} {tk} missing raw row ent={ed} ex={xd}")
            continue

        # Check qfq_factor vs adj_close ratio consistency
        qf_e = float(re_.qfq_factor) if pd.notna(re_.qfq_factor) and re_.qfq_factor > 0 else 1.0
        qf_x = float(rx_.qfq_factor) if pd.notna(rx_.qfq_factor) and rx_.qfq_factor > 0 else 1.0
        raw_ao_e = float(re_.open) / qf_e
        raw_ax_x = (float(rx_.adj_close) if int(r.exit_hhmm) == 1500 else float(rx_.open) / qf_x)

        # Also check adj_close == close / qfq_factor
        if pd.notna(re_.adj_close) and re_.adj_close > 0:
            qfq_vs_adj_max_diff = max(qfq_vs_adj_max_diff, abs(float(re_.close) / qf_e - float(re_.adj_close)) / float(re_.adj_close))

        e_err = abs(raw_ao_e - float(r.entry_adj_px)) / max(float(r.entry_adj_px), 1e-6)
        x_err = abs(raw_ax_x - float(r.exit_adj_px)) / max(float(r.exit_adj_px), 1e-6)
        max_entry_px_rel_err = max(max_entry_px_rel_err, e_err)
        max_exit_px_rel_err = max(max_exit_px_rel_err, x_err)

        recalc_ret = (raw_ax_x * (1.0 - c_sell)) / (raw_ao_e * (1.0 + c_buy)) - 1.0
        rdiff = abs(recalc_ret - float(r.ret))
        max_ret_diff = max(max_ret_diff, rdiff)
        if rdiff > 1e-4 or e_err > 1e-4 or x_err > 1e-4:
            issues.append(f"Row {idx} {tk} {r.name} {ed}->{xd}: e_err={e_err:.2e} x_err={x_err:.2e} ret_diff={rdiff:.2e}")

        # Halts
        if re_.volume <= 0 or rx_.volume <= 0:
            halt_violations.append((idx, tk, r.name, ed, xd, float(re_.volume), float(rx_.volume)))

        # ST check on entry_date
        is_st_e = bool(st_map.get((tk, ed), 0) > 0 or (ed > "2026-11-26" and c6 in st_codes_1126))
        if is_st_e:
            st_entries.append((idx, tk, r.name, ed, st_map.get((tk, ed), None)))

        # Buyability check on entry_date
        lim_e = _lim_rate(tk, ed, is_st_e)
        if pd.notna(re_.prev_close_raw) and re_.prev_close_raw > 0:
            zt_px_e = _round2(float(re_.prev_close_raw) * (1.0 + lim_e))
            if abs(float(re_.high) - float(re_.low)) <= 1e-4 and float(re_.open) >= zt_px_e - 0.005:
                zt_one_entries.append((idx, tk, r.name, ed, float(re_.open), zt_px_e))
            if float(re_.open) >= zt_px_e - 0.005:
                zt_open_entries.append((idx, tk, r.name, ed, float(re_.open), zt_px_e))

        # Sellability check on exit_date
        if int(r.exit_hhmm) == 925 and pd.notna(rx_.prev_close_raw) and rx_.prev_close_raw > 0:
            is_st_x = bool(st_map.get((tk, xd), 0) > 0 or (xd > "2026-11-26" and c6 in st_codes_1126))
            lim_x = _lim_rate(tk, xd, is_st_x)
            dt_px_x = _round2(float(rx_.prev_close_raw) * (1.0 - lim_x))
            if abs(float(rx_.high) - float(rx_.low)) <= 1e-4 and float(rx_.open) <= dt_px_x + 0.005:
                dt_one_exits.append((idx, tk, r.name, xd, float(rx_.open), dt_px_x))
            if float(rx_.open) <= dt_px_x + 0.005:
                dt_open_exits.append((idx, tk, r.name, xd, float(rx_.open), dt_px_x))

        if "2024-12-20" <= ed <= "2025-01-10" or "2024-12-20" <= xd <= "2025-01-10":
            boundary_2024.append({
                "idx": idx, "strat": r.strat, "code": c6, "name": r.name,
                "sig": str(r.signal_date), "ent": ed, "ex": xd, "ret_pct": float(r.ret_pct),
                "recalc_ret_pct": round(recalc_ret * 100.0, 2),
            })

    # Check 600745.SH (*ST闻泰) specifically across 2023-08-29 vs 2026
    wt_2023 = st_map.get(("600745.SH", "2023-08-29"), None)
    print(f"  Verified {len(tr)}/91 trades against raw a_daily.parquet + a_delisted_daily.parquet + a_valuation_isst_pit:")
    print(f"    max_entry_px_rel_err={max_entry_px_rel_err:.2e}, max_exit_px_rel_err={max_exit_px_rel_err:.2e}, max_ret_diff={max_ret_diff:.2e}, qfq_vs_adj_diff={qfq_vs_adj_max_diff:.2e}")
    print(f"    halt_violations={len(halt_violations)}, st_entries={len(st_entries)}, zt_one_entries={len(zt_one_entries)}, zt_open_entries={len(zt_open_entries)}")
    print(f"    dt_one_exits={len(dt_one_exits)}, dt_open_exits={len(dt_open_exits)}, zt_db_signal_hits={zt_db_hits}/91")
    print(f"    600745.SH (*ST闻泰) isST on 2023-08-29: {wt_2023} | 2024-12-31 boundary trades: {boundary_2024}")
    if issues:
        print("    ISSUES:", issues[:10])
    return {
        "n_trades": len(tr), "max_entry_px_rel_err": max_entry_px_rel_err,
        "max_exit_px_rel_err": max_exit_px_rel_err, "max_ret_diff": max_ret_diff,
        "qfq_vs_adj_diff": qfq_vs_adj_max_diff, "halt_violations": halt_violations,
        "st_entries": st_entries, "zt_one_entries": zt_one_entries, "zt_open_entries": zt_open_entries,
        "dt_one_exits": dt_one_exits, "dt_open_exits": dt_open_exits,
        "wentai_20230829_isST": wt_2023, "boundary_2024": boundary_2024, "issues": issues,
    }


def audit_dg3_causality_and_trunc() -> dict[str, Any]:
    print("\n================ [DEATH GATE 3] CAUSALITY, TRUNCATION BIT-PARITY & SIPHON RECOMPUTE ================")
    out: dict[str, Any] = {}

    # 1) Compare trunc_*_20241231.parquet vs full pools on date <= 2024-12-30!
    pool_trunc_diffs = {}
    for fam, cols in [
        ("s1", ["sc_C_sector_leader", "d1_real_turn", "d3_lhasa_max_10d", "thm_m2_dead_any_sw2", "t1o_fn_stale_rehash", "d5_inst3_t1", "d1_real_free_mcap"]),
        ("s2", ["sc_orig", "d11_pm_hold", "d3_lhasa_max_10d", "t1o_m2_dead_any_sw2", "t1o_lhb_t0_lhasa", "d1_clx_mine", "d1_real_turn"]),
        ("s3", ["score", "sc_T3_sec_in20", "d1_real_turn", "t1o_m4_mkt_yizi", "d5_br_z60_t1", "d5_flash_sh5_t1", "thm_m2_sw2_flash_rk5"]),
        ("s4", ["orig_sc", "d2_hr30_t", "d4_sw2_r20", "t1o_m4_mkt_yizi", "t1o_us_drop_x_low_open", "t1o_us_1d_ret"]),
    ]:
        df_full = pd.read_parquet(W2B_DIR / "_cache" / f"pool_{fam}_isval.parquet")
        df_full = df_full[df_full["date"].astype(str) <= "2024-12-30"].sort_values(["date", "ticker"]).reset_index(drop=True)
        df_tr = pd.read_parquet(W2B_DIR / "_cache" / f"trunc_{fam}_20241231.parquet")
        df_tr = df_tr[df_tr["date"].astype(str) <= "2024-12-30"].sort_values(["date", "ticker"]).reset_index(drop=True)
        row_match = len(df_full) == len(df_tr)
        col_diffs = {}
        if row_match:
            for c in cols:
                if c in df_full.columns and c in df_tr.columns:
                    v1 = pd.to_numeric(df_full[c], errors="coerce").fillna(-9999.0).to_numpy(float)
                    v2 = pd.to_numeric(df_tr[c], errors="coerce").fillna(-9999.0).to_numpy(float)
                    col_diffs[c] = float(np.max(np.abs(v1 - v2))) if len(v1) else 0.0
        pool_trunc_diffs[fam] = {"row_match": row_match, "n_full": len(df_full), "n_trunc": len(df_tr), "max_col_diffs": col_diffs}
        print(f"  [Pool Trunc Parity {fam.upper()}] match={row_match} ({len(df_full)} rows) | max_diffs={col_diffs}")
    out["pool_trunc_diffs"] = pool_trunc_diffs

    # 2) Compare w3b_siphon_ctx_2024-12-31.pkl vs 2026-12-02.pkl on dates <= 2024-12-30!
    sip_tr = pickle.loads(Path("/tmp/w3b_tmp/w3b_siphon_ctx_2024-12-31.pkl").read_bytes())
    sip_fu = pickle.loads(Path("/tmp/w3b_tmp/w3b_siphon_ctx_2026-12-02.pkl").read_bytes())
    common_d = [d for d in sip_tr["dates"] if str(d) <= "2024-12-30"]
    i_tr = [sip_tr["d2i"][str(d)] for d in common_d]
    i_fu = [sip_fu["d2i"][str(d)] for d in common_d]
    # Note: sw2_vocab might differ if new stocks/sectors added in 2025-2026, so check top_r1_v, top_r3_v, and style arrays!
    sip_diffs = {}
    for k in ("top_r1_v", "top_r3_v", "top_shj_v", "top_zt_v"):
        sip_diffs[k] = float(np.max(np.abs(sip_tr[k][i_tr] - sip_fu[k][i_fu])))
    for sk in ("ew_r1", "large_minus_micro_1d", "broker_minus_ew_1d", "mkt_zb_rate"):
        sip_diffs[f"style.{sk}"] = float(np.max(np.abs(sip_tr["style"][sk][i_tr] - sip_fu["style"][sk][i_fu])))
    print(f"  [Siphon Trunc Parity <=2024-12-30] {len(common_d)} days | max_diffs={sip_diffs}")
    out["siphon_trunc_diffs"] = sip_diffs

    # 3) Inspect exact trigger-day values for the 6 SIPHON_HARV exits in trades_best.csv!
    tr = pd.read_csv(W3B_DIR / "trades_best.csv")
    sh_rows = tr[tr["exit_reason"] == "SIPHON_HARV"].copy()
    hub = pickle.loads(Path("/tmp/w3b_tmp/w3b_px_hub_2026-12-02.pkl").read_bytes())
    sys.path.insert(0, str(W3B_DIR))
    import w3b_engine as eng
    harv_details = []
    for r in sh_rows.itertuples(index=False):
        t_trig = int(r.ex_t) - 1  # T close before T+1 09:25 exit
        m = int(hub["t2m"][str(r.ticker)])
        ds_trig = str(hub["dates"][t_trig])
        sn = eng.compute_siphon_snapshot(t_trig, m, hub, sip_fu)
        ext_pull = (
            eng.pwl_s(sn["r1_scis"], [0.060, 0.080, 0.105], [0.0, 30.0, 50.0])
            + eng.pwl_s(sn["r3_scis"], [0.095, 0.135], [0.0, 25.0])
            + eng.pwl_s(sn["my_r1"], [-0.030, -0.010, 0.000], [25.0, 12.0, 0.0])
        )
        ac5 = hub["ac_ff"][max(0, t_trig - 4) : t_trig + 1, m]
        ma5 = float(np.nanmean(ac5))
        cur_ac = float(hub["ac_ff"][t_trig, m])
        cum_t = cur_ac / float(r.entry_adj_px) - 1.0
        # Also verify what sw2 sector had top_r1 on ds_trig
        ti_s = sip_fu["d2i"][ds_trig]
        s_me = int(hub["sw2"][t_trig, m])
        top_names = [(sip_fu["sw2_vocab"][int(sip_fu["top_r1_i"][ti_s, k])], round(float(sip_fu["top_r1_v"][ti_s, k]) * 100, 2)) for k in range(3)]
        det = {
            "code": str(r.code).zfill(6), "name": str(r.name), "my_sw2": sip_fu["sw2_vocab"][s_me],
            "entry_date": str(r.entry_date), "trig_date_T": ds_trig, "exec_date_T1": str(r.exit_date),
            "cum_at_T_close_pct": round(cum_t * 100.0, 2), "ma5_gap_pct": round((cur_ac / ma5 - 1.0) * 100.0, 2),
            "my_r1_pct": round(sn["my_r1"] * 100.0, 2), "other_top1_r1_pct": round(sn["other_top1_r1"] * 100.0, 2),
            "r1_scis_pct": round(sn["r1_scis"] * 100.0, 2), "r3_scis_pct": round(sn["r3_scis"] * 100.0, 2),
            "ext_pull_score": round(ext_pull, 2), "top3_sw2_on_T": top_names,
            "exec_ret_pct": float(r.ret_pct),
        }
        harv_details.append(det)
        print(f"  [SIPHON_HARV Check] {det['code']} {det['name']} ({det['my_sw2']}) | T={ds_trig} -> T+1={r.exit_date} | cum={det['cum_at_T_close_pct']}% ma5_gap={det['ma5_gap_pct']}% | my_r1={det['my_r1_pct']}% vs top1={det['other_top1_r1_pct']}% | ext_pull={det['ext_pull_score']} | top3={top_names}")
    out["siphon_harv_trigger_audit"] = harv_details
    return out


def audit_dg6_disk_and_atlas() -> dict[str, Any]:
    print("\n================ [DEATH GATE 6] DISK HYGIENE & ATLAS AUDIT ================")
    large_in_w3b = []
    for p in W3B_DIR.rglob("*"):
        if p.is_file():
            sz = p.stat().st_size / (1024 * 1024)
            if sz >= 45.0:
                large_in_w3b.append((str(p.relative_to(W3B_DIR)), round(sz, 2)))
    fa = pd.read_csv(W3B_DIR / "factor_atlas_200plus.csv")
    w3b_rows = fa[fa["source"] == "w3b_siphon_exit"][["factor", "S2_ic", "S3_ic"]]
    print(f"  Files >=45MB in wave3b_cliff_hold_exit_opt: {large_in_w3b}")
    print(f"  r1_r9_isval_summary.json exists in W3B_DIR: {(W3B_DIR / 'r1_r9_isval_summary.json').exists()}")
    print(f"  Factor atlas unique={fa['factor'].nunique()}, W3B added rows={len(w3b_rows)}, zero-IC rows={int(((w3b_rows['S2_ic']==0)&(w3b_rows['S3_ic']==0)).sum())}")
    return {
        "files_ge_45mb": large_in_w3b,
        "r1_r9_isval_summary_exists": (W3B_DIR / "r1_r9_isval_summary.json").exists(),
        "atlas_unique_factors": int(fa["factor"].nunique()),
        "atlas_w3b_added": len(w3b_rows),
        "atlas_w3b_zero_ic_rows": int(((w3b_rows["S2_ic"] == 0) & (w3b_rows["S3_ic"] == 0)).sum()),
    }


def main() -> None:
    res = {
        "dg4_raw_trades": audit_dg4_raw_trades(),
        "dg3_causality_trunc": audit_dg3_causality_and_trunc(),
        "dg6_disk_atlas": audit_dg6_disk_and_atlas(),
        "rss_mb": rss_mb(),
    }
    (AUDIT_DIR / "dg3_dg4_dg6_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DG3/DG4/DG6 Done] Peak RSS={res['rss_mb']} MB -> saved dg3_dg4_dg6_results.json")


if __name__ == "__main__":
    main()
