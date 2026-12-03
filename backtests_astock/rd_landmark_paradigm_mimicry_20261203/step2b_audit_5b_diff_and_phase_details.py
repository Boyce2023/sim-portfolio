#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2b_audit_5b_diff_and_phase_details.py
1. Audit the 5 exact DEV95 differences vs merged_final.csv.
2. Inspect exact themes & daily paths of Phase 1 / Phase 2 / Phase 3 top winners from kpl_plates & zt_micro_tape.
3. Check 2024-2026 historical context of SH vs SZ 5-board and regulatory spikes (for shutdown switch calibration).
"""
import json
import sqlite3
import pandas as pd

BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
DOC5 = "/Users/huaichuaibeimeng/claude-projects/docs/90_内部_给Claude读/astock/五板策略明细/merged_final.csv"
OUT = f"{BASE}/backtests_astock/rd_landmark_paradigm_mimicry_20261203"


def audit_5_diffs():
    m5 = pd.read_csv(DOC5)
    m5["code6"] = m5["code"].astype(str).str.zfill(6)
    targets = ["003032", "600721", "600825", "603221", "603758"]
    cols = [
        "code6", "name_current", "five_date", "entry_date", "entry_price",
        "DEV95_day2to4_status", "DEV95_day2to4_exit_date", "DEV95_day2to4_exit_price",
        "DEV95_day2to4_reason", "DEV95_day2to4_net030_pct",
        "entry_day4_close_exit_date", "entry_day4_close_exit_price", "entry_day4_close_net030_pct"
    ]
    print("=== 1. merged_final.csv details for the 5 differing rows ===")
    print(m5[m5["code6"].isin(targets)][cols].to_string(index=False))

    df = pd.read_parquet(f"{OUT}/a_daily_202509_202612_enriched.parquet")
    for c6 in targets:
        row = m5[m5["code6"] == c6].iloc[0]
        ed = row["entry_date"]
        sub = df[(df["code"] == c6) & (df["date_str"] >= row["five_date"])].head(10)
        print(f"\n-- {c6} {row['name_current']} around entry {ed} --")
        print(sub[["date_str", "open", "high", "low", "close", "ret_1d", "qfq_factor", "is_zt", "is_dt"]].to_string(index=False))


def inspect_themes_and_kpl():
    # Load kpl_plates 2026
    plate_map = {}  # (date, code6) -> list of (plate, reason)
    with open(f"{BASE}/data/kpl_plates_2018_2026_merged.jsonl") as f:
        for line in f:
            obj = json.loads(line)
            dt = obj.get("date", "")
            if dt < "2026-01-01":
                continue
            for pl in obj.get("plates", []):
                p_name = pl.get("plate", "")
                for st in pl.get("stocks", []):
                    c6 = str(st[0]).zfill(6)
                    rs = st[3] if len(st) > 3 else ""
                    plate_map.setdefault((dt, c6), []).append((p_name, rs))

    conn_z = sqlite3.connect(f"file:{BASE}/data/zt_micro_tape_5y_pit.db?mode=ro", uri=True)
    zt = pd.read_sql_query(
        "SELECT trade_date, sec_code, sec_name, board_count, open_board_count, first_seal_time, seal_amount, plate_name, reason_desc "
        "FROM zt_micro_tape WHERE trade_date >= '2026-04-01'",
        conn_z,
    )
    conn_z.close()

    print("\n=== 2. PHASE 3 (2026-11..12) TOP WINNERS THEME & ZT ANATOMY ===")
    p3 = pd.read_csv(f"{OUT}/Phase3_202611_12_winners.csv")
    top_p3 = pd.concat([
        p3.sort_values("runup_pct", ascending=False).head(15),
        p3[p3["med_amt_yi"] >= 15.0].sort_values("runup_pct", ascending=False).head(10),
        p3[p3["max_streak"] >= 5].sort_values(["max_streak", "runup_pct"], ascending=False),
    ]).drop_duplicates("ticker")

    for _, r in top_p3.iterrows():
        c6 = r["ticker"][:6]
        zsub = zt[(zt["sec_code"] == c6) & (zt["trade_date"] >= "2026-10-01")].sort_values("trade_date")
        plates = []
        for dt, cc in list(plate_map.keys()):
            if cc == c6 and dt >= "2026-10-15":
                for pn, rs in plate_map[(dt, cc)]:
                    plates.append(pn)
        top_pl = pd.Series(plates).value_counts().head(3).to_dict() if plates else {}
        z_reasons = list(zsub["reason_desc"].dropna().unique())[:2]
        z_plates = list(zsub["plate_name"].dropna().unique())[:3]
        print(f"  {r['ticker']} {r['name']:6s} | {r['board']:4s} | runup={r['runup_pct']:5.1f}% ({r['runup_window']}) | max10d={r['max_10d_pct']:5.1f}% | strk={r['max_streak']} zt={r['zt_days']} | amt={r['med_amt_yi']:5.1f}亿 | MV={r['start_mv_yi']:.0f}->{r['end_mv_yi']:.0f}亿 | KPL={top_pl} | ZT_reason={z_reasons}")

    print("\n=== 3. PHASE 1 & PHASE 2 TOP WINNERS THEMES ===")
    for fname, label in [("Phase1_202604_06_winners.csv", "Phase1_04_06"), ("Phase2_202607_10_winners.csv", "Phase2_07_10")]:
        dfp = pd.read_csv(f"{OUT}/{fname}")
        top_p = pd.concat([
            dfp.sort_values("runup_pct", ascending=False).head(10),
            dfp[dfp["med_amt_yi"] >= 15.0].sort_values("runup_pct", ascending=False).head(8),
        ]).drop_duplicates("ticker")
        print(f"\n-- {label} --")
        d0 = "2026-04-01" if "Phase1" in label else "2026-07-01"
        d1 = "2026-06-30" if "Phase1" in label else "2026-10-31"
        for _, r in top_p.iterrows():
            c6 = r["ticker"][:6]
            zsub = zt[(zt["sec_code"] == c6) & (zt["trade_date"] >= d0) & (zt["trade_date"] <= d1)]
            plates = []
            for dt, cc in plate_map.keys():
                if cc == c6 and d0 <= dt <= d1:
                    for pn, _ in plate_map[(dt, cc)]:
                        plates.append(pn)
            top_pl = pd.Series(plates).value_counts().head(2).to_dict() if plates else {}
            z_reasons = list(zsub["reason_desc"].dropna().unique())[:1]
            print(f"  {r['ticker']} {r['name']:6s} | {r['board']:4s} | runup={r['runup_pct']:5.1f}% ({r['runup_window']}) | strk={r['max_streak']} zt={r['zt_days']} | amt={r['med_amt_yi']:5.1f}亿 | KPL={top_pl} | ZT={z_reasons}")


if __name__ == "__main__":
    audit_5_diffs()
    inspect_themes_and_kpl()
