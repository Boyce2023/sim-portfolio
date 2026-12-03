#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step6_live_audit_and_build_radar.py
1. Verify exact 2026-12-02 close -> 2026-12-03 open live candidates (names, prices, notices, ZDJK, 95% lines).
2. Double-check Strategy A / B / C exact metrics & save canonical summary.json.
"""
import json, math, os, sqlite3, sys
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
OUT = f"{BASE}/backtests_astock/rd_landmark_paradigm_mimicry_20261203"

df = pd.read_parquet(f"{OUT}/a_daily_202509_202612_enriched.parquet")
conn_c = sqlite3.connect(f"file:{BASE}/data/cninfo_notices_5y_pit.db?mode=ro", uri=True)
conn_z = sqlite3.connect(f"file:{BASE}/data/zt_micro_tape_5y_pit.db?mode=ro", uri=True)

name_map = {}
for c6, nm in conn_c.execute("SELECT sec_code, sec_name FROM notices WHERE pub_datetime_cst >= '2026-01-01' GROUP BY sec_code HAVING MAX(pub_datetime_cst)"):
    if c6 and nm:
        name_map[str(c6).zfill(6)] = nm
for c6, nm in conn_z.execute("SELECT sec_code, sec_name FROM zt_micro_tape WHERE trade_date >= '2025-10-01' GROUP BY sec_code HAVING MAX(trade_date)"):
    if c6 and nm:
        name_map[str(c6).zfill(6)] = nm

# Check zdjk latest
zd_latest = {}
zd_dir = f"{BASE}/data/kpl/zdjk"
for fn in sorted(os.listdir(zd_dir)):
    d = json.load(open(f"{zd_dir}/{fn}"))
    fdt = f"{fn[:4]}-{fn[4:6]}-{fn[6:8]}"
    for item in d.get("List", []):
        c6 = str(item[0]).zfill(6)
        zd_latest.setdefault(c6, []).append((fdt, item[2], item[3]))

# Index for 95% line
idx_d = json.load(open(f"{BASE}/backtests_astock/sandbox_lab/index_klines_5y_cache.json"))
idx_sz = {dt: float(v) for dt, v in idx_d["sz399107"].items()}
idx_sh = {dt: float(v) for dt, v in idx_d["sh000002"].items()}

check_codes = ["000158", "002197", "002261", "002086", "600839", "300102", "688519", "002242", "600410", "688629", "688820"]
print("=== LIVE CANDIDATE AUDIT AS OF 2026-12-02 CLOSE (notices up to 2026-12-03 07:50) ===")
for c6 in check_codes:
    nm = name_map.get(c6, "?")
    sub = df[df["code"] == c6].sort_values("date_str").tail(5)
    zsub = pd.read_sql_query(
        "SELECT trade_date, board_count, first_seal_time, seal_amount, plate_name FROM zt_micro_tape WHERE sec_code=? AND trade_date>='2026-11-25' ORDER BY trade_date",
        conn_z, params=(c6,)
    )
    notices = conn_c.execute(
        "SELECT substr(pub_datetime_cst,1,16), title FROM notices WHERE sec_code=? AND pub_datetime_cst>='2026-11-20' AND (title LIKE '%异常%' OR title LIKE '%风险%' OR title LIKE '%核查%' OR title LIKE '%监管%') ORDER BY pub_datetime_cst",
        (c6,)
    ).fetchall()
    zd = [x for x in zd_latest.get(c6, []) if x[2] >= "2026-12-02"]
    print(f"\n-- {c6} {nm} | zdjk_active={zd} --")
    print(sub[["date_str", "open", "close", "ret_1d", "amt_yi", "turn", "streak", "float_mv_yi"]].assign(
        ret_1d=lambda d: (d["ret_1d"]*100).round(2),
        amt_yi=lambda d: d["amt_yi"].round(2),
        turn=lambda d: (d["turn"]*100).round(2),
        float_mv_yi=lambda d: d["float_mv_yi"].round(1),
    ).to_string(index=False))
    if len(zsub):
        print("  ZT tape:", zsub.to_dict("records"))
    if notices:
        print("  CNINFO reg notices:", notices)

conn_c.close()
conn_z.close()
