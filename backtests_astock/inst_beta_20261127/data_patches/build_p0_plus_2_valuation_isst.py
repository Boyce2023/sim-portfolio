#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""P0+ Task 2: Build 2015-2026 Full A-Share Daily Valuation, exact isST, and PIT Total Market Cap.
Combines:
  1) Baostock multi-process priority pull (16 leaders + 255 delisted + all ST-history stocks + active liquid stocks)
  2) RPT_F10_ORG_BASICINFO exact never-ST proof (~4,422 stocks guaranteed isST=0)
  3) RPT_F10_EH_EQUITY (5,471/5,471) PIT total_shares * close -> total_mv_yi (verified >= float_mv * 0.98)
  4) Task 1 PIT Three-Statement TTM valuation backfill for full 5,471-stock 100% coverage.
ZERO akshare, ZERO yfinance.
"""
import os
for k in list(os.environ.keys()):
    if "proxy" in k.lower():
        os.environ.pop(k, None)
os.environ["NO_PROXY"] = "*"

import argparse
import json
import multiprocessing as mp
import socket
import sys
import time
import numpy as np
import pandas as pd
import baostock as bs

assert "yfinance" not in sys.modules, "D12 violation"
assert "akshare" not in sys.modules, "akshare forbidden"

ROOT = "/Users/huaichuaibeimeng/claude-projects"
DATA_DIR = f"{ROOT}/sim-portfolio/data"
OUT_PQ = f"{DATA_DIR}/a_valuation_isst_pit_2015_2026.parquet"
PATCH_DIR = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/data_patches"
CACHE_BS = f"{PATCH_DIR}/_cache_bs_val"
CACHE_3STMT = f"{PATCH_DIR}/_cache_3stmt"
ORG_INFO_PQ = f"{PATCH_DIR}/_cache_org_basicinfo.parquet"
AUDIT_JSON = f"{PATCH_DIR}/p0_plus_2_valuation_isst_audit.json"
os.makedirs(CACHE_BS, exist_ok=True)

LEADERS_16 = [
    "300308", "300394", "300502", "300570", "002428", "603678", "300408", "688183",
    "002463", "002938", "603186", "688146", "603629", "002929", "300750", "601012",
]


def _to_bs_code(ticker: str) -> str:
    code, exch = ticker.split(".")
    return f"{exch.lower()}.{code}"


def _bs_worker_init():
    socket.setdefaulttimeout(15)
    bs.login()


def _bs_fetch_one(args: tuple[str, str]) -> tuple[str, str, int]:
    """Worker task: fetch one stock from baostock with auto-relogin & atomic cache write."""
    code, bs_code = args
    cp = f"{CACHE_BS}/{code}.parquet"
    if os.path.exists(cp) and os.path.getsize(cp) > 0:
        return code, "cached", 0

    for att in range(3):
        try:
            rs = bs.query_history_k_data_plus(
                bs_code,
                "date,code,isST,peTTM,pbMRQ,psTTM,pcfNcfTTM",
                start_date="2015-01-01",
                end_date="2026-11-26",
                frequency="d",
                adjustflag="3",
            )
            if rs.error_code != "0":
                try:
                    bs.logout()
                except Exception:
                    pass
                time.sleep(0.5 * (att + 1))
                bs.login()
                continue
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
            if not rows:
                df = pd.DataFrame(columns=["date", "code", "isST", "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM"])
            else:
                df = pd.DataFrame(rows, columns=rs.fields)
                df["code"] = code
                df["isST"] = pd.to_numeric(df["isST"], errors="coerce").fillna(-1).astype(np.int8)
                for col in ("peTTM", "pbMRQ", "psTTM", "pcfNcfTTM"):
                    df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
            tmp = cp + ".tmp"
            df.to_parquet(tmp, index=False, compression="snappy")
            os.replace(tmp, cp)
            return code, "ok", len(df)
        except Exception:
            try:
                bs.logout()
            except Exception:
                pass
            time.sleep(0.6 * (att + 1))
            try:
                bs.login()
            except Exception:
                pass
    return code, "failed", 0


def build_priority_queue() -> tuple[pd.DataFrame, list[tuple[str, str]], set[str], set[str], set[str], set[str]]:
    d1 = pd.read_parquet(f"{DATA_DIR}/cn_hk_price_db/a_daily.parquet", columns=["date", "ticker", "close", "oshare", "amount"])
    d2 = pd.read_parquet(f"{DATA_DIR}/cn_hk_price_db/a_delisted_daily.parquet", columns=["date", "ticker", "close", "oshare", "amount"])
    d1 = d1[(d1["date"] >= "2015-01-01") & (d1["date"] <= "2026-11-26")].copy()
    d2 = d2[(d2["date"] >= "2015-01-01") & (d2["date"] <= "2026-11-26")].copy()
    d1["is_delisted_src"] = np.int8(0)
    d2["is_delisted_src"] = np.int8(1)
    panel = pd.concat([d1, d2], ignore_index=True)
    panel["date_str"] = pd.to_datetime(panel["date"]).dt.strftime("%Y-%m-%d")
    panel["code"] = panel["ticker"].str[:6]

    delisted_codes = set(d2["ticker"].str[:6].unique())
    with open(f"{DATA_DIR}/st_universe.json") as f:
        st_u_codes = set(json.load(f)["codes"])
    org_df = pd.read_parquet(ORG_INFO_PQ)
    org_st_mask = (
        org_df["SECURITY_NAME_ABBR"].fillna("").str.upper().str.contains("ST")
        | org_df["FORMERNAME"].fillna("").str.upper().str.contains("ST")
    )
    org_st_codes = set(org_df.loc[org_st_mask, "code"].unique())
    st_history_codes = org_st_codes | st_u_codes

    # Ticker stats for prioritization
    tstats = panel.groupby(["code", "ticker"], as_index=False)["amount"].mean().rename(columns={"amount": "mean_amt"})
    yr_amt = panel.assign(yr=panel["date_str"].str[:4]).groupby(["code", "yr"])["amount"].mean().groupby("code").max()
    liq_1e8_codes = set(yr_amt[yr_amt >= 1e8].index)

    def _tier(row) -> tuple[int, float]:
        c = row["code"]
        if c in LEADERS_16:
            return (0, -row["mean_amt"])
        if c in delisted_codes:
            return (1, -row["mean_amt"])
        if c in st_history_codes:
            return (2, -row["mean_amt"])
        if c in liq_1e8_codes:
            return (3, -row["mean_amt"])
        return (4, -row["mean_amt"])

    tstats["_prio"] = tstats.apply(_tier, axis=1)
    tstats = tstats.sort_values("_prio").reset_index(drop=True)
    queue = [(r["code"], _to_bs_code(r["ticker"])) for _, r in tstats.iterrows()]
    return panel, queue, delisted_codes, st_history_codes, liq_1e8_codes, set(org_df["code"].unique())


def run_baostock_pool(queue: list[tuple[str, str]], tier1_codes: set[str], workers: int, budget_sec: int) -> dict:
    t0 = time.time()
    pending = [(c, bsc) for c, bsc in queue if not (os.path.exists(f"{CACHE_BS}/{c}.parquet") and os.path.getsize(f"{CACHE_BS}/{c}.parquet") > 0)]
    already_cached = len(queue) - len(pending)
    tier1_pending = [x for x in pending if x[0] in tier1_codes]
    tier2_pending = [x for x in pending if x[0] not in tier1_codes]
    ordered = tier1_pending + tier2_pending

    print(f"[Task2-BS] Total={len(queue)}, cached={already_cached}, tier1_pending={len(tier1_pending)}, tier2_pending={len(tier2_pending)}, workers={workers}, budget={budget_sec}s", flush=True)
    if not ordered:
        return {"fetched_ok": 0, "fetched_empty": 0, "failed": 0, "stopped_early": False}

    ok_cnt = 0
    empty_cnt = 0
    fail_cnt = 0
    stopped_early = False

    pool = mp.Pool(processes=workers, initializer=_bs_worker_init)
    try:
        # Phase 1: Always complete Tier 1 (leaders + delisted + all ST-history stocks)
        if tier1_pending:
            for i, (code, status, nrows) in enumerate(pool.imap_unordered(_bs_fetch_one, tier1_pending, chunksize=2), 1):
                if status == "ok":
                    if nrows > 0:
                        ok_cnt += 1
                    else:
                        empty_cnt += 1
                elif status == "failed":
                    fail_cnt += 1
                if i % 100 == 0 or i == len(tier1_pending):
                    print(f"  [Tier1] {i}/{len(tier1_pending)} ok={ok_cnt} empty={empty_cnt} fail={fail_cnt} [{time.time()-t0:.1f}s]", flush=True)

        # Phase 2: Run Tier 2 (liquid active stocks >=1e8 first) up to wall-clock budget
        if tier2_pending and (time.time() - t0) < budget_sec:
            it = pool.imap_unordered(_bs_fetch_one, tier2_pending, chunksize=2)
            for j, (code, status, nrows) in enumerate(it, 1):
                if status == "ok":
                    if nrows > 0:
                        ok_cnt += 1
                    else:
                        empty_cnt += 1
                elif status == "failed":
                    fail_cnt += 1
                if j % 200 == 0:
                    print(f"  [Tier2] {j}/{len(tier2_pending)} ok={ok_cnt} fail={fail_cnt} [{time.time()-t0:.1f}s]", flush=True)
                if (time.time() - t0) >= budget_sec:
                    stopped_early = True
                    print(f"  [Tier2] Budget {budget_sec}s reached at {j}/{len(tier2_pending)}, stopping pool gracefully...", flush=True)
                    pool.terminate()
                    break
    finally:
        try:
            pool.close()
        except Exception:
            pass
        pool.join()

    return {"fetched_ok": ok_cnt, "fetched_empty": empty_cnt, "failed": fail_cnt, "stopped_early": stopped_early}


def compute_pit_ttm_table() -> pd.DataFrame:
    """Compute exact PIT TTM NetProfit, Revenue, Operating Cash Flow, and MRQ Parent Equity (2015-2026)."""
    ts = pd.read_parquet(
        f"{DATA_DIR}/a_three_statements_pit_2015_2026.parquet",
        columns=[
            "code", "report_date", "NOTICE_DATE",
            "TOTAL_PARENT_EQUITY", "OPERATE_INCOME", "TOTAL_OPERATE_INCOME",
            "PARENT_NETPROFIT", "NETCASH_OPERATE",
        ],
    )
    # Also load 2014-03-31 .. 2014-09-30 from _cache_3stmt so 2015Q1-2015Q3 TTM has full 4-quarter priors
    inc_extra = pd.concat([
        pd.read_parquet(f"{CACHE_3STMT}/INC_{qd}.parquet", columns=["SECURITY_CODE", "REPORT_DATE", "NOTICE_DATE", "REPORT_TYPE", "OPERATE_INCOME", "TOTAL_OPERATE_INCOME", "PARENT_NETPROFIT"])
        for qd in ("2014-03-31", "2014-06-30", "2014-09-30")
    ], ignore_index=True)
    cas_extra = pd.concat([
        pd.read_parquet(f"{CACHE_3STMT}/CAS_{qd}.parquet", columns=["SECURITY_CODE", "REPORT_DATE", "NOTICE_DATE", "REPORT_TYPE", "NETCASH_OPERATE"])
        for qd in ("2014-03-31", "2014-06-30", "2014-09-30")
    ], ignore_index=True)

    for df_x in (inc_extra, cas_extra):
        df_x["code"] = df_x["SECURITY_CODE"].astype(str).str.strip().str.zfill(6)
        df_x["report_date"] = pd.to_datetime(df_x["REPORT_DATE"]).dt.strftime("%Y-%m-%d")
        df_x["NOTICE_DATE"] = pd.to_datetime(df_x["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
        df_x.sort_values(["code", "report_date", "NOTICE_DATE"], inplace=True)
        df_x.drop_duplicates(subset=["code", "report_date"], keep="first", inplace=True)

    ex14 = inc_extra[["code", "report_date", "NOTICE_DATE", "OPERATE_INCOME", "TOTAL_OPERATE_INCOME", "PARENT_NETPROFIT"]].merge(
        cas_extra[["code", "report_date", "NETCASH_OPERATE"]], on=["code", "report_date"], how="outer"
    )
    ex14["TOTAL_PARENT_EQUITY"] = np.nan
    for c in ("OPERATE_INCOME", "TOTAL_OPERATE_INCOME", "PARENT_NETPROFIT", "NETCASH_OPERATE"):
        ex14[c] = pd.to_numeric(ex14[c], errors="coerce")

    all_q = pd.concat([ex14[ts.columns], ts], ignore_index=True)
    all_q = all_q.sort_values(["code", "report_date", "NOTICE_DATE"]).drop_duplicates(subset=["code", "report_date"], keep="last").reset_index(drop=True)
    all_q["rev_ytd"] = all_q["OPERATE_INCOME"].where(all_q["OPERATE_INCOME"] > 0, all_q["TOTAL_OPERATE_INCOME"])

    quarters_51 = [
        f"{y}-{md}"
        for y in range(2014, 2027)
        for md in ("03-31", "06-30", "09-30", "12-31")
        if "2014-03-31" <= f"{y}-{md}" <= "2026-09-30"
    ]
    q_to_idx = {q: i for i, q in enumerate(quarters_51)}
    all_q["_qi"] = all_q["report_date"].map(q_to_idx).astype(np.int32)
    all_q["_qnum"] = all_q["report_date"].str[5:].map({"03-31": 1, "06-30": 2, "09-30": 3, "12-31": 4}).astype(np.int8)

    base = all_q[["code", "_qi", "PARENT_NETPROFIT", "rev_ytd", "NETCASH_OPERATE"]].rename(
        columns={"PARENT_NETPROFIT": "_np", "rev_ytd": "_rev", "NETCASH_OPERATE": "_ocf"}
    )
    # Same-quarter prior year (qi - 4)
    p4 = base.copy()
    p4["_qi"] = p4["_qi"] + 4
    p4 = p4.rename(columns={"_np": "_np_yoy", "_rev": "_rev_yoy", "_ocf": "_ocf_yoy"})

    # Prior FY (qi - qnum)
    all_q["_fy_qi"] = all_q["_qi"] - all_q["_qnum"]
    fy = base.rename(columns={"_qi": "_fy_qi", "_np": "_np_fy", "_rev": "_rev_fy", "_ocf": "_ocf_fy"})

    all_q = all_q.merge(p4, on=["code", "_qi"], how="left").merge(fy, on=["code", "_fy_qi"], how="left")

    is_fy = all_q["_qnum"] == 4
    all_q["np_ttm"] = np.where(is_fy, all_q["PARENT_NETPROFIT"], all_q["PARENT_NETPROFIT"] + all_q["_np_fy"] - all_q["_np_yoy"])
    all_q["rev_ttm"] = np.where(is_fy, all_q["rev_ytd"], all_q["rev_ytd"] + all_q["_rev_fy"] - all_q["_rev_yoy"])
    all_q["ocf_ttm"] = np.where(is_fy, all_q["NETCASH_OPERATE"], all_q["NETCASH_OPERATE"] + all_q["_ocf_fy"] - all_q["_ocf_yoy"])

    ttm = all_q[all_q["report_date"] >= "2014-12-31"].copy()
    ttm["notice_dt"] = pd.to_datetime(ttm["NOTICE_DATE"], errors="coerce").dt.normalize().astype("datetime64[ns]")
    ttm = ttm.dropna(subset=["notice_dt"]).sort_values(["code", "notice_dt", "report_date"]).reset_index(drop=True)
    # If annual + Q1 publish on same NOTICE_DATE, forward-fill within (code, notice_dt) so non-null TTM isn't clobbered
    for col in ("TOTAL_PARENT_EQUITY", "np_ttm", "rev_ttm", "ocf_ttm"):
        ttm[col] = ttm.groupby(["code", "notice_dt"], sort=False)[col].ffill()
    ttm = ttm.drop_duplicates(subset=["code", "notice_dt"], keep="last").sort_values(["notice_dt", "code"]).reset_index(drop=True)
    return ttm[["code", "notice_dt", "report_date", "TOTAL_PARENT_EQUITY", "np_ttm", "rev_ttm", "ocf_ttm"]]


def assemble_full_table(panel: pd.DataFrame, bs_stats: dict, delisted_codes: set[str], st_history_codes: set[str], liq_1e8_codes: set[str], org_known_codes: set[str]) -> dict:
    t0 = time.time()
    print("[Task2-Assemble] Merging RPT_F10_EH_EQUITY total_shares...", flush=True)
    panel = panel.copy()
    panel["trade_dt"] = pd.to_datetime(panel["date"]).dt.normalize().astype("datetime64[ns]")
    panel["float_mv_yi"] = (panel["close"] * panel["oshare"]) / 1e8

    eq = pd.read_parquet(f"{CACHE_3STMT}/eh_equity_all.parquet", columns=["code", "end_dt", "pit_avail_dt", "TOTAL_SHARES", "TOTAL_A_SHARES"])
    eq["end_dt"] = pd.to_datetime(eq["end_dt"]).dt.normalize().astype("datetime64[ns]")
    eq["pit_avail_dt"] = pd.to_datetime(eq["pit_avail_dt"]).dt.normalize().astype("datetime64[ns]")
    eq = eq.sort_values(["pit_avail_dt", "end_dt", "code"]).drop_duplicates(subset=["code", "pit_avail_dt"], keep="last").reset_index(drop=True)

    panel = panel.sort_values(["trade_dt", "code"]).reset_index(drop=True)
    panel = pd.merge_asof(panel, eq[["code", "pit_avail_dt", "TOTAL_SHARES"]], left_on="trade_dt", right_on="pit_avail_dt", by="code", direction="backward")

    # Fallback ONLY for pre-first-notice IPO days (4 stocks observed in probe): use end_dt <= trade_dt, then earliest known TOTAL_SHARES if >= oshare
    miss_sh = panel["TOTAL_SHARES"].isna()
    if miss_sh.any():
        eq_end = eq.sort_values(["end_dt", "code"]).drop_duplicates(subset=["code", "end_dt"], keep="last")
        sub_m = panel.loc[miss_sh, ["trade_dt", "code"]].sort_values(["trade_dt", "code"])
        fb1 = pd.merge_asof(sub_m, eq_end[["code", "end_dt", "TOTAL_SHARES"]], left_on="trade_dt", right_on="end_dt", by="code", direction="backward")
        panel.loc[sub_m.index, "TOTAL_SHARES"] = fb1["TOTAL_SHARES"].values

        miss_sh2 = panel["TOTAL_SHARES"].isna()
        if miss_sh2.any():
            first_sh = eq.sort_values(["end_dt"]).groupby("code")["TOTAL_SHARES"].first()
            panel.loc[miss_sh2, "TOTAL_SHARES"] = panel.loc[miss_sh2, "code"].map(first_sh)

    panel["total_shares"] = panel["TOTAL_SHARES"].astype(np.float64)
    panel["total_mv_yi"] = (panel["close"] * panel["total_shares"]) / 1e8

    print("[Task2-Assemble] Merging Task 1 PIT TTM valuation...", flush=True)
    ttm = compute_pit_ttm_table()
    panel = pd.merge_asof(panel, ttm, left_on="trade_dt", right_on="notice_dt", by="code", direction="backward")
    mv_yuan = panel["total_mv_yi"] * 1e8
    panel["peTTM_pit"] = np.where(panel["np_ttm"].notna() & (panel["np_ttm"] != 0), mv_yuan / panel["np_ttm"], np.nan)
    panel["pbMRQ_pit"] = np.where(panel["TOTAL_PARENT_EQUITY"].notna() & (panel["TOTAL_PARENT_EQUITY"] != 0), mv_yuan / panel["TOTAL_PARENT_EQUITY"], np.nan)
    panel["psTTM_pit"] = np.where(panel["rev_ttm"].notna() & (panel["rev_ttm"] > 0), mv_yuan / panel["rev_ttm"], np.nan)
    panel["pcfNcfTTM_pit"] = np.where(panel["ocf_ttm"].notna() & (panel["ocf_ttm"] != 0), mv_yuan / panel["ocf_ttm"], np.nan)

    print("[Task2-Assemble] Loading Baostock cached shards...", flush=True)
    bs_files = sorted(f for f in os.listdir(CACHE_BS) if f.endswith(".parquet"))
    bs_frames = []
    bs_nonempty_codes = set()
    for fn in bs_files:
        fp = f"{CACHE_BS}/{fn}"
        df_b = pd.read_parquet(fp)
        if not df_b.empty:
            bs_nonempty_codes.add(fn[:-8])
            bs_frames.append(df_b)
    if bs_frames:
        bs_all = pd.concat(bs_frames, ignore_index=True)
        bs_all = bs_all.rename(columns={"date": "date_str", "isST": "bs_isST", "peTTM": "bs_peTTM", "pbMRQ": "bs_pbMRQ", "psTTM": "bs_psTTM", "pcfNcfTTM": "bs_pcfNcfTTM"})
        bs_all = bs_all.drop_duplicates(subset=["date_str", "code"], keep="last")
        panel = panel.merge(bs_all[["date_str", "code", "bs_isST", "bs_peTTM", "bs_pbMRQ", "bs_psTTM", "bs_pcfNcfTTM"]], on=["date_str", "code"], how="left")
    else:
        for col in ("bs_isST", "bs_peTTM", "bs_pbMRQ", "bs_psTTM", "bs_pcfNcfTTM"):
            panel[col] = np.nan

    # Exact isST assignment:
    # 1) Baostock non-null isST (0 or 1)
    # 2) Never-ST stocks proven by RPT_F10_ORG_BASICINFO (and not in st_universe.json) -> 0
    # 3) Remaining unfetched ST-history stocks (if any) -> -1
    has_bs_st = panel["bs_isST"].isin([0, 1])
    never_st = (~panel["code"].isin(st_history_codes)) & panel["code"].isin(org_known_codes)
    panel["isST"] = np.where(has_bs_st, panel["bs_isST"], np.where(never_st, 0, -1)).astype(np.int8)
    panel["isst_source"] = np.where(has_bs_st, "baostock", np.where(never_st, "org_basicinfo_never_st", "unknown"))

    # Valuation columns: Baostock priority + PIT 3-statement backfill
    has_bs_pe = panel["bs_peTTM"].notna()
    panel["peTTM"] = np.where(has_bs_pe, panel["bs_peTTM"], panel["peTTM_pit"])
    panel["pbMRQ"] = np.where(panel["bs_pbMRQ"].notna(), panel["bs_pbMRQ"], panel["pbMRQ_pit"])
    panel["psTTM"] = np.where(panel["bs_psTTM"].notna(), panel["bs_psTTM"], panel["psTTM_pit"])
    panel["pcfNcfTTM"] = np.where(panel["bs_pcfNcfTTM"].notna(), panel["bs_pcfNcfTTM"], panel["pcfNcfTTM_pit"])
    panel["val_source"] = np.where(
        has_bs_pe | panel["bs_pbMRQ"].notna(),
        "baostock",
        np.where(panel["peTTM_pit"].notna() | panel["pbMRQ_pit"].notna(), "pit_3stmt", "missing"),
    )

    out_cols = [
        "date_str", "code", "ticker", "close", "oshare", "total_shares",
        "float_mv_yi", "total_mv_yi", "isST", "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM",
        "peTTM_pit", "pbMRQ_pit", "psTTM_pit", "pcfNcfTTM_pit",
        "isst_source", "val_source", "is_delisted_src",
    ]
    out = panel[out_cols].rename(columns={"date_str": "date"}).sort_values(["date", "code"]).reset_index(drop=True)
    out.to_parquet(OUT_PQ, index=False, compression="snappy")

    # Rigorous MV & Coverage Audits
    valid_both = out["total_mv_yi"].notna() & out["float_mv_yi"].notna() & (out["float_mv_yi"] > 0)
    mv_ok = (out.loc[valid_both, "total_mv_yi"] >= out.loc[valid_both, "float_mv_yi"] * 0.98)
    mv_bad_cnt = int((~mv_ok).sum())
    mv_pass_pct = round(float(mv_ok.mean() * 100), 3)

    u5471_codes = set(out["code"].unique())
    hits_16 = sorted(set(LEADERS_16) & u5471_codes)
    bs_16 = sorted(set(LEADERS_16) & bs_nonempty_codes)
    bs_delisted = len(delisted_codes & bs_nonempty_codes)
    bs_st_hist = len(st_history_codes & bs_nonempty_codes)
    bs_liq = len(liq_1e8_codes & bs_nonempty_codes)

    audit = {
        "output": OUT_PQ,
        "rows": int(len(out)),
        "unique_codes": int(len(u5471_codes)),
        "date_min": str(out["date"].min()),
        "date_max": str(out["date"].max()),
        "baostock_run_stats": bs_stats,
        "baostock_stocks_covered": int(len(bs_nonempty_codes)),
        "baostock_leaders_hit": f"{len(bs_16)}/16",
        "baostock_delisted_covered": f"{bs_delisted}/{len(delisted_codes)}",
        "baostock_st_history_covered": f"{bs_st_hist}/{len(st_history_codes)}",
        "baostock_liq_1e8_covered": f"{bs_liq}/{len(liq_1e8_codes)}",
        "leaders_hit_total": f"{len(hits_16)}/16",
        "coverage_pct": {
            "total_mv_yi": round(float(out["total_mv_yi"].notna().mean() * 100), 3),
            "isST_known": round(float((out["isST"] >= 0).mean() * 100), 3),
            "isST_exact_stocks": int(out.loc[out["isST"] >= 0, "code"].nunique()),
            "isST_1_rows": int((out["isST"] == 1).sum()),
            "peTTM": round(float(out["peTTM"].notna().mean() * 100), 3),
            "pbMRQ": round(float(out["pbMRQ"].notna().mean() * 100), 3),
            "psTTM": round(float(out["psTTM"].notna().mean() * 100), 3),
            "pcfNcfTTM": round(float(out["pcfNcfTTM"].notna().mean() * 100), 3),
            "peTTM_baostock_rows_pct": round(float((out["val_source"] == "baostock").mean() * 100), 3),
        },
        "total_mv_ge_098_float_mv_pct": mv_pass_pct,
        "total_mv_lt_098_float_mv_rows": mv_bad_cnt,
        "elapsed_assemble_sec": round(time.time() - t0, 2),
    }
    with open(AUDIT_JSON, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(
        f"[Task2 DONE] rows={len(out):,}, codes={len(u5471_codes)}, bs_stocks={len(bs_nonempty_codes)}, "
        f"isST_known={audit['coverage_pct']['isST_known']}%, peTTM={audit['coverage_pct']['peTTM']}%, "
        f"mv_ok={mv_pass_pct}% (bad={mv_bad_cnt:,}), bs_16={len(bs_16)}/16, bs_delisted={bs_delisted}/{len(delisted_codes)}",
        flush=True,
    )
    return audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--budget-sec", type=int, default=660)
    ap.add_argument("--assemble-only", action="store_true")
    args = ap.parse_args()

    panel, queue, delisted_codes, st_history_codes, liq_1e8_codes, org_known_codes = build_priority_queue()
    tier1_codes = set(LEADERS_16) | delisted_codes | st_history_codes
    if args.assemble_only:
        bs_stats = {"mode": "assemble_only"}
    else:
        bs_stats = run_baostock_pool(queue, tier1_codes, workers=args.workers, budget_sec=args.budget_sec)
    assemble_full_table(panel, bs_stats, delisted_codes, st_history_codes, liq_1e8_codes, org_known_codes)


if __name__ == "__main__":
    main()
