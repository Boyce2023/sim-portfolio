#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""P0-3: Patch bj_daily gap (2026-09-09 .. 2026-11-26) via pure HTTP + Node batch decoder (ZERO akshare/mini_racer)."""
import os
for k in list(os.environ.keys()):
    if "proxy" in k.lower():
        os.environ.pop(k, None)
os.environ["NO_PROXY"] = "*"

import concurrent.futures
import json
import re
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import requests

assert "yfinance" not in sys.modules, "D12 violation"
assert "akshare" not in sys.modules, "akshare forbidden"

ROOT = "/Users/huaichuaibeimeng/claude-projects"
LOCAL_BJ = f"{ROOT}/sim-portfolio/data/cn_hk_price_db/bj_daily.parquet"
PATCH_DIR = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/data_patches"
CACHE_DIR = f"{PATCH_DIR}/_cache_bj"
DECODER_JS = f"{PATCH_DIR}/_sina_klc_decode.js"
OUT_PQ = f"{PATCH_DIR}/bj_daily_patch_20260909_20261126.parquet"
AUDIT_JSON = f"{PATCH_DIR}/p0_3_bj_daily_patch_audit.json"
os.makedirs(CACHE_DIR, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)", "Referer": "https://finance.sina.com.cn/"}


def _session() -> requests.Session:
    s = requests.Session()
    s.trust_env = False
    s.headers.update(HEADERS)
    return s


def fetch_bse_codes() -> set[str]:
    s = _session()
    s.headers.update({"Referer": "https://www.bse.cn/"})
    r0 = s.post("https://www.bse.cn/nqxxController/nqxxCnzq.do", data={"page": "0", "typejb": "T", "xxfcbj[]": "2"}, timeout=12)
    j0 = json.loads(r0.text[5:-1] if r0.text.startswith("null(") else r0.text)[0]
    pages = int(j0["totalPages"])
    codes = {str(x["xxzqdm"]).zfill(6) for x in j0["content"]}
    for p in range(1, pages):
        for att in range(4):
            try:
                rp = s.post("https://www.bse.cn/nqxxController/nqxxCnzq.do", data={"page": str(p), "typejb": "T", "xxfcbj[]": "2"}, timeout=12)
                jp = json.loads(rp.text[5:-1] if rp.text.startswith("null(") else rp.text)[0]
                codes.update(str(x["xxzqdm"]).zfill(6) for x in jp["content"])
                break
            except Exception:
                time.sleep(0.5 * (att + 1))
    return codes


def _get_text(s: requests.Session, url: str, retries: int = 3) -> str:
    for att in range(retries):
        try:
            r = s.get(url, timeout=12)
            if r.status_code == 200 and r.text:
                return r.text
        except Exception:
            pass
        time.sleep(0.4 * (2 ** att))
    return ""


def fetch_raw_one(c6: str) -> tuple[str, dict]:
    sym = f"bj{c6}"
    s = _session()
    klc_txt = _get_text(s, f"https://finance.sina.com.cn/realstock/company/{sym}/hisdata_klc2/klc_kl.js")
    if "=" not in klc_txt:
        return c6, {"error": "empty_klc"}
    enc = klc_txt.split("=", 1)[1].split(";", 1)[0].replace('"', "").strip()

    amt_txt = _get_text(s, f"https://stock.finance.sina.com.cn/stock/api/jsonp.php/var%20KKE_ShareAmount_{sym}=/StockService.getAmountBySymbol?_=20&symbol={sym}")
    shares_rows = []
    if "[" in amt_txt and "]" in amt_txt:
        arr_str = amt_txt[amt_txt.find("["):amt_txt.rfind("]") + 1]
        try:
            shares_rows = json.loads(arr_str)
        except Exception:
            # Handle unquoted JS keys if any
            arr_str2 = re.sub(r'([{\[,]\s*)([a-zA-Z_]\w*)\s*:', r'\1"\2":', arr_str)
            try:
                shares_rows = json.loads(arr_str2)
            except Exception:
                shares_rows = []

    qfq_txt = _get_text(s, f"https://finance.sina.com.cn/realstock/company/{sym}/qfq.js")
    qfq_rows = []
    if "=" in qfq_txt and "data" in qfq_txt:
        try:
            payload = qfq_txt.split("=", 1)[1].split("\n", 1)[0].strip().rstrip(";")
            qfq_rows = json.loads(payload).get("data", [])
        except Exception:
            qfq_rows = []

    return c6, {"enc": enc, "shares": shares_rows, "qfq": qfq_rows}


def main():
    t0 = time.time()
    bj_loc = pd.read_parquet(LOCAL_BJ)
    loc_c6 = set(bj_loc["ticker"].str[:6].unique())
    official_c6 = fetch_bse_codes()
    all_c6 = sorted(loc_c6 | official_c6)
    print(f"[P0-3] Universe: local={len(loc_c6)}, official={len(official_c6)}, union={len(all_c6)}")

    raw_enc, meta, errs = {}, {}, {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for i, (c6, res) in enumerate(ex.map(fetch_raw_one, all_c6), 1):
            if "error" in res:
                errs[c6] = res["error"]
            else:
                raw_enc[c6] = res["enc"]
                meta[c6] = {"shares": res["shares"], "qfq": res["qfq"]}
            if i % 100 == 0 or i == len(all_c6):
                print(f"  HTTP fetched {i}/{len(all_c6)} ok={len(raw_enc)} err={len(errs)} ({time.time()-t0:.1f}s)")

    in_json = f"{CACHE_DIR}/raw_klc.json"
    out_json = f"{CACHE_DIR}/decoded_klc.json"
    with open(in_json, "w") as f:
        json.dump(raw_enc, f)
    subprocess.run(["/opt/homebrew/bin/node", DECODER_JS, in_json, out_json, "2026-09-08"], check=True)
    with open(out_json) as f:
        decoded = json.load(f)

    dfs = []
    for c6, rows in decoded.items():
        if not isinstance(rows, list) or not rows:
            errs[c6] = rows.get("error", "empty_decoded") if isinstance(rows, dict) else "empty_rows"
            continue
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df = df[(df["date"] >= pd.Timestamp("2026-09-08")) & (df["date"] <= pd.Timestamp("2026-11-26"))].copy()
        if df.empty:
            errs[c6] = "empty_in_range"
            continue

        # Share amount alignment (oshare = outstanding_share * 10000)
        sh_rows = meta[c6]["shares"]
        if sh_rows:
            sh_df = pd.DataFrame(sh_rows)
            sh_df.columns = ["date", "oshare_wan"]
            sh_df["date"] = pd.to_datetime(sh_df["date"]).dt.normalize()
            sh_df["oshare"] = pd.to_numeric(sh_df["oshare_wan"], errors="coerce") * 10000.0
            sh_df = sh_df[["date", "oshare"]].dropna().drop_duplicates("date").sort_values("date")
            all_d = pd.DataFrame({"date": sorted(set(df["date"]) | set(sh_df["date"]))})
            all_d = all_d.merge(sh_df, on="date", how="left").sort_values("date")
            all_d["oshare"] = all_d["oshare"].ffill().bfill()
            df = df.merge(all_d, on="date", how="left")
        else:
            df["oshare"] = np.nan

        # QFQ factor alignment (adj_close = close / qfq_factor)
        qf_rows = meta[c6]["qfq"]
        if qf_rows:
            qf_df = pd.DataFrame(qf_rows)
            qf_df.columns = ["date", "qfq_factor"]
            qf_df["date"] = pd.to_datetime(qf_df["date"]).dt.normalize()
            qf_df["qfq_factor"] = pd.to_numeric(qf_df["qfq_factor"], errors="coerce")
            qf_df = qf_df[["date", "qfq_factor"]].dropna().drop_duplicates("date").sort_values("date")
            all_q = pd.DataFrame({"date": sorted(set(df["date"]) | set(qf_df["date"]))})
            all_q = all_q.merge(qf_df, on="date", how="left").sort_values("date")
            all_q["qfq_factor"] = all_q["qfq_factor"].ffill().bfill().fillna(1.0)
            df = df.merge(all_q, on="date", how="left")
        else:
            df["qfq_factor"] = 1.0

        df["qfq_factor"] = pd.to_numeric(df["qfq_factor"], errors="coerce").fillna(1.0).astype(np.float64)
        df["turn"] = np.where(df["oshare"] > 0, df["volume"] / df["oshare"], np.nan)
        df["adj_close"] = df["close"].astype(np.float64) / df["qfq_factor"].replace(0, 1.0)
        df["ticker"] = f"{c6}.BJ"
        cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]
        for fc in cols[2:]:
            df[fc] = pd.to_numeric(df[fc], errors="coerce").astype(np.float64)
        dfs.append(df[cols])

    full = pd.concat(dfs, ignore_index=True)
    seam_new = full[full["date"] == pd.Timestamp("2026-09-08")]
    seam_loc = bj_loc[bj_loc["date"] == pd.Timestamp("2026-09-08")]
    ov = seam_new.merge(seam_loc, on=["date", "ticker"], suffixes=("_new", "_loc"))
    max_close_diff = float(np.max(np.abs(ov["close_new"] - ov["close_loc"]))) if len(ov) else -1.0
    max_amt_rel_diff = float(np.max(np.abs(ov["amount_new"] - ov["amount_loc"]) / np.maximum(1.0, ov["amount_loc"]))) if len(ov) else -1.0

    patch = full[(full["date"] >= pd.Timestamp("2026-09-09")) & (full["date"] <= pd.Timestamp("2026-11-26"))].copy()
    patch = patch.sort_values(["date", "ticker"]).drop_duplicates(["date", "ticker"]).reset_index(drop=True)
    patch.to_parquet(OUT_PQ, index=False, compression="snappy")

    audit = {
        "output": OUT_PQ,
        "local_bj_tickers": int(len(loc_c6)),
        "official_bse_tickers": int(len(official_c6)),
        "union_tickers": int(len(all_c6)),
        "patched_tickers": int(patch["ticker"].nunique()),
        "patched_local_tickers": int(len(set(patch["ticker"].str[:6]) & loc_c6)),
        "patched_new_ipo_tickers": int(len(set(patch["ticker"].str[:6]) - loc_c6)),
        "rows": int(len(patch)),
        "trade_dates": int(patch["date"].nunique()),
        "date_min": patch["date"].min().strftime("%Y-%m-%d"),
        "date_max": patch["date"].max().strftime("%Y-%m-%d"),
        "seam_20260908_overlap_tickers": int(len(ov)),
        "seam_max_close_diff": round(max_close_diff, 6),
        "seam_max_amount_rel_diff": round(max_amt_rel_diff, 6),
        "qfq_changed_gt_1_rows": int((patch["qfq_factor"] != 1.0).sum()),
        "oshare_null_rows": int(patch["oshare"].isna().sum()),
        "failed_tickers": errs,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(AUDIT_JSON, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(f"[P0-3 DONE] rows={len(patch):,}, tickers={patch['ticker'].nunique()}, dates={patch['date'].nunique()} ({audit['date_min']}..{audit['date_max']}), seam_close_diff={max_close_diff:.6f}, amt_rel={max_amt_rel_diff:.6f}, elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
