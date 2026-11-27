#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Fetch real 2026-11-27 15:00 A-share full market close snapshot (10cm/20cm/30cm) + key indices.
Zero yfinance / Zero akshare. Pure urllib with NO_PROXY='*'.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["NO_PROXY"] = "*"

import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
assert "akshare" not in sys.modules

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/monday_ib1_20261130")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _http_get(url: str, headers: dict | None = None, encoding: str = "utf-8", timeout: int = 15) -> str:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "Mozilla/5.0"})
    for attempt in range(3):
        try:
            with opener.open(req, timeout=timeout) as resp:
                return resp.read().decode(encoding, errors="ignore")
        except Exception as e:
            if attempt == 2:
                raise
            time.sleep(0.5 * (attempt + 1))
    return ""


def fetch_eastmoney_all() -> pd.DataFrame:
    base = (
        "https://push2.eastmoney.com/api/qt/clist/get"
        "?pn={pn}&pz=100&po=1&np=1&ut=bd1d9ddb04089700cf9c27f6f7426281"
        "&fltt=2&invt=2&fid=f12"
        "&fs=m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23,m:0+t:81+s:2048"
        "&fields=f12,f14,f2,f3,f5,f6,f8,f9,f15,f16,f17,f18,f20,f21"
    )
    headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://quote.eastmoney.com/"}
    rows = []
    pn = 1
    total = None
    while True:
        txt = _http_get(base.format(pn=pn), headers=headers, encoding="utf-8")
        obj = json.loads(txt)
        data = obj.get("data") or {}
        if total is None:
            total = int(data.get("total") or 0)
        diff = data.get("diff") or []
        if not diff:
            break
        rows.extend(diff)
        if len(rows) >= total or len(diff) < 100:
            break
        pn += 1
        time.sleep(0.05)

    df = pd.DataFrame(rows)
    col_map = {
        "f12": "c6", "f14": "name", "f2": "close", "f3": "pct_chg",
        "f5": "volume_lot", "f6": "amount", "f8": "turnover", "f9": "pe_ttm",
        "f15": "high", "f16": "low", "f17": "open", "f18": "prev_close",
        "f20": "total_mv", "f21": "float_mv",
    }
    df = df.rename(columns=col_map)
    df["c6"] = df["c6"].astype(str).str.zfill(6)
    num_cols = ["close", "pct_chg", "volume_lot", "amount", "turnover", "pe_ttm",
                "high", "low", "open", "prev_close", "total_mv", "float_mv"]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["volume"] = df["volume_lot"] * 100.0
    df["amount_yi"] = df["amount"] / 1e8
    df["float_mv_yi"] = df["float_mv"] / 1e8
    df["total_mv_yi"] = df["total_mv"] / 1e8
    df = df.drop_duplicates("c6", keep="first").reset_index(drop=True)
    return df


def _tx_prefix(c6: str) -> str:
    if c6.startswith(("60", "688", "689")):
        return f"sh{c6}"
    if c6.startswith(("00", "30")):
        return f"sz{c6}"
    if c6.startswith(("920", "83", "87", "43")):
        return f"bj{c6}"
    return f"sz{c6}"


def fetch_tencent_batch(codes_prefixed: list[str]) -> list[dict]:
    out = []
    for i in range(0, len(codes_prefixed), 70):
        chunk = codes_prefixed[i:i + 70]
        url = "http://qt.gtimg.cn/q=" + ",".join(chunk)
        txt = _http_get(url, encoding="gbk")
        for line in txt.strip().split("\n"):
            if "~" not in line:
                continue
            p = line.split("~")
            if len(p) < 46:
                continue
            def _f(v):
                try:
                    return float(v)
                except Exception:
                    return np.nan
            out.append({
                "name": p[1].strip(),
                "c6": p[2].strip().zfill(6),
                "close": _f(p[3]),
                "prev_close": _f(p[4]),
                "open": _f(p[5]),
                "volume": _f(p[6]) * 100.0,
                "time_str": p[30],
                "pct_chg": _f(p[32]),
                "high": _f(p[33]),
                "low": _f(p[34]),
                "amount": _f(p[37]) * 1e4,
                "turnover": _f(p[38]),
                "pe_ttm": _f(p[39]),
                "float_mv_yi": _f(p[44]),
                "total_mv_yi": _f(p[45]),
            })
    return out


def main():
    t0 = time.time()
    print("[STEP1] Fetching Eastmoney full A-share clist...", flush=True)
    df = fetch_eastmoney_all()
    print(f"[STEP1] Eastmoney fetched {len(df)} rows in {time.time()-t0:.1f}s", flush=True)

    # Filter valid A-share stock prefixes
    valid_prefix = ("600", "601", "603", "605", "688", "689", "000", "001", "002", "003", "300", "301", "302", "920", "83", "87", "43")
    df = df[df["c6"].str.startswith(valid_prefix)].copy().reset_index(drop=True)

    # Check against 2026-11-26 a_daily & bj_patch codes in case any code was missed
    a26 = pd.read_parquet(
        "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/cn_hk_price_db/a_daily.parquet",
        columns=["date", "ticker"],
        filters=[("date", ">=", pd.Timestamp("2026-11-20"))],
    )
    b26 = pd.read_parquet(
        "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/data_patches/bj_daily_patch_20260909_20261126.parquet",
        columns=["date", "ticker"],
        filters=[("date", ">=", pd.Timestamp("2026-11-20"))],
    )
    active_c6 = set(a26["ticker"].str.slice(0, 6)).union(set(b26["ticker"].str.slice(0, 6)))
    missing = sorted(active_c6 - set(df["c6"]))
    print(f"[STEP1] Active recent codes={len(active_c6)}, missing from Eastmoney={len(missing)}", flush=True)
    if missing:
        tx_rows = fetch_tencent_batch([_tx_prefix(c) for c in missing])
        if tx_rows:
            tx_df = pd.DataFrame(tx_rows)
            tx_df["amount_yi"] = tx_df["amount"] / 1e8
            tx_df["float_mv"] = tx_df["float_mv_yi"] * 1e8
            tx_df["total_mv"] = tx_df["total_mv_yi"] * 1e8
            tx_df["volume_lot"] = tx_df["volume"] / 100.0
            for col in df.columns:
                if col not in tx_df.columns:
                    tx_df[col] = np.nan
            df = pd.concat([df, tx_df[df.columns]], ignore_index=True).drop_duplicates("c6", keep="first")
            print(f"[STEP1] Backfilled {len(tx_rows)} from Tencent; total={len(df)}", flush=True)

    # Cross-check Tencent on reference stocks & indices
    idx_syms = ["sh000001", "sz399001", "sh000300", "sz399006", "sh000688", "sh000905", "sh000852"]
    ref_syms = ["sh600722", "sh603358", "sh600520", "sz300308", "sz300750"]
    tx_chk = fetch_tencent_batch(idx_syms + ref_syms)
    idx_out = [r for r in tx_chk if r["c6"] in {"000001", "399001", "000300", "399006", "000688", "000905", "000852"} and r["name"] in ("上证指数", "深证成指", "沪深300", "创业板指", "科创50", "中证500", "中证1000")]

    # Compute total market turnover from snapshot (SH + SZ + BJ) vs SH+SZ
    sh_sz = df[~df["c6"].str.startswith(("920", "83", "87", "43"))]
    tot_amt_all_yi = float(df["amount_yi"].fillna(0).sum())
    tot_amt_shsz_yi = float(sh_sz["amount_yi"].fillna(0).sum())
    sh_idx = next((r for r in idx_out if r["name"] == "上证指数"), None)
    sz_idx = next((r for r in idx_out if r["name"] == "深证成指"), None)
    idx_two_mkt_yi = ((sh_idx["amount"] if sh_idx else 0) + (sz_idx["amount"] if sz_idx else 0)) / 1e8

    # Check board & ST flags
    df["date"] = "2026-11-27"
    df["is_bj"] = df["c6"].str.startswith(("920", "83", "87", "43")).astype(np.int8)
    df["is_20cm"] = df["c6"].str.startswith(("300", "301", "688", "689")).astype(np.int8)
    df["is_cyb"] = df["c6"].str.startswith(("300", "301")).astype(np.int8)
    df["is_kcb"] = df["c6"].str.startswith(("688", "689")).astype(np.int8)
    df["is_st"] = df["name"].fillna("").str.contains("ST|退", regex=True).astype(np.int8)
    df["is_tradable"] = ((df["close"] > 0) & (df["open"] > 0) & (df["volume"] > 0)).astype(np.int8)

    # Validate reference 3 stocks
    checks = {}
    for code, exp_px, exp_pct in [("600722", 15.16, 4.77), ("603358", 18.98, 10.03), ("600520", 22.07, 10.02)]:
        sub = df[df["c6"] == code]
        assert len(sub) == 1, f"Missing check code {code}"
        r = sub.iloc[0]
        checks[code] = {
            "name": r["name"], "close": float(r["close"]), "pct_chg": float(r["pct_chg"]),
            "open": float(r["open"]), "amount_yi": round(float(r["amount_yi"]), 2),
            "float_mv_yi": round(float(r["float_mv_yi"]), 2),
            "diff_px": round(abs(float(r["close"]) - exp_px), 4),
            "diff_pct": round(abs(float(r["pct_chg"]) - exp_pct), 4),
        }
        assert checks[code]["diff_px"] < 0.02, f"Mismatch {code}: {checks[code]}"

    snap_path = OUT_DIR / "today_20261127_close_snapshot.parquet"
    df.to_parquet(snap_path, index=False, compression="snappy")

    summary = {
        "date": "2026-11-27",
        "total_stocks": int(len(df)),
        "tradable_stocks": int(df["is_tradable"].sum()),
        "up_stocks": int(((df["is_tradable"] == 1) & (df["pct_chg"] > 0)).sum()),
        "down_stocks": int(((df["is_tradable"] == 1) & (df["pct_chg"] < 0)).sum()),
        "two_market_amt_yi_indices": round(idx_two_mkt_yi, 2),
        "sh_sz_stock_sum_yi": round(tot_amt_shsz_yi, 2),
        "all_stock_sum_yi": round(tot_amt_all_yi, 2),
        "indices": idx_out,
        "reference_checks": checks,
    }
    with open(OUT_DIR / "today_20261127_indices.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[STEP1] Saved {snap_path} ({len(df)} rows)")
    print("[STEP1] Reference checks:", json.dumps(checks, ensure_ascii=False))
    print(f"[STEP1] Two-market amt (indices)={idx_two_mkt_yi:.2f}亿 | SH+SZ sum={tot_amt_shsz_yi:.2f}亿 | All sum={tot_amt_all_yi:.2f}亿")
    for idx in idx_out:
        print(f"  IDX {idx['c6']} {idx['name']}: close={idx['close']} ({idx['pct_chg']:+.2f}%) amt={idx['amount']/1e8:.2f}亿")


if __name__ == "__main__":
    main()
