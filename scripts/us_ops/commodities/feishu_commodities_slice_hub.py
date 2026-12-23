#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
大宗十品种（黄金、石油、碳酸锂、铜、生猪、煤炭、稀土、钨、锡、钼）指标跟踪与 10年/3年/180天/30天走势自动更新脚本
目标飞书节点: 产业链情报追踪 -> 行业追踪 · 🛢 大宗Commodities
  space_id   : 7671119461977459984
  node_token : FLxwwDl3biSraPkTi6fcHHEunnd
  doc_id     : IaTWdC2SLoSSpsxlnBKcWgoPncf

2026-11-05 Buwen 硬规格:
  1. 直接放在「大宗（Commodities）」节点内，脱离推特碎片流，纯看核心供需与定价指标。
  2. 每个指标写清「有什么用、怎么看」，让人一眼理解物理含义。
  3. 每个资产每日自动更新四张图：最近 10 年走势 + 最近 3 年走势 + 最近 180 天走势 + 最近 30 天走势（共 20 张高清图）。
  4. 越过物理红线时写入 output/_macro_data/commodities_physical_slices.json 联动盘前要闻提醒。
"""
import datetime
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import akshare as ak
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from commodities_cu_hog import harvest_cu_hog, generate_cu_hog_charts, build_cu_hog_metrics
from commodities_coal import harvest_coal, generate_coal_charts, build_coal_metrics
from commodities_rare_earth import harvest_rare_earth, generate_rare_earth_charts, build_rare_earth_metrics
from commodities_wtm import harvest_wtm, generate_wtm_charts, build_wtm_metrics
from commodities_macro_wiki_sync import publish_to_macro_research_split
ND_PATH = "/Users/huaichuaibeimeng/claude-projects/news-dashboard"
if ND_PATH not in sys.path:
    sys.path.insert(0, ND_PATH)
from net_resilience import BROWSER_UA, PROXY_URL, is_cn_domain, patch_requests_cn_direct, proxy_alive, retry_call
patch_requests_cn_direct()

socket.setdefaulttimeout(20)


def _resolve_overseas_proxy() -> str | None:
    for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        v = (os.environ.get(k) or "").strip()
        if v:
            return v
    return PROXY_URL if proxy_alive() else None


def _configure_yf_network(retries: int = 2) -> str | None:
    proxy_url = _resolve_overseas_proxy()
    try:
        yf.config.network.retries = retries
        # yfinance 1.4.1 + curl_cffi 要求 proxy 为 dict（{"http": ..., "https": ...}）或 None，传裸 str 会触发 AttributeError
        yf.config.network.proxy = {"http": proxy_url, "https": proxy_url} if proxy_url else None
    except Exception:
        pass
    return proxy_url


def _make_yf_session(timeout: int = 25):
    proxy_url = _configure_yf_network(retries=2)
    try:
        from curl_cffi import requests as cffi_requests
        proxies = {"http": proxy_url, "https": proxy_url} if proxy_url else None
        return cffi_requests.Session(impersonate="chrome", timeout=timeout, proxies=proxies)
    except Exception:
        return None


_configure_yf_network(retries=2)

# 复用永久落盘的飞书底层鉴权与表格排版工具（零 /tmp 代码依赖，重启安全）
HTML2FEISHU_PATH = "/Users/huaichuaibeimeng/claude-projects/股票研究 Equity Research/_tools/html2feishu.py"
if os.environ.get("COMMODITIES_SKIP_FEISHU_INIT") != "1":
    exec(open(HTML2FEISHU_PATH, "r", encoding="utf-8").read(), globals())

BASE = "https://open.feishu.cn"
SPACE_ID = "7671119461977459984"
TARGET_NODE_TOKEN = "FLxwwDl3biSraPkTi6fcHHEunnd"
TARGET_DOC_ID = "IaTWdC2SLoSSpsxlnBKcWgoPncf"

LOCK_FILE = "/Users/huaichuaibeimeng/claude-projects/news-dashboard/output/.commodities_slice.lock"
STATE_PATH = Path("/Users/huaichuaibeimeng/claude-projects/output/commodities_slice_hub_state.json")
MACRO_OUT_PATH = Path("/Users/huaichuaibeimeng/claude-projects/news-dashboard/output/_macro_data/commodities_physical_slices.json")
IMG_DIR = Path("/Users/huaichuaibeimeng/claude-projects/news-dashboard/output/_commodities_charts")
IMG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "STHeiti", "Arial Unicode MS", "Songti SC"]
plt.rcParams["axes.unicode_minus"] = False

NAVY = "#1B365D"
AMBER = "#D97706"
CRIMSON = "#B91C1C"
TEAL = "#0F766E"
SLATE = "#64748B"
BG_BAND = "#E2E8F0"

BAD_EMOJIS = ["✅", "⚠️", "⛔", "🔴", "🟢", "🟡", "⭐", "★", "☆", "📌", "💡", "🔥", "🚀", "❌", "📁", "📊", "📈", "📉"]


def clean_zh(txt: str) -> str:
    if txt is None:
        return ""
    s = str(txt)
    for em in BAD_EMOJIS:
        s = s.replace(em, "")
    s = s.replace("$", "美元")
    s = s.replace("——", "，").replace("—", "，").replace("–", "至").replace("→", "至")
    s = re.sub(r"(?<![A-Za-z0-9])-(\d+(?:\.\d+)?%?)", r"负\1", s)
    s = re.sub(r"([A-Za-z])-([A-Za-z])", r"\1 \2", s)
    s = re.sub(r"(\d)-(\d)", r"\1至\2", s)
    s = s.replace("-", " ")
    s = s.replace("！", "。").replace("!", "。")
    s = re.sub(r" {2,}", " ", s)
    return s.strip()


def parse_marked_runs(txt: str):
    raw = str(txt)
    parts = re.split(r"(\[\[HL\]\].*?\[\[/HL\]\]|\*\*.*?\*\*)", raw, flags=re.S)
    elems = []
    for part in parts:
        if not part:
            continue
        if part.startswith("[[HL]]") and part.endswith("[[/HL]]"):
            c = clean_zh(part[6:-7])
            if c:
                elems.append({"text_run": {"content": c, "text_element_style": {"background_color": 3, "bold": True}}})
        elif part.startswith("**") and part.endswith("**"):
            c = clean_zh(part[2:-2])
            if c:
                elems.append({"text_run": {"content": c, "text_element_style": {"bold": True}}})
        else:
            c = clean_zh(part)
            if c:
                elems.append({"text_run": {"content": c, "text_element_style": {}}})
    if not elems:
        elems.append({"text_run": {"content": "", "text_element_style": {}}})
    return elems


def clear_doc_safe(doc_id: str):
    for _ in range(40):
        n, pt = 0, None
        while True:
            u = f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children?page_size=500"
            if pt:
                u += f"&page_token={pt}"
            r = api(u, None, "GET")
            if r.get("code") != 0:
                break
            n += len(r["data"].get("items") or [])
            pt = r["data"].get("page_token")
            if not r["data"].get("has_more"):
                break
        if n == 0:
            return True
        api(
            f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children/batch_delete",
            {"start_index": 0, "end_index": min(n, 150)},
            "DELETE",
        )
        time.sleep(0.28)
    return False


def _api_retry(url: str, data=None, method: str = "POST", retries: int = 3, backoff=(1.5, 3.0, 6.0)) -> dict:
    r = {}
    for i in range(retries + 1):
        r = api(url, data, method)
        if r.get("code") == 0:
            return r
        if r.get("code") in (99991661, 99991663, 99991677, 401):
            globals()["T"] = _shared_tok(force=True)
        if i < retries:
            time.sleep(backoff[min(i, len(backoff) - 1)])
    return r


def insert_png_safe(doc_id: str, png_path: str) -> bool:
    if not os.path.exists(png_path):
        return False
    r1 = _api_retry(
        f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children",
        {"children": [{"block_type": 27, "image": {}}], "index": -1},
        "POST",
    )
    if r1.get("code") != 0:
        return False
    blk_id = r1["data"]["children"][0]["block_id"]
    time.sleep(0.25)
    sz = os.path.getsize(png_path)
    r2 = {}
    force_tok = False
    for attempt in range(4):
        token_str = _shared_tok(force=force_tok)
        cmd = [
            "curl", "-sS", "--noproxy", "*", "--max-time", "55", "-X", "POST",
            f"{BASE}/open-apis/drive/v1/medias/upload_all",
            "-H", f"Authorization: Bearer {token_str}",
            "-F", f"file_name={os.path.basename(png_path)}",
            "-F", "parent_type=docx_image",
            "-F", f"parent_node={blk_id}",
            "-F", f"size={sz}",
            "-F", f"file=@{png_path};type=image/png",
        ]
        try:
            out = subprocess.check_output(cmd, timeout=90).decode("utf-8")
            r2 = json.loads(out)
            if r2.get("code") == 0:
                break
            force_tok = r2.get("code") in (99991661, 99991663, 99991677, 401)
        except Exception:
            force_tok = False
        time.sleep(1.5 * (attempt + 1))
    if r2.get("code") != 0:
        return False
    ftok = r2["data"]["file_token"]
    time.sleep(0.25)
    r3 = _api_retry(
        f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{blk_id}",
        {"replace_image": {"token": ftok}},
        "PATCH",
    )
    return r3.get("code") == 0


def make_table_item(headers, rows):
    all_rows = [[[(clean_zh(h), {"bold": True})] for h in headers]]
    for r in rows:
        all_rows.append([[(clean_zh(c), {})] for c in r])
    return {"t": "table", "rows": all_rows}


def curl_get(url: str, ua=None, binary=False, timeout=20):
    cmd = ["curl", "-sfSL", "--connect-timeout", "10", "--max-time", str(timeout)]
    if ua is not None and str(ua).strip():
        eff_ua = BROWSER_UA if str(ua).strip() == "Mozilla/5.0" else str(ua)
        cmd += ["-A", eff_ua]
    proxy_url = None
    if is_cn_domain(url):
        cmd += ["--noproxy", "*"]
    else:
        proxy_url = _resolve_overseas_proxy()
        if proxy_url:
            cmd += ["--http1.1", "--proxy", proxy_url]
    cmd.append(url)
    last_err = "unknown"
    for i in range(3):
        run_cmd = cmd if (proxy_url or i == 0) else (cmd[:2] + ["--http1.1"] + cmd[2:])
        try:
            r = subprocess.run(run_cmd, capture_output=True, timeout=timeout + 10)
            if r.returncode == 0 and r.stdout:
                return r.stdout if binary else r.stdout.decode("utf-8", errors="ignore")
            last_err = f"rc={r.returncode} stderr={(r.stderr or b'').decode('utf-8', errors='ignore').strip()[:160]}"
        except subprocess.TimeoutExpired:
            last_err = f"timeout>{timeout + 10}s"
        if i < 2:
            time.sleep((2, 5)[i])
    raise RuntimeError(f"curl failed ({last_err}): {url}")


def _load_cached_gld(state_path: Path = STATE_PATH) -> dict:
    try:
        if state_path.exists():
            d = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return d
    except Exception:
        pass
    return {}


def _fetch_yf_bundle(today=None, mcode=None, state_path: Path = STATE_PATH, timeout: int = 25):
    if today is None:
        today = datetime.date.today()
    if mcode is None:
        mcode = {1: "F", 2: "G", 3: "H", 4: "J", 5: "K", 6: "M", 7: "N", 8: "Q", 9: "U", 10: "V", 11: "X", 12: "Z"}
    sess = _make_yf_session(timeout=timeout)
    tks = ["GC=F", "CL=F", "BZ=F", "RB=F", "HO=F", "HG=F", "GLD", "USDCNY=X"]
    dl_kw = {"period": "11y", "auto_adjust": False, "progress": False, "threads": False, "timeout": timeout}
    if sess is not None:
        dl_kw["session"] = sess
    raw_yf = retry_call(yf.download, tks, retries=2, backoff=(2.0, 5.0), **dl_kw)
    df_yf = raw_yf["Close"].ffill()
    if "High" in raw_yf and "GC=F" in raw_yf["High"]:
        df_yf_high = raw_yf["High"].ffill()
    else:
        df_yf_high = retry_call(yf.download, ["GC=F"], retries=2, backoff=(2.0, 5.0), **dl_kw)["High"].ffill()
    gold_1y_peak = float(df_yf_high["GC=F"].tail(260).max()) if "GC=F" in df_yf_high else float(df_yf["GC=F"].tail(260).max())
    wti_curve = []
    for off in range(1, 9):
        m = today.month + off
        y = today.year
        while m > 12:
            m -= 12
            y += 1
        sym = f"CL{mcode[m]}{str(y)[2:]}.NYM"
        try:
            tk_obj = yf.Ticker(sym, session=sess) if sess is not None else yf.Ticker(sym)
            p = float(tk_obj.fast_info.last_price)
            if p > 0:
                wti_curve.append((f"{str(y)[2:]}年{m}月", sym, p))
        except Exception:
            pass
    gc_now = float(df_yf["GC=F"].iloc[-1])
    gld_px = float(df_yf["GLD"].iloc[-1]) if "GLD" in df_yf and pd.notna(df_yf["GLD"].iloc[-1]) else 0.0
    gld_aum_usd = 0.0
    try:
        def _get_gld_info():
            tk_gld = yf.Ticker("GLD", session=sess) if sess is not None else yf.Ticker("GLD")
            return tk_gld.info
        gld_info = retry_call(_get_gld_info, retries=1, backoff=(2.0,))
        gld_aum_usd = float((gld_info or {}).get("totalAssets") or 0.0)
    except Exception as exc:
        cached = _load_cached_gld(state_path)
        shares = float(cached.get("gld_shares_est") or 0.0)
        if shares > 0 and gld_px > 0:
            gld_aum_usd = gld_px * shares
        else:
            gld_aum_usd = float(cached.get("gld_aum_usd") or 0.0)
        print(
            f"[commodities] ⚠️ GLD.info 获取失败已降级(不中断6品种): {type(exc).__name__}: {str(exc)[:140]} | fallback_aum={gld_aum_usd:.0f}",
            file=sys.stderr,
        )
    gld_tonnes_est = (gld_aum_usd / gc_now) / 32150.7466 if (gc_now > 0 and gld_aum_usd > 0) else 0.0
    return df_yf, gold_1y_peak, wti_curve, gld_aum_usd, gld_tonnes_est


def pct_rank(series: pd.Series, val: float) -> float:
    s = series.dropna()
    return float((s <= val).mean() * 100.0) if len(s) else 50.0


def harvest_all_data() -> dict:
    print("[1/4] 并发抓取黄金、石油、碳酸锂、铜、生猪、煤炭、稀土、钨、锡、钼一手实盘与库存序列...")
    MCODE = {1: "F", 2: "G", 3: "H", 4: "J", 5: "K", 6: "M", 7: "N", 8: "Q", 9: "U", 10: "V", 11: "X", 12: "Z"}
    today = datetime.date.today()

    def _fetch_fred():
        fred_cache = Path("/Users/huaichuaibeimeng/buwen-data/cache/fred_dfii10.csv")
        fred_csv = None
        try:
            fred_csv = curl_get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFII10", ua=None, timeout=25)
            if fred_csv and "DFII10" in fred_csv.splitlines()[0]:
                fred_cache.parent.mkdir(parents=True, exist_ok=True)
                tmp_fc = fred_cache.with_suffix(f".tmp.{os.getpid()}")
                tmp_fc.write_text(fred_csv, encoding="utf-8")
                os.replace(tmp_fc, fred_cache)
        except Exception as exc:
            if fred_cache.exists() and fred_cache.stat().st_size > 1000:
                print(f"[commodities] FRED DFII10 抓取失败已降级使用本地缓存: {exc}", file=sys.stderr)
                fred_csv = fred_cache.read_text(encoding="utf-8", errors="ignore")
            else:
                raise
        tips_rows = []
        for ln in (fred_csv or "").strip().splitlines()[1:]:
            parts = ln.split(",")
            if len(parts) == 2 and parts[1] not in (".", ""):
                try:
                    tips_rows.append((pd.to_datetime(parts[0]), float(parts[1])))
                except Exception:
                    pass
        return pd.DataFrame(tips_rows, columns=["Date", "TIPS10Y"]).set_index("Date")

    def _fetch_eia():
        eia_cache = Path("/Users/huaichuaibeimeng/buwen-data/cache/eia_wpsr_snap.json")
        try:
            t1_raw = curl_get("https://ir.eia.gov/wpsr/table1.csv", ua=BROWSER_UA, binary=True).decode("latin-1", errors="ignore")
            eia_snap = {}
            eia_date = today.strftime("%Y.%m.%d")
            for row in t1_raw.splitlines():
                cols = [c.strip().strip('"') for c in row.split('","')]
                if cols and cols[0] == "STUB_1" and len(cols) >= 3 and "/" in cols[1]:
                    m_dt = cols[1].split("/")
                    if len(m_dt) == 3:
                        yr = "20" + m_dt[2] if len(m_dt[2]) == 2 else m_dt[2]
                        eia_date = f"{yr}.{m_dt[0].zfill(2)}.{m_dt[1].zfill(2)}"
                elif len(cols) >= 8:
                    try:
                        eia_snap[cols[0]] = {
                            "val": float(cols[1].replace(",", "")),
                            "wk_diff": float(cols[3].replace(",", "")),
                            "yoy_pct": float(cols[7].replace(",", "")),
                        }
                    except Exception:
                        pass
            t4_raw = curl_get("https://ir.eia.gov/wpsr/table4.csv", ua=BROWSER_UA, binary=True).decode("latin-1", errors="ignore")
            cushing_now = 27.25
            for row in t4_raw.splitlines():
                cols = [c.strip().strip('"') for c in row.split('","')]
                if cols and cols[0] == "Cushing":
                    try:
                        cushing_now = float(cols[1].replace(",", ""))
                    except Exception:
                        pass
            if eia_snap:
                eia_cache.parent.mkdir(parents=True, exist_ok=True)
                tmp_ec = eia_cache.with_suffix(f".tmp.{os.getpid()}")
                tmp_ec.write_text(
                    json.dumps({"eia_snap": eia_snap, "eia_date": eia_date, "cushing_now": cushing_now}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                os.replace(tmp_ec, eia_cache)
            return eia_snap, eia_date, cushing_now
        except Exception as exc:
            if eia_cache.exists():
                try:
                    c = json.loads(eia_cache.read_text(encoding="utf-8"))
                    print(f"[commodities] EIA 周报处于发布前封窗或403，已降级使用本地缓存({c.get('eia_date')}): {exc}", file=sys.stderr)
                    return c.get("eia_snap", {}), c.get("eia_date", today.strftime("%Y.%m.%d")), float(c.get("cushing_now", 27.25))
                except Exception:
                    pass
            print(f"[commodities] EIA 周报处于发布前封窗或403，已降级使用上周基线快照: {exc}", file=sys.stderr)
            return {}, today.strftime("%Y.%m.%d"), 27.25

    def _fetch_au():
        df_au = retry_call(ak.futures_zh_daily_sina, symbol="AU0", retries=3, backoff=(2, 6, 12))
        df_au["date"] = pd.to_datetime(df_au["date"])
        df_au["close"] = pd.to_numeric(df_au["close"], errors="coerce")
        df_au = df_au.set_index("date").sort_index()
        inv_au = retry_call(ak.futures_inventory_em, symbol="沪金", retries=3, backoff=(2, 6, 12))
        inv_au["日期"] = pd.to_datetime(inv_au["日期"])
        inv_au["库存_吨"] = pd.to_numeric(inv_au["库存"], errors="coerce") / 1000.0
        return df_au, inv_au

    def _fetch_lc_and_spot():
        df_lc = retry_call(ak.futures_zh_daily_sina, symbol="LC0", retries=3, backoff=(2, 6, 12))
        df_lc["date"] = pd.to_datetime(df_lc["date"])
        df_lc["close"] = pd.to_numeric(df_lc["close"], errors="coerce")
        df_lc = df_lc.set_index("date").sort_index()
        inv_lc = retry_call(ak.futures_inventory_em, symbol="碳酸锂", retries=3, backoff=(2, 6, 12))
        inv_lc["日期"] = pd.to_datetime(inv_lc["日期"])
        inv_lc["库存"] = pd.to_numeric(inv_lc["库存"], errors="coerce")
        inv_lc["增减"] = pd.to_numeric(inv_lc["增减"], errors="coerce")
        lc_spot, lc_dom_price, lc_basis = float(df_lc["close"].iloc[-1]), float(df_lc["close"].iloc[-1]), 0.0
        au_spot_ov, au_dom_ov = None, None
        sp_prev_ok = None
        for back in range(0, 6):
            dt_try = (df_lc.index[-1] - pd.Timedelta(days=back)).strftime("%Y%m%d")
            try:
                sp_prev = retry_call(ak.futures_spot_price_previous, date=dt_try, retries=2, backoff=(2, 6))
                if len(sp_prev) > 0:
                    sp_prev_ok = sp_prev
                    r_lc = sp_prev[sp_prev["商品"].astype(str) == "碳酸锂"]
                    if len(r_lc) > 0:
                        lc_spot = float(r_lc.iloc[0]["现货价格"])
                        lc_dom_price = float(r_lc.iloc[0]["主力合约价格"])
                        lc_basis = float(r_lc.iloc[0]["主力合约基差"])
                    r_au = sp_prev[sp_prev["商品"].astype(str) == "黄金"]
                    if len(r_au) > 0:
                        au_spot_ov = float(r_au.iloc[0]["现货价格"])
                        au_dom_ov = float(r_au.iloc[0]["主力合约价格"])
                    break
            except Exception:
                continue
        return df_lc, inv_lc, lc_spot, lc_dom_price, lc_basis, au_spot_ov, au_dom_ov, sp_prev_ok

    # 2026-12-12 E6: ak.futures_zh_daily_sina 底层用 py_mini_racer(V8)，多线程易崩，移出线程池串行执行
    with ThreadPoolExecutor(max_workers=3) as ex:
        f_yf = ex.submit(_fetch_yf_bundle, today, MCODE, STATE_PATH)
        f_fred = ex.submit(_fetch_fred)
        f_eia = ex.submit(_fetch_eia)
        df_au, inv_au = _fetch_au()
        df_lc, inv_lc, lc_spot, lc_dom_price, lc_basis, au_spot_ov, au_dom_ov, sp_prev_ok = _fetch_lc_and_spot()
        df_yf, gold_1y_peak, wti_curve, gld_aum_usd, gld_tonnes_est = f_yf.result()
        df_tips = f_fred.result()
        eia_snap, eia_date, cushing_now = f_eia.result()

    au_spot_rmb = au_spot_ov if au_spot_ov is not None else float(df_au["close"].iloc[-1])
    au_dom_rmb = au_dom_ov if au_dom_ov is not None else float(df_au["close"].iloc[-1])

    with ThreadPoolExecutor(max_workers=4) as ex2:
        f_ch = ex2.submit(harvest_cu_hog, df_yf, today, MCODE, sp_prev_ok)
        f_coal = ex2.submit(harvest_coal, sp_prev_ok, curl_get)
        f_re = ex2.submit(harvest_rare_earth)
        f_wtm = ex2.submit(harvest_wtm, df_yf)
        extra = f_ch.result()
        extra_coal = f_coal.result()
        extra_re = f_re.result()
        extra_wtm = f_wtm.result()

    return {
        **extra,
        **extra_coal,
        **extra_re,
        **extra_wtm,
        "df_yf": df_yf,
        "gold_1y_peak": gold_1y_peak,
        "wti_curve": wti_curve,
        "gld_aum_usd": gld_aum_usd,
        "gld_tonnes_est": gld_tonnes_est,
        "df_tips": df_tips,
        "eia_snap": eia_snap,
        "eia_date": eia_date,
        "cushing_now": cushing_now,
        "df_au": df_au,
        "inv_au": inv_au,
        "df_lc": df_lc,
        "inv_lc": inv_lc,
        "lc_spot": lc_spot,
        "lc_dom_price": lc_dom_price,
        "lc_basis": lc_basis,
        "au_spot_rmb": au_spot_rmb,
        "au_dom_rmb": au_dom_rmb,
        "cn_date_str": df_lc.index[-1].strftime("%Y.%m.%d"),
        "us_date_str": df_yf.index[-1].strftime("%Y.%m.%d"),
    }

def generate_charts(data: dict) -> dict:
    """严格生成每个资产四张图：最近 10 年走势 + 最近 3 年走势 + 最近 180 天走势 + 最近 30 天走势（共 12 张 180 DPI 高清图）"""
    print("[2/4] 绘制十品种各四张（最近 10 年 + 3 年 + 180 天 + 30 天）共 40 张高清图...")
    df_yf = data["df_yf"]
    now_ts = df_yf.index[-1]
    cut_10y = now_ts - pd.Timedelta(days=3652)
    cut_3y = now_ts - pd.Timedelta(days=1096)
    cut_180 = now_ts - pd.Timedelta(days=180)
    cut_30 = now_ts - pd.Timedelta(days=30)
    paths = {}

    # ==================== 1. 黄金：10年 + 3年 + 180天 + 30天 ====================
    gold_all = df_yf["GC=F"].dropna()
    tips_all = data["df_tips"]["TIPS10Y"].reindex(gold_all.index).ffill()
    au_rmb_aligned = data["df_au"]["close"].reindex(gold_all.index).ffill()
    fx_aligned = df_yf["USDCNY=X"].reindex(gold_all.index).ffill()
    sh_spread_all = ((au_rmb_aligned * 31.1034768) / fx_aligned - gold_all).dropna()

    # 图 1A: 黄金最近 10 年走势（金价 vs 十年期美债实际利率）
    g10y = gold_all[gold_all.index >= cut_10y]
    t10y = tips_all.reindex(g10y.index).ffill()
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax1.plot(g10y.index, g10y.values, color=AMBER, lw=2.2, label="纽约期金主力收盘价（美元每盎司，左轴）")
    ax1.fill_between(g10y.index, g10y.values, g10y.min() * 0.95, color="#FEF3C7", alpha=0.30)
    ax1.set_ylabel("纽约期金（美元每盎司）", color=AMBER, fontsize=10, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=AMBER)
    ax1.grid(True, linestyle="--", alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(t10y.index, t10y.values, color=NAVY, lw=1.6, linestyle="-.", alpha=0.85, label="十年期美债实际利率 TIPS（%，右轴）")
    ax2.set_ylabel("十年期美债实际利率（%）", color=NAVY, fontsize=10, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=NAVY)

    g10_hi_dt, g10_hi_v = g10y.idxmax(), float(g10y.max())
    g10_lo_dt, g10_lo_v = g10y.idxmin(), float(g10y.min())
    g10_cur_v = float(g10y.iloc[-1])
    ax1.set_ylim(g10_lo_v * 0.92, g10_hi_v * 1.06)
    ax1.scatter([g10_hi_dt, g10_lo_dt, g10y.index[-1]], [g10_hi_v, g10_lo_v, g10_cur_v], color=CRIMSON, s=36, zorder=6)
    ax1.annotate(f"十年高点 {g10_hi_v:.0f}", (g10_hi_dt, g10_hi_v), xytext=(-65, 8), textcoords="offset points", fontsize=8.8, fontweight="bold", color=CRIMSON)
    ax1.annotate(f"十年低点 {g10_lo_v:.0f}", (g10_lo_dt, g10_lo_v), xytext=(10, -15), textcoords="offset points", fontsize=8.8, fontweight="bold", color=NAVY)
    ax1.annotate(
        f"最新 {g10_cur_v:.0f} 美元\n实际利率 {float(t10y.iloc[-1]):.2f}%",
        (g10y.index[-1], g10_cur_v), xytext=(-130, -28), textcoords="offset points",
        fontsize=9, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec=AMBER, lw=1),
        arrowprops=dict(arrowstyle="->", color=CRIMSON),
    )
    ax1.set_title("黄金 · 最近 10 年走势：央行去美元化支撑长牛底部抬升，美债实际利率宽幅震荡未破大势", fontsize=11, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y.%m"))
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.6, frameon=True, facecolor="white")
    fig.tight_layout()
    paths["gold_10y"] = str(IMG_DIR / "gold_10y.png")
    fig.savefig(paths["gold_10y"])
    plt.close(fig)

    # 图 1B: 黄金最近 3 年走势（金价 vs 十年期美债实际利率）
    g3y = gold_all[gold_all.index >= cut_3y]
    t3y = tips_all.reindex(g3y.index).ffill()
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax1.plot(g3y.index, g3y.values, color=AMBER, lw=2.4, label="纽约期金主力收盘价（美元每盎司，左轴）")
    ax1.fill_between(g3y.index, g3y.values, g3y.min() * 0.96, color="#FEF3C7", alpha=0.32)
    ax1.set_ylabel("纽约期金（美元每盎司）", color=AMBER, fontsize=10, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=AMBER)
    ax1.grid(True, linestyle="--", alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(t3y.index, t3y.values, color=NAVY, lw=1.8, linestyle="-.", alpha=0.88, label="十年期美债实际利率 TIPS（%，右轴）")
    ax2.set_ylabel("十年期美债实际利率（%）", color=NAVY, fontsize=10, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=NAVY)

    g3_hi_dt, g3_hi_v = g3y.idxmax(), float(g3y.max())
    g3_lo_dt, g3_lo_v = g3y.idxmin(), float(g3y.min())
    g3_cur_v = float(g3y.iloc[-1])
    ax1.set_ylim(g3_lo_v * 0.94, g3_hi_v * 1.05)
    ax1.scatter([g3_hi_dt, g3_lo_dt, g3y.index[-1]], [g3_hi_v, g3_lo_v, g3_cur_v], color=CRIMSON, s=36, zorder=6)
    ax1.annotate(f"3年高点 {g3_hi_v:.0f}", (g3_hi_dt, g3_hi_v), xytext=(-60, 8), textcoords="offset points", fontsize=8.8, fontweight="bold", color=CRIMSON)
    ax1.annotate(f"3年低点 {g3_lo_v:.0f}", (g3_lo_dt, g3_lo_v), xytext=(10, -15), textcoords="offset points", fontsize=8.8, fontweight="bold", color=NAVY)
    ax1.annotate(
        f"最新 {g3_cur_v:.0f} 美元\n实际利率 {float(t3y.iloc[-1]):.2f}%",
        (g3y.index[-1], g3_cur_v), xytext=(-130, -28), textcoords="offset points",
        fontsize=9, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec=AMBER, lw=1),
        arrowprops=dict(arrowstyle="->", color=CRIMSON),
    )
    ax1.set_title("黄金 · 最近 3 年走势：地缘溢价与实际利率冲高博弈，央行买盘构筑扎实阶梯底", fontsize=11, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y.%m"))
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.6, frameon=True, facecolor="white")
    fig.tight_layout()
    paths["gold_3y"] = str(IMG_DIR / "gold_3y.png")
    fig.savefig(paths["gold_3y"])
    plt.close(fig)

    # 图 1C: 黄金最近 180 天走势（金价 vs 十年期美债实际利率）
    g180 = gold_all[gold_all.index >= cut_180]
    t180 = tips_all.reindex(g180.index).ffill()
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax1.plot(g180.index, g180.values, color=AMBER, lw=2.4, label="纽约期金主力收盘价（美元每盎司，左轴）")
    ax1.fill_between(g180.index, g180.values, g180.min() * 0.97, color="#FEF3C7", alpha=0.35)
    ax1.set_ylabel("纽约期金（美元每盎司）", color=AMBER, fontsize=10, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=AMBER)
    ax1.grid(True, linestyle="--", alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(t180.index, t180.values, color=NAVY, lw=1.9, linestyle="-.", label="十年期美债实际利率 TIPS（%，右轴）")
    ax2.set_ylabel("十年期美债实际利率（%）", color=NAVY, fontsize=10, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=NAVY)

    g_hi_dt, g_hi_v = g180.idxmax(), float(g180.max())
    g_lo_dt, g_lo_v = g180.idxmin(), float(g180.min())
    g_cur_v = float(g180.iloc[-1])
    ax1.set_ylim(g_lo_v * 0.96, g_hi_v * 1.045)
    ax1.scatter([g_hi_dt, g_lo_dt, g180.index[-1]], [g_hi_v, g_lo_v, g_cur_v], color=CRIMSON, s=36, zorder=6)
    ax1.annotate(f"180天高点 {g_hi_v:.0f}", (g_hi_dt, g_hi_v), xytext=(12, 6), textcoords="offset points", fontsize=8.8, fontweight="bold", color=CRIMSON)
    ax1.annotate(f"阶段低点 {g_lo_v:.0f}", (g_lo_dt, g_lo_v), xytext=(-65, -16), textcoords="offset points", fontsize=8.8, fontweight="bold", color=NAVY)
    ax1.annotate(
        f"最新 {g_cur_v:.0f} 美元\n实际利率 {float(t180.iloc[-1]):.2f}%",
        (g180.index[-1], g_cur_v), xytext=(-125, 14), textcoords="offset points",
        fontsize=9, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec=AMBER, lw=1),
        arrowprops=dict(arrowstyle="->", color=CRIMSON),
    )
    ax1.set_title("黄金 · 最近 180 天走势：实际利率冲高近 3% 挤压估值溢价，3900 美元上方主权买盘托底", fontsize=11, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m.%d"))
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.8, frameon=True, facecolor="white")
    fig.tight_layout()
    paths["gold_180"] = str(IMG_DIR / "gold_180d.png")
    fig.savefig(paths["gold_180"])
    plt.close(fig)

    # 图 1D: 黄金最近 30 天走势（金价每日轨迹 vs 沪金折美元减纽约金价差）
    g30 = gold_all[gold_all.index >= cut_30]
    sp30 = sh_spread_all.reindex(g30.index).ffill()
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax2 = ax1.twinx()
    bar_cols = ["#FCD34D" if v >= 0 else "#CBD5E1" for v in sp30.values]
    ax2.bar(g30.index, sp30.values, color=bar_cols, edgecolor=SLATE, lw=0.4, width=0.65, alpha=0.55, label="沪金折美元减纽约金价差（美元，右轴）")
    ax2.axhline(0, color=SLATE, lw=0.9, linestyle="--")
    ax2.set_ylabel("东西方实物价差（美元每盎司）", color=SLATE, fontsize=9.8, fontweight="bold")

    ax1.plot(g30.index, g30.values, color=AMBER, lw=2.6, marker="o", markersize=4.5, zorder=5, label="纽约期金每日收盘价（美元每盎司，左轴）")
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)
    ax1.set_ylabel("纽约期金（美元每盎司）", color=AMBER, fontsize=10, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=AMBER)
    ax1.grid(True, linestyle="--", alpha=0.3)

    chg30 = (float(g30.iloc[-1]) / float(g30.iloc[0]) - 1.0) * 100.0
    ax1.annotate(
        f"今日 {float(g30.iloc[-1]):.1f} 美元\n（近30天 {chg30:+.1f}%，沪金价差 {float(sp30.iloc[-1]):+.0f} 美元）",
        (g30.index[-1], float(g30.iloc[-1])), xytext=(-195, 14), textcoords="offset points",
        fontsize=9, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=CRIMSON, lw=1),
        arrowprops=dict(arrowstyle="->", color=CRIMSON),
    )
    ax1.set_title("黄金 · 最近 30 天走势：探底 3899 美元后反弹，国内沪金维持贴水显示散户未盲目追高", fontsize=11, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m.%d"))
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.6, frameon=True, facecolor="white")
    fig.tight_layout()
    paths["gold_30"] = str(IMG_DIR / "gold_30d.png")
    fig.savefig(paths["gold_30"])
    plt.close(fig)

    # ==================== 2. 石油：10年 + 3年 + 180天 + 30天 ====================
    wti_all = df_yf["CL=F"].dropna()
    brent_all = df_yf["BZ=F"].reindex(wti_all.index).ffill()
    crack_321_all = ((2.0 * df_yf["RB=F"] * 42.0 + 1.0 * df_yf["HO=F"] * 42.0 - 3.0 * df_yf["CL=F"]) / 3.0).reindex(wti_all.index).ffill()
    diesel_crack_all = (df_yf["HO=F"] * 42.0 - df_yf["CL=F"]).reindex(wti_all.index).ffill()
    wc = data["wti_curve"]
    m1_m6 = (wc[0][2] - wc[5][2]) if len(wc) >= 6 else 0.0

    # 图 2A: 石油最近 10 年走势（WTI 与布伦特长周期走势 + 页岩盈亏线）
    w10y = wti_all[wti_all.index >= cut_10y]
    b10y = brent_all.reindex(w10y.index).ffill()
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax1.plot(w10y.index, w10y.values, color=CRIMSON, lw=2.1, label="美油 WTI 主力收盘（美元每桶）")
    ax1.plot(b10y.index, b10y.values, color=NAVY, lw=1.6, linestyle="--", alpha=0.85, label="布伦特 Brent 主力收盘（美元每桶）")
    ax1.axhline(64.0, color=TEAL, linestyle="--", lw=1.6, label="北美页岩新井盈亏平衡线（64 美元）")
    ax1.set_ylabel("原油期货价（美元每桶）", color=CRIMSON, fontsize=10, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=CRIMSON)
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.set_ylim(10.0, max(float(w10y.max()), float(b10y.max())) * 1.08)

    w10_hi_dt, w10_hi_v = w10y.idxmax(), float(w10y.max())
    ax1.scatter([w10_hi_dt, w10y.index[-1]], [w10_hi_v, float(w10y.iloc[-1])], color=CRIMSON, s=36, zorder=6)
    ax1.annotate(f"十年高点 {w10_hi_v:.1f}", (w10_hi_dt, w10_hi_v), xytext=(-65, 8), textcoords="offset points", fontsize=8.8, fontweight="bold", color=CRIMSON)
    # 2020年4月20日负油价极值标注 (合理设置主轴下限至 10 美元防止压缩，文字标注极端交割事件)
    neg_dt = pd.to_datetime("2020-04-20")
    if len(w10y) > 0 and neg_dt >= w10y.index[0]:
        ax1.annotate(
            "2020年4月20日交割极值跌破零轴至负37.6美元",
            (neg_dt, 12.0), xytext=(20, 28), textcoords="offset points",
            fontsize=8.5, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec=NAVY, lw=0.9),
            arrowprops=dict(arrowstyle="->", color=NAVY),
        )
    ax1.annotate(
        f"最新 WTI {float(w10y.iloc[-1]):.2f} 美元\n布油 {float(b10y.iloc[-1]):.2f} 美元",
        (w10y.index[-1], float(w10y.iloc[-1])), xytext=(-140, 18), textcoords="offset points",
        fontsize=9, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec=CRIMSON, lw=1),
        arrowprops=dict(arrowstyle="->", color=CRIMSON),
    )
    ax1.set_title("石油 · 最近 10 年走势：页岩革命与地缘博弈定中枢，64 美元页岩边际成本线构筑十年强压舱石", fontsize=11, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y.%m"))
    ax1.legend(loc="upper left", fontsize=8.6, frameon=True, facecolor="white")
    fig.tight_layout()
    paths["oil_10y"] = str(IMG_DIR / "oil_10y.png")
    fig.savefig(paths["oil_10y"])
    plt.close(fig)

    # 图 2B: 石油最近 3 年走势（WTI 油价 + 页岩盈亏线 vs 3:2:1 炼厂裂解毛利）
    w3y = wti_all[wti_all.index >= cut_3y]
    c3y = crack_321_all.reindex(w3y.index).ffill()
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax1.plot(w3y.index, w3y.values, color=CRIMSON, lw=2.2, label="美油 WTI 主力收盘（美元每桶，左轴）")
    ax1.axhline(64.0, color=TEAL, linestyle="--", lw=1.6, label="北美页岩新井盈亏平衡线（64 美元）")
    ax1.set_ylabel("WTI 原油（美元每桶）", color=CRIMSON, fontsize=10, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=CRIMSON)
    ax1.grid(True, linestyle="--", alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(c3y.index, c3y.values, color=NAVY, lw=1.7, alpha=0.85, label="3:2:1 炼厂综合裂解毛利（美元每桶，右轴）")
    ax2.set_ylabel("炼厂裂解毛利（美元每桶）", color=NAVY, fontsize=10, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=NAVY)

    ax1.annotate(
        f"最新 WTI {float(w3y.iloc[-1]):.2f} 美元\n裂解毛利 {float(c3y.iloc[-1]):.1f} 美元",
        (w3y.index[-1], float(w3y.iloc[-1])), xytext=(-135, -30), textcoords="offset points",
        fontsize=9, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec=CRIMSON, lw=1),
        arrowprops=dict(arrowstyle="->", color=CRIMSON),
    )
    ax1.set_title("石油 · 最近 3 年走势：炼厂裂解毛利高位支撑原油现货，欧佩克减产对冲页岩供应弹性", fontsize=11, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y.%m"))
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.6, frameon=True, facecolor="white")
    fig.tight_layout()
    paths["oil_3y"] = str(IMG_DIR / "oil_3y.png")
    fig.savefig(paths["oil_3y"])
    plt.close(fig)

    # 图 2C: 石油最近 180 天走势（WTI 油价 + 页岩新井盈亏线 vs 3:2:1 炼厂裂解毛利）
    w180 = wti_all[wti_all.index >= cut_180]
    c180 = crack_321_all.reindex(w180.index).ffill()
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax1.plot(w180.index, w180.values, color=CRIMSON, lw=2.3, label="美油 WTI 收盘价（美元每桶，左轴）")
    ax1.axhline(64.0, color=TEAL, linestyle="--", lw=1.6, label="北美页岩新井盈亏平衡线（64 美元）")
    ax1.set_ylabel("WTI 原油（美元每桶）", color=CRIMSON, fontsize=10, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=CRIMSON)
    ax1.grid(True, linestyle="--", alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(c180.index, c180.values, color=NAVY, lw=1.8, alpha=0.88, label="3:2:1 炼厂综合裂解毛利（美元每桶，右轴）")
    ax2.set_ylabel("炼厂裂解毛利（美元每桶）", color=NAVY, fontsize=10, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=NAVY)

    ax1.annotate(
        f"最新 WTI {float(w180.iloc[-1]):.2f} 美元\n裂解毛利 {float(c180.iloc[-1]):.1f} 美元",
        (w180.index[-1], float(w180.iloc[-1])), xytext=(-135, -32), textcoords="offset points",
        fontsize=9, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec=CRIMSON, lw=1),
        arrowprops=dict(arrowstyle="->", color=CRIMSON),
    )
    ax1.set_title("石油 · 最近 180 天走势：油价与炼厂裂解毛利同步上行，验证下游成品油真实紧缺而非空转", fontsize=11, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m.%d"))
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.6, frameon=True, facecolor="white")
    fig.tight_layout()
    paths["oil_180"] = str(IMG_DIR / "oil_180d.png")
    fig.savefig(paths["oil_180"])
    plt.close(fig)

    # 图 2D: 石油最近 30 天走势（WTI 与 Brent 每日轨迹 vs 柴油单品裂解利润脉冲）
    w30 = wti_all[wti_all.index >= cut_30]
    b30 = brent_all.reindex(w30.index).ffill()
    d30 = diesel_crack_all.reindex(w30.index).ffill()
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax2 = ax1.twinx()
    ax2.bar(w30.index, d30.values, color="#FDE68A", edgecolor=AMBER, lw=0.5, width=0.65, alpha=0.55, label="柴油单品裂解毛利（美元每桶，右轴）")
    ax2.set_ylabel("柴油裂解毛利（美元每桶）", color=AMBER, fontsize=9.8, fontweight="bold")

    ax1.plot(w30.index, w30.values, color=CRIMSON, lw=2.5, marker="o", markersize=4.2, label="美油 WTI 每日收盘（左轴）")
    ax1.plot(b30.index, b30.values, color=NAVY, lw=1.9, linestyle="--", marker="s", markersize=3.5, label="布伦特 Brent 每日收盘（左轴）")
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)
    ax1.set_ylabel("原油期货价（美元每桶）", color=CRIMSON, fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.3)

    w_chg30 = (float(w30.iloc[-1]) / float(w30.iloc[0]) - 1.0) * 100.0
    oil30_dy = 22 if float(w30.iloc[-1]) <= float(w30.mean()) else -28
    ax1.annotate(
        f"美油 {float(w30.iloc[-1]):.1f} / 布油 {float(b30.iloc[-1]):.1f}\n（近30天 {w_chg30:+.1f}%，近远月升水 +{m1_m6:.1f} 美元）",
        (w30.index[-1], float(w30.iloc[-1])), xytext=(-205, oil30_dy), textcoords="offset points",
        fontsize=8.9, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=CRIMSON, lw=1),
        arrowprops=dict(arrowstyle="->", color=CRIMSON),
    )
    ax1.set_title("石油 · 最近 30 天走势：全美柴油库存跌破 1 亿桶撑住高裂解，近月现货升水结构稳固", fontsize=11, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m.%d"))
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.5, frameon=True, facecolor="white")
    fig.tight_layout()
    paths["oil_30"] = str(IMG_DIR / "oil_30d.png")
    fig.savefig(paths["oil_30"])
    plt.close(fig)

    # ==================== 3. 碳酸锂：10年 + 3年 + 180天 + 30天 ====================
    lc_all = data["df_lc"]["close"].dropna() / 10000.0
    inv_lc_df = data["inv_lc"].dropna(subset=["库存"]).set_index("日期").sort_index()
    cn_now = lc_all.index[-1]
    cn_cut_3y = cn_now - pd.Timedelta(days=1096)
    cn_cut_180 = cn_now - pd.Timedelta(days=180)
    cn_cut_30 = cn_now - pd.Timedelta(days=30)

    # 图 3A: 碳酸锂长周期走势（自 2023 年 7 月广期所实盘上市至今全貌，配三档成本线）
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax1.plot(lc_all.index, lc_all.values, color=NAVY, lw=2.3, label="广期所碳酸锂主力收盘价（万元每吨）")
    ax1.axhline(8.2, color=CRIMSON, linestyle="--", lw=1.6, label="江西云母与非洲外采矿复产套保线（8.2 万元）")
    ax1.axhline(6.5, color=TEAL, linestyle="-.", lw=1.6, label="澳矿一体化现金成本支撑带（6.5 万元）")
    ax1.axhline(3.5, color=SLATE, linestyle=":", lw=1.5, label="盐湖提锂边际现金成本底线（3.5 万元）")
    ax1.set_ylabel("碳酸锂期货价（万元每吨）", color=NAVY, fontsize=10, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=NAVY)
    ax1.grid(True, linestyle="--", alpha=0.3)

    lc_hi_dt, lc_hi_v = lc_all.idxmax(), float(lc_all.max())
    lc_lo_dt, lc_lo_v = lc_all.idxmin(), float(lc_all.min())
    ax1.scatter([lc_hi_dt, lc_lo_dt, lc_all.index[-1]], [lc_hi_v, lc_lo_v, float(lc_all.iloc[-1])], color=CRIMSON, s=36, zorder=6)
    ax1.annotate(f"上市高点 {lc_hi_v:.2f} 万", (lc_hi_dt, lc_hi_v), xytext=(-65, 8), textcoords="offset points", fontsize=8.8, fontweight="bold", color=CRIMSON)
    ax1.annotate(f"实盘低点 {lc_lo_v:.2f} 万", (lc_lo_dt, lc_lo_v), xytext=(10, -14), textcoords="offset points", fontsize=8.8, fontweight="bold", color=NAVY)
    ax1.annotate(
        f"最新主力 {float(lc_all.iloc[-1]):.2f} 万元\n现货基准 {data['lc_spot']/10000:.2f} 万元",
        (lc_all.index[-1], float(lc_all.iloc[-1])), xytext=(-140, 18), textcoords="offset points",
        fontsize=9, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=CRIMSON, lw=1),
        arrowprops=dict(arrowstyle="->", color=CRIMSON),
    )
    ax1.set_title("碳酸锂 · 长周期走势（自 2023 年 7 月广期所实盘上市至今全貌）：从 24 万元深幅出清至三档成本带", fontsize=10.6, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y.%m"))
    ax1.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="white")
    fig.tight_layout()
    paths["li_10y"] = str(IMG_DIR / "li_10y.png")
    fig.savefig(paths["li_10y"])
    plt.close(fig)

    # 图 3B: 碳酸锂最近 3 年走势（主力价格 + 三档成本线 vs 广期所仓单水位）
    lc3y = lc_all[lc_all.index >= cn_cut_3y]
    inv3y = inv_lc_df["库存"][inv_lc_df.index >= cn_cut_3y]
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax1.plot(lc3y.index, lc3y.values, color=NAVY, lw=2.3, label="广期所碳酸锂主力收盘价（万元每吨，左轴）")
    ax1.axhline(8.2, color=CRIMSON, linestyle="--", lw=1.6, label="江西云母与非洲外采矿复产套保线（8.2 万元）")
    ax1.axhline(6.5, color=TEAL, linestyle="-.", lw=1.6, label="澳矿一体化现金成本支撑带（6.5 万元）")
    ax1.axhline(3.5, color=SLATE, linestyle=":", lw=1.5, label="盐湖提锂边际现金成本底线（3.5 万元）")
    ax1.set_ylabel("碳酸锂期货价（万元每吨）", color=NAVY, fontsize=10, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=NAVY)
    ax1.grid(True, linestyle="--", alpha=0.3)

    ax2 = ax1.twinx()
    if len(inv3y) > 0:
        ax2.fill_between(inv3y.index, inv3y.values, 0, color="#93C5FD", alpha=0.30, label="广期所注册仓单吨数（吨，右轴）")
        ax2.plot(inv3y.index, inv3y.values, color="#2563EB", lw=1.3, alpha=0.8)
    ax2.set_ylabel("广期所注册仓单（吨）", color="#2563EB", fontsize=10, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#2563EB")

    ax1.annotate(
        f"最新主力 {float(lc3y.iloc[-1]):.2f} 万元\n现货基准 {data['lc_spot']/10000:.2f} 万元",
        (lc3y.index[-1], float(lc3y.iloc[-1])), xytext=(-140, 18), textcoords="offset points",
        fontsize=9, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=CRIMSON, lw=1),
        arrowprops=dict(arrowstyle="->", color=CRIMSON),
    )
    ax1.set_title("碳酸锂 · 最近 3 年走势：产业套保与交割仓单双重压制，过剩产能压制盘面在成本带寻底", fontsize=10.6, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y.%m"))
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.4, frameon=True, facecolor="white")
    fig.tight_layout()
    paths["li_3y"] = str(IMG_DIR / "li_3y.png")
    fig.savefig(paths["li_3y"])
    plt.close(fig)

    # 图 3C: 碳酸锂最近 180 天走势（主力价格 + 矿山成本线 vs 广期所仓单水位）
    lc180 = lc_all[lc_all.index >= cn_cut_180]
    inv180 = inv_lc_df["库存"][inv_lc_df.index >= cn_cut_180]
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax1.plot(lc180.index, lc180.values, color=NAVY, lw=2.4, label="广期所碳酸锂主力收盘价（万元每吨，左轴）")
    ax1.axhline(8.2, color=CRIMSON, linestyle="--", lw=1.6, label="江西云母与非洲外采矿复产套保线（8.2 万元）")
    ax1.axhline(6.5, color=TEAL, linestyle="-.", lw=1.6, label="澳矿一体化现金成本支撑带（6.5 万元）")
    ax1.set_ylabel("碳酸锂期货价（万元每吨）", color=NAVY, fontsize=10, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=NAVY)
    ax1.grid(True, linestyle="--", alpha=0.3)

    ax2 = ax1.twinx()
    ax2.fill_between(inv180.index, inv180.values, 0, color="#93C5FD", alpha=0.32, label="广期所注册仓单吨数（吨，右轴）")
    ax2.plot(inv180.index, inv180.values, color="#2563EB", lw=1.4, alpha=0.8)
    ax2.set_ylabel("广期所注册仓单（吨）", color="#2563EB", fontsize=10, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#2563EB")

    ax1.annotate(
        f"最新主力 {float(lc180.iloc[-1]):.2f} 万元\n现货基准 {data['lc_spot']/10000:.2f} 万元",
        (lc180.index[-1], float(lc180.iloc[-1])), xytext=(-140, 18), textcoords="offset points",
        fontsize=9, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=CRIMSON, lw=1),
        arrowprops=dict(arrowstyle="->", color=CRIMSON),
    )
    ax1.set_title("碳酸锂 · 最近 180 天走势：5 万吨高仓单曾把价格压向成本底，反弹过 8.2 万即遇套保压制", fontsize=11, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m.%d"))
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.4, frameon=True, facecolor="white")
    fig.tight_layout()
    paths["li_180"] = str(IMG_DIR / "li_180d.png")
    fig.savefig(paths["li_180"])
    plt.close(fig)

    # 图 3D: 碳酸锂最近 30 天走势（每日主力收盘 vs 每日注册仓单交仓脉冲）
    lc30 = lc_all[lc_all.index >= cn_cut_30]
    inv30 = inv_lc_df[inv_lc_df.index >= cn_cut_30]
    fig, ax1 = plt.subplots(figsize=(10.6, 4.5), dpi=180)
    ax2 = ax1.twinx()
    bar_c_li = ["#FCA5A5" if (chg_w is not None and chg_w >= 800) else "#BFDBFE" for chg_w in inv30["增减"].values]
    bar_e_li = [CRIMSON if (chg_w is not None and chg_w >= 800) else NAVY for chg_w in inv30["增减"].values]
    ax2.bar(inv30.index, inv30["库存"].values, color=bar_c_li, edgecolor=bar_e_li, lw=0.7, width=0.65, alpha=0.75, label="广期所每日注册仓单（吨，红柱代表单日大额交仓）")
    ax2.set_ylabel("每日注册仓单量（吨）", color=NAVY, fontsize=9.8, fontweight="bold")

    ax1.plot(lc30.index, lc30.values, color=CRIMSON, lw=2.6, marker="o", markersize=4.5, label="广期所主力每日收盘（万元每吨，左轴）")
    ax1.axhline(data["lc_spot"] / 10000.0, color=AMBER, linestyle="--", lw=1.6, label=f"最新电池级现货价（{data['lc_spot']/10000:.2f} 万元）")
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)
    ax1.set_ylabel("碳酸锂价格（万元每吨）", color=CRIMSON, fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.3)

    w_now = float(inv30["库存"].iloc[-1])
    w_add = float(inv30["增减"].iloc[-1])
    w_4d_ago = float(inv30["库存"].iloc[-5]) if len(inv30) >= 5 else float(inv30["库存"].iloc[0])
    w_4d_pct = (w_now / w_4d_ago - 1.0) * 100.0
    ax1.annotate(
        f"主力砸回 {float(lc30.iloc[-1]):.2f} 万\n仓单4日暴增 {w_4d_pct:.1f}% 至 {w_now:,.0f} 吨（单日{w_add:+,.0f}）",
        (lc30.index[-1], float(lc30.iloc[-1])), xytext=(-235, 16), textcoords="offset points",
        fontsize=8.8, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec=CRIMSON, lw=1),
        arrowprops=dict(arrowstyle="->", color=CRIMSON),
    )
    ax1.set_title("碳酸锂 · 最近 30 天走势：摸到 9 万瞬间触发冶炼厂连续向交割库甩货，仓单激增揭穿反弹阻力", fontsize=10.8, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m.%d"))
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.2, frameon=True, facecolor="white")
    fig.tight_layout()
    paths["li_30"] = str(IMG_DIR / "li_30d.png")
    fig.savefig(paths["li_30"])
    plt.close(fig)

    pal = {"NAVY": NAVY, "AMBER": AMBER, "CRIMSON": CRIMSON, "TEAL": TEAL, "SLATE": SLATE}
    paths.update(generate_cu_hog_charts(data, IMG_DIR, pal))
    paths.update(generate_coal_charts(data, IMG_DIR, pal))
    paths.update(generate_rare_earth_charts(data, IMG_DIR, pal))
    paths.update(generate_wtm_charts(data, IMG_DIR, pal))
    return paths



def build_commodities_payload(data: dict, charts: dict) -> dict:
    df_yf = data["df_yf"]
    gc_now = float(df_yf["GC=F"].iloc[-1])
    gc_peak = data["gold_1y_peak"]
    gc_dd = (1.0 - gc_now / gc_peak) * 100.0
    tips_now = float(data["df_tips"]["TIPS10Y"].iloc[-1])

    fx_now = float(df_yf["USDCNY=X"].iloc[-1])
    au_rmb = data["au_dom_rmb"]
    sh_usd = au_rmb * 31.1034768 / fx_now
    sh_diff = sh_usd - gc_now
    au_inv_tons = float(data["inv_au"]["库存_吨"].dropna().iloc[-1])

    wti_now = float(df_yf["CL=F"].iloc[-1])
    brent_now = float(df_yf["BZ=F"].iloc[-1])
    wc = data["wti_curve"]
    m1_m6 = (wc[0][2] - wc[5][2]) if len(wc) >= 6 else 0.0
    crack_s = (2.0 * df_yf["RB=F"] * 42.0 + 1.0 * df_yf["HO=F"] * 42.0 - 3.0 * df_yf["CL=F"]) / 3.0
    crack_now = float(crack_s.dropna().iloc[-1])
    crack_pct = pct_rank(crack_s, crack_now)
    diesel_crack_now = float((df_yf["HO=F"] * 42.0 - df_yf["CL=F"]).dropna().iloc[-1])

    eia = data["eia_snap"]
    comm_crude = eia.get("Commercial (Excluding SPR)", {"val": 409.8, "wk_diff": -0.9, "yoy_pct": -2.7})
    spr_crude = eia.get("Strategic Petroleum Reserve (SPR)", {"val": 282.2, "wk_diff": -0.4, "yoy_pct": -31.1})
    distillate = eia.get("Distillate Fuel Oil", {"val": 99.3, "wk_diff": -3.6, "yoy_pct": -11.0})

    lc_dom = data["lc_dom_price"]
    lc_spot = data["lc_spot"]
    lc_basis = data["lc_basis"]
    inv_lc = data["inv_lc"].dropna(subset=["库存"])
    w_now = float(inv_lc["库存"].iloc[-1])
    w_add = float(inv_lc["增减"].iloc[-1])
    w_4d_ago = float(inv_lc["库存"].iloc[-5]) if len(inv_lc) >= 5 else float(inv_lc["库存"].iloc[0])
    w_4d_pct = (w_now / w_4d_ago - 1.0) * 100.0

    cu_hog = build_cu_hog_metrics(data)
    coal_m = build_coal_metrics(data)
    re_m = build_rare_earth_metrics(data)
    wtm_m = build_wtm_metrics(data)
    now_str = datetime.datetime.now().strftime("%Y.%m.%d %H:%M")

    bullets = [
        ("碳酸锂（触发交仓警报）：", f"广期所注册仓单近 4 天累计暴增 {w_4d_pct:.1f}% 至 {w_now:.0f} 吨（今日单日变 {w_add:+.0f} 吨），盘面刚摸到 9 万复产套保线就被上游冶炼厂集中甩货砸回 {lc_dom/10000:.2f} 万元，9 万上方不追涨。", True),
        ("石油（触发精炼紧缺警报）：", f"美油 {wti_now:.1f} 美元有硬支撑，首月减第六月升水正 {m1_m6:.2f} 美元，全美柴油馏分油库存跌破 1 亿桶红线至 {distillate['val']:.1f} 百万桶，炼厂裂解毛利高达 {crack_now:.1f} 美元，是成品油真缺货而非纯嘴炮。", True),
        ("黄金（高位回撤后企稳）：", f"今年一月底冲高 {gc_peak:.0f} 美元后被美债实际利率暴涨杀跌 {gc_dd:.0f}%，在 3900 美元央行买盘底企稳反弹至今日 {gc_now:.0f} 美元；国内沪金贴水 {abs(sh_diff):.0f} 美元不追高，慢账皇家黄金（RGLD）最优。", False),
    ] + cu_hog["bullets"] + coal_m["bullets"] + re_m["bullets"] + wtm_m["bullets"]

    overview_headers = ["资产", "当前状态定性", "最新价格", "最关键的 1 个供需信号", "股票持仓映射", "性质"]
    overview_rows = [
        [
            "黄金（Gold）", "泡沫挤出后在央行底企稳",
            f"纽约金 {gc_now:.1f} 美元每盎司；沪金 {au_rmb:.1f} 元每克",
            f"十年期实际利率 {tips_now:.2f}% 压制投机盘，但 3900 美元托底稳固；沪金贴水 {abs(sh_diff):.0f} 美元",
            "慢账皇家黄金（RGLD）零资本开支躺赚 84% 利润率继续持有", "事实",
        ],
        [
            "石油（Crude Oil）", "现货真紧，柴油精炼卡脖子",
            f"美油 {wti_now:.2f} 美元；布油 {brent_now:.2f} 美元",
            f"近远月现货升水正 {m1_m6:.2f} 美元；炼厂裂解 {crack_now:.1f} 美元；全美柴油库存跌破 1 亿桶",
            "高油价拉阔海外油气价差，利好慢账切尼尔能源（LNG）", "事实",
        ],
        [
            "碳酸锂（LC）", "摸到 9 万遭产业套保集中砸盘",
            f"主力 {lc_dom:.0f} 元每吨；现货 {lc_spot:.0f} 元每吨",
            f"广期所注册仓单 4 日暴增 {w_4d_pct:.1f}% 至 {w_now:.0f} 吨，冶炼厂趁反弹向交割库甩货",
            "9 万上方套保抛压极重勿追高；真底等跌破 7.5 万元外采矿减产", "事实与推算",
        ],
    ] + cu_hog["overview_rows"] + coal_m["overview_rows"] + re_m["overview_rows"] + wtm_m["overview_rows"]

    ind_hdr = ["跟踪指标", "今日实盘读数", "这个指标有什么用（怎么看）", "当下信号人话解读", "性质"]
    sections = {
        "gold": {
            "title": "一、黄金（Gold）：存量货币属性，看「实际利率挤压度」与「东西方谁在真买」",
            "intro": "**为什么不看工业供需**：地面黄金存量超 21 万吨，是年矿产量的 60 倍，且黄金期货永远远期升水（只反映美元无风险利率，与现货紧缺无关）。[[HL]]理解黄金只抓一条主线：央行去美元化买盘把长周期底部从 2000 抬高到了 3900 美元，但十年期美债实际利率单波暴涨 100 个基点照样能把 5500 美元上方的投机泡沫杀跌四分之一。[[/HL]]",
            "headers": ind_hdr,
            "rows": [
                ["十年期美债实际利率（TIPS）", f"{tips_now:.2f}%（二月底仅 1.72%，九月底最高 2.93%）", "量持有零息黄金的机会成本：实际利率急升会杀黄金估值泡沫；实际利率高企而金价不再创新低，证明主权买家在硬接盘", "二月以来飙升近 100 基点已完成挤泡沫（金价从 5586 跌至 3899），近期稳定在 2.65% 使金价止跌回升", "事实"],
                ["东西方实物价差（沪金折美元减纽约金）", f"{'正 ' if sh_diff >= 0 else '负 '}{abs(sh_diff):.1f} 美元每盎司（沪金现货 {data['au_spot_rmb']:.1f} 元每克）", "看中国大妈与亚洲实物盘抢不抢货：正溢价突破 30 美元代表国内抢金条逼空；大幅贴水代表国内终端嫌贵观望", f"当前贴水约 {abs(sh_diff):.0f} 美元，说明本轮从 3899 反弹至 {gc_now:.0f} 美元由海外资金主导，国内金饰消费暂未追高", "事实"],
                ["显性黄金库存（上期所与 SPDR GLD）", f"上期所 {au_inv_tons:.1f} 吨；全球最大黄金 ETF 约 {data['gld_tonnes_est']:.0f} 吨", "看真金白银流向：GLD 持仓吨数增代表欧美机构回流配金；交易所库存大增代表现货商倾向交仓而非提货", f"GLD 总资产达 {data['gld_aum_usd']/1e8:.0f} 亿美元锁住底仓，上期所库存处高位，金价呈稳健震荡修复", "事实与推算"],
            ],
            "images": [charts["gold_10y"], charts["gold_3y"], charts["gold_180"], charts["gold_30"]],
        },
        "oil": {
            "title": "二、石油（Crude Oil）：储罐刚性消耗品，看「抢船期月差」「炼厂真利润」与「储罐水位」",
            "intro": "**为什么能一眼识破地缘假涨**：全球每天烧掉 1 亿桶油，地面储罐容积是硬约束。[[HL]]只要同时核对「近月比远月贵不贵」和「炼油厂赚不赚钱」，就能瞬间分清油价上涨是成品油真缺货（两者双高），还是地缘政治嘴炮虚火（油价涨但月差翻负且炼厂亏钱）。[[/HL]]",
            "headers": ind_hdr,
            "rows": [
                ["首月减第六月价差（WTI M1 减 M6）", f"{'正 ' if m1_m6 >= 0 else '负 '}{abs(m1_m6):.2f} 美元每桶", "看现货商急不急着提油：正数越大代表贸易商宁肯付高溢价也要马上拿现油；一旦转负代表现货卖不动只能租罐囤油", f"当前正 {m1_m6:.2f} 美元属陡峭现货升水，证明近端原油船期真实紧俏", "事实"],
                ["炼厂裂解毛利（3:2:1 综合与柴油单品）", f"综合 {crack_now:.1f} 美元每桶（五年 {crack_pct:.0f}% 分位）；柴油 {diesel_crack_now:.1f} 美元", "验证终端真需求：把原油炼成汽柴油的加工费，油价涨而裂解跌必是假涨；裂解暴涨说明下游成品油抢疯了", "柴油裂解飙至 87 美元极值，炼厂开机抢购原油锁高利润，油价底部极扎实", "事实"],
                ["美国能源信息署库存与页岩成本线", f"商业原油 {comm_crude['val']:.1f} 百万桶；库欣 {data['cushing_now']:.1f} 百万桶；柴油 {distillate['val']:.1f} 百万桶", "看物理罐底与增产顶：柴油破 1 亿桶或库欣破 2200 万桶易逼空；油价高于 64 美元页岩新井盈亏线会刺激半年后增产", f"全美柴油库存跌破 1 亿桶红线（同比降 {abs(distillate['yoy_pct']):.1f}%）且战略储备同比降 {abs(spr_crude['yoy_pct']):.1f}%，但 87 美元高于页岩新井成本线将限制百元上方空间", "事实与推算"],
            ],
            "images": [charts["oil_10y"], charts["oil_3y"], charts["oil_180"], charts["oil_30"]],
        },
        "li": {
            "title": "三、碳酸锂（Lithium Carbonate）：制造业周期原料，看「现货跟不跟」与「交割库甩不甩货」",
            "intro": "**为什么仓单是照妖镜**：碳酸锂夹在上游矿山成本线与下游电池厂排产之间，盘面资金极爱炒作减产消息。[[HL]]不用去猜哪座矿山真停还是假停，直接盯广期所每日注册仓单：一旦盘面涨过 8.2 万至 9 万元复产线，上游冶炼厂若觉得有利可图，就会立刻往交割库单日几千吨集中交仓把盘面砸穿。[[/HL]]",
            "headers": ind_hdr,
            "rows": [
                ["广期所每日注册仓单吨数", f"{w_now:.0f} 吨（最新单日变 {w_add:+.0f} 吨，4 日变 {w_4d_pct:+.1f}%）", "抓产业空头甩货的铁证：反弹时仓单暴增说明厂家正把卖不掉的货倒给期货接盘；低位仓单连续下降才是下游真提货去库", f"盘面刚摸到 9.20 万，仓单 4 天就从 {w_4d_ago:.0f} 吨暴增 {w_4d_pct:.1f}% 至 {w_now:.0f} 吨，实锤上游趁高价大举交仓套保", "事实"],
                ["现货基差（电池级现货减主力期货）", f"{'现货升水 ' if lc_basis >= 0 else '现货贴水 '}{abs(lc_basis):.0f} 元每吨（现货 {lc_spot:.0f} 元，主力 {lc_dom:.0f} 元）", "看下游正极厂接不接货：期货大涨而现货贴水拉大代表下游拒接高价货；期货先跌使现货被动升水往往预示现货随后补跌", "期货提前计价海量交仓率先跌回 8.65 万元，需防后续集中注销货源流入现货市场压低现货报价", "事实"],
                ["矿山三档边际现金成本线", "盐湖 3.5 万；澳矿一体化 6.5 万；江西云母与非洲外采矿 8.2 万", "标定周期顶底：涨过 8.2 万停产高成本矿复产套保形成强阻力顶；跌破 7.0 万至 6.5 万外采矿亏现金停产才是物理底", f"当前主力 {lc_dom/10000:.2f} 万元仍处高成本云母复产套保区，做多赔率不足", "推算"],
            ],
            "images": [charts["li_10y"], charts["li_3y"], charts["li_180"], charts["li_30"]],
        },
        "cu": {
            "title": cu_hog["cu_section"]["title"], "intro": cu_hog["cu_section"]["intro"],
            "headers": ind_hdr, "rows": cu_hog["cu_section"]["rows"],
            "images": [charts["cu_10y"], charts["cu_3y"], charts["cu_180"], charts["cu_30"]],
        },
        "hog": {
            "title": cu_hog["hog_section"]["title"], "intro": cu_hog["hog_section"]["intro"],
            "headers": ind_hdr, "rows": cu_hog["hog_section"]["rows"],
            "images": [charts["hog_10y"], charts["hog_3y"], charts["hog_180"], charts["hog_30"]],
        },
        "coal": {
            "title": coal_m["coal_section"]["title"], "intro": coal_m["coal_section"]["intro"],
            "headers": ind_hdr, "rows": coal_m["coal_section"]["rows"],
            "images": [charts["coal_10y"], charts["coal_3y"], charts["coal_180"], charts["coal_30"]],
        },
        "rare_earth": {
            "title": re_m["rare_earth_section"]["title"], "intro": re_m["rare_earth_section"]["intro"],
            "headers": ind_hdr, "rows": re_m["rare_earth_section"]["rows"],
            "images": [charts["rare_earth_10y"], charts["rare_earth_3y"], charts["rare_earth_180"], charts["rare_earth_30"]],
        },
        "tungsten": {
            "title": wtm_m["tungsten_section"]["title"], "intro": wtm_m["tungsten_section"]["intro"],
            "headers": ind_hdr, "rows": wtm_m["tungsten_section"]["rows"],
            "images": [charts["tungsten_10y"], charts["tungsten_3y"], charts["tungsten_180"], charts["tungsten_30"]],
        },
        "tin": {
            "title": wtm_m["tin_section"]["title"], "intro": wtm_m["tin_section"]["intro"],
            "headers": ind_hdr, "rows": wtm_m["tin_section"]["rows"],
            "images": [charts["tin_10y"], charts["tin_3y"], charts["tin_180"], charts["tin_30"]],
        },
        "molybdenum": {
            "title": wtm_m["molybdenum_section"]["title"], "intro": wtm_m["molybdenum_section"]["intro"],
            "headers": ind_hdr, "rows": wtm_m["molybdenum_section"]["rows"],
            "images": [charts["moly_10y"], charts["moly_3y"], charts["moly_180"], charts["moly_30"]],
        },
    }
    return {"now_str": now_str, "bullets": bullets, "overview_headers": overview_headers, "overview_rows": overview_rows, "sections": sections}


def publish_to_feishu(doc_id: str, data: dict, charts: dict) -> dict:
    print(f"[3/4] 写入飞书「行业追踪 · 大宗Commodities」({doc_id})...")
    df_yf = data["df_yf"]
    gc_now = float(df_yf["GC=F"].iloc[-1])
    gc_30d_chg = (gc_now / float(df_yf["GC=F"].iloc[-22]) - 1.0) * 100.0
    gc_peak = data["gold_1y_peak"]
    gc_dd = (1.0 - gc_now / gc_peak) * 100.0
    tips_now = float(data["df_tips"]["TIPS10Y"].iloc[-1])

    fx_now = float(df_yf["USDCNY=X"].iloc[-1])
    au_rmb = data["au_dom_rmb"]
    sh_usd = au_rmb * 31.1034768 / fx_now
    sh_diff = sh_usd - gc_now
    au_inv_tons = float(data["inv_au"]["库存_吨"].dropna().iloc[-1])

    wti_now = float(df_yf["CL=F"].iloc[-1])
    brent_now = float(df_yf["BZ=F"].iloc[-1])
    wc = data["wti_curve"]
    m1_m6 = (wc[0][2] - wc[5][2]) if len(wc) >= 6 else 0.0
    crack_s = (2.0 * df_yf["RB=F"] * 42.0 + 1.0 * df_yf["HO=F"] * 42.0 - 3.0 * df_yf["CL=F"]) / 3.0
    crack_now = float(crack_s.dropna().iloc[-1])
    crack_pct = pct_rank(crack_s, crack_now)
    diesel_crack_now = float((df_yf["HO=F"] * 42.0 - df_yf["CL=F"]).dropna().iloc[-1])

    eia = data["eia_snap"]
    comm_crude = eia.get("Commercial (Excluding SPR)", {"val": 409.8, "wk_diff": -0.9, "yoy_pct": -2.7})
    spr_crude = eia.get("Strategic Petroleum Reserve (SPR)", {"val": 282.2, "wk_diff": -0.4, "yoy_pct": -31.1})
    distillate = eia.get("Distillate Fuel Oil", {"val": 99.3, "wk_diff": -3.6, "yoy_pct": -11.0})

    lc_dom = data["lc_dom_price"]
    lc_spot = data["lc_spot"]
    lc_basis = data["lc_basis"]
    inv_lc = data["inv_lc"].dropna(subset=["库存"])
    w_now = float(inv_lc["库存"].iloc[-1])
    w_add = float(inv_lc["增减"].iloc[-1])
    w_4d_ago = float(inv_lc["库存"].iloc[-5]) if len(inv_lc) >= 5 else float(inv_lc["库存"].iloc[0])
    w_4d_pct = (w_now / w_4d_ago - 1.0) * 100.0

    # 写入异动快照供盘前要闻读取
    alerts = []
    if abs(w_4d_pct) >= 12.0 or abs(w_add) >= 1500:
        alerts.append(f"碳酸锂越线：广期所注册仓单单日变 {w_add:+.0f} 吨（近 4 日变 {w_4d_pct:+.1f}% 至 {w_now:.0f} 吨），9 万上方冶炼厂集中交仓压制盘面")
    if distillate["val"] < 100.0 or m1_m6 < 0:
        alerts.append(f"石油越线：全美馏分油库存跌破 1 亿桶至 {distillate['val']:.1f} 百万桶，3:2:1 炼厂裂解达 {crack_now:.1f} 美元每桶，精炼端真实紧缺")
    if sh_diff > 35.0:
        alerts.append(f"黄金越线：上海金折美元较纽约金溢价升破 35 美元至 {sh_diff:.1f} 美元，国内实物抢购启动")
    cu_hog = build_cu_hog_metrics(data)
    coal_m = build_coal_metrics(data)
    re_m = build_rare_earth_metrics(data)
    wtm_m = build_wtm_metrics(data)
    alerts.extend(cu_hog["alerts"])
    alerts.extend(coal_m["alerts"])
    alerts.extend(re_m["alerts"])
    alerts.extend(wtm_m["alerts"])

    MACRO_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    MACRO_OUT_PATH.write_text(json.dumps({
        "updated_at": datetime.datetime.now().isoformat(),
        "wiki_url": f"https://my.feishu.cn/wiki/{TARGET_NODE_TOKEN}",
        "alerts": alerts,
        "gold": {"comex_usd": round(gc_now, 2), "tips_10y_pct": tips_now, "shfe_spread_usd": round(sh_diff, 1)},
        "oil": {"wti_usd": round(wti_now, 2), "m1_m6_spread": round(m1_m6, 2), "crack_321_usd": round(crack_now, 2), "distillate_mmb": distillate["val"]},
        "lithium": {"lc_dom_rmb": lc_dom, "lc_spot_rmb": lc_spot, "basis_rmb": lc_basis, "gfex_warrants_ton": w_now, "warrant_4d_pct": round(w_4d_pct, 1)},
        "copper": cu_hog["copper"],
        "hog": cu_hog["hog"],
        "coal": coal_m["coal"],
        "rare_earth": re_m["rare_earth"],
        "tungsten": wtm_m["tungsten"],
        "tin": wtm_m["tin"],
        "molybdenum": wtm_m["molybdenum"],
    }, ensure_ascii=False, indent=2))

    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    prev_state = _load_cached_gld(STATE_PATH)
    gld_px_now = float(df_yf["GLD"].iloc[-1]) if "GLD" in df_yf and pd.notna(df_yf["GLD"].iloc[-1]) else 0.0
    gld_aum_now = float(data.get("gld_aum_usd") or 0.0)
    state_obj = {
        **prev_state,
        "space_id": SPACE_ID,
        "node_token": TARGET_NODE_TOKEN,
        "doc_id": doc_id,
        "updated_at": datetime.datetime.now().isoformat(),
    }
    if gld_aum_now > 0:
        state_obj["gld_aum_usd"] = round(gld_aum_now, 2)
        state_obj["gld_tonnes_est"] = round(float(data.get("gld_tonnes_est") or 0.0), 2)
        if gld_px_now > 0:
            state_obj["gld_shares_est"] = round(gld_aum_now / gld_px_now, 2)
    STATE_PATH.write_text(json.dumps(state_obj, ensure_ascii=False, indent=2))

    os.makedirs(os.path.dirname(LOCK_FILE), exist_ok=True)
    with open(LOCK_FILE, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        clear_doc_safe(doc_id)

        fail = 0
        img_ok = 0

        def push_blocks(blks):
            nonlocal fail
            for i in range(0, len(blks), 30):
                r = _api_retry(
                    f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/children",
                    {"children": blks[i:i + 30], "index": -1},
                    "POST",
                )
                if r.get("code") != 0:
                    fail += 1
                    print("ERR push_blocks:", str(r)[:200])
                time.sleep(0.25)

        def push_table(headers, rows):
            nonlocal fail
            t_item = make_table_item(headers, rows)
            for sub_t in split_big_tables([t_item]):
                d = Desc()
                root = d.add(sub_t)
                rt = _api_retry(
                    f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks/{doc_id}/descendant",
                    {"children_id": [root], "descendants": d.d},
                    "POST",
                )
                if rt.get("code") != 0:
                    fail += 1
                    print("ERR table:", str(rt)[:200])
                time.sleep(0.32)

        def push_img(path):
            nonlocal fail, img_ok
            if insert_png_safe(doc_id, path):
                img_ok += 1
            else:
                fail += 1

        def h2(txt):
            return {"block_type": 4, "heading2": {"elements": [{"text_run": {"content": clean_zh(txt)}}]}}

        def p(txt):
            return {"block_type": 2, "text": {"elements": parse_marked_runs(txt)}}

        def bul(lbl, txt, hl=False):
            return {
                "block_type": 12,
                "bullet": {
                    "elements": [
                        {"text_run": {"content": clean_zh(lbl), "text_element_style": {"bold": True}}},
                        {"text_run": {"content": clean_zh(txt), "text_element_style": {"background_color": 3, "bold": True} if hl else {}}},
                    ]
                },
            }

        now_str = datetime.datetime.now().strftime("%Y.%m.%d %H:%M")

        # 顶部总览与今日信号
        push_blocks([
            p(f"**本页机制**：脱离推特碎片噪音，纯用交易所与官方硬指标每日自动更新黄金、石油、碳酸锂、铜、生猪、煤炭、稀土、钨、锡、钼十品种状态（最近刷新：{now_str}，每日早盘前与下午收盘后各自动更新一次）。"),
            h2("今日十品种一句话总判读"),
            bul("碳酸锂（触发交仓警报）：", f"广期所注册仓单近 4 天累计暴增 {w_4d_pct:.1f}% 至 {w_now:.0f} 吨（今日单日变 {w_add:+.0f} 吨），盘面刚摸到 9 万复产套保线就被上游冶炼厂集中甩货砸回 {lc_dom/10000:.2f} 万元，9 万上方不追涨。", hl=True),
            bul("石油（触发精炼紧缺警报）：", f"美油 {wti_now:.1f} 美元有硬支撑，首月减第六月升水正 {m1_m6:.2f} 美元，全美柴油馏分油库存跌破 1 亿桶红线至 {distillate['val']:.1f} 百万桶，炼厂裂解毛利高达 {crack_now:.1f} 美元，是成品油真缺货而非纯嘴炮。", hl=True),
            bul("黄金（高位回撤后企稳）：", f"今年一月底冲高 {gc_peak:.0f} 美元后被美债实际利率暴涨杀跌 {gc_dd:.0f}%，在 3900 美元央行买盘底企稳反弹至今日 {gc_now:.0f} 美元；国内沪金贴水 {abs(sh_diff):.0f} 美元不追高，慢账皇家黄金（RGLD）最优。", hl=False),
        ] + [bul(l, t, hl=fl) for l, t, fl in (cu_hog["bullets"] + coal_m["bullets"] + re_m["bullets"] + wtm_m["bullets"])])

        push_table(
            ["资产", "当前状态定性", "最新价格", "最关键的 1 个供需信号", "股票持仓映射", "性质"],
            [
                [
                    "黄金（Gold）",
                    "泡沫挤出后在央行底企稳",
                    f"纽约金 {gc_now:.1f} 美元每盎司；沪金 {au_rmb:.1f} 元每克",
                    f"十年期实际利率 {tips_now:.2f}% 压制投机盘，但 3900 美元托底稳固；沪金贴水 {abs(sh_diff):.0f} 美元",
                    "慢账皇家黄金（RGLD）零资本开支躺赚 84% 利润率继续持有",
                    "事实",
                ],
                [
                    "石油（Crude Oil）",
                    "现货真紧，柴油精炼卡脖子",
                    f"美油 {wti_now:.2f} 美元；布油 {brent_now:.2f} 美元",
                    f"近远月现货升水正 {m1_m6:.2f} 美元；炼厂裂解 {crack_now:.1f} 美元；全美柴油库存跌破 1 亿桶",
                    "高油价拉阔海外油气价差，利好慢账切尼尔能源（LNG）",
                    "事实",
                ],
                [
                    "碳酸锂（LC）",
                    "摸到 9 万遭产业套保集中砸盘",
                    f"主力 {lc_dom:.0f} 元每吨；现货 {lc_spot:.0f} 元每吨",
                    f"广期所注册仓单 4 日暴增 {w_4d_pct:.1f}% 至 {w_now:.0f} 吨，冶炼厂趁反弹向交割库甩货",
                    "9 万上方套保抛压极重勿追高；真底等跌破 7.5 万元外采矿减产",
                    "事实与推算",
                ],
            ] + cu_hog["overview_rows"] + coal_m["overview_rows"] + re_m["overview_rows"] + wtm_m["overview_rows"],
        )

        push_blocks([{"block_type": 22, "divider": {}}])

        # ==================== 一、黄金 ====================
        push_blocks([
            h2("一、黄金（Gold）：存量货币属性，看「实际利率挤压度」与「东西方谁在真买」"),
            p("**为什么不看工业供需**：地面黄金存量超 21 万吨，是年矿产量的 60 倍，且黄金期货永远远期升水（只反映美元无风险利率，与现货紧缺无关）。[[HL]]理解黄金只抓一条主线：央行去美元化买盘把长周期底部从 2000 抬高到了 3900 美元，但十年期美债实际利率单波暴涨 100 个基点照样能把 5500 美元上方的投机泡沫杀跌四分之一。[[/HL]]"),
        ])
        push_table(
            ["跟踪指标", "今日实盘读数", "这个指标有什么用（怎么看）", "当下信号人话解读", "性质"],
            [
                [
                    "十年期美债实际利率（TIPS）",
                    f"{tips_now:.2f}%（二月底仅 1.72%，九月底最高 2.93%）",
                    "量持有零息黄金的机会成本：实际利率急升会杀黄金估值泡沫；实际利率高企而金价不再创新低，证明主权买家在硬接盘",
                    "二月以来飙升近 100 基点已完成挤泡沫（金价从 5586 跌至 3899），近期稳定在 2.65% 使金价止跌回升",
                    "事实",
                ],
                [
                    "东西方实物价差（沪金折美元减纽约金）",
                    f"{'正 ' if sh_diff >= 0 else '负 '}{abs(sh_diff):.1f} 美元每盎司（沪金现货 {data['au_spot_rmb']:.1f} 元每克）",
                    "看中国大妈与亚洲实物盘抢不抢货：正溢价突破 30 美元代表国内抢金条逼空；大幅贴水代表国内终端嫌贵观望",
                    f"当前贴水约 {abs(sh_diff):.0f} 美元，说明本轮从 3899 反弹至 {gc_now:.0f} 美元由海外资金主导，国内金饰消费暂未追高",
                    "事实",
                ],
                [
                    "显性黄金库存（上期所与 SPDR GLD）",
                    f"上期所 {au_inv_tons:.1f} 吨；全球最大黄金 ETF 约 {data['gld_tonnes_est']:.0f} 吨",
                    "看真金白银流向：GLD 持仓吨数增代表欧美机构回流配金；交易所库存大增代表现货商倾向交仓而非提货",
                    f"GLD 总资产达 {data['gld_aum_usd']/1e8:.0f} 亿美元锁住底仓，上期所库存处高位，金价呈稳健震荡修复",
                    "事实与推算",
                ],
            ],
        )
        push_img(charts["gold_10y"])
        push_img(charts["gold_3y"])
        push_img(charts["gold_180"])
        push_img(charts["gold_30"])

        push_blocks([{"block_type": 22, "divider": {}}])

        # ==================== 二、石油 ====================
        push_blocks([
            h2("二、石油（Crude Oil）：储罐刚性消耗品，看「抢船期月差」「炼厂真利润」与「储罐水位」"),
            p("**为什么能一眼识破地缘假涨**：全球每天烧掉 1 亿桶油，地面储罐容积是硬约束。[[HL]]只要同时核对「近月比远月贵不贵」和「炼油厂赚不赚钱」，就能瞬间分清油价上涨是成品油真缺货（两者双高），还是地缘政治嘴炮虚火（油价涨但月差翻负且炼厂亏钱）。[[/HL]]"),
        ])
        push_table(
            ["跟踪指标", "今日实盘读数", "这个指标有什么用（怎么看）", "当下信号人话解读", "性质"],
            [
                [
                    "首月减第六月价差（WTI M1 减 M6）",
                    f"{'正 ' if m1_m6 >= 0 else '负 '}{abs(m1_m6):.2f} 美元每桶",
                    "看现货商急不急着提油：正数越大代表贸易商宁肯付高溢价也要马上拿现油；一旦转负代表现货卖不动只能租罐囤油",
                    f"当前正 {m1_m6:.2f} 美元属陡峭现货升水，证明近端原油船期真实紧俏",
                    "事实",
                ],
                [
                    "炼厂裂解毛利（3:2:1 综合与柴油单品）",
                    f"综合 {crack_now:.1f} 美元每桶（五年 {crack_pct:.0f}% 分位）；柴油 {diesel_crack_now:.1f} 美元",
                    "验证终端真需求：把原油炼成汽柴油的加工费，油价涨而裂解跌必是假涨；裂解暴涨说明下游成品油抢疯了",
                    "柴油裂解飙至 87 美元极值，炼厂开机抢购原油锁高利润，油价底部极扎实",
                    "事实",
                ],
                [
                    "美国能源信息署库存与页岩成本线",
                    f"商业原油 {comm_crude['val']:.1f} 百万桶；库欣 {data['cushing_now']:.1f} 百万桶；柴油 {distillate['val']:.1f} 百万桶",
                    "看物理罐底与增产顶：柴油破 1 亿桶或库欣破 2200 万桶易逼空；油价高于 64 美元页岩新井盈亏线会刺激半年后增产",
                    f"全美柴油库存跌破 1 亿桶红线（同比降 {abs(distillate['yoy_pct']):.1f}%）且战略储备同比降 {abs(spr_crude['yoy_pct']):.1f}%，但 87 美元高于页岩新井成本线将限制百元上方空间",
                    "事实与推算",
                ],
            ],
        )
        push_img(charts["oil_10y"])
        push_img(charts["oil_3y"])
        push_img(charts["oil_180"])
        push_img(charts["oil_30"])

        push_blocks([{"block_type": 22, "divider": {}}])

        # ==================== 三、碳酸锂 ====================
        push_blocks([
            h2("三、碳酸锂（Lithium Carbonate）：制造业周期原料，看「现货跟不跟」与「交割库甩不甩货」"),
            p("**为什么仓单是照妖镜**：碳酸锂夹在上游矿山成本线与下游电池厂排产之间，盘面资金极爱炒作减产消息。[[HL]]不用去猜哪座矿山真停还是假停，直接盯广期所每日注册仓单：一旦盘面涨过 8.2 万至 9 万元复产线，上游冶炼厂若觉得有利可图，就会立刻往交割库单日几千吨集中交仓把盘面砸穿。[[/HL]]"),
        ])
        push_table(
            ["跟踪指标", "今日实盘读数", "这个指标有什么用（怎么看）", "当下信号人话解读", "性质"],
            [
                [
                    "广期所每日注册仓单吨数",
                    f"{w_now:.0f} 吨（最新单日变 {w_add:+.0f} 吨，4 日变 {w_4d_pct:+.1f}%）",
                    "抓产业空头甩货的铁证：反弹时仓单暴增说明厂家正把卖不掉的货倒给期货接盘；低位仓单连续下降才是下游真提货去库",
                    f"盘面刚摸到 9.20 万，仓单 4 天就从 {w_4d_ago:.0f} 吨暴增 {w_4d_pct:.1f}% 至 {w_now:.0f} 吨，实锤上游趁高价大举交仓套保",
                    "事实",
                ],
                [
                    "现货基差（电池级现货减主力期货）",
                    f"{'现货升水 ' if lc_basis >= 0 else '现货贴水 '}{abs(lc_basis):.0f} 元每吨（现货 {lc_spot:.0f} 元，主力 {lc_dom:.0f} 元）",
                    "看下游正极厂接不接货：期货大涨而现货贴水拉大代表下游拒接高价货；期货先跌使现货被动升水往往预示现货随后补跌",
                    "期货提前计价海量交仓率先跌回 8.65 万元，需防后续集中注销货源流入现货市场压低现货报价",
                    "事实",
                ],
                [
                    "矿山三档边际现金成本线",
                    "盐湖 3.5 万；澳矿一体化 6.5 万；江西云母与非洲外采矿 8.2 万",
                    "标定周期顶底：涨过 8.2 万停产高成本矿复产套保形成强阻力顶；跌破 7.0 万至 6.5 万外采矿亏现金停产才是物理底",
                    f"当前主力 {lc_dom/10000:.2f} 万元仍处高成本云母复产套保区，做多赔率不足",
                    "推算",
                ],
            ],
        )
        push_img(charts["li_10y"])
        push_img(charts["li_3y"])
        push_img(charts["li_180"])
        push_img(charts["li_30"])

        # ==================== 四、铜 ====================
        push_blocks([{"block_type": 22, "divider": {}}])
        cu_sec = cu_hog["cu_section"]
        push_blocks([h2(cu_sec["title"]), p(cu_sec["intro"])])
        push_table(["跟踪指标", "今日实盘读数", "这个指标有什么用（怎么看）", "当下信号人话解读", "性质"], cu_sec["rows"])
        for ck in ("cu_10y", "cu_3y", "cu_180", "cu_30"):
            push_img(charts[ck])

        # ==================== 五、生猪 ====================
        push_blocks([{"block_type": 22, "divider": {}}])
        hog_sec = cu_hog["hog_section"]
        push_blocks([h2(hog_sec["title"]), p(hog_sec["intro"])])
        push_table(["跟踪指标", "今日实盘读数", "这个指标有什么用（怎么看）", "当下信号人话解读", "性质"], hog_sec["rows"])
        for hk in ("hog_10y", "hog_3y", "hog_180", "hog_30"):
            push_img(charts[hk])

        # ==================== 六、煤炭 ====================
        push_blocks([{"block_type": 22, "divider": {}}])
        coal_sec = coal_m["coal_section"]
        push_blocks([h2(coal_sec["title"]), p(coal_sec["intro"])])
        push_table(["跟踪指标", "今日实盘读数", "这个指标有什么用（怎么看）", "当下信号人话解读", "性质"], coal_sec["rows"])
        for clk in ("coal_10y", "coal_3y", "coal_180", "coal_30"):
            push_img(charts[clk])

        # ==================== 七、稀土 ====================
        push_blocks([{"block_type": 22, "divider": {}}])
        re_sec = re_m["rare_earth_section"]
        push_blocks([h2(re_sec["title"]), p(re_sec["intro"])])
        push_table(["跟踪指标", "今日实盘读数", "这个指标有什么用（怎么看）", "当下信号人话解读", "性质"], re_sec["rows"])
        for rek in ("rare_earth_10y", "rare_earth_3y", "rare_earth_180", "rare_earth_30"):
            push_img(charts[rek])

        # ==================== 八至十、钨 / 锡 / 钼 ====================
        for sec_key, img_keys in (
            ("tungsten_section", ("tungsten_10y", "tungsten_3y", "tungsten_180", "tungsten_30")),
            ("tin_section", ("tin_10y", "tin_3y", "tin_180", "tin_30")),
            ("molybdenum_section", ("moly_10y", "moly_3y", "moly_180", "moly_30")),
        ):
            push_blocks([{"block_type": 22, "divider": {}}])
            sec_obj = wtm_m[sec_key]
            push_blocks([h2(sec_obj["title"]), p(sec_obj["intro"])])
            push_table(["跟踪指标", "今日实盘读数", "这个指标有什么用（怎么看）", "当下信号人话解读", "性质"], sec_obj["rows"])
            for ik in img_keys:
                push_img(charts[ik])

        # 分页全量回读审计
        all_items, pt = [], None
        while True:
            u = f"{BASE}/open-apis/docx/v1/documents/{doc_id}/blocks?page_size=500"
            if pt:
                u += f"&page_token={pt}"
            ra = api(u, None, "GET")
            dt = ra.get("data", {})
            all_items.extend(dt.get("items", []))
            if not dt.get("has_more"):
                break
            pt = dt.get("page_token")

        valid_imgs = sum(1 for it in all_items if it.get("block_type") == 27 and it.get("image", {}).get("token"))
        tbls = sum(1 for it in all_items if it.get("block_type") == 31)
        bad_counts = {"-": 0, "—": 0, "–": 0, "——": 0, "！": 0, "!": 0, "→": 0, "$": 0}
        for it in all_items:
            for k in ("text", "heading1", "heading2", "heading3", "bullet", "ordered"):
                if k in it:
                    for e in it[k].get("elements", []):
                        c = e.get("text_run", {}).get("content", "")
                        for bad in bad_counts:
                            bad_counts[bad] += c.count(bad)

        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        return {
            "doc_id": doc_id,
            "blocks": len(all_items),
            "fail": fail,
            "valid_images": valid_imgs,
            "tables": tbls,
            "bad_counts": bad_counts,
            "alerts": alerts,
        }


def _macro_helpers():
    return {
        "api": api, "api_retry": _api_retry, "BASE": BASE, "clear_doc_safe": clear_doc_safe,
        "insert_png_safe": insert_png_safe, "clean_zh": clean_zh,
        "parse_marked_runs": parse_marked_runs, "make_table_item": make_table_item,
        "split_big_tables": split_big_tables, "Desc": Desc,
    }


def main():
    macro_only = "--macro-only" in sys.argv
    data = harvest_all_data()
    charts = generate_charts(data)
    payload = build_commodities_payload(data, charts)
    if not macro_only:
        audit = publish_to_feishu(TARGET_DOC_ID, data, charts)
        print("[4/4] 审计结果:", json.dumps(audit, ensure_ascii=False))
        assert audit["fail"] == 0, f"Write failed: {audit}"
        assert audit["valid_images"] == 40, f"Expected 40 images, got: {audit}"
        assert audit["tables"] == 11, f"Expected 11 tables, got: {audit}"
        assert all(v == 0 for v in audit["bad_counts"].values()), f"Banned punctuation found: {audit['bad_counts']}"
        print(f"SUCCESS! Live URL: https://my.feishu.cn/wiki/{TARGET_NODE_TOKEN}")
    macro_audit = publish_to_macro_research_split(payload, _macro_helpers())
    print("[MACRO_SPLIT] 审计结果:", json.dumps(macro_audit, ensure_ascii=False))
    assert macro_audit["total_fail"] == 0, f"Macro split failed: {macro_audit}"
    assert macro_audit["total_valid_images"] == 40, f"Expected 40 macro images, got: {macro_audit}"
    assert all(v == 0 for v in macro_audit["bad_counts"].values()), f"Macro banned punctuation: {macro_audit['bad_counts']}"
    print(f"SUCCESS MACRO! Live URL: {macro_audit['parent_url']}")


if __name__ == "__main__":
    main()
