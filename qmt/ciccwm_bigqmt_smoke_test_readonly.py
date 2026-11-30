#encoding:gbk
"""
CICCWM Big QMT Built-in Python Read-Only Smoke Test (ZERO ORDERS)
=================================================================
Purpose:
  1. Verify Big QMT built-in Python runtime & available libraries.
  2. Query ordinary funding account 18890995 cash/positions/orders (READ-ONLY).
  3. Test local disk read/write (IPC bridge feasibility if outbound HTTP is blocked).
  4. Test outbound HTTPS/HTTP reachability (Feishu API domain & Tencent quote).

Safety:
  - STRICTLY READ-ONLY. Contains ZERO order placement calls (no passorder).
  - Runs exactly once per load (guarded by ContextInfo._smoke_done).

Usage inside CICCWM Big QMT:
  Model Research -> New Python Strategy -> Paste -> Save -> Run/Test (any symbol e.g. 000001.SZ)
"""
import json
import os
import sys
import traceback
from datetime import datetime

ACCOUNT_ID = "18890995"
ACCOUNT_TYPE = "stock"
LOCAL_PROBE_DIR = r"C:\QMT_smoke_test"
LOCAL_PROBE_FILE = os.path.join(LOCAL_PROBE_DIR, "qmt_smoke_probe.json")


def _safe_attrs(obj, keys):
    out = {}
    for k in keys:
        if hasattr(obj, k):
            try:
                v = getattr(obj, k)
                if isinstance(v, (int, float, str, bool)) or v is None:
                    out[k] = v
                else:
                    out[k] = str(v)
            except Exception as e:
                out[k] = f"<err:{e}>"
    return out


def _test_runtime():
    info = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "python_version": sys.version,
        "executable": sys.executable,
        "cwd": os.getcwd(),
        "packages": {},
    }
    for pkg in ["numpy", "pandas", "requests", "urllib3", "ssl", "sqlite3", "json"]:
        try:
            mod = __import__(pkg)
            info["packages"][pkg] = getattr(mod, "__version__", "ok")
        except Exception as e:
            info["packages"][pkg] = f"MISSING ({e})"
    return info


def _test_account_readonly():
    res = {
        "account_id": ACCOUNT_ID,
        "account_type": ACCOUNT_TYPE,
        "has_get_trade_detail_data": "get_trade_detail_data" in globals(),
        "account_rows": [],
        "position_count": 0,
        "positions_sample": [],
        "order_count": 0,
        "errors": [],
    }
    if not res["has_get_trade_detail_data"]:
        res["errors"].append("get_trade_detail_data not found in globals()")
        return res

    # 1. ACCOUNT (cash / balance / market value)
    try:
        accts = get_trade_detail_data(ACCOUNT_ID, ACCOUNT_TYPE, "ACCOUNT")
        if accts:
            for a in accts:
                res["account_rows"].append(
                    _safe_attrs(
                        a,
                        [
                            "m_strAccountID",
                            "m_dBalance",
                            "m_dAvailable",
                            "m_dFetchBalance",
                            "m_dMarketValue",
                            "m_dAssureAsset",
                            "m_dFrozenCash",
                            "m_nAccountType",
                        ],
                    )
                )
        else:
            res["errors"].append("ACCOUNT query returned empty list/None")
    except Exception as e:
        res["errors"].append(f"ACCOUNT query error: {e}")

    # 2. POSITION
    try:
        pos_list = get_trade_detail_data(ACCOUNT_ID, ACCOUNT_TYPE, "POSITION")
        if pos_list:
            res["position_count"] = len(pos_list)
            for p in pos_list[:10]:
                res["positions_sample"].append(
                    _safe_attrs(
                        p,
                        [
                            "m_strInstrumentID",
                            "m_strExchangeID",
                            "m_strInstrumentName",
                            "m_nVolume",
                            "m_nCanUseVolume",
                            "m_dOpenPrice",
                            "m_dMarketValue",
                            "m_dFloatProfit",
                        ],
                    )
                )
    except Exception as e:
        res["errors"].append(f"POSITION query error: {e}")

    # 3. ORDER (today's orders, read-only)
    try:
        ord_list = get_trade_detail_data(ACCOUNT_ID, ACCOUNT_TYPE, "ORDER")
        res["order_count"] = len(ord_list) if ord_list else 0
    except Exception as e:
        res["errors"].append(f"ORDER query error: {e}")

    return res


def _test_local_disk_io(payload):
    out = {"ok": False, "path": LOCAL_PROBE_FILE, "fallback_path": None, "error": None}
    candidates = [
        LOCAL_PROBE_FILE,
        os.path.join(os.path.expanduser("~"), "qmt_smoke_probe.json"),
    ]
    for path in candidates:
        try:
            d = os.path.dirname(path)
            if d and not os.path.exists(d):
                os.makedirs(d, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            with open(path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if loaded.get("smoke_tag") == "CICCWM_BIGQMT_READONLY_OK":
                out["ok"] = True
                out["path"] = path
                return out
        except Exception as e:
            out["error"] = f"{path}: {e}"
    return out


def _test_outbound_http():
    """Read-only HTTP/HTTPS probe (Feishu OpenAPI host + Tencent public quote)."""
    import urllib.request

    targets = [
        ("feishu_https", "https://open.feishu.cn/open-apis/"),
        ("tencent_quote_http", "http://qt.gtimg.cn/q=sh000001"),
    ]
    results = {}
    for name, url in targets:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "QMT-SmokeTest/1.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                code = resp.getcode()
                snippet = resp.read(80).decode("gbk", errors="ignore").replace("\n", " ")
                results[name] = {"ok": True, "status": code, "snippet": snippet[:60]}
        except Exception as e:
            # HTTP 404/405 from Feishu root still proves outbound HTTPS TCP+TLS succeeded!
            err_str = str(e)
            tls_reached = ("HTTP Error 40" in err_str) or ("HTTP Error 4" in err_str)
            results[name] = {"ok": tls_reached, "error": err_str[:160]}
    return results


def _run_smoke_once(ContextInfo, trigger_src):
    if getattr(ContextInfo, "_smoke_done", False):
        return
    ContextInfo._smoke_done = True

    print("=" * 68)
    print(f"[QMT_SMOKE_START] trigger={trigger_src} | ZERO-ORDER READ-ONLY MODE")
    print("=" * 68)
    report = {
        "smoke_tag": "CICCWM_BIGQMT_READONLY_OK",
        "trigger": trigger_src,
    }
    try:
        report["runtime"] = _test_runtime()
        print("[1/4 RUNTIME]", json.dumps(report["runtime"], ensure_ascii=False))
    except Exception:
        report["runtime_err"] = traceback.format_exc()
        print("[1/4 RUNTIME ERR]", report["runtime_err"])

    try:
        report["account_readonly"] = _test_account_readonly()
        print("[2/4 ACCOUNT_18890995]", json.dumps(report["account_readonly"], ensure_ascii=False))
    except Exception:
        report["account_err"] = traceback.format_exc()
        print("[2/4 ACCOUNT ERR]", report["account_err"])

    try:
        report["outbound_http"] = _test_outbound_http()
        print("[3/4 OUTBOUND_HTTP]", json.dumps(report["outbound_http"], ensure_ascii=False))
    except Exception:
        report["http_err"] = traceback.format_exc()
        print("[3/4 OUTBOUND_HTTP ERR]", report["http_err"])

    try:
        report["local_disk_io"] = _test_local_disk_io(report)
        print("[4/4 LOCAL_DISK_IO]", json.dumps(report["local_disk_io"], ensure_ascii=False))
    except Exception:
        report["disk_err"] = traceback.format_exc()
        print("[4/4 LOCAL_DISK_IO ERR]", report["disk_err"])

    print("=" * 68)
    print("[QMT_SMOKE_DONE] ZERO ORDERS PLACED.")
    print("=" * 68)


def init(ContextInfo):
    ContextInfo._smoke_done = False
    try:
        ContextInfo.set_account(ACCOUNT_ID)
    except Exception as e:
        print(f"[INIT] set_account note: {e}")
    # Execute immediately in init so smoke test works even after market close (15:00+)
    _run_smoke_once(ContextInfo, "init")


def handlebar(ContextInfo):
    # Fallback trigger only if init did not run or needed bar context
    _run_smoke_once(ContextInfo, "handlebar")
