#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""AST-based P0 crawler compliance gate for all active astock3/workspace web & HTTP crawlers."""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
CORE_CRAWLERS = [
    "sim-portfolio/scripts/crawler_policies.py",
    "sim-portfolio/scripts/crawler_guard_lib.py",
    "sim-portfolio/scripts/crawler_http_client.py",
    "sim-portfolio/scripts/headless_profile_lib.py",
    "sim-portfolio/scripts/tgb_headless_helper.py",
    "sim-portfolio/scripts/tgb_media_ocr.py",
    "sim-portfolio/scripts/sync_tgb_kol_live.py",
    "sim-portfolio/scripts/init_headless_login.py",
    "sim-portfolio/scripts/zsxq_l47_daily_refresh.py",
    "sim-portfolio/backtests_astock/v3_long_term_strategy/zsxq_slow_backfill_md.py",
    "sim-portfolio/backtests_astock/v3_long_term_strategy/v3_zsxq_shadow.py",
    "sim-portfolio/backtests_astock/v3_long_term_strategy/zsxq_media_tools/step1_dl_and_ocr.py",
    "sim-portfolio/scripts/sync_margin_pit_incremental.py",
    "sim-portfolio/scripts/sync_attention_factors_pit.py",
    "sim-portfolio/scripts/sync_notices_db.py",
    "sim-portfolio/scripts/backfill_cninfo_5y_pit.py",
    "sim-portfolio/scripts/run_guba_and_cninfo.py",
    "sim-portfolio/scripts/astock_data_layer.py",
    "sim-portfolio/scripts/rd_incremental_sources.py",
    "sim-portfolio/scripts/rd_master_trading_data_sync.py",
    "sim-portfolio/scripts/cn_price_db_update.py",
    "sim-portfolio/backtests_astock/v3_long_term_strategy/v3_data_feed.py",
    "sim-portfolio/scripts/backfill_6gaps/backfill_gap1_xueqiu.py",
    "sim-portfolio/scripts/backfill_6gaps/backfill_gap2_guba.py",
]

GUARD_REQUIRED_DOMAINS = (
    "www.tgb.cn", "image.tgb.cn", "wx.zsxq.com", "images.zsxq.com",
    "xueqiu.com", "guba.eastmoney.com", "datacenter-web.eastmoney.com",
    "np-anotice-stock.eastmoney.com", "reportapi.eastmoney.com",
)
HIGH_RISK_MAX_WORKERS = {
    "sync_margin_pit_incremental.py": 2,
    "sync_attention_factors_pit.py": 2,
    "sync_notices_db.py": 2,
    "backfill_cninfo_5y_pit.py": 2,
    "step1_dl_and_ocr.py": 2,
    "backfill_gap2_guba.py": 2,
    "cn_price_db_update.py": 4,
    "v3_data_feed.py": 2,
}


def audit_source(src: str, filename: str = "<string>") -> list[str]:
    p = Path(filename)
    errs: list[str] = []
    try:
        tree = ast.parse(src, filename=str(p))
    except SyntaxError as exc:
        return [f"P0_SYNTAX_ERR:L{exc.lineno}:{exc.msg}"]

    is_lib = p.name in ("crawler_policies.py", "crawler_guard_lib.py", "crawler_http_client.py")
    skip_d12 = p.name == "astock_data_layer.py" or p.name.startswith("us_")
    # 1. Forbidden patterns
    if "ssl._create_unverified_context" in src:
        errs.append("P0_TLS_UNVERIFIED_CONTEXT")
    if "networkidle" in src:
        errs.append("P0_FORBIDDEN_NETWORKIDLE")
    if "AutomationControlled" in src:
        errs.append("P0_FORBIDDEN_STEALTH_FLAG")
    if "Promise.all" in src and not is_lib:
        errs.append("P0_FORBIDDEN_PROMISE_ALL")
    if "turbo_mode=True" in src:
        errs.append("P0_FORBIDDEN_TURBO_MODE")
    if not is_lib and re.search(r'"User-Agent"\s*:\s*"Mozilla/5\.0"', src):
        errs.append("P0_TRUNCATED_BOT_UA")
    if "launch_persistent_context" in src and "browser_profile_lock" not in src:
        errs.append("P0_UNPROTECTED_PERSISTENT_PROFILE")
    # 1b. Buwen 2026-12-11 hard rule: Taoguba MUST use pure anonymous incognito (ZERO Chrome CDP, ZERO persistent login profile)
    if not is_lib and "www.tgb.cn" in src:
        if "127.0.0.1:3456" in src:
            errs.append("P0_TGB_CHROME_CDP_FORBIDDEN")
        if p.name == "headless_profile_lib.py":
            for nd in tree.body:
                if isinstance(nd, ast.FunctionDef) and nd.name == "tgb_fetch_headless":
                    for sub in ast.walk(nd):
                        if (isinstance(sub, ast.Attribute) and sub.attr == "launch_persistent_context") or (isinstance(sub, ast.Name) and sub.id == "PROFILE_DIR"):
                            errs.append("P0_TGB_PERSISTENT_PROFILE_FORBIDDEN")
                            break
        elif "launch_persistent_context" in src:
            errs.append("P0_TGB_PERSISTENT_PROFILE_FORBIDDEN")

    # 2. High-risk domains must wire crawler_guard_lib or crawler_http_client
    if not is_lib and p.name not in ("tgb_headless_helper.py", "init_headless_login.py"):
        if any(d in src for d in GUARD_REQUIRED_DOMAINS):
            if ("crawler_guard_lib" not in src) and ("crawler_http_client" not in src) and ("headless_profile_lib" not in src):
                errs.append("P0_MISSING_CRAWLER_GUARD")

    # 3. AST checks: D12 yfinance, yf.download threads cap, verify=False, missing timeout, over-limit ThreadPoolExecutor
    yf_mod_aliases: set[str] = {"yf", "yfinance"}
    yf_dl_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] == "yfinance":
                    yf_mod_aliases.add(a.asname or a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "yfinance":
            for a in node.names:
                if a.name == "download":
                    yf_dl_aliases.add(a.asname or "download")

    cap = HIGH_RISK_MAX_WORKERS.get(p.name)
    for node in ast.walk(tree):
        if not skip_d12 and isinstance(node, ast.Import) and any(a.name.split(".")[0] == "yfinance" for a in node.names):
            errs.append(f"P0_D12_YFINANCE:L{node.lineno}")
        if not skip_d12 and isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "yfinance":
            errs.append(f"P0_D12_YFINANCE:L{node.lineno}")
        if isinstance(node, ast.Call):
            fn = node.func.attr if isinstance(node.func, ast.Attribute) else (node.func.id if isinstance(node.func, ast.Name) else "")
            kw = {k.arg: k.value for k in node.keywords if k.arg}
            is_yf_dl = (
                (fn == "download" and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id in yf_mod_aliases)
                or (isinstance(node.func, ast.Name) and node.func.id in yf_dl_aliases)
            )
            if is_yf_dl:
                tv = kw.get("threads")
                if tv is None and len(node.args) >= 5:
                    tv = node.args[4]
                has_star_kwargs = any(k.arg is None for k in node.keywords)
                if tv is None and not has_star_kwargs:
                    errs.append(f"P0_YF_DOWNLOAD_DEFAULT_UNBOUNDED_THREADS(missing_threads):L{node.lineno}")
                elif isinstance(tv, ast.Constant):
                    if tv.value is True:
                        errs.append(f"P0_YF_DOWNLOAD_UNBOUNDED_THREADS(True):L{node.lineno}")
                    elif isinstance(tv.value, int) and not isinstance(tv.value, bool) and tv.value > 3:
                        errs.append(f"P0_YF_DOWNLOAD_THREADS_OVER_CAP({tv.value}>3):L{node.lineno}")
            if fn in ("get", "post", "put", "delete", "request", "urlopen"):
                if "verify" in kw and isinstance(kw["verify"], ast.Constant) and kw["verify"].value is False:
                    errs.append(f"P0_VERIFY_FALSE:L{node.lineno}")
                is_direct_http = (fn == "urlopen")
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    if node.func.value.id in ("requests", "httpx"):
                        is_direct_http = True
                if is_direct_http and "timeout" not in kw and not (fn == "urlopen" and len(node.args) >= 3):
                    errs.append(f"P0_MISSING_TIMEOUT:L{node.lineno}")
            if cap is not None and fn == "ThreadPoolExecutor":
                mw = kw.get("max_workers")
                if isinstance(mw, ast.Constant) and isinstance(mw.value, int) and mw.value > cap:
                    errs.append(f"P0_POOL_OVER_CAP({mw.value}>{cap}):L{node.lineno}")
    return errs


def audit_script(rel: str | Path) -> list[str]:
    p = Path(rel) if isinstance(rel, Path) and rel.is_absolute() else (ROOT / rel)
    if not p.exists():
        return [f"P0_MISSING_FILE:{rel}"]
    src = p.read_text(encoding="utf-8", errors="strict")
    return audit_source(src, str(p))


def main() -> int:
    all_errs: dict[str, list[str]] = {}
    for rel in CORE_CRAWLERS:
        e = audit_script(rel)
        if e:
            all_errs[rel] = e
    # Validate state JSON integrity (read-only)
    st_fp = ROOT / "sim-portfolio/data/crawler_guard_state.json"
    if st_fp.exists():
        try:
            obj = json.loads(st_fp.read_text(encoding="utf-8"))
            if not isinstance(obj, dict) or not isinstance(obj.get("domains"), dict):
                all_errs["crawler_guard_state.json"] = ["P0_INVALID_STATE_SCHEMA"]
        except Exception as exc:
            all_errs["crawler_guard_state.json"] = [f"P0_CORRUPT_STATE_JSON:{exc}"]
    print(f"[CRAWLER_COMPLIANCE] scanned={len(CORE_CRAWLERS)} failed_files={len(all_errs)}")
    for k, v in all_errs.items():
        print(f"  FAIL {k}: {v}")
    return 1 if all_errs else 0


if __name__ == "__main__":
    raise SystemExit(main())
