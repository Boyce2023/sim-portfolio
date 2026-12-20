"""Permanent Pick-Domain Regression Suite (Round 2 + Round 4 Red-Team Fixes)."""
import ast
import gzip
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SCRIPTS = ROOT / "sim-portfolio/scripts"
US_OPS = SCRIPTS / "us_ops"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(US_OPS))


def test_01_compile_and_bash_syntax():
    py_files = [
        US_OPS / "us_xbrl_incremental_sync.py",
        US_OPS / "refresh_fundamental_radars.py",
        US_OPS / "us_v4_weekly_refresh.py",
        US_OPS / "us_fundamentals_sync.py",
        SCRIPTS / "us_jump_tracker_daily.py",
        SCRIPTS / "us_price_db_pull.py",
        SCRIPTS / "us_price_db_benchmarks.py",
        SCRIPTS / "us_price_db_refresh_aux.py",
        SCRIPTS / "us_sizing_check.py",
        SCRIPTS / "price_gap_guard.py",
        SCRIPTS / "crawler_http_client.py",
        SCRIPTS / "crawler_policies.py",
        SCRIPTS / "fetch_prices.py",
        SCRIPTS / "health_check.py",
    ]
    r = subprocess.run([sys.executable, "-m", "py_compile", *[str(p) for p in py_files]], capture_output=True, text=True)
    assert r.returncode == 0, f"py_compile failed: {r.stderr}"

    wf = (US_OPS / "pick_mode1_batch_workflow.py").read_text(encoding="utf-8")
    compile(wf, "pick_mode1_batch_workflow.py", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)

    r_sh = subprocess.run(["bash", "-n", str(SCRIPTS / "daily_run.sh")], capture_output=True, text=True)
    assert r_sh.returncode == 0, f"bash -n failed: {r_sh.stderr}"


def test_02_future_end_date_filter_in_companyfacts():
    import us_xbrl_incremental_sync as xsync

    # Synthetic poisoned companyfacts (mirroring PPL=2026-12-31, ORCL=2199-12-31, VICR=6016-06-30)
    fake_cf = {
        "facts": {
            "us-gaap": {
                "LesseeOperatingLeaseLiabilityPaymentsDueAfterYearFive": {
                    "units": {"USD": [
                        {"form": "10-K", "filed": "2021-02-18", "end": "2026-12-31", "val": 100},
                        {"form": "10-K", "filed": "2025-06-20", "end": "2199-12-31", "val": 200},
                        {"form": "10-Q", "filed": "2025-10-28", "end": "6016-06-30", "val": 300},
                    ]}
                },
                "Revenues": {
                    "units": {"USD": [
                        {"form": "10-Q", "filed": "2026-05-08", "end": "2026-03-31", "val": 900},
                    ]}
                },
            }
        }
    }
    with tempfile.TemporaryDirectory() as td:
        gz_p = Path(td) / "poisoned.json.gz"
        with gzip.open(gz_p, "wt", encoding="utf-8") as gz:
            json.dump(fake_cf, gz)
        max_f, max_e = xsync._quick_companyfacts_max_filed_and_end(gz_p)
        assert max_f == "2026-05-08", f"Bad max_f: {max_f}"
        assert max_e == "2026-03-31", f"Future date poisoned max_e: {max_e}"

    # Verify real on-disk PPL / ORCL / VICR companyfacts_gz are no longer poisoned
    for cik in ("0000922224", "0001341439", "0000751978"):
        gz_real = xsync.GZ_DIR / f"CIK{cik}.json.gz"
        if gz_real.exists():
            mf, me = xsync._quick_companyfacts_max_filed_and_end(gz_real)
            assert me <= mf, f"CIK {cik} still poisoned: end={me} > filed={mf}"


def test_03_crawler_compliance_audit_on_us_scripts():
    import verify_crawler_compliance as vcc

    for rel in [
        "sim-portfolio/scripts/us_ops/us_xbrl_incremental_sync.py",
        "sim-portfolio/scripts/us_sizing_check.py",
        "sim-portfolio/scripts/price_gap_guard.py",
        "sim-portfolio/scripts/us_jump_tracker_daily.py",
        "sim-portfolio/scripts/us_price_db_pull.py",
    ]:
        errs = vcc.audit_script(ROOT / rel)
        yf_errs = [e for e in errs if "YF_DOWNLOAD" in e or "THREADS" in e or "MAX_WORKERS" in e]
        assert not yf_errs, f"{rel} failed concurrency/threads audit: {yf_errs}"


def test_04_crawler_429_403_retry_before_trip_and_noproxy():
    import crawler_policies as cp
    import crawler_http_client as chc

    os.environ.pop("NO_PROXY", None)
    os.environ.pop("no_proxy", None)
    import fetch_prices  # noqa: F401
    assert os.environ.get("NO_PROXY") != "*" and os.environ.get("no_proxy") != "*"

    assert "query2.finance.yahoo.com" in cp.DOMAIN_POLICIES
    assert cp.classify_response_block("query1.finance.yahoo.com", 429, body_head="Too Many Requests")[0] == "SOFT_RATE_LIMIT"
    assert cp.classify_response_block("query2.finance.yahoo.com", 403, body_head="Forbidden")[0] == "SOFT_RATE_LIMIT"
    assert cp.classify_response_block("query1.finance.yahoo.com", 403, body_head="<div class='g-recaptcha'></div>")[0] == "INTERACTIVE_CAPTCHA"
    assert cp.classify_response_block("query1.finance.yahoo.com", 403, body_head="Attention Required! | Cloudflare")[0] == "RATE_LIMIT_BLOCK"

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        with mock.patch("crawler_guard_lib.STATE_FP", tdp / "state.json"), mock.patch("crawler_guard_lib.STATE_LOCK_FP", tdp / "state.lock"):
            sess = chc.GuardedHttpSession("query1.finance.yahoo.com", max_retries=2)
            calls = []

            class FakeResp:
                def __init__(self, code, text="ok"):
                    self.status_code, self.text, self.headers = code, text, {"Retry-After": "0"}
                    self.url, self.encoding = "https://query1.finance.yahoo.com/v8/finance/chart/AAPL", "utf-8"

                def close(self):
                    pass

            def fake_req(method, url, **kw):
                calls.append(1)
                return FakeResp(429, "rate limit") if len(calls) == 1 else FakeResp(200, "ok")

            with mock.patch.object(sess._sess, "request", side_effect=fake_req), mock.patch("time.sleep", return_value=None):
                resp = sess.request("GET", "https://query1.finance.yahoo.com/v8/finance/chart/AAPL")
            assert resp.status_code == 200 and len(calls) == 2


def test_05_jump_tracker_single_ticker_pull_and_price_db_contracts():
    import us_jump_tracker_daily as jt

    xmap = jt._load_xbrl_fallback_map()
    assert len(xmap) >= 1320 and any(v.get("q_rev_m") == 0.0 for v in xmap.values())

    with tempfile.TemporaryDirectory() as td:
        orig_pdb = jt.PDB_PRICES_DIR
        try:
            jt.PDB_PRICES_DIR = str(Path(td) / "empty_pdb")
            os.makedirs(jt.PDB_PRICES_DIR, exist_ok=True)
            smap, _ = jt.load_all_prices(["AAPL"], td, dry_run=True)
            assert "AAPL" in smap and not smap["AAPL"].empty
            assert not (Path(td) / "extra_prices.pkl").exists()
        finally:
            jt.PDB_PRICES_DIR = orig_pdb

    # Verify portfolio union + atomic write presence in price_db scripts
    assert "portfolio_state.json" in (SCRIPTS / "us_price_db_pull.py").read_text(encoding="utf-8")
    for fn in ("us_price_db_benchmarks.py", "us_price_db_refresh_aux.py"):
        src = (SCRIPTS / fn).read_text(encoding="utf-8")
        assert "_ensure_local_proxy" in src and "_atomic_to_parquet" in src and "_atomic_to_csv" in src


def test_06_health_check_abs_paths_and_compliance_gates():
    hc_src = (SCRIPTS / "health_check.py").read_text(encoding="utf-8")
    assert "/usr/sbin/sysctl" in hc_src and "/usr/bin/pmset" in hc_src and "/bin/launchctl" in hc_src

    for cmd in [
        [sys.executable, str(SCRIPTS / "test_crawler_guard_edge_cases.py")],
        [sys.executable, str(SCRIPTS / "verify_crawler_compliance.py")],
        [sys.executable, str(ROOT / "infra/verify_manuals.py"), "--owner", "pick"],
        [sys.executable, str(ROOT / "infra/memory_auditor.py")],
    ]:
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, f"Command failed {cmd}: {r.stdout} {r.stderr}"


def test_07_pandera_schemas_and_pit_guards():
    import pandas as pd
    import us_data_schemas as sch

    res = sch.validate_all_pick_outputs()
    assert res["ok"] is True
    assert res["tables"]["xbrl_incremental"]["rows"] > 0
    assert res["tables"]["v4_core_board"]["rows"] >= 700
    assert res["tables"]["v4_discovery_radar"]["rows"] >= 150

    bad_future = pd.DataFrame([{"ticker": "ORCL", "form": "10-Q", "end_dt": "2199-12-31", "filed_dt": "2026-12-10"}])
    try:
        sch.XBRL_INCREMENTAL_SCHEMA.validate(bad_future, lazy=True)
        raise AssertionError("Expected Pandera to reject future end_dt")
    except Exception:
        pass

    bad_dup = pd.DataFrame([
        {"ticker": "NVDA", "form": "10-Q", "end_dt": "2026-10-25", "filed_dt": "2026-12-09"},
        {"ticker": "NVDA", "form": "10-Q", "end_dt": "2026-10-25", "filed_dt": "2026-12-09"},
    ])
    try:
        sch.XBRL_INCREMENTAL_SCHEMA.validate(bad_dup, lazy=True)
        raise AssertionError("Expected Pandera to reject duplicate keys")
    except Exception:
        pass


def test_08_us_fact_pack_cli_and_isolation():
    import us_fact_pack_cli as cli

    r1 = cli.build_fact_packs(["NVDA", "MSFT"], role="pick", refresh=True)
    assert r1["domain"] == "us" and r1["misses"] == 2 and r1["hits"] == 0
    r2 = cli.build_fact_packs(["NVDA", "MSFT"], role="research", refresh=False)
    assert r2["hits"] == 2 and r2["misses"] == 0
    assert r1["packs"]["NVDA"] == r2["packs"]["NVDA"]
    assert len(cli._compact_digest(r2).encode("utf-8")) <= 2048

    try:
        cli._normalize_tickers(["600519"])
        raise AssertionError("A-share code not blocked")
    except ValueError:
        pass
    try:
        cli.build_fact_packs(["NVDA"], role="astock")
        raise AssertionError("Cross-domain role not blocked")
    except PermissionError:
        pass


def test_09_wave3_excel_verify_search_and_doc_ingest():
    import us_jump_tracker_daily as jt
    import us_mode1_doc_ingest_cli as doc_cli
    import us_transcript_search_cli as tr_cli

    v_res = jt.verify_jump_workbook(jt.TARGET_XLSX)
    assert v_res["ok"] is True and v_res["charts_preserved"] is True and v_res["main_rows"] >= 500

    s_res = tr_cli.search_transcripts("NVDA Blackwell HBM", top_k=3)
    assert s_res["domain"] == "us" and s_res["hits_count"] >= 1 and s_res["saved_vs_matched_docs_pct"] >= 90.0

    try:
        doc_cli._guard_us_path("/tmp/astock_notes.pdf")
        raise AssertionError("A-share path not blocked")
    except PermissionError:
        pass
