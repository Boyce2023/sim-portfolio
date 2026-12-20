"""Antigravity run_workflow script for Pick Mode 1 batch screening (38-stock backlog).

Usage via run_workflow tool:
  run_workflow(
      ScriptPath="/Users/huaichuaibeimeng/claude-projects/sim-portfolio/scripts/us_ops/pick_mode1_batch_workflow.py",
      Args={"tickers": ["STX", "GE", "HWM"], "batch_size": 6},
      Description="Mode 1 batch screening with V4 + Form 4 + semantic_vault"
  )
"""
import json
import os
from pathlib import Path

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "output" / "us_research_backlog_20261207" / "mode1_cards"
OUT_DIR.mkdir(parents=True, exist_ok=True)

raw_tickers = args.get("tickers", [])
tickers = list(dict.fromkeys(str(t).strip().upper() for t in raw_tickers if str(t).strip()))
batch_size = max(1, int(args.get("batch_size", 6)))
out_json = Path(args.get("out_json", str(OUT_DIR / "mode1_batch_latest.json")))
out_json.parent.mkdir(parents=True, exist_ok=True)

CARD_SCHEMA = {
    "type": "object",
    "properties": {
        "ticker": {"type": "string"},
        "v4_score": {"type": ["number", "null"]},
        "v4_rank": {"type": ["integer", "null"]},
        "ssot_status": {"type": "string"},
        "stale_priority": {"type": "string"},
        "bottleneck": {"type": "string"},
        "g_source": {"type": "string"},
        "form4_signal": {"type": "string"},
        "falsification": {"type": "string"},
        "verdict": {"type": "string", "enum": ["GO_RESEARCH", "WATCH_RADAR", "NO_GO"]},
    },
    "required": [
        "ticker", "ssot_status", "stale_priority", "bottleneck", "g_source",
        "form4_signal", "falsification", "verdict",
    ],
}


def build_prompt(ticker: str) -> str:
    return (
        f"Execute Mode 1 US equity screen for {ticker} (strictly no A-share yfinance).\n"
        f"1. Run /opt/homebrew/bin/python3.13 {ROOT}/sim-portfolio/scripts/us_ops/us_fact_pack_cli.py "
        f"--tickers {ticker} --role pick (reads domain='us' cache for V4, XBRL, price, SSOT, stale_flag).\n"
        f"2. Call sec-edgar MCP analyze_form4_transactions(identifier='{ticker}', days=90, limit=15); "
        f"separate open-market P/S from tax-withholding F.\n"
        f"3. Run /opt/homebrew/bin/python3.13 {ROOT}/sim-portfolio/scripts/us_ops/us_transcript_search_cli.py "
        f"search '{ticker} bottleneck' --top 5 (LOCATE ONLY — if any hit is relevant to guidance/bottleneck/bear case, "
        f"MUST read the full original source file/section via read_file before drawing any conclusion).\n"
        f"4. For any IR/earnings URL or 6-K/research PDF under {ROOT}/output/us_research_backlog_20261207/gs_reports/{ticker}/, "
        f"run /opt/homebrew/bin/python3.13 {ROOT}/sim-portfolio/scripts/us_ops/us_mode1_doc_ingest_cli.py web <url> or pdf <path> "
        f"and MUST read the returned full_text_path completely (NEVER judge from preview or partial pages).\n"
        f"5. Verify live price/marketCap via yf quote {ticker} if needed; never use sell-side target prices.\n"
        f"Return concise Chinese fields via finish tool matching schema."
    )


def save_checkpoint(items: list) -> None:
    tmp_path = out_json.with_name(f"{out_json.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, out_json)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


async def run_one(ticker: str) -> dict:
    try:
        card = await agent(
            build_prompt(ticker),
            schema=CARD_SCHEMA,
            role=f"Mode1 {ticker}",
            model="flash",
        )
        if isinstance(card, dict):
            card.setdefault("ticker", ticker)
            return card
        return {
            "ticker": ticker,
            "v4_score": None,
            "v4_rank": None,
            "ssot_status": "ERROR",
            "stale_priority": "ERROR",
            "bottleneck": "",
            "g_source": "",
            "form4_signal": "",
            "falsification": "",
            "verdict": "ERROR",
            "error": f"Unexpected agent result type: {type(card).__name__}",
        }
    except Exception as exc:
        log(f"ERROR {ticker}: {type(exc).__name__}: {exc}")
        return {
            "ticker": ticker,
            "v4_score": None,
            "v4_rank": None,
            "ssot_status": "ERROR",
            "stale_priority": "ERROR",
            "bottleneck": "",
            "g_source": "",
            "form4_signal": "",
            "falsification": "",
            "verdict": "ERROR",
            "error": str(exc),
        }


results_by_ticker = {}
completed_tickers = set()
if out_json.exists():
    try:
        loaded = json.loads(out_json.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            for item in loaded:
                if isinstance(item, dict) and item.get("ticker"):
                    tk = str(item["ticker"]).strip().upper()
                    results_by_ticker[tk] = item
                    if item.get("verdict") != "ERROR":
                        completed_tickers.add(tk)
    except Exception as exc:
        log(f"Warning: failed to load existing checkpoint {out_json}: {exc}")

skipped_tickers = [t for t in tickers if t in completed_tickers]
pending_tickers = [t for t in tickers if t not in completed_tickers]

phase("Mode 1 Batch Fan-Out")
if skipped_tickers:
    log(f"Resuming from {out_json}: skipping {len(skipped_tickers)} completed tickers")
for i in range(0, len(pending_tickers), batch_size):
    chunk = pending_tickers[i : i + batch_size]
    log(f"Batch {i // batch_size + 1}: {chunk}")
    batch_res = await parallel(chunk, run_one)
    for card in batch_res:
        if isinstance(card, dict) and card.get("ticker"):
            results_by_ticker[str(card["ticker"]).strip().upper()] = card
    save_checkpoint(list(results_by_ticker.values()))
    log(f"Checkpointed {len(results_by_ticker)} cards -> {out_json}")

phase("Aggregate")
results = list(results_by_ticker.values())
save_checkpoint(results)

go_list = [r["ticker"] for r in results if r.get("verdict") == "GO_RESEARCH"]
watch_list = [r["ticker"] for r in results if r.get("verdict") == "WATCH_RADAR"]
nogo_list = [r["ticker"] for r in results if r.get("verdict") == "NO_GO"]
err_list = [r["ticker"] for r in results if r.get("verdict") == "ERROR"]
log(f"Saved {len(results)} cards -> {out_json}")
print(json.dumps({"total": len(results), "GO_RESEARCH": go_list, "WATCH_RADAR": watch_list, "NO_GO": nogo_list, "ERROR": err_list}, ensure_ascii=False))
