"""Antigravity run_workflow script for Pick Mode 1 batch screening (38-stock backlog).

Usage via run_workflow tool:
  run_workflow(
      ScriptPath="/Users/huaichuaibeimeng/claude-projects/sim-portfolio/scripts/us_ops/pick_mode1_batch_workflow.py",
      Args={"tickers": ["STX", "GE", "HWM"], "batch_size": 6},
      Description="Mode 1 batch screening with V4 + Form 4 + semantic_vault"
  )
"""
import json
from pathlib import Path

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "output" / "us_research_backlog_20261207" / "mode1_cards"
OUT_DIR.mkdir(parents=True, exist_ok=True)

tickers = args.get("tickers", [])
batch_size = int(args.get("batch_size", 6))
out_json = Path(args.get("out_json", str(OUT_DIR / "mode1_batch_latest.json")))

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
        f"1. Read {ROOT}/sim-portfolio/data/us_v4_live/live_buwen_v4_core_board_latest.csv, "
        f"{ROOT}/sim-portfolio/data/us_research_verdicts_ssot.json, and "
        f"{ROOT}/sim-portfolio/data/us_stale_model_priority_latest.json (ticker_flags) for {ticker}.\n"
        f"2. Call sec-edgar MCP analyze_form4_transactions(identifier='{ticker}', days=90, limit=15); "
        f"separate open-market P/S from tax-withholding F.\n"
        f"3. Run /opt/homebrew/bin/python3.13 {ROOT}/infra/google_ai/semantic_vault.py search "
        f"'{ticker} bottleneck' --scope all --exclude-path astock --exclude-path A股 --exclude-path a股 --top 3.\n"
        f"4. Verify live price/marketCap via yf quote {ticker} if needed; never use sell-side target prices.\n"
        f"5. If local GS files exist under {ROOT}/output/us_research_backlog_20261207/gs_reports/{ticker}/, "
        f"use {ROOT}/infra/google_ai/gemini_web_tools.py file-qa for supply bottleneck & G1-G4 only.\n"
        f"Return concise Chinese fields via finish tool matching schema."
    )


phase("Mode 1 Batch Fan-Out")
results = []
for i in range(0, len(tickers), batch_size):
    chunk = tickers[i : i + batch_size]
    log(f"Batch {i // batch_size + 1}: {chunk}")
    batch_res = await parallel(
        chunk,
        lambda t: agent(
            build_prompt(t),
            schema=CARD_SCHEMA,
            role=f"Mode1 {t}",
            model="flash",
        ),
    )
    results.extend(batch_res)

phase("Aggregate")
tmp_path = out_json.with_suffix(".tmp")
tmp_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
tmp_path.replace(out_json)

go_list = [r["ticker"] for r in results if r["verdict"] == "GO_RESEARCH"]
watch_list = [r["ticker"] for r in results if r["verdict"] == "WATCH_RADAR"]
nogo_list = [r["ticker"] for r in results if r["verdict"] == "NO_GO"]
log(f"Saved {len(results)} cards -> {out_json}")
print(json.dumps({"total": len(results), "GO_RESEARCH": go_list, "WATCH_RADAR": watch_list, "NO_GO": nogo_list}, ensure_ascii=False))
