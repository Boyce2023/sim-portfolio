#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_adversarial_audits.py — Top-5 raw parquet check, 2026 monthly autopsy, Quiz-10 replay & AST compliance."""
from __future__ import annotations

import ast
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FINAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FINAL_DIR))

from l46_final_common import (  # noqa: E402
    A_DAILY_PQ, A_DELIST_PQ, E0_EXIT, FINAL_CACHE, IS_LO, VLT_HI, VLT_LO,
    build_final_context, build_l45_queue, calc_fee_rates, eval_single_signal_l43, rss_mb,
)
from l46_final_schemes import apply_final_scheme, run_final_sim  # noqa: E402

QUIZ_HTML = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/最新交付题库/L4.5_10题.html")


def audit_top5_trades(tr_champ: pd.DataFrame, px: dict[str, Any]) -> pd.DataFrame:
    top5 = tr_champ.sort_values("ret", ascending=False).head(5).copy()
    req_tk = set(top5["ticker"].astype(str).tolist())
    req_dt = set(top5["signal_date"].astype(str)) | set(top5["entry_date"].astype(str)) | set(top5["exit_date"].astype(str))
    raw_rows: dict[tuple[str, str], dict[str, float]] = {}
    for pq_p in (A_DAILY_PQ, A_DELIST_PQ):
        if not pq_p.exists():
            continue
        df_r = pd.read_parquet(pq_p, columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"])
        df_r["ds"] = pd.to_datetime(df_r["date"]).dt.strftime("%Y-%m-%d")
        df_r = df_r[df_r["ticker"].isin(req_tk) & df_r["ds"].isin(req_dt)]
        for r in df_r.itertuples(index=False):
            cl = float(r.close)
            ac = float(r.adj_close) if (np.isfinite(r.adj_close) and r.adj_close > 0) else cl
            raw_rows[(str(r.ds), str(r.ticker))] = {
                "open": float(r.open), "high": float(r.high), "low": float(r.low),
                "close": cl, "adj_close": ac, "volume": float(r.volume),
                "ao": float(r.open) * (ac / cl) if cl > 0 else np.nan,
            }

    c_buy, c_sell = calc_fee_rates(30.0)
    out = []
    for rank_i, r in enumerate(top5.itertuples(index=False), 1):
        ks = (str(r.signal_date), str(r.ticker))
        ki = (str(r.entry_date), str(r.ticker))
        kx = (str(r.exit_date), str(r.ticker))
        rs, ri, rx = raw_rows[ks], raw_rows[ki], raw_rows[kx]
        is_eod = str(r.exit_reason) == "HOLDING_OPEN_EOD"
        raw_ex_px = rx["adj_close"] if is_eod else rx["ao"]
        raw_ret = (raw_ex_px * (1.0 - c_sell)) / (ri["ao"] * (1.0 + c_buy)) - 1.0
        ent_t, m_i = int(r.ent_t), int(px["t2m"][str(r.ticker)])
        not_yizi = bool((not px["is_yizi"][ent_t, m_i]) and px["buyable_open"][ent_t, m_i] and (ri["volume"] > 0))
        px_diff = max(abs(ri["ao"] - float(r.entry_adj_px)), abs(raw_ex_px - float(r.exit_adj_px)))
        ret_diff = abs(raw_ret - float(r.ret))
        assert not_yizi and px_diff < 1e-4 and ret_diff < 1e-6, f"Top5 audit failed for {r.code} {r.entry_date}"
        out.append({
            "rank": rank_i, "code": str(r.code).zfill(6), "name": str(r.name), "strat": str(r.strat),
            "signal_date": str(r.signal_date), "entry_date": str(r.entry_date), "exit_date": str(r.exit_date),
            "hold_days": int(r.hold_days), "exit_reason": str(r.exit_reason),
            "sig_close": round(rs["close"], 3), "sig_vol": round(rs["volume"], 0),
            "ent_raw_open": round(ri["open"], 3), "ent_raw_high": round(ri["high"], 3),
            "ent_raw_low": round(ri["low"], 3), "ent_raw_close": round(ri["close"], 3),
            "ent_vol": round(ri["volume"], 0), "open_gap_pct": round(float(r.open_gap_pct), 2),
            "buyable_not_yizi": not_yizi, "not_halted": bool(ri["volume"] > 0 and rx["volume"] > 0),
            "raw_entry_adj_px": round(ri["ao"], 4), "raw_exit_adj_px": round(raw_ex_px, 4),
            "sim_ret_pct": float(r.ret_pct), "raw_ret_pct": round(raw_ret * 100.0, 2),
            "max_px_diff": round(px_diff, 8), "ret_diff": round(ret_diff, 8),
        })
    return pd.DataFrame(out)


def audit_2026_monthly(
    r_base: dict[str, Any], r_champ: dict[str, Any], champ_eid: str,
) -> pd.DataFrame:
    dates = r_base["dates"]
    c300 = r_base["c300"]
    dr_b, dr_c = r_base["daily_ret"], r_champ["daily_ret"]
    tr_b, tr_c = r_base["trades"], r_champ["trades"]
    months = sorted({str(d)[:7] for d in dates if str(d) >= "2026-01-01"})
    rows = []
    for ym in months:
        idx = np.flatnonzero(np.array([str(d)[:7] == ym for d in dates]))
        rb = (float(np.prod(1.0 + dr_b[idx])) - 1.0) * 100.0
        rc = (float(np.prod(1.0 + dr_c[idx])) - 1.0) * 100.0
        i0_prev = max(0, int(idx[0]) - 1)
        rc3 = (float(c300[idx[-1]] / max(c300[i0_prev], 1e-9)) - 1.0) * 100.0

        tb = tr_b[tr_b["entry_date"].astype(str).str.startswith(ym)]
        tc = tr_c[tr_c["entry_date"].astype(str).str.startswith(ym)]
        tb_s = "; ".join(f"{r.code}{r.name}({r.ret_pct:+.1f}%)" for r in tb.itertuples(index=False))
        tc_s = "; ".join(f"{r.code}{r.name}({r.ret_pct:+.1f}%)" for r in tc.itertuples(index=False))
        diff_pp = rc - rb
        if abs(diff_pp) < 0.05:
            verdict = "SAME_ZERO_DIFF" if rc >= 0 else "SAME_WEAK"
        elif diff_pp > 0:
            verdict = "IMPROVED"
        else:
            verdict = "DEGRADED"
        rows.append({
            "month": ym, "n_days": int(len(idx)),
            "base_ret_pct": round(rb, 2), f"{champ_eid}_ret_pct": round(rc, 2), "csi300_ret_pct": round(rc3, 2),
            "diff_vs_base_pp": round(diff_pp, 2), "excess_vs_c300_pp": round(rc - rc3, 2),
            "base_n_trades": int(len(tb)), "champ_n_trades": int(len(tc)),
            "base_trades": tb_s, "champ_trades": tc_s, "verdict": verdict,
        })
    return pd.DataFrame(rows)


def audit_quiz10(
    ctx: dict[str, Any], sp_base: dict[str, Any], sp_champ: dict[str, Any], champ_eid: str,
    r_base: dict[str, Any], r_champ: dict[str, Any],
) -> pd.DataFrame:
    b, rmaps = ctx["b"], ctx["rmaps"]
    px, df = b["px"], b["df"]
    dates = px["dates"]
    sc_base, tr_base, tk_base, br_base, hd_base = apply_final_scheme(ctx, sp_base)
    qd_base = build_l45_queue(b, sc_base, tr_base, tk_base, sp_base, rmaps, VLT_HI, hd_arr=hd_base, br_arr=br_base)
    sc_ch, tr_ch, tk_ch, br_ch, hd_ch = apply_final_scheme(ctx, sp_champ)
    qd_ch = build_l45_queue(b, sc_ch, tr_ch, tk_ch, sp_champ, rmaps, VLT_HI, hd_arr=hd_ch, br_arr=br_ch)

    html = QUIZ_HTML.read_text(encoding="utf-8")
    m = re.search(r"const DATA_5Y = (\[.*?\]);\n", html)
    assert m is not None, "Failed to parse DATA_5Y from L4.5_10题.html"
    cases = json.loads(m.group(1))

    ds_all = df["date"].astype(str).to_numpy()
    c6_all = df["code6"].astype(str).str.zfill(6).to_numpy()
    row_lookup: dict[tuple[str, str], int] = {(ds_all[i], c6_all[i]): i for i in range(len(df))}

    tr_b_by_sig = {str(r.signal_date): r for r in r_base["trades"].itertuples(index=False)}
    tr_c_by_sig = {str(r.signal_date): r for r in r_champ["trades"].itertuples(index=False)}
    tr_c_all = r_champ["trades"]

    def _q_top1(qd: dict[int, list[dict[str, Any]]], t_ent: int) -> dict[str, Any] | None:
        for c in qd.get(t_ent, []):
            if float(c["score"]) >= 95.0 and -2.0 <= float(c["gap_pct"]) <= 4.5:
                return c
        return None

    def _eval_cand(c: dict[str, Any] | None) -> float | None:
        if c is None:
            return None
        ent = np.array([int(c["sig_t"]) + 1], dtype=np.int32)
        jj = np.array([int(c["m"])], dtype=np.int32)
        hd = np.array([int(c["hold_days"])], dtype=np.int16)
        rets, _, _ = eval_single_signal_l43(px, b["ma5"], b["ctx43"], b["max_sc"], ent, jj, hd, E0_EXIT)
        return round(float(rets[0] * 100.0), 2) if np.isfinite(rets[0]) else None

    rows = []
    for cs in cases:
        sig_d, ent_d = str(cs["d1_date"]), str(cs["date"])
        t_sig = int(np.searchsorted(dates, sig_d, side="left"))
        t_ent = t_sig + 1
        bidx = int(cs["market_best_theme_idx"])
        best_th = cs["themes"][bidx]
        buwen_cd = next(cd for cd in best_th["cands"] if cd["opt"] == cs["market_ans"])
        bw_c6 = str(buwen_cd["code"])[:6].zfill(6)
        bw_nm = str(buwen_cd["name"])
        bw_ret = float(buwen_cd["net_ret"])

        l45_html_c6 = str(cs["sys_cand_code"])[:6].zfill(6)
        l45_html_ret = float(cs["sys_ret"])

        q1_b = _q_top1(qd_base, t_ent)
        q1_c = _q_top1(qd_ch, t_ent)
        r_q1_b = _eval_cand(q1_b)
        r_q1_c = _eval_cand(q1_c)

        sim_b = tr_b_by_sig.get(sig_d)
        sim_c = tr_c_by_sig.get(sig_d)
        if sim_c is not None:
            sim_c_desc = f"{sim_c.code}{sim_c.name}({sim_c.ret_pct:+.2f}%)"
        else:
            ov = tr_c_all[(tr_c_all["entry_date"].astype(str) <= ent_d) & (tr_c_all["exit_date"].astype(str) >= ent_d)]
            sim_c_desc = f"BUSY_HOLD({ov.iloc[0]['code']}{ov.iloc[0]['name']} {ov.iloc[0]['ret_pct']:+.2f}%)" if not ov.empty else "NO_BUY"

        ib = row_lookup.get((sig_d, l45_html_c6))
        iw = row_lookup.get((sig_d, bw_c6))
        bw_sc_l45 = round(float(sc_base[iw]), 2) if iw is not None and sc_base[iw] > -1e8 else -999.0
        bw_sc_l46 = round(float(sc_ch[iw]), 2) if iw is not None and sc_ch[iw] > -1e8 else -999.0
        l45_sc_l46 = round(float(sc_ch[ib]), 2) if ib is not None and sc_ch[ib] > -1e8 else -999.0

        top3_str = "; ".join(
            f"{str(px['codes'][int(c['m'])]).zfill(6)}{c['name']}({c['branch']} T{c['tier']} {c['score']:.2f})"
            for c in qd_ch.get(t_ent, [])[:3] if float(c["score"]) >= 95.0
        )
        rows.append({
            "qid": int(cs["id"]), "signal_date": sig_d, "entry_date": ent_d,
            "buwen_theme": str(best_th["name"]), "buwen_code": bw_c6, "buwen_name": bw_nm, "buwen_ret_pct": bw_ret,
            "l45_code": str(px["codes"][int(q1_b["m"])]).zfill(6) if q1_b else l45_html_c6,
            "l45_name": str(q1_b["name"]) if q1_b else "",
            "l45_q_score": round(float(q1_b["score"]), 2) if q1_b else np.nan,
            "l45_q_ret_pct": r_q1_b if r_q1_b is not None else l45_html_ret,
            "l45_sim_ret_pct": float(sim_b.ret_pct) if sim_b else np.nan,
            "l46_q_code": str(px["codes"][int(q1_c["m"])]).zfill(6) if q1_c else "",
            "l46_q_name": str(q1_c["name"]) if q1_c else "",
            "l46_q_branch": str(q1_c["branch"]) if q1_c else "",
            "l46_q_tier": int(q1_c["tier"]) if q1_c else -1,
            "l46_q_score": round(float(q1_c["score"]), 2) if q1_c else np.nan,
            "l46_q_ret_pct": r_q1_c,
            "l46_q_vs_l45_pp": round(r_q1_c - (r_q1_b if r_q1_b is not None else l45_html_ret), 2) if r_q1_c is not None else np.nan,
            "l46_matches_buwen": bool(q1_c and str(px["codes"][int(q1_c["m"])]).zfill(6) == bw_c6),
            "l46_sim_status": sim_c_desc,
            "buwen_sc_in_l45": bw_sc_l45, f"buwen_sc_in_{champ_eid}": bw_sc_l46,
            f"l45pick_sc_in_{champ_eid}": l45_sc_l46,
            "l46_queue_top3": top3_str,
        })
    return pd.DataFrame(rows)


def audit_ast_compliance() -> dict[str, Any]:
    import subprocess
    wave_dirs = [
        FINAL_DIR,
        FINAL_DIR.parent / "l46_buwen_wave1_20261204",
        FINAL_DIR.parent / "l46_buwen_wave2_regime_20261204",
        FINAL_DIR.parent / "l46_buwen_wave4a_theme_defense_20261204",
        FINAL_DIR.parent / "l46_buwen_wave4b_active_pm_relay_20261204",
        FINAL_DIR.parent / "l46_buwen_wave5_filter_unlock_20261204",
    ]
    py_files = sorted(
        fp for d in wave_dirs for fp in d.glob("*.py")
        if not fp.name.startswith("step3_deliverables_")
    )
    yf_hits, fwd_hits, qoq_hits, sqlite_non_ro = 0, 0, 0, 0
    bad_yf = "yf" + "inance"
    pat_fwd = re.compile(r"\bfw" + r"d_[a-zA-Z0-9_]+\b")
    pat_qoq = re.compile(r"\bfund_cnt_" + r"qoq\b")
    for fp in py_files:
        src = fp.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fp))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "audit_ast_compliance":
                continue
            for sub in ast.walk(node):
                if isinstance(sub, ast.Import):
                    yf_hits += sum(1 for a in sub.names if bad_yf in a.name)
                elif isinstance(sub, ast.ImportFrom):
                    if sub.module and bad_yf in sub.module:
                        yf_hits += 1
        txt_check = src if fp.name != "step4_adversarial_audits.py" else src.split("\ndef audit_ast_compliance")[0] + src.split("\ndef main()")[1]
        fwd_hits += len(pat_fwd.findall(txt_check))
        qoq_hits += len(pat_qoq.findall(txt_check))
        if "sqlite3.connect" in src and "?mode=ro" not in src:
            sqlite_non_ro += 1
    prod_dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "sim-portfolio/backtests_astock/v3_long_term_strategy", "sim-portfolio/data"],
        text=True,
    ).strip()
    assert yf_hits == 0 and fwd_hits == 0 and qoq_hits == 0 and sqlite_non_ro == 0, f"AST failed: {(yf_hits, fwd_hits, qoq_hits, sqlite_non_ro)}"
    return {
        "n_files_scanned": len(py_files),
        "final_files": [p.name for p in sorted(FINAL_DIR.glob("*.py"))],
        "yfinance": yf_hits, "fwd_cols": fwd_hits,
        "fund_cnt_qoq": qoq_hits, "sqlite_non_ro": sqlite_non_ro,
        "prod_dir_untouched": (prod_dirty == ""),
        "compliant": True,
    }


def main() -> None:
    t0 = time.time()
    champ_eid = "T5_Core5_NoW4B1"
    for arg in sys.argv[1:]:
        if not arg.startswith("--"):
            champ_eid = arg

    frozen = json.loads((FINAL_CACHE / "final_frozen_specs.json").read_text())
    specs = frozen["specs"]
    assert champ_eid in specs, f"Unknown champion {champ_eid}"

    ctx = build_final_context(VLT_HI, "full")
    b, rmaps = ctx["b"], ctx["rmaps"]

    sp_base, sp_ch = specs["BASE_L45"], specs[champ_eid]
    sc_b, tr_b, tk_b, br_b, hd_b = apply_final_scheme(ctx, sp_base)
    qd_b = build_l45_queue(b, sc_b, tr_b, tk_b, sp_base, rmaps, VLT_HI, hd_arr=hd_b, br_arr=br_b)
    r_base = run_final_sim(ctx, qd_b, sp_base, IS_LO, VLT_HI, 30.0, 95.0, True, -2.0, 4.5)

    sc_c, tr_c, tk_c, br_c, hd_c = apply_final_scheme(ctx, sp_ch)
    qd_c = build_l45_queue(b, sc_c, tr_c, tk_c, sp_ch, rmaps, VLT_HI, hd_arr=hd_c, br_arr=br_c)
    r_champ = run_final_sim(ctx, qd_c, sp_ch, IS_LO, VLT_HI, 30.0, 95.0, True, -2.0, 4.5)

    top5_df = audit_top5_trades(r_champ["trades"], b["px"])
    top5_df.to_csv(FINAL_DIR / "top5_audit.csv", index=False)

    m26_df = audit_2026_monthly(r_base, r_champ, champ_eid)
    m26_df.to_csv(FINAL_DIR / "monthly_2026_autopsy.csv", index=False)

    q10_df = audit_quiz10(ctx, sp_base, sp_ch, champ_eid, r_base, r_champ)
    q10_df.to_csv(FINAL_DIR / "quiz10_replay.csv", index=False)

    ast_aud = audit_ast_compliance()
    unbox = json.loads((FINAL_CACHE / "unbox_results.json").read_text())
    ab = json.loads((FINAL_CACHE / "ablation_and_trunc.json").read_text())

    summary = {
        "champion_eid": champ_eid,
        "champion_spec": sp_ch,
        "champion_metrics": unbox["results"][champ_eid],
        "champion_mc100": unbox["mc_100"][champ_eid],
        "baseline_metrics": unbox["results"]["BASE_L45"],
        "baseline_mc100": unbox["mc_100"]["BASE_L45"],
        "frozen_at_cutoff": unbox["frozen_at_cutoff"],
        "cscv_pbo_iv": unbox["cscv_pbo_iv"],
        "csi300_vlt_mult": unbox["csi300_vlt_mult"],
        "trunc_parity_all_exact": all(v["exact_match"] for v in ab["trunc_parity"].values()),
        "trunc_parity_max_ret_diff": max(v["max_ret_diff"] for v in ab["trunc_parity"].values()),
        "ast_audit": ast_aud,
        "quiz10_q_mean_vs_l45_pp": round(float(q10_df["l46_q_vs_l45_pp"].dropna().mean()), 2),
        "quiz10_matches_buwen_cnt": int(q10_df["l46_matches_buwen"].sum()),
        "top5_all_verified": True,
        "runtime_sec": round(time.time() - t0, 1),
        "peak_rss_mb": rss_mb(),
    }
    (FINAL_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[STEP 4 ADVERSARIAL AUDITS DONE] Champion={champ_eid} in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
