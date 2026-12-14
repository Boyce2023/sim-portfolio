#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_relay_scoring.py — Exact PIT T+1 09:25 next-ladder scoring & decomposed vetoes."""
from __future__ import annotations

import datetime
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
W2A = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
W1C = SIM / "backtests_astock/rd_s44_marathon_20261209/wave1c_abn_and_s4_refine"
S7B = SIM / "backtests_astock/rd_s42_zsxq_pit_theme_audit_20261207"
SCRIPTS = SIM / "scripts"
for _p in (W2A, W1C, S7B, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _wave1c_lib as wlib  # noqa: E402
import _s7b_eval_2to3 as e23  # noqa: E402
import astock_attention_pit_helper as ah  # noqa: E402
import fast_2to3_today as f23  # noqa: E402
import fast_4to5_today as f45  # noqa: E402
import live_3to4_v40_engine as l34  # noqa: E402
import replay_helpers as rh  # noqa: E402


def _norm_xq_pid(pid: Any) -> str:
    s = str(pid or "").strip()
    return s[3:] if s.startswith("xq_") else s


def load_2to3_raw_helpers(max_dt: str = "2026-12-03", df_daily: pd.DataFrame | None = None) -> dict[str, Any]:
    """Load read-only PIT lookup tables needed to score ANY 2to3 row (incl. out-of-window)."""
    from _s7b_common import KPL_OLD, load_daily_ashare
    from _s7b_kpl_trackers import build_tracker_2to3

    df_u = df_daily if df_daily is not None else load_daily_ashare("2017-08-01", max_dt)
    tr23 = build_tracker_2to3(KPL_OLD, df_u, max_dt)
    tape = {}
    con_tp = sqlite3.connect(f"file:{SIM / 'data/zt_micro_tape_5y_pit.db'}?mode=ro", uri=True)
    for td, sc, fst, sa, obc in con_tp.execute(
        "SELECT trade_date, sec_code, first_seal_time, seal_amount, open_board_count FROM zt_micro_tape WHERE trade_date <= ?",
        (max_dt,),
    ):
        tape[(str(td)[:10], str(sc)[:6].zfill(6))] = (
            e23._time_to_sec(str(fst or "")),
            float(sa) if sa is not None else np.nan,
            int(obc) if obc is not None else -1,
        )
    con_tp.close()

    df_csrc = pd.read_csv(SIM / "data/csrc_industry_pit_clean.csv", dtype=str).fillna("")
    df_csrc["c6"] = df_csrc["sec_code"].astype(str).str[-6:].str.zfill(6)
    csrc_lu = defaultdict(list)
    for r in df_csrc[["c6", "start_date", "end_date", "industry"]].itertuples(index=False):
        if str(r.start_date) <= max_dt:
            csrc_lu[r.c6].append((str(r.start_date)[:10], str(r.end_date)[:10], str(r.industry)))

    df_tox = pd.read_parquet(SIM / "data/pit_reg_tox_notices_5y_complete.parquet")
    df_tox["c6"] = df_tox["sec_code"].astype(str).str.zfill(6)
    df_tox["pdt"] = df_tox["pub_datetime_cst"].astype(str)
    df_tox = df_tox[df_tox["pdt"] <= f"{max_dt} 09:25:00"].copy()
    return {"tr23": tr23, "tape": tape, "csrc_lu": csrc_lu, "df_tox": df_tox}


def query_xq_ir_reg_batch(pairs: list[tuple[str, str, str]], max_dt: str = "2026-12-03") -> dict[str, dict]:
    """Query strictly < buy_date 09:25:00 Xueqiu count, IR 20d flag, and 10d reg flag for (buy_date, d1_date, c6)."""
    if not pairs:
        return {"xq": {}, "ir": {}, "reg10": {}}
    codes = sorted({c6 for _, _, c6 in pairs})
    ph = ",".join("?" * len(codes))
    xq_ts: dict[str, dict[str, str]] = defaultdict(dict)
    for dbp, sql in [
        (SIM / "data/xueqiu_guba_5y_pit.db", f"SELECT symbol, post_id, created_time_str FROM xueqiu_posts WHERE symbol IN ({ph}) AND created_time_str >= '2021-10-01' AND created_time_str < ?"),
        (SIM / "data/astock_community_5y_pit.db", f"SELECT symbol, post_id, pub_datetime_cst FROM community_posts WHERE source='xueqiu' AND symbol IN ({ph}) AND pub_datetime_cst >= '2021-10-01' AND pub_datetime_cst < ?"),
    ]:
        con = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
        for sym, pid, ts in con.execute(sql, (*codes, f"{max_dt} 09:25:00")):
            c6 = str(sym)[:6].zfill(6)
            npid = _norm_xq_pid(pid)
            if ts and npid not in xq_ts[c6]:
                xq_ts[c6][npid] = str(ts)
        con.close()
    xq_arr = {c6: np.sort(np.array(list(d.values()), dtype=str)) for c6, d in xq_ts.items()}

    ir_ts: dict[str, list[str]] = defaultdict(list)
    for p_ir in (SIM / "backtests_astock2/data_5y/cninfo_ir_qa_5y_pit.db", SIM / "data/cninfo_ir_qa_5y_pit.db"):
        if p_ir.exists():
            con = sqlite3.connect(f"file:{p_ir}?mode=ro", uri=True)
            for sc, pdt in con.execute(f"SELECT sec_code, pub_datetime_cst FROM ir_qa WHERE sec_code IN ({ph}) AND pub_datetime_cst IS NOT NULL AND pub_datetime_cst < ?", (*codes, f"{max_dt} 09:25:00")):
                ir_ts[str(sc)[:6].zfill(6)].append(str(pdt))
            con.close()
    con_n = sqlite3.connect(f"file:{SIM / 'data/cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
    reg_ts: dict[str, list[str]] = defaultdict(list)
    for sc, pdt, ttl in con_n.execute(
        f"SELECT sec_code, pub_datetime_cst, title FROM notices WHERE sec_code IN ({ph}) AND pub_datetime_cst >= '2021-10-01' AND pub_datetime_cst < ?",
        (*codes, f"{max_dt} 09:25:00"),
    ):
        c6, ts_s = str(sc)[:6].zfill(6), str(ttl or "")
        if "活动记录" in ts_s:
            ir_ts[c6].append(str(pdt))
        if f23.REG_RE.search(ts_s) and not f23.REG_BENIGN_EXC.search(ts_s):
            reg_ts[c6].append(str(pdt))
    con_n.close()

    ir_arr = {c6: np.sort(np.array(v, dtype=str)) for c6, v in ir_ts.items()}
    reg_arr = {c6: np.sort(np.array(v, dtype=str)) for c6, v in reg_ts.items()}
    out_xq, out_ir, out_reg = {}, {}, {}
    for bd, d1, c6 in pairs:
        cut = f"{bd} 09:25:00"
        xa = xq_arr.get(c6)
        out_xq[(bd, c6)] = int(np.searchsorted(xa, cut, side="left") - np.searchsorted(xa, f"{d1} 00:00:00", side="left")) if xa is not None else 0
        ia = ir_arr.get(c6)
        ir_lo = f"{(datetime.date.fromisoformat(bd) - datetime.timedelta(days=20)).isoformat()} 00:00:00"
        out_ir[(bd, c6)] = int(np.searchsorted(ia, cut, side="left") - np.searchsorted(ia, ir_lo, side="left") > 0) if ia is not None else 0
        ra = reg_arr.get(c6)
        rg_lo = f"{(datetime.date.fromisoformat(bd) - datetime.timedelta(days=10)).isoformat()} 00:00:00"
        out_reg[(bd, c6)] = int(np.searchsorted(ra, cut, side="left") - np.searchsorted(ra, rg_lo, side="left") > 0) if ra is not None else 0
    return {"xq": out_xq, "ir": out_ir, "reg10": out_reg}


def _csrc_at(csrc_lu: dict, c6: str, sd: str) -> str:
    for s0, e0, ind in csrc_lu.get(c6, []):
        if s0 <= sd <= e0:
            return ind
    return "UNK"


def score_2to3_for_targets(
    targets: list[dict[str, Any]],
    d23: dict[str, Any],
    sfc_lu: dict[tuple[str, str], dict],
    helpers23: dict[str, Any],
    tf_caches_dir: Path,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Exact T+1 09:25 2to3 scoring & decomposed vetoes for any (T1, c6) list."""
    raw23 = pd.read_parquet(SIM / "backtests_astock/clean_2to3_v10_20261117/data_pit/clean_2to3_5y.parquet")
    fa = pd.read_parquet(SIM / "backtests_astock/clean_2to3_v10_20261117/data_pit/factors_a.parquet")
    fb = pd.read_parquet(SIM / "backtests_astock/clean_2to3_v10_20261117/data_pit/factors_b.parquet", columns=["buy_date", "code", "xq_cnt_tot", "ir_has_20d"])
    fc = pd.read_parquet(SIM / "backtests_astock/clean_2to3_v10_20261117/data_pit/factors_c.parquet")
    for dfx in (raw23, fa, fb, fc):
        dfx["buy_date"] = dfx["buy_date"].astype(str).str[:10]
        dfx["code"] = dfx["code"].astype(str).str.zfill(6)
    raw_m = raw23.merge(fa, on=["buy_date", "code"], how="left")
    fc = fc.merge(fb, on=["buy_date", "code"], how="left")
    raw_lu = {(r["buy_date"], r["code"]): r for r in raw_m.to_dict("records")}
    fc_lu = {(r["buy_date"], r["code"]): r for r in fc.to_dict("records")}

    d23_h_lu = {(str(r["dt"])[:10], str(r["c6"]).zfill(6)): r for r in d23["df_h"].to_dict("records")}
    d23_t_lu = {(str(r["dt"])[:10], str(r["c6"]).zfill(6)): r for r in d23["df_tf"].to_dict("records")}

    tr23 = helpers23["tr23"]
    tape, csrc_lu = helpers23["tape"], helpers23["csrc_lu"]
    df_tox = helpers23["df_tox"]
    tox_c6 = defaultdict(list)
    for r in df_tox[["c6", "pdt", "title"]].itertuples(index=False):
        if f23.TOX_RE.search(str(r.title or "")):
            tox_c6[r.c6].append(r.pdt)

    # Batch query xq / ir / reg10 / A1..A4 / sv_org_60d for all targets
    q_triples = []
    abn_pairs = []
    for t in targets:
        t1, t0, c6 = t["t1"], t["t0"], t["c6"]
        rr = raw_lu.get((t1, c6))
        d1_dt = str(rr["d1_date"])[:10] if rr else t["d1_dt"]
        q_triples.append((t1, d1_dt, c6))
        abn_pairs.append((t0, c6))
    xir = query_xq_ir_reg_batch(q_triples)
    abn_df = wlib.compute_pit_abn_for_pairs(sorted(set(abn_pairs)))
    abn_lu = {(str(r["sig_date"])[:10], str(r["code6"]).zfill(6)): r for r in abn_df.to_dict("records")}
    sv_cache: dict[str, dict[str, int]] = {}
    ml_miss_rows = []
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for t in targets:
        t1, t0, c6 = t["t1"], t["t0"], t["c6"]
        rr = raw_lu.get((t1, c6))
        fcr = fc_lu.get((t1, c6))
        d23r = d23_h_lu.get((t1, c6)) or d23_t_lu.get((t1, c6))
        s1_row = sfc_lu.get((t1, c6), {})
        s0_row = sfc_lu.get((t0, c6), {})
        abn = abn_lu.get((t0, c6), {})
        if t0 not in sv_cache:
            sv_cache[t0] = {}
        if c6 not in sv_cache[t0] and t1 >= "2025-01-01":
            sv_cache[t0].update(ah.load_2to3_survey_org60(t0, [c6]))
        sv60 = int(sv_cache[t0].get(c6, 0))
        zdjk = bool(abn.get("zdjk_active", False))
        reg_l10 = int(abn.get("reg_letter_10d", 0) or 0)
        sp10 = float(abn.get("space_10d100_t1", 100.0))
        sp30 = float(abn.get("space_30d200_t1", 200.0))
        out[(t1, c6)] = _eval_one_2to3(
            t, rr, fcr, d23r, s1_row, s0_row, xir, tox_c6, tr23, tape, csrc_lu,
            sv60, zdjk, reg_l10, sp10, sp30, tf_caches_dir, ml_miss_rows,
        )
    if ml_miss_rows:
        df_ml = pd.DataFrame(ml_miss_rows)
        ml_vals = e23._compute_d23_ml_for_extra(df_ml)
        for idx, k in enumerate(zip(df_ml["buy_date"], df_ml["code"])):
            if k in out:
                out[k]["f_ML_cold45"] = float(ml_vals[idx])
                out[k]["score_raw"] += float(ml_vals[idx])
                out[k]["static_score"] += float(ml_vals[idx])
                out[k]["passed_next"] = (not out[k]["veto_any"]) and (out[k]["score_raw"] >= 90.0)
    return out


def _eval_one_2to3(
    t: dict, rr: dict | None, fcr: dict | None, d23r: dict | None,
    s1_row: dict, s0_row: dict, xir: dict, tox_c6: dict, tr23: dict, tape: dict, csrc_lu: dict,
    sv60: int, zdjk: bool, reg_l10: int, sp10: float, sp30: float, tf_caches_dir: Path, ml_miss: list,
) -> dict[str, Any]:
    t1, t0, c6 = t["t1"], t["t0"], t["c6"]
    if t1 >= "2026-11-12":
        fp = tf_caches_dir / f"day_{t0}" / "2to3_premarket_cache.json"
        if fp.exists():
            cands = json.loads(fp.read_text(encoding="utf-8")).get("candidates") or []
            for c in cands:
                if str(c.get("code", "")).zfill(6) == c6:
                    op_r = float(s1_row.get("open_ret", 0.0) or 0.0)
                    buy_ok = bool(not s1_row.get("is_yizi", False) and float(s1_row.get("open", 0.0) or 0.0) > 0 and op_r < 0.097)
                    c_mod = {**c, "zdjk_active": zdjk, "reg_letter_10d": reg_l10, "space_10d100": sp10, "space_30d200": sp30, "sv_org_60d": sv60}
                    ev = f23.evaluate_2to3_candidate(c_mod, op_r, buy_ok)
                    ml_d = float(d23r["ml_d"]) if d23r else 0.0
                    sc_raw = float(ev["score"]) + ml_d
                    v_open_hi = (not buy_ok) or (op_r > 0.025)
                    v_open_lo = op_r < -0.065
                    v_open = v_open_hi or v_open_lo
                    v_prev_yz = bool(c.get("prev_is_yizi", False))
                    v_fund = bool(c.get("has_tox_90d") or c.get("has_reg_10d") or zdjk or reg_l10 > 0 or sp10 <= 0 or sp30 <= 18 or int(c.get("plate_sz", 0)) >= 15 or sv60 >= 20)
                    v_any = v_open or v_prev_yz or v_fund
                    return {
                        "score_raw": sc_raw, "static_score": float(ev["static_score"]) + ml_d,
                        "score_no_open": sc_raw - (5.0 if op_r < 0.0 else 0.0), "f_ML_cold45": ml_d,
                        "open_pct_t1": op_r, "buyable_open_t1": buy_ok, "plate_sz_next": int(c.get("plate_sz", 0)),
                        "veto_open_win": v_open, "veto_open_hi": v_open_hi, "veto_open_lo": v_open_lo,
                        "veto_prev_yizi": v_prev_yz, "veto_fund": v_fund, "veto_any": v_any,
                        "passed_next": (not v_any) and (sc_raw >= 90.0), "veto_reasons": ev["veto_reasons"],
                        "xq_cnt_next": int(c.get("xq_cnt_tot", 0)), "p3b_next": int(c.get("plate_3b_cnt_sd", 0)),
                        "tox_90d": bool(c.get("has_tox_90d")), "reg_10d": bool(c.get("has_reg_10d")), "sv_org_60d": sv60,
                        "a1_a4": bool(zdjk or reg_l10 > 0 or sp10 <= 0 or sp30 <= 18), "src": "tf_cache",
                    }
    assert rr is not None, f"Missing raw23 row for {(t1, c6)}"
    op_r = float(rr["open_pct"])
    buy_ok = bool(rr["buyable_open"])
    v_open_hi = (not buy_ok) or (op_r > 0.025)
    v_open_lo = op_r < -0.065
    v_open = v_open_hi or v_open_lo
    v_prev_yz = bool(rr["prev_is_yizi"])
    d90_lo = f"{(datetime.date.fromisoformat(t1) - datetime.timedelta(days=90)).isoformat()} 00:00:00"
    has_tox = bool(rr["has_tox_90d"]) or any(d90_lo <= p < f"{t1} 09:25:00" for p in tox_c6.get(c6, []))
    has_reg10 = bool(xir["reg10"].get((t1, c6), 0))
    psz = int(rr["plate_sz"])
    v_fund = bool(has_tox or has_reg10 or zdjk or reg_l10 > 0 or sp10 <= 0 or sp30 <= 18 or psz >= 15 or sv60 >= 20)
    v_any = v_open or v_prev_yz or v_fund

    if d23r is not None:
        sc_raw = float(d23r["base_sc"])
        ml_d = float(d23r["ml_d"])
        p5_1 = float(d23r["f_P5_1"])
        xq_c = int(round(-float(d23r["f_P3_1"])))
        p3b_c = int(float(d23r["f_P2_4"]) < 0)
        return {
            "score_raw": sc_raw, "static_score": sc_raw - p5_1, "score_no_open": sc_raw - p5_1,
            "f_ML_cold45": ml_d, "open_pct_t1": op_r, "buyable_open_t1": buy_ok, "plate_sz_next": psz,
            "veto_open_win": v_open, "veto_open_hi": v_open_hi, "veto_open_lo": v_open_lo,
            "veto_prev_yizi": v_prev_yz, "veto_fund": v_fund, "veto_any": v_any,
            "passed_next": (not v_any) and (sc_raw >= 90.0), "veto_reasons": [],
            "xq_cnt_next": int(xir["xq"].get((t1, c6), 0)), "p3b_next": int(rr["plate_3b_cnt_sd"]),
            "tox_90d": has_tox, "reg_10d": has_reg10, "sv_org_60d": sv60,
            "a1_a4": bool(zdjk or reg_l10 > 0 or sp10 <= 0 or sp30 <= 18), "src": "w2a_d23",
        }
    return _eval_2to3_from_raw(
        t, rr, fcr, s0_row, xir, tr23, tape, csrc_lu,
        op_r, buy_ok, v_open, v_open_hi, v_open_lo, v_prev_yz, v_fund, v_any,
        has_tox, has_reg10, psz, sv60, zdjk, reg_l10, sp10, sp30, ml_miss,
    )


def _eval_2to3_from_raw(
    t: dict, rr: dict, fcr: dict | None, s0_row: dict, xir: dict, tr23: dict, tape: dict, csrc_lu: dict,
    op_r: float, buy_ok: bool, v_open: bool, v_open_hi: bool, v_open_lo: bool, v_prev_yz: bool, v_fund: bool, v_any: bool,
    has_tox: bool, has_reg10: bool, psz: int, sv60: int, zdjk: bool, reg_l10: int, sp10: float, sp30: float, ml_miss: list,
) -> dict[str, Any]:
    t1, t0, c6 = t["t1"], t["t0"], t["c6"]
    d1_dt = str(rr["d1_date"])[:10]
    b01 = int(rr.get("b01_hhi_low_q25", 0) or 0)
    t1_sh = float(rr.get("raw_top1_share", 0.0) or 0.0)
    rk_nv = int(rr.get("plate_rk_noev", 99) or 99)
    a22 = int(rr.get("a22_elo_ice_lt95", 0) or 0)
    s_elo = float(tr23["rec_s_elo"].get((t0, c6), 100.0))
    p3b = int(rr.get("plate_3b_cnt_sd", 0) or 0)
    p12, p23, maxb = float(rr["mkt_p12_prev"]), float(rr["mkt_p23_prev"]), int(rr["mkt_maxb_prev"])
    xq = int(fcr["xq_cnt_tot"]) if (fcr is not None and pd.notna(fcr.get("xq_cnt_tot"))) else int(xir["xq"].get((t1, c6), 0))
    ir20 = int(fcr["ir_has_20d"]) if (fcr is not None and pd.notna(fcr.get("ir_has_20d"))) else int(xir["ir"].get((t1, c6), 0))
    d2_lp = float(fcr["d2_low_pct"]) if fcr is not None else float(s0_row.get("low_ret", 0.0) or 0.0)
    tp_info = tape.get((t0, c6))
    oc = int(fcr["d2_open_cnt_tape"]) if (fcr is not None and pd.notna(fcr.get("d2_open_cnt_tape"))) else (tp_info[2] if tp_info else -1)
    sec = float(fcr["d2_seal_sec"]) if (fcr is not None and pd.notna(fcr.get("d2_seal_sec"))) else (tp_info[0] if (tp_info and tp_info[0] is not None) else np.nan)
    sa_v = float(tp_info[1]) if (tp_info and pd.notna(tp_info[1])) else float(rr.get("d2_seal_amt") or 0.0)
    prev_amt = float(rr.get("prev_amt") or 0.0)
    sar = float(fcr["d2_seal_amt_ratio"]) if (fcr is not None and pd.notna(fcr.get("d2_seal_amt_ratio"))) else ((sa_v / prev_amt) if (sa_v > 0 and prev_amt > 0) else np.nan)
    pos20 = float(fcr["pos_20d_d0"]) if (fcr is not None and pd.notna(fcr.get("pos_20d_d0"))) else float(t.get("pos20_d0", 0.5))
    lk = float(s0_row.get("lock_top10_pct") or 0.0)
    rfm = float(s0_row.get("real_free_mcap_yi") or 0.0)
    ay = float(s0_row.get("amt_yi") or 0.0)
    rt = float(fcr["d2_real_turn"]) if (fcr is not None and pd.notna(fcr.get("d2_real_turn"))) else ((ay / rfm * 100.0) if rfm > 0 else float(rr.get("prev_turn") or np.nan))
    pl = str(rr.get("plate", "其他"))
    cs3 = _csrc_at(csrc_lu, c6, t0)[:3]
    is_ma = bool(tr23["rec_stk_ma"].get((t0, c6), False))
    nh = bool(fcr["notice_hard"]) if fcr is not None else bool(t.get("notice_hard", False))
    u1 = bool(e23.HARD_TECH_23_RE.search(pl) and (cs3 in e23.CSRC_PURE_OUTSIDER) and not (nh or is_ma))
    u2 = bool(tr23["rec_own"].get((t0, c6), False))
    u3 = bool(tr23["rec_dying"].get((d1_dt, c6), False))
    u5 = bool(t.get("d1_is_yizi", False))

    d2_wk = (oc >= 1) and (((0.0 if np.isnan(sec) else sec) >= 1800.0) or ((1.0 if np.isnan(sar) else sar) < 0.05))
    d2_fz = (oc == 0) and ((99999.0 if np.isnan(sec) else sec) <= 300.0)
    p4_2 = -16.0 if ((0.0 if np.isnan(sar) else sar) >= 0.25) else (-8.0 if d2_fz else (6.0 if d2_wk else 0.0))
    p4_4 = -8.0 if (30.0 if np.isnan(rt) else rt) < 15.0 else (8.0 if (lk >= 50.0 and 25.0 <= (0.0 if np.isnan(rt) else rt) <= 65.0) else (5.0 if (lk >= 50.0 and 15.0 <= (0.0 if np.isnan(rt) else rt) < 25.0) else 0.0))
    p5_1 = 5.0 if op_r < 0.0 else 0.0
    sc = (
        60.0 + (6.0 if b01 == 1 else (-10.0 if t1_sh >= 0.30 else 0.0))
        + (8.0 if (p12 < 0.18 and p23 < 0.28) else (5.0 if p23 < 0.28 else 0.0))
        + (6.0 if maxb <= 3 else 0.0)
        + (-10.0 if (((rk_nv <= 2) and (psz >= 7)) or (psz >= 12)) else (5.0 if ((3 <= rk_nv <= 7) or (2 <= psz <= 6)) else 0.0))
        + (8.0 if ((a22 == 1) or (s_elo <= 95.0)) else 0.0)
        + (-8.0 if p3b >= 1 else 0.0)
        + (0.0 if xq == 0 else (-18.0 if xq >= 4 else -10.0))
        + (-10.0 if ir20 == 1 else 0.0)
        + (6.0 if d2_lp <= -0.02 else 0.0) + p4_2
        + (6.0 if pos20 <= 0.40 else 0.0) + p4_4
        + (4.0 if u1 else 0.0) + (4.0 if u2 else 0.0) + (-8.0 if u3 else 0.0)
        + (-6.0 if (not np.isnan(sec) and sec >= 12600.0) else 0.0)
        + (-6.0 if u5 else 0.0) + p5_1
    )
    if int(rr["mkt_zt_prev"]) < 45:
        ml_miss.append({"buy_date": t1, "sig_date": t0, "code": c6, "mkt_zt_prev": int(rr["mkt_zt_prev"])})
    return {
        "score_raw": float(sc), "static_score": float(sc - p5_1), "score_no_open": float(sc - p5_1),
        "f_ML_cold45": 0.0, "open_pct_t1": op_r, "buyable_open_t1": buy_ok, "plate_sz_next": psz,
        "veto_open_win": v_open, "veto_open_hi": v_open_hi, "veto_open_lo": v_open_lo,
        "veto_prev_yizi": v_prev_yz, "veto_fund": v_fund, "veto_any": v_any,
        "passed_next": (not v_any) and (sc >= 90.0), "veto_reasons": [],
        "xq_cnt_next": xq, "p3b_next": p3b, "tox_90d": has_tox, "reg_10d": has_reg10, "sv_org_60d": sv60,
        "a1_a4": bool(zdjk or reg_l10 > 0 or sp10 <= 0 or sp30 <= 18), "src": "raw23_rebuilt",
    }


def score_3to4_for_targets(
    targets: list[dict[str, Any]],
    d34: dict[str, Any],
    sfc_lu: dict[tuple[str, str], dict],
    tf_caches_dir: Path,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Exact T+1 09:25 3to4 scoring & decomposed vetoes for any (T1, c6) list."""
    import step0b_build_34_45 as sb34
    cand34 = pd.read_parquet(SIM / "backtests_astock2/data_5y/cand_3to4_enriched54.parquet")
    cand34["dt"] = cand34["buy_date"].astype(str).str[:10]
    cand34["c6"] = cand34["code"].astype(str).str.zfill(6)
    c34_lu = {(r["dt"], r["c6"]): r for r in cand34.to_dict("records")}
    d34_lu = {(str(r["dt"])[:10], str(r["c6"]).zfill(6)): r for r in d34["df_all"].to_dict("records")}
    cal_5y = sorted({dt for dt, _ in sfc_lu.keys()})
    pos_map, xq_map, _ = sb34._compute_pos20_d0_and_xq(cand34, cal_5y)
    abn_df = wlib.compute_pit_abn_for_pairs(sorted({(t["t0"], t["c6"]) for t in targets}))
    abn_lu = {(str(r["sig_date"])[:10], str(r["code6"]).zfill(6)): r for r in abn_df.to_dict("records")}

    out: dict[tuple[str, str], dict[str, Any]] = {}
    for t in targets:
        t1, t0, c6 = t["t1"], t["t0"], t["c6"]
        s1_row = sfc_lu.get((t1, c6), {})
        abn = abn_lu.get((t0, c6), {})
        zdjk = bool(abn.get("zdjk_active", False))
        reg_l10 = int(abn.get("reg_letter_10d", 0) or 0)
        sp10 = float(abn.get("space_10d100_t1", 100.0))
        sp30 = float(abn.get("space_30d200_t1", 200.0))
        if t1 >= "2026-11-12":
            fp = tf_caches_dir / f"day_{t0}" / "3to4_premarket_cache.json"
            if fp.exists():
                obj = json.loads(fp.read_text(encoding="utf-8"))
                env, cands = obj["env"], obj.get("candidates") or []
                for c in cands:
                    if str(c.get("code", "")).zfill(6) == c6:
                        op_r = float(s1_row.get("open_ret", 0.0) or 0.0)
                        buy_ok = bool(not s1_row.get("is_yizi", False) and float(s1_row.get("open", 0.0) or 0.0) > 0 and op_r < 0.097)
                        c2 = {**c, **env, "open_pct": op_r, "buyable_open": buy_ok, "zdjk_active": zdjk, "reg_letter_10d": reg_l10, "space_10d100": sp10, "space_30d200": sp30}
                        ev = l34.score_single_3to4_v40_row(c2)
                        sc_raw = float(ev["cf_score"])
                        v_oh = (not buy_ok) or (op_r > 0.092)
                        v_ol = op_r < 0.030
                        v_obc = int(c.get("open_board_count", 0)) < 1
                        v_fund = bool(c.get("has_tox_notice") or c.get("has_stock_reg") or zdjk or reg_l10 > 0 or sp10 <= 0 or sp30 <= 18 or c.get("prev_is_yizi"))
                        v_any = v_oh or v_ol or v_obc or v_fund
                        out[(t1, c6)] = {
                            "score_raw": sc_raw, "open_pct_t1": op_r, "buyable_open_t1": buy_ok,
                            "veto_open_win": v_oh or v_ol, "veto_open_hi": v_oh, "veto_open_lo": v_ol,
                            "veto_obc0": v_obc, "veto_fund": v_fund, "veto_any": v_any,
                            "passed_next": (not v_any) and (sc_raw >= 90.0), "veto_reasons": ev["veto_reasons"],
                            "a1_a4": bool(zdjk or reg_l10 > 0 or sp10 <= 0 or sp30 <= 18), "src": "tf_cache",
                        }
                        break
            if (t1, c6) in out:
                continue
        r = c34_lu.get((t1, c6))
        if r is None:
            # 2021-11/12 pre-cand34 rows: score using minimal SFC + default fields and mark src="pre2022_approx"
            op_r = float(s1_row.get("open_ret", 0.0) or 0.0)
            buy_ok = bool(not s1_row.get("is_yizi", False) and float(s1_row.get("open", 0.0) or 0.0) > 0 and op_r < 0.097)
            v_oh, v_ol = (not buy_ok) or (op_r > 0.092), op_r < 0.030
            out[(t1, c6)] = {
                "score_raw": np.nan, "open_pct_t1": op_r, "buyable_open_t1": buy_ok,
                "veto_open_win": v_oh or v_ol, "veto_open_hi": v_oh, "veto_open_lo": v_ol,
                "veto_obc0": False, "veto_fund": bool(zdjk or reg_l10 > 0 or sp10 <= 0 or sp30 <= 18),
                "veto_any": v_oh or v_ol or bool(zdjk or reg_l10 > 0 or sp10 <= 0 or sp30 <= 18),
                "passed_next": False, "veto_reasons": ["pre2022_no_cand34"], "a1_a4": False, "src": "pre2022_missing",
            }
            continue
        p20 = pos_map.get((t1, c6), 0.50)
        xq2 = xq_map.get((t1, c6), 0)
        row_in = {**r, "pos20_d0": p20, "xq_cnt_2d": xq2, "zdjk_active": zdjk, "reg_letter_10d": reg_l10, "space_10d100": sp10, "space_30d200": sp30}
        ev = l34.score_single_3to4_v40_row(row_in)
        d34r = d34_lu.get((t1, c6))
        sc_raw = float(d34r["base_sc"]) if d34r is not None else float(ev["cf_score"])
        op_r = float(r["open_pct"])
        buy_ok = bool(r["buyable_open"])
        v_oh = (not buy_ok) or (op_r > 0.092)
        v_ol = op_r < 0.030
        v_obc = int(r.get("open_board_count", 0) or 0) < 1
        v_fund = bool(r.get("has_tox_notice") or r.get("has_stock_reg") or r.get("prev_is_yizi") or zdjk or reg_l10 > 0 or sp10 <= 0 or sp30 <= 18)
        v_any = v_oh or v_ol or v_obc or v_fund
        out[(t1, c6)] = {
            "score_raw": sc_raw, "open_pct_t1": op_r, "buyable_open_t1": buy_ok,
            "veto_open_win": v_oh or v_ol, "veto_open_hi": v_oh, "veto_open_lo": v_ol,
            "veto_obc0": v_obc, "veto_fund": v_fund, "veto_any": v_any,
            "passed_next": (not v_any) and (sc_raw >= 90.0), "veto_reasons": ev["veto_reasons"],
            "a1_a4": bool(zdjk or reg_l10 > 0 or sp10 <= 0 or sp30 <= 18), "src": "w2a_d34" if d34r else "cand34",
        }
    return out


def score_4to5_for_targets(
    targets: list[dict[str, Any]],
    d45: dict[str, Any],
    sfc_lu: dict[tuple[str, str], dict],
    tf_caches_dir: Path,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Exact T+1 09:25 4to5 scoring & decomposed vetoes for any (T1, c6) list."""
    df45m = pd.read_parquet(SIM / "backtests_astock2/p3_deep_100/w2_4to5_enriched_master.parquet")
    df45m["dt"] = df45m["buy_date"].astype(str).str[:10]
    df45m["c6"] = df45m["code"].astype(str).str.zfill(6)
    m45_lu = {(r["dt"], r["c6"]): r for r in df45m.to_dict("records")}
    d45_lu = {(str(r["dt"])[:10], str(r["c6"]).zfill(6)): r for r in d45["df_all"].to_dict("records")}
    abn_df = wlib.compute_pit_abn_for_pairs(sorted({(t["t0"], t["c6"]) for t in targets}))
    abn_lu = {(str(r["sig_date"])[:10], str(r["code6"]).zfill(6)): r for r in abn_df.to_dict("records")}
    holders_raw = json.loads(Path(f45.HOLDERS_PATH).read_text(encoding="utf-8"))
    df_tox = pd.read_parquet(SIM / "data/pit_reg_tox_notices_5y_complete.parquet")
    df_tox = df_tox[df_tox["title"].astype(str).str.contains(f45.TOX_STRICT_RE)].copy()
    df_tox["c6"] = df_tox["sec_code"].astype(str).str.zfill(6)
    df_tox["pdt"] = df_tox["pub_datetime_cst"].astype(str)
    tox_c6 = defaultdict(list)
    for c6_t, pdt_t in zip(df_tox["c6"], df_tox["pdt"]):
        tox_c6[c6_t].append(pdt_t)

    out: dict[tuple[str, str], dict[str, Any]] = {}
    for t in targets:
        t1, t0, c6 = t["t1"], t["t0"], t["c6"]
        s1_row = sfc_lu.get((t1, c6), {})
        abn = abn_lu.get((t0, c6), {})
        zdjk = bool(abn.get("zdjk_active", False))
        reg_l10 = int(abn.get("reg_letter_10d", 0) or 0)
        sp10 = float(abn.get("space_10d100_t1", 100.0))
        sp30 = float(abn.get("space_30d200_t1", 200.0))
        r = m45_lu.get((t1, c6))
        assert r is not None, f"Missing df45m row for {(t1, c6)}"
        op_px = float(s1_row.get("open") or r.get("B6_auc_sweet_2_7_px") or 0.0)
        op_r = float(r.get("open_pct") if pd.notna(r.get("open_pct")) else (s1_row.get("open_ret") or 0.0))
        buy_ok = bool(r.get("buyable_open", False)) and (not bool(s1_row.get("is_yizi", False))) and (op_r < 0.098)
        hr_pit = float(r.get("tighter_headroom_pit", 0.0) or 0.0)
        tight_px = op_px * (1.0 + hr_pit) if op_px > 0 else 99999.0
        h_recs = [x for x in holders_raw.get(c6, []) if isinstance(x, (list, tuple)) and len(x) > 2 and str(x[0]) <= t0]
        lock = float(max(h_recs, key=lambda x: str(x[1]))[2]) if h_recs else float(r.get("lock_top10", 0.0) or 0.0)
        d90_lo = f"{(datetime.date.fromisoformat(t1) - datetime.timedelta(days=90)).isoformat()} 00:00:00"
        has_tox = any(d90_lo <= p <= f"{t1} 09:25:00" for p in tox_c6.get(c6, [])) or bool(r.get("has_tox_strict", False))
        has_reg = bool(r.get("f_s_reg_10d", False) or (float(r.get("has_stock_reg", 0) or 0) > 0))
        blown = bool(r.get("d4_blown_pm_5m", False) or r.get("d4_blown_pm_proxy", False))
        cand_in = {
            **r, "lock_top10": lock, "tight_px": tight_px, "has_tox_strict": has_tox, "has_stock_reg": has_reg,
            "d4_blown_pm": blown, "zdjk_active": zdjk, "reg_letter_10d": reg_l10, "space_10d100": sp10, "space_30d200": sp30,
        }
        ev = f45.score_fixed_4to5_row(
            cand_in, open_px=op_px, open_pct=op_r, is_yizi_open=(not buy_ok),
            is_top1_4b_open=(int(r.get("is_top1_4b_open", 0) or 0) == 1),
            b4_rival_cnt=int(r.get("b4_rival_cnt", 1) or 1), threshold=114,
        )
        d45r = d45_lu.get((t1, c6))
        sc_raw = float(d45r["base_sc"]) if d45r is not None else float(ev["cf_score"])
        v_oh = (not buy_ok) or (op_r > 0.075)
        v_ol = op_r < 0.020
        v_hr = hr_pit < 0.12
        v_fund = bool(has_tox or has_reg or blown or zdjk or reg_l10 > 0 or sp10 <= 0 or sp30 <= 18)
        v_any = v_oh or v_ol or v_hr or v_fund
        out[(t1, c6)] = {
            "score_raw": sc_raw, "open_pct_t1": op_r, "buyable_open_t1": buy_ok, "hr_pit": hr_pit,
            "veto_open_win": v_oh or v_ol, "veto_open_hi": v_oh, "veto_open_lo": v_ol,
            "veto_hr12": v_hr, "veto_d4_blown": blown, "veto_fund": v_fund, "veto_any": v_any,
            "passed_next": (not v_any) and (sc_raw >= 114.0), "gate_status": ev["gate_status"],
            "a1_a4": bool(zdjk or reg_l10 > 0 or sp10 <= 0 or sp30 <= 18), "src": "w2a_d45" if d45r else "df45m",
        }
    return out
