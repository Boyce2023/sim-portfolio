#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_gate0_pool_and_5m.py — Gate 0 causal px limits, unbiased 4b+/5b+ pool, and 100% 5m builder."""
from __future__ import annotations

import gc, json, os, socket, sys, time
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import baostock as bs
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_abn10d_t1_timing_and_line_20261215"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
ABN_PQ = SIM / "backtests_astock/rd_abn10d_oneboard_veto_20261215/sfc_abn_spaces_2021_2026.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"
M5_ALL_PQ = SIM / "data/all_strategies_5m_complete_pit.parquet"

sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(SIM / "scripts"))
sys.path.insert(0, str(SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit"))
import lib_abn_limits as lal  # noqa: E402
import s44_rules_engine as sre  # noqa: E402
import _fm_pit_audit as fpa  # noqa: E402
import duli_4b_tail_scanner as d4s  # noqa: E402

LOCAL_5M_EXTRA = [
    SIM / "data/wave2_s45_lowopen_5m_pit.parquet",
    SIM / "data/wave2_laiwuying_5m_pit.parquet",
    SIM / "data/wave2_core30_dip_5m_pit.parquet",
    SIM / "data/wave2_intraday_5m_pit.parquet",
    SIM / "data/wave2_astock2_5m_pit.parquet",
    SIM / "data/wave2_paofu_20cm_5m_pit.parquet",
    SIM / "data/cand_5m_bars_v15_complete.parquet",
    SIM / "backtests_astock/open_miss_pullback_audit_20261202/baostock_5m_backfill.parquet",
    SIM / "backtests_astock/rd_intraday_sell_deepening_20261203/_cache/baostock_5m_v231_backfill.parquet",
    SIM / "backtests_astock/rd_v25_overfitting_audit_20261203/_tmp_caches/bs_5m_true_fut.parquet",
    SIM / "backtests_astock/rd_v25_redlight_rebuild_20261203/_cache/bs_5m_rebuild_backfill.parquet",
    SIM / "backtests_astock/rd_v25_all7_human_factor_tribunal_20261203/_cache/bs_5m_4to5_patch.parquet",
    SIM / "backtests_astock/ablation_1to2_price60_20261119/gt60_5m_patch.parquet",
    SIM / "backtests_astock/rd_s44_marathon_20261209/wave1c_abn_and_s4_refine/_cache/abn12_5m_bars.parquet",
    SIM / "backtests_astock/rd_zsxq_intraday_5m_scoring_20261204/_cache/intraday_5m_unbiased.parquet",
    SIM / "backtests_astock2/data_5y/cand_3to4_5m_bars.parquet",
    SIM / "backtests_astock2/rd053_yizi_youzi_leader_hold_20261127/rd053_5m_bars_cache.parquet",
]


def _zt_dt_10(pc: float) -> tuple[float, float]:
    if not np.isfinite(pc) or pc <= 0.0:
        return np.nan, np.nan
    d = Decimal(str(round(pc, 4)))
    zt = float((d * Decimal("1.10")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    dt = float((d * Decimal("0.90")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return zt, dt


def _run_gate0_abn(idx_raw: dict[str, dict[str, float]]) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    sfc_min = pd.read_parquet(SFC_PQ, columns=["date", "code6", "listed_days", "adj_close", "qfq_factor"])
    sfc_min["date"] = sfc_min["date"].astype(str).str[:10]
    sfc_min["code6"] = sfc_min["code6"].astype(str).str.zfill(6)
    cal = sorted(sfc_min["date"].unique().tolist())
    sfc_min = sfc_min[sfc_min["code6"].str[:2].isin(["60", "00", "30", "68"])].copy()
    sfc_min = sfc_min.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)

    abn = lal.compute_causal_abn_with_limits(sfc_min, cal, idx_raw)
    ref_abn = pd.read_parquet(ABN_PQ, columns=["date", "code6", "sp10", "sp30"]).sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    assert len(abn) == len(ref_abn)
    sp10_diff = float(np.max(np.abs(abn["sp10"].to_numpy() - ref_abn["sp10"].to_numpy())))
    sp30_diff = float(np.max(np.abs(abn["sp30"].to_numpy() - ref_abn["sp30"].to_numpy())))
    del ref_abn

    # Truncation check <= 2024-12-31
    sfc_cut = sfc_min[sfc_min["date"] <= "2024-12-31"].reset_index(drop=True)
    abn_cut = lal.compute_causal_abn_with_limits(sfc_cut, [d for d in cal if d <= "2024-12-31"], idx_raw)
    m24 = abn["date"] <= "2024-12-31"
    px93_trunc = float(np.max(np.abs(abn.loc[m24, "px_93"].to_numpy() - abn_cut["px_93"].to_numpy())))
    px100_trunc = float(np.max(np.abs(abn.loc[m24, "px_100"].to_numpy() - abn_cut["px_100"].to_numpy())))
    del sfc_cut, abn_cut, sfc_min
    gc.collect()

    # Spot-check 30 rows against s44_rules_engine.compute_abn_spaces_with_reset
    pool_sp = abn[(abn["date"] >= "2025-01-01") & (abn["sp10"] < 99.0)]
    s1 = pool_sp.sample(15, random_state=20261215)
    s2 = abn[(abn["date"] >= "2025-01-01") & ((abn["sp10"] <= 12.0) | abn["trig10"])].sample(15, random_state=77)
    spot_df = pd.concat([s1, s2], ignore_index=True).drop_duplicates(["date", "code6"])
    spot_rows = []
    max_px93_diff = 0.0
    for r in spot_df.itertuples(index=False):
        res = sre.compute_abn_spaces_with_reset(r.code6, r.date)
        d_px = abs(float(r.px_93) - float(res["px_93_raw"]))
        d_rnd = abs(round(float(r.px_93), 2) - float(res["px_93_limit"]))
        max_px93_diff = max(max_px93_diff, d_px)
        spot_rows.append({
            "sig_date": r.date, "code6": r.code6,
            "vec_px93_raw": round(float(r.px_93), 6), "sre_px93_raw": round(float(res["px_93_raw"]), 6),
            "vec_px93_2dp": round(float(r.px_93), 2), "sre_px93_2dp": float(res["px_93_limit"]),
            "diff_raw": round(d_px, 8), "diff_2dp": round(d_rnd, 6),
            "vec_px95": round(float(r.px_95), 2), "vec_px100": round(float(r.px_100), 2),
        })
    pd.DataFrame(spot_rows).to_csv(OUT_DIR / "gate0_px_spotcheck_30.csv", index=False)

    audit = {
        "as_of_date": cal[-1],
        "n_abn_rows": int(len(abn)),
        "sp10_vs_gate0_max_diff": sp10_diff,
        "sp30_vs_gate0_max_diff": sp30_diff,
        "trunc_241231_px93_diff": px93_trunc,
        "trunc_241231_px100_diff": px100_trunc,
        "sre_px93_spotcheck_n": len(spot_rows),
        "sre_px93_max_raw_diff": round(max_px93_diff, 8),
    }
    assert sp10_diff <= 1e-9 and sp30_diff <= 1e-9
    assert px93_trunc <= 1e-6 and px100_trunc <= 1e-6
    assert max_px93_diff <= 0.01, f"px93 parity fail: {max_px93_diff}"
    print("[Gate0 ABN Parity OK]", json.dumps(audit, ensure_ascii=False), flush=True)
    return abn, cal, audit


def build_candidate_master(abn: pd.DataFrame, cal: list[str], idx_raw: dict[str, dict[str, float]]) -> pd.DataFrame:
    sfc_cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi",
        "is_zt", "is_yizi", "is_dt", "streak", "first_seal_hhmm", "reopen_cnt",
        "reg_risk_10d", "reg_letter_10d", "halt_10d", "tox_90d",
    ]
    sfc = pd.read_parquet(SFC_PQ, columns=sfc_cols)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["code6"].str[:2].isin(["60", "00", "30", "68"])].copy()
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)

    # Market-wide causal T-1 stats (turnover SH+SZ excl BSE, 20d turnover ratio, zt count)
    shsz = sfc[sfc["mkt"].isin(["SH10", "SZ10", "20cm"])]
    mkt_day = shsz.groupby("date", sort=True).agg(
        mkt_amt_yi=("amt_yi", "sum"),
        mkt_zt_cnt=("is_zt", "sum"),
        mkt_max_stk=("streak", "max"),
    ).sort_index()
    mkt_day["mkt_amt_t"] = mkt_day["mkt_amt_yi"] / 10000.0
    mkt_day["mkt_amt_ma20"] = mkt_day["mkt_amt_yi"].rolling(20, min_periods=5).mean()
    mkt_day["mkt_amt_ratio_20d"] = mkt_day["mkt_amt_yi"] / np.maximum(mkt_day["mkt_amt_ma20"], 1e-6)
    c3_map = {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in idx_raw["sh000300"].items()}
    c3_ret = {cal[i]: c3_map[cal[i]] / c3_map[cal[i - 1]] - 1.0 for i in range(1, len(cal)) if cal[i] in c3_map and cal[i - 1] in c3_map and c3_map[cal[i - 1]] > 0}

    # Merge exact causal abn limits on (code6, date)
    assert len(sfc) == len(abn)
    assert (sfc["date"].to_numpy() == abn["date"].to_numpy()).all()
    assert (sfc["code6"].to_numpy() == abn["code6"].to_numpy()).all()
    for c in abn.columns:
        if c not in ("date", "code6"):
            sfc[c] = abn[c].to_numpy()

    # Keep only 10cm stocks that ever reach streak >= 4 (dramatically shrinks memory before shifting!)
    stk4_codes = set(sfc.loc[(sfc["mkt"].isin(["SH10", "SZ10"])) & (sfc["streak"] >= 4), "code6"].unique())
    sub = sfc[sfc["code6"].isin(stk4_codes)].sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    del sfc
    gc.collect()

    g = sub.groupby("code6", sort=False)
    sub["t1_date"] = g["date"].shift(1)
    sub["t1_streak"] = g["streak"].shift(1).fillna(0).astype(int)
    sub["t1_is_zt"] = g["is_zt"].shift(1).fillna(False).astype(bool)
    sub["t1_is_yizi"] = g["is_yizi"].shift(1).fillna(False).astype(bool)
    sub["t1_sp10"] = g["sp10"].shift(1)
    sub["t1_sp30"] = g["sp30"].shift(1)
    sub["t1_amt_yi"] = g["amt_yi"].shift(1)
    sub["t1_turn_pct"] = g["turn_pct"].shift(1)
    sub["t1_qf"] = g["qfq_factor"].shift(1)
    sub["t1_real_free_yi"] = g["real_free_mcap_yi"].shift(1)
    sub["t1_real_turn"] = np.where(sub["t1_real_free_yi"].fillna(0) > 0, sub["t1_amt_yi"] / sub["t1_real_free_yi"] * 100.0, sub["t1_turn_pct"])
    sub["t1_reg_letter"] = g["reg_letter_10d"].shift(1).fillna(0).astype(int)
    sub["t1_halt10"] = g["halt_10d"].shift(1).fillna(0).astype(int)
    sub["t1_tox90"] = g["tox_90d"].shift(1).fillna(False).astype(bool)
    for dev in lal.DEVS_TEST:
        tag = int(round(dev * 100))
        sub[f"px10_{tag}_d0"] = g[f"px10_{tag}"].shift(1)
        sub[f"px_{tag}_d0"] = g[f"px_{tag}"].shift(1)
        sub[f"px10_{tag}_d1"] = sub[f"px10_{tag}"]
        sub[f"px_{tag}_d1"] = sub[f"px_{tag}"]
        sub[f"px10_{tag}_d2"] = g[f"px10_{tag}"].shift(-1)
        sub[f"px_{tag}_d2"] = g[f"px_{tag}"].shift(-1)

    for k in range(1, 6):
        sub[f"d{k}_date"] = g["date"].shift(-k)
        for col in ("open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "ret", "open_ret", "amt_yi", "is_zt", "is_yizi", "is_dt"):
            sub[f"d{k}_{col}"] = g[col].shift(-k)

    m_cand = (
        sub["mkt"].isin(["SH10", "SZ10"])
        & (~sub["is_st"].fillna(False))
        & (~sub["name"].astype(str).str.contains("ST", na=False))
        & (sub["listed_days"] > 5)
        & (sub["date"] >= "2021-02-01")
        & sub["t1_is_zt"]
        & (sub["t1_streak"] >= 4)
        & (sub["t1_sp10"] > 0.0)
        & (sub["t1_sp10"] <= 12.0)
        & (sub["open"] > 0.0) & (sub["close"] > 0.0) & (sub["pre_close"] > 0.0) & (sub["amt_yi"] > 0.0)
    )
    cand = sub[m_cand].copy().reset_index(drop=True)
    del sub
    gc.collect()

    # Exact D0..D5 zt/dt px
    z0 = [_zt_dt_10(float(x)) for x in cand["pre_close"]]
    cand["zt_px"] = [x[0] for x in z0]
    cand["dt_px"] = [x[1] for x in z0]
    for k in range(1, 6):
        zk = [_zt_dt_10(float(x)) if pd.notna(x) else (np.nan, np.nan) for x in cand[f"d{k}_pre_close"]]
        cand[f"d{k}_zt_px"] = [x[0] for x in zk]
        cand[f"d{k}_dt_px"] = [x[1] for x in zk]

    # Strict PIT ZDJK & reg_letter & strict_tox
    zd_df = fpa.load_zdjk_records()
    zd_chk = fpa.make_strict_zdjk_checker(zd_df)
    cand["a1_zdjk"] = [zd_chk(str(r.t1_date), str(r.date), str(r.code6)) for r in cand.itertuples(index=False)]
    cand["a1_halt"] = cand["t1_halt10"] > 0
    cand["a2_reg_let"] = cand["t1_reg_letter"] > 0
    cand["a3_sp10_ok"] = cand["t1_sp10"] > 0.0
    cand["a4_sp30_ok"] = cand["t1_sp30"] > 18.0
    tox_flags = []
    tox_cache: dict[str, dict[str, list[str]]] = {}
    for dt_s in sorted(cand["t1_date"].dropna().unique()):
        c_sub = cand.loc[cand["t1_date"] == dt_s, "code6"].unique().tolist()
        tox_cache[dt_s] = d4s._query_duli4b_tox_90d(c_sub, dt_s)
    for r in cand.itertuples(index=False):
        tox_flags.append(bool(tox_cache.get(str(r.t1_date), {}).get(str(r.code6))))
    cand["strict_tox"] = tox_flags
    cand["clean_a14"] = (~cand["a1_zdjk"]) & (~cand["a1_halt"]) & (~cand["a2_reg_let"]) & cand["a3_sp10_ok"] & cand["a4_sp30_ok"]

    # Join T-1 & D0 market context
    cand["t1_mkt_amt_t"] = cand["t1_date"].map(mkt_day["mkt_amt_t"])
    cand["t1_mkt_amt_ratio_20d"] = cand["t1_date"].map(mkt_day["mkt_amt_ratio_20d"])
    cand["t1_mkt_zt_cnt"] = cand["t1_date"].map(mkt_day["mkt_zt_cnt"])
    cand["t1_mkt_max_stk"] = cand["t1_date"].map(mkt_day["mkt_max_stk"])
    cand["d0_mkt_amt_t"] = cand["date"].map(mkt_day["mkt_amt_t"])
    cand["t1_c3_ret"] = cand["t1_date"].map(c3_ret).fillna(0.0)
    cand["d0_c3_ret"] = cand["date"].map(c3_ret).fillna(0.0)
    cand["real_turn"] = np.where(cand["real_free_mcap_yi"].fillna(0) > 0, cand["amt_yi"] / cand["real_free_mcap_yi"] * 100.0, cand["turn_pct"])
    cand["buyable_0925"] = (~cand["is_yizi"].fillna(False)) & (cand["open_ret"] < 0.095)
    return cand


def _extract_valid_5m(pdf: pd.DataFrame, need_set: set[tuple[str, str]], sfc_oc: dict[tuple[str, str], tuple[float, float]], src_tag: str) -> tuple[dict[tuple[str, str], pd.DataFrame], set[tuple[str, str]]]:
    out: dict[tuple[str, str], pd.DataFrame] = {}
    if pdf.empty:
        return out, set()
    cols = pdf.columns
    dcol = "date" if "date" in cols else "dt"
    hcol = "hhmm_int" if "hhmm_int" in cols else "hhmm"
    pdf = pdf.copy()
    pdf["_dt"] = pdf[dcol].astype(str).str[:10]
    pdf["_c6"] = pdf["c6"].astype(str).str.zfill(6)
    pdf["_hh"] = pd.to_numeric(pdf[hcol].astype(str).str.replace(":", "", regex=False), errors="coerce").fillna(0).astype(int)
    keys = list(zip(pdf["_dt"], pdf["_c6"]))
    pdf = pdf[[k in need_set for k in keys]].sort_values(["_dt", "_c6", "_hh"], kind="mergesort")
    for k, grp in pdf.groupby(["_dt", "_c6"], sort=False):
        if len(grp) != 48:
            continue
        so, sc = sfc_oc.get(k, (0.0, 0.0))
        bo, bc = float(grp["open"].iloc[0]), float(grp["close"].iloc[-1])
        if so > 0 and sc > 0 and abs(bo - so) / so <= 0.015 and abs(bc - sc) / sc <= 0.015:
            sub = pd.DataFrame({
                "date": k[0], "c6": k[1],
                "hhmm_int": grp["_hh"].to_numpy(np.int64),
                "open": grp["open"].to_numpy(float),
                "high": grp["high"].to_numpy(float),
                "low": grp["low"].to_numpy(float),
                "close": grp["close"].to_numpy(float),
                "volume": grp["volume"].to_numpy(float),
                "amount": grp["amount"].to_numpy(float),
                "src_5m": src_tag,
            })
            out[k] = sub
    return out, set(out.keys())


def _patch_bs_recv() -> None:
    import baostock.util.socketutil as S
    cons, context = S.cons, S.context
    def send_msg(msg):
        try:
            s = getattr(context, "default_socket", None)
            if s is None: return None
            s.settimeout(12.0)
            s.send(bytes(msg + "\n", encoding="utf-8"))
            rcv = b""
            while rcv[-13:] != b"<![CDATA[]]>\n":
                r = s.recv(8192)
                if not r: raise ConnectionError("baostock closed")
                rcv += r
            hs = bytes.decode(rcv[0:cons.MESSAGE_HEADER_LENGTH])
            ha = hs.split(cons.MESSAGE_SPLIT)
            if ha[1] in cons.COMPRESSED_MESSAGE_TYPE_TUPLE:
                n = int(ha[2])
                return hs + bytes.decode(S.zlib.decompress(rcv[cons.MESSAGE_HEADER_LENGTH:cons.MESSAGE_HEADER_LENGTH + n]))
            return bytes.decode(rcv)
        except Exception:
            return None
    S.send_msg = send_msg


def _fetch_bs_missing(pairs: list[tuple[str, str]], sfc_oc: dict[tuple[str, str], tuple[float, float]]) -> dict[tuple[str, str], pd.DataFrame]:
    out: dict[tuple[str, str], pd.DataFrame] = {}
    if not pairs:
        return out
    by_c: dict[str, list[str]] = {}
    for dt, c6 in pairs:
        by_c.setdefault(c6, []).append(dt)
    socket.setdefaulttimeout(12.0)
    bs.common.contants.BAOSTOCK_SERVER_IP = "114.94.20.42"
    _patch_bs_recv()
    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"baostock login failed: {lg.error_msg}")
    try:
        for c6, dts in sorted(by_c.items()):
            dts = sorted(set(dts))
            # group within 45 calendar days
            buckets: list[tuple[str, str, set[str]]] = []
            s = e = dts[0]
            cur = {dts[0]}
            for d in dts[1:]:
                if (pd.Timestamp(d) - pd.Timestamp(e)).days <= 45:
                    e = d; cur.add(d)
                else:
                    buckets.append((s, e, cur)); s = e = d; cur = {d}
            buckets.append((s, e, cur))
            bc = f"sh.{c6}" if c6.startswith(("60", "68")) else f"sz.{c6}"
            for s_dt, e_dt, t_dts in buckets:
                rows = []
                for att in range(3):
                    try:
                        rs = bs.query_history_k_data_plus(bc, "date,time,open,high,low,close,volume,amount", start_date=s_dt, end_date=e_dt, frequency="5", adjustflag="3")
                        if rs.error_code == "0":
                            while rs.next(): rows.append(rs.get_row_data())
                            break
                        raise RuntimeError(rs.error_msg)
                    except Exception:
                        try: bs.logout()
                        except Exception: pass
                        time.sleep(0.4 * (att + 1)); bs.login()
                if rows:
                    raw_df = pd.DataFrame(rows, columns=["date", "time", "open", "high", "low", "close", "volume", "amount"])
                    raw_df["c6"] = c6
                    raw_df["hhmm_int"] = raw_df["time"].astype(str).str[8:12].astype(int)
                    for col in ("open", "high", "low", "close", "volume", "amount"):
                        raw_df[col] = pd.to_numeric(raw_df[col], errors="coerce").astype(float)
                    got, _ = _extract_valid_5m(raw_df, {(d, c6) for d in t_dts}, sfc_oc, "baostock_fill")
                    out.update(got)
    finally:
        try: bs.logout()
        except Exception: pass
    return out


def build_5m_pool(cand: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    sfc_oc: dict[tuple[str, str], tuple[float, float]] = {}
    need_set: set[tuple[str, str]] = set()
    for r in cand.itertuples(index=False):
        c6 = str(r.code6)
        for pfx in ("", "d1_", "d2_", "d3_"):
            dt_v = getattr(r, f"{pfx}date")
            if pd.notna(dt_v):
                k = (str(dt_v)[:10], c6)
                op_v, cl_v = float(getattr(r, f"{pfx}open")), float(getattr(r, f"{pfx}close"))
                if op_v > 0 and cl_v > 0:
                    need_set.add(k)
                    sfc_oc[k] = (op_v, cl_v)

    need_codes = sorted({c for _, c in need_set})
    bars_map: dict[tuple[str, str], pd.DataFrame] = {}

    # 1) all_strategies_5m_complete_pit.parquet (sole production 5m warehouse)
    m5_all = pq.read_table(M5_ALL_PQ, columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"], filters=[("c6", "in", need_codes)]).to_pandas()
    got_all, all_keys = _extract_valid_5m(m5_all, need_set, sfc_oc, "all_strat")
    bars_map.update(got_all)
    del m5_all
    gc.collect()

    # 2) local union caches
    rem = need_set - set(bars_map.keys())
    local_keys: set[tuple[str, str]] = set()
    for fp in LOCAL_5M_EXTRA:
        if not rem or not fp.exists():
            continue
        cols_av = pq.ParquetFile(fp).schema_arrow.names
        dcol = "date" if "date" in cols_av else "dt"
        hcol = "hhmm_int" if "hhmm_int" in cols_av else "hhmm"
        pdf = pq.read_table(fp, columns=["c6", dcol, hcol, "open", "high", "low", "close", "volume", "amount"], filters=[("c6", "in", sorted({c for _, c in rem}))]).to_pandas()
        got_loc, k_loc = _extract_valid_5m(pdf, rem, sfc_oc, "local_union")
        bars_map.update(got_loc)
        local_keys |= k_loc
        rem -= k_loc
        del pdf
        gc.collect()

    # 3) baostock read-only fill for remaining missing pairs
    rem_list = sorted(need_set - set(bars_map.keys()))
    got_bs = _fetch_bs_missing(rem_list, sfc_oc)
    bars_map.update(got_bs)
    rem_after = sorted(need_set - set(bars_map.keys()))

    cand = cand.copy()
    cand["has_5m_all_d0"] = [(str(r.date), str(r.code6)) in all_keys for r in cand.itertuples(index=False)]
    cand["has_5m_all_d1"] = [(str(r.d1_date)[:10], str(r.code6)) in all_keys if pd.notna(r.d1_date) else False for r in cand.itertuples(index=False)]
    cand["has_5m_full_d0"] = [(str(r.date), str(r.code6)) in bars_map for r in cand.itertuples(index=False)]
    cand["has_5m_full_d1"] = [(str(r.d1_date)[:10], str(r.code6)) in bars_map if pd.notna(r.d1_date) else False for r in cand.itertuples(index=False)]
    cand["has_5m_full_d2"] = [(str(r.d2_date)[:10], str(r.code6)) in bars_map if pd.notna(r.d2_date) else False for r in cand.itertuples(index=False)]

    m5_df = pd.concat(list(bars_map.values()), ignore_index=True) if bars_map else pd.DataFrame()
    stat = {
        "need_pairs_d0_d3": len(need_set),
        "all_strat_hit": len(all_keys),
        "local_union_extra_hit": len(local_keys),
        "baostock_fill_hit": len(got_bs),
        "still_missing_n": len(rem_after),
        "still_missing_sample": rem_after[:10],
    }
    print("[Gate0 5m Build]", json.dumps(stat, ensure_ascii=False), flush=True)
    return cand, m5_df, stat


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    idx_raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))
    abn, cal, audit_abn = _run_gate0_abn(idx_raw)
    cand = build_candidate_master(abn, cal, idx_raw)
    del abn
    gc.collect()

    cand, m5_df, stat_5m = build_5m_pool(cand)
    cand.to_parquet(OUT_DIR / "cand_master.parquet", index=False)
    m5_df.to_parquet(OUT_DIR / "_cache_5m_pool.parquet", index=False)

    # Bias audit csv comparing all_strat vs full 5m coverage on 5b+ sp<=10 buyable_0925
    b5 = cand[(cand["t1_streak"] >= 5) & (cand["t1_sp10"] <= 10.0) & cand["clean_a14"] & cand["buyable_0925"] & cand["d1_close"].notna()].copy()
    b5["o2c1_pct"] = (b5["d1_close"] / b5["d1_qfq_factor"] / (b5["open"] / b5["qfq_factor"]) - 1.0) * 100.0
    b5["c02c1_pct"] = (b5["d1_close"] / b5["d1_qfq_factor"] / (b5["close"] / b5["qfq_factor"]) - 1.0) * 100.0
    bias_rows = []
    for tag, col in [("all_strat_d0", "has_5m_all_d0"), ("all_strat_d1", "has_5m_all_d1"), ("full_5m_d0", "has_5m_full_d0"), ("full_5m_d1", "has_5m_full_d1")]:
        for flag, grp in b5.groupby(col):
            bias_rows.append({
                "source_flag": tag, "present": bool(flag), "n": int(len(grp)),
                "o2c1_mean%": round(float(grp["o2c1_pct"].mean()), 2),
                "o2c1_med%": round(float(grp["o2c1_pct"].median()), 2),
                "c02c1_mean%": round(float(grp["c02c1_pct"].mean()), 2),
                "c02c1_med%": round(float(grp["c02c1_pct"].median()), 2),
            })
    pd.DataFrame(bias_rows).to_csv(OUT_DIR / "gate0_5m_bias_audit.csv", index=False)
    full_audit = {**audit_abn, **stat_5m, "cand_rows": int(len(cand)), "elapsed_sec": round(time.time() - t0, 1)}
    (OUT_DIR / "gate0_audit.json").write_text(json.dumps(full_audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Step0 DONE]", json.dumps(full_audit, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
