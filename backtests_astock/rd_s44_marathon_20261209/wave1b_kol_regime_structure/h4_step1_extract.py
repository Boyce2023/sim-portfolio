#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""h4_step1_extract.py — Strictly PIT extraction for H4 (SW2 & KPL 09:25 sector yizi + turnover core)."""
from __future__ import annotations
import json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT_DIR))
import _w1b_lib as lib  # noqa: E402


def build_sw2_pit_map(cal: list[str]) -> dict[tuple[str, str], str]:
    sw = pd.read_parquet(lib.SW_PQ)
    sw = sw[sw["sw2"].notna()].copy()
    sw["c6"] = sw["code"].astype(str).str[:6].str.zfill(6)
    sw["sd"] = sw["start_date"].astype(str).str[:10]
    sw["ed"] = sw["end_date"].fillna("9999-12-31").astype(str).str[:10]
    # Build per-code interval list for fast binary lookup
    by_c6: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for r in sw.itertuples(index=False):
        by_c6[r.c6].append((r.sd, r.ed, str(r.sw2)))
    for c6 in by_c6:
        by_c6[c6].sort()
    return by_c6


def attach_sw2_array(dates: np.ndarray, codes: np.ndarray, by_c6: dict) -> np.ndarray:
    res = np.empty(len(dates), dtype=object)
    res[:] = ""
    for i, (dt, c6) in enumerate(zip(dates, codes)):
        ivs = by_c6.get(c6)
        if not ivs:
            continue
        for sd, ed, sw2 in ivs:
            if sd <= dt <= ed:
                res[i] = sw2
    return res


def build_kpl_maps(cal: list[str]) -> tuple[dict[tuple[str, str], list[str]], dict[tuple[str, str], list[str]]]:
    d2i = {d: i for i, d in enumerate(cal)}
    raw_by_dt: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    with open(lib.KPL_JSONL, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            obj = json.loads(ln)
            dt = str(obj.get("date", ""))[:10]
            if dt not in d2i:
                continue
            for p in obj.get("plates", []):
                pn = str(p.get("plate", "")).strip()
                if not pn or pn in ("其他", "新股与次新股", "ST板块"):
                    continue
                for st in p.get("stocks", []):
                    c6 = str(st[0] if isinstance(st, list) else st).strip().split(".")[0].zfill(6)
                    raw_by_dt[dt][c6].add(pn)
    # Accumulate rolling 60 trading days (strictly <= sig_date)
    t1_map: dict[tuple[str, str], list[str]] = {}
    r60_map: dict[tuple[str, str], list[str]] = {}
    win_q: list[dict[str, set[str]]] = []
    cnt_p: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for dt in cal:
        cur = raw_by_dt.get(dt, {})
        for c6, ps in cur.items():
            t1_map[(dt, c6)] = sorted(ps)
            for pn in ps:
                cnt_p[c6][pn] += 1
        win_q.append(cur)
        if len(win_q) > 60:
            old = win_q.pop(0)
            for c6, ps in old.items():
                for pn in ps:
                    cnt_p[c6][pn] -= 1
                    if cnt_p[c6][pn] <= 0:
                        del cnt_p[c6][pn]
        for c6, pdct in cnt_p.items():
            if pdct:
                r60_map[(dt, c6)] = sorted(pdct.keys())
    return t1_map, r60_map


def compute_exits_for_cands(cands: pd.DataFrame, stock_arrays: dict, d2i: dict[str, int]) -> pd.DataFrame:
    ret_d2_30, ret_d2_80, ed_d2, eh_d2 = [], [], [], []
    ret_zt_30, ret_zt_80, ed_zt, eh_zt = [], [], [], []
    ret_d5_30, ret_d5_80, ed_d5, eh_d5 = [], [], [], []
    mtm_d2_80, mtm_zt_80, mtm_d5_80 = [], [], []

    def _sim(arrs: dict, b0: int, mode: str, fee: float) -> tuple[float, str, int, list]:
        dates, ao, ac, is_zt, is_dt, is_yz_dt = arrs["dates"], arrs["ao"], arrs["ac"], arrs["is_zt"], arrs["is_dt"], arrs["is_yz_dt"]
        n = len(dates)
        b_px = float(ao[b0])
        if not np.isfinite(b_px) or b_px <= 0 or b0 + 1 >= n:
            return np.nan, str(dates[b0]), 1500, []
        if mode == "d2":
            sk = b0 + 1
        elif mode == "d5":
            sk = min(b0 + 4, n - 1)
        else:  # zt_ride5
            if not is_zt[b0]:
                sk = b0 + 1
            else:
                sk = b0 + 1
                while sk < min(b0 + 4, n - 1) and is_zt[sk]:
                    sk += 1
        kd = sk
        while kd < n - 1 and is_dt[kd]:
            kd += 1
        if kd > sk and not is_yz_dt[kd]:
            s_px, s_hh = float(ao[kd]), 925
        else:
            s_px, s_hh = float(ac[kd]), 1500
        if not np.isfinite(s_px) or s_px <= 0:
            return np.nan, str(dates[kd]), s_hh, []
        segs, prev_a = [], b_px
        for tk in range(b0, kd + 1):
            dt_s = str(dates[tk])
            if tk < kd:
                cur_a = float(ac[tk]) if np.isfinite(ac[tk]) and ac[tk] > 0 else prev_a
                segs.append([dt_s, float(cur_a / prev_a)])
                prev_a = cur_a
            else:
                segs.append([dt_s, float((s_px * (1.0 - fee)) / prev_a)])
        nr = (s_px / b_px) * (1.0 - fee) - 1.0
        return float(nr), str(dates[kd]), s_hh, segs

    for r in cands.itertuples(index=False):
        arrs = stock_arrays.get(r.code6)
        b0 = arrs["d2i"].get(r.buy_date, -1) if arrs is not None else -1
        if b0 < 0:
            for L in (ret_d2_30, ret_d2_80, ret_zt_30, ret_zt_80, ret_d5_30, ret_d5_80): L.append(np.nan)
            for L in (ed_d2, ed_zt, ed_d5): L.append(r.buy_date)
            for L in (eh_d2, eh_zt, eh_d5): L.append(1500)
            for L in (mtm_d2_80, mtm_zt_80, mtm_d5_80): L.append([])
            continue
        r2_3, ed2, eh2, _ = _sim(arrs, b0, "d2", 0.0030)
        r2_8, _, _, m2_8 = _sim(arrs, b0, "d2", 0.0080)
        rz_3, edz, ehz, _ = _sim(arrs, b0, "zt", 0.0030)
        rz_8, _, _, mz_8 = _sim(arrs, b0, "zt", 0.0080)
        r5_3, ed5, eh5, _ = _sim(arrs, b0, "d5", 0.0030)
        r5_8, _, _, m5_8 = _sim(arrs, b0, "d5", 0.0080)
        ret_d2_30.append(r2_3); ret_d2_80.append(r2_8); ed_d2.append(ed2); eh_d2.append(eh2); mtm_d2_80.append(m2_8)
        ret_zt_30.append(rz_3); ret_zt_80.append(rz_8); ed_zt.append(edz); eh_zt.append(ehz); mtm_zt_80.append(mz_8)
        ret_d5_30.append(r5_3); ret_d5_80.append(r5_8); ed_d5.append(ed5); eh_d5.append(eh5); mtm_d5_80.append(m5_8)

    out = cands.copy()
    out["ret_d2_30"] = ret_d2_30; out["ret_d2_80"] = ret_d2_80; out["ed_d2"] = ed_d2; out["eh_d2"] = eh_d2
    out["ret_zt_30"] = ret_zt_30; out["ret_zt_80"] = ret_zt_80; out["ed_zt"] = ed_zt; out["eh_zt"] = eh_zt
    out["ret_d5_30"] = ret_d5_30; out["ret_d5_80"] = ret_d5_80; out["ed_d5"] = ed_d5; out["eh_d5"] = eh_d5
    out["mtm_d2_80"] = [json.dumps(x) for x in mtm_d2_80]
    out["mtm_zt_80"] = [json.dumps(x) for x in mtm_zt_80]
    out["mtm_d5_80"] = [json.dumps(x) for x in mtm_d5_80]
    return out


def main() -> None:
    t0 = time.time()
    cal, d2i, _ = lib.load_cal_and_c300()
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "open", "high", "low", "close",
        "pre_close", "adj_close", "qfq_factor", "ret", "open_ret", "amt_yi", "turn_pct", "ret_20d",
        "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d", "zdjk_active", "reg_risk_10d", "halt_10d", "tox_90d",
    ]
    df = pq.read_table(lib.SFC_PQ, columns=cols).to_pandas()
    df = df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    df["di"] = df["date"].map(d2i).astype(np.int32)
    df["ao"] = df["open"] / np.where(df["qfq_factor"] > 0, df["qfq_factor"], 1.0)
    df["ac"] = df["adj_close"]
    df["is_yz_dt"] = df["is_dt"] & (df["open"] <= df["low"] + 1e-6) & (df["high"] <= df["low"] + 1e-6)
    lim = np.where(df["mkt"] == "20cm", 1.20, 1.10)
    zt_px = np.floor(df["pre_close"] * lim * 100.0 + 0.5 + 1e-9) / 100.0
    op_thr = np.where(df["mkt"] == "20cm", 0.195, 0.095)
    df["open_is_zt"] = (df["pre_close"] > 0) & (df["open"] >= zt_px - 0.015) & (df["open_ret"] >= op_thr)

    # Strictly PIT T-1 lags
    same_c = df["code6"].eq(df["code6"].shift(1))
    consec = same_c & (df["di"] - df["di"].shift(1) == 1)
    for src, dst in [
        ("date", "sig_date"), ("amt_yi", "t1_amt_yi"), ("is_zt", "t1_is_zt"), ("streak", "t1_streak"),
        ("turn_pct", "t1_turn_pct"), ("ret", "t1_ret"), ("ret_20d", "t1_ret_20d"),
        ("zt_cnt_20d", "t1_zt_cnt_20d"), ("is_yizi", "t1_is_yizi"),
        ("zdjk_active", "t1_zdjk"), ("reg_risk_10d", "t1_reg_risk"), ("halt_10d", "t1_halt"), ("tox_90d", "t1_tox"),
    ]:
        df[dst] = df[src].shift(1).where(consec)

    # Stock array index for fast exit simulation
    stock_arrays = {}
    for c6, g in df.groupby("code6", sort=False):
        dts = g["date"].to_numpy()
        stock_arrays[c6] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "ao": g["ao"].to_numpy(float), "ac": g["ac"].to_numpy(float),
            "is_zt": g["is_zt"].to_numpy(bool), "is_dt": g["is_dt"].to_numpy(bool), "is_yz_dt": g["is_yz_dt"].to_numpy(bool),
        }

    # Filter active trading days with valid T-1 and T
    elig = df[consec & (~df["is_st"]) & (df["listed_days"] >= 10) & df["mkt"].isin(["SH10", "SZ10", "20cm"]) & (df["open"] > 0)].copy()
    print(f"Loaded & lagged in {time.time()-t0:.1f}s | elig={len(elig)}")
    sw_map = build_sw2_pit_map(cal)
    elig["sw2"] = attach_sw2_array(elig["sig_date"].to_numpy(), elig["code6"].to_numpy(), sw_map)
    elig["buyable"] = (~elig["open_is_zt"]) & (~elig["is_yizi"]) & (elig["open_ret"] > -0.095)

    # SW2 stats per (date, sw2)
    sw_e = elig[elig["sw2"] != ""].copy()
    sw_zt = sw_e.groupby(["date", "sw2"], sort=False)["open_is_zt"].sum().rename("sw_opzt")
    sw_e = sw_e.join(sw_zt, on=["date", "sw2"])
    sw_e["sw_rk_all"] = sw_e.groupby(["date", "sw2"], sort=False)["t1_amt_yi"].rank(ascending=False, method="min")
    sw_b = sw_e[sw_e["buyable"]].copy()
    sw_b["sw_rk_buy"] = sw_b.groupby(["date", "sw2"], sort=False)["t1_amt_yi"].rank(ascending=False, method="min")
    sw_hit = sw_b[(sw_b["sw_opzt"] >= 1) & ((sw_b["sw_rk_all"] <= 3) | (sw_b["sw_rk_buy"] <= 3) | (sw_b["t1_amt_yi"] >= 5.0))].copy()
    print(f"SW2 hits={len(sw_hit)} in {time.time()-t0:.1f}s")

    # KPL T-1 and KPL 60D stats
    t1_kpl, r60_kpl = build_kpl_maps(cal)
    kpl_rows = []
    for dt, g in elig.groupby("date", sort=False):
        sd = str(g["sig_date"].iloc[0])
        c6s = g["code6"].to_numpy(); opz = g["open_is_zt"].to_numpy(bool); buyb = g["buyable"].to_numpy(bool)
        amts = g["t1_amt_yi"].to_numpy(float)
        for mode_nm, kmap in [("kpl_t1", t1_kpl), ("kpl_60d", r60_kpl)]:
            p_oz = defaultdict(int); p_all = defaultdict(list); p_buy = defaultdict(list)
            for idx_i, (c6, is_z, is_b, am) in enumerate(zip(c6s, opz, buyb, amts)):
                for pn in kmap.get((sd, c6), ()):
                    if is_z: p_oz[pn] += 1
                    p_all[pn].append((am, idx_i))
                    if is_b: p_buy[pn].append((am, idx_i))
            best_for_idx = {}
            for pn, oz_cnt in p_oz.items():
                if oz_cnt < 1: continue
                sa = sorted(p_all[pn], reverse=True)
                sb = sorted(p_buy[pn], reverse=True)
                rk_a = {ii: rk + 1 for rk, (_, ii) in enumerate(sa)}
                rk_b = {ii: rk + 1 for rk, (_, ii) in enumerate(sb)}
                for am, ii in sb:
                    ra, rb = rk_a.get(ii, 999), rk_b.get(ii, 999)
                    if ra <= 3 or rb <= 3 or am >= 5.0:
                        prev = best_for_idx.get(ii)
                        cand = (oz_cnt, -min(ra, rb), pn, ra, rb)
                        if prev is None or cand > prev:
                            best_for_idx[ii] = cand
            for ii, (oz_cnt, _, pn, ra, rb) in best_for_idx.items():
                kpl_rows.append((dt, c6s[ii], mode_nm, pn, oz_cnt, ra, rb))
    kdf = pd.DataFrame(kpl_rows, columns=["date", "code6", "kmode", "kplate", "k_opzt", "k_rk_all", "k_rk_buy"])
    kt1 = kdf[kdf["kmode"] == "kpl_t1"].drop(columns=["kmode"]).rename(columns={"kplate": "kt1_plate", "k_opzt": "kt1_opzt", "k_rk_all": "kt1_rk_all", "k_rk_buy": "kt1_rk_buy"})
    k60 = kdf[kdf["kmode"] == "kpl_60d"].drop(columns=["kmode"]).rename(columns={"kplate": "k60_plate", "k_opzt": "k60_opzt", "k_rk_all": "k60_rk_all", "k_rk_buy": "k60_rk_buy"})

    # Merge all hits (SW2 | KPL_T1 | KPL_60D)
    key_df = pd.concat([sw_hit[["date", "code6"]], kt1[["date", "code6"]], k60[["date", "code6"]]], ignore_index=True).drop_duplicates()
    base_cols = ["date", "sig_date", "code6", "name", "mkt", "open_ret", "amt_yi", "is_zt", "t1_amt_yi", "t1_is_zt",
                 "t1_streak", "t1_turn_pct", "t1_ret", "t1_ret_20d", "t1_zt_cnt_20d", "t1_zdjk", "t1_reg_risk", "t1_halt", "t1_tox"]
    cands = key_df.merge(elig[base_cols], on=["date", "code6"], how="inner")
    cands = cands.merge(sw_hit[["date", "code6", "sw2", "sw_opzt", "sw_rk_all", "sw_rk_buy"]], on=["date", "code6"], how="left")
    cands = cands.merge(kt1, on=["date", "code6"], how="left")
    cands = cands.merge(k60, on=["date", "code6"], how="left")
    cands = cands.rename(columns={"date": "buy_date"})
    cands = compute_exits_for_cands(cands, stock_arrays, d2i)
    cands.to_parquet(OUT_DIR / "_cache_h4.parquet", index=False)
    print(f"Saved _cache_h4.parquet ({len(cands)} rows) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
