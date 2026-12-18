#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Shared daily/5m execution & D15 metrics simulator for 1to2 next-day untriggered red-close study."""
from __future__ import annotations
import numpy as np
import pandas as pd


def round_px(x: np.ndarray | float) -> np.ndarray | float:
    return np.floor(np.asarray(x, dtype=np.float64) * 100.0 + 0.5) / 100.0


def build_daily_panel(a_daily_path: str, a_delisted_path: str, start_dt: str = "2020-11-01") -> pd.DataFrame:
    cols = ["ticker", "date", "open", "high", "low", "close", "adj_close", "volume", "amount"]
    d1 = pd.read_parquet(a_daily_path, columns=cols)
    d2 = pd.read_parquet(a_delisted_path, columns=cols)
    df = pd.concat([d1, d2], ignore_index=True)
    df["dt"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df[df["dt"] >= start_dt].copy()
    df["c6"] = df["ticker"].astype(str).str.extract(r"(\d{6})")[0].str.zfill(6)
    df = df.sort_values(["c6", "dt"]).drop_duplicates(["c6", "dt"]).reset_index(drop=True)
    df["adjf"] = np.where((df["close"] > 0) & df["adj_close"].notna() & (df["adj_close"] > 0), df["adj_close"] / df["close"], 1.0)
    return df


def sim_exit_returns(panel: pd.DataFrame, trades: pd.DataFrame, buy_px_col: str, buy_dt_col: str = "d3_dt") -> pd.DataFrame:
    """Compute D4_OPEN, S1TO2_STD (with ZT hold + yizi-DT defer), and D4_CLOSE gross returns (adjf-aligned)."""
    if trades.empty:
        return trades.copy()
    # Build fast per-code arrays
    need = set(trades["c6"].astype(str).str.zfill(6))
    sub = panel[panel["c6"].isin(need)].sort_values(["c6", "dt"])
    stk: dict[str, dict] = {}
    for c6, grp in sub.groupby("c6", sort=False):
        dts = grp["dt"].to_numpy()
        idx_map = {d: i for i, d in enumerate(dts)}
        stk[c6] = {
            "dts": dts, "idx": idx_map,
            "o": grp["open"].to_numpy(float), "h": grp["high"].to_numpy(float),
            "l": grp["low"].to_numpy(float), "c": grp["close"].to_numpy(float),
            "af": grp["adjf"].to_numpy(float),
        }

    r_d4o, r_std, r_d4c, ex_dts, ex_reasons, d3_zt_flags, dt_defers = [], [], [], [], [], [], []
    for row in trades.itertuples(index=False):
        c6 = str(row.c6).zfill(6)
        bdt = str(getattr(row, buy_dt_col))
        bpx = float(getattr(row, buy_px_col))
        info = stk.get(c6)
        if info is None or bdt not in info["idx"] or not np.isfinite(bpx) or bpx <= 0:
            r_d4o.append(np.nan); r_std.append(np.nan); r_d4c.append(np.nan)
            ex_dts.append(""); ex_reasons.append("MISSING"); d3_zt_flags.append(False); dt_defers.append(False)
            continue
        i = info["idx"][bdt]
        n = len(info["dts"])
        if i + 1 >= n:
            r_d4o.append(np.nan); r_std.append(np.nan); r_d4c.append(np.nan)
            ex_dts.append(""); ex_reasons.append("NO_NEXT"); d3_zt_flags.append(False); dt_defers.append(False)
            continue

        af_b = info["af"][i]
        # D3 ZT check vs D2 close (adjf-aligned)
        pre_d3 = info["c"][i - 1] * info["af"][i - 1] / af_b if i > 0 else np.nan
        zt_d3 = float(round_px(pre_d3 * 1.10)) if np.isfinite(pre_d3) else np.inf
        is_d3_zt = (info["c"][i] >= zt_d3 - 0.01) and (info["c"][i] / pre_d3 - 1.0 >= 0.095)
        d3_zt_flags.append(bool(is_d3_zt))

        def _sell_open_defer(j_start: int) -> tuple[float, str, bool]:
            j = j_start
            deferred = False
            while j < n:
                pc = info["c"][j - 1] * info["af"][j - 1] / info["af"][j]
                dtp = float(round_px(pc * 0.90))
                if info["h"][j] <= dtp + 0.01 and info["c"][j] / pc - 1.0 <= -0.095:
                    deferred = True
                    j += 1
                    continue
                px_adj = info["o"][j] * info["af"][j] / af_b
                return px_adj / bpx - 1.0, str(info["dts"][j]), deferred
            px_adj = info["c"][n - 1] * info["af"][n - 1] / af_b
            return px_adj / bpx - 1.0, str(info["dts"][n - 1]), True

        ro, dt_o, def_o = _sell_open_defer(i + 1)
        rc = (info["c"][i + 1] * info["af"][i + 1] / af_b) / bpx - 1.0

        # S1TO2_STD: if D3 not ZT -> D4 open (with yizi-DT defer). If D3 ZT -> hold if D4 open >= +0.5% to close/next ZT; else D4 open cut.
        if not is_d3_zt:
            r_s, dt_s, rs, df_s = ro, dt_o, "NOT_ZT_D4_OPEN", def_o
        else:
            j = i + 1
            r_s, dt_s, rs, df_s = ro, dt_o, "ZT_D4_OPEN_CUT", def_o
            while j < n:
                pc = info["c"][j - 1] * info["af"][j - 1] / info["af"][j]
                ztp = float(round_px(pc * 1.10))
                dtp = float(round_px(pc * 0.90))
                if info["h"][j] <= dtp + 0.01 and info["c"][j] / pc - 1.0 <= -0.095:
                    df_s = True; j += 1; continue
                o_ret = info["o"][j] / pc - 1.0
                if o_ret < 0.005:
                    r_s = (info["o"][j] * info["af"][j] / af_b) / bpx - 1.0
                    dt_s = str(info["dts"][j]); rs = "ZT_OPEN_LT05_CUT"; break
                is_zt_j = (info["c"][j] >= ztp - 0.01) and (info["c"][j] / pc - 1.0 >= 0.095)
                if is_zt_j and j + 1 < n:
                    j += 1; continue
                r_s = (info["c"][j] * info["af"][j] / af_b) / bpx - 1.0
                dt_s = str(info["dts"][j]); rs = "ZT_HOLD_CLOSE"; break

        r_d4o.append(ro); r_std.append(r_s); r_d4c.append(rc)
        ex_dts.append(dt_s); ex_reasons.append(rs); dt_defers.append(df_s)

    out = trades.copy()
    out["d3_is_zt"] = d3_zt_flags
    out["gross_d4_open"] = r_d4o
    out["gross_std"] = r_std
    out["gross_d4_close"] = r_d4c
    out["exit_dt_std"] = ex_dts
    out["exit_reason_std"] = ex_reasons
    out["dt_deferred"] = dt_defers
    return out
