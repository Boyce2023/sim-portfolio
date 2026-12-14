#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_g5_hooks_exit.py — Exact real-entry-preserving P4 conditional exit patcher for s_1to2."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SFC_PQ = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet")


def load_1to2_exit_panel(b2: pd.DataFrame, b3: pd.DataFrame) -> dict[str, tuple]:
    codes = sorted(set(b2.loc[b2["sid"] == "s_1to2", "code6"].astype(str).str.zfill(6))
                   | set(b3.loc[b3["sid"] == "s_1to2", "code6"].astype(str).str.zfill(6)))
    sfc = pq.read_table(
        SFC_PQ,
        columns=["date", "code6", "open", "high", "low", "close", "pre_close", "qfq_factor", "is_zt", "is_dt"],
        filters=[("code6", "in", codes)],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"]).drop_duplicates(["code6", "date"])
    q = sfc["qfq_factor"].fillna(1.0).to_numpy(float)
    sfc["ao"] = sfc["open"].to_numpy(float) * q
    sfc["ah"] = sfc["high"].to_numpy(float) * q
    sfc["al"] = sfc["low"].to_numpy(float) * q
    sfc["ac"] = sfc["close"].to_numpy(float) * q
    sfc["apc"] = sfc["pre_close"].to_numpy(float) * q
    sfc["ma5"] = sfc.groupby("code6")["ac"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    sfc["yizi_dt"] = ((sfc["is_dt"].fillna(0).to_numpy(int) == 1) & (np.abs(sfc["ao"] - sfc["al"]) <= 1e-6) & (np.abs(sfc["ah"] - sfc["al"]) <= 1e-6)).astype(int)
    return {
        c: (g["date"].to_numpy(), {d: i for i, d in enumerate(g["date"])}, g["ao"].to_numpy(float),
            g["ac"].to_numpy(float), g["apc"].to_numpy(float), g["is_zt"].fillna(0).to_numpy(int),
            g["is_dt"].fillna(0).to_numpy(int), g["yizi_dt"].to_numpy(int), g["ma5"].to_numpy(float))
        for c, g in sfc.groupby("code6", sort=False)
    }


def make_p4_1to2_exit_hook(
    sfc_panel: dict[str, tuple], auth_map: dict[tuple[str, str], Any],
    cond_fn: Any, mode: str, only_if_t0_zt: bool = True,
) -> dict[str, Any]:
    """Patch s_1to2 exits strictly from T+1 onwards, keeping Day-0 exact real-entry MTM untouched."""
    def _patch_df(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        idx_12 = out.index[(out["sid"] == "s_1to2") & (~out["is_untrig"].fillna(False))].tolist()
        for idx in idx_12:
            bd = str(out.at[idx, "buy_date"])[:10]
            c6 = str(out.at[idx, "code6"]).zfill(6)
            ar = auth_map.get((bd, c6))
            if not cond_fn(ar):
                continue
            tup = sfc_panel.get(c6)
            if tup is None or bd not in tup[1]:
                continue
            dts, d2i, ao, ac, apc, zt, dt_a, yz_dt, m5 = tup
            i0 = d2i[bd]
            if only_if_t0_zt and zt[i0] != 1:
                continue
            segs_old = json.loads(out.at[idx, "mtm_pairs_json"]) if isinstance(out.at[idx, "mtm_pairs_json"], str) else out.at[idx, "mtm_pairs_json"]
            if not segs_old or str(segs_old[0][0])[:10] != bd:
                continue
            m0 = float(segs_old[0][1])  # exact close[buy_date] / real_buy_px
            n = len(dts)
            if i0 + 1 >= n:
                continue
            if mode == "true_yang_cap5":
                k = i0 + 1
                while k < n - 1 and (k - i0) < 5:
                    if zt[k] == 1 or (ac[k] > ao[k] and ac[k] > apc[k]):
                        k += 1
                    else:
                        break
            elif mode == "first_yin_ma5":
                nz, k = 0, i0 + 1
                while k < n - 1 and (k - i0) < 10:
                    if zt[k] == 1:
                        k += 1
                        continue
                    nz += 1
                    if nz == 1 and np.isfinite(m5[k]) and ac[k] >= m5[k] and dt_a[k] == 0:
                        k += 1
                    else:
                        break
            else:  # zt_ride_ctrl
                k = i0 + 1
                while k < n - 1 and zt[k] == 1 and (k - i0) < 15:
                    k += 1
            # SOP rule 6: if target day k closes limit-down, defer to next non-yizi-dt day OPEN
            deferred_open = False
            if dt_a[k] == 1:
                deferred_open = True
                k = min(k + 1, n - 1)
                while k < n - 1 and yz_dt[k] == 1:
                    k += 1
            mtm = [[bd, m0]]
            for j in range(i0 + 1, k + 1):
                prev_c = ac[j - 1]
                if j == k and deferred_open:
                    mv = (ao[j] / prev_c) * 0.992 if prev_c > 0 else 0.992
                elif j == k:
                    mv = (ac[j] / prev_c) * 0.992 if prev_c > 0 else 0.992
                else:
                    mv = (ac[j] / prev_c) if prev_c > 0 else 1.0
                mtm.append([str(dts[j]), float(mv)])
            net_r = float(np.prod([x[1] for x in mtm]) - 1.0)
            out.at[idx, "exit_date"] = str(dts[k])
            out.at[idx, "exit_hhmm"] = 925 if deferred_open else 1500
            out.at[idx, "net_ret"] = net_r
            out.at[idx, "mtm_pairs_json"] = json.dumps(mtm)
        return out
    return {"post_pool": lambda v2, v3: (_patch_df(v2), _patch_df(v3))}
