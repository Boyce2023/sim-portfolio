#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Strict PIT (point-in-time) feature loader for astock2 ZSXQ sell-side concept upgrade.
Zero lookahead: reconstructs per-(dt, code6) active sub_id counts strictly from
zsxq_pit_theme_events.parquet where activation_date <= dt.
"""
from bisect import bisect_right
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
UPG_DIR = ROOT / "sim-portfolio/backtests_astock2/l47_zsxq_theme_upgrade_20261207"
TM_PATH = ROOT / "sim-portfolio/data/local_stock_theme_master.parquet"

OV_SUBS = frozenset({
    "SUB_OPTICAL_CPO", "SUB_PCB_CCL",
    "SUB_LIQUID_COOLING_DC_POWER", "SUB_HIGHSPEED_CONNECT_COPPER",
})
TECH_UPG_SUBS = frozenset({
    "SUB_AI_CHIP_COMPUTE", "SUB_AI_AGENT_SAAS", "SUB_HUMANOID_ROBOT",
    "SUB_LIQUID_COOLING_DC_POWER", "SUB_OPTICAL_CPO", "SUB_SEMI_EQUIP_MAT",
    "SUB_PCB_CCL", "SUB_MEMORY_CHIP", "SUB_COMMERCIAL_SPACE",
    "SUB_HUAWEI_ECO", "SUB_HIGHSPEED_CONNECT_COPPER", "SUB_LOW_ALTITUDE_EVTOL",
})


class ZsxqPitLookup:
    """Fast strict-PIT lookup using binary search on sorted activation_date."""

    def __init__(self):
        ev = pd.read_parquet(UPG_DIR / "zsxq_pit_theme_events.parquet")
        mp = pd.read_parquet(UPG_DIR / "zsxq_pit_theme_map.parquet", columns=["sub_id", "us_cid"]).drop_duplicates()
        self.sub_to_uscid = dict(zip(mp["sub_id"].astype(str), mp["us_cid"].astype(int)))

        tm = pd.read_parquet(TM_PATH, columns=["code6", "chain", "sw1", "primary_theme"])
        tm["c6"] = tm["code6"].astype(str).str.zfill(6)
        self.old_overseas = set(tm[tm["chain"].astype(str) == "海外链"]["c6"])
        self.old_trad = set(tm[~tm["sw1"].isin({"电子", "计算机", "通信", "传媒", "国防军工"})]["c6"])

        ev["c6"] = ev["code6"].astype(str).str.zfill(6)
        ev["ad"] = ev["activation_date"].astype(str).str[:10]
        ev.sort_values(["c6", "ad", "cum_cnt"], inplace=True)

        # Build per-(c6, sub_id) timeline: (dates_list, cnts_list) and per-c6 total posts timeline
        self.by_c6_sub = {}
        for (c6, sid), g in ev.groupby(["c6", "sub_id"], sort=False):
            g_last = g.drop_duplicates("ad", keep="last")
            self.by_c6_sub.setdefault(c6, []).append((
                str(sid),
                g_last["ad"].tolist(),
                g_last["cum_cnt"].astype(int).tolist(),
            ))
        self.by_c6_tot = {}
        for c6, g in ev.groupby("c6", sort=False):
            g_last = g.groupby("ad", sort=True)["cum_stock_posts"].max()
            self.by_c6_tot[c6] = (g_last.index.tolist(), g_last.astype(int).tolist())

    def query(self, dt: str, c6: str) -> dict:
        c6 = str(c6).zfill(6)
        dt = str(dt)[:10]
        subs = self.by_c6_sub.get(c6)
        if not subs:
            return {
                "pit_k1_cnt": 0, "pit_k3_cnt": 0, "pit_k5_cnt": 0,
                "pit_primary_sub": "", "pit_primary_cnt": 0, "pit_primary_share": 0.0,
                "pit_ov_k3_wide": False, "pit_ov_k5_narrow": False,
                "pit_cross_upgrade": False, "pit_uscid_primary": -1,
            }
        td, tc = self.by_c6_tot[c6]
        ti = bisect_right(td, dt) - 1
        tot_posts = tc[ti] if ti >= 0 else 0
        k1 = k3 = k5 = 0
        best_sub, best_cnt = "", 0
        ov_k3_wide = False
        for sid, dlist, clist in subs:
            i = bisect_right(dlist, dt) - 1
            if i < 0:
                continue
            cnt = clist[i]
            if cnt >= 1:
                k1 += 1
            if cnt >= 3:
                k3 += 1
                if sid in OV_SUBS:
                    ov_k3_wide = True
            if cnt >= 5:
                k5 += 1
            if cnt > best_cnt:
                best_cnt, best_sub = cnt, sid
        share = (best_cnt / tot_posts) if tot_posts > 0 else 0.0
        ov_k5_narrow = (best_sub in OV_SUBS) and (best_cnt >= 5) and (share >= 0.40)
        cross_upg = (c6 in self.old_trad) and (best_sub in TECH_UPG_SUBS) and (best_cnt >= 3) and (share >= 0.35)
        return {
            "pit_k1_cnt": k1, "pit_k3_cnt": k3, "pit_k5_cnt": k5,
            "pit_primary_sub": best_sub, "pit_primary_cnt": best_cnt,
            "pit_primary_share": round(share, 4),
            "pit_ov_k3_wide": ov_k3_wide,
            "pit_ov_k5_narrow": ov_k5_narrow,
            "pit_cross_upgrade": cross_upg,
            "pit_uscid_primary": self.sub_to_uscid.get(best_sub, -1) if best_cnt >= 3 else -1,
        }

    def attach(self, df: pd.DataFrame, dt_col: str, c6_col: str) -> pd.DataFrame:
        rows = [self.query(d, c) for d, c in zip(df[dt_col].astype(str), df[c6_col].astype(str))]
        feat = pd.DataFrame(rows, index=df.index)
        return pd.concat([df.reset_index(drop=True), feat.reset_index(drop=True)], axis=1)
