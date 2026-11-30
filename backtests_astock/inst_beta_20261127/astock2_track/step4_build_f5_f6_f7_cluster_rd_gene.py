#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Step 4 (Subprocess-Isolated < 1.5 GB Peak RSS + Strict PIT T-1 / < 09:20):
Build:
  - Family 5 (F5_SECTOR_ETF_CLUSTER, ~110 factors): SW/CSRC/KPL Leader-1 diffusion + RD047 + RD050 86 ETFs + 20cm/30cm cross-board elasticity!
  - Family 6 (F6_RD_CROSSMARKET, ~70 factors): RD027/RD029 Pillar3 sector traffic lights + National Team ETF flows & RD049 + RD048-B US chain + Global Commodities!
  - Family 7 (F7_GENE_SIZE_STRUCT, ~55 factors): Mcap sweet-spot, institutional liquidity, listing era, SOE/tech tags, PIT historical name genes!
Also writes long 2015-2026 parquets for F5_core + F6_long + F7_long!
"""
import argparse
import gc
import json
import multiprocessing as mp
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

TRACK_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/astock2_track")
if str(TRACK_DIR) not in sys.path:
    sys.path.insert(0, str(TRACK_DIR))

import _common_2b as cm

# 12 core thematic clusters for cross-board 10cm/20cm/30cm BSE mapping
THEME_RULES_12 = [
    ("TH_SEMI", re.compile(r"半导体|芯片|集成电路|光刻|晶圆|存储|封装|硅片|微电")),
    ("TH_AI_CMP", re.compile(r"算力|光模块|CPO|人工智能|大模型|AIGC|服务器|数据中心|液冷|PCB|覆铜板|通信|光通信")),
    ("TH_ELEC", re.compile(r"消费电子|苹果|果链|OLED|面板|光学|元件|MLCC|传感器|仪器仪表|电子")),
    ("TH_ROBOT", re.compile(r"机器人|人形|减速器|丝杠|伺服|自动化|机床|工业母机|智能制造|精密")),
    ("TH_NEWEN", re.compile(r"新能源|锂电|固态电池|储能|光伏|逆变器|风电|氢能|特高压|电网|变压器|电气")),
    ("TH_AUTO", re.compile(r"汽车|汽配|智能驾驶|自动驾驶|无人驾驶|热管理|压铸|电动车|车联网")),
    ("TH_DEFENSE", re.compile(r"军工|航空|航天|卫星|低空|飞行汽车|无人机|导弹|雷达|国防")),
    ("TH_BIO", re.compile(r"医药|生物|创新药|医疗器械|CXO|中药|基因|疫苗|诊断|药业")),
    ("TH_CHEM_MAT", re.compile(r"化工|新材料|特气|光刻胶|碳纤维|聚氨酯|氟化工|有机硅|特种材料|材料")),
    ("TH_METAL", re.compile(r"有色|黄金|铜|铝|稀土|锂矿|钴|镍|钨|小金属|矿业|金属")),
    ("TH_SW", re.compile(r"软件|信创|鸿蒙|云计算|大数据|网络安全|金融科技|数字经济|信息|数字")),
    ("TH_CONS_UT", re.compile(r"环保|水务|电力|燃气|食品|饮料|消费|家电|服饰|家居|纺织|商贸")),
]


def load_ind_vocabs(cutoff: str):
    sw_stk, csrc_df, sw_map = cm.load_pit_sw_and_csrc(cutoff)
    l1_names = sorted({v[0] for v in sw_map.values() if v[0]})
    l2_names = sorted({f"{v[0]}|{v[1]}" for v in sw_map.values() if v[1]})
    l3_names = sorted({f"{v[0]}|{v[1]}|{v[2]}" for v in sw_map.values() if v[2]})
    l2_short = [x.split("|")[-1] for x in l2_names]
    l3_short = [x.split("|")[-1] for x in l3_names]
    csrc_prefs = sorted(csrc_df["csrc_prefix"].unique())
    return l1_names, l2_short, l3_short, csrc_prefs, csrc_df


def prepare_pit_name_events(cutoff: str, cal_dates: np.ndarray):
    """Preload sparse PIT name-change events (~2 MB) + CSRC static fallback <= cutoff."""
    name_events: list[tuple[str, str, str]] = []
    cn = cm.sqlite_ro(cm.DATA_DIR / "cninfo_notices_5y_pit.db")
    for c6, nm, pdt in cn.execute("SELECT sec_code, sec_name, MIN(pub_datetime_cst) FROM notices WHERE substr(pub_datetime_cst,1,10)<=? AND sec_name IS NOT NULL GROUP BY sec_code, sec_name", (cutoff,)).fetchall():
        name_events.append((str(c6).zfill(6), str(pdt), str(nm)))
    cn.close()
    ci = cm.sqlite_ro(cm.DATA_DIR / "cninfo_ir_qa_5y_pit.db")
    for c6, nm, pdt in ci.execute("SELECT sec_code, sec_name, MIN(pub_datetime_cst) FROM ir_qa WHERE substr(pub_datetime_cst,1,10)<=? AND sec_name IS NOT NULL GROUP BY sec_code, sec_name", (cutoff,)).fetchall():
        name_events.append((str(c6).zfill(6), str(pdt), str(nm)))
    ci.close()
    kpl_seen: dict[tuple[str, str], str] = {}
    for kp in (cm.DATA_DIR / "kpl_plates_2016_2021.jsonl", cm.DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"):
        if not kp.exists(): continue
        with open(kp, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip(): continue
                obj = json.loads(ln)
                dt = str(obj.get("date", ""))[:10]
                if dt > cutoff: continue
                for pl in obj.get("plates", []):
                    for st in pl.get("stocks", []):
                        if isinstance(st, list) and len(st) >= 2:
                            k = (str(st[0]).zfill(6), str(st[1]))
                            if k not in kpl_seen or dt < kpl_seen[k]:
                                kpl_seen[k] = dt
    for (c6, nm), dt in kpl_seen.items():
        name_events.append((c6, f"{dt} 15:30:00", nm))
    del kpl_seen

    df_nm = pd.DataFrame(name_events, columns=["c6", "pub_dt", "nm"])
    del name_events
    df_nm["date_idx"] = cm.map_pub_dt_to_avail_idx(df_nm["pub_dt"].to_numpy(), cal_dates)
    df_nm = df_nm[df_nm["date_idx"] < len(cal_dates)].sort_values(["c6", "date_idx"]).drop_duplicates(["c6", "date_idx"], keep="last")
    df_nm["clean_nm"] = df_nm["nm"].astype(str).str.replace(r"^(\*ST|ST|N|C|XD|XR|DR)", "", regex=True).str.strip()
    df_nm = df_nm.sort_values(["c6", "date_idx"])

    seen_cnt = []
    prev_c6, s_set = "", set()
    for r in df_nm.itertuples(index=False):
        if r.c6 != prev_c6:
            prev_c6 = r.c6; s_set = set()
        s_set.add(r.clean_nm)
        seen_cnt.append(len(s_set))
    df_nm["nm_ver_cnt"] = np.array(seen_cnt, dtype=np.int16)

    nm_vocab = [""]
    nm_to_id: dict[str, int] = {"": 0}
    nm_ids = np.zeros(len(df_nm), dtype=np.int32)
    for i, s_nm in enumerate(df_nm["clean_nm"]):
        nid = nm_to_id.get(s_nm)
        if nid is None:
            nid = len(nm_vocab)
            nm_vocab.append(s_nm)
            nm_to_id[s_nm] = nid
        nm_ids[i] = nid

    c6_arr = df_nm["c6"].to_numpy()
    di_arr = df_nm["date_idx"].to_numpy(dtype=np.int32)
    ver_arr = df_nm["nm_ver_cnt"].to_numpy(dtype=np.int16)
    nm_ev_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if len(c6_arr) > 0:
        chg = np.flatnonzero(c6_arr[1:] != c6_arr[:-1]) + 1
        bounds = np.concatenate(([0], chg, [len(c6_arr)]))
        for i in range(len(bounds) - 1):
            st, en = int(bounds[i]), int(bounds[i + 1])
            nm_ev_map[str(c6_arr[st])] = (di_arr[st:en].copy(), nm_ids[st:en].copy(), ver_arr[st:en].copy())
    del df_nm

    csrc = pd.read_csv(cm.DATA_DIR / "csrc_industry_pit_clean.csv")
    csrc = csrc[csrc["start_date"].astype(str).str.slice(0, 10) <= cutoff].copy()
    csrc["c6"] = csrc["sec_code"].astype(str).str.zfill(6)
    csrc["sd"] = csrc["start_date"].astype(str).str.slice(0, 10)
    csrc = csrc.sort_values(["c6", "sd"]).drop_duplicates("c6", keep="first")
    csrc_nm_map = dict(zip(csrc["c6"], csrc["code_name"].fillna("").astype(str).str.replace(r"^(\*ST|ST|N|C)", "", regex=True)))
    del csrc
    return nm_ev_map, nm_vocab, csrc_nm_map


def eval_pit_names_and_themes(precomputed, l2_short: list[str], univ_lite: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate strictly PIT latest clean company name, version count, and theme12_id with zero DataFrame sort explosion."""
    nm_ev_map, nm_vocab, csrc_nm_map = precomputed
    u_c6 = univ_lite["c6"].to_numpy(dtype=object)
    u_di = univ_lite["date_idx"].to_numpy(dtype=np.int32)
    n_r = len(u_c6)
    nm_ids = np.zeros(n_r, dtype=np.int32)
    nm_ver = np.ones(n_r, dtype=np.float32)

    if n_r > 0 and nm_ev_map:
        order = np.argsort(u_c6, kind="mergesort")
        c6_s = u_c6[order]
        di_s = u_di[order]
        chg = np.flatnonzero(c6_s[1:] != c6_s[:-1]) + 1
        bounds = np.concatenate(([0], chg, [n_r]))
        for i in range(len(bounds) - 1):
            st, en = int(bounds[i]), int(bounds[i + 1])
            ev = nm_ev_map.get(str(c6_s[st]))
            if ev is None:
                continue
            ev_di, ev_nid, ev_ver = ev
            pos = np.searchsorted(ev_di, di_s[st:en], side="right") - 1
            ok = pos >= 0
            if np.any(ok):
                ridx = order[st:en][ok]
                nm_ids[ridx] = ev_nid[pos[ok]]
                nm_ver[ridx] = ev_ver[pos[ok]].astype(np.float32)
        del order, c6_s, di_s

    pit_names = np.array([nm_vocab[nid] if nid > 0 else csrc_nm_map.get(c6v, "") for nid, c6v in zip(nm_ids, u_c6)], dtype=object)
    del nm_ids

    sw2_arr = univ_lite["sw2_id"].to_numpy(dtype=np.int32)
    sw2_theme = {}
    for sid, sname in enumerate(l2_short):
        for tid, (_, rx) in enumerate(THEME_RULES_12):
            if rx.search(sname):
                sw2_theme[sid] = tid
                break

    nm_theme_cache: dict[str, int] = {}
    def get_nm_th(nm: str) -> int:
        v = nm_theme_cache.get(nm)
        if v is not None:
            return v
        res = -1
        for tid, (_, rx) in enumerate(THEME_RULES_12):
            if rx.search(nm):
                res = tid
                break
        nm_theme_cache[nm] = res
        return res

    theme_id = np.full(n_r, -1, dtype=np.int8)
    for i in range(n_r):
        s2 = int(sw2_arr[i])
        tid = sw2_theme.get(s2, -1)
        if tid < 0:
            tid = get_nm_th(str(pit_names[i] or ""))
        theme_id[i] = tid
    return pit_names, nm_ver, theme_id


def build_pit_names_and_themes(cutoff: str, cal_dates: np.ndarray, l2_short: list[str], csrc_prefs: list[str], univ_lite: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    precomputed = prepare_pit_name_events(cutoff, cal_dates)
    return eval_pit_names_and_themes(precomputed, l2_short, univ_lite)


# ==============================================================================
# WORKER 1: FAMILY 5 (F5_SECTOR_ETF_CLUSTER, ~110 factors)
# ==============================================================================
def _worker_f5(cutoff: str, tag: str) -> None:
    t0 = time.time()
    cal_dates = np.array(json.load(open(cm.CACHE_DIR / f"cal_{tag}.json")), dtype=str)
    l1_names, l2_short, l3_short, csrc_prefs, csrc_df = load_ind_vocabs(cutoff)
    pre_nm = prepare_pit_name_events(cutoff, cal_dates)

    part1_cols = [
        "dt", "date_idx", "c6", "mcap_yi_t1", "amt_yi_t1", "amt5_yi_t1", "amt20_yi_t1",
        "ret_5d_t1", "ret_20d_t1", "above_ma20_t1", "at_hi20_t1",
        "at_hi60_t1", "is_zt_t1", "is_20cm", "is_cyb", "is_kcb", "is_bj", "sw2_id", "sw3_id",
    ]
    # 1. Long-cycle SW2/SW3 diffusion & leader-1 lag (2015-2026) -> read year-by-year from univ parquet (< 550 MB RSS!)
    long_writer = None
    yrs = sorted({str(d)[:4] for d in cal_dates})
    for yr in yrs:
        df = pd.read_parquet(
            cm.CACHE_DIR / f"univ_{tag}.parquet",
            columns=part1_cols,
            filters=[("dt", ">=", f"{yr}-01-01"), ("dt", "<=", f"{yr}-12-31")],
        )
        if df.empty:
            continue
        df = df.reset_index(drop=True)
        _, _, theme_id = eval_pit_names_and_themes(pre_nm, l2_short, df)
        df["theme12_id"] = theme_id
        out = pd.DataFrame({"dt": df["dt"].to_numpy(), "c6": df["c6"].to_numpy()})

        # Market daily EW baselines (T-1)
        mkt_r5 = df.groupby("date_idx", sort=False)["ret_5d_t1"].transform("mean").to_numpy(dtype=np.float32)
        mkt_r20 = df.groupby("date_idx", sort=False)["ret_20d_t1"].transform("mean").to_numpy(dtype=np.float32)
        mkt_amt = df.groupby("date_idx", sort=False)["amt_yi_t1"].transform("sum").to_numpy(dtype=np.float32)
        mkt_amt5 = df.groupby("date_idx", sort=False)["amt5_yi_t1"].transform("sum").to_numpy(dtype=np.float32)

        # SW2 groupings
        g2 = df.groupby(["date_idx", "sw2_id"], sort=False)
        out["f5_sw2_mcap_rank"] = g2["mcap_yi_t1"].rank(ascending=False, method="min").to_numpy(dtype=np.float32)
        out["f5_sw2_mcap_pct_rank"] = g2["mcap_yi_t1"].rank(pct=True).to_numpy(dtype=np.float32)
        sw2_mcap_sum = g2["mcap_yi_t1"].transform("sum").to_numpy(dtype=np.float32)
        out["f5_sw2_mcap_share"] = (df["mcap_yi_t1"].to_numpy(dtype=np.float32) / np.maximum(sw2_mcap_sum, 1.0)).astype(np.float32)
        out["f5_is_sw2_top3_mcap"] = (out["f5_sw2_mcap_rank"] <= 3).astype(np.float32)

        sw2_amt = g2["amt_yi_t1"].transform("sum").to_numpy(dtype=np.float32)
        sw2_amt5 = g2["amt5_yi_t1"].transform("sum").to_numpy(dtype=np.float32)
        sw2_amt20 = g2["amt20_yi_t1"].transform("sum").to_numpy(dtype=np.float32)
        out["f5_sw2_amt_share_t1"] = (sw2_amt / np.maximum(mkt_amt, 1.0)).astype(np.float32)
        out["f5_sw2_amt5_share_t1"] = (sw2_amt5 / np.maximum(mkt_amt5, 1.0)).astype(np.float32)
        out["f5_sw2_amt_share_chg_5v20"] = (sw2_amt5 / np.maximum(sw2_amt20, 0.1) - 1.0).astype(np.float32)
        out["f5_stk_share_of_sw2_amt20"] = (df["amt20_yi_t1"].to_numpy(dtype=np.float32) / np.maximum(sw2_amt20, 0.1)).astype(np.float32)

        # >=200B leader flags inside SW2
        df["_hi20_200"] = (df["at_hi20_t1"] * (df["mcap_yi_t1"] >= 200)).astype(np.float32)
        df["_hi60_200"] = (df["at_hi60_t1"] * (df["mcap_yi_t1"] >= 200)).astype(np.float32)
        df["_zt_200"] = (df["is_zt_t1"] * (df["mcap_yi_t1"] >= 200)).astype(np.float32)
        df["_ma20_200"] = (df["above_ma20_t1"] * (df["mcap_yi_t1"] >= 200)).astype(np.float32)
        df["_is_200"] = (df["mcap_yi_t1"] >= 200).astype(np.float32)
        g2b = df.groupby(["date_idx", "sw2_id"], sort=False)
        out["f5_sw2_leader200_hi20_t1"] = g2b["_hi20_200"].transform("max").to_numpy(dtype=np.float32)
        out["f5_sw2_leader200_hi60_t1"] = g2b["_hi60_200"].transform("max").to_numpy(dtype=np.float32)
        out["f5_sw2_leader200_zt_t1"] = g2b["_zt_200"].transform("max").to_numpy(dtype=np.float32)
        n200 = g2b["_is_200"].transform("sum").to_numpy(dtype=np.float32)
        out["f5_sw2_200y_breadth_ma20_t1"] = (g2b["_ma20_200"].transform("sum").to_numpy(dtype=np.float32) / np.maximum(n200, 1.0)) * (n200 > 0)

        # Top-3 mcap leaders ret5/ret20 & lag
        df["_top3_r5"] = np.where(out["f5_sw2_mcap_rank"] <= 3, df["ret_5d_t1"], np.nan)
        df["_top3_r20"] = np.where(out["f5_sw2_mcap_rank"] <= 3, df["ret_20d_t1"], np.nan)
        g2c = df.groupby(["date_idx", "sw2_id"], sort=False)
        ldr_r5 = g2c["_top3_r5"].transform("mean").to_numpy(dtype=np.float32)
        ldr_r20 = g2c["_top3_r20"].transform("mean").to_numpy(dtype=np.float32)
        out["f5_sw2_leader_top3_ret5_t1"] = ldr_r5
        out["f5_sw2_leader_top3_ret20_t1"] = ldr_r20
        out["f5_sw2_leader_lag_5d_t1"] = (ldr_r5 - df["ret_5d_t1"].to_numpy(dtype=np.float32)).astype(np.float32)
        out["f5_sw2_leader_lag_20d_t1"] = (ldr_r20 - df["ret_20d_t1"].to_numpy(dtype=np.float32)).astype(np.float32)

        out["f5_sw2_breadth_ma20_t1"] = g2c["above_ma20_t1"].transform("mean").to_numpy(dtype=np.float32)
        out["f5_sw2_breadth_hi20_t1"] = g2c["at_hi20_t1"].transform("mean").to_numpy(dtype=np.float32)
        sw2_r5 = g2c["ret_5d_t1"].transform("mean").to_numpy(dtype=np.float32)
        sw2_r20 = g2c["ret_20d_t1"].transform("mean").to_numpy(dtype=np.float32)
        out["f5_sw2_ex5_t1"] = (sw2_r5 - mkt_r5).astype(np.float32)
        out["f5_sw2_ex20_t1"] = (sw2_r20 - mkt_r20).astype(np.float32)
        out["f5_stk_vs_sw2_ret5_rank"] = g2c["ret_5d_t1"].rank(pct=True).to_numpy(dtype=np.float32)
        out["f5_stk_vs_sw2_ret20_rank"] = g2c["ret_20d_t1"].rank(pct=True).to_numpy(dtype=np.float32)

        # SW3
        g3 = df.groupby(["date_idx", "sw3_id"], sort=False)
        out["f5_sw3_mcap_rank"] = g3["mcap_yi_t1"].rank(ascending=False, method="min").to_numpy(dtype=np.float32)
        sw3_ms = g3["mcap_yi_t1"].transform("sum").to_numpy(dtype=np.float32)
        out["f5_sw3_mcap_share"] = (df["mcap_yi_t1"].to_numpy(dtype=np.float32) / np.maximum(sw3_ms, 1.0)).astype(np.float32)
        out["f5_is_sw3_top1_amt20"] = (g3["amt20_yi_t1"].rank(ascending=False, method="min") == 1).to_numpy(dtype=np.float32)
        out["f5_sw3_breadth_ma20_t1"] = g3["above_ma20_t1"].transform("mean").to_numpy(dtype=np.float32)
        out["f5_sw3_ex5_t1"] = (g3["ret_5d_t1"].transform("mean").to_numpy(dtype=np.float32) - mkt_r5).astype(np.float32)
        out["f5_sw3_ex20_t1"] = (g3["ret_20d_t1"].transform("mean").to_numpy(dtype=np.float32) - mkt_r20).astype(np.float32)
        df["_s3_top3_r5"] = np.where(out["f5_sw3_mcap_rank"] <= 3, df["ret_5d_t1"], np.nan)
        df["_s3_top3_r20"] = np.where(out["f5_sw3_mcap_rank"] <= 3, df["ret_20d_t1"], np.nan)
        g3b = df.groupby(["date_idx", "sw3_id"], sort=False)
        out["f5_sw3_leader_lag_5d_t1"] = (g3b["_s3_top3_r5"].transform("mean").to_numpy(dtype=np.float32) - df["ret_5d_t1"].to_numpy(dtype=np.float32)).astype(np.float32)
        out["f5_sw3_leader_lag_20d_t1"] = (g3b["_s3_top3_r20"].transform("mean").to_numpy(dtype=np.float32) - df["ret_20d_t1"].to_numpy(dtype=np.float32)).astype(np.float32)

        # Board & 20cm/30cm cross-board intra-sector diffusion (cleanly runs 2015-2026 too!)
        out["f5_board_is_20cm"] = df["is_20cm"].to_numpy(dtype=np.float32)
        out["f5_board_is_cyb"] = df["is_cyb"].to_numpy(dtype=np.float32)
        out["f5_board_is_kcb"] = df["is_kcb"].to_numpy(dtype=np.float32)
        out["f5_board_is_bj"] = df["is_bj"].to_numpy(dtype=np.float32)
        out["f5_board_limit_pct"] = np.where(df["is_bj"] == 1, 0.30, np.where(df["is_20cm"] == 1, 0.20, 0.10)).astype(np.float32)

        # 20cm inside SW2
        df["_is20"] = df["is_20cm"].astype(np.float32)
        df["_20_hi20"] = (df["at_hi20_t1"] * df["_is20"]).astype(np.float32)
        df["_20_zt"] = (df["is_zt_t1"] * df["_is20"]).astype(np.float32)
        df["_20_ma20"] = (df["above_ma20_t1"] * df["_is20"]).astype(np.float32)
        df["_20_r5"] = np.where(df["is_20cm"] == 1, df["ret_5d_t1"], np.nan)
        df["_20_r20"] = np.where(df["is_20cm"] == 1, df["ret_20d_t1"], np.nan)
        df["_20_amt"] = (df["amt_yi_t1"] * df["_is20"]).astype(np.float32)
        df["_kcb_r5"] = np.where(df["is_kcb"] == 1, df["ret_5d_t1"], np.nan)
        df["_cyb_r5"] = np.where(df["is_cyb"] == 1, df["ret_5d_t1"], np.nan)
        g2_20 = df.groupby(["date_idx", "sw2_id"], sort=False)
        n20 = g2_20["_is20"].transform("sum").to_numpy(dtype=np.float32)
        out["f5_20cm_sw2_cnt"] = n20
        out["f5_20cm_sw2_leader_hi20_t1"] = g2_20["_20_hi20"].transform("max").to_numpy(dtype=np.float32)
        out["f5_20cm_sw2_leader_zt_t1"] = g2_20["_20_zt"].transform("max").to_numpy(dtype=np.float32)
        out["f5_20cm_sw2_breadth_ma20_t1"] = (g2_20["_20_ma20"].transform("sum").to_numpy(dtype=np.float32) / np.maximum(n20, 1.0)) * (n20 > 0)
        r5_20 = g2_20["_20_r5"].transform("mean").to_numpy(dtype=np.float32)
        r20_20 = g2_20["_20_r20"].transform("mean").to_numpy(dtype=np.float32)
        out["f5_20cm_sw2_ret5_t1"] = r5_20
        out["f5_20cm_sw2_ret20_t1"] = r20_20
        out["f5_stk_vs_20cm_leader_lag_5d"] = (r5_20 - df["ret_5d_t1"].to_numpy(dtype=np.float32)).astype(np.float32)
        out["f5_stk_vs_20cm_leader_lag_20d"] = (r20_20 - df["ret_20d_t1"].to_numpy(dtype=np.float32)).astype(np.float32)
        out["f5_kcb_vs_cyb_sw2_spread_5d"] = (g2_20["_kcb_r5"].transform("mean") - g2_20["_cyb_r5"].transform("mean")).to_numpy(dtype=np.float32)
        out["f5_20cm_sw2_amt_share_t1"] = (g2_20["_20_amt"].transform("sum").to_numpy(dtype=np.float32) / np.maximum(sw2_amt, 0.1)).astype(np.float32)

        # Cross-board Theme-12 mapping (bridges Mainboard 10cm + CYB/KCB 20cm + BSE 30cm!)
        df["_a_r5"] = np.where(df["is_bj"] == 0, df["ret_5d_t1"], np.nan)
        df["_a_r20"] = np.where(df["is_bj"] == 0, df["ret_20d_t1"], np.nan)
        df["_a_zt"] = np.where(df["is_bj"] == 0, df["is_zt_t1"], 0.0)
        df["_a_mcap"] = np.where(df["is_bj"] == 0, df["mcap_yi_t1"], np.nan)
        df["_t20_r5"] = np.where((df["is_20cm"] == 1), df["ret_5d_t1"], np.nan)
        df["_t20_zt"] = np.where((df["is_20cm"] == 1), df["is_zt_t1"], 0.0)
        df["_is_bj_f"] = df["is_bj"].astype(np.float32)
        df["_bj_zt"] = np.where(df["is_bj"] == 1, df["is_zt_t1"], 0.0)
        gt = df.groupby(["date_idx", "theme12_id"], sort=False)
        th_a_r5 = gt["_a_r5"].transform("mean").to_numpy(dtype=np.float32)
        th_a_r20 = gt["_a_r20"].transform("mean").to_numpy(dtype=np.float32)
        th_a_mcap = gt["_a_mcap"].transform("median").to_numpy(dtype=np.float32)
        out["f5_theme_a_ret5_t1"] = th_a_r5
        out["f5_theme_a_ret20_t1"] = th_a_r20
        out["f5_theme_a_zt_cnt_t1"] = gt["_a_zt"].transform("sum").to_numpy(dtype=np.float32)
        out["f5_theme_20cm_ret5_t1"] = gt["_t20_r5"].transform("mean").to_numpy(dtype=np.float32)
        out["f5_theme_20cm_zt_cnt_t1"] = gt["_t20_zt"].transform("sum").to_numpy(dtype=np.float32)
        out["f5_theme_bj_boom_zt_t1"] = gt["_bj_zt"].transform("sum").to_numpy(dtype=np.float32)
        out["f5_stk_to_a_theme_lag_5d_t1"] = (th_a_r5 - df["ret_5d_t1"].to_numpy(dtype=np.float32)).astype(np.float32)
        out["f5_stk_to_a_theme_lag_20d_t1"] = (th_a_r20 - df["ret_20d_t1"].to_numpy(dtype=np.float32)).astype(np.float32)
        n_bj_th = gt["_is_bj_f"].transform("sum").to_numpy(dtype=np.float32)
        out["f5_bj_scarcity_in_theme"] = np.where(df["is_bj"] == 1, 1.0 / np.maximum(n_bj_th, 1.0), 0.0).astype(np.float32)
        out["f5_mcap_discount_to_a_theme"] = np.log(np.maximum(th_a_mcap, 1.0) / np.maximum(df["mcap_yi_t1"].to_numpy(dtype=np.float32), 0.1)).astype(np.float32)

        # BJ intra-market liquidity
        df["_bj_amt"] = df["amt_yi_t1"] * df["is_bj"]
        bj_mkt_amt = df.groupby("date_idx", sort=False)["_bj_amt"].transform("sum").to_numpy(dtype=np.float32)
        df["_bj_r5_only"] = np.where(df["is_bj"] == 1, df["ret_5d_t1"], np.nan)
        bj_ew_r5 = df.groupby("date_idx", sort=False)["_bj_r5_only"].transform("mean").to_numpy(dtype=np.float32)
        out["f5_bj_amt_share_t1"] = np.where(df["is_bj"] == 1, df["amt_yi_t1"].to_numpy(dtype=np.float32) / np.maximum(bj_mkt_amt, 0.1), np.nan).astype(np.float32)
        out["f5_bj_amt_ratio_5v20_t1"] = np.where(df["is_bj"] == 1, df["amt5_yi_t1"].to_numpy(dtype=np.float32) / np.maximum(df["amt20_yi_t1"].to_numpy(dtype=np.float32), 0.01), np.nan).astype(np.float32)
        out["f5_bj_liq_50m_flag_t1"] = np.where(df["is_bj"] == 1, (df["amt5_yi_t1"] >= 0.5).astype(np.float32), np.nan).astype(np.float32)
        out["f5_bj_ret_vs_bj_ew_5d_t1"] = np.where(df["is_bj"] == 1, df["ret_5d_t1"].to_numpy(dtype=np.float32) - bj_ew_r5, np.nan).astype(np.float32)

        m_sw2 = df["sw2_id"].to_numpy() < 0
        m_sw3 = df["sw3_id"].to_numpy() < 0
        m_th = df["theme12_id"].to_numpy() < 0
        for col in out.columns:
            if col.startswith(("f5_sw2_", "f5_is_sw2_", "f5_stk_share_of_sw2", "f5_stk_vs_sw2_", "f5_20cm_sw2_", "f5_stk_vs_20cm_", "f5_kcb_vs_cyb_")):
                out.loc[m_sw2, col] = np.nan
            elif col.startswith(("f5_sw3_", "f5_is_sw3_")):
                out.loc[m_sw3, col] = np.nan
            elif col.startswith(("f5_theme_", "f5_stk_to_a_theme", "f5_mcap_discount_to_a")):
                out.loc[m_th, col] = np.nan

        tbl = pa.Table.from_pandas(out, preserve_index=False)
        if long_writer is None:
            long_writer = pq.ParquetWriter(cm.CACHE_DIR / f"f5_long_{tag}.parquet", tbl.schema, compression="zstd")
        long_writer.write_table(tbl)
        del df, out, tbl
        pa.default_memory_pool().release_unused()
        gc.collect()
    if long_writer:
        long_writer.close()
    del pre_nm; pa.default_memory_pool().release_unused(); gc.collect()
    cm.check_mem_guard("F5 long SW/20cm/30cm saved")
    print(f"[F5_LONG] Done in {time.time()-t0:.1f}s", flush=True)


def _worker_f5_21(cutoff: str, tag: str) -> None:
    t0 = time.time()
    cal_dates = np.array(json.load(open(cm.CACHE_DIR / f"cal_{tag}.json")), dtype=str)
    l1_names, l2_short, l3_short, csrc_prefs, _ = load_ind_vocabs(cutoff)

    # 2. 2021-2026 Layer: KPL 40d concepts + RD047 + RD050 86 ETFs (streamed < 1.25 GB Peak RSS!)
    cal21 = sorted([str(d) for d in cal_dates if str(d) >= "2021-01-04"])
    dt21_to_i = {d: i for i, d in enumerate(cal21)}
    n_d21 = len(cal21)
    cal21_arr = np.array(cal21, dtype=object)
    prev_dt_map = {str(cal_dates[i]): str(cal_dates[i - 1]) for i in range(1, len(cal_dates))}
    cal21_prev = [prev_dt_map.get(d, "") for d in cal21]

    # --- 2B. RD050 86 Industry ETFs + Primary ETF Lookup FIRST ---
    sec_map = json.load(open(cm.SIM / "backtests_astock2/rd050_etf_auction_6strat_20261127/sector_etf_mapping_dict.json", encoding="utf-8"))
    etf_df = pd.read_parquet(cm.SIM / "backtests_astock2/rd050_etf_auction_6strat_20261127/etf_pit_daily.parquet")
    etf_df = etf_df[(etf_df["dt"] <= cutoff) & (etf_df["pit_eligible"] == True)].sort_values(["code", "dt"]).reset_index(drop=True)
    ge = etf_df.groupby("code", sort=False)
    etf_df["ret_1d"] = ge["close_qfq"].pct_change(fill_method=None)
    etf_df["ret_5d"] = etf_df["close_qfq"] / ge["close_qfq"].shift(5) - 1.0
    etf_df["ret_20d"] = etf_df["close_qfq"] / ge["close_qfq"].shift(20) - 1.0
    etf_df["ret_60d"] = etf_df["close_qfq"] / ge["close_qfq"].shift(60) - 1.0
    v5 = ge["volume"].transform(lambda s: s.rolling(5, min_periods=2).mean())
    v20 = ge["volume"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    v60 = ge["volume"].transform(lambda s: s.rolling(60, min_periods=15).mean())
    etf_df["vol_5v20"] = v5 / v20.replace(0, np.nan)
    etf_df["vol_20v60"] = v20 / v60.replace(0, np.nan)
    etf_df["intra_5d"] = ge["etf_intraday_ret"].transform(lambda s: s.rolling(5, min_periods=2).mean())
    hi60_e = ge["close_qfq"].transform(lambda s: s.rolling(60, min_periods=20).max())
    lo60_e = ge["close_qfq"].transform(lambda s: s.rolling(60, min_periods=20).min())
    etf_df["pos60"] = (etf_df["close_qfq"] - lo60_e) / np.maximum(hi60_e - lo60_e, 1e-6)

    e300_r5 = dict(zip(etf_df[etf_df["code"] == "510300"]["dt"], etf_df[etf_df["code"] == "510300"]["ret_5d"]))
    e300_r20 = dict(zip(etf_df[etf_df["code"] == "510300"]["dt"], etf_df[etf_df["code"] == "510300"]["ret_20d"]))
    e1000_r5 = dict(zip(etf_df[etf_df["code"] == "512100"]["dt"], etf_df[etf_df["code"] == "512100"]["ret_5d"]))
    ecyb_r5 = dict(zip(etf_df[etf_df["code"] == "159915"]["dt"], etf_df[etf_df["code"] == "159915"]["ret_5d"]))

    r300_d21 = np.array([e300_r5.get(p, np.nan) for p in cal21_prev], dtype=np.float32)
    r1000_d21 = np.array([e1000_r5.get(p, np.nan) for p in cal21_prev], dtype=np.float32)
    rcyb_d21 = np.array([ecyb_r5.get(p, np.nan) for p in cal21_prev], dtype=np.float32)

    etf_df["ex300_5d"] = etf_df["ret_5d"] - etf_df["dt"].map(e300_r5)
    etf_df["ex300_20d"] = etf_df["ret_20d"] - etf_df["dt"].map(e300_r20)
    etf_df["avail_idx"] = cm.map_pub_dt_to_avail_idx((etf_df["dt"] + " 15:30:00").to_numpy(), cal_dates)
    etf_df = etf_df[etf_df["avail_idx"] < len(cal_dates)].copy()
    etf_df["avail_dt"] = cal_dates[etf_df["avail_idx"].to_numpy()]
    etf_codes = sorted(etf_df["code"].unique())
    ec_to_id = {c: i for i, c in enumerate(etf_codes)}
    etf_mat_cols = ["ret_1d", "ret_5d", "ret_20d", "ret_60d", "ex300_5d", "ex300_20d", "vol_5v20", "vol_20v60", "intra_5d", "pos60"]
    etf_cube = np.full((n_d21, len(etf_codes), len(etf_mat_cols)), np.nan, dtype=np.float32)
    for r in etf_df.itertuples(index=False):
        di = dt21_to_i.get(r.avail_dt)
        ei = ec_to_id.get(r.code)
        if di is not None and ei is not None:
            for ci, cname in enumerate(etf_mat_cols):
                etf_cube[di, ei, ci] = float(getattr(r, cname))
    del etf_df

    sw3_ov = sec_map["sw3_overrides"]
    sw2_mp = sec_map["sw2_to_etf"]
    cs_mp = sec_map["csrc_to_etf"]
    sw3_to_eid = np.array([ec_to_id.get(sw3_ov.get(s, ""), -1) for s in l3_short], dtype=np.int16)
    sw2_to_eid = np.array([ec_to_id.get(sw2_mp.get(s, ""), -1) for s in l2_short], dtype=np.int16)
    csrc_to_eid = np.array([ec_to_id.get(cs_mp.get(s, ""), -1) for s in csrc_prefs], dtype=np.int16)

    # Stream univ_{tag}.parquet >= 2021-01-04 in 350k Arrow batches -> zero 6.46M Python string objects!
    pf_u = pq.ParquetFile(cm.CACHE_DIR / f"univ_{tag}.parquet")
    u_cols = ["dt", "c6", "mcap_yi_t1", "amt_yi_t1", "ret_5d_t1", "ret_20d_t1", "ret_60d_t1",
              "above_ma20_t1", "at_hi20_t1", "is_20cm", "sw2_id", "sw3_id", "csrc_id"]
    stocks21: list[str] = []
    c6_to_s21: dict[str, int] = {}
    b_di, b_si, b_pe = [], [], []
    b_r5, b_r20, b_r60, b_ma, b_hi, b_mc, b_am, b_i20 = [], [], [], [], [], [], [], []
    etf_live = np.any(np.isfinite(etf_cube), axis=2)
    for batch in pf_u.iter_batches(batch_size=350_000, columns=u_cols):
        dfb = batch.to_pandas()
        sub = dfb[dfb["dt"] >= "2021-01-04"]
        if sub.empty:
            del dfb, sub; continue
        di_b = np.array([dt21_to_i[d] for d in sub["dt"].to_numpy()], dtype=np.int32)
        b_di.append(di_b)
        s_ids = np.empty(len(sub), dtype=np.int32)
        for idx_s, c in enumerate(sub["c6"].to_numpy()):
            si = c6_to_s21.get(c)
            if si is None:
                si = len(stocks21); stocks21.append(c); c6_to_s21[c] = si
            s_ids[idx_s] = si
        b_si.append(s_ids)
        sw3_b = sub["sw3_id"].to_numpy(dtype=np.int32)
        sw2_b = sub["sw2_id"].to_numpy(dtype=np.int32)
        cs_b = sub["csrc_id"].to_numpy(dtype=np.int32)
        e3 = np.where(sw3_b >= 0, sw3_to_eid[np.maximum(sw3_b, 0)], -1)
        pe_b = np.where((e3 >= 0) & etf_live[di_b, np.maximum(e3, 0)], e3, -1)
        e2 = np.where(sw2_b >= 0, sw2_to_eid[np.maximum(sw2_b, 0)], -1)
        m2 = (pe_b < 0) & (e2 >= 0) & etf_live[di_b, np.maximum(e2, 0)]
        pe_b[m2] = e2[m2]
        ec = np.where(cs_b >= 0, csrc_to_eid[np.maximum(cs_b, 0)], -1)
        mc = (pe_b < 0) & (ec >= 0) & etf_live[di_b, np.maximum(ec, 0)]
        pe_b[mc] = ec[mc]
        b_pe.append(pe_b.astype(np.int16))
        b_r5.append(sub["ret_5d_t1"].to_numpy(dtype=np.float32))
        b_r20.append(sub["ret_20d_t1"].to_numpy(dtype=np.float32))
        b_r60.append(sub["ret_60d_t1"].to_numpy(dtype=np.float32))
        b_ma.append(sub["above_ma20_t1"].to_numpy(dtype=np.float32))
        b_hi.append(sub["at_hi20_t1"].to_numpy(dtype=np.float32))
        b_mc.append(sub["mcap_yi_t1"].to_numpy(dtype=np.float32))
        b_am.append(sub["amt_yi_t1"].to_numpy(dtype=np.float32))
        b_i20.append(sub["is_20cm"].to_numpy(dtype=np.float32))
        del dfb, sub
    del pf_u
    u21_di = np.concatenate(b_di); u21_si = np.concatenate(b_si); pri_eid = np.concatenate(b_pe)
    u_r5_arr = np.concatenate(b_r5); u_r20_arr = np.concatenate(b_r20); u_r60_arr = np.concatenate(b_r60)
    u_ma_arr = np.concatenate(b_ma); u_hi_arr = np.concatenate(b_hi); u_mc_arr = np.concatenate(b_mc)
    u_am_arr = np.concatenate(b_am); u_is20_arr = np.concatenate(b_i20)
    del b_di, b_si, b_pe, b_r5, b_r20, b_r60, b_ma, b_hi, b_mc, b_am, b_i20
    stocks21_arr = np.array(stocks21, dtype=object)
    n21 = len(u21_di)
    pa.default_memory_pool().release_unused(); gc.collect()

    generic_kpl = set(sec_map.get("generic_excluded_tags", []))
    c_rules = [(rule["keywords"], ec_to_id.get(rule["etf_code"], -1)) for rule in sec_map["concept_rules"] if ec_to_id.get(rule["etf_code"], -1) >= 0]
    plate_to_cands: dict[str, list[int]] = {}

    def map_plate_eid(d: int, pl: str) -> int:
        cands = plate_to_cands.get(pl)
        if cands is None:
            if pl in generic_kpl:
                cands = []
            else:
                cands = [eid for kws, eid in c_rules if any(kw in pl for kw in kws)]
            plate_to_cands[pl] = cands
        for eid in cands:
            if etf_live[d, eid]:
                return eid
        return -1

    kpl_by_day_stocks: dict[int, list[tuple[str, int, int]]] = defaultdict(list)
    for kp in (cm.DATA_DIR / "kpl_plates_2018_2026_merged.jsonl",):
        with open(kp, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip(): continue
                obj = json.loads(ln)
                dt = str(obj.get("date", ""))[:10]
                if dt < "2020-09-01" or dt > cutoff: continue
                av_i = int(cm.map_pub_dt_to_avail_idx(np.array([f"{dt} 15:30:00"], dtype=object), cal_dates)[0])
                if av_i >= len(cal_dates): continue
                av_dt = cal_dates[av_i]
                d21 = dt21_to_i.get(av_dt, -1)
                if d21 < 0: continue
                for pl in obj.get("plates", []):
                    pnm = str(pl.get("plate", ""))
                    if pnm in generic_kpl: continue
                    for st in pl.get("stocks", []):
                        if isinstance(st, list) and len(st) >= 3:
                            si = c6_to_s21.get(str(st[0]).zfill(6))
                            if si is not None:
                                zt_flag = 1 if ("板" in str(st[2]) or "涨停" in str(st[2])) else 0
                                kpl_by_day_stocks[d21].append((pnm, si, zt_flag))

    # Compact day index (~26 MB instead of 500 MB Python defaultdict(list))
    order_d = np.argsort(u21_di, kind="mergesort").astype(np.int32)
    di_s = u21_di[order_d]
    day_slices: dict[int, np.ndarray] = {}
    if n21 > 0:
        chg_d = np.flatnonzero(di_s[1:] != di_s[:-1]) + 1
        bds_d = np.concatenate(([0], chg_d, [n21]))
        for i in range(len(bds_d) - 1):
            st, en = int(bds_d[i]), int(bds_d[i + 1])
            day_slices[int(di_s[st])] = order_d[st:en]
    del di_s

    kpl_cols = [
        "f5_kpl_cnt_40d", "f5_kpl_direct_zt_5d_t1", "f5_kpl_direct_zt_20d_t1",
        "f5_kpl_best_th_ret5_t1", "f5_kpl_best_th_ret20_t1", "f5_kpl_best_th_breadth_ma20_t1",
        "f5_kpl_best_th_amt_share_t1", "f5_kpl_leader200_hi20_t1", "f5_kpl_leader_lag_5d_t1", "f5_kpl_leader_lag_20d_t1",
        "f5_etf_hyped_ret_5d_t1", "f5_etf_hyped_ret_20d_t1", "f5_etf_hyped_vol_5v20_t1",
        "f5_etf_all_concept_cnt_t1", "f5_etf_all_concept_max_ret5d_t1", "f5_etf_all_concept_mean_ret5d_t1", "f5_etf_all_concept_max_vol5v20_t1",
    ]
    kpl_arrs = {c: np.full(n21, np.nan, dtype=np.float32) for c in kpl_cols}
    for c in ("f5_kpl_cnt_40d", "f5_kpl_direct_zt_5d_t1", "f5_kpl_direct_zt_20d_t1", "f5_etf_all_concept_cnt_t1", "f5_kpl_leader200_hi20_t1"):
        kpl_arrs[c].fill(0.0)

    plate_mem40: dict[str, dict[int, int]] = defaultdict(dict)
    stk_zt_days: list[list[int]] = [[] for _ in range(len(stocks21))]

    for d in range(n_d21):
        for pnm, si, ztf in kpl_by_day_stocks.get(d, []):
            plate_mem40[pnm][si] = d
            if ztf:
                stk_zt_days[si].append(d)

        row_ids = day_slices.get(d)
        if row_ids is None or len(row_ids) == 0:
            continue
        si_to_row = {int(u21_si[rid]): int(rid) for rid in row_ids}
        mkt_a = float(np.sum(u_am_arr[row_ids])) + 1e-6

        stk_plates: dict[int, list[str]] = defaultdict(list)
        plate_stats: dict[str, tuple[float, float, float, float, float]] = {}
        for pnm in list(plate_mem40.keys()):
            pm = plate_mem40[pnm]
            stale = [s for s, ld in pm.items() if ld < d - 39]
            for s in stale:
                del pm[s]
            if not pm:
                del plate_mem40[pnm]; continue
            act_rids = [si_to_row[s] for s in pm if s in si_to_row]
            if len(act_rids) < 3:
                continue
            r5m = float(np.nanmean(u_r5_arr[act_rids]))
            r20m = float(np.nanmean(u_r20_arr[act_rids]))
            mab = float(np.mean(u_ma_arr[act_rids]))
            ash = float(np.sum(u_am_arr[act_rids])) / mkt_a
            hi200 = float(np.max(u_hi_arr[act_rids] * (u_mc_arr[act_rids] >= 200.0)))
            plate_stats[pnm] = (r5m, r20m, mab, ash, hi200)
            for s in pm:
                if s in si_to_row:
                    stk_plates[s].append(pnm)

        for s, rid in si_to_row.items():
            zlist = stk_zt_days[s]
            if zlist:
                kpl_arrs["f5_kpl_direct_zt_5d_t1"][rid] = float(sum(1 for zd in zlist if zd >= d - 4))
                kpl_arrs["f5_kpl_direct_zt_20d_t1"][rid] = float(sum(1 for zd in zlist if zd >= d - 19))
            plist = stk_plates.get(s)
            if not plist:
                continue
            kpl_arrs["f5_kpl_cnt_40d"][rid] = float(len(plist))
            best_p = max(plist, key=lambda p: plate_stats[p][0])
            r5m, r20m, mab, ash, hi200 = plate_stats[best_p]
            kpl_arrs["f5_kpl_best_th_ret5_t1"][rid] = r5m
            kpl_arrs["f5_kpl_best_th_ret20_t1"][rid] = r20m
            kpl_arrs["f5_kpl_best_th_breadth_ma20_t1"][rid] = mab
            kpl_arrs["f5_kpl_best_th_amt_share_t1"][rid] = ash
            kpl_arrs["f5_kpl_leader200_hi20_t1"][rid] = max(plate_stats[p][4] for p in plist)
            kpl_arrs["f5_kpl_leader_lag_5d_t1"][rid] = r5m - float(u_r5_arr[rid])
            kpl_arrs["f5_kpl_leader_lag_20d_t1"][rid] = r20m - float(u_r20_arr[rid])

            eids = sorted({eid for eid in (map_plate_eid(d, p) for p in plist) if eid >= 0})
            if eids:
                kpl_arrs["f5_etf_all_concept_cnt_t1"][rid] = float(len(eids))
                best_eid = map_plate_eid(d, best_p)
                if best_eid < 0: best_eid = eids[0]
                kpl_arrs["f5_etf_hyped_ret_5d_t1"][rid] = etf_cube[d, best_eid, 1]
                kpl_arrs["f5_etf_hyped_ret_20d_t1"][rid] = etf_cube[d, best_eid, 2]
                kpl_arrs["f5_etf_hyped_vol_5v20_t1"][rid] = etf_cube[d, best_eid, 6]
                r5s = [etf_cube[d, e, 1] for e in eids if np.isfinite(etf_cube[d, e, 1])]
                v5s = [etf_cube[d, e, 6] for e in eids if np.isfinite(etf_cube[d, e, 6])]
                if r5s:
                    kpl_arrs["f5_etf_all_concept_max_ret5d_t1"][rid] = float(np.max(r5s))
                    kpl_arrs["f5_etf_all_concept_mean_ret5d_t1"][rid] = float(np.mean(r5s))
                if v5s:
                    kpl_arrs["f5_etf_all_concept_max_vol5v20_t1"][rid] = float(np.max(v5s))

    del kpl_by_day_stocks, order_d, day_slices, plate_mem40, stk_zt_days, u_hi_arr, u_am_arr
    gc.collect()

    # Precompute cross-sectional rank for pri_etf ret5d (~26 MB)
    ok_pri = pri_eid >= 0
    pri_r5_full = np.full(n21, np.nan, dtype=np.float32)
    pri_r5_full[ok_pri] = etf_cube[u21_di[ok_pri], pri_eid[ok_pri], 1]
    df_rk = pd.DataFrame({"di": u21_di, "r5": pri_r5_full})
    etf_pri_ret5_mkt_rank = df_rk.groupby("di", sort=False)["r5"].rank(pct=True).to_numpy(dtype=np.float32)
    del df_rk, pri_r5_full, ok_pri; gc.collect()

    # --- 2A. Load RD047 T-1 Main Theme Beta & Wave2 AFTER KPL frees RAM ---
    rd47_dir = cm.SIM / "backtests_astock2/rd047_main_theme_beta_wave2_20261126/_cache"
    rd_tag = "trunc24" if cutoff <= "2024-12-31" else "full"
    m47 = json.load(open(rd47_dir / f"meta_{rd_tag}.json", encoding="utf-8"))
    s47_to_i = {s: i for i, s in enumerate(m47["stocks"])}
    d47_prev_map = {m47["cal_dts"][i]: i - 1 for i in range(1, len(m47["cal_dts"]))}
    last_47_dt = m47["cal_dts"][-1]
    last_47_idx = len(m47["cal_dts"]) - 1

    di21_to_47 = np.array([d47_prev_map.get(d_s, last_47_idx if d_s > last_47_dt else -1) for d_s in cal21], dtype=np.int32)
    s21_to_47 = np.array([s47_to_i.get(c, -1) for c in stocks21], dtype=np.int32)

    with np.load(rd47_dir / f"theme_scores_{rd_tag}.npz") as ts47_npz:
        dyn_s = ts47_npz["stk_dyn_score"].astype(np.float32)
        dyn_chg5 = np.full_like(dyn_s, np.nan)
        dyn_chg5[5:] = dyn_s[5:] - dyn_s[:-5]
        dyn_max20 = dyn_s.copy()
        for k in range(1, 20):
            dyn_max20[k:] = np.fmax(dyn_max20[k:], dyn_s[:-k])

        sw3_s = ts47_npz["stk_sw3_score"].astype(np.float32)
        switched_s = ts47_npz["stk_switched"].astype(np.float32)
        best_tid_s = ts47_npz["stk_best_tid"].astype(np.int32)
        rd47_th_pairs = [
            ("s_flow", "f5_rd047_s_flow_t1"), ("s_trend", "f5_rd047_s_trend_t1"), ("s_sent", "f5_rd047_s_sent_t1"),
            ("s_life", "f5_rd047_s_life_t1"), ("s_cat", "f5_rd047_s_cat_t1"), ("th_ex5", "f5_rd047_th_ex5_t1"),
            ("th_ex20", "f5_rd047_th_ex20_t1"), ("amt_share_5d", "f5_rd047_amt_share5d_t1"),
            ("th_ma20_r", "f5_rd047_ma20_r_t1"), ("th_zt", "f5_rd047_zt_t1"), ("th_n", "f5_rd047_th_n_t1"),
        ]
        rd47_th_mats = {dst_k: ts47_npz[src_k].astype(np.float32) for src_k, dst_k in rd47_th_pairs}

    rd47_cols = [
        "f5_rd047_dyn_score_t1", "f5_rd047_sw3_score_t1", "f5_rd047_switched_t1", "f5_rd047_dyn_minus_sw3_t1",
        "f5_rd047_s_flow_t1", "f5_rd047_s_trend_t1", "f5_rd047_s_sent_t1", "f5_rd047_s_life_t1", "f5_rd047_s_cat_t1",
        "f5_rd047_th_ex5_t1", "f5_rd047_th_ex20_t1", "f5_rd047_amt_share5d_t1", "f5_rd047_ma20_r_t1", "f5_rd047_zt_t1", "f5_rd047_th_n_t1",
        "f5_rd047_score_chg_5d_t1", "f5_rd047_score_max_20d_t1", "f5_rd047_wave2_pullback_t1",
    ]
    etf_cols = (
        [f"f5_etf_pri_{cname}_t1" for cname in etf_mat_cols]
        + [
            "f5_stk_minus_pri_etf_5d_t1", "f5_stk_minus_pri_etf_20d_t1", "f5_stk_minus_pri_etf_60d_t1",
            "f5_etf_hyped_minus_pri_5d_t1", "f5_etf_hyped_vs_stk_lag_5d", "f5_etf_pri_flow_x_stk_lag_5d",
            "f5_etf_resonance_score_t1", "f5_etf_pri_accel_5v20_t1",
            "f5_etf_broad_300_vs_1000_5d_x_mcap", "f5_etf_cyb_vs_300_5d_x_20cm", "f5_etf_pri_ret5_mkt_rank",
        ]
    )
    ext_names = ["dt", "c6"] + rd47_cols + kpl_cols + etf_cols

    out_21_p = cm.CACHE_DIR / f"f5_21_ext_{tag}.parquet"
    writer = None; bs = 250_000
    for s in range(0, n21, bs):
        e = min(s + bs, n21)
        nc = e - s
        di_sl = u21_di[s:e]; si_sl = u21_si[s:e]

        # RD047 chunk
        d_c = di21_to_47[di_sl]; s_c = s21_to_47[si_sl]
        ok_c = (d_c >= 0) & (s_c >= 0)
        di_ok = d_c[ok_c]; si_ok = s_c[ok_c]
        tid_ok = best_tid_s[di_ok, si_ok]
        ok_tid = tid_ok >= 0
        ok_both = np.flatnonzero(ok_c)[ok_tid]
        di_t = di_ok[ok_tid]; tid_t = tid_ok[ok_tid]

        rd_c = {c: np.full(nc, np.nan, dtype=np.float32) for c in rd47_cols}
        rd_c["f5_rd047_dyn_score_t1"][ok_c] = dyn_s[di_ok, si_ok]
        rd_c["f5_rd047_sw3_score_t1"][ok_c] = sw3_s[di_ok, si_ok]
        rd_c["f5_rd047_switched_t1"][ok_c] = switched_s[di_ok, si_ok]
        rd_c["f5_rd047_dyn_minus_sw3_t1"][ok_c] = rd_c["f5_rd047_dyn_score_t1"][ok_c] - rd_c["f5_rd047_sw3_score_t1"][ok_c]
        rd_c["f5_rd047_score_chg_5d_t1"][ok_c] = dyn_chg5[di_ok, si_ok]
        rd_c["f5_rd047_score_max_20d_t1"][ok_c] = dyn_max20[di_ok, si_ok]
        rd_c["f5_rd047_wave2_pullback_t1"][ok_c] = ((dyn_max20[di_ok, si_ok] >= 70.0) & (u_ma_arr[s:e][ok_c] == 1) & (u_r5_arr[s:e][ok_c] < 0)).astype(np.float32)
        for dst_k, mat in rd47_th_mats.items():
            rd_c[dst_k][ok_both] = mat[di_t, tid_t]

        # ETF chunk
        pe_c = pri_eid[s:e]; ok_p = pe_c >= 0; di_p = di_sl[ok_p]; pe_ok = pe_c[ok_p]
        et_c = {}
        for ci, cname in enumerate(etf_mat_cols):
            arr = np.full(nc, np.nan, dtype=np.float32)
            arr[ok_p] = etf_cube[di_p, pe_ok, ci]
            et_c[f"f5_etf_pri_{cname}_t1"] = arr

        r5_c = u_r5_arr[s:e]; r20_c = u_r20_arr[s:e]; r60_c = u_r60_arr[s:e]
        r300_c = r300_d21[di_sl]; r1000_c = r1000_d21[di_sl]; rcyb_c = rcyb_d21[di_sl]
        et_c["f5_stk_minus_pri_etf_5d_t1"] = (r5_c - et_c["f5_etf_pri_ret_5d_t1"]).astype(np.float32)
        et_c["f5_stk_minus_pri_etf_20d_t1"] = (r20_c - et_c["f5_etf_pri_ret_20d_t1"]).astype(np.float32)
        et_c["f5_stk_minus_pri_etf_60d_t1"] = (r60_c - et_c["f5_etf_pri_ret_60d_t1"]).astype(np.float32)
        et_c["f5_etf_hyped_minus_pri_5d_t1"] = (kpl_arrs["f5_etf_hyped_ret_5d_t1"][s:e] - et_c["f5_etf_pri_ret_5d_t1"]).astype(np.float32)
        et_c["f5_etf_hyped_vs_stk_lag_5d"] = (kpl_arrs["f5_etf_hyped_ret_5d_t1"][s:e] - r5_c).astype(np.float32)
        et_c["f5_etf_pri_flow_x_stk_lag_5d"] = (et_c["f5_etf_pri_vol_5v20_t1"] * (-et_c["f5_stk_minus_pri_etf_5d_t1"])).astype(np.float32)
        et_c["f5_etf_resonance_score_t1"] = (et_c["f5_etf_pri_ex300_5d_t1"] * et_c["f5_etf_pri_vol_5v20_t1"]).astype(np.float32)
        et_c["f5_etf_pri_accel_5v20_t1"] = (et_c["f5_etf_pri_ret_5d_t1"] * 4.0 - et_c["f5_etf_pri_ret_20d_t1"]).astype(np.float32)
        et_c["f5_etf_broad_300_vs_1000_5d_x_mcap"] = ((r300_c - r1000_c) * np.log1p(u_mc_arr[s:e])).astype(np.float32)
        et_c["f5_etf_cyb_vs_300_5d_x_20cm"] = ((rcyb_c - r300_c) * u_is20_arr[s:e]).astype(np.float32)
        et_c["f5_etf_pri_ret5_mkt_rank"] = etf_pri_ret5_mkt_rank[s:e]

        arrays = (
            [pa.array(cal21_arr[di_sl]), pa.array(stocks21_arr[si_sl])]
            + [pa.array(rd_c[c]) for c in rd47_cols]
            + [pa.array(kpl_arrs[c][s:e]) for c in kpl_cols]
            + [pa.array(et_c[c]) for c in etf_cols]
        )
        tbl = pa.Table.from_arrays(arrays, names=ext_names)
        if writer is None:
            writer = pq.ParquetWriter(out_21_p, tbl.schema, compression="zstd")
        writer.write_table(tbl)
        del rd_c, et_c, arrays, tbl
        pa.default_memory_pool().release_unused()
    if writer: writer.close()
    cm.check_mem_guard("F5_21 complete")
    print(f"[F5_21_SECTOR_ETF_CLUSTER] Done in {time.time()-t0:.1f}s", flush=True)


# ==============================================================================
# WORKER 2: FAMILY 6 (F6_RD_CROSSMARKET, ~70 factors)
# ==============================================================================
def _worker_f6(cutoff: str, tag: str) -> None:
    t0 = time.time()
    cal_dates = np.array(json.load(open(cm.CACHE_DIR / f"cal_{tag}.json")), dtype=str)
    l1_names, l2_short, l3_short, csrc_prefs, _ = load_ind_vocabs(cutoff)

    pre_nm = prepare_pit_name_events(cutoff, cal_dates)

    p3 = pd.read_parquet(cm.ROOT / "output/china_policy_macro_rd027_20261125/data_pillars/pillar3_sector_traffic_lights.parquet")
    p3["tdt"] = pd.to_datetime(p3["tradable_date"]).dt.strftime("%Y-%m-%d")
    p3 = p3[p3["tdt"] <= cutoff].copy()
    p3_secs = sorted(p3["sector_code"].unique())
    p3_sec_to_id = {s: i for i, s in enumerate(p3_secs)}
    n_p3s = len(p3_secs)
    n_cal = len(cal_dates)

    # Precompute (n_cal, n_p3s) daily rolling sums of Pillar3 signals strictly <= d!
    g_p3_gr = np.zeros((n_cal, n_p3s), dtype=np.float32)
    g_p3_rd = np.zeros((n_cal, n_p3s), dtype=np.float32)
    g_p3_pol = np.zeros((n_cal, n_p3s), dtype=np.float32)
    g_p3_int = np.zeros((n_cal, n_p3s), dtype=np.float32)
    g_p3_dereg = np.zeros((n_cal, n_p3s), dtype=np.float32)
    g_p3_sub = np.zeros((n_cal, n_p3s), dtype=np.float32)

    p3["di"] = np.searchsorted(cal_dates, p3["tdt"].to_numpy(dtype=str), side="left")
    for r in p3.itertuples(index=False):
        di = int(r.di); si = p3_sec_to_id[r.sector_code]
        if di < 0 or di >= n_cal: continue
        pol = float(r.signal_polarity); inten = float(r.intensity); stype = str(r.signal_type)
        if pol > 0: g_p3_gr[di, si] += 1.0
        elif pol < 0: g_p3_rd[di, si] += 1.0
        g_p3_pol[di, si] += pol * inten
        g_p3_int[di, si] += inten
        if "DEREG" in stype or "MA" in stype: g_p3_dereg[di, si] += 1.0
        if "SUBSIDY" in stype: g_p3_sub[di, si] += 1.0

    def rsum_p3(arr, w):
        cs = np.cumsum(arr, axis=0, dtype=np.float64)
        out = cs.copy()
        if w < n_cal: out[w:] = cs[w:] - cs[:-w]
        return out.astype(np.float32)

    def days_since_p3(arr):
        out = np.full_like(arr, 250.0)
        last = np.full(n_p3s, -9999, dtype=np.int32)
        for d in range(n_cal):
            h = arr[d] > 0; last[h] = d
            out[d] = np.where(last >= 0, np.minimum(d - last, 250), 250).astype(np.float32)
        return out

    p3_gr20 = rsum_p3(g_p3_gr, 20); p3_gr60 = rsum_p3(g_p3_gr, 60); p3_gr120 = rsum_p3(g_p3_gr, 120)
    p3_rd60 = rsum_p3(g_p3_rd, 60); p3_rd120 = rsum_p3(g_p3_rd, 120)
    p3_pol20 = rsum_p3(g_p3_pol, 20); p3_pol60 = rsum_p3(g_p3_pol, 60); p3_pol120 = rsum_p3(g_p3_pol, 120)
    p3_int60 = rsum_p3(g_p3_int, 60); p3_der60 = rsum_p3(g_p3_dereg, 60); p3_sub60 = rsum_p3(g_p3_sub, 60)
    p3_ds_gr = days_since_p3(g_p3_gr); p3_ds_rd = days_since_p3(g_p3_rd)

    # Map sw1/sw2 -> Pillar3 sector id
    def sw_to_p3_name(s1: str, s2: str, nm: str, mc: float) -> str:
        if s2 == "证券Ⅱ": return "BROKERAGE"
        if s1 == "银行": return "BANK"
        if s1 == "房地产" or s2 in ("装修建材", "水泥", "家居用品"): return "REAL_ESTATE"
        if s1 == "医药生物": return "PHARMA"
        if s1 == "国防军工": return "DEFENSE_AERO"
        if s1 == "电力设备" or s2 in ("电池", "光伏设备", "风电设备", "电网设备"): return "NEW_ENERGY"
        if s1 == "电子": return "SEMI_HARDTECH"
        if s1 in ("计算机", "传媒", "通信"): return "TMT_AI_MEDIA"
        if s2 in ("白酒Ⅱ",): return "CONSUMPTION_BAIJIU"
        if s1 in ("家用电器", "汽车", "美容护理", "商贸零售", "社会服务", "食品饮料", "纺织服饰"): return "CONS_OPT"
        if s1 in ("煤炭", "钢铁", "有色金属", "基础化工", "石油石化"): return "SUPPLY_CYCLICAL"
        if mc < 35.0: return "MICRO_SHELL"
        if any(k in nm for k in ("中国", "中铁", "中建", "中交", "中车", "中船", "中核", "华能", "华电", "大唐", "国电")): return "CENTRAL_SOE_DIV"
        return "CENTRAL_SOE_DIV" if mc >= 300 else "MICRO_SHELL"

    # 2. National Team ETF daily + RD049 daily regime (strictly <= T-1!)
    nt_df = pd.read_parquet(cm.ROOT / "output/csrc_policy_100factors_20261114/national_team/etf_national_team_daily.parquet")
    nt_df["dt"] = pd.to_datetime(nt_df["date"]).dt.strftime("%Y-%m-%d")
    nt_df = nt_df[nt_df["dt"] <= cutoff].sort_values("dt").reset_index(drop=True)
    # Shift by 1 trading day (available next trading day)
    nt_df["avail_idx"] = cm.map_pub_dt_to_avail_idx((nt_df["dt"] + " 17:00:00").to_numpy(), cal_dates)
    nt_df = nt_df[nt_df["avail_idx"] < n_cal].drop_duplicates("avail_idx", keep="last")
    # Build (n_cal,) forward-filled up to 5 days for end-of-Nov gap
    nt_grid = pd.DataFrame({"avail_idx": np.arange(n_cal)}).merge(nt_df, on="avail_idx", how="left").ffill(limit=8).fillna(0.0)
    nt_300_1d = nt_grid["etf_csi300_flow_yi"].to_numpy(dtype=np.float32)
    nt_50_1d = nt_grid["etf_sse50_flow_yi"].to_numpy(dtype=np.float32)
    nt_500_1d = nt_grid["etf_csi500_flow_yi"].to_numpy(dtype=np.float32)
    nt_1000_1d = nt_grid["etf_csi1000_flow_yi"].to_numpy(dtype=np.float32)
    nt_cyb_1d = nt_grid["etf_chinext_flow_yi"].to_numpy(dtype=np.float32)
    nt_kcb_1d = nt_grid["etf_star50_flow_yi"].to_numpy(dtype=np.float32)
    nt_300m1000 = nt_grid["etf_300_minus_1000_flow_yi"].to_numpy(dtype=np.float32)
    nt_consec = nt_grid["nt_consec_buy_days"].to_numpy(dtype=np.float32)
    nt_spike = nt_grid["etf_amt_spike_20d"].to_numpy(dtype=np.float32)
    del nt_df, nt_grid

    # RD049 regime (2021-2026)
    r49 = pd.read_parquet(cm.SIM / "backtests_astock2/rd049_traffic_light_granular_20261126/_cache/rd049_daily_regime_pit.parquet")
    r49 = r49[r49["trade_date"] <= cutoff].copy()
    r49["di"] = np.searchsorted(cal_dates, r49["trade_date"].to_numpy(dtype=str), side="left")
    r49_grid = pd.DataFrame({"di": np.arange(n_cal)}).merge(r49, on="di", how="left").ffill(limit=3).fillna(0.0)
    r49_nt_v3 = r49_grid["nt_v3_score_eod_t1"].to_numpy(dtype=np.float32)
    r49_zt60 = r49_grid["L1_zt_pct60_t1"].to_numpy(dtype=np.float32)
    r49_ice = r49_grid["th_style_ice_point_sig_t1"].to_numpy(dtype=np.float32)
    r49_erp = r49_grid["th_macro_erp_pct750_t1"].to_numpy(dtype=np.float32)
    r49_mrg = r49_grid["mkt_margin_to_float_pct_t1"].to_numpy(dtype=np.float32)
    r49_vix = r49_grid["us_vix_pct250_on"].to_numpy(dtype=np.float32)
    r49_tnx = r49_grid["us_tnx_chg5d_on"].to_numpy(dtype=np.float32)
    r49_cuau = r49_grid["comm_cu_au_ratio_ret20_t1"].to_numpy(dtype=np.float32)
    r49_wp = r49_grid["wp_net_trading_pct_5y_pit"].to_numpy(dtype=np.float32)
    r49_mr = r49_grid["th_macro_merrill_clock_t1"].to_numpy(dtype=np.float32)
    r49_pol = r49_grid["pol_rescue_signal_10d"].to_numpy(dtype=np.float32)
    del r49, r49_grid

    # 3. RD048-B US Supply Chain (strictly us_date < T!) + Global Commodities (strictly us_date < T!)
    us_dir = cm.DATA_DIR / "us_price_db"
    us_etf_tickers = ["SMH", "DRIV", "BOTZ", "XBI", "COPX", "ITA", "QQQ", "SPY"]
    us_stk_tickers = ["NVDA", "AAPL", "AVGO", "TSM", "ETN", "TSLA", "LLY", "FCX", "LMT", "MSFT"]
    all_us = pd.read_parquet(us_dir / "all_daily.parquet", columns=["date", "ticker", "adj_close"],
                             filters=[("ticker", "in", us_stk_tickers), ("date", ">=", pd.Timestamp("2014-01-01")), ("date", "<", pd.Timestamp(cutoff))])
    all_us["us_dt"] = pd.to_datetime(all_us["date"]).dt.strftime("%Y-%m-%d")
    us_frames = [all_us[["us_dt", "ticker", "adj_close"]]]
    for tk in us_etf_tickers:
        p = (us_dir / "benchmarks" / f"{tk}.parquet") if tk in ("QQQ", "SPY") else (us_dir / "sectors" / f"{tk}.parquet")
        df_e = pd.read_parquet(p).reset_index()
        dc = "date" if "date" in df_e.columns else ("Date" if "Date" in df_e.columns else df_e.columns[0])
        s_dt = pd.to_datetime(df_e[dc])
        if isinstance(s_dt.dtype, pd.DatetimeTZDtype): s_dt = s_dt.dt.tz_localize(None)
        df_e["us_dt"] = s_dt.dt.strftime("%Y-%m-%d")
        df_e = df_e[(df_e["us_dt"] >= "2014-01-01") & (df_e["us_dt"] < cutoff)].copy()
        df_e["ticker"] = tk
        px_c = "adj_close" if "adj_close" in df_e.columns else "close"
        us_frames.append(df_e[["us_dt", "ticker", "adj_close" if "adj_close" in df_e.columns else "close"]].rename(columns={px_c: "adj_close"}))
    us_df = pd.concat(us_frames, ignore_index=True).sort_values(["ticker", "us_dt"]).drop_duplicates(["ticker", "us_dt"])
    del all_us, us_frames

    # Commodities
    comm_files = ["HG_F", "GC_F", "SI_F", "CL_F", "NG_F", "ALI_F", "ZN_F", "ZC_F", "ZB_F", "NQ_F"]
    comm_frames = []
    for cm_tk in comm_files:
        df_c = pd.read_parquet(us_dir / "commodities" / f"{cm_tk}.parquet").reset_index()
        dc = "date" if "date" in df_c.columns else ("Date" if "Date" in df_c.columns else df_c.columns[0])
        s_dt = pd.to_datetime(df_c[dc])
        if isinstance(s_dt.dtype, pd.DatetimeTZDtype): s_dt = s_dt.dt.tz_localize(None)
        df_c["us_dt"] = s_dt.dt.strftime("%Y-%m-%d")
        df_c = df_c[(df_c["us_dt"] >= "2014-01-01") & (df_c["us_dt"] < cutoff)].copy()
        df_c["ticker"] = cm_tk
        px_c = "adj_close" if "adj_close" in df_c.columns else "close"
        comm_frames.append(df_c[["us_dt", "ticker", px_c]].rename(columns={px_c: "adj_close"}))
    comm_df = pd.concat(comm_frames, ignore_index=True).sort_values(["ticker", "us_dt"]).drop_duplicates(["ticker", "us_dt"])
    del comm_frames

    # Compute 1d, 5d, 20d, 60d returns on US & Commodities and align STRICTLY us_dt < cal_date[d] (asof backward on cal_dates - 1 day!)
    def build_us_cal_grid(df_in: pd.DataFrame, tickers: list[str]):
        g = df_in.groupby("ticker", sort=False)
        df_in["r1"] = g["adj_close"].pct_change(fill_method=None)
        df_in["r5"] = df_in["adj_close"] / g["adj_close"].shift(5) - 1.0
        df_in["r20"] = df_in["adj_close"] / g["adj_close"].shift(20) - 1.0
        df_in["r60"] = df_in["adj_close"] / g["adj_close"].shift(60) - 1.0
        # Map us_dt strictly < T: use (us_dt + ' 23:59:59') -> searchsorted('right') in cal_dates -> always strictly > us_dt!
        # Wait: if us_dt = '2024-12-30' (Monday), US closes 2024-12-31 05:00 CST -> available on China '2024-12-31' (right index of '2024-12-30')!
        # If us_dt = '2024-12-31', right index of '2024-12-31' is >= len(cal_dates) when cutoff='2024-12-31'!
        us_max_arr = (pd.to_datetime(cal_dates) - pd.Timedelta(days=1)).strftime("%Y-%m-%d").to_numpy(dtype=str)
        out_cube = np.full((n_cal, len(tickers), 4), np.nan, dtype=np.float32)
        for ti, tk in enumerate(tickers):
            sub = df_in[df_in["ticker"] == tk].sort_values("us_dt")
            if sub.empty: continue
            sub_dt = sub["us_dt"].to_numpy(dtype=str)
            pos = np.searchsorted(sub_dt, us_max_arr, side="right") - 1
            ok = pos >= 0
            vals = sub[["r1", "r5", "r20", "r60"]].to_numpy(dtype=np.float32)
            out_cube[ok, ti, :] = vals[pos[ok]]
        return out_cube

    all_us_tks = us_etf_tickers + us_stk_tickers
    us_cube = build_us_cal_grid(us_df, all_us_tks)
    us_tk_id = {t: i for i, t in enumerate(all_us_tks)}
    comm_cube = build_us_cal_grid(comm_df, comm_files)
    comm_tk_id = {t: i for i, t in enumerate(comm_files)}
    del us_df, comm_df; gc.collect()

    us_bench_tks = ["SMH", "AAPL", "DRIV", "ETN", "XBI", "COPX", "ITA", "QQQ"]
    us_bench_ids = np.array([us_tk_id[t] for t in us_bench_tks], dtype=np.int32)
    us_drv_tks = ["NVDA", "AAPL", "TSLA", "ETN", "LLY", "FCX", "LMT", "MSFT"]
    us_drv_ids = np.array([us_tk_id[t] for t in us_drv_tks], dtype=np.int32)

    # Stream univ in 350k Arrow batches -> compute P3/SOE/US/Comm tags per batch (< 1.1 GB Peak RSS!)
    csrc_pref_by_id = {i: s for i, s in enumerate(csrc_prefs)}
    soe_kws = ("中国", "中铁", "中建", "中交", "中车", "中船", "中核", "华能", "华电", "大唐", "国电", "工行", "建行", "农行", "中海", "中煤")
    sw_triple_cache: dict[tuple[int, int, int], tuple[int, int, float, int, int, int, int, int]] = {}
    def get_ind_flags(i1: int, i2: int, ic: int):
        v = sw_triple_cache.get((i1, i2, ic))
        if v is not None:
            return v
        s1 = l1_names[i1] if i1 >= 0 else ""
        s2 = l2_short[i2] if i2 >= 0 else ""
        cp = csrc_pref_by_id.get(ic, "")
        ug = -1
        if s2 in ("半导体", "元件") or cp in ("C39",): ug = 0
        if s2 in ("消费电子", "光学光电子"): ug = 1
        elif s1 in ("汽车",) or s2 in ("电池", "自动化设备"): ug = 2
        elif s2 in ("电网设备", "电力"): ug = 3
        elif s1 == "医药生物": ug = 4
        elif s2 in ("工业金属", "贵金属", "小金属"): ug = 5
        elif s1 == "国防军工": ug = 6
        elif s1 in ("计算机", "传媒"): ug = 7
        cm_id, cm_dir = -1, 1.0
        if s2 in ("工业金属", "小金属"): cm_id = comm_tk_id["HG_F"]
        elif s2 == "贵金属": cm_id = comm_tk_id["GC_F"]
        elif s1 == "石油石化" or s2 in ("化学原料", "化学制品", "煤炭开采"): cm_id = comm_tk_id["CL_F"]
        elif s2 == "燃气Ⅱ": cm_id = comm_tk_id["NG_F"]
        elif s1 == "农林牧渔": cm_id = comm_tk_id["ZC_F"]
        elif s1 in ("交通运输", "航空机场"): cm_id = comm_tk_id["CL_F"]; cm_dir = -1.0
        elif s1 in ("电子", "计算机", "通信"): cm_id = comm_tk_id["NQ_F"]
        tc = 1 if s1 in ("电子", "计算机", "通信", "传媒") else 0
        cy = 1 if s1 in ("有色金属", "煤炭", "钢铁", "石油石化", "基础化工") else 0
        ph = 1 if s1 == "医药生物" else 0
        ev = 1 if s1 in ("汽车", "电力设备") else 0
        gc_f = 1 if s2 in ("工业金属", "贵金属", "小金属", "能源金属") else 0
        res = (ug, cm_id, cm_dir, tc, cy, ph, ev, gc_f)
        sw_triple_cache[(i1, i2, ic)] = res
        return res

    pf_u6 = pq.ParquetFile(cm.CACHE_DIR / f"univ_{tag}.parquet")
    u6_cols = ["date_idx", "c6", "mcap_yi_t1", "mcap_pct_t1", "ret_1d_t1", "ret_5d_t1", "ret_20d_t1",
               "is_20cm", "is_cyb", "is_kcb", "sw1_id", "sw2_id", "csrc_id"]
    stocks_u: list[str] = []
    c6_to_si_u: dict[str, int] = {}
    l_di, l_si, l_r1, l_r5, l_r20, l_pct = [], [], [], [], [], []
    l_i20, l_cyb, l_kcb = [], [], []
    l_p3, l_soe, l_tc, l_cy, l_ph, l_ev, l_gcu = [], [], [], [], [], [], []
    l_ug, l_cm, l_cmd = [], [], []

    for batch in pf_u6.iter_batches(batch_size=350_000, columns=u6_cols):
        dfb = batch.to_pandas()
        nb = len(dfb)
        pit_b, _, _ = eval_pit_names_and_themes(pre_nm, l2_short, dfb)
        sw1_b = dfb["sw1_id"].to_numpy(dtype=np.int32)
        sw2_b = dfb["sw2_id"].to_numpy(dtype=np.int32)
        cs_b = dfb["csrc_id"].to_numpy(dtype=np.int32)
        mc_b = dfb["mcap_yi_t1"].to_numpy(dtype=np.float32)

        si_b = np.empty(nb, dtype=np.int32)
        p3_b = np.zeros(nb, dtype=np.int16)
        soe_b = np.zeros(nb, dtype=np.int8); tc_b = np.zeros(nb, dtype=np.int8); cy_b = np.zeros(nb, dtype=np.int8)
        ph_b = np.zeros(nb, dtype=np.int8); ev_b = np.zeros(nb, dtype=np.int8); gcu_b = np.zeros(nb, dtype=np.int8)
        ug_b = np.full(nb, -1, dtype=np.int8); cm_b = np.full(nb, -1, dtype=np.int8); cmd_b = np.ones(nb, dtype=np.float32)

        for i, c in enumerate(dfb["c6"].to_numpy()):
            si = c6_to_si_u.get(c)
            if si is None:
                si = len(stocks_u); stocks_u.append(c); c6_to_si_u[c] = si
            si_b[i] = si
            i1, i2, ic = int(sw1_b[i]), int(sw2_b[i]), int(cs_b[i])
            s1 = l1_names[i1] if i1 >= 0 else ""
            s2 = l2_short[i2] if i2 >= 0 else ""
            nm = str(pit_b[i] or "")
            p3_b[i] = p3_sec_to_id.get(sw_to_p3_name(s1, s2, nm, float(mc_b[i])), 0)
            if any(k in nm for k in soe_kws):
                soe_b[i] = 1
            ug, cm_id, cm_dir, tc, cy, ph, ev, gcf = get_ind_flags(i1, i2, ic)
            ug_b[i] = ug; cm_b[i] = cm_id; cmd_b[i] = cm_dir
            tc_b[i] = tc; cy_b[i] = cy; ph_b[i] = ph; ev_b[i] = ev; gcu_b[i] = gcf

        l_di.append(dfb["date_idx"].to_numpy(dtype=np.int32))
        l_si.append(si_b)
        l_r1.append(dfb["ret_1d_t1"].to_numpy(dtype=np.float32))
        l_r5.append(dfb["ret_5d_t1"].to_numpy(dtype=np.float32))
        l_r20.append(dfb["ret_20d_t1"].to_numpy(dtype=np.float32))
        l_pct.append(dfb["mcap_pct_t1"].to_numpy(dtype=np.float32))
        l_i20.append(dfb["is_20cm"].to_numpy(dtype=np.int8))
        l_cyb.append(dfb["is_cyb"].to_numpy(dtype=np.int8))
        l_kcb.append(dfb["is_kcb"].to_numpy(dtype=np.int8))
        l_p3.append(p3_b); l_soe.append(soe_b); l_tc.append(tc_b); l_cy.append(cy_b)
        l_ph.append(ph_b); l_ev.append(ev_b); l_gcu.append(gcu_b)
        l_ug.append(ug_b); l_cm.append(cm_b); l_cmd.append(cmd_b)
        del dfb, pit_b

    del pf_u6, pre_nm
    u_di = np.concatenate(l_di); u_si = np.concatenate(l_si)
    u_r1 = np.concatenate(l_r1); u_r5 = np.concatenate(l_r5); u_r20 = np.concatenate(l_r20); u_pct = np.concatenate(l_pct)
    u_is20 = np.concatenate(l_i20); u_cyb = np.concatenate(l_cyb); u_kcb = np.concatenate(l_kcb)
    u_p3_sid = np.concatenate(l_p3)
    is_soe_proxy = np.concatenate(l_soe); is_tech_proxy = np.concatenate(l_tc); is_cyc_proxy = np.concatenate(l_cy)
    is_pharma_proxy = np.concatenate(l_ph); is_ev_proxy = np.concatenate(l_ev); is_gold_cu_proxy = np.concatenate(l_gcu)
    u_us_gid = np.concatenate(l_ug); u_comm_id = np.concatenate(l_cm); u_comm_dir = np.concatenate(l_cmd)
    del l_di, l_si, l_r1, l_r5, l_r20, l_pct, l_i20, l_cyb, l_kcb, l_p3, l_soe, l_tc, l_cy, l_ph, l_ev, l_gcu, l_ug, l_cm, l_cmd, p3
    n_u = len(u_di)
    stocks_u_arr = np.array(stocks_u, dtype=object)
    cal_dates_obj = cal_dates.astype(object)
    pa.default_memory_pool().release_unused()
    gc.collect()

    us_r1_matched = np.where(u_us_gid >= 0, us_cube[u_di, us_bench_ids[np.maximum(u_us_gid, 0)], 0], np.nan).astype(np.float32)
    comm_r1_matched = np.where(u_comm_id >= 0, comm_cube[u_di, np.maximum(u_comm_id, 0), 0] * u_comm_dir, np.nan).astype(np.float32)

    order = np.lexsort((u_di, u_si)).astype(np.int32)
    si_s = u_si[order]
    chg = np.flatnonzero(si_s[1:] != si_s[:-1]) + 1
    bds = np.concatenate(([0], chg, [n_u]))
    del si_s, chg

    def fast_roll_corr_beta_np(x_unsort: np.ndarray, y_unsort: np.ndarray, w: int = 120):
        corr_out = np.full(n_u, np.nan, dtype=np.float32)
        beta_out = np.full(n_u, np.nan, dtype=np.float32)
        xs = x_unsort[order]
        ys = y_unsort[order]
        vs = np.isfinite(xs) & np.isfinite(ys)
        corr_s = np.full(n_u, np.nan, dtype=np.float32)
        beta_s = np.full(n_u, np.nan, dtype=np.float32)
        for bi in range(len(bds) - 1):
            b0, b1 = int(bds[bi]), int(bds[bi + 1])
            m = b1 - b0
            if m < 40:
                continue
            v_b = vs[b0:b1]
            x_b = np.where(v_b, xs[b0:b1], 0.0).astype(np.float64)
            y_b = np.where(v_b, ys[b0:b1], 0.0).astype(np.float64)
            cs_n = np.cumsum(v_b.astype(np.int32))
            cs_x = np.cumsum(x_b)
            cs_y = np.cumsum(y_b)
            cs_xx = np.cumsum(x_b * x_b)
            cs_yy = np.cumsum(y_b * y_b)
            cs_xy = np.cumsum(x_b * y_b)
            cnt = cs_n.copy(); sx = cs_x.copy(); sy = cs_y.copy()
            sxx = cs_xx.copy(); syy = cs_yy.copy(); sxy = cs_xy.copy()
            if m > w:
                cnt[w:] -= cs_n[:-w]; sx[w:] -= cs_x[:-w]; sy[w:] -= cs_y[:-w]
                sxx[w:] -= cs_xx[:-w]; syy[w:] -= cs_yy[:-w]; sxy[w:] -= cs_xy[:-w]
            ok = cnt >= 40
            if not np.any(ok):
                continue
            cf = cnt[ok].astype(np.float64)
            mx = sx[ok] / cf; my = sy[ok] / cf
            cov = sxy[ok] / cf - mx * my
            vx = np.maximum(sxx[ok] / cf - mx * mx, 0.0)
            vy = np.maximum(syy[ok] / cf - my * my, 0.0)
            corr_s[b0:b1][ok] = np.clip(cov / np.sqrt(np.maximum(vx * vy, 1e-12)), -1.0, 1.0).astype(np.float32)
            beta_s[b0:b1][ok] = np.clip(cov / np.maximum(vy, 1e-8), -5.0, 5.0).astype(np.float32)
        corr_out[order] = corr_s
        beta_out[order] = beta_s
        del xs, ys, vs, corr_s, beta_s
        return corr_out, beta_out

    us_corr120, us_beta120 = fast_roll_corr_beta_np(u_r1, us_r1_matched, 120)
    _, comm_beta120 = fast_roll_corr_beta_np(u_r1, comm_r1_matched, 120)
    del order, bds, us_r1_matched, comm_r1_matched
    gc.collect()
    cm.check_mem_guard("F6 computed rolling cross-market betas")

    # Write F6 (70 factors) in 500k batches -> covers BOTH 2015-2026 long AND 2021-2026!
    out_p = cm.CACHE_DIR / f"f6_long_{tag}.parquet"
    writer = None; bs = 500_000
    for s in range(0, n_u, bs):
        e = min(s + bs, n_u)
        di_c = u_di[s:e]; sid_c = u_p3_sid[s:e]
        df_c = pd.DataFrame({"dt": cal_dates_obj[di_c], "c6": stocks_u_arr[u_si[s:e]]})

        # Pillar3 (18)
        df_c["f6_p3_green_20d"] = p3_gr20[di_c, sid_c]
        df_c["f6_p3_green_60d"] = p3_gr60[di_c, sid_c]
        df_c["f6_p3_green_120d"] = p3_gr120[di_c, sid_c]
        df_c["f6_p3_red_60d"] = p3_rd60[di_c, sid_c]
        df_c["f6_p3_red_120d"] = p3_rd120[di_c, sid_c]
        df_c["f6_p3_net_pol_20d"] = p3_pol20[di_c, sid_c]
        df_c["f6_p3_net_pol_60d"] = p3_pol60[di_c, sid_c]
        df_c["f6_p3_net_pol_120d"] = p3_pol120[di_c, sid_c]
        df_c["f6_p3_days_since_green"] = p3_ds_gr[di_c, sid_c]
        df_c["f6_p3_days_since_red"] = p3_ds_rd[di_c, sid_c]
        df_c["f6_p3_intensity_60d"] = p3_int60[di_c, sid_c]
        df_c["f6_p3_is_green_active_60d"] = (p3_gr60[di_c, sid_c] > 0).astype(np.float32)
        df_c["f6_p3_is_red_active_60d"] = (p3_rd60[di_c, sid_c] > 0).astype(np.float32)
        df_c["f6_p3_green_x_neg_r20"] = (p3_gr60[di_c, sid_c] * np.maximum(-u_r20[s:e], 0.0)).astype(np.float32)
        df_c["f6_p3_green_x_mcap_rank"] = (p3_pol60[di_c, sid_c] * u_pct[s:e]).astype(np.float32)
        df_c["f6_p3_net_pol_chg_20v120"] = (p3_pol20[di_c, sid_c] * 6.0 - p3_pol120[di_c, sid_c]).astype(np.float32)
        df_c["f6_p3_dereg_ma_60d"] = p3_der60[di_c, sid_c]
        df_c["f6_p3_subsidy_60d"] = p3_sub60[di_c, sid_c]

        # NT & RD049 (18)
        pct_c = u_pct[s:e]; cyb_c = u_cyb[s:e]; kcb_c = u_kcb[s:e]; is20_c = u_is20[s:e]
        soe_c = is_soe_proxy[s:e]; tech_c = is_tech_proxy[s:e]; cyc_c = is_cyc_proxy[s:e]
        matched_nt = np.where(kcb_c == 1, nt_kcb_1d[di_c], np.where(cyb_c == 1, nt_cyb_1d[di_c],
                              np.where(pct_c >= 0.95, nt_50_1d[di_c], np.where(pct_c >= 0.85, nt_300_1d[di_c],
                              np.where(pct_c >= 0.60, nt_500_1d[di_c], nt_1000_1d[di_c]))))).astype(np.float32)
        df_c["f6_nt_matched_etf_flow_1d_t1"] = matched_nt
        df_c["f6_nt_300_minus_1000_x_size"] = (nt_300m1000[di_c] * (pct_c - 0.5)).astype(np.float32)
        df_c["f6_nt_consec_x_size"] = (nt_consec[di_c] * pct_c).astype(np.float32)
        df_c["f6_nt_spike_x_large"] = (nt_spike[di_c] * (pct_c >= 0.85)).astype(np.float32)
        df_c["f6_nt_v3_score_x_size"] = (r49_nt_v3[di_c] * pct_c).astype(np.float32)
        df_c["f6_nt_v3_score_x_soe"] = (r49_nt_v3[di_c] * soe_c).astype(np.float32)
        df_c["f6_rd049_zt_boom_x_small"] = (r49_zt60[di_c] * (1.0 - pct_c)).astype(np.float32)
        df_c["f6_rd049_ice_x_large"] = (r49_ice[di_c] * pct_c).astype(np.float32)
        df_c["f6_rd049_erp_x_soe"] = (r49_erp[di_c] * soe_c).astype(np.float32)
        df_c["f6_rd049_margin_x_20cm"] = (r49_mrg[di_c] * is20_c).astype(np.float32)
        df_c["f6_rd049_us_vix_x_tech"] = (r49_vix[di_c] * tech_c).astype(np.float32)
        df_c["f6_rd049_us_tnx_x_tech"] = (r49_tnx[di_c] * tech_c).astype(np.float32)
        df_c["f6_rd049_comm_cu_au_x_cyc"] = (r49_cuau[di_c] * cyc_c).astype(np.float32)
        df_c["f6_rd049_wp_net_x_large"] = (r49_wp[di_c] * pct_c).astype(np.float32)
        df_c["f6_rd049_merrill_x_cyc"] = (r49_mr[di_c] * cyc_c).astype(np.float32)
        df_c["f6_rd049_pol_rescue_x_soe"] = (r49_pol[di_c] * soe_c).astype(np.float32)
        df_c["f6_nt_csi300_flow_x_top15"] = (nt_300_1d[di_c] * (pct_c >= 0.85)).astype(np.float32)
        df_c["f6_nt_csi1000_flow_x_bot50"] = (nt_1000_1d[di_c] * (pct_c < 0.50)).astype(np.float32)

        # RD048-B US Chain (18)
        gid_c = u_us_gid[s:e]; has_g = gid_c >= 0
        gidx = np.maximum(gid_c, 0)
        b_id = us_bench_ids[gidx]; d_id = us_drv_ids[gidx]
        ub1 = np.where(has_g, us_cube[di_c, b_id, 0], np.nan).astype(np.float32)
        ub5 = np.where(has_g, us_cube[di_c, b_id, 1], np.nan).astype(np.float32)
        ub20 = np.where(has_g, us_cube[di_c, b_id, 2], np.nan).astype(np.float32)
        ub60 = np.where(has_g, us_cube[di_c, b_id, 3], np.nan).astype(np.float32)
        ud1 = np.where(has_g, us_cube[di_c, d_id, 0], np.nan).astype(np.float32)
        ud5 = np.where(has_g, us_cube[di_c, d_id, 1], np.nan).astype(np.float32)

        df_c["f6_us_in_chain_flag"] = has_g.astype(np.float32)
        df_c["f6_us_bench_ret_1d_on"] = ub1
        df_c["f6_us_bench_ret_5d_on"] = ub5
        df_c["f6_us_bench_ret_20d_on"] = ub20
        df_c["f6_us_bench_ret_60d_on"] = ub60
        df_c["f6_us_driver_ret_1d_on"] = ud1
        df_c["f6_us_driver_ret_5d_on"] = ud5
        df_c["f6_us_driver_ge4pct_on"] = np.where(has_g, (ud1 >= 0.04).astype(np.float32), 0.0).astype(np.float32)
        df_c["f6_us_lag_1d"] = (ub1 - u_r1[s:e]).astype(np.float32)
        df_c["f6_us_lag_5d"] = (ub5 - u_r5[s:e]).astype(np.float32)
        df_c["f6_us_lag_20d"] = (ub20 - u_r20[s:e]).astype(np.float32)
        df_c["f6_us_corr_120d_t1"] = us_corr120[s:e]
        df_c["f6_us_beta_120d_t1"] = us_beta120[s:e]
        df_c["f6_us_beta_x_ret1d"] = (us_beta120[s:e] * ub1).astype(np.float32)
        df_c["f6_us_qqq_vs_spy_5d_x_tech"] = ((us_cube[di_c, us_tk_id["QQQ"], 1] - us_cube[di_c, us_tk_id["SPY"], 1]) * tech_c).astype(np.float32)
        df_c["f6_us_smh_ret_5d_x_tech"] = (us_cube[di_c, us_tk_id["SMH"], 1] * tech_c).astype(np.float32)
        df_c["f6_us_xbi_ret_5d_x_pharma"] = (us_cube[di_c, us_tk_id["XBI"], 1] * is_pharma_proxy[s:e]).astype(np.float32)
        df_c["f6_us_tsla_ret_5d_x_ev"] = (us_cube[di_c, us_tk_id["TSLA"], 1] * is_ev_proxy[s:e]).astype(np.float32)

        # Commodities (16)
        cid_c = u_comm_id[s:e]; has_c = cid_c >= 0; cdir = u_comm_dir[s:e]
        cidx = np.maximum(cid_c, 0)
        cm1 = np.where(has_c, comm_cube[di_c, cidx, 0] * cdir, np.nan).astype(np.float32)
        cm5 = np.where(has_c, comm_cube[di_c, cidx, 1] * cdir, np.nan).astype(np.float32)
        cm20 = np.where(has_c, comm_cube[di_c, cidx, 2] * cdir, np.nan).astype(np.float32)
        cm60 = np.where(has_c, comm_cube[di_c, cidx, 3] * cdir, np.nan).astype(np.float32)

        df_c["f6_comm_matched_ret_1d_t1"] = cm1
        df_c["f6_comm_matched_ret_5d_t1"] = cm5
        df_c["f6_comm_matched_ret_20d_t1"] = cm20
        df_c["f6_comm_matched_ret_60d_t1"] = cm60
        df_c["f6_comm_lag_5d_t1"] = (cm5 - u_r5[s:e]).astype(np.float32)
        df_c["f6_comm_lag_20d_t1"] = (cm20 - u_r20[s:e]).astype(np.float32)
        df_c["f6_comm_beta_120d_t1"] = comm_beta120[s:e]
        df_c["f6_comm_beta_x_ret5d"] = (comm_beta120[s:e] * cm5).astype(np.float32)
        cu5 = comm_cube[di_c, comm_tk_id["HG_F"], 1]
        au5 = comm_cube[di_c, comm_tk_id["GC_F"], 1]
        cl5 = comm_cube[di_c, comm_tk_id["CL_F"], 1]
        ng20 = comm_cube[di_c, comm_tk_id["NG_F"], 2]
        zb20 = comm_cube[di_c, comm_tk_id["ZB_F"], 2]
        nq5 = comm_cube[di_c, comm_tk_id["NQ_F"], 1]
        cu20 = comm_cube[di_c, comm_tk_id["HG_F"], 2]
        au20 = comm_cube[di_c, comm_tk_id["GC_F"], 2]
        df_c["f6_comm_cu_ret5_x_metal"] = (cu5 * is_gold_cu_proxy[s:e]).astype(np.float32)
        df_c["f6_comm_au_ret5_x_metal"] = (au5 * is_gold_cu_proxy[s:e]).astype(np.float32)
        df_c["f6_comm_oil_ret5_x_cyc"] = (cl5 * cyc_c).astype(np.float32)
        df_c["f6_comm_cu_au_20d_x_cyc"] = ((cu20 - au20) * cyc_c).astype(np.float32)
        df_c["f6_comm_ng_ret20_x_cyc"] = (ng20 * cyc_c).astype(np.float32)
        df_c["f6_comm_zb_ret20_x_tech"] = (zb20 * tech_c).astype(np.float32)
        df_c["f6_comm_nq_ret5_x_20cm"] = (nq5 * is20_c).astype(np.float32)
        df_c["f6_comm_cu_au_20d_x_tech"] = ((cu20 - au20) * tech_c).astype(np.float32)

        tbl = pa.Table.from_pandas(df_c, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out_p, tbl.schema, compression="zstd")
        writer.write_table(tbl)
        del df_c, tbl
        pa.default_memory_pool().release_unused()
    if writer: writer.close()
    cm.check_mem_guard("F6 complete")
    print(f"[F6_RD_CROSSMARKET] Done in {time.time()-t0:.1f}s", flush=True)


# ==============================================================================
# WORKER 3: FAMILY 7 (F7_GENE_SIZE_STRUCT, ~55 factors)
# ==============================================================================
NAME_GENES = [
    ("tech", r"科技|高科"),
    ("elec", r"电子|光电|微电子"),
    ("optic", r"光|激光|通信|光纤"),
    ("chip", r"芯片|半导|集成|微"),
    ("smart", r"智能|智造|机器人|数控"),
    ("prec", r"精密|精工|装备|仪器"),
    ("newmat", r"新材|特气|合金|超导"),
    ("energy", r"能源|电气|储能|电池|光伏"),
    ("bio", r"生物|医药|医疗|基因|药"),
    ("aero", r"航空|航天|军工|卫星"),
    ("info", r"信息|软件|数据|网络|算|云"),
    ("soe_nm", r"中国|中铁|中建|中交|中车|中船|中核|中煤|中海|中石油|中石化|国家"),
    ("old_hold", r"控股|集团|实业|发展|投资"),
    ("trad_gufen", r"股份"),
]
RE_NAME_GENES = [(nm, re.compile(pat)) for nm, pat in NAME_GENES]


def _worker_f7(cutoff: str, tag: str) -> None:
    t0 = time.time()
    cal_dates = np.array(json.load(open(cm.CACHE_DIR / f"cal_{tag}.json")), dtype=str)
    l1_names, l2_short, l3_short, csrc_prefs, _ = load_ind_vocabs(cutoff)

    pre_nm = prepare_pit_name_events(cutoff, cal_dates)
    u_c6_only = pd.read_parquet(cm.CACHE_DIR / f"univ_{tag}.parquet", columns=["c6"])
    stocks = sorted(u_c6_only["c6"].unique())
    del u_c6_only
    pa.default_memory_pool().release_unused(); gc.collect()

    c6_to_s = {c: i for i, c in enumerate(stocks)}
    n_cal = len(cal_dates)
    g_ir = np.zeros((n_cal, len(stocks)), dtype=np.int8)
    ci = cm.sqlite_ro(cm.DATA_DIR / "cninfo_ir_qa_5y_pit.db")
    ir_rows = ci.execute("SELECT sec_code, pub_datetime_cst FROM ir_qa WHERE substr(pub_datetime_cst,1,10)<=?", (cutoff,)).fetchall()
    ci.close()
    if ir_rows:
        av = cm.map_pub_dt_to_avail_idx(np.array([r[1] for r in ir_rows], dtype=object), cal_dates)
        for i, r in enumerate(ir_rows):
            di = int(av[i]); si = c6_to_s.get(str(r[0]).zfill(6))
            if 0 <= di < n_cal and si is not None: g_ir[di, si] = 1
    ir_250 = np.cumsum(g_ir, axis=0, dtype=np.int32)
    ir_250[250:] = ir_250[250:] - ir_250[:-250]
    del g_ir, ir_rows

    g_pp = np.zeros((n_cal, len(stocks)), dtype=np.int8)
    cn = cm.sqlite_ro(cm.DATA_DIR / "cninfo_notices_5y_pit.db")
    pp_rows = cn.execute("SELECT sec_code, pub_datetime_cst FROM notices WHERE substr(pub_datetime_cst,1,10)<=? AND ann_type LIKE '业绩预告:%'", (cutoff,)).fetchall()
    cn.close()
    if pp_rows:
        av = cm.map_pub_dt_to_avail_idx(np.array([r[1] for r in pp_rows], dtype=object), cal_dates)
        for i, r in enumerate(pp_rows):
            di = int(av[i]); si = c6_to_s.get(str(r[0]).zfill(6))
            if 0 <= di < n_cal and si is not None: g_pp[di, si] = 1
    pp_250 = np.cumsum(g_pp, axis=0, dtype=np.int32)
    pp_250[250:] = pp_250[250:] - pp_250[:-250]
    del g_pp, pp_rows

    uniq_nms = set(pre_nm[1]) | set(pre_nm[2].values()) | {""}
    nm_gene_cache: dict[str, tuple[int, ...]] = {}
    for nm in uniq_nms:
        s_nm = str(nm or "")
        bits = [1 if rx.search(s_nm) else 0 for _, rx in RE_NAME_GENES]
        bits.append(len(s_nm))
        nm_gene_cache[s_nm] = tuple(bits)

    f7_cols = ["dt", "date_idx", "c6", "mcap_yi_t1", "mcap_pct_t1", "amt20_yi_t1", "turn5_t1", "turn20_t1", "turn60_t1",
               "ret_1d_t1", "list_days_t1", "list_cal_days", "is_20cm", "sw1_id", "sw2_id"]
    out_p = cm.CACHE_DIR / f"f7_long_{tag}.parquet"
    writer = None

    for yr in sorted({str(d)[:4] for d in cal_dates}):
        df = pd.read_parquet(
            cm.CACHE_DIR / f"univ_{tag}.parquet",
            columns=f7_cols,
            filters=[("dt", ">=", f"{yr}-01-01"), ("dt", "<=", f"{yr}-12-31")],
        )
        if df.empty:
            continue
        df = df.reset_index(drop=True)
        pit_names, nm_ver, _ = eval_pit_names_and_themes(pre_nm, l2_short, df)
        y_di = df["date_idx"].to_numpy(dtype=np.int32)
        y_si = np.array([c6_to_s[c] for c in df["c6"].to_numpy()], dtype=np.int32)
        has_ir_1y = (ir_250[y_di, y_si] > 0).astype(np.float32)
        has_pp_1y = (pp_250[y_di, y_si] > 0).astype(np.float32)
        mc = df["mcap_yi_t1"].to_numpy(dtype=np.float32)
        log_mc = np.log(np.maximum(mc, 0.1)).astype(np.float32)
        amt20 = df["amt20_yi_t1"].to_numpy(dtype=np.float32)
        log_amt20 = np.log1p(np.maximum(amt20, 0.0)).astype(np.float32)
        ldays = df["list_days_t1"].to_numpy(dtype=np.float32)
        lcal = df["list_cal_days"].to_numpy(dtype=np.float32)

        out = pd.DataFrame({"dt": df["dt"].to_numpy(), "c6": df["c6"].to_numpy()})
        # Size & Capacity (20)
        out["f7_log_mcap_t1"] = log_mc
        out["f7_mcap_pct_rank_t1"] = df["mcap_pct_t1"].to_numpy(dtype=np.float32)
        g2 = df.groupby(["date_idx", "sw2_id"], sort=False)
        ok_sw2 = df["sw2_id"].to_numpy() >= 0
        out["f7_mcap_sw2_pct_rank_t1"] = np.where(ok_sw2, g2["mcap_yi_t1"].rank(pct=True).to_numpy(dtype=np.float32), np.nan).astype(np.float32)
        sw2_med_mc = g2["mcap_yi_t1"].transform("median").to_numpy(dtype=np.float32)
        sw2_sum_mc = g2["mcap_yi_t1"].transform("sum").to_numpy(dtype=np.float32)
        out["f7_mcap_vs_sw2_median_log"] = np.where(ok_sw2, (log_mc - np.log(np.maximum(sw2_med_mc, 0.1))), np.nan).astype(np.float32)
        out["f7_mcap_to_sw2_share_t1"] = np.where(ok_sw2, (mc / np.maximum(sw2_sum_mc, 1.0)), np.nan).astype(np.float32)
        out["f7_mcap_band_100_200"] = ((mc >= 100.0) & (mc < 200.0)).astype(np.float32)
        out["f7_mcap_band_200_700"] = ((mc >= 200.0) & (mc < 700.0)).astype(np.float32)
        out["f7_mcap_band_700_plus"] = (mc >= 700.0).astype(np.float32)
        out["f7_mcap_sweet_gauss_350y"] = np.exp(-((log_mc - np.log(350.0)) ** 2) / (2.0 * 0.6 ** 2)).astype(np.float32)
        out["f7_mcap_sweet_gauss_150y"] = np.exp(-((log_mc - np.log(150.0)) ** 2) / (2.0 * 0.6 ** 2)).astype(np.float32)
        out["f7_log_amt20_t1"] = log_amt20
        out["f7_amt20_gt_1y"] = (amt20 >= 1.0).astype(np.float32)
        out["f7_amt20_gt_5y"] = (amt20 >= 5.0).astype(np.float32)
        out["f7_amt20_gt_10y"] = (amt20 >= 10.0).astype(np.float32)
        out["f7_amt20_ind_rank_t1"] = np.where(ok_sw2, g2["amt20_yi_t1"].rank(pct=True).to_numpy(dtype=np.float32), np.nan).astype(np.float32)
        out["f7_amihud_20d_t1"] = (np.abs(df["ret_1d_t1"].to_numpy(dtype=np.float32)) / np.maximum(amt20, 0.01)).astype(np.float32)
        out["f7_turn20_t1"] = df["turn20_t1"].to_numpy(dtype=np.float32)
        out["f7_turn_5v60_t1"] = (df["turn5_t1"].to_numpy(dtype=np.float32) / np.maximum(df["turn60_t1"].to_numpy(dtype=np.float32), 1e-4)).astype(np.float32)
        out["f7_turn20_ind_rank_t1"] = np.where(ok_sw2, g2["turn20_t1"].rank(pct=True).to_numpy(dtype=np.float32), np.nan).astype(np.float32)
        out["f7_amt_per_mcap_20d_t1"] = (amt20 / np.maximum(mc, 1.0)).astype(np.float32)

        # Listing age & sector tags (12)
        out["f7_list_years_t1"] = (lcal / 365.25).astype(np.float32)
        out["f7_log_list_days_t1"] = np.log1p(np.maximum(ldays, 0.0)).astype(np.float32)
        out["f7_is_subnew_1y"] = (ldays <= 250.0).astype(np.float32)
        out["f7_is_mature_3y"] = (ldays >= 730.0).astype(np.float32)
        out["f7_is_veteran_10y"] = (lcal >= 3652.0).astype(np.float32)

        # IPO era >= 2019-07-22 (days since 2019-07-22 from current dt)
        cur_dt_ts = pd.to_datetime(df["dt"])
        ipo_dt_ts = cur_dt_ts - pd.to_timedelta(df["list_cal_days"], unit="D")
        out["f7_is_reg_era_ipo"] = (ipo_dt_ts >= pd.Timestamp("2019-07-22")).astype(np.float32)

        sw1_i = df["sw1_id"].to_numpy(dtype=np.int32)
        s1_arr = np.array([l1_names[x] if x >= 0 else "" for x in sw1_i], dtype=object)
        out["f7_is_bank_fin"] = np.isin(s1_arr, ["银行", "非银金融"]).astype(np.float32)
        out["f7_is_tech_sector"] = np.isin(s1_arr, ["电子", "计算机", "通信", "传媒"]).astype(np.float32)
        out["f7_is_cyc_sector"] = np.isin(s1_arr, ["有色金属", "煤炭", "钢铁", "石油石化", "基础化工"]).astype(np.float32)
        out["f7_is_cons_sector"] = np.isin(s1_arr, ["食品饮料", "家用电器", "汽车", "美容护理", "商贸零售", "社会服务", "纺织服饰"]).astype(np.float32)
        out["f7_is_pharma_sector"] = (s1_arr == "医药生物").astype(np.float32)
        out["f7_is_defense_sector"] = (s1_arr == "国防军工").astype(np.float32)

        # Name genes (15 + 8 = 23)
        mat = np.array([nm_gene_cache.get(str(x or ""), (0,) * 15) for x in pit_names], dtype=np.float32)
        for gi, (gnm, _) in enumerate(RE_NAME_GENES):
            out[f"f7_gene_{gnm}"] = mat[:, gi]
        out["f7_gene_name_len"] = mat[:, 14]
        ht_cnt = mat[:, 0] + mat[:, 1] + mat[:, 2] + mat[:, 3] + mat[:, 4] + mat[:, 5] + mat[:, 6] + mat[:, 9] + mat[:, 10]
        new_ec = ht_cnt + mat[:, 7] + mat[:, 8]
        old_ec = mat[:, 12] + mat[:, 13]
        out["f7_gene_hardtech_cnt"] = ht_cnt.astype(np.float32)
        out["f7_gene_new_econ_score"] = new_ec.astype(np.float32)
        out["f7_gene_old_econ_score"] = old_ec.astype(np.float32)
        out["f7_gene_inst_aesthetic"] = (new_ec - 0.5 * old_ec).astype(np.float32)
        out["f7_pit_name_changed_flag"] = (nm_ver >= 2.0).astype(np.float32)
        out["f7_has_ir_1y_flag"] = has_ir_1y
        out["f7_has_preprofit_1y_flag"] = has_pp_1y
        out["f7_is_20cm_x_hardtech_gene"] = (df["is_20cm"].to_numpy(dtype=np.float32) * (ht_cnt > 0)).astype(np.float32)

        tbl = pa.Table.from_pandas(out, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out_p, tbl.schema, compression="zstd")
        writer.write_table(tbl)
        del df, out, tbl, mat
        pa.default_memory_pool().release_unused()
        gc.collect()
    if writer: writer.close()
    cm.check_mem_guard("F7 complete")
    print(f"[F7_GENE_SIZE_STRUCT] Done in {time.time()-t0:.1f}s", flush=True)


def run_step(fn, *args):
    ctx = mp.get_context("spawn")
    p = ctx.Process(target=fn, args=args)
    p.start(); p.join()
    if p.exitcode != 0:
        raise RuntimeError(f"Subprocess {fn.__name__} failed with exitcode {p.exitcode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-26")
    args = ap.parse_args()
    tag = cm.tag_for_cutoff(args.cutoff)
    run_step(_worker_f5, args.cutoff, tag)
    run_step(_worker_f5_21, args.cutoff, tag)
    run_step(_worker_f6, args.cutoff, tag)
    run_step(_worker_f7, args.cutoff, tag)


if __name__ == "__main__":
    main()
