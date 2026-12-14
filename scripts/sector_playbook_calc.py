#!/opt/homebrew/bin/python3.13
"""全A股32行业181细分「RD064阶段波段核心前5」计算器（严格对齐astock2持有期+5路回测胜出因子，零yfinance）。"""
import json, urllib.request
from collections import Counter
from datetime import datetime
import pandas as pd, numpy as np

SSOT_L3 = "sim-portfolio/data/mainline_master/l3_9pt_audited_core_pools_20261214.json"
MASTER_PATH = "sim-portfolio/data/mainline_master/all_a_mainline_live_master.json"
PIT_PATH = "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
ZSXQ_PATH = "sim-portfolio/data/zsxq_unified_ssot_pit.parquet"
OUT_JSON = "sim-portfolio/data/sector_playbook_v3_rd064.json"

# 严格按 node_token 原位绑定 Buwen 改名后的 7 个飞书子目录
GROUP_NODES = {
    "科技": ("PRQ8wNlN5inBKbktaOIcmgdwnTN", "CQS1dMBh5oEflixEy6ycC52Inub"),
    "高端制造": ("GLn6wYEKUiscyXkaBL1c6Asfnk2", "SQsHdt21XofLSOxuk0JcI9lonnf"),
    "能源": ("JRiLw86UiiOtxWkvahvc71Tjnrc", "MqLad65v5ob6UfxXEpmc2IEvnre"),
    "有色": ("ZJzIwhocjiNvjKkg08xcHEPAnok", "TGzOdXngBoSoUoxM28xcpvdSn3c"),
    "医疗": ("C5ScwcfQuijLFdkyzcvcSWz3nbc", "XmhfdLZS6oaWuUxD3J8cdWAdnEe"),
    "消费": ("AvGTwBIkYitbF6kHxwycrogVnPh", "PO3odwENSoRqqMxqC7xcOCJ3nqg"),
    "中国宏观": ("JnlXwwlAiiAxiikQz58cXfTanEc", "Z5EVdeTJXolpbxxQjG7cFuEZnLe"),
}

def fmt_name(c6, name):
    nm = (name or "").replace("-W", "").replace("-U", "").strip()
    if c6.startswith(("300", "301", "688", "689")): return f"{nm}{c6[:3]}"
    if c6.startswith(("920", "83", "87", "43")): return f"{nm}北"
    return nm

def fetch_tx_quotes(codes):
    out = {}
    for i in range(0, len(codes), 60):
        batch = codes[i:i+60]
        qs = [("bj" if c.startswith(("8","4","920")) else ("sh" if c.startswith(("6","9")) else "sz")) + c for c in batch]
        try:
            txt = urllib.request.urlopen("http://qt.gtimg.cn/q=" + ",".join(qs), timeout=12).read().decode("gbk", errors="ignore")
        except Exception:
            continue
        for line in txt.strip().split("\n"):
            if "=" not in line: continue
            p = line.split("=")[1].strip('";').split("~")
            if len(p) < 46: continue
            try:
                out[p[2]] = {"name": p[1], "price": float(p[3] or 0), "chg": float(p[32] or 0), "mcap": float(p[45] or 0)}
            except Exception:
                pass
    return out

def detect_rd064_waves(sec_ret_s, mkt_ret_s, gain_th=0.08, ex_th=0.035, lookback=15, close_dd=-0.06, stale_days=10):
    """严格复现 astock2 RD064 因果波段状态机（返回已确认收波列表 + 是否进行中波）。"""
    dfw = pd.DataFrame({"sr": sec_ret_s, "mr": mkt_ret_s}).dropna()
    if len(dfw) < 30:
        return [], None
    dates = list(dfw.index)
    sec_nav = (1.0 + dfw["sr"].values).cumprod()
    mkt_nav = (1.0 + dfw["mr"].values).cumprod()

    waves = []
    in_wave = False
    start_i = peak_i = 0
    peak_nav = 0.0
    for i in range(lookback, len(dates)):
        if not in_wave:
            win = sec_nav[i - lookback:i + 1]
            lo_rel = int(np.argmin(win))
            lo_i = i - lookback + lo_rel
            gain = sec_nav[i] / sec_nav[lo_i] - 1.0
            mkt_gain = mkt_nav[i] / mkt_nav[lo_i] - 1.0
            if gain >= gain_th and (gain - mkt_gain) >= ex_th:
                in_wave = True
                start_i = lo_i
                peak_i = i
                peak_nav = sec_nav[i]
        else:
            if sec_nav[i] > peak_nav:
                peak_nav = sec_nav[i]
                peak_i = i
            dd = sec_nav[i] / peak_nav - 1.0
            if dd <= close_dd or (i - peak_i) >= stale_days:
                waves.append({
                    "start_date": dates[start_i],
                    "peak_date": dates[peak_i],
                    "confirm_end": dates[i],
                    "gain_pct": round((peak_nav / sec_nav[start_i] - 1.0) * 100.0, 1),
                })
                in_wave = False
    active = None
    if in_wave:
        active = {
            "start_date": dates[start_i],
            "peak_date": dates[peak_i],
            "confirm_end": dates[-1],
            "gain_pct": round((peak_nav / sec_nav[start_i] - 1.0) * 100.0, 1),
        }
    return waves, active

def zscore(s):
    std = s.std(ddof=0)
    return (s - s.mean()) / std if std > 1e-8 else pd.Series(0.0, index=s.index)

def compute_wave_elo(wave_rets_df):
    """按 astock2 RD064 规则计算 Wave-Elo (K=60, 前20%领涨, <50%缺席衰减) 与 miss_streak。"""
    codes = list(wave_rets_df.columns)
    elo = {c: 1000.0 for c in codes}
    miss = {c: 0 for c in codes}
    lead_cnt = {c: 0 for c in codes}
    for _, row in wave_rets_df.iterrows():
        valid = row.dropna()
        if len(valid) < 3: continue
        pcts = valid.rank(pct=True)
        for c, p in pcts.items():
            # K=60 对称 Elo 更新 + 缺席衰减（绝不按领涨次数扣疲劳分）
            if p >= 0.80:
                elo[c] += 60.0 * (p - 0.5)
                miss[c] = 0
                lead_cnt[c] += 1
            elif p >= 0.50:
                elo[c] += 30.0 * (p - 0.5)
                miss[c] = 0
            else:
                miss[c] += 1
                decay = 0.85 if miss[c] == 1 else (0.65 if miss[c] == 2 else 0.40)
                elo[c] = 1000.0 + (elo[c] - 1000.0) * decay - 20.0 * (0.5 - p)
    return elo, miss, lead_cnt

def load_zsxq_mention_surge(codes_set):
    """计算知识星球近30天非复盘机构提及升温率（2026-11-14起 vs 此前5个月月均）。"""
    zp = pd.read_parquet(ZSXQ_PATH, columns=["date", "is_recap", "clean_tickers"])
    zp = zp[(zp["date"] >= "2026-06-01") & (~zp["is_recap"].fillna(False))].copy()
    c_rec, c_base = Counter(), Counter()
    for dt, s in zip(zp["date"], zp["clean_tickers"].fillna("")):
        is_r = dt >= "2026-11-14"
        for c in set(x.strip()[:6] for x in s.split(",") if len(x.strip()) >= 6):
            if c in codes_set:
                if is_r: c_rec[c] += 1
                else: c_base[c] += 1
    out = {}
    for c in codes_set:
        r30 = c_rec[c]
        b_mon = c_base[c] / 5.4
        # 至少近30天有3次才算真升温，否则给中性 0
        surge = (r30 + 0.5) / (b_mon + 1.5) if r30 >= 3 else 0.0
        out[c] = (round(surge, 2), r30)
    return out

def run_calc():
    ssot = json.load(open(SSOT_L3))
    m = json.load(open(MASTER_PATH))
    stocks = {k[:6]: v for k, v in m["stocks"].items() if not v.get("is_st")}

    all_codes = sorted({c for segs in ssot["l1_segments"].values() for s in segs for c in s["codes"]})
    tx = fetch_tx_quotes(all_codes)
    zsxq_surge = load_zsxq_mention_surge(set(all_codes))

    # 读取全市场日均收益作为全A等权基准 + 核验标的日线（2024-01起覆盖完整2.5年波段）
    pit = pd.read_parquet(PIT_PATH, columns=["date", "code6", "is_st", "listed_days", "ret", "close",
                                             "amt_20d_mean", "turn_20d_mean", "float_mv_yi", "real_free_mcap_yi"])
    pit = pit[pit["date"] >= "2024-01-01"].copy()
    mkt_ret_s = pit[~pit["is_st"].fillna(False)].groupby("date")["ret"].mean()

    df = pit[pit["code6"].isin(all_codes)].sort_values(["code6", "date"]).copy()
    today_str = datetime.now().strftime("%Y-%m-%d")
    t_ret_rows = [{"date": today_str, "code6": c, "close": tx[c]["price"], "ret": tx[c]["chg"]/100.0}
                  for c in all_codes if c in tx and tx[c]["price"] > 0]
    tdf = pd.DataFrame(t_ret_rows)
    if len(tdf):
        mkt_ret_s.loc[today_str] = float(tdf["ret"].mean())

    piv_c = pd.concat([df[["date", "code6", "close"]], tdf[["date", "code6", "close"]]], ignore_index=True).pivot_table(index="date", columns="code6", values="close").sort_index()
    piv_ret = pd.concat([df[["date", "code6", "ret"]], tdf[["date", "code6", "ret"]]], ignore_index=True).pivot_table(index="date", columns="code6", values="ret").sort_index()
    piv_r3 = (piv_c / piv_c.shift(3) - 1.0) * 100.0
    piv_r120 = (piv_c / piv_c.shift(120) - 1.0) * 100.0

    # 静态快照
    snap = {}
    for c, grp in df.groupby("code6", sort=False):
        s = grp.sort_values("date")
        last = s.iloc[-1]
        if pd.notna(last["listed_days"]) and int(last["listed_days"]) < 60: continue
        if len(s) < 40 or c not in tx or tx[c]["mcap"] <= 0: continue
        sg, r30 = zsxq_surge.get(c, (0.0, 0))
        snap[c] = {
            "name": stocks.get(c, {}).get("name") or tx[c]["name"],
            "mcap": int(round(tx[c]["mcap"])),
            "float_mv": float(last["float_mv_yi"]) if pd.notna(last["float_mv_yi"]) else float(tx[c]["mcap"]),
            "avg20": round(float(last["amt_20d_mean"] or 0), 1),
            "turn20": round(float(last["turn_20d_mean"] or 1.0), 2),
            "r3": float(piv_r3[c].iloc[-1]) if c in piv_r3.columns and pd.notna(piv_r3[c].iloc[-1]) else 0.0,
            "r120": float(piv_r120[c].iloc[-1]) if c in piv_r120.columns and pd.notna(piv_r120[c].iloc[-1]) else 0.0,
            "z_surge": sg, "z_r30": r30,
        }

    out = {"as_of": datetime.now().strftime("%Y-%m-%d %H:%M CST"), "groups": []}
    for gname, l1_list in ssot["groups"].items():
        gnode, gdoc = GROUP_NODES[gname]
        g_obj = {"group_name": gname, "node_token": gnode, "obj_token": gdoc, "industries": []}
        for l1 in l1_list:
            segs = ssot["l1_segments"].get(l1, [])
            l1_codes = sorted({c for s in segs for c in s["codes"] if c in snap and c in piv_ret.columns})
            if len(l1_codes) < 5: continue

            sec_ret_s = piv_ret[l1_codes].mean(axis=1)
            waves, active_w = detect_rd064_waves(sec_ret_s, mkt_ret_s, gain_th=0.08, ex_th=0.035)
            if len(waves) < 3:
                waves, active_w = detect_rd064_waves(sec_ret_s, mkt_ret_s, gain_th=0.05, ex_th=0.02)
            if len(waves) == 0 and active_w:
                waves = [active_w]

            # 为每次已确认波段计算池内每只股票的波段累计涨幅(start_date -> peak_date)
            w_recs = []
            for w in waves:
                sd, pdt = w["start_date"], w["peak_date"]
                if sd in piv_c.index and pdt in piv_c.index:
                    w_r = (piv_c.loc[pdt, l1_codes] / piv_c.loc[sd, l1_codes] - 1.0) * 100.0
                    w_recs.append(w_r)
            w_df = pd.DataFrame(w_recs)  # shape: (n_waves, n_codes)

            def rank_pool(pool_codes, biz_notes=None):
                biz_notes = biz_notes or {}
                cs = [c for c in pool_codes if c in snap and c in w_df.columns]
                if not cs: return pd.DataFrame()
                sub_w = w_df[cs]
                elo_map, miss_map, lead_map = compute_wave_elo(sub_w)
                wa = sub_w.mean(axis=0)
                w3 = sub_w.tail(min(3, len(sub_w))).mean(axis=0)
                w1 = sub_w.tail(1).mean(axis=0)
                sec_r120 = np.nanmedian([snap[c]["r120"] for c in cs])

                rows = []
                for c in cs:
                    st = snap[c]
                    if pd.isna(wa[c]) or pd.isna(w3[c]): continue
                    w1v = float(w1[c]) if pd.notna(w1[c]) else float(w3[c])
                    rows.append({
                        "code6": c, "disp": fmt_name(c, st["name"]), "mcap": st["mcap"],
                        "float_mv": st["float_mv"], "avg20": st["avg20"], "turn20": st["turn20"],
                        "r3": st["r3"], "rel_r120": st["r120"] - sec_r120,
                        "z_surge": st["z_surge"], "z_r30": st["z_r30"],
                        "elo": round(elo_map[c], 1), "miss": int(miss_map[c]), "leads": int(lead_map[c]),
                        "wa": round(float(wa[c]), 1), "w3": round(float(w3[c]), 1), "w1": round(w1v, 1),
                        "biz": biz_notes.get(c, ""),
                    })
                if not rows: return pd.DataFrame()
                vdf = pd.DataFrame(rows)
                vdf["rk_all"] = vdf["wa"].rank(ascending=False, method="min").astype(int)
                vdf["rk_3"] = vdf["w3"].rank(ascending=False, method="min").astype(int)
                vdf["rk_1"] = vdf["w1"].rank(ascending=False, method="min").astype(int)
                # 综合实证胜出公式（RD064 Wave-Elo 45% + 快启动防透支 35% + 知识星球30日升温 20% + 换手<=10%防过热，miss>=2 硬惩罚）
                z_elo = zscore(vdf["elo"])
                z_fast_anti = 0.60 * zscore(vdf["r3"]) - 0.40 * zscore(vdf["rel_r120"])
                z_ext = zscore(np.log1p(vdf["z_surge"]))
                overheat = np.where(vdf["turn20"] > 10.0, 0.35, 0.0)
                miss_pen = np.where(vdf["miss"] >= 2, 2.5, 0.0)
                vdf["score"] = 0.45 * z_elo + 0.35 * z_fast_anti + 0.20 * z_ext - overheat - miss_pen
                return vdf

            # 汇总全L1业务锚映射
            l1_biz = {}
            for s in segs:
                for ck, bv in (s.get("biz_notes") or {}).items():
                    if ck not in l1_biz and bv: l1_biz[ck] = bv

            l1_df = rank_pool(l1_codes, l1_biz)
            # 1) 中腰活龙核心前 5（G13 实证护栏：流通 40-300亿、均额>=2亿、换手<=10%优先、miss<2）
            mid = l1_df[(l1_df["miss"] < 2) & (l1_df["avg20"] >= 2.0) & (l1_df["float_mv"] >= 35) & (l1_df["float_mv"] <= 320)].copy()
            if len(mid) < 5:
                mid = l1_df[(l1_df["miss"] < 2) & (l1_df["avg20"] >= 1.5)].copy()
            if len(mid) < 5:
                mid = l1_df.copy()
            top5 = mid.sort_values("score", ascending=False).head(5).to_dict("records")

            # 2) 大白马容量前 2（流通 >= 300亿 且 miss < 2，适配 >=2T 巨量市）
            wh = l1_df[(l1_df["float_mv"] >= 300) & (l1_df["miss"] < 2)].sort_values("score", ascending=False).head(2).to_dict("records")

            # 3) 各细分环节（每行 4 至 6 只核验核心，带 6-12 字真业务锚 + 状态提醒）
            segs_out = []
            for s in segs:
                sdf = rank_pool(s["codes"], s.get("biz_notes") or {})
                if len(sdf) == 0: continue
                must = set(sdf[(sdf["rk_all"] <= 2) | (sdf["rk_3"] <= 2) | (sdf["rk_1"] <= 2)]["code6"])
                sdf_s = sdf.sort_values("score", ascending=False)
                chosen = []
                for _, rw in sdf_s.iterrows():
                    if len(chosen) < 6 and (len(chosen) < 4 or rw["code6"] in must or len(sdf_s) <= 6):
                        chosen.append(rw.to_dict())
                if len(chosen) < min(5, len(sdf_s)):
                    seen = {x["code6"] for x in chosen}
                    for _, rw in sdf_s.iterrows():
                        if rw["code6"] not in seen and len(chosen) < min(5, len(sdf_s)):
                            chosen.append(rw.to_dict()); seen.add(rw["code6"])
                chosen.sort(key=lambda x: -x["score"])
                for x in chosen:
                    tags = []
                    if x["biz"]: tags.append(x["biz"])
                    if x["miss"] >= 2: tags.append(f"连续{x['miss']}波掉队")
                    elif x["rk_all"] <= 2 and x["rk_3"] <= 2 and x["rk_1"] <= 2: tags.append("三波全前2")
                    elif x["z_surge"] >= 1.8 and x["z_r30"] >= 6: tags.append("机构升温")
                    if x["avg20"] < 2.0: tags.append(f"均量{x['avg20']:.1f}亿")
                    x["note"] = "｜".join(tags[:2])
                segs_out.append({"seg_name": s["seg"], "stocks": chosen})

            g_obj["industries"].append({
                "l1": l1,
                "waves_n": len(waves),
                "rec3_waves": [f"{w['start_date'][2:].replace('-','/')}至{w['peak_date'][5:].replace('-','/')}({w['gain_pct']:+.0f}%)" for w in waves[-3:]],
                "active_wave": f"{active_w['start_date'][5:].replace('-','/')}起({active_w['gain_pct']:+.0f}%进行中)" if active_w else "",
                "top5": top5,
                "whitehorse2": wh,
                "segments": segs_out,
            })
        out["groups"].append(g_obj)

    json.dump(out, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    tot_l1 = sum(len(g["industries"]) for g in out["groups"])
    tot_seg = sum(len(i["segments"]) for g in out["groups"] for i in g["industries"])
    print(f"SAVED {OUT_JSON}: 7 groups, {tot_l1} L1, {tot_seg} L3 segments (RD064 exact wave engine)")
    for g in out["groups"]:
        print(f"\n[{g['group_name']}]")
        for ind in g["industries"]:
            t5 = "、".join(f"{x['disp']}({x['mcap']}亿)" for x in ind["top5"])
            wh = "、".join(f"{x['disp']}" for x in ind["whitehorse2"])
            whs = f" | 大白马:{wh}" if wh else ""
            print(f"  {ind['l1']} ({len(ind['segments'])}细分, {ind['waves_n']}波): 前5={t5}{whs}")

if __name__ == "__main__":
    run_calc()
