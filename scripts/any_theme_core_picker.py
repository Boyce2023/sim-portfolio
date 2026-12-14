#!/opt/homebrew/bin/python3.13
"""任意同花顺/新题材核心票穿透引擎：四源交叉去杂票 + 动态反推三窗大涨日 + OOS胜出赋分。
用法: python3.13 sim-portfolio/scripts/any_theme_core_picker.py "800V|HVDC|高压直流"
"""
import json, math, re, sys, urllib.request
from collections import Counter
from datetime import datetime
import pandas as pd, numpy as np

ZSXQ_PATH = "sim-portfolio/data/zsxq_unified_ssot_pit.parquet"
CONCEPT_SNAP = "sim-portfolio/data/a_concept_live_snapshot_20261127.parquet"
BIZ_PATH = "sim-portfolio/data/a_concept_business_pit.parquet"
MASTER_PATH = "sim-portfolio/data/mainline_master/all_a_mainline_live_master.json"
PIT_PATH = "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"

def fmt_name(c6, name):
    nm = (name or "").replace("-W", "").replace("-U", "").strip()
    if c6.startswith(("300", "301", "688", "689")): return f"{nm}{c6[:3]}"
    if c6.startswith(("920", "83", "87", "43")): return f"{nm}北"
    return nm

def fetch_tx(codes):
    out = {}
    for i in range(0, len(codes), 60):
        batch = codes[i:i+60]
        qs = [("bj" if c.startswith(("8","4","920")) else ("sh" if c.startswith(("6","9")) else "sz")) + c for c in batch]
        try:
            txt = urllib.request.urlopen("http://qt.gtimg.cn/q=" + ",".join(qs), timeout=10).read().decode("gbk", errors="ignore")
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

def pick_theme(pattern, top_k=8):
    rx = re.compile(pattern, re.I)
    m = json.load(open(MASTER_PATH))
    stocks = {k[:6]: v for k, v in m["stocks"].items() if not v.get("is_st")}

    # 1. ZSXQ 2026-06+ 专项纪要共现 + 专一度(TF-IDF)，剔除大杂烩复盘贴并用近距共现防跨段串台
    zp = pd.read_parquet(ZSXQ_PATH, columns=["date", "is_recap", "n_pit_tickers", "clean_tickers", "full_clean_text"])
    zp = zp[zp["date"] >= "2026-06-01"].copy()
    # 非复盘大杂烩的干净调研/纪要/研报子集（若贴内超过25只票则要求近距共现）
    tot_cnt = Counter()
    for s in zp[~zp["is_recap"].fillna(False)]["clean_tickers"].fillna(""):
        for c in set(x.strip()[:6] for x in s.split(",") if len(x.strip()) >= 6):
            tot_cnt[c] += 1

    mcnt = zp["full_clean_text"].fillna("").str.count(rx)
    focused = zp[(mcnt >= 1) & (~zp["is_recap"].fillna(False))].sort_values("date", ascending=False)
    if len(focused) < 10:
        focused = zp[mcnt >= 1].sort_values("date", ascending=False)

    hit_cnt, rec_cnt, evidence = Counter(), Counter(), {}
    for _, r in focused.iterrows():
        tks = set(x.strip()[:6] for x in str(r["clean_tickers"] or "").split(",") if len(x.strip()) >= 6)
        is_rec = r["date"] >= "2026-09-15"
        txt = (r["full_clean_text"] or "").replace("\n", " ")
        need_prox = (len(tks) > 12) or bool(r["is_recap"])
        kw_pos = [m_obj.start() for m_obj in rx.finditer(txt)] if need_prox else []
        for c in tks:
            if c not in stocks: continue
            nm = (stocks[c].get("name") or "").replace("-W", "").replace("-U", "")
            idx = txt.find(nm) if nm else -1
            if need_prox:
                if idx < 0 or not any(abs(idx - kp) <= 140 for kp in kw_pos):
                    continue
            hit_cnt[c] += 1
            if is_rec: rec_cnt[c] += 1
            if c not in evidence and idx >= 0:
                evidence[c] = f"[{r['date']}] {txt[max(0,idx-12):idx+58]}"

    # 2. 同花顺/东财概念快照 + 主营产品 + mainline_master 文本锚定
    cs = pd.read_parquet(CONCEPT_SNAP, columns=["code", "board_name", "is_precise", "selected_board_reason", "xq_is_clean_concept"])
    cs["c6"] = cs["code"].astype(str).str[:6]
    cs_hit = cs[cs["board_name"].fillna("").str.contains(rx) | cs["selected_board_reason"].fillna("").str.contains(rx)]
    snap_codes = set(cs_hit["c6"])
    snap_precise = set(cs_hit[cs_hit["is_precise"].fillna(False) | cs_hit["xq_is_clean_concept"].fillna(False)]["c6"])

    bz = pd.read_parquet(BIZ_PATH, columns=["code", "item_name", "revenue_pct", "detail_text"])
    bz["c6"] = bz["code"].astype(str).str[:6]
    bz_hit = bz[bz["item_name"].fillna("").str.contains(rx) | bz["detail_text"].fillna("").str.contains(rx)]
    biz_codes = set(bz_hit["c6"])

    master_hit = {c for c, v in stocks.items()
                  if rx.search((v.get("exact_part_work") or "") + " " + (v.get("customers_suppliers_links") or ""))}

    # 3. 合成「核心纯度分」（同时兼顾机构提及量、题材专一度TF-IDF与主营/概念实锤，杀掉万金油壳和蹭热度票）
    cand_codes = set(hit_cnt.keys()) | snap_precise | biz_codes | master_hit
    purity = {}
    for c in cand_codes:
        if c not in stocks: continue
        h = hit_cnt[c]
        rc = rec_cnt[c]
        tot = max(tot_cnt[c], 1)
        spec = h / tot  # 题材专一度（高=纯正核心，低=万金油大盘股）
        # 必须至少满足：知识星球近距提及>=2次，或主营/精核直接命中且提及>=1次（小众题材容错）
        if h < 2 and not ((c in biz_codes or c in master_hit or c in snap_precise) and h >= 1):
            continue
        if h == 0 and c not in (biz_codes & snap_codes):
            continue
        # 压制被全市场文章到处顺带提的大盘万金油（tot>400且专一度<2%）
        if tot > 400 and spec < 0.02 and c not in master_hit and c not in biz_codes:
            continue
        p_score = (math.log1p(h) + 0.6 * math.log1p(rc)) * (0.4 + 2.5 * min(spec, 0.35))
        if c in master_hit: p_score *= 1.35
        if c in biz_codes: p_score *= 1.25
        if c in snap_precise: p_score *= 1.15
        purity[c] = (p_score, h, rc, round(spec * 100, 1))

    # 取纯度前 20 只构成该新题材的「真核心篮子」
    core_basket = [c for c, _ in sorted(purity.items(), key=lambda x: -x[1][0])[:20]]
    if len(core_basket) < 3:
        print(f"[WARN] 题材「{pattern}」命中真核心不足3只({len(core_basket)})")
        return

    # 4. 现场拉取实时行情 + Table 1 日线，动态反推该新题材自己的 15次/近3次/最新 大涨日
    tx = fetch_tx(core_basket)
    df = pd.read_parquet(PIT_PATH, columns=["date", "code6", "listed_days", "ret", "close", "amt_20d_mean", "turn_20d_mean"])
    df = df[(df["code6"].isin(core_basket)) & (df["date"] >= "2026-06-01")].sort_values(["code6", "date"]).copy()
    df["ret_pct"] = df["ret"] * 100.0
    today_str = datetime.now().strftime("%Y-%m-%d")
    tdf = pd.DataFrame([{"date": today_str, "code6": c, "ret_pct": tx[c]["chg"]} for c in core_basket if c in tx])
    piv = pd.concat([df[["date", "code6", "ret_pct"]], tdf], ignore_index=True).pivot_table(index="date", columns="code6", values="ret_pct")

    dm = piv.mean(axis=1).dropna()
    top15_d = list(dm.nlargest(min(15, len(dm))).index)
    big_d = list(dm[dm >= 2.0].sort_index().index)
    rec3_d = big_d[-3:] if len(big_d) >= 3 else list(dm.nlargest(3).sort_index().index)
    lat1_d = [rec3_d[-1]]

    rows = []
    for c in core_basket:
        s = df[df["code6"] == c].sort_values("date")
        if len(s) < 40: continue
        last = s.iloc[-1]
        if pd.notna(last["listed_days"]) and int(last["listed_days"]) < 60: continue
        if c not in piv.columns or c not in tx: continue
        s120 = s.tail(120)["close"].dropna()
        pos120 = int(round((tx[c]["price"] - s120.min()) / max(s120.max() - s120.min(), 1e-6) * 100)) if len(s120) >= 20 else 50
        p_sc, h, rc, spec_pct = purity[c]
        rows.append({
            "code6": c, "disp": fmt_name(c, stocks[c].get("name") or tx[c]["name"]),
            "mcap": int(round(tx[c]["mcap"])), "chg": tx[c]["chg"],
            "avg20": round(float(last["amt_20d_mean"] or 0), 1),
            "turn20": float(last["turn_20d_mean"] or 1.0), "pos120": pos120,
            "m15": float(piv.loc[top15_d, c].mean()),
            "m3": float(piv.loc[rec3_d, c].mean()),
            "m1": float(piv.loc[lat1_d, c].mean()),
            "purity": p_sc, "hits": h, "spec": spec_pct,
            "ev": evidence.get(c, (stocks[c].get("exact_part_work") or "")[:55]),
        })

    rdf = pd.DataFrame(rows)
    rdf["p15"] = rdf["m15"].rank(pct=True)
    rdf["p3"] = rdf["m3"].rank(pct=True)
    rdf["p1"] = rdf["m1"].rank(pct=True)
    rdf["pturn"] = rdf["turn20"].rank(pct=True)
    rdf["ppur"] = rdf["purity"].rank(pct=True)
    is20 = rdf["code6"].str.startswith(("300", "301", "688", "689")).astype(float)
    rdf["is20"] = np.where(rdf["p3"] >= 0.5, is20, 0.0)
    # 综合分 = 75% OOS胜出弹性公式 + 25% 产业核心纯度（确保真核心优先于边缘高换手）
    el_sc = 0.15 * rdf["p15"] + 0.35 * rdf["p3"] + 0.20 * rdf["p1"] + 0.15 * rdf["pturn"] + 0.15 * rdf["is20"]
    rdf["score"] = 0.75 * el_sc + 0.25 * rdf["ppur"]
    rdf["rk15"] = rdf["m15"].rank(ascending=False, method="min").astype(int)
    rdf["rk3"] = rdf["m3"].rank(ascending=False, method="min").astype(int)
    rdf["rk1"] = rdf["m1"].rank(ascending=False, method="min").astype(int)

    # 流动性过滤选出「只选1只」
    liq = rdf[(rdf["avg20"] >= 2.0) & (rdf["mcap"] >= 40)].sort_values("score", ascending=False)
    if len(liq) == 0: liq = rdf.sort_values("score", ascending=False)
    champ = liq.iloc[0]

    print(f"\n==================== 新题材穿透：{pattern} ====================")
    print(f"专项纪要={len(focused)}篇 | 概念快照命中={len(snap_codes)}只 -> 核心去噪后={len(rdf)}只 | 近3次大涨日={rec3_d}")
    print(f"★ 只选1只首选：{champ['disp']}（{champ['mcap']}亿，排名 {champ['rk15']}/{champ['rk3']}/{champ['rk1']}，今{champ['chg']:+.1f}%，均量{champ['avg20']}亿）")
    print(f"{'核心标的':<12} | {'市值':>5} | {'15/近3/最新':>10} | {'纯度(提及/专一度)':>14} | {'今涨':>6} | {'一线证据'}")
    for _, r in rdf.sort_values("score", ascending=False).head(top_k).iterrows():
        print(f"{r['disp']:<12} | {r['mcap']:>4}亿 | {r['rk15']:>2}/{r['rk3']:>2}/{r['rk1']:>2}    | {r['hits']:>3}次 / {r['spec']:>4.1f}%   | {r['chg']:>+5.1f}% | {r['ev'][:52]}")

if __name__ == "__main__":
    for pat in sys.argv[1:]:
        pick_theme(pat)
