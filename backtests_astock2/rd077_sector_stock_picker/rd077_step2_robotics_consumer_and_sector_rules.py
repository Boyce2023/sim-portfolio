#!/opt/homebrew/bin/python3.13
"""RD077 Step 2: Deep Robotics & Consumer intra-track rules + Zero-Overfit Sector-Specific V1 Backtest (Train 21-24 vs OOS 25-26 + C1 263d + 5m VWAP)."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

t0 = time.time()
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT = ROOT / "sim-portfolio/backtests_astock2/rd077_sector_stock_picker"
RD = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"
PROD = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod"

# Exact Robotics 8 L3 segments (inside 高端制造!) & Consumer L3 segments (from l3_core_pools_latest.json)
raw_p = json.loads((ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json").read_text())
l1_to_g = {l1: g for g, l1s in raw_p["groups"].items() for l1 in l1s}
seg_to_codes, seg_to_l1, seg_to_grp = {}, {}, {}
for l1, segs in raw_p["l1_segments"].items():
    for s in segs:
        seg_to_codes[s["seg"]] = [str(c)[:6] for c in s["codes"]]
        seg_to_l1[s["seg"]] = l1
        seg_to_grp[s["seg"]] = l1_to_g[l1]
pool_codes = sorted({c for cs in seg_to_codes.values() for c in cs})
ROBOT_SEGS = {s for s, l1 in seg_to_l1.items() if "机器人" in l1}
CONS_SEGS = {s for s, g in seg_to_grp.items() if g == "消费"}
print(f"Taxonomy verified: Robotics ({len(ROBOT_SEGS)} L3s in 高端制造): {sorted(ROBOT_SEGS)} | Consumer ({len(CONS_SEGS)} L3s)")

# Load 6Y QFQ prices (incl. delisted)
def load_px(p: Path) -> pl.DataFrame:
    return (
        pl.scan_parquet(p).select(["ticker", "date", "open", "close", "qfq_factor"])
        .filter(pl.col("date").cast(pl.String).str.slice(0, 10) >= "2020-11-01")
        .with_columns([
            pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
            pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("code"),
            pl.when(pl.col("qfq_factor").is_not_null() & (pl.col("qfq_factor") > 0)).then(pl.col("qfq_factor")).otherwise(1.0).alias("qfq"),
        ])
        .filter(pl.col("code").is_in(pool_codes))
        .with_columns([(pl.col("open") / pl.col("qfq")).alias("ao"), (pl.col("close") / pl.col("qfq")).alias("ac")])
        .select(["dt", "code", "ao", "ac"]).collect(engine="streaming")
    )
ad = pl.concat([load_px(ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"), load_px(ROOT / "sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet")], how="vertical").unique(subset=["dt", "code"], keep="first")
dts = sorted(ad["dt"].unique().to_list()); dt2i = {d: i for i, d in enumerate(dts)}
cds = sorted(ad["code"].unique().to_list()); cd2j = {c: j for j, c in enumerate(cds)}
T, N = len(dts), len(cds)
O = np.full((T, N), np.nan, np.float32); C = np.full((T, N), np.nan, np.float32)
ri = np.array([dt2i[x] for x in ad["dt"].to_list()], np.int32); ci = np.array([cd2j[x] for x in ad["code"].to_list()], np.int32)
O[ri, ci] = ad["ao"].to_numpy(); C[ri, ci] = ad["ac"].to_numpy()
del ad
C_df = pd.DataFrame(C); MA5 = C_df.rolling(5, min_periods=5).mean().to_numpy(dtype=np.float32); PC = C_df.shift(1).to_numpy(dtype=np.float32)
lim_arr = np.array([0.195 if c.startswith(("30", "68")) else 0.095 for c in cds], dtype=np.float32)
unbuy = (~np.isfinite(O)) | (O <= 0) | (~np.isfinite(PC)) | (PC <= 0) | ((O / PC - 1.0) >= (lim_arr[None, :] - 0.003))
OGAP = np.where((O > 0) & (PC > 0), (O / PC - 1.0) * 100.0, np.nan)
IS_20 = np.array([c.startswith(("30", "68")) for c in cds], dtype=bool)

# Load A1 tape + events + 180d zero-broker
a1 = pl.scan_parquet(RD / "a1_tape_identity_5y_pit.parquet").select(["trade_date", "code6", "is_st", "ret", "vr_5d", "ret_20d", "real_free_mcap_yi", "amt_20d_mean", "wave_elo_score", "zt_cnt_20d", "is_megacap_pit"]).filter(pl.col("code6").is_in(cds) & pl.col("trade_date").is_in(dts)).collect(engine="streaming")
ai = np.array([dt2i[x] for x in a1["trade_date"].to_list()], np.int32); aj = np.array([cd2j[x] for x in a1["code6"].to_list()], np.int32)
def mk(col, fill=np.nan, dt=np.float32):
    m = np.full((T, N), fill, dtype=dt)
    m[ai, aj] = a1[col].fill_null(fill).to_numpy() if fill is not np.nan else a1[col].to_numpy()
    return m
IS_ST = mk("is_st", False, bool); RET = mk("ret"); VR5 = mk("vr_5d"); RET20 = mk("ret_20d")
FMCAP = mk("real_free_mcap_yi"); AMT20 = mk("amt_20d_mean"); ELO = mk("wave_elo_score"); ZT20 = mk("zt_cnt_20d", 0.0)
del a1

ev = pl.concat([
    pl.read_parquet(RD / "research_event_archetypes_5y_pit.parquet", columns=["trade_date", "code6", "sub_type"]),
    pl.read_parquet(RD / "research_r1_addons_5y_pit.parquet", columns=["trade_date", "code6", "sub_type"]),
], how="vertical").with_columns(pl.col("trade_date").cast(pl.String).str.slice(0, 10).alias("dt")).filter(pl.col("code6").is_in(cds) & pl.col("dt").is_in(dts))

def build_roll(subs: set[str], w: int) -> np.ndarray:
    m = np.zeros((T, N), dtype=np.int16)
    sub_df = ev.filter(pl.col("sub_type").is_in(list(subs)))
    for d_s, c_s in zip(sub_df["dt"].to_list(), sub_df["code6"].to_list()):
        m[dt2i[d_s], cd2j[c_s]] += 1
    cs = np.cumsum(m, axis=0); out = cs.copy(); out[w:] -= cs[:-w]
    return (out > 0).astype(np.int8)

EV_INFLECT = build_roll({"E1c_STMT_DECL_INFLECT", "E1a_PREANN_TURN", "E1d_PREANN_DEDUCT_TURN", "E1d_STMT_DEDUCT_TURN"}, 60)
EV_WASH = build_roll({"E_NEG_PREANN_SEVERE"}, 65)
EV_IR = build_roll({"E4b_CONTRACT_IR_QA"}, 60)
EV_MA60 = build_roll({"E3a_CONTROL_CHANGE", "E3b_MA_ACQ"}, 60)
EV_MA30 = build_roll({"E3a_CONTROL_CHANGE", "E3b_MA_ACQ"}, 30)
EV_CONT30 = build_roll({"E4a_CONTRACT_NOTICE"}, 30)
EV_MILD = build_roll({"E_NEG_PREANN_MILD", "E2e_PARENT_FAKE_BEAT"}, 65)
EV_INC = build_roll({"E6b_INCENTIVE"}, 65)

br = pl.scan_parquet(ROOT / "sim-portfolio/data/a_broker_reports_5y_pit.parquet").select(["publish_date", "code"]).filter(pl.col("code").is_in(cds)).with_columns(pl.col("publish_date").cast(pl.String).str.slice(0, 10).alias("dt")).collect(engine="streaming")
br_imp = np.zeros((T, N), dtype=np.int16)
br_idx = np.searchsorted(np.array(dts), np.array(br["dt"].to_list()), side="left")
for iv, cs in zip(br_idx, br["code"].to_list()):
    if 0 <= iv < T and cs in cd2j: br_imp[iv, cd2j[cs]] += 1
cs_b = np.cumsum(br_imp, axis=0); b120 = cs_b.copy(); b120[120:] -= cs_b[:-120]
ZBR180 = np.zeros((T, N), dtype=np.int8); ZBR180[1:, :] = (b120[:-1, :] == 0).astype(np.int8); ZBR180[:120, :] = 0
del ev, br, br_imp

FRIC = 1.20
def pct_rk(x: np.ndarray, asc: bool = True) -> np.ndarray:
    s = pd.Series(x)
    return s.rank(ascending=asc, pct=True).fillna(0.5).to_numpy(dtype=np.float64)

def eval_js(js: list[int], bi: int, horizon: int = 20):
    if not js: return None
    o0 = O[bi, js]; end = min(T, bi + horizon); nd = end - bi; ck = C[bi:end, js]
    rmat = np.where((ck > 0) & np.isfinite(ck), (ck / o0[None, :] - 1.0) * 100.0, np.nan)
    curve = np.nanmean(rmat, axis=1)
    if not np.isfinite(curve).any(): return None
    mx = float(np.nanmax(curve))
    def safe_d(ki):
        vs = []
        k0 = min(ki, nd - 1)
        for ci in range(len(js)):
            v = rmat[k0, ci]
            if not np.isfinite(v):
                for kk in range(k0, nd):
                    if np.isfinite(rmat[kk, ci]): v = rmat[kk, ci]; break
            if np.isfinite(v): vs.append(float(v) - FRIC)
        return float(np.mean(vs)) if vs else np.nan
    d5, dend = safe_d(4), safe_d(horizon - 1)
    ex_r, ex_d = [], []
    nd15 = min(T, bi + 15) - bi
    for ci, j in enumerate(js):
        ek = nd15 - 1
        for k in range(2, nd15):
            cc, mm, cp, mp = C[bi+k, j], MA5[bi+k, j], C[bi+k-1, j], MA5[bi+k-1, j]
            if np.isfinite(cc) and np.isfinite(mm) and np.isfinite(cp) and np.isfinite(mp) and (cc < mm) and (cp < mp):
                ek = k; break
        v = rmat[ek, ci]
        if not np.isfinite(v):
            for kk in range(ek, nd):
                if np.isfinite(rmat[kk, ci]): v = rmat[kk, ci]; ek = kk; break
        if np.isfinite(v): ex_r.append(float(v) - FRIC); ex_d.append(ek + 1)
    return (mx, d5, dend, float(np.mean(ex_r)), float(np.mean(ex_d))) if ex_r else None

# --- PART A: ROBOTICS (8 L3s) & CONSUMER (all 消费 L3s) DEEP DISSECTION ---
ws = pd.read_parquet(RD / "a2_track_wave_starts_5y_pit.parquet")
ws = ws[ws["is_wave_start"] == True].copy()
ws["split"] = np.where(ws["trade_date"] <= "2024-12-31", "TR_21_24", "OOS_25_26")

def pick_variants(seg: str, ti: int, bi: int, grp: str) -> dict[str, list[int]]:
    js = [cd2j[c] for c in seg_to_codes.get(seg, []) if c in cd2j and (not unbuy[bi, cd2j[c]]) and (not IS_ST[ti, cd2j[c]])]
    if not js: return {}
    ja = np.array(js, dtype=np.int32)
    is20 = IS_20[ja]; gap = OGAP[bi, ja]; ret = RET[ti, ja]; vr5 = VR5[ti, ja]
    r20 = RET20[ti, ja]; fm = FMCAP[ti, ja]; a20 = AMT20[ti, ja]; zt20 = ZT20[ti, ja]
    inf = EV_INFLECT[ti, ja]; wash = EV_WASH[ti, ja]; ir = EV_IR[ti, ja]; ma60 = EV_MA60[ti, ja]
    ma30 = EV_MA30[ti, ja]; cont30 = EV_CONT30[ti, ja]; mild = EV_MILD[ti, ja]; inc = EV_INC[ti, ja]; zbr = ZBR180[ti, ja]
    rk_gap = pct_rk(gap, True); rk_low20 = pct_rk(r20, False); rk_ret = pct_rk(ret, True); rk_vr5 = pct_rk(vr5, True)
    no_mega = (~(np.isfinite(fm) & (fm >= 300))).astype(float)
    no_zt = (zt20 == 0).astype(float)
    liq_ok = (np.isfinite(a20) & (a20 >= 1.5)).astype(float)

    def topk(score, k=1, mask=None):
        m = np.isfinite(score) if mask is None else (mask & np.isfinite(score))
        if not m.any(): m = np.isfinite(score)
        idx = np.where(m)[0]
        if not len(idx): return []
        return [int(ja[q]) for q in idx[np.argsort(-score[idx])[:k]]]

    m20 = is20 if is20.any() else np.ones(len(ja), bool)
    # Robotics / Tech shrunk rule (<= 3 core positive + 2 negative, zero overfit!)
    s_tech = (1.0 * is20 + 1.0 * rk_gap + 0.5 * rk_low20 + 0.3 * zbr + 0.3 * ((inf > 0) | (ir > 0) | (wash > 0)).astype(float)
              - 0.5 * ((ma30 > 0) | (cont30 > 0)).astype(float) - 0.5 * (1.0 - no_mega))
    # Robotics specific: 20cm竞价 + 低位未暴涨 + 无大市值老龙 + 180d盲区/定点/拐点
    s_robo_p3_low = 1.0 * is20 + 1.0 * rk_gap + 0.6 * rk_low20 + 0.3 * zbr + 0.3 * ((ir > 0) | (inf > 0)).astype(float) - 0.4 * (zt20 >= 1).astype(float)
    # Cycle / Energy shrunk rule: 20cm竞价 + 小中流通 + 并购重组/资产注入正催化 + 180d盲区/利空出尽
    s_cyc = (1.0 * is20 + 1.0 * rk_gap + 0.5 * pct_rk(fm, False) + 0.6 * ma60 + 0.3 * zbr + 0.3 * wash - 0.5 * (1.0 - no_mega))
    # Consumer / Medical shrunk rule: 远离追连板与竞价追高! 专做 20d低位 + 180d盲区 + 困境反转(重度预亏出尽/扣非拐点/股权激励) - 轻度预减 - 近20日涨停
    s_cons = (1.0 * rk_low20 + 0.6 * no_zt + 0.5 * zbr + 0.5 * ((inf > 0) | (wash > 0) | (inc > 0)).astype(float)
              - 0.6 * mild - 0.4 * rk_ret)

    # Sector-Specific Router (RD077_V1): routes by exact 7-group taxonomy!
    if grp in ("科技", "高端制造"):
        s_v1 = s_tech
    elif grp in ("能源", "有色", "中国宏观"):
        s_v1 = s_cyc
    else:  # 消费, 医疗
        s_v1 = s_cons

    return {
        "00_原赛道等权": js,
        "U1_统一P3(20cm竞价Top1)": topk(gap, 1, m20),
        "R1_科技机器人(20cm竞价+低位+盲区定点拐点-并购大单)Top1": topk(s_tech, 1),
        "R2_机器人低位起爆(不追近20d涨停)Top1": topk(s_robo_p3_low, 1),
        "R3_周期能源(20cm竞价+小中盘+并购重组+盲区)Top1": topk(s_cyc, 1),
        "R4_消费医药(低位+盲区+困境反转拐点激励-追板-略减)Top1": topk(s_cons, 1),
        "R4_消费医药_Top2等权": topk(s_cons, 2),
        "RD077_V1_分行业定制Top1": topk(s_v1, 1),
        "RD077_V1_分行业定制Top2": topk(s_v1, 2),
    }

# Evaluate Robotics (8 L3s) and Consumer (all 消费 L3s) separately on TRAIN 21-24 vs OOS 25-26!
for lbl, seg_set, cand_list in [
    ("机器人(高端制造8环节)", ROBOT_SEGS, ["00_原赛道等权", "U1_统一P3(20cm竞价Top1)", "R1_科技机器人(20cm竞价+低位+盲区定点拐点-并购大单)Top1", "R2_机器人低位起爆(不追近20d涨停)Top1"]),
    ("大消费(消费全环节)", CONS_SEGS, ["00_原赛道等权", "U1_统一P3(20cm竞价Top1)", "R4_消费医药(低位+盲区+困境反转拐点激励-追板-略减)Top1", "R4_消费医药_Top2等权"]),
    ("全市场3大阵营(4348波段)", set(seg_to_codes.keys()), ["00_原赛道等权", "U1_统一P3(20cm竞价Top1)", "RD077_V1_分行业定制Top1", "RD077_V1_分行业定制Top2"]),
]:
    sub_ws = ws[ws["l3_name"].isin(seg_set)]
    rs = []
    for _, sr in sub_ws.iterrows():
        tdt, bdt, nm, grp, sp = sr["trade_date"], sr["buy_date"], sr["l3_name"], sr["group"], sr["split"]
        if tdt not in dt2i or bdt not in dt2i: continue
        ti, bi = dt2i[tdt], dt2i[bdt]
        pk = pick_variants(nm, ti, bi, grp)
        if not pk: continue
        b = eval_js(pk["00_原赛道等权"], bi, 20)
        if b is None: continue
        for cnm in cand_list:
            e = eval_js(pk[cnm], bi, 20)
            if e: rs.append(dict(sp=sp, yr=tdt[:4], grp=grp, nm=cnm, mx20=e[0], d5=e[1], d20=e[2], ma5=e[3],
                                ex5=e[1]-b[1], ex20=e[2]-b[2], exma=e[3]-b[3]))
    rdf = pd.DataFrame(rs)
    print(f"\n=== {lbl} (TRAIN 21-24 vs STRICT OOS 25-26, 120 bps) ===")
    for cnm in cand_list:
        s = rdf[rdf.nm == cnm]
        tr, oo = s[s.sp == "TR_21_24"], s[s.sp == "OOS_25_26"]
        yr_d20 = " ".join(f"{yr}:{g.ex20.mean():+4.2f}" for yr, g in s.groupby("yr"))
        print(f"  {cnm:48} | TR(n={len(tr):4d}): MA5超{tr.exma.mean():+5.2f}% D5超{tr.ex5.mean():+5.2f}% D20超{tr.ex20.mean():+5.2f}% | OOS(n={len(oo):4d}): MA5超{oo.exma.mean():+5.2f}% D5超{oo.ex5.mean():+5.2f}% D20超{oo.ex20.mean():+5.2f}%")
        if cnm != "00_原赛道等权":
            print(f"      逐年 D20 超赛道: [{yr_d20}]")

# --- PART B: C1 263 BUY DAYS (24 MONTHS, 120 bps, 5-TRANCHE PORTFOLIO + CSI300 EXCESS + 5M VWAP) ---
ssot = pd.read_parquet(PROD / "c1_2y_signals_ssot.parquet")
c1 = ssot[ssot["c1_buy"] == True].copy().reset_index(drop=True)
csi = json.loads((RD / "w5_astock2_track_alpha/csi300_2y_cache.json").read_text())
csi_2y = (csi["2026-12-18"]["close"] / csi["2025-01-03"]["open"] - 1.0) * 100.0
c1_rows = []
for _, sr in c1.iterrows():
    tdt, bdt, nm, grp = sr["trade_date"], sr["buy_date"], sr["l3_name_1"], sr["group_1"]
    if tdt not in dt2i or bdt not in dt2i: continue
    ti, bi = dt2i[tdt], dt2i[bdt]
    pk = pick_variants(nm, ti, bi, grp)
    if not pk: continue
    b = eval_js(pk["00_原赛道等权"], bi, 15)
    if b is None: continue
    for cnm in ["00_原赛道等权", "U1_统一P3(20cm竞价Top1)", "RD077_V1_分行业定制Top1", "RD077_V1_分行业定制Top2"]:
        e = eval_js(pk[cnm], bi, 15)
        if e:
            c1_rows.append(dict(tdt=tdt, bdt=bdt, ym=tdt[:7], yr=tdt[:4], grp=grp, l3=nm, nm=cnm, codes=",".join(cds[j] for j in pk[cnm]),
                                mx15=e[0], d5=e[1], ma5=e[3], hd=e[4], ex15=e[0]-b[0], ex5=e[1]-b[1], exma=e[3]-b[3]))
c1df = pd.DataFrame(c1_rows)
c1df.to_parquet(OUT / "rd077_v1_c1_263d.parquet", index=False)

def sim5(sub, col, mode):
    def run(d_in):
        sf=[-1]*5; sn=[1.0]*5; eq=[1.0]
        for _, tr in d_in.dropna(subset=[col]).sort_values("bdt").iterrows():
            bi = dt2i[tr["bdt"]]; av = [s for s in range(5) if bi > sf[s]]
            if not av: continue
            s = av[0]; hd = int(round(tr["hd"])) if mode == "ma5" else 5
            sn[s] *= (1.0 + tr[col] / 100.0); sf[s] = bi + hd - 1; eq.append(float(np.mean(sn)))
        arr = np.array(eq); return float(np.mean(sn)), float(np.min((arr / np.maximum.accumulate(arr) - 1.0) * 100.0))
    n2, dd = run(sub); n25, _ = run(sub[sub.yr == "2025"]); n26, _ = run(sub[sub.yr == "2026"])
    return n2, (n25-1)*100, (n26-1)*100, dd, sub.sort_values(col).iloc[:-5][col].mean()

print(f"\n=== C1 263 BUY DAYS (STRICT OOS 2025-2026, 24 MONTHS, 120 bps, CSI300 2Y={csi_2y:+.2f}%) ===")
for cnm in ["00_原赛道等权", "U1_统一P3(20cm竞价Top1)", "RD077_V1_分行业定制Top1", "RD077_V1_分行业定制Top2"]:
    s = c1df[c1df.nm == cnm]; s25, s26 = s[s.yr=="2025"], s[s.yr=="2026"]
    mpma = sum(g.exma.mean() > 0 for _, g in s.groupby("ym"))
    mp5 = sum(g.ex5.mean() > 0 for _, g in s.groupby("ym"))
    m2, m25, m26, mdd, mex5 = sim5(s, "ma5", "ma5")
    d2, d25, d26, ddd, dex5 = sim5(s, "d5", "d5")
    print(f"  {cnm:26} | 15d={s.mx15.mean():5.2f}%(中{s.mx15.median():5.2f}%) D5={s.d5.mean():+5.2f}%(超{s.ex5.mean():+5.2f}%) MA5={s.ma5.mean():+5.2f}%(Ex5:{mex5:+5.2f}%,超{s.exma.mean():+5.2f}% [{s25.exma.mean():+5.2f}/{s26.exma.mean():+5.2f}]) | 24月MA5={mpma}/24 D5={mp5}/24 | MA5-5仓={m2:5.2f}x({m25:+4.0f}%/{m26:+4.0f}%,DD{mdd:5.1f}%) D5-5仓={d2:5.2f}x({d25:+4.0f}%/{d26:+4.0f}%,DD{ddd:5.1f}%)")
    # Per-camp breakdown on C1 263d
    if cnm in ("U1_统一P3(20cm竞价Top1)", "RD077_V1_分行业定制Top1"):
        for gnm, sub_g in s.groupby("grp"):
            print(f"      [{gnm:4} n={len(sub_g):3d}]: MA5={sub_g.ma5.mean():+5.2f}%(超{sub_g.exma.mean():+5.2f}%) D5={sub_g.d5.mean():+5.2f}%(超{sub_g.ex5.mean():+5.2f}%)")
print(f"\nDONE Step 2 in {time.time()-t0:.2f}s")
