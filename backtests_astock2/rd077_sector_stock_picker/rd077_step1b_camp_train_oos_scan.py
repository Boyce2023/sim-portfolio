#!/opt/homebrew/bin/python3.13
"""RD077 Step 1B: Strictly Out-Of-Sample (TRAIN 2021-2024 vs STRICT OOS 2025-2026) Per-Camp Factor & Event Shrinkage Scan.
Zero traditional financial ratios (NO PE/PB/PS/ROE). Tests all 3 camps separately to avoid one-size-fits-all & overfitting."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

t0 = time.time()
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT = ROOT / "sim-portfolio/backtests_astock2/rd077_sector_stock_picker"
RD = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"
PROD = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod"

CAMP_MAP = {
    "科技": "C1_科技成长", "高端制造": "C1_科技成长",
    "能源": "C2_周期能源", "有色": "C2_周期能源", "中国宏观": "C2_周期能源",
    "消费": "C3_消费医药", "医疗": "C3_消费医药",
}

raw_p = json.loads((ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json").read_text())
seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for segs in raw_p["l1_segments"].values() for s in segs}
pool_codes = sorted({c for cs in seg_to_codes.values() for c in cs})

# 1. Load QFQ 6Y prices (incl. delisted)
def load_px(p: Path) -> pl.DataFrame:
    return (
        pl.scan_parquet(p)
        .select(["ticker", "date", "open", "close", "qfq_factor"])
        .filter(pl.col("date").cast(pl.String).str.slice(0, 10) >= "2020-11-01")
        .with_columns([
            pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
            pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("code"),
            pl.when(pl.col("qfq_factor").is_not_null() & (pl.col("qfq_factor") > 0))
              .then(pl.col("qfq_factor")).otherwise(1.0).alias("qfq"),
        ])
        .filter(pl.col("code").is_in(pool_codes))
        .with_columns([(pl.col("open") / pl.col("qfq")).alias("ao"), (pl.col("close") / pl.col("qfq")).alias("ac")])
        .select(["dt", "code", "ao", "ac"]).collect(engine="streaming")
    )
ad = pl.concat([
    load_px(ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"),
    load_px(ROOT / "sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet"),
], how="vertical").unique(subset=["dt", "code"], keep="first")

dts = sorted(ad["dt"].unique().to_list()); dt2i = {d: i for i, d in enumerate(dts)}
cds = sorted(ad["code"].unique().to_list()); cd2j = {c: j for j, c in enumerate(cds)}
T, N = len(dts), len(cds)
O = np.full((T, N), np.nan, np.float32); C = np.full((T, N), np.nan, np.float32)
ri = np.array([dt2i[x] for x in ad["dt"].to_list()], np.int32)
ci = np.array([cd2j[x] for x in ad["code"].to_list()], np.int32)
O[ri, ci] = ad["ao"].to_numpy(); C[ri, ci] = ad["ac"].to_numpy()
del ad

C_df = pd.DataFrame(C)
MA5 = C_df.rolling(5, min_periods=5).mean().to_numpy(dtype=np.float32)
PC = C_df.shift(1).to_numpy(dtype=np.float32)
lim_arr = np.array([0.195 if c.startswith(("30", "68")) else 0.095 for c in cds], dtype=np.float32)
unbuy = (~np.isfinite(O)) | (O <= 0) | (~np.isfinite(PC)) | (PC <= 0) | ((O / PC - 1.0) >= (lim_arr[None, :] - 0.003))
OGAP = np.where((O > 0) & (PC > 0), (O / PC - 1.0) * 100.0, np.nan)
IS_20 = np.array([c.startswith(("30", "68")) for c in cds], dtype=bool)

# 2. Load A1 tape identity features (zero valuation!)
a1 = (
    pl.scan_parquet(RD / "a1_tape_identity_5y_pit.parquet")
    .select(["trade_date", "code6", "is_st", "ret", "vr_5d", "ret_20d", "ret_60d", "real_free_mcap_yi", "amt_20d_mean", "wave_elo_score", "is_microcap_pit", "is_megacap_pit", "zt_cnt_20d", "pos20"])
    .filter(pl.col("code6").is_in(cds) & pl.col("trade_date").is_in(dts))
    .collect(engine="streaming")
)
def make_mat(df_in, col, fill=np.nan, dtype=np.float32):
    m = np.full((T, N), fill, dtype=dtype)
    m[ai, aj] = df_in[col].fill_null(fill).to_numpy() if fill is not np.nan else df_in[col].to_numpy()
    return m
ai = np.array([dt2i[x] for x in a1["trade_date"].to_list()], np.int32)
aj = np.array([cd2j[x] for x in a1["code6"].to_list()], np.int32)
IS_ST = make_mat(a1, "is_st", False, bool)
RET = make_mat(a1, "ret")
VR5 = make_mat(a1, "vr_5d")
RET20 = make_mat(a1, "ret_20d")
RET60 = make_mat(a1, "ret_60d")
FMCAP = make_mat(a1, "real_free_mcap_yi")
AMT20 = make_mat(a1, "amt_20d_mean")
ELO = make_mat(a1, "wave_elo_score")
IS_MICRO = make_mat(a1, "is_microcap_pit", False, bool)
IS_MEGA = make_mat(a1, "is_megacap_pit", False, bool)
ZT20 = make_mat(a1, "zt_cnt_20d", 0.0)
POS20 = make_mat(a1, "pos20")
del a1

# 3. Build strictly PIT coarse non-valuation event families (2021..2026)
ev1 = pl.read_parquet(RD / "research_event_archetypes_5y_pit.parquet", columns=["trade_date", "code6", "sub_type"])
ev2 = pl.read_parquet(RD / "research_r1_addons_5y_pit.parquet", columns=["trade_date", "code6", "sub_type"])
ev_all = pl.concat([ev1, ev2], how="vertical").with_columns(
    pl.col("trade_date").cast(pl.String).str.slice(0, 10).alias("dt")
).filter(pl.col("code6").is_in(cds) & pl.col("dt").is_in(dts))

FAM_DEFS = {
    "EV_DEDUCT_INFLECT": ({"E1c_STMT_DECL_INFLECT", "E1a_PREANN_TURN", "E1d_PREANN_DEDUCT_TURN", "E1d_STMT_DEDUCT_TURN"}, 60),
    "EV_E1c_ONLY": ({"E1c_STMT_DECL_INFLECT"}, 60),
    "EV_DEDUCT_SURGE": ({"E2f_DEDUCT_HIDDEN_BEAT", "E2d_PREANN_DEDUCT_SURGE", "E2d_STMT_DEDUCT_ACCEL_Q"}, 60),
    "EV_SEVERE_WASH": ({"E_NEG_PREANN_SEVERE"}, 65),
    "EV_INCENTIVE": ({"E6b_INCENTIVE"}, 65),
    "EV_BUYBACK": ({"E6c_BUYBACK"}, 65),
    "EV_IR_CUST": ({"E4b_CONTRACT_IR_QA"}, 60),
    "EV_MA_CTRL": ({"E3a_CONTROL_CHANGE", "E3b_MA_ACQ"}, 30),
    "EV_MA_CTRL_60": ({"E3a_CONTROL_CHANGE", "E3b_MA_ACQ"}, 60),
    "EV_BIG_CONTRACT": ({"E4a_CONTRACT_NOTICE"}, 30),
    "EV_QUIET_COV": ({"E8a_FIRST_COV_QUIET"}, 60),
    "EV_CROWD_COV": ({"E8b_COV_SURGE"}, 45),
    "EV_MILD_DOWN": ({"E_NEG_PREANN_MILD", "E2e_PARENT_FAKE_BEAT"}, 65),
    "EV_ESOP_CLEAR": ({"E9b_ESOP_CLEAR"}, 65),
    "EV_CAPEX": ({"E5_CAPEX_EXPAND"}, 60),
}
fam_imp = {k: np.zeros((T, N), dtype=np.int16) for k in FAM_DEFS}
for dt_s, c_s, st_s in zip(ev_all["dt"].to_list(), ev_all["code6"].to_list(), ev_all["sub_type"].to_list()):
    i, j = dt2i[dt_s], cd2j[c_s]
    for fk, (subs, _) in FAM_DEFS.items():
        if st_s in subs:
            fam_imp[fk][i, j] += 1

def roll_any(mat: np.ndarray, w: int) -> np.ndarray:
    cs = np.cumsum(mat, axis=0)
    out = cs.copy()
    out[w:] -= cs[:-w]
    return (out > 0).astype(np.int8)

EV_MAT = {fk: roll_any(fam_imp[fk], w) for fk, (_, w) in FAM_DEFS.items()}

# 180-calendar-day (~120 trading days) zero-broker blindspot strictly prior to day t
br = (
    pl.scan_parquet(ROOT / "sim-portfolio/data/a_broker_reports_5y_pit.parquet")
    .select(["publish_date", "code"])
    .filter(pl.col("code").is_in(cds))
    .with_columns(pl.col("publish_date").cast(pl.String).str.slice(0, 10).alias("dt"))
    .collect(engine="streaming")
)
dts_arr = np.array(dts)
br_imp = np.zeros((T, N), dtype=np.int16)
br_idx = np.searchsorted(dts_arr, np.array(br["dt"].to_list()), side="left")
for idx_v, c_s in zip(br_idx, br["code"].to_list()):
    if 0 <= idx_v < T and c_s in cd2j:
        br_imp[idx_v, cd2j[c_s]] += 1
br_120 = roll_any(br_imp, 120)
ZBR180 = np.zeros((T, N), dtype=np.int8)
ZBR180[1:, :] = (br_120[:-1, :] == 0).astype(np.int8)
ZBR180[:120, :] = 0
EV_MAT["EV_BLIND_180"] = ZBR180
del ev1, ev2, ev_all, br, fam_imp

# 4. Precompute stock-level forward returns for all 4,348 wave starts (2021-2024 TRAIN vs 2025-2026 OOS)
ws = pd.read_parquet(RD / "a2_track_wave_starts_5y_pit.parquet")
ws = ws[ws["is_wave_start"] == True].copy()
ws["camp"] = ws["group"].map(CAMP_MAP)
ws["split"] = np.where(ws["trade_date"] <= "2024-12-31", "TRAIN_21_24", "OOS_25_26")

# Build stock-event rows: for each wave start, compute every buyable stock's D5, D20, MA5(120bps) excess over same-track EW!
FRIC = 1.20
rec_list = []
for _, sr in ws.iterrows():
    tdt, bdt, nm, camp, sp = sr["trade_date"], sr["buy_date"], sr["l3_name"], sr["camp"], sr["split"]
    if tdt not in dt2i or bdt not in dt2i: continue
    ti, bi = dt2i[tdt], dt2i[bdt]
    js = [cd2j[c] for c in seg_to_codes.get(nm, []) if c in cd2j and (not unbuy[bi, cd2j[c]]) and (not IS_ST[ti, cd2j[c]])]
    if len(js) < 3: continue
    ja = np.array(js, dtype=np.int32)
    o0 = O[bi, ja]
    end20 = min(T, bi + 20); nd20 = end20 - bi
    end15 = min(T, bi + 15); nd15 = end15 - bi
    ck20 = C[bi:end20, ja]
    rmat = np.where((ck20 > 0) & np.isfinite(ck20), (ck20 / o0[None, :] - 1.0) * 100.0, np.nan)
    k5 = min(4, nd20 - 1); k20 = nd20 - 1
    d5_s = rmat[k5, :] - FRIC
    d20_s = rmat[k20, :] - FRIC
    ma5_s = np.full(len(ja), np.nan, np.float32)
    for col_i, j in enumerate(ja):
        ek = nd15 - 1
        for k in range(2, nd15):
            cc, mm, cp, mp = C[bi+k, j], MA5[bi+k, j], C[bi+k-1, j], MA5[bi+k-1, j]
            if np.isfinite(cc) and np.isfinite(mm) and np.isfinite(cp) and np.isfinite(mp) and (cc < mm) and (cp < mp):
                ek = k; break
        v = rmat[ek, col_i]
        if np.isfinite(v): ma5_s[col_i] = float(v) - FRIC
    if not (np.isfinite(d5_s).any() and np.isfinite(d20_s).any() and np.isfinite(ma5_s).any()): continue
    b_d5, b_d20, b_ma5 = float(np.nanmean(d5_s)), float(np.nanmean(d20_s)), float(np.nanmean(ma5_s))
    ex_d5, ex_d20, ex_ma5 = d5_s - b_d5, d20_s - b_d20, ma5_s - b_ma5

    # Microstructure flags (strictly within-track, PIT!)
    gap = OGAP[bi, ja]; ret = RET[ti, ja]; vr5 = VR5[ti, ja]; r20 = RET20[ti, ja]; fm = FMCAP[ti, ja]; a20 = AMT20[ti, ja]; elo = ELO[ti, ja]
    top_gap = (gap == np.nanmax(gap)) if np.isfinite(gap).any() else np.zeros(len(ja), bool)
    top_ret = (ret == np.nanmax(ret)) if np.isfinite(ret).any() else np.zeros(len(ja), bool)
    m20 = IS_20[ja]
    p20_top_gap = np.zeros(len(ja), bool)
    pool_idx = np.where(m20 & np.isfinite(gap))[0] if (m20 & np.isfinite(gap)).any() else np.where(np.isfinite(gap))[0]
    if len(pool_idx): p20_top_gap[pool_idx[int(np.argmax(gap[pool_idx]))]] = True

    row_d = {
        "camp": camp, "split": sp, "grp": sr["group"],
        "ex_d5": ex_d5, "ex_d20": ex_d20, "ex_ma5": ex_ma5,
        "M_is20cm": m20.astype(np.int8),
        "M_P3_20cm竞价Top1": p20_top_gap.astype(np.int8),
        "M_全池竞价Top1": top_gap.astype(np.int8),
        "M_当日领涨Top1": top_ret.astype(np.int8),
        "M_中腰非微非巨": ((~IS_MICRO[ti, ja]) & (~IS_MEGA[ti, ja])).astype(np.int8),
        "M_小中自由流通(<100亿)": (np.isfinite(fm) & (fm >= 15) & (fm <= 100)).astype(np.int8),
        "M_大市值老龙(>300亿)": (np.isfinite(fm) & (fm >= 300)).astype(np.int8),
        "M_无老ELO新面孔(eloNaN)": (~np.isfinite(elo)).astype(np.int8),
        "M_20d低位(后半)": (np.isfinite(r20) & (r20 <= np.nanmedian(r20))).astype(np.int8),
        "M_近20日有涨停": (ZT20[ti, ja] >= 1).astype(np.int8),
        "M_高流动性(日均>=1.5亿)": (np.isfinite(a20) & (a20 >= 1.5)).astype(np.int8),
    }
    for fk, em in EV_MAT.items():
        row_d[fk] = em[ti, ja]
    rec_list.append(pd.DataFrame(row_d))

big = pd.concat(rec_list, ignore_index=True)
print(f"Built stock-wave panel: {len(big)} rows in {time.time()-t0:.2f}s")

feat_cols = [c for c in big.columns if c.startswith(("M_", "EV_"))]
summary_rows = []
for camp in ["C1_科技成长", "C2_周期能源", "C3_消费医药"]:
    print(f"\n==================== {camp} (TRAIN 2021-2024 vs STRICT OOS 2025-2026) ====================")
    print(f"{'Factor':26} | {'TR_n':>5} {'TR_MA5':>7} {'TR_D5':>7} {'TR_D20':>7} | {'OOS_n':>5} {'OOS_MA5':>7} {'OOS_D5':>7} {'OOS_D20':>7} | Verdict")
    sub_c = big[big.camp == camp]
    tr_c, oo_c = sub_c[sub_c.split == "TRAIN_21_24"], sub_c[sub_c.split == "OOS_25_26"]
    for fc in feat_cols:
        a = tr_c[tr_c[fc] == 1]; b = oo_c[oo_c[fc] == 1]
        if len(a) < 20 or len(b) < 10: continue
        t_ma, t_d5, t_d20 = a.ex_ma5.mean(), a.ex_d5.mean(), a.ex_d20.mean()
        o_ma, o_d5, o_d20 = b.ex_ma5.mean(), b.ex_d5.mean(), b.ex_d20.mean()
        # Consistent sign in BOTH Train and OOS!
        same_pos = (t_d20 > 0.15 and o_d20 > 0.15) or (t_ma > 0.15 and o_ma > 0.15)
        same_neg = (t_d20 < -0.15 and o_d20 < -0.15) or (t_ma < -0.15 and o_ma < -0.15)
        v = "BOTH_POS" if same_pos else ("BOTH_NEG" if same_neg else "mixed/weak")
        summary_rows.append(dict(camp=camp, factor=fc, tr_n=len(a), tr_ma5=round(t_ma,2), tr_d5=round(t_d5,2), tr_d20=round(t_d20,2),
                                 oos_n=len(b), oos_ma5=round(o_ma,2), oos_d5=round(o_d5,2), oos_d20=round(o_d20,2), verdict=v))
        print(f"  {fc:24} | {len(a):5d} {t_ma:+6.2f}% {t_d5:+6.2f}% {t_d20:+6.2f}% | {len(b):5d} {o_ma:+6.2f}% {o_d5:+6.2f}% {o_d20:+6.2f}% | {v}")

pd.DataFrame(summary_rows).to_csv(OUT / "rd077_camp_train_oos_factors.csv", index=False)
print(f"\nSAVED rd077_camp_train_oos_factors.csv in {time.time()-t0:.2f}s")
