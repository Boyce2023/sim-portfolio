#!/opt/homebrew/bin/python3.13
"""Build Desktop Excel + embedded charts for all 263 C1 buy days (QFQ synthetic track ETF daily red/green washout calendar)."""
from __future__ import annotations
import json, shutil, subprocess, tempfile, time
from pathlib import Path
import numpy as np, pandas as pd, polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xlsxwriter

t0 = time.time()
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
PROD = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod"
WORK = ROOT / "sim-portfolio/backtests_astock2/rd078_robotics_picker"
WORK.mkdir(parents=True, exist_ok=True)
DESKTOP_OUT = Path("/Users/huaichuaibeimeng/Desktop/C1能买263笔_赛道ETF洗盘日历_20261221.xlsx")

# 1. Compute exact QFQ synthetic track ETF daily % returns (D1..D25 until 2 consec closes < MA5)
raw_p = json.loads((ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json").read_text())
seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for segs in raw_p["l1_segments"].values() for s in segs}
pool_codes = sorted({c for cs in seg_to_codes.values() for c in cs})
ssot = pd.read_parquet(PROD / "c1_2y_signals_ssot.parquet")
c1 = ssot[ssot["c1_buy"] == True].sort_values("trade_date").reset_index(drop=True)

def load_px(p: Path) -> pl.DataFrame:
    return (
        pl.scan_parquet(p).select(["ticker", "date", "open", "close", "qfq_factor"])
        .filter(pl.col("date").cast(pl.String).str.slice(0, 10) >= "2024-11-01")
        .with_columns([
            pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
            pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("code"),
            pl.when(pl.col("qfq_factor").is_not_null() & (pl.col("qfq_factor") > 0)).then(pl.col("qfq_factor")).otherwise(1.0).alias("qfq"),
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

seg_nav, seg_ma5, seg_ma10 = {}, {}, {}
for seg, cs in seg_to_codes.items():
    js = [cd2j[c] for c in cs if c in cd2j]
    if not js: continue
    c_mat = C[:, js]; pc_mat = np.vstack([np.full((1, len(js)), np.nan, np.float32), c_mat[:-1]])
    r_mat = np.where((c_mat > 0) & (pc_mat > 0), c_mat / pc_mat - 1.0, np.nan)
    dr = np.nanmean(r_mat, axis=1)
    nav = np.cumprod(1.0 + np.nan_to_num(dr, nan=0.0))
    ma5 = pd.Series(nav).rolling(5, min_periods=5).mean().to_numpy()
    ma10 = pd.Series(nav).rolling(10, min_periods=10).mean().to_numpy()
    seg_nav[seg] = (nav, dr, js); seg_ma5[seg] = ma5; seg_ma10[seg] = ma10

MAX_D = 25
records = []
for _, sr in c1.iterrows():
    tdt, bdt, nm, grp = sr["trade_date"], sr["buy_date"], sr["l3_name_1"], sr["group_1"]
    if bdt not in dt2i or nm not in seg_nav: continue
    i0 = dt2i[bdt]; nav, dr, js = seg_nav[nm]; ma5 = seg_ma5[nm]
    o0 = O[i0, js]; c0 = C[i0, js]; m0 = np.isfinite(o0) & (o0 > 0) & np.isfinite(c0) & (c0 > 0)
    if not m0.any(): continue
    d1_ret = float(np.nanmean(c0[m0] / o0[m0] - 1.0))  # decimal (e.g. 0.032)
    end_max = min(T, i0 + MAX_D); nd_max = end_max - i0
    daily = [d1_ret] + [float(dr[i0 + k]) if np.isfinite(dr[i0 + k]) else 0.0 for k in range(1, nd_max)]
    cum = []; v = 1.0
    for r in daily:
        v *= (1.0 + r); cum.append(v - 1.0)
    ex_k = nd_max - 1
    for k in range(2, nd_max):
        if nav[i0 + k] < ma5[i0 + k] and nav[i0 + k - 1] < ma5[i0 + k - 1]:
            ex_k = k; break
    ex1_k = nd_max - 1
    for k in range(1, nd_max):
        if nav[i0 + k] < ma5[i0 + k]:
            ex1_k = k; break
    d_seq = daily[:ex_k + 1]; c_seq = cum[:ex_k + 1]
    pk_i = int(np.argmax(c_seq)); pk_val = c_seq[pk_i]; ex_val = c_seq[-1]; ex1_val = cum[ex1_k]
    pre_d = d_seq[:pk_i + 1]; pre_c = c_seq[:pk_i + 1]
    n_red_pre = sum(1 for x in pre_d if x < 0)
    has_big_red = int(any(x <= -0.02 for x in pre_d))
    max_cr, cur = 0, 0
    for x in pre_d:
        if x < 0: cur += 1; max_cr = max(max_cr, cur)
        else: cur = 0
    dipped_neg = int(any(x < 0 for x in pre_c))
    run_pk = 1.0; max_mid_dd = 0.0
    for cv in pre_c:
        nv = 1.0 + cv
        if nv > run_pk: run_pk = nv
        dd = nv / run_pk - 1.0
        if dd < max_mid_dd: max_mid_dd = dd
    tags = []
    if n_red_pre == 0: tags.append("一路连阳")
    else:
        if dipped_neg: tags.append("曾浮亏")
        if has_big_red: tags.append("单日大砸<=-2%")
        if max_cr >= 2: tags.append("连跌>=2天")
        if not tags: tags.append("轻度收阴")
    records.append(dict(
        tdt=tdt, bdt=bdt, edt=dts[i0 + ex_k], ym=bdt[:7].replace("-", "/"),
        nm=nm, grp=grp, hold=ex_k + 1, pk_d=pk_i + 1,
        pk_val=pk_val, ex_val=ex_val, ex1_val=ex1_val,
        n_red_pre=n_red_pre, has_big_red=has_big_red, has_consec2=int(max_cr >= 2),
        dipped_neg=dipped_neg, zero_red=int(n_red_pre == 0), max_mid_dd=max_mid_dd,
        wash_tag=" / ".join(tags), d_seq=d_seq, c_seq=c_seq,
    ))

# Sort newest first (2026/12 at top) for immediate reading
df = pd.DataFrame(records).sort_values("bdt", ascending=False).reset_index(drop=True)
print(f"Computed {len(df)} C1 track ETF records in {time.time()-t0:.2f}s")

# 2. Generate 2 crisp, publication-grade visualization PNGs (A-share Red-up / Green-down!)
plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Songti SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

FIG1_P = WORK / "fig1_monster_washout_curves.png"
FIG2_P = WORK / "fig2_washout_normality_and_panic_cost.png"

# --- Figure 1: 4 Real 2026 Monster Waves (cumulative curve + RED/GREEN daily segments + washout callouts!) ---
cases = [
    ("2026-04-08", "AI特种电子布与电子树脂", "2026/04/08 AI特种电子布 (+52.2% 峰值 / +40.7% 出货)"),
    ("2026-02-03", "空芯与特种光纤", "2026/02/03 空芯与特种光纤 (+38.8% 峰值 / +28.5% 出货)"),
    ("2026-11-23", "AI服务器PCB", "2026/11/23 AI服务器PCB (+31.5% 峰值 / +13.9% 出货)"),
    ("2026-10-23", "电子皮肤与传感器", "2026/10/23 电子皮肤与传感器 (+31.4% 峰值 / +16.4% 出货)"),
]
fig, axes = plt.subplots(2, 2, figsize=(14.5, 7.6), dpi=200)
fig.patch.set_facecolor("#FFFFFF")
fig.suptitle("真大牛主升浪途中长什么样：2026 年 4 笔 +31% 至 +52% 真实赛道曲线（红涨绿跌洗盘实景）", fontsize=14, fontweight="bold", color="#1A1A1A", y=0.98)

for ax, (bdt_k, seg_k, title_s) in zip(axes.flat, cases):
    row = df[(df.bdt == bdt_k) & (df.nm == seg_k)].iloc[0]
    ys = [0.0] + [v * 100.0 for v in row["c_seq"]]
    ds = [0.0] + [v * 100.0 for v in row["d_seq"]]
    xs = list(range(len(ys)))
    ax.set_facecolor("#FAFAFA")
    ax.axhline(0, color="#999999", lw=0.8, ls="--")
    # Plot colored segments: RED for up day, GREEN for down washout day!
    for i in range(1, len(xs)):
        col = "#D62728" if ds[i] >= 0 else "#1E8449"
        lw = 2.6 if ds[i] >= 0 else 2.8
        ax.plot([xs[i - 1], xs[i]], [ys[i - 1], ys[i]], color=col, lw=lw, zorder=3)
        if ds[i] <= -2.0:
            ax.scatter([xs[i]], [ys[i]], color="#145A32", s=46, zorder=5, edgecolors="#FFFFFF", linewidths=0.8)
            # Annotate significant pre-peak washout drops cleanly
            pk_pos = int(np.argmax(ys))
            if i <= pk_pos:
                ax.annotate(f"D{i} {ds[i]:+.1f}%", xy=(xs[i], ys[i]), xytext=(xs[i], ys[i] - (max(ys) - min(ys)) * 0.14),
                            fontsize=8.5, fontweight="bold", color="#0B5345", ha="center",
                            bbox=dict(boxstyle="round,pad=0.18", fc="#D4EFDF", ec="#1E8449", lw=0.7),
                            arrowprops=dict(arrowstyle="->", color="#1E8449", lw=0.9))
    pk_i = int(np.argmax(ys))
    ax.scatter([pk_i], [ys[pk_i]], color="#B00020", s=58, zorder=6, marker="^")
    ax.annotate(f"峰值 +{ys[pk_i]:.1f}%", xy=(pk_i, ys[pk_i]), xytext=(max(1, pk_i - 1.5), ys[pk_i] + (max(ys) - min(ys)) * 0.06),
                fontsize=8.5, fontweight="bold", color="#9C0006")
    ax.set_title(title_s, fontsize=10.5, fontweight="bold", color="#222222", pad=8)
    ax.set_xlabel("持有交易日（D0=买入日开盘，红线=上涨日，绿线/绿标=洗盘下跌日）", fontsize=8.5, color="#555555")
    ax.set_ylabel("累计涨幅 (%)", fontsize=8.5, color="#555555")
    ax.set_ylim(min(-5, min(ys) - 6), max(ys) + max(8, (max(ys) - min(ys)) * 0.18))
    ax.grid(True, linestyle=":", alpha=0.45, color="#CCCCCC")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(FIG1_P, dpi=200)
plt.close(fig)

# --- Figure 2: Left = Washout Normality in 56 Monster Waves (>=+20%); Right = Cost of Panic-Selling on 1st Break of MA5 ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.8), dpi=200)
fig.patch.set_facecolor("#FFFFFF")

sub20 = df[df.pk_val >= 0.20]
cats = [
    "中途至少收 1 根阴线\n(无法一路连阳)",
    "见顶前挨过单日<=-2%\n的大阴线洗盘",
    "见顶前曾绿盘浮亏\n(先亏钱再创新高)",
    "见顶前曾连跌 >= 2 天\n(连续阴线考验)",
    "一路连阳零阴线\n(极少数幻想)",
]
vals = [
    (1.0 - sub20.zero_red.mean()) * 100,
    sub20.has_big_red.mean() * 100,
    sub20.dipped_neg.mean() * 100,
    sub20.has_consec2.mean() * 100,
    sub20.zero_red.mean() * 100,
]
cols = ["#1E8449", "#27AE60", "#52BE80", "#7DCEA0", "#D62728"]
y_pos = np.arange(len(cats))[::-1]
bars = ax1.barh(y_pos, vals, color=cols, height=0.58, edgecolor="none")
ax1.set_yticks(y_pos); ax1.set_yticklabels(cats, fontsize=9.5, color="#222222")
ax1.set_xlim(0, 115)
ax1.set_xlabel("占 56 笔超级主升浪 (峰值>=+20%) 比例 (%)", fontsize=9.5, color="#444444")
ax1.set_title("超级主升浪里的洗盘有多常规（56 笔统计）", fontsize=11.5, fontweight="bold", color="#1A1A1A", pad=10)
for b, v in zip(bars, vals):
    ax1.text(v + 1.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=10, fontweight="bold", color="#222222")
ax1.grid(True, axis="x", linestyle=":", alpha=0.45)
ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

grp_lbls = ["全部 263 笔", "赚到钱\n(出货>=+5%)", "大肉波段\n(峰值>=+10%)", "超级主升\n(峰值>=+20%)"]
grp_subs = [df, df[df.ex_val >= 0.05], df[df.pk_val >= 0.10], df[df.pk_val >= 0.20]]
v_panic = [s.ex1_val.mean() * 100 for s in grp_subs]
v_hold = [s.ex_val.mean() * 100 for s in grp_subs]
x = np.arange(len(grp_lbls)); w = 0.34
b1 = ax2.bar(x - w / 2, v_panic, w, label="1日破5日线就慌跑", color="#7DCEA0")
b2 = ax2.bar(x + w / 2, v_hold, w, label="扛住洗盘(连破2日5日线出货)", color="#D62728")
ax2.set_xticks(x); ax2.set_xticklabels(grp_lbls, fontsize=9.5, color="#222222")
ax2.set_ylabel("平均出货累计涨幅 (%)", fontsize=9.5, color="#444444")
ax2.set_ylim(0, max(v_hold) + 6)
ax2.set_title("扛不住洗盘的真实代价：慌跑少赚多少", fontsize=11.5, fontweight="bold", color="#1A1A1A", pad=10)
ax2.legend(frameon=False, fontsize=9.5, loc="upper left")
for i in range(len(x)):
    ax2.text(x[i] - w / 2, v_panic[i] + 0.5, f"+{v_panic[i]:.1f}%", ha="center", fontsize=9, color="#145A32", fontweight="bold")
    ax2.text(x[i] + w / 2, v_hold[i] + 0.5, f"+{v_hold[i]:.1f}%", ha="center", fontsize=9, color="#9C0006", fontweight="bold")
    diff = v_hold[i] - v_panic[i]
    ax2.text(x[i], max(v_hold[i], v_panic[i]) + 2.6, f"扛住多赚 +{diff:.1f}%", ha="center", fontsize=8.8, fontweight="bold", color="#B00020",
             bbox=dict(boxstyle="round,pad=0.18", fc="#FDEDEC", ec="#D62728", lw=0.6))
ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig(FIG2_P, dpi=200)
plt.close(fig)
print(f"Generated charts: {FIG1_P.name}, {FIG2_P.name} in {time.time()-t0:.2f}s")

# 3. Build 4-sheet Excel workbook on Desktop (zero merged cells, showGridLines=False, live Excel formulas, A-share Red-Up / Green-Down!)
wb = xlsxwriter.Workbook(str(DESKTOP_OUT))

FONT = "Times New Roman"
def fmt(**kw):
    d = dict(font_name=FONT, font_size=11, valign="vcenter")
    d.update(kw)
    return wb.add_format(d)

f_title = fmt(bold=True, font_size=14, font_color="#1A1A1A")
f_sub = fmt(font_size=10, font_color="#666666")
f_hdr = fmt(bold=True, bg_color="#F2F2F2", font_color="#000000", align="center", text_wrap=True)
f_hdr_l = fmt(bold=True, bg_color="#F2F2F2", font_color="#000000", align="left")
f_txt = fmt(align="left", font_color="#000000")
f_txt_c = fmt(align="center", font_color="#000000")
f_txt_b = fmt(bold=True, align="left", font_color="#000000")
f_int = fmt(align="right", num_format="#,##0", font_color="#000000")
f_dec1 = fmt(align="right", num_format="0.0", font_color="#000000")
f_pct_plain = fmt(align="right", num_format="0.0%", font_color="#000000")
f_pct_b = fmt(bold=True, align="right", num_format="+0.0%;-0.0%;0.0%", font_color="#000000")
f_tag_warn = fmt(align="left", font_color="#0B5345", bg_color="#EAFAF1")
f_tag_red = fmt(align="left", font_color="#9C0006", bg_color="#FDEDEC")
f_note = fmt(font_size=10, font_color="#8A857C", align="left")

# A-share Red-up / Green-down graded percentage formats (+0.0%;-0.0%;0.0%)
PCT_SIGN = "+0.0%;-0.0%;0.0%"
f_r3 = fmt(align="right", num_format=PCT_SIGN, bg_color="#F4B8B8", font_color="#9C0006", bold=True)   # >= +5%
f_r2 = fmt(align="right", num_format=PCT_SIGN, bg_color="#FADBD8", font_color="#A91D22")              # +2% .. +5%
f_r1 = fmt(align="right", num_format=PCT_SIGN, bg_color="#FDEDEC", font_color="#C0392B")              # 0 .. +2%
f_z0 = fmt(align="right", num_format=PCT_SIGN, bg_color="#FFFFFF", font_color="#7F8C8D")              # 0%
f_g1 = fmt(align="right", num_format=PCT_SIGN, bg_color="#EAFAF1", font_color="#1E8449")              # -2% .. 0
f_g2 = fmt(align="right", num_format=PCT_SIGN, bg_color="#D4EFDF", font_color="#145A32")              # -4% .. -2%
f_g3 = fmt(align="right", num_format=PCT_SIGN, bg_color="#A9DFBF", font_color="#0B5345", bold=True)   # <= -4%

f_pg1 = fmt(align="right", num_format="0.0%", bg_color="#EAFAF1", font_color="#1E8449")
f_pg2 = fmt(align="right", num_format="0.0%", bg_color="#D4EFDF", font_color="#145A32")
f_pg3 = fmt(align="right", num_format="0.0%", bg_color="#A9DFBF", font_color="#0B5345", bold=True)
f_pct_c = fmt(align="center", num_format="0.0%", font_color="#000000")

def pick_rg(v: float):
    if v >= 0.05: return f_r3
    if v >= 0.02: return f_r2
    if v > 0.00005: return f_r1
    if v <= -0.04: return f_g3
    if v <= -0.02: return f_g2
    if v < -0.00005: return f_g1
    return f_z0

def setup_ws(ws, zoom=105):
    ws.hide_gridlines(2)
    ws.set_zoom(zoom)
    ws.set_landscape()
    ws.fit_to_pages(1, 0)

# --- SHEET 1: 01_洗盘总览与图表 ---
ws1 = wb.add_worksheet("01_洗盘总览与图表")
setup_ws(ws1, 100)
ws1.write(0, 0, "C1 能买 263 笔 · 细分赛道等权 ETF 洗盘规律与可视化全景", f_title)
ws1.write(1, 0, "口径：2025/01 至 2026/12 共 263 个 C1 能买日，前复权，T+1 开盘买入、连破 2 日 5 日线出货（红涨绿跌分级标注，下表公式实时联动第 3 张明细表）", f_sub)

s1_hdrs = [
    "波段分层", "笔数", "平均持股(天)", "峰值均涨幅", "扛洗盘出货均涨幅(连破2日MA5)",
    "1日破MA5就慌跑", "扛住洗盘多赚", "一路连阳零阴线占比", "见顶前曾绿盘浮亏占比",
    "见顶前挨单日<=-2%大砸占比", "见顶前曾连跌>=2天占比", "途中最大洗盘均值",
]
ws1.set_row(3, 28)
for ci, h in enumerate(s1_hdrs):
    ws1.write(3, ci, h, f_hdr)

S3 = "'03_全部263笔逐日红绿'"
R_START, R_END = 5, 4 + len(df)  # 1-indexed Excel rows 5..267
# Columns in Sheet 3:
# A:编号 B:买入日 C:出货日 D:月份 E:大类 F:细分赛道 G:持股天数 H:峰值涨幅 I:出货涨幅 J:1日破MA5卖 K:扛住多赚
# L:见顶前阴线数 M:途中最大洗盘 N:一路连阳(0/1) O:曾浮亏(0/1) P:单日<=-2%(0/1) Q:连跌>=2天(0/1) R:洗盘特征 S..AQ: D1..D25
tiers = [
    ("全部 C1 能买日", None, None),
    ("赚到钱的波段 (出货>=+5%)", "I", ">=0.05"),
    ("大肉波段 (峰值>=+10%)", "H", ">=0.10"),
    ("超级主升浪 (峰值>=+20%)", "H", ">=0.20"),
]
for idx_t, (tlbl, col_c, crit) in enumerate(tiers):
    r_xl = 4 + idx_t  # 0-indexed row 4..7 -> Excel row 5..8
    ws1.set_row(r_xl, 22)
    ws1.write(r_xl, 0, tlbl, f_txt_b)
    if col_c is None:
        ws1.write_formula(r_xl, 1, f"=COUNTA({S3}!B{R_START}:B{R_END})", f_int)
        ws1.write_formula(r_xl, 2, f"=AVERAGE({S3}!G{R_START}:G{R_END})", f_dec1)
        ws1.write_formula(r_xl, 3, f"=AVERAGE({S3}!H{R_START}:H{R_END})", f_r2)
        ws1.write_formula(r_xl, 4, f"=AVERAGE({S3}!I{R_START}:I{R_END})", f_r2)
        ws1.write_formula(r_xl, 5, f"=AVERAGE({S3}!J{R_START}:J{R_END})", f_r1)
        ws1.write_formula(r_xl, 6, f"=E{r_xl+1}-F{r_xl+1}", f_r2)
        ws1.write_formula(r_xl, 7, f"=AVERAGE({S3}!N{R_START}:N{R_END})", f_pct_plain)
        ws1.write_formula(r_xl, 8, f"=AVERAGE({S3}!O{R_START}:O{R_END})", f_pg1)
        ws1.write_formula(r_xl, 9, f"=AVERAGE({S3}!P{R_START}:P{R_END})", f_pg2)
        ws1.write_formula(r_xl, 10, f"=AVERAGE({S3}!Q{R_START}:Q{R_END})", f_pg1)
        ws1.write_formula(r_xl, 11, f"=AVERAGE({S3}!M{R_START}:M{R_END})", f_g2)
    else:
        cr = f'{S3}!{col_c}{R_START}:{col_c}{R_END},"{crit}"'
        ws1.write_formula(r_xl, 1, f"=COUNTIF({cr})", f_int)
        ws1.write_formula(r_xl, 2, f"=AVERAGEIF({cr},{S3}!G{R_START}:G{R_END})", f_dec1)
        ws1.write_formula(r_xl, 3, f"=AVERAGEIF({cr},{S3}!H{R_START}:H{R_END})", f_r3)
        ws1.write_formula(r_xl, 4, f"=AVERAGEIF({cr},{S3}!I{R_START}:I{R_END})", f_r3)
        ws1.write_formula(r_xl, 5, f"=AVERAGEIF({cr},{S3}!J{R_START}:J{R_END})", f_r2)
        ws1.write_formula(r_xl, 6, f"=E{r_xl+1}-F{r_xl+1}", f_r3)
        ws1.write_formula(r_xl, 7, f"=AVERAGEIF({cr},{S3}!N{R_START}:N{R_END})", f_pct_plain)
        ws1.write_formula(r_xl, 8, f"=AVERAGEIF({cr},{S3}!O{R_START}:O{R_END})", f_pg2)
        ws1.write_formula(r_xl, 9, f"=AVERAGEIF({cr},{S3}!P{R_START}:P{R_END})", f_pg3)
        ws1.write_formula(r_xl, 10, f"=AVERAGEIF({cr},{S3}!Q{R_START}:Q{R_END})", f_pg2)
        ws1.write_formula(r_xl, 11, f"=AVERAGEIF({cr},{S3}!M{R_START}:M{R_END})", f_g3)

ws1.write(9, 0, "色阶说明（A 股红涨绿跌）：深红 >=+5% | 中红 +2%至+5% | 浅红 0至+2% | 浅绿 0至-2% | 中绿 -2%至-4% | 深绿 <=-4%（重点看第 2 张大肉墙里的深绿洗盘疤痕）", f_note)
ws1.insert_image(11, 0, str(FIG1_P), {"x_scale": 0.54, "y_scale": 0.54})
ws1.insert_image(36, 0, str(FIG2_P), {"x_scale": 0.54, "y_scale": 0.54})
ws1.fit_to_pages(1, 1)
for ci, w in enumerate([26, 8, 12, 12, 16, 14, 13, 14, 14, 16, 15, 14]):
    ws1.set_column(ci, ci, w)

# Helper to write a full daily red/green heatmap sheet (used for BOTH Sheet 2 Big Waves >=10% AND Sheet 3 All 263!)
def write_daily_sheet(ws, sub_df: pd.DataFrame, title_txt: str, include_flag_cols: bool = True):
    setup_ws(ws, 100)
    ws.write(0, 0, title_txt, f_title)
    ws.write(1, 0, "红涨绿跌分级底色：D1 为买入日开盘至收盘涨跌幅，D2 起为每日收盘涨跌幅，连续列至连破 2 日 5 日线出货日（最新日期在最上方）", f_sub)
    if include_flag_cols:
        hdrs = ["编号", "买入日", "出货日", "月份", "大类", "细分赛道", "持股天数", "峰值涨幅", "出货涨幅(连破2日MA5)", "1日破MA5卖", "扛住多赚", "见顶前阴线", "途中最大洗盘", "一路连阳", "曾浮亏", "单日大砸", "连跌2天", "洗盘特征"] + [f"D{k}" for k in range(1, MAX_D + 1)]
        d_col0 = 18
        ws.freeze_panes(4, 9)
    else:
        hdrs = ["编号", "买入日", "出货日", "大类", "细分赛道", "持股天数", "峰值涨幅", "出货涨幅", "扛住多赚", "途中最大洗盘", "洗盘特征"] + [f"D{k}" for k in range(1, MAX_D + 1)]
        d_col0 = 11
        ws.freeze_panes(4, 7)

    ws.set_row(3, 26)
    for ci, h in enumerate(hdrs):
        ws.write(3, ci, h, f_hdr)

    for idx_r, r in enumerate(sub_df.itertuples(index=False)):
        row_i = 4 + idx_r
        xl_r = row_i + 1
        ws.set_row(row_i, 20)
        d_start_col = xlsxwriter.utility.xl_col_to_name(d_col0)
        d_end_col = xlsxwriter.utility.xl_col_to_name(d_col0 + MAX_D - 1)
        if include_flag_cols:
            ws.write(row_i, 0, idx_r + 1, f_int)
            ws.write(row_i, 1, r.bdt.replace("-", "/"), f_txt_c)
            ws.write(row_i, 2, r.edt.replace("-", "/"), f_txt_c)
            ws.write(row_i, 3, r.ym, f_txt_c)
            ws.write(row_i, 4, r.grp, f_txt_c)
            ws.write(row_i, 5, r.nm, f_txt)
            ws.write_formula(row_i, 6, f"=COUNT({d_start_col}{xl_r}:{d_end_col}{xl_r})", f_int)
            ws.write(row_i, 7, r.pk_val, pick_rg(r.pk_val))
            ws.write(row_i, 8, r.ex_val, pick_rg(r.ex_val))
            ws.write(row_i, 9, r.ex1_val, pick_rg(r.ex1_val))
            ws.write_formula(row_i, 10, f"=I{xl_r}-J{xl_r}", pick_rg(r.ex_val - r.ex1_val))
            ws.write(row_i, 11, r.n_red_pre, f_int)
            ws.write(row_i, 12, r.max_mid_dd, pick_rg(r.max_mid_dd))
            ws.write(row_i, 13, r.zero_red, f_int)
            ws.write(row_i, 14, r.dipped_neg, f_int)
            ws.write(row_i, 15, r.has_big_red, f_int)
            ws.write(row_i, 16, r.has_consec2, f_int)
            ws.write(row_i, 17, r.wash_tag, f_tag_red if r.zero_red else f_tag_warn)
        else:
            ws.write(row_i, 0, idx_r + 1, f_int)
            ws.write(row_i, 1, r.bdt.replace("-", "/"), f_txt_c)
            ws.write(row_i, 2, r.edt.replace("-", "/"), f_txt_c)
            ws.write(row_i, 3, r.grp, f_txt_c)
            ws.write(row_i, 4, r.nm, f_txt)
            ws.write_formula(row_i, 5, f"=COUNT({d_start_col}{xl_r}:{d_end_col}{xl_r})", f_int)
            ws.write(row_i, 6, r.pk_val, pick_rg(r.pk_val))
            ws.write(row_i, 7, r.ex_val, pick_rg(r.ex_val))
            ws.write(row_i, 8, r.ex_val - r.ex1_val, pick_rg(r.ex_val - r.ex1_val))
            ws.write(row_i, 9, r.max_mid_dd, pick_rg(r.max_mid_dd))
            ws.write(row_i, 10, r.wash_tag, f_tag_red if r.zero_red else f_tag_warn)
        # Write D1..Dk daily red/green cells!
        for dk, dv in enumerate(r.d_seq[:MAX_D]):
            ws.write(row_i, d_col0 + dk, dv, pick_rg(dv))

    # Set clean column widths
    if include_flag_cols:
        widths = [6, 11, 11, 9, 9, 28, 8, 9.5, 11, 10, 9.5, 9, 10.5, 7, 7, 7, 7, 23] + [6.8] * MAX_D
        # Hide helper 0/1 columns N..Q so Sheet 3 stays super clean while Sheet 1 formulas still read them!
        for hc in (13, 14, 15, 16):
            ws.set_column(hc, hc, 7, None, {"hidden": True})
    else:
        widths = [6, 11, 11, 9, 28, 8, 9.5, 9.5, 9.5, 10.5, 23] + [6.8] * MAX_D
    for ci, w in enumerate(widths):
        if include_flag_cols and ci in (13, 14, 15, 16): continue
        ws.set_column(ci, ci, w)
    ws.autofilter(3, 0, 3 + len(sub_df), len(hdrs) - 1)

# --- SHEET 2: 02_大肉波段洗盘墙(峰值>=10%) ---
ws2 = wb.add_worksheet("02_大肉波段洗盘墙")
df_big = df[df.pk_val >= 0.10].reset_index(drop=True)
write_daily_sheet(ws2, df_big, f"大肉波段洗盘红绿墙（峰值 >= +10%，共 {len(df_big)} 笔 · 一眼看清大牛途中到处是深绿洗盘）", include_flag_cols=False)

# --- SHEET 3: 03_全部263笔逐日红绿 ---
ws3 = wb.add_worksheet("03_全部263笔逐日红绿")
write_daily_sheet(ws3, df, f"全部 {len(df)} 笔 C1 能买日 · 细分赛道等权 ETF 逐日涨幅全景（2025/01 至 2026/12）", include_flag_cols=True)

# --- SHEET 4: 04_24个月月度统计 ---
ws4 = wb.add_worksheet("04_24个月月度统计")
setup_ws(ws4, 105)
ws4.write(0, 0, "24 个月月度表现与洗盘常态统计（公式实时联动第 3 张明细表）", f_title)
m_hdrs = ["月份", "C1 能买笔数", "平均持股(天)", "峰值均涨幅", "扛洗盘出货均涨幅", "1日破MA5慌跑", "扛住洗盘多赚", "途中最大洗盘均值", "见顶前挨大砸占比"]
ws4.set_row(3, 26)
for ci, h in enumerate(m_hdrs):
    ws4.write(3, ci, h, f_hdr)
months = sorted(df["ym"].unique().tolist(), reverse=True)
for idx_m, ym in enumerate(months):
    r_i = 4 + idx_m; xl_r = r_i + 1
    ws4.set_row(r_i, 20)
    sub_m = df[df.ym == ym]
    ws4.write(r_i, 0, ym, f_txt_c)
    cr = f'{S3}!$D${R_START}:$D${R_END},A{xl_r}'
    ws4.write_formula(r_i, 1, f"=COUNTIF({cr})", f_int)
    ws4.write_formula(r_i, 2, f"=AVERAGEIF({cr},{S3}!$G${R_START}:$G${R_END})", f_dec1)
    ws4.write_formula(r_i, 3, f"=AVERAGEIF({cr},{S3}!$H${R_START}:$H${R_END})", pick_rg(sub_m.pk_val.mean()))
    ws4.write_formula(r_i, 4, f"=AVERAGEIF({cr},{S3}!$I${R_START}:$I${R_END})", pick_rg(sub_m.ex_val.mean()))
    ws4.write_formula(r_i, 5, f"=AVERAGEIF({cr},{S3}!$J${R_START}:$J${R_END})", pick_rg(sub_m.ex1_val.mean()))
    ws4.write_formula(r_i, 6, f"=E{xl_r}-F{xl_r}", pick_rg(sub_m.ex_val.mean() - sub_m.ex1_val.mean()))
    ws4.write_formula(r_i, 7, f"=AVERAGEIF({cr},{S3}!$M${R_START}:$M${R_END})", pick_rg(sub_m.max_mid_dd.mean()))
    ws4.write_formula(r_i, 8, f"=AVERAGEIF({cr},{S3}!$P${R_START}:$P${R_END})", f_pct_plain)
for ci, w in enumerate([11, 13, 13, 13, 16, 14, 14, 16, 16]):
    ws4.set_column(ci, ci, w)

# --- SHEET 5: 05_五日线与破位判断 ---
ws5 = wb.add_worksheet("05_五日线与破位判断")
setup_ws(ws5, 105)
ws5.write(0, 0, "怎么分辨“能扛过去的洗盘”与“趋势破裂”？（263 笔 C1 赛道 ETF 实测，扣 80 bps 交易成本）", f_title)
ws5.write(1, 0, "核心结论：1 日破 5 日线太紧最易被洗出；短线至少看连破 2 日 5 日线或次日反包站回 5 日线；大波段趋势生命线是连破 2 日 10 日线", f_sub)
# Dynamically compute 8 exit rules + D2..D12 single-day <=-2.5% slam diagnostics from exact same QFQ curves
COST = 0.0080
rule_names = ["1日破5日线就卖(太紧)", "连破2日5日线卖(短线基准)", "破5日线且次日不收阳反包卖", "1日破10日线卖",
              "连破2日10日线卖(波段最优)", "高点回撤6%移动止盈", "高点回撤8%移动止盈", "前3日亏3%砍+浮盈后连破2日5日线"]
r_buckets = {k: [] for k in rule_names}
slams = []
for _, sr in c1.iterrows():
    bdt, nm = sr["buy_date"], sr["l3_name_1"]
    if bdt not in dt2i or nm not in seg_nav: continue
    i0 = dt2i[bdt]; nav, dr, js = seg_nav[nm]; m5, m10 = seg_ma5[nm], seg_ma10[nm]
    o0, c0 = O[i0, js], C[i0, js]; ok = np.isfinite(o0) & (o0 > 0) & np.isfinite(c0) & (c0 > 0)
    if not ok.any(): continue
    d1 = float(np.nanmean(c0[ok] / o0[ok] - 1.0))
    nd = min(T, i0 + MAX_D) - i0
    dly = [d1] + [float(dr[i0 + k]) if np.isfinite(dr[i0 + k]) else 0.0 for k in range(1, nd)]
    cm, v = [], 1.0
    for x in dly: v *= (1.0 + x); cm.append(v - 1.0)
    pk25 = max(cm)
    def pick_exit(fn):
        ex = nd - 1
        for k in range(1, nd):
            if fn(k): ex = k; break
        return cm[ex] - COST, ex + 1, min(cm[:ex + 1]), cm[ex], pk25
    r_buckets[rule_names[0]].append(pick_exit(lambda k: nav[i0+k] < m5[i0+k]))
    r_buckets[rule_names[1]].append(pick_exit(lambda k: k >= 2 and nav[i0+k] < m5[i0+k] and nav[i0+k-1] < m5[i0+k-1]))
    r_buckets[rule_names[2]].append(pick_exit(lambda k: k >= 2 and nav[i0+k-1] < m5[i0+k-1] and not (dly[k] > 0)))
    r_buckets[rule_names[3]].append(pick_exit(lambda k: nav[i0+k] < m10[i0+k]))
    r_buckets[rule_names[4]].append(pick_exit(lambda k: k >= 2 and nav[i0+k] < m10[i0+k] and nav[i0+k-1] < m10[i0+k-1]))
    def dd_fn(thr):
        def _f(k):
            pk = max(1.0 + c for c in cm[:k+1])
            return (1.0 + cm[k]) / pk - 1.0 <= -thr
        return _f
    r_buckets[rule_names[5]].append(pick_exit(dd_fn(0.06)))
    r_buckets[rule_names[6]].append(pick_exit(dd_fn(0.08)))
    r_buckets[rule_names[7]].append(pick_exit(lambda k: (k <= 2 and cm[k] <= -0.03) or (k >= 2 and max(cm[:k]) > 0.02 and nav[i0+k] < m5[i0+k] and nav[i0+k-1] < m5[i0+k-1])))
    # Real-time washout diagnostic: ONLY count the FIRST single-day <= -2.5% slam during D2..D12 while wave is still alive (not already 2-day < MA10)
    for k in range(1, min(12, nd - 1)):
        if k >= 2 and nav[i0+k-1] < m10[i0+k-1] and nav[i0+k-2] < m10[i0+k-2]:
            break
        if dly[k] <= -0.025 and i0 + k + 1 < T:
            fut_end = min(T, i0 + k + 12)
            fwd = [nav[j] / nav[i0 + k + 1] - 1.0 for j in range(i0 + k + 2, fut_end)]
            if not fwd: break
            slams.append((dly[k+1] > 0, nav[i0+k+1] >= m5[i0+k+1], cm[k-1] >= 0.03, fwd[-1], max(fwd)))
            break

ws5.set_row(3, 26)
for ci, h in enumerate(["出货/趋势判断规则", "扣费均收益", "胜率", "盈亏比", "平均持股(天)", "持仓最大浮亏均值", "大肉波段峰值留存率"]):
    ws5.write(3, ci, h, f_hdr)
for idx_r, rn in enumerate(rule_names):
    row_i = 4 + idx_r; ws5.set_row(row_i, 21)
    arr = r_buckets[rn]
    rets = np.array([x[0] for x in arr]); holds = np.array([x[1] for x in arr])
    mdd = np.array([x[2] for x in arr])
    big_arr = [(x[3], x[4]) for x in arr if x[4] >= 0.10]
    cap_ratio = float(np.mean([x[0] for x in big_arr]) / np.mean([x[1] for x in big_arr])) if big_arr else 0.0
    wins = rets[rets > 0]; loss = rets[rets <= 0]
    payoff = float(wins.mean() / abs(loss.mean())) if len(wins) and len(loss) else 0.0
    ws5.write(row_i, 0, rn, f_txt_b if "最优" in rn or "基准" in rn else f_txt)
    ws5.write(row_i, 1, float(rets.mean()), pick_rg(float(rets.mean())))
    ws5.write(row_i, 2, float((rets > 0).mean()), f_pct_plain)
    ws5.write(row_i, 3, payoff, f_dec1)
    ws5.write(row_i, 4, float(holds.mean()), f_dec1)
    ws5.write(row_i, 5, float(mdd.mean()), pick_rg(float(mdd.mean())))
    ws5.write(row_i, 6, cap_ratio, f_pct_plain)

ws5.write(14, 0, f"持仓中首次挨单日 <= -2.5% 大砸后，次日怎么分辨“洗盘”还是“破位”？（D2 至 D12，共 {len(slams)} 笔实测）", f_title)
ws5.set_row(15, 26)
for ci, h in enumerate(["次日信号 / 砸前安全垫分类", "样本数", "后续10日均涨幅", "后续10日最大涨幅", "后续10日胜率", "实战结论"]):
    ws5.write(15, ci, h, f_hdr)
sdf = pd.DataFrame(slams, columns=["up", "above5", "cush", "f10", "f10max"])
diag_rows = [
    ("次日收阳且站回 5 日线", sdf[sdf.up & sdf.above5], "典型洗盘，继续拿住"),
    ("次日收阳但压在 5 日线下方", sdf[sdf.up & (~sdf.above5)], "弱反抽，趋势明显转弱"),
    ("次日继续收阴", sdf[~sdf.up], "连续走弱，看 10 日线防破位"),
    ("砸前已有 >= +3% 浮盈安全垫", sdf[sdf.cush], "有安全垫容错高，更能扛洗盘"),
    ("砸前无安全垫 (< +3% 或浮亏)", sdf[~sdf.cush], "没安全垫更易假突破，不硬扛深套"),
]
for idx_d, (lbl, sub, verdict) in enumerate(diag_rows):
    row_i = 16 + idx_d; ws5.set_row(row_i, 21)
    ws5.write(row_i, 0, lbl, f_txt_b)
    ws5.write(row_i, 1, int(len(sub)), f_int)
    ws5.write(row_i, 2, float(sub.f10.mean()) if len(sub) else 0.0, pick_rg(float(sub.f10.mean()) if len(sub) else 0.0))
    ws5.write(row_i, 3, float(sub.f10max.mean()) if len(sub) else 0.0, pick_rg(float(sub.f10max.mean()) if len(sub) else 0.0))
    ws5.write(row_i, 4, float((sub.f10 > 0).mean()) if len(sub) else 0.0, f_pct_c)
    ws5.write(row_i, 5, verdict, f_txt)
ws5.fit_to_pages(1, 1)
for ci, w in enumerate([32, 13, 15, 16, 14, 24, 18]):
    ws5.set_column(ci, ci, w)

wb.close()
print(f"Wrote raw xlsx: {DESKTOP_OUT} ({DESKTOP_OUT.stat().st_size/1e3:.1f} KB)")

# 4. Force true LibreOffice recalculation in place via StarBasic macro (xlsx skill recalc.py)
recalc_script = Path("/Users/huaichuaibeimeng/.gemini/config/skills/xlsx/scripts/recalc.py")
r_rc = subprocess.run(["python3", str(recalc_script), str(DESKTOP_OUT), "45"], capture_output=True, text=True, timeout=60)
print("recalc.py:", r_rc.stdout.strip(), r_rc.stderr.strip())
assert r_rc.returncode == 0, f"recalc.py failed: {r_rc.stderr}"
subprocess.run(["/opt/homebrew/bin/soffice", "--headless", "--convert-to", "pdf", "--outdir", str(WORK), str(DESKTOP_OUT)],
               capture_output=True, text=True, timeout=60)

# Audit ALL formula cells with openpyxl (data_only=True & data_only=False)
import openpyxl
wb_f = openpyxl.load_workbook(DESKTOP_OUT, data_only=False)
wb_v = openpyxl.load_workbook(DESKTOP_OUT, data_only=True)
errs, empty_c, tot_f = [], [], 0
BAD = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "Err:")
for sn in wb_f.sheetnames:
    wsf, wsv = wb_f[sn], wb_v[sn]
    for row in wsf.iter_rows():
        for cell in row:
            if isinstance(cell.value, str) and cell.value.startswith("="):
                tot_f += 1
                val = wsv[cell.coordinate].value
                if val is None:
                    empty_c.append(f"{sn}!{cell.coordinate}")
                elif isinstance(val, str) and any(b in val for b in BAD):
                    errs.append(f"{sn}!{cell.coordinate}={val}")
print(f"AUDIT PASS: formulas={tot_f}, errors={len(errs)}, empty_caches={len(empty_c)} | sample Sheet1 row 8 (超级主升): {[wb_v['01_洗盘总览与图表'].cell(8, c).value for c in range(1, 13)]}")
assert len(errs) == 0 and len(empty_c) == 0, f"Formula audit failed: errs={errs[:5]} empty={empty_c[:5]}"
print(f"ALL DONE in {time.time()-t0:.2f}s -> {DESKTOP_OUT}")
