#!/usr/bin/env python3
"""A股晨报block生成器 (2026-08-27 main晨报工程派单)
产出: output/astock_daily_brief.json — main每日7:30晨报直读
机械字段自动生成;"要点"字段保留session手写内容(当日已写则不覆盖)。
"""
import json, os, sys, datetime, glob, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, 'output', 'astock_daily_brief.json')
today = datetime.date.today().isoformat()

# 1) 持仓概览+异动(读SSOT)
with open(os.path.join(BASE, 'portfolio_state.json'), 'r', encoding='utf-8') as _f_st:
    st = json.load(_f_st)
a = st['accounts']['a_share']
nav = a.get('total_assets', 0)
pos_moves = []
for p in a['positions']:
    chg = p.get('change_pct', 0) or 0
    pl = (p['shares'] * p.get('current_price', 0) - p.get('cost_basis', 0)) / p.get('cost_basis', 1) * 100
    if abs(chg) >= 3 or abs(pl) >= 10:
        pos_moves.append(f"{p.get('name')}({p['ticker']}) 日{chg:+.1f}% 浮盈{pl:+.1f}%")

# 2) 今日催化剂(中报判决日历: watchlist的next_catalyst_date==今日/明日)
cats = []
try:
    with open(os.path.join(BASE, 'watchlist_config.json'), 'r', encoding='utf-8') as _f_wl:
        wl = json.load(_f_wl)
    tomorrow = (datetime.date.today() + datetime.timedelta(days=1)).isoformat()
    for it in wl.get('cn_watchlist', []):
        d = it.get('next_catalyst_date', '')
        if d in (today, tomorrow):
            ev = it.get('next_catalyst', {})
            ev = ev.get('event', '') if isinstance(ev, dict) else str(ev)
            tag = '今日' if d == today else '明日'
            cats.append(f"[{tag}] {it.get('name')}({it.get('ticker')}): {ev[:50]}")
except Exception as e:
    cats.append(f"(催化剂读取失败: {e})")

# 3) pending信号
sigs = []
for f in sorted(glob.glob(os.path.expanduser('~/.claude/nexus/signals/pending/sig-*.json'))):
    try:
        with open(f, 'r', encoding='utf-8') as _f_sig:
            d = json.load(_f_sig)
        sigs.append(f"[{d.get('priority')}] {str(d.get('title'))[:60]}")
    except Exception as e:
        print(f"[WARN] daily_brief_gen read signal {f} failed: {e}", file=sys.stderr)

# 4) 要点: 保留当日session手写
notes = []
if os.path.exists(OUT):
    try:
        with open(OUT, 'r', encoding='utf-8') as _f_old:
            old = json.load(_f_old)
        if old.get('date') == today:
            notes = old.get('要点', [])
    except Exception as e:
        print(f"[WARN] daily_brief_gen read existing brief {OUT} failed: {e}", file=sys.stderr)


# 5) 每日行业业绩普遍情况扫描与飞书播报 (2026-11-02 Buwen令)
ind_earnings = {}
try:
    import industry_earnings_brief as ieb
    ind_earnings = ieb.fetch_latest_season_summary()
    if "error" not in ind_earnings and ieb.is_trading_day(datetime.date.today()):
        import subprocess
        sh = os.path.expanduser("~/.claude/session-remote/fs-reply.sh")
        subprocess.run(["bash", sh, ieb.format_feishu_text(ind_earnings)], check=False, timeout=25)
except Exception as e:
    ind_earnings = {"error": str(e)}

out = {
    '行业业绩': ind_earnings,
    'date': today,
    'generated_at': datetime.datetime.now().isoformat(timespec='seconds'),
    'NAV': round(nav), '现金pct': round(a.get('cash', 0) / nav * 100, 1) if nav else None,
    '持仓数': len(a['positions']),
    '今日催化剂': cats, '持仓异动': pos_moves, '信号': sigs, '要点': notes,
}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
_fd, _tmp = tempfile.mkstemp(dir=os.path.dirname(OUT), prefix=".astock_daily_brief.", suffix=".tmp")
try:
    with os.fdopen(_fd, "w", encoding="utf-8") as _fh:
        json.dump(out, _fh, ensure_ascii=False, indent=1)
        _fh.flush()
        os.fsync(_fh.fileno())
    os.replace(_tmp, OUT)
except Exception:
    try:
        os.unlink(_tmp)
    except OSError as rm_err:
        print(f"[WARN] cleanup {_tmp} failed: {rm_err}", file=sys.stderr)
    raise
print(f"✓ {OUT} 已更新 催化剂{len(cats)} 异动{len(pos_moves)} 信号{len(sigs)} 要点{len(notes)}")
