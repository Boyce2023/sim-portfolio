#!/usr/bin/env python3
"""Step 1: Fast 2-stage keyframe + Apple Vision OCR extractor for BRTV 当红不让 (2023-2026)."""
import json, os, subprocess, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_danghongburang_20261209"
FDIR = "/tmp/dhr_frames_2023_2026"
OUT_JSON = os.path.join(BASE, "raw_leaderboard_ocr_2023_2026.json")
os.makedirs(FDIR, exist_ok=True)

KW_TABLE = ("股票名称", "参赛者", "本周最高收益", "当红不让本周成绩", "本周成绩亮相")
KW_SEG = ("当红不让", "参赛股", "周冠军", "王劲", "王睿", "吴凡", "刘洪明", "续云飞", "张硕", "郭树奎", "赵占银", "李天邦", "庄会军")

def get_meta(ep):
    gid = ep["gid"]
    try:
        req = urllib.request.Request(
            f"https://app.api.btime.com/video/play?id={gid}",
            headers={"User-Agent": "Mozilla/5.0", "Referer": f"https://item.btime.com/{gid}"},
        )
        d = json.loads(urllib.request.urlopen(req, timeout=10).read())
        mp4 = d["data"]["video_stream"][0]["stream_url"]
        p = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", mp4],
            capture_output=True, text=True, timeout=12,
        )
        return {**ep, "mp4": mp4, "dur": float(p.stdout.strip())}
    except Exception:
        return None

def grab(job):
    dt, mp4, t, tag, scale = job
    out = os.path.join(FDIR, f"{dt}_{tag}_{t:04d}.jpg")
    if os.path.exists(out) and os.path.getsize(out) > 4000:
        return out
    try:
        cmd = ["ffmpeg", "-loglevel", "error", "-ss", str(t), "-i", mp4, "-frames:v", "1"]
        if scale:
            cmd += ["-vf", f"scale={scale}"]
        cmd += ["-q:v", "2", "-y", out]
        subprocess.run(cmd, timeout=18)
        return out if os.path.exists(out) and os.path.getsize(out) > 4000 else None
    except Exception:
        return None

def ocr_batch(files):
    res = {}
    for i in range(0, len(files), 200):
        chunk = files[i:i+200]
        p = subprocess.run(["/tmp/vision_ocr"] + chunk, capture_output=True, text=True, timeout=180)
        for line in p.stdout.splitlines():
            try:
                obj = json.loads(line)
                res[obj["file"]] = obj.get("items", [])
            except Exception:
                pass
    return res

def is_table(items):
    txt = " ".join(x["text"] for x in items)
    return ("股票名称" in txt or "本周最高收益" in txt) or ("参赛者" in txt and ("排名" in txt or "本周成绩" in txt))

def is_seg(items):
    txt = " ".join(x["text"] for x in items)
    return any(k in txt for k in KW_SEG)

def main():
    t0 = time.time()
    eps = json.load(open(os.path.join(BASE, "weekly_episodes_2023_2026.json")))
    with ThreadPoolExecutor(max_workers=20) as ex:
        metas = [m for m in ex.map(get_meta, eps) if m]
    print(f"[META] {len(metas)}/{len(eps)} ready in {time.time()-t0:.1f}s", flush=True)

    # Pass 1: 6 coarse probes per episode across dur-540 .. dur-90 (step 90s -> hits 4-min segment!)
    jobs1 = []
    for m in metas:
        dur = int(m["dur"])
        for off in (540, 450, 360, 270, 180, 90):
            t = max(60, dur - off)
            jobs1.append((m["week_end"], m["mp4"], t, "p1", "960:540"))
    with ThreadPoolExecutor(max_workers=28) as ex:
        f1 = [f for f in ex.map(grab, jobs1) if f]
    ocr1 = ocr_batch(sorted(f1))
    print(f"[PASS1] grabbed={len(f1)}/{len(jobs1)} OCR={len(ocr1)} t={time.time()-t0:.1f}s", flush=True)

    meta_by_dt = {m["week_end"]: m for m in metas}
    table_ts, seg_ts = {}, {}
    for fp, items in ocr1.items():
        bn = os.path.basename(fp)
        dt, _, ts_s = bn.split("_")
        ts = int(ts_s.split(".")[0])
        if is_table(items):
            table_ts.setdefault(dt, []).append(ts)
        elif is_seg(items):
            seg_ts.setdefault(dt, []).append(ts)
    print(f"[PASS1 HITS] direct_table={len(table_ts)} seg_only={len(set(seg_ts)-set(table_ts))}", flush=True)

    # Pass 2: Fine localize around seg_ts (or full window dur-520..dur-100 every 25s for misses)
    jobs2 = []
    for dt, m in meta_by_dt.items():
        dur = int(m["dur"])
        if dt in table_ts:
            # Also grab +8s & +16s for possible page 2 (2023-2024 5-row split!) + full 1080p of hit
            t_hit = min(table_ts[dt])
            for dt_off in (-8, 0, 8, 16, 24):
                tt = max(30, min(dur - 5, t_hit + dt_off))
                jobs2.append((dt, m["mp4"], tt, "hd", None))
        elif dt in seg_ts:
            lo = max(60, min(seg_ts[dt]) - 140)
            hi = min(dur - 20, max(seg_ts[dt]) + 60)
            for tt in range(lo, hi + 1, 14):
                jobs2.append((dt, m["mp4"], tt, "p2", "960:540"))
        else:
            for tt in range(max(60, dur - 540), dur - 60, 22):
                jobs2.append((dt, m["mp4"], tt, "p2", "960:540"))

    with ThreadPoolExecutor(max_workers=28) as ex:
        f2 = [f for f in ex.map(grab, jobs2) if f]
    ocr2 = ocr_batch(sorted(f2))
    print(f"[PASS2] grabbed={len(f2)}/{len(jobs2)} OCR={len(ocr2)} t={time.time()-t0:.1f}s", flush=True)

    # Pass 3: Grab crisp 1920x1080 HD frames (+8s/+16s for page 2) for newly discovered tables in Pass 2!
    all_ocr = {**ocr1, **ocr2}
    new_hits = {}
    for fp, items in ocr2.items():
        bn = os.path.basename(fp)
        dt, tag, ts_s = bn.split("_")
        if tag == "p2" and is_table(items):
            new_hits.setdefault(dt, []).append(int(ts_s.split(".")[0]))
    jobs3 = []
    for dt, tlist in new_hits.items():
        m = meta_by_dt[dt]
        dur = int(m["dur"])
        t0_h = min(tlist)
        for off in (-6, 0, 8, 16, 24):
            tt = max(30, min(dur - 5, t0_h + off))
            jobs3.append((dt, m["mp4"], tt, "hd", None))
    if jobs3:
        with ThreadPoolExecutor(max_workers=28) as ex:
            f3 = [f for f in ex.map(grab, jobs3) if f]
        ocr3 = ocr_batch(sorted(f3))
        all_ocr.update(ocr3)
        print(f"[PASS3 HD] grabbed={len(f3)}/{len(jobs3)} t={time.time()-t0:.1f}s", flush=True)

    # Save ONLY table frames per week_end
    out = {}
    for fp, items in sorted(all_ocr.items()):
        if not is_table(items):
            continue
        bn = os.path.basename(fp)
        dt, tag, ts_s = bn.split("_")
        ts = int(ts_s.split(".")[0])
        out.setdefault(dt, []).append({"file": bn, "tag": tag, "ts": ts, "items": items})

    json.dump({"metas": {k: {x: v[x] for x in ("iso", "week_start", "week_end", "n_days", "gid", "title", "dur")} for k, v in meta_by_dt.items()}, "tables": out}, open(OUT_JSON, "w"), ensure_ascii=False)
    by_yr = {}
    for dt in out:
        by_yr[dt[:4]] = by_yr.get(dt[:4], 0) + 1
    print(f"[DONE] Found table weeks: {len(out)}/{len(metas)} | by_year={by_yr} | elapsed={time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
