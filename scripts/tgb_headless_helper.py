#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Taoguba headless JS extractors (serial polite rate-limit, immediate block stop, zero burst)."""
from __future__ import annotations

JS_FETCH_TOPICS = """async ([items, minDate]) => {
  const out = []; let blocked = ''; let reqs = 0;
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const jitter = (lo, hi) => sleep(lo + Math.floor(Math.random() * (hi - lo)));
  const isBlk = (st, u, h) => st === 401 || st === 403 || st === 429 || (u && (u.includes('generalUserCertPage') || u.includes('userAccessBlockError') || u.includes('/login'))) || h.includes('AliyunCaptcha') || h.includes('userAccessBlockError') || h.includes('访问过于频繁');
  for (let i = 0; i < items.length; i++) {
    const [uid, kol, tier] = items[i];
    try {
      reqs++; const resp = await fetch('https://www.tgb.cn/user/blog/moreTopic?userID=' + uid + '&pageNo=1', {credentials:'include', headers:{'X-Requested-With':'XMLHttpRequest'}});
      const h = await resp.text();
      if (isBlk(resp.status, resp.url, h)) { blocked = resp.status >= 400 ? ('HTTP_' + resp.status + ':' + (resp.url || '')) : (resp.url || 'AliyunCaptcha'); break; }
      const doc = new DOMParser().parseFromString(h, 'text/html');
      for (const a of doc.querySelectorAll('a[href*="/a/"]')) {
        const m = (a.getAttribute('href')||'').match(/\\/a\\/([A-Za-z0-9]+)/);
        const tr = a.closest('tr');
        if (!m || !tr) continue;
        const tds = Array.from(tr.querySelectorAll('td')).map(t=>t.innerText.trim());
        const d = tds.slice().reverse().find(x=>/^202[0-9]-[0-9]{2}-[0-9]{2}/.test(x)) || '';
        if (d && d.slice(0,10) >= minDate) out.push({uid, kol, tier, pid: m[1], title: a.innerText.trim(), pub_date: d.slice(0,10)});
      }
    } catch (e) {}
    if (i + 1 < items.length) await jitter(1500, 2600);
  }
  return {posts: out, blocked, reqs};
}"""

JS_FETCH_BODIES = """async (pids) => {
  const res = {};
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const jitter = (lo, hi) => sleep(lo + Math.floor(Math.random() * (hi - lo)));
  const goodImg = u => u && /^https?:\\/\\//.test(u) && u.includes('image.tgb.cn') && !/(placeHolder|\\/face\\/|user_icon|_60wh|_80wh|_40wh|avatar|VIP\\.png)/i.test(u);
  const isBlk = (st, u, h, hasEl) => st === 401 || st === 403 || st === 429 || (u && (u.includes('generalUserCertPage') || u.includes('userAccessBlockError') || u.includes('/login'))) || (!hasEl && (h.includes('AliyunCaptcha') || h.includes('userAccessBlockError') || h.includes('访问过于频繁')));
  for (let i = 0; i < pids.length; i++) {
    const pid = pids[i];
    try {
      const resp = await fetch('https://www.tgb.cn/a/' + pid, {credentials:'include'});
      const h = await resp.text();
      const doc = new DOMParser().parseFromString(h, 'text/html');
      const el = doc.querySelector('#first') || doc.querySelector('.p_coten');
      if (isBlk(resp.status, resp.url, h, !!el)) { res.__CAPTCHA__ = resp.status >= 400 ? ('HTTP_' + resp.status) : (resp.url || 'AliyunCaptcha'); break; }
      const m = h.match(/202[0-9]-[0-9]{2}-[0-9]{2}\\s+[0-9]{2}:[0-9]{2}/);
      const imgs = []; const seen = new Set();
      if (el) {
        for (const im of el.querySelectorAll('img')) {
          const u = (im.getAttribute('original') || im.getAttribute('data-original') || im.getAttribute('data-src') || im.getAttribute('src') || '').trim();
          if (goodImg(u) && !seen.has(u)) { seen.add(u); imgs.push(u); }
        }
      }
      res[pid] = {pub_dt: m ? m[0] : '', btxt: el ? el.innerText.replace(/\\s+/g,' ').trim() : '', image_urls: imgs, has_el: !!el};
    } catch (e) {}
    if (i + 1 < pids.length) await jitter(1600, 2600);
  }
  return res;
}"""

JS_FETCH_AUTHOR_REPLIES = """async ([uids, minDate, validPids]) => {
  const pidSet = new Set(validPids); const out = [];
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const jitter = (lo, hi) => sleep(lo + Math.floor(Math.random() * (hi - lo)));
  const goodImg = u => u && /^https?:\\/\\//.test(u) && u.includes('image.tgb.cn') && !/(placeHolder|\\/face\\/|user_icon|_60wh|_80wh|_40wh|avatar|VIP\\.png)/i.test(u);
  const isBlk = (st, u, h) => st === 401 || st === 403 || st === 429 || (u && (u.includes('generalUserCertPage') || u.includes('userAccessBlockError') || u.includes('/login'))) || h.includes('AliyunCaptcha') || h.includes('userAccessBlockError') || h.includes('访问过于频繁');
  for (let i = 0; i < uids.length; i++) {
    const uid = uids[i];
    try {
      const resp = await fetch('https://www.tgb.cn/user/blog/moreReplyMod?userID=' + uid + '&pageNo=1', {credentials:'include', headers:{'X-Requested-With':'XMLHttpRequest'}});
      const h = await resp.text();
      if (isBlk(resp.status, resp.url, h)) { out.push({__CAPTCHA__: resp.status >= 400 ? ('HTTP_' + resp.status) : (resp.url || 'AliyunCaptcha')}); break; }
      const doc = new DOMParser().parseFromString(h, 'text/html');
      for (const box of doc.querySelectorAll('.blogReply-left')) {
        const dt = (box.querySelector('.blogReply-date')?.innerText || '').trim();
        if (!dt || dt.slice(0, 10) < minDate) continue;
        const fa = box.querySelector('.blogReply-from a[href*="/a/"]');
        const sa = box.querySelector('.blogReply-subinfo');
        const pm = (fa?.getAttribute('href') || '').match(/\\/a\\/([A-Za-z0-9]+)/);
        const rm = (sa?.getAttribute('href') || '').match(/\\/a\\/[A-Za-z0-9]+\\/([0-9]+)/);
        if (!pm || !rm || !pidSet.has(pm[1])) continue;
        const txt = (sa?.innerText || '').replace(/\\s+/g, ' ').trim();
        const imgs = Array.from(box.querySelectorAll('.blogReply-top img')).map(im => (im.getAttribute('original')||im.getAttribute('data-original')||im.getAttribute('src')||'').trim()).filter(goodImg);
        const needFull = txt.includes('(100)') || txt.length >= 75 || txt.includes('[图片]') || imgs.length > 0;
        out.push({uid, pid: pm[1], rid: rm[1], pub_dt: dt, text: txt, image_urls: imgs, need_full: needFull});
      }
    } catch (e) {}
    if (i + 1 < uids.length) await jitter(1200, 2000);
  }
  return out;
}"""

JS_FETCH_REPLY_DETAILS = """async (pairs) => {
  const res = {};
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const jitter = (lo, hi) => sleep(lo + Math.floor(Math.random() * (hi - lo)));
  const goodImg = u => u && /^https?:\\/\\//.test(u) && u.includes('image.tgb.cn') && !/(placeHolder|\\/face\\/|user_icon|_60wh|_80wh|_40wh|avatar|VIP\\.png)/i.test(u);
  const isBlk = (st, u, h) => st === 401 || st === 403 || st === 429 || (u && (u.includes('generalUserCertPage') || u.includes('userAccessBlockError') || u.includes('/login'))) || h.includes('AliyunCaptcha') || h.includes('userAccessBlockError') || h.includes('访问过于频繁');
  for (let i = 0; i < pairs.length; i++) {
    const [pid, rid] = pairs[i];
    try {
      const resp = await fetch('https://www.tgb.cn/a/' + pid + '/' + rid, {credentials:'include'});
      const h = await resp.text();
      if (isBlk(resp.status, resp.url, h)) { res.__CAPTCHA__ = resp.status >= 400 ? ('HTTP_' + resp.status) : (resp.url || 'AliyunCaptcha'); break; }
      const doc = new DOMParser().parseFromString(h, 'text/html');
      const g = doc.querySelector('#gioMsg_R_' + rid);
      const imgs = []; const seen = new Set(); let txt = '';
      if (g) {
        const subj = g.getAttribute('subject') || '';
        const frag = new DOMParser().parseFromString('<div>' + subj + '</div>', 'text/html');
        txt = (frag.body.innerText || '').replace(/\\s+/g, ' ').trim();
        for (const im of frag.querySelectorAll('img')) {
          const u = (im.getAttribute('original') || im.getAttribute('data-original') || im.getAttribute('src') || '').trim();
          if (goodImg(u) && !seen.has(u)) { seen.add(u); imgs.push(u); }
        }
        const sib = g.nextElementSibling;
        if (sib) {
          for (const im of sib.querySelectorAll('img')) {
            const u = (im.getAttribute('original') || im.getAttribute('data-original') || im.getAttribute('src') || '').trim();
            if (goodImg(u) && !seen.has(u)) { seen.add(u); imgs.push(u); }
          }
        }
      }
      res[rid] = {text: txt, image_urls: imgs};
    } catch (e) {}
    if (i + 1 < pairs.length) await jitter(1500, 2400);
  }
  return res;
}"""
