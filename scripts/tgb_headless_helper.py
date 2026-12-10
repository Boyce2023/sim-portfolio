#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Taoguba headless JS extractors: post body + lazy images + free author replies (moreReplyMod)."""
from __future__ import annotations

JS_FETCH_TOPICS = """async ([items, minDate]) => {
  const out = []; let idx = 0;
  async function w() {
    while (idx < items.length) {
      const [uid, kol, tier] = items[idx++];
      try {
        const h = await fetch('https://www.tgb.cn/user/blog/moreTopic?userID=' + uid + '&pageNo=1', {credentials:'include'}).then(r=>r.text());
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
    }
  }
  await Promise.all(Array.from({length: 6}, () => w()));
  return out;
}"""

JS_FETCH_BODIES = """async (pids) => {
  const res = {}; let idx = 0; let blocked = false;
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const goodImg = u => u && /^https?:\\/\\//.test(u) && u.includes('image.tgb.cn') && !/(placeHolder|\\/face\\/|user_icon|_60wh|_80wh|_40wh|avatar|VIP\\.png)/i.test(u);
  async function w() {
    while (idx < pids.length && !blocked) {
      const pid = pids[idx++];
      try {
        const resp = await fetch('https://www.tgb.cn/a/' + pid, {credentials:'include'});
        const h = await resp.text();
        const doc = new DOMParser().parseFromString(h, 'text/html');
        const el = doc.querySelector('#first') || doc.querySelector('.p_coten');
        if ((resp.url && resp.url.includes('generalUserCertPage')) || (!el && h.includes('AliyunCaptcha'))) {
          blocked = true; res.__CAPTCHA__ = resp.url || 'AliyunCaptcha'; break;
        }
        const m = h.match(/202[0-9]-[0-9]{2}-[0-9]{2}\\s+[0-9]{2}:[0-9]{2}/);
        const imgs = []; const seen = new Set();
        if (el) {
          for (const im of el.querySelectorAll('img')) {
            const u = (im.getAttribute('original') || im.getAttribute('data-original') || im.getAttribute('data-src') || im.getAttribute('src') || '').trim();
            if (goodImg(u) && !seen.has(u)) { seen.add(u); imgs.push(u); }
          }
        }
        res[pid] = {pub_dt: m ? m[0] : '', btxt: el ? el.innerText.replace(/\\s+/g,' ').trim() : '', image_urls: imgs};
      } catch (e) {}
      await sleep(600);
    }
  }
  await Promise.all(Array.from({length: 2}, () => w()));
  return res;
}"""

JS_FETCH_AUTHOR_REPLIES = """async ([uids, minDate, validPids]) => {
  const pidSet = new Set(validPids); const out = []; let idx = 0; let blocked = false;
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const goodImg = u => u && /^https?:\\/\\//.test(u) && u.includes('image.tgb.cn') && !/(placeHolder|\\/face\\/|user_icon|_60wh|_80wh|_40wh|avatar|VIP\\.png)/i.test(u);
  async function w() {
    while (idx < uids.length && !blocked) {
      const uid = uids[idx++];
      try {
        const resp = await fetch('https://www.tgb.cn/user/blog/moreReplyMod?userID=' + uid + '&pageNo=1', {credentials:'include'});
        const h = await resp.text();
        if (resp.url && resp.url.includes('generalUserCertPage')) { blocked = true; out.push({__CAPTCHA__: resp.url}); break; }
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
          const imgs = Array.from(box.querySelectorAll('.blogReply-top img')).map(i => (i.getAttribute('original')||i.getAttribute('data-original')||i.getAttribute('src')||'').trim()).filter(goodImg);
          const needFull = txt.includes('(100)') || txt.length >= 75 || txt.includes('[图片]') || imgs.length > 0;
          out.push({uid, pid: pm[1], rid: rm[1], pub_dt: dt, text: txt, image_urls: imgs, need_full: needFull});
        }
      } catch (e) {}
      await sleep(350);
    }
  }
  await Promise.all(Array.from({length: 2}, () => w()));
  return out;
}"""

JS_FETCH_REPLY_DETAILS = """async (pairs) => {
  const res = {}; let idx = 0; let blocked = false;
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const goodImg = u => u && /^https?:\\/\\//.test(u) && u.includes('image.tgb.cn') && !/(placeHolder|\\/face\\/|user_icon|_60wh|_80wh|_40wh|avatar|VIP\\.png)/i.test(u);
  async function w() {
    while (idx < pairs.length && !blocked) {
      const [pid, rid] = pairs[idx++];
      try {
        const resp = await fetch('https://www.tgb.cn/a/' + pid + '/' + rid, {credentials:'include'});
        const h = await resp.text();
        if (resp.url && resp.url.includes('generalUserCertPage')) { blocked = true; res.__CAPTCHA__ = resp.url; break; }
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
      await sleep(600);
    }
  }
  await Promise.all(Array.from({length: 2}, () => w()));
  return res;
}"""
