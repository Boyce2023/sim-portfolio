#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Taoguba anonymous incognito DOM extractors (public /blog/{uid} and /a/{pid} only; zero login, zero CDP)."""
from __future__ import annotations

# Pure DOM extractor run AFTER real page.goto('https://www.tgb.cn/blog/{uid}') in anonymous incognito context.
JS_EXTRACT_BLOG_POSTS = r"""([uid, kol, tier, minDate]) => {
  const out = [];
  const seen = new Set();
  for (const a of document.querySelectorAll('a[href*="/a/"]')) {
    const href = a.getAttribute('href') || '';
    const m = href.match(/\/a\/([A-Za-z0-9]+)/);
    if (!m || seen.has(m[1])) continue;
    const title = (a.innerText || '').replace(/\s+/g, ' ').trim();
    if (!title) continue;
    let p = a.parentElement;
    let pubDate = '';
    for (let k = 0; k < 6 && p; k++) {
      const t = (p.innerText || '').replace(/\s+/g, ' ').trim();
      if (t.length <= 480) {
        const dm = t.match(/(202[0-9]-[0-9]{2}-[0-9]{2})/);
        if (dm) { pubDate = dm[1]; break; }
      }
      p = p.parentElement;
    }
    seen.add(m[1]);
    if (pubDate && pubDate >= minDate) {
      out.push({uid: String(uid), kol, tier, pid: m[1], title, pub_date: pubDate});
    }
  }
  const h = document.documentElement.innerHTML || '';
  return {posts: out, total_links: seen.size, html_head: h.slice(0, 2500)};
}"""

# Pure DOM extractor run AFTER real page.goto('https://www.tgb.cn/a/{pid}') in anonymous incognito context.
# Extracts full untruncated post body, all valid image.tgb.cn URLs, and on-page author replies (0 extra requests).
JS_EXTRACT_POST_AND_AUTHOR_REPLIES = r"""(authorUid) => {
  const el = document.querySelector('#first') || document.querySelector('.p_coten');
  const goodImg = u => u && /^https?:\/\//.test(u) && u.includes('image.tgb.cn') && !/(placeHolder|\/face\/|user_icon|_60wh|_80wh|_40wh|avatar|VIP\.png)/i.test(u);
  const imgs = [];
  const seenImg = new Set();
  if (el) {
    for (const im of el.querySelectorAll('img')) {
      const u = (im.getAttribute('original') || im.getAttribute('data-original') || im.getAttribute('data-src') || im.getAttribute('src') || '').trim();
      if (goodImg(u) && !seenImg.has(u)) { seenImg.add(u); imgs.push(u); }
    }
  }
  const h = document.documentElement.innerHTML || '';
  const pm = h.match(/202[0-9]-[0-9]{2}-[0-9]{2}\s+[0-9]{2}:[0-9]{2}/);
  const btxt = el ? el.innerText.replace(/\s+/g, ' ').trim() : '';
  const bodyHtml = el ? el.innerHTML : '';
  const authorComments = [];
  const uidStr = String(authorUid || '').trim();
  if (uidStr) {
    for (const g of document.querySelectorAll('[id^="gioMsg_R_"]')) {
      const rid = (g.id || '').replace('gioMsg_R_', '');
      if (!rid) continue;
      let box = g.parentElement;
      for (let k = 0; k < 6 && box && box.parentElement; k++) {
        if (box.parentElement.querySelectorAll('[id^="gioMsg_R_"]').length > 1) break;
        box = box.parentElement;
      }
      if (!box || box.querySelectorAll('[id^="gioMsg_R_"]').length !== 1) continue;
      const userA = box.querySelector('.comment-user-meta-row a.user-name[href*="/blog/"]') || box.querySelector('a.user-name[href*="/blog/"]');
      const uHref = userA ? (userA.getAttribute('href') || '').trim() : '';
      const authorLink = !!uHref && (uHref.endsWith('/blog/' + uidStr) || uHref.includes('/blog/' + uidStr + '?'));
      if (!authorLink) continue;
      const subj = g.getAttribute('subject') || '';
      const frag = new DOMParser().parseFromString('<div>' + subj + '</div>', 'text/html');
      const txt = (frag.body.innerText || '').replace(/\s+/g, ' ').trim();
      const cImgs = [];
      const cSeen = new Set();
      for (const im of frag.querySelectorAll('img')) {
        const u = (im.getAttribute('original') || im.getAttribute('data-original') || im.getAttribute('src') || '').trim();
        if (goodImg(u) && !cSeen.has(u)) { cSeen.add(u); cImgs.push(u); }
      }
      const dm = (box.innerText || '').match(/202[0-9]-[0-9]{2}-[0-9]{2}\s+[0-9]{2}:[0-9]{2}/);
      if (txt || cImgs.length) {
        authorComments.push({rid, pub_dt: dm ? dm[0] : '', text: txt, image_urls: cImgs});
      }
    }
  }
  return {has_el: !!el, pub_dt: pm ? pm[0] : '', btxt, body_html: bodyHtml, image_urls: imgs, author_comments: authorComments, html_head: h.slice(0, 2500)};
}"""
