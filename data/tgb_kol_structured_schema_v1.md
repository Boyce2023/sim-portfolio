# 淘股吧游资「消息 + 观点/态度 + 条件 + 精确时间戳」V1 可回测架构设计

## 一、采集层实查结论（已落地并验证，零积分消耗、无头零打扰）
1. **主帖图片（`tgb_headless_helper.py` + `tgb_media_ocr.py`）**：
   - `#first` / `.p_coten` 下 `<img>` 的 `src` 多为懒加载占位符 `placeHolder.png`，真实高清图在 `original` / `data-original`（`image.tgb.cn`）。
   - 已建 `sim-portfolio/data/cold_data/tgb_media/{image_manifest.jsonl, images/YYYY-MM/, ocr_raw/YYYY-MM.jsonl}`，复用知识星球同款 Apple Vision M5 二进制 `ocr_vision`（带 `Referer: https://www.tgb.cn/`），按 URL 去重断点续跑。
2. **评论区「只看楼主」（免费官方通道，严禁点付费按钮）**：
   - 实查 `/a/{pid}` 的 `lookUser()`：`freeLook=false`，点击会扣 1 积分。
   - 已找到并实测 **100% 免费官方同源通道**：`GET /user/blog/moreReplyMod?userID={uid}&pageNo=1`（按 `.blogReply-left` 拿到精确到分钟的 `.blogReply-date`、所属主帖 `pid` 和回复 `rid`）；对被截断/长回复/含图回复再温和拉取 `/a/{pid}/{rid}`，从 `#gioMsg_R_{rid}` 的 `subject` 属性和相邻节点拿完整未截断文字与评论内 `<img>` URL。
   - **增量刷新规则**：近 2 至 3 天热帖每次必查 `moreReplyMod` 补抓新增 `rid`（按 `rid` 增量合并），不因主帖已缓存而跳过新评论；历史 1,443 帖同样可通过 `moreReplyMod` 翻页免费补齐评论与精确时间戳（2 并发 + 600ms + 遇验证码立即退出码 3 停止）。

## 二、两层存储分离（原始原子片段 vs 可回测结构化观点）

### Layer 1：不可变原始原子片段 `data/tgb_kol_atomic_fragments.parquet`
每篇主帖拆成独立带精确时间戳的原子行，彻底杜绝盘中马后炮混入盘前信号：
- `fragment_id`（`{pid}:main` / `{pid}:img:{idx}` / `{pid}:cm:{rid}` / `{pid}:cm_img:{rid}:{idx}`）
- `pid`, `uid`, `kol`, `tier`, `source_type`（`main_text|main_img_ocr|author_comment|comment_img_ocr`）
- `pub_dt`（精确到分钟 CST，`YYYY-MM-DD HH:MM`）
- `session_bucket`（`premarket` `<09:15` / `auction` `09:15..09:24` / `intraday` `09:25..14:59` / `postclose` `>=15:00`）
- `target_trade_date`（交易日 `<09:25` 归当日；`>=09:25` 归下一交易日）
- `tradable_at_open`（bool：`intraday` 评论强制 `False`，回测开盘买点绝不混入盘中评论）
- `raw_text`, `content_sha1`, `fetched_at`

### Layer 2A：个股结构化观点 `data/tgb_kol_structured_views.parquet`
按 `(pid, pub_dt_cutoff)` 调用 `claude-headless`（`gemini-4-hydrogen-medium`，禁 low 档），仅喂给模型 `<= prev_close_date(pub_dt)` 的 PIT（点时点）连板/炸板/热门首板梯队（含 `code6, name, sw2, sw3, primary_theme, kpl_plate, streak, is_yizi, reopen_cnt, turn_pct, amt_yi`；如 12.08 三板仅 3 只，含 `sw3=冰洗` 长虹美菱、`sw2=装修建材` 华立股份、`sw2=消费电子` 捷荣技术）：
- 归属与审计：`pid`, `fragment_id`, `uid`, `kol`, `tier`, `pub_dt`, `session_bucket`, `target_trade_date`, `tradable_at_open`, `as_of_ladder_date`, `model_id`, `prompt_version`
- 标的识别：`code6`（不确定填 `unmatched` 不瞎猜）, `stock_name`, `match_source`（`exact|ocr|comment|alias_llm`）, `alias_phrase`, `match_reason`
- 态度与状态：`stance`（`bullish_buy|conditional_watch|neutral_anchor|bearish_avoid|sold_exit`）, `conviction`（`core|probe|watch`）, `delta_type`（`initial|add|confirm|cancel|take_profit`，用于作者盘前/盘中评论推翻或更新主帖观点时按 `max(pub_dt <= 09:24)` 取终态）
- 机械化条件：`trigger_condition`（`strong_to_strong|weak_to_strong|dip_support|none`）, `trigger_polarity`（`open_up_strong|open_flat_red|open_deep_dip|intraday_breakout|volume_expand|any`）, `price_level_num`（可选具体价位如 `16.40`）, `evidence_quote`

### Layer 2B：大盘情绪与板块主线观点 `data/tgb_kol_market_theme_views.parquet`
- `market_view`：`regime_call`（`ice_defense|diverge_fade|chop|repair_attack`）, `vol_condition_raw`, `vol_threshold_t`（如 `1.4`/`1.6` 万亿数值化方便回测）, `pub_dt`, `target_trade_date`
- `theme_views`：`theme_name`, `theme_stance`（`attack_mainline|defense_transition|accel_fade`）, `pub_dt`, `target_trade_date`
- `unresolved_aliases`（单独记录未匹配外号及暗示板数/题材，便于衡量还原命中率与扩充梯队上下文）

## 三、批量历史回测与验收门禁
- 缓存键：`(pid, content_sha1, prompt_version)` 写入增量 `tgb_kol_structured_views_cache.jsonl`，断电/重跑零重复消耗；6 至 8 并发 Hydrogen Medium 跑完 1,200 篇存量核心帖预计 8 至 12 分钟。
- 回归硬门禁（批量开跑前必过）：① 12.08 三板「洗衣机/搞装修/消费电子」3/3 命中 `000521/603038/002855`；② 12.09 翔宇研股 `002268 电科网安` 标为 `sold_exit`（绝不入共振）；③ 12.09 玫瑰抓龙头 `12-10 08:23` 晨帖评论精确归入 `premarket`。
