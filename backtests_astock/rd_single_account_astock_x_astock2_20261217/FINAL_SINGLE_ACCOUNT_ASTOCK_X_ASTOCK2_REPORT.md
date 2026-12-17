# 单账户 S6.1 短线与 astock2 长线共存全场景回测与实操协议

> `总结论：单账户绝不能把 RD076_TrackPool 这类 10 到 15 天见顶的慢轨道篮子当成 1 到 2 天过夜零钱桶（120bps 下即便用最优智能让位 M4 也只剩 34,646x，远输纯短线躺现金 M0 的 271,806x）；只有 RD068_L54 严选与 Core30_2611+ 这类高漂移策略才配在同账户里过夜，M4 可把 2 年总收益再拔高到 299,846x 至 431,162x。但只要账户里已经真实持有 astock2 仓位，必须立刻淘汰现行 09:26 盲切 M2 并切到 M4 智能分层让位：120bps 下 M4 相比 M2 把 RD076_TrackPool 净值翻倍（17,052x 升至 34,646x，回撤压低至 -19.97%），把 RD068_L54_Combo 2 年净值提升 +82.2%，5 年常驻对照组净值提升 +296.2%（4.60e8x 升至 1.82e9x）。`

## 一、全场景核心裁决总览（120bps 口径优先，80bps 对照见第六节）

1. **短线与长线同槽第一原则（分清两类 `astock2` 形态）**：`RD076_TrackPool` 需要 8 到 13 个交易日才能走完主升浪，而 `S6.1` 空仓窗口平均只有 1.94 天（56.4% 仅 1 天）。强行拿 `RD076_TrackPool` 填 1 天缝隙，共成交 93 至 106 笔，双边换仓滑点加手续费（约 150 至 163 bps）配合震荡损耗，把长线脚连乘打成 `0.088x 至 0.129x`，直接拖垮短线主账户 87% 以上复利。反过来，`RD068_L54_Strict`（2 年仅在强趋势日介入 4 笔，全账户 `299,846x`）、`RD068_L53_Strict`（`307,601x`）、`RD068_L54_Combo`（高漂移个股，长线脚正贡献 `1.066x`，全账户 `296,943x`）与 `Core30_MA5_2611`（`431,162x`）都能超越 `M0`（`271,806x`）。
2. **现役代码 4 处高危缺口**：今日 `T+0` 买入 `can_use=0` 与盘中跌停防错卖在 `QMT` 内核已经安全；但收盘脚本 `s45_eod_closeout.py` 不会自动写入 `manual_astock2_park` 停泊计划，导致次日早盘报红警或误套用短线卖点；`v231_auto_signal_json_emitter.py` 的 `yield_on_any_buy` 开关目前对包括 `s_1to2` 周一弱单、`s_fangong` 在内的全部策略无条件让路，且不懂区分 `astock2` 昨日涨停强势股；`duli_4b_tail_scanner.py` 见到持仓就一刀切锁死，堵死了场景 4 的 `14:54:50` 温和换仓。

***

## 二、场景 1：09:25 早盘直买策略打断 `astock2` 逐条裁决（120bps）

采用同持仓窗对等对比（扣除 `V25.3` 急卖 `29.12bps` 加延迟买 `13.5bps`，共 `42.62bps` 换仓损耗）叠加联合账户留一法 `ablation（消融）` 验证。实测显示：**是否应该打断，高度取决于短线策略本身赔率；对 `astock2` 不可以搞「前 2 天无差别保护」，只允许保护「昨日涨停股（`PrevZT`）」。**

| 策略 ID | 2Y 碰撞数 (`TrackPool`) | 短线 120bps 均收 | 对等 `TrackPool` 均收 | `V25.3` 净边际 | 换仓胜率 | 联合留一升幅 (`Track` / `L54`) | 5Y `RD068_L54` 对照 (`N`) | 场景 1 唯一裁决 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `s_3to4` | `11*` | `+32.45%` | `+0.42%` | **`+31.60%`** | `90.9%` | `+160.0% / +175.1%` | `+10.27%` (`16`) | **无条件白名单（强制打断）** |
| `s_2to3` | `13*` | `+16.08%` | `+1.62%` | **`+14.03%`** | `69.2%` | `+295.9% / +64.0%` | `+5.28%` (`44`) | **白名单（强制打断）** |
| `s_4to5` | `20` | `+13.94%` | `+1.41%` | **`+12.10%`** | `75.0%` | `+17.3% / +169.5%` | `+7.43%` (`20`) | **白名单（强制打断）** |
| `s_5ban`（2607+） | `14*` | `+11.35%` | `-0.42%` | **`+11.34%`** | `92.9%` | `+117.0% / -4.4%` | 暂态禁跑 5 年 | **白名单（高胜率，仅非 `PrevZT` 打断）** |
| `s_duli_kayidong`（2610+） | `3*` | `+10.22%` | `-0.91%` | **`+10.70%`** | `100.0%` | 样本 3 笔 | 暂态禁跑 5 年 | **白名单（样本 `N=3*` 需盯实盘）** |
| `s_high` | `10*` | `+10.11%` | `+1.24%` | **`+8.44%`** | `80.0%` | `+102.8% / +73.7%` | `+7.09%` (`11*`) | **白名单（强制打断）** |
| `s_abn12` | `40` | `+7.87%` | `+1.86%` | **`+5.59%`** | `62.5%` | `+79.7% / +49.0%` | `+3.80%` (`26`) | **白名单（5Y 对等亦正边际）** |
| `s_20cm_l4_v11` | `60` | `+4.42%` | `+1.35%` | **`+2.64%`** | `55.0%` | `+339.2% / +178.2%` | `+1.15%` (`81`) | **白名单（打断远优于死扛慢仓）** |
| `s_20cm_l2_inst` | `89` | `+2.45%` | `+0.90%` | `+1.13%` | `46.1%` | `+843.6% / +34.1%` | `-2.20%` (`77`) | **条件白名单（仅非 `PrevZT` 打断 `TrackPool`；持强 `L54` 可慎用）** |
| `s_20cm_l1_lowopen` | `30` | `+2.43%` | `+1.62%` | `+0.39%` | `40.0%` | 组合正串联 (`-13.9%` 踢出) | `+1.30%` (`25`) | **保留白名单补位（`PrevZT` 除外）** |
| `s_1to2`（周一早盘） | `6*` | `+3.20%` | `+2.62%` | **`+0.15%`** | `50.0%` | **`-51.7% / -23.5%`** | `+1.48%` (`9*`) | **黑名单（严禁打断 `astock2`，踢出净值升 `+15.9%`）** |
| `s_fangong` | `3*` | `+3.52%` | `+4.18%` | **`-1.08%`** | `33.3%` | **`-3.8% / -15.1%`** | `+1.10%` (`12*`) | **黑名单（严禁打断 `astock2`）** |
| `s_duli_20cm`（2607+副仓） | `7*` | `-0.48%` | `-1.23%` | `+0.33%` | `42.9%` | 属 2 号副仓 (`<=10%`) | 暂态禁跑 5 年 | **黑名单（不占主账户槽位，且亏损负边际）** |

*注：带 `*` 号标注 `N<15` 小样本，不做精细参数外推。*

### `astock2` 状态分层消融：为什么只保 `PrevZT`，绝不保「第 1 至 2 天平盘仓」

在全部 2 年与 5 年联合回测中，如果按照直觉把「持有第 1 到 2 天且未跌超 `-1%` 的非涨停仓（`Strong_Fresh`）」也锁定不让打断，`M4` 会错过大量短线高赔率机会：`RD076_TrackPool` 联合净值从 **`34,646x` 暴跌 `-78.5%` 到 `7,464x`**（回撤从 `-19.97%` 恶化到 `-33.96%`），`RD068_L54_Combo` 净值从 **`296,943x` 跌 `-26.3%` 到 `218,796x`**。反过来，只保护 **「昨日实际封死涨停的 `astock2`（`PrevZT`）」** 时：5 年常驻 `RD068_L54_Combo` 净值从 `1.422e9x` 跃升至 **`1.821e9x`（`+28.1%`）**，`RD076_TrackPool` 亦稳定贡献最高收益。

***

## 三、场景 2：`BREAKOUT` 突破单（`s_3to4`/`s_high`/`s_1to2`）盘中碰撞裁决

**核心结论：三条 `BREAKOUT` 策略全部必须打断 `astock2`，但绝不能在 09:26 盲卖！统一启用 `V25.3` 条件联动（`SELL_LINKED_BO_WARN_PCT = 1.0` 且高于开盘 `+0.3%` 再 `bid2` 急卖），其中 `s_1to2` 在 5 年常驻对照组上把盲卖亏损 `-3.48%` 翻正为 `+1.28%`（触线 `0.0%` 瞬发更达 `+1.90%` 且零白卖）。**

| 策略与形态 (`120bps`) | 样本 (`触发 / 未触发`) | 09:26 盲卖单次边际 | 联动 `<=1.0%` 单次边际 (白卖) | 联动 `<=0.5%` 单次边际 (白卖) | 触线 `0.0%` 单次边际 (白卖) | `5Y` `RD068_L54_Combo` 组合净值 (`盲卖 / 1.0% / 不打断`) | 最终处置 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ALL_BO` 全体联动** | 5Y `130` (`89/41`) | 见分项 | 见分项 (`51` 次碰撞 `2` 白卖) | 见分项 (`51` 次 `2` 白卖) | 见分项 (`49` 次 `0` 白卖) | `4.60e8x / 1.42e9x / 7.54e7x` | **全员条件联动（禁盲卖，亦禁不打断）** |
| **`s_3to4`** | 5Y `37` (`32/5`) | `+7.24%` | **`+7.80%`** (`1`) | `+7.80%` (`1`) | `+7.64%` (`0`) | `1.18e9x / 1.42e9x / 3.84e8x` | **必须条件联动（`<=1.0%`）** |
| **`s_high`** | 5Y `13*` (`9/4`) | `+2.49%` | `+2.66%` (`4`) | **`+4.30%`** (`2`) | `+4.14%` (`0`) | `1.32e9x / 1.42e9x / 8.13e8x` | **必须条件联动（`<=1.0%` 或 `0.5%`）** |
| **`s_1to2`** | 5Y `80` (`48/32`) | **`-3.48%`** | **`+1.28%`** (`5`) | `+1.26%` (`5`) | **`+1.90%`** (`0`) | `9.85e8x / 1.42e9x / 4.82e8x` | **必须条件联动（`0.0%` 瞬发更可拉升至 `1.48e9x`）** |

*2 年 `RD068_L54_Combo` 同口径印证：盲卖 `162,957x`（7 次碰撞全白卖 7 次）提升至 `1.0%` 条件联动 `267,475x`（`+64.1%`，15 次碰撞 0 白卖）；若改不打断则跌至 `118,826x`。2 年 `RD076_TrackPool` 上，`ALL_BO` 盲卖 `17,052x`（12 次全白卖）提升至联动 `22,654x`（21 次 0 白卖），不打断暴跌至 `7,730x`。*

***

## 四、场景 3 与场景 4：盘中卖出回笼与 14:55 `s_duli_4b` 冲突裁决

### 1. 场景 3（盘中 `10:30` / `13:45` / `14:30` 卖出后怎么接）

1. **大盘与盘中统计（2 年全样本 `N=49` 次盘中卖出）**：从卖出时点拿到当日 `14:55` 再买入 `RD076_TrackPool` 的相对价差均值为 **`-0.221%`**（其中 `10:30` `N=16` 为 `-0.25%`，`13:45` `N=20` 为 `-0.16%`，`14:30` `N=13` 为 `-0.27%`）。也就是说，**盘中一旦无 `s_duli_4b` 预备候选，真要买高胜率长线策略没必要硬等到尾盘。**
2. **锁定 `2026/10/01` 后 `s_duli_4b` 触发密度（总 `48` 个交易日）**：共有 **`21` 天（`43.8%`）** 在早盘宏观及昨日 4 连板预选池里有合规预备候选；到 `13:45` 仍未封死且低开 `<5%` 活着的占 **`12` 天（`25.0%`）**；最终在 `14:55` 成功触发 `s_duli_4b` 共 **`6` 天（`12.5%`）**，即**宏观预备日里高达 `28.6%` 触发、`13:45` 存活池里高达 `50.0%` 触发**（盘中卖出子集仅 `N=6*` 笔且仅 `2026/10/09` 当时存活，该子集 0 触发属小样本 `*`）。
3. **联合红绿灯门控实证（`2026/10/01` 至 `2026/12/14`，`120bps`）**：若早盘及盘中见活 `s_duli_4b` 预备池就按红绿灯暂守现金忍到 `14:54`（叠 `14:54` 换仓）：
   * `RD076_TrackPool`：`2.0944x`（`MDD -21.47%`, `s_duli_4b` 0 笔）提升至 **`2.5504x`（`+21.77%`, `MDD -16.04%`, 成功吃下 3 笔 `s_duli_4b`）**。
   * `RD076_LeaderStock`：`2.3832x`（`MDD -26.01%`）提升至 **`3.1280x`（`+31.25%`, `MDD -18.59%`, 3 笔 `s_duli_4b`）**。
   * `RD068_L54_Combo`：`2.7318x` 变为 `2.6757x`（`-2.05%`），因为 `L5.4` 自身单票弹性极大。

### 2. 场景 4（早盘空仓 + 在持昨日可卖 `astock2` + `14:55` 现 `s_duli_4b`）

在 `2026/10/01` 后区间实测 `14:54:50` 温和边卖 `astock2`（扣 `8.76bps` 尾盘卖滑点）边买 `s_duli_4b`（扣 `10.0bps` 尾盘买滑点）：
* `RD076_TrackPool` 组合净值从 `2.0944x` 升至 **`2.2989x`（`+9.76%`）**，最大回撤从 `-21.47%` 缩至 **`-16.04%`**；事件级 `N=5*` 笔全部可卖，单笔净超额均值 **`+9.81%`**（核心贡献：`002086 东方海洋` `+29.24%`、`002148 北纬科技` `+15.21%`、`601579 会稽山` `+6.60%`、`000521 长虹美菱` `+3.69%`、`002708 光洋股份` `-5.71%`）。
* `RD076_LeaderStock` 组合净值从 `2.3832x` 升至 **`2.6029x`（`+9.22%`）**，事件级 `N=5*` 均超额 **`+13.14%`**。
* 唯独 `RD068_L54_Combo` 事件级 `N=3*` 为 `-15.77%`（因 `2026/11/17` 卖掉的 `L5.4` 票后续走强 `+59.12%`，若 `L5.4` 已是主升浮盈股，尾盘人工裁决保留原票即可）。

***

## 五、场景 5：`T+0` 冻结边界与现役实盘代码防撞车核查

对 `v231_auto_signal_json_emitter.py`、`s45_eod_closeout.py`、`duli_4b_tail_scanner.py` 与 `QMT 04_sell_guard.py` 实跑干跑与静态边界核验结果如下：

1. **已安全护栏（`guardrail`）**：今日盘中手操买入 `astock2` 造成 `can_use=0` 且 `snap_dt == trade_date` 时，`v231_auto_signal_json_emitter.py`（`L1402`、`L1446`、`L2833`）主动跳过，**零误报卖单**；`QMT 04_sell_guard.py`（`L280` 至 `L326`）查到可用股数 `<= 0` 自动停止发卖单并标记 `sell_done=True`，物理上绝不乱报 `T+0` 废单。无短线新买单时，`yield_on_any_buy=True` 停泊仓位所有卖点置零（`NO_BUY_HOLD_MANUAL_PARK`），全天安全锁仓。
2. **尚待补齐的 4 项生产缺口**：
   * **缺口 1（EOD 停泊漏写）**：`s45_eod_closeout.py`（`L129`）能在 `15:01` 识别持仓为 `manual_park_or_unplanned` 并把 `guard` 标为 `RED`，但**不会自动生成**次日 `tomorrow_sell_plan.json`（含 `yield_on_any_buy=True`），次早 `09:00` 若人工忘写，emitter 会直接报 `SELL_GUARD_MISSING` 红灯甚至无卖点保护。
   * **缺口 2（无白名单过滤）**：`v231_auto_signal_json_emitter.py`（`L2915` 至 `L2916`）在 `is_manual_park=True` 时把 `ACTIVE_BUY_STRATEGIES` 全塞进 `higher_set`，导致 `s_1to2` 周一弱单、`s_fangong` 也照常打断 `astock2`。
   * **缺口 3（无 `PrevZT` 保护）**：`is_uncond_held` 直接跳过了 `L2940` 的涨停留仓逻辑，即使 `astock2` 昨日刚 10cm/20cm 涨停也会被一刀卖飞。
   * **缺口 4（尾盘四板全锁死）**：`duli_4b_tail_scanner.py`（`L265`、`L518`）只要见到 `n_pos > 0` 就硬拒 `TAIL_DIRECT`，不支持场景 4 温和换仓卖 `manual_park` 腾现金买四板。

***

## 六、场景 6：近 2 年（472 日）与 5 年常驻对照组（1,232 日）终极对决与极值检验

### 1. 近 2 年单账户全场景收益矩阵（`2025/01/02` 至 `2026/12/14`，472 日，同期沪深 300 净值 `1.0161x` / `+1.61%`）

| 组合与 `astock2` 形态 | 模式 | 80bps 净值 | 120bps 净值 | 120bps 减沪深300净超额 | 120bps `MDD` | 120bps `Calmar（卡尔玛）` | 120bps 胜率 / 盈亏比 | 短线脚 / 长线脚 (`120bps`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **现金躺平基准** | **`M0` 纯 `S6.1`** | `492,311.4x` | **`271,805.8x`** | `+27,180,480pp` | `-22.37%` | `2,728.5` | `78.2%` / `3.08` | `271,806x` / `1.000x` (`147/0` 笔) |
| **`RD076_TrackPool`** | `M1` 纯长线 | `2.76x` | `2.43x` | `+141.5pp` | `-43.79%` | `1.3` | `50.0%` / `1.97` | `1.0x` / `2.431x` (`0/32` 笔) |
| **`RD076_TrackPool`** | `M2` 盲切 | `46,631.7x` | `17,051.8x` | `+1,705,078pp` | `-23.34%` | `628.9` | `56.8%` / `2.80` | `194,514x` / `0.088x` (`144/106` 笔) |
| **`RD076_TrackPool`** | `M3` `V25.3`联动 | `59,032.1x` | `22,654.0x` | `+2,265,297pp` | `-23.50%` | `723.2` | `58.0%` / `2.84` | `222,682x` / `0.102x` (`144/94` 笔) |
| **`RD076_TrackPool`** | **`M4` 智能分层** | `89,556.7x` | **`34,646.2x`** | `+3,464,514pp` | **`-19.97%`** | **`1,059.3`** | `59.3%` / `2.90` | `267,972x` / `0.129x` (`143/93` 笔) |
| **`RD076_LeaderStock`** | `M1` / `M4` | `5.34x / 26,398.9x` | `4.71x / 10,547.6x` | `+1,054,658pp` | `-37.09%` | `308.8` | `58.3%` / `2.23` | `174,167x` / `0.061x` (`138/90` 笔) |
| **`RD068_L54_Strict`** | `M1` 纯长线 | `13.05x` | `11.80x` | `+1,078.4pp` | `-23.22%` | `11.0` | `84.0%` / `2.23` | `1.0x` / `11.801x` (`0/25` 笔) |
| **`RD068_L54_Strict`** | `M2` 盲切 | `428,160.2x` | `232,616.4x` | `+23,261,540pp` | `-22.48%` | `2,505.8` | `76.2%` / `3.22` | `250,368x` / `0.929x` (`147/4` 笔) |
| **`RD068_L54_Strict`** | `M3` / **`M4`** | `551,883.6x` | **`299,846.0x`** | `+29,984,495pp` | `-22.37%` | `2,869.6` | `77.5%` / `3.20` | `312,602x` / `0.959x` (`147/4` 笔) |
| **`RD068_L54_Combo`** | `M2` 盲切 | `383,292.1x` | `162,956.8x` | `+16,295,575pp` | `-32.16%` | `1,458.8` | `64.2%` / `3.32` | `216,574x` / `0.752x` (`146/66` 笔) |
| **`RD068_L54_Combo`** | `M3` `V25.3`联动 | `638,650.8x` | `279,282.7x` | `+27,928,164pp` | `-32.70%` | `1,892.4` | `67.3%` / `3.30` | `257,267x` / `1.086x` (`146/59` 笔) |
| **`RD068_L54_Combo`** | **`M4` 智能分层** | `670,867.4x` | **`296,942.6x`** | `+29,694,160pp` | `-32.70%` | `1,952.9` | `68.3%` / `3.15` | `278,482x` / **`1.066x`** (`144/58` 笔) |
| **`RD068_L53_Strict`** | `M1` / **`M4`** | `11.56x / 563,885.2x` | `10.54x / 307,600.7x` | `+30,759,970pp` | `-22.37%` | `2,907.5` | `78.0%` / `3.15` | `313,024x` / `0.983x` (`147/3` 笔) |
| **`Core30_MA5_Full`** | `M1` / `M4` | `0.51x / 400,340.7x` | `0.33x / 194,354.7x` | `+19,435,368pp` | `-28.20%` | `1,821.5` | `70.4%` / `2.86` | `316,357x` / `0.614x` (`147/32` 笔) |
| **`Core30_MA5_2611`** | `M1` (`N=8*`) | `2.00x` | `1.93x` | `+91.8pp` | `-8.81%` | `4.6` | `62.5%` / `9.00` | `1.0x` / `1.934x` (`0/8` 笔) |
| **`Core30_MA5_2611`** | `M2` / `M3` / **`M4`** | `483.5k / 608.1k / 787.2k` | `264.8k / 333.1k / 431.2k` | `+43,116,077pp` | `-22.37%` | **`3,457.9`** | `78.5%` / `3.18` | `321,373x` / **`1.342x`** (`147/2` 笔) |

*补充 120bps 单仓日度等权（`DEW`）笔均收益对照：`M0` 147 笔均值 `+10.06%`；`M4` 在 `RD076_TrackPool` 236 笔均值 `+5.44%`、`RD068_L54_Combo` 202 笔均值 `+7.44%`、`RD068_L54_Strict` 151 笔均值 `+9.86%`。*

### 2. 5 年常驻策略对照组（`2021/11/16` 至 `2026/12/14`，1,232 日，严禁混入 4 条暂态与退役 `s_pry`，沪深 300 同期 `0.8189x`）

| 组合与 `astock2` 形态 | 模式 | 80bps 净值 | 120bps 净值 | 120bps `MDD` | 120bps `Calmar（卡尔玛）` | 120bps 胜率 / 盈亏比 | 长线脚净贡献 (`120bps`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **常驻纯短线基准** | **`M0` 纯 `S6.1` 常驻** | `8.649e9x` | `2.336e9x` | `-26.36%` | `258.8` | `67.0%` / `2.82` | `1.000x` (`324/0` 笔) |
| **`RD068_L54_Strict`** | `M1` / `M2` | `372.3x / 5.806e9x` | `293.7x / 1.458e9x` | `-32.83% / -29.14%` | `6.3 / 213.1` | `64.3%` / `2.91` | `293.7x / 0.750x` |
| **`RD068_L54_Strict`** | `M3` / `M4` | `9.641e9x / 9.308e9x` | `2.422e9x / 2.348e9x` | **`-25.93%`** | `265.0 / 263.4` | `66.1% / 66.0%` | `0.833x / 0.778x` |
| **`RD068_L53_Strict`** | `M3` 与 `M4` | `9.624e9x` | **`2.467e9x`** | **`-25.93%`** | **`266.0`** | `66.5%` / `2.79` | `0.841x` (`324/13` 笔) |
| **`RD068_L54_Combo`** | `M2` 盲切 | `3.551e9x` | `4.595e8x` | `-37.87%` | `130.2` | `54.6%` / `2.91` | `0.251x` (`324/183` 笔) |
| **`RD068_L54_Combo`** | `M3` `V25.3`联动 | `1.034e10x` | `1.422e9x` | `-37.92%` | `162.9` | `57.7%` / `2.81` | `0.600x` (`324/168` 笔) |
| **`RD068_L54_Combo`** | **`M4` 智能分层** | **`1.283e10x`** | **`1.821e9x`** | `-37.92%` | `171.2` | `57.4%` / `2.90` | **`1.206x`** (`318/166` 笔) |

### 3. 极值 Top 5 盈亏逐笔核查（30/30 全部 `PASS_RAW_CLEAN`，零脏数据）

从 2 年 `M4`（`RD076_TrackPool`、`RD068_L54_Combo`）与 5 年 `M4`（`RD068_L54_Combo`）抽出各自盈利 Top 5 与亏损 Top 5 共 30 笔极值，逐笔回查 `stock_flow_chip_pit.parquet` 原始开收、成交额、`is_st`、是否一字涨停板买及 5 分钟线价差：
1. **最高盈利样本全部真实可买**：`2025/10/31` `s_3to4` `603122 合富中国`（开盘 9.56 至收盘 23.80，首日成交额 4.79 亿，实报 `+145.76%` 对齐原始价差 `+149.48%`）；`2025/02/06` `s_1to2` `002123 梦网科技`（`+79.97%` 对齐 `+82.75%`）；`2024/03/08` `603580 艾艾精工`（`+132.15%`）；`2023/11/02` `RD068_L54_Combo` 长线 `300364 中文在线`（10:35 进至 11/13 09:35 出，`+97.81%` 对齐原始 `+100.41%`）。
2. **最大亏损样本全部真实可卖且零幸存者偏差**：`2026/01/29` `RD076_TrackPool` `601899 紫金矿业`（代表股回撤 `-16.75%`）；`2026/11/12` `RD068_L54_Combo` `688630 芯碁微装`（`-24.31%` 对齐原始 `-23.33%`）；`2026/07/28` `s_3to4` `601606 长城军工`（`-13.43%`）；`2022/10/19` `s_3to4` `002808 恒久退`（当时未 ST 非一字，实盘真实买到退市前题材，`-17.28%` 对齐 `-16.16%`）。30 笔极值全部零 ST、零一字买、零空值异常。

***

## 七、场景 7：零事故《单账户协同实操 SOP 与 5 时点纯涨幅播报规范》

### 1. 五个固定时点铁打播报模板（全篇纯涨幅 `%`，严禁裸股价）

#### 时点一：`08:00` 盘前调度播报
1. **在持仓位与角色**：当前持有 `[A2/S6.1]` 某股（累计浮动收益 `+X.XX%`；`T+0` 冻结股 `可卖=0` 今日全天锁死不动，或可卖 `can_use>0` 标明昨日是否涨停 `PrevZT=是/否`）。
2. **今日早盘打断裁决**：若 `S6.1` 早盘待盯清单含白名单策略（`s_5ban`、`s_duli_kayidong`、`s_3to4`、`s_high`、`s_2to3`、`s_4to5`、`s_abn12`、`20cm` 三腿）且在持 `astock2` 非 `PrevZT`，竞价命中即让位；若昨日涨停（`PrevZT=是`）或早盘仅命中黑名单（`s_1to2` 周一、`s_fangong`），红牌护仓不打断。
3. **`14:55` 独立四板红绿灯预告**：昨日两市成交 `[X.XX]` 万亿、20 日量比 `[X.XX]`、干净 4 连板预备股 `[N]` 只；**`【红灯/黄灯/绿灯】`**（满足 `[1.30T, 1.85T]` 且有合规预备股挂「黄灯待命」，否则挂「绿灯今日无尾盘」）。

#### 时点二：`09:25` 集合竞价定案播报
1. **情况 A（直买白名单命中且在持 `astock2` 非 `PrevZT`）**：`【09:25 换仓执行】` 卖老仓 `astock2`（开盘涨幅 `+X.XX%`，`09:30:03` 挂 `bid2/bid3` 起追 6 秒，12 秒兜底）并开启 `BUY_SWAP_INCREMENTAL=True` 边卖边买 `S6.1` 新票（高开 `+X.XX%`，预埋 `+1.5%` / 保险 `+3.5%`）。
2. **情况 B（命中 `BREAKOUT`：`s_3to4` / `s_high` / `s_1to2`）**：`【09:25 条件联动待命】` 严禁开盘盲卖 `astock2`（开盘涨幅 `+X.XX%` 维持不动）；`S6.1` 新票距触发线尚差 `+X.XX%`（触发涨幅线 `+X.XX%`），盘中触及距触发 `<=1.0%` 且高于开盘 `+0.3%` 再自动边卖边买，过 `10:30`（`s_3to4`）或 `11:30`（`s_high`/`s_1to2`）自动作废。
3. **情况 C（空仓或继续持有 `astock2`）**：`【09:25 持仓/现金确认】` 无新单打断（或 `PrevZT` 护仓留仓），当前在持 `astock2` 开盘 `+X.XX%`；若空仓且尾盘四板预备股开盘 `<+5.0%` 仍存活，挂 **「空仓守到 14:54 等四板，不抢早盘慢轨篮子」**。

#### 时点三：盘中每次短线卖出回执（`10:30` / `13:45` / `14:30` 触发即发，必带尾盘红绿灯）
* **模板格式**：`【盘中卖出回执 HH:MM】` 已清仓 `S6.1`（当前涨幅 `+X.XX%`，本笔净收益 `+X.XX%`），现金已回笼。**今日尾盘买卖裁决：`【红灯：有独立四板预备股 N 只仍存活且高开<+5% / 最新最高未触+9.5%，全仓现金忍到 14:54，四板达标买四板，不达标不进慢轨篮子（若改切严选高漂移 L5.4 于 14:55 再定）】` 或 `【绿灯：今日无宏观合规或存活四板预备股，今日尾盘确定无 14:55 四板买单】`；另附：严禁为 1 天空窗盘中追买 `RD076_TrackPool` 慢轨道篮子。**

#### 时点四：`14:50` 尾盘前 5 分钟最终确认
1. **情景 1（全空仓）**：若 `s_duli_4b` 实时换手与涨幅过门，播报 `【14:50 尾盘准备就绪】` 候选股当前涨幅 `+X.XX%`、换手率 `X.XX%`，`14:54:50` 自动写入 `TAIL_DIRECT`；未过门则播报 `【14:50 今日尾盘确定无买单】`，现金过夜。
2. **情景 2（在持昨日可卖 `astock2` + `s_duli_4b` 达标）**：播报 `【14:50 尾盘温和换四板】` 在持 `astock2` 当前涨幅 `+X.XX%`（非涨停非主升高漂移 `L5.4` 强势股），建议 `14:54:50` `bid2+6s` 温和卖老仓切入 `s_duli_4b`（当前涨幅 `+X.XX%`）；若在持 `L5.4` 已浮盈走强，提示「高漂移强势股留仓优先，本轮可跳过四板」。
3. **情景 3（在持今日买入 `T+0` 股 `can_use=0`）**：播报 `【14:50 T+0 锁定提示】` 当前持仓明日才可卖，今日尾盘零卖单、零追高换仓。

#### 时点五：`15:01` 收盘归档与停泊自动接管
* 播报今日平仓盈亏（纯 `%`）、在持底仓当前涨幅 `+X.XX%` 与明日可卖状态（`可卖` / `T+0 今日新买明日解冻`）；若当日无短线买单但实盘持有人工/`astock2` 停泊仓，明确播报 `【15:01 已自动挂好明日 manual_astock2_park 守卫，无红灯警报】`。

***

### 2. 待写入生产代码的精确开关参数与接口规格（Phase 3 改造清单）

*本报告研究阶段严格零改动现役代码，以下规格供 Phase 3 核准后直接落地：*

| 目标文件与实测位置 | 现役缺口（已实跑复核） | 需写入的新增参数与接口规格 |
| :--- | :--- | :--- |
| **`sim-portfolio/scripts/s45_eod_closeout.py`** (`L88..154`, 原 `L129` 仅贴 `manual_park_or_unplanned` 标签不写文件) | 15:01 识别出停泊持仓后仅把 `guard` 标红，未自动写次日 `tomorrow_sell_plan.json` | 新增 `--auto-park-manual`（默认 `True`）：当 `vol_i >= 100` 且不在短线卖计划内时，原子写入 `bridge_dir/tomorrow_sell_plan.json`：`plan_date=next_td`、`SELL_CODE=qcode`、`SELL_STRATEGY="s_5ban"`、`strategy="manual_astock2_park"`、`yield_on_any_buy=True`、`buy_date=(today if can_use==0 else prev_buy_date)`、`SELL_0925_CUT_BELOW=0.0`、`SELL_1455_MODE="NONE"`、`SELL_GUARD_START_HHMM=0`；`<100` 股零股仍仅提醒不写入。 |
| **`sim-portfolio/scripts/v231_auto_signal_json_emitter.py`** (`L2784..3180`, `apply_0925_conditional_yield`) | ① `is_manual_park` 对全部分支无条件让路；② 跳过 `KeepZT` 不管昨日是否涨停；③ `SELL_LINKED_BO_WARN_PCT` 未传出四板红绿灯状态 | ① 新增 `MANUAL_PARK_OPEN_BLACKLIST = frozenset({"s_1to2", "s_fangong", "s_duli_20cm"})` 与 `MANUAL_PARK_KEEP_ZT_TH = 0.095`（20cm 用 `0.195`）：`is_manual_park` 时从 `higher_set` 剔除黑名单策略；② 当 `prev_ret_f >= 0.095`（或 20cm `>=0.195`）时命中 `KEEP_ZT_MANUAL_PARK` 强制护仓，不让路（严禁对非涨停 D1/D2 锁仓）；③ `meta` 增设 `d4b_tail_traffic_light`（`"YELLOW_WAIT"` / `"GREEN_EMPTY"`）。 |
| **`sim-portfolio/scripts/duli_4b_tail_scanner.py`** (`L265`, `L518..577`, 原 `BUY_SWAP_INCREMENTAL=False`) + **`qmt/v25_modular/src/06_callbacks_and_main.py`** (`L418`) | 持仓 `n_pos > 0` 直接锁死不发 `TAIL_DIRECT`，且 `06_callbacks_and_main.py:418` 对 `TAIL_DIRECT` 跳过换仓通道 | ① 扫描器新增 `--allow-swap-manual-park`：仅当 `tomorrow_sell_plan` 为 `manual_astock2_park` 且实盘 `can_use > 0`（非今日 `T+0`、非停牌/跌停）时，允许 `14:54:50` 并行输出 `sell`（`SELL_1455_MODE="FORCE_1454_SWAP"`, `SELL_OPEN_INIT_LEVEL="bid2"`, `SELL_CHASE_STEP_SEC=6`, `SELL_HARD_FLOOR_SEC=12`）与 `buy`（`BUY_MODE="TAIL_DIRECT"`, **`BUY_SWAP_INCREMENTAL=True`**）；② 同步放开 `06_callbacks_and_main.py:418` 仅在持仓非空且存在 `FORCE_1454_SWAP` 时允许 `TAIL_DIRECT` 走滚动换仓；默认 `L553` 空仓直买仍维持 `False`。 |
| **`sim-portfolio/scripts/astock_intraday_check.py`** (`L78..105`, `L1050..1176`) | 无 `manual_astock2_park` 分支，标准输出含裸股价 | ① `STRATEGY_INTRADAY_RULES` 新增 `"manual_astock2_park"`（提示停泊仓守卫规则与昨日涨停护栏）；② 新增 `--broadcast-pct-only` 开关：关闭现价/涨跌停/盘口绝对价格打印，仅输出涨幅 `%`、换手 `%`、异动余量 `%` 与实时 `s_duli_4b` 尾盘红绿灯字段。 |

***

## 附：本专题可复现产物清单

1. 公共数据加载与 `PIT（点时点）` 口径校准库：[`_saa_data_lib.py`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_single_account_astock_x_astock2_20261217/_saa_data_lib.py)
2. 联合单账户正向日内与 `5m` 撮合仿真引擎：[`_saa_sim_engine.py`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_single_account_astock_x_astock2_20261217/_saa_sim_engine.py)
3. 场景 1 至 4 微观回测脚本及产出表：[`step1_scenarios_1_to_4_micro.py`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_single_account_astock_x_astock2_20261217/step1_scenarios_1_to_4_micro.py)、[`scenario1_open_direct_vs_astock2.csv`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_single_account_astock_x_astock2_20261217/scenario1_open_direct_vs_astock2.csv)、[`scenario1_joint_ablation.csv`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_single_account_astock_x_astock2_20261217/scenario1_joint_ablation.csv)、[`scenario2_breakout_vs_astock2.csv`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_single_account_astock_x_astock2_20261217/scenario2_breakout_vs_astock2.csv)、[`scenario2_bo_events_detail.csv`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_single_account_astock_x_astock2_20261217/scenario2_bo_events_detail.csv)、[`scenario3_summary.json`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_single_account_astock_x_astock2_20261217/scenario3_summary.json)、[`scenario3_2y_intraday_timing.csv`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_single_account_astock_x_astock2_20261217/scenario3_2y_intraday_timing.csv)、[`scenario3_2610_intraday_d4b_events.csv`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_single_account_astock_x_astock2_20261217/scenario3_2610_intraday_d4b_events.csv)、[`scenario3_portfolio_2610.csv`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_single_account_astock_x_astock2_20261217/scenario3_portfolio_2610.csv)、[`scenario4_1454_d4b_swap.csv`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_single_account_astock_x_astock2_20261217/scenario4_1454_d4b_swap.csv)
4. 场景 5 现役代码干跑审计：[`step3_scenario5_code_audit.py`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_single_account_astock_x_astock2_20261217/step3_scenario5_code_audit.py)、[`scenario5_code_audit.json`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_single_account_astock_x_astock2_20261217/scenario5_code_audit.json)
5. 场景 6 全矩阵对决与极值抽检：[`step2_full_2y_5y_showdown.py`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_single_account_astock_x_astock2_20261217/step2_full_2y_5y_showdown.py)、[`scenario6_2y_showdown_matrix.csv`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_single_account_astock_x_astock2_20261217/scenario6_2y_showdown_matrix.csv)、[`scenario6_5y_perm_control_matrix.csv`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_single_account_astock_x_astock2_20261217/scenario6_5y_perm_control_matrix.csv)、[`extreme_trades_top5_audit.csv`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_single_account_astock_x_astock2_20261217/extreme_trades_top5_audit.csv)
