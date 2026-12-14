#!/bin/bash
# [RETIRED 2026-12-14 R5-P0-11]
# 原周一 08:30 crontab 触发违反 08:30 至 08:59 早盘静默红线且引用旧路径，
# 已被 com.buwen.periodic-maintenance.plist 与 com.nexus.weeklyaudit.plist 全面替代。
# 因 macOS TCC 限制后台进程改写 crontab，此处先置为空操作防止 08:30 误注入；
# 待 Buwen 在终端移除 crontab 中 30 8 * * 1 条目后可归档本脚本。
exit 0
