"""End-to-end daily orchestrator for RamanPulse.

Pipeline stages:
  1. Multi-source fetch & 4-layer dedup (fetch_papers.py)
  2. Gemini Flash/Pro structured analysis & immutable archiving (analyze_gemini.py)
  3. Feishu Bitable cloud backup & silent status upgrade (sync_feishu_bitable.py)
  4. Feishu interactive morning card push (push_feishu_card.py)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_gemini import run_analysis_and_archive  # noqa: E402
from common import TMP_FETCHED_PATH, load_env, load_json, setup_logging  # noqa: E402
from fetch_papers import fetch_and_deduplicate  # noqa: E402
from push_feishu_card import push_feishu_card  # noqa: E402
from sync_feishu_bitable import sync_to_feishu_bitable  # noqa: E402

logger = setup_logging("ramanpulse.pipeline")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RamanPulse 全自动每日文献雷达总控入口（抓取去重 -> Gemini 解析归档 -> 飞书多维表格 -> 飞书晨报）"
    )
    parser.add_argument("--days", type=int, default=3, help="多源抓取回溯天数（默认 3）")
    parser.add_argument("--limit", type=int, default=0, help="调试限制最大新增候选篇数（0 表示不限）")
    parser.add_argument("--date", type=str, default=None, help="指定归档日期 YYYY-MM-DD（默认北京时间今日）")
    parser.add_argument("--no-push", action="store_true", help="跳过飞书晨报卡片推送")
    parser.add_argument("--no-bitable", action="store_true", help="跳过飞书多维表格同步")
    parser.add_argument("--no-rss", action="store_true", help="禁用官方 RSS 抓取")
    parser.add_argument("--no-openalex", action="store_true", help="禁用 OpenAlex 补全")
    parser.add_argument("--no-epmc", action="store_true", help="禁用 Europe PMC 补全")
    parser.add_argument("--skip-fetch", action="store_true", help="复用已有 data/.tmp_fetched.json 跳过抓取阶段")
    parser.add_argument("--dry-run", action="store_true", help="试运行：飞书推送与多维表格仅打印摘要不实际写入")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_env()
    args = parse_args(argv)

    logger.info("========== RamanPulse 自动化管线启动 ==========")

    # Stage 1: Fetch & 4-layer Dedup
    if args.skip_fetch:
        fetched_payload = load_json(TMP_FETCHED_PATH)
        if not fetched_payload:
            logger.error("--skip-fetch 指定但未找到缓存文件：%s", TMP_FETCHED_PATH)
            return 1
        logger.info("已复用抓取缓存：%s", TMP_FETCHED_PATH)
    else:
        fetched_payload = fetch_and_deduplicate(
            days=args.days,
            limit=args.limit,
            run_date=args.date,
            use_rss=not args.no_rss,
            use_openalex=not args.no_openalex,
            use_epmc=not args.no_epmc,
            output_path=TMP_FETCHED_PATH,
        )

    # Stage 2: Gemini Flash/Pro Analysis & Immutable Archive
    result = run_analysis_and_archive(fetched_payload=fetched_payload, limit=args.limit)
    archive_data = result["archive"]
    new_papers = result["newPapers"]
    status_updates = result["statusUpdates"]

    # Stage 3: Feishu Bitable Cloud Backup (new rows + silent status upgrades)
    if args.no_bitable:
        logger.info("已通过 --no-bitable 跳过飞书多维表格同步。")
    else:
        # Only pass papers from current archive (DOI dedup ensures idempotency) + status_updates
        sync_to_feishu_bitable(
            archive_data=archive_data,
            status_updates=status_updates,
            dry_run=args.dry_run,
        )

    # Stage 4: Feishu Interactive Morning Card Push
    if args.no_push:
        logger.info("已通过 --no-push 跳过飞书晨报卡片推送。")
    else:
        total_today = len(archive_data.get("papers") or [])
        if not new_papers and total_today > 0:
            logger.info("本次同日重跑无新增精选文献（当日已有 %d 篇且仅有状态静默更新），跳过重复推送晨报。", total_today)
        else:
            push_feishu_card(archive_data=archive_data, dry_run=args.dry_run)

    kpi = archive_data.get("kpi") or {}
    logger.info(
        "========== RamanPulse 管线完成 | 日期=%s | 抓取=%s | 精选=%s | 拉曼核心=%s | 本次新增=%d | 状态静默升级=%d ==========",
        archive_data.get("date"),
        kpi.get("fetchedCount", 0),
        kpi.get("selectedCount", 0),
        kpi.get("ramanCoreCount", 0),
        len(new_papers),
        len(status_updates),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
