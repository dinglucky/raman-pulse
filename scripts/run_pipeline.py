"""End-to-end daily orchestrator for RamanPulse (Dual-Channel: 20 Peer-Reviewed Journals + arXiv cond-mat).

Pipeline stages:
  1. Peer-reviewed 20-journal pipeline (fetch_papers.py -> analyze_gemini.py -> data/archive/)
  2. Isolated arXiv cond-mat pipeline (fetch_arxiv.py -> data/arxiv_archive/)
  3. Feishu interactive morning card push (journal core top section + arXiv >=8.5 bottom block)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_gemini import (  # noqa: E402
    DEFAULT_GEMINI_FAST_MODEL,
    DEFAULT_GEMINI_PRO_MODEL,
    STAGE2_MODEL_FALLBACK_CHAIN,
    run_analysis_and_archive,
)
from common import (  # noqa: E402
    ARXIV_LATEST_PATH,
    LATEST_PATH,
    TMP_FETCHED_PATH,
    DataSourceFatalError,
    FatalPipelineError,
    FeishuFatalError,
    GeminiFatalError,
    load_env,
    load_json,
    setup_logging,
    today_cn_str,
)
from fetch_arxiv import DEFAULT_ARXIV_LIMIT, run_arxiv_pipeline  # noqa: E402
from fetch_papers import fetch_and_deduplicate  # noqa: E402
from push_feishu_card import push_feishu_card  # noqa: E402

logger = setup_logging("ramanpulse.pipeline")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RamanPulse 全自动每日文献雷达总控入口（20 刊管线 + 独立 arXiv cond-mat 管线 -> 飞书晨报卡片 -> GitHub Pages）"
    )
    parser.add_argument("--days", type=int, default=3, help="多源抓取回溯天数（默认 3）")
    parser.add_argument("--limit", type=int, default=0, help="调试限制最大新增候选篇数（0 表示不限）")
    parser.add_argument(
        "--arxiv-limit",
        type=int,
        default=DEFAULT_ARXIV_LIMIT,
        help=f"arXiv 每日进入 Gemini 深度解析的精选上限（默认 {DEFAULT_ARXIV_LIMIT}）",
    )
    parser.add_argument("--date", type=str, default=None, help="指定归档日期 YYYY-MM-DD（默认北京时间今日）")
    parser.add_argument("--only-journals", action="store_true", help="仅运行 20 本同行评审期刊管线")
    parser.add_argument("--only-arxiv", action="store_true", help="仅运行独立 arXiv 预印本 (cond-mat) 管线")
    parser.add_argument("--skip-arxiv", action="store_true", help="跳过 arXiv 预印本管线（仅运行 20 刊管线）")
    parser.add_argument("--no-push", action="store_true", help="跳过飞书晨报卡片推送")
    parser.add_argument("--no-rss", action="store_true", help="禁用官方 RSS 抓取")
    parser.add_argument("--no-openalex", action="store_true", help="禁用 OpenAlex 补全")
    parser.add_argument("--no-epmc", action="store_true", help="禁用 Europe PMC 补全")
    parser.add_argument("--skip-fetch", action="store_true", help="复用已有抓取缓存跳过网络抓取阶段")
    parser.add_argument("--dry-run", action="store_true", help="试运行：飞书晨报卡片仅打印摘要不实际发送")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_env()
    if not os.getenv("GEMINI_FAST_MODEL", "").strip():
        os.environ["GEMINI_FAST_MODEL"] = DEFAULT_GEMINI_FAST_MODEL
    if not os.getenv("GEMINI_PRO_MODEL", "").strip():
        os.environ["GEMINI_PRO_MODEL"] = DEFAULT_GEMINI_PRO_MODEL

    args = parse_args(argv)

    if args.only_journals and args.only_arxiv:
        logger.error("--only-journals 与 --only-arxiv 不能同时指定。")
        sys.exit(2)

    run_journals = not args.only_arxiv
    run_arxiv = (not args.only_journals) and (not args.skip_arxiv)

    logger.info(
        "========== RamanPulse 自动化管线启动（20 刊=%s | arXiv=%s | Stage1=%s | Stage2=%s | 接力链=%s）==========",
        "开启" if run_journals else "跳过",
        "开启" if run_arxiv else "跳过",
        os.getenv("GEMINI_FAST_MODEL", DEFAULT_GEMINI_FAST_MODEL),
        os.getenv("GEMINI_PRO_MODEL", DEFAULT_GEMINI_PRO_MODEL),
        " -> ".join(STAGE2_MODEL_FALLBACK_CHAIN),
    )

    journal_archive: dict[str, Any] | None = None
    journal_new_papers: list[dict[str, Any]] = []
    journal_status_updates: list[dict[str, Any]] = []

    arxiv_archive: dict[str, Any] | None = None
    arxiv_new_papers: list[dict[str, Any]] = []
    arxiv_status_updates: list[dict[str, Any]] = []

    try:
        pipeline_fatal_errors: list[str] = []

        # ==========================================
        # Channel 1: 20 Peer-Reviewed Journals Pipeline (Strictly isolated from arXiv)
        # ==========================================
        if run_journals:
            try:
                if args.skip_fetch:
                    fetched_payload = load_json(TMP_FETCHED_PATH)
                    if not fetched_payload:
                        raise FileNotFoundError(f"--skip-fetch 指定但未找到缓存文件：{TMP_FETCHED_PATH}")
                    logger.info("已复用 20 刊抓取缓存：%s", TMP_FETCHED_PATH)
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

                j_result = run_analysis_and_archive(fetched_payload=fetched_payload, limit=args.limit)
                journal_archive = j_result["archive"]
                journal_new_papers = j_result["newPapers"]
                journal_status_updates = j_result["statusUpdates"]
            except GeminiFatalError as exc:
                partial = getattr(exc, "partial_result", None) or {}
                journal_archive = partial.get("archive")
                journal_new_papers = partial.get("newPapers") or []
                journal_status_updates = partial.get("statusUpdates") or []
                pipeline_fatal_errors.append(f"20刊 Gemini: {exc}")
                if run_arxiv:
                    logger.warning(
                        "20 刊频道部分或全部受限（已独立抢救归档 %d 篇精选，未完成候选绝不写入 seen_papers.json），继续独立执行 arXiv 频道...",
                        len(journal_new_papers),
                    )
            except FileNotFoundError as exc:
                logger.error("[FATAL] %s", exc)
                if not run_arxiv:
                    sys.exit(1)
                pipeline_fatal_errors.append(f"20刊缓存缺失: {exc}")
            except Exception as exc:
                logger.exception("20 刊频道执行异常（未完成论文绝不写入 seen_papers.json）：%s", exc)
                pipeline_fatal_errors.append(f"20刊管线: {exc}")
                if run_arxiv:
                    logger.warning("20 刊频道异常已隔离，继续独立执行 arXiv 频道...")

        # ==========================================
        # Channel 2: Isolated arXiv (cond-mat.*) Pipeline (NEVER skipped due to 20-journal throttling)
        # ==========================================
        if run_arxiv:
            try:
                a_result = run_arxiv_pipeline(
                    days=args.days,
                    arxiv_limit=args.arxiv_limit,
                    limit=args.limit,
                    run_date=args.date,
                    use_rss=not args.no_rss,
                    skip_fetch=args.skip_fetch,
                )
                arxiv_archive = a_result["archive"]
                arxiv_new_papers = a_result["newPapers"]
                arxiv_status_updates = a_result["statusUpdates"]
            except GeminiFatalError as exc:
                partial = getattr(exc, "partial_result", None) or {}
                arxiv_archive = partial.get("archive")
                arxiv_new_papers = partial.get("newPapers") or []
                arxiv_status_updates = partial.get("statusUpdates") or []
                pipeline_fatal_errors.append(f"arXiv Gemini: {exc}")
            except DataSourceFatalError as exc:
                if not run_journals:
                    raise
                logger.warning(
                    "arXiv 频道上游接口全部超时或暂不可用 (%s)，已跳过今日 arXiv 更新以确保 20 刊晨报准时送达（未写入 arxiv_seen.json，次日自动补抓）",
                    exc,
                )
            except FileNotFoundError as exc:
                logger.error("[FATAL] %s", exc)
                if not run_journals:
                    sys.exit(1)
                pipeline_fatal_errors.append(f"arXiv 缓存缺失: {exc}")
            except Exception as exc:
                logger.exception("arXiv 频道执行异常（未完成论文绝不写入 arxiv_seen.json）：%s", exc)
                pipeline_fatal_errors.append(f"arXiv 管线: {exc}")

        # ==========================================
        # Stage 3: Feishu Interactive Morning Card Push
        # ==========================================
        if args.no_push:
            logger.info("已通过 --no-push 跳过飞书晨报卡片推送。")
        else:
            has_any_new = bool(journal_new_papers or arxiv_new_papers)
            if pipeline_fatal_errors and not has_any_new:
                logger.warning("本次因前置致命错误未产出任何新增解析论文，跳过发送空晨报卡片。")
            else:
                target_date = (
                    (journal_archive or {}).get("date")
                    or (arxiv_archive or {}).get("date")
                    or args.date
                    or today_cn_str()
                )
                card_journal_data = journal_archive
                if card_journal_data is None and LATEST_PATH.exists():
                    cand_j = load_json(LATEST_PATH)
                    if isinstance(cand_j, dict) and cand_j.get("date") == target_date:
                        card_journal_data = cand_j
                if card_journal_data is None:
                    card_journal_data = {"date": target_date, "kpi": {}, "papers": []}

                card_arxiv_data = arxiv_archive
                if card_arxiv_data is None and ARXIV_LATEST_PATH.exists():
                    cand_a = load_json(ARXIV_LATEST_PATH)
                    if isinstance(cand_a, dict) and cand_a.get("date") == target_date:
                        card_arxiv_data = cand_a

                total_existing = len(card_journal_data.get("papers") or []) + len((card_arxiv_data or {}).get("papers") or [])
                if not has_any_new and total_existing > 0:
                    logger.info("本次同日重跑无新增精选文献（当日已有 %d 篇且仅有状态静默更新），跳过重复推送晨报。", total_existing)
                else:
                    try:
                        push_feishu_card(
                            archive_data=card_journal_data,
                            dry_run=args.dry_run,
                            arxiv_archive_data=card_arxiv_data,
                        )
                    except FeishuFatalError as exc:
                        logger.error("[FATAL] 飞书晨报卡片推送失败：%s", exc)
                        pipeline_fatal_errors.append(f"飞书卡片推送: {exc}")

        if journal_archive is not None:
            jkpi = journal_archive.get("kpi") or {}
            logger.info(
                "========== [20 刊频道] 已归档 | 日期=%s | 抓取=%s | 精选=%s | 拉曼核心=%s | 新增=%d | 状态升级=%d ==========",
                journal_archive.get("date"),
                jkpi.get("fetchedCount", 0),
                jkpi.get("selectedCount", 0),
                jkpi.get("ramanCoreCount", 0),
                len(journal_new_papers),
                len(journal_status_updates),
            )
        if arxiv_archive is not None:
            akpi = arxiv_archive.get("kpi") or {}
            logger.info(
                "========== [arXiv 频道] 已归档 | 日期=%s | 窗口预印本=%s | 精选=%s | 拉曼核心=%s | 新增=%d | 版本升级=%d ==========",
                arxiv_archive.get("date"),
                akpi.get("fetchedCount", 0),
                akpi.get("selectedCount", 0),
                akpi.get("ramanCoreCount", 0),
                len(arxiv_new_papers),
                len(arxiv_status_updates),
            )

        if pipeline_fatal_errors:
            raise FatalPipelineError("；".join(pipeline_fatal_errors))
    except FatalPipelineError as exc:
        logger.error("[FATAL] 全局致命错误（前面已成功解析的归档均已安全落盘），管线以非零状态码退出：%s", exc)
        sys.exit(1)
    except Exception as exc:
        logger.exception("[FATAL] 未预期致命异常，管线终止退出：%s", exc)
        sys.exit(1)

    return 0


if __name__ == "__main__":
    sys.exit(main())
