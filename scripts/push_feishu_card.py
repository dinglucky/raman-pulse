"""Feishu interactive morning briefing card pusher for RamanPulse.

Features:
  - Reads FEISHU_WEBHOOK_URL, optional FEISHU_WEBHOOK_SECRET (HMAC-SHA256), SITE_URL, FEISHU_PUSH_ON_EMPTY
  - Builds interactive card (msg_type="interactive") with KPI bar, Top Raman core papers (>=8.5 or Top 3),
    DOI links, and direct GitHub Pages button
  - Automatic payload size guard: prioritizes highest ramanScore papers and appends web link hint on truncation
  - Graceful skip when FEISHU_WEBHOOK_URL is not configured (never blocks pipeline)
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None  # type: ignore[assignment]

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    ARXIV_LATEST_PATH,
    HTTP_TIMEOUT_SECONDS,
    LATEST_PATH,
    RAMAN_ROLE_LABELS,
    FatalPipelineError,
    FeishuFatalError,
    build_paper_url,
    format_corresponding_authors_text,
    format_first_authors_text,
    html_to_unicode_plain,
    load_env,
    load_json,
    setup_logging,
    today_cn_str,
)

logger = setup_logging("ramanpulse.feishu_card")

MAX_CARD_BYTES = 24000


def generate_feishu_sign(timestamp: int, secret: str) -> str:
    """Compute official Feishu custom bot webhook HMAC-SHA256 signature."""
    string_to_sign = f"{timestamp}\n{secret}"
    hmac_code = hmac.new(
        string_to_sign.encode("utf-8"),
        msg=b"",
        digestmod=hashlib.sha256,
    ).digest()
    return base64.b64encode(hmac_code).decode("utf-8")


def _truncate_text(text: str, max_len: int) -> str:
    cleaned = html_to_unicode_plain(text)
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max(0, max_len - 1)].rstrip() + "…"


def select_card_papers(papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select ramanScore >= 8.5 papers; if fewer than 3, backfill to Top 3 by ramanScore."""
    ordered = sorted(
        papers,
        key=lambda p: (float(p.get("ramanScore") or 0.0), float(p.get("impactScore") or 0.0)),
        reverse=True,
    )
    core = [p for p in ordered if float(p.get("ramanScore") or 0.0) >= 8.5]
    if len(core) >= 3:
        return core
    return ordered[:3]


def select_arxiv_card_papers(papers: list[dict[str, Any]], max_count: int = 5) -> list[dict[str, Any]]:
    """Select ONLY ramanScore >= 8.5 arXiv preprints, capped at Top 5 by ramanScore."""
    core = [p for p in (papers or []) if float(p.get("ramanScore") or 0.0) >= 8.5]
    core.sort(
        key=lambda p: (float(p.get("ramanScore") or 0.0), float(p.get("impactScore") or 0.0)),
        reverse=True,
    )
    return core[:max_count]


def _build_arxiv_channel_url(site_url: str) -> str:
    if not site_url:
        return ""
    sep = "&" if "?" in site_url else "?"
    return f"{site_url}{sep}channel=arxiv"


def _render_paper_markdown(paper: dict[str, Any], idx: int, text_limit: int = 180) -> str:
    journal = paper.get("journal", "")
    pub_date = paper.get("date", "")
    pub_status = paper.get("pubStatus", "")
    role = paper.get("ramanRole", "mention")
    role_label = RAMAN_ROLE_LABELS.get(role, "仅讨论/提及")
    score = float(paper.get("ramanScore") or 0.0)
    material = html_to_unicode_plain(paper.get("materialFormula", ""))

    title_en = html_to_unicode_plain(paper.get("titleEn", ""))
    title_zh = html_to_unicode_plain(paper.get("titleZh", ""))
    first_str = html_to_unicode_plain(format_first_authors_text(paper.get("firstAuthors")))
    corr_str = html_to_unicode_plain(format_corresponding_authors_text(paper.get("correspondingAuthors")))
    mechanism = _truncate_text(paper.get("mechanism", ""), text_limit)
    doi = paper.get("doi", "")

    lines = [
        f"**{idx}. [{journal}] {pub_date} {pub_status} ｜ {role_label} ｜ ★ {score:.1f}**",
        f"**{title_en}**",
        f"{title_zh}",
        f"**材料**：{material} ｜ **一作**：{first_str} ｜ **通讯**：{corr_str}",
        f"**【核心机制与创新】**{mechanism}",
    ]

    if role != "mention" and paper.get("ramanFeature"):
        r_label = "【拉曼关键特征 · 理论计算】" if role == "theoretical" else "【拉曼关键特征 · 实验】"
        raman_feat = _truncate_text(paper.get("ramanFeature", ""), text_limit)
        lines.append(f"**{r_label}**{raman_feat}")

    if doi or paper.get("url"):
        paper_url = build_paper_url(doi, paper.get("url"))
        if str(doi).lower().startswith("arxiv:") or "arxiv.org/" in paper_url.lower():
            lines.append(f"🔗 [arXiv 预印本: {doi or paper_url}]({paper_url})")
        elif doi:
            lines.append(f"🔗 [原文 DOI: {doi}]({paper_url})")

    return "\n".join(lines)


def build_feishu_card_payload(
    archive_data: dict[str, Any],
    site_url: str = "",
    secret: str = "",
    timestamp: int | None = None,
    max_bytes: int = MAX_CARD_BYTES,
    arxiv_archive_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct complete Feishu interactive card webhook payload with optional arXiv >=8.5 block & size guard."""
    date_str = archive_data.get("date") or (arxiv_archive_data or {}).get("date") or today_cn_str()
    kpi = archive_data.get("kpi") or {}
    papers = archive_data.get("papers") or []
    fetched_count = int(kpi.get("fetchedCount") or 0)
    selected_count = int(kpi.get("selectedCount") or len(papers))
    core_count = int(kpi.get("ramanCoreCount") or sum(1 for p in papers if float(p.get("ramanScore") or 0) >= 8.5))
    hot_topics = kpi.get("hotTopics") or []

    arxiv_papers_all = (arxiv_archive_data or {}).get("papers") or []
    arxiv_core_all = select_arxiv_card_papers(arxiv_papers_all, max_count=5)

    def _assemble(
        shown_papers: list[dict[str, Any]],
        truncated_count: int,
        text_limit: int,
        shown_arxiv: list[dict[str, Any]],
        arxiv_text_limit: int,
    ) -> dict[str, Any]:
        elements: list[dict[str, Any]] = []
        hot_line = f"\n**今日高频焦点**：{' · '.join(hot_topics)}" if hot_topics else ""
        arxiv_summary_line = (
            f"\n**arXiv 预印本速递**：今日另精选 {len(arxiv_core_all)} 篇高分拉曼预印本（≥8.5 分）"
            if arxiv_core_all
            else ""
        )
        elements.append(
            {
                "tag": "div",
                "text": {
                    "tag": "lark_md",
                    "content": (
                        f"**今日抓取 {fetched_count} 篇 · 凝聚态精选 {selected_count} 篇 · 拉曼核心必读 {core_count} 篇**"
                        f"{hot_line}{arxiv_summary_line}"
                    ),
                },
            }
        )
        elements.append({"tag": "hr"})

        if not shown_papers:
            elements.append(
                {
                    "tag": "div",
                    "text": {
                        "tag": "lark_md",
                        "content": "今日 20 本重点监控同行评审期刊暂无新增凝聚态物理或拉曼光谱文献。",
                    },
                }
            )
        else:
            for idx, p in enumerate(shown_papers, start=1):
                if idx > 1:
                    elements.append({"tag": "hr"})
                elements.append(
                    {
                        "tag": "div",
                        "text": {
                            "tag": "lark_md",
                            "content": _render_paper_markdown(p, idx, text_limit=text_limit),
                        },
                    }
                )

            remaining_total = max(0, selected_count - len(shown_papers))
            if truncated_count > 0 or remaining_total > 0:
                if truncated_count > 0:
                    note_text = (
                        f"受卡片长度限制，已按拉曼评分优先展示 Top {len(shown_papers)} 篇核心必读，"
                        f"其余 {remaining_total} 篇精选文献请点击下方按钮前往网页雷达查看全部。"
                    )
                else:
                    note_text = f"其余 {remaining_total} 篇凝聚态精选文献及完整精读笔记请前往网页雷达查看。"
                elements.append(
                    {
                        "tag": "note",
                        "elements": [{"tag": "plain_text", "content": note_text}],
                    }
                )

        # Optional bottom section: arXiv 拉曼预印本速递 (ONLY when ramanScore >= 8.5 preprints exist)
        if shown_arxiv:
            elements.append({"tag": "hr"})
            elements.append(
                {
                    "tag": "div",
                    "text": {
                        "tag": "lark_md",
                        "content": f"**📡 arXiv 拉曼预印本速递（cond-mat · ≥8.5 分 · Top {len(shown_arxiv)}）**",
                    },
                }
            )
            for a_idx, ap in enumerate(shown_arxiv, start=1):
                elements.append(
                    {
                        "tag": "div",
                        "text": {
                            "tag": "lark_md",
                            "content": _render_paper_markdown(ap, a_idx, text_limit=arxiv_text_limit),
                        },
                    }
                )

        if site_url:
            actions: list[dict[str, Any]] = [
                {
                    "tag": "button",
                    "text": {"tag": "plain_text", "content": "打开 RamanPulse 网页雷达"},
                    "type": "primary",
                    "url": site_url,
                }
            ]
            if arxiv_core_all:
                actions.append(
                    {
                        "tag": "button",
                        "text": {"tag": "plain_text", "content": "直达 arXiv 预印本频道"},
                        "type": "default",
                        "url": _build_arxiv_channel_url(site_url),
                    }
                )
            elements.append({"tag": "action", "actions": actions})

        card: dict[str, Any] = {
            "config": {"wide_screen_mode": True, "enable_forward": True},
            "header": {
                "template": "turquoise" if (shown_papers or shown_arxiv) else "blue",
                "title": {
                    "tag": "plain_text",
                    "content": f"🔬 RamanPulse 文献晨报 · {date_str}（精选 {selected_count} / 核心 {core_count}）",
                },
            },
            "elements": elements,
        }

        payload: dict[str, Any] = {"msg_type": "interactive", "card": card}
        if secret:
            ts = int(timestamp if timestamp is not None else time.time())
            payload["timestamp"] = str(ts)
            payload["sign"] = generate_feishu_sign(ts, secret)
        return payload

    selected = select_card_papers(papers)
    text_limit = 180
    arxiv_text_limit = 150
    shown = list(selected)
    shown_arxiv = list(arxiv_core_all)
    truncated = 0

    payload = _assemble(shown, truncated, text_limit, shown_arxiv, arxiv_text_limit)
    while len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) > max_bytes and (shown or shown_arxiv):
        # Prioritize peer-reviewed journal core papers: compress/trim arXiv block first if oversize
        if shown_arxiv and arxiv_text_limit > 95:
            arxiv_text_limit = 95
            payload = _assemble(shown, truncated, text_limit, shown_arxiv, arxiv_text_limit)
            continue
        if len(shown_arxiv) > 1:
            shown_arxiv.pop()
            payload = _assemble(shown, truncated, text_limit, shown_arxiv, arxiv_text_limit)
            continue
        if text_limit > 110:
            text_limit = 110
            payload = _assemble(shown, truncated, text_limit, shown_arxiv, arxiv_text_limit)
            continue
        if shown_arxiv:
            shown_arxiv.pop()
            payload = _assemble(shown, truncated, text_limit, shown_arxiv, arxiv_text_limit)
            continue
        if len(shown) == 1:
            text_limit = max(60, text_limit - 20)
            payload = _assemble(shown, truncated, text_limit, shown_arxiv, arxiv_text_limit)
            if text_limit <= 60:
                break
            continue
        shown.pop()
        truncated += 1
        payload = _assemble(shown, truncated, text_limit, shown_arxiv, arxiv_text_limit)

    return payload


def push_feishu_card(
    archive_data: dict[str, Any],
    dry_run: bool = False,
    arxiv_archive_data: dict[str, Any] | None = None,
) -> bool:
    """Send interactive card to Feishu webhook. Returns True if sent (or dry-run), False if skipped."""
    load_env()
    webhook_url = os.getenv("FEISHU_WEBHOOK_URL", "").strip()
    if not webhook_url:
        logger.info("未配置 FEISHU_WEBHOOK_URL，优雅跳过飞书晨报卡片推送。")
        return False

    papers = archive_data.get("papers") or []
    arxiv_core = select_arxiv_card_papers((arxiv_archive_data or {}).get("papers") or [])
    push_on_empty = os.getenv("FEISHU_PUSH_ON_EMPTY", "true").strip().lower() not in ("0", "false", "no")
    if not papers and not arxiv_core and not push_on_empty:
        logger.info("当日无新增精选论文且 FEISHU_PUSH_ON_EMPTY=false，静默跳过飞书晨报推送。")
        return False

    secret = os.getenv("FEISHU_WEBHOOK_SECRET", "").strip()
    site_url = os.getenv("SITE_URL", "").strip()
    payload = build_feishu_card_payload(
        archive_data=archive_data,
        site_url=site_url,
        secret=secret,
        arxiv_archive_data=arxiv_archive_data,
    )

    byte_size = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    logger.info("已构建飞书晨报交互卡片（体积 %d bytes，签名=%s）", byte_size, "开启" if secret else "未开启")

    if dry_run:
        logger.info("[DRY-RUN] 跳过实际推送，卡片标题：%s", payload["card"]["header"]["title"]["content"])
        return True

    total_attempts = 2  # initial attempt + at most 1 retry
    last_error = "未知错误"
    for attempt in range(1, total_attempts + 1):
        try:
            resp = requests.post(
                webhook_url,
                json=payload,
                headers={"Content-Type": "application/json; charset=utf-8"},
                timeout=HTTP_TIMEOUT_SECONDS,
            )
            data = resp.json() if resp.content else {}
            code = data.get("code", data.get("StatusCode", -1))
            if resp.status_code == 200 and code == 0:
                logger.info("飞书晨报卡片推送成功！")
                return True

            last_error = f"HTTP={resp.status_code}, body={data}"
            # Signature mismatch / invalid webhook token -> permanent auth/config error, fail immediately
            if code in (19021, 9499, 19001, 19002):
                raise FeishuFatalError(f"飞书机器人鉴权/签名校验或 Webhook 配置错误: {last_error}")

            logger.warning(
                "飞书卡片推送返回异常 (第 %d/%d 次尝试): %s",
                attempt,
                total_attempts,
                last_error,
            )
        except FeishuFatalError:
            raise
        except Exception as exc:
            last_error = str(exc)
            logger.warning(
                "飞书卡片推送请求超时或网络异常 (第 %d/%d 次尝试, timeout=%ds): %s",
                attempt,
                total_attempts,
                HTTP_TIMEOUT_SECONDS,
                exc,
            )
        if attempt < total_attempts:
            time.sleep(2)

    raise FeishuFatalError(f"飞书晨报卡片推送整体失败（已重试 {total_attempts - 1} 次）: {last_error}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RamanPulse 飞书交互卡片晨报推送脚本")
    parser.add_argument("--input", type=Path, default=LATEST_PATH, help="期刊归档 JSON 路径（默认 data/latest.json）")
    parser.add_argument(
        "--arxiv-input",
        type=Path,
        default=ARXIV_LATEST_PATH,
        help="可选：arXiv 归档 JSON 路径（默认 data/arxiv_latest.json）",
    )
    parser.add_argument("--dry-run", action="store_true", help="仅构建并校验卡片，不实际发送请求")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    archive_data = load_json(args.input)
    if not archive_data:
        logger.error("未找到归档数据：%s", args.input)
        sys.exit(1)
    arxiv_data = None
    if args.arxiv_input and args.arxiv_input.exists():
        cand = load_json(args.arxiv_input)
        if isinstance(cand, dict) and cand.get("date") == archive_data.get("date"):
            arxiv_data = cand
    try:
        push_feishu_card(archive_data, dry_run=args.dry_run, arxiv_archive_data=arxiv_data)
    except FatalPipelineError as exc:
        logger.error("[FATAL] %s", exc)
        sys.exit(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
