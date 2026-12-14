"""Feishu Bitable cloud backup synchronization for RamanPulse.

Capabilities:
  - Reads FEISHU_APP_ID, FEISHU_APP_SECRET, FEISHU_BITABLE_APP_TOKEN, FEISHU_BITABLE_TABLE_ID,
    and FEISHU_BITABLE_MIN_SCORE (default 0)
  - Auto-checks and creates all 20 required columns with proper field types & select options
  - Idempotent DOI-based deduplication with paginated record scan
  - Batch-inserts new papers (with HTML subscripts cleaned to Unicode plain text, default 阅读状态="未读")
  - Silent pubStatus upgrade: ONLY updates the 见刊状态 column for existing DOIs in status_updates,
    STRICTLY NEVER touching 阅读状态 or 个人精读笔记
  - Rate-limit backoff retry and graceful skip when credentials are not configured
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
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
    ARXIV_COND_MAT_CATEGORIES,
    ARXIV_LATEST_PATH,
    CMP_CATEGORIES,
    HTTP_TIMEOUT_SECONDS,
    LATEST_PATH,
    PUB_STATUS_RANKS,
    RAMAN_CATEGORIES,
    RAMAN_KEYWORDS_WHITELIST,
    RAMAN_ROLE_LABELS,
    TMP_ARXIV_FETCHED_PATH,
    TMP_FETCHED_PATH,
    TZ_CN,
    FatalPipelineError,
    FeishuFatalError,
    build_paper_url,
    format_arxiv_doi,
    format_corresponding_authors_text,
    format_first_authors_text,
    html_to_unicode_plain,
    load_env,
    load_journals_config,
    load_json,
    normalize_arxiv_id,
    normalize_doi,
    normalize_pub_status,
    pub_status_rank,
    setup_logging,
)

logger = setup_logging("ramanpulse.feishu_bitable")

FEISHU_API_BASE = os.getenv("FEISHU_API_BASE", "https://open.feishu.cn/open-apis").rstrip("/")

# Protected user-managed columns that MUST NEVER be overwritten during updates
PROTECTED_USER_FIELDS = frozenset({"阅读状态", "个人精读笔记"})

RATE_LIMIT_CODES = {99991400, 99991403, 1254290}


def build_required_field_specs() -> list[dict[str, Any]]:
    """Define the exact 20 columns required in the Feishu Bitable table."""
    journals = [j["name"] for j in load_journals_config()["journals"]]

    def _opts(names: list[str]) -> dict[str, Any]:
        return {"options": [{"name": n} for n in names]}

    return [
        {"field_name": "DOI", "type": 1, "ui_type": "Text"},
        {"field_name": "抓取日期", "type": 5, "ui_type": "Date"},
        {"field_name": "期刊", "type": 3, "ui_type": "SingleSelect", "property": _opts(journals)},
        {
            "field_name": "见刊状态",
            "type": 3,
            "ui_type": "SingleSelect",
            "property": _opts(["新接收", "ASAP 上线", "Early View", "在线发表", "正式刊出"]),
        },
        {"field_name": "拉曼相关度", "type": 2, "ui_type": "Number", "property": {"formatter": "0.0"}},
        {
            "field_name": "拉曼研究类型",
            "type": 3,
            "ui_type": "SingleSelect",
            "property": _opts(["实验拉曼", "理论拉曼计算", "仅讨论/提及"]),
        },
        {"field_name": "英文标题", "type": 1, "ui_type": "Text"},
        {"field_name": "中文标题", "type": 1, "ui_type": "Text"},
        {"field_name": "材料体系", "type": 1, "ui_type": "Text"},
        {"field_name": "A. 凝聚态分类", "type": 4, "ui_type": "MultiSelect", "property": _opts(CMP_CATEGORIES)},
        {"field_name": "B. 拉曼重点分类", "type": 4, "ui_type": "MultiSelect", "property": _opts(RAMAN_CATEGORIES)},
        {
            "field_name": "拉曼英文关键词",
            "type": 4,
            "ui_type": "MultiSelect",
            "property": _opts(RAMAN_KEYWORDS_WHITELIST),
        },
        {"field_name": "一作及机构", "type": 1, "ui_type": "Text"},
        {"field_name": "通讯作者及机构", "type": 1, "ui_type": "Text"},
        {"field_name": "核心机制与创新", "type": 1, "ui_type": "Text"},
        {"field_name": "拉曼关键特征", "type": 1, "ui_type": "Text"},
        {"field_name": "推荐理由", "type": 1, "ui_type": "Text"},
        {"field_name": "原文链接", "type": 15, "ui_type": "Url"},
        {
            "field_name": "阅读状态",
            "type": 3,
            "ui_type": "SingleSelect",
            "property": _opts(["未读", "精读中", "已精读", "拟复现"]),
        },
        {"field_name": "个人精读笔记", "type": 1, "ui_type": "Text"},
    ]


def build_arxiv_required_field_specs() -> list[dict[str, Any]]:
    """Define the 20 columns required in the isolated arXiv Feishu Bitable table."""
    arxiv_journals = [f"arXiv · {c}" for c in ARXIV_COND_MAT_CATEGORIES]

    def _opts(names: list[str]) -> dict[str, Any]:
        return {"options": [{"name": n} for n in names]}

    return [
        {"field_name": "arXiv ID", "type": 1, "ui_type": "Text"},
        {"field_name": "抓取日期", "type": 5, "ui_type": "Date"},
        {"field_name": "学科分类", "type": 3, "ui_type": "SingleSelect", "property": _opts(arxiv_journals)},
        {
            "field_name": "见刊状态",
            "type": 3,
            "ui_type": "SingleSelect",
            "property": _opts(["预印本 v1", "预印本 v2", "预印本 v3", "预印本 v4", "预印本 v5"]),
        },
        {"field_name": "拉曼相关度", "type": 2, "ui_type": "Number", "property": {"formatter": "0.0"}},
        {
            "field_name": "拉曼研究类型",
            "type": 3,
            "ui_type": "SingleSelect",
            "property": _opts(["实验拉曼", "理论拉曼计算", "仅讨论/提及"]),
        },
        {"field_name": "英文标题", "type": 1, "ui_type": "Text"},
        {"field_name": "中文标题", "type": 1, "ui_type": "Text"},
        {"field_name": "材料体系", "type": 1, "ui_type": "Text"},
        {"field_name": "A. 凝聚态分类", "type": 4, "ui_type": "MultiSelect", "property": _opts(CMP_CATEGORIES)},
        {"field_name": "B. 拉曼重点分类", "type": 4, "ui_type": "MultiSelect", "property": _opts(RAMAN_CATEGORIES)},
        {
            "field_name": "拉曼英文关键词",
            "type": 4,
            "ui_type": "MultiSelect",
            "property": _opts(RAMAN_KEYWORDS_WHITELIST),
        },
        {"field_name": "一作及机构", "type": 1, "ui_type": "Text"},
        {"field_name": "通讯作者及机构", "type": 1, "ui_type": "Text"},
        {"field_name": "核心机制与创新", "type": 1, "ui_type": "Text"},
        {"field_name": "拉曼关键特征", "type": 1, "ui_type": "Text"},
        {"field_name": "推荐理由", "type": 1, "ui_type": "Text"},
        {"field_name": "原文链接", "type": 15, "ui_type": "Url"},
        {
            "field_name": "阅读状态",
            "type": 3,
            "ui_type": "SingleSelect",
            "property": _opts(["未读", "精读中", "已精读", "拟复现"]),
        },
        {"field_name": "个人精读笔记", "type": 1, "ui_type": "Text"},
    ]


def date_str_to_ms(date_str: str) -> int:
    """Convert YYYY-MM-DD (UTC+8) to Unix millisecond timestamp for Feishu Date field."""
    try:
        dt = datetime.strptime(date_str[:10], "%Y-%m-%d").replace(tzinfo=TZ_CN)
    except ValueError:
        dt = datetime.now(TZ_CN)
    return int(dt.timestamp() * 1000)


def paper_to_bitable_fields(paper: dict[str, Any], fetch_date: str) -> dict[str, Any]:
    """Convert a RamanPulse paper object into a Feishu Bitable record fields dict (for NEW rows only)."""
    doi = normalize_doi(paper.get("doi"))
    role = paper.get("ramanRole", "mention")
    role_label = RAMAN_ROLE_LABELS.get(role, "仅讨论/提及")
    raman_feature_plain = (
        html_to_unicode_plain(paper.get("ramanFeature"))
        if role != "mention" and paper.get("ramanFeature")
        else ""
    )

    fields: dict[str, Any] = {
        "DOI": doi,
        "抓取日期": date_str_to_ms(fetch_date),
        "期刊": paper.get("journal", ""),
        "见刊状态": normalize_pub_status(paper.get("pubStatus")),
        "拉曼相关度": round(float(paper.get("ramanScore") or 0.0), 1),
        "拉曼研究类型": role_label,
        "英文标题": html_to_unicode_plain(paper.get("titleEn", "")),
        "中文标题": html_to_unicode_plain(paper.get("titleZh", "")),
        "材料体系": html_to_unicode_plain(paper.get("materialFormula", "")),
        "A. 凝聚态分类": list(paper.get("cmpCategories") or []),
        "B. 拉曼重点分类": list(paper.get("ramanCategories") or []),
        "拉曼英文关键词": list(paper.get("ramanKeywords") or []),
        "一作及机构": html_to_unicode_plain(format_first_authors_text(paper.get("firstAuthors"))),
        "通讯作者及机构": html_to_unicode_plain(format_corresponding_authors_text(paper.get("correspondingAuthors"))),
        "核心机制与创新": html_to_unicode_plain(paper.get("mechanism", "")),
        "拉曼关键特征": raman_feature_plain,
        "推荐理由": html_to_unicode_plain(paper.get("reason", "")),
        "阅读状态": "未读",
    }
    if doi:
        fields["原文链接"] = {"link": f"https://doi.org/{doi}", "text": f"https://doi.org/{doi}"}
    return fields


def arxiv_paper_to_bitable_fields(paper: dict[str, Any], fetch_date: str) -> dict[str, Any]:
    """Convert an arXiv paper object into an isolated Feishu Bitable record fields dict (NEW rows only)."""
    base_id = normalize_arxiv_id(paper.get("doi") or paper.get("url"))
    arxiv_doi = format_arxiv_doi(base_id)
    paper_url = build_paper_url(arxiv_doi, paper.get("url"))
    role = paper.get("ramanRole", "mention")
    role_label = RAMAN_ROLE_LABELS.get(role, "仅讨论/提及")
    raman_feature_plain = (
        html_to_unicode_plain(paper.get("ramanFeature"))
        if role != "mention" and paper.get("ramanFeature")
        else ""
    )
    pub_status = normalize_pub_status(paper.get("pubStatus") or "预印本 v1")
    if not pub_status.startswith("预印本"):
        pub_status = "预印本 v1"

    fields: dict[str, Any] = {
        "arXiv ID": arxiv_doi or base_id,
        "抓取日期": date_str_to_ms(fetch_date),
        "学科分类": paper.get("journal", ""),
        "见刊状态": pub_status,
        "拉曼相关度": round(float(paper.get("ramanScore") or 0.0), 1),
        "拉曼研究类型": role_label,
        "英文标题": html_to_unicode_plain(paper.get("titleEn", "")),
        "中文标题": html_to_unicode_plain(paper.get("titleZh", "")),
        "材料体系": html_to_unicode_plain(paper.get("materialFormula", "")),
        "A. 凝聚态分类": list(paper.get("cmpCategories") or []),
        "B. 拉曼重点分类": list(paper.get("ramanCategories") or []),
        "拉曼英文关键词": list(paper.get("ramanKeywords") or []),
        "一作及机构": html_to_unicode_plain(format_first_authors_text(paper.get("firstAuthors"))),
        "通讯作者及机构": html_to_unicode_plain(format_corresponding_authors_text(paper.get("correspondingAuthors"))),
        "核心机制与创新": html_to_unicode_plain(paper.get("mechanism", "")),
        "拉曼关键特征": raman_feature_plain,
        "推荐理由": html_to_unicode_plain(paper.get("reason", "")),
        "阅读状态": "未读",
    }
    if paper_url:
        fields["原文链接"] = {"link": paper_url, "text": paper_url}
    return fields


def build_status_update_payload(new_status: str) -> dict[str, Any]:
    """Build strictly scoped status-only update payload; NEVER touches 阅读状态 or 个人精读笔记."""
    payload = {"见刊状态": normalize_pub_status(new_status)}
    assert PROTECTED_USER_FIELDS.isdisjoint(payload.keys())
    return payload


class FeishuBitableClient:
    """Thin resilient client for Feishu OpenAPI Bitable v1."""

    def __init__(
        self,
        app_id: str,
        app_secret: str,
        app_token: str,
        table_id: str,
        session: requests.Session | None = None,
    ) -> None:
        self.app_id = app_id
        self.app_secret = app_secret
        self.app_token = app_token
        self.table_id = table_id
        self.api_base = os.getenv("FEISHU_API_BASE", FEISHU_API_BASE).rstrip("/")
        self.session = session or requests.Session()
        self._token: str = ""

    def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        need_auth: bool = True,
        max_retries: int = 1,
    ) -> dict[str, Any]:
        url = f"{self.api_base}{path}"
        headers = {"Content-Type": "application/json; charset=utf-8"}
        if need_auth:
            if not self._token:
                self.authenticate()
            headers["Authorization"] = f"Bearer {self._token}"

        total_attempts = 1 + max(0, int(max_retries))
        reauthed = False

        for attempt in range(1, total_attempts + 1):
            try:
                resp = self.session.request(
                    method=method,
                    url=url,
                    params=params,
                    json=json_body,
                    headers=headers,
                    timeout=HTTP_TIMEOUT_SECONDS,
                )
                data = resp.json() if resp.content else {}
                code = data.get("code", -1)
                if resp.status_code == 200 and code == 0:
                    return data

                # Token expired -> re-auth once without consuming retry budget
                if code in (99991663, 99991664) and need_auth and not reauthed:
                    reauthed = True
                    self.authenticate()
                    headers["Authorization"] = f"Bearer {self._token}"
                    resp_retry = self.session.request(
                        method=method,
                        url=url,
                        params=params,
                        json=json_body,
                        headers=headers,
                        timeout=HTTP_TIMEOUT_SECONDS,
                    )
                    data_retry = resp_retry.json() if resp_retry.content else {}
                    if resp_retry.status_code == 200 and data_retry.get("code", -1) == 0:
                        return data_retry
                    data = data_retry
                    code = data.get("code", -1)

                if (resp.status_code in (429, 500, 502, 503, 504) or code in RATE_LIMIT_CODES) and attempt < total_attempts:
                    wait = min(2**attempt, 6)
                    logger.warning(
                        "飞书 API 限流或临时错误 (%s %s, HTTP=%s, code=%s)，%ds 后重试 (%d/%d)...",
                        method,
                        path,
                        resp.status_code,
                        code,
                        wait,
                        attempt,
                        total_attempts,
                    )
                    time.sleep(wait)
                    continue

                if code == 21001:
                    raise FeishuFatalError(
                        "Feishu API error 21001 (Access denied due to platform policy): "
                        "请检查 (1) 飞书开放平台自建应用是否已「发布版本」并开通多维表格权限；"
                        "(2) 是否开启了全局 VPN/海外代理出口触发飞书平台风控；"
                        "(3) 国际版 Lark 请配置 FEISHU_API_BASE=https://open.larksuite.com/open-apis。"
                    )

                raise FeishuFatalError(f"Feishu API 鉴权或写入失败 ({method} {path}): HTTP={resp.status_code}, resp={data}")
            except requests.RequestException as exc:
                if attempt < total_attempts:
                    logger.warning(
                        "飞书 API 请求超时或网络异常 (%s %s, timeout=%ds): %s — 正在重试 (%d/%d)...",
                        method,
                        path,
                        HTTP_TIMEOUT_SECONDS,
                        exc,
                        attempt,
                        total_attempts,
                    )
                    time.sleep(2)
                else:
                    raise FeishuFatalError(
                        f"Feishu API 请求超时或连接失败 ({method} {path}, timeout={HTTP_TIMEOUT_SECONDS}s): {exc}"
                    ) from exc

        raise FeishuFatalError(f"Feishu API 重试耗尽 ({method} {path})")

    def authenticate(self) -> str:
        data = self._request(
            "POST",
            "/auth/v3/tenant_access_token/internal",
            json_body={"app_id": self.app_id, "app_secret": self.app_secret},
            need_auth=False,
        )
        token = data.get("tenant_access_token", "")
        if not token:
            raise FeishuFatalError(f"飞书鉴权失败，未获取到 tenant_access_token: {data}")
        self._token = token
        return token

    def list_fields(self) -> dict[str, dict[str, Any]]:
        fields: dict[str, dict[str, Any]] = {}
        page_token: str | None = None
        while True:
            params: dict[str, Any] = {"page_size": 100}
            if page_token:
                params["page_token"] = page_token
            data = self._request(
                "GET",
                f"/bitable/v1/apps/{self.app_token}/tables/{self.table_id}/fields",
                params=params,
            )
            payload = data.get("data") or {}
            for item in payload.get("items") or []:
                name = item.get("field_name")
                if name:
                    fields[name] = item
            if not payload.get("has_more"):
                break
            page_token = payload.get("page_token")
        return fields

    def ensure_schema(self, field_specs: list[dict[str, Any]] | None = None) -> list[str]:
        """Auto-check all 20 required fields and create any missing columns."""
        specs = field_specs if field_specs is not None else build_required_field_specs()
        existing = self.list_fields()
        created: list[str] = []
        for spec in specs:
            fname = spec["field_name"]
            if fname in existing:
                continue
            body: dict[str, Any] = {
                "field_name": fname,
                "type": spec["type"],
                "ui_type": spec["ui_type"],
            }
            if "property" in spec:
                body["property"] = spec["property"]
            self._request(
                "POST",
                f"/bitable/v1/apps/{self.app_token}/tables/{self.table_id}/fields",
                json_body=body,
            )
            created.append(fname)
            logger.info("多维表格自动补建字段：%s (type=%d)", fname, spec["type"])
        return created

    def list_existing_dois(self) -> dict[str, dict[str, str]]:
        """Paginated scan of table records -> {normalized_doi: {'record_id': ..., 'pub_status': ...}}."""
        doi_map: dict[str, dict[str, str]] = {}
        page_token: str | None = None
        while True:
            params: dict[str, Any] = {"page_size": 500}
            if page_token:
                params["page_token"] = page_token
            data = self._request(
                "GET",
                f"/bitable/v1/apps/{self.app_token}/tables/{self.table_id}/records",
                params=params,
            )
            payload = data.get("data") or {}
            for rec in payload.get("items") or []:
                rec_id = rec.get("record_id") or ""
                flds = rec.get("fields") or {}
                raw_doi = flds.get("DOI")
                if isinstance(raw_doi, list):
                    # Feishu rich-text list segment fallback
                    raw_doi = "".join(seg.get("text", "") if isinstance(seg, dict) else str(seg) for seg in raw_doi)
                norm_d = normalize_doi(str(raw_doi or ""))
                if norm_d and rec_id:
                    doi_map[norm_d] = {
                        "record_id": rec_id,
                        "pub_status": normalize_pub_status(str(flds.get("见刊状态") or "")),
                    }
            if not payload.get("has_more"):
                break
            page_token = payload.get("page_token")
        return doi_map

    def list_existing_arxiv_ids(self) -> dict[str, dict[str, str]]:
        """Paginated scan of arXiv table records -> {versionless_arxiv_id: {'record_id': ..., 'pub_status': ...}}."""
        id_map: dict[str, dict[str, str]] = {}
        page_token: str | None = None
        while True:
            params: dict[str, Any] = {"page_size": 500}
            if page_token:
                params["page_token"] = page_token
            data = self._request(
                "GET",
                f"/bitable/v1/apps/{self.app_token}/tables/{self.table_id}/records",
                params=params,
            )
            payload = data.get("data") or {}
            for rec in payload.get("items") or []:
                rec_id = rec.get("record_id") or ""
                flds = rec.get("fields") or {}
                raw_aid = flds.get("arXiv ID")
                if isinstance(raw_aid, list):
                    raw_aid = "".join(seg.get("text", "") if isinstance(seg, dict) else str(seg) for seg in raw_aid)
                norm_aid = normalize_arxiv_id(str(raw_aid or ""))
                if norm_aid and rec_id:
                    id_map[norm_aid] = {
                        "record_id": rec_id,
                        "pub_status": normalize_pub_status(str(flds.get("见刊状态") or "预印本 v1")),
                    }
            if not payload.get("has_more"):
                break
            page_token = payload.get("page_token")
        return id_map

    def batch_create_records(self, records_fields: list[dict[str, Any]], chunk_size: int = 100) -> int:
        created = 0
        for start in range(0, len(records_fields), chunk_size):
            chunk = records_fields[start : start + chunk_size]
            body = {"records": [{"fields": f} for f in chunk]}
            self._request(
                "POST",
                f"/bitable/v1/apps/{self.app_token}/tables/{self.table_id}/records/batch_create",
                json_body=body,
            )
            created += len(chunk)
        return created

    def update_record_status_only(self, record_id: str, new_status: str) -> None:
        """Update ONLY 见刊状态 on an existing record. Never touches 阅读状态 or 个人精读笔记."""
        fields_payload = build_status_update_payload(new_status)
        self._request(
            "PUT",
            f"/bitable/v1/apps/{self.app_token}/tables/{self.table_id}/records/{record_id}",
            json_body={"fields": fields_payload},
        )


def sync_to_feishu_bitable(
    archive_data: dict[str, Any],
    status_updates: list[dict[str, Any]] | None = None,
    dry_run: bool = False,
    client: FeishuBitableClient | None = None,
) -> dict[str, int]:
    """Synchronize new papers and silent pubStatus upgrades to Feishu Bitable."""
    load_env()
    status_updates = status_updates or []

    if client is None:
        app_id = os.getenv("FEISHU_APP_ID", "").strip()
        app_secret = os.getenv("FEISHU_APP_SECRET", "").strip()
        app_token = os.getenv("FEISHU_BITABLE_APP_TOKEN", "").strip()
        table_id = os.getenv("FEISHU_BITABLE_TABLE_ID", "").strip()
        if not all([app_id, app_secret, app_token, table_id]):
            logger.info("未完整配置飞书多维表格应用凭证（FEISHU_APP_ID/SECRET/APP_TOKEN/TABLE_ID），优雅跳过同步。")
            return {"created": 0, "updated": 0, "skipped": 1}
        client = FeishuBitableClient(app_id, app_secret, app_token, table_id)

    try:
        min_score = float(os.getenv("FEISHU_BITABLE_MIN_SCORE", "0") or 0)
    except ValueError:
        min_score = 0.0

    fetch_date = archive_data.get("date") or ""
    papers = archive_data.get("papers") or []
    eligible_papers = [p for p in papers if float(p.get("ramanScore") or 0.0) >= min_score and normalize_doi(p.get("doi"))]

    if dry_run:
        logger.info(
            "[DRY-RUN] 飞书多维表格待评估新增 %d 篇（阈值 >= %.1f），待静默升级状态 %d 篇",
            len(eligible_papers),
            min_score,
            len(status_updates),
        )
        return {"created": len(eligible_papers), "updated": len(status_updates), "skipped": 0}

    created_cols = client.ensure_schema()
    if created_cols:
        logger.info("多维表格共自动补建 %d 列：%s", len(created_cols), "、".join(created_cols))

    existing_dois = client.list_existing_dois()
    logger.info("多维表格现有 DOI 记录 %d 条", len(existing_dois))

    to_insert: list[dict[str, Any]] = []
    seen_batch_dois: set[str] = set()
    for p in eligible_papers:
        d = normalize_doi(p.get("doi"))
        if not d or d in existing_dois or d in seen_batch_dois:
            continue
        seen_batch_dois.add(d)
        to_insert.append(paper_to_bitable_fields(p, fetch_date=fetch_date or p.get("date", "")))

    created_count = 0
    if to_insert:
        created_count = client.batch_create_records(to_insert)
        logger.info("多维表格增量写入完成：新增 %d 条记录（阅读状态默认未读）", created_count)
    else:
        logger.info("多维表格无新增 DOI 需写入（已幂等去重）")

    # Silent status upgrades ONLY for DOIs in status_updates (never overwrite 阅读状态 / 个人精读笔记)
    updated_count = 0
    status_attempted = 0
    last_status_err: Exception | None = None
    for upd in status_updates:
        d = normalize_doi(upd.get("doi"))
        new_st = normalize_pub_status(upd.get("newStatus"))
        existing_rec = existing_dois.get(d)
        if not existing_rec:
            continue
        if pub_status_rank(new_st) > pub_status_rank(existing_rec.get("pub_status")):
            status_attempted += 1
            try:
                client.update_record_status_only(existing_rec["record_id"], new_st)
                updated_count += 1
                logger.info("多维表格静默升级见刊状态：%s (%s → %s)", d, existing_rec.get("pub_status"), new_st)
            except Exception as exc:
                last_status_err = exc
                logger.warning("多维表格单条状态升级失败，已跳过 [%s]: %s", d, exc)

    if status_attempted > 0 and updated_count == 0 and created_count == 0 and last_status_err is not None:
        raise FeishuFatalError(f"飞书多维表格写入整体失败: {last_status_err}") from last_status_err

    return {"created": created_count, "updated": updated_count, "skipped": 0}


def sync_arxiv_to_feishu_bitable(
    arxiv_archive_data: dict[str, Any],
    status_updates: list[dict[str, Any]] | None = None,
    dry_run: bool = False,
    client: FeishuBitableClient | None = None,
) -> dict[str, int]:
    """Synchronize arXiv preprints to an optional ISOLATED Feishu Bitable table (FEISHU_BITABLE_ARXIV_TABLE_ID).

    - Deduplicates idempotently by versionless arXiv ID.
    - Silently patches 见刊状态 on v1 -> v2 upgrades while NEVER touching 阅读状态 or 个人精读笔记.
    - Gracefully skips when FEISHU_BITABLE_ARXIV_TABLE_ID is blank, never polluting the journal main table.
    """
    load_env()
    status_updates = status_updates or []

    if client is None:
        arxiv_table_id = os.getenv("FEISHU_BITABLE_ARXIV_TABLE_ID", "").strip()
        if not arxiv_table_id:
            logger.info("未配置 FEISHU_BITABLE_ARXIV_TABLE_ID，优雅跳过 arXiv 多维表格同步（不写入期刊主表）。")
            return {"created": 0, "updated": 0, "skipped": 1}

        journal_table_id = os.getenv("FEISHU_BITABLE_TABLE_ID", "").strip()
        if journal_table_id and arxiv_table_id == journal_table_id:
            logger.warning("FEISHU_BITABLE_ARXIV_TABLE_ID 与期刊主表 ID 相同，已自动拦截以防污染期刊主表！")
            return {"created": 0, "updated": 0, "skipped": 1}

        app_id = os.getenv("FEISHU_APP_ID", "").strip()
        app_secret = os.getenv("FEISHU_APP_SECRET", "").strip()
        app_token = os.getenv("FEISHU_BITABLE_APP_TOKEN", "").strip()
        if not all([app_id, app_secret, app_token]):
            logger.info("未完整配置飞书多维表格应用凭证（FEISHU_APP_ID/SECRET/APP_TOKEN），优雅跳过 arXiv 表同步。")
            return {"created": 0, "updated": 0, "skipped": 1}
        client = FeishuBitableClient(app_id, app_secret, app_token, arxiv_table_id)

    try:
        min_score = float(os.getenv("FEISHU_BITABLE_MIN_SCORE", "0") or 0)
    except ValueError:
        min_score = 0.0

    fetch_date = arxiv_archive_data.get("date") or ""
    papers = arxiv_archive_data.get("papers") or []
    eligible_papers = [
        p
        for p in papers
        if float(p.get("ramanScore") or 0.0) >= min_score and normalize_arxiv_id(p.get("doi") or p.get("url"))
    ]

    if dry_run:
        logger.info(
            "[DRY-RUN] arXiv 独立多维表格待评估新增 %d 篇（阈值 >= %.1f），待静默升级版本 %d 篇",
            len(eligible_papers),
            min_score,
            len(status_updates),
        )
        return {"created": len(eligible_papers), "updated": len(status_updates), "skipped": 0}

    created_cols = client.ensure_schema(field_specs=build_arxiv_required_field_specs())
    if created_cols:
        logger.info("arXiv 多维表格共自动补建 %d 列：%s", len(created_cols), "、".join(created_cols))

    existing_ids = client.list_existing_arxiv_ids()
    logger.info("arXiv 多维表格现有 arXiv ID 记录 %d 条", len(existing_ids))

    to_insert: list[dict[str, Any]] = []
    seen_batch_ids: set[str] = set()
    for p in eligible_papers:
        aid = normalize_arxiv_id(p.get("doi") or p.get("url"))
        if not aid or aid in existing_ids or aid in seen_batch_ids:
            continue
        seen_batch_ids.add(aid)
        to_insert.append(arxiv_paper_to_bitable_fields(p, fetch_date=fetch_date or p.get("date", "")))

    created_count = 0
    if to_insert:
        created_count = client.batch_create_records(to_insert)
        logger.info("arXiv 多维表格增量写入完成：新增 %d 条记录（阅读状态默认未读）", created_count)
    else:
        logger.info("arXiv 多维表格无新增 arXiv ID 需写入（已幂等去重）")

    updated_count = 0
    status_attempted = 0
    last_status_err: Exception | None = None
    for upd in status_updates:
        aid = normalize_arxiv_id(upd.get("arxivId") or upd.get("doi"))
        new_st = normalize_pub_status(upd.get("newStatus"))
        existing_rec = existing_ids.get(aid)
        if not existing_rec:
            continue
        if pub_status_rank(new_st) > pub_status_rank(existing_rec.get("pub_status")):
            status_attempted += 1
            try:
                client.update_record_status_only(existing_rec["record_id"], new_st)
                updated_count += 1
                logger.info("arXiv 多维表格静默升级预印本版本：%s (%s → %s)", aid, existing_rec.get("pub_status"), new_st)
            except Exception as exc:
                last_status_err = exc
                logger.warning("arXiv 多维表格单条版本升级失败，已跳过 [%s]: %s", aid, exc)

    if status_attempted > 0 and updated_count == 0 and created_count == 0 and last_status_err is not None:
        raise FeishuFatalError(f"arXiv 飞书多维表格写入整体失败: {last_status_err}") from last_status_err

    return {"created": created_count, "updated": updated_count, "skipped": 0}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RamanPulse 飞书多维表格云端双备份同步脚本")
    parser.add_argument("--input", type=Path, default=LATEST_PATH, help="归档 JSON 路径（默认 data/latest.json）")
    parser.add_argument(
        "--fetched",
        type=Path,
        default=TMP_FETCHED_PATH,
        help="可选：包含 statusUpdates 的抓取结果 JSON 路径",
    )
    parser.add_argument("--arxiv", action="store_true", help="同步 arXiv 预印本归档至 FEISHU_BITABLE_ARXIV_TABLE_ID")
    parser.add_argument("--dry-run", action="store_true", help="试运行模式，不调用飞书写接口")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    input_path = ARXIV_LATEST_PATH if (args.arxiv and args.input == LATEST_PATH) else args.input
    fetched_path = TMP_ARXIV_FETCHED_PATH if (args.arxiv and args.fetched == TMP_FETCHED_PATH) else args.fetched

    archive_data = load_json(input_path)
    if not archive_data:
        logger.error("未找到归档数据：%s", input_path)
        return 1
    status_updates: list[dict[str, Any]] = []
    if fetched_path and fetched_path.exists():
        fetched = load_json(fetched_path) or {}
        status_updates = fetched.get("statusUpdates") or []

    try:
        if args.arxiv:
            sync_arxiv_to_feishu_bitable(archive_data, status_updates=status_updates, dry_run=args.dry_run)
        else:
            sync_to_feishu_bitable(archive_data, status_updates=status_updates, dry_run=args.dry_run)
    except FatalPipelineError as exc:
        logger.error("[FATAL] %s", exc)
        sys.exit(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
