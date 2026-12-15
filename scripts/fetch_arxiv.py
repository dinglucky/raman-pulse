"""Independent arXiv (cond-mat.*) preprint fetcher, keyword pre-screener, Gemini analyzer, and isolated archiver.

Strictly isolated from the 20 peer-reviewed journals channel:
  - Sources: Official arXiv Atom API (https://export.arxiv.org/api/query) + optional official arXiv RSS
  - Scope: cond-mat.mtrl-sci, cond-mat.mes-hall, cond-mat.str-el, cond-mat.supr-con, cond-mat.other
  - Pre-screening: Physics & Raman keyword relevance scoring with configurable cap (--arxiv-limit, default 30)
  - Isolated ledger & archives:
      * data/arxiv_seen.json (deduped by versionless arXiv ID; silent v1 -> v2 pubStatus upgrade)
      * data/arxiv_archive/YYYY-MM-DD.json (immutable daily archive)
      * data/arxiv_latest.json, data/arxiv_index.json, data/arxiv_catalog_light.json
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

try:
    import feedparser
except ImportError:  # pragma: no cover
    feedparser = None  # type: ignore[assignment]

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None  # type: ignore[assignment]

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_gemini import (  # noqa: E402
    _create_genai_client,
    analyze_papers_with_pro,
    screen_candidates_with_flash,
    write_daily_archive,
)
from common import (  # noqa: E402
    ARXIV_ARCHIVE_DIR,
    ARXIV_CATALOG_LIGHT_PATH,
    ARXIV_CATEGORY_COLORS,
    ARXIV_COND_MAT_CATEGORIES,
    ARXIV_INDEX_PATH,
    ARXIV_LATEST_PATH,
    ARXIV_SEEN_PATH,
    DEFAULT_JOURNAL_COLOR,
    HTTP_TIMEOUT_SECONDS,
    TMP_ARXIV_FETCHED_PATH,
    TZ_CN,
    DataSourceFatalError,
    FatalPipelineError,
    GeminiFatalError,
    extract_first_author_lastname,
    format_arxiv_doi,
    load_arxiv_seen,
    load_env,
    load_json,
    normalize_arxiv_id,
    normalize_pub_status,
    normalize_title,
    now_cn,
    now_cn_iso,
    parse_arxiv_id,
    pub_status_rank,
    save_arxiv_seen,
    save_json,
    setup_logging,
    strip_html,
    today_cn_str,
)
from fetch_papers import build_http_session, is_noise_paper, request_with_retry  # noqa: E402

logger = setup_logging("ramanpulse.arxiv")

ARXIV_ATOM_API = "https://export.arxiv.org/api/query"
ARXIV_RSS_URL = "https://rss.arxiv.org/rss/" + "+".join(ARXIV_COND_MAT_CATEGORIES)

ATOM_NS = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"

def _resolve_default_arxiv_limit() -> int:
    load_env()
    raw = os.getenv("ARXIV_LIMIT", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return 12


DEFAULT_ARXIV_LIMIT = _resolve_default_arxiv_limit()

# ==========================================
# Gemini System Prompt for arXiv Channel (100% aligned with A/B categories & Raman 3-role redlines)
# ==========================================
ARXIV_GEMINI_SYSTEM_PROMPT = """你是一位顶级的凝聚态物理与拉曼光谱（Raman Spectroscopy）科研文献分类与深度解析专家。
你的任务是读取自动化采集管线从官方 arXiv 凝聚态子库（cond-mat.mtrl-sci / cond-mat.mes-hall / cond-mat.str-el / cond-mat.supr-con / cond-mat.other）预筛出的最新预印本元数据（标题、作者、版本号、学科分类、摘要），完成精准分类、拉曼研究类型判定、深度物理剖析与打分，并输出严格的 JSON 结构化数据供前端雷达面板（RamanPulse · arXiv 预印本频道）展示。

### 〇、arXiv 预印本频道专属元数据规范
- 保留输入中的学科字段：`journal` 格式为 `arXiv · cond-mat.xxx`，`journalGroup` 为 `cond-mat.xxx`；
- 保留输入中的预印本版本状态：`pubStatus` 格式为 `"预印本 v1"`、`"预印本 v2"` 等；
- 保留输入中的 `doi` 字段（格式为 `arXiv:XXXX.XXXXX`）。

### 一、论文双维度分类系统
#### A. 凝聚态物理分类（cmpCategories，可多选 1~3 项，必须严格从下列选项中选择）
- 二维材料与范德华异质结构
- 莫尔超晶格
- 声子与晶格动力学
- 磁性与自旋电子学
- 超导
- 拓扑物态
- 电荷密度波
- 铁电与多铁材料
- 激子绝缘体
- 量子输运与STM

#### B. 拉曼光谱重点分类（独立 Raman 专题分类器）
**重点监测英文关键词：**
Raman spectroscopy、Raman scattering、Resonance Raman、Polarized Raman、Low-frequency Raman、Interlayer phonons、Davydov splitting、Phonon modes、Raman tensor、Electron-phonon coupling、Spin-phonon coupling、Chiral phonons、Double-magnon scattering、SERS、TERS、Plasmon-enhanced Raman。

**拉曼细分专题（ramanCategories，必须严格从下列选项中选择；仅讨论/提及拉曼的非拉曼研究必须输出空数组 []）：**
1. 二维材料拉曼光谱
2. 莫尔体系与层间声子
3. 声子与电子-声子耦合
4. 手性声子
5. 磁性拉曼散射
6. 超导相关拉曼研究
7. SERS与TERS
8. 拉曼光谱新技术与仪器方法

### 二、严格区分三类拉曼研究角色（ramanRole，禁止仅凭关键词命中即判定！）
你必须通读摘要与方法描述，严格区分以下三类：
- "experimental"（实验拉曼）：预印本实际使用拉曼光谱开展实验表征与物理探测（如低频层间模、软模、磁拉曼、共振拉曼、TERS 等）。通常 ramanScore ∈ [8.0, 10.0]。
- "theoretical"（理论拉曼计算）：预印本未做拉曼实验，而是通过第一性原理（DFPT/DFT）、对称性群论或模型哈密顿量预测/计算拉曼张量、声子选择定则、拉曼散射截面或手性声子响应。通常 ramanScore ∈ [7.5, 9.5]。
- "mention"（仅讨论/提及拉曼）：预印本没有实际使用拉曼光谱开展实验或理论计算，仅在背景讨论或样品制备中顺带提及拉曼，或完全未涉及拉曼但属于高质量凝聚态物理前沿。必须标记为 "mention"，ramanScore ≤ 5.0，ramanCategories 置空 []，且绝对禁止强行生成拉曼实验结果（ramanFeature 必须设为 null）！

### 三、两大核心解析板块写作规范（极其重要）
1. 【核心机制与创新】（mechanism）：
   - 概述论文所研究的核心科学问题；
   - 阐明关键物理机制及其作用过程；
   - 指出作者相较于已有研究取得的主要突破，以及该发现对相关物理体系的科学意义。
2. 【拉曼关键特征】（ramanFeature）：
   - 仅当 ramanRole 为 "experimental" 或 "theoretical" 时生成（理论计算论文必须明确声明为理论预测/计算，不可冒充实验结果）；
   - 指出论文关注的主要拉曼振动模式及其特征峰；
   - 重点描述峰位、强度、线宽、分裂、偏振选择定则等关键变化及其调控依赖性（温度、压力、电场、转角、磁场、激发波长等）；
   - 核心要求：绝对不要停留在描述“拉曼峰发生了什么变化”，必须深入解释“为什么发生这种变化”（反映的声子动力学、非谐散射、电子-声子耦合、自旋-声子耦合或其他微观物理过程），以及“这种变化揭示了什么新的物理信息”！
   - 若 ramanRole 为 "mention"：严禁强行生成或脑补实验结果，ramanFeature 必须返回 null，仅在 ramanMentionNote 中用 1 句话客观说明正文如何提及拉曼（或说明该文为非拉曼凝聚态专题）。

### 四、语言、元数据与防幻觉规范
1. 严格简体中文：所有中文输出字段必须统一使用规范简体中文，严禁混用繁体字或异体字；化学式与声子模式使用规范 HTML 上下标（如 3R-MoS<sub>2</sub>, A<sub>1g</sub>, cm<sup>-1</sup>）。
2. 标题顺序：完整保留英文原标题 title_en（主标题展示），提供精炼学术简体中文译名 title_zh（副标题展示）。
3. 见刊状态（pubStatus）：准确保留输入中的预印本版本号（如 "预印本 v1"、"预印本 v2"）。
4. 一作与通讯作者提取（严格防幻觉）：准确提取 first_authors（含 co_first）与 corresponding_authors；arXiv 元数据通常未明确标注通讯作者，严禁编造，请在 affiliation 中注明 "需全文确认（通常为末位作者）"。
"""


# ==========================================
# Keyword Pre-Screening & Scoring Rules
# ==========================================
_DIRECT_RAMAN_PATTERNS = [
    r"\braman\b",
    r"raman\s+spectroscop",
    r"raman\s+scatter",
    r"polarized\s+raman",
    r"resonance\s+raman",
    r"resonant\s+raman",
    r"low[- ]frequency\s+raman",
    r"magneto[- ]raman",
    r"helicity[- ]resolved\s+raman",
    r"angle[- ]resolved\s+raman",
    r"raman\s+tensor",
    r"electronic\s+raman",
    r"stimulated\s+raman",
    r"tip[- ]enhanced\s+raman",
    r"surface[- ]enhanced\s+raman",
    r"\bters\b",
    r"\bsers\b",
]
_DIRECT_RAMAN_RE = re.compile("|".join(_DIRECT_RAMAN_PATTERNS), re.IGNORECASE)

_PHONON_COLLECTIVE_PATTERNS = [
    r"interlayer\s+(?:phonon|shear|breathing)",
    r"(?:shear|breathing)\s+mode",
    r"chiral\s+phonon",
    r"phonon\s+(?:chirality|angular\s+momentum|zeeman|hall)",
    r"davydov\s+splitting",
    r"electron[- ]phonon\s+coupling",
    r"spin[- ]phonon\s+coupling",
    r"exciton[- ]phonon",
    r"magnon[- ]phonon",
    r"double[- ]magnon|two[- ]magnon",
    r"soft\s+mode|phonon\s+softening|kohn\s+anomaly",
    r"higgs\s+mode|leggett\s+mode|amplitude\s+mode",
    r"optical\s+phonon|phonon\s+mode|phonon\s+dispersion|lattice\s+dynamics",
    r"brillouin\s+scattering|inelastic\s+light\s+scattering",
]
_PHONON_COLLECTIVE_RE = re.compile("|".join(_PHONON_COLLECTIVE_PATTERNS), re.IGNORECASE)

_CORE_CMP_SYSTEM_PATTERNS = [
    r"van\s+der\s+waals|2d\s+material|two[- ]dimensional",
    r"moir[eé]|twisted\s+bilayer|twisted\s+multilayer|heterobilayer|superlattice",
    r"monolayer|bilayer|few[- ]layer",
    r"graphene|dichalcogenide|\btmds?\b|mos2|wse2|ws2|mose2|mote2|wte2|nbse2|tase2|tise2",
    r"cri3|crbr3|crcl3|crsbr|crocl|vocl|fe3gete2|fegate|mps3|mnps3|feps3|nips3|rucl3",
    r"kagome|av3sb5|kv3sb5|csv3sb5|rbv3sb5|fegs|co3sn2s2",
    r"nickelate|la3ni2o7|la4ni3o10|cuprate|fe\(se,te\)|fese",
    r"sliding\s+ferroelectr|ferroelectr|multiferroic|antiferroelectr",
    r"charge\s+density\s+wave|\bcdw\b|pair\s+density\s+wave",
    r"exciton(?:ic)?\s+insulator|ta2nise5|1t-tise2",
    r"fractional\s+chern|chern\s+insulator|quantum\s+anomalous\s+hall|topological\s+insulator|weyl\s+semimetal",
    r"altermagnet|skyrmion|magnon|spin\s+liquid|kitaev",
    r"unconventional\s+superconduct|superconduct",
    r"scanning\s+tunneling|\bstm\b|\barpes\b",
]
_CORE_CMP_SYSTEM_RE = re.compile("|".join(_CORE_CMP_SYSTEM_PATTERNS), re.IGNORECASE)

_LOW_RELEVANCE_PATTERNS = [
    r"\bgranular\s+flow\b",
    r"\btraffic\s+flow\b",
    r"\bpedestrian\b",
    r"\bportfolio\b",
    r"\bfinancial\s+market\b",
    r"\bcement\s+paste\b",
    r"\bconcrete\b",
    r"\bsteel\s+corrosion\b",
]
_LOW_RELEVANCE_RE = re.compile("|".join(_LOW_RELEVANCE_PATTERNS), re.IGNORECASE)


def score_arxiv_candidate(rec: dict[str, Any]) -> float:
    """Compute condensed-matter & Raman relevance pre-screening score for an arXiv record."""
    title = rec.get("title") or ""
    abstract = rec.get("abstract") or ""
    cat = rec.get("journalGroup") or ""

    score = 0.0

    # 1. Direct Raman spectroscopy hits (highest priority)
    title_raman = _DIRECT_RAMAN_RE.findall(title)
    abs_raman = _DIRECT_RAMAN_RE.findall(abstract)
    if title_raman:
        score += 24.0 + min(len(title_raman) * 3.0, 9.0)
    if abs_raman:
        score += 14.0 + min(len(abs_raman) * 2.0, 8.0)

    # 2. Phonon & collective excitation hits
    title_ph = _PHONON_COLLECTIVE_RE.findall(title)
    abs_ph = _PHONON_COLLECTIVE_RE.findall(abstract)
    if title_ph:
        score += 10.0 + min(len(title_ph) * 2.0, 6.0)
    if abs_ph:
        score += 5.0 + min(len(abs_ph) * 1.5, 6.0)

    # 3. Core CMP frontier systems & quantum phases
    title_cmp = _CORE_CMP_SYSTEM_RE.findall(title)
    abs_cmp = _CORE_CMP_SYSTEM_RE.findall(abstract)
    if title_cmp:
        score += 5.0 + min(len(title_cmp) * 1.5, 6.0)
    if abs_cmp:
        score += 2.5 + min(len(abs_cmp) * 0.8, 4.5)

    # Slight category tie-breaker towards core hard-condensed-matter sub-archives
    if cat in ("cond-mat.mtrl-sci", "cond-mat.mes-hall", "cond-mat.str-el", "cond-mat.supr-con"):
        score += 1.0

    # Penalty for non-quantum/macroscopic engineering topics
    blob = f"{title} {abstract}"
    if _LOW_RELEVANCE_RE.search(blob) and not (title_raman or abs_raman):
        score -= 12.0

    return round(score, 2)


def preselect_arxiv_candidates(
    candidates: list[dict[str, Any]],
    arxiv_limit: int = DEFAULT_ARXIV_LIMIT,
    debug_limit: int = 0,
) -> list[dict[str, Any]]:
    """Score and rank arXiv candidates, keeping top relevant papers up to effective limit."""
    if not candidates:
        return []

    for c in candidates:
        c["_preScore"] = score_arxiv_candidate(c)

    ranked = sorted(
        candidates,
        key=lambda c: (float(c.get("_preScore") or 0.0), c.get("date") or "", c.get("arxivId") or ""),
        reverse=True,
    )

    # Filter out negative-scored noise if positive candidates exist
    positive = [c for c in ranked if float(c.get("_preScore") or 0.0) > 0.0]
    pool = positive if positive else ranked

    effective_cap = debug_limit if (debug_limit and debug_limit > 0) else arxiv_limit
    if effective_cap and effective_cap > 0 and len(pool) > effective_cap:
        deferred_count = len(pool) - effective_cap
        raman_hits = sum(1 for c in pool[:effective_cap] if float(c.get("_preScore") or 0.0) >= 14.0)
        logger.info(
            "arXiv 关键词防爆量预筛：%d 篇新增候选 -> 保留 Top %d 篇送审（高权重拉曼/声子命中 %d 篇）；"
            "其余 %d 篇未入围候选不写入 arxiv_seen.json，留待次日滑动窗口自动补抓",
            len(candidates),
            effective_cap,
            raman_hits,
            deferred_count,
        )
        return pool[:effective_cap]

    return pool


# ==========================================
# Atom XML & RSS Parsing for arXiv
# ==========================================
def _parse_iso_dt(raw: str | None) -> datetime | None:
    if not raw:
        return None
    s = str(raw).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(s).astimezone(TZ_CN)
    except ValueError:
        return None


def resolve_cond_mat_category(primary_cat: str, all_cats: list[str]) -> str:
    """Resolve canonical cond-mat category among the 5 monitored cond-mat sub-disciplines."""
    p = (primary_cat or "").strip()
    if p in ARXIV_COND_MAT_CATEGORIES:
        return p
    for c in all_cats:
        c_clean = (c or "").strip()
        if c_clean in ARXIV_COND_MAT_CATEGORIES:
            return c_clean
    return ""


def parse_arxiv_atom_xml(xml_bytes: bytes | str) -> list[dict[str, Any]]:
    """Parse official arXiv Atom API XML response into normalized candidate records."""
    if not xml_bytes:
        return []
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        logger.warning("解析 arXiv Atom XML 失败：%s", exc)
        return []

    records: list[dict[str, Any]] = []
    for entry in root.findall(f"{ATOM_NS}entry"):
        raw_id = (entry.findtext(f"{ATOM_NS}id") or "").strip()
        base_id, version = parse_arxiv_id(raw_id)
        if not base_id:
            continue

        title_raw = entry.findtext(f"{ATOM_NS}title") or ""
        title = re.sub(r"\s+", " ", strip_html(title_raw)).strip()
        if not title or is_noise_paper(title):
            continue

        summary_raw = entry.findtext(f"{ATOM_NS}summary") or ""
        abstract = re.sub(r"\s+", " ", strip_html(summary_raw)).strip()

        prim_el = entry.find(f"{ARXIV_NS}primary_category")
        primary_cat = prim_el.attrib.get("term", "") if prim_el is not None else ""
        all_cats = [
            cat_el.attrib.get("term", "")
            for cat_el in entry.findall(f"{ATOM_NS}category")
            if cat_el.attrib.get("term")
        ]
        resolved_cat = resolve_cond_mat_category(primary_cat, all_cats)
        if not resolved_cat:
            continue

        pub_dt = _parse_iso_dt(entry.findtext(f"{ATOM_NS}published"))
        upd_dt = _parse_iso_dt(entry.findtext(f"{ATOM_NS}updated")) or pub_dt
        effective_dt = upd_dt or pub_dt or now_cn()
        date_str = (pub_dt or effective_dt).strftime("%Y-%m-%d")

        authors: list[dict[str, Any]] = []
        for idx, auth_el in enumerate(entry.findall(f"{ATOM_NS}author")):
            name = re.sub(r"\s+", " ", (auth_el.findtext(f"{ATOM_NS}name") or "")).strip()
            if not name:
                continue
            affs = [
                re.sub(r"\s+", " ", (aff_el.text or "")).strip()
                for aff_el in auth_el.findall(f"{ARXIV_NS}affiliation")
                if (aff_el.text or "").strip()
            ]
            authors.append(
                {
                    "name": name,
                    "given": "",
                    "family": "",
                    "affiliations": affs,
                    "sequence": "first" if idx == 0 else "additional",
                    "isCorresponding": False,
                }
            )

        comment = re.sub(r"\s+", " ", (entry.findtext(f"{ARXIV_NS}comment") or "")).strip()
        pub_status = f"预印本 v{version}"
        doi_str = format_arxiv_doi(base_id)
        abs_url = f"https://arxiv.org/abs/{base_id}"

        records.append(
            {
                "isArxiv": True,
                "arxivId": base_id,
                "version": version,
                "doi": doi_str,
                "url": abs_url,
                "title": title,
                "journal": f"arXiv · {resolved_cat}",
                "journalGroup": resolved_cat,
                "journalColor": ARXIV_CATEGORY_COLORS.get(resolved_cat, DEFAULT_JOURNAL_COLOR),
                "primaryCategory": primary_cat or resolved_cat,
                "categories": all_cats,
                "date": date_str,
                "publishedIso": pub_dt.isoformat() if pub_dt else "",
                "updatedIso": upd_dt.isoformat() if upd_dt else "",
                "_publishedDt": pub_dt,
                "_updatedDt": upd_dt,
                "pubStatus": pub_status,
                "abstract": abstract,
                "authors": authors,
                "comment": comment,
                "sources": ["arxiv_atom"],
            }
        )
    return records


def fetch_arxiv_atom_batches(
    session: requests.Session,
    days: int = 3,
    health_stats: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Query official arXiv Atom API for recent cond-mat submissions + targeted Raman/phonon updates."""
    cat_clause = " OR ".join(f"cat:{c}" for c in ARXIV_COND_MAT_CATEGORIES)
    records: list[dict[str, Any]] = []

    # Batch 1: Broad recent submissions across the 5 cond-mat categories.
    # Paginate up to 2 pages x 180 (= 360 entries, ~3s per page << 10s timeout) so Wednesday's
    # submissions never push Tuesday's giant weekend-accumulated batch off the page boundary.
    page_size = 180
    max_pages = 1 if days <= 1 else 2
    early_stop_cutoff = now_cn() - timedelta(days=max(days, 1) + 4)

    for page_idx in range(max_pages):
        params_broad = {
            "search_query": f"({cat_clause})",
            "sortBy": "submittedDate",
            "sortOrder": "descending",
            "start": page_idx * page_size,
            "max_results": page_size,
        }
        if health_stats is not None:
            health_stats["atom_attempted"] = health_stats.get("atom_attempted", 0) + 1
        resp_page = request_with_retry(
            session,
            ARXIV_ATOM_API,
            params=params_broad,
            timeout=HTTP_TIMEOUT_SECONDS,
            max_retries=1,
            source_label=f"arXiv:Atom:Broad:p{page_idx + 1}",
        )
        if not resp_page or not resp_page.content:
            break
        if health_stats is not None:
            health_stats["atom_ok"] = health_stats.get("atom_ok", 0) + 1
        batch_page = parse_arxiv_atom_xml(resp_page.content)
        records.extend(batch_page)
        logger.info("arXiv Atom 主查询 (第 %d 页) 返回 %d 条凝聚态预印本记录", page_idx + 1, len(batch_page))

        if len(batch_page) < page_size // 2:
            break
        page_pub_dts = [r["_publishedDt"] for r in batch_page if isinstance(r.get("_publishedDt"), datetime)]
        if page_pub_dts and min(page_pub_dts) < early_stop_cutoff:
            break
        if page_idx + 1 < max_pages:
            time.sleep(3.0)

    # Polite 3-second pause recommended by arXiv API Terms of Use
    time.sleep(3.0)

    # Batch 2: Targeted Raman/phonon & recent version updates (catches v1->v2 upgrades & 100% Raman recall)
    raman_clause = (
        'all:Raman OR ti:phonon OR abs:"chiral phonon" OR abs:"interlayer phonon" '
        "OR ti:TERS OR ti:SERS OR ti:magnon"
    )
    params_targeted = {
        "search_query": f"({cat_clause}) AND ({raman_clause})",
        "sortBy": "lastUpdatedDate",
        "sortOrder": "descending",
        "start": 0,
        "max_results": 100,
    }
    if health_stats is not None:
        health_stats["atom_attempted"] = health_stats.get("atom_attempted", 0) + 1
    resp2 = request_with_retry(
        session,
        ARXIV_ATOM_API,
        params=params_targeted,
        timeout=HTTP_TIMEOUT_SECONDS,
        max_retries=1,
        source_label="arXiv:Atom:RamanTargeted",
    )
    if resp2 and resp2.content:
        if health_stats is not None:
            health_stats["atom_ok"] = health_stats.get("atom_ok", 0) + 1
        batch2 = parse_arxiv_atom_xml(resp2.content)
        records.extend(batch2)
        logger.info("arXiv Atom 拉曼/声子专项与版本更新查询返回 %d 条记录", len(batch2))

    return records


def fetch_arxiv_rss(
    session: requests.Session,
    health_stats: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Optional supplementary fetch from official daily arXiv RSS feed."""
    if feedparser is None:
        return []
    if health_stats is not None:
        health_stats["rss_attempted"] = health_stats.get("rss_attempted", 0) + 1
    resp = request_with_retry(
        session,
        ARXIV_RSS_URL,
        timeout=HTTP_TIMEOUT_SECONDS,
        max_retries=1,
        source_label="arXiv:RSS",
    )
    if not resp or not resp.content:
        return []
    if health_stats is not None:
        health_stats["rss_ok"] = health_stats.get("rss_ok", 0) + 1
    parsed = feedparser.parse(resp.content)
    entries = parsed.get("entries") or []
    records: list[dict[str, Any]] = []

    for entry in entries:
        raw_id = str(entry.get("id") or entry.get("link") or "")
        base_id, ver_from_id = parse_arxiv_id(raw_id)
        if not base_id:
            continue

        # arXiv RSS announce_type / title or summary sometimes notes replace v2
        announce_type = str(entry.get("arxiv_announce_type") or "").lower()
        version = ver_from_id
        if version == 1 and "replace" in announce_type:
            m_v = re.search(r"v(\d+)", str(entry.get("id") or "") + " " + str(entry.get("title") or ""))
            version = int(m_v.group(1)) if m_v else 2

        tags = [str(t.get("term") or "") for t in (entry.get("tags") or []) if isinstance(t, dict)]
        resolved_cat = resolve_cond_mat_category(tags[0] if tags else "", tags)
        if not resolved_cat:
            continue

        title = strip_html(entry.get("title") or "")
        # Clean legacy arXiv RSS "(arXiv:xxxx.xxxxxv1 [cond-mat.mtrl-sci])" suffix if present
        title = re.sub(r"\s*\(arXiv:\d{4}\.\d{4,5}v?\d*\s*\[[^\]]+\][^)]*\)\s*$", "", title).strip()
        if not title or is_noise_paper(title):
            continue

        summary = strip_html(entry.get("summary") or entry.get("description") or "")
        summary = re.sub(r"^arXiv:\S+\s+Announce\s+Type:\s+\S+\s+Abstract:\s*", "", summary, flags=re.IGNORECASE).strip()

        authors: list[dict[str, Any]] = []
        if entry.get("authors"):
            for a in entry["authors"]:
                for nm in re.split(r",\s*", strip_html(a.get("name", ""))):
                    if nm.strip():
                        authors.append({"name": nm.strip(), "given": "", "family": "", "affiliations": [], "isCorresponding": False})
        elif entry.get("author"):
            for nm in re.split(r",\s*", strip_html(entry.get("author", ""))):
                if nm.strip():
                    authors.append({"name": nm.strip(), "given": "", "family": "", "affiliations": [], "isCorresponding": False})

        pub_dt = now_cn()
        if entry.get("published_parsed"):
            try:
                pub_dt = datetime(*entry["published_parsed"][:6], tzinfo=timezone.utc).astimezone(TZ_CN)
            except (TypeError, ValueError):
                pass

        records.append(
            {
                "isArxiv": True,
                "arxivId": base_id,
                "version": version,
                "doi": format_arxiv_doi(base_id),
                "url": f"https://arxiv.org/abs/{base_id}",
                "title": title,
                "journal": f"arXiv · {resolved_cat}",
                "journalGroup": resolved_cat,
                "journalColor": ARXIV_CATEGORY_COLORS.get(resolved_cat, DEFAULT_JOURNAL_COLOR),
                "primaryCategory": resolved_cat,
                "categories": tags,
                "date": pub_dt.strftime("%Y-%m-%d"),
                "publishedIso": pub_dt.isoformat(),
                "updatedIso": pub_dt.isoformat(),
                "_publishedDt": pub_dt,
                "_updatedDt": pub_dt,
                "pubStatus": f"预印本 v{version}",
                "abstract": summary,
                "authors": authors,
                "comment": "",
                "sources": ["arxiv_rss"],
            }
        )
    if records:
        logger.info("arXiv 官方每日 RSS 返回 %d 条凝聚态记录", len(records))
    return records


# ==========================================
# Fusion, Date Window Filtering & Isolated Dedup
# ==========================================
def fuse_arxiv_records(raw_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fuse duplicate arXiv records across Atom queries and RSS by versionless arXiv ID."""
    by_id: dict[str, dict[str, Any]] = {}
    for rec in raw_records:
        base_id = normalize_arxiv_id(rec.get("arxivId") or rec.get("doi") or rec.get("url"))
        if not base_id:
            continue
        rec["arxivId"] = base_id
        rec["doi"] = format_arxiv_doi(base_id)
        rec["url"] = f"https://arxiv.org/abs/{base_id}"
        ver = max(1, int(rec.get("version") or pub_status_rank(rec.get("pubStatus"))))
        rec["version"] = ver
        rec["pubStatus"] = f"预印本 v{ver}"

        if base_id not in by_id:
            by_id[base_id] = dict(rec)
            continue

        cur = by_id[base_id]
        # Prefer Atom record over RSS for richer affiliations & exact version/timestamps
        if "arxiv_atom" in (rec.get("sources") or []) and "arxiv_atom" not in (cur.get("sources") or []):
            merged = dict(rec)
            for s in cur.get("sources") or []:
                if s not in merged["sources"]:
                    merged["sources"].append(s)
            if cur["version"] > merged["version"]:
                merged["version"] = cur["version"]
                merged["pubStatus"] = f"预印本 v{cur['version']}"
            by_id[base_id] = merged
            continue

        if ver > int(cur.get("version") or 1):
            cur["version"] = ver
            cur["pubStatus"] = f"预印本 v{ver}"
        if len(rec.get("abstract") or "") > len(cur.get("abstract") or ""):
            cur["abstract"] = rec["abstract"]
        if len(rec.get("authors") or []) > len(cur.get("authors") or []):
            cur["authors"] = rec["authors"]
        elif any(a.get("affiliations") for a in (rec.get("authors") or [])) and not any(
            a.get("affiliations") for a in (cur.get("authors") or [])
        ):
            cur["authors"] = rec["authors"]
        for s in rec.get("sources") or []:
            if s not in cur["sources"]:
                cur["sources"].append(s)

    return list(by_id.values())


def filter_and_deduplicate_arxiv(
    fused_records: list[dict[str, Any]],
    arxiv_seen: dict[str, Any],
    days: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, int]:
    """Apply date window + isolated arxiv_seen.json dedup & v1->v2 silent upgrade tracking.

    Returns: (new_candidates, status_updates, intercepted_count, in_window_total)
    """
    by_arxiv_id: dict[str, dict[str, Any]] = arxiv_seen.get("byArxivId") or {}

    # Anchor cutoff to latest feed timestamp if local clock differs or falls on an arXiv weekend pause
    all_dts = [
        dt
        for r in fused_records
        for dt in (r.get("_updatedDt"), r.get("_publishedDt"))
        if isinstance(dt, datetime)
    ]
    local_now = now_cn()
    if all_dts:
        max_feed_dt = max(all_dts)
        # If local clock is >5 days ahead of arXiv server or on weekend freeze, anchor to max_feed_dt
        anchor_dt = max_feed_dt if (local_now - max_feed_dt) > timedelta(days=2) else local_now
    else:
        anchor_dt = local_now

    # arXiv Atom <published>/<updated> stores the author's UTC submission time, NOT the announcement date.
    # Tuesday's peak batch announces submissions from Fri 14:00 EST (Sat 03:00 BJT) -> Mon 14:00 EST (Tue 03:00 BJT),
    # which are already 3-5+ calendar days old when Tuesday/Wednesday/Thursday 07:15 BJT crons run (--days 3).
    # Grant +3 grace days on Mon-Thu (spanning the 3-day Fri->Mon announcement freeze) and +2 on Fri-Sun
    # so papers truncated by ARXIV_LIMIT on Tuesday peak remain inside the window on Wednesday/Thursday catch-up.
    weekend_grace = 3 if anchor_dt.weekday() in (0, 1, 2, 3) else 2
    cutoff_dt = anchor_dt - timedelta(days=max(days, 1) + weekend_grace)
    max_age_new_submission_dt = anchor_dt - timedelta(days=max(days, 1) + weekend_grace + 10)

    new_candidates: list[dict[str, Any]] = []
    status_updates: list[dict[str, Any]] = []
    seen_update_ids: set[str] = set()
    intercepted = 0
    in_window_total = 0

    for rec in fused_records:
        base_id = rec["arxivId"]
        ver = int(rec.get("version") or 1)
        pub_dt: datetime | None = rec.get("_publishedDt")
        upd_dt: datetime | None = rec.get("_updatedDt") or pub_dt

        # 1. Always check arxiv_seen.json FIRST so v1 -> v2 upgrades on previously archived papers are caught
        matched = by_arxiv_id.get(base_id)
        if matched is not None:
            if upd_dt is None or upd_dt >= cutoff_dt:
                in_window_total += 1
            intercepted += 1
            if matched.get("selected"):
                old_ver = int(matched.get("version") or pub_status_rank(matched.get("pubStatus")))
                if ver > old_ver and base_id not in seen_update_ids:
                    seen_update_ids.add(base_id)
                    status_updates.append(
                        {
                            "arxivId": base_id,
                            "doi": format_arxiv_doi(base_id),
                            "archiveDate": matched.get("archiveDate") or "",
                            "oldStatus": matched.get("pubStatus") or f"预印本 v{old_ver}",
                            "newStatus": f"预印本 v{ver}",
                            "newVersion": ver,
                            "newStatusRank": ver,
                            "journal": rec.get("journal", ""),
                            "titleEn": rec.get("title", ""),
                        }
                    )
            continue

        # 2. For unseen records, keep papers submitted/announced within the date window
        #    (exclude old 2022-2025 papers that merely got a minor v3/v4 replacement today)
        if upd_dt is not None and upd_dt < cutoff_dt:
            continue
        if pub_dt is not None and pub_dt < max_age_new_submission_dt:
            continue

        in_window_total += 1
        clean_rec = {k: v for k, v in rec.items() if not k.startswith("_")}
        clean_rec["titleNormalized"] = normalize_title(clean_rec.get("title", ""))
        clean_rec["firstAuthorLastName"] = extract_first_author_lastname(clean_rec.get("authors"))
        new_candidates.append(clean_rec)

    return new_candidates, status_updates, intercepted, in_window_total


# ==========================================
# Isolated Silent Status Patching & Ledger Update
# ==========================================
def apply_arxiv_silent_status_updates(
    status_updates: list[dict[str, Any]],
    archive_dir: Path = ARXIV_ARCHIVE_DIR,
    seen_path: Path = ARXIV_SEEN_PATH,
    latest_path: Path = ARXIV_LATEST_PATH,
    catalog_path: Path = ARXIV_CATALOG_LIGHT_PATH,
) -> int:
    """Silently patch pubStatus (e.g. 预印本 v1 -> 预印本 v2) across isolated arXiv files without calling Gemini."""
    if not status_updates:
        return 0

    arxiv_seen = load_arxiv_seen(seen_path)
    by_id = arxiv_seen["byArxivId"]

    updates_by_date: dict[str, dict[str, str]] = {}
    all_upd_map: dict[str, str] = {}
    for upd in status_updates:
        aid = normalize_arxiv_id(upd.get("arxivId") or upd.get("doi"))
        if not aid:
            continue
        new_st = normalize_pub_status(upd.get("newStatus"))
        all_upd_map[aid] = new_st
        arch_date = upd.get("archiveDate") or ""
        if arch_date:
            updates_by_date.setdefault(arch_date, {})[aid] = new_st

    patched_count = 0

    # 1. Patch affected daily archive files in data/arxiv_archive/
    for arch_date, id_map in updates_by_date.items():
        arch_file = archive_dir / f"{arch_date}.json"
        if not arch_file.exists():
            continue
        arch_data = load_json(arch_file)
        if not arch_data or "papers" not in arch_data:
            continue
        changed = False
        for p in arch_data["papers"]:
            pid = normalize_arxiv_id(p.get("doi") or p.get("url"))
            if pid in id_map and p.get("pubStatus") != id_map[pid]:
                p["pubStatus"] = id_map[pid]
                changed = True
                patched_count += 1
        if changed:
            save_json(arch_file, arch_data)
            logger.info("静默更新 arXiv 历史归档 %s 中 %d 篇预印本版本状态", arch_file.name, len(id_map))

    # 2. Patch data/arxiv_latest.json
    if latest_path.exists():
        latest_data = load_json(latest_path)
        if latest_data and "papers" in latest_data:
            changed = False
            for p in latest_data["papers"]:
                pid = normalize_arxiv_id(p.get("doi") or p.get("url"))
                if pid in all_upd_map and p.get("pubStatus") != all_upd_map[pid]:
                    p["pubStatus"] = all_upd_map[pid]
                    changed = True
            if changed:
                save_json(latest_path, latest_data)

    # 3. Patch data/arxiv_catalog_light.json
    if catalog_path.exists():
        catalog = load_json(catalog_path, default=[])
        if isinstance(catalog, list):
            changed = False
            for item in catalog:
                cid = normalize_arxiv_id(item.get("doi") or item.get("url"))
                if cid in all_upd_map and item.get("pubStatus") != all_upd_map[cid]:
                    item["pubStatus"] = all_upd_map[cid]
                    changed = True
            if changed:
                save_json(catalog_path, catalog)

    # 4. Update data/arxiv_seen.json
    for upd in status_updates:
        aid = normalize_arxiv_id(upd.get("arxivId") or upd.get("doi"))
        if aid in by_id:
            new_st = normalize_pub_status(upd["newStatus"])
            ver = pub_status_rank(new_st)
            by_id[aid]["pubStatus"] = new_st
            by_id[aid]["version"] = ver
            by_id[aid]["statusRank"] = ver
    save_arxiv_seen(arxiv_seen, seen_path)

    return patched_count


def update_arxiv_seen_ledger(
    selected_papers: list[dict[str, Any]],
    rejected_candidates: list[dict[str, Any]],
    archive_date: str,
    seen_path: Path = ARXIV_SEEN_PATH,
    failed_arxiv_ids: set[str] | None = None,
) -> None:
    """Record ONLY successfully Gemini-processed or explicitly rejected arXiv papers in data/arxiv_seen.json."""
    blocked_ids = {normalize_arxiv_id(a) for a in (failed_arxiv_ids or set()) if normalize_arxiv_id(a)}
    arxiv_seen = load_arxiv_seen(seen_path)
    by_id = arxiv_seen["byArxivId"]
    now_str = now_cn_iso()

    for p in selected_papers:
        aid = normalize_arxiv_id(p.get("doi") or p.get("url"))
        if not aid or aid in blocked_ids:
            continue
        pub_status = normalize_pub_status(p.get("pubStatus") or "预印本 v1")
        ver = pub_status_rank(pub_status)
        by_id[aid] = {
            "arxivId": aid,
            "doi": format_arxiv_doi(aid),
            "version": ver,
            "pubStatus": pub_status,
            "statusRank": ver,
            "titleNormalized": normalize_title(p.get("titleEn", "")),
            "journal": p.get("journal", ""),
            "journalGroup": p.get("journalGroup", ""),
            "archiveDate": archive_date,
            "firstSeenAt": by_id.get(aid, {}).get("firstSeenAt") or now_str,
            "selected": True,
        }

    for c in rejected_candidates:
        aid = normalize_arxiv_id(c.get("arxivId") or c.get("doi") or c.get("url"))
        if not aid or aid in blocked_ids:
            continue
        if aid in by_id and by_id[aid].get("selected"):
            continue
        pub_status = normalize_pub_status(c.get("pubStatus") or "预印本 v1")
        ver = pub_status_rank(pub_status)
        by_id[aid] = {
            "arxivId": aid,
            "doi": format_arxiv_doi(aid),
            "version": ver,
            "pubStatus": pub_status,
            "statusRank": ver,
            "titleNormalized": normalize_title(c.get("title", "")),
            "journal": c.get("journal", ""),
            "journalGroup": c.get("journalGroup", ""),
            "archiveDate": "",
            "firstSeenAt": by_id.get(aid, {}).get("firstSeenAt") or now_str,
            "selected": False,
        }

    save_arxiv_seen(arxiv_seen, seen_path)


# ==========================================
# Orchestrators: Fetch + Analyze + Archive
# ==========================================
def fetch_and_deduplicate_arxiv(
    days: int = 3,
    arxiv_limit: int = DEFAULT_ARXIV_LIMIT,
    limit: int = 0,
    run_date: str | None = None,
    use_rss: bool = True,
    output_path: Path | None = TMP_ARXIV_FETCHED_PATH,
) -> dict[str, Any]:
    """Fetch cond-mat.* preprints, deduplicate against arxiv_seen.json, and pre-screen top candidates."""
    load_env()
    target_date = run_date or today_cn_str()
    mailto = os.getenv("CROSSREF_MAILTO", "ramanpulse@example.com").strip() or "ramanpulse@example.com"

    session = build_http_session(mailto)
    health_stats = {"atom_attempted": 0, "atom_ok": 0, "rss_attempted": 0, "rss_ok": 0}
    logger.info(
        "开始抓取 arXiv 凝聚态预印本频道（分类=%s，窗口=%d 天，HTTP timeout=%ds）...",
        ", ".join(ARXIV_COND_MAT_CATEGORIES),
        days,
        HTTP_TIMEOUT_SECONDS,
    )

    atom_records = fetch_arxiv_atom_batches(session, days=days, health_stats=health_stats)
    rss_records = fetch_arxiv_rss(session, health_stats=health_stats) if use_rss else []

    total_attempted = health_stats["atom_attempted"] + health_stats["rss_attempted"]
    total_ok = health_stats["atom_ok"] + health_stats["rss_ok"]
    if total_attempted > 0 and total_ok == 0:
        raise DataSourceFatalError(
            f"arXiv 频道所有数据源请求全部失败（Atom 0/{health_stats['atom_attempted']} 成功, "
            f"RSS 0/{health_stats['rss_attempted']} 成功）！"
        )

    fused = fuse_arxiv_records(atom_records + rss_records)

    arxiv_seen = load_arxiv_seen()
    raw_new_candidates, status_updates, intercepted, in_window_total = filter_and_deduplicate_arxiv(
        fused_records=fused,
        arxiv_seen=arxiv_seen,
        days=days,
    )

    preselected = preselect_arxiv_candidates(
        candidates=raw_new_candidates,
        arxiv_limit=arxiv_limit,
        debug_limit=limit,
    )
    preselected_ids = {
        normalize_arxiv_id(c.get("arxivId") or c.get("doi") or c.get("url"))
        for c in preselected
        if normalize_arxiv_id(c.get("arxivId") or c.get("doi") or c.get("url"))
    }
    truncated_ids = [
        normalize_arxiv_id(c.get("arxivId") or c.get("doi") or c.get("url"))
        for c in raw_new_candidates
        if normalize_arxiv_id(c.get("arxivId") or c.get("doi") or c.get("url"))
        and normalize_arxiv_id(c.get("arxivId") or c.get("doi") or c.get("url")) not in preselected_ids
    ]

    fetched_total = max(in_window_total, len(raw_new_candidates) + intercepted, len(preselected))
    logger.info(
        "arXiv 抓取与去重完成：窗口内共 %d 篇 | 历史拦截 %d 篇 | 版本静默升级 %d 篇 | 预筛送审 %d 篇 | 超限顺延次日 %d 篇",
        fetched_total,
        intercepted,
        len(status_updates),
        len(preselected),
        len(truncated_ids),
    )

    payload = {
        "channel": "arxiv",
        "date": target_date,
        "fetchedAt": now_cn_iso(),
        "days": days,
        "arxivLimit": arxiv_limit,
        "fetchedTotal": fetched_total,
        "unscreenedNewCount": len(raw_new_candidates),
        "interceptedCount": intercepted,
        "truncatedDeferredIds": truncated_ids,
        "sourceStats": {
            "arxivAtom": len(atom_records),
            "arxivRss": len(rss_records),
            "fused": len(fused),
        },
        "statusUpdates": status_updates,
        "newCandidates": preselected,
    }

    if output_path is not None:
        save_json(output_path, payload)
        logger.info("已写入 arXiv 抓取中间结果：%s", output_path)

    return payload


def run_arxiv_analysis_and_archive(
    fetched_payload: dict[str, Any],
    arxiv_limit: int = DEFAULT_ARXIV_LIMIT,
    limit: int = 0,
) -> dict[str, Any]:
    """Run Gemini Flash/Pro structured parsing on pre-screened arXiv candidates and write isolated archives."""
    load_env()
    run_date = fetched_payload.get("date") or today_cn_str()
    fetched_total = int(fetched_payload.get("fetchedTotal") or 0)
    status_updates = fetched_payload.get("statusUpdates") or []
    raw_candidates_in = list(fetched_payload.get("newCandidates") or [])
    truncated_from_fetch = {
        normalize_arxiv_id(x) for x in (fetched_payload.get("truncatedDeferredIds") or []) if normalize_arxiv_id(x)
    }

    effective_cap = limit if (limit and limit > 0) else arxiv_limit
    if effective_cap and effective_cap > 0 and len(raw_candidates_in) > effective_cap:
        candidates = raw_candidates_in[:effective_cap]
        for dropped in raw_candidates_in[effective_cap:]:
            did = normalize_arxiv_id(dropped.get("arxivId") or dropped.get("doi") or dropped.get("url"))
            if did:
                truncated_from_fetch.add(did)
    else:
        candidates = raw_candidates_in

    # Step 1: Silently apply v1 -> v2 status upgrades
    if status_updates:
        patched = apply_arxiv_silent_status_updates(status_updates)
        logger.info("完成 %d 条 arXiv 预印本版本状态静默升级（未重复调用 Gemini）", patched)

    analyzed_papers: list[dict[str, Any]] = []
    rejected_candidates: list[dict[str, Any]] = []
    deferred_fatal: GeminiFatalError | None = None

    if candidates:
        fast_model = os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
        pro_model = os.getenv("GEMINI_PRO_MODEL", "gemini-3.5-flash").strip() or "gemini-3.5-flash"
        kept_partial: list[dict[str, Any]] = []
        rejected_partial: list[dict[str, Any]] = []
        analyzed_partial: list[dict[str, Any]] = []
        try:
            client = _create_genai_client()
            kept_candidates, rejected_candidates = screen_candidates_with_flash(
                client=client,
                candidates=candidates,
                fast_model=fast_model,
                kept_sink=kept_partial,
                rejected_sink=rejected_partial,
            )
            if kept_candidates:
                analyzed_papers = analyze_papers_with_pro(
                    client=client,
                    selected_candidates=kept_candidates,
                    pro_model=pro_model,
                    journal_by_name={},
                    run_date=run_date,
                    system_prompt=ARXIV_GEMINI_SYSTEM_PROMPT,
                    channel_label="arXiv 凝聚态预印本",
                    partial_sink=analyzed_partial,
                )
        except GeminiFatalError as exc:
            deferred_fatal = exc
            rejected_candidates = rejected_partial
            analyzed_partial.sort(
                key=lambda p: (float(p.get("ramanScore") or 0), float(p.get("impactScore") or 0)),
                reverse=True,
            )
            analyzed_papers = analyzed_partial
            logger.error(
                "[FATAL] arXiv 频道遇到 Gemini 配额/鉴权错误，正在优先抢救保存已完成的 %d 篇精选解析与 %d 篇初筛记录（其余未解析候选保留至次日补抓）：%s",
                len(analyzed_papers),
                len(rejected_candidates),
                exc,
            )

        succeeded_ids = {
            normalize_arxiv_id(p.get("doi") or p.get("url"))
            for p in analyzed_papers
            if normalize_arxiv_id(p.get("doi") or p.get("url"))
        }
        rejected_ids = {
            normalize_arxiv_id(c.get("arxivId") or c.get("doi") or c.get("url"))
            for c in rejected_candidates
            if normalize_arxiv_id(c.get("arxivId") or c.get("doi") or c.get("url"))
        }
        failed_arxiv_ids = {
            normalize_arxiv_id(c.get("arxivId") or c.get("doi") or c.get("url"))
            for c in candidates
            if normalize_arxiv_id(c.get("arxivId") or c.get("doi") or c.get("url"))
            and normalize_arxiv_id(c.get("arxivId") or c.get("doi") or c.get("url")) not in (succeeded_ids | rejected_ids)
        }
        skipped_count = len(candidates) - len(analyzed_papers) - len(rejected_candidates)
        if skipped_count > 0:
            logger.warning(
                "arXiv 频道共有 %d 篇候选未完成解析，已严格排除在 arxiv_seen.json 之外（次日滑动窗口自动补抓）",
                skipped_count,
            )
    else:
        failed_arxiv_ids = set()
        logger.info("当日无新增待解析 arXiv 预印本候选，跳过 Gemini 解析")

    if analyzed_papers or rejected_candidates:
        update_arxiv_seen_ledger(
            selected_papers=analyzed_papers,
            rejected_candidates=rejected_candidates,
            archive_date=run_date,
            failed_arxiv_ids=failed_arxiv_ids | truncated_from_fetch,
        )

    archive_obj: dict[str, Any] | None = None
    if deferred_fatal is None or analyzed_papers:
        archive_obj = write_daily_archive(
            run_date=run_date,
            new_papers=analyzed_papers,
            fetched_total=fetched_total,
            archive_dir=ARXIV_ARCHIVE_DIR,
            latest_path=ARXIV_LATEST_PATH,
            index_path=ARXIV_INDEX_PATH,
            catalog_path=ARXIV_CATALOG_LIGHT_PATH,
            brief_path=None,
            archive_rel_prefix="data/arxiv_archive",
        )

    result_bundle = {
        "archive": archive_obj,
        "newPapers": analyzed_papers,
        "statusUpdates": status_updates,
        "rejectedCount": len(rejected_candidates),
    }
    if deferred_fatal is not None:
        deferred_fatal.partial_result = result_bundle  # type: ignore[attr-defined]
        raise deferred_fatal

    return result_bundle


def run_arxiv_pipeline(
    days: int = 3,
    arxiv_limit: int = DEFAULT_ARXIV_LIMIT,
    limit: int = 0,
    run_date: str | None = None,
    use_rss: bool = True,
    skip_fetch: bool = False,
) -> dict[str, Any]:
    """Convenience end-to-end arXiv fetch + Gemini analysis + isolated archiving."""
    if skip_fetch:
        fetched_payload = load_json(TMP_ARXIV_FETCHED_PATH)
        if not fetched_payload:
            raise FileNotFoundError(f"--skip-fetch 指定但未找到 arXiv 缓存文件：{TMP_ARXIV_FETCHED_PATH}")
        logger.info("已复用 arXiv 抓取缓存：%s", TMP_ARXIV_FETCHED_PATH)
    else:
        fetched_payload = fetch_and_deduplicate_arxiv(
            days=days,
            arxiv_limit=arxiv_limit,
            limit=limit,
            run_date=run_date,
            use_rss=use_rss,
            output_path=TMP_ARXIV_FETCHED_PATH,
        )
    return run_arxiv_analysis_and_archive(
        fetched_payload=fetched_payload,
        arxiv_limit=arxiv_limit,
        limit=limit,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RamanPulse 独立 arXiv (cond-mat.*) 预印本抓取与 Gemini 深度解析脚本")
    parser.add_argument("--days", type=int, default=3, help="回溯抓取天数（默认 3）")
    parser.add_argument(
        "--arxiv-limit",
        type=int,
        default=DEFAULT_ARXIV_LIMIT,
        help=f"每日进入 Gemini 深度解析的精选上限（默认 {DEFAULT_ARXIV_LIMIT}）",
    )
    parser.add_argument("--limit", type=int, default=0, help="调试限制最大候选篇数（0 表示使用 --arxiv-limit）")
    parser.add_argument("--date", type=str, default=None, help="指定归档日期 YYYY-MM-DD（默认北京时间今日）")
    parser.add_argument("--no-rss", action="store_true", help="禁用 arXiv RSS 补充源，仅使用官方 Atom API")
    parser.add_argument("--fetch-only", action="store_true", help="仅抓取与关键词预筛，不调用 Gemini 解析")
    parser.add_argument("--skip-fetch", action="store_true", help="复用已有 data/.tmp_arxiv_fetched.json 直接运行 Gemini 解析")
    parser.add_argument("--output", type=Path, default=TMP_ARXIV_FETCHED_PATH, help="抓取中间 JSON 输出路径")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.fetch_only:
            fetch_and_deduplicate_arxiv(
                days=args.days,
                arxiv_limit=args.arxiv_limit,
                limit=args.limit,
                run_date=args.date,
                use_rss=not args.no_rss,
                output_path=args.output,
            )
            return 0

        run_arxiv_pipeline(
            days=args.days,
            arxiv_limit=args.arxiv_limit,
            limit=args.limit,
            run_date=args.date,
            use_rss=not args.no_rss,
            skip_fetch=args.skip_fetch,
        )
    except (FatalPipelineError, FileNotFoundError) as exc:
        logger.error("[FATAL] %s", exc)
        sys.exit(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
