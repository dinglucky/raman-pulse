"""Gemini dual-stage literature analysis (Flash-Lite screening -> 3-model RPD relay deep analysis) and immutable archiving.

Uses official `google-genai` SDK with Structured Outputs (Pydantic schema):
  - Stage 1 (GEMINI_FAST_MODEL, default gemini-3.5-flash-lite): condensed matter & Raman relevance screening
  - Stage 2 (GEMINI_PRO_MODEL, default gemini-3.8-flash, auto-fallback gemini-3.8-flash -> gemini-3.6-flash -> gemini-3.5-flash-lite):
    batched (5 papers/request) full structured physics & Raman parsing aligned with index.html

Hard guardrails enforced in post-processing:
  - ramanRole == "mention" => ramanFeature = None, ramanCategories = [], ramanScore <= 5.0
  - No hallucinated corresponding authors (append "需全文确认（通常为末位作者）" when metadata lacks confirmation)
  - Auto-generated clean BibTeX
  - Immutable daily archive: data/archive/YYYY-MM-DD.json (same-day rerun merges by DOI, past dates untouched)
  - Silent pubStatus upgrade patching across archive / latest / catalog_light / seen_papers
  - Generates data/latest.json, data/index.json, data/catalog_light.json, data/seen_papers.json, data/daily_brief.md
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Literal

try:
    from pydantic import BaseModel, Field
except ImportError:  # pragma: no cover
    BaseModel = object  # type: ignore[assignment,misc]

    def Field(*args: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
        return None

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    ARCHIVE_DIR,
    ARXIV_CATEGORY_COLORS,
    ARXIV_COND_MAT_CATEGORIES,
    CATALOG_LIGHT_PATH,
    CMP_CATEGORIES,
    DAILY_BRIEF_PATH,
    DATA_DIR,
    DEFAULT_JOURNAL_COLOR,
    GEMINI_MAX_RETRIES,
    GEMINI_TIMEOUT_SECONDS,
    INDEX_PATH,
    LATEST_PATH,
    RAMAN_CATEGORIES,
    RAMAN_ROLE_LABELS,
    SEEN_PAPERS_PATH,
    TMP_FETCHED_PATH,
    UNCONFIRMED_CORRESPONDING_NOTE,
    FatalPipelineError,
    GeminiFatalError,
    build_journal_lookup,
    build_paper_url,
    extract_first_author_lastname,
    format_arxiv_doi,
    format_authors_compact,
    format_corresponding_authors_text,
    format_first_authors_text,
    load_env,
    load_json,
    load_seen_papers,
    make_paper_id,
    make_title_fingerprint,
    normalize_arxiv_id,
    normalize_doi,
    normalize_pub_status,
    normalize_title,
    now_cn,
    now_cn_iso,
    pub_status_rank,
    save_json,
    save_seen_papers,
    setup_logging,
    strip_html,
    today_cn_str,
)

logger = setup_logging("ramanpulse.analyze")


# ==========================================
# Exact Prompt Specification (aligned with index.html)
# ==========================================
GEMINI_SYSTEM_PROMPT = """你是一位顶级的凝聚态物理与拉曼光谱（Raman Spectroscopy）科研文献分类与深度解析专家。
你的任务是每天早上 07:00 读取自动化采集管线抓取的最新同行评审期刊论文元数据（标题、作者、出版状态、摘要/全文片段），完成精准分类、拉曼研究类型判定、深度物理剖析与打分，并输出严格的 JSON 结构化数据供前端雷达面板（RamanPulse）展示。

### 〇、可靠数据源策略与 20 本重点监控期刊（严禁收录 arXiv）
20 本重点监控期刊白名单：
- Nature / npj 系列：Nature、Nature Physics、Nature Materials、Nature Nanotechnology、Nature Communications、npj 2D Materials and Applications
- Science / NSR：Science、National Science Review
- APS 系列：Physical Review Letters、Physical Review X、Physical Review B、Physical Review Materials
- ACS 系列：Nano Letters、ACS Nano、ACS Photonics
- Wiley 系列：Advanced Materials、Advanced Functional Materials、Journal of Raman Spectroscopy
- IOP / AIP 系列：2D Materials、Applied Physics Letters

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
- "experimental"（实验拉曼）：论文实际使用拉曼光谱开展实验表征与物理探测（如低频层间模、软模、磁拉曼、共振拉曼、TERS 等）。通常 ramanScore ∈ [8.0, 10.0]。
- "theoretical"（理论拉曼计算）：论文未做拉曼实验，而是通过第一性原理（DFPT/DFT）、对称性群论或模型哈密顿量预测/计算拉曼张量、声子选择定则、拉曼散射截面或手性声子响应。通常 ramanScore ∈ [7.5, 9.5]。
- "mention"（仅讨论/提及拉曼）：论文没有实际使用拉曼光谱开展实验或理论计算，仅在背景讨论或样品制备中顺带提及拉曼（如常规核验层数或单晶质量），或完全未涉及拉曼但属于高质量凝聚态物理前沿。必须标记为 "mention"，ramanScore ≤ 5.0，ramanCategories 置空 []，且绝对禁止强行生成拉曼实验结果（ramanFeature 必须设为 null）！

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
3. 见刊状态（pubStatus）：准确保留或提取出版状态："新接收"、"在线发表"、"ASAP 上线"、"Early View"、"正式刊出"。
4. 一作与通讯作者提取（严格防幻觉）：准确提取 first_authors（含 co_first）与 corresponding_authors；若元数据未明确标注通讯作者（isCorresponding 为 false），严禁编造，请在 affiliation 中注明 "需全文确认（通常为末位作者）"。
"""

FLASH_SCREENING_PROMPT = """你是凝聚态物理与拉曼光谱文献初筛专家。
请根据每篇论文的标题、期刊和摘要，严格判断其是否属于【凝聚态物理核心前沿】或【拉曼光谱/声子物理/SERS/TERS 专题】。

保留标准（keep = true，必须明确属于以下核心范围之一）：
1. 核心凝聚态物理实验或理论前沿：二维材料与范德华异质结构、莫尔超晶格、声子与晶格动力学、磁性与自旋电子学（含交错磁体/磁振子/斯格明子）、超导、拓扑物态、电荷密度波（CDW/SDW）、铁电与多铁材料、激子绝缘体/激子物理、量子输运与 STM/ARPES；
2. 拉曼光谱专题（最高优先级保留）：任何实际使用拉曼光谱、拉曼散射、低频层间声子、手性声子、自旋-声子/电-声耦合拉曼、共振/偏振拉曼、受激/相干拉曼、SERS、TERS、布里渊散射或拉曼仪器新方法的研究论文（含实验与第一性原理理论拉曼计算）。

严格剔除标准（keep = false，避免非核心文章挤占深度精读配额）：
- 纯生物医学、临床医学、细胞/基因/蛋白质、药物递送、水凝胶创面修复、生态农业（除非论文核心表征或核心创新点本身是拉曼光谱 / SERS / TERS！）；
- 锂/钠/锌离子电池充放电工程、电催化（HER/OER/ORR/CO2RR）、光催化、超级电容器、气体传感器、钙钛矿太阳能电池/LED 器件效率工程（无凝聚态基态/声子/激子物理新机制且无拉曼核心表征）；
- 经典几何/通信光学工程（普通波导、激光器封装、经典成像透镜/天线）、宏观力学/流体、常规高分子与结构冶金、纯有机合成、天体/高能粒子物理、纯抽象量子算法电路（无凝聚态固体体系）、社会科学或新闻评论。

请严格按 JSON Schema 返回每篇候选的筛选判定。"""


# ==========================================
# Pydantic Schemas for Gemini Structured Outputs
# ==========================================
class ScreenDecision(BaseModel):
    doi: str = Field(description="论文标准 DOI（原样返回输入中的 doi）")
    keep: bool = Field(description="是否入选凝聚态物理或拉曼光谱精选")
    likely_raman: bool = Field(description="摘要或标题是否明确涉及拉曼光谱实验或理论拉曼计算")
    brief_reason: str = Field(description="一句简短简体中文理由")


class ScreenBatchResponse(BaseModel):
    decisions: list[ScreenDecision]


class FirstAuthorItem(BaseModel):
    name: str
    affiliation: str
    co_first: bool = False


class CorrespondingAuthorItem(BaseModel):
    name: str
    affiliation: str


class DeepDiveItem(BaseModel):
    background: str
    method: str
    innovations: list[str]
    limitations: str


class AnalyzedPaperSchema(BaseModel):
    journal: str
    journalGroup: str
    date: str
    pubStatus: str
    doi: str
    ramanScore: float
    impactScore: float
    materialFormula: str
    cmpCategories: list[str]
    ramanCategories: list[str]
    ramanRole: Literal["experimental", "theoretical", "mention"]
    ramanKeywords: list[str]
    title_en: str
    title_zh: str
    first_authors: list[FirstAuthorItem]
    corresponding_authors: list[CorrespondingAuthorItem]
    mechanism: str
    ramanFeature: str | None = None
    ramanMentionNote: str | None = None
    reason: str
    deepDive: DeepDiveItem


class ProBatchResponse(BaseModel):
    papers: list[AnalyzedPaperSchema]


# ==========================================
# BibTeX Generator
# ==========================================
_STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "by", "for", "to", "with", "from", "and",
    "via", "using", "direct", "study", "observation", "probing", "tuning", "control",
}


def generate_bibtex(paper: dict[str, Any], raw: dict[str, Any] | None = None) -> str:
    """Auto-generate clean BibTeX citation with stripped HTML tags."""
    raw = raw or {}
    title_plain = strip_html(paper.get("titleEn") or paper.get("title_en") or raw.get("title") or "")
    journal = paper.get("journal") or raw.get("journal") or ""
    date_str = str(paper.get("date") or raw.get("date") or today_cn_str())
    year = date_str[:4] if len(date_str) >= 4 and date_str[:4].isdigit() else str(now_cn().year)
    doi = normalize_doi(paper.get("doi") or raw.get("doi") or "")

    # Build BibTeX author list
    raw_authors = raw.get("authors") or []
    bib_authors: list[str] = []
    if raw_authors:
        for a in raw_authors[:12]:
            family = (a.get("family") or "").strip()
            given = (a.get("given") or "").strip()
            if family and given:
                bib_authors.append(f"{family}, {given}")
            else:
                nm = strip_html(a.get("name", ""))
                if nm:
                    bib_authors.append(nm)
    if not bib_authors:
        for fa in paper.get("firstAuthors") or []:
            nm = strip_html(fa.get("name", ""))
            m = re.search(r"\(([A-Za-z\s.\-]+)\)", nm)
            bib_authors.append(m.group(1).strip() if m else nm)
        for ca in paper.get("correspondingAuthors") or []:
            nm = strip_html(ca.get("name", ""))
            m = re.search(r"\(([A-Za-z\s.\-]+)\)", nm)
            clean_nm = m.group(1).strip() if m else nm
            if clean_nm and clean_nm not in bib_authors:
                bib_authors.append(clean_nm)

    first_last = extract_first_author_lastname(raw_authors or paper.get("firstAuthors")) or "paper"
    first_last = re.sub(r"[^a-z0-9]", "", first_last.lower()) or "paper"

    words = re.findall(r"[A-Za-z0-9]+", title_plain.lower())
    keyword = next((w for w in words if len(w) >= 4 and w not in _STOPWORDS), "raman")
    cite_key = f"{first_last}{year}{keyword}"

    raw_doi_str = str(paper.get("doi") or raw.get("doi") or "").strip()
    is_arxiv = bool(raw.get("isArxiv") or raw.get("arxivId")) or raw_doi_str.lower().startswith("arxiv:")
    if is_arxiv:
        arxiv_id = (
            normalize_arxiv_id(raw.get("arxivId"))
            or normalize_arxiv_id(raw_doi_str)
            or normalize_arxiv_id(paper.get("url") or raw.get("url"))
        )
        primary_class = str(paper.get("journalGroup") or raw.get("journalGroup") or "cond-mat.mtrl-sci").strip()
        abs_url = f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else (paper.get("url") or raw.get("url") or "")
        lines = [
            f"@misc{{{cite_key},",
            f"  title={{{title_plain}}},",
            f"  author={{{' and '.join(bib_authors) if bib_authors else 'Unknown'}}},",
            f"  year={{{year}}},",
        ]
        if arxiv_id:
            lines.append(f"  eprint={{{arxiv_id}}},")
        lines.append("  archivePrefix={arXiv},")
        lines.append(f"  primaryClass={{{primary_class}}},")
        if abs_url:
            lines.append(f"  url={{{abs_url}}}")
        else:
            lines[-1] = lines[-1].rstrip(",")
        lines.append("}")
        return "\n".join(lines)

    lines = [
        f"@article{{{cite_key},",
        f"  title={{{title_plain}}},",
        f"  author={{{' and '.join(bib_authors) if bib_authors else 'Unknown'}}},",
        f"  journal={{{journal}}},",
    ]
    if raw.get("volume"):
        lines.append(f"  volume={{{raw['volume']}}},")
    if raw.get("issue"):
        lines.append(f"  number={{{raw['issue']}}},")
    if raw.get("pages"):
        lines.append(f"  pages={{{raw['pages']}}},")
    lines.append(f"  year={{{year}}},")
    if doi:
        lines.append(f"  doi={{{doi}}}")
    else:
        lines[-1] = lines[-1].rstrip(",")
    lines.append("}")
    return "\n".join(lines)


# ==========================================
# Post-Processing & Hard-Rule Enforcement
# ==========================================
def enforce_postprocessing(
    analyzed: dict[str, Any],
    raw: dict[str, Any] | None,
    journal_by_name: dict[str, dict[str, Any]],
    fallback_date: str,
) -> dict[str, Any]:
    """Validate and normalize Gemini output to exact frontend schema and AGENTS.md hard rules."""
    raw = raw or {}
    raw_doi_val = str(raw.get("doi") or analyzed.get("doi") or "").strip()
    is_arxiv = bool(raw.get("isArxiv") or raw.get("arxivId")) or raw_doi_val.lower().startswith("arxiv:")

    if is_arxiv:
        base_arxiv_id = (
            normalize_arxiv_id(raw.get("arxivId"))
            or normalize_arxiv_id(raw_doi_val)
            or normalize_arxiv_id(raw.get("url"))
        )
        doi = format_arxiv_doi(base_arxiv_id) if base_arxiv_id else raw_doi_val
        cat = str(raw.get("journalGroup") or analyzed.get("journalGroup") or "cond-mat.other").strip()
        if cat not in ARXIV_COND_MAT_CATEGORIES:
            cat = "cond-mat.other"
        journal_name = f"arXiv · {cat}"
        journal_group = cat
        journal_color = ARXIV_CATEGORY_COLORS.get(cat, DEFAULT_JOURNAL_COLOR)
    else:
        doi = normalize_doi(analyzed.get("doi") or raw.get("doi"))
        # Resolve canonical journal metadata
        raw_journal_name = raw.get("journal") or analyzed.get("journal") or ""
        j_meta = journal_by_name.get(raw_journal_name.strip().lower())
        if not j_meta:
            j_meta = journal_by_name.get((analyzed.get("journal") or "").strip().lower())
        journal_name = j_meta["name"] if j_meta else raw_journal_name
        journal_group = j_meta["journalGroup"] if j_meta else analyzed.get("journalGroup", "Nature / npj 系列")
        journal_color = j_meta["journalColor"] if j_meta else DEFAULT_JOURNAL_COLOR

    # Normalize Raman Role & Hard Redlines
    raman_role = str(analyzed.get("ramanRole") or "mention").strip().lower()
    if raman_role not in ("experimental", "theoretical", "mention"):
        raman_role = "mention"

    raman_score = float(analyzed.get("ramanScore") or 0.0)
    raman_score = round(max(0.0, min(10.0, raman_score)), 1)
    impact_score = float(analyzed.get("impactScore") or 7.0)
    impact_score = round(max(0.0, min(10.0, impact_score)), 1)

    cmp_categories = [c for c in (analyzed.get("cmpCategories") or []) if c in CMP_CATEGORIES]
    if not cmp_categories:
        cmp_categories = ["二维材料与范德华异质结构"]

    raman_categories = [r for r in (analyzed.get("ramanCategories") or []) if r in RAMAN_CATEGORIES]
    raman_keywords = [str(k).strip() for k in (analyzed.get("ramanKeywords") or []) if str(k).strip()]

    raman_feature = analyzed.get("ramanFeature")
    raman_mention_note = analyzed.get("ramanMentionNote")

    # HARD REDLINE: ramanRole == "mention" => ramanFeature MUST be None, ramanCategories = [], score <= 5.0
    if raman_role == "mention":
        raman_feature = None
        raman_categories = []
        raman_score = min(raman_score, 5.0)
        if not raman_mention_note or not str(raman_mention_note).strip():
            raman_mention_note = (
                "本文未实际开展拉曼光谱实验或理论拉曼计算，仅在正文讨论/样品表征背景中提及或属于非拉曼凝聚态研究，因此不生成拉曼关键特征分析。"
            )
    else:
        raman_mention_note = None
        if raman_feature is not None:
            raman_feature = str(raman_feature).strip() or None

    # Normalize Authors (prevent hallucinated corresponding authors)
    raw_authors = raw.get("authors") or []
    has_confirmed_corr = any(bool(a.get("isCorresponding")) for a in raw_authors)

    first_authors_in = analyzed.get("first_authors") or analyzed.get("firstAuthors") or []
    first_authors: list[dict[str, Any]] = []
    for fa in first_authors_in:
        name = str(fa.get("name") or "").strip()
        if not name:
            continue
        first_authors.append(
            {
                "name": name,
                "affiliation": str(fa.get("affiliation") or "机构待全文确认").strip(),
                "coFirst": bool(fa.get("co_first") if "co_first" in fa else fa.get("coFirst", False)),
            }
        )
    if not first_authors and raw_authors:
        a0 = raw_authors[0]
        aff0 = " / ".join(a0.get("affiliations") or []) or "机构待全文确认"
        first_authors.append({"name": a0.get("name", "未标注"), "affiliation": aff0, "coFirst": False})

    corr_in = analyzed.get("corresponding_authors") or analyzed.get("correspondingAuthors") or []
    corresponding_authors: list[dict[str, Any]] = []
    for ca in corr_in:
        name = str(ca.get("name") or "").strip()
        if not name:
            continue
        aff = str(ca.get("affiliation") or "").strip()
        if not has_confirmed_corr and UNCONFIRMED_CORRESPONDING_NOTE not in aff:
            aff = f"{aff} · {UNCONFIRMED_CORRESPONDING_NOTE}" if aff else UNCONFIRMED_CORRESPONDING_NOTE
        corresponding_authors.append({"name": name, "affiliation": aff or UNCONFIRMED_CORRESPONDING_NOTE})

    if not corresponding_authors and raw_authors:
        corr_raw = [a for a in raw_authors if a.get("isCorresponding")]
        if corr_raw:
            for a in corr_raw:
                aff = " / ".join(a.get("affiliations") or []) or "机构待全文确认"
                corresponding_authors.append({"name": a.get("name", "未标注"), "affiliation": aff})
        else:
            last_a = raw_authors[-1]
            aff = " / ".join(last_a.get("affiliations") or [])
            aff_note = f"{aff} · {UNCONFIRMED_CORRESPONDING_NOTE}" if aff else UNCONFIRMED_CORRESPONDING_NOTE
            corresponding_authors.append({"name": last_a.get("name", "未标注"), "affiliation": aff_note})

    title_en = str(analyzed.get("title_en") or analyzed.get("titleEn") or raw.get("title") or "").strip()
    title_zh = str(analyzed.get("title_zh") or analyzed.get("titleZh") or title_en).strip()

    # Keep highest pubStatus between raw metadata and Gemini extraction (for arXiv, strictly trust versioned pubStatus)
    if is_arxiv:
        pub_status = normalize_pub_status(raw.get("pubStatus") or analyzed.get("pubStatus") or "预印本 v1")
        if not pub_status.startswith("预印本"):
            pub_status = "预印本 v1"
    else:
        raw_status = normalize_pub_status(raw.get("pubStatus"))
        ai_status = normalize_pub_status(analyzed.get("pubStatus"))
        pub_status = raw_status if pub_status_rank(raw_status) >= pub_status_rank(ai_status) else ai_status

    pub_date = str(raw.get("date") or analyzed.get("date") or fallback_date).strip()
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", pub_date):
        pub_date = fallback_date

    deep_dive_in = analyzed.get("deepDive") or {}
    deep_dive = {
        "background": str(deep_dive_in.get("background") or "").strip(),
        "method": str(deep_dive_in.get("method") or "").strip(),
        "innovations": [str(x).strip() for x in (deep_dive_in.get("innovations") or []) if str(x).strip()],
        "limitations": str(deep_dive_in.get("limitations") or "").strip(),
    }

    paper_url = build_paper_url(doi, raw.get("url"))

    paper: dict[str, Any] = {
        "id": make_paper_id(doi, title_en),
        "journal": journal_name,
        "journalGroup": journal_group,
        "journalColor": journal_color,
        "date": pub_date,
        "pubStatus": pub_status,
        "doi": doi,
        "url": paper_url,
        "ramanScore": raman_score,
        "impactScore": impact_score,
        "materialFormula": str(analyzed.get("materialFormula") or "待全文确认").strip(),
        "cmpCategories": cmp_categories,
        "ramanCategories": raman_categories,
        "ramanRole": raman_role,
        "ramanKeywords": raman_keywords,
        "titleEn": title_en,
        "titleZh": title_zh,
        "firstAuthors": first_authors,
        "correspondingAuthors": corresponding_authors,
        "authors": format_authors_compact(first_authors, corresponding_authors, raw_authors),
        "mechanism": str(analyzed.get("mechanism") or "").strip(),
        "ramanFeature": raman_feature,
        "ramanMentionNote": raman_mention_note,
        "reason": str(analyzed.get("reason") or "").strip(),
        "deepDive": deep_dive,
    }
    paper["bibtex"] = generate_bibtex(paper, raw)
    return paper


# ==========================================
# KPI & Brief Generation
# ==========================================
def compute_kpi(papers: list[dict[str, Any]], fetched_count: int) -> dict[str, Any]:
    selected_count = len(papers)
    effective_fetched = max(fetched_count, selected_count)
    rate_val = (selected_count / effective_fetched * 100.0) if effective_fetched > 0 else 0.0
    raman_core_count = sum(1 for p in papers if float(p.get("ramanScore") or 0) >= 8.5)

    topic_counter: Counter[str] = Counter()
    for p in papers:
        for rc in p.get("ramanCategories") or []:
            topic_counter[rc] += 2  # Prioritize Raman hot topics slightly
        for cc in p.get("cmpCategories") or []:
            topic_counter[cc] += 1
    hot_topics = [topic for topic, _ in topic_counter.most_common(3)]

    return {
        "fetchedCount": effective_fetched,
        "selectedCount": selected_count,
        "selectedRate": f"{rate_val:.1f}%",
        "ramanCoreCount": raman_core_count,
        "hotTopics": hot_topics,
    }


def generate_daily_brief_markdown(archive_data: dict[str, Any]) -> str:
    date_str = archive_data.get("date") or today_cn_str()
    kpi = archive_data.get("kpi") or {}
    papers = archive_data.get("papers") or []

    sorted_papers = sorted(papers, key=lambda x: float(x.get("ramanScore") or 0), reverse=True)
    top_papers = [p for p in sorted_papers if float(p.get("ramanScore") or 0) >= 8.5]
    if len(top_papers) < 3:
        top_papers = sorted_papers[:3]

    hot_str = " · ".join(kpi.get("hotTopics") or []) or "暂无"
    lines = [
        f"# 🔬 RamanPulse 凝聚态与拉曼光谱晨报 ({date_str})",
        "",
        f"> 今日抓取 {kpi.get('fetchedCount', 0)} 篇 | 凝聚态精选 {kpi.get('selectedCount', 0)} 篇 | **拉曼核心必读 {kpi.get('ramanCoreCount', 0)} 篇**",
        f"> 今日焦点：{hot_str}",
        "",
        "---",
        "",
    ]

    if not top_papers:
        lines.append("今日 20 本重点监控同行评审期刊暂无新增凝聚态物理或拉曼光谱文献。")
        return "\n".join(lines).strip() + "\n"

    for idx, p in enumerate(top_papers, start=1):
        role = p.get("ramanRole", "mention")
        role_label = RAMAN_ROLE_LABELS.get(role, "仅讨论/提及")
        title_en = strip_html(p.get("titleEn", ""))
        title_zh = strip_html(p.get("titleZh", ""))
        doi = p.get("doi", "")
        cmp_str = " / ".join(p.get("cmpCategories") or []) or "凝聚态物理"
        raman_str = " / ".join(p.get("ramanCategories") or []) or "非拉曼核心"

        lines.append(
            f"### {idx}. [{p.get('journal', '')} | {p.get('date', date_str)} {p.get('pubStatus', '')}] "
            f"{title_en} (⭐ {float(p.get('ramanScore', 0)):.1f} · {role_label})"
        )
        lines.append(f"*{title_zh}*")
        lines.append(f"- **分类**：[凝聚态] {cmp_str} ｜ [拉曼] {raman_str}")
        lines.append(f"- **一作**：{format_first_authors_text(p.get('firstAuthors'))}")
        lines.append(f"- **通讯**：{format_corresponding_authors_text(p.get('correspondingAuthors'))}")
        lines.append(f"- **材料体系**：{strip_html(p.get('materialFormula', ''))}")
        lines.append(f"- **核心机制与创新**：{strip_html(p.get('mechanism', ''))}")
        if role != "mention" and p.get("ramanFeature"):
            r_title = "拉曼关键特征（理论计算）" if role == "theoretical" else "拉曼关键特征（实验）"
            lines.append(f"- **{r_title}**：{strip_html(p.get('ramanFeature', ''))}")
        else:
            note = strip_html(p.get("ramanMentionNote") or "仅在正文中讨论/提及拉曼，无拉曼实验或计算结果。")
            lines.append(f"- **拉曼相关性说明**：{note}")
        paper_url = build_paper_url(doi, p.get("url"))
        if paper_url:
            lines.append(f"- **原文链接**：{paper_url}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


# ==========================================
# Gemini API Calls (Stage 1 Flash-Lite + Stage 2 Batched 3-Model Relay)
# ==========================================
DEFAULT_GEMINI_FAST_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_PRO_MODEL = "gemini-3.8-flash"
STAGE2_MODEL_FALLBACK_CHAIN: tuple[str, ...] = (
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
)
STAGE1_MODEL_FALLBACK_CHAIN: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
)

FLASH_SCREEN_BATCH_SIZE = 35
STAGE2_PRO_BATCH_SIZE = 5
GEMINI_HARD_TIMEOUT_SECONDS = 60
GEMINI_MIN_CALL_INTERVAL_SECONDS = 4.5
GEMINI_429_MAX_RETRIES = 2
GEMINI_429_RETRY_WAIT_SECONDS = 25
GEMINI_PER_DAY_RETRY_DELAY_THRESHOLD_SECONDS = 120.0

_GEMINI_RATE_LOCK = threading.Lock()
_LAST_GEMINI_CALL_TS: float = 0.0
_RPD_EXHAUSTED_MODELS: set[str] = set()
_LAST_STAGE1_FUNNEL: dict[str, Any] = {"logged": True}


class GeminiModelRPDExhaustedError(GeminiFatalError):
    """Raised immediately (0 retries) when a model hits its PerDay (RPD) quota."""

    def __init__(self, message: str, model_name: str = "", retry_delay: float | None = None) -> None:
        super().__init__(message)
        self.model_name = model_name
        self.retry_delay = retry_delay


def _is_model_rpd_exhausted(model_name: str) -> bool:
    with _GEMINI_RATE_LOCK:
        return model_name.strip() in _RPD_EXHAUSTED_MODELS


def _mark_model_rpd_exhausted(model_name: str) -> None:
    clean = model_name.strip()
    if clean:
        with _GEMINI_RATE_LOCK:
            _RPD_EXHAUSTED_MODELS.add(clean)


def _build_stage2_model_chain(primary_model: str) -> list[str]:
    chain: list[str] = []
    for m in (primary_model, *STAGE2_MODEL_FALLBACK_CHAIN):
        clean = (m or "").strip()
        if clean and clean not in chain:
            chain.append(clean)
    return chain


def _build_stage1_model_chain(fast_model: str) -> list[str]:
    chain: list[str] = []
    for m in (fast_model, *STAGE1_MODEL_FALLBACK_CHAIN):
        clean = (m or "").strip()
        if clean and clean not in chain:
            chain.append(clean)
    return chain


_RAMAN_PRIORITY_RE = re.compile(
    r"(?:\braman\b|\bsers\b|\bters\b|\bbrillouin\b|\bdavydov\b|\banti[- ]stokes\b"
    r"|\bchiral\s+phonons?\b|\binterlayer\s+phonons?\b|\bphonon\s+modes?\b|\bwavenumbers?\b)",
    re.IGNORECASE,
)

_CORE_CMP_GUARD_RE = re.compile(
    r"(?:"
    r"\braman\b|\bsers\b|\bters\b|\bbrillouin\b|\bdavydov\b|\banti[- ]stokes\b|phonon\w*"
    r"|\bmoir[eé]\b|superconduct\w*|\btopolog\w*"
    r"|\b(?:ferro|antiferro|alter|heli)magnet\w*|\bspintronic\w*|\bmagnon\w*|\bskyrmion\w*|\bmerons?\b"
    r"|\b(?:anti)?ferroelectric\w*|\bmultiferroic\w*"
    r"|\b(?:charge|spin)[- ]density[- ]waves?\b|\bcdw\b|\bsdw\b"
    r"|\bexciton\s+insulator\w*|\b(?:bi)?exciton\w*|\btrions?\b|\bpolariton\w*"
    r"|\bstm\b|\bsts\b|\bscanning\s+tunnel+ing\b|\barpes\b|\bphotoemission\b"
    r"|\bdirac\b|\bweyl\b|\bmajorana\b|\bberry\b|\bchern\b|\bkondo\b|\bhubbard\b|\bmott\b|\bkitaev\b|\bkagome\b"
    r"|\bjosephson\b|\bcooper\s+pairs?\b|\bpseudogap\b|\bquantum\s+hall\b|\bshubnikov\b|\blandau\b|\bvalleytronic\w*"
    r"|graphene\w*|\btmdcs?\b|\btmds?\b|\bvan\s+der\s+waals\b|\bvdw\b"
    r"|\b(?:MoS2|WS2|MoSe2|WSe2|MoTe2|WTe2|NbSe2|TaS2|TaSe2|Bi2Se3|Bi2Te3|CrI3|CrSBr|Fe3GeTe2|SrTiO3|BaTiO3|BiFeO3|CsV3Sb5|KV3Sb5|RbV3Sb5|La3Ni2O7|UTe2)\b"
    r")",
    re.IGNORECASE,
)

_NON_CMP_APPLIED_EXCLUDE_RE = re.compile(
    r"(?:"
    r"\b(?:in\s+vivo|in\s+vitro|clinical\s+trial\w*|patient\w*|mice|mouse|tumor\w*|cancer\w*|carcinoma|chemotherapy|immunotherapy|wound\s+healing|drug\s+delivery|antibacterial|antimicrobial|cell\s+viability)\b"
    r"|\b(?:lithium[- ]ion\s+batter\w*|sodium[- ]ion\s+batter\w*|zinc[- ]ion\s+batter\w*|li[- ]s\s+batter\w*|anode\s+material\w*|cathode\s+material\w*|coulombic\s+efficiency)\b"
    r"|\b(?:electrocataly\w*|photocataly\w*|oxygen\s+evolution\s+reaction|hydrogen\s+evolution\s+reaction|oxygen\s+reduction\s+reaction|water\s+splitting|faradaic\s+efficiency|overpotential\w*)\b"
    r"|\b(?:power\s+conversion\s+efficiency|solar\s+cells?|open[- ]circuit\s+voltage)\b"
    r")",
    re.IGNORECASE,
)

_LOCAL_PREFILTER_RE = re.compile(
    r"(?:"
    r"\bquantum\b"
    r"|\bmetamaterials?\b|\b(?:2d|two[- ]dimensional|van\s+der\s+waals|topological|correlated|layered|quantum|ferroic)\s+materials?\b"
    r"|crystal\w*"
    r"|lattice\w*"
    r"|phonon\w*"
    r"|\braman\b"
    r"|superconduct\w*"
    r"|\b(?:ferro|antiferro|alter|para|dia|heli|micro|nano)?magnet\w*"
    r"|\b(?:spin|spins|spintronic\w*|spinor\w*)\b"
    r"|\btopolog\w*"
    r"|\b(?:anti)?ferroelectric\w*|\bmultiferroic\w*|\bpiezoelectric\w*|\bparaelectric\w*"
    r"|\bmoir[eé]\b"
    r"|\bmonolayers?\b|\b(?:homo|hetero)?bilayers?\b|\btrilayers?\b|\bmultilayers?\b|\bfew[- ]layers?\b"
    r"|\bvan\s+der\s+waals\b|\bvdw\b"
    r"|graphene\w*"
    r"|\btmdcs?\b|\btmds?\b|\b(?:di)?chalcogenide\w*"
    r"|\bsemiconduct(?:or|ors|ing)\b|\bsemimetal\w*|\b(?:inter)?metallic\b|\binsulator\w*"
    r"|\b(?:bi)?exciton\w*|\btrions?\b|\bpolariton\w*|\bplasmon\w*|\bpolaron\w*|\bmagnon\w*|\bskyrmion\w*|\bmerons?\b"
    r"|\b(?:charge|spin)[- ]density[- ]waves?\b|\bcdw\b|\bsdw\b"
    r"|\bstm\b|\bsts\b|\bscanning\s+tunnel+ing\b"
    r"|\barpes\b|\bphotoemission\b"
    r"|\bsers\b|\bters\b|\b(?:optical|vibrational|ultrafast|terahertz|infrared|reflectance|absorption|magneto[- ]optical|time[- ]resolved|pump[- ]probe)\s+spectroscop\w*|\bphotoluminescen\w*|\bbrillouin\b|\bwavenumbers?\b|\banti[- ]stokes\b"
    r"|\bsecond[- ]harmonic\b|\bshg\b|\banharmonic\w*|\bvibrational\b|\bdavydov\b"
    r"|\bheterostructur\w*|\bsuperlattice\w*|\bepitax\w*"
    r"|\bnanotub\w*|\bnanoribbon\w*"
    r"|\b2d\b|\btwo[- ]dimensional\b|\binterlayer\b|\btwist[- ]angle\b|\btwisted\b"
    r"|\bmxenes?\b|\bphosphorene\b|\bboron\s+nitride\b|\bh-?bn\b"
    r"|\bdirac\b|\bweyl\b|\bmajorana\b|\bberry\b|\bchern\b|\bkondo\b|\bhubbard\b|\bmott\b|\bkitaev\b|\bkagome\b"
    r"|\bjosephson\b|\bcooper\s+pairs?\b|\bpseudogap\b|\bvalleytronic\w*"
    r"|\bband\s*gaps?\b|\bband\s+structur\w*|\belectronic\s+structur\w*"
    r"|\bfermi\b|\blandau\b|\bhall\b|\bzeeman\b|\brashba\b|\bshubnikov\b"
    r"|\btight[- ]binding\b|\bwannier\b|\bfirst[- ]principles\b|\bab\s+initio\b|\bdft\b|\bdfpt\b"
    r"|\bcuprat\w*|\bnickelat\w*|\bpnictid\w*|\btellurid\w*|\bselenid\w*|\bantimonid\w*"
    r"|\bterahertz\b|\bthz\b|\bmicrocavit\w*"
    r"|\b(?:MoS2|WS2|MoSe2|WSe2|MoTe2|WTe2|NbSe2|TaS2|TaSe2|Bi2Se3|Bi2Te3|CrI3|CrSBr|Fe3GeTe2|SrTiO3|BaTiO3|BiFeO3|CsV3Sb5|KV3Sb5|RbV3Sb5|La3Ni2O7|UTe2)\b"
    r")",
    re.IGNORECASE,
)


def _passes_local_physics_prefilter(candidate: dict[str, Any]) -> bool:
    """Zero-API local pre-filter on title + abstract for CMP/phonon/Raman spectroscopy."""
    journal_low = str(candidate.get("journal") or "").strip().lower()
    if "raman" in journal_low:
        return True
    title_text = strip_html(str(candidate.get("title") or ""))
    abstract_text = strip_html(str(candidate.get("abstract") or ""))
    combined = f"{title_text} {abstract_text}".strip()
    if not combined:
        return True
    if not _LOCAL_PREFILTER_RE.search(combined):
        return False
    if _NON_CMP_APPLIED_EXCLUDE_RE.search(combined) and not _CORE_CMP_GUARD_RE.search(combined):
        return False
    return True


def _stage2_candidate_priority_key(candidate: dict[str, Any]) -> tuple[int, int]:
    """Prioritize likely-Raman & explicit Raman/phonon papers first in Stage 2 batches."""
    likely_raman = 0 if candidate.get("_likelyRaman") else 1
    text = f"{candidate.get('title') or ''} {candidate.get('abstract') or ''} {candidate.get('journal') or ''}"
    has_raman_kw = 0 if _RAMAN_PRIORITY_RE.search(text) else 1
    return (likely_raman, has_raman_kw)


def _pace_gemini_call(min_interval: float = GEMINI_MIN_CALL_INTERVAL_SECONDS) -> None:
    """Enforce global minimum interval between Gemini API calls (<= ~13 RPM, strictly under 15 RPM)."""
    global _LAST_GEMINI_CALL_TS
    with _GEMINI_RATE_LOCK:
        now = time.monotonic()
        if _LAST_GEMINI_CALL_TS > 0.0:
            elapsed = now - _LAST_GEMINI_CALL_TS
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
                now = time.monotonic()
        _LAST_GEMINI_CALL_TS = now


def _format_exception_full_text(exc: BaseException) -> str:
    """Combine exception message and structured google-genai details payload for reliable quota inspection."""
    parts = [str(exc)]
    msg_attr = getattr(exc, "message", None)
    if msg_attr and str(msg_attr) not in parts[0]:
        parts.append(str(msg_attr))
    details_attr = getattr(exc, "details", None)
    if details_attr is not None:
        try:
            details_str = json.dumps(details_attr, ensure_ascii=False, default=str)
        except Exception:  # noqa: BLE001
            details_str = str(details_attr)
        if details_str not in parts[0]:
            parts.append(details_str)
    return " | ".join(parts)


def _is_rate_limit_429(exc: BaseException) -> bool:
    """Detect HTTP 429 / RESOURCE_EXHAUSTED rate-limit or quota-throttling responses."""
    code = getattr(exc, "code", None)
    status = str(getattr(exc, "status", "") or "").lower()
    msg_low = _format_exception_full_text(exc).lower()
    return (
        code == 429
        or "resource_exhausted" in status
        or "429" in msg_low
        or "resource_exhausted" in msg_low
        or "too many requests" in msg_low
        or "rate limit" in msg_low
        or "quota" in msg_low
    )


def _is_transient_503(exc: BaseException) -> bool:
    """Detect HTTP 503 / UNAVAILABLE transient model overload errors."""
    code = getattr(exc, "code", None)
    status = str(getattr(exc, "status", "") or "").lower()
    msg_low = _format_exception_full_text(exc).lower()
    return (
        code == 503
        or "unavailable" in status
        or "503" in msg_low
        or "service unavailable" in msg_low
        or "overloaded" in msg_low
    )


_DURATION_TOKEN_RE = re.compile(
    r"^(?:(?P<h>\d+(?:\.\d+)?)h)?(?:(?P<m>\d+(?:\.\d+)?)m)?(?:(?P<s>\d+(?:\.\d+)?)s?)?$",
    re.IGNORECASE,
)


def _parse_duration_seconds(token: str) -> float | None:
    clean = token.strip()
    if not clean:
        return None
    if re.match(r"^\d+(?:\.\d+)?$", clean):
        val = float(clean)
        return val if val >= 0 else None
    m = _DURATION_TOKEN_RE.match(clean)
    if not m:
        return None
    h, mins, secs = m.group("h"), m.group("m"), m.group("s")
    if h is None and mins is None and secs is None:
        return None
    total = float(h or 0.0) * 3600.0 + float(mins or 0.0) * 60.0 + float(secs or 0.0)
    return total if total >= 0 else None


def _extract_retry_delay_seconds(exc: BaseException) -> float | None:
    """Parse retryDelay (in seconds) from Google RPC RetryInfo or error message text."""
    full_text = _format_exception_full_text(exc)
    candidates: list[float] = []

    patterns = (
        r"""retry[_-]?delay['"\s:=]+['"]?([0-9]+(?:\.[0-9]+)?[hms](?:[0-9]+(?:\.[0-9]+)?[ms])*|[0-9]+(?:\.[0-9]+)?)['"]?""",
        r"""retry\s+in\s+([0-9]+(?:\.[0-9]+)?)\s*(?:s|sec|secs|seconds)?\b""",
        r"""retry[_-]?after['"\s:=]+['"]?([0-9]+(?:\.[0-9]+)?)['"]?""",
    )
    for pat in patterns:
        for match in re.finditer(pat, full_text, flags=re.IGNORECASE):
            parsed = _parse_duration_seconds(match.group(1))
            if parsed is not None and parsed > 0:
                candidates.append(parsed)

    return max(candidates) if candidates else None


def _is_per_day_quota_exhausted(exc: BaseException, retry_delay: float | None = None) -> bool:
    """Distinguish PerDay (RPD) exhaustion from transient PerMinute (RPM) 429 throttling.

    Immediately returns True when 429 text contains PerDay / GenerateRequestsPerDay or retryDelay > 120s.
    """
    if not _is_rate_limit_429(exc):
        return False
    full_low = _format_exception_full_text(exc).lower()
    if (
        "perday" in full_low
        or "generaterequestsperday" in full_low
        or "per_day" in full_low
        or "requests_per_day" in full_low
    ):
        return True
    delay = _extract_retry_delay_seconds(exc) if retry_delay is None else retry_delay
    if delay is not None and delay > GEMINI_PER_DAY_RETRY_DELAY_THRESHOLD_SECONDS:
        return True
    return False


def _is_auth_fatal_error(exc: BaseException) -> bool:
    code = getattr(exc, "code", None)
    msg_low = _format_exception_full_text(exc).lower()
    auth_markers = (
        "api_key_invalid",
        "api key not valid",
        "api key expired",
        "invalid api key",
        "unauthenticated",
        "permission_denied",
        "permission denied",
        "api_key_service_blocked",
        "未检测到环境变量 gemini_api_key",
    )
    return code in (401, 403) or any(m in msg_low for m in auth_markers)


def _create_genai_client(timeout: int = GEMINI_HARD_TIMEOUT_SECONDS) -> Any:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise GeminiFatalError("未检测到环境变量 GEMINI_API_KEY，请在 .env 或 GitHub Secrets 中配置。")
    from google import genai  # lazy import so unit tests run without live API
    from google.genai import types

    effective_timeout = int(timeout) if (timeout and int(timeout) > 0) else GEMINI_HARD_TIMEOUT_SECONDS
    http_opts = types.HttpOptions(
        timeout=effective_timeout * 1000,  # google-genai HttpOptions.timeout unit is milliseconds
        retry_options=types.HttpRetryOptions(attempts=1),
    )
    return genai.Client(api_key=api_key, http_options=http_opts)


def _invoke_with_hard_timeout(fn: Any, timeout_sec: int) -> Any:
    """Execute blocking SDK call in a daemon worker thread with strict wall-clock timeout."""
    result_queue: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)

    def _target() -> None:
        try:
            result_queue.put((True, fn()))
        except BaseException as exc:  # noqa: BLE001
            result_queue.put((False, exc))

    worker = threading.Thread(target=_target, name="gemini-sdk-call", daemon=True)
    worker.start()
    try:
        ok, payload = result_queue.get(timeout=timeout_sec)
    except queue.Empty as exc:
        raise TimeoutError(f"Gemini SDK 调用超时 (timeout={timeout_sec}s)") from exc
    if ok:
        return payload
    raise payload


def _classify_gemini_fatal_error(
    exc: BaseException,
    is_final_attempt: bool,
    model_name: str = "",
) -> GeminiFatalError | None:
    """Return GeminiFatalError if exception indicates invalid API key, PerDay exhaustion, or exhausted 429 retries."""
    if isinstance(exc, GeminiFatalError):
        return exc

    code = getattr(exc, "code", None)
    msg = _format_exception_full_text(exc)
    msg_low = msg.lower()

    # 1. Immediate auth / API key / invalid model errors (never retry)
    if _is_auth_fatal_error(exc):
        return GeminiFatalError(f"Gemini API Key 无效或无权限 (HTTP={code}): {msg}")

    if code == 404 and ("models/" in msg_low or "not_found" in msg_low or "not found" in msg_low):
        return GeminiFatalError(f"Gemini 模型名称无效或不可用 (HTTP=404, model={model_name}): {msg}")

    # 2. Immediate PerDay (RPD) quota exhaustion: NEVER wait/retry on this model!
    retry_delay = _extract_retry_delay_seconds(exc)
    if _is_per_day_quota_exhausted(exc, retry_delay=retry_delay):
        if model_name:
            _mark_model_rpd_exhausted(model_name)
        return GeminiModelRPDExhaustedError(
            f"Gemini 模型 [{model_name or 'unknown'}] 今日 PerDay 配额耗尽 (retryDelay={retry_delay}s): {msg}",
            model_name=model_name,
            retry_delay=retry_delay,
        )

    # 3. Non-PerDay 429 rate limit: only fatal after bounded retries are exhausted.
    if _is_rate_limit_429(exc) and is_final_attempt:
        return GeminiFatalError(
            f"Gemini API ({model_name or 'unknown'}) 非 PerDay 429 连续重试 {GEMINI_429_MAX_RETRIES} 次后仍限流: {msg}"
        )

    return None


def _call_structured_gemini(
    client: Any,
    model_name: str,
    system_instruction: str,
    user_content: str,
    response_schema: type[BaseModel],
    timeout: int = GEMINI_HARD_TIMEOUT_SECONDS,
    max_retries: int = GEMINI_MAX_RETRIES,
    request_counter: list[int] | None = None,
) -> Any:
    from google.genai import types

    effective_timeout = int(timeout) if (timeout and int(timeout) > 0) else GEMINI_HARD_TIMEOUT_SECONDS
    max_general_retries = max(0, int(max_retries))
    max_transient_429_503_retries = max(0, int(GEMINI_429_MAX_RETRIES))
    general_retries = 0
    transient_429_503_retries = 0
    http_opts = types.HttpOptions(
        timeout=effective_timeout * 1000,
        retry_options=types.HttpRetryOptions(attempts=1),
    )

    while True:
        _pace_gemini_call()
        if request_counter is not None:
            request_counter[0] += 1
        try:
            def _do_call() -> Any:
                return client.models.generate_content(
                    model=model_name,
                    contents=user_content,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        response_schema=response_schema,
                        temperature=0.2,
                        http_options=http_opts,
                    ),
                )

            response = _invoke_with_hard_timeout(_do_call, timeout_sec=effective_timeout)
            if getattr(response, "parsed", None) is not None:
                return response.parsed
            text = (getattr(response, "text", None) or "").strip()
            if not text:
                raise ValueError("Empty response text from Gemini")
            return response_schema.model_validate_json(text)
        except Exception as exc:
            is_429 = _is_rate_limit_429(exc)
            is_503 = (not is_429) and _is_transient_503(exc)
            retry_delay = _extract_retry_delay_seconds(exc) if (is_429 or is_503) else None

            if is_429 and _is_per_day_quota_exhausted(exc, retry_delay=retry_delay):
                _mark_model_rpd_exhausted(model_name)
                delay_label = f"{retry_delay:.1f}s" if retry_delay is not None else "N/A"
                logger.warning(
                    "Gemini (%s) 触发 PerDay 今日额度耗尽 (retryDelay=%s)，严禁等待重试，立即标记该模型耗尽！",
                    model_name,
                    delay_label,
                )
                raise GeminiModelRPDExhaustedError(
                    f"Gemini 模型 [{model_name}] 今日 PerDay 配额已耗尽 (retryDelay={delay_label}): {exc}",
                    model_name=model_name,
                    retry_delay=retry_delay,
                ) from exc

            is_final = (
                (transient_429_503_retries >= max_transient_429_503_retries)
                if (is_429 or is_503)
                else (general_retries >= max_general_retries)
            )

            fatal_err = _classify_gemini_fatal_error(exc, is_final_attempt=is_final, model_name=model_name)
            if fatal_err is not None:
                raise fatal_err from exc

            if (is_429 or is_503) and not is_final:
                transient_429_503_retries += 1
                raw_wait = retry_delay if (retry_delay is not None and retry_delay > 0) else float(GEMINI_429_RETRY_WAIT_SECONDS)
                wait = min(float(raw_wait), 25.0)
                kind_label = "非PerDay-429" if is_429 else "503过载"
                logger.warning(
                    "Gemini (%s) 触发 %s (第 %d/%d 次重试, retryDelay=%s): %s — 等待 %.1fs 后重试...",
                    model_name,
                    kind_label,
                    transient_429_503_retries,
                    max_transient_429_503_retries,
                    f"{retry_delay:.1f}s" if retry_delay is not None else "未返回",
                    exc,
                    wait,
                )
                time.sleep(wait)
            elif not is_final:
                general_retries += 1
                wait = 3
                logger.warning(
                    "Gemini (%s) 调用超时或异常 (第 %d/%d 次重试，timeout=%ds): %s — %ds 后重试...",
                    model_name,
                    general_retries,
                    max_general_retries,
                    effective_timeout,
                    exc,
                    wait,
                )
                time.sleep(wait)
            else:
                raise


def screen_candidates_with_flash(
    client: Any,
    candidates: list[dict[str, Any]],
    fast_model: str,
    batch_size: int = FLASH_SCREEN_BATCH_SIZE,
    kept_sink: list[dict[str, Any]] | None = None,
    rejected_sink: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stage 1: Pre-filter locally with CMP/Raman keywords, then screen with gemini-3.5-flash-lite.

    Any candidate whose Stage 1 screening times out or is omitted is logged with [WARNING] and excluded
    from BOTH kept and rejected so it is NEVER sent unscreened to Stage 2 and NEVER written to seen_papers.json.
    """
    global _LAST_STAGE1_FUNNEL
    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    prefiltered_candidates: list[dict[str, Any]] = []
    local_rejected_count = 0
    raw_total = len(candidates)

    for c in candidates:
        if _passes_local_physics_prefilter(c):
            prefiltered_candidates.append(c)
        else:
            local_rejected_count += 1
            rejected.append(c)
            if rejected_sink is not None:
                rejected_sink.append(c)

    stage1_models_chain = _build_stage1_model_chain(fast_model or DEFAULT_GEMINI_FAST_MODEL)
    stage1_req_counter = [0]
    stage1_models_used: list[str] = []

    logger.info(
        "阶段一初筛准备 [配置模型=%s]：预筛前 %d 篇 -> 本地物理词预筛后 %d 篇（本地零API剔除 %d 篇）",
        stage1_models_chain[0],
        raw_total,
        len(prefiltered_candidates),
        local_rejected_count,
    )

    _LAST_STAGE1_FUNNEL = {
        "rawCount": raw_total,
        "prefilteredCount": len(prefiltered_candidates),
        "keptCount": 0,
        "stage1Requests": 0,
        "stage1Models": [],
        "configuredFastModel": stage1_models_chain[0],
        "logged": False,
    }

    if not prefiltered_candidates:
        logger.info("本地物理词预筛后无剩余候选，无需调用 Stage1 初筛 API")
        return kept, rejected

    for start in range(0, len(prefiltered_candidates), batch_size):
        batch = prefiltered_candidates[start : start + batch_size]
        payload_items = []
        for idx, c in enumerate(batch):
            key = c.get("doi") or f"nodoi_{start + idx}"
            c["_screenKey"] = key
            payload_items.append(
                {
                    "doi": key,
                    "journal": c.get("journal", ""),
                    "title": c.get("title", ""),
                    "abstract": (c.get("abstract") or "")[:1200],
                }
            )
        user_prompt = (
            "请对以下候选论文进行凝聚态物理与拉曼光谱相关性初筛，严格按 JSON 返回每篇的判定：\n"
            + json.dumps(payload_items, ensure_ascii=False)
        )

        res: ScreenBatchResponse | None = None
        batch_failed = False
        while True:
            available_models = [m for m in stage1_models_chain if not _is_model_rpd_exhausted(m)]
            if not available_models:
                _LAST_STAGE1_FUNNEL["keptCount"] = len(kept)
                _LAST_STAGE1_FUNNEL["stage1Requests"] = stage1_req_counter[0]
                _LAST_STAGE1_FUNNEL["stage1Models"] = list(stage1_models_used)
                raise GeminiModelRPDExhaustedError(
                    f"阶段一初筛接力链全部模型 ({' -> '.join(stage1_models_chain)}) 今日 PerDay 配额均已耗尽",
                    model_name=stage1_models_chain[-1],
                )
            active_fast_model = available_models[0]
            if active_fast_model not in stage1_models_used:
                stage1_models_used.append(active_fast_model)
            logger.info(
                "阶段一初筛 [实际调用模型=%s | timeout=%ds]：批量处理 %d–%d / %d...",
                active_fast_model,
                GEMINI_HARD_TIMEOUT_SECONDS,
                start + 1,
                start + len(batch),
                len(prefiltered_candidates),
            )
            try:
                res = _call_structured_gemini(
                    client=client,
                    model_name=active_fast_model,
                    system_instruction=FLASH_SCREENING_PROMPT,
                    user_content=user_prompt,
                    response_schema=ScreenBatchResponse,
                    timeout=GEMINI_HARD_TIMEOUT_SECONDS,
                    max_retries=GEMINI_MAX_RETRIES,
                    request_counter=stage1_req_counter,
                )
                break
            except GeminiModelRPDExhaustedError as rpd_exc:
                _mark_model_rpd_exhausted(active_fast_model)
                remaining = [m for m in stage1_models_chain if not _is_model_rpd_exhausted(m)]
                if remaining:
                    logger.warning(
                        "阶段一模型 [%s] 今日 PerDay 配额耗尽，零等待切换至备选模型 [%s] 继续初筛当前批次...",
                        active_fast_model,
                        remaining[0],
                    )
                    continue
                _LAST_STAGE1_FUNNEL["keptCount"] = len(kept)
                _LAST_STAGE1_FUNNEL["stage1Requests"] = stage1_req_counter[0]
                _LAST_STAGE1_FUNNEL["stage1Models"] = list(stage1_models_used)
                raise rpd_exc
            except GeminiFatalError:
                _LAST_STAGE1_FUNNEL["keptCount"] = len(kept)
                _LAST_STAGE1_FUNNEL["stage1Requests"] = stage1_req_counter[0]
                _LAST_STAGE1_FUNNEL["stage1Models"] = list(stage1_models_used)
                raise
            except Exception as exc:
                logger.warning(
                    "Stage1 初筛批次 (%d–%d, model=%s) 超时或解析失败：%s — 已跳过该批 %d 篇（严禁未初筛塞入 Stage2，且不写入已读账本）",
                    start + 1,
                    start + len(batch),
                    active_fast_model,
                    exc,
                    len(batch),
                )
                batch_failed = True
                break

        if batch_failed or res is None:
            continue

        decision_map = {normalize_doi(d.doi) or d.doi: d for d in res.decisions}
        for c in batch:
            key = c["_screenKey"]
            dec = decision_map.get(normalize_doi(key) or key)
            if dec is not None:
                if dec.keep:
                    c["_likelyRaman"] = dec.likely_raman
                    kept.append(c)
                    if kept_sink is not None:
                        kept_sink.append(c)
                else:
                    rejected.append(c)
                    if rejected_sink is not None:
                        rejected_sink.append(c)
            else:
                logger.warning(
                    "Stage1 初筛响应未包含论文 [%s] %s — 已跳过（不写入已读账本，次日滑动窗口将自动补抓）",
                    key,
                    (c.get("title") or "")[:80],
                )

    _LAST_STAGE1_FUNNEL["keptCount"] = len(kept)
    _LAST_STAGE1_FUNNEL["stage1Requests"] = stage1_req_counter[0]
    _LAST_STAGE1_FUNNEL["stage1Models"] = list(stage1_models_used)

    logger.info(
        "Stage1 初筛完成 [实际调用模型=%s | 请求=%d次]：预筛前 %d 篇 -> 本地物理词预筛后 %d 篇 -> Stage1 初筛通过 %d 篇（总剔除 %d 篇）",
        ",".join(stage1_models_used) or stage1_models_chain[0],
        stage1_req_counter[0],
        raw_total,
        len(prefiltered_candidates),
        len(kept),
        len(rejected),
    )
    return kept, rejected


def _build_pro_prompt_payload(
    sub_batch: list[dict[str, Any]],
    start_offset: int,
    run_date: str,
    channel_label: str,
) -> tuple[str, dict[str, dict[str, Any]], list[tuple[str, dict[str, Any]]]]:
    raw_by_doi: dict[str, dict[str, Any]] = {}
    ordered_keys: list[tuple[str, dict[str, Any]]] = []
    input_items = []
    for idx, c in enumerate(sub_batch):
        raw_d = str(c.get("doi") or "").strip()
        doi_key = normalize_doi(raw_d) or f"nodoi_{start_offset + idx}"
        raw_by_doi[doi_key] = c
        if raw_d:
            raw_by_doi[raw_d] = c
        ordered_keys.append((doi_key, c))

        authors_summary = [
            {
                "name": a.get("name", ""),
                "affiliations": (a.get("affiliations") or [])[:2],
                "isCorresponding": bool(a.get("isCorresponding")),
            }
            for a in (c.get("authors") or [])[:15]
        ]
        if len(c.get("authors") or []) > 15:
            last_a = c["authors"][-1]
            authors_summary.append(
                {
                    "name": last_a.get("name", ""),
                    "affiliations": (last_a.get("affiliations") or [])[:2],
                    "isCorresponding": bool(last_a.get("isCorresponding")),
                    "position": "last_author",
                }
            )
        input_items.append(
            {
                "doi": raw_d or doi_key,
                "journal": c.get("journal", ""),
                "journalGroup": c.get("journalGroup", ""),
                "date": c.get("date") or run_date,
                "pubStatus": c.get("pubStatus", "在线发表"),
                "title": c.get("title", ""),
                "abstract": (c.get("abstract") or "（元数据未提供摘要，请仅基于标题与已知物理背景严谨分析，切勿编造实验数据）")[:3000],
                "authors": authors_summary,
            }
        )

    user_prompt = (
        f"请严格遵循系统提示词规范，对以下 {len(input_items)} 篇{channel_label}批量进行深度物理剖析与拉曼角色三分类。"
        f"必须在一次 JSON 响应的 papers 数组中完整返回全部 {len(input_items)} 篇论文的结构化解析对象（每篇 doi 必须与输入一致）：\n"
        + json.dumps(input_items, ensure_ascii=False)
    )
    return user_prompt, raw_by_doi, ordered_keys


def analyze_papers_with_pro(
    client: Any,
    selected_candidates: list[dict[str, Any]],
    pro_model: str,
    journal_by_name: dict[str, dict[str, Any]],
    run_date: str,
    batch_size: int = STAGE2_PRO_BATCH_SIZE,
    system_prompt: str = GEMINI_SYSTEM_PROMPT,
    channel_label: str = "同行评审期刊论文",
    partial_sink: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Stage 2: Batched (5 papers/request) deep physics + Raman analysis with 3-model RPD relay.

    - Relay order: gemini-3.8-flash -> gemini-3.6-flash -> gemini-3.5-flash-lite (zero-wait handover on PerDay 429).
    - Hard timeout: 60s per API call; non-PerDay 429/503 retries at most 2 times with min(retryDelay, 25)s.
    - Never writes failed/unparsed papers into seen_papers.json / arxiv_seen.json.
    """
    global _LAST_STAGE1_FUNNEL
    analyzed_papers: list[dict[str, Any]] = []
    effective_batch_size = max(1, int(batch_size or STAGE2_PRO_BATCH_SIZE))
    model_chain = _build_stage2_model_chain(pro_model or DEFAULT_GEMINI_PRO_MODEL)
    stage2_req_counter = [0]
    stage2_models_calls: Counter[str] = Counter()

    # Prioritize likely-Raman and explicit Raman/phonon candidates into the earliest batches
    prioritized_candidates = sorted(selected_candidates, key=_stage2_candidate_priority_key)

    logger.info(
        "阶段二精读启动 [%s]：主模型=%s | 自动零等待接力链=%s | 待精读=%d 篇 | 批量大小=%d 篇/次 | timeout=%ds",
        channel_label,
        model_chain[0],
        " -> ".join(model_chain),
        len(prioritized_candidates),
        effective_batch_size,
        GEMINI_HARD_TIMEOUT_SECONDS,
    )

    def _parse_sub_batch_with_relay(
        sub_batch: list[dict[str, Any]],
        offset: int,
        retries: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        user_prompt, raw_by_doi, ordered_keys = _build_pro_prompt_payload(
            sub_batch=sub_batch,
            start_offset=offset,
            run_date=run_date,
            channel_label=channel_label,
        )

        while True:
            available_models = [m for m in model_chain if not _is_model_rpd_exhausted(m)]
            if not available_models:
                raise GeminiModelRPDExhaustedError(
                    f"阶段二接力链全部模型 ({' -> '.join(model_chain)}) 今日 PerDay 配额均已耗尽",
                    model_name=model_chain[-1],
                )
            active_model = available_models[0]
            logger.info(
                "阶段二批量精读 [实际调用模型=%s | %s]：处理第 %d–%d / %d 篇（单批 %d 篇）...",
                active_model,
                channel_label,
                offset + 1,
                offset + len(sub_batch),
                len(prioritized_candidates),
                len(sub_batch),
            )
            before_calls = stage2_req_counter[0]
            try:
                res: ProBatchResponse = _call_structured_gemini(
                    client=client,
                    model_name=active_model,
                    system_instruction=system_prompt,
                    user_content=user_prompt,
                    response_schema=ProBatchResponse,
                    timeout=GEMINI_HARD_TIMEOUT_SECONDS,
                    max_retries=retries,
                    request_counter=stage2_req_counter,
                )
                stage2_models_calls[active_model] += max(1, stage2_req_counter[0] - before_calls)
                break
            except GeminiModelRPDExhaustedError as rpd_exc:
                stage2_models_calls[active_model] += max(0, stage2_req_counter[0] - before_calls)
                _mark_model_rpd_exhausted(active_model)
                remaining = [m for m in model_chain if not _is_model_rpd_exhausted(m)]
                if remaining:
                    logger.warning(
                        "阶段二模型 [%s] 触发今日 PerDay 额度耗尽，零等待无缝接力至 [%s] 继续解析第 %d–%d 篇！",
                        active_model,
                        remaining[0],
                        offset + 1,
                        offset + len(sub_batch),
                    )
                    continue
                raise rpd_exc
            except GeminiFatalError as fatal_exc:
                stage2_models_calls[active_model] += max(0, stage2_req_counter[0] - before_calls)
                if not _is_auth_fatal_error(fatal_exc) and _is_rate_limit_429(fatal_exc):
                    _mark_model_rpd_exhausted(active_model)
                    remaining = [m for m in model_chain if not _is_model_rpd_exhausted(m)]
                    if remaining:
                        logger.warning(
                            "阶段二模型 [%s] 连续限流不可用，自动切换至接力模型 [%s] 继续解析第 %d–%d 篇！",
                            active_model,
                            remaining[0],
                            offset + 1,
                            offset + len(sub_batch),
                        )
                        continue
                raise

        batch_cleaned: list[dict[str, Any]] = []
        matched_ids: set[int] = set()
        raw_by_title = {
            normalize_title(cand.get("title", "")): cand
            for _, cand in ordered_keys
            if normalize_title(cand.get("title", ""))
        }
        for item in res.papers:
            item_dict = item.model_dump()
            norm_d = normalize_doi(item_dict.get("doi"))
            raw_match = raw_by_doi.get(norm_d) or raw_by_doi.get(item_dict.get("doi", ""))
            if raw_match is None and norm_d:
                arxiv_key = normalize_arxiv_id(norm_d)
                if arxiv_key:
                    raw_match = raw_by_doi.get(f"arxiv:{arxiv_key}")
            if raw_match is None:
                norm_item_title = normalize_title(item_dict.get("title_en", ""))
                if norm_item_title:
                    raw_match = raw_by_title.get(norm_item_title)
            if raw_match is None and len(sub_batch) == 1 and len(res.papers) == 1:
                raw_match = sub_batch[0]
            if raw_match is None:
                continue
            if id(raw_match) in matched_ids:
                continue
            matched_ids.add(id(raw_match))
            cleaned = enforce_postprocessing(item_dict, raw_match, journal_by_name, fallback_date=run_date)
            batch_cleaned.append(cleaned)

        missing = [cand for _, cand in ordered_keys if id(cand) not in matched_ids]
        if missing and len(res.papers) == len(sub_batch):
            # Positional fallback only when paper count matches 1-to-1 and remaining items couldn't match mangled DOI/title
            unmatched_outputs = [
                item.model_dump()
                for item in res.papers
                if normalize_doi(item.doi) not in {normalize_doi(p.get("doi")) for p in batch_cleaned}
            ]
            if len(unmatched_outputs) == len(missing):
                recovered: list[dict[str, Any]] = []
                for out_dict, raw_cand in zip(unmatched_outputs, missing):
                    cleaned = enforce_postprocessing(out_dict, raw_cand, journal_by_name, fallback_date=run_date)
                    batch_cleaned.append(cleaned)
                    recovered.append(raw_cand)
                if len(recovered) == len(missing):
                    missing = []

        return batch_cleaned, missing

    try:
        for start in range(0, len(prioritized_candidates), effective_batch_size):
            batch = prioritized_candidates[start : start + effective_batch_size]
            try:
                cleaned_list, missing_cands = _parse_sub_batch_with_relay(
                    batch,
                    offset=start,
                    retries=GEMINI_MAX_RETRIES,
                )
                analyzed_papers.extend(cleaned_list)
                if partial_sink is not None:
                    partial_sink.extend(cleaned_list)
                for mc in missing_cands:
                    logger.warning(
                        "Stage2 批量响应缺失单篇结果，已跳过（严禁写入已读账本，次日滑动窗口自动补抓）[%s] %s",
                        mc.get("doi") or "no-doi",
                        (mc.get("title") or "")[:90],
                    )
            except GeminiFatalError:
                raise
            except Exception as exc:
                is_timeout_or_overload = (
                    isinstance(exc, TimeoutError)
                    or "timeout" in str(exc).lower()
                    or "超时" in str(exc)
                    or _is_transient_503(exc)
                )
                if len(batch) > 2 and not is_timeout_or_overload:
                    mid = len(batch) // 2
                    logger.warning(
                        "Stage2 批次 (%d–%d) 结构化校验异常 (%s)，二分拆为 2 个子批次隔离异常论文（避免逐篇耗尽配额）...",
                        start + 1,
                        start + len(batch),
                        exc,
                    )
                    for sub_offset, half_batch in ((start, batch[:mid]), (start + mid, batch[mid:])):
                        try:
                            sub_cleaned, sub_missing = _parse_sub_batch_with_relay(
                                half_batch,
                                offset=sub_offset,
                                retries=0,
                            )
                            analyzed_papers.extend(sub_cleaned)
                            if partial_sink is not None:
                                partial_sink.extend(sub_cleaned)
                            for mc in sub_missing:
                                logger.warning(
                                    "Stage2 子批次缺失单篇结果，已跳过（不写入已读账本）[%s] %s",
                                    mc.get("doi") or "no-doi",
                                    (mc.get("title") or "")[:90],
                                )
                        except GeminiFatalError:
                            raise
                        except Exception as sub_exc:
                            for skipped_cand in half_batch:
                                logger.warning(
                                    "Stage2 子批次论文解析失败，已跳过（严禁写入已读账本，次日自动补抓）[%s] %s: %s",
                                    skipped_cand.get("doi") or "no-doi",
                                    (skipped_cand.get("title") or "")[:90],
                                    sub_exc,
                                )
                else:
                    for skipped_cand in batch:
                        logger.warning(
                            "Stage2 批次论文解析超时或失败，已跳过（严禁写入已读账本，次日自动补抓）[%s] %s: %s",
                            skipped_cand.get("doi") or "no-doi",
                            (skipped_cand.get("title") or "")[:90],
                            exc,
                        )
    finally:
        stage2_models_summary = (
            ", ".join(f"{m}({cnt}次)" for m, cnt in stage2_models_calls.items()) or f"{model_chain[0]}(0次)"
        )
        if not _LAST_STAGE1_FUNNEL.get("logged"):
            raw_x = int(_LAST_STAGE1_FUNNEL.get("rawCount", len(selected_candidates)))
            pref_y = int(_LAST_STAGE1_FUNNEL.get("prefilteredCount", len(selected_candidates)))
            kept_z = int(_LAST_STAGE1_FUNNEL.get("keptCount", len(selected_candidates)))
            s1_models = ",".join(_LAST_STAGE1_FUNNEL.get("stage1Models") or []) or str(
                _LAST_STAGE1_FUNNEL.get("configuredFastModel") or DEFAULT_GEMINI_FAST_MODEL
            )
            s1_reqs = int(_LAST_STAGE1_FUNNEL.get("stage1Requests", 0))
            _LAST_STAGE1_FUNNEL["logged"] = True
        else:
            raw_x = len(selected_candidates)
            pref_y = len(selected_candidates)
            kept_z = len(selected_candidates)
            s1_models = "频道预筛"
            s1_reqs = 0
        logger.info(
            "管线阶段调用汇总 [%s] | Stage1模型=%s (请求=%d次) | Stage2模型=%s | "
            "预筛前 %d 篇 -> 本地物理词预筛后 %d 篇 -> Stage1 初筛通过 %d 篇 -> Stage2 实际发起 %d 次请求（成功精读 %d 篇）",
            channel_label,
            s1_models,
            s1_reqs,
            stage2_models_summary,
            raw_x,
            pref_y,
            kept_z,
            stage2_req_counter[0],
            len(analyzed_papers),
        )

    analyzed_papers.sort(key=lambda p: (float(p.get("ramanScore") or 0), float(p.get("impactScore") or 0)), reverse=True)
    return analyzed_papers


# ==========================================
# Immutable Archiving & Silent Status Upgrades
# ==========================================
def apply_silent_status_updates(
    status_updates: list[dict[str, Any]],
    archive_dir: Path = ARCHIVE_DIR,
    seen_path: Path = SEEN_PAPERS_PATH,
    latest_path: Path = LATEST_PATH,
    catalog_path: Path = CATALOG_LIGHT_PATH,
) -> int:
    """Silently patch pubStatus in past archives, latest, catalog_light, and seen_papers without calling Gemini."""
    if not status_updates:
        return 0

    seen_papers = load_seen_papers(seen_path)
    by_doi = seen_papers["byDoi"]
    updated_archives: dict[str, list[dict[str, Any]]] = {}
    for upd in status_updates:
        arch_date = upd.get("archiveDate") or ""
        if arch_date:
            updated_archives.setdefault(arch_date, []).append(upd)

    patched_count = 0

    # 1. Patch each affected historical archive file (ONLY pubStatus field!)
    for arch_date, upds in updated_archives.items():
        arch_file = archive_dir / f"{arch_date}.json"
        if not arch_file.exists():
            continue
        arch_data = load_json(arch_file)
        if not arch_data or "papers" not in arch_data:
            continue
        upd_map = {normalize_doi(u["doi"]): normalize_pub_status(u["newStatus"]) for u in upds}
        changed = False
        for p in arch_data["papers"]:
            p_doi = normalize_doi(p.get("doi"))
            if p_doi in upd_map and p.get("pubStatus") != upd_map[p_doi]:
                p["pubStatus"] = upd_map[p_doi]
                changed = True
                patched_count += 1
        if changed:
            save_json(arch_file, arch_data)
            logger.info("静默更新历史归档 %s 中 %d 篇论文的见刊状态", arch_file.name, len(upd_map))

    # 2. Patch latest.json if affected
    if latest_path.exists():
        latest_data = load_json(latest_path)
        if latest_data and "papers" in latest_data:
            all_upd_map = {normalize_doi(u["doi"]): normalize_pub_status(u["newStatus"]) for u in status_updates}
            changed = False
            for p in latest_data["papers"]:
                p_doi = normalize_doi(p.get("doi"))
                if p_doi in all_upd_map and p.get("pubStatus") != all_upd_map[p_doi]:
                    p["pubStatus"] = all_upd_map[p_doi]
                    changed = True
            if changed:
                save_json(latest_path, latest_data)

    # 3. Patch catalog_light.json
    if catalog_path.exists():
        catalog = load_json(catalog_path, default=[])
        if isinstance(catalog, list):
            all_upd_map = {normalize_doi(u["doi"]): normalize_pub_status(u["newStatus"]) for u in status_updates}
            changed = False
            for item in catalog:
                c_doi = normalize_doi(item.get("doi"))
                if c_doi in all_upd_map and item.get("pubStatus") != all_upd_map[c_doi]:
                    item["pubStatus"] = all_upd_map[c_doi]
                    changed = True
            if changed:
                save_json(catalog_path, catalog)

    # 4. Update seen_papers.json ranks
    for upd in status_updates:
        d = normalize_doi(upd.get("doi"))
        if d in by_doi:
            new_st = normalize_pub_status(upd["newStatus"])
            by_doi[d]["pubStatus"] = new_st
            by_doi[d]["statusRank"] = pub_status_rank(new_st)
    save_seen_papers(seen_papers, seen_path)

    return patched_count


def _to_catalog_light_item(paper: dict[str, Any], archive_date: str) -> dict[str, Any]:
    raw_doi = str(paper.get("doi") or "").strip()
    is_arxiv_doi = raw_doi.lower().startswith("arxiv:")
    doi_out = format_arxiv_doi(raw_doi) if is_arxiv_doi else normalize_doi(raw_doi)
    return {
        "id": paper.get("id") or make_paper_id(doi_out, paper.get("titleEn", "")),
        "doi": doi_out,
        "url": paper.get("url") or build_paper_url(doi_out),
        "archiveDate": archive_date,
        "date": paper.get("date") or archive_date,
        "pubStatus": paper.get("pubStatus", "在线发表"),
        "journal": paper.get("journal", ""),
        "journalGroup": paper.get("journalGroup", ""),
        "journalColor": paper.get("journalColor", DEFAULT_JOURNAL_COLOR),
        "ramanScore": float(paper.get("ramanScore") or 0.0),
        "impactScore": float(paper.get("impactScore") or 0.0),
        "ramanRole": paper.get("ramanRole", "mention"),
        "materialFormula": paper.get("materialFormula", ""),
        "cmpCategories": paper.get("cmpCategories") or [],
        "ramanCategories": paper.get("ramanCategories") or [],
        "ramanKeywords": paper.get("ramanKeywords") or [],
        "titleEn": paper.get("titleEn", ""),
        "titleZh": paper.get("titleZh", ""),
        "authors": paper.get("authors", ""),
        "firstAuthors": paper.get("firstAuthors") or [],
        "correspondingAuthors": paper.get("correspondingAuthors") or [],
        "reason": paper.get("reason", ""),
    }


def rebuild_index_and_catalog(
    archive_dir: Path = ARCHIVE_DIR,
    index_path: Path = INDEX_PATH,
    catalog_path: Path = CATALOG_LIGHT_PATH,
    archive_rel_prefix: str = "data/archive",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Rebuild index.json and catalog_light.json from all immutable daily archives in archive_dir."""
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive_files = sorted(archive_dir.glob("*.json"), reverse=True)

    dates_list: list[dict[str, Any]] = []
    catalog_by_key: dict[str, dict[str, Any]] = {}
    rel_prefix = archive_rel_prefix.rstrip("/")

    for af in archive_files:
        if not re.match(r"^\d{4}-\d{2}-\d{2}\.json$", af.name):
            continue
        data = load_json(af)
        if not isinstance(data, dict):
            continue
        arch_date = data.get("date") or af.stem
        kpi = data.get("kpi") or {}
        papers = data.get("papers") or []
        dates_list.append(
            {
                "date": arch_date,
                "file": f"{rel_prefix}/{arch_date}.json",
                "fetchedCount": int(kpi.get("fetchedCount") or len(papers)),
                "selectedCount": int(kpi.get("selectedCount") or len(papers)),
                "ramanCoreCount": int(kpi.get("ramanCoreCount") or 0),
                "hotTopics": kpi.get("hotTopics") or [],
            }
        )
        for p in papers:
            key = normalize_doi(p.get("doi")) or p.get("id") or make_paper_id("", p.get("titleEn", ""))
            if key not in catalog_by_key:
                catalog_by_key[key] = _to_catalog_light_item(p, arch_date)

    dates_list.sort(key=lambda d: d["date"], reverse=True)
    latest_date = dates_list[0]["date"] if dates_list else today_cn_str()
    index_obj = {
        "latestDate": latest_date,
        "updatedAt": now_cn_iso(),
        "dates": dates_list,
    }
    catalog_list = sorted(
        catalog_by_key.values(),
        key=lambda x: (x["archiveDate"], x["ramanScore"]),
        reverse=True,
    )

    save_json(index_path, index_obj)
    save_json(catalog_path, catalog_list)
    return index_obj, catalog_list


def update_seen_ledger(
    selected_papers: list[dict[str, Any]],
    rejected_candidates: list[dict[str, Any]],
    archive_date: str,
    seen_path: Path = SEEN_PAPERS_PATH,
    failed_dois: set[str] | None = None,
    failed_fingerprints: set[str] | None = None,
) -> None:
    """Record ONLY successfully parsed or explicitly rejected papers in data/seen_papers.json.

    Papers in failed_dois / failed_fingerprints (timed out, 429-interrupted, or truncated)
    are strictly forbidden from entering seen_papers.json.
    """
    blocked_dois = {normalize_doi(d) for d in (failed_dois or set()) if normalize_doi(d)}
    blocked_fps = {str(fp).strip() for fp in (failed_fingerprints or set()) if str(fp).strip()}
    seen = load_seen_papers(seen_path)
    by_doi = seen["byDoi"]
    by_fp = seen["byFingerprint"]
    now_str = now_cn_iso()

    for p in selected_papers:
        doi = normalize_doi(p.get("doi"))
        if doi and doi in blocked_dois:
            continue
        title = p.get("titleEn", "")
        journal = p.get("journal", "")
        norm_title = normalize_title(title)
        first_last = extract_first_author_lastname(p.get("firstAuthors"))
        fp = make_title_fingerprint(title, journal, first_last)
        if fp and fp in blocked_fps:
            continue
        key = doi or f"fp:{fp}"
        pub_status = normalize_pub_status(p.get("pubStatus"))

        by_doi[key] = {
            "doi": doi,
            "titleNormalized": norm_title,
            "titleFingerprint": fp,
            "journal": journal,
            "firstAuthorLastName": first_last,
            "pubStatus": pub_status,
            "statusRank": pub_status_rank(pub_status),
            "archiveDate": archive_date,
            "firstSeenAt": by_doi.get(key, {}).get("firstSeenAt") or now_str,
            "selected": True,
        }
        if fp:
            by_fp[fp] = key

    for c in rejected_candidates:
        doi = normalize_doi(c.get("doi"))
        if doi and doi in blocked_dois:
            continue
        title = c.get("title", "")
        journal = c.get("journal", "")
        norm_title = normalize_title(title)
        first_last = extract_first_author_lastname(c.get("authors"))
        fp = make_title_fingerprint(title, journal, first_last)
        if fp and fp in blocked_fps:
            continue
        key = doi or f"fp:{fp}"
        if key in by_doi and by_doi[key].get("selected"):
            continue
        pub_status = normalize_pub_status(c.get("pubStatus"))
        by_doi[key] = {
            "doi": doi,
            "titleNormalized": norm_title,
            "titleFingerprint": fp,
            "journal": journal,
            "firstAuthorLastName": first_last,
            "pubStatus": pub_status,
            "statusRank": pub_status_rank(pub_status),
            "archiveDate": "",
            "firstSeenAt": by_doi.get(key, {}).get("firstSeenAt") or now_str,
            "selected": False,
        }
        if fp:
            by_fp[fp] = key

    save_seen_papers(seen, seen_path)


def write_daily_archive(
    run_date: str,
    new_papers: list[dict[str, Any]],
    fetched_total: int,
    archive_dir: Path = ARCHIVE_DIR,
    latest_path: Path = LATEST_PATH,
    index_path: Path = INDEX_PATH,
    catalog_path: Path = CATALOG_LIGHT_PATH,
    brief_path: Path | None = DAILY_BRIEF_PATH,
    archive_rel_prefix: str = "data/archive",
) -> dict[str, Any]:
    """Write immutable daily archive (merging by DOI on same-day rerun; never overwriting past dates)."""
    archive_dir.mkdir(parents=True, exist_ok=True)
    target_archive = archive_dir / f"{run_date}.json"

    existing_papers: list[dict[str, Any]] = []
    existing_fetched = 0
    if target_archive.exists():
        existing_data = load_json(target_archive) or {}
        is_seed_demo = "初始预览数据" in str(existing_data.get("syncLabel") or "")
        if not is_seed_demo or (fetched_total == 0 and not new_papers):
            existing_papers = existing_data.get("papers") or []
            existing_fetched = int((existing_data.get("kpi") or {}).get("fetchedCount") or 0)

    # Same-day merge by normalized DOI (preserve existing order/entries, append new)
    merged_by_key: dict[str, dict[str, Any]] = {}
    for p in existing_papers:
        key = normalize_doi(p.get("doi")) or p.get("id") or make_paper_id("", p.get("titleEn", ""))
        merged_by_key[key] = p
    for p in new_papers:
        key = normalize_doi(p.get("doi")) or p.get("id") or make_paper_id("", p.get("titleEn", ""))
        merged_by_key[key] = p

    merged_papers = sorted(
        merged_by_key.values(),
        key=lambda p: (float(p.get("ramanScore") or 0), float(p.get("impactScore") or 0)),
        reverse=True,
    )

    total_fetched = max(existing_fetched, fetched_total)
    kpi = compute_kpi(merged_papers, total_fetched)
    sync_time_hm = now_cn().strftime("%H:%M")

    archive_obj = {
        "date": run_date,
        "generatedAt": now_cn_iso(),
        "syncLabel": f"{run_date} · {sync_time_hm} 自动同步",
        "kpi": kpi,
        "papers": merged_papers,
    }

    save_json(target_archive, archive_obj)
    logger.info("已写入当日不可变归档：%s（共 %d 篇精选）", target_archive, len(merged_papers))

    # Update latest.json if this run_date is the latest or latest doesn't exist
    should_update_latest = True
    if latest_path.exists():
        cur_latest = load_json(latest_path) or {}
        cur_date = str(cur_latest.get("date") or "")
        if cur_date and cur_date > run_date:
            should_update_latest = False
    if should_update_latest:
        save_json(latest_path, archive_obj)

    rebuild_index_and_catalog(
        archive_dir=archive_dir,
        index_path=index_path,
        catalog_path=catalog_path,
        archive_rel_prefix=archive_rel_prefix,
    )

    if brief_path is not None:
        brief_md = generate_daily_brief_markdown(archive_obj)
        brief_path.parent.mkdir(parents=True, exist_ok=True)
        brief_path.write_text(brief_md, encoding="utf-8")
        logger.info("已更新 %s、%s、%s 与 %s", latest_path.name, index_path.name, catalog_path.name, brief_path.name)
    else:
        logger.info("已更新 %s、%s 与 %s", latest_path.name, index_path.name, catalog_path.name)

    return archive_obj


# ==========================================
# Orchestrator Function
# ==========================================
def run_analysis_and_archive(
    fetched_payload: dict[str, Any],
    limit: int = 0,
) -> dict[str, Any]:
    """Run Gemini Flash/Pro pipeline on fetched_payload and perform all immutable archiving."""
    load_env()
    run_date = fetched_payload.get("date") or today_cn_str()
    fetched_total = int(fetched_payload.get("fetchedTotal") or 0)
    status_updates = fetched_payload.get("statusUpdates") or []
    raw_candidates_in = list(fetched_payload.get("newCandidates") or [])
    truncated_dois: set[str] = {
        normalize_doi(d) for d in (fetched_payload.get("truncatedDeferredDois") or []) if normalize_doi(d)
    }
    truncated_fps: set[str] = set()

    if limit and limit > 0 and len(raw_candidates_in) > limit:
        new_candidates = raw_candidates_in[:limit]
        for dropped in raw_candidates_in[limit:]:
            d_drop = normalize_doi(dropped.get("doi"))
            if d_drop:
                truncated_dois.add(d_drop)
            fp_drop = dropped.get("titleFingerprint") or make_title_fingerprint(
                dropped.get("title", ""),
                dropped.get("journal", ""),
                extract_first_author_lastname(dropped.get("authors")),
            )
            if fp_drop:
                truncated_fps.add(fp_drop)
    else:
        new_candidates = raw_candidates_in

    # Step 1: Silently apply status upgrades (NO Gemini call, NO duplicate push)
    if status_updates:
        patched = apply_silent_status_updates(status_updates)
        logger.info("完成 %d 条历史文献见刊状态静默升级（未重复调用 Gemini）", patched)

    journal_by_name, _ = build_journal_lookup()
    analyzed_papers: list[dict[str, Any]] = []
    rejected_candidates: list[dict[str, Any]] = []
    deferred_fatal: GeminiFatalError | None = None

    if new_candidates:
        fast_model = os.getenv("GEMINI_FAST_MODEL", DEFAULT_GEMINI_FAST_MODEL).strip() or DEFAULT_GEMINI_FAST_MODEL
        pro_model = os.getenv("GEMINI_PRO_MODEL", DEFAULT_GEMINI_PRO_MODEL).strip() or DEFAULT_GEMINI_PRO_MODEL
        logger.info(
            "20 刊频道 Gemini 模型配置：Stage1初筛=%s | Stage2深度解析主模型=%s (自动回退链=%s)",
            fast_model,
            pro_model,
            " -> ".join(_build_stage2_model_chain(pro_model)),
        )
        kept_partial: list[dict[str, Any]] = []
        rejected_partial: list[dict[str, Any]] = []
        analyzed_partial: list[dict[str, Any]] = []
        try:
            client = _create_genai_client(timeout=GEMINI_HARD_TIMEOUT_SECONDS)
            kept_candidates, rejected_candidates = screen_candidates_with_flash(
                client=client,
                candidates=new_candidates,
                fast_model=fast_model,
                kept_sink=kept_partial,
                rejected_sink=rejected_partial,
            )
            if kept_candidates:
                analyzed_papers = analyze_papers_with_pro(
                    client=client,
                    selected_candidates=kept_candidates,
                    pro_model=pro_model,
                    journal_by_name=journal_by_name,
                    run_date=run_date,
                    batch_size=STAGE2_PRO_BATCH_SIZE,
                    partial_sink=analyzed_partial,
                )
            elif not _LAST_STAGE1_FUNNEL.get("logged"):
                _LAST_STAGE1_FUNNEL["logged"] = True
                logger.info(
                    "管线阶段调用汇总 [同行评审期刊论文] | Stage1模型=%s (请求=%d次) | Stage2模型=未调用(0次) | "
                    "预筛前 %d 篇 -> 本地物理词预筛后 %d 篇 -> Stage1 初筛通过 0 篇 -> Stage2 实际发起 0 次请求（成功精读 0 篇）",
                    ",".join(_LAST_STAGE1_FUNNEL.get("stage1Models") or []) or fast_model,
                    int(_LAST_STAGE1_FUNNEL.get("stage1Requests", 0)),
                    int(_LAST_STAGE1_FUNNEL.get("rawCount", len(new_candidates))),
                    int(_LAST_STAGE1_FUNNEL.get("prefilteredCount", 0)),
                )
        except GeminiFatalError as exc:
            deferred_fatal = exc
            rejected_candidates = rejected_partial
            analyzed_partial.sort(
                key=lambda p: (float(p.get("ramanScore") or 0), float(p.get("impactScore") or 0)),
                reverse=True,
            )
            analyzed_papers = analyzed_partial
            if not _LAST_STAGE1_FUNNEL.get("logged"):
                _LAST_STAGE1_FUNNEL["logged"] = True
                logger.info(
                    "管线阶段调用汇总 [同行评审期刊论文(中断抢救)] | Stage1模型=%s (请求=%d次) | Stage2模型=未进入(0次) | "
                    "预筛前 %d 篇 -> 本地物理词预筛后 %d 篇 -> Stage1 初筛通过 %d 篇 -> Stage2 实际发起 0 次请求",
                    ",".join(_LAST_STAGE1_FUNNEL.get("stage1Models") or []) or fast_model,
                    int(_LAST_STAGE1_FUNNEL.get("stage1Requests", 0)),
                    int(_LAST_STAGE1_FUNNEL.get("rawCount", len(new_candidates))),
                    int(_LAST_STAGE1_FUNNEL.get("prefilteredCount", 0)),
                    len(kept_partial),
                )
            logger.error(
                "[FATAL] 20 刊频道遇到 Gemini 配额/鉴权错误，正在优先抢救保存已完成的 %d 篇精选解析与 %d 篇初筛记录（其余未解析候选保留至次日补抓）：%s",
                len(analyzed_papers),
                len(rejected_candidates),
                exc,
            )

        succeeded_dois = {normalize_doi(p.get("doi")) for p in analyzed_papers if normalize_doi(p.get("doi"))}
        rejected_dois = {normalize_doi(c.get("doi")) for c in rejected_candidates if normalize_doi(c.get("doi"))}
        succeeded_titles = {normalize_title(p.get("titleEn", "")) for p in analyzed_papers if normalize_title(p.get("titleEn", ""))}
        rejected_titles = {normalize_title(c.get("title", "")) for c in rejected_candidates if normalize_title(c.get("title", ""))}

        failed_dois = set(truncated_dois)
        failed_fps = set(truncated_fps)
        for c in new_candidates:
            c_doi = normalize_doi(c.get("doi"))
            c_nt = normalize_title(c.get("title", ""))
            is_done = (c_doi and c_doi in (succeeded_dois | rejected_dois)) or (
                not c_doi and c_nt and c_nt in (succeeded_titles | rejected_titles)
            )
            if not is_done:
                if c_doi:
                    failed_dois.add(c_doi)
                c_fp = c.get("titleFingerprint") or make_title_fingerprint(
                    c.get("title", ""),
                    c.get("journal", ""),
                    extract_first_author_lastname(c.get("authors")),
                )
                if c_fp:
                    failed_fps.add(c_fp)

        skipped_count = len(new_candidates) - len(analyzed_papers) - len(rejected_candidates)
        if skipped_count > 0:
            logger.warning(
                "20 刊频道共有 %d 篇候选未完成解析，已严格排除在 seen_papers.json 之外（次日 3 天滑动窗口自动补抓）",
                skipped_count,
            )
    else:
        failed_dois = set(truncated_dois)
        failed_fps = set(truncated_fps)
        logger.info(
            "当日无新增候选论文，跳过 Gemini 解析（预筛前 0 篇 -> 本地物理词预筛后 0 篇 -> Stage1 初筛通过 0 篇 -> Stage2 实际发起 0 次请求）"
        )

    # Update seen_papers.json ledger (strictly excluding failed_dois & failed_fps)
    if analyzed_papers or rejected_candidates:
        update_seen_ledger(
            selected_papers=analyzed_papers,
            rejected_candidates=rejected_candidates,
            archive_date=run_date,
            failed_dois=failed_dois,
            failed_fingerprints=failed_fps,
        )

    # Write immutable archive & derived files (on fatal error, only write if at least 1 paper was rescued
    # so we never overwrite latest.json with an empty archive when the very first API call failed)
    archive_obj: dict[str, Any] | None = None
    if deferred_fatal is None or analyzed_papers:
        archive_obj = write_daily_archive(
            run_date=run_date,
            new_papers=analyzed_papers,
            fetched_total=fetched_total,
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RamanPulse Gemini 双阶段深度解析与归档脚本")
    parser.add_argument("--input", type=Path, default=TMP_FETCHED_PATH, help="fetch_papers.py 输出的中间 JSON 路径")
    parser.add_argument("--limit", type=int, default=0, help="限制送入 Gemini 的最大候选篇数（0 表示不限）")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    fetched = load_json(args.input)
    if not fetched:
        logger.error("未找到抓取结果文件：%s，请先运行 fetch_papers.py", args.input)
        sys.exit(1)
    try:
        run_analysis_and_archive(fetched_payload=fetched, limit=args.limit)
    except FatalPipelineError as exc:
        logger.error("[FATAL] %s", exc)
        sys.exit(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
