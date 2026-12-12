"""Shared constants, normalization utilities, and I/O helpers for RamanPulse."""

from __future__ import annotations

import difflib
import hashlib
import html
import json
import logging
import os
import re
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None  # type: ignore[assignment]


# ==========================================
# Directory & File Paths
# ==========================================
ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT_DIR / "config"
DATA_DIR = ROOT_DIR / "data"
ARCHIVE_DIR = DATA_DIR / "archive"

JOURNALS_CONFIG_PATH = CONFIG_DIR / "journals.json"
SEEN_PAPERS_PATH = DATA_DIR / "seen_papers.json"
LATEST_PATH = DATA_DIR / "latest.json"
INDEX_PATH = DATA_DIR / "index.json"
CATALOG_LIGHT_PATH = DATA_DIR / "catalog_light.json"
DAILY_BRIEF_PATH = DATA_DIR / "daily_brief.md"
TMP_FETCHED_PATH = DATA_DIR / ".tmp_fetched.json"


# ==========================================
# Timezone (UTC+8, Beijing Time)
# ==========================================
TZ_CN = timezone(timedelta(hours=8))


def now_cn() -> datetime:
    return datetime.now(TZ_CN)


def today_cn_str() -> str:
    return now_cn().strftime("%Y-%m-%d")


def now_cn_iso() -> str:
    return now_cn().isoformat(timespec="seconds")


# ==========================================
# Domain Constants (aligned with reference_ui.html)
# ==========================================
JOURNAL_GROUPS: list[str] = [
    "Nature / npj 系列",
    "Science / NSR",
    "APS 系列",
    "ACS 系列",
    "Wiley 系列",
    "IOP / AIP 系列",
]

CMP_CATEGORIES: list[str] = [
    "二维材料与范德华异质结构",
    "莫尔超晶格",
    "声子与晶格动力学",
    "磁性与自旋电子学",
    "超导",
    "拓扑物态",
    "电荷密度波",
    "铁电与多铁材料",
    "激子绝缘体",
    "量子输运与STM",
]

RAMAN_CATEGORIES: list[str] = [
    "二维材料拉曼光谱",
    "莫尔体系与层间声子",
    "声子与电子-声子耦合",
    "手性声子",
    "磁性拉曼散射",
    "超导相关拉曼研究",
    "SERS与TERS",
    "拉曼光谱新技术与仪器方法",
]

RAMAN_KEYWORDS_WHITELIST: list[str] = [
    "Raman spectroscopy",
    "Raman scattering",
    "Resonance Raman",
    "Polarized Raman",
    "Low-frequency Raman",
    "Interlayer phonons",
    "Davydov splitting",
    "Phonon modes",
    "Raman tensor",
    "Electron-phonon coupling",
    "Spin-phonon coupling",
    "Chiral phonons",
    "Double-magnon scattering",
    "SERS",
    "TERS",
    "Plasmon-enhanced Raman",
]

RAMAN_ROLE_LABELS: dict[str, str] = {
    "experimental": "实验拉曼",
    "theoretical": "理论拉曼计算",
    "mention": "仅讨论/提及",
}

PUB_STATUS_RANKS: dict[str, int] = {
    "新接收": 1,
    "ASAP 上线": 2,
    "Early View": 2,
    "在线发表": 3,
    "正式刊出": 4,
}

DEFAULT_JOURNAL_COLOR = (
    "bg-slate-50 text-slate-700 border-slate-200 "
    "dark:bg-slate-800 dark:text-slate-300 dark:border-slate-700"
)

UNCONFIRMED_CORRESPONDING_NOTE = "需全文确认（通常为末位作者）"


# ==========================================
# Logging & Env Setup
# ==========================================
def load_env() -> None:
    if load_dotenv is not None:
        env_path = ROOT_DIR / ".env"
        if env_path.exists():
            load_dotenv(env_path, override=False)


def setup_logging(name: str = "ramanpulse") -> logging.Logger:
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    logger = logging.getLogger(name)
    logger.setLevel(level)
    return logger


# ==========================================
# Normalization & Deduplication Helpers
# ==========================================
_DOI_PREFIX_RE = re.compile(
    r"^\s*(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\u4e00-\u9fff]+")

_SUB_MAP = str.maketrans("0123456789+-=()aeoxhklmnpst", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜ")
_SUP_MAP = str.maketrans("0123456789+-=()in", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁱⁿ")


def normalize_doi(doi: str | None) -> str:
    """Normalize DOI to lowercase without URL prefix or trailing punctuation."""
    if not doi:
        return ""
    cleaned = _DOI_PREFIX_RE.sub("", str(doi).strip())
    cleaned = cleaned.strip().rstrip(".,;)")
    return cleaned.lower()


def is_arxiv_record(
    doi: str | None = None,
    url: str | None = None,
    journal: str | None = None,
    source: str | None = None,
) -> bool:
    """Strictly detect arXiv preprints to enforce peer-reviewed journal whitelist."""
    norm_doi = normalize_doi(doi)
    if norm_doi.startswith("10.48550/arxiv") or "arxiv" in norm_doi:
        return True
    for field in (url, journal, source):
        if field and "arxiv" in str(field).lower():
            return True
    return False


def strip_html(text: str | None) -> str:
    """Remove HTML/JATS tags and collapse whitespace."""
    if not text:
        return ""
    unescaped = html.unescape(str(text))
    no_tags = _HTML_TAG_RE.sub("", unescaped)
    return re.sub(r"\s+", " ", no_tags).strip()


def _replace_sub(match: re.Match[str]) -> str:
    inner = _HTML_TAG_RE.sub("", html.unescape(match.group(1)))
    if all(ch in "0123456789+-=()aeoxhklmnpst" for ch in inner):
        return inner.translate(_SUB_MAP)
    return inner


def _replace_sup(match: re.Match[str]) -> str:
    inner = _HTML_TAG_RE.sub("", html.unescape(match.group(1)))
    if all(ch in "0123456789+-=()in" for ch in inner):
        return inner.translate(_SUP_MAP)
    return inner


def html_to_unicode_plain(text: str | None) -> str:
    """Convert HTML chemical/phonon subscripts & superscripts to readable Unicode plain text."""
    if not text:
        return ""
    s = str(text)
    s = re.sub(r"<\s*sub\s*>(.*?)<\s*/\s*sub\s*>", _replace_sub, s, flags=re.IGNORECASE | re.DOTALL)
    s = re.sub(r"<\s*sup\s*>(.*?)<\s*/\s*sup\s*>", _replace_sup, s, flags=re.IGNORECASE | re.DOTALL)
    s = _HTML_TAG_RE.sub("", s)
    s = html.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_title(title: str | None) -> str:
    """Normalize title for fingerprinting and similarity comparison."""
    plain = strip_html(title)
    plain = unicodedata.normalize("NFKC", plain).lower()
    return _NON_ALNUM_RE.sub("", plain)


def extract_first_author_lastname(authors: Any) -> str:
    """Extract normalized last name of the first author."""
    if not authors:
        return ""
    if isinstance(authors, list) and authors:
        first = authors[0]
        if isinstance(first, dict):
            family = first.get("family") or first.get("lastName") or ""
            if family:
                return _NON_ALNUM_RE.sub("", unicodedata.normalize("NFKC", str(family)).lower())
            name = first.get("name") or ""
            return _extract_lastname_from_string(str(name))
        return _extract_lastname_from_string(str(first))
    if isinstance(authors, str):
        first_chunk = re.split(r"[,;、]| and ", authors, maxsplit=1)[0]
        return _extract_lastname_from_string(first_chunk)
    return ""


def _extract_lastname_from_string(name: str) -> str:
    cleaned = strip_html(name)
    # Remove parenthetical notes e.g. "陈思远 (Siyuan Chen)" -> extract English part if present
    paren_match = re.search(r"\(([A-Za-z\s.\-]+)\)", cleaned)
    if paren_match:
        cleaned = paren_match.group(1)
    cleaned = re.sub(r"[†*]", "", cleaned).strip()
    if not cleaned:
        return ""
    if "," in cleaned:
        last = cleaned.split(",", 1)[0].strip()
    else:
        parts = cleaned.split()
        last = parts[-1] if parts else cleaned
    return _NON_ALNUM_RE.sub("", unicodedata.normalize("NFKC", last).lower())


def make_title_fingerprint(title: str, journal: str, first_author_lastname: str = "") -> str:
    """Build composite title fingerprint: normalized_title | normalized_journal | first_author_lastname."""
    norm_title = normalize_title(title)
    norm_journal = _NON_ALNUM_RE.sub("", unicodedata.normalize("NFKC", journal or "").lower())
    norm_author = _NON_ALNUM_RE.sub("", unicodedata.normalize("NFKC", first_author_lastname or "").lower())
    return f"{norm_title}|{norm_journal}|{norm_author}"


def title_similarity(norm_title_a: str, norm_title_b: str) -> float:
    """Compute SequenceMatcher similarity ratio between two normalized titles."""
    if not norm_title_a or not norm_title_b:
        return 0.0
    if norm_title_a == norm_title_b:
        return 1.0
    return difflib.SequenceMatcher(None, norm_title_a, norm_title_b).ratio()


def make_paper_id(doi: str | None, title: str = "") -> str:
    """Create stable deterministic paper ID from normalized DOI (or title fallback)."""
    key = normalize_doi(doi) or normalize_title(title) or "unknown"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
    return f"p_{digest}"


def normalize_pub_status(status: str | None) -> str:
    """Normalize publication status string to one of the standard Simplified Chinese labels."""
    if not status:
        return "在线发表"
    s = str(status).strip()
    low = s.lower()
    if s in PUB_STATUS_RANKS:
        return s
    if any(k in low for k in ("just accepted", "accepted manuscript", "accepted", "新接收")):
        return "新接收"
    if "asap" in low:
        return "ASAP 上线"
    if "early view" in low or "earlyview" in low:
        return "Early View"
    if any(k in low for k in ("正式刊出", "published in issue", "print", "issue")):
        return "正式刊出"
    return "在线发表"


def pub_status_rank(status: str | None) -> int:
    return PUB_STATUS_RANKS.get(normalize_pub_status(status), 3)


def format_authors_compact(
    first_authors: list[dict[str, Any]],
    corresponding_authors: list[dict[str, Any]],
    raw_authors: list[dict[str, Any]] | None = None,
) -> str:
    """Build compact author list string for card footer."""
    parts: list[str] = []
    seen_names: set[str] = set()

    def _short_name(full: str) -> str:
        clean = strip_html(full)
        m = re.search(r"\(([A-Za-z\s.\-]+)\)", clean)
        if m:
            clean = m.group(1).strip()
        return clean

    for fa in first_authors or []:
        nm = _short_name(str(fa.get("name", "")))
        if not nm:
            continue
        suffix = "†" if fa.get("coFirst") or fa.get("co_first") else ""
        parts.append(f"{nm}{suffix}")
        seen_names.add(nm.lower())

    if raw_authors and len(raw_authors) > len(parts) + len(corresponding_authors or []):
        parts.append("et al.")

    for ca in corresponding_authors or []:
        nm = _short_name(str(ca.get("name", "")))
        if not nm:
            continue
        if nm.lower() in seen_names:
            # Upgrade existing entry with *
            for idx, existing in enumerate(parts):
                if existing.rstrip("†").lower() == nm.lower():
                    parts[idx] = f"{existing}*"
                    break
        else:
            parts.append(f"{nm}*")
            seen_names.add(nm.lower())

    return ", ".join(parts) if parts else "未标注"


def format_first_authors_text(first_authors: list[dict[str, Any]] | None) -> str:
    if not first_authors:
        return "未标注"
    items = []
    for a in first_authors:
        name = strip_html(a.get("name", "")) or "未标注"
        aff = strip_html(a.get("affiliation", "")) or "机构待确认"
        dagger = "†" if a.get("coFirst") or a.get("co_first") else ""
        items.append(f"{name}{dagger}（{aff}）")
    return "、".join(items)


def format_corresponding_authors_text(corresponding_authors: list[dict[str, Any]] | None) -> str:
    if not corresponding_authors:
        return f"未标注（{UNCONFIRMED_CORRESPONDING_NOTE}）"
    items = []
    for a in corresponding_authors:
        name = strip_html(a.get("name", "")) or "未标注"
        aff = strip_html(a.get("affiliation", "")) or UNCONFIRMED_CORRESPONDING_NOTE
        items.append(f"{name}*（{aff}）")
    return "、".join(items)


# ==========================================
# JSON & Config File Helpers
# ==========================================
def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    tmp_path.replace(path)


def load_journals_config(path: Path = JOURNALS_CONFIG_PATH) -> dict[str, Any]:
    data = load_json(path)
    if not data or "journals" not in data:
        raise FileNotFoundError(f"Missing or invalid journals config: {path}")
    return data


def build_journal_lookup(
    config_path: Path = JOURNALS_CONFIG_PATH,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Return (by_name_lower, by_issn) lookup dicts for the 20 whitelisted journals."""
    cfg = load_journals_config(config_path)
    by_name: dict[str, dict[str, Any]] = {}
    by_issn: dict[str, dict[str, Any]] = {}
    for j in cfg["journals"]:
        by_name[j["name"].strip().lower()] = j
        if j.get("shortName"):
            by_name[j["shortName"].strip().lower()] = j
        for alias in j.get("aliases", []):
            by_name[alias.strip().lower()] = j
        for issn in j.get("issns", []):
            norm_issn = issn.strip().upper()
            by_issn[norm_issn] = j
            by_issn[norm_issn.replace("-", "")] = j
    return by_name, by_issn


def empty_seen_papers() -> dict[str, Any]:
    return {
        "version": 1,
        "updatedAt": None,
        "byDoi": {},
        "byFingerprint": {},
    }


def load_seen_papers(path: Path = SEEN_PAPERS_PATH) -> dict[str, Any]:
    data = load_json(path)
    if not isinstance(data, dict):
        return empty_seen_papers()
    data.setdefault("version", 1)
    data.setdefault("updatedAt", None)
    data.setdefault("byDoi", {})
    data.setdefault("byFingerprint", {})
    return data


def save_seen_papers(data: dict[str, Any], path: Path = SEEN_PAPERS_PATH) -> None:
    data["updatedAt"] = now_cn_iso()
    save_json(path, data)
