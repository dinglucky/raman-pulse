"""Multi-source academic paper fetcher and four-layer deduplication engine for RamanPulse.

Data sources (strictly excluding arXiv):
  1. Crossref API (by whitelisted ISSN + date window, polite mailto header)
  2. Official journal RSS Feeds (ASAP / Early View / Just Accepted priority)
  3. OpenAlex API (batch abstract_inverted_index reconstruction + author/institution/corresponding enrichment)
  4. Europe PMC API (fallback open-access abstract enrichment where applicable)

Four-layer deduplication:
  (a) Same-day cross-source fusion (by normalized DOI + normalized title)
  (b) Historical double-key fingerprint interception via data/seen_papers.json
      (normalized DOI + title_fingerprint + same-journal title similarity >= 0.92)
  (c) Publication status upgrade silent tracking (status_updates list; no Gemini re-run, no repeat card push)
  (d) Automatic filtering of Erratum / Correction / Corrigendum / Retraction / Editorial / News & Views
"""

from __future__ import annotations

import argparse
import email.utils
import os
import re
import sys
import time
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

from common import (  # noqa: E402
    HTTP_TIMEOUT_SECONDS,
    TMP_FETCHED_PATH,
    TZ_CN,
    DataSourceFatalError,
    FatalPipelineError,
    build_journal_lookup,
    extract_first_author_lastname,
    is_arxiv_record,
    load_env,
    load_journals_config,
    load_seen_papers,
    make_title_fingerprint,
    normalize_doi,
    normalize_pub_status,
    normalize_title,
    now_cn,
    now_cn_iso,
    pub_status_rank,
    save_json,
    setup_logging,
    strip_html,
    title_similarity,
    today_cn_str,
)

logger = setup_logging("ramanpulse.fetch")

CROSSREF_API = "https://api.crossref.org/works"
OPENALEX_API = "https://api.openalex.org/works"
EPMC_API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

DOI_EXTRACT_RE = re.compile(r"(10\.\d{4,9}/[^\s\"'<>?#]+)", re.IGNORECASE)

# Layer (d): Non-research / noise filters
EXCLUDED_CROSSREF_TYPES = {
    "editorial",
    "erratum",
    "retraction",
    "paratext",
    "peer-review",
    "book-review",
    "journal-issue",
    "journal-volume",
    "component",
    "other",
}

NOISE_TITLE_PATTERNS = [
    r"^\s*(?:author\s+|publisher\s+)?correction\b",
    r"^\s*erratum\b",
    r"^\s*corrigendum\b",
    r"^\s*retraction(?:\s+note|\s+notice)?\b",
    r"^\s*retracted(?:\s+article)?\b",
    r"^\s*expression\s+of\s+concern\b",
    r"^\s*editorial\b",
    r"^\s*news\s*(?:&|and)\s*views\b",
    r"^\s*news\s+feature\b",
    r"^\s*news\s+in\s+focus\b",
    r"^\s*world\s+view\b",
    r"^\s*research\s+highlight(?:s)?\b",
    r"^\s*matters\s+arising\b",
    r"^\s*reply\s+to\b",
    r"^\s*comment\s+on\b",
    r"^\s*addendum\b",
    r"^\s*obituary\b",
    r"^\s*in\s+brief\b",
    r"^\s*books\s*(?:&|and)\s*arts\b",
    r"^\s*(?:front|back|inside(?:\s+front|\s+back)?)\s+cover\b",
    r"^\s*cover\s+picture\b",
    r"^\s*masthead\b",
    r"^\s*table\s+of\s+contents\b",
    r"^\s*issue\s+information\b",
    r"^\s*acknowledg(?:e)?ment\s+to\s+referees\b",
    r"^\s*announcement\b",
    r"^\s*career\s+(?:column|feature|q&a)\b",
    r"\b(?:erratum|corrigendum|retraction\s+notice)\s*:",
]
NOISE_TITLE_RE = re.compile("|".join(NOISE_TITLE_PATTERNS), re.IGNORECASE)

TITLE_SIMILARITY_THRESHOLD = 0.92


# ==========================================
# Layer (d): Noise & Whitelist Filtering
# ==========================================
def is_noise_paper(title: str, doc_type: str = "", url: str = "") -> bool:
    """Return True if the item is an Erratum/Correction/Corrigendum/Retraction/Editorial/News & Views."""
    if doc_type and doc_type.strip().lower() in EXCLUDED_CROSSREF_TYPES:
        return True
    plain_title = strip_html(title)
    if not plain_title or len(plain_title) < 8:
        return True
    if NOISE_TITLE_RE.search(plain_title):
        return True
    low_url = (url or "").lower()
    if any(seg in low_url for seg in ("/news-and-views/", "/editorial/", "/correction/", "/erratum/")):
        return True
    return False


# ==========================================
# HTTP Session with Retry
# ==========================================
def build_http_session(mailto: str) -> requests.Session:
    session = requests.Session()
    ua = f"RamanPulse/1.0 (https://github.com/raman-pulse; mailto:{mailto})"
    session.headers.update(
        {
            "User-Agent": ua,
            "Accept": "application/json, application/xml, text/xml;q=0.9, */*;q=0.8",
        }
    )
    return session


def request_with_retry(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = HTTP_TIMEOUT_SECONDS,
    max_retries: int = 1,
    source_label: str = "",
) -> requests.Response | None:
    """Perform HTTP GET with forced 10s timeout and at most 1 retry; log [WARNING] and return None on single-source failure."""
    effective_timeout = min(int(timeout), HTTP_TIMEOUT_SECONDS) if timeout else HTTP_TIMEOUT_SECONDS
    total_attempts = 1 + max(0, int(max_retries))
    tag = f" [{source_label}]" if source_label else ""

    for attempt in range(1, total_attempts + 1):
        try:
            resp = session.get(url, params=params, headers=headers, timeout=effective_timeout)
            if resp.status_code == 200:
                return resp
            if resp.status_code in (429, 500, 502, 503, 504):
                if attempt < total_attempts:
                    wait = min(2**attempt, 4)
                    logger.warning(
                        "数据源临时返回 HTTP %s%s (%s)，第 %d/%d 次尝试，%ds 后重试...",
                        resp.status_code,
                        tag,
                        url,
                        attempt,
                        total_attempts,
                        wait,
                    )
                    time.sleep(wait)
                    continue
                logger.warning(
                    "数据源请求失败 HTTP %s%s (%s)，已跳过该单点源（次日滑动窗口将自动补抓）",
                    resp.status_code,
                    tag,
                    url,
                )
                return None
            logger.warning("数据源返回非 200 状态 HTTP %s%s (%s)，已跳过该单点源", resp.status_code, tag, url)
            return None
        except requests.Timeout as exc:
            if attempt < total_attempts:
                logger.warning(
                    "数据源请求超时 (timeout=%ds)%s (%s)，第 %d/%d 次尝试，准备重试...",
                    effective_timeout,
                    tag,
                    url,
                    attempt,
                    total_attempts,
                )
                time.sleep(1.5)
            else:
                logger.warning(
                    "数据源请求超时 (timeout=%ds)%s (%s): %s — 已跳过该单点源（次日滑动窗口将自动补抓）",
                    effective_timeout,
                    tag,
                    url,
                    exc,
                )
        except requests.RequestException as exc:
            if attempt < total_attempts:
                logger.warning(
                    "数据源网络异常%s (%s): %s，第 %d/%d 次尝试，准备重试...",
                    tag,
                    url,
                    exc,
                    attempt,
                    total_attempts,
                )
                time.sleep(1.5)
            else:
                logger.warning(
                    "数据源请求失败%s (%s): %s — 已跳过该单点源（次日滑动窗口将自动补抓）",
                    tag,
                    url,
                    exc,
                )
    return None


# ==========================================
# Source 1: Crossref API
# ==========================================
def _extract_crossref_date(item: dict[str, Any]) -> str:
    for key in ("published-online", "published-print", "published", "issued", "created"):
        part = item.get(key, {})
        date_parts = part.get("date-parts")
        if date_parts and date_parts[0]:
            dp = date_parts[0]
            year = dp[0]
            month = dp[1] if len(dp) > 1 else 1
            day = dp[2] if len(dp) > 2 else 1
            return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
    return today_cn_str()


def _infer_crossref_status(item: dict[str, Any], journal_meta: dict[str, Any]) -> str:
    pub_print = item.get("published-print")
    pub_online = item.get("published-online")
    volume = item.get("volume")
    issue = item.get("issue")
    page = item.get("page") or item.get("article-number")
    subtype = str(item.get("subtype") or "").lower()

    if "accepted" in subtype:
        return "新接收"
    if pub_print and (volume or page):
        return "正式刊出"
    if volume and issue and page:
        return "正式刊出"
    publisher = (journal_meta.get("publisher") or "").lower()
    if pub_online and not pub_print and not volume:
        if "american chemical society" in publisher:
            return "ASAP 上线"
        if "wiley" in publisher:
            return "Early View"
        return "在线发表"
    if volume and page:
        return "正式刊出"
    return "在线发表"


def _parse_crossref_authors(raw_authors: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for idx, a in enumerate(raw_authors or []):
        given = (a.get("given") or "").strip()
        family = (a.get("family") or "").strip()
        name = f"{given} {family}".strip() or (a.get("name") or "").strip()
        if not name:
            continue
        affs = [strip_html(aff.get("name", "")) for aff in (a.get("affiliation") or []) if aff.get("name")]
        result.append(
            {
                "name": name,
                "given": given,
                "family": family,
                "affiliations": affs,
                "sequence": a.get("sequence", "first" if idx == 0 else "additional"),
                "isCorresponding": False,
            }
        )
    return result


def fetch_crossref_for_journal(
    session: requests.Session,
    journal_meta: dict[str, Any],
    since_date: str,
    mailto: str,
    max_rows: int = 100,
    min_pub_date: str = "",
    health_stats: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    issns = journal_meta.get("issns") or []
    seen_local_dois: set[str] = set()

    for issn in issns:
        params = {
            "filter": f"issn:{issn},from-index-date:{since_date},type:journal-article",
            "rows": min(max_rows, 100),
            "sort": "indexed",
            "order": "desc",
            "mailto": mailto,
        }
        if health_stats is not None:
            health_stats["crossref_attempted"] = health_stats.get("crossref_attempted", 0) + 1
        resp = request_with_retry(
            session,
            CROSSREF_API,
            params=params,
            timeout=HTTP_TIMEOUT_SECONDS,
            max_retries=1,
            source_label=f"Crossref:{journal_meta['name']}:{issn}",
        )
        if not resp:
            continue
        if health_stats is not None:
            health_stats["crossref_ok"] = health_stats.get("crossref_ok", 0) + 1
        try:
            items = resp.json().get("message", {}).get("items", [])
        except ValueError as exc:
            logger.warning("Crossref JSON 解析失败 [%s] (ISSN=%s): %s — 已跳过", journal_meta["name"], issn, exc)
            continue

        for item in items:
            doi = normalize_doi(item.get("DOI"))
            if not doi or doi in seen_local_dois:
                continue
            titles = item.get("title") or []
            title = titles[0].strip() if titles else ""
            if is_arxiv_record(doi=doi, url=item.get("URL"), journal=journal_meta["name"], source="crossref"):
                continue
            if is_noise_paper(title, doc_type=item.get("type", ""), url=item.get("URL", "")):
                continue

            pub_date_str = _extract_crossref_date(item)
            if min_pub_date and pub_date_str < min_pub_date:
                continue

            seen_local_dois.add(doi)
            abstract = strip_html(item.get("abstract", ""))
            # Clean leading "Abstract" word often present in JATS abstracts
            abstract = re.sub(r"^\s*abstract\s*[:.\-]?\s*", "", abstract, flags=re.IGNORECASE)

            records.append(
                {
                    "doi": doi,
                    "title": title,
                    "journal": journal_meta["name"],
                    "journalGroup": journal_meta["journalGroup"],
                    "journalColor": journal_meta["journalColor"],
                    "date": pub_date_str,
                    "pubStatus": _infer_crossref_status(item, journal_meta),
                    "abstract": abstract,
                    "authors": _parse_crossref_authors(item.get("author")),
                    "volume": str(item.get("volume") or ""),
                    "issue": str(item.get("issue") or ""),
                    "pages": str(item.get("page") or item.get("article-number") or ""),
                    "url": item.get("URL") or f"https://doi.org/{doi}",
                    "docType": item.get("type") or "journal-article",
                    "sources": ["crossref"],
                }
            )
    return records


# ==========================================
# Source 2: Official RSS Feeds
# ==========================================
def _extract_rss_doi(entry: Any) -> str:
    for key in ("prism_doi", "dc_identifier", "doi", "id", "link"):
        val = entry.get(key)
        if not val:
            continue
        if isinstance(val, list):
            val = " ".join(str(v) for v in val)
        m = DOI_EXTRACT_RE.search(str(val))
        if m:
            return normalize_doi(m.group(1))
    summary = str(entry.get("summary") or "")
    m = DOI_EXTRACT_RE.search(summary)
    if m:
        return normalize_doi(m.group(1))
    return ""


def _extract_rss_date(entry: Any) -> tuple[str, datetime | None]:
    for key in ("published_parsed", "updated_parsed"):
        parsed = entry.get(key)
        if parsed:
            try:
                dt = datetime(*parsed[:6], tzinfo=timezone.utc).astimezone(TZ_CN)
                return dt.strftime("%Y-%m-%d"), dt
            except (TypeError, ValueError):
                pass
    for key in ("prism_publicationdate", "dc_date", "published", "updated"):
        raw = entry.get(key)
        if not raw:
            continue
        raw_s = str(raw).strip()
        m = re.match(r"(\d{4}-\d{2}-\d{2})", raw_s)
        if m:
            try:
                dt = datetime.strptime(m.group(1), "%Y-%m-%d").replace(tzinfo=TZ_CN)
                return m.group(1), dt
            except ValueError:
                pass
        try:
            dt = email.utils.parsedate_to_datetime(raw_s).astimezone(TZ_CN)
            return dt.strftime("%Y-%m-%d"), dt
        except (TypeError, ValueError):
            pass
    return today_cn_str(), None


def _infer_rss_status(entry: Any, rss_url: str, journal_meta: dict[str, Any]) -> str:
    combined = f"{rss_url} {entry.get('title', '')} {entry.get('summary', '')}".lower()
    if "just accepted" in combined or "accepted manuscript" in combined:
        return "新接收"
    if "axatoc" in rss_url.lower() or "asap" in combined:
        return "ASAP 上线"
    if "early view" in combined or "most-recent" in rss_url.lower():
        if "wiley" in (journal_meta.get("publisher") or "").lower():
            return "Early View"
    return "在线发表"


def _parse_rss_authors(entry: Any) -> list[dict[str, Any]]:
    authors: list[dict[str, Any]] = []
    if entry.get("authors"):
        for a in entry.get("authors"):
            name = strip_html(a.get("name", ""))
            if name:
                authors.append({"name": name, "given": "", "family": "", "affiliations": [], "isCorresponding": False})
    elif entry.get("author"):
        for part in re.split(r",|;|\band\b", strip_html(entry.get("author"))):
            nm = part.strip()
            if nm:
                authors.append({"name": nm, "given": "", "family": "", "affiliations": [], "isCorresponding": False})
    return authors


def fetch_rss_for_journal(
    session: requests.Session,
    journal_meta: dict[str, Any],
    cutoff_dt: datetime,
    health_stats: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    rss_urls = journal_meta.get("rssUrls") or []
    rss_headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "application/rss+xml, application/xml, text/xml, */*;q=0.8",
    }

    for rss_url in rss_urls:
        if health_stats is not None:
            health_stats["rss_attempted"] = health_stats.get("rss_attempted", 0) + 1
        resp = request_with_retry(
            session,
            rss_url,
            headers=rss_headers,
            timeout=HTTP_TIMEOUT_SECONDS,
            max_retries=1,
            source_label=f"RSS:{journal_meta['name']}",
        )
        if not resp:
            continue
        if health_stats is not None:
            health_stats["rss_ok"] = health_stats.get("rss_ok", 0) + 1
        parsed = feedparser.parse(resp.content)
        entries = parsed.get("entries") or []
        if not entries:
            continue

        for entry in entries:
            title = strip_html(entry.get("title", ""))
            link = str(entry.get("link") or "")
            doi = _extract_rss_doi(entry)
            if is_arxiv_record(doi=doi, url=link, journal=journal_meta["name"], source="rss"):
                continue
            if is_noise_paper(title, url=link):
                continue

            date_str, entry_dt = _extract_rss_date(entry)
            if entry_dt is not None and entry_dt < cutoff_dt:
                continue

            summary = strip_html(entry.get("summary") or entry.get("description") or "")
            # Remove boilerplate publisher strings if very short
            if summary.lower().startswith("publication date:") and len(summary) < 120:
                summary = ""

            records.append(
                {
                    "doi": doi,
                    "title": title,
                    "journal": journal_meta["name"],
                    "journalGroup": journal_meta["journalGroup"],
                    "journalColor": journal_meta["journalColor"],
                    "date": date_str,
                    "pubStatus": _infer_rss_status(entry, rss_url, journal_meta),
                    "abstract": summary,
                    "authors": _parse_rss_authors(entry),
                    "volume": str(entry.get("prism_volume") or ""),
                    "issue": str(entry.get("prism_number") or ""),
                    "pages": str(entry.get("prism_startingpage") or ""),
                    "url": link or (f"https://doi.org/{doi}" if doi else ""),
                    "docType": "journal-article",
                    "sources": ["rss"],
                }
            )
        # If the primary RSS succeeded with entries, don't duplicate from fallback RSS
        if records:
            break
    return records


# ==========================================
# Source 3: OpenAlex Batch Enrichment
# ==========================================
def reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """Reconstruct readable abstract text from OpenAlex abstract_inverted_index."""
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted_index.items():
        if not isinstance(idxs, list):
            continue
        for pos in idxs:
            if isinstance(pos, int):
                positions.append((pos, word))
    if not positions:
        return ""
    positions.sort(key=lambda x: x[0])
    return re.sub(r"\s+", " ", " ".join(word for _, word in positions)).strip()


def enrich_with_openalex(
    session: requests.Session,
    records: list[dict[str, Any]],
    mailto: str,
    batch_size: int = 40,
) -> int:
    """Batch-query OpenAlex by DOI to enrich abstracts, affiliations, and corresponding authors."""
    doi_to_record = {r["doi"]: r for r in records if r.get("doi")}
    dois = list(doi_to_record.keys())
    if not dois:
        return 0

    enriched_count = 0
    for start in range(0, len(dois), batch_size):
        chunk = dois[start : start + batch_size]
        filter_val = "|".join(f"https://doi.org/{d}" for d in chunk)
        params = {
            "filter": f"doi:{filter_val}",
            "per-page": len(chunk),
            "mailto": mailto,
            "select": "doi,title,abstract_inverted_index,authorships,publication_date,biblio,type",
        }
        resp = request_with_retry(
            session,
            OPENALEX_API,
            params=params,
            timeout=HTTP_TIMEOUT_SECONDS,
            max_retries=1,
            source_label="OpenAlex",
        )
        if not resp:
            continue
        try:
            results = resp.json().get("results", [])
        except ValueError:
            continue

        for work in results:
            doi = normalize_doi(work.get("doi"))
            rec = doi_to_record.get(doi)
            if not rec:
                continue

            changed = False
            oa_abstract = reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
            if oa_abstract and len(oa_abstract) > len(rec.get("abstract") or ""):
                rec["abstract"] = oa_abstract
                changed = True

            # Enrich authorships (institutions & is_corresponding)
            oa_authorships = work.get("authorships") or []
            if oa_authorships:
                oa_authors: list[dict[str, Any]] = []
                for auth in oa_authorships:
                    author_obj = auth.get("author") or {}
                    name = (author_obj.get("display_name") or auth.get("raw_author_name") or "").strip()
                    if not name:
                        continue
                    insts = [
                        inst.get("display_name", "").strip()
                        for inst in (auth.get("institutions") or [])
                        if inst.get("display_name")
                    ]
                    if not insts and auth.get("raw_affiliation_strings"):
                        insts = [strip_html(s) for s in auth["raw_affiliation_strings"][:2] if s]
                    oa_authors.append(
                        {
                            "name": name,
                            "given": "",
                            "family": "",
                            "affiliations": insts,
                            "isCorresponding": bool(auth.get("is_corresponding")),
                        }
                    )
                if oa_authors:
                    rec["authors"] = _merge_author_lists(rec.get("authors") or [], oa_authors)
                    changed = True

            biblio = work.get("biblio") or {}
            if not rec.get("volume") and biblio.get("volume"):
                rec["volume"] = str(biblio["volume"])
            if not rec.get("issue") and biblio.get("issue"):
                rec["issue"] = str(biblio["issue"])
            if not rec.get("pages") and biblio.get("first_page"):
                fp = str(biblio["first_page"])
                lp = str(biblio.get("last_page") or "")
                rec["pages"] = f"{fp}-{lp}" if lp and lp != fp else fp

            if "openalex" not in rec["sources"]:
                rec["sources"].append("openalex")
            if changed:
                enriched_count += 1

    return enriched_count


# ==========================================
# Source 4: Europe PMC Fallback Enrichment
# ==========================================
def enrich_with_epmc(
    session: requests.Session,
    records: list[dict[str, Any]],
    journal_by_name: dict[str, dict[str, Any]],
    max_queries: int = 30,
) -> int:
    """Query Europe PMC for open-access journals when abstract is still missing."""
    enriched = 0
    queried = 0
    for rec in records:
        if queried >= max_queries:
            break
        if len(rec.get("abstract") or "") >= 120:
            continue
        doi = rec.get("doi")
        if not doi:
            continue
        j_meta = journal_by_name.get(rec["journal"].lower())
        if not j_meta or not j_meta.get("epmcEnabled"):
            continue

        queried += 1
        params = {
            "query": f'DOI:"{doi}"',
            "format": "json",
            "resultType": "core",
            "pageSize": 1,
        }
        resp = request_with_retry(
            session,
            EPMC_API,
            params=params,
            timeout=HTTP_TIMEOUT_SECONDS,
            max_retries=1,
            source_label=f"EuropePMC:{rec['journal']}",
        )
        if not resp:
            continue
        try:
            hits = resp.json().get("resultList", {}).get("result", [])
        except ValueError:
            continue
        if not hits:
            continue
        hit = hits[0]
        abstract = strip_html(hit.get("abstractText", ""))
        if abstract and len(abstract) > len(rec.get("abstract") or ""):
            rec["abstract"] = abstract
            if "europepmc" not in rec["sources"]:
                rec["sources"].append("europepmc")
            enriched += 1
    return enriched


# ==========================================
# Layer (a): Same-Day Cross-Source Fusion
# ==========================================
def _merge_author_lists(
    existing: list[dict[str, Any]], incoming: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if not existing:
        return incoming
    if not incoming:
        return existing

    # Prefer the list that carries more affiliation & corresponding info
    def _richness(lst: list[dict[str, Any]]) -> tuple[int, int, int]:
        has_corr = sum(1 for a in lst if a.get("isCorresponding"))
        has_aff = sum(1 for a in lst if a.get("affiliations"))
        return (has_corr, has_aff, len(lst))

    primary, secondary = (incoming, existing) if _richness(incoming) > _richness(existing) else (existing, incoming)
    merged = [dict(a) for a in primary]

    # Backfill missing affiliations / corresponding flags by last-name match
    sec_by_last: dict[str, dict[str, Any]] = {}
    for a in secondary:
        ln = extract_first_author_lastname([a])
        if ln:
            sec_by_last[ln] = a

    for a in merged:
        ln = extract_first_author_lastname([a])
        mate = sec_by_last.get(ln)
        if not mate:
            continue
        if not a.get("affiliations") and mate.get("affiliations"):
            a["affiliations"] = list(mate["affiliations"])
        if not a.get("isCorresponding") and mate.get("isCorresponding"):
            a["isCorresponding"] = True
    return merged


def _merge_two_records(base: dict[str, Any], inc: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    if not merged.get("doi") and inc.get("doi"):
        merged["doi"] = inc["doi"]
    if len(inc.get("title") or "") > len(merged.get("title") or ""):
        merged["title"] = inc["title"]
    if len(inc.get("abstract") or "") > len(merged.get("abstract") or ""):
        merged["abstract"] = inc["abstract"]
    if pub_status_rank(inc.get("pubStatus")) > pub_status_rank(merged.get("pubStatus")):
        merged["pubStatus"] = normalize_pub_status(inc.get("pubStatus"))
    merged["authors"] = _merge_author_lists(merged.get("authors") or [], inc.get("authors") or [])
    for field in ("volume", "issue", "pages", "url"):
        if not merged.get(field) and inc.get(field):
            merged[field] = inc[field]
    # Keep earliest valid date if base date is empty, otherwise prefer Crossref/recent non-empty
    if not merged.get("date") and inc.get("date"):
        merged["date"] = inc["date"]
    sources = list(merged.get("sources") or [])
    for s in inc.get("sources") or []:
        if s not in sources:
            sources.append(s)
    merged["sources"] = sources
    return merged


def fuse_same_day_records(raw_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Layer (a): Fuse duplicate items fetched across Crossref / OpenAlex / RSS on the same run."""
    fused: list[dict[str, Any]] = []
    doi_index: dict[str, int] = {}
    title_journal_index: dict[tuple[str, str], int] = {}

    for rec in raw_records:
        doi = normalize_doi(rec.get("doi"))
        rec["doi"] = doi
        rec["pubStatus"] = normalize_pub_status(rec.get("pubStatus"))
        norm_title = normalize_title(rec.get("title", ""))
        journal_low = (rec.get("journal") or "").strip().lower()

        target_idx: int | None = None
        if doi and doi in doi_index:
            target_idx = doi_index[doi]
        elif norm_title and (norm_title, journal_low) in title_journal_index:
            target_idx = title_journal_index[(norm_title, journal_low)]
        elif norm_title:
            # Fuzzy title match within same journal (>= 0.92)
            for idx, existing in enumerate(fused):
                if (existing.get("journal") or "").strip().lower() != journal_low:
                    continue
                if title_similarity(norm_title, normalize_title(existing.get("title", ""))) >= TITLE_SIMILARITY_THRESHOLD:
                    target_idx = idx
                    break

        if target_idx is not None:
            fused[target_idx] = _merge_two_records(fused[target_idx], rec)
            new_doi = fused[target_idx].get("doi")
            if new_doi:
                doi_index[new_doi] = target_idx
            new_nt = normalize_title(fused[target_idx].get("title", ""))
            if new_nt:
                title_journal_index[(new_nt, journal_low)] = target_idx
        else:
            idx = len(fused)
            fused.append(rec)
            if doi:
                doi_index[doi] = idx
            if norm_title:
                title_journal_index[(norm_title, journal_low)] = idx

    return fused


# ==========================================
# Layers (b) & (c): Historical Dedup & Silent Status Upgrade
# ==========================================
def deduplicate_against_history(
    fused_records: list[dict[str, Any]],
    seen_papers: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Layers (b) & (c):
    - Intercept already-seen papers by normalized DOI, exact title_fingerprint,
      or same-journal title similarity >= 0.92.
    - Detect publication status upgrades on previously selected papers without re-queuing them for Gemini.

    Returns: (new_candidates, status_updates, intercepted_count)
    """
    by_doi: dict[str, dict[str, Any]] = seen_papers.get("byDoi") or {}
    by_fp: dict[str, str] = seen_papers.get("byFingerprint") or {}

    # Build per-journal lookup for similarity >= 0.92 check
    seen_by_journal: dict[str, list[dict[str, Any]]] = {}
    for entry in by_doi.values():
        j_key = (entry.get("journal") or "").strip().lower()
        seen_by_journal.setdefault(j_key, []).append(entry)

    new_candidates: list[dict[str, Any]] = []
    status_updates: list[dict[str, Any]] = []
    seen_update_dois: set[str] = set()
    intercepted = 0

    for rec in fused_records:
        doi = normalize_doi(rec.get("doi"))
        title = rec.get("title", "")
        journal = rec.get("journal", "")
        norm_title = normalize_title(title)
        first_last = extract_first_author_lastname(rec.get("authors"))
        fp = make_title_fingerprint(title, journal, first_last)

        matched_entry: dict[str, Any] | None = None
        if doi and doi in by_doi:
            matched_entry = by_doi[doi]
        elif fp in by_fp and by_fp[fp] in by_doi:
            matched_entry = by_doi[by_fp[fp]]
        elif norm_title:
            for hist in seen_by_journal.get(journal.strip().lower(), []):
                hist_nt = hist.get("titleNormalized") or ""
                if title_similarity(norm_title, hist_nt) >= TITLE_SIMILARITY_THRESHOLD:
                    matched_entry = hist
                    break

        if matched_entry is not None:
            intercepted += 1
            # Layer (c): check publication status upgrade for selected archived papers only
            if matched_entry.get("selected"):
                new_status = normalize_pub_status(rec.get("pubStatus"))
                new_rank = pub_status_rank(new_status)
                old_status = normalize_pub_status(matched_entry.get("pubStatus"))
                old_rank = int(matched_entry.get("statusRank") or pub_status_rank(old_status))
                hist_doi = matched_entry.get("doi") or doi
                if new_rank > old_rank and hist_doi and hist_doi not in seen_update_dois:
                    seen_update_dois.add(hist_doi)
                    status_updates.append(
                        {
                            "doi": hist_doi,
                            "archiveDate": matched_entry.get("archiveDate") or "",
                            "oldStatus": old_status,
                            "newStatus": new_status,
                            "newStatusRank": new_rank,
                            "journal": journal,
                            "titleEn": title,
                        }
                    )
            continue

        rec["titleNormalized"] = norm_title
        rec["firstAuthorLastName"] = first_last
        rec["titleFingerprint"] = fp
        new_candidates.append(rec)

    return new_candidates, status_updates, intercepted


# ==========================================
# Orchestrator Function
# ==========================================
def fetch_and_deduplicate(
    days: int = 3,
    limit: int = 0,
    run_date: str | None = None,
    use_rss: bool = True,
    use_openalex: bool = True,
    use_epmc: bool = True,
    output_path: Path | None = TMP_FETCHED_PATH,
) -> dict[str, Any]:
    """Run full multi-source fetch and four-layer deduplication."""
    load_env()
    target_date = run_date or today_cn_str()
    mailto = os.getenv("CROSSREF_MAILTO", "ramanpulse@example.com").strip() or "ramanpulse@example.com"

    journals_cfg = load_journals_config()
    journals = journals_cfg["journals"]
    journal_by_name, _ = build_journal_lookup()
    seen_papers = load_seen_papers()

    since_dt = now_cn() - timedelta(days=max(days, 1))
    since_date_str = since_dt.strftime("%Y-%m-%d")
    min_pub_date_str = (now_cn() - timedelta(days=max(days, 1) + 30)).strftime("%Y-%m-%d")
    rss_cutoff_dt = now_cn() - timedelta(days=max(days, 1) + 2)

    session = build_http_session(mailto)
    raw_records: list[dict[str, Any]] = []
    source_stats = {"crossref": 0, "rss": 0, "openalexEnriched": 0, "epmcEnriched": 0}
    health_stats = {"crossref_attempted": 0, "crossref_ok": 0, "rss_attempted": 0, "rss_ok": 0}

    logger.info(
        "开始抓取 20 本重点监控期刊（窗口=%d 天，起始=%s，HTTP timeout=%ds，严格排除 arXiv）...",
        days,
        since_date_str,
        HTTP_TIMEOUT_SECONDS,
    )

    for j_meta in journals:
        j_name = j_meta["name"]
        cr_recs = fetch_crossref_for_journal(
            session,
            j_meta,
            since_date=since_date_str,
            mailto=mailto,
            min_pub_date=min_pub_date_str,
            health_stats=health_stats,
        )
        source_stats["crossref"] += len(cr_recs)
        raw_records.extend(cr_recs)

        rss_recs: list[dict[str, Any]] = []
        if use_rss:
            rss_recs = fetch_rss_for_journal(session, j_meta, cutoff_dt=rss_cutoff_dt, health_stats=health_stats)
            source_stats["rss"] += len(rss_recs)
            raw_records.extend(rss_recs)

        logger.debug("期刊 %-35s | Crossref=%d, RSS=%d", j_name, len(cr_recs), len(rss_recs))

    total_attempted = health_stats["crossref_attempted"] + health_stats["rss_attempted"]
    total_ok = health_stats["crossref_ok"] + health_stats["rss_ok"]
    if total_attempted > 0 and total_ok == 0:
        raise DataSourceFatalError(
            f"20 刊频道所有数据源请求全部失败（Crossref 0/{health_stats['crossref_attempted']} 成功, "
            f"RSS 0/{health_stats['rss_attempted']} 成功），请检查网络或上游接口状态！"
        )

    # Layer (a): same-day cross-source fusion
    fused = fuse_same_day_records(raw_records)
    logger.info(
        "抓取完成：原始 %d 条（Crossref=%d, RSS=%d）→ 同日跨源融合后 %d 篇",
        len(raw_records),
        source_stats["crossref"],
        source_stats["rss"],
        len(fused),
    )

    # Layers (b) & (c): historical dedup & silent status upgrade
    new_candidates, status_updates, intercepted = deduplicate_against_history(fused, seen_papers)
    logger.info(
        "历史指纹拦截 %d 篇 | 发现见刊状态静默升级 %d 篇 | 待解析新增候选 %d 篇",
        intercepted,
        len(status_updates),
        len(new_candidates),
    )

    # Apply debug limit before enrichment (prioritize Raman/condensed-matter hits across journals;
    # truncated candidates are NEVER written to seen_papers.json so the 3-day window catches them next run)
    truncated_dois: list[str] = []
    if limit and limit > 0 and len(new_candidates) > limit:
        _debug_priority_re = re.compile(
            r"\b(raman|phonon|moir[eé]|2d\s+material|van\s+der\s+waals|superconduct|ferroelectr|"
            r"magnon|chiral\s+phonon|ters|sers|graphene|mos2|wse2|tmd|kagome|topological|cdw|"
            r"charge\s+density\s+wave|exciton|spin[- ]phonon)\b",
            re.IGNORECASE,
        )

        def _debug_rank(rec: dict[str, Any]) -> tuple[int, int, str]:
            blob = f"{rec.get('title', '')} {rec.get('abstract', '')}"
            is_jrs = 1 if rec.get("journal") == "Journal of Raman Spectroscopy" else 0
            kw_hits = len(_debug_priority_re.findall(blob))
            return (is_jrs, kw_hits, rec.get("date") or "")

        new_candidates.sort(key=_debug_rank, reverse=True)
        for dropped in new_candidates[limit:]:
            d_norm = normalize_doi(dropped.get("doi"))
            if d_norm:
                truncated_dois.append(d_norm)
        logger.info(
            "调试参数 --limit=%d 生效，按拉曼/凝聚态相关性优先截取新增候选（%d → %d；其余 %d 篇未入围不写 seen_papers.json）",
            limit,
            len(new_candidates),
            limit,
            len(new_candidates) - limit,
        )
        new_candidates = new_candidates[:limit]

    # Enrich remaining new candidates via OpenAlex & Europe PMC
    if use_openalex and new_candidates:
        source_stats["openalexEnriched"] = enrich_with_openalex(session, new_candidates, mailto=mailto)
        logger.info("OpenAlex 批量补全完成：更新 %d 篇摘要/作者机构", source_stats["openalexEnriched"])

    if use_epmc and new_candidates:
        source_stats["epmcEnriched"] = enrich_with_epmc(session, new_candidates, journal_by_name)
        if source_stats["epmcEnriched"]:
            logger.info("Europe PMC 补充摘要完成：更新 %d 篇", source_stats["epmcEnriched"])

    payload = {
        "date": target_date,
        "fetchedAt": now_cn_iso(),
        "days": days,
        "fetchedTotal": len(fused),
        "interceptedCount": intercepted,
        "truncatedDeferredDois": truncated_dois,
        "sourceStats": source_stats,
        "statusUpdates": status_updates,
        "newCandidates": new_candidates,
    }

    if output_path is not None:
        save_json(output_path, payload)
        logger.info("已写入抓取中间结果：%s", output_path)

    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RamanPulse 多源文献抓取与四层去重脚本")
    parser.add_argument("--days", type=int, default=3, help="回溯抓取天数（默认 3）")
    parser.add_argument("--limit", type=int, default=0, help="调试限制最大新增候选篇数（0 表示不限）")
    parser.add_argument("--date", type=str, default=None, help="指定日期 YYYY-MM-DD（默认北京时间今日）")
    parser.add_argument("--output", type=Path, default=TMP_FETCHED_PATH, help="输出 JSON 路径")
    parser.add_argument("--no-rss", action="store_true", help="禁用官方 RSS 抓取")
    parser.add_argument("--no-openalex", action="store_true", help="禁用 OpenAlex 补全")
    parser.add_argument("--no-epmc", action="store_true", help="禁用 Europe PMC 补全")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        fetch_and_deduplicate(
            days=args.days,
            limit=args.limit,
            run_date=args.date,
            use_rss=not args.no_rss,
            use_openalex=not args.no_openalex,
            use_epmc=not args.no_epmc,
            output_path=args.output,
        )
    except FatalPipelineError as exc:
        logger.error("[FATAL] %s", exc)
        sys.exit(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
