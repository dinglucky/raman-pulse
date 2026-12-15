"""Comprehensive unit and integration tests for RamanPulse.

Runnable via either `pytest -v tests/test_pipeline.py` or `python -m unittest discover -s tests -v`.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from analyze_gemini import (  # noqa: E402
    _classify_gemini_fatal_error,
    analyze_papers_with_pro,
    apply_silent_status_updates,
    compute_kpi,
    enforce_postprocessing,
    generate_bibtex,
    generate_daily_brief_markdown,
    rebuild_index_and_catalog,
    run_analysis_and_archive,
    screen_candidates_with_flash,
    update_seen_ledger,
    write_daily_archive,
)
from common import (  # noqa: E402
    ARXIV_COND_MAT_CATEGORIES,
    CATALOG_LIGHT_PATH,
    DAILY_BRIEF_PATH,
    GEMINI_MAX_RETRIES,
    GEMINI_TIMEOUT_SECONDS,
    HTTP_TIMEOUT_SECONDS,
    INDEX_PATH,
    JOURNAL_GROUPS,
    JOURNALS_CONFIG_PATH,
    LATEST_PATH,
    SEEN_PAPERS_PATH,
    TZ_CN,
    UNCONFIRMED_CORRESPONDING_NOTE,
    DataSourceFatalError,
    FeishuFatalError,
    GeminiFatalError,
    build_journal_lookup,
    build_paper_url,
    html_to_unicode_plain,
    is_arxiv_record,
    load_journals_config,
    load_json,
    make_title_fingerprint,
    normalize_arxiv_id,
    normalize_doi,
    normalize_pub_status,
    normalize_title,
    parse_arxiv_id,
    pub_status_rank,
)
from fetch_arxiv import (  # noqa: E402
    apply_arxiv_silent_status_updates,
    filter_and_deduplicate_arxiv,
    fuse_arxiv_records,
    parse_arxiv_atom_xml,
    preselect_arxiv_candidates,
    score_arxiv_candidate,
    update_arxiv_seen_ledger,
)
from fetch_papers import (  # noqa: E402
    deduplicate_against_history,
    fuse_same_day_records,
    is_noise_paper,
    reconstruct_openalex_abstract,
)
from push_feishu_card import (  # noqa: E402
    build_feishu_card_payload,
    generate_feishu_sign,
    push_feishu_card,
)
from sync_feishu_bitable import (  # noqa: E402
    PROTECTED_USER_FIELDS,
    FeishuBitableClient,
    build_arxiv_required_field_specs,
    build_required_field_specs,
    build_status_update_payload,
    paper_to_bitable_fields,
    sync_arxiv_to_feishu_bitable,
    sync_to_feishu_bitable,
)


EXPECTED_20_JOURNALS = {
    "Nature",
    "Science",
    "Nature Physics",
    "Nature Materials",
    "Nature Nanotechnology",
    "Nature Communications",
    "Physical Review Letters",
    "Physical Review X",
    "Physical Review B",
    "Physical Review Materials",
    "Applied Physics Letters",
    "Advanced Materials",
    "Advanced Functional Materials",
    "Nano Letters",
    "ACS Nano",
    "2D Materials",
    "npj 2D Materials and Applications",
    "Journal of Raman Spectroscopy",
    "ACS Photonics",
    "National Science Review",
}


class TestJournalConfig(unittest.TestCase):
    def test_exact_20_journals_and_valid_metadata(self) -> None:
        cfg = load_journals_config(JOURNALS_CONFIG_PATH)
        journals = cfg["journals"]
        self.assertEqual(len(journals), 20)
        names = {j["name"] for j in journals}
        self.assertEqual(names, EXPECTED_20_JOURNALS)

        issn_re = re.compile(r"^\d{4}-\d{3}[\dX]$")
        for j in journals:
            self.assertIn(j["journalGroup"], JOURNAL_GROUPS)
            self.assertTrue(j["issns"], f"Missing ISSNs for {j['name']}")
            for issn in j["issns"]:
                self.assertRegex(issn, issn_re, f"Invalid ISSN {issn} for {j['name']}")
            self.assertTrue(j["rssUrls"], f"Missing RSS URLs for {j['name']}")
            self.assertFalse(is_arxiv_record(journal=j["name"], url=j["rssUrls"][0]))


class TestDeduplicationAndFiltering(unittest.TestCase):
    def test_arxiv_and_noise_filters(self) -> None:
        self.assertTrue(is_arxiv_record(doi="10.48550/arXiv.2612.01234"))
        self.assertTrue(is_arxiv_record(url="https://arxiv.org/abs/2612.01234"))
        self.assertFalse(is_arxiv_record(doi="10.1038/s41563-026-01942-x", journal="Nature Materials"))

        for noisy in (
            "Author Correction: Sliding ferroelectricity in MoS2",
            "Publisher Correction: Chiral phonons",
            "Erratum: High-pressure Raman study [Phys. Rev. B 114, 224508]",
            "Corrigendum to Raman scattering of graphene",
            "Retraction Note: Room-temperature superconductivity",
            "Editorial: Celebrating 20 years of 2D materials",
            "News & Views: Phonons take a twist",
            "Matters Arising: Re-examining Davydov splitting",
            "Front Cover: Adv. Mater. 2026",
        ):
            self.assertTrue(is_noise_paper(noisy), f"Should filter noisy title: {noisy}")

        self.assertTrue(is_noise_paper("A valid looking title about phonons", doc_type="erratum"))
        self.assertFalse(
            is_noise_paper("Low-frequency Raman spectroscopy of sliding ferroelectricity in 3R-MoS2")
        )

    def test_openalex_abstract_reconstruction(self) -> None:
        inv = {"Raman": [0], "scattering": [1, 4], "probes": [2], "chiral": [3], "modes.": [5]}
        self.assertEqual(reconstruct_openalex_abstract(inv), "Raman scattering probes chiral scattering modes.")

    def test_layer_a_same_day_cross_source_fusion(self) -> None:
        rec_cr = {
            "doi": "https://doi.org/10.1038/S41563-026-00001-X",
            "title": "Low-frequency shear modes in 3R-MoS<sub>2</sub>",
            "journal": "Nature Materials",
            "journalGroup": "Nature / npj 系列",
            "journalColor": "rose",
            "date": "2026-12-11",
            "pubStatus": "新接收",
            "abstract": "",
            "authors": [{"name": "Siyuan Chen", "affiliations": [], "isCorresponding": False}],
            "sources": ["crossref"],
        }
        rec_rss = {
            "doi": "",
            "title": "Low-frequency shear modes in 3R-MoS2",
            "journal": "Nature Materials",
            "journalGroup": "Nature / npj 系列",
            "journalColor": "rose",
            "date": "2026-12-11",
            "pubStatus": "在线发表",
            "abstract": "We track ultralow-frequency interlayer shear modes in 3R-MoS2 using polarized Raman.",
            "authors": [
                {"name": "Siyuan Chen", "affiliations": ["Tsinghua University"], "isCorresponding": False},
                {"name": "Mingyuan Zhang", "affiliations": ["IOP CAS"], "isCorresponding": True},
            ],
            "sources": ["rss"],
        }
        fused = fuse_same_day_records([rec_cr, rec_rss])
        self.assertEqual(len(fused), 1)
        merged = fused[0]
        self.assertEqual(merged["doi"], "10.1038/s41563-026-00001-x")
        self.assertEqual(merged["pubStatus"], "在线发表")
        self.assertIn("ultralow-frequency", merged["abstract"])
        self.assertEqual(set(merged["sources"]), {"crossref", "rss"})
        self.assertTrue(any(a.get("isCorresponding") for a in merged["authors"]))

    def test_layers_b_and_c_historical_dedup_and_silent_upgrade(self) -> None:
        title1 = "Direct optical tracking of sliding ferroelectric switching in 3R-MoS2 bilayers"
        fp1 = make_title_fingerprint(title1, "Nature Materials", "chen")
        seen = {
            "version": 1,
            "byDoi": {
                "10.1038/s41563-026-01942-x": {
                    "doi": "10.1038/s41563-026-01942-x",
                    "titleNormalized": normalize_title(title1),
                    "titleFingerprint": fp1,
                    "journal": "Nature Materials",
                    "firstAuthorLastName": "chen",
                    "pubStatus": "新接收",
                    "statusRank": 1,
                    "archiveDate": "2026-12-10",
                    "selected": True,
                },
                "10.1038/s41586-026-99999-0": {
                    "doi": "10.1038/s41586-026-99999-0",
                    "titleNormalized": normalize_title("Single-cell transcriptomics of zebrafish embryos"),
                    "titleFingerprint": make_title_fingerprint("Single-cell transcriptomics of zebrafish embryos", "Nature", "smith"),
                    "journal": "Nature",
                    "firstAuthorLastName": "smith",
                    "pubStatus": "在线发表",
                    "statusRank": 3,
                    "archiveDate": "",
                    "selected": False,
                },
            },
            "byFingerprint": {fp1: "10.1038/s41563-026-01942-x"},
        }

        incoming = [
            # 1. Exact DOI match with status upgrade (新接收 -> 正式刊出)
            {
                "doi": "10.1038/s41563-026-01942-x",
                "title": title1,
                "journal": "Nature Materials",
                "pubStatus": "正式刊出",
                "authors": [{"name": "Siyuan Chen"}],
            },
            # 2. Near-duplicate title (>= 0.92 similarity) without matching DOI
            {
                "doi": "10.1038/s41563-026-alt",
                "title": "Direct optical tracking of sliding ferroelectric switching in 3R-MoS2 bilayer",
                "journal": "Nature Materials",
                "pubStatus": "新接收",
                "authors": [{"name": "Siyuan Chen"}],
            },
            # 3. Previously rejected bio paper upgrading to 正式刊出 -> should NOT emit status_update
            {
                "doi": "10.1038/s41586-026-99999-0",
                "title": "Single-cell transcriptomics of zebrafish embryos",
                "journal": "Nature",
                "pubStatus": "正式刊出",
                "authors": [{"name": "J. Smith"}],
            },
            # 4. Brand-new paper
            {
                "doi": "10.1103/physrevlett.137.999999",
                "title": "Chiral phonon Zeeman splitting in monolayer WSe2",
                "journal": "Physical Review Letters",
                "pubStatus": "在线发表",
                "authors": [{"name": "A. Lee"}],
            },
        ]

        new_cands, status_updates, intercepted = deduplicate_against_history(incoming, seen)
        self.assertEqual(intercepted, 3)
        self.assertEqual(len(new_cands), 1)
        self.assertEqual(new_cands[0]["doi"], "10.1103/physrevlett.137.999999")
        self.assertEqual(len(status_updates), 1)
        self.assertEqual(status_updates[0]["doi"], "10.1038/s41563-026-01942-x")
        self.assertEqual(status_updates[0]["oldStatus"], "新接收")
        self.assertEqual(status_updates[0]["newStatus"], "正式刊出")


class TestGeminiPostprocessingAndArchive(unittest.TestCase):
    def test_mention_role_hard_redline_and_unconfirmed_corr(self) -> None:
        journal_by_name, _ = build_journal_lookup()
        ai_output = {
            "journal": "Physical Review X",
            "journalGroup": "APS 系列",
            "date": "2026-12-11",
            "pubStatus": "在线发表",
            "doi": "10.1103/PhysRevX.16.041052",
            "ramanScore": 8.9,  # Model erroneously gave high score for mention!
            "impactScore": 9.4,
            "materialFormula": "Ta<sub>2</sub>NiSe<sub>5</sub>",
            "cmpCategories": ["激子绝缘体", "非法分类"],
            "ramanCategories": ["声子与电子-声子耦合"],  # Must be cleared!
            "ramanRole": "mention",
            "ramanKeywords": ["Raman spectroscopy"],
            "title_en": "Atomic-scale STM study of Ta<sub>2</sub>NiSe<sub>5</sub>",
            "title_zh": "Ta<sub>2</sub>NiSe<sub>5</sub> 的原子尺度 STM 研究",
            "first_authors": [{"name": "K. Watanabe", "affiliation": "Tokyo Tech", "co_first": False}],
            "corresponding_authors": [{"name": "M. H. Fischer", "affiliation": "University of Zurich"}],
            "mechanism": "研究激子绝缘态机制。",
            "ramanFeature": "编造的拉曼峰位变化",  # MUST be nulled!
            "ramanMentionNote": "",
            "reason": "高质量 STM 研究。",
            "deepDive": {"background": "背景", "method": "方法", "innovations": ["创新1"], "limitations": "局限"},
        }
        raw = {
            "doi": "10.1103/physrevx.16.041052",
            "journal": "Physical Review X",
            "date": "2026-12-11",
            "pubStatus": "在线发表",
            "volume": "16",
            "pages": "041052",
            "authors": [
                {"name": "K. Watanabe", "given": "K.", "family": "Watanabe", "isCorresponding": False},
                {"name": "M. H. Fischer", "given": "M. H.", "family": "Fischer", "isCorresponding": False},
            ],
        }
        cleaned = enforce_postprocessing(ai_output, raw, journal_by_name, fallback_date="2026-12-11")
        self.assertEqual(cleaned["ramanRole"], "mention")
        self.assertIsNone(cleaned["ramanFeature"])
        self.assertEqual(cleaned["ramanCategories"], [])
        self.assertLessEqual(cleaned["ramanScore"], 5.0)
        self.assertTrue(cleaned["ramanMentionNote"])
        self.assertEqual(cleaned["cmpCategories"], ["激子绝缘体"])
        self.assertIn(UNCONFIRMED_CORRESPONDING_NOTE, cleaned["correspondingAuthors"][0]["affiliation"])
        self.assertIn("@article{watanabe2026", cleaned["bibtex"])
        self.assertNotIn("<sub>", cleaned["bibtex"])

    def test_immutable_archive_same_day_merge_and_silent_patch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            arch_dir = tmp / "archive"
            latest_p = tmp / "latest.json"
            index_p = tmp / "index.json"
            cat_p = tmp / "catalog_light.json"
            seen_p = tmp / "seen_papers.json"
            brief_p = tmp / "daily_brief.md"

            p_day1 = {
                "id": "p_1",
                "doi": "10.1038/s41563-026-00001-x",
                "journal": "Nature Materials",
                "journalGroup": "Nature / npj 系列",
                "journalColor": "rose",
                "date": "2026-12-10",
                "pubStatus": "新接收",
                "ramanScore": 9.5,
                "impactScore": 9.6,
                "materialFormula": "3R-MoS<sub>2</sub>",
                "cmpCategories": ["铁电与多铁材料"],
                "ramanCategories": ["二维材料拉曼光谱"],
                "ramanRole": "experimental",
                "ramanKeywords": ["Low-frequency Raman"],
                "titleEn": "Day 1 Paper",
                "titleZh": "第一天论文",
                "firstAuthors": [{"name": "A. Chen", "affiliation": "THU", "coFirst": False}],
                "correspondingAuthors": [{"name": "B. Zhang", "affiliation": "THU"}],
                "authors": "A. Chen, B. Zhang*",
                "mechanism": "核心机制原文不变",
                "ramanFeature": "拉曼特征原文不变",
                "ramanMentionNote": None,
                "reason": "推荐理由",
                "bibtex": "@article{chen2026day1}",
                "deepDive": {"background": "", "method": "", "innovations": [], "limitations": ""},
            }

            write_daily_archive("2026-12-10", [p_day1], 50, arch_dir, latest_p, index_p, cat_p, brief_p)
            update_seen_ledger([p_day1], [], "2026-12-10", seen_p)

            # Write Day 2 -> Day 1 file MUST remain intact
            p_day2a = dict(p_day1, id="p_2a", doi="10.1103/physrevlett.137.000001", date="2026-12-11", titleEn="Day 2 A")
            p_day2b = dict(p_day1, id="p_2b", doi="10.1103/physrevlett.137.000002", date="2026-12-11", titleEn="Day 2 B")
            write_daily_archive("2026-12-11", [p_day2a], 60, arch_dir, latest_p, index_p, cat_p, brief_p)
            # Same-day rerun merges p_day2b with p_day2a
            write_daily_archive("2026-12-11", [p_day2b], 65, arch_dir, latest_p, index_p, cat_p, brief_p)

            day2_data = load_json(arch_dir / "2026-12-11.json")
            self.assertEqual(len(day2_data["papers"]), 2)
            self.assertTrue((arch_dir / "2026-12-10.json").exists())

            # Silent status upgrade on Day 1 paper
            patched = apply_silent_status_updates(
                [{"doi": "10.1038/s41563-026-00001-x", "archiveDate": "2026-12-10", "oldStatus": "新接收", "newStatus": "正式刊出"}],
                archive_dir=arch_dir,
                seen_path=seen_p,
                latest_path=latest_p,
                catalog_path=cat_p,
            )
            self.assertEqual(patched, 1)
            day1_after = load_json(arch_dir / "2026-12-10.json")
            self.assertEqual(day1_after["papers"][0]["pubStatus"], "正式刊出")
            self.assertEqual(day1_after["papers"][0]["mechanism"], "核心机制原文不变")

            idx_data = load_json(index_p)
            self.assertEqual([d["date"] for d in idx_data["dates"]], ["2026-12-11", "2026-12-10"])
            cat_data = load_json(cat_p)
            self.assertEqual(len(cat_data), 3)
            day1_cat = next(x for x in cat_data if x["doi"] == "10.1038/s41563-026-00001-x")
            self.assertEqual(day1_cat["pubStatus"], "正式刊出")


class TestFeishuIntegrations(unittest.TestCase):
    def test_feishu_card_sign_and_truncation(self) -> None:
        ts = 1733900000
        secret = "test_secret_key"
        expected = base64.b64encode(
            hmac.new(f"{ts}\n{secret}".encode("utf-8"), b"", hashlib.sha256).digest()
        ).decode("utf-8")
        self.assertEqual(generate_feishu_sign(ts, secret), expected)

        arch = load_json(LATEST_PATH)
        payload = build_feishu_card_payload(arch, site_url="https://example.github.io/raman-pulse/", secret=secret, timestamp=ts)
        self.assertEqual(payload["msg_type"], "interactive")
        self.assertEqual(payload["sign"], expected)
        self.assertEqual(payload["timestamp"], str(ts))
        body_text = json.dumps(payload, ensure_ascii=False)
        self.assertIn("打开 RamanPulse 网页雷达", body_text)
        self.assertIn("https://doi.org/", body_text)

        # Force tight byte budget to verify priority truncation
        small_payload = build_feishu_card_payload(
            arch, site_url="https://example.github.io/raman-pulse/", max_bytes=3200
        )
        small_text = json.dumps(small_payload, ensure_ascii=False)
        self.assertLessEqual(len(small_text.encode("utf-8")), 3200)
        self.assertIn("受卡片长度限制", small_text)

    def test_feishu_card_graceful_skip_without_webhook(self) -> None:
        arch = load_json(LATEST_PATH)
        with patch.dict(os.environ, {"FEISHU_WEBHOOK_URL": ""}, clear=False):
            self.assertFalse(push_feishu_card(arch))

    def test_feishu_bitable_20_columns_idempotent_and_user_notes_protected(self) -> None:
        specs = build_required_field_specs()
        self.assertEqual(len(specs), 20)
        expected_cols = {
            "DOI", "抓取日期", "期刊", "见刊状态", "拉曼相关度", "拉曼研究类型",
            "英文标题", "中文标题", "材料体系", "A. 凝聚态分类", "B. 拉曼重点分类",
            "拉曼英文关键词", "一作及机构", "通讯作者及机构", "核心机制与创新",
            "拉曼关键特征", "推荐理由", "原文链接", "阅读状态", "个人精读笔记",
        }
        self.assertEqual({s["field_name"] for s in specs}, expected_cols)

        # HTML subscript cleaning check
        self.assertEqual(html_to_unicode_plain("3R-MoS<sub>2</sub> (~23.5 cm<sup>-1</sup>)"), "3R-MoS₂ (~23.5 cm⁻¹)")

        arch = load_json(LATEST_PATH)
        first_doi = normalize_doi(arch["papers"][0]["doi"])

        # Mock client to verify schema creation, idempotent DOI dedup, and STRICT note protection
        class FakeBitableClient(FeishuBitableClient):
            def __init__(self) -> None:
                self.created_fields: list[str] = []
                self.created_records: list[dict[str, Any]] = []
                self.updated_records: list[tuple[str, dict[str, Any]]] = []

            def ensure_schema(self) -> list[str]:
                self.created_fields = ["拉曼英文关键词", "个人精读笔记"]
                return self.created_fields

            def list_existing_dois(self) -> dict[str, dict[str, str]]:
                return {
                    first_doi: {
                        "record_id": "rec_existing_1",
                        "pub_status": "新接收",
                    }
                }

            def batch_create_records(self, records_fields: list[dict[str, Any]], chunk_size: int = 100) -> int:
                self.created_records.extend(records_fields)
                return len(records_fields)

            def update_record_status_only(self, record_id: str, new_status: str) -> None:
                payload = build_status_update_payload(new_status)
                self.updated_records.append((record_id, payload))

        fake = FakeBitableClient()
        res = sync_to_feishu_bitable(
            archive_data=arch,
            status_updates=[
                {"doi": first_doi, "newStatus": "正式刊出"},
            ],
            client=fake,
        )
        # 1 existing DOI skipped, remaining papers created
        self.assertEqual(res["created"], len(arch["papers"]) - 1)
        self.assertEqual(res["updated"], 1)
        # Newly inserted records have 阅读状态="未读" and cleaned Unicode subscripts
        for rec in fake.created_records:
            self.assertEqual(rec["阅读状态"], "未读")
            self.assertNotIn("<sub>", rec["材料体系"])
            self.assertNotIn("<sup>", rec["拉曼关键特征"])
        # Updated record MUST ONLY contain 见刊状态 and NEVER touch 阅读状态 or 个人精读笔记
        rec_id, upd_payload = fake.updated_records[0]
        self.assertEqual(rec_id, "rec_existing_1")
        self.assertEqual(upd_payload, {"见刊状态": "正式刊出"})
        self.assertTrue(PROTECTED_USER_FIELDS.isdisjoint(upd_payload.keys()))

    def test_feishu_bitable_graceful_skip_without_creds(self) -> None:
        arch = load_json(LATEST_PATH)
        with patch.dict(
            os.environ,
            {
                "FEISHU_APP_ID": "",
                "FEISHU_APP_SECRET": "",
                "FEISHU_BITABLE_APP_TOKEN": "",
                "FEISHU_BITABLE_TABLE_ID": "",
            },
            clear=False,
        ):
            res = sync_to_feishu_bitable(arch)
            self.assertEqual(res["skipped"], 1)


class TestDataFilesIntegrity(unittest.TestCase):
    def test_archive_and_index_files_valid(self) -> None:
        seen = load_json(SEEN_PAPERS_PATH)
        self.assertIsInstance(seen.get("byDoi"), dict)
        self.assertIsInstance(seen.get("byFingerprint"), dict)

        latest = load_json(LATEST_PATH)
        self.assertIsInstance(latest.get("papers"), list)
        self.assertGreater(len(latest["papers"]), 0)
        for p in latest["papers"]:
            if p.get("ramanRole") == "mention":
                self.assertIsNone(p.get("ramanFeature"))
                self.assertEqual(p.get("ramanCategories"), [])
                self.assertLessEqual(float(p.get("ramanScore") or 0), 5.0)

        idx = load_json(INDEX_PATH)
        self.assertTrue(idx.get("latestDate"))
        self.assertGreater(len(idx.get("dates") or []), 0)
        cat = load_json(CATALOG_LIGHT_PATH)
        self.assertGreaterEqual(len(cat), len(latest["papers"]))
        self.assertTrue(DAILY_BRIEF_PATH.exists())
        self.assertIn("RamanPulse", DAILY_BRIEF_PATH.read_text(encoding="utf-8"))


class TestArxivIsolatedChannel(unittest.TestCase):
    def test_arxiv_id_url_and_version_helpers(self) -> None:
        self.assertEqual(parse_arxiv_id("http://arxiv.org/abs/2612.05432v2"), ("2612.05432", 2))
        self.assertEqual(parse_arxiv_id("arXiv:2612.05432v1"), ("2612.05432", 1))
        self.assertEqual(normalize_arxiv_id("https://arxiv.org/pdf/2612.05432v3.pdf"), "2612.05432")
        self.assertEqual(build_paper_url("arXiv:2612.05432"), "https://arxiv.org/abs/2612.05432")
        self.assertEqual(build_paper_url("10.1038/s41563-026-01942-x"), "https://doi.org/10.1038/s41563-026-01942-x")
        self.assertEqual(normalize_pub_status("预印本 v2"), "预印本 v2")
        self.assertGreater(pub_status_rank("预印本 v2"), pub_status_rank("预印本 v1"))

    def test_atom_xml_parsing_prescreening_and_v1_to_v2_silent_upgrade(self) -> None:
        sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
          <entry>
            <id>http://arxiv.org/abs/2612.11111v2</id>
            <updated>2026-12-12T08:00:00Z</updated>
            <published>2026-12-10T08:00:00Z</published>
            <title>Helicity-resolved Raman spectroscopy of chiral phonons in 3R-MoS2</title>
            <summary>We report polarized low-frequency Raman scattering of interlayer shear modes in 3R-MoS2.</summary>
            <author>
              <name>Alice Wang</name>
              <arxiv:affiliation>Peking University</arxiv:affiliation>
            </author>
            <arxiv:primary_category term="cond-mat.mtrl-sci"/>
            <category term="cond-mat.mtrl-sci"/>
          </entry>
          <entry>
            <id>http://arxiv.org/abs/2612.22222v1</id>
            <updated>2026-12-12T09:00:00Z</updated>
            <published>2026-12-12T09:00:00Z</published>
            <title>Fractional Chern insulators in twisted bilayer MoTe2</title>
            <summary>We study topological flat bands in moire superlattices.</summary>
            <author><name>Bob Li</name></author>
            <arxiv:primary_category term="cond-mat.str-el"/>
            <category term="cond-mat.str-el"/>
          </entry>
        </feed>"""

        parsed = parse_arxiv_atom_xml(sample_xml)
        self.assertEqual(len(parsed), 2)
        fused = fuse_arxiv_records(parsed)
        self.assertEqual(fused[0]["journal"], "arXiv · cond-mat.mtrl-sci")
        self.assertEqual(fused[0]["journalGroup"], "cond-mat.mtrl-sci")
        self.assertEqual(fused[0]["pubStatus"], "预印本 v2")
        self.assertEqual(fused[0]["doi"], "arXiv:2612.11111")
        self.assertEqual(fused[0]["url"], "https://arxiv.org/abs/2612.11111")
        self.assertGreater(score_arxiv_candidate(fused[0]), score_arxiv_candidate(fused[1]))

        # Simulate 2612.11111 already seen as v1 -> should emit silent status upgrade to v2 and NOT re-queue
        arxiv_seen = {
            "version": 1,
            "byArxivId": {
                "2612.11111": {
                    "arxivId": "2612.11111",
                    "doi": "arXiv:2612.11111",
                    "version": 1,
                    "pubStatus": "预印本 v1",
                    "statusRank": 1,
                    "archiveDate": "2026-12-10",
                    "selected": True,
                }
            },
        }
        new_cands, status_updates, intercepted, _ = filter_and_deduplicate_arxiv(fused, arxiv_seen, days=3)
        self.assertEqual(intercepted, 1)
        self.assertEqual(len(new_cands), 1)
        self.assertEqual(new_cands[0]["arxivId"], "2612.22222")
        self.assertEqual(len(status_updates), 1)
        self.assertEqual(status_updates[0]["oldStatus"], "预印本 v1")
        self.assertEqual(status_updates[0]["newStatus"], "预印本 v2")

        top1 = preselect_arxiv_candidates(parsed, arxiv_limit=1)
        self.assertEqual(len(top1), 1)
        self.assertEqual(top1[0]["arxivId"], "2612.11111")

    def test_arxiv_postprocessing_bibtex_feishu_card_and_isolated_bitable(self) -> None:
        raw_arxiv = {
            "isArxiv": True,
            "arxivId": "2612.33333",
            "version": 1,
            "doi": "arXiv:2612.33333",
            "url": "https://arxiv.org/abs/2612.33333",
            "journal": "arXiv · cond-mat.supr-con",
            "journalGroup": "cond-mat.supr-con",
            "date": "2026-12-12",
            "pubStatus": "预印本 v1",
            "authors": [{"name": "Ming Zhang", "affiliations": ["IOP CAS"], "isCorresponding": False}],
        }
        ai_out = {
            "journal": "arXiv",
            "journalGroup": "cond-mat.supr-con",
            "date": "2026-12-12",
            "pubStatus": "在线发表",  # Should be overridden by 预印本 v1!
            "doi": "arXiv:2612.33333",
            "ramanScore": 9.2,
            "impactScore": 8.8,
            "materialFormula": "La<sub>3</sub>Ni<sub>2</sub>O<sub>7</sub>",
            "cmpCategories": ["超导"],
            "ramanCategories": ["超导相关拉曼研究"],
            "ramanRole": "experimental",
            "ramanKeywords": ["Electronic Raman"],
            "title_en": "Electronic Raman scattering of superconducting gap in La3Ni2O7",
            "title_zh": "La<sub>3</sub>Ni<sub>2</sub>O<sub>7</sub> 超导能隙的电子拉曼散射研究",
            "first_authors": [{"name": "Ming Zhang", "affiliation": "IOP CAS", "co_first": False}],
            "corresponding_authors": [{"name": "Ming Zhang", "affiliation": "IOP CAS"}],
            "mechanism": "揭示高压镍基超导配对对称性。",
            "ramanFeature": "B1g 通道低频对破坏峰揭示能隙各向异性。",
            "ramanMentionNote": None,
            "reason": "高压超导电子拉曼直接证据。",
            "deepDive": {"background": "背景", "method": "方法", "innovations": ["创新"], "limitations": "局限"},
        }
        paper = enforce_postprocessing(ai_out, raw_arxiv, {}, fallback_date="2026-12-12")
        self.assertEqual(paper["journal"], "arXiv · cond-mat.supr-con")
        self.assertEqual(paper["journalGroup"], "cond-mat.supr-con")
        self.assertIn(paper["journalGroup"], ARXIV_COND_MAT_CATEGORIES)
        self.assertEqual(paper["pubStatus"], "预印本 v1")
        self.assertEqual(paper["doi"], "arXiv:2612.33333")
        self.assertEqual(paper["url"], "https://arxiv.org/abs/2612.33333")
        self.assertIn("eprint={2612.33333}", paper["bibtex"])
        self.assertIn("archivePrefix={arXiv}", paper["bibtex"])

        # Feishu card includes arXiv >= 8.5 block & ?channel=arxiv direct button
        journal_arch = load_json(LATEST_PATH)
        arxiv_arch = {"date": journal_arch["date"], "kpi": {}, "papers": [paper]}
        card_payload = build_feishu_card_payload(
            journal_arch,
            site_url="https://example.github.io/raman-pulse/",
            arxiv_archive_data=arxiv_arch,
        )
        card_str = json.dumps(card_payload, ensure_ascii=False)
        self.assertIn("arXiv 拉曼预印本速递", card_str)
        self.assertIn("?channel=arxiv", card_str)
        self.assertIn("https://arxiv.org/abs/2612.33333", card_str)

        # Isolated arXiv Bitable skips cleanly when FEISHU_BITABLE_ARXIV_TABLE_ID is blank
        with patch.dict(os.environ, {"FEISHU_BITABLE_ARXIV_TABLE_ID": ""}, clear=False):
            skip_res = sync_arxiv_to_feishu_bitable(arxiv_arch)
            self.assertEqual(skip_res["skipped"], 1)

        # Isolated arXiv Bitable schema & idempotent sync check
        arxiv_specs = build_arxiv_required_field_specs()
        self.assertEqual(len(arxiv_specs), 20)
        self.assertEqual(arxiv_specs[0]["field_name"], "arXiv ID")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            a_arch_dir = tmp / "arxiv_archive"
            a_latest = tmp / "arxiv_latest.json"
            a_index = tmp / "arxiv_index.json"
            a_cat = tmp / "arxiv_catalog_light.json"
            a_seen = tmp / "arxiv_seen.json"

            write_daily_archive(
                "2026-12-12",
                [paper],
                120,
                archive_dir=a_arch_dir,
                latest_path=a_latest,
                index_path=a_index,
                catalog_path=a_cat,
                brief_path=None,
                archive_rel_prefix="data/arxiv_archive",
            )
            update_arxiv_seen_ledger([paper], [], "2026-12-12", seen_path=a_seen)
            patched = apply_arxiv_silent_status_updates(
                [{"arxivId": "2612.33333", "archiveDate": "2026-12-12", "newStatus": "预印本 v2"}],
                archive_dir=a_arch_dir,
                seen_path=a_seen,
                latest_path=a_latest,
                catalog_path=a_cat,
            )
            self.assertEqual(patched, 1)
            self.assertEqual(load_json(a_latest)["papers"][0]["pubStatus"], "预印本 v2")
            self.assertEqual(load_json(a_index)["dates"][0]["file"], "data/arxiv_archive/2026-12-12.json")

    def test_tuesday_peak_truncated_candidates_never_seen_and_caught_up_wednesday(self) -> None:
        # Friday 15:00 EST = Saturday 04:00 BJT (2026-12-11T20:00:00Z), announced in Tuesday's peak batch!
        tuesday_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
          <entry>
            <id>http://arxiv.org/abs/2612.90001v1</id>
            <updated>2026-12-14T16:00:00Z</updated>
            <published>2026-12-14T16:00:00Z</published>
            <title>Polarized Raman scattering of chiral phonons and interlayer shear modes in 3R-MoS2</title>
            <summary>Resonance Raman spectroscopy and Raman tensor analysis of Davydov splitting in 3R-MoS2.</summary>
            <author><name>Author One</name></author>
            <arxiv:primary_category term="cond-mat.mtrl-sci"/>
            <category term="cond-mat.mtrl-sci"/>
          </entry>
          <entry>
            <id>http://arxiv.org/abs/2612.90002v1</id>
            <updated>2026-12-13T12:00:00Z</updated>
            <published>2026-12-13T12:00:00Z</published>
            <title>Low-frequency Raman spectroscopy of spin-phonon coupling in CrSBr</title>
            <summary>Magneto-Raman scattering reveals magnon-phonon hybridization in 2D CrSBr.</summary>
            <author><name>Author Two</name></author>
            <arxiv:primary_category term="cond-mat.mtrl-sci"/>
            <category term="cond-mat.mtrl-sci"/>
          </entry>
          <entry>
            <id>http://arxiv.org/abs/2612.90003v1</id>
            <updated>2026-12-11T20:00:00Z</updated>
            <published>2026-12-11T20:00:00Z</published>
            <title>Raman study of charge density wave soft mode in Kagome CsV3Sb5</title>
            <summary>We measure phonon modes in Kagome superconductor CsV3Sb5.</summary>
            <author><name>Author Three</name></author>
            <arxiv:primary_category term="cond-mat.supr-con"/>
            <category term="cond-mat.supr-con"/>
          </entry>
        </feed>"""

        parsed = parse_arxiv_atom_xml(tuesday_xml)
        fused = fuse_arxiv_records(parsed)

        with tempfile.TemporaryDirectory() as td:
            seen_p = Path(td) / "arxiv_seen.json"

            # 1. Tuesday run (2026-12-15, weekday=1) with ARXIV_LIMIT=2:
            tue_now = datetime(2026, 12, 15, 9, 30, tzinfo=TZ_CN)
            with patch("fetch_arxiv.now_cn", return_value=tue_now):
                tue_cands, _, tue_intercepted, _ = filter_and_deduplicate_arxiv(
                    fused_records=fused,
                    arxiv_seen={"version": 1, "byArxivId": {}},
                    days=3,
                )
            self.assertEqual(tue_intercepted, 0)
            self.assertEqual(len(tue_cands), 3)

            tue_top2 = preselect_arxiv_candidates(tue_cands, arxiv_limit=2)
            self.assertEqual(len(tue_top2), 2)
            tue_top2_ids = {c["arxivId"] for c in tue_top2}
            self.assertEqual(tue_top2_ids, {"2612.90001", "2612.90002"})
            self.assertNotIn("2612.90003", tue_top2_ids)

            # Simulate Tuesday archiving: ONLY Top 2 are processed & written to arxiv_seen.json
            update_arxiv_seen_ledger(
                selected_papers=[{"doi": "arXiv:2612.90001", "pubStatus": "预印本 v1", "titleEn": "T1"}],
                rejected_candidates=[tue_top2[1]],
                archive_date="2026-12-15",
                seen_path=seen_p,
                failed_arxiv_ids={"2612.90003"},
            )
            seen_after_tue = load_json(seen_p)
            self.assertIn("2612.90001", seen_after_tue["byArxivId"])
            self.assertIn("2612.90002", seen_after_tue["byArxivId"])
            # Truncated candidate MUST NEVER be in arxiv_seen.json!
            self.assertNotIn("2612.90003", seen_after_tue["byArxivId"])

            # 2. Wednesday morning 07:15 BJT run (2026-12-16, weekday=2) with --days 3:
            wed_now = datetime(2026, 12, 16, 7, 15, tzinfo=TZ_CN)
            with patch("fetch_arxiv.now_cn", return_value=wed_now):
                wed_cands, _, wed_intercepted, _ = filter_and_deduplicate_arxiv(
                    fused_records=fused,
                    arxiv_seen=seen_after_tue,
                    days=3,
                )
            self.assertEqual(wed_intercepted, 2)
            self.assertEqual([c["arxivId"] for c in wed_cands], ["2612.90003"])
            wed_preselected = preselect_arxiv_candidates(wed_cands, arxiv_limit=2)
            self.assertEqual([c["arxivId"] for c in wed_preselected], ["2612.90003"])

            # 3. Also verify Thursday 07:15 BJT (2026-12-17, weekday=3) still keeps Fri-night EST submission in --days 3!
            thu_now = datetime(2026, 12, 17, 7, 15, tzinfo=TZ_CN)
            with patch("fetch_arxiv.now_cn", return_value=thu_now):
                thu_cands, _, _, _ = filter_and_deduplicate_arxiv(
                    fused_records=fused,
                    arxiv_seen=seen_after_tue,
                    days=3,
                )
            self.assertEqual([c["arxivId"] for c in thu_cands], ["2612.90003"])


class TestTimeoutsAndTieredErrorHandling(unittest.TestCase):
    def test_timeout_constants(self) -> None:
        self.assertEqual(HTTP_TIMEOUT_SECONDS, 10)
        self.assertEqual(GEMINI_TIMEOUT_SECONDS, 45)
        self.assertEqual(GEMINI_MAX_RETRIES, 1)

    def test_gemini_fatal_vs_transient_classification(self) -> None:
        class FakeApiErr(Exception):
            def __init__(self, code: int, msg: str) -> None:
                super().__init__(msg)
                self.code = code

        # 401/403 or invalid key -> immediately fatal even on attempt 1
        self.assertIsInstance(
            _classify_gemini_fatal_error(FakeApiErr(400, "API_KEY_INVALID: API key not valid"), is_final_attempt=False),
            GeminiFatalError,
        )
        self.assertIsInstance(
            _classify_gemini_fatal_error(FakeApiErr(403, "PERMISSION_DENIED"), is_final_attempt=False),
            GeminiFatalError,
        )
        # 429 -> retryable on attempt 1, fatal on final attempt (after 1 retry)
        self.assertIsNone(
            _classify_gemini_fatal_error(FakeApiErr(429, "RESOURCE_EXHAUSTED: rate limit"), is_final_attempt=False)
        )
        self.assertIsInstance(
            _classify_gemini_fatal_error(FakeApiErr(429, "RESOURCE_EXHAUSTED: rate limit"), is_final_attempt=True),
            GeminiFatalError,
        )
        # TimeoutError -> local single-point non-fatal even on final attempt
        self.assertIsNone(_classify_gemini_fatal_error(TimeoutError("Gemini SDK 调用超时 (timeout=45s)"), is_final_attempt=True))

    def test_single_paper_timeout_skipped_and_never_written_to_seen(self) -> None:
        journal_by_name, _ = build_journal_lookup()
        cand_ok = {
            "doi": "10.1038/s41563-026-11111-x",
            "journal": "Nature Materials",
            "journalGroup": "Nature / npj 系列",
            "date": "2026-12-14",
            "pubStatus": "在线发表",
            "title": "Valid Raman study of 3R-MoS2",
            "abstract": "Polarized Raman scattering reveals interlayer shear modes.",
            "authors": [{"name": "A. Chen", "affiliations": ["THU"], "isCorresponding": True}],
        }
        cand_timeout = {
            "doi": "10.1103/physrevlett.137.888888",
            "journal": "Physical Review Letters",
            "journalGroup": "APS 系列",
            "date": "2026-12-14",
            "pubStatus": "在线发表",
            "title": "Slow paper that times out during Pro parsing",
            "abstract": "Long complex abstract...",
            "authors": [{"name": "B. Li", "affiliations": ["PKU"], "isCorresponding": True}],
        }

        def fake_call_gemini(client: Any, model_name: str, system_instruction: str, user_content: str, response_schema: Any, **kwargs: Any) -> Any:
            if "10.1103/physrevlett.137.888888" in user_content:
                raise TimeoutError("Gemini SDK 调用超时 (timeout=45s)")
            return response_schema.model_validate(
                {
                    "papers": [
                        {
                            "journal": "Nature Materials",
                            "journalGroup": "Nature / npj 系列",
                            "date": "2026-12-14",
                            "pubStatus": "在线发表",
                            "doi": "10.1038/s41563-026-11111-x",
                            "ramanScore": 9.3,
                            "impactScore": 9.5,
                            "materialFormula": "3R-MoS<sub>2</sub>",
                            "cmpCategories": ["二维材料与范德华异质结构"],
                            "ramanCategories": ["二维材料拉曼光谱"],
                            "ramanRole": "experimental",
                            "ramanKeywords": ["Polarized Raman"],
                            "title_en": "Valid Raman study of 3R-MoS2",
                            "title_zh": "3R-MoS2 的偏振拉曼研究",
                            "first_authors": [{"name": "A. Chen", "affiliation": "THU", "co_first": False}],
                            "corresponding_authors": [{"name": "A. Chen", "affiliation": "THU"}],
                            "mechanism": "揭示层间声子耦合机理。",
                            "ramanFeature": "23 cm-1 剪切模随堆垛滑移显著劈裂。",
                            "ramanMentionNote": None,
                            "reason": "高质量实验拉曼工作。",
                            "deepDive": {"background": "b", "method": "m", "innovations": ["i"], "limitations": "l"},
                        }
                    ]
                }
            )

        with patch("analyze_gemini._call_structured_gemini", side_effect=fake_call_gemini):
            analyzed = analyze_papers_with_pro(
                client=object(),
                selected_candidates=[cand_ok, cand_timeout],
                pro_model="gemini-3.5-flash",
                journal_by_name=journal_by_name,
                run_date="2026-12-14",
                batch_size=2,
            )

        self.assertEqual(len(analyzed), 1)
        self.assertEqual(analyzed[0]["doi"], "10.1038/s41563-026-11111-x")

        with tempfile.TemporaryDirectory() as td:
            seen_p = Path(td) / "seen_papers.json"
            update_seen_ledger(
                selected_papers=analyzed,
                rejected_candidates=[],
                archive_date="2026-12-14",
                seen_path=seen_p,
                failed_dois={"10.1103/physrevlett.137.888888"},
            )
            seen_data = load_json(seen_p)
            self.assertIn("10.1038/s41563-026-11111-x", seen_data["byDoi"])
            self.assertNotIn("10.1103/physrevlett.137.888888", seen_data["byDoi"])

    def test_feishu_failures_raise_fatal_error(self) -> None:
        arch = load_json(LATEST_PATH)
        with patch.dict(os.environ, {"FEISHU_WEBHOOK_URL": "https://open.feishu.cn/open-apis/bot/v2/hook/fake"}, clear=False):
            with patch("push_feishu_card.requests.post", side_effect=Exception("connection refused")):
                with patch("push_feishu_card.time.sleep"):
                    with self.assertRaises(FeishuFatalError):
                        push_feishu_card(arch, dry_run=False)

        class BrokenBitableClient(FeishuBitableClient):
            def __init__(self) -> None:
                pass

            def ensure_schema(self, field_specs: Any = None) -> list[str]:
                raise FeishuFatalError("Feishu API 鉴权失败")

        with self.assertRaises(FeishuFatalError):
            sync_to_feishu_bitable(arch, client=BrokenBitableClient())

    def test_partial_gemini_batches_rescued_and_archived_before_quota_exit(self) -> None:
        cand1 = {
            "doi": "10.1038/s41563-026-55555-1",
            "journal": "Nature Materials",
            "journalGroup": "Nature / npj 系列",
            "date": "2026-12-15",
            "pubStatus": "在线发表",
            "title": "Batch 1 paper rescued before 429",
            "abstract": "Polarized Raman study of 3R-MoS2.",
            "authors": [{"name": "A. Chen", "affiliations": ["THU"], "isCorresponding": True}],
        }
        cand2 = {
            "doi": "10.1103/physrevlett.137.555552",
            "journal": "Physical Review Letters",
            "journalGroup": "APS 系列",
            "date": "2026-12-15",
            "pubStatus": "在线发表",
            "title": "Batch 2 paper hitting 429 Free Tier daily limit",
            "abstract": "Chiral phonon Raman scattering.",
            "authors": [{"name": "B. Li", "affiliations": ["PKU"], "isCorresponding": True}],
        }
        fetched_payload = {
            "date": "2026-12-15",
            "fetchedTotal": 42,
            "statusUpdates": [],
            "newCandidates": [cand1, cand2],
        }

        def fake_screen(client: Any, candidates: list[dict[str, Any]], fast_model: str, **kwargs: Any) -> Any:
            if kwargs.get("kept_sink") is not None:
                kwargs["kept_sink"].extend(candidates)
            return list(candidates), []

        def fake_pro(client: Any, selected_candidates: list[dict[str, Any]], pro_model: str, journal_by_name: Any, run_date: str, **kwargs: Any) -> Any:
            rescued_paper = {
                "id": "p_rescued1",
                "doi": "10.1038/s41563-026-55555-1",
                "url": "https://doi.org/10.1038/s41563-026-55555-1",
                "journal": "Nature Materials",
                "journalGroup": "Nature / npj 系列",
                "journalColor": "rose",
                "date": "2026-12-15",
                "pubStatus": "在线发表",
                "ramanScore": 9.4,
                "impactScore": 9.5,
                "materialFormula": "3R-MoS<sub>2</sub>",
                "cmpCategories": ["二维材料与范德华异质结构"],
                "ramanCategories": ["二维材料拉曼光谱"],
                "ramanRole": "experimental",
                "ramanKeywords": ["Polarized Raman"],
                "titleEn": "Batch 1 paper rescued before 429",
                "titleZh": "配额耗尽前成功抢救的第一批论文",
                "firstAuthors": [{"name": "A. Chen", "affiliation": "THU", "coFirst": False}],
                "correspondingAuthors": [{"name": "A. Chen", "affiliation": "THU"}],
                "authors": "A. Chen*",
                "mechanism": "机制分析。",
                "ramanFeature": "拉曼特征分析。",
                "ramanMentionNote": None,
                "reason": "推荐理由。",
                "bibtex": "@article{chen2026batch1}",
                "deepDive": {"background": "", "method": "", "innovations": [], "limitations": ""},
            }
            if kwargs.get("partial_sink") is not None:
                kwargs["partial_sink"].append(rescued_paper)
            raise GeminiFatalError("Gemini API 额度或计费已耗尽 (HTTP=429): Free Tier 20 RPD exceeded")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            arch_dir = tmp / "archive"
            latest_p = tmp / "latest.json"
            index_p = tmp / "index.json"
            cat_p = tmp / "catalog_light.json"
            seen_p = tmp / "seen_papers.json"
            brief_p = tmp / "daily_brief.md"

            def fake_update_seen(selected_papers: Any, rejected_candidates: Any, archive_date: str, **kw: Any) -> None:
                update_seen_ledger(selected_papers, rejected_candidates, archive_date, seen_path=seen_p, failed_dois=kw.get("failed_dois"))

            def fake_write_arch(run_date: str, new_papers: Any, fetched_total: int, **kw: Any) -> dict[str, Any]:
                return write_daily_archive(run_date, new_papers, fetched_total, arch_dir, latest_p, index_p, cat_p, brief_p)

            with (
                patch("analyze_gemini._create_genai_client", return_value=object()),
                patch("analyze_gemini.screen_candidates_with_flash", side_effect=fake_screen),
                patch("analyze_gemini.analyze_papers_with_pro", side_effect=fake_pro),
                patch("analyze_gemini.update_seen_ledger", side_effect=fake_update_seen),
                patch("analyze_gemini.write_daily_archive", side_effect=fake_write_arch),
            ):
                with self.assertRaises(GeminiFatalError) as ctx:
                    run_analysis_and_archive(fetched_payload)

            # 1. Fatal error carries rescued partial_result
            partial = getattr(ctx.exception, "partial_result", None)
            self.assertIsNotNone(partial)
            self.assertEqual(len(partial["newPapers"]), 1)
            self.assertEqual(partial["newPapers"][0]["doi"], "10.1038/s41563-026-55555-1")

            # 2. Archive file IS written on disk with rescued Batch 1 paper!
            self.assertTrue((arch_dir / "2026-12-15.json").exists())
            saved_arch = load_json(arch_dir / "2026-12-15.json")
            self.assertEqual(len(saved_arch["papers"]), 1)

            # 3. Rescued paper IS in seen_papers.json, unparsed Batch 2 paper is NOT in seen_papers.json!
            saved_seen = load_json(seen_p)
            self.assertIn("10.1038/s41563-026-55555-1", saved_seen["byDoi"])
            self.assertNotIn("10.1103/physrevlett.137.555552", saved_seen["byDoi"])


if __name__ == "__main__":
    unittest.main()
