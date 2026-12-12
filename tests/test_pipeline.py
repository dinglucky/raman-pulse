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
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from analyze_gemini import (  # noqa: E402
    apply_silent_status_updates,
    compute_kpi,
    enforce_postprocessing,
    generate_bibtex,
    generate_daily_brief_markdown,
    rebuild_index_and_catalog,
    update_seen_ledger,
    write_daily_archive,
)
from common import (  # noqa: E402
    CATALOG_LIGHT_PATH,
    DAILY_BRIEF_PATH,
    INDEX_PATH,
    JOURNAL_GROUPS,
    JOURNALS_CONFIG_PATH,
    LATEST_PATH,
    SEEN_PAPERS_PATH,
    UNCONFIRMED_CORRESPONDING_NOTE,
    build_journal_lookup,
    html_to_unicode_plain,
    is_arxiv_record,
    load_journals_config,
    load_json,
    make_title_fingerprint,
    normalize_doi,
    normalize_title,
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
    build_required_field_specs,
    build_status_update_payload,
    paper_to_bitable_fields,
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


if __name__ == "__main__":
    unittest.main()
