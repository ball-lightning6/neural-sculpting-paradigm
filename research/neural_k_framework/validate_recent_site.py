"""本轮静态发布校验；只读取证据与网页，不启动训练。"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import site_updates_20261123 as updates

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
SITE = ROOT / "site"
OUTPUT = REPO / "tmp" / "site_qa_20261123"


class Page(HTMLParser):
    def __init__(self, source: str):
        super().__init__()
        self.ids = []
        self.links = []
        self.language = ""
        self.feed(source)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if tag == "html":
            self.language = attrs.get("lang", "")
        for attr in ("href", "src"):
            if attr in attrs:
                self.links.append((tag, attrs[attr]))


def main(public_only=False):
    pages = {p.resolve(): Page(p.read_text(encoding="utf-8")) for p in SITE.rglob("*.html")}
    broken = []
    duplicates = []
    for path, page in pages.items():
        repeated = [key for key, count in Counter(page.ids).items() if count > 1]
        if repeated:
            duplicates.append({"page": path.relative_to(SITE).as_posix(), "ids": repeated})
        for tag, link in page.links:
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            if target.is_dir():
                target = target / "index.html"
            reason = None
            if not target.exists():
                reason = "missing-file"
            elif url.fragment and target in pages and unquote(url.fragment) not in pages[target].ids:
                reason = "missing-anchor"
            if reason:
                broken.append({"page": path.relative_to(SITE).as_posix(), "tag": tag, "link": link, "reason": reason})

    manifest = json.loads((SITE / "site-manifest.json").read_text(encoding="utf-8"))
    expected_count = 38 + len(updates.NEW_EXPERIMENTS)
    assert manifest["experiment_count"] == expected_count
    assert [row["id"] for row in manifest["experiments"]] == [f"E{n:02}" for n in range(1, expected_count + 1)]
    important = []
    new_pages = set()
    for language in ("zh", "en"):
        prefix = "" if language == "zh" else "en/"
        for tail in ("research-updates-latest.html", *(row[3] for row in updates.NEW_EXPERIMENTS)):
            relative = prefix + tail
            new_pages.add(relative)
            source = (SITE / relative).read_text(encoding="utf-8")
            assert "{{assets}}" not in source and "{{root}}" not in source, relative
            assert not re.search(r"[A-Z]:[\\/]", source), relative
            assert pages[(SITE / relative).resolve()].language == ("zh-CN" if language == "zh" else "en")
        for slug, (_, anchor) in updates.EXTENSIONS.items():
            relative = f"{prefix}experiments/{slug}.html"
            parsed = pages[(SITE / relative).resolve()]
            assert anchor in parsed.ids, (relative, anchor)
            assert "earlier-record" in parsed.ids, relative
            important.append(relative)
        assert "conditional-code-cost" in pages[(SITE / prefix / "experiments/e39.html").resolve()].ids
        assert "architecture-distance" in pages[(SITE / prefix / "experiments/e33.html").resolve()].ids
        reference_page = pages[(SITE / prefix / "references.html").resolve()]
        assert {"language-trees-zipping", "shannon-kolmogorov", "js-distance", "tv-wasserstein"} <= set(reference_page.ids)

    # 历史页面单独列出问题；本轮新页面与所有新附件链接必须完整。
    new_errors = [row for row in broken if row["page"] in new_pages or "updates_20261123" in row["link"] or "research-updates-latest" in row["link"]]
    assert not new_errors, new_errors
    assert not [row for row in duplicates if row["page"] in new_pages or row["page"] in important], duplicates

    provenance = json.loads((updates.UPDATE_ROOT / "provenance.json").read_text(encoding="utf-8"))
    reports = provenance["report_sources"]
    if not public_only:
        for record in reports:
            path = REPO / record["path"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"], path
    assets = SITE / "assets" / "updates_20261123"
    assert not any("mnist_ca" in path.as_posix() for path in assets.rglob("*"))
    assert not (SITE / "experiments/e41.html").exists()
    assert not (SITE / "en/experiments/e41.html").exists()
    for source in updates.required_files():
        copied = assets / source.relative_to(updates.UPDATE_ROOT)
        assert copied.read_bytes() == source.read_bytes(), copied
    with zipfile.ZipFile(assets / "sources.zip") as archive:
        source_names = archive.namelist()
        expected_sources = {record["path"]: record for record in provenance["source_snapshots"]}
        assert not any("mnist_ca" in name for name in source_names)
        assert len(source_names) == len(set(source_names))
        assert set(source_names) == set(expected_sources) | {"SOURCES_zh.md", "SOURCES_en.md"}
        assert all(Path(name).suffix in {".py", ".json", ".txt", ".md"} and not name.startswith(("/", "..")) for name in source_names)
        for name in source_names:
            data = archive.read(name)
            if name in expected_sources:
                record = expected_sources[name]
                assert len(data) == record["bytes"] and hashlib.sha256(data).hexdigest() == record["sha256"], name
                if not public_only:
                    assert data == (REPO / name).read_bytes(), name
            else:
                source = (updates.UPDATE_ROOT / name).read_bytes()
                if public_only:
                    assert data.replace(b"\r\n", b"\n") == source.replace(b"\r\n", b"\n"), name
                else:
                    assert data == source, name
    with zipfile.ZipFile(assets / "evidence.zip") as archive:
        assert archive.testzip() is None
        assert not any(Path(name).suffix in {".pt", ".pth", ".npz", ".jsonl", ".ipynb"} for name in archive.namelist())
    result = json.loads((assets / "results.json").read_text(encoding="utf-8"))
    assert result["mnist"]["absolute_K_published"] is False
    assert "mnist_ca" not in result
    baseline = json.loads((assets / "seed_baseline.json").read_text(encoding="utf-8"))
    report = {
        "html_pages": len(pages), "experiment_count": expected_count,
        "new_bilingual_pages": sorted(new_pages), "extended_bilingual_pages": important,
        "source_snapshots": len(expected_sources), "unchanged_reports": None if public_only else len(reports),
        "verification_scope": "public" if public_only else "originals",
        "new_link_errors": new_errors, "all_link_findings": broken, "duplicate_ids": duplicates,
        "seed_baseline": baseline,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "static_checks.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "seed_baseline"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-only", action="store_true", help="用公开的 SHA-256 核对归档，不比较本机原报告和原工作目录")
    args = parser.parse_args()
    if not __debug__:
        parser.error("校验需要启用断言")
    main(public_only=args.public_only)
