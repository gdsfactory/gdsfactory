"""Synthetic, stdlib-only tests for the documentation artifact assembler.

These can also run directly with python tests/test_docs_archive.py, without
loading the repository's pytest conftest or the gdsfactory extension.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import assemble_docs


class _RedirectParser(HTMLParser):
    def __init__(self, text: str) -> None:
        super().__init__()
        self.links: list[str] = []
        self.refreshes: list[str] = []
        self.scripts = 0
        self.feed(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "a":
            self.links.append(attributes["href"] or "")
        if tag == "meta" and attributes.get("http-equiv") == "refresh":
            self.refreshes.append(attributes["content"] or "")
        if tag == "script":
            self.scripts += 1


def _write(root: Path, name: str, text: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _snapshot(root: Path) -> dict[str, bytes | None]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes() if path.is_file() else None
        for path in root.rglob("*")
    }


class DocsArchiveTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.site = self.root / "site"
        self.legacy = self.root / "legacy"
        _write(self.site, "index.html", "v10 root")
        _write(self.legacy, "index.html", "v9 root")

    def assemble(self) -> dict[str, dict[str, str]]:
        before = _snapshot(self.legacy)
        report = assemble_docs.assemble_docs(self.site, self.legacy)
        self.assertEqual(_snapshot(self.legacy), before, "source archive was modified")
        self.assertEqual((self.site / "index.html").read_text(), "v10 root")
        self.assertEqual((self.site / "9/index.html").read_text(), "v9 root")
        return report

    def assert_redirect(self, name: str, expected: str) -> str:
        text = (self.site / name).read_text(encoding="utf-8")
        parsed = _RedirectParser(text)
        self.assertEqual(parsed.links, [expected])
        self.assertEqual(parsed.refreshes, [f"0; url={expected}"])
        self.assertEqual(parsed.scripts, 1)
        match = re.search(
            r"const target = new URL\((.+), window\.location\.href\);", text
        )
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(json.loads(match[1]), expected)
        self.assertIn("target.search = window.location.search;", text)
        self.assertIn("target.hash = window.location.hash;", text)
        self.assertIn("window.location.replace(target.href);", text)
        self.assertFalse(expected.startswith("/"))
        return text

    def test_missing_archive_fails_before_touching_site(self) -> None:
        _write(self.site, "9/index.html", "previous archive")
        _write(self.site, "dashboard/index.html", "dashboard")
        before = _snapshot(self.site)
        self.legacy.joinpath("index.html").unlink()
        for legacy in (self.legacy, self.root / "nonexistent"):
            with self.subTest(legacy=legacy):
                with self.assertRaisesRegex(
                    ValueError, "Legacy site is missing index.html"
                ):
                    assemble_docs.assemble_docs(self.site, legacy)
                self.assertEqual(_snapshot(self.site), before)
                self.assertFalse(legacy.joinpath("index.html").exists())

    def test_missing_current_index_fails_before_touching_either_tree(self) -> None:
        self.site.joinpath("index.html").unlink()
        _write(self.site, "keep.txt", "unchanged")
        before = _snapshot(self.site)
        legacy_before = _snapshot(self.legacy)
        with self.assertRaisesRegex(ValueError, "Current site is missing index.html"):
            assemble_docs.assemble_docs(self.site, self.legacy)
        self.assertEqual(_snapshot(self.site), before)
        self.assertEqual(_snapshot(self.legacy), legacy_before)

    def test_overlapping_roots_are_rejected_without_writes(self) -> None:
        _write(self.site, "9/index.html", "nested input")
        before = _snapshot(self.site)
        for site, legacy in (
            (self.site, self.site),
            (self.site, self.site / "9"),
            (self.site / "9", self.site),
        ):
            with self.subTest(site=site, legacy=legacy):
                with self.assertRaisesRegex(ValueError, "must not overlap"):
                    assemble_docs.assemble_docs(site, legacy)
                self.assertEqual(_snapshot(self.site), before)

    def test_symlink_input_is_rejected_before_archive_replacement(self) -> None:
        _write(self.site, "9/index.html", "previous archive")
        try:
            self.legacy.joinpath("linked.html").symlink_to(self.site / "index.html")
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                self.skipTest("Windows did not grant symlink creation privileges")
            raise
        before = _snapshot(self.site)
        with self.assertRaisesRegex(ValueError, "must not contain symlinks"):
            assemble_docs.assemble_docs(self.site, self.legacy)
        self.assertEqual(_snapshot(self.site), before)

    def test_archive_copies_assets_replaces_stale_files_and_keeps_existing_aliases(
        self,
    ) -> None:
        _write(self.legacy, "assets/site.css", "body { color: black; }")
        _write(self.legacy, "search/search_index.json", '{"docs": []}')
        _write(self.legacy, "guide/index.html", "v9 guide")
        _write(self.legacy, "guide.html", "original legacy alias")
        _write(self.site, "9/stale.html", "must disappear")
        _write(self.site, "dashboard/index.html", "current dashboard")
        report = self.assemble()
        self.assertFalse(self.site.joinpath("9/stale.html").exists())
        for name in (
            "assets/site.css",
            "search/search_index.json",
            "guide/index.html",
            "guide.html",
        ):
            self.assertEqual(
                (self.site / "9" / name).read_bytes(), (self.legacy / name).read_bytes()
            )
        self.assertEqual(
            self.site.joinpath("dashboard/index.html").read_text(), "current dashboard"
        )
        self.assertNotIn("9/guide.html", report["redirects"])
        self.assertIn("9/guide.html", report["collisions"])
        self.assert_redirect("guide.html", "9/guide/")
        self.assert_redirect("guide/index.html", "../9/guide/")

    def test_llms_links_rebased_only_in_archive(self) -> None:
        root = "https://gdsfactory.github.io/gdsfactory/"
        original = f"# Documentation\n[Full documentation]({root}llms-full.txt)\n"
        _write(self.legacy, "llms.txt", original)
        _write(self.legacy, "llms-full.txt", f"[API]({root}api/?lang=en#ports)\n")
        _write(self.site, "llms.txt", original)
        _write(self.site, "dashboard/index.html", f'<a href="{root}">Current docs</a>')
        self.assemble()
        self.assertEqual(
            self.site.joinpath("9/llms.txt").read_text(),
            original.replace(root, root + "9/"),
        )
        self.assertEqual(
            self.site.joinpath("9/llms-full.txt").read_text(),
            f"[API]({root}9/api/?lang=en#ports)\n",
        )
        self.assertEqual(self.site.joinpath("llms.txt").read_text(), original)
        self.assertEqual(
            self.site.joinpath("dashboard/index.html").read_text(),
            f'<a href="{root}">Current docs</a>',
        )

    def test_rebase_root_archive_external_and_prefix_boundaries(self) -> None:
        root = "https://gdsfactory.github.io/gdsfactory"
        cases = {
            root: root + "/9/",
            root + "/": root + "/9/",
            root + "?q=one%20two&lang=en#part": root + "/9/?q=one%20two&lang=en#part",
            root + "#part": root + "/9/#part",
            root + "/?q=one#part": root + "/9/?q=one#part",
            root + "/#part": root + "/9/#part",
            root + "/api/ports.html?q=1#name": root + "/9/api/ports.html?q=1#name",
            root + "/9": root + "/9",
            root + "/9/": root + "/9/",
            root + "/9?lang=en#part": root + "/9?lang=en#part",
            root + "/9#part": root + "/9#part",
            root + "/9/api/?q=1#part": root + "/9/api/?q=1#part",
            root + "/90/page.html": root + "/9/90/page.html",
            root + "/9.html": root + "/9/9.html",
            root + "-other/llms.txt": root + "-other/llms.txt",
            root + ".html": root + ".html",
            root + "_other/": root + "_other/",
            "https://gdsfactory.github.io/another/": "https://gdsfactory.github.io/another/",
            "https://example.org/gdsfactory/": "https://example.org/gdsfactory/",
            "https://example.org/?next=" + root: "https://example.org/?next=" + root,
            "https://example.org/proxy/" + root: "https://example.org/proxy/" + root,
            "/gdsfactory/api/": "/gdsfactory/api/",
        }
        # Separate lines exercise bare roots; Markdown wrappers exercise root
        # boundaries where there is no slash before the closing parenthesis.
        for index, (original, expected) in enumerate(cases.items()):
            _write(self.legacy, f"links/{index}.txt", original + "\n")
            _write(self.legacy, f"links/{index}.md", f"[docs]({original})")
        self.assemble()
        for index, (original, expected) in enumerate(cases.items()):
            with self.subTest(url=original):
                self.assertEqual(
                    self.site.joinpath(f"9/links/{index}.txt").read_text(),
                    expected + "\n",
                )
                self.assertEqual(
                    self.site.joinpath(f"9/links/{index}.md").read_text(),
                    f"[docs]({expected})",
                )

    def test_rebase_text_formats_preserves_formatting_and_is_idempotent(self) -> None:
        root = "https://gdsfactory.github.io/gdsfactory/"
        artifacts = {
            "links.HTML": f'<a href="{root}?q=1&amp;x=2#part">café</a>\r\n',
            "links.txt": root + "llms-full.txt\r\n",
            "links.md": f"[docs]({root})\r\n",
            "links.json": json.dumps({"url": root + "api/?q=1#part"}, indent=2)
            + "\r\n",
            "sitemap.xml": f"<loc>{root}?q=1&amp;x=2#part</loc>\r\n",
            "assets/site.css": f"body {{ background: url({root}assets/bg.png); }}\r\n",
            "assets/site.js": f'const docs = "{root}";\r\n',
            "assets/module.mjs": f'export const docs = "{root}api/";\r\n',
        }
        for name, text in artifacts.items():
            path = self.legacy / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode("utf-8"))
        self.assemble()
        for name, text in artifacts.items():
            with self.subTest(name=name):
                self.assertEqual(
                    (self.site / "9" / name).read_bytes(),
                    text.replace(root, root + "9/").encode("utf-8"),
                )
        before = _snapshot(self.site)
        assemble_docs._rebase_archive_links(self.site / "9")
        self.assertEqual(_snapshot(self.site), before)

    def test_rebase_leaves_binary_and_non_utf8_artifacts_unchanged(self) -> None:
        url = b"https://gdsfactory.github.io/gdsfactory/llms-full.txt"
        artifacts = {
            "image.png": url,
            "compressed.bin": url,
            "non_utf8.txt": bytes([255]) + url,
            "binary.txt": bytes([0]) + url,
        }
        for name, content in artifacts.items():
            self.legacy.joinpath(name).write_bytes(content)
        self.assemble()
        for name, content in artifacts.items():
            self.assertEqual(self.site.joinpath("9", name).read_bytes(), content)

    def test_current_directory_wins_but_unused_flat_alias_goes_to_v9(self) -> None:
        _write(self.legacy, "api/index.html", "legacy API")
        _write(self.legacy, "api.html", "legacy alias")
        _write(self.site, "api/index.html", "current API")
        report = self.assemble()
        self.assertEqual(
            self.site.joinpath("api/index.html").read_text(), "current API"
        )
        self.assert_redirect("api.html", "9/api/")
        self.assertIn("api/index.html", report["collisions"])
        self.assertNotIn("api/index.html", report["redirects"])

    def test_current_flat_page_owns_both_spellings(self) -> None:
        _write(self.legacy, "guide/index.html", "old guide")
        _write(self.site, "guide.html", "current guide")
        report = self.assemble()
        self.assertEqual(self.site.joinpath("guide.html").read_text(), "current guide")
        self.assertFalse(self.site.joinpath("guide/index.html").exists())
        self.assertIn("guide.html", report["collisions"])
        self.assertIn("guide/index.html", report["collisions"])
        self.assert_redirect("9/guide.html", "guide/")

    def test_file_and_directory_obstacles_are_not_overwritten(self) -> None:
        _write(self.legacy, "blocked/child.html", "old nested page")
        _write(self.legacy, "occupied/index.html", "old page")
        _write(self.site, "blocked", "current file")
        _write(self.site, "occupied.html/keep.txt", "current directory")
        report = self.assemble()
        self.assertEqual(self.site.joinpath("blocked").read_text(), "current file")
        self.assertEqual(
            self.site.joinpath("occupied.html/keep.txt").read_text(),
            "current directory",
        )
        for name in ("blocked/child.html", "blocked/child/index.html", "occupied.html"):
            self.assertIn(name, report["collisions"])
            self.assertNotIn(name, report["redirects"])

    def test_root_and_archive_namespace_do_not_become_redirect_loops(self) -> None:
        _write(self.legacy, "9/index.html", "legacy nested nine")
        _write(self.legacy, "9/child.html", "legacy nested child")
        report = self.assemble()
        self.assertIn("index.html", report["collisions"])
        self.assertNotIn("index.html", report["redirects"])
        self.assertFalse(self.site.joinpath("index/index.html").exists())
        self.assertIn("9/index.html", report["collisions"])
        self.assertEqual(
            self.site.joinpath("9/9/index.html").read_text(), "legacy nested nine"
        )
        self.assertFalse(self.site.joinpath("9/child.html").exists())
        self.assert_redirect("9.html", "9/9/")
        # Every generated redirect points to a real archived page, not itself.
        for name, target in report["redirects"].items():
            resolved = urljoin("https://example.test/gdsfactory/" + name, target)
            source = "https://example.test/gdsfactory/" + name
            self.assertNotEqual(resolved, source)
            relative = urlsplit(resolved).path.removeprefix("/gdsfactory/")
            self.assertTrue(relative.startswith("9/"))
            destination = self.site / relative
            if resolved.endswith("/"):
                destination /= "index.html"
            self.assertTrue(destination.is_file(), resolved)

    def test_nested_and_dotted_directory_and_flat_pages(self) -> None:
        _write(self.legacy, "manual.v9/nested.part/index.html", "directory page")
        _write(self.legacy, "reference/pkg.module.html", "flat page")
        report = self.assemble()
        expected = {
            "manual.v9/nested.part.html": "../9/manual.v9/nested.part/",
            "manual.v9/nested.part/index.html": "../../9/manual.v9/nested.part/",
            "9/manual.v9/nested.part.html": "nested.part/",
            "reference/pkg.module.html": "../9/reference/pkg.module.html",
            "reference/pkg.module/index.html": "../../9/reference/pkg.module.html",
        }
        for name, target in expected.items():
            with self.subTest(name=name):
                self.assert_redirect(name, target)
                self.assertEqual(report["redirects"][name], target)
        self.assertFalse(self.site.joinpath("manual.html").exists())
        self.assertFalse(self.site.joinpath("reference/pkg.html").exists())

    def test_relative_urls_support_mount_prefixes_and_query_and_fragment(self) -> None:
        _write(self.legacy, "a/b/index.html", "nested page")
        self.assemble()
        for name, target in (
            ("a/b.html", "../9/a/b/"),
            ("a/b/index.html", "../../9/a/b/"),
            ("9/a/b.html", "b/"),
        ):
            self.assert_redirect(name, target)
            # Check URL resolution for both served directory and explicit index
            # URLs. The JavaScript assignments themselves are asserted above;
            # these stdlib tests do not execute JavaScript in a browser.
            names = (
                [name, name.removesuffix("index.html")]
                if name.endswith("/index.html")
                else [name]
            )
            for origin in (
                "https://example.test/gdsfactory/",
                "http://localhost:8000/",
            ):
                for served_name in names:
                    incoming = origin + served_name + "?q=a%26b&lang=en#part%202"
                    parts = urlsplit(incoming)
                    resolved = urlsplit(urljoin(incoming, target))._replace(
                        query=parts.query, fragment=parts.fragment
                    )
                    self.assertEqual(
                        resolved.geturl(), origin + "9/a/b/?q=a%26b&lang=en#part%202"
                    )

    def test_special_characters_are_url_encoded(self) -> None:
        # Exercise characters forbidden in Windows filenames without
        # asking the filesystem to create them.
        special = 'odd"&<tag>#? é.v1'
        url = assemble_docs._relative_url(Path("page.html"), f"9/{special}/")
        self.assertEqual(url, "9/" + quote(special, safe="") + "/")

        slug = "odd&# é.v1"
        _write(self.legacy, f"{slug}/index.html", "unusual page")
        report = self.assemble()
        expected = "9/" + quote(slug, safe="") + "/"
        self.assert_redirect(f"{slug}.html", expected)
        self.assertEqual(report["redirects"][f"{slug}.html"], expected)
        for encoded in ("%22", "%26", "%3C", "%23", "%3F", "%20", "%C3%A9"):
            self.assertIn(encoded, url)

    def test_renderer_escapes_html_and_json_independently(self) -> None:
        url = '../9/"<&</script>.html'
        text = assemble_docs._redirect_html(url)
        parsed = _RedirectParser(text)
        self.assertEqual(parsed.links, [url])
        self.assertEqual(parsed.refreshes, ["0; url=" + url])
        self.assertEqual(parsed.scripts, 1)
        self.assertEqual(text.count("</script>"), 1)
        self.assertIn("&quot;&lt;&amp;", text)
        self.assertIn("\\u003c/script>", text)
        match = re.search(
            r"const target = new URL\((.+), window\.location\.href\);", text
        )
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(json.loads(match[1]), url)

    def test_cli_prints_actual_redirects_and_collisions(self) -> None:
        _write(self.legacy, "guide/index.html", "guide")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = assemble_docs.main(
                ["--site", str(self.site), "--legacy-site", str(self.legacy)]
            )
        self.assertEqual(result, 0)
        report = json.loads(output.getvalue())
        self.assertEqual(
            report["redirects"],
            {
                "9/guide.html": "guide/",
                "guide.html": "9/guide/",
                "guide/index.html": "../9/guide/",
            },
        )
        self.assertEqual(report["collisions"], {"index.html": "v10 root is reserved"})

    def test_cli_missing_archive_is_nonzero_and_does_not_touch_site(self) -> None:
        before = _snapshot(self.site)
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            with self.assertRaises(SystemExit) as raised:
                assemble_docs.main(
                    [
                        "--site",
                        str(self.site),
                        "--legacy-site",
                        str(self.root / "missing"),
                    ]
                )
        self.assertEqual(raised.exception.code, 1)
        self.assertIn("Legacy site is missing index.html", errors.getvalue())
        self.assertEqual(output.getvalue(), "")
        self.assertEqual(_snapshot(self.site), before)


if __name__ == "__main__":
    unittest.main()
