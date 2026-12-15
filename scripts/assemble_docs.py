#!/usr/bin/env python3
"""Combine a built v10 site and a pinned v9 site without rebuilding either.

    python scripts/assemble_docs.py --site site --legacy-site target/docs-v9

Both roots must contain index.html and must be disjoint, symlink-free trees.
The reserved site/9 subtree is replaced, not merged, to avoid stale archive
files. Other existing files are never overwritten. Run on a fresh v10 build;
previously generated redirects outside /9 are treated as existing files too.

Only in the copied archive, literal absolute links under
https://gdsfactory.github.io/gdsfactory are rebased to its /9/ subtree,
including root links and queries/fragments. Already archived links are kept.
This covers UTF-8 HTML, txt, md, JSON, XML, CSS and JavaScript artifacts;
other files, encoded/dynamically constructed URLs and external sites are left
alone. The source archive and current v10 text are never rewritten.

assemble_docs(site, legacy_site) returns an audit report; the CLI prints it as
JSON. Redirect keys are output-relative filenames and values are relative URLs.
No-JavaScript redirects cannot carry the incoming query string or fragment.
"""

from __future__ import annotations

import argparse
import html
import json
import posixpath
import re
import shutil
from pathlib import Path
from urllib.parse import quote


SITE_URL = "https://gdsfactory.github.io/gdsfactory/"
_TEXT_SUFFIXES = {
    ".html",
    ".htm",
    ".txt",
    ".md",
    ".json",
    ".xml",
    ".css",
    ".js",
    ".mjs",
}
# Match entire literal URLs so a same-site URL embedded in an external URL's
# query or path is not rewritten independently of that external URL.
_ABSOLUTE_URL = re.compile(r"https?://[^\s<>\"'`]+")


def _rebase_archive_links(archive: Path) -> None:
    """Rewrite only copied UTF-8 text, without reserializing its file format."""
    root = SITE_URL.rstrip("/")
    # Closing prose/Markdown punctuation can immediately follow a bare root.
    root_endings = "?#)]},;"

    def rebase(match: re.Match[str]) -> str:
        url = match[0]
        if not url.startswith(root):
            return url
        suffix = url[len(root) :]
        if suffix.startswith("/9"):
            remainder = suffix[2:]
            if not remainder or remainder[0] in "/" + root_endings:
                return url
        if suffix.startswith("/"):
            return root + "/9" + suffix
        if not suffix or suffix[0] in root_endings:
            return root + "/9/" + suffix
        return url  # e.g. /gdsfactory-other is not under this site's root.

    for path in archive.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in _TEXT_SUFFIXES:
            continue
        original = path.read_bytes()
        try:
            text = original.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if "\x00" in text:
            continue
        updated = _ABSOLUTE_URL.sub(rebase, text)
        if updated != text:
            # Byte I/O preserves CRLFs and all unrelated formatting verbatim.
            path.write_bytes(updated.encode("utf-8"))


def _redirect_html(url: str) -> str:
    """Use an encoded URL in HTML and a JSON string in JavaScript."""
    escaped = html.escape(url, quote=True)
    # Escaping '<' also makes this safe if a future caller passes an unquoted URL.
    literal = json.dumps(url).replace("<", "\\u003c")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Moved to v9 documentation</title>
<script>
const target = new URL({literal}, window.location.href);
target.search = window.location.search;
target.hash = window.location.hash;
window.location.replace(target.href);
</script>
<noscript><meta http-equiv="refresh" content="0; url={escaped}"></noscript>
</head>
<body><p>This page moved to <a href="{escaped}">the v9 documentation</a>.</p></body>
</html>
"""


def _relative_url(source: Path, target: str) -> str:
    relative = posixpath.relpath(target, source.parent.as_posix())
    if target.endswith("/"):
        relative += "/"
    return quote(relative, safe="/.")


def _blocked(site: Path, path: Path) -> str | None:
    destination = site / path
    if destination.exists():
        return "existing file or directory"
    for parent in destination.parents:
        if parent == site:
            break
        if parent.exists() and not parent.is_dir():
            return "ancestor is an existing file"
    return None


def assemble_docs(site: Path, legacy_site: Path) -> dict[str, dict[str, str]]:
    """Copy v9 and add redirects, giving existing v10 content precedence.

    A current flat page foo.html also owns foo/, but a current foo/index.html
    does not claim an otherwise unused foo.html. This deliberately preserves
    old flat links such as api.html alongside the new v10 api/ page.
    """
    site = site.resolve()
    legacy_site = legacy_site.resolve()
    if (
        site == legacy_site
        or site in legacy_site.parents
        or legacy_site in site.parents
    ):
        raise ValueError("Current and legacy site roots must not overlap")
    # Complete input validation before replacing even an existing archive.
    for root, label in ((legacy_site, "Legacy"), (site, "Current")):
        if not (root / "index.html").is_file():
            raise ValueError(f"{label} site is missing index.html: {root}")
        if any(path.is_symlink() for path in root.rglob("*")):
            raise ValueError(f"{label} site must not contain symlinks: {root}")

    legacy_pages = {
        path.relative_to(legacy_site)
        for path in legacy_site.rglob("*.html")
        if path.is_file()
    }
    current_pages = {
        path.relative_to(site)
        for path in site.rglob("*.html")
        if path.is_file() and path.relative_to(site).parts[0] != "9"
    }
    report: dict[str, dict[str, str]] = {"redirects": {}, "collisions": {}}

    archive = site / "9"
    if archive.is_dir():
        shutil.rmtree(archive)
    elif archive.exists():
        archive.unlink()
    shutil.copytree(legacy_site, archive)
    _rebase_archive_links(archive)

    def write_redirect(path: Path, target: str, reason: str | None = None) -> None:
        reason = reason or _blocked(site, path)
        key = path.as_posix()
        if reason:
            report["collisions"][key] = reason
            return
        url = _relative_url(path, target)
        destination = site / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(_redirect_html(url), encoding="utf-8")
        report["redirects"][key] = url

    # Do not rewrite aliases supplied by the legacy builder. Dotted directory
    # names need an appended suffix, not Path.with_suffix(), which would erase it.
    for page in sorted(legacy_pages):
        if page.name == "index.html" and page.parent != Path("."):
            slug = page.parent
            alias = slug.with_name(slug.name + ".html")
            write_redirect(Path("9") / alias, f"9/{slug.as_posix()}/")

    routes: dict[Path, str] = {}
    for page in sorted(legacy_pages):
        if page == Path("index.html"):
            report["collisions"]["index.html"] = "v10 root is reserved"
            continue
        slug = (
            page.parent if page.name == "index.html" else page.with_name(page.name[:-5])
        )
        if slug / "index.html" in legacy_pages:
            target = f"9/{slug.as_posix()}/"
        else:
            target = f"9/{page.as_posix()}"
        routes[slug.with_name(slug.name + ".html")] = target
        routes[slug / "index.html"] = target

    for path, target in sorted(routes.items()):
        reason = None
        if path.parts[0] == "9":
            reason = "v9 archive namespace is reserved"
        elif path.name == "index.html":
            slug = path.parent
            flat_page = slug.with_name(slug.name + ".html")
            if flat_page in current_pages:
                reason = "directory URL belongs to a current flat page"
        write_redirect(path, target, reason)

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--legacy-site", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = assemble_docs(args.site, args.legacy_site)
    except (OSError, ValueError) as error:
        parser.exit(1, f"assemble_docs: {error}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
