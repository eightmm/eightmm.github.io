"""Render the public academic CV and publish its PDF after Quartz builds."""
from html.parser import HTMLParser
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.parse import unquote

from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "cv" / "jaemin-sim.yaml"
BUILD = ROOT / ".cv-build"
PAGE = ROOT / "content" / "cv.md"
PDF = BUILD / "jaemin-sim-cv.pdf"
MARKDOWN = BUILD / "jaemin-sim-cv.md"


def web_cv(markdown):
    # RenderCV 2.8 omits custom connections from its Markdown header.
    profile = YAML(typ="safe").load(SOURCE.read_text(encoding="utf-8"))["cv"]
    _, title, *sections = re.split(r"^# ", markdown, flags=re.MULTILINE)
    if profile["name"] not in title or not sections:
        raise SystemExit("RenderCV did not generate a complete CV.")
    links = [f'[{profile["email"]}](mailto:{profile["email"]})']
    links.extend(f'[{c["placeholder"]}]({c["url"]})' for c in profile["custom_connections"])
    parts = [
        "---\ntitle: Jaemin Sim · Academic CV\n"
        "description: Education, awards, publications, conference contributions and software.\n---",
        f'**{profile["headline"]}**',
        '[Download CV (PDF)](https://eightmm.github.io/cv.pdf) · [Home](https://eightmm.github.io/)',
        " · ".join(links),
    ]
    # Only sections belong in the Quartz table of contents. Within an entry,
    # keep title, date, authors and publication links together on short lines.
    for section in sections:
        heading, _, entries = section.strip().partition("\n")
        parts.append(f"## {heading}")
        if entries.lstrip().startswith("## "):
            for entry in re.split(r"^## ", entries, flags=re.MULTILINE)[1:]:
                fields = [line.strip() for line in entry.splitlines() if line.strip()]
                parts.append("  \n".join(fields))
        else:
            parts.append(entries.strip())
    return "\n\n".join(parts) + "\n"


def render():
    BUILD.mkdir(exist_ok=True)
    # Do not silently accept a stale file from an earlier successful run.
    for path in (PDF, MARKDOWN):
        path.unlink(missing_ok=True)
    subprocess.run(
        [
            "rendercv", "render", str(SOURCE),
            "--pdf-path", str(PDF),
            "--markdown-path", str(MARKDOWN),
            "--typst-path", str(BUILD / "jaemin-sim-cv.typ"),
            "--dont-generate-html", "--dont-generate-png",
        ],
        cwd=ROOT,
        check=True,
    )
    verify_pdf(PDF)
    markdown = MARKDOWN.read_text(encoding="utf-8").strip()
    if not markdown:
        raise SystemExit("RenderCV produced empty Markdown.")
    PAGE.write_text(web_cv(markdown), encoding="utf-8")


def verify_pdf(path):
    if not path.is_file() or path.stat().st_size < 1024:
        raise SystemExit(f"Missing or empty CV PDF: {path}")
    with path.open("rb") as stream:
        if stream.read(5) != b"%PDF-":
            raise SystemExit(f"Invalid PDF header: {path}")


class PageLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = set()

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.urls.add(dict(attrs).get("href") or "")


def verify_page(path, required):
    if not path.is_file():
        raise SystemExit(f"Quartz did not generate {path.name}.")
    links = PageLinks()
    links.feed(path.read_text(encoding="utf-8"))
    missing = {unquote(url) for url in required} - {unquote(url) for url in links.urls}
    if missing:
        raise SystemExit(f"Missing links in {path.name}: {sorted(missing)}")
    print(f"Verified {path.name} and {len(required)} required links.")


def publish():
    verify_pdf(PDF)
    public = ROOT / "public"
    page = public / "cv.html"
    if not page.is_file():
        page = public / "cv" / "index.html"
    profile = YAML(typ="safe").load(SOURCE.read_text(encoding="utf-8"))["cv"]
    shared = {f'{profile["website"]}/cv.pdf', "https://www.bioin.or.kr/board/division/331851"}
    shared.update(c["url"] for c in profile["custom_connections"])
    papers = {
        "https://doi.org/" + item["doi"]
        for section in ("journal_articles", "preprints")
        for item in profile["sections"][section]
    }
    verify_page(public / "index.html", shared)
    verify_page(page, shared | papers)
    shutil.copyfile(PDF, public / "cv.pdf")
    verify_pdf(public / "cv.pdf")
    print(f"Verified cv.pdf ({PDF.stat().st_size:,} bytes).")


if __name__ == "__main__":
    if sys.argv[1:] == ["render"]:
        render()
    elif sys.argv[1:] == ["publish"]:
        publish()
    else:
        raise SystemExit("Usage: python scripts/render-cv.py {render|publish}")
