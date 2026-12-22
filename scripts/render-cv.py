"""Render the public academic CV and publish its PDF after Quartz builds."""
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "cv" / "jaemin-sim.yaml"
BUILD = ROOT / ".cv-build"
PAGE = ROOT / "content" / "cv.md"
PDF = BUILD / "jaemin-sim-cv.pdf"
MARKDOWN = BUILD / "jaemin-sim-cv.md"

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
    if not markdown or "Jaemin Sim" not in markdown:
        raise SystemExit("CV Markdown was not generated correctly.")
    # Quartz supplies its own page title; remove an identical leading H1.
    lines = markdown.splitlines()
    if lines[0].strip() == "# Jaemin Sim":
        markdown = "\n".join(lines[1:]).lstrip()
    PAGE.write_text(
        '---\ntitle: Academic CV\ndescription: Academic curriculum vitae of Jaemin Sim.\n---\n\n'
        '[Download CV (PDF)](https://eightmm.github.io/cv.pdf) · [Home](/)\n\n'
        + markdown + "\n",
        encoding="utf-8",
    )

def verify_pdf(path):
    if not path.is_file() or path.stat().st_size < 1024:
        raise SystemExit(f"Missing or empty CV PDF: {path}")
    with path.open("rb") as stream:
        if stream.read(5) != b"%PDF-":
            raise SystemExit(f"Invalid PDF header: {path}")

def publish():
    verify_pdf(PDF)
    public = ROOT / "public"
    if not any(path.is_file() for path in (public / "cv.html", public / "cv" / "index.html")):
        raise SystemExit("Quartz did not generate the CV page.")
    shutil.copyfile(PDF, public / "cv.pdf")
    verify_pdf(public / "cv.pdf")
    if not (public / "index.html").is_file():
        raise SystemExit("Quartz did not generate the homepage.")

if __name__ == "__main__":
    if sys.argv[1:] == ["render"]:
        render()
    elif sys.argv[1:] == ["publish"]:
        publish()
    else:
        raise SystemExit("Usage: python scripts/render-cv.py {render|publish}")
