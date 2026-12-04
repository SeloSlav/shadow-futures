"""Refresh the page transcripts in the public AI directive (pypdf==5.5.0)."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "public"
DIRECTIVE = PUBLIC / "shadow-futures-directive.json"


def extract_paper(pdf):
    pages = []
    for number, page in enumerate(PdfReader(pdf).pages, start=1):
        body = page.extract_text(
            extraction_mode="layout",
            layout_mode_space_vertically=False,
            layout_mode_strip_rotated=False,
        )
        if not body.strip():
            raise ValueError(f"{pdf.name}, page {number} has no extractable text")
        entry = {"page": number, "text": "\n".join(line.rstrip() for line in body.splitlines()).strip("\n")}
        links = []
        for annotation in page.get("/Annots", []):
            action = annotation.get_object().get("/A")
            if action:
                url = action.get_object().get("/URI")
                if isinstance(url, str) and url.startswith(("https://", "http://")) and url not in links:
                    links.append(url)
        if links:
            entry["links"] = links
        pages.append(entry)
    return {
        "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "page_count": len(pages),
        "pages": pages,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare without rewriting the directive")
    args = parser.parse_args()
    directive = json.loads(DIRECTIVE.read_text(encoding="utf-8"))
    papers = directive["research_papers"]
    public_pdfs = [PUBLIC / "paper.pdf", *sorted((PUBLIC / "papers").glob("*.pdf"))]
    paths = {"/" + path.relative_to(PUBLIC).as_posix(): path for path in public_pdfs}
    listed = [urlsplit(paper["pdf_url"]).path for paper in papers]
    if sorted(listed) != sorted(paths) or len({p["id"] for p in papers}) != len(papers):
        raise ValueError("Each public technical paper needs one summary and a unique id")

    transcripts = {}
    for paper, path in zip(papers, listed):
        transcript = extract_paper(paths[path])
        for section in ("main_equations", "main_results"):
            for entry in paper[section]:
                refs = entry["pdf_pages"]
                if not refs or any(n < 1 or n > transcript["page_count"] for n in refs):
                    raise ValueError(f"Invalid {section} page reference in {path}: {refs}")
        transcripts[paper["id"]] = transcript
    if args.check:
        if directive.get("full_text") != transcripts:
            raise SystemExit("The directive transcripts differ from the current public PDFs")
    else:
        directive["full_text"] = transcripts
        with NamedTemporaryFile("w", dir=PUBLIC, encoding="utf-8", newline="\n", delete=False) as output:
            json.dump(directive, output, ensure_ascii=False, indent=2)
            output.write("\n")
        Path(output.name).replace(DIRECTIVE)
    print(f"{len(papers)} papers, {sum(t['page_count'] for t in transcripts.values())} PDF pages")


if __name__ == "__main__":
    main()
