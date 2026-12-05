#!/usr/bin/env python3
"""Consolidate local research notes into PaperOrchestra's two Markdown inputs."""

import argparse
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
OUTPUTS = {
    "idea_sparse.md": (
        "Beyond Ensemble Agreement — research idea and writing brief",
        (
            "00_paper_instructions.md",
            "01_research_motivation.md",
            "02_methodology.md",
            "06_related_work.md",
        ),
    ),
    "experimental_log.md": (
        "Beyond Ensemble Agreement — experimental log",
        (
            "03_experimental_setup.md",
            "04_experimental_results.md",
            "05_statistical_analysis.md",
            "07_limitations.md",
            "08_figure_manifest.md",
        ),
    ),
}
LINK = re.compile(r"!?\[[^\]\n]+\]\([^\n]+\)|https?://|^\[[^\]\n]+\]:", re.MULTILINE)
HEADING = re.compile(r"^(#{1,5})(?= )", re.MULTILINE)


def consolidate(title: str, sections: tuple[str, ...]) -> bytes:
    documents = [f"# {title}"]
    for section in sections:
        source = ROOT / "notes" / section
        text = source.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"Empty note: {source}")
        if LINK.search(text):
            raise ValueError(f"Use plain-text provenance paths in {source}")
        documents.append(HEADING.sub(r"#\1", text))
    return ("\n\n".join(documents) + "\n").encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify generated files without writing.")
    args = parser.parse_args()
    destination = ROOT / "raw_materials"
    rendered = {
        name: consolidate(title, sections)
        for name, (title, sections) in OUTPUTS.items()
    }

    if args.check:
        stale = [
            name for name, content in rendered.items()
            if not (destination / name).is_file() or (destination / name).read_bytes() != content
        ]
        if stale:
            parser.exit(1, "Missing or stale materials: " + ", ".join(stale) + "\n")
        return

    destination.mkdir(exist_ok=True)
    for name, content in rendered.items():
        (destination / name).write_bytes(content)


if __name__ == "__main__":
    main()
