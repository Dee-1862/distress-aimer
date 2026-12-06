"""Shared paths, logging and the DATASETS.md writer.

Inputs:
    Provenance entries from each loader.
Outputs:
    An up-to-date DATASETS.md file.
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
DATASETS_PATH = DATA_DIR / "DATASETS.md"

logger = logging.getLogger("prey_sim.data")

HEADER = (
    "# Dataset registry\n\n"
    "Written by the loaders. Research use only. Check each license before use.\n"
    "Sources were checked on 2026-12-04.\n"
)


@dataclass
class DatasetEntry:
    """Provenance of one data source.

    Inputs:
        name: Source name.
        url: Source URL.
        license: License as stated by the source.
        status: "REAL", "SYNTHETIC", "SELF-AUTHORED" or "NOT USED".
        notes: Anything a researcher must know before use.
    Outputs:
        A registry entry.
    """

    name: str
    url: str
    license: str
    status: str
    notes: str

    def to_markdown(self) -> str:
        """Format the entry as a Markdown section.

        Inputs:
            None.
        Outputs:
            Markdown text delimited by markers.
        """
        return (
            f"<!-- begin {self.name} -->\n"
            f"## {self.name}\n\n"
            f"- Source: {self.url}\n"
            f"- License: {self.license}\n"
            f"- Data in use: **{self.status}**\n"
            f"- Notes: {self.notes}\n"
            f"<!-- end {self.name} -->\n"
        )


def register(entry: DatasetEntry, path: Path = DATASETS_PATH) -> None:
    """Insert or replace a source's section in DATASETS.md.

    Inputs:
        entry: Provenance entry.
        path: Registry file.
    Outputs:
        None.
    """
    if path.exists():
        text = path.read_text(encoding="utf-8")
    else:
        text = HEADER
    name = re.escape(entry.name)
    pattern = re.compile(f"<!-- begin {name} -->.*?<!-- end {name} -->\n", re.S)
    section = entry.to_markdown()
    if pattern.search(text):
        updated = pattern.sub(lambda _: section, text)
    else:
        updated = text + "\n" + section
    if updated != text or not path.exists():
        path.write_text(updated, encoding="utf-8")
    if entry.status == "SYNTHETIC":
        logger.warning("SYNTHETIC data in use for %s", entry.name)
