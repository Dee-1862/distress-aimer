"""Shared paths, logging and the DATASETS.md writer.

Inputs:
    Provenance entries from each loader.
Outputs:
    An up-to-date DATASETS.md file, when PREY_WRITE_DATASETS=1.

The registry is documentation, not run state. Importing a loader must not rewrite a
tracked file, because a machine without the licensed raw data would relabel REAL
sources as SYNTHETIC and leave the working tree dirty after every test run.
"""

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
DATASETS_PATH = DATA_DIR / "DATASETS.md"
WRITE_ENV = "PREY_WRITE_DATASETS"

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


def datasets_write_enabled() -> bool:
    """Report whether loader runs may rewrite the tracked registry.

    Inputs:
        None.
    Outputs:
        True when PREY_WRITE_DATASETS is 1/true/yes/on.
    """
    return os.environ.get(WRITE_ENV, "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def register(entry: DatasetEntry, path: Path = DATASETS_PATH) -> None:
    """Insert or replace a source's section in DATASETS.md.

    Inputs:
        entry: Provenance entry.
        path: Registry file.
    Outputs:
        None. The file is written only when PREY_WRITE_DATASETS is enabled.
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
        if datasets_write_enabled():
            path.write_text(updated, encoding="utf-8")
        else:
            logger.debug(
                "dataset registry not written; set %s=1 to refresh %s",
                WRITE_ENV,
                path,
            )
    if entry.status == "SYNTHETIC":
        logger.warning("SYNTHETIC data in use for %s", entry.name)
