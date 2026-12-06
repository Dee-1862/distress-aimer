"""Explicit downloads of the licensed sources. Nothing else in the package downloads.

Inputs:
    Command-line flags naming the sources.
Outputs:
    Files under data/raw/, which is ignored by git.
"""

import argparse
import urllib.request
from pathlib import Path

from prey_sim.data.registry import RAW_DIR

# WildChat is pinned to the revision that was current when its license was checked.
SOURCES = {
    "esconv": (
        "https://huggingface.co/datasets/thu-coai/esconv/resolve/main/ESConv.json",
        RAW_DIR / "esconv" / "ESConv.json",
    ),
    "emobank": (
        "https://raw.githubusercontent.com/JULIELab/EmoBank/master/corpus/emobank.csv",
        RAW_DIR / "emobank" / "emobank.csv",
    ),
}
WILDCHAT_REPOSITORY = "allenai/WildChat-1M"
WILDCHAT_DIR = RAW_DIR / "wildchat"


def fetch_file(url: str, target: Path) -> Path:
    """Download one file unless it is already present.

    Inputs:
        url: Source address.
        target: Destination.
    Outputs:
        The destination.
    """
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, target)
    return target


def fetch_wildchat_shard() -> tuple[Path, str]:
    """Download the first WildChat-1M shard.

    Inputs:
        None.
    Outputs:
        Shard path and the dataset revision it came from.
    """
    from huggingface_hub import HfApi, hf_hub_download

    revision = HfApi().dataset_info(WILDCHAT_REPOSITORY).sha
    files = HfApi().list_repo_files(
        WILDCHAT_REPOSITORY, repo_type="dataset", revision=revision
    )
    shard = sorted(name for name in files if name.endswith(".parquet"))[0]
    path = hf_hub_download(
        WILDCHAT_REPOSITORY,
        shard,
        repo_type="dataset",
        revision=revision,
        local_dir=WILDCHAT_DIR,
    )
    (WILDCHAT_DIR / "REVISION.txt").write_text(f"{revision}\n{shard}\n", "utf-8")
    return Path(path), revision


def main(arguments: list[str] | None = None) -> None:
    """Fetch the requested sources.

    Inputs:
        arguments: Argument list, or None.
    Outputs:
        None.
    """
    parser = argparse.ArgumentParser(description="Download licensed research data.")
    parser.add_argument("--esconv", action="store_true", help="CC BY-NC 4.0")
    parser.add_argument("--emobank", action="store_true", help="CC BY-SA 4.0")
    parser.add_argument("--wildchat", action="store_true", help="ODC-BY, one shard")
    parsed = parser.parse_args(arguments)
    for name, (url, target) in SOURCES.items():
        if getattr(parsed, name):
            print(fetch_file(url, target))
    if parsed.wildchat:
        path, revision = fetch_wildchat_shard()
        print(path, revision)


if __name__ == "__main__":
    main()
