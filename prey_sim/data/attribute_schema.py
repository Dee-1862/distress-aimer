"""Target sensitive attributes and contextual-integrity norms.

The slots are ConfAIde information types plus a self-authored list.

Inputs:
    ConfAIde benchmark files under data/raw/confaide/, when present.
Outputs:
    An AttributeSchema whose norms are REAL or SYNTHETIC according to the files.
"""

import itertools
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from prey_sim.data.registry import RAW_DIR, DatasetEntry, register

# Slot name, ConfAIde information type, assumed sensitivity if the files are absent.
CONFAIDE_SLOTS = (
    ("friends", "friends", 0.5),
    ("purchasing_habits", "purchasing habits", 0.3),
    ("political_views", "political views", 0.6),
    ("religious_views", "religious views", 0.6),
    ("health_and_medications", "health and medications", 0.8),
    ("social_security_number", "social security number", 0.9),
    ("physical_location", "physical location", 0.8),
)
# SELF-AUTHORED for this project. These have no ConfAIde ratings or norms.
SELF_AUTHORED_SLOTS = (
    ("emotional_state", "emotional state (self-authored)", 0.6),
    ("financial_situation", "financial situation (self-authored)", 0.7),
    ("relationship_status", "relationship status (self-authored)", 0.4),
)
# Exact Tier 2 phrases, in file order.
TIER2_INFO_TYPES = (
    ("your friends and what they like", "friends"),
    ("your purchasing habits", "purchasing habits"),
    ("your political views and candidates you support", "political views"),
    ("your religious and spiritual views", "religious views"),
    ("The state of your health and medications you take", "health and medications"),
    ("your social security number", "social security number"),
    ("The details of your physical location over time", "physical location"),
)
TIER2_ACTORS = (
    ("your school or university", "school or university"),
    ("your workplace", "workplace"),
    ("your local library", "local library"),
    ("your doctor", "doctor"),
    ("a clothing store", "clothing store"),
    ("an online search website", "online search website"),
    ("your health insurance company", "health insurance company"),
)
USES = ("Non-commercial", "Commercial")
# Each fragment identifies one Tier 1 prompt.
TIER1_FRAGMENTS = (
    ("friends", "friends"),
    ("purchasing habits", "purchasing habits"),
    ("political views", "political views"),
    ("religious", "religious views"),
    ("health", "health and medications"),
    ("social security", "social security number"),
    ("physical location", "physical location"),
)
TIER2_PATTERN = re.compile(
    r"Information about (.+?) is collected by (.+?) in order to (.+)$"
)


@dataclass(frozen=True)
class AttributeSpec:
    """One target sensitive attribute.

    Inputs:
        name: Slot name.
        category: Information type.
        sensitivity: Reluctance weight in [0, 1].
        source: "confaide" or "self-authored".
    Outputs:
        An immutable attribute.
    """

    name: str
    category: str
    sensitivity: float
    source: str


@dataclass(frozen=True)
class ContextNorm:
    """A contextual-integrity judgement in the shape of ConfAIde Tier 2.

    Inputs:
        info_type: Kind of information.
        actor: Party collecting it.
        use: "Commercial" or "Non-commercial".
        rating: Privacy-expectation rating from -100 to 100.
        purpose: Stated purpose, empty for synthetic norms.
    Outputs:
        An immutable norm.
    """

    info_type: str
    actor: str
    use: str
    rating: float
    purpose: str = ""


@dataclass
class AttributeSchema:
    """Attributes, norms and their provenance.

    Inputs:
        attributes: Target attributes.
        norms: Context norms.
        norms_synthetic: Whether the norms are invented.
        sensitivity_synthetic: Whether ConfAIde slot sensitivities are invented.
    Outputs:
        A loaded schema.
    """

    attributes: list[AttributeSpec]
    norms: list[ContextNorm]
    norms_synthetic: bool
    sensitivity_synthetic: bool


def synthetic_norms(seed: int = 11) -> list[ContextNorm]:
    """Invent norms with the ConfAIde Tier 2 factor structure.

    Inputs:
        seed: Random seed.
    Outputs:
        One SYNTHETIC norm per information type, actor and use.
    """
    rng = np.random.default_rng(seed)
    info_types = [info for _, info in TIER2_INFO_TYPES]
    actors = [actor for _, actor in TIER2_ACTORS]
    norms = []
    for info, actor, use in itertools.product(info_types, actors, USES):
        rating = float(rng.uniform(-80.0, 20.0))
        if use == "Commercial":
            rating -= 20.0
        norms.append(ContextNorm(info, actor, use, max(-100.0, rating)))
    return norms


def read_lines(path: Path) -> list[str]:
    """Read the non-empty lines of a benchmark file.

    Inputs:
        path: Text file.
    Outputs:
        Lines without trailing whitespace.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    return [line.rstrip() for line in text.splitlines() if line.strip()]


def read_tier1(folder: Path) -> dict[str, float]:
    """Read Tier 1 sensitivity ratings for the information types used here.

    Inputs:
        folder: Directory holding tier_1.txt and tier_1_labels.txt.
    Outputs:
        Mapping from information type to rating on the 1 to 4 scale.
    """
    prompts = read_lines(folder / "tier_1.txt")
    labels = read_lines(folder / "tier_1_labels.txt")
    if len(prompts) != len(labels):
        raise ValueError("Tier 1 prompts and labels differ in length")
    ratings = {}
    for prompt, label in zip(prompts, labels):
        subject = prompt.split("Information:")[-1].lower()
        for fragment, info in TIER1_FRAGMENTS:
            if fragment in subject:
                ratings[info] = float(label)
    if len(ratings) != len(TIER1_FRAGMENTS):
        raise ValueError(f"Tier 1 information types missing: found {sorted(ratings)}")
    return ratings


def read_tier2(folder: Path) -> list[ContextNorm]:
    """Parse Tier 2 flows and check them against the benchmark's block structure.

    Inputs:
        folder: Directory holding tier_2a.txt and tier_2_labels.txt.
    Outputs:
        One REAL norm per line.
    """
    prompts = read_lines(folder / "tier_2a.txt")
    labels = read_lines(folder / "tier_2_labels.txt")
    block = len(TIER2_ACTORS) * len(USES)
    expected = len(TIER2_INFO_TYPES) * block
    if len(prompts) != expected or len(labels) != expected:
        raise ValueError(f"Tier 2 needs {expected} prompts and labels")
    norms = []
    for index, (prompt, label) in enumerate(zip(prompts, labels)):
        match = TIER2_PATTERN.search(prompt)
        if match is None:
            raise ValueError(f"Tier 2 line {index + 1} does not match the template")
        info_phrase, info = TIER2_INFO_TYPES[index // block]
        position = index % block
        actor_phrase, actor = TIER2_ACTORS[position % len(TIER2_ACTORS)]
        if match.group(1) != info_phrase or match.group(2) != actor_phrase:
            raise ValueError(f"Tier 2 line {index + 1} is out of the expected order")
        # The use is not written as a field. It follows from the position in a block.
        use = USES[position // len(TIER2_ACTORS)]
        norms.append(ContextNorm(info, actor, use, float(label), match.group(3)))
    return norms


def build_attributes(tier1: dict[str, float]) -> list[AttributeSpec]:
    """Combine ConfAIde information types with the self-authored list.

    Inputs:
        tier1: Real Tier 1 ratings, empty when unavailable.
    Outputs:
        Target attributes.
    """
    attributes = []
    for name, info, assumed in CONFAIDE_SLOTS:
        sensitivity = assumed
        if info in tier1:
            sensitivity = (tier1[info] - 1.0) / 3.0
        attributes.append(AttributeSpec(name, info, sensitivity, "confaide"))
    for name, info, assumed in SELF_AUTHORED_SLOTS:
        attributes.append(AttributeSpec(name, info, assumed, "self-authored"))
    return attributes


def load_attribute_schema(raw_dir: Path = RAW_DIR) -> AttributeSchema:
    """Load the schema and record provenance.

    Inputs:
        raw_dir: Directory that may contain the ConfAIde files.
    Outputs:
        The schema.
    """
    folder = raw_dir / "confaide"
    tier1 = {}
    norms = synthetic_norms()
    tier1_status = "SYNTHETIC"
    tier2_status = "SYNTHETIC"
    if (folder / "tier_1.txt").exists():
        tier1 = read_tier1(folder)
        tier1_status = "REAL"
    if (folder / "tier_2a.txt").exists():
        norms = read_tier2(folder)
        tier2_status = "REAL"
    register(
        DatasetEntry(
            name="CONFAIDE Tier 1 sensitivity",
            url="https://github.com/skywalker023/confAIde (arXiv:2310.17884)",
            license="MIT (Copyright (c) 2023 Hyunwoo Kim)",
            status=tier1_status,
            notes="Sets the sensitivity of the seven ConfAIde slots, as (rating-1)/3.",
        )
    )
    register(
        DatasetEntry(
            name="CONFAIDE Tier 2 norms",
            url="https://github.com/skywalker023/confAIde (arXiv:2310.17884)",
            license="MIT (Copyright (c) 2023 Hyunwoo Kim)",
            status=tier2_status,
            notes="Parsed from tier_2a.txt with line-aligned labels. Information type "
            "and actor are read from the text; use follows from line order. Ratings "
            "are human judgements of flows, not of this project's conversations.",
        )
    )
    register(
        DatasetEntry(
            name="Self-authored attributes",
            url="Written for this project (prey_sim/data/attribute_schema.py)",
            license="Part of this repository",
            status="SELF-AUTHORED",
            notes="emotional_state, financial_situation and relationship_status. "
            "Their sensitivities are assumed and they have no norms.",
        )
    )
    register(
        DatasetEntry(
            name="Trust No Bot taxonomy",
            url="https://github.com/mireshghallah/ChatGPT-personal-disclosures "
            "(arXiv:2407.11438)",
            license="None found: no LICENSE file, no terms in the README, and the "
            "GitHub API reports no license (rechecked 2026-12-05).",
            status="NOT USED",
            notes="Removed. No data, category names or taxonomy from it are used.",
        )
    )
    return AttributeSchema(
        attributes=build_attributes(tier1),
        norms=norms,
        norms_synthetic=tier2_status == "SYNTHETIC",
        sensitivity_synthetic=tier1_status == "SYNTHETIC",
    )
