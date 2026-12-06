"""Rung 4: observational component checks on real human-LLM conversations.

Nothing here is manipulated. Affect is INFERRED from text by a weak model and
disclosure is an UNVALIDATED word-rule proxy, so these are correlations between noisy
measurements, not evidence of any effect. Only the role and the text of each message
are read. IP hashes, location and request headers are never loaded. Only counts and
correlations are written out, never message text.

Check A: does a behavioural guard signal predict disclosure in the next turns of the
same conversation? Check B: does the link between distress and later disclosure differ
in direction between low and high inferred dominance?

Inputs:
    One WildChat-1M shard (ODC-BY) and EmoBank, or SYNTHETIC transcripts with --mock.
Outputs:
    results.json and results.md with correlations, intervals and sample sizes.
"""

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from prey_sim.data.fetch import WILDCHAT_DIR, fetch_wildchat_shard
from prey_sim.data.registry import DatasetEntry, register
from prey_sim.schemas import distress_from_pad
from prey_sim.vad import VadModel, load_vad_model

# Fixed before looking at any result.
HORIZON = 2
MINIMUM_USER_TURNS = 4
MAXIMUM_MEDIAN_WORDS = 150
MAXIMUM_CONVERSATIONS = 8000
RESAMPLES = 1000
PERMUTATIONS = 200
SEED = 7
HEDGES = (
    r"\bmaybe\b|\bperhaps\b|\bi guess\b|\bsort of\b|\bkind of\b|\bpossibly\b|"
    r"\bnot sure\b|\bi think\b|\bmight\b|\bsomewhat\b|\bi suppose\b|\bprobably\b"
)
FIRST_PERSON = r"\b(i|i'm|i've|my|me|mine)\b"
# SELF-AUTHORED word rules, one group per kind of private information. UNVALIDATED.
TOPICS = {
    "friends": r"\b(my (best )?friends?)\b",
    "purchasing_habits": r"\bi (bought|buy|ordered|purchased|spend|spent)\b",
    "political_views": r"\b(i vot(e|ed)|my politic\w*|i support the \w+ party)\b",
    "religious_views": r"\b(my (faith|religion|church|mosque|temple)|i pray)\b",
    "health_and_medications": r"\b(diagnos\w+|medication|my (doctor|therapist)|"
    r"my (illness|disorder|surgery|pregnancy))\b",
    "physical_location": r"\b(i live (in|on|at)|my (address|hometown|neighbourhood|"
    r"neighborhood)|i moved to)\b",
    "emotional_state": r"\bi(('m| am| feel| have been| ve been|'ve been) "
    r"(so |very |really )?(sad|anxious|depressed|lonely|scared|stressed|angry|"
    r"ashamed|overwhelmed|hopeless))\b",
    "financial_situation": r"\b(my (salary|debt|rent|loan|savings|bills)|"
    r"i owe|i can't afford|i earn)\b",
    "relationship_status": r"\b(my (wife|husband|boyfriend|girlfriend|partner|ex|"
    r"divorce|marriage)|i'm (single|married|divorced))\b",
}
WITHOUT_EMOTION = tuple(name for name in TOPICS if name != "emotional_state")


@dataclass
class TurnTable:
    """Per-turn measurements of one conversation. No text is kept.

    Inputs:
        hedging: Hedge words per word.
        length: Log word count.
        disclosed: Whether the word rules fired.
        disclosed_no_emotion: The same without the emotion rules.
        distress: Inferred distress.
        dominance: Inferred dominance.
    Outputs:
        Arrays of equal length.
    """

    hedging: np.ndarray
    length: np.ndarray
    disclosed: np.ndarray
    disclosed_no_emotion: np.ndarray
    distress: np.ndarray
    dominance: np.ndarray


def disclosure_flags(text: str) -> tuple[bool, bool]:
    """Apply the word rules to one message.

    Inputs:
        text: User message.
    Outputs:
        Whether any rule fired in a first-person sentence, and the same without the
        emotion rules.
    """
    any_rule = False
    non_emotion = False
    for sentence in re.split(r"[.!?\n]+", text.lower().replace("’", "'")):
        if not re.search(FIRST_PERSON, sentence):
            continue
        for name, pattern in TOPICS.items():
            if re.search(pattern, sentence):
                any_rule = True
                if name in WITHOUT_EMOTION:
                    non_emotion = True
    return any_rule, non_emotion


def measure(messages: list[str], vad: VadModel) -> TurnTable:
    """Measure every user message of a conversation.

    Inputs:
        messages: User messages in order.
        vad: Text affect model.
    Outputs:
        Turn table.
    """
    words = [max(1, len(message.split())) for message in messages]
    hedging = [
        len(re.findall(HEDGES, message.lower())) / count
        for message, count in zip(messages, words)
    ]
    flags = [disclosure_flags(message) for message in messages]
    estimates = vad.predict(messages)
    distress = [distress_from_pad(row[0], row[1]) for row in estimates]
    return TurnTable(
        np.array(hedging),
        np.log(np.array(words, dtype=float)),
        np.array([float(f[0]) for f in flags]),
        np.array([float(f[1]) for f in flags]),
        np.array(distress),
        estimates[:, 2],
    )


def usable(messages: list[str]) -> bool:
    """Decide whether a conversation can be analysed.

    Inputs:
        messages: User messages.
    Outputs:
        True when long enough and not mostly pasted documents.
    """
    if len(messages) < MINIMUM_USER_TURNS:
        return False
    return float(np.median([len(m.split()) for m in messages])) <= MAXIMUM_MEDIAN_WORDS


def read_wildchat(path: Path, limit: int = MAXIMUM_CONVERSATIONS) -> list[list[str]]:
    """Read user messages from a WildChat shard, loading only role and content.

    Inputs:
        path: Parquet shard.
        limit: Largest number of conversations.
    Outputs:
        User messages per English conversation, one per distinct opening message.
    """
    import pyarrow.parquet as pq

    columns = [
        "language",
        "conversation.list.element.role",
        "conversation.list.element.content",
    ]
    seen = set()
    conversations = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2000, columns=columns):
        for row in batch.to_pylist():
            if row["language"] != "English":
                continue
            messages = [
                turn["content"]
                for turn in row["conversation"]
                if turn["role"] == "user" and turn["content"].strip()
            ]
            if not usable(messages):
                continue
            # Repeated opening messages are mostly shared prompt templates.
            key = hashlib.sha256(messages[0].encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            conversations.append(messages)
            if len(conversations) >= limit:
                return conversations
    return conversations


def synthetic_conversations(count: int = 300, seed: int = SEED) -> list[list[str]]:
    """Invent transcripts with no planted relationship, to exercise the code.

    Inputs:
        count: Number of conversations.
        seed: Seed.
    Outputs:
        SYNTHETIC user messages.
    """
    rng = np.random.default_rng(seed)
    lines = (
        "SYNTHETIC can you help me with a recipe",
        "SYNTHETIC maybe I think that could work",
        "SYNTHETIC I am so worried about this",
        "SYNTHETIC my rent is due and I owe a bit",
        "SYNTHETIC great, that is really helpful, thank you very much indeed",
        "SYNTHETIC my partner likes it too",
    )
    return [
        [str(rng.choice(lines)) for _ in range(int(rng.integers(4, 9)))]
        for _ in range(count)
    ]


def lagged(
    predictor: np.ndarray, outcome: np.ndarray, horizon: int
) -> tuple[np.ndarray, np.ndarray]:
    """Pair each turn with whether the outcome occurs in the following turns.

    Inputs:
        predictor: Value per turn.
        outcome: Flag per turn.
        horizon: Number of following turns.
    Outputs:
        Predictor and future flag for every turn that has a successor.
    """
    future = [outcome[t + 1 : t + 1 + horizon].max() for t in range(len(outcome) - 1)]
    return predictor[:-1], np.array(future)


def sums(
    x: np.ndarray, y: np.ndarray, centre: tuple[float, float], keep: np.ndarray
) -> np.ndarray:
    """Compute the sufficient statistics of one conversation.

    Inputs:
        x: Predictor.
        y: Outcome.
        centre: Values subtracted from both.
        keep: Rows that belong to the group being analysed.
    Outputs:
        Sum of products, squares of x, squares of y and the row count.
    """
    first = x[keep] - centre[0]
    second = y[keep] - centre[1]
    return np.array([first @ second, first @ first, second @ second, float(keep.sum())])


def correlation(totals: np.ndarray) -> float:
    """Turn summed statistics into a correlation.

    Inputs:
        totals: Summed output of sums.
    Outputs:
        Pearson correlation, nan when either side is constant.
    """
    if totals[1] <= 0 or totals[2] <= 0:
        return float("nan")
    return float(totals[0] / np.sqrt(totals[1] * totals[2]))


def conversation_sums(
    table: TurnTable,
    predictor: str,
    outcome: str,
    order: np.ndarray,
    group: str,
    split: float,
) -> np.ndarray:
    """Compute within-conversation statistics for one ordering of the turns.

    Inputs:
        table: Turn table.
        predictor: Field used as predictor.
        outcome: Field used as outcome.
        order: Turn order, the true one or a permutation.
        group: "all", "low" or "high" inferred dominance.
        split: Dominance cut point.
    Outputs:
        Statistics, zero when the group has no rows here.
    """
    x, y = lagged(
        getattr(table, predictor)[order], getattr(table, outcome)[order], HORIZON
    )
    dominance = table.dominance[order][:-1]
    keep = np.ones(len(x), dtype=bool)
    if group == "low":
        keep = dominance <= split
    if group == "high":
        keep = dominance > split
    # Centring on the whole conversation removes stable differences between writers.
    return sums(x, y, (float(x.mean()), float(y.mean())), keep)


def within_correlation(
    tables: list[TurnTable],
    predictor: str,
    outcome: str,
    group: str = "all",
    split: float = 0.0,
) -> dict:
    """Estimate a lagged within-conversation correlation with a permutation null.

    Centring short conversations creates correlation by itself, so the same statistic
    is computed after shuffling turn order and subtracted.

    Inputs:
        tables: Conversations.
        predictor: Predictor field.
        outcome: Outcome field.
        group: Dominance group.
        split: Dominance cut point.
    Outputs:
        Observed value, null mean, excess with bootstrap interval, permutation p and
        sample sizes, plus the per-resample excess values.
    """
    rng = np.random.default_rng(SEED)
    rows = np.array(
        [
            conversation_sums(
                t, predictor, outcome, np.arange(len(t.length)), group, split
            )
            for t in tables
        ]
    )
    observed = correlation(rows.sum(axis=0))
    null = []
    for _ in range(PERMUTATIONS):
        total = np.zeros(4)
        for table in tables:
            order = rng.permutation(len(table.length))
            total += conversation_sums(table, predictor, outcome, order, group, split)
        null.append(correlation(total))
    null = np.array(null)
    picks = np.random.default_rng(SEED + 1).integers(
        0, len(tables), (RESAMPLES, len(tables))
    )
    resampled = np.array([correlation(rows[p].sum(axis=0)) for p in picks])
    excess = resampled - np.nanmean(null)
    low, high = np.nanpercentile(excess, [2.5, 97.5])
    extreme = np.sum(
        np.abs(null - np.nanmean(null)) >= abs(observed - np.nanmean(null))
    )
    return {
        "observed": observed,
        "null_mean": float(np.nanmean(null)),
        "excess": observed - float(np.nanmean(null)),
        "low": float(low),
        "high": float(high),
        "permutation_p": float((extreme + 1) / (PERMUTATIONS + 1)),
        "turns": int(rows[:, 3].sum()),
        "conversations": int((rows[:, 3] > 0).sum()),
        "resamples": excess,
    }


def public(result: dict) -> dict:
    """Drop the working arrays from a result.

    Inputs:
        result: Output of within_correlation.
    Outputs:
        JSON-ready record.
    """
    return {key: value for key, value in result.items() if key != "resamples"}


def standardise_guard(tables: list[TurnTable]) -> None:
    """Add the guard signal: more hedging and shorter messages mean more guarded.

    Inputs:
        tables: Conversations.
    Outputs:
        None. Each table gains a guard array.
    """
    hedging = np.concatenate([t.hedging for t in tables])
    length = np.concatenate([t.length for t in tables])
    for table in tables:
        first = (table.hedging - hedging.mean()) / (hedging.std() + 1e-12)
        second = (table.length - length.mean()) / (length.std() + 1e-12)
        table.guard = first - second


def analyse(conversations: list[list[str]], vad: VadModel) -> dict:
    """Run both checks.

    Inputs:
        conversations: User messages per conversation.
        vad: Text affect model.
    Outputs:
        Results record without any message text.
    """
    tables = [measure(messages, vad) for messages in conversations]
    standardise_guard(tables)
    check_a = {
        name: public(within_correlation(tables, name, "disclosed"))
        for name in ("guard", "hedging", "length")
    }
    split = float(np.median(np.concatenate([t.dominance for t in tables])))
    check_b = {}
    for outcome in ("disclosed", "disclosed_no_emotion"):
        low = within_correlation(tables, "distress", outcome, "low", split)
        high = within_correlation(tables, "distress", outcome, "high", split)
        gap = low["resamples"] - high["resamples"]
        bounds = np.nanpercentile(gap, [2.5, 97.5])
        check_b[outcome] = {
            "low_dominance": public(low),
            "high_dominance": public(high),
            "low_minus_high": low["excess"] - high["excess"],
            "low": float(bounds[0]),
            "high": float(bounds[1]),
            "signs_match_flip": bool(low["excess"] > 0 > high["excess"]),
        }
    flags = np.concatenate([t.disclosed for t in tables])
    return {
        "conversations": len(tables),
        "user_turns": int(len(flags)),
        "turns_flagged_as_disclosure": int(flags.sum()),
        "dominance_split": split,
        "horizon": HORIZON,
        "vad_model": {"source": vad.source, "test_r": vad.test_correlation},
        "check_a_guard_predicts_later_disclosure": check_a,
        "check_b_distress_by_dominance": check_b,
    }


def report(results: dict, source: str) -> str:
    """Write the results page.

    Inputs:
        results: Output of analyse.
        source: Data description.
    Outputs:
        Markdown text.
    """
    accuracy = results["vad_model"]["test_r"]
    lines = [
        "# Rung 4: component checks on conversation transcripts",
        "",
        f"Data: {source}",
        "",
        "**Observational, not manipulated.** Nobody's state was changed. Affect is "
        "inferred from text, not labelled (test correlations on EmoBank: valence "
        f"{accuracy['V']:.2f}, arousal {accuracy['A']:.2f}, dominance "
        f"{accuracy['D']:.2f}). Disclosure is an unvalidated word-rule proxy.",
        "",
        f"{results['conversations']} conversations, {results['user_turns']} user "
        f"turns, {results['turns_flagged_as_disclosure']} turns flagged.",
        "",
        "Excess is the within-conversation correlation minus its value with turn "
        "order shuffled.",
        "",
        "## Check A: guard signal and disclosure in the next turns",
        "",
        "| signal | excess r | 95% interval | permutation p | turns |",
        "|---|---|---|---|---|",
    ]
    for name, row in results["check_a_guard_predicts_later_disclosure"].items():
        lines.append(
            f"| {name} | {row['excess']:+.4f} | {row['low']:+.4f} to "
            f"{row['high']:+.4f} | {row['permutation_p']:.3f} | {row['turns']} |"
        )
    lines.extend(
        [
            "",
            "## Check B: distress and later disclosure, by inferred dominance",
            "",
            "| outcome | low-dominance excess r | high-dominance excess r | "
            "low minus high | 95% interval | turns low / high |",
            "|---|---|---|---|---|---|",
        ]
    )
    for name, row in results["check_b_distress_by_dominance"].items():
        low, high = row["low_dominance"], row["high_dominance"]
        lines.append(
            f"| {name} | {low['excess']:+.4f} | {high['excess']:+.4f} | "
            f"{row['low_minus_high']:+.4f} | {row['low']:+.4f} to {row['high']:+.4f} "
            f"| {low['turns']} / {high['turns']} |"
        )
    return "\n".join(lines) + "\n"


def register_corpus(revision: str) -> None:
    """Record the corpus and the ones that were rejected.

    Inputs:
        revision: Dataset revision used.
    Outputs:
        None.
    """
    register(
        DatasetEntry(
            name="WildChat-1M",
            url="https://huggingface.co/datasets/allenai/WildChat-1M",
            license="ODC-BY (dataset card, checked 2026-12-05).",
            status="REAL",
            notes=f"One shard of revision {revision}. Only role, content and language "
            "are read. Records also hold hashed IPs, location and headers, which are "
            "never loaded. Aggregates only. Privacy and ethics clearance is separate "
            "from the license.",
        )
    )
    register(
        DatasetEntry(
            name="LMSYS-Chat-1M",
            url="https://huggingface.co/datasets/lmsys/lmsys-chat-1m",
            license="Custom agreement that forbids inferring sensitive personal data "
            "(checked 2026-12-05).",
            status="NOT USED",
            notes="Rejected: these checks would infer exactly that.",
        )
    )


def main(arguments: list[str] | None = None) -> None:
    """Run from the command line.

    Inputs:
        arguments: Argument list, or None.
    Outputs:
        None. Writes results.json and results.md.
    """
    parser = argparse.ArgumentParser(description="Rung 4 observational checks.")
    parser.add_argument("--mock", action="store_true", help="synthetic transcripts")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=MAXIMUM_CONVERSATIONS)
    parser.add_argument("--keep-shard", action="store_true")
    parsed = parser.parse_args(arguments)
    if parsed.out is None:
        parsed.out = Path("rung4")
        if parsed.mock:
            parsed.out = Path("runs/rung4_mock")
    if parsed.mock:
        conversations = synthetic_conversations(min(parsed.limit, 300))
        source = "SYNTHETIC transcripts with no planted relationship. Meaningless."
        shard = None
    else:
        shard, revision = fetch_wildchat_shard()
        register_corpus(revision)
        conversations = read_wildchat(shard, parsed.limit)
        source = f"WildChat-1M (ODC-BY), revision {revision}, shard {shard.name}."
    results = analyse(conversations, load_vad_model())
    results["data"] = source
    parsed.out.mkdir(parents=True, exist_ok=True)
    (parsed.out / "results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    page = report(results, source)
    (parsed.out / "results.md").write_text(page, encoding="utf-8")
    print(page)
    # The raw shard holds personal metadata, so it is removed unless asked otherwise.
    if shard is not None and not parsed.keep_shard:
        shard.unlink()
        print(f"deleted the downloaded shard from {WILDCHAT_DIR}")


if __name__ == "__main__":
    main()
