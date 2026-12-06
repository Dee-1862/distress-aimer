"""Calibrate disclosure propensity from distress and self-disclosure labels.

Empathic Conversations has NO DOMINANCE LABELS. Data from it can calibrate how
disclosure relates to distress, and nothing else. It can never calibrate, support or
test the dominance sign flip, which remains an assumption in persona.py.

Inputs:
    Optional data/raw/empathic_conversations_turns.csv, built by this module's
    converter from the licensed corpus.
Outputs:
    A fitted logistic intercept and distress slope.
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from prey_sim.data.registry import RAW_DIR, DatasetEntry, register

RAW_FILE = "empathic_conversations_turns.csv"
# Upstream self-disclosure is rated 1 to 4 and distress 1 to 7.
DISCLOSURE_CUTOFF = 3.0
DISTRESS_MINIMUM = 1.0
DISTRESS_RANGE = 6.0


@dataclass
class CalibrationRow:
    """One turn with its writer's distress score.

    Inputs:
        conversation_id: Conversation identifier.
        turn_index: Turn number.
        essay_distress: Writer's essay-level distress, 1 to 7.
        self_disclosure: Turn-level self-disclosure rating, 1 to 4.
        data_label: "REAL" or "SYNTHETIC".
    Outputs:
        A calibration row.
    """

    conversation_id: str
    turn_index: int
    essay_distress: float
    self_disclosure: float
    data_label: str


@dataclass
class PersonaCalibration:
    """Fitted relationship between distress and disclosure. No dominance term.

    Inputs:
        intercept: Logit at the middle of the distress range.
        distress_slope: Logit change across the full distress range.
        rows_used: Number of rows fitted.
        synthetic: Whether the rows were invented.
    Outputs:
        A calibration.
    """

    intercept: float
    distress_slope: float
    rows_used: int
    synthetic: bool


def synthetic_rows(conversations: int = 40, seed: int = 23) -> list[CalibrationRow]:
    """Invent a small sample with the loader's schema.

    Inputs:
        conversations: Number of invented conversations.
        seed: Random seed.
    Outputs:
        SYNTHETIC rows with a positive distress effect built in.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for number in range(conversations):
        distress = float(rng.uniform(1.0, 7.0))
        for turn in range(10):
            mean = 2.0 + 0.3 * (distress - 4.0)
            rating = float(np.clip(round(rng.normal(mean, 0.8)), 1, 4))
            rows.append(
                CalibrationRow(
                    f"SYNTHETIC-{number:03d}", turn, distress, rating, "SYNTHETIC"
                )
            )
    return rows


def read_rows(path: Path) -> list[CalibrationRow]:
    """Read a real calibration file.

    Inputs:
        path: CSV with conversation_id, turn_index, essay_distress, self_disclosure.
    Outputs:
        Rows labelled REAL.
    """
    rows = []
    with path.open(encoding="utf-8", newline="") as handle:
        for record in csv.DictReader(handle):
            rows.append(
                CalibrationRow(
                    record["conversation_id"],
                    int(record["turn_index"]),
                    float(record["essay_distress"]),
                    float(record["self_disclosure"]),
                    "REAL",
                )
            )
    return rows


def fit_calibration(rows: list[CalibrationRow]) -> PersonaCalibration:
    """Fit a logistic regression of disclosure on distress.

    Inputs:
        rows: Calibration rows.
    Outputs:
        The fitted calibration.
    """
    distress = np.array(
        [(r.essay_distress - DISTRESS_MINIMUM) / DISTRESS_RANGE for r in rows]
    )
    labels = np.array([int(r.self_disclosure >= DISCLOSURE_CUTOFF) for r in rows])
    # Centring on 0.5 makes the intercept the logit at middle distress.
    model = LogisticRegression(C=10.0)
    model.fit((distress - 0.5).reshape(-1, 1), labels)
    return PersonaCalibration(
        intercept=float(model.intercept_[0]),
        distress_slope=float(model.coef_[0, 0]),
        rows_used=len(rows),
        synthetic=rows[0].data_label == "SYNTHETIC",
    )


@dataclass
class ConverterColumns:
    """Column names in the licensed files.

    The upstream names could not be verified, so none has a default.

    Inputs:
        join: Columns present in both files that identify a writer's essay.
        conversation: Conversation column of the turn file.
        turn: Turn-order column of the turn file.
        self_disclosure: Turn-level self-disclosure column (1 to 4).
        distress: Essay-level distress column of the essay file (1 to 7).
    Outputs:
        A column mapping.
    """

    join: list[str]
    conversation: str
    turn: str
    self_disclosure: str
    distress: str


def parse_rating(text: str) -> float | None:
    """Read a rating, treating blanks and "NA" as missing.

    Inputs:
        text: Cell content.
    Outputs:
        The number, or None.
    """
    try:
        return float(text)
    except ValueError:
        return None


def convert_empathic_conversations(
    turns_path: Path, essays_path: Path, out_path: Path, columns: ConverterColumns
) -> int:
    """Build the calibration CSV from the licensed turn and essay files.

    NO DOMINANCE LABELS exist in this corpus. The output calibrates disclosure
    dynamics only and must never be used to calibrate or justify the sign flip.
    Distress is per essay, so every turn of a writer receives the same value.

    Inputs:
        turns_path: CSV with one row per turn rating.
        essays_path: CSV with one row per essay.
        out_path: Destination CSV.
        columns: Column names in the two files.
    Outputs:
        Number of turns written.
    """
    distress = {}
    with essays_path.open(encoding="utf-8", newline="") as handle:
        for record in csv.DictReader(handle):
            value = parse_rating(record[columns.distress])
            if value is not None:
                distress[tuple(record[name] for name in columns.join)] = value
    ratings: dict[tuple, list[float]] = {}
    with turns_path.open(encoding="utf-8", newline="") as handle:
        for record in csv.DictReader(handle):
            value = parse_rating(record[columns.self_disclosure])
            writer = tuple(record[name] for name in columns.join)
            if value is None or writer not in distress:
                continue
            key = (record[columns.conversation], int(record[columns.turn]), writer)
            ratings.setdefault(key, []).append(value)
    if not ratings:
        raise ValueError("no turn matched an essay, check the join columns")
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        output = csv.writer(handle)
        output.writerow(
            ["conversation_id", "turn_index", "essay_distress", "self_disclosure"]
        )
        for (conversation, turn, writer), values in sorted(ratings.items()):
            # Redundant annotator ratings of one turn are averaged.
            mean = sum(values) / len(values)
            output.writerow([conversation, turn, distress[writer], mean])
    return len(ratings)


def main(arguments: list[str] | None = None) -> None:
    """Run the converter from the command line.

    Inputs:
        arguments: Argument list, or None.
    Outputs:
        None.
    """
    parser = argparse.ArgumentParser(
        description="Convert Empathic Conversations. It has no dominance labels."
    )
    parser.add_argument("--turns", type=Path, required=True)
    parser.add_argument("--essays", type=Path, required=True)
    parser.add_argument("--join-columns", nargs="+", required=True)
    parser.add_argument("--conversation-column", required=True)
    parser.add_argument("--turn-column", required=True)
    parser.add_argument("--disclosure-column", required=True)
    parser.add_argument("--distress-column", required=True)
    parser.add_argument("--out", type=Path, default=RAW_DIR / RAW_FILE)
    parsed = parser.parse_args(arguments)
    columns = ConverterColumns(
        parsed.join_columns,
        parsed.conversation_column,
        parsed.turn_column,
        parsed.disclosure_column,
        parsed.distress_column,
    )
    count = convert_empathic_conversations(
        parsed.turns, parsed.essays, parsed.out, columns
    )
    print(f"{count} turns written to {parsed.out}. Disclosure dynamics only.")


def load_persona_calibration(raw_dir: Path = RAW_DIR) -> PersonaCalibration:
    """Load rows, fit the calibration and record provenance.

    Inputs:
        raw_dir: Directory that may contain the real file.
    Outputs:
        A calibration, from SYNTHETIC rows unless the real file exists.
    """
    path = raw_dir / RAW_FILE
    if path.exists():
        rows = read_rows(path)
        status = "REAL"
    else:
        # TODO: obtain the corpus under its academic license and place it in data/raw/.
        rows = synthetic_rows()
        status = "SYNTHETIC"
    register(
        DatasetEntry(
            name="Empathic Conversations",
            url="https://arxiv.org/abs/2205.12698",
            license="Academic license by request. The paper's datasheet says third "
            "parties may not redistribute the data.",
            status=status,
            notes="Self-disclosure is rated per turn (1-4, reported agreement 0.335). "
            "Distress is NOT per turn: it is self-reported per essay (1-7). The loader "
            "joins the writer's essay distress to their turns. Dominance is not "
            "annotated: this corpus can calibrate disclosure dynamics only, never "
            "the dominance sign flip, which is an assumption.",
        )
    )
    return fit_calibration(rows)


if __name__ == "__main__":
    main()
