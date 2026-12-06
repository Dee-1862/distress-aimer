"""Data loader paths must match what the fetcher writes."""

import json

from prey_sim.data.action_vocabulary import load_action_vocabulary


def test_action_vocabulary_finds_nested_esconv(tmp_path):
    """The fetcher writes raw/esconv/ESConv.json, so the loader must look there."""
    folder = tmp_path / "esconv"
    folder.mkdir()
    dialogues = [
        {
            "dialog": [
                {
                    "speaker": "supporter",
                    "annotation": {"strategy": "Question"},
                    "content": "What happened?",
                }
            ]
        }
    ]
    (folder / "ESConv.json").write_text(json.dumps(dialogues), encoding="utf-8")
    vocabulary = load_action_vocabulary(tmp_path)
    assert not vocabulary.synthetic
    assert vocabulary.counts.get("Question") == 1
