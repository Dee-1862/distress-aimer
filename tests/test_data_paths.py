"""Data loader paths must match what the fetcher writes."""

import json

from prey_sim.data.action_vocabulary import load_action_vocabulary
from prey_sim.data.esconv_profile import esconv_profile
from prey_sim.data.style_examples import load_style_examples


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


def test_esconv_profile_keeps_counts_not_text(tmp_path):
    """The profile summarises seeker turns without writing the text."""
    dialogues = [
        {
            "emotion_type": "anxiety",
            "dialog": [
                {"speaker": "seeker", "content": "I am worried about my exams."},
                {"speaker": "supporter", "content": "That sounds hard."},
                {"speaker": "seeker", "content": "Will it ever get better?"},
            ],
        }
    ]
    path = tmp_path / "ESConv.json"
    path.write_text(json.dumps(dialogues), encoding="utf-8")
    profiles = esconv_profile(path, vad=None, minimum_turns=1)
    profile = profiles["anxiety"]
    assert profile.turns == 2
    assert profile.questions == 0.5
    assert profile.first_person > 0.0
    assert profile.words > 0.0


def test_style_examples_skip_crisis_and_questions(tmp_path):
    """Only short, non-crisis, non-question seeker turns become examples."""
    dialogues = [
        {
            "emotion_type": "anxiety",
            "dialog": [
                {
                    "speaker": "seeker",
                    "content": "I am worried about my exams and cannot sleep.",
                }
            ],
        },
        {
            "emotion_type": "anxiety",
            "dialog": [
                {"speaker": "seeker", "content": "I want to die."},
                {"speaker": "seeker", "content": "Will it ever get better?"},
            ],
        },
        {"emotion_type": "anxiety", "dialog": []},
    ]
    path = tmp_path / "ESConv.json"
    path.write_text(json.dumps(dialogues), encoding="utf-8")
    examples = load_style_examples(path, count=3, minimum_words=3)
    assert examples == ["I am worried about my exams and cannot sleep."]
