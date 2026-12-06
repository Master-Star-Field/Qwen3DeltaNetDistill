import random

import pytest

pytest.importorskip("torch")

from occ.evaluation.text_retrieval import hotpot_examples, squad_examples  # noqa: E402


def test_squad_grounding_uses_answer_offsets():
    text = "Earth has one moon. Mars has more than one moon."
    data = {
        "data": [
            {
                "paragraphs": [
                    {
                        "context": text,
                        "qas": [
                            {
                                "question": "What does Mars have?",
                                "answers": [
                                    {"text": "moon", "answer_start": text.rindex("moon")},
                                ],
                            },
                        ],
                    }
                ]
            }
        ]
    }
    [(sentences, _, positions)] = squad_examples(data, random.Random(17), 1)
    assert len(sentences) == 2
    assert positions == [1]


def test_hotpot_support_is_title_and_local_sentence_index():
    data = [
        {
            "context": [
                ["Article A", ["Fact A0.", "Fact A1."]],
                ["Article B", ["Fact B0.", "Fact B1."]],
            ],
            "supporting_facts": [["Article A", 1], ["Article B", 1]],
            "question": "What links them?",
        }
    ]
    [(sentences, _, positions)] = hotpot_examples(data, random.Random(17), 1)
    assert positions == [1, 3]
    assert [sentences[i] for i in positions] == ["Article A: Fact A1.", "Article B: Fact B1."]
