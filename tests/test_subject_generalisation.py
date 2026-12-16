import json
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from app import main
from app.config import settings
from app.generator import (
    SYSTEM_PROMPT,
    _clean_subject,
    get_subject_override_block,
    get_system_prompt,
    is_math_subject,
)
from app.schemas import MathCheckStatus


@pytest.mark.parametrize(
    ("subject", "expected"),
    [
        ("Mathematics", True),
        ("Maths", True),
        ("math", True),
        (None, True),
        ("", True),
        (" \t ", True),
        ("Science", False),
        ("English Grammar", False),
        ("Social Studies", False),
    ],
)
def test_is_math_subject(subject, expected):
    assert is_math_subject(subject) is expected


def test_system_prompt_preserves_math_and_json_format():
    assert get_system_prompt("Mathematics") is SYSTEM_PROMPT
    science_prompt = get_system_prompt("Science")
    assert "expert Science teacher" in science_prompt
    assert "PURE MATHEMATICS ONLY" not in science_prompt
    assert science_prompt.split("OUTPUT FORMAT:", 1)[1] == SYSTEM_PROMPT.split("OUTPUT FORMAT:", 1)[1]


def test_clean_subject_strips_prompt_markup_and_caps_length():
    assert _clean_subject(" \t{Earth}\n <Science> `Lab` ") == "Earth Science Lab"
    assert _clean_subject("   ") == "General"
    assert _clean_subject("S" * 75) == "S" * 60


def test_override_block_applies_to_non_math():
    assert get_subject_override_block("Mathematics") == ""
    assert "SUBJECT NOTICE: This paper is for Science" in get_subject_override_block("Science")


@pytest.mark.parametrize(
    ("endpoint", "generator_name"),
    [
        ("/papers/generate", "generate_questions"),
        ("/papers/generate-batch", "generate_candidate_pool"),
    ],
)
def test_science_custom_syllabus_generates_without_maths(
    tmp_path, monkeypatch, endpoint, generator_name,
):
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    client = TestClient(main.app)
    plants = "Unit 1: Plants and Leaf Shapes"
    water = "Unit 2: Water"
    passages = [
        Document(page_content="Roots anchor plants. Stems support leaves. Leaves carry out photosynthesis.",
                 metadata={"chapter": plants, "source": plants}),
        Document(page_content="Water vapour condenses into droplets. Ice is solid water.",
                 metadata={"chapter": water, "source": water}),
        Document(page_content="Unselected content about weather maps.",
                 metadata={"chapter": "Unit 3: Weather", "source": "Unit 3: Weather"}),
    ]
    questions = [
        (plants, "Define photosynthesis.", "Plants use sunlight to make their food."),
        (plants, "Explain why roots help a plant stay upright.", "Roots anchor the plant in soil."),
        (plants, "Which part of a plant holds its leaves up?", "Stem"),
        (water, "Explain how water vapour forms droplets on a cold surface.", "It cools and condenses."),
        (water, "Identify the state of water in an ice cube.", "Solid"),
    ]
    model = Mock()
    model.invoke.return_value = AIMessage(content=json.dumps([
        {
            "question_text": text,
            "question_type": "short_answer",
            "marks": 2,
            "difficulty": "medium",
            "topic": chapter,
            "chapter": chapter,
            "answer": answer,
            "solution": answer,
        }
        for chapter, text, answer in questions
    ]))
    monkeypatch.setattr("app.generator.get_llm", lambda: model)
    math_check = Mock(side_effect=AssertionError("Science must not invoke SymPy"))
    monkeypatch.setattr("app.generator.verify_question_math", math_check)

    with patch("app.custom_syllabus.build_faiss_index"):
        created = client.post("/syllabi/custom", data={
            "name": "Plant and Water Science",
            "subject": "Science",
            "grade": "5",
            "text": f"{plants}\n- Parts of a plant\n- Photosynthesis\n{water}\n- States of water\n- Water cycle",
        })
    assert created.status_code == 200, created.text

    payload = {
        "custom_syllabus_id": created.json()["syllabus_id"],
        "selected_chapters": [plants, water],
        "subject": "Mathematics",
        "grade": "5",
        "question_types": ["short_answer"],
        "num_questions": 5,
        "total_marks": 10,
        "num_versions": 1,
        "include_figure_questions": True,
    }
    with (
        patch("app.main.retrieve_relevant_chunks", return_value=passages),
        patch.object(main, generator_name, wraps=getattr(main, generator_name)) as generate,
    ):
        response = client.post(endpoint, json=payload)
    assert response.status_code == 200, response.text
    paper = response.json()
    generation = generate.call_args.kwargs
    if generator_name == "generate_questions":
        assert generation["request"].subject == "Science"
    else:
        assert generation["subject"] == "Science"
        paper = paper["papers"][0]

    assert all(not any(section.figure_allocation or []) for section in generation["blueprint"].sections)
    math_check.assert_not_called()
    assert paper["subject"] == "Science"
    assert paper["num_questions"] == len(paper["questions"]) == 5
    assert paper["total_marks"] == sum(question["marks"] for question in paper["questions"]) == 10
    assert {question["chapter"] for question in paper["questions"]} == {plants, water}
    assert all(question["figure"] is None for question in paper["questions"])
    assert all(question["math_verification"]["status"] == MathCheckStatus.SKIPPED for question in paper["questions"])
    assert model.invoke.called
    for call in model.invoke.call_args_list:
        system, human, *_ = call.args[0]
        assert "expert Science teacher" in system.content
        assert "SUBJECT NOTICE: This paper is for Science" in human.content
        assert "Unselected content" not in human.content
