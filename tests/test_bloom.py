import json
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from app import main
from app.bloom import (
    PRESETS,
    allowed_levels_for_type,
    apply_bloom_to_questions,
    build_bloom_prompt_block,
    calibrate_bloom,
    compute_section_mix,
    difficulty_from_bloom,
    fold_levels_for_grade,
    infer_bloom_from_text,
    normalize_bloom,
    summarize_distribution,
)
from app.config import settings
from app.generator import _build_human_prompt, generate_candidate_pool
from app.paper import load_paper
from app.schemas import (
    BatchPaperGenerateRequest,
    BloomLevel,
    Difficulty,
    PaperGenerateRequest,
    Question,
    QuestionType,
    SectionBlueprint,
)


def _question(text="Calculate 12 + 4.", **fields):
    return Question(**{
        "question_text": text,
        "question_type": "short_answer",
        "difficulty": "medium",
        "marks": 2,
        "chapter": "Arithmetic",
        "topic": "Arithmetic",
        "answer": "16",
        "solution": "12 + 4 = 16.",
        **fields,
    })


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, None), ("  AnALYZe  ", BloomLevel.ANALYZE), ("synthesis", None), (42, None)],
)
def test_question_tolerates_missing_or_invalid_bloom_level(value, expected):
    question = _question(bloom_level=value)
    assert question.bloom_level == normalize_bloom(value) == expected
    assert ("bloom_level" in question.model_dump()) is (expected is not None)


@pytest.mark.parametrize(
    ("grade", "counts"),
    [
        ("Class 1", [20, 25, 55, 0, 0, 0]),
        ("Class 3", [20, 25, 30, 20, 5, 0]),
        ("5", [20, 25, 30, 20, 5, 0]),
        ("Grade 8", [20, 25, 30, 15, 5, 5]),
        ("Foundation year", [20, 25, 30, 15, 5, 5]),
    ],
)
def test_fold_levels_for_grade(grade, counts):
    balanced = PRESETS["balanced"]
    folded = fold_levels_for_grade(balanced, grade)
    assert [folded.get(level, 0) for level in BloomLevel] == counts
    assert sum(folded.values()) == 100
    assert balanced[BloomLevel.CREATE] == 5


def _section(section_id, kind, count):
    return SectionBlueprint(
        section_id=section_id, title=f"Section {section_id}", question_type=kind,
        num_questions=count, marks_per_question=2, section_marks=count * 2,
    )


def test_section_targets_total_100_and_respect_question_type():
    assert all(sum(mix.values()) == 100 for mix in PRESETS.values())
    sections = [
        _section("A", QuestionType.MULTIPLE_CHOICE, 10),
        _section("B", QuestionType.SHORT_ANSWER, 8),
        _section("C", QuestionType.LONG_ANSWER, 2),
    ]
    mixes = compute_section_mix(sections, "balanced", "Class 8")
    assert all(sum(mix.values()) == 100 for mix in mixes.values())
    assert set(mixes["A"]).isdisjoint({BloomLevel.EVALUATE, BloomLevel.CREATE})
    assert BloomLevel.REMEMBER not in mixes["C"]
    assert set(allowed_levels_for_type("other")) == set(BloomLevel)
    for level, target in PRESETS["balanced"].items():
        whole_paper_pct = sum(
            mixes[section.section_id].get(level, 0) * section.num_questions for section in sections
        ) / 20
        assert abs(whole_paper_pct - target) <= 12
    young_mixes = compute_section_mix(sections, "higher_order", "Class 2")
    assert all(
        set(mix) <= {BloomLevel.REMEMBER, BloomLevel.UNDERSTAND, BloomLevel.APPLY}
        for mix in young_mixes.values()
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Name the parts of a plant.", BloomLevel.REMEMBER),
        ("List the first three multiples of 4.", BloomLevel.REMEMBER),
        ("Describe how a seed germinates.", BloomLevel.UNDERSTAND),
        ("Classify these numbers as even or odd.", BloomLevel.UNDERSTAND),
        ("Calculate the total cost of three pencils.", BloomLevel.APPLY),
        ("How many marbles are left?", BloomLevel.APPLY),
        ("Compare the states of water in the two containers.", BloomLevel.ANALYZE),
        ("Find the error in the student's calculation.", BloomLevel.ANALYZE),
        ("Explain why ice floats.", BloomLevel.ANALYZE),
        ("Justify which recycling method is better.", BloomLevel.EVALUATE),
        ("Design an experiment to compare plant growth.", BloomLevel.CREATE),
        ("The lengths are given in centimetres.", BloomLevel.APPLY),
    ],
)
def test_infer_bloom_from_leading_action(text, expected):
    assert infer_bloom_from_text(text, QuestionType.SHORT_ANSWER) == expected


def test_bloom_difficulty_mapping_and_application_preserve_supplied_level():
    assert [difficulty_from_bloom(level) for level in BloomLevel] == [
        Difficulty.EASY, Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD, Difficulty.HARD, Difficulty.HARD,
    ]
    tagged = _question("Calculate 12 + 4.", bloom_level="remember")
    inferred = _question("Compare the two solutions.")
    apply_bloom_to_questions([tagged, inferred])
    assert (tagged.bloom_level, tagged.difficulty) == (BloomLevel.REMEMBER, Difficulty.EASY)
    assert (inferred.bloom_level, inferred.difficulty) == (BloomLevel.ANALYZE, Difficulty.HARD)
    assert summarize_distribution([tagged, inferred]) == {
        "remember": 1, "understand": 0, "apply": 0, "analyze": 1, "evaluate": 0, "create": 0,
    }


@pytest.mark.parametrize(
    ("text", "tag", "level", "difficulty"),
    [
        pytest.param(
            "A printing press had a target to print 92,000 storybooks for schools across the state.\n"
            "(a) During the first month, the press printed 47,832 books. Calculate how many books are left "
            "to be printed to reach the target. [3 Marks]\n"
            "(b) During the second month, they printed another 25,419 books. Calculate the final remaining "
            "number of books yet to be printed. [2 Marks]",
            "analyze", BloomLevel.APPLY, Difficulty.MEDIUM, id="Q9-printing-press",
        ),
        pytest.param(
            "Consider the numbers 24 and 36.\n"
            "(a) List all the individual factors of 24 and all the individual factors of 36. [2 Marks]\n"
            "(b) Identify all the common factors shared by both 24 and 36. [2 Marks]\n"
            "(c) State the highest common factor (HCF) from the common factors identified in part (b). [1 Mark]",
            "analyze", BloomLevel.APPLY, Difficulty.MEDIUM, id="Q10-factors-hcf",
        ),
        (
            "Rina says 92,000 − 47,832 = 54,168. Find her mistake and explain why it is wrong.",
            "analyze", BloomLevel.ANALYZE, Difficulty.HARD,
        ),
        (
            "Is Arun right that 12 is the HCF of 24 and 36? Justify.",
            "evaluate", BloomLevel.EVALUATE, Difficulty.HARD,
        ),
        (
            "Compare how the two pupils found the factors of 36.",
            "evaluate", BloomLevel.ANALYZE, Difficulty.HARD,
        ),
        (
            "List the factors of 36.",
            "evaluate", BloomLevel.APPLY, Difficulty.MEDIUM,
        ),
        (
            "Write a word problem for 58,000 − 21,375.",
            "create", BloomLevel.CREATE, Difficulty.HARD,
        ),
        (
            "Solve 58,000 − 21,375.",
            "create", BloomLevel.APPLY, Difficulty.MEDIUM,
        ),
    ],
)
def test_calibration_downgrades_routine_work_without_losing_higher_order_tasks(text, tag, level, difficulty):
    question = _question(text, question_type="long_answer", marks=5, bloom_level=tag, difficulty="hard")
    apply_bloom_to_questions([question])
    assert (question.bloom_level, question.difficulty) == (level, difficulty)


def test_calibration_keeps_lower_levels_and_never_upgrades():
    question_type = QuestionType.SHORT_ANSWER
    levels = list(BloomLevel)
    texts = ["Solve 58,000 − 21,375.", "Compare the methods, justify a choice and design a new one."]
    for text in texts:
        for level in levels:
            calibrated = calibrate_bloom(level, text, question_type)
            assert levels.index(calibrated) <= levels.index(level)
            if level in (BloomLevel.REMEMBER, BloomLevel.UNDERSTAND, BloomLevel.APPLY):
                assert calibrated == level


def test_calibration_also_runs_after_inferring_a_level():
    question = _question("Decide which of these numbers is the highest common factor.")
    assert infer_bloom_from_text(question.question_text, question.question_type) == BloomLevel.EVALUATE
    apply_bloom_to_questions([question])
    assert (question.bloom_level, question.difficulty) == (BloomLevel.APPLY, Difficulty.MEDIUM)


def test_prompt_keeps_off_identical_and_adds_only_subject_appropriate_guidance():
    payload = {"grade": "5", "num_questions": 5, "total_marks": 10}
    passages = [Document(page_content="Arithmetic source.")]
    implicit = _build_human_prompt(PaperGenerateRequest(**payload), passages)
    explicit = _build_human_prompt(PaperGenerateRequest(**payload, bloom_profile="off"), passages)
    enabled = _build_human_prompt(PaperGenerateRequest(**payload, bloom_profile="balanced"), passages)
    assert implicit == explicit
    assert enabled.startswith(implicit)
    assert "BLOOM'S LEVEL TARGET" not in implicit
    assert "BLOOM'S LEVEL TARGET" in enabled and "NOT a textual definition" in enabled
    assert build_bloom_prompt_block("A", QuestionType.SHORT_ANSWER, {}, "Maths") == ""
    science = _build_human_prompt(
        PaperGenerateRequest(**payload, bloom_profile="balanced", subject="Science"), passages,
    )
    assert "BLOOM'S LEVEL TARGET" in science and "NOT a textual definition" not in science
    for prompt in (enabled, science):
        assert "A multi-step calculation is APPLY, not Analyze" in prompt
    assert "Mathematics examples:" in enabled and "Mathematics examples:" not in science
    for level in BloomLevel:
        assert f"\n{level.value.title()}:" in enabled
    for request_type in (PaperGenerateRequest, BatchPaperGenerateRequest):
        with pytest.raises(ValidationError, match="bloom_profile"):
            request_type(**payload, bloom_profile="custom")


def _resolve(request, teacher):
    request.permitted_units = ["Arithmetic"]
    request.topic = "Arithmetic"
    return None, [Document(page_content="Addition, subtraction, and multiplication.",
                           metadata={"chapter": "Arithmetic", "source": "Arithmetic"})], []


def _mock_questions():
    return [
        _question("Calculate 24 + 31.", answer="55", solution="24 + 31 = 55.").model_dump(mode="json"),
        _question("Find the value of 9 × 4.", answer="36", solution="9 * 4 = 36.").model_dump(mode="json"),
        _question("How many marbles remain after giving away 5 from a bag of 18?",
                  answer="13", solution="18 - 5 = 13.").model_dump(mode="json"),
    ]


def test_single_api_tags_questions_and_preserves_off_response(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    client = TestClient(main.app)
    model = Mock()
    original = _mock_questions()
    tagged = [
        {**original[0], "bloom_level": "  APPLY  "},
        {**original[1], "bloom_level": "invalid"},
        original[2],
    ]
    model.invoke.side_effect = [AIMessage(content=json.dumps(tagged)), AIMessage(content=json.dumps(original))]
    payload = {
        "grade": "5", "num_questions": 3, "total_marks": 6, "difficulty": "hard",
        "question_types": ["short_answer"], "include_figure_questions": False,
    }
    with patch("app.main.resolve_curriculum_and_passages", side_effect=_resolve), patch("app.generator.get_llm", return_value=model):
        enabled = client.post("/papers/generate", json={**payload, "bloom_profile": "balanced"})
        disabled = client.post("/papers/generate", json=payload)

    assert enabled.status_code == 200, enabled.text
    assert disabled.status_code == 200, disabled.text
    paper = enabled.json()
    assert paper["bloom_profile"] == "balanced"
    assert paper["difficulty"] == "hard"
    assert paper["bloom_summary"]["apply"] == sum(paper["bloom_summary"].values()) == 3
    assert paper["warnings"][0].startswith("Bloom's mix achieved:")
    for question in paper["questions"] + paper["sections"][0]["questions"]:
        assert question["bloom_level"] == "apply" and question["difficulty"] == "medium"
    assert load_paper(paper["paper_id"]).bloom_summary == paper["bloom_summary"]
    legacy = disabled.json()
    assert "bloom_profile" not in legacy and "bloom_summary" not in legacy and "warnings" not in legacy
    assert all("bloom_level" not in q for q in legacy["questions"])
    prompts = [call.args[0][1].content for call in model.invoke.call_args_list]
    assert prompts[0].startswith(prompts[1])
    assert "BLOOM'S LEVEL TARGET" in prompts[0] and "BLOOM'S LEVEL TARGET" not in prompts[1]


def test_candidate_pool_prompts_for_bloom_levels():
    request = BatchPaperGenerateRequest(
        grade="5", num_questions=2, total_marks=4, question_types=["short_answer"], bloom_profile="balanced",
    )
    model = Mock()
    model.invoke.return_value = AIMessage(content=json.dumps(_mock_questions()))
    with patch("app.generator.get_llm", return_value=model):
        generate_candidate_pool(
            request.get_or_create_blueprint(), [], "5", "Maths", "Arithmetic", bloom_profile=request.bloom_profile,
        )
    model.invoke.assert_called_once()
    human = model.invoke.call_args.args[0][1].content
    assert "BLOOM'S LEVEL TARGET" in human and "NOT a textual definition" in human


def test_combination_batch_keeps_distinct_papers_with_bloom(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    client = TestClient(main.app)
    pool = [
        _question(f"Calculate {n} + {n + 7}.", answer=str(2 * n + 7), solution=f"{n} + {n + 7} = {2*n + 7}.")
        for n in range(11, 19)
    ]
    payload = {
        "grade": "5", "num_questions": 2, "total_marks": 4,
        "question_types": ["short_answer"], "num_versions": 6, "unique_paper_mode": "combination",
        "bloom_profile": "balanced",
    }
    with (
        patch("app.main.resolve_curriculum_and_passages", side_effect=_resolve),
        patch("app.main.generate_candidate_pool", return_value=(pool, 0, 0)) as generate,
    ):
        response = client.post("/papers/generate-batch", json=payload)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["num_versions_generated"] == 6
    assert result["validation_summary"]["is_unique"]
    assert len({tuple(q["question_id"] for q in paper["questions"]) for paper in result["papers"]}) == 6
    for paper in result["papers"]:
        assert paper["bloom_profile"] == "balanced"
        assert sum(paper["bloom_summary"].values()) == 2
        assert all(q["bloom_level"] == "apply" for q in paper["questions"])
    assert len(result["warnings"]) == 1 and result["warnings"][0].startswith("Bloom's mix achieved:")
    assert generate.call_args.kwargs["bloom_profile"] == "balanced"


def test_load_old_saved_paper_without_bloom_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    old = {
        "paper_id": "pre-bloom", "title": "Arithmetic Practice", "grade": "5",
        "subject": "Mathematics", "topic": "Arithmetic", "difficulty": "medium",
        "num_questions": 1, "total_marks": 2, "questions": [_question().model_dump(mode="json")],
    }
    path = settings.papers_dir / "pre-bloom.json"
    path.write_text(json.dumps(old), encoding="utf-8")
    paper = load_paper("pre-bloom")
    assert paper.bloom_profile is None and paper.bloom_summary is None
    assert paper.questions[0].bloom_level is None
    assert "bloom_summary" not in paper.model_dump()
