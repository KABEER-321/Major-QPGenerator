import json
from math import comb
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from app import main
from app.combinations import build_number_variants, select_combination_papers, validate_papers_distinct
from app.config import settings
from app.duplicates import CandidatePoolShortageError
from app.schemas import (
    BatchPaperGenerateRequest,
    Difficulty,
    ExamBlueprint,
    MathCheckStatus,
    MathVerificationResult,
    Question,
    QuestionType,
    SectionBlueprint,
)


def _question(first, second, question_type=QuestionType.SHORT_ANSWER, marks=2):
    answer = first + second
    text = f"Calculate {first} + {second}."
    if question_type == QuestionType.LONG_ANSWER:
        text += " Explain how regrouping gives the answer and how you can check your result."
    question = {
        "question_id": f"q{first}-{second}",
        "question_text": text,
        "question_type": question_type,
        "marks": marks,
        "difficulty": Difficulty.MEDIUM,
        "topic": "Addition",
        "chapter": "Addition",
        "answer": str(answer),
        "solution": f"{first} + {second} = {answer}.",
    }
    if question_type == QuestionType.MULTIPLE_CHOICE:
        question["options"] = [str(answer - 2), str(answer), str(answer + 2), str(answer + 5)]
        question["correct_option"] = str(answer)
    return Question(**question)


def _blueprint(*specs):
    return ExamBlueprint(
        title="Classroom mathematics",
        sections=[
            SectionBlueprint(
                section_id=chr(ord("A") + index),
                title=f"Section {index + 1}",
                question_type=question_type,
                num_questions=count,
                marks_per_question=marks,
                section_marks=count * marks,
            )
            for index, (question_type, count, marks) in enumerate(specs)
        ],
        total_questions=sum(count for _, count, _ in specs),
        total_marks=sum(count * marks for _, count, marks in specs),
    )


@pytest.fixture
def classroom_pool():
    return [
        _question(11 + 4 * index, 12 + 4 * index, question_type, marks)
        for count, offset, question_type, marks in (
            (12, 0, QuestionType.MULTIPLE_CHOICE, 1),
            (8, 12, QuestionType.SHORT_ANSWER, 2),
            (8, 20, QuestionType.LONG_ANSWER, 5),
        )
        for index in range(offset, offset + count)
    ]


@pytest.fixture
def classroom_blueprint():
    return _blueprint(
        (QuestionType.MULTIPLE_CHOICE, 5, 1),
        (QuestionType.SHORT_ANSWER, 3, 2),
        (QuestionType.LONG_ANSWER, 3, 5),
    )


def _signatures(papers):
    return [tuple(question.question_id for question in paper) for paper in papers]


def test_classroom_combinations_preserve_blueprint_order_and_options(classroom_pool, classroom_blueprint):
    model = Mock()
    papers, sections, stats = select_combination_papers(
        classroom_pool, classroom_blueprint, 30, llm=model, seed=42,
    )
    assert len(papers) == len(set(_signatures(papers))) == 30
    assert stats["combination_papers"] == 30
    assert stats["variant_papers"] == 0
    assert stats["max_possible_combinations"] == comb(12, 5) * comb(8, 3) ** 2
    assert 0 < stats["avg_overlap_ratio"] <= stats["max_overlap_ratio"] < 1
    assert not stats["warnings"]
    model.invoke.assert_not_called()

    positions = {q.question_id: index for index, q in enumerate(classroom_pool)}
    for paper, paper_sections in zip(papers, sections):
        assert len(paper) == len({q.question_id for q in paper}) == 11
        assert sum(q.marks for q in paper) == 26
        assert [s.section_id for s in paper_sections] == ["A", "B", "C"]
        assert [s.num_questions for s in paper_sections] == [5, 3, 3]
        for section in paper_sections:
            section_positions = [positions[q.question_id] for q in section.questions]
            assert section_positions == sorted(section_positions)
        for question in paper_sections[0].questions:
            assert question.options == classroom_pool[positions[question.question_id]].options


def test_seed_is_repeatable(classroom_pool, classroom_blueprint):
    def selection(seed):
        papers, _, _ = select_combination_papers(classroom_pool, classroom_blueprint, 15, seed=seed)
        return _signatures(papers)

    assert selection(19) == selection(19)
    assert selection(19) != selection(27)


def _variant_data(first, second, answer=None):
    answer = first + second if answer is None else answer
    return {
        "question_text": f"Calculate {first} + {second}.",
        "answer": str(answer),
        "solution": f"{first} + {second} = {answer}.",
    }


def test_math_variants_are_used_only_after_original_combinations():
    pool = [_question(first, first + 1) for first in (1, 2, 3)]
    blueprint = _blueprint((QuestionType.SHORT_ANSWER, 1, 2))
    model = Mock()
    groups = [[(4, 5), (5, 6), (6, 7)], [(7, 8), (8, 9), (1, 4)], [(2, 5), (1, 6), (4, 7)]]
    response = [
        {"source_id": question.question_id, "variants": [_variant_data(*pair) for pair in pairs]}
        for question, pairs in zip(pool, groups)
    ]
    model.invoke.return_value = AIMessage(content=json.dumps(response))

    papers, _, stats = select_combination_papers(pool, blueprint, 10, "Mathematics", model, seed=8)
    assert len(papers) == len({paper[0].question_text for paper in papers}) == 10
    assert {paper[0].question_id for paper in papers[:3]} == {q.question_id for q in pool}
    assert stats["combination_papers"] == 3
    assert stats["variant_papers"] == 7
    for paper in papers[3:]:
        question = paper[0]
        assert question.marks == 2 and question.question_type == QuestionType.SHORT_ANSWER
        assert question.chapter == "Addition" and question.difficulty == Difficulty.MEDIUM
        assert question.math_verification.status == MathCheckStatus.VERIFIED
    model.invoke.assert_called_once()


@pytest.mark.parametrize("failure", ["bad_json", "same_numbers_and_discrepancy"])
def test_invalid_variants_return_a_short_batch(failure):
    question = _question(1, 2)
    model = Mock()
    reply = "bad JSON" if failure == "bad_json" else json.dumps([{
        "source_id": question.question_id,
        "variants": [_variant_data(1, 2), _variant_data(5, 6, answer=27)],
    }])
    model.invoke.return_value = AIMessage(content=reply)
    papers, _, stats = select_combination_papers(
        [question], _blueprint((QuestionType.SHORT_ANSWER, 1, 2)), 5, llm=model,
    )
    assert _signatures(papers) == [(question.question_id,)]
    assert stats["variant_papers"] == 0
    assert stats["warnings"] == [
        "Only 1 unique papers could be generated for 5 students; widen the syllabus selection or add chapters.",
    ]
    assert model.invoke.call_count == (2 if failure == "bad_json" else 1)


def test_variant_keeps_correct_mcq_option_position():
    question = _question(2, 3, QuestionType.MULTIPLE_CHOICE)
    data = _variant_data(4, 7)
    data.update(options=["9", "11", "13", "16"], correct_option="11")
    rearranged = {**data, "options": ["11", "9", "13", "16"]}
    model = Mock()
    model.invoke.return_value = AIMessage(content=json.dumps([{
        "source_id": question.question_id,
        "variants": [rearranged, data],
    }]))
    variants = build_number_variants([question], "Mathematics", model)
    assert len(variants[question.question_id]) == 1
    assert variants[question.question_id][0].options == data["options"]


def test_non_math_stops_when_original_combinations_run_out():
    pool = [_question(1, 2), _question(2, 3)]
    model = Mock()
    papers, _, stats = select_combination_papers(
        pool, _blueprint((QuestionType.SHORT_ANSWER, 1, 2)), 5, "Science", model, seed=5,
    )
    assert len(papers) == 2
    assert stats["warnings"] and stats["variant_papers"] == 0
    model.invoke.assert_not_called()


def test_shortage_excludes_figures_discrepancies_and_unverified_numerical_fallback():
    pool = [
        _question(1, 2),
        _question(2, 3).model_copy(update={"question_subtype": "figure_based"}),
        _question(3, 4).model_copy(update={
            "math_verification": MathVerificationResult(status=MathCheckStatus.DISCREPANCY),
        }),
        _question(4, 5).model_copy(update={"question_subtype": "numerical_variation"}),
    ]
    with pytest.raises(CandidatePoolShortageError) as error:
        select_combination_papers(pool, _blueprint((QuestionType.SHORT_ANSWER, 2, 2)), 3)
    assert (error.value.section_id, error.value.needed, error.value.available) == ("A", 2, 1)


def test_shared_question_type_is_split_and_each_paper_owns_its_questions():
    pool = [_question(i, i + 1, QuestionType.MULTIPLE_CHOICE, 1) for i in range(1, 7)]
    original = [q.model_dump() for q in pool]
    blueprint = _blueprint((QuestionType.MULTIPLE_CHOICE, 1, 1), (QuestionType.MULTIPLE_CHOICE, 2, 3))
    papers, _, stats = select_combination_papers(pool, blueprint, 10, "Science", seed=3)
    assert stats["max_possible_combinations"] == 12
    assert len(papers) == 10
    assert all(p[0].question_id in {q.question_id for q in pool[:2]} for p in papers)
    assert all({q.question_id for q in p[1:]} <= {q.question_id for q in pool[2:]} for p in papers)
    assert all([q.marks for q in paper] == [1, 3, 3] for paper in papers)
    copies = [q for paper in papers for q in paper if q.question_id == papers[0][0].question_id]
    assert len(copies) > 1
    copies[0].options.append("changed")
    assert "changed" not in copies[1].options
    assert [q.model_dump() for q in pool] == original


def test_paper_validation_allows_sharing_but_rejects_identical_normalized_text():
    questions = [_question(i, i + 1) for i in (1, 2, 3)]
    first, shared, other = questions
    paper1 = SimpleNamespace(questions=[first, shared], student_name="First", set_label=None)
    paper2 = SimpleNamespace(questions=[other, shared], student_name="Second", set_label=None)
    assert validate_papers_distinct([paper1, paper2]) == (True, [])
    paper2.questions[0] = first.model_copy(update={
        "question_id": "another-id", "question_text": first.question_text.upper(),
    })
    distinct, violations = validate_papers_distinct([paper1, paper2])
    assert not distinct and len(violations) == 1


def test_batch_mode_and_roster_limits():
    base = {"grade": "5", "num_questions": 5, "total_marks": 10}
    assert BatchPaperGenerateRequest(**base).unique_paper_mode == "disjoint"
    assert BatchPaperGenerateRequest(**base, unique_paper_mode="combination", num_versions=50).num_versions == 50
    with pytest.raises(ValidationError, match="cannot exceed 10"):
        BatchPaperGenerateRequest(**base, num_versions=11)
    with pytest.raises(ValidationError, match="cannot exceed 50 names"):
        BatchPaperGenerateRequest(**base, unique_paper_mode="combination", students=[
            {"student_name": f"Student {index}"} for index in range(51)
        ])
    with pytest.raises(ValidationError, match="unique_paper_mode"):
        BatchPaperGenerateRequest(**base, unique_paper_mode="shuffle")


def test_batch_api_combination_is_opt_in(tmp_path, monkeypatch, classroom_pool, classroom_blueprint):
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    client = TestClient(main.app)

    def resolve(request, teacher):
        request.permitted_units = ["Addition"]
        return None, [], []

    names = [f"Demo student {index}" for index in range(1, 31)]
    payload = {
        "grade": "5",
        "document_id": "test-doc",
        "blueprint": classroom_blueprint.model_dump(mode="json"),
        "num_versions": 30,
        "students": [{"student_name": name} for name in names],
        "include_figure_questions": True,
    }
    with (
        patch("app.main.resolve_curriculum_and_passages", side_effect=resolve),
        patch("app.main.generate_candidate_pool", return_value=(classroom_pool, 0, 0)) as generate,
        patch("app.main.get_llm", side_effect=AssertionError("This pool needs no number variants")),
    ):
        response = client.post("/papers/generate-batch", json={**payload, "unique_paper_mode": "combination"})
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["num_versions_generated"] == 30
        assert [p["student_name"] for p in data["papers"]] == names
        assert len({
            tuple(q["question_id"] for q in paper["questions"]) for paper in data["papers"]
        }) == 30
        assert data["validation_summary"]["is_unique"]
        assert '"variant_papers": 0' in data["validation_summary"]["details"]
        assert all(not any(s["figure_allocation"]) for s in data["blueprint"]["sections"])
        assert generate.call_args.kwargs["num_versions"] == 3

        implicit = client.post("/papers/generate-batch", json=payload)
        explicit = client.post("/papers/generate-batch", json={**payload, "unique_paper_mode": "disjoint"})
        assert implicit.status_code == explicit.status_code == 422
        assert implicit.json() == explicit.json()
        assert generate.call_args.kwargs["num_versions"] == 30
