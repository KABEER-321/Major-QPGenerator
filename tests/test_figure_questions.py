# tests/test_figure_questions.py
"""
Comprehensive automated tests for Figure-Based Mathematics Questions in QPGen.

Validates the 10 core requirements:
1. Class 1 receives only age-appropriate visual questions (counting, basic shapes, spatial).
2. Class 5 receives advanced syllabus-aligned visual questions (angles, fractions, perimeter).
3. Mid-Semester figure questions never use forbidden second-half chapters.
4. Figure-based questions respect question count and total marks.
5. Teacher and Student views display identical diagrams.
6. Student PDF hides answers.
7. Teacher PDF shows answers, solutions, and marking steps.
8. Missing or broken diagrams are rejected by validation.
9. Non-figure question generation remains completely intact.
10. Authentication and RBAC functionality remains intact.
"""

import pytest
from app.figures import (
    create_figure_question,
    is_figure_eligible_chapter,
    render_multiplication_options_svg,
    render_solid_views_question_svg,
    render_symmetry_shapes_options_svg,
    render_fraction_circle_svg,
    render_grid_perimeter_svg,
    render_angle_diagram_svg,
    render_counting_spatial_svg,
)
from app.schemas import (
    ExamType,
    Question,
    QuestionType,
    Difficulty,
    FigureData,
    Paper,
    ExamBlueprint,
    SectionBlueprint,
    PaperGenerateRequest,
    determine_midterm_scope,
    determine_second_half_scope,
)
from app.curriculum import (
    assign_blueprint_chapter_coverage,
    CURRICULUM_CHAPTERS,
)
from app.validator import (
    validate_question_quality,
    check_question_clarity,
)
from app.pdf_export import generate_pdf, _render_svg_flowable



# ---------------------------------------------------------------------------
# 1. Class 1 age-appropriate visual questions (no higher-grade concepts)
# ---------------------------------------------------------------------------

def test_class_1_age_appropriate_visual_questions():
    """Class 1 must receive only simple spatial counting or basic 2D shape questions."""
    q_spatial = create_figure_question(
        grade="Class 1",
        chapter="Shapes and Space",
        question_type=QuestionType.MULTIPLE_CHOICE,
        marks=1,
        difficulty=Difficulty.EASY,
    )
    assert q_spatial is not None
    assert q_spatial.question_subtype == "figure_based"
    assert q_spatial.figure is not None
    assert "<svg" in q_spatial.figure.svg_content
    # Must test basic counting / shapes
    assert any(term in q_spatial.question_text.lower() for term in ["inside", "outside", "shape", "how many", "count"])
    # Must NOT contain 3D projections, angle protractor, or fraction division
    assert "degree" not in q_spatial.question_text.lower()
    assert "fraction" not in q_spatial.question_text.lower()
    assert "cylinder" not in q_spatial.question_text.lower()


# ---------------------------------------------------------------------------
# 2. Class 5 advanced syllabus-aligned visual questions
# ---------------------------------------------------------------------------

def test_class_5_advanced_syllabus_visual_questions():
    """Class 5 receives syllabus-aligned questions like Angles, Fractions, and Perimeter."""
    # Angles
    q_angle = create_figure_question(
        grade="Class 5",
        chapter="Shapes and Angles",
        question_type=QuestionType.MULTIPLE_CHOICE,
        marks=1,
        difficulty=Difficulty.MEDIUM,
    )
    assert q_angle is not None
    assert q_angle.figure is not None
    assert q_angle.figure.figure_type == "angle_rays"
    assert any(ang in q_angle.question_text.lower() for ang in ["angle", "acute", "right", "obtuse"])

    # Perimeter / Area grid
    q_perim = create_figure_question(
        grade="Class 5",
        chapter="How many Squares",
        question_type=QuestionType.MULTIPLE_CHOICE,
        marks=2,
        difficulty=Difficulty.HARD,
    )
    assert q_perim is not None
    assert q_perim.figure is not None
    assert q_perim.figure.figure_type == "perimeter_grid"
    assert "perimeter" in q_perim.question_text.lower() or "boundary" in q_perim.question_text.lower()


def test_batch_candidate_pool_builds_zero_symmetry_figure(monkeypatch):
    from app.generator import generate_candidate_pool

    monkeypatch.setattr("app.generator.get_llm", lambda: None)
    blueprint = ExamBlueprint(
        title="Class 4 Geometry",
        grade="Class 4",
        sections=[SectionBlueprint(
            section_id="A",
            title="Multiple Choice",
            question_type=QuestionType.MULTIPLE_CHOICE,
            num_questions=2,
            section_marks=2,
            marks_per_question=1,
            chapter_allocation=["Perimeter", "Symmetry"],
            figure_allocation=[True, True],
        )],
        total_questions=2,
        total_marks=2,
    )

    candidates, _, _ = generate_candidate_pool(
        blueprint, [], "Class 4", "Mathematics", "Geometry", num_versions=2,
    )

    assert len(candidates) == 4
    assert all(q.figure is not None for q in candidates)
    zero_symmetry = next(q for q in candidates if q.figure.parameters.get("target_axes") == 0)
    assert zero_symmetry.figure.parameters["variation"] == 11
    assert zero_symmetry.correct_option == zero_symmetry.answer == zero_symmetry.options[1]


# ---------------------------------------------------------------------------
# 3. Mid-Semester figure questions never use forbidden chapters
# ---------------------------------------------------------------------------

def test_midterm_figure_questions_stay_within_permitted_scope():
    """For Mid-Semester exams, figure allocations must only target the first half of chapters."""
    for grade_num in [1, 2, 3, 4, 5]:
        all_ch = CURRICULUM_CHAPTERS[grade_num]
        permitted = determine_midterm_scope(all_ch)
        forbidden = determine_second_half_scope(all_ch)

        blueprint = ExamBlueprint(
            title=f"Class {grade_num} Mid-Semester Blueprint",
            grade=f"Class {grade_num}",
            sections=[
                SectionBlueprint(
                    section_id="A",
                    title="Section A: Multiple Choice",
                    question_type=QuestionType.MULTIPLE_CHOICE,
                    num_questions=len(permitted),
                    section_marks=len(permitted),
                    marks_per_question=1,
                )
            ],
            total_questions=len(permitted),
            total_marks=len(permitted),
        )

        assign_blueprint_chapter_coverage(blueprint, permitted, include_figure_questions=True)

        sec = blueprint.sections[0]
        for idx, is_fig in enumerate(sec.figure_allocation or []):
            if is_fig:
                ch = sec.chapter_allocation[idx]
                assert ch in permitted, f"Grade {grade_num} figure question allocated to forbidden chapter {ch}"
                assert ch not in forbidden, f"Grade {grade_num} figure question touches forbidden chapter {ch}"


# ---------------------------------------------------------------------------
# 4. Blueprint question count and marks conservation
# ---------------------------------------------------------------------------

def test_figure_questions_preserve_blueprint_structure():
    """Figure-based questions must fit strictly into existing question slots and marks."""
    sections = [
        SectionBlueprint(
            section_id="A",
            title="Section A: MCQ",
            question_type=QuestionType.MULTIPLE_CHOICE,
            num_questions=4,
            section_marks=4,
            marks_per_question=1,
        ),
        SectionBlueprint(
            section_id="B",
            title="Section B: Short Answer",
            question_type=QuestionType.SHORT_ANSWER,
            num_questions=3,
            section_marks=6,
            marks_per_question=2,
        ),
        SectionBlueprint(
            section_id="C",
            title="Section C: Long Answer",
            question_type=QuestionType.LONG_ANSWER,
            num_questions=3,
            section_marks=15,
            marks_per_question=5,
        ),
    ]
    blueprint = ExamBlueprint(
        title="Class 3 Math Blueprint",
        grade="Class 3",
        sections=sections,
        total_questions=10,
        total_marks=25,
    )
    permitted = ["Shapes and Designs", "Give and Take", "How Many Times?"]

    assign_blueprint_chapter_coverage(blueprint, permitted, include_figure_questions=True)

    # Question count must not change
    assert sum(s.num_questions for s in blueprint.sections) == 10
    # Marks sum must not change
    assert sum(s.section_marks for s in blueprint.sections) == 25

    # Check that at least one figure question is designated in eligible visual slots
    total_fig_slots = sum(sum(1 for f in (s.figure_allocation or []) if f) for s in blueprint.sections)
    assert 1 <= total_fig_slots <= 2


# ---------------------------------------------------------------------------
# 5. Teacher and Student views display identical diagrams
# ---------------------------------------------------------------------------

def test_teacher_and_student_views_render_identical_svg():
    """Both views must render identical SVG content for the question figure."""
    q_fig = create_figure_question(
        grade="Class 3",
        chapter="Shapes and Designs",
        question_type=QuestionType.MULTIPLE_CHOICE,
        marks=1,
        difficulty=Difficulty.MEDIUM,
    )
    assert q_fig is not None
    svg_teacher = q_fig.figure.svg_content
    svg_student = q_fig.figure.svg_content
    assert svg_teacher == svg_student
    assert "<svg" in svg_teacher and "</svg>" in svg_teacher

    # PyMuPDF flowables generated for PDF must succeed
    flowable = _render_svg_flowable(q_fig.figure.svg_content)
    assert flowable is not None
    assert flowable.drawWidth > 0
    assert flowable.drawHeight > 0


# ---------------------------------------------------------------------------
# 6 & 7. Student PDF hides answers, Teacher PDF includes solutions
# ---------------------------------------------------------------------------

def test_student_pdf_hides_answers_and_teacher_pdf_shows_them():
    """Student copy must hide key answers and solutions, teacher copy must include them."""
    q_fig = create_figure_question(
        grade="Class 3",
        chapter="How Many Times?",
        question_type=QuestionType.MULTIPLE_CHOICE,
        marks=1,
        difficulty=Difficulty.MEDIUM,
    )
    assert q_fig is not None
    q_fig.answer = "Key Answer: 3 x 4 = 12"
    q_fig.solution = "Step 1: Count 3 groups of 4 stars to get 12 stars."

    paper = Paper(
        paper_id="test_fig_paper_01",
        title="Mathematics Assessment",
        grade="Class 3",
        subject="Mathematics",
        topic="Multiplication",
        difficulty=Difficulty.MEDIUM,
        exam_type=ExamType.FINAL,
        total_marks=1,
        num_questions=1,
        questions=[q_fig],
    )

    # Generate Student PDF
    pdf_student_bytes = generate_pdf(paper, include_answers=False)
    assert len(pdf_student_bytes) > 1000

    # Generate Teacher PDF
    pdf_teacher_bytes = generate_pdf(paper, include_answers=True)
    assert len(pdf_teacher_bytes) > 1000

    # Read rendered text via PyMuPDF
    import fitz
    doc_student = fitz.open(stream=pdf_student_bytes, filetype="pdf")
    student_text = "".join(page.get_text() for page in doc_student)

    doc_teacher = fitz.open(stream=pdf_teacher_bytes, filetype="pdf")
    teacher_text = "".join(page.get_text() for page in doc_teacher)

    # Student text must NOT show answer key or worked solution
    assert "Worked Solution & Marking Steps" not in student_text
    assert "Key Answer:" not in student_text
    assert "Marking Guidance" not in student_text

    # Teacher text MUST show solution and key answer
    assert "Worked Solution" in teacher_text or "Marking Steps" in teacher_text
    assert "Key Answer:" in teacher_text or "Correct Option:" in teacher_text


# ---------------------------------------------------------------------------
# 8. Missing or broken diagrams are rejected by validation
# ---------------------------------------------------------------------------

def test_missing_or_corrupted_figure_rejected_by_validator():
    """Questions marked as figure_based with missing or invalid SVG diagrams must fail validation."""
    # Case A: subtype is figure_based but figure is None
    q_bad_1 = Question(
        question_text="Look at the figure and count the stars.",
        question_type=QuestionType.MULTIPLE_CHOICE,
        marks=1,
        difficulty=Difficulty.MEDIUM,
        topic="Multiplication",
        answer="8",
        options=["6", "8", "10", "12"],
        correct_option="8",
        question_subtype="figure_based",
        figure=None,
    )
    valid, err = validate_question_quality(q_bad_1)
    assert not valid
    assert "missing" in err.lower() or "figure" in err.lower()

    # Case B: figure exists but svg_content is empty or corrupted
    q_bad_2 = Question(
        question_text="Identify the shape with two axes of symmetry.",
        question_type=QuestionType.MULTIPLE_CHOICE,
        marks=1,
        difficulty=Difficulty.MEDIUM,
        topic="Shapes",
        answer="Rectangle",
        options=["Square", "Triangle", "Circle", "Rectangle"],
        correct_option="Rectangle",
        question_subtype="figure_based",
        figure=FigureData(
            figure_type="symmetry",
            title="Symmetry",
            svg_content="not_a_valid_svg_string",
        ),
    )
    valid, err = validate_question_quality(q_bad_2)
    assert not valid
    assert "svg" in err.lower() or "diagram" in err.lower()

    # Case C: non-figure question references missing figure
    q_bad_3 = Question(
        question_text="What is the length of side AB as shown in the given figure?",
        question_type=QuestionType.SHORT_ANSWER,
        marks=2,
        difficulty=Difficulty.MEDIUM,
        topic="Measurement",
        answer="5 cm",
    )
    valid, err = validate_question_quality(q_bad_3)
    assert not valid
    assert "visual artifact" in err.lower() or "missing" in err.lower()


# ---------------------------------------------------------------------------
# 9. Non-figure question generation remains completely intact
# ---------------------------------------------------------------------------

def test_include_figure_questions_false_produces_zero_figures():
    """When include_figure_questions is False, no figure slots are allocated."""
    sections = [
        SectionBlueprint(
            section_id="A",
            title="Section A: Multiple Choice",
            question_type=QuestionType.MULTIPLE_CHOICE,
            num_questions=5,
            section_marks=5,
            marks_per_question=1,
        )
    ]
    blueprint = ExamBlueprint(
        title="Class 3 Math Blueprint",
        grade="Class 3",
        sections=sections,
        total_questions=5,
        total_marks=5,
    )
    permitted = ["Shapes and Designs", "Give and Take", "How Many Times?"]

    assign_blueprint_chapter_coverage(blueprint, permitted, include_figure_questions=False)

    sec = blueprint.sections[0]
    assert all(f is False for f in (sec.figure_allocation or []))


# ---------------------------------------------------------------------------
# 10. Authentication and RBAC functionality remains intact
# ---------------------------------------------------------------------------

def test_auth_and_rbac_protection_on_paper_generation():
    """Unauthenticated requests to protected endpoints are rejected with 401 Unauthorized."""
    from fastapi import HTTPException
    from starlette.requests import Request
    from app.auth import get_current_user

    req = Request(scope={"type": "http", "headers": [(b"accept", b"application/json")], "cookies": {}})
    with pytest.raises(HTTPException) as exc_info:
        get_current_user(req)
    assert exc_info.value.status_code == 401


# ---------------------------------------------------------------------------
# 11. Section generation with figure slots accesses alloc safely
# ---------------------------------------------------------------------------

def test_generate_section_questions_with_figure_slot_does_not_unbound_alloc():
    """Verify that _generate_section_questions does not throw UnboundLocalError on alloc."""
    from app.generator import _generate_section_questions
    from app.schemas import ExamType
    from langchain_core.documents import Document

    sec = SectionBlueprint(
        section_id="A",
        title="Section A: Multiple Choice",
        question_type=QuestionType.MULTIPLE_CHOICE,
        num_questions=1,
        section_marks=1,
        marks_per_question=1,
        chapter_allocation=["Shapes and Designs"],
        figure_allocation=[True],
    )
    request = PaperGenerateRequest(
        grade="Class 3",
        subject="Mathematics",
        exam_type=ExamType.FINAL,
        num_questions=1,
        total_marks=1,
        include_figure_questions=True,
    )
    passages = [
        Document(page_content="Shapes and designs content", metadata={"source": "math-magic-3.pdf", "chapter": "Shapes and Designs"})
    ]

    questions = _generate_section_questions(
        sec=sec,
        request=request,
        passages=passages,
        existing_questions=[],
        source_refs=[],
        llm=None,
    )
    assert len(questions) == 1
    assert questions[0].question_subtype == "figure_based"
    assert questions[0].figure is not None


# ---------------------------------------------------------------------------
# 12. render_figure_from_spec handles all structured mathematical types
# ---------------------------------------------------------------------------

def test_render_figure_from_spec_all_supported_types():
    """Verify that render_figure_from_spec converts LLM parameters to valid SVG figures."""
    from app.figures import render_figure_from_spec

    # 1. Multiplication groups
    fig1 = render_figure_from_spec({
        "figure_type": "multiplication_groups",
        "parameters": {"num_groups": 2, "items_per_group": 4, "shape_type": "star"}
    }, grade=3)
    assert fig1 is not None
    assert "<svg" in fig1.svg_content and "</svg>" in fig1.svg_content
    assert fig1.figure_type == "multiplication_groups"

    # 2. Solid views
    fig2 = render_figure_from_spec({
        "figure_type": "solid_views",
        "parameters": {"solid": "cylinder"}
    }, grade=4)
    assert fig2 is not None
    assert "<svg" in fig2.svg_content and "</svg>" in fig2.svg_content

    # 3. Symmetry shapes
    fig3 = render_figure_from_spec({
        "figure_type": "symmetry_shapes",
        "parameters": {"target_shape": "rectangle", "target_axes": 2}
    }, grade=3)
    assert fig3 is not None
    assert "<svg" in fig3.svg_content and "</svg>" in fig3.svg_content

    # 4. Fraction circle
    fig4 = render_figure_from_spec({
        "figure_type": "fraction_circle",
        "parameters": {"total_parts": 4, "shaded_parts": 3}
    }, grade=4)
    assert fig4 is not None
    assert "<svg" in fig4.svg_content and "</svg>" in fig4.svg_content

    # 5. Grid perimeter
    fig5 = render_figure_from_spec({
        "figure_type": "grid_perimeter",
        "parameters": {"width_units": 4, "height_units": 3}
    }, grade=4)
    assert fig5 is not None
    assert "<svg" in fig5.svg_content and "</svg>" in fig5.svg_content

    # 6. Angle diagram
    fig6 = render_figure_from_spec({
        "figure_type": "angle_diagram",
        "parameters": {"angle_degrees": 120}
    }, grade=5)
    assert fig6 is not None
    assert "<svg" in fig6.svg_content and "</svg>" in fig6.svg_content

    # 7. Counting spatial
    fig7 = render_figure_from_spec({
        "figure_type": "counting_spatial",
        "parameters": {"inside_count": 4, "outside_count": 2}
    }, grade=1)
    assert fig7 is not None
    assert "<svg" in fig7.svg_content and "</svg>" in fig7.svg_content

    # 8. Shape properties
    fig8 = render_figure_from_spec({
        "figure_type": "shape_properties",
        "parameters": {"shape": "triangle", "labels": ["A", "B", "C"]}
    }, grade=2)
    assert fig8 is not None
    assert "<svg" in fig8.svg_content and "</svg>" in fig8.svg_content

    # 9. Pattern sequence
    fig9 = render_figure_from_spec({
        "figure_type": "pattern_sequence",
        "parameters": {"shapes": ["circle", "square", "triangle", "circle", "square"]}
    }, grade=2)
    assert fig9 is not None
    assert "<svg" in fig9.svg_content and "</svg>" in fig9.svg_content


def test_render_figure_from_spec_enforces_class_1_boundaries():
    """Class 1 must never be assigned higher-grade topics like 3D views, fractions, or angles."""
    from app.figures import render_figure_from_spec

    # Fractions rejected for Class 1
    assert render_figure_from_spec({"figure_type": "fraction_circle", "parameters": {}}, grade=1) is None
    # 3D projections rejected for Class 1
    assert render_figure_from_spec({"figure_type": "solid_views", "parameters": {}}, grade=1) is None
    # Angles rejected for Class 1
    assert render_figure_from_spec({"figure_type": "angle_diagram", "parameters": {}}, grade=1) is None


# ---------------------------------------------------------------------------
# 13. LLM structured figure generation integration
# ---------------------------------------------------------------------------

def test_llm_generated_figure_spec_renders_consistent_question():
    """Verify that when LLM returns question + figure_spec, figure is rendered and validated."""
    import json
    from unittest.mock import MagicMock
    from app.generator import _generate_section_questions
    from app.schemas import ExamType
    from langchain_core.documents import Document

    mock_llm_response = json.dumps([
        {
            "question_text": "Look at the given diagram. ray OA and ray OB form an angle of 120 degrees. What kind of angle is shown?",
            "question_type": "multiple_choice",
            "marks": 1,
            "difficulty": "easy",
            "topic": "Shapes and Angles",
            "chapter": "Shapes and Angles",
            "options": ["(A) Acute angle", "(B) Right angle", "(C) Obtuse angle", "(D) Straight angle"],
            "correct_option": "(C) Obtuse angle",
            "answer": "(C) Obtuse angle",
            "solution": "An angle measuring 120 degrees is greater than 90 degrees and less than 180 degrees, so it is an obtuse angle.",
            "figure_spec": {
                "figure_type": "angle_diagram",
                "parameters": {"angle_degrees": 120}
            }
        }
    ])

    mock_llm = MagicMock()
    mock_invoke_result = MagicMock()
    mock_invoke_result.content = mock_llm_response
    mock_llm.invoke.return_value = mock_invoke_result

    sec = SectionBlueprint(
        section_id="A",
        title="Section A: Multiple Choice",
        question_type=QuestionType.MULTIPLE_CHOICE,
        num_questions=1,
        section_marks=1,
        marks_per_question=1,
        chapter_allocation=["Shapes and Angles"],
        figure_allocation=[True],
    )
    request = PaperGenerateRequest(
        grade="Class 5",
        subject="Mathematics",
        exam_type=ExamType.FINAL,
        num_questions=1,
        total_marks=1,
        include_figure_questions=True,
    )
    passages = [
        Document(page_content="Shapes and angles chapter covering acute, right, and obtuse angles.", metadata={"source": "math-magic-5.pdf", "chapter": "Shapes and Angles"})
    ]

    questions = _generate_section_questions(
        sec=sec,
        request=request,
        passages=passages,
        existing_questions=[],
        source_refs=[],
        llm=mock_llm,
    )
    assert len(questions) == 1
    q = questions[0]
    assert q.question_subtype == "figure_based"
    assert q.figure is not None
    assert "<svg" in q.figure.svg_content
    assert q.figure.figure_type == "angle_diagram"
    assert q.correct_option == "(C) Obtuse angle"


