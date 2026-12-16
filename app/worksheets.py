# app/worksheets.py
# Intelligent Question Allocation & Personalized Worksheet Generation Engine.
# Allocates questions based on student mastery (Weak 50%, Needs Improvement 30%, Average 15%, Strong 5%)
# using the Largest Remainder algorithm. Retrieves syllabus passages via FAISS, generates diverse
# topic-aligned questions via Gemini (with curriculum-aligned synthesis fallback), verifies
# topic/grade alignment, enforces variable marks, and validates the final worksheet before export.

from __future__ import annotations

import json
import logging
import math
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.config import settings
from app.curriculum import get_chapters_for_class, get_curriculum_doc_id
from app.duplicates import (
    _get_fig_key,
    calculate_similarity,
    calculate_template_similarity,
    check_shared_phrase,
    identify_scenario_cluster,
    is_duplicate,
    normalize_question_text,
)
from app.figures import create_figure_question
from app.generator import _extract_text, get_grade_pedagogical_prompt
from app.math_verify import verify_question_math
from app.model import get_llm
from app.performance import PerformanceCategory, StudentPerformanceProfile
from app.retrieval import retrieve_relevant_chunks
from app.schemas import (
    Difficulty,
    MathCheckStatus,
    MathVerificationResult,
    Question,
    QuestionType,
    ValidationStatus,
    parse_grade_number,
)
from app.validator import validate_question_quality

logger = logging.getLogger(__name__)


class WorksheetGenerationError(ValueError):
    """Raised when a valid, diverse, topic-aligned worksheet cannot be generated."""


# ---------------------------------------------------------------------------
# Worksheet Schemas
# ---------------------------------------------------------------------------

class WorksheetQuestionSlot(BaseModel):
    """Specification of an allocated question slot in a personalized worksheet."""
    slot_index: int
    topic: str
    chapter: str
    category: PerformanceCategory
    difficulty: Difficulty
    question_type: QuestionType = QuestionType.SHORT_ANSWER
    question_format: str = "direct"
    marks: int = 2
    is_figure_slot: bool = False
    focus_guidance: str = ""


class WorksheetGenerateRequest(BaseModel):
    """Request to generate a personalized practice worksheet for a student."""
    grade: str = Field(..., description="Target class/grade")
    subject: str = Field(default="Mathematics", description="Subject")
    student_profile: StudentPerformanceProfile = Field(..., description="Student performance profile")
    num_questions: int = Field(default=10, ge=3, le=30, description="Total practice questions (3-30)")
    target_total_marks: Optional[int] = Field(default=None, ge=3, le=150, description="Optional target total marks")
    include_figures: bool = Field(default=True, description="Whether to include visual/geometry figures")
    custom_syllabus_id: Optional[str] = Field(default=None, description="Optional custom syllabus ID")


class PersonalizedWorksheet(BaseModel):
    """An individual, curriculum-grounded practice worksheet customized for a specific student."""
    worksheet_id: str = Field(default_factory=lambda: f"ws_{uuid.uuid4().hex[:10]}")
    student_id: str
    student_name: str
    roll_number: Optional[str] = None
    grade: str
    subject: str = "Mathematics"
    assessment_reference: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    focus_areas: list[str] = Field(default_factory=list, description="Weak / Needs Improvement topics prioritized")
    strengths: list[str] = Field(default_factory=list, description="Strong topics included for reinforcement")
    focus_summary: str = Field(default="", description="Human-readable explanation of personalized topic focus")
    topic_allocation: dict[str, int] = Field(default_factory=dict, description="Question count per topic")
    questions: list[Question] = Field(default_factory=list)
    total_marks: int = Field(default=0)
    is_simulated_basis: bool = Field(default=False, description="Whether generated from demo simulated performance")
    pedagogical_note: str = Field(
        default="Personalized practice worksheet focusing on foundational reinforcement in weak areas and extension in strengths."
    )


# ---------------------------------------------------------------------------
# Intelligent Question Allocation Algorithm (Largest Remainder / Hamilton-Hare)
# ---------------------------------------------------------------------------

CATEGORY_TARGET_WEIGHTS = {
    PerformanceCategory.WEAK: 0.50,               # 50% on weak topics
    PerformanceCategory.NEEDS_IMPROVEMENT: 0.30,  # 30% on topics needing improvement
    PerformanceCategory.AVERAGE: 0.15,            # 15% on average topics
    PerformanceCategory.STRONG: 0.05,             # 5% on strong topics
}

VISUAL_TOPIC_KEYWORDS = (
    "spatial", "solid", "shape", "digit", "count", "addition", "fraction",
    "perimeter", "area", "geometry", "angle", "symmetry", "pattern",
    "clock", "time", "measurement", "money",
)

QUESTION_FORMATS_BY_DIFFICULTY = {
    Difficulty.EASY: ("direct", "mcq_identify", "missing_number", "compare"),
    Difficulty.MEDIUM: ("word_problem", "missing_number", "mcq_identify", "direct"),
    Difficulty.HARD: ("word_problem", "find_error", "compare", "missing_number"),
}


def _compute_slot_marks(
    difficulty: Difficulty,
    question_type: QuestionType,
    question_format: str,
    grade_num: int | None,
) -> int:
    """Assign realistic marks based on complexity, effort, and question format."""
    if question_type == QuestionType.MULTIPLE_CHOICE:
        return 1
    if difficulty == Difficulty.EASY:
        return 1 if question_format in ("direct", "compare") and (grade_num or 5) <= 2 else 2
    if difficulty == Difficulty.MEDIUM:
        return 2
    # HARD reasoning / multi-step problem
    return 2 if (grade_num or 5) <= 1 and question_format in ("compare", "missing_number") else 3


def _reconcile_target_marks(slots: list[WorksheetQuestionSlot], target_total_marks: int) -> None:
    """Adjust slot marks minimally so their sum matches target_total_marks when configured."""
    if not slots or target_total_marks <= 0:
        return
    current = sum(s.marks for s in slots)
    diff = target_total_marks - current
    if diff == 0:
        return

    # Order indices by suitability for mark adjustment
    if diff > 0:
        order = sorted(range(len(slots)), key=lambda i: (slots[i].difficulty != Difficulty.HARD, slots[i].marks))
        for step in range(diff):
            idx = order[step % len(order)]
            slots[idx].marks += 1
    else:
        order = sorted(range(len(slots)), key=lambda i: -slots[i].marks)
        remaining = -diff
        guard = len(slots) * 4
        pos = 0
        while remaining > 0 and guard > 0:
            idx = order[pos % len(order)]
            if slots[idx].marks > 1:
                slots[idx].marks -= 1
                remaining -= 1
            pos += 1
            guard -= 1


def allocate_worksheet_questions(
    profile: StudentPerformanceProfile,
    total_questions: int = 10,
    target_total_marks: Optional[int] = None,
) -> list[WorksheetQuestionSlot]:
    """
    Intelligently distribute `total_questions` across topics based on student performance.
    Uses Largest Remainder allocation so that sum of questions strictly equals `total_questions`.
    """
    grade_num = parse_grade_number(profile.grade)

    if not profile.topic_scores:
        try:
            chapters = get_chapters_for_class(profile.grade)
        except Exception:
            chapters = ["Numbers", "Operations", "Fractions", "Geometry"]
        slots: list[WorksheetQuestionSlot] = []
        for i in range(total_questions):
            ch = chapters[i % len(chapters)]
            fmt = QUESTION_FORMATS_BY_DIFFICULTY[Difficulty.MEDIUM][i % 4]
            qtype = QuestionType.MULTIPLE_CHOICE if fmt == "mcq_identify" else QuestionType.SHORT_ANSWER
            slots.append(WorksheetQuestionSlot(
                slot_index=i + 1,
                topic=ch,
                chapter=ch,
                category=PerformanceCategory.AVERAGE,
                difficulty=Difficulty.MEDIUM,
                question_type=qtype,
                question_format=fmt,
                marks=_compute_slot_marks(Difficulty.MEDIUM, qtype, fmt, grade_num),
                is_figure_slot=any(k in ch.lower() for k in VISUAL_TOPIC_KEYWORDS),
            ))
        if target_total_marks:
            _reconcile_target_marks(slots, target_total_marks)
        return slots

    # 1. Group topics by performance category
    grouped: dict[PerformanceCategory, list[str]] = {
        PerformanceCategory.WEAK: [],
        PerformanceCategory.NEEDS_IMPROVEMENT: [],
        PerformanceCategory.AVERAGE: [],
        PerformanceCategory.STRONG: [],
    }
    for ts in profile.topic_scores:
        grouped[ts.category].append(ts.topic)

    # 2. Effective weights for categories that contain topics
    active_categories = [cat for cat, topics in grouped.items() if len(topics) > 0]
    if not active_categories:
        grouped[PerformanceCategory.AVERAGE] = [ts.topic for ts in profile.topic_scores]
        active_categories = [PerformanceCategory.AVERAGE]

    raw_weight_sum = sum(CATEGORY_TARGET_WEIGHTS[cat] for cat in active_categories)
    effective_weights = {
        cat: (CATEGORY_TARGET_WEIGHTS[cat] / raw_weight_sum)
        for cat in active_categories
    }

    # 3. Category quotas via Largest Remainder
    category_counts: dict[PerformanceCategory, int] = {}
    remainders: list[tuple[float, PerformanceCategory]] = []
    allocated_sum = 0

    for cat in active_categories:
        exact = total_questions * effective_weights[cat]
        base = int(math.floor(exact))
        category_counts[cat] = base
        allocated_sum += base
        remainders.append((exact - base, cat))

    remainders.sort(key=lambda x: x[0], reverse=True)
    for i in range(total_questions - allocated_sum):
        cat = remainders[i % len(remainders)][1]
        category_counts[cat] += 1

    # 4. Distribute within each category across topics, varying formats & marks
    slots = []
    slot_counter = 1
    category_order = [
        PerformanceCategory.WEAK,
        PerformanceCategory.NEEDS_IMPROVEMENT,
        PerformanceCategory.AVERAGE,
        PerformanceCategory.STRONG,
    ]

    for cat in category_order:
        num_for_cat = category_counts.get(cat, 0)
        topics = grouped.get(cat, [])
        if num_for_cat == 0 or not topics:
            continue

        t_base = num_for_cat // len(topics)
        t_rem = num_for_cat % len(topics)

        for t_idx, topic in enumerate(topics):
            count_for_topic = t_base + (1 if t_idx < t_rem else 0)
            norm_t = topic.lower()
            is_visual_topic = any(k in norm_t for k in VISUAL_TOPIC_KEYWORDS)

            for occ in range(count_for_topic):
                if cat == PerformanceCategory.WEAK:
                    diff = Difficulty.EASY
                    guidance = "Foundational practice with clear step-by-step support."
                elif cat == PerformanceCategory.NEEDS_IMPROVEMENT:
                    diff = Difficulty.MEDIUM
                    guidance = "Core concept reinforcement and guided application."
                elif cat == PerformanceCategory.AVERAGE:
                    diff = Difficulty.MEDIUM
                    guidance = "Application and balanced problem solving."
                else:
                    diff = Difficulty.HARD
                    guidance = "Grade-appropriate challenge testing mathematical reasoning."

                formats = QUESTION_FORMATS_BY_DIFFICULTY[diff]
                fmt = formats[occ % len(formats)]
                qtype = QuestionType.MULTIPLE_CHOICE if fmt == "mcq_identify" else QuestionType.SHORT_ANSWER

                # Place at most ~1-2 figure slots per visual topic so formats stay varied
                is_fig = is_visual_topic and (occ == 0 or (occ == 2 and "shape" in norm_t or "solid" in norm_t or "spatial" in norm_t))

                marks = _compute_slot_marks(diff, qtype, fmt, grade_num)

                slots.append(WorksheetQuestionSlot(
                    slot_index=slot_counter,
                    topic=topic,
                    chapter=topic,
                    category=cat,
                    difficulty=diff,
                    question_type=qtype,
                    question_format=fmt,
                    marks=marks,
                    is_figure_slot=is_fig,
                    focus_guidance=guidance,
                ))
                slot_counter += 1

    if target_total_marks:
        _reconcile_target_marks(slots, target_total_marks)

    return slots


# ---------------------------------------------------------------------------
# Personalized Focus Summary
# ---------------------------------------------------------------------------

def build_personalized_focus_summary(profile: StudentPerformanceProfile) -> str:
    """Build an accurate, non-generic explanation of why worksheet topics were selected."""
    weak = [s.topic for s in profile.topic_scores if s.category in (PerformanceCategory.WEAK, PerformanceCategory.NEEDS_IMPROVEMENT)]
    avg = [s.topic for s in profile.topic_scores if s.category == PerformanceCategory.AVERAGE]
    strong = [s.topic for s in profile.topic_scores if s.category == PerformanceCategory.STRONG]

    parts: list[str] = []
    if weak:
        parts.append(f"Priority focus on {', '.join(weak)} (below 60% mastery)")
    if avg:
        parts.append(f"revision in {', '.join(avg[:3])}" if weak else f"Balanced revision across {', '.join(avg)}")
    if strong:
        parts.append(f"extension challenges in {', '.join(strong[:3])}")

    if not parts:
        return "Balanced practice across available curriculum chapters."
    summary = "; ".join(parts)
    return summary[0].upper() + summary[1:] + "."


# ---------------------------------------------------------------------------
# Topic-to-Question Alignment Verification
# ---------------------------------------------------------------------------

_TOPIC_CONCEPT_RULES: list[tuple[tuple[str, ...], tuple[str, ...], str]] = [
    (
        ("spatial",),
        ("inside", "outside", "above", "below", "top", "bottom", "near", "far", "front", "behind", "left", "right", "between", "on", "under", "roll", "slide", "bigger", "smaller", "shape", "circle", "box", "ball"),
        "Spatial Understanding questions must test position, direction, size comparison, or spatial relationships.",
    ),
    (
        ("circle",),
        ("circle", "radius", "diameter", "center", "centre", "chord", "round", "curved", "circumference"),
        "Circles questions must test circle properties such as radius, diameter, center, or chord.",
    ),
    (
        ("solid", "shape", "geometry"),
        ("shape", "side", "corner", "vertex", "vertices", "triangle", "square", "rectangle", "circle", "cube", "cuboid", "sphere", "cylinder", "cone", "roll", "slide", "flat", "curved", "face", "edge", "angle", "symmetry", "perimeter", "polygon", "tangram"),
        "Solids/Shapes questions must test 2D/3D shapes, sides, corners, angles, symmetry, or rolling/sliding properties.",
    ),
    (
        ("zero",),
        ("zero", "0", "nothing", "none", "empty", "left"),
        "Zero questions must test the concept of zero (0).",
    ),
    (
        ("units and tens", "tens and ones", "place value"),
        ("ten", "tens", "unit", "units", "one", "ones", "place", "digit", "expanded", "bundle", "group"),
        "Units and Tens questions must test place value, tens, and ones.",
    ),
    (
        ("fraction",),
        ("fraction", "half", "quarter", "third", "equal part", "shaded", "numerator", "denominator", "/"),
        "Fraction questions must test fractions or equal parts.",
    ),
    (
        ("subtraction", "subtract"),
        ("subtract", "minus", "-", "difference", "left", "remain", "take away", "fewer", "less"),
        "Subtraction questions must test subtraction.",
    ),
    (
        ("addition", "add"),
        ("add", "plus", "+", "sum", "total", "altogether", "in all", "more"),
        "Addition questions must test addition.",
    ),
    (
        ("multiplication", "multiply"),
        ("multiply", "product", "times", "×", "*", "groups of", "each"),
        "Multiplication questions must test multiplication.",
    ),
    (
        ("division", "divide"),
        ("divide", "quotient", "remainder", "÷", "/", "share equally", "equal groups"),
        "Division questions must test division.",
    ),
]


def verify_question_matches_topic(
    question: Question,
    assigned_topic: str,
    grade_num: int | None = None,
) -> tuple[bool, Optional[str]]:
    """Verify that a question genuinely tests its assigned topic and respects grade bounds."""
    topic_l = assigned_topic.lower()
    text_l = question.question_text.lower()
    ans_l = str(question.answer or "").lower()
    combined = f"{text_l} {ans_l}"

    # 1. Check topic-concept alignment rules
    for topic_keys, required_cues, err_msg in _TOPIC_CONCEPT_RULES:
        if any(k in topic_l for k in topic_keys):
            if not any(cue in combined for cue in required_cues):
                return False, err_msg

    # 2. Specific topic numeric-range guards for Class 1
    if grade_num == 1:
        nums = [int(n) for n in re.findall(r"\b\d+\b", question.question_text)]
        if "sum not more than 9" in topic_l:
            if any(n > 9 for n in nums):
                return False, f"Class 1 'Addition (Sum not more than 9)' must use numbers <= 9 (found {nums})."
            if ans_l.strip().isdigit() and int(ans_l.strip()) > 9:
                return False, f"Class 1 'Addition (Sum not more than 9)' sum must be <= 9 (got {ans_l})."
        elif "digits (1-9)" in topic_l or "digits 1-9" in topic_l:
            if any(n > 9 for n in nums):
                return False, f"Class 1 'Digits (1-9)' must use single-digit numbers 1-9 (found {nums})."
        elif "number 10" in topic_l:
            if any(n > 10 for n in nums):
                return False, f"Class 1 'Number 10' must not use numbers above 10 (found {nums})."
        elif "11 to 20" in topic_l:
            if any(n > 20 for n in nums):
                return False, f"Class 1 'Number 11 to 20' must not use numbers above 20 (found {nums})."
        elif any(n > 20 for n in nums):
            return False, f"Class 1 questions must not use numbers above 20 (found {nums})."

        if any(w in text_l for w in ("multiplied by", "multiply", "times", "product of")) or "×" in text_l:
            return False, "Class 1 syllabus does not include multiplication."

    return True, None


# ---------------------------------------------------------------------------
# Topic-Aligned Syllabus Fallback Builder (Used only when LLM unavailable / offline)
# ---------------------------------------------------------------------------

def _make_verified_question(
    *,
    question_text: str,
    question_type: QuestionType,
    marks: int,
    difficulty: Difficulty,
    grade: str,
    subject: str,
    topic: str,
    answer: str,
    solution: str,
    options: list[str] | None = None,
    correct_option: str | None = None,
) -> Question:
    q = Question(
        question_id=uuid.uuid4().hex[:10],
        question_text=question_text,
        question_type=question_type,
        marks=marks,
        difficulty=difficulty,
        grade=grade,
        subject=subject,
        chapter=topic,
        topic=topic,
        options=options,
        correct_option=correct_option,
        answer=answer,
        solution=solution,
        validation_status=ValidationStatus.VALID,
    )
    q.math_verification = verify_question_math(q)
    return q


def _build_topic_aligned_fallback(
    slot: WorksheetQuestionSlot,
    grade: str,
    subject: str,
    grade_num: int | None,
    variant_seed: int,
) -> Question:
    """
    Build a syllabus-grounded, topic-aligned, non-repetitive question for the given slot
    when the LLM is unavailable or did not supply enough distinct candidates.
    """
    topic_l = slot.topic.lower()
    g = grade_num or 5
    fmt = slot.question_format
    s = variant_seed

    # 1. Spatial Understanding (Class 1/2)
    if "spatial" in topic_l:
        scenarios = [
            ("A cat is sitting ON a table and a ball is UNDER the table. Where is the ball?", "Under the table", ["On the table", "Under the table", "Above the fan", "Inside the cup"], "The ball is positioned under the table."),
            ("In a line of children, Riya stands BEFORE Sam and AFTER Tina. Who is at the front of the line?", "Tina", ["Riya", "Sam", "Tina", "None"], "Tina comes first, then Riya, then Sam."),
            ("Look at a mango and a watermelon. Which fruit is BIGGER in size?", "Watermelon", ["Mango", "Watermelon", "Both are same", "Cannot tell"], "A watermelon is larger in size than a mango."),
            ("A bird is flying ABOVE the tree while a rabbit sits BELOW the tree. Which animal is at the TOP?", "Bird", ["Rabbit", "Bird", "Both", "Neither"], "The bird is above the tree, so it is at the top."),
            ("Books are kept INSIDE a school bag and a pencil box is OUTSIDE the bag. What is inside the bag?", "Books", ["Pencil box", "Books", "Desk", "Bottle"], "The books are inside the school bag."),
            ("A house is NEAR the school and a park is FAR from the school. Which place takes less time to walk to?", "House", ["Park", "House", "Both equal", "None"], "The house is near the school, so it is closer."),
        ]
        q_t, ans, opts, sol = scenarios[s % len(scenarios)]
        if slot.question_type != QuestionType.MULTIPLE_CHOICE:
            return _make_verified_question(
                question_text=q_t,
                question_type=QuestionType.SHORT_ANSWER,
                marks=slot.marks,
                difficulty=slot.difficulty,
                grade=grade,
                subject=subject,
                topic=slot.topic,
                answer=ans,
                solution=sol,
            )
        return _make_verified_question(
            question_text=q_t,
            question_type=QuestionType.MULTIPLE_CHOICE,
            marks=slot.marks,
            difficulty=slot.difficulty,
            grade=grade,
            subject=subject,
            topic=slot.topic,
            options=opts,
            correct_option=ans,
            answer=ans,
            solution=sol,
        )

    # 2. Circles (Class 4/5)
    if "circle" in topic_l:
        r = 3 + (s % 8)
        d = r * 2
        circle_items = [
            (f"If the radius of a circle is {r} cm, find its diameter.", f"{d} cm", f"Diameter = 2 × radius = 2 × {r} = {d} cm."),
            (f"A circular wheel has a diameter of {d} cm. What is its radius?", f"{r} cm", f"Radius = diameter ÷ 2 = {d} ÷ 2 = {r} cm."),
            ("What do we call the fixed point inside a circle that is equally distant from every point on its boundary?", "Center", ["Diameter", "Center", "Chord", "Arc"], "The fixed middle point of a circle is its center."),
            ("A line segment joining any two points on the boundary of a circle is called a ___.", "Chord", ["Radius", "Chord", "Center", "Vertex"], "A chord connects two points on a circle."),
            ("Which is the longest chord of a circle?", "Diameter", ["Radius", "Diameter", "Tangent", "Arc"], "The diameter passes through the center and is the longest chord."),
            (f"Fill in the blank: A circle with radius {r + 1} cm has diameter ___ cm.", f"{(r + 1) * 2}", f"2 × {r + 1} = {(r + 1) * 2} cm."),
        ]
        item = circle_items[s % len(circle_items)]
        if len(item) == 4:
            q_t, ans, opts, sol = item
            return _make_verified_question(
                question_text=q_t, question_type=QuestionType.MULTIPLE_CHOICE,
                marks=1, difficulty=slot.difficulty, grade=grade, subject=subject,
                topic=slot.topic, options=opts, correct_option=ans, answer=ans, solution=sol,
            )
        q_t, ans, sol = item
        return _make_verified_question(
            question_text=q_t, question_type=QuestionType.SHORT_ANSWER,
            marks=slot.marks, difficulty=slot.difficulty, grade=grade, subject=subject,
            topic=slot.topic, answer=ans, solution=sol,
        )

    # 3. Solids Around Us / Shapes / Geometry
    if any(k in topic_l for k in ("solid", "shape", "geometry")):
        side_len = 3 + (s % 6)
        rect_l = 4 + (s % 5)
        rect_b = 2 + (s % 3)
        shape_items = [
            ("Which 3D solid looks like a football and rolls easily?", "Sphere", ["Cube", "Sphere", "Cuboid", "Cylinder"], "A football is round like a sphere and rolls smoothly."),
            ("A dice has 6 flat square faces. Identify its 3D solid.", "Cube", ["Sphere", "Cone", "Cube", "Circle"], "A dice is a cube with 6 flat square faces."),
            ("State the number of corners in a triangle.", "3", ["2", "3", "4", "0"], "A triangle has 3 straight sides and 3 corners."),
            ("A wooden box slides on a table instead of rolling because it has ___ faces.", "flat", ["curved", "flat", "round", "zero"], "Objects with flat faces slide rather than roll."),
            ("Name the 2D shape with 4 equal straight sides and 4 corners.", "Square", ["Triangle", "Circle", "Square", "Oval"], "A square has 4 equal sides and 4 corners."),
            ("Count the straight sides of a rectangle.", "4", ["2", "3", "4", "6"], "A rectangle has 4 straight sides (opposite sides equal) and 4 corners."),
            ("An ice-cream cone or party hat resembles which 3D object?", "Cone", ["Cylinder", "Cone", "Cube", "Sphere"], "A party hat tapers to a point from a circular base, which is a cone."),
            ("Does a circle have any sharp corners? Write the corner count.", "0", ["0", "1", "2", "4"], "A circle has a curved boundary and 0 corners."),
            ("A brick or matchbox has 6 rectangular faces. Which solid is it?", "Cuboid", ["Cube", "Cuboid", "Cone", "Sphere"], "A cuboid has 6 rectangular faces."),
            (f"If a square has each side equal to {side_len} cm, find its perimeter.", f"{side_len * 4} cm", f"Perimeter of square = 4 × {side_len} = {side_len * 4} cm."),
            ("A cold-drink can has 2 flat circular ends and 1 curved surface. Name this solid.", "Cylinder", ["Sphere", "Cylinder", "Cube", "Cone"], "A cylinder has 2 flat circular faces and 1 curved surface."),
            ("In a tangram puzzle, how many triangular pieces of different sizes are used?", "5", ["2", "3", "5", "7"], "A standard 7-piece tangram has 5 triangles, 1 square, and 1 parallelogram."),
            ("A bangle or coin has a round edge with no straight sides. Name this 2D figure.", "Circle", ["Square", "Triangle", "Circle", "Rectangle"], "A bangle or coin is circular."),
            ("How many flat faces does a cube have?", "6", ["4", "6", "8", "12"], "A cube has 6 equal square flat faces."),
            ("A sandwich cut diagonally from a square bread forms which 2D figure?", "Triangle", ["Circle", "Triangle", "Cylinder", "Cube"], "Cutting a square diagonally forms two triangles."),
            ("Which polygon has 5 straight sides and 5 vertices?", "Pentagon", ["Triangle", "Square", "Pentagon", "Hexagon"], "A pentagon has 5 sides and 5 vertices."),
            (f"Find the perimeter of a rectangle with length {rect_l} cm and breadth {rect_b} cm.", f"{2 * (rect_l + rect_b)} cm", f"Perimeter = 2 × ({rect_l} + {rect_b}) = {2 * (rect_l + rect_b)} cm."),
            ("Which geometric figure has 6 straight sides and 6 corners?", "Hexagon", ["Pentagon", "Hexagon", "Octagon", "Square"], "A hexagon has 6 sides and 6 corners."),
        ]
        if g >= 3:
            shape_items.extend([
                ("How many vertices does a cuboid have?", "8", ["4", "6", "8", "12"], "A cuboid has 8 vertices, 12 edges, and 6 faces."),
                ("Which capital letter has a vertical line of symmetry: A or F?", "A", ["A", "F", "G", "J"], "The left and right halves of letter A match along a vertical line."),
                ("Compare a cube and a sphere: which one can only roll?", "Sphere", ["Cube", "Sphere", "Both", "Neither"], "A sphere has only a curved surface, so it rolls."),
            ])
        if g >= 4:
            shape_items.extend([
                ("An angle measuring exactly 90 degrees is called a ___.", "Right angle", ["Acute angle", "Right angle", "Obtuse angle", "Straight angle"], "A 90-degree angle is a right angle."),
                ("State the number of symmetry lines in a rectangle.", "2", ["1", "2", "4", "0"], "A rectangle has 2 lines of symmetry: 1 vertical and 1 horizontal."),
            ])
        item = shape_items[s % len(shape_items)]
        if len(item) == 4:
            q_t, ans, opts, sol = item
            is_mcq = slot.question_type == QuestionType.MULTIPLE_CHOICE
            return _make_verified_question(
                question_text=q_t,
                question_type=QuestionType.MULTIPLE_CHOICE if is_mcq else QuestionType.SHORT_ANSWER,
                marks=slot.marks,
                difficulty=slot.difficulty,
                grade=grade,
                subject=subject,
                topic=slot.topic,
                options=opts if is_mcq else None,
                correct_option=ans if is_mcq else None,
                answer=ans,
                solution=sol,
            )
        q_t, ans, sol = item
        return _make_verified_question(
            question_text=q_t,
            question_type=QuestionType.SHORT_ANSWER,
            marks=slot.marks,
            difficulty=slot.difficulty,
            grade=grade,
            subject=subject,
            topic=slot.topic,
            answer=ans,
            solution=sol,
        )

    # 3. Zero
    if "zero" in topic_l:
        n = (s % 7) + 2
        zero_bank = [
            (f"Rohan has {n} balloons and all {n} balloons fly away. How many balloons are left with him?", "0", f"{n} - {n} = 0 balloons left."),
            (f"Fill in the missing number: {n} + ___ = {n}", "0", f"Adding 0 to {n} keeps the value {n}."),
            (f"What is the value of {n} - {n}?", "0", f"Subtracting a number from itself gives 0: {n} - {n} = 0."),
            (f"A basket had {n} apples. Meena ate {n} apples. Write the number of apples left in the basket.", "0", f"{n} - {n} = 0 apples remain."),
            (f"Which of these equals zero (0)?", f"{n} - {n}", [f"{n} + 1", f"{n} - {n}", f"{n} + 0", f"{n} - 1"], f"{n} - {n} = 0."),
        ]
        item = zero_bank[s % len(zero_bank)]
        if len(item) == 4:
            q_t, ans, opts, sol = item
            return _make_verified_question(
                question_text=q_t, question_type=QuestionType.MULTIPLE_CHOICE,
                marks=1, difficulty=slot.difficulty, grade=grade, subject=subject,
                topic=slot.topic, options=opts, correct_option=ans, answer=ans, solution=sol,
            )
        q_t, ans, sol = item
        return _make_verified_question(
            question_text=q_t, question_type=QuestionType.SHORT_ANSWER,
            marks=slot.marks, difficulty=slot.difficulty, grade=grade, subject=subject,
            topic=slot.topic, answer=ans, solution=sol,
        )

    # 4. Units and Tens / Place Value
    if any(k in topic_l for k in ("units and tens", "tens", "place value")):
        ten_val = 1 if g == 1 else ((s % 7) + 2)
        unit_val = (s % 8) + 1
        num = ten_val * 10 + unit_val
        pv_bank = [
            (f"Write how many tens and ones are in the number {num}:", f"{ten_val} ten{'s' if ten_val > 1 else ''} and {unit_val} one{'s' if unit_val > 1 else ''}", f"{num} = {ten_val * 10} + {unit_val}, which is {ten_val} ten(s) and {unit_val} one(s)."),
            (f"Fill in the blank: {ten_val} ten{'s' if ten_val > 1 else ''} + {unit_val} one{'s' if unit_val > 1 else ''} = ___", str(num), f"{ten_val * 10} + {unit_val} = {num}."),
            (f"In the number {num}, what is the digit in the tens place?", str(ten_val), f"In {num}, {ten_val} is in the tens place and {unit_val} is in the units place."),
            (f"Anu has {ten_val} bundle(s) of 10 sticks and {unit_val} loose stick(s). How many sticks does she have in all?", str(num), f"{ten_val} ten(s) + {unit_val} one(s) = {num} sticks."),
        ]
        q_t, ans, sol = pv_bank[s % len(pv_bank)]
        return _make_verified_question(
            question_text=q_t, question_type=QuestionType.SHORT_ANSWER,
            marks=slot.marks, difficulty=slot.difficulty, grade=grade, subject=subject,
            topic=slot.topic, answer=ans, solution=sol,
        )

    # 5. Number 10
    if "number 10" in topic_l:
        a = (s % 8) + 1
        b = 10 - a
        n10_bank = [
            (f"Fill in the missing number to make 10: {a} + ___ = 10", str(b), f"{a} + {b} = 10."),
            (f"What number comes right after 9?", "10", "9 + 1 = 10."),
            (f"There are 10 pencils in a box. {a} pencils are red and the rest are blue. How many blue pencils are there?", str(b), f"10 - {a} = {b} blue pencils."),
            (f"Find the pair of numbers that adds up to 10:", f"{a} + {b}", [f"{a} + {b}", f"{a} + {max(1, b-1)}", f"{a} + {b+2}", "2 + 3"], f"{a} + {b} = 10."),
        ]
        item = n10_bank[s % len(n10_bank)]
        if len(item) == 4:
            q_t, ans, opts, sol = item
            return _make_verified_question(
                question_text=q_t, question_type=QuestionType.MULTIPLE_CHOICE,
                marks=1, difficulty=slot.difficulty, grade=grade, subject=subject,
                topic=slot.topic, options=opts, correct_option=ans, answer=ans, solution=sol,
            )
        q_t, ans, sol = item
        return _make_verified_question(
            question_text=q_t, question_type=QuestionType.SHORT_ANSWER,
            marks=slot.marks, difficulty=slot.difficulty, grade=grade, subject=subject,
            topic=slot.topic, answer=ans, solution=sol,
        )

    # 6. Number 11 to 20
    if "11 to 20" in topic_l:
        n = 11 + (s % 8)
        n20_bank = [
            (f"Write the missing number in the sequence: {n - 1}, ___, {n + 1}", str(n), f"The number between {n - 1} and {n + 1} is {n}."),
            (f"Which number is greater: {n} or {n - 2}?", str(n), f"{n} is greater than {n - 2}."),
            (f"What number comes immediately before {n + 1}?", str(n), f"Counting back 1 from {n + 1} gives {n}."),
            (f"Arrange these numbers from smallest to largest: {n + 2}, {n - 1}, {n}", f"{n - 1}, {n}, {n + 2}", f"In ascending order: {n - 1} < {n} < {n + 2}."),
        ]
        q_t, ans, sol = n20_bank[s % len(n20_bank)]
        return _make_verified_question(
            question_text=q_t, question_type=QuestionType.SHORT_ANSWER,
            marks=slot.marks, difficulty=slot.difficulty, grade=grade, subject=subject,
            topic=slot.topic, answer=ans, solution=sol,
        )

    # 7. Digits (1-9)
    if "digit" in topic_l:
        d = 2 + (s % 6)
        d_bank = [
            (f"Write the missing number: {d - 1}, ___, {d + 1}", str(d), f"Between {d - 1} and {d + 1} is {d}."),
            (f"Which is the smaller number: {d} or {d + 2}?", str(d), f"{d} is smaller than {d + 2}."),
            (f"Write the number that comes right after {d}:", str(d + 1), f"After {d} comes {d + 1}."),
            (f"Count forward from {d - 1} to {d + 2}. Which number is in the second spot?", str(d), f"The sequence is {d - 1}, {d}, {d + 1}, {d + 2}."),
        ]
        q_t, ans, sol = d_bank[s % len(d_bank)]
        return _make_verified_question(
            question_text=q_t, question_type=QuestionType.SHORT_ANSWER,
            marks=slot.marks, difficulty=slot.difficulty, grade=grade, subject=subject,
            topic=slot.topic, answer=ans, solution=sol,
        )

    # 8. Subtraction (Class-bounded)
    if "subtract" in topic_l:
        if g == 1:
            a = 5 + (s % 5)  # 5..9
            b = 1 + (s % 4)  # 1..4
        else:
            a = 24 + (s * 5) % 40
            b = 11 + (s * 3) % 12
        diff = a - b
        sub_bank = [
            (f"Find the difference: {a} - {b}", str(diff), f"{a} - {b} = {diff}."),
            (f"Fill in the missing number: {a} - ___ = {diff}", str(b), f"{a} - {b} = {diff}."),
            (f"There were {a} birds on a tree. {b} birds flew away. How many birds are left?", str(diff), f"{a} - {b} = {diff} birds."),
            (f"Ravi says {a} - {b} = {diff + 1}. Is he correct? Write the correct answer.", str(diff), f"No, {a} - {b} = {diff}."),
        ]
        q_t, ans, sol = sub_bank[s % len(sub_bank)]
        return _make_verified_question(
            question_text=q_t, question_type=QuestionType.SHORT_ANSWER,
            marks=slot.marks, difficulty=slot.difficulty, grade=grade, subject=subject,
            topic=slot.topic, answer=ans, solution=sol,
        )

    # 9. Fractions (Class 3-5)
    if "fraction" in topic_l:
        den = [4, 5, 6, 8, 10][s % 5]
        num1 = 1 + (s % max(2, den - 2))
        num2 = 1
        sum_n = num1 + num2
        diff_n = max(1, (den - 1) - num1)
        group_size = den * (2 + (s % 3))
        frac_of_group = group_size // den
        frac_bank = [
            (f"A chocolate bar has {den} equal pieces. Anu eats {num1} pieces. What fraction of the bar did she eat?", f"{num1}/{den}", f"{num1} out of {den} equal pieces is {num1}/{den}."),
            (f"Find the sum of the like fractions: {num1}/{den} + {num2}/{den}", f"{sum_n}/{den}", f"Add the numerators: {num1} + {num2} = {sum_n}, keeping denominator {den}, giving {sum_n}/{den}."),
            (f"Which fraction is greater: {sum_n}/{den} or {num1}/{den}?", f"{sum_n}/{den}", f"With the same denominator {den}, {sum_n} is greater than {num1}, so {sum_n}/{den} is greater."),
            (f"Subtract the like fractions: {den - 1}/{den} - {num1}/{den}", f"{diff_n}/{den}", f"Subtract numerators: {den - 1} - {num1} = {diff_n}, keeping denominator {den}, giving {diff_n}/{den}."),
            (f"Write an equivalent fraction for {num1}/{den} by multiplying numerator and denominator by 2.", f"{num1 * 2}/{den * 2}", f"Multiplying top and bottom by 2 gives {num1 * 2}/{den * 2}."),
            (f"There are {group_size} marbles in a bag. Find 1/{den} of the marbles.", str(frac_of_group), f"Divide {group_size} by {den} to get {frac_of_group} marbles."),
            (f"Fill in the missing numerator: {num1}/{den} + ___/{den} = {den}/{den}", str(den - num1), f"{den} - {num1} = {den - num1}, so the missing numerator is {den - num1}."),
            (f"A pizza is cut into {den} equal slices. If {num1} slices are left, what fraction of the pizza was eaten?", f"{den - num1}/{den}", f"{den} - {num1} = {den - num1} slices eaten out of {den}, which is {den - num1}/{den}."),
            (f"A ribbon of length 1 metre is cut into {den} equal parts. What fraction represents 2 parts of the ribbon?", f"2/{den}", f"2 out of {den} equal parts is 2/{den}."),
            (f"Which of these fractions is equal to one whole?", f"{den}/{den}", [f"1/{den}", f"{num1}/{den}", f"{den}/{den}", f"{den - 1}/{den}"], f"When numerator equals denominator ({den}/{den}), the fraction equals 1 whole."),
        ]
        item = frac_bank[s % len(frac_bank)]
        if len(item) == 4:
            q_t, ans, opts, sol = item
            return _make_verified_question(
                question_text=q_t, question_type=QuestionType.MULTIPLE_CHOICE,
                marks=1, difficulty=slot.difficulty, grade=grade, subject=subject,
                topic=slot.topic, options=opts, correct_option=ans, answer=ans, solution=sol,
            )
        q_t, ans, sol = item
        return _make_verified_question(
            question_text=q_t, question_type=QuestionType.SHORT_ANSWER,
            marks=slot.marks, difficulty=slot.difficulty, grade=grade, subject=subject,
            topic=slot.topic, answer=ans, solution=sol,
        )

    # 10. Multiplication / Division (Class 2-5)
    if "multipl" in topic_l and g >= 2:
        a = 3 + (s % 6)
        b = 2 + (s % 7)
        prod = a * b
        mul_bank = [
            (f"Find the product of {a} × {b}:", str(prod), f"{a} × {b} = {prod}."),
            (f"A box holds {a} pencils. How many pencils are in {b} such boxes?", str(prod), f"{a} × {b} = {prod} pencils."),
            (f"Fill in the blank: {a} × ___ = {prod}", str(b), f"{a} × {b} = {prod}."),
        ]
        q_t, ans, sol = mul_bank[s % len(mul_bank)]
        return _make_verified_question(
            question_text=q_t, question_type=QuestionType.SHORT_ANSWER,
            marks=slot.marks, difficulty=slot.difficulty, grade=grade, subject=subject,
            topic=slot.topic, answer=ans, solution=sol,
        )

    if "divis" in topic_l and g >= 2:
        b = 2 + (s % 5)
        q_val = 3 + (s % 6)
        a = b * q_val
        div_bank = [
            (f"Divide {a} by {b}:", str(q_val), f"{a} ÷ {b} = {q_val}."),
            (f"{a} sweets are shared equally among {b} children. How many sweets does each child get?", str(q_val), f"{a} ÷ {b} = {q_val} sweets each."),
            (f"Fill in the missing number: {a} ÷ ___ = {q_val}", str(b), f"{a} ÷ {b} = {q_val}."),
        ]
        q_t, ans, sol = div_bank[s % len(div_bank)]
        return _make_verified_question(
            question_text=q_t, question_type=QuestionType.SHORT_ANSWER,
            marks=slot.marks, difficulty=slot.difficulty, grade=grade, subject=subject,
            topic=slot.topic, answer=ans, solution=sol,
        )

    # 11. Data Handling (Class 3-5)
    if "data" in topic_l or "pictograph" in topic_l or "tally" in topic_l:
        a = 4 + (s % 5)
        b = 7 + (s % 6)
        c_v = 3 + (s % 4)
        data_bank = [
            (f"In a class survey, {a} students like apples, {b} like mangoes, and {c_v} like bananas. How many students were surveyed in total?", str(a + b + c_v), f"{a} + {b} + {c_v} = {a + b + c_v} students."),
            (f"A tally chart shows {b} tally marks for Cricket and {a} tally marks for Football. How many more students chose Cricket?", str(b - a), f"{b} - {a} = {b - a} more students."),
            (f"In a pictograph, 1 star represents 2 books. If Riya has {a} stars against her name, how many books did she read?", str(a * 2), f"{a} × 2 = {a * 2} books."),
            (f"A fruit stall sold {b} oranges on Monday and {a} oranges on Tuesday. On which day were more oranges sold?", "Monday", ["Monday", "Tuesday", "Both equal", "None"], f"{b} > {a}, so more oranges were sold on Monday."),
            (f"If 1 tally bundle of 5 lines and {c_v} extra lines are drawn, what frequency does it represent?", str(5 + c_v), f"5 + {c_v} = {5 + c_v}."),
            (f"Look at these daily temperatures: {20 + a}°C, {20 + b}°C, {20 + c_v}°C. Which temperature is the highest?", f"{20 + max(a, b, c_v)}°C", f"Comparing the values gives {20 + max(a, b, c_v)}°C as highest."),
        ]
        item = data_bank[s % len(data_bank)]
        if len(item) == 4:
            q_t, ans, opts, sol = item
            return _make_verified_question(
                question_text=q_t, question_type=QuestionType.MULTIPLE_CHOICE,
                marks=1, difficulty=slot.difficulty, grade=grade, subject=subject,
                topic=slot.topic, options=opts, correct_option=ans, answer=ans, solution=sol,
            )
        q_t, ans, sol = item
        return _make_verified_question(
            question_text=q_t, question_type=QuestionType.SHORT_ANSWER,
            marks=slot.marks, difficulty=slot.difficulty, grade=grade, subject=subject,
            topic=slot.topic, answer=ans, solution=sol,
        )

    # 12. General Numbers (Class 2-5: Numbers / Large Numbers / Number System)
    if "number" in topic_l and "10" not in topic_l and "11 to 20" not in topic_l:
        base = 240 + (s * 37) % 600 if g <= 3 else 1420 + (s * 213) % 7000
        h_dig = (base // 100) % 10
        t_dig = (base // 10) % 10
        u_dig = base % 10
        num_bank = [
            (f"Write the expanded form of {base}.", f"{(base // 100) * 100} + {t_dig * 10} + {u_dig}", f"{base} = {(base // 100) * 100} + {t_dig * 10} + {u_dig}."),
            (f"What is the successor (number right after) of {base}?", str(base + 1), f"{base} + 1 = {base + 1}."),
            (f"Find the predecessor (number just before) of {base + 10}.", str(base + 9), f"{base + 10} - 1 = {base + 9}."),
            (f"Which number is larger: {base + 15} or {base - 5}?", str(base + 15), f"{base + 15} > {base - 5}."),
            (f"In the number {base}, write the place value of the tens digit {t_dig}.", str(t_dig * 10), f"{t_dig} is in the tens place, so its place value is {t_dig * 10}."),
            (f"Arrange in ascending order: {base + 20}, {base - 10}, {base}", f"{base - 10}, {base}, {base + 20}", f"{base - 10} < {base} < {base + 20}."),
            (f"Form the greatest 3-digit number using the digits {max(1, h_dig)}, {max(2, t_dig)}, and {max(3, u_dig)} once each.", "".join(str(x) for x in sorted([max(1, h_dig), max(2, t_dig), max(3, u_dig)], reverse=True)), "Arrange the digits from largest to smallest."),
            (f"Fill in the missing number: {base} = ___ + {t_dig * 10 + u_dig}", str((base // 100) * 100), f"{base} - {t_dig * 10 + u_dig} = {(base // 100) * 100}."),
        ]
        q_t, ans, sol = num_bank[s % len(num_bank)]
        return _make_verified_question(
            question_text=q_t, question_type=QuestionType.SHORT_ANSWER,
            marks=slot.marks, difficulty=slot.difficulty, grade=grade, subject=subject,
            topic=slot.topic, answer=ans, solution=sol,
        )

    # 13. Addition & general grade-bounded math fallback
    if g == 1:
        max_sum = 9 if "sum not more than 9" in topic_l else 18
        a = 2 + (s % (max_sum // 2))
        b = 1 + ((s * 2) % max(2, max_sum - a))
        if a + b > max_sum:
            b = max(1, max_sum - a)
    else:
        a = 12 + (s * 7) % 45
        b = 11 + (s * 5) % 35
    total = a + b

    add_bank = [
        (f"Add: {a} + {b} = ___", str(total), f"{a} + {b} = {total}."),
        (f"Fill in the missing number: {a} + ___ = {total}", str(b), f"{total} - {a} = {b}, so {a} + {b} = {total}."),
        (f"Meena has {a} stickers and gets {b} more stickers. How many stickers does she have altogether?", str(total), f"{a} + {b} = {total} stickers."),
        (f"Which sum equals {total}?", f"{a} + {b}", [f"{a} + {b}", f"{a} + {b + 1}", f"{a + 1} + {b + 1}", f"{max(1, a - 1)} + {b}"], f"{a} + {b} = {total}."),
        (f"A fruit basket holds {a} apples and {b} bananas. Find the total count of fruits.", str(total), f"{a} + {b} = {total} fruits."),
        (f"Kiran says {a} + {b} equals {total + 2}. Find the correct total.", str(total), f"{a} + {b} = {total}, not {total + 2}."),
        (f"Compare: is {a} + {b} equal to {total} or {total + 1}?", str(total), f"{a} + {b} = {total}."),
        (f"In a garden, {a} red flowers and {b} yellow flowers bloomed. Count all the flowers.", str(total), f"{a} + {b} = {total} flowers."),
    ]
    item = add_bank[s % len(add_bank)]
    if len(item) == 4 or fmt == "mcq_identify":
        q_t, ans, opts, sol = add_bank[3]
        return _make_verified_question(
            question_text=q_t, question_type=QuestionType.MULTIPLE_CHOICE,
            marks=1, difficulty=slot.difficulty, grade=grade, subject=subject,
            topic=slot.topic, options=opts, correct_option=ans, answer=ans, solution=sol,
        )
    q_t, ans, sol = item
    return _make_verified_question(
        question_text=q_t, question_type=QuestionType.SHORT_ANSWER,
        marks=slot.marks, difficulty=slot.difficulty, grade=grade, subject=subject,
        topic=slot.topic, answer=ans, solution=sol,
    )


# ---------------------------------------------------------------------------
# LLM Syllabus-Grounded Batch Generation per Topic
# ---------------------------------------------------------------------------

def _generate_topic_questions_via_llm(
    llm,
    grade: str,
    subject: str,
    topic: str,
    slots: list[WorksheetQuestionSlot],
    passages_text: str,
    existing_questions: list[Question],
) -> list[Question]:
    """Generate diverse, syllabus-grounded questions for one topic using Gemini."""
    grade_num = parse_grade_number(grade)
    pedagogical_guidance = get_grade_pedagogical_prompt(grade, QuestionType.SHORT_ANSWER)
    slot_specs = "\n".join(
        f"  - Slot {i+1}: type={s.question_type.value}, difficulty={s.difficulty.value}, "
        f"format={s.question_format}, marks={s.marks}, guidance='{s.focus_guidance}'"
        for i, s in enumerate(slots)
    )
    existing_preview = "\n".join(f"  - {q.question_text[:80]}" for q in existing_questions[-6:])

    class1_guard = ""
    if grade_num == 1:
        class1_guard = (
            "\nCRITICAL CLASS 1 RULES:\n"
            "- NEVER use 3-digit numbers or multiplication.\n"
            "- Keep all numbers <= 20 (and <= 9 for 'Digits (1-9)' or 'Addition (Sum not more than 9)').\n"
            "- For 'Spatial Understanding', ask about position/direction/size (above, below, inside, outside, near, far, bigger, smaller), NOT arithmetic.\n"
            "- For 'Zero', every question must explicitly test the concept of zero (0).\n"
            "- For 'Units and Tens', every question must test tens and ones place value.\n"
        )

    system_msg = (
        "You are an expert primary school mathematics teacher creating a personalized practice worksheet.\n"
        "Every question MUST directly test the assigned topic using age-appropriate language and varied question formats.\n"
        "NEVER repeat the same sentence template across questions."
    )
    human_msg = f"""Generate {len(slots)} genuinely distinct mathematics practice questions for:
- Class / Grade: Class {grade_num or grade}
- Subject: {subject}
- Assigned Topic / Chapter: {topic}

SLOT SPECIFICATIONS:
{slot_specs}
{pedagogical_guidance}
{class1_guard}
FORMAT VARIETY RULES:
- Match each slot's requested format (e.g., direct problem, missing_number like "3 + ___ = 7", mcq_identify with 4 options, compare quantities, simple word_problem, or find_error).
- Every question MUST genuinely test "{topic}". Do NOT output generic addition if the topic is Spatial Understanding, Zero, Solids, Units & Tens, etc.
- Provide exact "answer", step-by-step "solution", "question_type", "difficulty", and "marks". For multiple_choice, include 4 "options" and "correct_option".

SYLLABUS REFERENCE PASSAGES:
{passages_text if passages_text else f"Topic: {topic} (Class {grade_num or grade} Mathematics)"}

{"AVOID REPEATING THESE ALREADY SELECTED QUESTIONS:\n" + existing_preview if existing_preview else ""}

Return ONLY a valid JSON array of {len(slots)} question objects."""

    try:
        response = llm.invoke([SystemMessage(content=system_msg), HumanMessage(content=human_msg)])
        raw = _extract_text(response.content).strip()
        if raw.startswith("```"):
            raw = raw.partition("\n")[2]
        if raw.endswith("```"):
            raw = raw[:-3].strip()
        items = json.loads(raw)
        if not isinstance(items, list):
            return []
    except Exception as exc:
        logger.warning("LLM worksheet generation failed for topic '%s': %s", topic, exc)
        return []

    accepted: list[Question] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        target_slot = slots[min(idx, len(slots) - 1)]
        try:
            item["question_type"] = target_slot.question_type.value
            item["marks"] = target_slot.marks
            item["difficulty"] = target_slot.difficulty.value
            q = Question.model_validate(item)
            q.question_id = uuid.uuid4().hex[:10]
            q.grade = str(grade)
            q.subject = subject
            q.chapter = topic
            q.topic = topic
            q.validation_status = ValidationStatus.VALID
            q.math_verification = verify_question_math(q)

            ok_qual, _ = validate_question_quality(q)
            if not ok_qual:
                continue
            ok_topic, _ = verify_question_matches_topic(q, topic, grade_num)
            if not ok_topic:
                continue
            is_dup, _ = _is_worksheet_question_duplicate(q, existing_questions + accepted)
            if is_dup:
                continue
            accepted.append(q)
        except Exception:
            continue
    return accepted


def _is_worksheet_question_duplicate(
    q: Question,
    existing: list[Question],
) -> tuple[bool, Optional[str]]:
    """
    Detect repeated question templates, identical figures, or near-duplicate text
    within a worksheet without falsely rejecting distinct concepts from the same topic.
    """
    q_text = q.question_text
    norm_q = normalize_question_text(q_text)
    words_q = q_text.split()
    fk_q = _get_fig_key(q)
    sc_q = identify_scenario_cluster(q_text)

    for ex in existing:
        ex_text = ex.question_text
        if q.question_id and ex.question_id and q.question_id == ex.question_id:
            return True, "Identical question_id."
        fk_ex = _get_fig_key(ex)
        if fk_q and fk_ex:
            if fk_q == fk_ex:
                return True, "Identical figure diagram parameters."
            if str(q.answer).strip().lower() != str(ex.answer).strip().lower():
                continue
        if norm_q == normalize_question_text(ex_text):
            return True, f"Exact normalized text match: '{ex_text[:60]}'"
        sim = calculate_similarity(q_text, ex_text)
        if sim >= 0.72:
            return True, f"High textual similarity ({sim:.2f}): '{ex_text[:60]}'"
        if len(words_q) >= 7 and len(ex_text.split()) >= 7:
            templ_sim = calculate_template_similarity(q_text, ex_text)
            if templ_sim >= 0.65:
                return True, f"Repeated problem template ({templ_sim:.2f}): '{ex_text[:60]}'"
        if sc_q and sc_q == identify_scenario_cluster(ex_text):
            return True, f"Repeated problem scenario ('{sc_q}')"
        has_phrase, phrase = check_shared_phrase(q_text, ex_text, min_words=4)
        if has_phrase:
            return True, f"Shared distinctive phrase ('{phrase}')"
    return False, None


# ---------------------------------------------------------------------------
# Pre-PDF Worksheet Validation
# ---------------------------------------------------------------------------

def validate_worksheet(
    worksheet: PersonalizedWorksheet,
    expected_count: Optional[int] = None,
) -> tuple[bool, list[str]]:
    """
    Validate a completed worksheet before saving / PDF export.
    Checks question count, topic alignment, grade appropriateness, duplicate templates,
    marks sum consistency, and figure integrity.
    """
    errors: list[str] = []
    grade_num = parse_grade_number(worksheet.grade)

    if expected_count is not None and len(worksheet.questions) != expected_count:
        errors.append(
            f"Expected {expected_count} questions, but generated {len(worksheet.questions)}."
        )

    computed_marks = sum(q.marks for q in worksheet.questions)
    if worksheet.total_marks != computed_marks:
        errors.append(
            f"Total marks mismatch: worksheet.total_marks={worksheet.total_marks} != sum(marks)={computed_marks}."
        )

    seen: list[Question] = []
    for idx, q in enumerate(worksheet.questions, start=1):
        if q.marks <= 0:
            errors.append(f"Q{idx}: marks must be positive (got {q.marks}).")
        ok_qual, err_qual = validate_question_quality(q)
        if not ok_qual:
            errors.append(f"Q{idx} quality error: {err_qual}")
        ok_topic, err_topic = verify_question_matches_topic(q, q.topic, grade_num)
        if not ok_topic:
            errors.append(f"Q{idx} topic mismatch ({q.topic}): {err_topic}")
        is_dup, dup_reason = _is_worksheet_question_duplicate(q, seen)
        if is_dup:
            errors.append(f"Q{idx} duplicate pattern: {dup_reason}")
        seen.append(q)

    return (len(errors) == 0, errors)


# ---------------------------------------------------------------------------
# Personalized Question Generation Pipeline
# ---------------------------------------------------------------------------

def generate_personalized_worksheet(
    request: WorksheetGenerateRequest,
) -> PersonalizedWorksheet:
    """
    Generate a complete, personalized worksheet grounded in the student's
    performance profile and textbook curriculum.
    """
    prof = request.student_profile
    prof.recompute_summaries()
    grade_num = parse_grade_number(request.grade)
    total_q = request.num_questions

    slots = allocate_worksheet_questions(
        prof,
        total_questions=total_q,
        target_total_marks=request.target_total_marks,
    )

    alloc_summary: dict[str, int] = {}
    for s in slots:
        alloc_summary[s.topic] = alloc_summary.get(s.topic, 0) + 1

    focus_areas = list(prof.areas_for_improvement)
    strengths = list(prof.strengths)
    focus_summary = build_personalized_focus_summary(prof)

    # Resolve curriculum document for FAISS syllabus retrieval
    doc_id = request.custom_syllabus_id
    if not doc_id:
        try:
            doc_id = get_curriculum_doc_id(request.grade)
        except Exception:
            doc_id = None

    llm = None
    try:
        llm = get_llm()
    except Exception:
        llm = None

    # Group non-figure slots by topic for syllabus retrieval + LLM batch generation
    topic_passages: dict[str, str] = {}
    llm_candidates_by_topic: dict[str, list[Question]] = {}
    slots_by_topic: dict[str, list[WorksheetQuestionSlot]] = {}
    for slot in slots:
        slots_by_topic.setdefault(slot.topic, []).append(slot)

    for topic, t_slots in slots_by_topic.items():
        if doc_id:
            try:
                docs = retrieve_relevant_chunks(
                    document_id=doc_id,
                    topic=topic,
                    top_k=4,
                    permitted_units=[topic],
                )
                topic_passages[topic] = "\n---\n".join(d.page_content[:500] for d in docs)
            except Exception:
                topic_passages[topic] = ""
        else:
            topic_passages[topic] = ""

    questions: list[Question] = []
    variant_counter = 0

    if llm is not None:
        for topic, t_slots in slots_by_topic.items():
            non_fig_slots = [s for s in t_slots if not (s.is_figure_slot and request.include_figures)]
            if non_fig_slots:
                llm_candidates_by_topic[topic] = _generate_topic_questions_via_llm(
                    llm=llm,
                    grade=request.grade,
                    subject=request.subject,
                    topic=topic,
                    slots=non_fig_slots,
                    passages_text=topic_passages.get(topic, ""),
                    existing_questions=questions,
                )

    for slot_idx, slot in enumerate(slots):
        q: Question | None = None

        # 1. Visual / Figure-based slot
        if slot.is_figure_slot and request.include_figures:
            for attempt in range(8):
                try:
                    fig_q = create_figure_question(
                        grade=request.grade,
                        chapter=slot.chapter,
                        question_type=slot.question_type,
                        marks=slot.marks,
                        difficulty=slot.difficulty,
                        variation_index=slot_idx + attempt * 3,
                    )
                    if fig_q:
                        fig_q.topic = slot.topic
                        fig_q.chapter = slot.chapter
                        fig_q.question_id = uuid.uuid4().hex[:10]
                        fig_q.difficulty = slot.difficulty
                        fig_q.marks = slot.marks
                        fig_q.question_subtype = "figure_based"
                        ok_qual, _ = validate_question_quality(fig_q)
                        ok_topic, _ = verify_question_matches_topic(fig_q, slot.topic, grade_num)
                        is_dup, _ = _is_worksheet_question_duplicate(fig_q, questions)
                        if ok_qual and ok_topic and not is_dup:
                            q = fig_q
                            break
                except Exception as e:
                    logger.debug("Figure question generation for slot %d skipped: %s", slot.slot_index, e)

        # 2. Consume validated LLM candidate for this topic
        if q is None and llm_candidates_by_topic.get(slot.topic):
            pool = llm_candidates_by_topic[slot.topic]
            while pool:
                cand = pool.pop(0)
                is_dup, _ = _is_worksheet_question_duplicate(cand, questions)
                if not is_dup:
                    cand.marks = slot.marks
                    q = cand
                    break

        # 3. Topic-aligned, grade-bounded fallback
        if q is None:
            for try_offset in range(20):
                cand = _build_topic_aligned_fallback(
                    slot=slot,
                    grade=request.grade,
                    subject=request.subject,
                    grade_num=grade_num,
                    variant_seed=variant_counter + try_offset,
                )
                variant_counter += 1
                ok_qual, _ = validate_question_quality(cand)
                ok_topic, _ = verify_question_matches_topic(cand, slot.topic, grade_num)
                is_dup, _ = _is_worksheet_question_duplicate(cand, questions)
                if ok_qual and ok_topic and not is_dup:
                    q = cand
                    break

        if q is None:
            raise WorksheetGenerationError(
                f"Insufficient unique, topic-aligned questions available for topic '{slot.topic}' (slot {slot.slot_index})."
            )

        questions.append(q)

    total_marks = sum(q.marks for q in questions)

    worksheet = PersonalizedWorksheet(
        worksheet_id=f"ws_{uuid.uuid4().hex[:10]}",
        student_id=prof.student_id,
        student_name=prof.student_name,
        roll_number=prof.roll_number,
        grade=str(request.grade),
        subject=request.subject,
        assessment_reference=prof.assessment_title or prof.assessment_id,
        focus_areas=focus_areas,
        strengths=strengths,
        focus_summary=focus_summary,
        topic_allocation=alloc_summary,
        questions=questions,
        total_marks=total_marks,
        is_simulated_basis=prof.is_simulated,
    )

    is_valid, val_errors = validate_worksheet(worksheet, expected_count=total_q)
    if not is_valid:
        logger.warning("Worksheet validation errors for %s: %s", prof.student_name, val_errors)
        raise WorksheetGenerationError(
            "Generated worksheet failed validation: " + "; ".join(val_errors[:3])
        )

    save_worksheet(worksheet)
    return worksheet


# ---------------------------------------------------------------------------
# Storage & Retrieval
# ---------------------------------------------------------------------------

def save_worksheet(worksheet: PersonalizedWorksheet) -> Path:
    """Save personalized worksheet JSON locally."""
    d = settings.worksheets_dir
    f_path = d / f"{worksheet.worksheet_id}.json"
    with open(f_path, "w", encoding="utf-8") as f:
        f.write(worksheet.model_dump_json(indent=2))
    return f_path


def load_worksheet(worksheet_id: str) -> Optional[PersonalizedWorksheet]:
    """Load a saved worksheet by ID."""
    f_path = settings.worksheets_dir / f"{worksheet_id}.json"
    if not f_path.exists():
        return None
    with open(f_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return PersonalizedWorksheet.model_validate(data)


def list_worksheets(grade: Optional[str] = None) -> list[PersonalizedWorksheet]:
    """List saved personalized worksheets, optionally filtered by grade."""
    worksheets: list[PersonalizedWorksheet] = []
    d = settings.worksheets_dir
    for f in d.glob("*.json"):
        try:
            with open(f, "r", encoding="utf-8") as fp:
                ws = PersonalizedWorksheet.model_validate(json.load(fp))
                if grade is None or ws.grade == str(grade):
                    worksheets.append(ws)
        except Exception as e:
            logger.debug("Skipping unreadable worksheet %s: %s", f.name, e)
    worksheets.sort(key=lambda w: w.created_at, reverse=True)
    return worksheets
