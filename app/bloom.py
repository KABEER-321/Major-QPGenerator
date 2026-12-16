"""Bloom's Taxonomy targets and achieved levels for question papers."""

import re

from app.schemas import BloomLevel, Difficulty, Paper, Question, QuestionType, SectionBlueprint, parse_grade_number


PRESETS: dict[str, dict[BloomLevel, int]] = {
    "foundation": {
        BloomLevel.REMEMBER: 35, BloomLevel.UNDERSTAND: 35, BloomLevel.APPLY: 25, BloomLevel.ANALYZE: 5,
    },
    "balanced": {
        BloomLevel.REMEMBER: 20, BloomLevel.UNDERSTAND: 25, BloomLevel.APPLY: 30,
        BloomLevel.ANALYZE: 15, BloomLevel.EVALUATE: 5, BloomLevel.CREATE: 5,
    },
    "application": {
        BloomLevel.REMEMBER: 10, BloomLevel.UNDERSTAND: 20, BloomLevel.APPLY: 45,
        BloomLevel.ANALYZE: 20, BloomLevel.EVALUATE: 5,
    },
    "higher_order": {
        BloomLevel.REMEMBER: 10, BloomLevel.UNDERSTAND: 15, BloomLevel.APPLY: 30,
        BloomLevel.ANALYZE: 25, BloomLevel.EVALUATE: 10, BloomLevel.CREATE: 10,
    },
}
PRESET_DEFAULT_DIFFICULTY = {
    "foundation": Difficulty.EASY,
    "balanced": Difficulty.MEDIUM,
    "application": Difficulty.MEDIUM,
    "higher_order": Difficulty.HARD,
}

_TYPE_LEVELS = {
    QuestionType.MULTIPLE_CHOICE: (
        BloomLevel.REMEMBER, BloomLevel.UNDERSTAND, BloomLevel.APPLY, BloomLevel.ANALYZE,
    ),
    QuestionType.SHORT_ANSWER: (BloomLevel.UNDERSTAND, BloomLevel.APPLY, BloomLevel.ANALYZE),
    QuestionType.LONG_ANSWER: (BloomLevel.APPLY, BloomLevel.ANALYZE, BloomLevel.EVALUATE, BloomLevel.CREATE),
}
_LEADING_CUES = (
    (BloomLevel.CREATE, re.compile(r"^(?:design|construct|create|frame)\b", re.I)),
    (BloomLevel.EVALUATE, re.compile(r"^(?:justify|judge|which (?:is|would be) better|decide which)\b", re.I)),
    (BloomLevel.ANALYZE, re.compile(r"^(?:compare|distinguish|(?:explain )?why|find the error)\b", re.I)),
    (BloomLevel.REMEMBER, re.compile(r"^(?:define|name|list|state|identify)\b", re.I)),
    (BloomLevel.UNDERSTAND, re.compile(r"^(?:explain|describe|classify|give an example)\b", re.I)),
    (BloomLevel.APPLY, re.compile(r"^(?:calculate|solve|find|how many|use)\b", re.I)),
)
_ANALYZE_CUES = (
    "why", "compare", "difference", "mistake", "error", "wrong", "correct or", "right or",
    "who is correct", "justify", "reason", "explain", "pattern", "relationship", "which is better",
    "which method", "not needed", "extra information", "missing", "true or false",
)
_EVALUATE_CUES = ("justify", "which is better", "judge", "do you agree", "is it correct", "who is right")
_CREATE_CUES = ("design", "construct", "frame", "make up", "write a problem", "write a word problem", "create")


def fold_levels_for_grade(mix: dict[BloomLevel, int], grade: int | str | None) -> dict[BloomLevel, int]:
    """Redistribute advanced levels while preserving the total allocation."""
    folded = dict(mix)
    number = parse_grade_number(str(grade or ""))
    if number is None:
        return folded
    if number <= 2:
        folded[BloomLevel.APPLY] = folded.get(BloomLevel.APPLY, 0) + sum(
            folded.pop(level, 0) for level in (BloomLevel.ANALYZE, BloomLevel.EVALUATE, BloomLevel.CREATE)
        )
    elif number <= 5 and BloomLevel.CREATE in folded:
        folded[BloomLevel.ANALYZE] = folded.get(BloomLevel.ANALYZE, 0) + folded.pop(BloomLevel.CREATE)
    return folded


def allowed_levels_for_type(question_type: QuestionType | str) -> tuple[BloomLevel, ...]:
    return _TYPE_LEVELS.get(question_type, tuple(BloomLevel))


def _largest_remainder(weights: dict[BloomLevel, int], total: int) -> dict[BloomLevel, int]:
    weight_sum = sum(weights.values())
    shares = {level: divmod(weight * total, weight_sum) for level, weight in weights.items()}
    counts = {level: share[0] for level, share in shares.items()}
    remainders = sorted(shares, key=lambda level: shares[level][1], reverse=True)
    for level in remainders[:total - sum(counts.values())]:
        counts[level] += 1
    return counts


def compute_section_mix(
    sections: list[SectionBlueprint], preset: str, grade: int | str | None,
) -> dict[str, dict[BloomLevel, int]]:
    """Allocate the paper target to section slots, then express each section as percentages."""
    if not sections or preset == "off":
        return {}
    mix = fold_levels_for_grade(PRESETS[preset], grade)
    deficits = _largest_remainder(mix, sum(section.num_questions for section in sections))
    result = {}
    for section in sections:
        allowed = tuple(level for level in allowed_levels_for_type(section.question_type) if mix.get(level, 0))
        counts = dict.fromkeys(allowed, 0)
        for _ in range(section.num_questions):
            level = max(allowed, key=lambda candidate: (deficits[candidate], mix[candidate]))
            counts[level] += 1
            deficits[level] -= 1
        result[section.section_id] = _largest_remainder(
            {level: count for level, count in counts.items() if count}, 100,
        )
    return result


def build_bloom_prompt_block(
    section_title: str,
    question_type: QuestionType | None,
    mix_percentages: dict[BloomLevel, int],
    subject: str | None,
) -> str:
    if not mix_percentages:
        return ""

    # Resolve the existing subject classifier only when a Bloom prompt is requested.
    from app.generator import is_math_subject

    target = ", ".join(f"{percentage}% {level.value.title()}" for level, percentage in mix_percentages.items() if percentage)
    question_format = f" ({question_type.value.replace('_', ' ')})" if question_type else ""
    block = (
        f"\n\nBLOOM'S LEVEL TARGET for this section: about {target}. "
        f"Use these approximate targets for {section_title}{question_format}.\n"
        "Level meanings and typical verbs: Remember (define, name, state, list, identify), "
        "Understand (explain, describe, classify, give an example), "
        "Apply (calculate, solve, use, find in a new situation), "
        "Analyze (compare, distinguish, find the error, explain why), "
        "Evaluate (justify, judge, decide which is better and why), "
        "Create (design, construct, frame a problem).\n"
        "Write each question so it genuinely demands its level. In addition to the usual fields, "
        'include "bloom_level": one of remember|understand|apply|analyze|evaluate|create.'
    )
    block += (
        "\nBe strict with levels. A multi-step calculation is APPLY, not Analyze, however many steps or marks it has. "
        "Listing, identifying, or finding something by a standard procedure (factors, HCF, LCM, place value, "
        "subtraction, conversions) is Remember or Apply. ANALYZE requires the student to compare two things, "
        "find and explain an error, decide which information or method is needed (or what is missing or extra), "
        "or explain WHY a step or pattern works. EVALUATE requires judging or justifying a choice or a claim. "
        "CREATE requires making up or designing something new (for example framing a word problem). "
        "Do not label a question Analyze, Evaluate or Create unless it truly demands that."
    )
    if is_math_subject(subject):
        block += (
            "\nIn Mathematics, 'remember' means direct recall of a fact or procedure "
            "(e.g. a multiplication fact, a place value, a number name), NOT a textual definition."
        )
        block += (
            "\nMathematics examples:"
            "\nRemember: What is 7 × 8?"
            "\nUnderstand: Which fraction represents three shaded parts out of four equal parts?"
            "\nApply: A shop sold 47,832 of 92,000 items. How many are left?"
            "\nAnalyze: Rina says 92,000 − 47,832 = 54,168. Find her mistake and correct it."
            "\nEvaluate: Which is a better way to check this subtraction? Justify."
            "\nCreate: Write a word problem for 58,000 − 21,375."
        )
    return block


def normalize_bloom(value: object) -> BloomLevel | None:
    return BloomLevel.normalize(value)


def infer_bloom_from_text(question_text: str, question_type: QuestionType) -> BloomLevel:
    text = question_text.lstrip()
    return next((level for level, pattern in _LEADING_CUES if pattern.search(text)), BloomLevel.APPLY)


def calibrate_bloom(level: BloomLevel, question_text: str, question_type: QuestionType) -> BloomLevel:
    """Downgrade a higher-order level when the question lacks a matching cue."""
    if level not in (BloomLevel.ANALYZE, BloomLevel.EVALUATE, BloomLevel.CREATE):
        return level

    text = question_text.lower()
    if level == BloomLevel.CREATE:
        return level if any(cue in text for cue in _CREATE_CUES) else BloomLevel.APPLY
    if level == BloomLevel.EVALUATE and any(cue in text for cue in _EVALUATE_CUES):
        return level
    return BloomLevel.ANALYZE if any(cue in text for cue in _ANALYZE_CUES) else BloomLevel.APPLY


def difficulty_from_bloom(level: BloomLevel) -> Difficulty:
    if level in (BloomLevel.REMEMBER, BloomLevel.UNDERSTAND):
        return Difficulty.EASY
    if level == BloomLevel.APPLY:
        return Difficulty.MEDIUM
    return Difficulty.HARD


def apply_bloom_to_questions(questions: list[Question]) -> None:
    for question in questions:
        level = normalize_bloom(question.bloom_level) or infer_bloom_from_text(
            question.question_text, question.question_type,
        )
        level = calibrate_bloom(level, question.question_text, question.question_type)
        question.bloom_level = level
        question.difficulty = difficulty_from_bloom(level)


def summarize_distribution(questions: list[Question]) -> dict[str, int]:
    counts = {level.value: 0 for level in BloomLevel}
    for question in questions:
        if question.bloom_level is not None:
            counts[question.bloom_level.value] += 1
    return counts


def apply_bloom_to_paper(paper: Paper, profile: str) -> str | None:
    """Label every question and report substantial deviation from the grade-adjusted target."""
    apply_bloom_to_questions(paper.questions)
    for section in paper.sections:
        apply_bloom_to_questions(section.questions)
    summary = summarize_distribution(paper.questions)
    paper.bloom_profile = profile
    paper.bloom_summary = summary
    total = len(paper.questions)
    target = fold_levels_for_grade(PRESETS[profile], paper.academic_grade or paper.grade)
    if total and any(abs(100 * count / total - target.get(level, 0)) > 25 for level, count in summary.items()):
        achieved = " · ".join(f"{level.title()} {count}" for level, count in summary.items() if count)
        return f"Bloom's mix achieved: {achieved}. Some levels differ from the target by more than 25 percentage points."
    return None
