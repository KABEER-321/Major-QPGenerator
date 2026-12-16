# tests/test_generation_performance.py
# Tests for controlled concurrency, 429/503 backoff, candidate-pool reuse,
# partial-failure retry without discarding valid candidates, and performance logging.

import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from langchain_core.documents import Document

from app.config import settings
from app.duplicates import select_version_questions
from app.generator import (
    _generate_section_questions,
    _invoke_llm_with_backoff,
    generate_candidate_pool,
    generate_questions,
)
from app.perf import track_generation_metrics
from app.schemas import Difficulty, ExamType, PaperGenerateRequest, QuestionType


def _ds_passages():
    return [
        Document(
            page_content="Unit-I: Introduction\nTopics: Characteristics, Lack of Global Clock, Independent Failures",
            metadata={"chapter": "Unit-I: Introduction", "source": "DS - Unit-I"},
        ),
        Document(
            page_content="Unit-II: Logical Clocks\nTopics: Lamport Clocks, Vector Clocks, Ricart-Agrawala",
            metadata={"chapter": "Unit-II: Logical Clocks", "source": "DS - Unit-II"},
        ),
        Document(
            page_content="Unit-III: Consensus\nTopics: Paxos, Raft, Two-Phase Commit",
            metadata={"chapter": "Unit-III: Consensus", "source": "DS - Unit-III"},
        ),
    ]


def _make_mcq_dict(idx: int, chapter: str | None = None) -> dict:
    chapters = ["Unit-I: Introduction", "Unit-II: Logical Clocks", "Unit-III: Consensus"]
    ch = chapter or chapters[idx % len(chapters)]
    subjects = [
        "clock drift", "vector timestamp", "Ricart-Agrawala", "Lamport clock",
        "Two-Phase Commit", "Raft leader", "Paxos proposer", "Byzantine fault",
        "Chandy-Lamport", "Bully algorithm", "gossip protocol", "consistent hashing",
        "lease renewal",
    ]
    verbs = [
        "guarantees", "preserves", "enforces", "prevents", "resolves", "coordinates",
        "synchronizes",
    ]
    contexts = [
        "network partitions", "message delays", "node crashes", "concurrent writes",
        "leader elections", "quorum reads", "distributed locks", "state snapshots",
        "atomic commits", "replica divergence", "clock skew",
    ]
    s = subjects[idx % len(subjects)]
    v = verbs[(idx // len(subjects)) % len(verbs)]
    c = contexts[(idx // (len(subjects) * len(verbs)) + idx * 2) % len(contexts)]
    tag = f"v{idx}_{s.replace(' ', '_')}"
    templates = [
        f"Which property of {s} {v} correctness amid {c} for {tag}?",
        f"When {c} occur, why does {s} rely on {tag} to {v} state?",
        f"What happens if {s} fails to {v} invariants during {c} ({tag})?",
        f"Identify the primary reason {s} {v} consistency under {c} in {tag}.",
        f"Under {c}, how can {s} {v} progress without blocking ({tag})?",
    ]
    return {
        "question_text": templates[idx % len(templates)],
        "question_type": "multiple_choice",
        "marks": 1,
        "difficulty": "medium",
        "topic": f"{s}_{idx}",
        "chapter": ch,
        "options": [
            f"{tag} deterministic quorum verification",
            f"{tag} uncoordinated local polling",
            f"{tag} static single-host lock",
            f"{tag} unbounded timeout discard",
        ],
        "correct_option": f"{tag} deterministic quorum verification",
        "answer": f"{tag} deterministic quorum verification",
        "solution": f"{s} {v} safety under {c} via deterministic quorum verification ({tag}).",
    }


def _make_short_dict(idx: int, chapter: str | None = None) -> dict:
    chapters = ["Unit-I: Introduction", "Unit-II: Logical Clocks", "Unit-III: Consensus"]
    ch = chapter or chapters[idx % len(chapters)]
    topics = [
        "vector clocks", "NTP synchronization", "Maekawa quorum", "token ring",
        "Paxos acceptor", "Raft log", "two-phase commit", "snapshot markers",
        "bully election", "gossip dissemination", "vector causality", "checkpointing",
        "lease expiration",
    ]
    actions = [
        "Compare", "Analyze", "Derive", "Evaluate", "Trace", "Contrast", "Illustrate",
    ]
    t = topics[idx % len(topics)]
    a = actions[(idx // len(topics)) % len(actions)]
    short_templates = [
        f"{a} {t} behavior for scenario_s{idx} under {10 + idx * 3} replicas.",
        f"Why does {t} fail in topology_t{idx} when {20 + idx * 5}ms skew occurs?",
        f"Explain the trade-off of {t} for workload_w{idx} across {5 + idx} zones.",
        f"Outline two recovery steps for {t} in cluster_c{idx} with {3 + idx} failures.",
        f"Demonstrate how {t} bounds overhead in benchmark_b{idx} ({100 + idx} ops).",
    ]
    return {
        "question_text": short_templates[idx % len(short_templates)],
        "question_type": "short_answer",
        "marks": 2,
        "difficulty": "medium",
        "topic": f"{t}_{idx}",
        "chapter": ch,
        "answer": f"Case_{idx} uses {t} with {10 + idx * 3} nodes.",
        "solution": f"Step-by-step analysis of {t} for case_{idx} ({20 + idx * 5}ms).",
    }


class TestRateLimitAndConcurrency:
    def test_429_exponential_backoff_retries_and_succeeds(self, monkeypatch):
        monkeypatch.setattr(settings, "GEMINI_RATE_LIMIT_RETRIES", 3)
        monkeypatch.setattr(settings, "GEMINI_BACKOFF_BASE_SECONDS", 0.01)
        monkeypatch.setattr(settings, "GEMINI_BACKOFF_MAX_SECONDS", 0.05)

        attempts = {"n": 0}

        def _invoke(msgs):
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise RuntimeError("429 RESOURCE_EXHAUSTED: Quota exceeded")
            return SimpleNamespace(content="[]")

        llm = SimpleNamespace(invoke=_invoke)
        with track_generation_metrics("test-429") as metrics:
            res = _invoke_llm_with_backoff(llm, [])
        assert res.content == "[]"
        assert attempts["n"] == 3
        assert metrics.rate_limit_errors == 2
        assert metrics.gemini_calls == 1
        assert metrics.retry_calls == 1

    def test_permanent_error_is_not_retried(self, monkeypatch):
        monkeypatch.setattr(settings, "GEMINI_RATE_LIMIT_RETRIES", 4)
        attempts = {"n": 0}

        def _invoke(msgs):
            attempts["n"] += 1
            raise RuntimeError("403 PERMISSION_DENIED: Invalid API key")

        llm = SimpleNamespace(invoke=_invoke)
        with pytest.raises(RuntimeError, match="403 PERMISSION_DENIED"):
            _invoke_llm_with_backoff(llm, [])
        assert attempts["n"] == 1

    def test_controlled_concurrency_respects_limit(self, monkeypatch):
        monkeypatch.setattr(settings, "GEMINI_MAX_CONCURRENCY", 2)
        lock = threading.Lock()
        active = {"cur": 0, "peak": 0, "calls": 0}
        counter = {"idx": 0}

        def _invoke(msgs):
            with lock:
                active["cur"] += 1
                active["calls"] += 1
                if active["cur"] > active["peak"]:
                    active["peak"] = active["cur"]
            time.sleep(0.05)
            with lock:
                active["cur"] -= 1
                start_i = counter["idx"]
                counter["idx"] += 12
            text = str(msgs[-1].content)
            if "Question Type: multiple_choice" in text:
                items = [_make_mcq_dict(start_i + k) for k in range(12)]
            else:
                items = [_make_short_dict(start_i + k) for k in range(12)]
            return SimpleNamespace(content=json.dumps(items))

        req = PaperGenerateRequest(
            subject="Distributed Systems",
            grade="Semester 7",
            custom_grade_label="Semester 7",
            exam_type=ExamType.FINAL,
            num_questions=10,
            total_marks=15,
            question_types=[QuestionType.MULTIPLE_CHOICE, QuestionType.SHORT_ANSWER],
            permitted_units=["Unit-I: Introduction", "Unit-II: Logical Clocks", "Unit-III: Consensus"],
            difficulty=Difficulty.MEDIUM,
        )
        bp = req.get_or_create_blueprint()

        with patch("app.generator.get_llm", return_value=SimpleNamespace(invoke=_invoke)):
            with track_generation_metrics("test-concurrency") as metrics:
                pool, dups, math_rej = generate_candidate_pool(
                    blueprint=bp,
                    passages=_ds_passages(),
                    grade=req.grade,
                    subject=req.subject,
                    topic="Distributed Systems",
                    num_versions=5,
                    exam_type=ExamType.FINAL,
                    permitted_units=req.permitted_units,
                )

        assert active["peak"] <= 2
        assert metrics.gemini_calls == active["calls"]
        assert metrics.candidates_accepted >= len(pool)

        # Verify 5 sets can be built with zero duplicate questions across sets
        versions_qs, _ = select_version_questions(pool, bp, num_versions=5)
        assert len(versions_qs) == 5
        all_texts = [q.question_text for v in versions_qs for q in v]
        assert len(all_texts) == len(set(all_texts))

    def test_partial_failure_retries_only_deficit(self):
        calls = []

        def _invoke(msgs):
            calls.append(str(msgs[-1].content))
            if len(calls) == 1:
                # 1 bad (Unit-I meta reference) + 1 valid
                return SimpleNamespace(content=json.dumps([
                    {
                        **_make_mcq_dict(0),
                        "question_text": "Which concept is covered in Unit-I of the custom syllabus?",
                    },
                    _make_mcq_dict(1),
                ]))
            return SimpleNamespace(content=json.dumps([_make_mcq_dict(2)]))

        req = PaperGenerateRequest(
            subject="Distributed Systems",
            grade="Semester 7",
            custom_grade_label="Semester 7",
            exam_type=ExamType.FINAL,
            num_questions=2,
            total_marks=2,
            question_types=[QuestionType.MULTIPLE_CHOICE],
            permitted_units=["Unit-I: Introduction"],
        )
        sec = req.get_or_create_blueprint().sections[0]
        accepted = _generate_section_questions(
            sec=sec,
            request=req,
            passages=_ds_passages(),
            existing_questions=[],
            source_refs=[],
            llm=SimpleNamespace(invoke=_invoke),
            permitted_units=["Unit-I: Introduction"],
            forbidden_units=[],
        )
        assert len(accepted) == 2
        assert len(calls) == 2
        assert "EXACTLY 1 more" in calls[1]
        assert "v1_" in accepted[0].question_text
        assert "v2_" in accepted[1].question_text

    def test_generate_questions_concurrent_sections(self, monkeypatch):
        monkeypatch.setattr(settings, "GEMINI_MAX_CONCURRENCY", 2)
        counter = {"idx": 0}
        lock = threading.Lock()

        def _invoke(msgs):
            with lock:
                base = counter["idx"]
                counter["idx"] += 10
            txt = str(msgs[-1].content)
            if 'of type "multiple_choice"' in txt:
                return SimpleNamespace(content=json.dumps([_make_mcq_dict(base + i) for i in range(6)]))
            return SimpleNamespace(content=json.dumps([_make_short_dict(base + i) for i in range(6)]))

        req = PaperGenerateRequest(
            subject="Distributed Systems",
            grade="Semester 7",
            custom_grade_label="Semester 7",
            exam_type=ExamType.FINAL,
            num_questions=6,
            total_marks=9,
            question_types=[QuestionType.MULTIPLE_CHOICE, QuestionType.SHORT_ANSWER],
            permitted_units=["Unit-I: Introduction", "Unit-II: Logical Clocks"],
        )
        bp = req.get_or_create_blueprint()
        with patch("app.generator.get_llm", return_value=SimpleNamespace(invoke=_invoke)):
            with track_generation_metrics("test-1paper") as metrics:
                qs = generate_questions(req, _ds_passages(), blueprint=bp, permitted_units=req.permitted_units)
        assert len(qs) == 6
        assert metrics.gemini_calls == 2
