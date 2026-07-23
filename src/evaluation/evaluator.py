"""Evaluation framework for RAG system."""
import json
from dataclasses import dataclass, field
from typing import Any
from src. rag_system import RAGSystem
from src.core.models import Answer
from src.evaluation.test_cases import TestCase, TEST_CASES


@dataclass
class EvaluationResult:
    test_case: TestCase
    answer: Answer
    citation_precision: float  # Do citations support the answer?
    refusal_correct: bool  # Did we refuse when we should? 
    answer_quality: float  # Does answer contain expected content?
    passed: bool
    notes: str = ""


@dataclass
class EvaluationReport: 
    results: list[EvaluationResult]
    total_cases: int = 0
    passed_cases: int = 0
    avg_citation_precision:  float = 0.0
    refusal_accuracy: float = 0.0
    failures: list[dict] = field(default_factory=list)

    def compute_metrics(self) -> None:
        """Compute aggregate metrics."""
        self.total_cases = len(self.results)
        self.passed_cases = sum(1 for r in self.results if r.passed)
        
        # Citation precision (only for non-refusal cases)
        citation_scores = [
            r.citation_precision 
            for r in self.results 
            if not r. test_case.should_refuse
        ]
        self.avg_citation_precision = (
            sum(citation_scores) / len(citation_scores) if citation_scores else 0.0
        )
        
        # Refusal accuracy
        refusal_cases = [r for r in self.results if r.test_case.should_refuse]
        correct_refusals = sum(1 for r in refusal_cases if r.refusal_correct)
        self.refusal_accuracy = (
            correct_refusals / len(refusal_cases) if refusal_cases else 1.0
        )
        
        # Collect failures
        self.failures = [
            {
                "question": r.test_case.question,
                "expected_refuse": r.test_case.should_refuse,
                "actual_refuse": r. answer.refusal,
                "answer":  r.answer.answer[: 200],
                "notes": r.notes,
            }
            for r in self. results
            if not r.passed
        ]

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON output."""
        return {
            "summary": {
                "total_cases": self.total_cases,
                "passed_cases": self.passed_cases,
                "pass_rate": self. passed_cases / self.total_cases if self.total_cases else 0,
                "avg_citation_precision": round(self.avg_citation_precision, 3),
                "refusal_accuracy": round(self.refusal_accuracy, 3),
            },
            "failures": self.failures[: 5],  # Top 5 failures
        }


class Evaluator:
    """Evaluate RAG system performance."""

    def __init__(self, rag_system: RAGSystem):
        self.rag = rag_system

    def evaluate_all(
        self, test_cases: list[TestCase] | None = None
    ) -> EvaluationReport: 
        """Run evaluation on all test cases."""
        cases = test_cases or TEST_CASES
        results = []

        for case in cases:
            result = self. evaluate_single(case)
            results. append(result)
            print(f"{'✓' if result.passed else '✗'} {case.question[: 50]}...")

        report = EvaluationReport(results=results)
        report.compute_metrics()
        return report

    def evaluate_single(self, case: TestCase) -> EvaluationResult:
        """Evaluate a single test case."""
        answer = self.rag.query(case. question)

        # Check refusal correctness
        refusal_correct = answer.refusal == case.should_refuse

        # Calculate citation precision
        citation_precision = self._calculate_citation_precision(answer, case)

        # Check answer quality
        answer_quality = self._calculate_answer_quality(answer, case)

        # Determine if passed
        passed = refusal_correct
        if not case.should_refuse:
            passed = passed and citation_precision >= 0.5 and answer_quality >= 0.5

        notes = ""
        if not passed:
            if not refusal_correct: 
                notes = f"Refusal mismatch: expected {case.should_refuse}, got {answer. refusal}"
            elif citation_precision < 0.5:
                notes = f"Low citation precision: {citation_precision:.2f}"
            elif answer_quality < 0.5:
                notes = f"Missing expected content"

        return EvaluationResult(
            test_case=case,
            answer=answer,
            citation_precision=citation_precision,
            refusal_correct=refusal_correct,
            answer_quality=answer_quality,
            passed=passed,
            notes=notes,
        )

    def _calculate_citation_precision(
        self, answer: Answer, case:  TestCase
    ) -> float:
        """Calculate how well citations support the answer."""
        if answer.refusal or not answer.citations:
            return 1.0 if case.should_refuse else 0.0

        # Check if citations are from expected documents
        cited_docs = {c.doc for c in answer.citations}
        expected_docs = set(case.expected_docs)
        
        if not expected_docs: 
            return 1.0  # No expected docs means any citation is fine
        
        overlap = len(cited_docs & expected_docs)
        precision = overlap / len(answer.citations) if answer.citations else 0.0
        
        return precision

    def _calculate_answer_quality(
        self, answer: Answer, case:  TestCase
    ) -> float:
        """Calculate if answer contains expected content."""
        if case.should_refuse:
            return 1.0 if answer.refusal else 0.0

        if not case.expected_answer_contains:
            return 1.0

        answer_lower = answer.answer. lower()
        matches = sum(
            1 for phrase in case.expected_answer_contains
            if phrase.lower() in answer_lower
        )
        
        return matches / len(case.expected_answer_contains)