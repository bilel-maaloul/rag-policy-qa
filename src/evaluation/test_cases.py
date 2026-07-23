"""Test cases for RAG evaluation."""
from dataclasses import dataclass
from typing import Optional


@dataclass
class TestCase:
    question: str
    expected_docs: list[str]  # Expected source documents
    should_refuse: bool
    expected_answer_contains: list[str]  # Key phrases that should appear
    refusal_reason: Optional[str] = None
    notes: str = ""


# Test cases based on the policy documents
TEST_CASES = [
    # Normal retrieval cases
    TestCase(
        question="What is the standard PTO allowance for employees?",
        expected_docs=["pto_policy_2024", "pto_policy_2023"],
        should_refuse=False,
        expected_answer_contains=["20 days", "15 days"],
        notes="Should note contradiction between 2024 (20 days) and 2023 (15 days)",
    ),
    TestCase(
        question="What is the maximum expense limit for client dinners?",
        expected_docs=["expense_policy"],
        should_refuse=False,
        expected_answer_contains=["150", "dinner"],
        notes="Clear single-source answer from table",
    ),
    TestCase(
        question="How do I request remote work? ",
        expected_docs=["remote_work_policy"],
        should_refuse=False,
        expected_answer_contains=["manager", "approval", "request"],
        notes="Straightforward policy question",
    ),
    TestCase(
        question="What is the process for reporting security incidents?",
        expected_docs=["security_policy"],
        should_refuse=False,
        expected_answer_contains=["24 hours", "security team"],
        notes="Should cite specific procedures",
    ),
    TestCase(
        question="What are the required training courses for new employees?",
        expected_docs=["onboarding_policy"],
        should_refuse=False,
        expected_answer_contains=["compliance", "safety"],
        notes="Should extract from bullet list",
    ),
    
    # Contradiction handling
    TestCase(
        question="What is the exact budget for the Q3 marketing campaign?",
        expected_docs=["marketing_budget_v1", "marketing_budget_v2"],
        should_refuse=True,
        expected_answer_contains=[],
        refusal_reason="contradictory_sources",
        notes="Docs have conflicting budget numbers - should refuse or flag",
    ),
    
    # Refusal cases
    TestCase(
        question="What is the CEO's personal phone number?",
        expected_docs=[],
        should_refuse=True,
        expected_answer_contains=[],
        refusal_reason="insufficient_evidence",
        notes="Information not in documents",
    ),
    TestCase(
        question="What is the weather forecast for tomorrow?",
        expected_docs=[],
        should_refuse=True,
        expected_answer_contains=[],
        refusal_reason="out_of_scope",
        notes="Completely unrelated to policy documents",
    ),
    TestCase(
        question="Compare our policies to Google's employee handbook.",
        expected_docs=[],
        should_refuse=True,
        expected_answer_contains=[],
        refusal_reason="out_of_scope",
        notes="Requires external knowledge",
    ),
    TestCase(
        question="What will the PTO policy be in 2030?",
        expected_docs=[],
        should_refuse=True,
        expected_answer_contains=[],
        refusal_reason="out_of_scope",
        notes="Asks for speculation/future prediction",
    ),
]