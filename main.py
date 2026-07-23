#!/usr/bin/env python3
"""Main entry point for the Policy QA RAG system."""
import argparse
import json
import sys
from pathlib import Path

from src.rag_system import RAGSystem
from src.core.config import load_config
from src.evaluation.evaluator import Evaluator
from src.evaluation.test_cases import TEST_CASES


def run_interactive(rag:  RAGSystem) -> None:
    """Run interactive Q&A session."""
    print("\n" + "=" * 60)
    print("Policy QA System - Interactive Mode")
    print("Type 'quit' to exit, 'eval' to run evaluation")
    print("=" * 60 + "\n")

    while True: 
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() == "quit":
            print("Goodbye!")
            break
        if question.lower() == "eval":
            run_evaluation(rag)
            continue

        # Get answer
        answer = rag.query(question)
        
        # Pretty print result
        print("\n" + "-" * 40)
        print(f"Answer: {answer. answer}")
        print(f"\nConfidence: {answer. confidence:.2f}")
        print(f"Refusal: {answer.refusal}")
        if answer.refusal_reason:
            print(f"Reason: {answer.refusal_reason}")
        
        if answer.citations:
            print("\nCitations:")
            for i, cite in enumerate(answer.citations, 1):
                quote_display = f'"{cite. quote[: 100]}..."' if len(cite.quote) > 100 else f'"{cite. quote}"'
                print(f"  [{i}] {cite. doc} (chunk {cite.chunk_id})")
                print(f"      {quote_display}")
        
        print(f"\nLatency: {answer.latency_ms:.0f}ms")
        print("-" * 40)
        
        # Also show JSON output
        print("\nJSON Output:")
        print(json.dumps(answer. to_dict(), indent=2))


def run_evaluation(rag: RAGSystem) -> None:
    """Run full evaluation suite."""
    print("\n" + "=" * 60)
    print("Running Evaluation Suite...")
    print("=" * 60 + "\n")

    evaluator = Evaluator(rag)
    report = evaluator.evaluate_all()

    # Print results
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"\nTotal Cases: {report.total_cases}")
    print(f"Passed: {report.passed_cases}/{report.total_cases}")
    
    pass_rate = report. passed_cases / report.total_cases if report.total_cases > 0 else 0
    print(f"Pass Rate: {pass_rate * 100:.1f}%")
    
    citation_pct = report.avg_citation_precision * 100
    refusal_pct = report.refusal_accuracy * 100
    print(f"\nCitation Precision: {citation_pct:.2f}%")
    print(f"Refusal Accuracy: {refusal_pct:.2f}%")

     
    

    if report.failures:
        print(f"\n{'=' * 60}")
        print(f"FAILURE ANALYSIS ({len(report.failures)} failures)")
        print("=" * 60)
        for i, failure in enumerate(report.failures[: 3], 1):
            print(f"\n--- Failure {i} ---")
            print(f"Question: {failure['question']}")
            print(f"Expected Refuse: {failure['expected_refuse']}")
            print(f"Actual Refuse: {failure['actual_refuse']}")
            print(f"Notes: {failure['notes']}")
            answer_preview = failure['answer'][: 150] + "..." if len(failure['answer']) > 150 else failure['answer']
            print(f"Answer:  {answer_preview}")

    # Save report
    report_path = Path("eval_results/report.json")
    report_path.parent.mkdir(exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report.to_dict(), f, indent=2)
    print(f"\n{'=' * 60}")
    print(f"Full report saved to: {report_path}")
    
    # Print improvement suggestions
    print("\n" + "=" * 60)
    print("SUGGESTED IMPROVEMENTS")
    print("=" * 60)
    print("""
Based on the evaluation results, here are recommended improvements:

1. Lower Similarity Threshold
   Current threshold may be too strict, causing valid matches to be rejected. 
   → Try lowering similarity_threshold from 0.3 to 0.2 in config. 

2. Chunk Boundary Issues
   Some context may be split across chunks, losing important information.
   → Increase chunk_overlap from 50 to 100 characters. 

3. Confidence Threshold Tuning
   The confidence_threshold (0.6) may be too high for some valid answers.
   → Consider lowering to 0.4 for better recall.

4. Query Rewriting
   Enable query rewriting for failed retrievals to improve recall.
   → Already implemented, ensure it's being used on low-score results.

5. Citation Verification
   Add post-processing to verify quoted text exists in source documents.
   → Implement exact string matching for citation validation.
""")


def main():
    parser = argparse. ArgumentParser(description="Policy QA RAG System")
    parser.add_argument(
        "--mode",
        choices=["interactive", "evaluate", "query"],
        default="interactive",
        help="Operation mode",
    )
    parser.add_argument(
        "--question",
        type=str,
        help="Single question to answer (for query mode)",
    )
    parser.add_argument(
        "--docs-path",
        type=str,
        default="docs",
        help="Path to documents directory",
    )
    args = parser.parse_args()

    # Load config
    config = load_config()
    config.docs_path = args.docs_path

    # Validate API key
    if not config. openai_api_key: 
        print("Error:  OPENAI_API_KEY not set in config. py")
        sys.exit(1)

    # Initialize RAG system
    print("Initializing RAG system...")
    rag = RAGSystem(config)
    
    print("Ingesting documents...")
    num_chunks = rag.ingest()
    print(f"Indexed {num_chunks} chunks from documents\n")

    # Run appropriate mode
    if args.mode == "interactive":
        run_interactive(rag)
    elif args.mode == "evaluate":
        run_evaluation(rag)
    elif args. mode == "query": 
        if not args.question:
            print("Error: --question required for query mode")
            sys.exit(1)
        result = rag.query_json(args.question)
        print(json. dumps(result, indent=2))


if __name__ == "__main__": 
    main()