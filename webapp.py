from flask import Flask, render_template, request, jsonify
from src.rag_system import RAGSystem
from src.core.config import load_config
from src.evaluation.evaluator import Evaluator
from src.evaluation.test_cases import TEST_CASES

app = Flask(__name__)
config = load_config()
rag = RAGSystem(config)
rag.ingest()

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    q = request.form.get("question", "")
    if not q.strip():
        return jsonify({"error": "Please enter a question."}), 400
    answer = rag.query(q)
    return jsonify(answer.to_dict())

@app.route("/evaluate", methods=["POST"])
def evaluate():
    evaluator = Evaluator(rag)
    report = evaluator.evaluate_all(TEST_CASES)
    results = []
    for res in report.results:
        results.append({
            "question": res.test_case.question,
            "should_refuse": res.test_case.should_refuse,
            "expected_answer_contains": res.test_case.expected_answer_contains,
            "expected_docs": res.test_case.expected_docs,
            "refusal": res.answer.refusal,
            "confidence": round(res.answer.confidence, 3),
            "citations": res.answer.citations,
            "answer": res.answer.answer,
            "passed": res.passed,
            "notes": res.notes,
        })
    summary = report.to_dict()["summary"]
    failures = report.failures
    return jsonify({"summary": summary, "results": results, "failures": failures})

if __name__ == "__main__":
    app.run(debug=True)