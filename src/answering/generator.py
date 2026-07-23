"""Answer generation with citations."""
import json
import time
from openai import OpenAI
from src.core.models import RetrievalResult, Answer, Citation
from src.core.config import AnsweringConfig
from src.answering.contradiction_detector import ContradictionDetector


class AnswerGenerator:
    """Generate answers with citations from retrieved context."""

    SYSTEM_PROMPT = """You are a precise policy question-answering assistant. Your job is to answer questions ONLY based on the provided context documents. 

CRITICAL RULES:
1. ONLY use information from the provided context
2. Include specific quotes as citations for EVERY claim
3. If the context doesn't contain enough information, refuse to answer
4. If sources contradict each other, acknowledge the contradiction
5. Be precise with numbers, dates, and specific details

You MUST respond in this exact JSON format:
{
    "answer": "Your answer here with inline citation references [1], [2], etc.",
    "citations": [
        {"doc":  "document_name", "chunk_id": 0, "quote": "exact quote from the document"}
    ],
    "confidence": 0.0 to 1.0,
    "refusal": true/false,
    "refusal_reason": "reason if refusing, null otherwise"
}"""

    USER_PROMPT = """Context documents:
{context}

Question: {question}

Provide a well-cited answer based ONLY on the context above.  If the context is insufficient or contradictory, set refusal to true."""

    def __init__(self, config:  AnsweringConfig, api_key:  str):
        self.config = config
        self.client = OpenAI(api_key=api_key)
        self.contradiction_detector = ContradictionDetector(config, api_key)

    def generate(
        self,
        query: str,
        results: list[RetrievalResult],
    ) -> Answer:
        """Generate an answer with citations."""
        start_time = time. time()

        # Check for insufficient evidence
        if not results: 
            return self._create_refusal(
                "No relevant documents found for this question.",
                "insufficient_evidence",
                start_time,
            )

        # Check for low-quality results
        avg_score = sum(r.score for r in results) / len(results)
        if avg_score < self.config.confidence_threshold:
            return self._create_refusal(
                "Retrieved documents have low relevance to the question.",
                "insufficient_evidence",
                start_time,
            )

        # Check for contradictions
        has_contradiction, explanation, severity = self.contradiction_detector. detect(
            results
        )
        
        if has_contradiction and severity == "major":
            return self._create_refusal(
                f"Sources contain major contradictions:  {explanation}",
                "contradictory_sources",
                start_time,
            )

        # Build context
        context = self._build_context(results)

        # Generate answer
        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": self. SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content":  self.USER_PROMPT.format(
                            context=context,
                            question=query,
                        ),
                    },
                ],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                response_format={"type": "json_object"},
            )

            answer_data = json. loads(response.choices[0].message. content)
            latency = (time.time() - start_time) * 1000

            # Parse citations
            citations = [
                Citation(
                    doc=c. get("doc", "unknown"),
                    chunk_id=c. get("chunk_id", 0),
                    quote=c.get("quote", ""),
                    relevance_score=avg_score,
                )
                for c in answer_data. get("citations", [])
            ]

            # Add contradiction note if minor contradictions exist
            answer_text = answer_data. get("answer", "")
            if has_contradiction and severity == "minor":
                answer_text += f"\n\nNote: Some sources contain minor discrepancies:  {explanation}"

            return Answer(
                answer=answer_text,
                citations=citations,
                confidence=answer_data. get("confidence", avg_score),
                refusal=answer_data.get("refusal", False),
                refusal_reason=answer_data.get("refusal_reason"),
                latency_ms=latency,
            )

        except Exception as e: 
            return self._create_refusal(
                f"Error generating answer: {str(e)}",
                "error",
                start_time,
            )

    def _build_context(self, results:  list[RetrievalResult]) -> str:
        """Build context string from retrieval results."""
        context_parts = []
        for i, result in enumerate(results):
            context_parts.append(
                f"[Document:  {result.doc_name}, Chunk: {result.chunk.chunk_index}]\n"
                f"{result.chunk.content}"
            )
        return "\n\n---\n\n". join(context_parts)

    def _create_refusal(
        self,
        reason: str,
        reason_type: str,
        start_time: float,
    ) -> Answer:
        """Create a refusal answer."""
        return Answer(
            answer=f"I cannot answer this question.  {reason}",
            citations=[],
            confidence=0.0,
            refusal=True,
            refusal_reason=reason_type,
            latency_ms=(time.time() - start_time) * 1000,
        )