"""Cross-encoder style reranking using LLM."""
from openai import OpenAI
from src.core.models import RetrievalResult
from src.core.config import AnsweringConfig


class Reranker:
    """Rerank retrieval results using LLM-based relevance scoring."""

    RERANK_PROMPT = """Rate the relevance of the following text chunk to the query. 
Query: {query}

Text chunk: 
{chunk}

Rate from 0. 0 to 1.0 where: 
- 0.0 = completely irrelevant
- 0.5 = somewhat relevant
- 1.0 = highly relevant and directly answers the query

Respond with ONLY a number between 0.0 and 1.0."""

    def __init__(self, config: AnsweringConfig, api_key: str):
        self.config = config
        self.client = OpenAI(api_key=api_key)

    def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        top_k:  int = 3,
    ) -> list[RetrievalResult]:
        """Rerank results based on LLM relevance scoring."""
        if not results:
            return []

        scored_results = []
        for result in results:
            relevance_score = self._score_relevance(query, result.chunk. content)
            # Combine original score with rerank score
            combined_score = 0.3 * result.score + 0.7 * relevance_score
            scored_results.append((result, combined_score))

        # Sort by combined score and return top_k
        scored_results.sort(key=lambda x: x[1], reverse=True)
        
        return [
            RetrievalResult(
                chunk=r.chunk,
                score=score,
                doc_name=r. doc_name,
            )
            for r, score in scored_results[:top_k]
        ]

    def _score_relevance(self, query: str, chunk_content: str) -> float:
        """Get relevance score for a single chunk."""
        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {
                        "role": "user",
                        "content":  self.RERANK_PROMPT.format(
                            query=query,
                            chunk=chunk_content[: 1000],  # Truncate for efficiency
                        ),
                    }
                ],
                temperature=0,
                max_tokens=10,
            )
            score_text = response.choices[0].message.content. strip()
            return float(score_text)
        except (ValueError, TypeError):
            return 0.5  # Default to middle score on parse failure