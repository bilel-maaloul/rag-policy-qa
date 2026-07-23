"""Query rewriting for improved retrieval."""
from openai import OpenAI
from src.core.config import AnsweringConfig


class QueryRewriter: 
    """Rewrite queries to improve retrieval quality."""

    REWRITE_PROMPT = """You are a query rewriting assistant. Rewrite the following query to be more specific and likely to match relevant policy documents.

Original query: {query}

Guidelines:
- Expand abbreviations
- Add relevant synonyms
- Make implicit context explicit
- Keep the core intent

Respond with ONLY the rewritten query, nothing else."""

    def __init__(self, config: AnsweringConfig, api_key: str):
        self.config = config
        self.client = OpenAI(api_key=api_key)

    def rewrite(self, query: str) -> str:
        """Rewrite a query for better retrieval."""
        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {
                        "role":  "user",
                        "content": self.REWRITE_PROMPT.format(query=query),
                    }
                ],
                temperature=0.3,
                max_tokens=100,
            )
            return response.choices[0].message. content.strip()
        except Exception: 
            return query  # Return original on failure

    def generate_variants(self, query:  str, n_variants: int = 2) -> list[str]:
        """Generate query variants for multi-query retrieval."""
        variants = [query]
        
        prompt = f"""Generate {n_variants} alternative phrasings of this question that might help find relevant information in policy documents.

Question: {query}

Respond with {n_variants} alternatives, one per line."""

        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=200,
            )
            new_variants = response.choices[0]. message.content.strip().split("\n")
            variants.extend([v.strip() for v in new_variants if v.strip()])
        except Exception: 
            pass
        
        return variants[: n_variants + 1]