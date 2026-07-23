"""Detect contradictions between retrieved chunks."""
from openai import OpenAI
from src.core.models import RetrievalResult
from src.core.config import AnsweringConfig


class ContradictionDetector: 
    """Detect contradictions between document chunks."""

    DETECTION_PROMPT = """Analyze these text chunks for contradictions or conflicting information.

{chunks}

Are there any contradictions between these chunks regarding facts, numbers, dates, or policies? 

Respond in this exact format: 
CONTRADICTIONS_FOUND: [true/false]
EXPLANATION: [brief explanation if contradictions found, or "No contradictions detected"]
SEVERITY: [none/minor/major]"""

    def __init__(self, config: AnsweringConfig, api_key: str):
        self.config = config
        self.client = OpenAI(api_key=api_key)

    def detect(
        self, results: list[RetrievalResult]
    ) -> tuple[bool, str, str]:
        """
        Detect contradictions in retrieval results. 
        
        Returns:
            Tuple of (has_contradiction, explanation, severity)
        """
        if len(results) < 2:
            return False, "Not enough sources to compare", "none"

        chunks_text = "\n\n---\n\n". join(
            f"[{r. doc_name}]:\n{r.chunk.content}"
            for r in results
        )

        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {
                        "role": "user",
                        "content": self.DETECTION_PROMPT.format(chunks=chunks_text),
                    }
                ],
                temperature=0,
                max_tokens=300,
            )
            
            content = response.choices[0].message.content
            
            # Parse response
            has_contradiction = "CONTRADICTIONS_FOUND:  true" in content. lower()
            
            explanation = "No contradictions detected"
            if "EXPLANATION:" in content: 
                explanation = content. split("EXPLANATION: ")[1].split("SEVERITY:")[0].strip()
            
            severity = "none"
            if "SEVERITY:" in content: 
                severity_line = content.split("SEVERITY:")[1].strip().lower()
                if "major" in severity_line:
                    severity = "major"
                elif "minor" in severity_line: 
                    severity = "minor"
            
            return has_contradiction, explanation, severity
            
        except Exception as e: 
            return False, f"Error detecting contradictions: {e}", "none"