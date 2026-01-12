"""Groq LLM-as-a-judge evaluator"""

from typing import Dict, List, Optional
import json
import os


class GroqLLMJudgeEvaluator:
    """
    Uses Groq API (Llama 3.1 70B) to evaluate response quality.

    This evaluator sends structured prompts to Groq's LLM asking it to judge:
    - Relevance: Does the response address the user's input?
    - Educational Value: Does it help learn Dutch?
    - Language Correctness: Is the Dutch correct and natural?
    - Engagement: Does it encourage continued learning?

    Requires GROQ_API_KEY environment variable.
    Free tier: 30 requests/minute
    """

    def __init__(self, api_key: Optional[str] = None, model: str = "llama-3.3-70b-versatile"):
        """
        Initialize Groq LLM judge evaluator

        Args:
            api_key: Groq API key (defaults to GROQ_API_KEY env var)
            model: Groq model to use for evaluation
        """
        self.name = "groq_llm_judge"
        self.model = model
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")

        if not self.api_key:
            raise ValueError(
                "GROQ_API_KEY not found. Set it as environment variable or pass to constructor.\n"
                "Get a free API key at: https://console.groq.com/keys"
            )

        # Lazy import to avoid requiring openai if not using LLM judge
        try:
            from openai import OpenAI
            self.client = OpenAI(
                base_url="https://api.groq.com/openai/v1",
                api_key=self.api_key
            )
        except ImportError:
            raise ImportError(
                "openai package required for LLM judge. Install with:\n"
                "  pip install openai"
            )

    def evaluate_single(self, user_input: str, response: str) -> Dict:
        """
        Evaluate a single response using LLM

        Args:
            user_input: The user's input
            response: The model's response

        Returns:
            Dict with scores and explanation
        """
        if not response or not user_input:
            return {
                "relevance": 0,
                "educational": 0,
                "language": 0,
                "engagement": 0,
                "overall": 0.0,
                "explanation": "Empty input or response",
                "error": "empty_input_or_response"
            }

        prompt = self._build_evaluation_prompt(user_input, response)

        try:
            result = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,  # Low temperature for consistent scoring
                max_tokens=500
            )

            # Parse JSON response
            content = result.choices[0].message.content.strip()

            # Try to extract JSON if LLM added extra text
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()

            scores = json.loads(content)

            # Calculate overall score (average of all dimensions)
            overall = (
                scores.get("relevance", 0) +
                scores.get("educational", 0) +
                scores.get("language", 0) +
                scores.get("engagement", 0)
            ) / 4.0

            scores["overall"] = round(overall, 2)

            return scores

        except json.JSONDecodeError as e:
            return {
                "relevance": 0,
                "educational": 0,
                "language": 0,
                "engagement": 0,
                "overall": 0.0,
                "explanation": f"Failed to parse LLM response: {str(e)}",
                "error": "json_parse_error",
                "raw_response": content if 'content' in locals() else None
            }
        except Exception as e:
            return {
                "relevance": 0,
                "educational": 0,
                "language": 0,
                "engagement": 0,
                "overall": 0.0,
                "explanation": f"API error: {str(e)}",
                "error": "api_error"
            }

    def _build_evaluation_prompt(self, user_input: str, response: str) -> str:
        """Build the evaluation prompt for the LLM"""
        return f"""You are evaluating a Dutch language learning chatbot response.

User input: "{user_input}"
Bot response: "{response}"

Evaluate the response on these criteria using a 1-5 scale:

1. **Relevance** (1-5): Does the response directly address what the user said or asked?
   - 1: Completely off-topic
   - 3: Somewhat relevant
   - 5: Directly addresses the input

2. **Educational Value** (1-5): Does it help the user learn Dutch?
   - 1: No educational content
   - 3: Some teaching or correction
   - 5: Clear explanations, corrections, and helpful examples

3. **Language Correctness** (1-5): Is the Dutch grammar and vocabulary correct?
   - 1: Major errors
   - 3: Mostly correct with minor issues
   - 5: Perfect Dutch

4. **Engagement** (1-5): Does it encourage continued conversation and learning?
   - 1: Discouraging or dead-end response
   - 3: Neutral, acceptable
   - 5: Inviting, asks follow-up questions, encouraging

Respond with ONLY valid JSON (no markdown, no extra text):
{{"relevance": <1-5>, "educational": <1-5>, "language": <1-5>, "engagement": <1-5>, "explanation": "<one sentence explaining your overall assessment>"}}"""

    def evaluate_batch(self, responses: List[Dict]) -> Dict:
        """
        Evaluate all responses using LLM

        Args:
            responses: List of response dicts with 'input' and 'response' fields

        Returns:
            Dict with aggregate metrics and detailed results
        """
        results = []

        for item in responses:
            scores = self.evaluate_single(
                item.get("input", ""),
                item.get("response", "")
            )
            scores["test_id"] = item.get("test_id")
            scores["input"] = item.get("input", "")[:50]
            scores["response_snippet"] = item.get("response", "")[:100]
            results.append(scores)

        # Calculate aggregate statistics
        total = len(results)
        valid_results = [r for r in results if not r.get("error")]

        if not valid_results:
            return {
                "evaluator": self.name,
                "total_responses": total,
                "summary": {
                    "error": "No valid LLM evaluations",
                    "failed_count": total
                },
                "detailed_results": results
            }

        # Average scores across all dimensions
        avg_relevance = sum(r.get("relevance", 0) for r in valid_results) / len(valid_results)
        avg_educational = sum(r.get("educational", 0) for r in valid_results) / len(valid_results)
        avg_language = sum(r.get("language", 0) for r in valid_results) / len(valid_results)
        avg_engagement = sum(r.get("engagement", 0) for r in valid_results) / len(valid_results)
        avg_overall = sum(r.get("overall", 0) for r in valid_results) / len(valid_results)

        # Count score distribution
        def count_scores(dimension):
            counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
            for r in valid_results:
                score = r.get(dimension, 0)
                if 1 <= score <= 5:
                    counts[int(score)] += 1
            return counts

        return {
            "evaluator": self.name,
            "model": self.model,
            "total_responses": total,
            "valid_evaluations": len(valid_results),
            "failed_evaluations": total - len(valid_results),
            "summary": {
                "average_scores": {
                    "relevance": round(avg_relevance, 2),
                    "educational": round(avg_educational, 2),
                    "language": round(avg_language, 2),
                    "engagement": round(avg_engagement, 2),
                    "overall": round(avg_overall, 2)
                },
                "score_distribution": {
                    "relevance": count_scores("relevance"),
                    "educational": count_scores("educational"),
                    "language": count_scores("language"),
                    "engagement": count_scores("engagement")
                },
                "pass_rate": {
                    "high_quality": len([r for r in valid_results if r.get("overall", 0) >= 4.0]),
                    "acceptable": len([r for r in valid_results if 3.0 <= r.get("overall", 0) < 4.0]),
                    "poor": len([r for r in valid_results if r.get("overall", 0) < 3.0])
                }
            },
            "detailed_results": results
        }
