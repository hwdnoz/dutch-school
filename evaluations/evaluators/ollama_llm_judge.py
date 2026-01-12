"""Ollama LLM-as-a-judge evaluator"""

from typing import Dict, List, Optional, TYPE_CHECKING
import json
import requests
from .base_evaluator import BaseEvaluator

if TYPE_CHECKING:
    from rich.console import Console


class OllamaLLMJudgeEvaluator(BaseEvaluator):
    """
    Uses Ollama local LLM to evaluate response quality.

    This evaluator sends structured prompts to a local Ollama instance asking it to judge:
    - Relevance: Does the response address the user's input?
    - Educational Value: Does it help learn Dutch?
    - Language Correctness: Is the Dutch correct and natural?
    - Engagement: Does it encourage continued learning?

    Requires Ollama to be running locally (default: http://localhost:11434)
    Install Ollama: https://ollama.ai
    """

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.1"):
        """
        Initialize Ollama LLM judge evaluator

        Args:
            base_url: Ollama API base URL (default: http://localhost:11434)
            model: Ollama model to use for evaluation (default: llama3.1)
        """
        self.name = "ollama_llm_judge"
        self.base_url = base_url.rstrip("/")
        self.model = model

        # Check if Ollama is running
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise ValueError(
                f"Could not connect to Ollama at {self.base_url}. "
                f"Make sure Ollama is running.\n"
                f"Error: {e}\n"
                f"Install Ollama: https://ollama.ai"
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
                "score_percentage": 0.0,
                "explanation": "Empty input or response",
                "error": "empty_input_or_response"
            }

        prompt = self._build_evaluation_prompt(user_input, response)

        try:
            # Call Ollama API
            result = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "format": "json",
                    "options": {
                        "temperature": 0.1,
                        "num_predict": 500
                    }
                },
                timeout=60
            )
            result.raise_for_status()

            data = result.json()
            content = data.get("response", "").strip()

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
            scores["score_percentage"] = round((overall / 5.0) * 100, 2)

            return scores

        except json.JSONDecodeError as e:
            return {
                "relevance": 0,
                "educational": 0,
                "language": 0,
                "engagement": 0,
                "overall": 0.0,
                "score_percentage": 0.0,
                "explanation": f"Failed to parse LLM response: {str(e)}",
                "error": "json_parse_error",
                "raw_response": content if 'content' in locals() else None
            }
        except requests.exceptions.RequestException as e:
            return {
                "relevance": 0,
                "educational": 0,
                "language": 0,
                "engagement": 0,
                "overall": 0.0,
                "score_percentage": 0.0,
                "explanation": f"API error: {str(e)}",
                "error": "api_error"
            }

    def get_score_percentage(self, result: Dict) -> float:
        """
        Convert 1-5 scale overall score to 0-100 percentage.

        Args:
            result: Result dict from evaluate_single()

        Returns:
            float: Score as percentage (0-100)
        """
        overall = result.get("overall", 0)
        return round((overall / 5.0) * 100, 2)

    def print_detailed_summary(self, console: "Console", summary: Dict):
        """Print detailed LLM judge evaluation results"""
        from rich.table import Table

        avg_scores = summary.get("average_scores", {})

        # Create table with dimension scores
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Dimension", style="cyan")
        table.add_column("Score (1-5)", justify="right")
        table.add_column("Percentage", justify="right")

        for dimension in ["relevance", "educational", "language", "engagement"]:
            if dimension in avg_scores:
                score = avg_scores[dimension]
                percentage = (score / 5.0) * 100
                # Color code: red < 3, yellow 3-3.9, green >= 4
                color = "red" if score < 3 else "yellow" if score < 4 else "green"
                table.add_row(
                    dimension.capitalize(),
                    f"[{color}]{score:.2f}[/{color}]",
                    f"[{color}]{percentage:.1f}%[/{color}]"
                )

        # Overall score
        if "overall" in avg_scores:
            overall = avg_scores["overall"]
            percentage = (overall / 5.0) * 100
            color = "red" if overall < 3 else "yellow" if overall < 4 else "green"
            table.add_row(
                "[bold]Overall[/bold]",
                f"[bold {color}]{overall:.2f}[/bold {color}]",
                f"[bold {color}]{percentage:.1f}%[/bold {color}]"
            )

        console.print(table)

        # Show pass rate breakdown
        if "pass_rate" in summary:
            pass_rate = summary["pass_rate"]
            console.print(f"\n  [green]High Quality (≥4.0): {pass_rate.get('high_quality', 0)}[/green]")
            console.print(f"  [yellow]Acceptable (3.0-3.9): {pass_rate.get('acceptable', 0)}[/yellow]")
            console.print(f"  [red]Poor (<3.0): {pass_rate.get('poor', 0)}[/red]")

        console.print()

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

        # Calculate average percentage
        avg_percentage = self._calculate_average_percentage(valid_results)

        return {
            "evaluator": self.name,
            "model": self.model,
            "total_responses": total,
            "valid_evaluations": len(valid_results),
            "failed_evaluations": total - len(valid_results),
            "summary": {
                "average_percentage": avg_percentage,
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
