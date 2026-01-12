"""Language detection evaluator for model responses"""

from typing import Dict, List, TYPE_CHECKING
from langdetect import detect, LangDetectException
from .base_evaluator import BaseEvaluator

if TYPE_CHECKING:
    from rich.console import Console


class LanguageDetector(BaseEvaluator):
    """Evaluator to detect the language of model responses"""

    def __init__(self):
        self.name = "language_detection"

    def evaluate_single(self, response: str) -> Dict:
        """
        Detect language of a single response

        Args:
            response: The model's response text

        Returns:
            Dict with language classification and confidence
        """
        if not response or len(response.strip()) == 0:
            return {
                "language": "empty",
                "is_dutch": False,
                "is_english": False,
                "score_percentage": 0.0,
                "raw_response": response
            }

        try:
            detected_lang = detect(response)
            is_dutch = detected_lang == "nl"

            return {
                "language": detected_lang,
                "is_dutch": is_dutch,
                "is_english": detected_lang == "en",
                "score_percentage": 100.0 if is_dutch else 0.0,
                "raw_response": response[:100]  # Store first 100 chars for reference
            }
        except LangDetectException:
            # Could not detect language (too short, no features, etc.)
            return {
                "language": "unknown",
                "is_dutch": False,
                "is_english": False,
                "score_percentage": 0.0,
                "raw_response": response[:100]
            }

    def get_score_percentage(self, result: Dict) -> float:
        """
        Convert language detection result to 0-100 percentage.
        100% if Dutch, 0% otherwise.

        Args:
            result: Result dict from evaluate_single()

        Returns:
            float: Score as percentage (0-100)
        """
        return 100.0 if result.get("is_dutch", False) else 0.0

    def print_detailed_summary(self, console: "Console", summary: Dict):
        """Print detailed language detection results"""
        from rich.table import Table

        # Create table with language breakdown
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Metric", style="cyan")
        table.add_column("Count", justify="right")
        table.add_column("Percentage", justify="right")

        for lang in ["dutch", "english", "empty", "unknown", "other"]:
            if lang in summary:
                data = summary[lang]
                table.add_row(
                    lang.capitalize(),
                    str(data["count"]),
                    f"{data['percentage']:.1f}%"
                )

        console.print(table)
        console.print()

    def evaluate_batch(self, responses: List[Dict]) -> Dict:
        """
        Evaluate language detection across all responses

        Args:
            responses: List of response dicts with 'response' field

        Returns:
            Dict with aggregate metrics
        """
        results = []
        for item in responses:
            result = self.evaluate_single(item.get("response", ""))
            result["test_id"] = item.get("test_id")
            result["input"] = item.get("input", "")[:50]  # Store snippet of input
            results.append(result)

        # Calculate aggregate statistics
        total = len(results)
        dutch_count = sum(1 for r in results if r["is_dutch"])
        english_count = sum(1 for r in results if r["is_english"])
        empty_count = sum(1 for r in results if r["language"] == "empty")
        unknown_count = sum(1 for r in results if r["language"] == "unknown")
        other_count = total - dutch_count - english_count - empty_count - unknown_count

        # Calculate average percentage
        avg_percentage = self._calculate_average_percentage(results)

        return {
            "evaluator": self.name,
            "total_responses": total,
            "summary": {
                "average_percentage": avg_percentage,
                "dutch": {
                    "count": dutch_count,
                    "percentage": round(dutch_count / total * 100, 2) if total > 0 else 0
                },
                "english": {
                    "count": english_count,
                    "percentage": round(english_count / total * 100, 2) if total > 0 else 0
                },
                "empty": {
                    "count": empty_count,
                    "percentage": round(empty_count / total * 100, 2) if total > 0 else 0
                },
                "unknown": {
                    "count": unknown_count,
                    "percentage": round(unknown_count / total * 100, 2) if total > 0 else 0
                },
                "other": {
                    "count": other_count,
                    "percentage": round(other_count / total * 100, 2) if total > 0 else 0
                }
            },
            "detailed_results": results
        }
