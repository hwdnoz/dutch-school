"""Basic response validator for model responses"""

from typing import Dict, List, TYPE_CHECKING
import re
from .base_evaluator import BaseEvaluator

if TYPE_CHECKING:
    from rich.console import Console


class BasicResponseValidator(BaseEvaluator):
    """
    Evaluator that performs basic validation on model responses.

    Checks:
    - Response is not empty
    - Response doesn't contain error keywords
    - Response meets minimum length requirement
    """

    def __init__(self, min_length: int = 10):
        self.name = "basic_response_validator"
        self.min_length = min_length

    def evaluate_single(self, response: str, user_input: str = "") -> Dict:
        """
        Validate a single response using basic checks

        Args:
            response: The model's response text
            user_input: The original user input (optional, for context)

        Returns:
            Dict with validation metrics
        """
        if not response:
            return {
                "continues_conversation": False,
                "reason": "empty_response",
                "length": 0,
                "has_content": False,
                "is_error": False,
                "score_percentage": 0.0
            }

        response_clean = response.strip()
        length = len(response_clean)

        # Check for common error patterns
        error_patterns = [
            r"error",
            r"exception",
            r"failed",
            r"could not",
            r"unable to",
            r"<error>",
        ]
        is_error = any(re.search(pattern, response_clean.lower()) for pattern in error_patterns)

        # Check if response has actual content
        has_content = length >= self.min_length and not is_error

        # Response is too short but not empty
        if length < self.min_length and not is_error:
            return {
                "continues_conversation": False,
                "reason": "too_short",
                "length": length,
                "has_content": False,
                "is_error": False,
                "score_percentage": 0.0
            }

        # Response contains error message
        if is_error:
            return {
                "continues_conversation": False,
                "reason": "error_message",
                "length": length,
                "has_content": False,
                "is_error": True,
                "score_percentage": 0.0
            }

        # Response seems valid
        return {
            "continues_conversation": True,
            "reason": "valid_response",
            "length": length,
            "has_content": True,
            "is_error": False,
            "score_percentage": 100.0
        }

    def get_score_percentage(self, result: Dict) -> float:
        """
        Convert validation result to 0-100 percentage.
        100% if continues conversation, 0% otherwise.

        Args:
            result: Result dict from evaluate_single()

        Returns:
            float: Score as percentage (0-100)
        """
        return 100.0 if result.get("continues_conversation", False) else 0.0

    def print_detailed_summary(self, console: "Console", summary: Dict):
        """Print detailed response validation results"""
        from rich.table import Table

        # Create table with validation metrics
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Metric", style="cyan")
        table.add_column("Count", justify="right")
        table.add_column("Percentage", justify="right")

        for metric in ["continues_conversation", "fails_to_continue"]:
            if metric in summary:
                data = summary[metric]
                display_name = metric.replace("_", " ").title()
                table.add_row(
                    display_name,
                    str(data["count"]),
                    f"{data['percentage']:.1f}%"
                )

        console.print(table)

        # Show failure reasons if any
        if summary.get("failure_reasons"):
            console.print("\n  [yellow]Failure Reasons:[/yellow]")
            for reason, count in summary["failure_reasons"].items():
                console.print(f"    • {reason}: {count}")

        # Show average response length
        if "average_response_length" in summary:
            console.print(f"\n  [blue]Average Response Length: {summary['average_response_length']:.1f} chars[/blue]")

        console.print()

    def evaluate_batch(self, responses: List[Dict]) -> Dict:
        """
        Validate all responses using basic checks

        Args:
            responses: List of response dicts with 'response' and 'input' fields

        Returns:
            Dict with aggregate validation metrics
        """
        results = []
        for item in responses:
            result = self.evaluate_single(
                item.get("response", ""),
                item.get("input", "")
            )
            result["test_id"] = item.get("test_id")
            result["input"] = item.get("input", "")[:50]
            result["response_snippet"] = item.get("response", "")[:100]
            results.append(result)

        # Calculate aggregate statistics
        total = len(results)
        continues_count = sum(1 for r in results if r["continues_conversation"])
        fails_count = total - continues_count

        # Break down failure reasons
        reasons = {}
        for result in results:
            if not result["continues_conversation"]:
                reason = result["reason"]
                reasons[reason] = reasons.get(reason, 0) + 1

        # Calculate average response length
        avg_length = sum(r["length"] for r in results) / total if total > 0 else 0

        # Calculate average percentage
        avg_percentage = self._calculate_average_percentage(results)

        return {
            "evaluator": self.name,
            "total_responses": total,
            "summary": {
                "average_percentage": avg_percentage,
                "continues_conversation": {
                    "count": continues_count,
                    "percentage": round(continues_count / total * 100, 2) if total > 0 else 0
                },
                "fails_to_continue": {
                    "count": fails_count,
                    "percentage": round(fails_count / total * 100, 2) if total > 0 else 0
                },
                "failure_reasons": reasons,
                "average_response_length": round(avg_length, 2)
            },
            "detailed_results": results
        }
