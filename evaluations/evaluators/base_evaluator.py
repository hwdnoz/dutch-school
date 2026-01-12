"""Base evaluator class for all evaluators"""

from abc import ABC, abstractmethod
from typing import Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    from rich.console import Console


class BaseEvaluator(ABC):
    """
    Abstract base class for all evaluators.

    All evaluators must:
    1. Implement evaluate_single() to evaluate one response
    2. Implement evaluate_batch() to evaluate multiple responses
    3. Implement get_score_percentage() to convert results to 0-100% scale
    4. Set self.name in __init__
    """

    def __init__(self):
        self.name = "base_evaluator"

    @abstractmethod
    def evaluate_single(self, *args, **kwargs) -> Dict:
        """
        Evaluate a single response.

        Must return a Dict containing:
        - score_percentage: float (0-100)
        - Other evaluator-specific fields
        """
        pass

    @abstractmethod
    def evaluate_batch(self, responses: List[Dict]) -> Dict:
        """
        Evaluate multiple responses.

        Args:
            responses: List of response dicts with 'input' and 'response' fields

        Returns:
            Dict with structure:
            {
                "evaluator": str,
                "total_responses": int,
                "summary": {
                    "average_percentage": float,
                    ...other evaluator-specific summary fields
                },
                "detailed_results": List[Dict]
            }
        """
        pass

    @abstractmethod
    def get_score_percentage(self, result: Dict) -> float:
        """
        Convert evaluator-specific result to 0-100 percentage score.

        Args:
            result: The result dict from evaluate_single()

        Returns:
            float: Score as percentage (0-100)
        """
        pass

    @abstractmethod
    def print_detailed_summary(self, console: "Console", summary: Dict):
        """
        Print detailed, evaluator-specific summary information.

        This method should print the detailed breakdown, tables, and
        evaluator-specific metrics. The main score has already been
        printed by eval.py, so focus on the details here.

        Args:
            console: Rich console instance for printing
            summary: The summary dict from evaluate_batch()
        """
        pass

    def _calculate_average_percentage(self, results: List[Dict]) -> float:
        """
        Helper method to calculate average percentage across results.

        Args:
            results: List of result dicts with 'score_percentage' field

        Returns:
            float: Average percentage (0-100)
        """
        if not results:
            return 0.0

        total = sum(r.get("score_percentage", 0) for r in results)
        return round(total / len(results), 2)
