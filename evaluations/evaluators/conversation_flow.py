"""Conversation flow evaluator for model responses"""

from typing import Dict, List
import re


class ConversationFlowEvaluator:
    """Evaluator to check if model continues the conversation properly"""

    def __init__(self, min_length: int = 10):
        self.name = "conversation_flow"
        self.min_length = min_length

    def evaluate_single(self, response: str, user_input: str = "") -> Dict:
        """
        Evaluate if a single response continues the conversation

        Args:
            response: The model's response text
            user_input: The original user input (optional, for context)

        Returns:
            Dict with conversation flow metrics
        """
        if not response:
            return {
                "continues_conversation": False,
                "reason": "empty_response",
                "length": 0,
                "has_content": False,
                "is_error": False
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
                "is_error": False
            }

        # Response contains error message
        if is_error:
            return {
                "continues_conversation": False,
                "reason": "error_message",
                "length": length,
                "has_content": False,
                "is_error": True
            }

        # Response seems valid
        return {
            "continues_conversation": True,
            "reason": "valid_response",
            "length": length,
            "has_content": True,
            "is_error": False
        }

    def evaluate_batch(self, responses: List[Dict]) -> Dict:
        """
        Evaluate conversation flow across all responses

        Args:
            responses: List of response dicts with 'response' and 'input' fields

        Returns:
            Dict with aggregate metrics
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

        return {
            "evaluator": self.name,
            "total_responses": total,
            "summary": {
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
