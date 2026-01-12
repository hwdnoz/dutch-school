"""Language detection evaluator for model responses"""

from typing import Dict, List
from langdetect import detect, LangDetectException


class LanguageDetector:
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
                "raw_response": response
            }

        try:
            detected_lang = detect(response)

            return {
                "language": detected_lang,
                "is_dutch": detected_lang == "nl",
                "is_english": detected_lang == "en",
                "raw_response": response[:100]  # Store first 100 chars for reference
            }
        except LangDetectException:
            # Could not detect language (too short, no features, etc.)
            return {
                "language": "unknown",
                "is_dutch": False,
                "is_english": False,
                "raw_response": response[:100]
            }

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

        return {
            "evaluator": self.name,
            "total_responses": total,
            "summary": {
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
