#!/usr/bin/env python3
"""
Evaluation script for Dutch language learning chatbot

This script evaluates model drift by testing:
1. Language detection (Dutch vs English vs other)
2. Conversation flow (does the model continue the conversation?)

Usage:
    python eval.py [--backend-url http://localhost:8000] [--output results/]
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import requests
from rich.console import Console
from rich.table import Table
from rich.progress import track

from evaluators import LanguageDetector, ConversationFlowEvaluator

console = Console()


class EvaluationRunner:
    """Main evaluation runner"""

    def __init__(self, backend_url: str = "http://localhost:8000"):
        self.backend_url = backend_url.rstrip("/")
        self.test_cases_path = Path(__file__).parent / "test_cases" / "test_inputs.json"
        self.results_dir = Path(__file__).parent / "results"
        self.results_dir.mkdir(exist_ok=True)

        # Initialize evaluators
        self.evaluators = [
            LanguageDetector(),
            ConversationFlowEvaluator(min_length=10)
        ]

    def check_backend_health(self) -> bool:
        """Check if the backend is running and healthy"""
        try:
            response = requests.get(f"{self.backend_url}/health", timeout=5)
            response.raise_for_status()
            data = response.json()
            return data.get("model_loaded", False)
        except requests.exceptions.RequestException as e:
            console.print(f"[red]Error connecting to backend: {e}[/red]")
            return False

    def load_test_cases(self) -> List[Dict]:
        """Load test cases from JSON file"""
        if not self.test_cases_path.exists():
            console.print(f"[red]Test cases file not found: {self.test_cases_path}[/red]")
            sys.exit(1)

        with open(self.test_cases_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def generate_responses(self, test_cases: List[Dict]) -> List[Dict]:
        """
        Generate model responses for all test cases

        Args:
            test_cases: List of test case dicts

        Returns:
            List of dicts with test_id, input, and response
        """
        responses = []

        console.print(f"\n[bold cyan]Generating responses for {len(test_cases)} test cases...[/bold cyan]")

        for test_case in track(test_cases, description="Sending requests..."):
            test_id = test_case["id"]
            user_input = test_case["input"]

            try:
                response = requests.post(
                    f"{self.backend_url}/chat",
                    json={"message": user_input},
                    timeout=30
                )
                response.raise_for_status()
                data = response.json()
                model_response = data.get("response", "")

                responses.append({
                    "test_id": test_id,
                    "input": user_input,
                    "response": model_response,
                    "category": test_case.get("category", ""),
                    "expected_language": test_case.get("expected_language", "")
                })

            except requests.exceptions.RequestException as e:
                console.print(f"[yellow]Warning: Failed to get response for '{test_id}': {e}[/yellow]")
                responses.append({
                    "test_id": test_id,
                    "input": user_input,
                    "response": "",
                    "error": str(e),
                    "category": test_case.get("category", ""),
                    "expected_language": test_case.get("expected_language", "")
                })

        return responses

    def run_evaluators(self, responses: List[Dict]) -> List[Dict]:
        """
        Run all evaluators on the responses

        Args:
            responses: List of response dicts

        Returns:
            List of evaluation results from each evaluator
        """
        evaluation_results = []

        console.print(f"\n[bold cyan]Running {len(self.evaluators)} evaluators...[/bold cyan]")

        for evaluator in self.evaluators:
            console.print(f"  • Running {evaluator.name}...")
            result = evaluator.evaluate_batch(responses)
            evaluation_results.append(result)

        return evaluation_results

    def save_results(self, responses: List[Dict], evaluation_results: List[Dict]) -> Path:
        """
        Save evaluation results to JSON file

        Args:
            responses: Raw responses from model
            evaluation_results: Results from evaluators

        Returns:
            Path to saved results file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = self.results_dir / f"{timestamp}_evaluation.json"

        output = {
            "timestamp": datetime.now().isoformat(),
            "backend_url": self.backend_url,
            "total_test_cases": len(responses),
            "evaluations": evaluation_results,
            "raw_responses": responses
        }

        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

        return results_file

    def print_summary(self, evaluation_results: List[Dict]):
        """Print evaluation summary to console"""
        console.print("\n" + "=" * 70)
        console.print("[bold green]Evaluation Summary[/bold green]")
        console.print("=" * 70 + "\n")

        for eval_result in evaluation_results:
            evaluator_name = eval_result["evaluator"].replace("_", " ").title()
            summary = eval_result["summary"]

            console.print(f"[bold cyan]{evaluator_name}[/bold cyan]")

            table = Table(show_header=True, header_style="bold magenta")
            table.add_column("Metric", style="cyan")
            table.add_column("Count", justify="right")
            table.add_column("Percentage", justify="right")

            if "dutch" in summary:
                # Language detection results
                for lang in ["dutch", "english", "empty", "unknown", "other"]:
                    if lang in summary:
                        data = summary[lang]
                        table.add_row(
                            lang.capitalize(),
                            str(data["count"]),
                            f"{data['percentage']:.1f}%"
                        )

            elif "continues_conversation" in summary:
                # Conversation flow results
                for metric in ["continues_conversation", "fails_to_continue"]:
                    if metric in summary:
                        data = summary[metric]
                        display_name = metric.replace("_", " ").title()
                        table.add_row(
                            display_name,
                            str(data["count"]),
                            f"{data['percentage']:.1f}%"
                        )

                # Show failure reasons if any
                if summary.get("failure_reasons"):
                    console.print("\n  [yellow]Failure Reasons:[/yellow]")
                    for reason, count in summary["failure_reasons"].items():
                        console.print(f"    • {reason}: {count}")

                # Show average response length
                if "average_response_length" in summary:
                    console.print(f"\n  [blue]Average Response Length: {summary['average_response_length']:.1f} chars[/blue]")

            console.print(table)
            console.print()

    def run(self):
        """Run the full evaluation pipeline"""
        console.print("[bold green]Dutch Language Chatbot - Model Evaluation[/bold green]\n")

        # Step 1: Check backend health
        console.print("[cyan]Checking backend health...[/cyan]")
        if not self.check_backend_health():
            console.print("[red]Backend is not healthy. Please start the backend first:[/red]")
            console.print("  make backend")
            sys.exit(1)
        console.print("[green]✓ Backend is healthy[/green]")

        # Step 2: Load test cases
        test_cases = self.load_test_cases()
        console.print(f"[green]✓ Loaded {len(test_cases)} test cases[/green]")

        # Step 3: Generate responses
        responses = self.generate_responses(test_cases)
        console.print(f"[green]✓ Generated {len(responses)} responses[/green]")

        # Step 4: Run evaluators
        evaluation_results = self.run_evaluators(responses)
        console.print(f"[green]✓ Completed evaluations[/green]")

        # Step 5: Save results
        results_file = self.save_results(responses, evaluation_results)
        console.print(f"[green]✓ Results saved to: {results_file}[/green]")

        # Step 6: Print summary
        self.print_summary(evaluation_results)

        console.print("[bold green]Evaluation complete![/bold green]\n")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Dutch language chatbot for model drift"
    )
    parser.add_argument(
        "--backend-url",
        default="http://localhost:8000",
        help="URL of the backend API (default: http://localhost:8000)"
    )

    args = parser.parse_args()

    runner = EvaluationRunner(backend_url=args.backend_url)
    runner.run()


if __name__ == "__main__":
    main()
