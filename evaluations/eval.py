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
from dotenv import load_dotenv

from evaluators import LanguageDetector, BasicResponseValidator, GroqLLMJudgeEvaluator

# Load environment variables from .env file
load_dotenv()

console = Console()


class EvaluationRunner:
    """Main evaluation runner"""

    def __init__(self, backend_url: str = "http://localhost:8000", use_llm_judge: bool = True):
        self.backend_url = backend_url.rstrip("/")
        self.test_cases_path = Path(__file__).parent / "test_cases" / "test_inputs.json"
        self.results_dir = Path(__file__).parent / "results"
        self.results_dir.mkdir(exist_ok=True)

        # Initialize evaluators
        self.evaluators = [
            LanguageDetector(),
            BasicResponseValidator(min_length=10)
        ]

        # Add Groq LLM judge evaluator (enabled by default)
        if use_llm_judge:
            try:
                groq_judge = GroqLLMJudgeEvaluator()
                self.evaluators.append(groq_judge)
                console.print("[green]✓ Groq LLM Judge evaluator enabled[/green]")
            except ValueError as e:
                # API key not set - show clear error
                console.print(f"[red]✗ Groq LLM Judge disabled: {e}[/red]")
                console.print("[yellow]  Set GROQ_API_KEY to enable (get free key at https://console.groq.com/keys)[/yellow]")
            except ImportError as e:
                console.print(f"[red]✗ Groq LLM Judge disabled: {e}[/red]")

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

    def save_raw_responses(self, responses: List[Dict], timestamp: str = None) -> Path:
        """
        Save raw model responses to JSON file (separate from evaluations)

        Args:
            responses: Raw responses from model
            timestamp: Optional timestamp string (generated if not provided)

        Returns:
            Path to saved raw responses file
        """
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        raw_file = self.results_dir / f"{timestamp}_raw_responses.json"

        output = {
            "timestamp": datetime.now().isoformat(),
            "backend_url": self.backend_url,
            "total_test_cases": len(responses),
            "responses": responses
        }

        with open(raw_file, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

        return raw_file

    def save_evaluation_results(self, evaluation_results: List[Dict], total_test_cases: int, timestamp: str = None, raw_file: str = None) -> Path:
        """
        Save evaluation results to JSON file (separate from raw responses)

        Args:
            evaluation_results: Results from evaluators
            total_test_cases: Number of test cases evaluated
            timestamp: Optional timestamp string (generated if not provided)
            raw_file: Optional path to raw responses file that was evaluated

        Returns:
            Path to saved evaluation results file
        """
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        eval_file = self.results_dir / f"{timestamp}_evaluation.json"

        output = {
            "timestamp": datetime.now().isoformat(),
            "total_test_cases": total_test_cases,
            "raw_responses_file": str(raw_file) if raw_file else None,
            "evaluations": evaluation_results
        }

        with open(eval_file, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

        return eval_file

    def load_raw_responses(self, raw_file: Path) -> List[Dict]:
        """
        Load raw responses from a previously saved file

        Args:
            raw_file: Path to raw responses JSON file

        Returns:
            List of response dicts
        """
        if not raw_file.exists():
            console.print(f"[red]Error: Raw responses file not found: {raw_file}[/red]")
            sys.exit(1)

        with open(raw_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        return data.get("responses", [])

    def display_saved_evaluation(self, eval_file_path: str):
        """
        Display results from a previously saved evaluation file

        Args:
            eval_file_path: Path to evaluation results JSON file
        """
        eval_file = Path(eval_file_path)

        if not eval_file.exists():
            console.print(f"[red]Error: Evaluation file not found: {eval_file}[/red]")
            sys.exit(1)

        console.print("[bold green]Displaying Saved Evaluation Results[/bold green]\n")
        console.print(f"[cyan]File: {eval_file}[/cyan]\n")

        # Load evaluation data
        with open(eval_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Display metadata
        console.print(f"[blue]Timestamp: {data.get('timestamp', 'N/A')}[/blue]")
        console.print(f"[blue]Test Cases: {data.get('total_test_cases', 0)}[/blue]")
        if data.get('raw_responses_file'):
            console.print(f"[blue]Raw Responses: {data['raw_responses_file']}[/blue]")
        console.print()

        # Display evaluation results
        evaluation_results = data.get("evaluations", [])
        self.print_summary(evaluation_results)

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
                # Basic response validator results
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

            elif "average_scores" in summary:
                # LLM judge results - create new table with different structure
                avg_scores = summary["average_scores"]

                # Create a new table specifically for LLM judge scores
                llm_table = Table(show_header=True, header_style="bold magenta")
                llm_table.add_column("Dimension", style="cyan")
                llm_table.add_column("Score (1-5)", justify="right")

                for dimension in ["relevance", "educational", "language", "engagement"]:
                    if dimension in avg_scores:
                        score = avg_scores[dimension]
                        # Color code: red < 3, yellow 3-3.9, green >= 4
                        color = "red" if score < 3 else "yellow" if score < 4 else "green"
                        llm_table.add_row(
                            dimension.capitalize(),
                            f"[{color}]{score:.2f}[/{color}]"
                        )

                # Overall score
                if "overall" in avg_scores:
                    overall = avg_scores["overall"]
                    color = "red" if overall < 3 else "yellow" if overall < 4 else "green"
                    llm_table.add_row(
                        "[bold]Overall[/bold]",
                        f"[bold {color}]{overall:.2f}[/bold {color}]"
                    )

                console.print(llm_table)

                # Show pass rate
                if "pass_rate" in summary:
                    pass_rate = summary["pass_rate"]
                    console.print(f"\n  [green]High Quality (≥4.0): {pass_rate.get('high_quality', 0)}[/green]")
                    console.print(f"  [yellow]Acceptable (3.0-3.9): {pass_rate.get('acceptable', 0)}[/yellow]")
                    console.print(f"  [red]Poor (<3.0): {pass_rate.get('poor', 0)}[/red]")

                console.print()
                continue

            # Check for errors (e.g., if LLM judge failed)
            if "error" in summary:
                console.print(f"[red]✗ Error: {summary['error']}[/red]")
                if "failed_count" in summary:
                    console.print(f"[yellow]  Failed evaluations: {summary['failed_count']}/{eval_result.get('total_responses', 0)}[/yellow]")
                console.print()
                continue

            console.print(table)
            console.print()

    def run(self):
        """Run the full evaluation pipeline: generate responses + evaluate"""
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

        # Generate timestamp for this run
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Step 4: Save raw responses
        raw_file = self.save_raw_responses(responses, timestamp)
        console.print(f"[green]✓ Raw responses saved to: {raw_file}[/green]")

        # Step 5: Run evaluators
        evaluation_results = self.run_evaluators(responses)
        console.print(f"[green]✓ Completed evaluations[/green]")

        # Step 6: Save evaluation results
        eval_file = self.save_evaluation_results(
            evaluation_results,
            len(responses),
            timestamp,
            raw_file
        )
        console.print(f"[green]✓ Evaluation results saved to: {eval_file}[/green]")

        # Step 7: Print summary
        self.print_summary(evaluation_results)

        console.print("[bold green]Evaluation complete![/bold green]\n")

    def run_from_raw(self, raw_file_path: str):
        """Run evaluators on previously saved raw responses"""
        console.print("[bold green]Dutch Language Chatbot - Re-evaluation from Raw Responses[/bold green]\n")

        # Step 1: Load raw responses
        raw_file = Path(raw_file_path)
        console.print(f"[cyan]Loading raw responses from: {raw_file}[/cyan]")
        responses = self.load_raw_responses(raw_file)
        console.print(f"[green]✓ Loaded {len(responses)} raw responses[/green]")

        # Step 2: Run evaluators
        evaluation_results = self.run_evaluators(responses)
        console.print(f"[green]✓ Completed evaluations[/green]")

        # Step 3: Save evaluation results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        eval_file = self.save_evaluation_results(
            evaluation_results,
            len(responses),
            timestamp,
            raw_file
        )
        console.print(f"[green]✓ Evaluation results saved to: {eval_file}[/green]")

        # Step 4: Print summary
        self.print_summary(evaluation_results)

        console.print("[bold green]Re-evaluation complete![/bold green]\n")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Dutch language chatbot for model drift"
    )
    parser.add_argument(
        "--backend-url",
        default="http://localhost:8000",
        help="URL of the backend API (default: http://localhost:8000)"
    )
    parser.add_argument(
        "--raw-results",
        type=str,
        help="Path to raw results file to re-evaluate (skips model generation)"
    )
    parser.add_argument(
        "--show-results",
        type=str,
        help="Path to evaluation results file to display (just shows summary, no evaluation)"
    )
    parser.add_argument(
        "--no-llm-judge",
        action="store_true",
        help="Disable Groq LLM judge evaluator (enabled by default)"
    )

    args = parser.parse_args()

    runner = EvaluationRunner(
        backend_url=args.backend_url,
        use_llm_judge=not args.no_llm_judge  # Enabled by default, disabled if flag present
    )

    # If show-results is provided, just display the saved evaluation
    if args.show_results:
        runner.display_saved_evaluation(args.show_results)
    # If raw results file is provided, run in re-evaluation mode
    elif args.raw_results:
        runner.run_from_raw(args.raw_results)
    else:
        # Otherwise, run full pipeline (generate + evaluate)
        runner.run()


if __name__ == "__main__":
    main()
