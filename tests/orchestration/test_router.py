"""Unit tests for IntentRouter in Tom multi-agent orchestration."""

import unittest

from openjarvis.orchestration.router import IntentRouter, IntentType


class TestIntentRouter(unittest.TestCase):
    """Test classification and routing accuracy across query types."""

    def setUp(self) -> None:
        self.router = IntentRouter()

    def test_ambiguous_queries_trigger_clarification(self) -> None:
        cases = [
            ("research that", "What specific topic or question would you like me to research for you, boss?"),
            ("Tom, please fix it", "Which file or bug would you like me to analyze and fix, boss? Please specify the script or error."),
            ("can you run tests", "Which test suite or repository path should I run tests on, boss?"),
            ("run diagnostics", "Would you like a general system health check, or should I triage a specific resource like CPU or memory, boss?"),
        ]
        for query, expected_prompt in cases:
            with self.subTest(query=query):
                intent, prompt = self.router.classify(query)
                self.assertEqual(intent, IntentType.AMBIGUOUS)
                self.assertEqual(prompt, expected_prompt)

    def test_coding_queries_route_to_coding_specialist(self) -> None:
        queries = [
            "analyze this python script for syntax bugs",
            "review the code in src/openjarvis/core.py",
            "run unit tests on the automation module",
            "refactor this function to improve performance",
            "write a patch for the IndexError in parser.py",
            "check git diff to see recent changes",
            "audit the repository for PEP 8 compliance",
        ]
        for query in queries:
            with self.subTest(query=query):
                intent, _ = self.router.classify(query)
                self.assertEqual(intent, IntentType.SPECIALIST_CODING)

    def test_research_queries_route_to_research_specialist(self) -> None:
        queries = [
            "research the latest findings on quantum computing algorithms",
            "look up information on Apache Iceberg metadata tables",
            "summarize documentation in docs/architecture/overview.md",
            "gather evidence on zero-shot reasoning latency",
            "what is the latest research on low-bit model quantization",
            "deep dive into vector search indexing algorithms",
        ]
        for query in queries:
            with self.subTest(query=query):
                intent, _ = self.router.classify(query)
                self.assertEqual(intent, IntentType.SPECIALIST_RESEARCH)

    def test_system_queries_route_to_system_specialist(self) -> None:
        queries = [
            "diagnose why the system is running so slow today",
            "why is my laptop fan spinning so loud and cpu spiking high",
            "triage memory usage and check memory hogs",
            "analyze system health and top processes consuming ram",
            "investigate high load on the host",
        ]
        for query in queries:
            with self.subTest(query=query):
                intent, _ = self.router.classify(query)
                self.assertEqual(intent, IntentType.SPECIALIST_SYSTEM)

    def test_fast_path_queries_route_to_fast_path(self) -> None:
        queries = [
            "what is the current time",
            "what's today's date",
            "what day of the week is it",
            "what is my battery percentage",
            "remind me tomorrow at 9 AM to review the pull request",
            "list my active tasks",
        ]
        for query in queries:
            with self.subTest(query=query):
                intent, _ = self.router.classify(query)
                self.assertEqual(intent, IntentType.FAST_PATH)

    def test_direct_conversational_queries_route_to_tom_core(self) -> None:
        queries = [
            "Hey Tom, how are you doing today?",
            "What do you think of Python compared to Rust?",
            "Do you remember my preferred code style?",
            "Tell me an interesting technology fact.",
        ]
        for query in queries:
            with self.subTest(query=query):
                intent, _ = self.router.classify(query)
                self.assertEqual(intent, IntentType.DIRECT)


if __name__ == "__main__":
    unittest.main()
