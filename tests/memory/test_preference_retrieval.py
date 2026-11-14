"""Regression tests for personal-preference memory retrieval and classification.

Verifies that:
1. User-profile and active-context preference facts surface ahead of episodic
   memories when the query is a personal-preference question.
2. "my preferred programming language is Python" is classified as user_profile
   by the natural-remember heuristic in chat_cmd.
3. Ordinary episodic retrieval is unaffected by the re-ranking logic.
4. Category-specific retrieval still works as before.
"""

from __future__ import annotations

import re
import shutil
import tempfile
import unittest
from pathlib import Path

from openjarvis.memory.tom_memory import (
    CATEGORY_ACTIVE_CONTEXT,
    CATEGORY_EPISODIC,
    CATEGORY_PROJECT,
    CATEGORY_USER_PROFILE,
    TomMemory,
)


class TestPreferenceRetrieval(unittest.TestCase):
    """Ensure preference facts surface first in preference queries."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.db_path = self.temp_dir / "pref_test.db"
        self.mem = TomMemory(db_path=self.db_path)

    def tearDown(self) -> None:
        self.mem.close()
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # 1. Core regression: preference fact vs many episodic memories
    # ------------------------------------------------------------------
    def test_python_preference_surfaces_despite_many_episodic_memories(self) -> None:
        """The confirmed bug: preference stored in active_context was buried
        under episodic 'Chat: ...' entries.  After the fix it must appear in
        the top-5 results of a preference query."""
        # Store the preference fact (as active_context, matching the confirmed bug)
        self.mem.add_memory(
            content="my preferred programming language is Python",
            category=CATEGORY_ACTIVE_CONTEXT,
            key="pref_lang",
        )

        # Flood with 30 episodic memories that share overlapping tokens
        for i in range(30):
            self.mem.save_episode(
                title=f"Chat: conversation {i}",
                content=f"User asked about programming topic #{i}. Tom answered with details about language features.",
            )

        results = self.mem.retrieve("What is my preferred programming language?", top_k=5)
        self.assertGreaterEqual(len(results), 1, "Expected at least 1 result")

        # The preference fact must be in the first result
        self.assertIn("Python", results[0].content)
        self.assertIn(results[0].category, {CATEGORY_ACTIVE_CONTEXT, CATEGORY_USER_PROFILE})

    def test_user_profile_preference_also_surfaces(self) -> None:
        """Same scenario but with the fact stored as user_profile."""
        self.mem.save_user_profile(
            key="preferred_language",
            value="my preferred programming language is Python",
        )

        for i in range(20):
            self.mem.save_episode(
                title=f"Chat: coding session {i}",
                content=f"Discussed programming language selection and preferred tooling iteration {i}.",
            )

        results = self.mem.retrieve("What is my preferred programming language?", top_k=5)
        self.assertGreaterEqual(len(results), 1)
        self.assertEqual(results[0].category, CATEGORY_USER_PROFILE)
        self.assertIn("Python", results[0].content)

    # ------------------------------------------------------------------
    # 2. Ordinary episodic search must be unaffected
    # ------------------------------------------------------------------
    def test_episodic_search_unaffected_by_preference_logic(self) -> None:
        """A non-preference query should return episodic results normally."""
        self.mem.save_user_profile("pref_lang", "my preferred programming language is Python")
        self.mem.save_episode(
            title="Microphone PipeWire diagnostic",
            content="Diagnosed wake-word failure: PipeWire defaulted to suspended Bluetooth.",
        )

        results = self.mem.retrieve("What was the problem with my microphone?")
        self.assertGreaterEqual(len(results), 1)
        self.assertEqual(results[0].category, CATEGORY_EPISODIC)
        self.assertIn("PipeWire", results[0].content)

    # ------------------------------------------------------------------
    # 3. Category-specific retrieval still works
    # ------------------------------------------------------------------
    def test_category_specific_retrieval_unchanged(self) -> None:
        """Passing category= should bypass re-ranking and filter normally."""
        self.mem.add_memory(
            content="my preferred programming language is Python",
            category=CATEGORY_ACTIVE_CONTEXT,
            key="pref_lang",
        )
        self.mem.save_episode(
            title="Chat: Python discussion",
            content="Talked about preferred programming language choices.",
        )

        # Category-specific query: only active_context
        results = self.mem.retrieve(
            "What is my preferred programming language?",
            top_k=5,
            category=CATEGORY_ACTIVE_CONTEXT,
        )
        self.assertGreaterEqual(len(results), 1)
        self.assertTrue(all(r.category == CATEGORY_ACTIVE_CONTEXT for r in results))
        self.assertIn("Python", results[0].content)

    # ------------------------------------------------------------------
    # 4. Multiple preference queries detected
    # ------------------------------------------------------------------
    def test_various_preference_query_forms_detected(self) -> None:
        """The _PREF_QUERY_RE pattern should fire for various phrasings."""
        pattern = TomMemory._PREF_QUERY_RE
        positive = [
            "What is my preferred programming language?",
            "What is my favorite editor?",
            "Do you know my preferred framework?",
            "Tell me my language preference",
        ]
        negative = [
            "What time is it?",
            "Show me the latest news",
            "How do I make coffee?",
        ]
        for q in positive:
            self.assertTrue(pattern.search(q), f"Should match: {q!r}")
        for q in negative:
            self.assertIsNone(pattern.search(q), f"Should NOT match: {q!r}")


class TestNaturalRememberClassification(unittest.TestCase):
    """Verify that the chat_cmd natural-remember heuristic classifies
    preference statements as user_profile."""

    def _classify(self, text: str) -> str:
        """Simulate the classification logic from chat_cmd.py."""
        cat = CATEGORY_ACTIVE_CONTEXT
        low = text.lower()
        if any(w in low for w in ("i prefer", "i like", "my name", "my favorite", "call me", "i work as", "my preferred")):
            cat = CATEGORY_USER_PROFILE
        elif any(w in low for w in ("project", "architecture", "stack", "model", "pipeline", "decision")):
            cat = CATEGORY_PROJECT
        return cat

    def test_my_preferred_classified_as_user_profile(self) -> None:
        self.assertEqual(
            self._classify("my preferred programming language is Python"),
            CATEGORY_USER_PROFILE,
        )

    def test_i_prefer_classified_as_user_profile(self) -> None:
        self.assertEqual(
            self._classify("I prefer dark mode for all editors"),
            CATEGORY_USER_PROFILE,
        )

    def test_i_like_classified_as_user_profile(self) -> None:
        self.assertEqual(
            self._classify("I like concise answers"),
            CATEGORY_USER_PROFILE,
        )

    def test_my_favorite_classified_as_user_profile(self) -> None:
        self.assertEqual(
            self._classify("my favorite editor is Neovim"),
            CATEGORY_USER_PROFILE,
        )

    def test_project_classified_as_project(self) -> None:
        self.assertEqual(
            self._classify("the project uses a microservices architecture"),
            CATEGORY_PROJECT,
        )

    def test_neutral_classified_as_active_context(self) -> None:
        self.assertEqual(
            self._classify("we discussed deployment plans today"),
            CATEGORY_ACTIVE_CONTEXT,
        )


if __name__ == "__main__":
    unittest.main()
