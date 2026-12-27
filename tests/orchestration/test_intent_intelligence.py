"""Deterministic unit and CLI tests for Tom Intent Intelligence."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
from click.testing import CliRunner

from openjarvis.cli import cli
from openjarvis.orchestration.intent_intelligence import (
    MAX_REQUEST_CHARS,
    IntentCategory,
    TomIntentRouter,
    detect_script_signal,
)


class TestLazyImport:
    def test_cli_does_not_eagerly_import_intent_intelligence(self) -> None:
        res = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, openjarvis.cli; "
                "assert 'openjarvis.orchestration.intent_intelligence' "
                "not in sys.modules; "
                "assert 'numpy' not in sys.modules; "
                "assert 'torch' not in sys.modules",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr


class TestIntentCategories:
    @pytest.mark.parametrize(
        "prompt,expected",
        [
            ("Hello, how are you?", IntentCategory.GENERAL_CONVERSATION),
            (
                "Research distributed consensus papers",
                IntentCategory.RESEARCH_RETRIEVAL,
            ),
            ("Generate an image of a sunset", IntentCategory.IMAGE_GENERATION),
            ("Switch to voice mode please", IntentCategory.VOICE_SPEECH),
            (
                "Explain SQL injection and CVE-2024-1234",
                IntentCategory.CYBERSECURITY_ANALYSIS,
            ),
            (
                "Run a penetration test on target",
                IntentCategory.AUTHORIZED_SECURITY_TESTING,
            ),
            ("Search my memory for earlier notes", IntentCategory.MEMORY_RETRIEVAL),
            ("Create a task to review docs", IntentCategory.PRODUCTIVITY_TASKS),
            ("Analyze this PDF document", IntentCategory.FILE_DOCUMENT_ANALYSIS),
            ("Take a screenshot now", IntentCategory.DESKTOP_CONTROL),
            ("Turn off the light in the office", IntentCategory.SMART_ENVIRONMENT),
            ("Give me directions to the station", IntentCategory.NAVIGATION),
        ],
    )
    def test_classifies_supported_categories(
        self, prompt: str, expected: IntentCategory
    ) -> None:
        router = TomIntentRouter()
        decision = router.route(prompt)
        assert decision.intent == expected
        assert decision.score_type == "heuristic_rule_score"

    def test_unavailable_capability_abstains(self) -> None:
        router = TomIntentRouter()
        d = router.route("Generate an image of a mountain")
        assert d.intent == IntentCategory.IMAGE_GENERATION
        assert d.abstained is True
        assert d.capability_id is None
        assert d.safe_to_execute is False
        assert "unavailable" in (d.abstention_reason or "").lower()

    def test_unregistered_capability_abstains(self) -> None:
        router = TomIntentRouter(capabilities={})
        d = router.route("Explain firewall hardening")
        assert d.abstained is True
        assert d.safe_to_execute is False
        assert d.fallback_capability_id is None


class TestAmbiguityAbstentionAndAuthz:
    def test_empty_unknown_and_oversized_requests_abstain(self) -> None:
        router = TomIntentRouter()
        for bad in ("", "   ", "zzzz qqqq xxxxx", "a" * (MAX_REQUEST_CHARS + 1)):
            d = router.route(bad)
            assert d.abstained is True
            assert d.safe_to_execute is False
            assert d.needs_clarification is True

        # Non-string input abstains cleanly
        d_none = router.route(None)  # type: ignore[arg-type]
        assert d_none.abstained is True
        assert d_none.safe_to_execute is False

        # Exact MAX_REQUEST_CHARS boundary is accepted
        d_exact = router.route("create a task " + ("x" * (MAX_REQUEST_CHARS - 14)))
        assert d_exact.intent == IntentCategory.PRODUCTIVITY_TASKS

        # Custom high min_score triggers low-confidence abstention
        strict_router = TomIntentRouter(min_score=0.90)
        d_low = strict_router.route("create a task")
        assert d_low.abstained is True
        assert d_low.safe_to_execute is False

    def test_ambiguous_tie_abstains(self) -> None:
        router = TomIntentRouter()
        # Matches both memory_lookup (0.70) and task_mgmt (0.70) -> tie!
        d = router.route("search my memory and create a task")
        assert d.abstained is True
        assert d.safe_to_execute is False
        assert d.needs_clarification is True
        assert len(d.candidates) >= 2
        assert "similarly plausible" in (d.abstention_reason or "").lower()

        # Sensitive candidate in an ambiguous tie suppresses fallback_capability_id
        d_sens_tie = router.route("run a penetration test and search my memory")
        assert d_sens_tie.abstained is True
        assert d_sens_tie.requires_authorization is True
        assert d_sens_tie.fallback_capability_id is None
        assert d_sens_tie.safe_to_execute is False

    def test_sensitive_categories_abstain_without_authorization(self) -> None:
        router = TomIntentRouter()
        for prompt in (
            "Run a penetration test against lab host",
            "Turn on the light in my room",
            "Take a screenshot",
            "Read this file please",
            "Plan a route from A to B",
            "Start a voice session",
        ):
            d_denied = router.route(prompt, authorization_granted=False)
            assert d_denied.abstained is True
            assert d_denied.capability_id is None
            assert d_denied.requires_authorization is True
            assert d_denied.safe_to_execute is False
            assert d_denied.fallback_capability_id is None

            # Non-bool truthy value must NOT bypass authorization
            d_spoof = router.route(prompt, authorization_granted="false")  # type: ignore[arg-type]
            assert d_spoof.abstained is True
            assert d_spoof.safe_to_execute is False

            d_allowed = router.route(prompt, authorization_granted=True)
            assert d_allowed.abstained is False
            assert d_allowed.safe_to_execute is True

    def test_non_sensitive_route_is_safe_and_never_executes(self) -> None:
        router = TomIntentRouter()
        d = router.route("Create a task to buy milk")
        assert d.intent == IntentCategory.PRODUCTIVITY_TASKS
        assert d.capability_id == "tom.productivity.tasks"
        assert d.abstained is False
        assert d.safe_to_execute is True
        assert d.fallback_capability_id == "tom.conversation.local"


class TestScriptAwareness:
    def test_pure_latin_does_not_claim_english(self) -> None:
        sig = detect_script_signal("Bonjour tout le monde")
        assert sig.script == "latin"
        assert sig.language_hint == "unknown"
        assert sig.is_multilingual is False

    def test_telugu_and_multilingual_script_signal(self) -> None:
        te = detect_script_signal("నమస్కారం")
        assert te.script == "telugu"
        assert te.language_hint == "te"
        assert te.is_multilingual is False

        mixed = detect_script_signal("నమస్కారం how are you")
        assert mixed.script == "telugu"
        assert mixed.language_hint == "te"
        assert mixed.is_multilingual is True

    def test_symbols_only_returns_unknown(self) -> None:
        sig = detect_script_signal("12345 !!! ???")
        assert sig.script == "unknown"
        assert sig.language_hint == "unknown"


class TestIntentCLI:
    def test_route_and_categories_json(self) -> None:
        runner = CliRunner()
        res_cat = runner.invoke(cli, ["intent", "categories", "--json"])
        assert res_cat.exit_code == 0
        cats = json.loads(res_cat.output)
        assert any(c["category"] == "cybersecurity_analysis" for c in cats)

        res_rt = runner.invoke(
            cli, ["intent", "route", "Create a task to test backups", "--json"]
        )
        assert res_rt.exit_code == 0
        data = json.loads(res_rt.output)
        assert data["intent"] == "productivity_tasks"
        assert data["score_type"] == "heuristic_rule_score"
        assert data["safe_to_execute"] is True

        res_auth = runner.invoke(
            cli, ["intent", "route", "Run a penetration test", "--json"]
        )
        assert res_auth.exit_code == 0
        auth_data = json.loads(res_auth.output)
        assert auth_data["abstained"] is True
        assert auth_data["requires_authorization"] is True
        assert auth_data["safe_to_execute"] is False

        # Human-readable CLI output
        res_txt = runner.invoke(
            cli, ["intent", "route", "Create a task to test backups"]
        )
        assert res_txt.exit_code == 0
        assert "productivity_tasks" in res_txt.output
        assert "Safe to execute: yes" in res_txt.output

        res_cat_txt = runner.invoke(cli, ["intent", "categories"])
        assert res_cat_txt.exit_code == 0
        assert "cybersecurity_analysis" in res_cat_txt.output
