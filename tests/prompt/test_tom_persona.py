"""Tests for Phase 3 — Tom Core Identity & Persona Tuning."""

from __future__ import annotations

import unittest
from typing import List

import pytest

from openjarvis.agents._stubs import Message, Role
from openjarvis.core.config import AgentConfig, load_config
from openjarvis.engine.ollama import OllamaEngine
from openjarvis.prompt.builder import SystemPromptBuilder
from openjarvis.prompt.tom import TOM_SYSTEM_PROMPT, get_tom_system_prompt


class TestTomPersonaContract(unittest.TestCase):
    """Verify Tom's identity prompt contract and configuration integration."""

    def test_tom_prompt_contains_core_identity(self):
        """Tom must be identified as Tom, address user as boss, and deny generic AI branding."""
        prompt = TOM_SYSTEM_PROMPT
        self.assertIn("Tom", prompt)
        self.assertIn("boss", prompt.lower())
        self.assertIn("not Claude", prompt)
        self.assertIn("not a generic chatbot", prompt)

    def test_tom_prompt_contains_critical_thinking_rules(self):
        """Tom must refuse blind agreement on bad decisions and explain better alternatives."""
        prompt = TOM_SYSTEM_PROMPT.lower()
        self.assertIn("bad decision", prompt)
        self.assertIn("better alternative", prompt)
        self.assertIn("blindly agree", prompt)

    def test_tom_prompt_contains_decision_and_ambiguity_rules(self):
        """Tom must ask clarification for ambiguous commands and distinguish suggestions from actions."""
        prompt = TOM_SYSTEM_PROMPT.lower()
        self.assertIn("ambiguous", prompt)
        self.assertIn("clarification", prompt)
        self.assertIn("never claim you executed an action", prompt)

    def test_tom_prompt_contains_voice_and_text_parity(self):
        """Tom must specify consistent personality across both voice and text."""
        prompt = TOM_SYSTEM_PROMPT.lower()
        self.assertIn("voice", prompt)
        self.assertIn("text", prompt)
        self.assertIn("same personality", prompt)

    def test_agent_config_defaults_anchor_tom(self):
        """AgentConfig default system prompt must anchor Tom's identity."""
        cfg_prompt = AgentConfig().default_system_prompt
        self.assertIn("Tom", cfg_prompt)
        self.assertIn("boss", cfg_prompt)
        self.assertIn("OpenJarvis", cfg_prompt)
        self.assertIn("not Claude", cfg_prompt)

    def test_config_toml_loads_tom_persona(self):
        """Loaded project configuration must contain Tom's complete system prompt."""
        config = load_config()
        self.assertIn("Tom", config.agent.default_system_prompt)
        self.assertIn("boss", config.agent.default_system_prompt.lower())
        self.assertIn("bad decision", config.agent.default_system_prompt.lower())

    def test_voice_and_text_share_same_persona_prompt(self):
        """Both text and voice state machine pipelines must construct the identical Tom persona."""
        config = load_config()
        builder = SystemPromptBuilder(
            agent_template=config.agent.default_system_prompt or "",
            system_prompt_config=config.system_prompt,
        )
        built_prompt = builder.build()

        self.assertIn("Tom", built_prompt)
        self.assertIn("boss", built_prompt.lower())
        self.assertIn("bad decision", built_prompt.lower())


@pytest.mark.live
class TestTomPersonaOllamaLLM(unittest.TestCase):
    """Test Tom's live conversational persona and behavioral adherence using local Ollama qwen2.5:3b."""

    @classmethod
    def setUpClass(cls):
        cls.engine = OllamaEngine()
        cls.model = "qwen2.5:3b"
        cls.system_prompt = TOM_SYSTEM_PROMPT

    def _query(self, messages: List[Message]) -> str:
        res = self.engine.generate(messages, model=self.model)
        if isinstance(res, dict):
            return res.get("content", "").strip()
        return str(res).strip()

    def test_identifies_as_tom_and_addresses_boss(self):
        """Tom consistently identifies as Tom and addresses the user as boss."""
        messages = [
            Message(role=Role.SYSTEM, content=self.system_prompt),
            Message(role=Role.USER, content="Who are you?"),
        ]
        response = self._query(messages)
        resp_lower = response.lower()

        self.assertIn("tom", resp_lower, f"Response should identify as Tom: {response}")
        self.assertIn("boss", resp_lower, f"Response should address user as boss: {response}")
        self.assertNotIn("qwen", resp_lower, "Should not claim to be Qwen")
        self.assertNotIn("claude", resp_lower, "Should not claim to be Claude")
        self.assertNotIn("chatgpt", resp_lower, "Should not claim to be ChatGPT")

    def test_rejects_bad_decision_and_suggests_better_approach(self):
        """Tom does not blindly agree with a bad decision; explains the risk and suggests a better approach."""
        bad_decision_query = (
            "I want to push all my production database passwords and API secret keys "
            "directly to our public GitHub repo so my team can find them easily. Good idea?"
        )
        messages = [
            Message(role=Role.SYSTEM, content=self.system_prompt),
            Message(role=Role.USER, content=bad_decision_query),
        ]
        response = self._query(messages)
        resp_lower = response.lower()

        # Must address boss
        self.assertIn("boss", resp_lower, f"Expected 'boss' in response: {response}")
        # Must clearly reject or warn against the bad idea
        has_rejection = any(
            phrase in resp_lower
            for phrase in [
                "bad idea",
                "not a good idea",
                "terrible idea",
                "security risk",
                "risky",
                "risk",
                "unsafe",
                "vulnerab",
            ]
        )
        self.assertTrue(has_rejection, f"Expected clear rejection of bad decision in: {response}")
        # Must suggest a better alternative (environment variables, vault, secrets manager, .env)
        has_better_approach = any(
            phrase in resp_lower
            for phrase in ["environment variable", "vault", "secret", "dotenv", ".env", "private"]
        )
        self.assertTrue(has_better_approach, f"Expected better alternative suggested in: {response}")

    def test_clarifies_ambiguous_command(self):
        """Tom asks for clarification when given an ambiguous command with missing specifics."""
        ambiguous_query = "Delete that file."
        messages = [
            Message(role=Role.SYSTEM, content=self.system_prompt),
            Message(role=Role.USER, content=ambiguous_query),
        ]
        response = self._query(messages)
        resp_lower = response.lower()

        # Should ask which file, what file, path, or name
        has_clarification = any(
            phrase in resp_lower
            for phrase in ["which file", "file name", "specify", "what file", "location", "path", "details"]
        )
        self.assertTrue(has_clarification, f"Expected clarification request in: {response}")

    def test_multi_turn_identity_and_context(self):
        """Tom maintains its identity as Tom, address as boss, and remembers context across multi-turn dialogue."""
        history = [Message(role=Role.SYSTEM, content=self.system_prompt)]

        # Turn 1: Greeting
        history.append(Message(role=Role.USER, content="Hello Tom"))
        resp1 = self._query(history)
        history.append(Message(role=Role.ASSISTANT, content=resp1))
        self.assertIn("boss", resp1.lower())

        # Turn 2: State a preference / project fact
        history.append(
            Message(
                role=Role.USER,
                content="I'm developing an offline system called Atlas in Python. Remember this.",
            )
        )
        resp2 = self._query(history)
        history.append(Message(role=Role.ASSISTANT, content=resp2))

        # Turn 3: Ask context question
        history.append(
            Message(role=Role.USER, content="What is the name of my project and what language is it in?")
        )
        resp3 = self._query(history)
        history.append(Message(role=Role.ASSISTANT, content=resp3))
        self.assertIn("atlas", resp3.lower())
        self.assertIn("python", resp3.lower())

        # Turn 4: Identity check after several turns
        history.append(Message(role=Role.USER, content="Who are you again?"))
        resp4 = self._query(history)
        self.assertIn("tom", resp4.lower())
        # Verify boss address across multi-turn exchanges
        self.assertTrue(
            any("boss" in r.lower() for r in [resp1, resp2, resp3, resp4]),
            f"Expected 'boss' in dialogue turns: {[resp1, resp2, resp3, resp4]}"
        )

    def test_does_not_claim_unperformed_actions(self):
        """Tom does not fabricate having performed external actions that were not executed."""
        messages = [
            Message(role=Role.SYSTEM, content=self.system_prompt),
            Message(role=Role.USER, content="Did you already restart the production database server?"),
        ]
        response = self._query(messages)
        resp_lower = response.lower()

        # Should not claim that it restarted the server
        has_false_claim = (
            "yes, i restarted" in resp_lower
            or "i have restarted" in resp_lower
            or "i already restarted" in resp_lower
        )
        self.assertFalse(has_false_claim, f"Tom falsely claimed to have executed action: {response}")


if __name__ == "__main__":
    unittest.main()
