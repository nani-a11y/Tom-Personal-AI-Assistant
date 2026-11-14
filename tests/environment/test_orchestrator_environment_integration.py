"""Integration tests for TomOrchestrator and TomEnvironmentAgent in Stage 11.2."""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest

from openjarvis.automation.permissions import HumanInteractiveToken, PermissionManager
from openjarvis.environment.mock_provider import MockEnvironmentProvider
from openjarvis.environment.models import (
    BooleanConfirmationRejectedError,
    Device,
    DeviceAvailability,
    DeviceCategory,
    DeviceState,
)
from openjarvis.environment.permissions import EnvironmentAuthorizationGate
from openjarvis.environment.registry import DeviceRegistry
from openjarvis.environment.service import EnvironmentService
from openjarvis.orchestration.agents.environment_agent import TomEnvironmentAgent
from openjarvis.orchestration.orchestrator import TomOrchestrator
from openjarvis.orchestration.router import IntentRouter, IntentType
from openjarvis.speech.interruption import CancellationToken
from openjarvis.tools.approval_store import ApprovalStore
from tests.test_token_helper import create_test_token


class TestOrchestratorEnvironmentIntegration(unittest.TestCase):
    """Test smart environment routing, specialist control, voice parity, and authorization gate."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="tom_orch_env_test_")
        self.db_path = os.path.join(self.temp_dir, "approvals.db")
        self.approval_store = ApprovalStore(db_path=self.db_path)
        self.perm_mgr = PermissionManager(approval_store=self.approval_store)
        self.auth_gate = EnvironmentAuthorizationGate(
            permission_manager=self.perm_mgr,
            approval_store=self.approval_store,
        )

        self.router = IntentRouter()
        self.mock_provider = MockEnvironmentProvider()
        self.registry = DeviceRegistry()
        self.service = EnvironmentService(
            providers=[self.mock_provider],
            registry=self.registry,
            auth_gate=self.auth_gate,
            auto_sync=True,
        )
        self.env_agent = TomEnvironmentAgent(
            engine=None,
            environment_service=self.service,
            permission_manager=self.perm_mgr,
        )
        self.orchestrator = TomOrchestrator(
            engine=None,
            router=self.router,
            environment_agent=self.env_agent,
            permission_manager=self.perm_mgr,
        )

    def tearDown(self) -> None:
        self.approval_store.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_intent_routing_environment_queries_and_controls(self) -> None:
        """Verify queries and control actions are classified as SPECIALIST_ENVIRONMENT."""
        queries = [
            "List my connected devices",
            "Show all connected devices",
            "Are the bedroom lights on?",
            "Is the kitchen light on?",
            "What's the temperature in my room?",
            "What's the living room temperature?",
            "Show me all motion sensors",
            "Any motion detected in the hallway?",
            "Is the front door sensor showing open or closed?",
            "Is the balcony door open?",
            # State-changing control queries
            "Turn on the bedroom light.",
            "Turn off the kitchen light.",
            "Set the bedroom light brightness to 40%.",
            "Turn on the living room light.",
            "Dim the bedroom light to 20%.",
        ]
        for q in queries:
            intent, detail = self.router.classify(q)
            self.assertEqual(
                intent,
                IntentType.SPECIALIST_ENVIRONMENT,
                f"Failed to route query '{q}' to SPECIALIST_ENVIRONMENT (got {intent})",
            )

    def test_intent_routing_ambiguous_environment(self) -> None:
        """Verify vague environment requests return AMBIGUOUS with clarification prompt."""
        vague_queries = [
            "check the sensors",
            "check smart home",
            "check devices",
        ]
        for q in vague_queries:
            intent, clarification = self.router.classify(q)
            self.assertEqual(intent, IntentType.AMBIGUOUS)
            self.assertIn("boss", clarification.lower())
            self.assertIn("lights", clarification.lower())

    def test_orchestrator_environment_read_only_query_execution(self) -> None:
        """Verify orchestrator routes read query to agent without requiring authorization."""
        response = self.orchestrator.process_query("Are the bedroom lights on?")
        self.assertIn("boss", response.lower())
        self.assertIn("on", response.lower())
        self.assertIn("bedroom", response.lower())

    def test_orchestrator_unconfirmed_control_query_prompts_authorization(self) -> None:
        """Verify unconfirmed state-changing command returns authorization requirement prompt."""
        response = self.orchestrator.process_query("Turn on the bedroom light.")
        self.assertIn("boss", response.lower())
        self.assertIn("authorization", response.lower())
        self.assertIn("pending action id", response.lower())

    def test_orchestrator_confirmed_control_turn_on(self) -> None:
        """Verify authorized turn_on executes, verifies post-state, and confirms to boss."""
        def confirm_cb(prompt: str, action_id: str = "") -> HumanInteractiveToken:
            return create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type="turn_on",
                target="light.bedroom",
            )

        response = self.orchestrator.process_query(
            "Turn on the bedroom light.",
            confirm_callback=confirm_cb,
        )
        self.assertIn("boss", response.lower())
        self.assertIn("turned on", response.lower())
        self.assertIn("verified", response.lower())

        # Verify post-action state in registry
        light = self.service.get_device("light.bedroom")
        self.assertTrue(light.state.is_on)

    def test_orchestrator_confirmed_control_turn_off(self) -> None:
        """Verify authorized turn_off executes, verifies post-state, and confirms to boss."""
        def confirm_cb(prompt: str, action_id: str = "") -> HumanInteractiveToken:
            return create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type="turn_off",
                target="light.bedroom",
            )

        response = self.orchestrator.process_query(
            "Turn off the bedroom light.",
            confirm_callback=confirm_cb,
        )
        self.assertIn("boss", response.lower())
        self.assertIn("turned off", response.lower())
        self.assertIn("verified", response.lower())

        # Verify post-action state in registry
        light = self.service.get_device("light.bedroom")
        self.assertFalse(light.state.is_on)

    def test_orchestrator_confirmed_control_set_brightness(self) -> None:
        """Verify authorized set_brightness executes, verifies post-state, and confirms to boss."""
        def confirm_cb(prompt: str, action_id: str = "") -> HumanInteractiveToken:
            return create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type="set_brightness",
                target="light.bedroom",
            )

        response = self.orchestrator.process_query(
            "Set the bedroom light brightness to 40%.",
            confirm_callback=confirm_cb,
        )
        self.assertIn("boss", response.lower())
        self.assertIn("40%", response)
        self.assertIn("verified", response.lower())

        # Verify post-action state in registry
        light = self.service.get_device("light.bedroom")
        self.assertEqual(light.state.brightness, 40)
        self.assertTrue(light.state.is_on)

    def test_orchestrator_control_with_direct_token(self) -> None:
        """Verify passing interactive_token directly executes action and verifies."""
        # First register action to get action_id
        from openjarvis.environment.models import DeviceActionRequest
        req = DeviceActionRequest(
            device_id="light.kitchen",
            action_type="turn_on",
            parameters={},
            description="Turn on kitchen light",
        )
        act_id = self.auth_gate.register_action(req)
        token = create_test_token(
            self.perm_mgr,
            action_id=act_id,
            action_type="turn_on",
            target="light.kitchen",
        )

        response = self.orchestrator.process_query(
            "Turn on the kitchen light.",
            interactive_token=token,
        )
        self.assertIn("boss", response.lower())
        self.assertIn("turned on", response.lower())
        self.assertIn("verified", response.lower())

        light = self.service.get_device("light.kitchen")
        self.assertTrue(light.state.is_on)

    def test_orchestrator_boolean_confirmation_callback_rejected(self) -> None:
        """Verify returning boolean True from confirm_callback raises BooleanConfirmationRejectedError."""
        def bad_cb(prompt: str, action_id: str = "") -> bool:
            return True  # Prohibited boolean bypass

        with self.assertRaises(BooleanConfirmationRejectedError):
            self.orchestrator.process_query(
                "Turn on the bedroom light.",
                confirm_callback=bad_cb,
            )

    def test_orchestrator_token_replay_rejected(self) -> None:
        """Verify replaying an already consumed token fails closed."""
        issued_tokens: list[HumanInteractiveToken] = []

        def confirm_cb(prompt: str, action_id: str = "") -> HumanInteractiveToken:
            tok = create_test_token(
                self.perm_mgr,
                action_id=action_id,
                action_type="turn_off",
                target="light.bedroom",
            )
            issued_tokens.append(tok)
            return tok

        # First run succeeds
        resp1 = self.orchestrator.process_query(
            "Turn off the bedroom light.",
            confirm_callback=confirm_cb,
        )
        self.assertIn("turned off", resp1.lower())
        self.assertEqual(len(issued_tokens), 1)
        consumed_tok = issued_tokens[0]

        # Replay attempt fails closed
        resp2 = self.orchestrator.process_query(
            "Turn off the bedroom light.",
            interactive_token=consumed_tok,
        )
        self.assertIn("rejected", resp2.lower())

    def test_orchestrator_offline_device_control(self) -> None:
        """Verify attempting to control an offline device informs the boss."""
        # Add offline light
        offline_light = Device(
            device_id="light.balcony",
            name="Balcony Lantern",
            category=DeviceCategory.LIGHT,
            availability=DeviceAvailability.OFFLINE,
            provider_id="mock_provider",
        )
        self.service.registry.register_device(offline_light)

        response = self.orchestrator.process_query("Turn on the balcony light.")
        self.assertIn("boss", response.lower())
        self.assertIn("offline", response.lower())

    def test_orchestrator_unsupported_device_control(self) -> None:
        """Verify attempting to control a non-light device reports lighting restriction."""
        res = self.env_agent.execute_pipeline("Turn on the front door.")
        self.assertFalse(res.success)
        self.assertIn("boss", res.message.lower())
        self.assertIn("restricted to lighting", res.message.lower())

    def test_voice_mode_acknowledgment_callback(self) -> None:
        """Verify on_ack callback is invoked in voice mode with canonical environment acknowledgment."""
        acks = []

        def ack_cb(text: str) -> None:
            acks.append(text)

        response = self.orchestrator.process_query(
            "What's the living room temperature?",
            is_voice=True,
            on_ack=ack_cb,
        )
        self.assertGreaterEqual(len(acks), 1)
        self.assertIn("smart environment devices", acks[0].lower())
        self.assertIn("boss", acks[0].lower())
        self.assertIn("boss", response.lower())
        self.assertIn("23.5", response)

    def test_cooperative_cancellation_halts_processing(self) -> None:
        """Verify setting cancellation token immediately halts query processing."""
        token = CancellationToken()
        token.cancel()

        response = self.orchestrator.process_query(
            "Turn on the bedroom light.",
            cancellation_token=token,
        )
        self.assertEqual(response, "Cancelled, boss.")

    def test_agents_status_includes_environment_agent(self) -> None:
        """Verify get_agents_status reports environment agent capabilities and idle status."""
        statuses = self.orchestrator.get_agents_status()
        env_status = next((s for s in statuses if s["name"] == "environment"), None)
        self.assertIsNotNone(env_status)
        assert env_status is not None
        self.assertEqual(env_status["status"], "idle")
        self.assertIn("device_discovery", env_status["tools"])
        self.assertIn("sensor_readings", env_status["tools"])


if __name__ == "__main__":
    unittest.main()
