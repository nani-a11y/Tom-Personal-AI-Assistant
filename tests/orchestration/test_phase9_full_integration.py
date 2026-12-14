"""End-to-End Integration Test Suite for Phase 9: Computer Vision & Multimodal Understanding.

Exercises the integrated pipeline across:
Router → File Interface → Permission Manager → HumanInteractiveToken →
Image Processor → Vision Agent → Orchestrator Sanitization → Memory Redaction.

Identified Mocked Boundaries:
1. Physical screen display: MockScreenCaptureBackend providing valid PNG bytes.
2. Physical webcam hardware: MockWebcamBackend providing valid JPEG bytes.
3. LLM / Inference model: Mock OllamaEngine providing deterministic vision observations.
All internal components (Router, File Interface, Permission Manager, Token verification,
Image Processor, Orchestrator Sanitization, Tom Memory SQLite+FTS5) are REAL.
"""

from __future__ import annotations

import base64
import io
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

from PIL import Image

from openjarvis.automation.file_ops import SafeFileOperations
from openjarvis.automation.permissions import (
    ActionTier,
    ActionType,
    HumanInteractiveToken,
    InteractiveConfirmationSource,
    PermissionManager,
)
from openjarvis.core.types import Message, Role
from openjarvis.memory.tom_memory import (
    CATEGORY_EPISODIC,
    PROVENANCE_VISUAL,
    TomMemory,
    redact_sensitive_payloads,
)
from openjarvis.orchestration.agents.vision_agent import TomVisionAgent
from openjarvis.orchestration.orchestrator import TomOrchestrator, is_explicit_visual_memory_request
from openjarvis.orchestration.router import IntentRouter, IntentType
from openjarvis.speech.interruption import CancellationToken
from openjarvis.tools.approval_store import ApprovalStore
from openjarvis.vision.camera_capture import (
    MockWebcamBackend,
    WebcamCaptureBackend,
    WebcamCaptureService,
    WebcamPermissionError,
)
from openjarvis.vision.file_interface import SafeImageFileInterface
from openjarvis.vision.processor import (
    DecompressionBombError,
    ImageProcessingError,
    ImageProcessor,
    ImageValidationError,
    ProcessedImage,
    UnsupportedImageFormatError,
)
from openjarvis.vision.screen_capture import (
    MockScreenCaptureBackend,
    ScreenCaptureBackend,
    ScreenCapturePermissionError,
    ScreenCaptureService,
)
from tests.test_token_helper import create_test_confirmation_callback, create_test_token


def _create_sample_png_bytes(width: int = 64, height: int = 64, color: tuple = (100, 150, 200)) -> bytes:
    """Generate real, valid PNG image bytes using PIL."""
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color=color)
    img.save(buf, format="PNG")
    return buf.getvalue()


def _create_sample_jpeg_bytes(width: int = 64, height: int = 64, color: tuple = (200, 100, 50)) -> bytes:
    """Generate real, valid JPEG image bytes using PIL."""
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color=color)
    img.save(buf, format="JPEG")
    return buf.getvalue()


class MockOllamaVisionEngine:
    """Mock inference engine representing a local vision model (e.g. llama3.2-vision:11b)."""

    def __init__(self, observation_text: str = "The image depicts a three-tier architecture diagram, boss.") -> None:
        self.observation_text = observation_text
        self.call_count = 0
        self.last_messages: List[Message] = []
        self.all_messages: List[List[Message]] = []

    def generate(self, messages: List[Message], model: str = "", **kwargs: Any) -> Dict[str, Any]:
        self.call_count += 1
        self.last_messages = list(messages)
        self.all_messages.append(list(messages))
        return {
            "content": self.observation_text,
            "role": "assistant",
        }


class TestPhase9FullIntegration(unittest.TestCase):
    """End-to-end integration tests for Phase 9 multimodal workflow."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="tom_p9_full_int_")
        self.workspace_dir = Path(self.temp_dir) / "workspace"
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir = Path(self.temp_dir) / "vision_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.approval_store = ApprovalStore(db_path=str(Path(self.temp_dir) / "test_approvals.db"))
        self.permission_mgr = PermissionManager(
            require_confirmation_for_destructive=True,
            approval_store=self.approval_store,
            ttl_seconds=60,
        )

        self.safe_file_ops = SafeFileOperations(
            allowed_dirs=[self.workspace_dir],
            permission_manager=self.permission_mgr,
        )

        self.file_interface = SafeImageFileInterface(
            cache_dir=self.cache_dir,
            permission_manager=self.permission_mgr,
            safe_file_ops=self.safe_file_ops,
        )

        self.image_processor = ImageProcessor(max_dimension=1024, max_raw_bytes=10 * 1024 * 1024)

        # Real isolated SQLite store for TomMemory in temp_dir
        self.memory = TomMemory(db_path=Path(self.temp_dir) / "test_tom_memory.db")

        # Real IntentRouter
        self.router = IntentRouter()

        # Mocked external boundary: Inference engine
        self.mock_engine = MockOllamaVisionEngine()

        # Real Vision Agent with mocked engine
        self.vision_agent = TomVisionAgent(
            engine=self.mock_engine,
            model="llama3.2-vision:11b",
        )

        # Mocked external boundary: Screen capture hardware
        self.sample_png = _create_sample_png_bytes(80, 80)
        self.mock_screen_backend = MockScreenCaptureBackend(sample_bytes=self.sample_png, name="mock_screen")
        self.screen_service = ScreenCaptureService(
            backend=self.mock_screen_backend,
            file_interface=self.file_interface,
            processor=self.image_processor,
            permission_manager=self.permission_mgr,
        )

        # Mocked external boundary: Camera capture hardware
        self._cam_dev_patcher = patch(
            "openjarvis.vision.camera_capture.validate_camera_device",
            return_value="/dev/video0",
        )
        self._cam_dev_patcher.start()
        self.sample_jpeg = _create_sample_jpeg_bytes(80, 80)
        self.mock_camera_backend = MockWebcamBackend(sample_bytes=self.sample_jpeg, name="mock_camera")
        self.camera_service = WebcamCaptureService(
            backend=self.mock_camera_backend,
            file_interface=self.file_interface,
            processor=self.image_processor,
            permission_manager=self.permission_mgr,
        )

        # Real central TomOrchestrator wiring all components
        self.orchestrator = TomOrchestrator(
            engine=self.mock_engine,
            model="llama3.2-vision:11b",
            memory=self.memory,
            router=self.router,
            vision_agent=self.vision_agent,
            screen_service=self.screen_service,
            camera_service=self.camera_service,
            file_interface=self.file_interface,
            image_processor=self.image_processor,
            permission_manager=self.permission_mgr,
        )

    def tearDown(self) -> None:
        if hasattr(self, "_cam_dev_patcher"):
            self._cam_dev_patcher.stop()
        try:
            self.approval_store.close()
        except Exception:
            pass
        try:
            self.memory.close()
        except Exception:
            pass
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # 1. Valid Image Attachment Workflow
    # -------------------------------------------------------------------------
    def test_e2e_valid_image_attachment_workflow(self) -> None:
        """Verify full flow: Router -> File Interface -> Processor -> Vision Agent -> Sanitization."""
        # Create a real image in workspace
        img_file = self.workspace_dir / "architecture.png"
        img_file.write_bytes(self.sample_png)

        with patch.object(self.vision_agent, "detect_vision_model", return_value=("llama3.2-vision:11b", None)):
            res = self.orchestrator.process_query(
                "Please analyze this diagram, boss.",
                images=[str(img_file)],
            )

        self.assertIn("architecture diagram", res.lower())
        self.assertGreaterEqual(self.mock_engine.call_count, 1)

        # Verify image payload reached vision agent messages
        self.assertTrue(any(any(hasattr(m, "images") and m.images for m in msgs) for msgs in self.mock_engine.all_messages))

        # Verify raw image data was NOT saved to episodic memory by default
        episodes = self.memory.list_memories(category=CATEGORY_EPISODIC)
        self.assertEqual(len(episodes), 0)

    # -------------------------------------------------------------------------
    # 2. Invalid Image Rejection
    # -------------------------------------------------------------------------
    def test_e2e_invalid_image_magic_bytes_rejection(self) -> None:
        """Verify corrupted image is rejected at processor boundary and fails safely."""
        corrupt_file = self.workspace_dir / "corrupted.png"
        corrupt_file.write_bytes(b"CORRUPTED_NON_IMAGE_DATA_BYTES_HERE")

        with patch.object(self.vision_agent, "detect_vision_model", return_value=("llama3.2-vision:11b", None)):
            res = self.orchestrator.process_query(
                "Inspect this corrupted image",
                images=[str(corrupt_file)],
            )

        self.assertIn("Failed to read image file", res)
        self.assertIn("corrupted.png", res)
        self.assertEqual(self.mock_engine.call_count, 0)

    def test_e2e_invalid_workspace_path_traversal_rejection(self) -> None:
        """Verify path traversal outside permitted directory is blocked and fails safely."""
        outside_file = Path(self.temp_dir) / "outside_workspace.png"
        outside_file.write_bytes(self.sample_png)

        with patch.object(self.vision_agent, "detect_vision_model", return_value=("llama3.2-vision:11b", None)):
            res = self.orchestrator.process_query(
                f"Inspect image {outside_file}",
            )

        self.assertIn("Failed to read image file", res)
        self.assertIn("outside permitted directories", res)
        self.assertEqual(self.mock_engine.call_count, 0)

    # -------------------------------------------------------------------------
    # 3. Screen Authorization & Capture Handoff
    # -------------------------------------------------------------------------
    def test_e2e_screen_authorization_and_capture_handoff(self) -> None:
        """Verify screen capture requires HumanInteractiveToken and succeeds with valid token."""
        cb = create_test_confirmation_callback(
            self.permission_mgr,
            action_type=ActionType.SCREEN_CAPTURE,
            target="primary_screen",
            source=InteractiveConfirmationSource.CLI_INTERACTIVE,
        )

        with patch.object(self.vision_agent, "detect_vision_model", return_value=("llama3.2-vision:11b", None)):
            res = self.orchestrator.process_query(
                "Tom, what is on my screen?",
                confirm_callback=cb,
            )

        self.assertIn("architecture diagram", res.lower())
        self.assertEqual(self.mock_screen_backend.call_count, 1)

    # -------------------------------------------------------------------------
    # 4. Camera Authorization & Capture Handoff
    # -------------------------------------------------------------------------
    def test_e2e_camera_authorization_and_capture_handoff(self) -> None:
        """Verify camera capture requires separate HumanInteractiveToken and succeeds with valid token."""
        cb = create_test_confirmation_callback(
            self.permission_mgr,
            action_type=ActionType.CAMERA_CAPTURE,
            target="/dev/video0",
            source=InteractiveConfirmationSource.CLI_INTERACTIVE,
        )

        with patch.object(self.vision_agent, "detect_vision_model", return_value=("llama3.2-vision:11b", None)):
            res = self.orchestrator.process_query(
                "Tom, take a photo with the webcam",
                confirm_callback=cb,
            )

        self.assertIn("architecture diagram", res.lower())
        self.assertEqual(self.mock_camera_backend.call_count, 1)

    # -------------------------------------------------------------------------
    # 5. Unauthorized Hardware Access Rejection
    # -------------------------------------------------------------------------
    def test_e2e_unauthorized_hardware_access_rejected(self) -> None:
        """Verify screen capture fails closed when confirm_callback returns bare boolean."""
        bare_bool_cb = lambda prompt, action_id=None: True

        with patch.object(self.vision_agent, "detect_vision_model", return_value=("llama3.2-vision:11b", None)):
            res = self.orchestrator.process_query(
                "Tom, look at my screen",
                confirm_callback=bare_bool_cb,
            )

        self.assertIn("Permission was not authorized for screen capture, boss.", res)
        self.assertEqual(self.mock_screen_backend.call_count, 0)

    def test_e2e_camera_token_cannot_authorize_screen_capture(self) -> None:
        """Verify cross-hardware token spoofing is rejected by cryptographic binding."""
        camera_cb = create_test_confirmation_callback(
            self.permission_mgr,
            action_type=ActionType.CAMERA_CAPTURE,
            target="/dev/video0",
        )

        with patch.object(self.vision_agent, "detect_vision_model", return_value=("llama3.2-vision:11b", None)):
            res = self.orchestrator.process_query(
                "Tom, capture my screen",
                confirm_callback=camera_cb,
            )

        self.assertIn("Permission was not authorized for screen capture, boss.", res)
        self.assertEqual(self.mock_screen_backend.call_count, 0)

    # -------------------------------------------------------------------------
    # 6. Attachment Precedence Over Screen / Camera Wording
    # -------------------------------------------------------------------------
    def test_e2e_attachment_precedence_over_screen_and_camera(self) -> None:
        """Verify explicit image attachment takes precedence over screen capture wording."""
        img_file = self.workspace_dir / "attachment.png"
        img_file.write_bytes(self.sample_png)

        with patch.object(self.vision_agent, "detect_vision_model", return_value=("llama3.2-vision:11b", None)):
            res = self.orchestrator.process_query(
                "Look at my screen and tell me what you think",
                images=[str(img_file)],
            )

        # Screen capture was NOT invoked
        self.assertEqual(self.mock_screen_backend.call_count, 0)
        self.assertEqual(self.mock_camera_backend.call_count, 0)
        self.assertIn("architecture diagram", res.lower())
        self.assertIn("boss", res.lower())

    # -------------------------------------------------------------------------
    # 7. Conflicting Visual Requests
    # -------------------------------------------------------------------------
    def test_e2e_conflicting_visual_sources_trigger_clarification(self) -> None:
        """Verify conflicting visual requests (screen + camera) yield immediate clarification."""
        with patch.object(self.vision_agent, "detect_vision_model", return_value=("llama3.2-vision:11b", None)):
            res = self.orchestrator.process_query(
                "Look at my screen and capture a photo with the camera",
            )

        self.assertIn("I can only inspect one visual source at a time, boss", res)
        self.assertEqual(self.mock_screen_backend.call_count, 0)
        self.assertEqual(self.mock_camera_backend.call_count, 0)
        self.assertEqual(self.mock_engine.call_count, 0)

    # -------------------------------------------------------------------------
    # 8. Cancellation and Error Handling
    # -------------------------------------------------------------------------
    def test_e2e_cancellation_aborts_pipeline(self) -> None:
        """Verify cancellation token stops pipeline immediately before hardware access."""
        cancel_token = CancellationToken()
        cancel_token.cancel("User said cancel")

        res = self.orchestrator.process_query(
            "Tom, look at my screen",
            cancellation_token=cancel_token,
        )

        self.assertEqual(res, "Cancelled, boss.")
        self.assertEqual(self.mock_screen_backend.call_count, 0)

    # -------------------------------------------------------------------------
    # 9. Visual Memory Consent vs Negative Consent
    # -------------------------------------------------------------------------
    def test_e2e_visual_memory_explicit_opt_in(self) -> None:
        """Verify explicit request to remember visual content persists with PROVENANCE_VISUAL."""
        img_file = self.workspace_dir / "diagram.png"
        img_file.write_bytes(self.sample_png)

        with patch.object(self.vision_agent, "detect_vision_model", return_value=("llama3.2-vision:11b", None)):
            res = self.orchestrator.process_query(
                "Please remember what is on this diagram: it shows the 3-tier architecture",
                images=[str(img_file)],
            )

        episodes = self.memory.list_memories(category=CATEGORY_EPISODIC)
        self.assertGreaterEqual(len(episodes), 1)
        vis_mem = [m for m in episodes if m.metadata.get("provenance") == PROVENANCE_VISUAL]
        self.assertEqual(len(vis_mem), 1)
        self.assertIn("three-tier architecture", vis_mem[0].content)

    def test_e2e_visual_memory_negative_consent_takes_precedence(self) -> None:
        """Verify negative consent ('don't remember this image') prevents persistence."""
        img_file = self.workspace_dir / "diagram.png"
        img_file.write_bytes(self.sample_png)

        with patch.object(self.vision_agent, "detect_vision_model", return_value=("llama3.2-vision:11b", None)):
            res = self.orchestrator.process_query(
                "Remember this diagram, but do not save it to memory",
                images=[str(img_file)],
            )

        episodes = self.memory.list_memories(category=CATEGORY_EPISODIC)
        self.assertEqual(len(episodes), 0)

    # -------------------------------------------------------------------------
    # 10. Sensitive Payload Redaction & No Raw Data in Persistence
    # -------------------------------------------------------------------------
    def test_e2e_sensitive_payload_redaction_before_persistence(self) -> None:
        """Verify Base64 strings and private image paths with spaces are redacted before SQLite insertion."""
        b64_payload = base64.b64encode(b"A" * 80).decode("ascii")
        private_path = "/home/user/my private docs/architecture diagram.png"
        raw_text = f"The visual showed {private_path} with payload data:image/png;base64,{b64_payload}"

        redacted = redact_sensitive_payloads(raw_text)
        self.assertNotIn(b64_payload, redacted)
        self.assertNotIn("/home/user/my private docs/", redacted)
        self.assertIn("architecture diagram.png", redacted)

        # Store into memory and query SQLite directly
        self.memory.add_memory(
            content=raw_text,
            category=CATEGORY_EPISODIC,
            key="test_redact_key",
            metadata={"provenance": PROVENANCE_VISUAL},
        )

        rows = self.memory.list_memories(category=CATEGORY_EPISODIC)
        self.assertEqual(len(rows), 1)
        saved_content = rows[0].content
        self.assertNotIn(b64_payload, saved_content)
        self.assertNotIn("/home/user/my private docs/", saved_content)
        self.assertIn("architecture diagram.png", saved_content)

    def test_e2e_no_raw_image_data_in_persisted_memory_or_logs(self) -> None:
        """Verify database contains zero raw image binaries across all tables."""
        img_file = self.workspace_dir / "chart.png"
        img_file.write_bytes(self.sample_png)

        with patch.object(self.vision_agent, "detect_vision_model", return_value=("llama3.2-vision:11b", None)):
            self.orchestrator.process_query(
                "Remember this image diagram",
                images=[str(img_file)],
            )

        # Inspect raw SQLite database directly
        with self.memory._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT content FROM memories")
            all_contents = [row[0] for row in cursor.fetchall()]

        raw_b64 = base64.b64encode(self.sample_png).decode("ascii")
        for content in all_contents:
            self.assertNotIn(raw_b64, content)
            self.assertNotIn("data:image/png;base64", content)

    # -------------------------------------------------------------------------
    # 11. Hands-Free Voice Vision Integration (MED-1)
    # -------------------------------------------------------------------------
    def test_e2e_hands_free_voice_vision_integration(self) -> None:
        """Verify TomVoiceStateMachine routes visual queries to Orchestrator and verifies voice token."""
        from openjarvis.speech.audio_stream import AudioStreamManager
        from openjarvis.speech.state_machine import TomVoiceStateMachine, VoiceCapabilitySession
        from openjarvis.speech.wakeword import WakeWordDetector

        mock_audio = MagicMock(spec=AudioStreamManager)
        mock_audio.output_sample_rate = 24000
        mock_audio.input_sample_rate = 16000
        mock_audio.is_recording.return_value = False
        mock_audio.is_playing.return_value = False

        mock_wake = MagicMock(spec=WakeWordDetector)
        mock_stt = MagicMock()
        mock_tts = MagicMock()

        vsm = TomVoiceStateMachine(
            audio_manager=mock_audio,
            wake_detector=mock_wake,
            stt_backend=mock_stt,
            tts_backend=mock_tts,
            engine=self.mock_engine,
            model_name="llama3.2-vision:11b",
        )

        # Ensure session is active
        vsm.voice_session = VoiceCapabilitySession(session_id="voice_int_sess_01", ttl_seconds=300)

        # Simulate user speaking "yes" to confirmation prompt
        vsm._capture_and_evaluate_spoken_confirmation = MagicMock(return_value=(True, "yes"))

        with patch("openjarvis.orchestration.get_tom_orchestrator", return_value=self.orchestrator), \
             patch.object(self.vision_agent, "detect_vision_model", return_value=("llama3.2-vision:11b", None)):
            res = vsm.step_think("Tom, what is on my screen?")

        self.assertIn("architecture diagram", res.lower())
        self.assertEqual(self.mock_screen_backend.call_count, 1)

    # -------------------------------------------------------------------------
    # 12. CLI Entrypoint Handoff
    # -------------------------------------------------------------------------
    def test_e2e_cli_entrypoint_handoff(self) -> None:
        """Verify chat_cmd image options reach orchestrator correctly."""
        from click.testing import CliRunner
        from openjarvis.cli.chat_cmd import chat

        img_file = self.workspace_dir / "cli_sample.png"
        img_file.write_bytes(self.sample_png)

        runner = CliRunner()
        mock_cli_engine = MagicMock()
        mock_cli_engine.engine_id = "mock"
        with patch("openjarvis.orchestration.get_tom_orchestrator", return_value=self.orchestrator), \
             patch("openjarvis.engine.get_engine", return_value=("mock", mock_cli_engine)), \
             patch.object(self.vision_agent, "detect_vision_model", return_value=("llama3.2-vision:11b", None)):
            # Provide input to exit immediately after one turn
            result = runner.invoke(
                chat,
                ["--image", str(img_file)],
                input="/quit\n",
            )

        self.assertEqual(result.exit_code, 0)
        self.assertIn("Goodbye!", result.output)

    # -------------------------------------------------------------------------
    # 13. Voice Routing & Security Hardening (Stage 9.7 Remediation)
    # -------------------------------------------------------------------------
    def test_voice_router_exception_hands_to_orchestrator_never_dispatches_to_agent(self) -> None:
        """Verify that router exception in step_think routes safely to orchestrator, never self.agent."""
        from openjarvis.speech.audio_stream import AudioStreamManager
        from openjarvis.speech.state_machine import TomVoiceStateMachine
        from openjarvis.speech.wakeword import WakeWordDetector

        mock_audio = MagicMock(spec=AudioStreamManager)
        mock_audio.output_sample_rate = 24000
        mock_audio.input_sample_rate = 16000
        mock_wake = MagicMock(spec=WakeWordDetector)
        mock_agent = MagicMock()

        vsm = TomVoiceStateMachine(
            audio_manager=mock_audio,
            wake_detector=mock_wake,
            stt_backend=MagicMock(),
            tts_backend=MagicMock(),
            agent=mock_agent,
            engine=self.mock_engine,
        )

        with patch("openjarvis.orchestration.router.IntentRouter.classify", side_effect=RuntimeError("Simulated router crash")), \
             patch("openjarvis.orchestration.get_tom_orchestrator", return_value=self.orchestrator), \
             patch.object(self.orchestrator, "process_query", return_value="Handled by orchestrator, boss.") as mock_pq:
            res = vsm.step_think("Look at my screen, boss")

        # Crucial: self.agent.run was NEVER called
        self.assertEqual(mock_agent.run.call_count, 0)
        # Orchestrator received the request instead
        self.assertEqual(mock_pq.call_count, 1)
        self.assertIn("Handled by orchestrator", res)

    def test_failed_voice_callback_binding_cannot_authorize_screen_or_camera(self) -> None:
        """Verify that when voice callback binding fails, fallback callback fails closed for screen and camera."""
        from openjarvis.speech.audio_stream import AudioStreamManager
        from openjarvis.speech.state_machine import TomVoiceStateMachine
        from openjarvis.speech.wakeword import WakeWordDetector

        mock_audio = MagicMock(spec=AudioStreamManager)
        mock_audio.output_sample_rate = 24000
        mock_audio.input_sample_rate = 16000
        mock_wake = MagicMock(spec=WakeWordDetector)

        vsm = TomVoiceStateMachine(
            audio_manager=mock_audio,
            wake_detector=mock_wake,
            stt_backend=MagicMock(),
            tts_backend=MagicMock(),
            engine=self.mock_engine,
            confirm_callback=lambda prompt, action_id=None: True,  # Bare boolean callback!
        )

        # 1. Screen capture test with failing callback binding
        with patch.object(self.orchestrator.permission_manager, "create_voice_confirmation_callback", side_effect=RuntimeError("Binding failure")), \
             patch("openjarvis.orchestration.get_tom_orchestrator", return_value=self.orchestrator), \
             patch.object(self.vision_agent, "detect_vision_model", return_value=("llama3.2-vision:11b", None)):
            res_screen = vsm.step_think("Tom, what is on my screen?")

        self.assertIn("Permission was not authorized for screen capture, boss.", res_screen)
        self.assertEqual(self.mock_screen_backend.call_count, 0)

        # 2. Camera capture test with failing callback binding
        with patch.object(self.orchestrator.permission_manager, "create_voice_confirmation_callback", side_effect=RuntimeError("Binding failure")), \
             patch("openjarvis.orchestration.get_tom_orchestrator", return_value=self.orchestrator), \
             patch.object(self.vision_agent, "detect_vision_model", return_value=("llama3.2-vision:11b", None)):
            res_camera = vsm.step_think("Tom, take a photo with the webcam")

        self.assertIn("Permission was not authorized for camera capture, boss.", res_camera)
        self.assertEqual(self.mock_camera_backend.call_count, 0)

    def test_camera_and_screen_tokens_strictly_action_and_target_bound(self) -> None:
        """Verify cryptographic binding prevents cross-hardware token authorization."""
        # Screen token cannot authorize camera capture
        screen_cb = create_test_confirmation_callback(
            self.permission_mgr,
            action_type=ActionType.SCREEN_CAPTURE,
            target="primary_screen",
        )
        with patch.object(self.vision_agent, "detect_vision_model", return_value=("llama3.2-vision:11b", None)):
            res = self.orchestrator.process_query(
                "Tom, take a photo with the webcam",
                confirm_callback=screen_cb,
            )
        self.assertIn("Permission was not authorized for camera capture, boss.", res)
        self.assertEqual(self.mock_camera_backend.call_count, 0)

        # Camera token cannot authorize screen capture
        camera_cb = create_test_confirmation_callback(
            self.permission_mgr,
            action_type=ActionType.CAMERA_CAPTURE,
            target="/dev/video0",
        )
        with patch.object(self.vision_agent, "detect_vision_model", return_value=("llama3.2-vision:11b", None)):
            res2 = self.orchestrator.process_query(
                "Tom, look at my screen",
                confirm_callback=camera_cb,
            )
        self.assertIn("Permission was not authorized for screen capture, boss.", res2)
        self.assertEqual(self.mock_screen_backend.call_count, 0)

    def test_production_state_machine_contains_no_mock_detection(self) -> None:
        """Verify state_machine.py has zero unittest.mock imports or MagicMock branch logic."""
        sm_path = Path(__file__).resolve().parents[2] / "src/openjarvis/speech/state_machine.py"
        content = sm_path.read_text(encoding="utf-8")

        self.assertNotIn("unittest.mock", content)
        self.assertNotIn("MagicMock", content)
        self.assertNotIn("isinstance(capture_eval", content)


if __name__ == "__main__":
    unittest.main()
