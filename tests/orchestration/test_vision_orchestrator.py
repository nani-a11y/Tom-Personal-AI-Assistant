"""Unit and integration tests for Stage 9.5: Tom Vision Agent Orchestrator Integration.

Covers:
1. Vision agent registration in get_agents_status().
2. Screen request routing.
3. Camera request routing.
4. Attachment routing without hardware access.
5. Workspace image safe ingestion.
6. Path traversal rejection.
7. Invalid and empty image rejection.
8. Oversized image rejection.
9. More than four images rejected.
10. Ambiguous visual requests.
11. Conflicting visual sources.
12. Model unavailable before authorization.
13. Ollama discovery timeout.
14. Bare Boolean authorization rejected.
15. Screen/camera token separation.
16. Cancellation during capture.
17. Cancellation during inference.
18. Single-pass sanitization.
19. Existing process_query callers remain compatible.
20. Existing Research, Coding and System routing remains functional.
21. Precedence 1: Image attachment + screen wording -> SPECIALIST_VISION, 'attachment'.
22. Precedence 2: Image attachment + camera wording -> SPECIALIST_VISION, 'attachment'.
23. Precedence 3: Image attachment + screen + camera wording -> SPECIALIST_VISION, 'attachment'.
24. Precedence 4: No attachments + screen + camera request -> AMBIGUOUS.
25. Precedence 5: No attachments + workspace path + camera request -> AMBIGUOUS.
26. Precedence 6: No attachments + explicit screen request -> SPECIALIST_VISION, 'screen'.
27. Precedence 7: No attachments + explicit camera request -> SPECIALIST_VISION, 'camera'.
28. Precedence 8: Image attachment + workspace file path conflict -> AMBIGUOUS.
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import warnings

warnings.filterwarnings("ignore", category=ResourceWarning)

from PIL import Image
import httpx

from openjarvis.agents._stubs import AgentResult
from openjarvis.automation.file_ops import SafeFileOperations
from openjarvis.automation.permissions import (
    ActionType,
    HumanInteractiveToken,
    InteractiveConfirmationSource,
    PermissionManager,
)
from openjarvis.tools.approval_store import ApprovalStore
from openjarvis.core.types import Message, Role
from openjarvis.memory import TomMemory
from openjarvis.orchestration.agents.vision_agent import TomVisionAgent
from openjarvis.orchestration.orchestrator import TomOrchestrator
from openjarvis.orchestration.router import IntentRouter, IntentType
from openjarvis.situational import SituationalEngine
from openjarvis.speech.interruption import CancellationToken, InterruptionError
from openjarvis.vision.camera_capture import (
    MockWebcamBackend,
    WebcamCaptureService,
    WebcamPermissionError,
)
from openjarvis.vision.file_interface import SafeImageFileInterface
from openjarvis.vision.processor import (
    MAX_RAW_INPUT_BYTES,
    ImageProcessor,
    ProcessedImage,
)
from openjarvis.vision.screen_capture import (
    MockScreenCaptureBackend,
    ScreenCapturePermissionError,
    ScreenCaptureService,
)
from tests.test_token_helper import create_test_confirmation_callback, create_test_token


def _make_sample_processed_image(
    width: int = 64,
    height: int = 64,
    fmt: str = "JPEG",
) -> ProcessedImage:
    """Generate a valid ProcessedImage for testing."""
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), (0, 128, 255))
    img.save(buf, format=fmt)
    raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode("ascii")
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    return ProcessedImage(
        base64_data=b64,
        format=fmt,
        width=width,
        height=height,
        original_format=fmt,
        original_width=width,
        original_height=height,
        size_bytes=len(raw),
        mime_type=mime,
    )


def _make_sample_image_bytes(
    width: int = 32,
    height: int = 32,
    fmt: str = "PNG",
) -> bytes:
    """Generate raw image bytes."""
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (255, 0, 128)).save(buf, format=fmt)
    return buf.getvalue()


class MockEngine:
    """Mock engine simulating Ollama responses with capability tags."""

    def __init__(
        self,
        has_vision: bool = True,
        content: str = "FINAL_ANSWER: Image analysis shows a healthy system desktop, boss.",
    ) -> None:
        self.has_vision = has_vision
        self.content = content
        self.call_count = 0
        self.recorded_messages: list[list[Message]] = []

        # Simulated HTTP client for /api/tags
        self._client = MagicMock()
        self._setup_client(has_vision)

    def _setup_client(self, has_vision: bool) -> None:
        models = [
            {"name": "llama3.2:3b", "details": {"families": ["llama"]}},
        ]
        if has_vision:
            models.append(
                {
                    "name": "llama3.2-vision:11b",
                    "details": {"families": ["mllama", "clip"]},
                    "capabilities": ["vision", "completion"],
                }
            )
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"models": models}
        self._client.get.return_value = resp

    def generate(
        self,
        messages: list[Message],
        *,
        model: str,
        **kwargs: any,
    ) -> dict[str, any]:
        self.call_count += 1
        self.recorded_messages.append(list(messages))
        return {"content": self.content}


class TestVisionOrchestrator(unittest.TestCase):
    """Test suite covering Stage 9.5 Orchestrator Integration."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="tom_orch_test_")
        self.workspace_dir = Path(self.temp_dir) / "workspace"
        self.workspace_dir.mkdir(parents=True, exist_ok=True)

        self.app_store = ApprovalStore(db_path=str(Path(self.temp_dir) / "approvals.db"))
        self.perm_mgr = PermissionManager(approval_store=self.app_store)
        self.mock_engine = MockEngine(has_vision=True)

        # Mock capture backends
        self.mock_screen_backend = MockScreenCaptureBackend(
            sample_bytes=_make_sample_image_bytes()
        )
        self.mock_webcam_backend = MockWebcamBackend(
            sample_bytes=_make_sample_image_bytes()
        )

        self.screen_service = ScreenCaptureService(
            permission_manager=self.perm_mgr,
            backend=self.mock_screen_backend,
        )
        self._cam_dev_patcher = patch(
            "openjarvis.vision.camera_capture.validate_camera_device",
            return_value="/dev/video0",
        )
        self._cam_dev_patcher.start()
        self.camera_service = WebcamCaptureService(
            permission_manager=self.perm_mgr,
            backend=self.mock_webcam_backend,
        )
        safe_ops = SafeFileOperations(
            allowed_dirs=[self.workspace_dir],
            permission_manager=self.perm_mgr,
        )
        self.file_interface = SafeImageFileInterface(
            permission_manager=self.perm_mgr,
            safe_file_ops=safe_ops,
            cache_dir=Path(self.temp_dir) / "cache",
        )
        self.image_processor = ImageProcessor()

        self.vision_agent = TomVisionAgent(
            engine=self.mock_engine,
            model="llama3.2-vision:11b",
        )

        self.mock_memory = MagicMock()
        self.mock_memory.retrieve.return_value = []
        self.mock_situational = MagicMock()
        self.mock_situational.answer_situational_query.return_value = None

        # Build orchestrator with injected mock services
        self.orchestrator = TomOrchestrator(
            engine=self.mock_engine,
            model="llama3.2-vision:11b",
            memory=self.mock_memory,
            situational_engine=self.mock_situational,
            router=IntentRouter(),
            vision_agent=self.vision_agent,
            screen_service=self.screen_service,
            camera_service=self.camera_service,
            file_interface=self.file_interface,
            image_processor=self.image_processor,
            permission_manager=self.perm_mgr,
        )

    def tearDown(self) -> None:
        if hasattr(self, "_cam_dev_patcher"):
            self._cam_dev_patcher.stop()
        if hasattr(self, "app_store"):
            self.app_store.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # Test 1: Vision Agent Registration
    # -------------------------------------------------------------------------
    def test_01_vision_agent_registration(self) -> None:
        """Verify TomVisionAgent is registered alongside existing specialists."""
        agents = self.orchestrator.get_agents_status()
        agent_names = [a["name"] for a in agents]
        self.assertIn("vision", agent_names)

        vision_meta = next(a for a in agents if a["name"] == "vision")
        self.assertEqual(vision_meta["role"], "Visual Analysis & Multimodal Specialist")
        self.assertEqual(vision_meta["tools"], [])  # Analysis-only, zero tools
        self.assertEqual(vision_meta["status"], "idle")

    # -------------------------------------------------------------------------
    # Test 2: Screen Request Routing
    # -------------------------------------------------------------------------
    def test_02_screen_request_routing(self) -> None:
        """Verify screen capture requests are routed, captured, and analyzed."""
        cb = create_test_confirmation_callback(
            self.perm_mgr,
            action_type=ActionType.SCREEN_CAPTURE,
            target="primary_screen",
        )
        res = self.orchestrator.process_query(
            "What is on my screen right now?",
            confirm_callback=cb,
        )
        self.assertEqual(self.mock_screen_backend.call_count, 1)
        self.assertIn("boss", res.lower())

    # -------------------------------------------------------------------------
    # Test 3: Camera Request Routing
    # -------------------------------------------------------------------------
    def test_03_camera_request_routing(self) -> None:
        """Verify camera requests are routed, captured, and analyzed."""
        cb = create_test_confirmation_callback(
            self.perm_mgr,
            action_type=ActionType.CAMERA_CAPTURE,
            target="/dev/video0",
        )
        res = self.orchestrator.process_query(
            "Take a photo with the webcam",
            confirm_callback=cb,
        )
        self.assertEqual(self.mock_webcam_backend.call_count, 1)
        self.assertIn("boss", res.lower())

    # -------------------------------------------------------------------------
    # Test 4: Attachment Routing Without Hardware Access
    # -------------------------------------------------------------------------
    def test_04_attachment_routing_without_hardware_access(self) -> None:
        """Direct image attachments are analyzed without touching capture hardware."""
        sample = _make_sample_processed_image()
        res = self.orchestrator.process_query(
            "Describe what you see here",
            images=[sample],
        )
        self.assertEqual(self.mock_screen_backend.call_count, 0)
        self.assertEqual(self.mock_webcam_backend.call_count, 0)
        self.assertIn("boss", res.lower())

    # -------------------------------------------------------------------------
    # Test 5: Workspace Image Safe Ingestion
    # -------------------------------------------------------------------------
    def test_05_workspace_image_safe_ingestion(self) -> None:
        """Workspace image file is ingested and analyzed safely."""
        test_file = self.workspace_dir / "diagram.png"
        test_file.write_bytes(_make_sample_image_bytes())

        res = self.orchestrator.process_query("inspect image diagram.png")
        self.assertEqual(self.mock_screen_backend.call_count, 0)
        self.assertEqual(self.mock_webcam_backend.call_count, 0)
        self.assertIn("boss", res.lower())

    # -------------------------------------------------------------------------
    # Test 6: Path Traversal Rejection
    # -------------------------------------------------------------------------
    def test_06_path_traversal_rejection(self) -> None:
        """Path traversal outside workspace is safely blocked."""
        res = self.orchestrator.process_query("inspect image ../../etc/shadow.png")
        self.assertIn("Failed to read image file", res)
        self.assertEqual(self.mock_screen_backend.call_count, 0)

    # -------------------------------------------------------------------------
    # Test 7: Invalid and Empty Image Rejection
    # -------------------------------------------------------------------------
    def test_07_invalid_and_empty_image_rejection(self) -> None:
        """Empty sequences, zero bytes, and invalid image payloads are rejected."""
        # Empty image sequence
        res_empty = self.orchestrator.process_query("analyze this image", images=[])
        self.assertIn("No images were provided for analysis, boss.", res_empty)

        # Empty bytes
        res_zero = self.orchestrator.process_query("analyze this", images=[b""])
        self.assertIn("input data is empty", res_zero)

        # Corrupted non-image bytes
        res_junk = self.orchestrator.process_query("analyze this", images=[b"corrupted_non_image_bytes"])
        self.assertIn("Failed to process image", res_junk)

    # -------------------------------------------------------------------------
    # Test 8: Oversized Image Rejection
    # -------------------------------------------------------------------------
    def test_08_oversized_image_rejection(self) -> None:
        """Raw image exceeding 10 MB limit is rejected."""
        oversized = b"A" * (MAX_RAW_INPUT_BYTES + 1024)
        res = self.orchestrator.process_query("analyze this", images=[oversized])
        self.assertIn("exceeds maximum allowed size", res)
        self.assertEqual(self.mock_engine.call_count, 0)

    # -------------------------------------------------------------------------
    # Test 9: More Than Four Images Rejected
    # -------------------------------------------------------------------------
    def test_09_more_than_four_images_rejected(self) -> None:
        """Supplying more than 4 images is rejected before inference."""
        sample = _make_sample_processed_image()
        res = self.orchestrator.process_query("analyze these", images=[sample] * 5)
        self.assertIn("I can only process up to 4 images at a time, boss.", res)
        self.assertEqual(self.mock_engine.call_count, 0)

    # -------------------------------------------------------------------------
    # Test 10: Ambiguous Visual Requests
    # -------------------------------------------------------------------------
    def test_10_ambiguous_visual_requests(self) -> None:
        """Vague visual queries prompt for clarification without capture."""
        queries = ["look at this", "what do you see", "tell me what you see"]
        for q in queries:
            res = self.orchestrator.process_query(q)
            self.assertIn("look at your screen, use the camera, or analyze an image", res)
            self.assertEqual(self.mock_screen_backend.call_count, 0)
            self.assertEqual(self.mock_webcam_backend.call_count, 0)

    # -------------------------------------------------------------------------
    # Test 11: Conflicting Visual Sources
    # -------------------------------------------------------------------------
    def test_11_conflicting_visual_sources(self) -> None:
        """Conflicting visual requests are either clarified or resolved safely."""
        # Screen + Camera query
        res1 = self.orchestrator.process_query("look at my screen and check webcam")
        self.assertIn("only inspect one visual source at a time", res1)
        self.assertEqual(self.mock_screen_backend.call_count, 0)
        self.assertEqual(self.mock_webcam_backend.call_count, 0)

        # File + Camera query
        res2 = self.orchestrator.process_query("inspect diagram.png and check camera")
        self.assertIn("only inspect one visual source at a time", res2)

        # Attachment + Screen request: attachment takes precedence, no screen capture
        sample = _make_sample_processed_image()
        res3 = self.orchestrator.process_query("look at my screen", images=[sample])
        self.assertIn("boss", res3.lower())
        self.assertEqual(self.mock_screen_backend.call_count, 0)
        self.assertEqual(self.mock_webcam_backend.call_count, 0)

    # -------------------------------------------------------------------------
    # Test 12: Model Unavailable Before Authorization
    # -------------------------------------------------------------------------
    def test_12_model_unavailable_before_authorization(self) -> None:
        """Missing vision model aborts immediately without asking for authorization."""
        # Set engine tags to text-only
        self.mock_engine._setup_client(has_vision=False)

        called_cb = False

        def _should_not_call(p: str, action_id: str | None = None) -> bool:
            nonlocal called_cb
            called_cb = True
            return True

        res = self.orchestrator.process_query(
            "what is on my screen",
            confirm_callback=_should_not_call,
        )
        self.assertFalse(called_cb)
        self.assertIn("I don't have a vision-capable model installed right now, boss.", res)
        self.assertEqual(self.mock_screen_backend.call_count, 0)

    # -------------------------------------------------------------------------
    # Test 13: Ollama Discovery Timeout
    # -------------------------------------------------------------------------
    def test_13_ollama_discovery_timeout(self) -> None:
        """Ollama discovery timeout fails closed without hardware access."""
        with patch.object(
            self.mock_engine._client,
            "get",
            side_effect=httpx.TimeoutException("Read timed out"),
        ):
            res = self.orchestrator.process_query("what is on my screen")
            self.assertIn("local model service did not respond in time", res)
            self.assertEqual(self.mock_screen_backend.call_count, 0)

    # -------------------------------------------------------------------------
    # Test 14: Bare Boolean Authorization Rejected
    # -------------------------------------------------------------------------
    def test_14_bare_boolean_authorization_rejected(self) -> None:
        """Confirm bare boolean callback is strictly rejected without capture."""
        res = self.orchestrator.process_query(
            "capture my screen",
            confirm_callback=lambda p, action_id=None: True,
        )
        self.assertIn("Permission was not authorized for screen capture, boss.", res)
        self.assertEqual(self.mock_screen_backend.call_count, 0)

    # -------------------------------------------------------------------------
    # Test 15: Screen/Camera Token Separation
    # -------------------------------------------------------------------------
    def test_15_screen_camera_token_separation(self) -> None:
        """Camera token cannot authorize screen capture."""
        cam_token = create_test_token(
            self.perm_mgr,
            action_id="act_cam_sep",
            action_type=ActionType.CAMERA_CAPTURE,
            target="/dev/video0",
        )
        res = self.orchestrator.process_query(
            "capture my screen",
            interactive_token=cam_token,
        )
        self.assertIn("Permission was not authorized for screen capture, boss.", res)
        self.assertEqual(self.mock_screen_backend.call_count, 0)

    # -------------------------------------------------------------------------
    # Test 16: Cancellation During Capture
    # -------------------------------------------------------------------------
    def test_16_cancellation_during_capture(self) -> None:
        """Cancelling during capture cleanly returns cancelled response."""
        token = CancellationToken()
        token.cancel(reason="User stopped capture")

        res = self.orchestrator.process_query(
            "what is on my screen",
            cancellation_token=token,
        )
        self.assertEqual(res, "Cancelled, boss.")
        self.assertEqual(self.mock_screen_backend.call_count, 0)

    # -------------------------------------------------------------------------
    # Test 17: Cancellation During Inference
    # -------------------------------------------------------------------------
    def test_17_cancellation_during_inference(self) -> None:
        """Cancellation during agent run returns cancelled response."""
        with patch.object(
            self.vision_agent,
            "run",
            return_value=AgentResult(
                content="Task was cancelled by user.",
                metadata={"cancelled": True, "agent": "vision"},
            ),
        ):
            sample = _make_sample_processed_image()
            res = self.orchestrator.process_query("describe this", images=[sample])
            self.assertEqual(res, "Task was cancelled, boss.")

    # -------------------------------------------------------------------------
    # Test 18: Single-Pass Sanitization
    # -------------------------------------------------------------------------
    def test_18_single_pass_sanitization(self) -> None:
        """Orchestrator wraps specialist findings in single untrusted boundary."""
        captured_findings: list[str] = []

        def _mock_synth(user_text: str, specialist_name: str, sanitized_findings: str, **kwargs: any) -> str:
            captured_findings.append(sanitized_findings)
            return "Final synthesized response, boss."

        with patch.object(self.orchestrator, "_synthesize_specialist_response", side_effect=_mock_synth):
            sample = _make_sample_processed_image()
            self.orchestrator.process_query("describe this", images=[sample])

        self.assertEqual(len(captured_findings), 1)
        findings = captured_findings[0]
        # Must contain single untrusted tag
        self.assertEqual(findings.count("<untrusted_content"), 1)
        self.assertEqual(findings.count("</untrusted_content>"), 1)
        # Must not contain escaped untrusted tags
        self.assertNotIn("&lt;untrusted_content", findings)

    # -------------------------------------------------------------------------
    # Test 19: Existing process_query Callers Remain Compatible
    # -------------------------------------------------------------------------
    def test_19_existing_process_query_callers_remain_compatible(self) -> None:
        """Existing call patterns work identically without images argument."""
        # Chitchat
        res1 = self.orchestrator.process_query("Hello Tom")
        self.assertIn("boss", res1.lower())

        # Empty query
        res2 = self.orchestrator.process_query("")
        self.assertEqual(res2, "How can I help you, boss?")

    # -------------------------------------------------------------------------
    # Test 20: Existing Research, Coding and System Routing Remains Functional
    # -------------------------------------------------------------------------
    def test_20_existing_specialist_routing_remains_functional(self) -> None:
        """Coding, Research, and System intents route to their specialist agents."""
        with patch.object(
            self.orchestrator.coding_agent,
            "run",
            return_value=AgentResult(content="Code checked.", metadata={}),
        ) as mock_coding:
            self.orchestrator.process_query("review this python script: def foo(): pass")
            self.assertEqual(mock_coding.call_count, 1)

        with patch.object(
            self.orchestrator.research_agent,
            "run",
            return_value=AgentResult(content="Research gathered.", metadata={}),
        ) as mock_research:
            self.orchestrator.process_query("research latest quantum computing papers")
            self.assertEqual(mock_research.call_count, 1)

        with patch.object(
            self.orchestrator.system_agent,
            "run",
            return_value=AgentResult(content="System healthy.", metadata={}),
        ) as mock_system:
            self.orchestrator.process_query("diagnose system slowdown and check top processes")
            self.assertEqual(mock_system.call_count, 1)

    # -------------------------------------------------------------------------
    # Test 21: Precedence 1 - Attachment + Screen wording -> SPECIALIST_VISION, "attachment"
    # -------------------------------------------------------------------------
    def test_21_precedence_attachment_over_screen(self) -> None:
        """Explicit image attachment takes precedence over screen wording."""
        query = "look at my screen and tell me what is wrong"
        intent, detail = self.orchestrator.router.classify(query, has_images=True)
        self.assertEqual(intent, IntentType.SPECIALIST_VISION)
        self.assertEqual(detail, "attachment")

        sample = _make_sample_processed_image()
        res = self.orchestrator.process_query(query, images=[sample])
        self.assertIn("boss", res.lower())
        self.assertEqual(self.mock_screen_backend.call_count, 0)
        self.assertEqual(self.mock_webcam_backend.call_count, 0)

    # -------------------------------------------------------------------------
    # Test 22: Precedence 2 - Attachment + Camera wording -> SPECIALIST_VISION, "attachment"
    # -------------------------------------------------------------------------
    def test_22_precedence_attachment_over_camera(self) -> None:
        """Explicit image attachment takes precedence over camera wording."""
        query = "check my webcam and look at me"
        intent, detail = self.orchestrator.router.classify(query, has_images=True)
        self.assertEqual(intent, IntentType.SPECIALIST_VISION)
        self.assertEqual(detail, "attachment")

        sample = _make_sample_processed_image()
        res = self.orchestrator.process_query(query, images=[sample])
        self.assertIn("boss", res.lower())
        self.assertEqual(self.mock_screen_backend.call_count, 0)
        self.assertEqual(self.mock_webcam_backend.call_count, 0)

    # -------------------------------------------------------------------------
    # Test 23: Precedence 3 - Attachment + Screen + Camera wording -> SPECIALIST_VISION, "attachment"
    # -------------------------------------------------------------------------
    def test_23_precedence_attachment_over_screen_and_camera(self) -> None:
        """Explicit image attachment takes precedence when query mentions both screen and camera."""
        query = "look at my screen and check webcam"
        intent, detail = self.orchestrator.router.classify(query, has_images=True)
        self.assertEqual(intent, IntentType.SPECIALIST_VISION)
        self.assertEqual(detail, "attachment")

        sample = _make_sample_processed_image()
        res = self.orchestrator.process_query(query, images=[sample])
        self.assertIn("boss", res.lower())
        self.assertEqual(self.mock_screen_backend.call_count, 0)
        self.assertEqual(self.mock_webcam_backend.call_count, 0)

    # -------------------------------------------------------------------------
    # Test 24: Precedence 4 - No attachments + Screen + Camera request -> AMBIGUOUS
    # -------------------------------------------------------------------------
    def test_24_no_attachment_screen_and_camera_conflict(self) -> None:
        """Without attachments, conflicting screen and camera request routes to AMBIGUOUS."""
        query = "look at my screen and check webcam"
        intent, detail = self.orchestrator.router.classify(query, has_images=False)
        self.assertEqual(intent, IntentType.AMBIGUOUS)
        self.assertIn("only inspect one visual source at a time", detail)

        res = self.orchestrator.process_query(query)
        self.assertIn("only inspect one visual source at a time", res)
        self.assertEqual(self.mock_screen_backend.call_count, 0)
        self.assertEqual(self.mock_webcam_backend.call_count, 0)

    # -------------------------------------------------------------------------
    # Test 25: Precedence 5 - No attachments + Workspace path + Camera request -> AMBIGUOUS
    # -------------------------------------------------------------------------
    def test_25_no_attachment_workspace_and_camera_conflict(self) -> None:
        """Without attachments, conflicting workspace file and camera request routes to AMBIGUOUS."""
        query = "inspect diagram.png and check camera"
        intent, detail = self.orchestrator.router.classify(query, has_images=False)
        self.assertEqual(intent, IntentType.AMBIGUOUS)
        self.assertIn("only inspect one visual source at a time", detail)

        res = self.orchestrator.process_query(query)
        self.assertIn("only inspect one visual source at a time", res)
        self.assertEqual(self.mock_screen_backend.call_count, 0)
        self.assertEqual(self.mock_webcam_backend.call_count, 0)

    # -------------------------------------------------------------------------
    # Test 26: Precedence 6 - No attachments + Explicit screen request -> screen
    # -------------------------------------------------------------------------
    def test_26_no_attachment_explicit_screen_routing(self) -> None:
        """Without attachments, explicit screen capture request routes to SPECIALIST_VISION, 'screen'."""
        query = "what is on my screen"
        intent, detail = self.orchestrator.router.classify(query, has_images=False)
        self.assertEqual(intent, IntentType.SPECIALIST_VISION)
        self.assertEqual(detail, "screen")

        cb = create_test_confirmation_callback(
            self.perm_mgr,
            action_type=ActionType.SCREEN_CAPTURE,
            target="primary_screen",
        )
        res = self.orchestrator.process_query(query, confirm_callback=cb)
        self.assertIn("boss", res.lower())
        self.assertEqual(self.mock_screen_backend.call_count, 1)
        self.assertEqual(self.mock_webcam_backend.call_count, 0)

    # -------------------------------------------------------------------------
    # Test 27: Precedence 7 - No attachments + Explicit camera request -> camera
    # -------------------------------------------------------------------------
    def test_27_no_attachment_explicit_camera_routing(self) -> None:
        """Without attachments, explicit camera capture request routes to SPECIALIST_VISION, 'camera'."""
        query = "take a photo with the webcam"
        intent, detail = self.orchestrator.router.classify(query, has_images=False)
        self.assertEqual(intent, IntentType.SPECIALIST_VISION)
        self.assertEqual(detail, "camera")

        cb = create_test_confirmation_callback(
            self.perm_mgr,
            action_type=ActionType.CAMERA_CAPTURE,
            target="/dev/video0",
        )
        res = self.orchestrator.process_query(query, confirm_callback=cb)
        self.assertIn("boss", res.lower())
        self.assertEqual(self.mock_webcam_backend.call_count, 1)
        self.assertEqual(self.mock_screen_backend.call_count, 0)

    # -------------------------------------------------------------------------
    # Test 28: Precedence 8 - Attachment + Workspace file conflict -> AMBIGUOUS
    # -------------------------------------------------------------------------
    def test_28_attachment_with_workspace_file_conflict(self) -> None:
        """Image attachment combined with a workspace file path query requires clarification."""
        query = "inspect diagram.png and describe what you see"
        intent, detail = self.orchestrator.router.classify(query, has_images=True)
        self.assertEqual(intent, IntentType.AMBIGUOUS)
        self.assertIn("received an image attachment and a request to inspect a workspace file", detail)

        sample = _make_sample_processed_image()
        res = self.orchestrator.process_query(query, images=[sample])
        self.assertIn("received an image attachment and a request to inspect a workspace file", res)
        self.assertEqual(self.mock_screen_backend.call_count, 0)
        self.assertEqual(self.mock_webcam_backend.call_count, 0)


if __name__ == "__main__":
    unittest.main()
