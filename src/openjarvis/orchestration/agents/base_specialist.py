"""Base specialist agent implementation for Tom's multi-agent system.

Provides:
- Disciplined turn-bounded execution (max_turns=3–5).
- Low-memory CPU-friendly execution (num_ctx=2048, single model reuse).
- Genuine cancellation support via CancellationToken checking.
- Policy enforcement via safety_bridge before any tool execution.
- Strict isolation: subagents do not communicate with user directly.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import re
from typing import Any, Callable, Dict, List, Optional, Sequence

from openjarvis.agents._stubs import AgentResult
from openjarvis.automation.file_ops import SafeFileOperations
from openjarvis.automation.permissions import PermissionDecision, PermissionManager
from openjarvis.automation.terminal import CommandExecutor
from openjarvis.core.types import Message, Role, ToolCall, ToolResult
from openjarvis.engine._stubs import InferenceEngine
from openjarvis.orchestration.safety_bridge import (
    get_default_workspace,
    verify_specialist_tool_allowed,
)
from openjarvis.situational.system_info import get_system_health, get_top_processes
from openjarvis.speech.interruption import CancellationToken
from openjarvis.vision.processor import (
    MAX_DIMENSION,
    MAX_ENCODED_IMAGE_BYTES,
    MAX_ENCODED_PAYLOAD_BYTES,
    ProcessedImage,
)

logger = logging.getLogger(__name__)

EXPECTED_IMAGE_MIMES: Dict[str, str] = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
}


def validate_processed_images(
    images: Optional[Sequence[Any]],
    max_images: int = 4,
) -> List[ProcessedImage]:
    """Validate a sequence of images strictly adhering to ProcessedImage contracts.

    Invariants enforced:
    - Must be a non-string Sequence of ProcessedImage instances.
    - Rejects raw bytes, arbitrary strings, dicts, or fabricated objects.
    - Caps total number of images (default max 4) to prevent context exhaustion.
    - Format must strictly be 'JPEG' or 'PNG'.
    - MIME type must strictly match format ('image/jpeg' or 'image/png').
    - Dimensions: positive integers <= MAX_DIMENSION (1024).
    - Encoded size_bytes: positive integer <= MAX_ENCODED_IMAGE_BYTES (1 MB).
    - Base64 payload: non-empty ASCII string <= MAX_ENCODED_PAYLOAD_BYTES.
    - Strict base64 decoding with validate=True: rejects invalid characters, bad padding, or empty payload.
    - Decoded byte count must exactly match ProcessedImage.size_bytes.
    - No image reprocessing or re-encoding is performed.
    """
    if images is None:
        return []
    if isinstance(images, (str, bytes, bytearray, memoryview)):
        raise TypeError(
            f"images must be a sequence of ProcessedImage instances, got {type(images).__name__}"
        )
    if not isinstance(images, Sequence):
        raise TypeError(
            f"images must be a sequence, got {type(images).__name__}"
        )
    if len(images) > max_images:
        raise ValueError(
            f"Too many images provided ({len(images)}). Maximum allowed is {max_images}."
        )

    validated: List[ProcessedImage] = []
    for idx, img in enumerate(images):
        if not isinstance(img, ProcessedImage):
            raise TypeError(
                f"Image at index {idx} must be a ProcessedImage instance, got {type(img).__name__}."
            )

        # 1. Format check
        if img.format not in EXPECTED_IMAGE_MIMES:
            raise ValueError(
                f"Image at index {idx} has unsupported format '{img.format}'. Only 'JPEG' and 'PNG' are allowed."
            )

        # 2. MIME type consistency
        expected_mime = EXPECTED_IMAGE_MIMES[img.format]
        if not hasattr(img, "mime_type") or not isinstance(img.mime_type, str) or img.mime_type != expected_mime:
            raise ValueError(
                f"Image at index {idx} MIME type '{getattr(img, 'mime_type', None)}' is inconsistent with format '{img.format}'. Expected '{expected_mime}'."
            )

        # 3. Dimension limits
        if not isinstance(img.width, int) or not isinstance(img.height, int) or img.width <= 0 or img.height <= 0:
            raise ValueError(
                f"Image at index {idx} has invalid dimensions ({img.width}x{img.height}). Must be positive integers."
            )
        if img.width > MAX_DIMENSION or img.height > MAX_DIMENSION:
            raise ValueError(
                f"Image at index {idx} dimensions ({img.width}x{img.height}) exceed maximum allowed dimension of {MAX_DIMENSION}px."
            )

        # 4. Size bounds
        if not isinstance(img.size_bytes, int) or img.size_bytes <= 0 or img.size_bytes > MAX_ENCODED_IMAGE_BYTES:
            raise ValueError(
                f"Image at index {idx} encoded size ({img.size_bytes} bytes) exceeds maximum limit of {MAX_ENCODED_IMAGE_BYTES} bytes."
            )

        # 5. Base64 payload validation
        if not img.base64_data or not isinstance(img.base64_data, str):
            raise ValueError(f"Image at index {idx} has missing or empty base64_data.")
        if not img.base64_data.isascii():
            raise ValueError(f"Image at index {idx} base64_data contains non-ASCII characters.")
        if len(img.base64_data) > MAX_ENCODED_PAYLOAD_BYTES:
            raise ValueError(
                f"Image at index {idx} base64 payload ({len(img.base64_data)} bytes) exceeds limit of {MAX_ENCODED_PAYLOAD_BYTES} bytes."
            )

        # 6. Strict Base64 decoding & payload integrity check
        try:
            decoded_bytes = base64.b64decode(img.base64_data.encode("ascii"), validate=True)
        except (binascii.Error, ValueError) as b64_err:
            raise ValueError(
                f"Image at index {idx} contains invalid or malformed base64 data: {b64_err}"
            ) from b64_err

        if not decoded_bytes:
            raise ValueError(f"Image at index {idx} decoded base64 payload is empty.")

        # 7. Exact byte count match with size_bytes
        if len(decoded_bytes) != img.size_bytes:
            raise ValueError(
                f"Image at index {idx} decoded payload size ({len(decoded_bytes)} bytes) does not match size_bytes ({img.size_bytes} bytes)."
            )

        validated.append(img)
    return validated


class TomSpecialistBase:
    """Base class for internal specialist subagents."""

    agent_name: str = "base"
    role_description: str = "Specialist Agent"
    default_max_turns: int = 5
    default_max_tokens: int = 512
    default_temperature: float = 0.2
    default_num_ctx: int = 2048

    def __init__(
        self,
        engine: InferenceEngine,
        model: str = "qwen2.5:3b",
        *,
        system_prompt: Optional[str] = None,
        max_turns: Optional[int] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        permission_mgr: Optional[PermissionManager] = None,
    ) -> None:
        self.engine = engine
        self.model = model
        self.system_prompt = system_prompt or ""
        self.max_turns = max_turns or self.default_max_turns
        self.temperature = temperature if temperature is not None else self.default_temperature
        self.max_tokens = max_tokens or self.default_max_tokens
        self.permission_mgr = permission_mgr or PermissionManager()
        self.file_ops = SafeFileOperations(permission_manager=self.permission_mgr)
        self.cmd_exec = CommandExecutor(permission_manager=self.permission_mgr)

    def _execute_tool(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
        confirm_callback: Optional[Callable[[str], bool]] = None,
        cancellation_token: Optional[CancellationToken] = None,
    ) -> ToolResult:
        """Verify tool permission through safety bridge and execute using safe services."""
        if cancellation_token and cancellation_token.is_cancelled:
            return ToolResult(
                tool_name=tool_name,
                content="[Cancelled] Operation cancelled by user before tool execution.",
                success=False,
            )

        allowed, reason, decision = verify_specialist_tool_allowed(
            agent_name=self.agent_name,
            tool_name=tool_name,
            tool_args=tool_args,
            permission_mgr=self.permission_mgr,
            confirm_callback=confirm_callback,
        )

        if not allowed:
            logger.warning(
                "Tool execution denied for agent '%s', tool '%s': %s",
                self.agent_name,
                tool_name,
                reason,
            )
            return ToolResult(
                tool_name=tool_name,
                content=f"[Security Policy Denied] {reason}",
                success=False,
            )

        # Execute verified tool
        try:
            norm_tool = tool_name.lower().strip()
            if norm_tool == "file_read":
                path = tool_args.get("path") or tool_args.get("filepath", "")
                res = self.file_ops.read_file(str(path))
                return ToolResult(
                    tool_name=norm_tool,
                    content=res.content if res.success else f"Error reading file: {res.error}",
                    success=res.success,
                )

            if norm_tool == "file_list":
                path = tool_args.get("path") or tool_args.get("dirpath", ".")
                res = self.file_ops.list_dir(str(path))
                return ToolResult(
                    tool_name=norm_tool,
                    content="\n".join(res.items) if res.success else f"Error listing dir: {res.error}",
                    success=res.success,
                )

            if norm_tool == "file_write":
                path = tool_args.get("path") or tool_args.get("filepath", "")
                content = tool_args.get("content", "")
                overwrite = bool(tool_args.get("overwrite", False))
                res = self.file_ops.write_file(
                    path=str(path),
                    content=content,
                    overwrite=overwrite,
                    confirm_callback=confirm_callback,
                )
                return ToolResult(
                    tool_name=norm_tool,
                    content=f"File successfully written to {path}." if res.success else f"Error writing file: {res.error}",
                    success=res.success,
                )

            if norm_tool in ("command_exec", "shell_exec"):
                cmd = tool_args.get("command") or tool_args.get("cmd", "")
                res = self.cmd_exec.execute(
                    cmd_line=str(cmd),
                    timeout=30,
                    confirm_callback=confirm_callback,
                    cancellation_token=cancellation_token,
                )
                output = (res.stdout + ("\n" + res.stderr if res.stderr else "")).strip()
                return ToolResult(
                    tool_name=norm_tool,
                    content=output if res.success else f"Command failed (exit {res.returncode}): {output or res.error}",
                    success=res.success,
                )

            if norm_tool == "system_health":
                health = get_system_health()
                return ToolResult(
                    tool_name=norm_tool,
                    content=json.dumps(health.to_dict(), indent=2),
                    success=True,
                )

            if norm_tool == "top_processes":
                procs = get_top_processes(limit=10)
                lines = [f"PID {p.pid} ({p.name}): CPU {p.cpu_percent:.1f}%, RAM {p.memory_percent:.1f}%" for p in procs]
                return ToolResult(
                    tool_name=norm_tool,
                    content="\n".join(lines) if lines else "No active user processes found.",
                    success=True,
                )

            if norm_tool in ("knowledge_search", "web_search"):
                query = tool_args.get("query", "")
                try:
                    from openjarvis.memory import get_tom_memory
                    mems = get_tom_memory().retrieve(str(query), top_k=3)
                    facts = [f"[{m.category}] {m.content}" for m in mems]
                    return ToolResult(
                        tool_name=norm_tool,
                        content="\n".join(facts) if facts else "No matching memory records found.",
                        success=True,
                    )
                except Exception as _exc:
                    return ToolResult(
                        tool_name=norm_tool,
                        content=f"Knowledge retrieval error: {_exc}",
                        success=False,
                    )

            return ToolResult(
                tool_name=norm_tool,
                content=f"Tool '{norm_tool}' is not implemented.",
                success=False,
            )
        except Exception as exc:
            logger.exception("Error executing tool %s: %s", tool_name, exc)
            return ToolResult(
                tool_name=tool_name,
                content=f"Tool execution exception: {exc}",
                success=False,
            )

    @staticmethod
    def _parse_structured_turn(text: str) -> Dict[str, str]:
        """Parse structured THOUGHT/TOOL/INPUT/FINAL_ANSWER format."""
        out = {"thought": "", "tool": "", "input": "", "final_answer": ""}

        thought_m = re.search(r"THOUGHT:\s*(.+?)(?=\nTOOL:|\nFINAL[_ ]?ANSWER:|\Z)", text, re.DOTALL | re.IGNORECASE)
        if thought_m:
            out["thought"] = thought_m.group(1).strip()

        tool_m = re.search(r"TOOL:\s*(\w+)", text, re.IGNORECASE)
        if tool_m:
            out["tool"] = tool_m.group(1).strip()

        input_m = re.search(r"INPUT:\s*(.+?)(?=\nTHOUGHT:|\nFINAL[_ ]?ANSWER:|\Z)", text, re.DOTALL | re.IGNORECASE)
        if input_m:
            out["input"] = input_m.group(1).strip()

        final_m = re.search(r"FINAL[_ ]?ANSWER:\s*(.+)", text, re.DOTALL | re.IGNORECASE)
        if final_m:
            out["final_answer"] = final_m.group(1).strip()

        return out

    def run(
        self,
        task: str,
        context_facts: Optional[Sequence[str]] = None,
        cancellation_token: Optional[CancellationToken] = None,
        confirm_callback: Optional[Callable[[str], bool]] = None,
        *,
        images: Optional[Sequence[ProcessedImage]] = None,
    ) -> AgentResult:
        """Execute specialist reasoning loop sequentially on task."""
        # 1. Immediate cancellation check
        if cancellation_token and cancellation_token.is_cancelled:
            logger.info("Agent run cancelled before starting for %s", self.agent_name)
            return AgentResult(
                content="Task was cancelled by user.",
                metadata={"cancelled": True, "agent": self.agent_name},
            )

        # 2. Validate images if provided
        try:
            validated_images = validate_processed_images(images)
        except (TypeError, ValueError) as val_err:
            logger.warning("Image validation failed for agent '%s': %s", self.agent_name, val_err)
            return AgentResult(
                content=f"Image validation error: {val_err}",
                metadata={"error": str(val_err), "invalid_image": True, "agent": self.agent_name},
            )

        messages: List[Message] = []

        # System prompt with structured format instructions
        sys_content = (
            f"{self.system_prompt}\n\n"
            f"EXECUTION PROTOCOL:\n"
            f"You may reason step-by-step using this format:\n"
            f"THOUGHT: <your reasoning>\n"
            f"TOOL: <tool_name>\n"
            f"INPUT: <json_arguments>\n\n"
            f"When you have finished your analysis or task, provide:\n"
            f"FINAL_ANSWER: <clear, factual synthesis of findings>\n"
            f"Do not call tools if you already have enough information."
        )
        messages.append(Message(role=Role.SYSTEM, content=sys_content))

        # User task prompt with compact facts
        user_parts = [f"TASK: {task}"]
        if context_facts:
            facts_str = "\n".join(f"- {f}" for f in context_facts)
            user_parts.append(f"RELEVANT CONTEXT:\n{facts_str}")

        base64_images = [img.base64_data for img in validated_images] if validated_images else None
        messages.append(
            Message(
                role=Role.USER,
                content="\n\n".join(user_parts),
                images=base64_images,
            )
        )

        all_tool_results: List[ToolResult] = []
        turns = 0
        last_content = ""

        while turns < self.max_turns:
            turns += 1

            # Check cancellation before generating next turn
            if cancellation_token and cancellation_token.is_cancelled:
                logger.info("Agent run cancelled during turn %d for %s", turns, self.agent_name)
                return AgentResult(
                    content="Task was cancelled by user.",
                    tool_results=all_tool_results,
                    turns=turns,
                    metadata={"cancelled": True, "agent": self.agent_name},
                )

            gen_kwargs: Dict[str, Any] = {
                "num_ctx": self.default_num_ctx,
            }
            if cancellation_token:
                gen_kwargs["cancellation_token"] = cancellation_token

            try:
                res = self.engine.generate(
                    messages,
                    model=self.model,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    **gen_kwargs,
                )
            except Exception as exc:
                logger.error("Engine generation failed in %s: %s", self.agent_name, exc)
                return AgentResult(
                    content=f"Specialist encountered an error during inference: {exc}",
                    tool_results=all_tool_results,
                    turns=turns,
                    metadata={"error": str(exc), "agent": self.agent_name},
                )

            # Check if generation was cancelled at engine level
            if (isinstance(res, dict) and res.get("cancelled")) or (cancellation_token and cancellation_token.is_cancelled):
                logger.info("Agent run cancelled during inference for %s", self.agent_name)
                return AgentResult(
                    content="Task was cancelled by user.",
                    tool_results=all_tool_results,
                    turns=turns,
                    metadata={"cancelled": True, "agent": self.agent_name},
                )

            content = (res.get("content", "") if isinstance(res, dict) else str(res)).strip()
            last_content = content

            # Check for native tool_calls first
            tool_calls = res.get("tool_calls", []) if isinstance(res, dict) else []
            if tool_calls:
                messages.append(Message(role=Role.ASSISTANT, content=content))
                for tc in tool_calls:
                    tc_name = getattr(tc, "name", None) or tc.get("name", "")
                    tc_args = getattr(tc, "arguments", None) or tc.get("arguments", {})
                    if isinstance(tc_args, str):
                        try:
                            tc_args = json.loads(tc_args)
                        except Exception:
                            tc_args = {}

                    if cancellation_token and cancellation_token.is_cancelled:
                        return AgentResult(
                            content="Task was cancelled by user.",
                            tool_results=all_tool_results,
                            turns=turns,
                            metadata={"cancelled": True, "agent": self.agent_name},
                        )

                    t_res = self._execute_tool(
                        tc_name,
                        tc_args,
                        confirm_callback=confirm_callback,
                        cancellation_token=cancellation_token,
                    )
                    all_tool_results.append(t_res)
                    messages.append(
                        Message(
                            role=Role.USER,
                            content=f"TOOL_RESULT ({tc_name}):\n{t_res.content}",
                        )
                    )
                continue

            # Parse structured format
            parsed = self._parse_structured_turn(content)

            if parsed["final_answer"]:
                return AgentResult(
                    content=parsed["final_answer"],
                    tool_results=all_tool_results,
                    turns=turns,
                    metadata={"agent": self.agent_name, "completed": True},
                )

            if parsed["tool"]:
                messages.append(Message(role=Role.ASSISTANT, content=content))
                tool_name = parsed["tool"]
                raw_input = parsed["input"]
                try:
                    tool_args = json.loads(raw_input) if raw_input else {}
                except Exception:
                    tool_args = {"query": raw_input, "path": raw_input, "command": raw_input}

                if cancellation_token and cancellation_token.is_cancelled:
                    return AgentResult(
                        content="Task was cancelled by user.",
                        tool_results=all_tool_results,
                        turns=turns,
                        metadata={"cancelled": True, "agent": self.agent_name},
                    )

                t_res = self._execute_tool(
                    tool_name,
                    tool_args,
                    confirm_callback=confirm_callback,
                    cancellation_token=cancellation_token,
                )
                all_tool_results.append(t_res)
                messages.append(
                    Message(
                        role=Role.USER,
                        content=f"Observation for {tool_name}:\n{t_res.content}",
                    )
                )
                continue

            # Neither tool call nor final answer: model delivered full answer as content
            return AgentResult(
                content=content,
                tool_results=all_tool_results,
                turns=turns,
                metadata={"agent": self.agent_name, "direct_answer": True},
            )

        # Max turns reached
        return AgentResult(
            content=last_content or "Specialist reached maximum analysis turns without final conclusion.",
            tool_results=all_tool_results,
            turns=turns,
            metadata={"max_turns_exceeded": True, "agent": self.agent_name},
        )


__all__ = ["TomSpecialistBase", "validate_processed_images"]
