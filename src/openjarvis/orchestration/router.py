"""Intent classification and routing engine for Tom's multi-agent orchestrator.

Classifies incoming user queries into:
- FAST_PATH: Zero-LLM deterministic answers (time, date, direct task/reminder CRUD).
- DIRECT: Conversational chitchat, preferences, general Q&A handled directly by Tom Core.
- SPECIALIST_RESEARCH: Information gathering, document reading, evidence synthesis.
- SPECIALIST_CODING: Code analysis, syntax checks, bug diagnosis, patch suggestions, unit tests.
- SPECIALIST_SYSTEM: Deep system health diagnostics, load triage, process bottlenecks.
- AMBIGUOUS: Vague requests requiring targeted clarification from boss.
"""

from __future__ import annotations

import enum
import logging
import re
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


class IntentType(str, enum.Enum):
    """Categorization of query intent for agent dispatch."""

    FAST_PATH = "FAST_PATH"
    DIRECT = "DIRECT"
    SPECIALIST_RESEARCH = "SPECIALIST_RESEARCH"
    SPECIALIST_CODING = "SPECIALIST_CODING"
    SPECIALIST_SYSTEM = "SPECIALIST_SYSTEM"
    SPECIALIST_VISION = "SPECIALIST_VISION"
    SPECIALIST_DESKTOP = "SPECIALIST_DESKTOP"
    SPECIALIST_ENVIRONMENT = "SPECIALIST_ENVIRONMENT"
    SPECIALIST_NAVIGATION = "SPECIALIST_NAVIGATION"
    SPECIALIST_SCHEDULING = "SPECIALIST_SCHEDULING"
    SPECIALIST_ROUTINE = "SPECIALIST_ROUTINE"
    SPECIALIST_SECURITY = "SPECIALIST_SECURITY"
    AMBIGUOUS = "AMBIGUOUS"


# Common vague phrasing requiring targeted clarification
AMBIGUOUS_PATTERNS = [
    (
        r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:research\s+(?:that|it|this|something)|look\s+into\s+it)\s*$",
        "What specific topic or question would you like me to research for you, boss?",
    ),
    (
        r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:fix\s+(?:it|this|the\s+bug|the\s+code)|debug\s+it)\s*$",
        "Which file or bug would you like me to analyze and fix, boss? Please specify the script or error.",
    ),
    (
        r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:check\s+the\s+code|run\s+the\s+tests|run\s+tests)\s*$",
        "Which test suite or repository path should I run tests on, boss?",
    ),
    (
        r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:run\s+diagnostics|check\s+diagnostics)\s*$",
        "Would you like a general system health check, or should I triage a specific resource like CPU or memory, boss?",
    ),
]

# Patterns routed to Coding Agent
CODING_PATTERNS = [
    r"\b(?:analyze|review|check|inspect|audit)\s+(?:this\s+|the\s+)?(?:python\s+|javascript\s+|rust\s+|bash\s+)?(?:script|code|file|function|repo|repository)\b",
    r"\b(?:syntax\s+error|syntax\s+bugs?|type\s+error|compile\s+error|traceback|exception)\b",
    r"\b(?:run\s+unit\s*tests?|run\s+pytest|run\s+tests?\s+on|execute\s+tests?)\b",
    r"\b(?:refactor|write\s+a\s+patch|generate\s+a\s+diff|fix\s+the\s+bug\s+in|debug\s+the\s+issue\s+in)\b",
    r"\b(?:git\s+diff|git\s+status|git\s+log)\b",
    r"\b(?:pep\s*8|linter|flake8|mypy|ruff)\b",
]

# Patterns routed to System Agent (diagnostics & triage beyond simple scalar queries)
SYSTEM_PATTERNS = [
    r"\b(?:diagnose\s+(?:system|why\s+the\s+system|performance|lag|slowdown))\b",
    r"\b(?:triage\s+(?:memory|cpu|disk|load))\b",
    r"\b(?:why\s+is\s+(?:my\s+)?(?:laptop(?:\s+fan)?|cpu|ram|memory|fan|system)\s+(?:running\s+hot|spinning|spiking|high|slow|lagging))\b",
    r"\b(?:analyze|investigate)\s+(?:high\s+load|system\s+health|top\s+processes|resource\s+usage|load\s+on\s+the\s+host)\b",
    r"\b(?:check\s+top\s+processes|which\s+processes\s+are\s+consuming|memory\s+hogs?)\b",
]

# Patterns routed to Research Agent
RESEARCH_PATTERNS = [
    r"\b(?:research|look\s+up\s+information\s+on|find\s+(?:out\s+about|articles|papers|docs\s+on))\b",
    r"\b(?:summarize\s+(?:documentation|docs|the\s+paper|the\s+article|the\s+spec))\b",
    r"\b(?:what\s+is\s+the\s+latest\s+(?:findings|research|developments?)\s+on)\b",
    r"\b(?:gather\s+(?:info|information|evidence)\s+(?:on|about))\b",
    r"\b(?:deep\s+dive\s+into|comprehensive\s+report\s+on)\b",
    r"\b(?:investigate\s+(?!high\s+load|system|load|cpu|memory|processes))",
]

# Simple fast-path patterns handled deterministically by SituationalEngine/AutomationEngine
FAST_PATH_PATTERNS = [
    r"\b(?:what(?:'s|\s+is)\s+the\s+time|what\s+time\s+is\s+it|current\s+time)\b",
    r"\b(?:what(?:'s|\s+is)\s+today(?:'s)?\s+date|what\s+date\s+is\s+today|today(?:'s)?\s+date)\b",
    r"\b(?:what\s+day\s+is\s+it|day\s+of\s+the\s+week)\b",
    r"\b(?:what(?:'s|\s+is)\s+my\s+battery|battery\s+percentage|battery\s+level)\b",
    r"^(?:tom[,\s]+)?(?:please\s+)?remind\s+me\s+",
    r"\b(?:list|show)\s+(?:my\s+)?(?:active\s+|all\s+)?(?:reminders|tasks|schedule)\b",
]

# Patterns for visual requests
VISION_SCREEN_PATTERNS = [
    r"\b(?:what(?:'s|\s+is)\s+on\s+my\s+screen|look\s+at\s+my\s+screen|capture\s+(?:my\s+)?screen|take\s+a\s+screenshot|screen\s+capture|inspect\s+my\s+screen|read\s+my\s+screen|check\s+my\s+screen|what\s+is\s+showing\s+on\s+my\s+desktop|inspect\s+my\s+desktop|show\s+my\s+screen)\b",
]

VISION_CAMERA_PATTERNS = [
    r"\b(?:look\s+at\s+me|check\s+(?:my\s+)?webcam|capture\s+from\s+camera|camera\s+capture|webcam\s+capture|take\s+a\s+photo|take\s+a\s+picture|snapshot\s+from\s+camera|look\s+through\s+the\s+camera|what\s+does\s+the\s+camera\s+see|capture\s+(?:a\s+)?(?:webcam|camera)\s+frame)\b",
]

VISION_FILE_PATTERNS = [
    r"\b(?:inspect|analyze|examine|look\s+at|read|describe)\s+(?:the\s+|this\s+)?(?:image|picture|photo|graphic)\s+([^\s]+\.(?:png|jpe?g|webp|gif))\b",
    r"\b(?:inspect|analyze|examine|look\s+at|read|describe)\s+([^\s]+\.(?:png|jpe?g|webp|gif))\b",
]

VISION_AMBIGUOUS_PATTERNS = [
    (
        r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:look\s+at\s+this|what\s+do\s+you\s+see|analyze\s+this|tell\s+me\s+what\s+you\s+see|inspect\s+this)\s*$",
        "Would you like me to look at your screen, use the camera, or analyze an image in your workspace, boss?",
    ),
]

VISION_CONFLICTING_PATTERNS = [
    (
        r"(?=.*\b(?:screen|screenshot|desktop)\b)(?=.*\b(?:camera|webcam)\b)",
        "I can only inspect one visual source at a time, boss. Would you like me to capture your screen or your webcam?",
    ),
    (
        r"(?=.*\b[^\s]+\.(?:png|jpe?g|webp|gif)\b)(?=.*\b(?:screen|screenshot|camera|webcam)\b)",
        "I can only inspect one visual source at a time, boss. Would you like me to inspect the workspace file or use live capture?",
    ),
]

# Ambiguous desktop interaction phrasing requiring targeted clarification
DESKTOP_AMBIGUOUS_PATTERNS = [
    (
        r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:click\s+(?:it|this|that|something|on\s+the\s+screen|somewhere)|click)\s*$",
        "Which button or control would you like me to click, boss?",
    ),
    (
        r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:type\s+(?:something|text|it|this)|enter\s+text)\s*$",
        "What text would you like me to type, and into which field, boss?",
    ),
    (
        r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:switch\s+windows?|change\s+windows?)\s*$",
        "Which window or application would you like me to switch to, boss?",
    ),
    (
        r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:close\s+(?:it|this|the\s+window|the\s+app|the\s+application))\s*$",
        "Which application or window would you like me to close, boss?",
    ),
    (
        r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:open\s+(?:it|this|something|an\s+app)|launch\s+(?:it|this|something|an\s+app))\s*$",
        "Which application would you like me to open, boss?",
    ),
]

# Patterns routed to Desktop Specialist Agent
DESKTOP_PATTERNS = [
    # Active window & running applications observation
    r"\b(?:show\s+(?:me\s+)?(?:the\s+)?active\s+window|what(?:'s|\s+is)\s+(?:the\s+)?active\s+window|which\s+window\s+is\s+active|currently\s+active\s+window)\b",
    r"\b(?:list\s+(?:all\s+)?(?:open\s+)?windows|what\s+windows\s+are\s+open|show\s+(?:me\s+)?(?:open\s+)?windows|running\s+applications|list\s+running\s+apps|what\s+applications\s+are\s+running)\b",
    r"\b(?:inspect\s+(?:the\s+)?(?:active\s+)?window|get\s+window\s+metadata)\b",

    # Visual target finding / grounding on desktop
    r"\b(?:find|locate|where\s+is)\s+(?:the\s+)?(.+?\b(?:button|field|input|box|entry|tab|menu|window|icon|checkbox))\b",

    # Mouse interaction
    r"\b(?:click|double\s+click)\s+(?:at\s+|coordinates?\s+)?\(?(?:x\s*[:=]\s*)?\d+\s*(?:,\s*|\s+)(?:y\s*[:=]\s*)?\d+\)?\b",
    r"\b(?:click|double\s+click|select)\s+(?:on\s+)?(?:the\s+)?([a-zA-Z0-9_\-\s]+?)(?:[\.\,\;\!\?]\s*|\s*)$",
    r"\b(?:press|select)\s+(?:on\s+)?(?:the\s+)?(.+?\b(?:button|field|input|box|entry|tab|menu|item|icon|link|checkbox))\b",
    r"\b(?:scroll\s+(?:up|down)|move\s+(?:the\s+)?mouse\s+to)\b",

    # Keyboard interaction
    r"\b(?:type|enter)\s+(?:.+?)\s+(?:into|in)\s+(?:the\s+)?(.+?\b(?:field|input|box|entry|bar|editor|text|search))\b",
    r"\b(?:type|enter|write)\s+this\s+text\s+into\b",
    r"\b(?:press|hit)\s+(?:the\s+)?(?:shortcut\s+|combination\s+|hotkey\s+|key\s+)?(?:enter|return|escape|esc|tab|space|backspace|delete|del|ctrl|control|alt|shift|super|win|meta|[a-zA-Z0-9_\+\-]+)\s*(?:key)?\b",
    r"\b(?:ctrl|alt|shift|super)\s*[\+\-]\s*[a-zA-Z0-9_\-]+\b",

    # Compound browser search (e.g. Open Chrome and search for kettle, Search for Python tutorials in Firefox)
    r"\b(?:open|launch|start)\s+(?:the\s+)?(?:chrome|firefox|brave|chromium|google[- ]chrome|browser)\s*(?:app|application|browser)?\s+and\s+(?:(?:please\s+)?(?:do|perform|run|conduct|execute|make)?\s*(?:a\s+)?(?:search|lookup|look\s*up)\s*(?:for\s*)?)(?:.+)",
    r"\b(?:(?:do|perform|run|conduct|execute|make)?\s*(?:a\s+)?(?:search|lookup|look\s*up)\s*(?:for\s*)?)(?:.+?)\s*\b(?:in|on|using|via|with)\b\s+(?:the\s+)?(?:chrome|firefox|brave|chromium|google[- ]chrome|the\s+browser|browser)\b",

    # Application launching (e.g. Open Firefox, Open Chrome, Launch terminal, Start gedit)
    r"\b(?:open|launch|start)\s+(?:the\s+)?(?:browser|editor|terminal|firefox|chrome|google-chrome|google\s+chrome|chromium|gedit|calculator|settings|files|nautilus|gnome-[a-z]+|[a-z0-9_-]+)\s*(?:app|application|window)?\b",

    # Window switching / activation
    r"\b(?:switch\s+to|activate|focus|bring\s+up)\s+(?:the\s+)?(.+?\s*(?:window|app|application|editor|browser|firefox|terminal))\b",

    # Window closing
    r"\b(?:close|quit|exit|terminate|kill)\s+(?:this\s+application|this\s+app|the\s+active\s+window|firefox|chromium|gedit|terminal|[a-zA-Z0-9_-]+\s*(?:app|application|window))\b",

    # Unsupported window operations
    r"\b(?:move|resize|minimize|maximize)\s+(?:the\s+)?(?:active\s+)?window\b",
]

# Ambiguous smart environment phrasing requiring targeted clarification
ENVIRONMENT_AMBIGUOUS_PATTERNS = [
    (
        r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:check\s+the\s+sensors?|check\s+smart\s+home|check\s+devices)\s*$",
        "Would you like me to check lights, temperature sensors, motion sensors, or contact sensors, boss?",
    ),
]

# Patterns routed to Smart Environment Specialist Agent
ENVIRONMENT_PATTERNS = [
    # Device discovery & listing
    r"\b(?:list|show|what)\s+(?:are\s+)?(?:all\s+)?(?:my\s+)?connected\s+devices\b",
    r"\b(?:list|show)\s+(?:all\s+)?(?:smart\s+|iot\s+)?devices\b",
    r"\b(?:which|what|list|show)\s+(?:smart\s+|connected\s+|iot\s+)?devices\s+(?:are\s+)?(?:available|connected)\b",
    r"\b(?:what|which)\s+smart\s+devices\b",
    r"\b(?:connected\s+smart\s+devices|smart\s+home\s+devices|connected\s+devices)\b",

    # Lights queries & state changes
    r"\b(?:are|is)\s+(?:the\s+)?(.+?\s+)?(?:lights?|lamps?)\s+(?:on|off)\b",
    r"\b(?:turn\s+on|turn\s+off|switch\s+on|switch\s+off|dim|brighten)\s+(?:the\s+)?(.+?\s+)?(?:lights?|lamps?)\b",
    r"\b(?:set\s+(?:the\s+)?(.+?\s+)?(?:brightness|light\s+brightness))\b",
    r"\b(?:set\s+(?:the\s+)?(.+?\s+)?(?:lights?|lamps?)\s+(?:brightness|to\s+\d+))\b",
    r"\b(?:is\s+the\s+bedroom\s+light\s+on|are\s+the\s+bedroom\s+lights\s+on)\b",
    r"\b(?:check\s+(?:the\s+)?(?:smart\s+)?lights?|light\s+status)\b",

    # Temperature & climate sensors
    r"\b(?:what(?:'s|\s+is)\s+the\s+temperature|temperature\s+in|how\s+(?:warm|cold)\s+is\s+it)\b",
    r"\b(?:living\s+room|bedroom|kitchen|garage|outdoor|balcony|room)\s+temperature\b",
    r"\b(?:current\s+temperature|climate\s+sensor|temp\s+reading|temperature\s+reading)\b",
    r"\b(?:set\s+(?:the\s+)?temperature)\b",

    # Motion sensors
    r"\b(?:show\s+(?:me\s+)?all\s+motion\s+sensors|list\s+motion\s+sensors|any\s+motion\s+sensors?)\b",
    r"\b(?:any\s+motion|motion\s+detected|motion\s+sensor)\b",

    # Door / window contact sensors
    r"\b(?:is\s+(?:the\s+)?(?:front\s+door|back\s+door|balcony\s+door|garage\s+door|door|window)\s+(?:sensor\s+)?(?:showing\s+)?(?:open|closed))\b",
    r"\b(?:door\s+sensor|window\s+sensor|contact\s+sensor)\b",
    r"\b(?:is\s+the\s+(?:front|back|balcony|garage)\s+door\s+(?:open|closed))\b",
]

# Ambiguous navigation phrasing requiring targeted clarification
NAVIGATION_AMBIGUOUS_PATTERNS = [
    (
        r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:navigate|directions|plan\s+a\s+route|how\s+do\s+i\s+get\s+there)\s*$",
        "Where would you like to navigate to, boss?",
    ),
    (
        r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:how\s+far\s+is\s+it|what\s+is\s+the\s+distance|what(?:'s|\s+is)\s+the\s+distance)\s*$",
        "Which origin and destination would you like me to check the distance between, boss?",
    ),
]

# Patterns routed to Personal Navigation Specialist Agent
NAVIGATION_PATTERNS = [
    # Distance queries
    r"\b(?:how\s+far\s+is\s+.+?\s+from\s+.+?)\b",
    r"\b(?:distance\s+(?:between|from)\s+.+?\s+(?:and|to)\s+.+?)\b",
    r"\b(?:what(?:'s|\s+is)\s+the\s+distance\s+(?:between|from)\s+.+?)\b",

    # Route planning queries
    r"\b(?:find|plan|show|get|calculate)\s+(?:me\s+)?(?:a\s+)?route\s+(?:from\s+.+?\s+)?to\s+.+?\b",
    r"\b(?:find|plan|show|get|calculate)\s+(?:me\s+)?(?:a\s+)?(?:route|directions)\b",
    r"\b(?:directions\s+(?:between|from|to)|navigate\s+(?:between|from|to)|how\s+(?:do\s+i|to)\s+get\s+(?:from|to))\s+.+?\b",
    r"\b(?:give\s+me\s+directions|show\s+me\s+directions|find\s+directions|plan\s+directions)\b",
    r"\b(?:route\s+(?:between|from\s+.+?\s+to))\b",
    r"\b(?:offline\s+route\s+(?:to|from))\b",
    r"\b(?:travel\s+time\s+(?:from\s+.+?\s+)?to\s+.+?)\b",
    r"\b(?:how\s+long\s+(?:will|does)\s+it\s+take\s+to\s+(?:get|drive|walk|cycle)\s+to\s+.+?)\b",
]

# Ambiguous scheduling phrasing requiring targeted clarification
SCHEDULING_AMBIGUOUS_PATTERNS = [
    (
        r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:check\s+(?:my\s+)?schedule|check\s+appointments|check\s+conflicts|schedule\s+conflicts)\s*$",
        "Which day would you like me to check for schedule and appointment conflicts, boss?",
    ),
    (
        r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:when\s+should\s+i\s+leave|departure\s+time|when\s+to\s+leave)\s*$",
        "Which appointment or destination should I calculate departure time for, boss?",
    ),
]

# Patterns routed to Travel-Aware Scheduling Specialist Agent
SCHEDULING_PATTERNS = [
    # Schedule conflict checks
    r"\b(?:conflicts?|overlap|overlapping)\s+(?:in\s+(?:my\s+)?schedule|between\s+(?:my\s+)?(?:appointments?|meetings?)|today|tomorrow)\b",
    r"\b(?:do\s+i\s+have\s+(?:any\s+)?(?:appointment\s+|schedule\s+)?conflicts?)\b",
    r"\b(?:any\s+(?:schedule\s+|appointment\s+)?conflicts?\s*(?:today|tomorrow|this\s+week)?)\b",
    r"\b(?:are\s+there\s+(?:any\s+)?(?:overlapping|conflicting)\s+(?:appointments|meetings|events))\b",
    r"\b(?:check\s+(?:my\s+)?schedule\s+(?:for|on)\s+(?:today|tomorrow|[a-zA-Z0-9_-]+))\b",
    r"\b(?:check|review|inspect|view|show|what\s+is)\s+(?:today's|tomorrow's|(?:my\s+)?schedule\s+(?:for\s+|on\s+)?(?:today|tomorrow|[a-zA-Z0-9_-]+)|my\s+schedule\s+today)\b",
    r"\b(?:check|review|inspect)\s+today'?s\s+schedule\b",
    r"\b(?:what(?:'s|\s+is)\s+(?:my\s+)?schedule\s+(?:for\s+)?(?:today|tomorrow))\b",
    r"\b(?:check\s+whether\s+(?:my\s+)?(?:two\s+)?(?:appointments|meetings)\s+have\s+enough\s+travel\s+time)\b",
    r"\b(?:enough\s+travel\s+time\s+between\s+(?:my\s+)?(?:appointments?|meetings?))\b",

    # Realistic schedule checks
    r"\b(?:is\s+(?:my\s+|today's\s+|the\s+)?schedule\s+realistic|are\s+(?:my\s+)?appointments\s+realistic|realistic\s+schedule)\b",
    r"\b(?:schedule\s+(?:feasible|realistic))\b",

    # Reachability & departure timing
    r"\b(?:can\s+i\s+reach\s+(?:my\s+)?(?:next\s+)?(?:appointment|meeting)\s+on\s+time)\b",
    r"\b(?:will\s+i\s+(?:make\s+it|reach|be\s+on\s+time)\s+to\s+(?:my\s+)?(?:next\s+)?(?:appointment|meeting))\b",
    r"\b(?:when\s+should\s+i\s+leave\s+for\s+.+?)\b",
    r"\b(?:what\s+time\s+(?:should|do)\s+i\s+need\s+to\s+leave\s+for\s+.+?)\b",
    r"\b(?:suggested\s+departure\s+time\s+for\s+.+?)\b",
]

# Ambiguous routine phrasing requiring targeted clarification
ROUTINE_AMBIGUOUS_PATTERNS = [
    (
        r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:predict\s+(?:my\s+)?schedule|predict\s+(?:my\s+)?day|what\s+will\s+i\s+do|predict\s+my\s+routines?)\s*$",
        "Which day would you like me to predict routines for, boss?",
    ),
    (
        r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:forget\s+routine|dismiss\s+routine|delete\s+routine)\s*$",
        "Which routine would you like me to forget or delete, boss?",
    ),
]

# Patterns routed to Routine Learning & Predictive Specialist Agent
ROUTINE_PATTERNS = [
    # Opt-in & Opt-out
    r"\b(?:enable|start|turn\s+on)\s+(?:routine\s+learning|learning\s+my\s+routines|my\s+routines)\b",
    r"\b(?:stop|disable|turn\s+off)\s+(?:routine\s+learning|learning\s+my\s+routines|my\s+routines)\b",

    # Routine listing & inspection
    r"\b(?:what\s+routines\s+(?:have\s+you\s+learned|are\s+learned)|show\s+(?:my\s+)?routines|list\s+(?:my\s+)?routines|what\s+are\s+my\s+routines)\b",
    r"\b(?:what\s+habits\s+(?:have\s+you\s+learned|do\s+you\s+know))\b",
    r"\b(?:check\s+(?:my\s+)?learned\s+routines)\b",

    # Predictions & likely activities
    r"\b(?:what\s+am\s+i\s+likely\s+to\s+do\s+(?:today|tomorrow|yesterday|[a-zA-Z0-9_-]+))\b",
    r"\b(?:what\s+are\s+my\s+predicted\s+routines\s*(?:for\s+(?:today|tomorrow|[a-zA-Z0-9_-]+))?)\b",
    r"\b(?:predict\s+(?:my\s+)?(?:routines?|schedule)\s+for\s+(?:today|tomorrow|[a-zA-Z0-9_-]+))\b",
    r"\b(?:what\s+is\s+my\s+usual\s+routine\s+(?:for\s+(?:today|tomorrow|[a-zA-Z0-9_-]+))?)\b",
    r"\b(?:likely\s+to\s+do\s+(?:today|tomorrow|[a-zA-Z0-9_-]+))\b",

    # Explanations
    r"\b(?:why\s+did\s+you\s+predict\s+(?:that|this))\b",
    r"\b(?:explain\s+(?:this\s+|your\s+)?prediction)\b",

    # Dismissal, correction, deletion & clearing
    r"\b(?:forget\s+(?:this\s+)?routine|dismiss\s+(?:this\s+)?routine)\b",
    r"\b(?:dismiss\s+the\s+routine|forget\s+the\s+routine)\b",
    r"\b(?:delete\s+routine|remove\s+routine)\b",
    r"\b(?:clear\s+(?:all\s+)?(?:routine\s+data|learned\s+routines|routines))\b",
]

# Ambiguous security phrasing requiring targeted clarification
SECURITY_AMBIGUOUS_PATTERNS = [
    (
        r"^(?:tom[,\s]+)?(?:please\s+)?(?:can\s+you\s+)?(?:could\s+you\s+)?(?:check\s+security|security\s+check)\s*$",
        "Would you like me to audit open listening ports, check workspace file permissions, or scan for credential leaks, boss?",
    ),
]

# Patterns routed to Security & System Hardening Specialist Agent
SECURITY_PATTERNS = [
    # Listening ports / network sockets
    r"\b(?:audit|check|list|show|scan|find)\s+(?:all\s+)?(?:open\s+|listening\s+|active\s+)?(?:ports?|sockets?|network\s+ports?|listening\s+services?)\b",
    r"\b(?:what|which)\s+ports\s+are\s+(?:open|listening)\b",
    r"\b(?:ports?\s+are\s+(?:open|listening))\b",
    r"\bis\s+port\s+\d+\s+listening\b",
    r"\b(?:listening\s+ports?|open\s+ports?|socket\s+audit|port\s+audit)\b",

    # System security audit & vulnerability scanning
    r"\b(?:audit|scan|check)\s+(?:(?:the\s+|this\s+)?system\s+)?(?:for\s+)?(?:security|vulnerabilit(?:y|ies)|hardening)\b",
    r"\b(?:system\s+hardening|security\s+audit|vulnerability\s+scan(?:ning)?|vulnerabilit(?:y|ies))\b",
    r"\b(?:run\s+(?:a\s+)?security\s+audit|system\s+security\s+check)\b",

    # Workspace permissions & sensitive keys
    r"\b(?:check|audit|scan|inspect)\s+(?:workspace\s+)?(?:permissions?|file\s+permissions?)\b",
    r"\b(?:world-writable|world\s+writable)\s+(?:files?|scripts?|dirs?|directories?)?\b",
    r"\b(?:exposed|unprotected|insecure)\s+(?:private\s+)?(?:keys?|ssh\s+keys?|credentials?|secrets?)\b",
    r"\b(?:check|scan)\s+(?:for\s+)?(?:leaked\s+|exposed\s+)?(?:credentials?|secrets?|api\s+keys?|tokens?)\b",
    r"\b(?:workspace\s+permission\s+check|workspace\s+security)\b",

    # Cooperative security audit, system posture & prioritized remediation
    r"\b(?:verify|check|evaluate|assess|what\s+is)\s+(?:our\s+|the\s+)?(?:system\s+)?(?:security\s+)?posture\b",
    r"\b(?:security\s+posture|posture\s+check|posture\s+report|posture\s+score|posture\s+grade)\b",
    r"\b(?:cooperative\s+security\s+audit|cross-check\s+security|cooperative\s+audit)\b",
    r"\b(?:prioritized\s+remediation|security\s+remediation|remediation\s+recommendations?|hardening\s+verification)\b",
    r"\b(?:how\s+secure\s+is\s+(?:the|my|our)\s+system)\b",

    # Vulnerability intelligence & CVE correlation
    r"\b(?:cve|cves|cve\s+correlation|vulnerability\s+intelligence)\b",
    r"\b(?:scan|check|search)\s+(?:for\s+)?(?:cves?|known\s+vulnerabilities|package\s+vulnerabilities)\b",
    r"\b(?:are\s+(?:any\s+)?(?:of\s+my\s+)?(?:packages|dependencies)\s+vulnerable)\b",

    # Security monitoring, anomaly detection & baseline tracking
    r"\b(?:detect|check(?:\s+for)?|scan\s+for|find)\s+(?:security\s+)?anomal(?:y|ies)\b",
    r"\b(?:security\s+anomal(?:y|ies)|anomaly\s+detection)\b",
    r"\b(?:establish|create|update|record|set|save)\s+(?:a\s+)?(?:security\s+)?baseline\b",
    r"\b(?:check(?:\s+for)?|detect|scan\s+for|find)\s+(?:suspicious\s+changes?|suspicious\s+activity|security\s+drift|posture\s+drift)\b",
    r"\b(?:suspicious\s+changes?|suspicious\s+activity)\b",
    r"\b(?:compare\s+(?:with|against|to)\s+(?:the\s+)?(?:security\s+)?baseline)\b",
    r"\b(?:monitor\s+(?:system\s+)?security|security\s+monitoring)\b",
    r"\b(?:any\s+(?:suspicious\s+)?(?:new\s+)?(?:ports?|processes?|sockets?))\b",

    # Security hardening playbooks & verification
    r"\b(?:generate|create|show|build|get)\s+(?:a\s+)?(?:security\s+)?(?:hardening\s+)?playbook\b",
    r"\b(?:hardening\s+playbook|security\s+playbook)\b",
    r"\b(?:apply|execute|run)\s+(?:the\s+)?(?:security\s+)?(?:hardening\s+)?playbook\b",
    r"\b(?:apply\s+hardening|execute\s+hardening|harden\s+(?:the\s+)?system|fix\s+security\s+issues)\b",
    r"\b(?:remediation\s+plan|hardening\s+plan)\b",

    # Security incident response & forensics guidance
    r"\b(?:investigate|analyze|assess)\s+(?:the\s+|this\s+)?(?:security\s+)?(?:incident|breach|compromise)\b",
    r"\b(?:security\s+incident|incident\s+response|incident\s+investigation)\b",
    r"\b(?:digital\s+forensics|forensic\s+(?:evidence|analysis|investigation|timeline))\b",
    r"\b(?:collect\s+evidence|evidence\s+collection|timeline\s+of\s+events)\b",
    r"\b(?:containment\s+guidance|how\s+to\s+contain\s+(?:the\s+)?incident)\b",
    r"\b(?:investigate\s+(?:suspicious\s+activity|suspicious\s+process(?:es)?|compromised\s+system(?:s)?|compromise|breach))\b",
    r"\b(?:suspicious\s+process(?:es)?|compromised\s+system(?:s)?)\b",

    # Tamper-evident audit logging & security compliance reports
    r"\b(?:verify|check|audit)\s+(?:the\s+)?(?:audit\s+log|audit\s+trail|merkle\s+chain|hash\s+chain|log\s+integrity)\b",
    r"\b(?:audit\s+log\s+integrity|audit\s+trail\s+verification|tamper\s+detection|merkle\s+audit)\b",
    r"\b(?:generate|show|get|export)\s+(?:a\s+)?(?:security\s+)?compliance\s+report\b",
    r"\b(?:security\s+compliance|compliance\s+report|compliance\s+audit|compliance\s+check|compliance\s+status)\b",
]


class IntentRouter:
    """Classifies user queries to determine routing."""

    def __init__(self) -> None:
        self._ambiguous_compiled = [
            (re.compile(p, re.IGNORECASE), prompt) for p, prompt in AMBIGUOUS_PATTERNS
        ]
        self._vision_conflicting_compiled = [
            (re.compile(p, re.IGNORECASE), prompt) for p, prompt in VISION_CONFLICTING_PATTERNS
        ]
        self._vision_ambiguous_compiled = [
            (re.compile(p, re.IGNORECASE), prompt) for p, prompt in VISION_AMBIGUOUS_PATTERNS
        ]
        self._vision_screen_compiled = [
            re.compile(p, re.IGNORECASE) for p in VISION_SCREEN_PATTERNS
        ]
        self._vision_camera_compiled = [
            re.compile(p, re.IGNORECASE) for p in VISION_CAMERA_PATTERNS
        ]
        self._vision_file_compiled = [
            re.compile(p, re.IGNORECASE) for p in VISION_FILE_PATTERNS
        ]
        self._fast_path_compiled = [
            re.compile(p, re.IGNORECASE) for p in FAST_PATH_PATTERNS
        ]
        self._coding_compiled = [
            re.compile(p, re.IGNORECASE) for p in CODING_PATTERNS
        ]
        self._research_compiled = [
            re.compile(p, re.IGNORECASE) for p in RESEARCH_PATTERNS
        ]
        self._system_compiled = [
            re.compile(p, re.IGNORECASE) for p in SYSTEM_PATTERNS
        ]
        self._desktop_ambiguous_compiled = [
            (re.compile(p, re.IGNORECASE), prompt) for p, prompt in DESKTOP_AMBIGUOUS_PATTERNS
        ]
        self._desktop_compiled = [
            re.compile(p, re.IGNORECASE) for p in DESKTOP_PATTERNS
        ]
        self._environment_ambiguous_compiled = [
            (re.compile(p, re.IGNORECASE), prompt) for p, prompt in ENVIRONMENT_AMBIGUOUS_PATTERNS
        ]
        self._environment_compiled = [
            re.compile(p, re.IGNORECASE) for p in ENVIRONMENT_PATTERNS
        ]
        self._navigation_ambiguous_compiled = [
            (re.compile(p, re.IGNORECASE), prompt) for p, prompt in NAVIGATION_AMBIGUOUS_PATTERNS
        ]
        self._navigation_compiled = [
            re.compile(p, re.IGNORECASE) for p in NAVIGATION_PATTERNS
        ]
        self._scheduling_ambiguous_compiled = [
            (re.compile(p, re.IGNORECASE), prompt) for p, prompt in SCHEDULING_AMBIGUOUS_PATTERNS
        ]
        self._scheduling_compiled = [
            re.compile(p, re.IGNORECASE) for p in SCHEDULING_PATTERNS
        ]
        self._routine_ambiguous_compiled = [
            (re.compile(p, re.IGNORECASE), prompt) for p, prompt in ROUTINE_AMBIGUOUS_PATTERNS
        ]
        self._routine_compiled = [
            re.compile(p, re.IGNORECASE) for p in ROUTINE_PATTERNS
        ]
        self._security_ambiguous_compiled = [
            (re.compile(p, re.IGNORECASE), prompt) for p, prompt in SECURITY_AMBIGUOUS_PATTERNS
        ]
        self._security_compiled = [
            re.compile(p, re.IGNORECASE) for p in SECURITY_PATTERNS
        ]

    @staticmethod
    def extract_image_path(query: str) -> Optional[str]:
        """Extract an image file path from a visual file query if present."""
        match = re.search(r"([^\s'\"]+\.(?:png|jpe?g|webp|gif))", query, re.IGNORECASE)
        if match:
            return match.group(1).rstrip(".,;!?:")
        return None

    def classify(self, query: str, has_images: bool = False) -> Tuple[IntentType, str]:
        """Classify a query with support for visual inputs and precedence rules.

        Precedence:
        1. Explicit image attachments (never trigger hardware capture).
        2. Explicit workspace image paths (SafeFileOperations).
        3. Screen capture requests.
        4. Camera capture requests.
        5. Ambiguous visual requests.
        6. Existing routing behavior (Ambiguous, Fast-path, Coding, System, Research, Direct).

        Returns:
            (IntentType, detail_or_clarification)
        """
        if not query or not query.strip():
            if has_images:
                return IntentType.SPECIALIST_VISION, "attachment"
            return IntentType.DIRECT, ""

        cleaned = query.strip()
        low = cleaned.lower()

        # 1. Explicit image attachments (highest precedence over screen/camera capture)
        if has_images:
            # Check if user also specified a distinct workspace image file path
            # (which would be a genuine multi-source conflict requiring clarification)
            has_workspace_file = any(pat.search(low) for pat in self._vision_file_compiled)
            if has_workspace_file:
                return (
                    IntentType.AMBIGUOUS,
                    "I received an image attachment and a request to inspect a workspace file, boss. Which one would you like me to analyze?",
                )

            # In all other cases (screen wording, camera wording, screen+camera wording, or general query),
            # explicit attachment takes precedence over screen and camera capture!
            return IntentType.SPECIALIST_VISION, "attachment"

        # 2. When NO attachments are provided (has_images=False):
        # Check for conflicting visual capture sources:
        # e.g., screen + camera, or workspace file + screen/camera
        for pat, clarification in self._vision_conflicting_compiled:
            if pat.search(low):
                return IntentType.AMBIGUOUS, clarification

        # 3. Explicit workspace image paths
        for pat in self._vision_file_compiled:
            if pat.search(low):
                return IntentType.SPECIALIST_VISION, "file"

        # 4. Screen capture requests
        for pat in self._vision_screen_compiled:
            if pat.search(low):
                return IntentType.SPECIALIST_VISION, "screen"

        # 5. Camera capture requests
        for pat in self._vision_camera_compiled:
            if pat.search(low):
                return IntentType.SPECIALIST_VISION, "camera"

        # 6. Ambiguous visual requests
        for pat, clarification in self._vision_ambiguous_compiled:
            if pat.search(low):
                return IntentType.AMBIGUOUS, clarification

        # 6. Existing routing behavior
        # Ambiguous desktop patterns
        for pat, clarification in self._desktop_ambiguous_compiled:
            if pat.search(low):
                return IntentType.AMBIGUOUS, clarification

        # Ambiguous smart environment patterns
        for pat, clarification in self._environment_ambiguous_compiled:
            if pat.search(low):
                return IntentType.AMBIGUOUS, clarification

        # Ambiguous navigation patterns
        for pat, clarification in self._navigation_ambiguous_compiled:
            if pat.search(low):
                return IntentType.AMBIGUOUS, clarification

        # Ambiguous scheduling patterns
        for pat, clarification in self._scheduling_ambiguous_compiled:
            if pat.search(low):
                return IntentType.AMBIGUOUS, clarification

        # Ambiguous routine patterns
        for pat, clarification in self._routine_ambiguous_compiled:
            if pat.search(low):
                return IntentType.AMBIGUOUS, clarification

        # Ambiguous security patterns
        for pat, clarification in self._security_ambiguous_compiled:
            if pat.search(low):
                return IntentType.AMBIGUOUS, clarification

        # Ambiguous non-visual patterns
        for pat, clarification in self._ambiguous_compiled:
            if pat.search(low):
                return IntentType.AMBIGUOUS, clarification

        # Fast-path patterns
        for pat in self._fast_path_compiled:
            if pat.search(low):
                return IntentType.FAST_PATH, ""

        # Coding Agent patterns
        for pat in self._coding_compiled:
            if pat.search(low):
                return IntentType.SPECIALIST_CODING, cleaned

        # Environment Agent patterns
        for pat in self._environment_compiled:
            if pat.search(low):
                return IntentType.SPECIALIST_ENVIRONMENT, cleaned

        # Navigation Agent patterns
        for pat in self._navigation_compiled:
            if pat.search(low):
                return IntentType.SPECIALIST_NAVIGATION, cleaned

        # Scheduling Agent patterns
        for pat in self._scheduling_compiled:
            if pat.search(low):
                return IntentType.SPECIALIST_SCHEDULING, cleaned

        # Routine Learning & Predictive Specialist Agent patterns
        for pat in self._routine_compiled:
            if pat.search(low):
                return IntentType.SPECIALIST_ROUTINE, cleaned

        # Security Agent patterns
        for pat in self._security_compiled:
            if pat.search(low):
                return IntentType.SPECIALIST_SECURITY, cleaned

        # Desktop Agent patterns
        for pat in self._desktop_compiled:
            if pat.search(low):
                return IntentType.SPECIALIST_DESKTOP, cleaned

        # System Agent diagnostic patterns
        for pat in self._system_compiled:
            if pat.search(low):
                return IntentType.SPECIALIST_SYSTEM, cleaned

        # Research Agent patterns
        for pat in self._research_compiled:
            if pat.search(low):
                return IntentType.SPECIALIST_RESEARCH, cleaned

        # Default to direct Tom Core dialogue
        return IntentType.DIRECT, cleaned


__all__ = ["IntentRouter", "IntentType"]
