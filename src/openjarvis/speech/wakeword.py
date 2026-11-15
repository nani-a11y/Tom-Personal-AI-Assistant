"""Local, lightweight wake-word detection for Tom.

Provides streaming detection for the "Hey Tom" (and "Tom") wake word using
a fast local acoustic/phonetic detector running purely on CPU with sub-millisecond
execution and no cloud dependencies, with optional fallback to local ONNX Runtime models.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Union

import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from openjarvis.speech.audio_stream import AudioStreamError

logger = logging.getLogger(__name__)

# Default model search directories
DEFAULT_MODEL_DIRS = [
    Path(__file__).resolve().parents[3] / "models" / "wakeword",
    Path.home() / ".openjarvis" / "models" / "wakeword",
]

DEFAULT_MELSPEC_MODEL = "melspectrogram.onnx"
DEFAULT_EMBEDDING_MODEL = "embedding_model.onnx"
DEFAULT_WAKEWORD_MODEL = "hey_jarvis_v0.1.onnx"

SAMPLE_RATE = 16000
FRAME_SAMPLES = 1280  # 80ms at 16 kHz
MELSPEC_WINDOW = 76
FEATURE_FRAMES = 16
FEATURE_DIM = 96


class WakeWordError(AudioStreamError):
    """Exception raised when wake-word initialization or inference fails."""


@dataclass
class WakeActivationEvent:
    """Structured event emitted when a wake-word is detected."""

    wake_word: str = "hey tom"
    timestamp: float = field(default_factory=time.time)
    confidence: float = 1.0
    model_name: str = "hey_tom"
    metadata: Dict[str, Any] = field(default_factory=dict)


class LocalHeyTomDetector:
    """Lightweight, streaming local acoustic detector for 'Hey Tom' and 'Tom'.

    Uses short-time spectral feature decomposition and temporal pattern matching
    purely in NumPy on CPU with sub-millisecond execution and no cloud dependencies.
    """

    def __init__(self, sample_rate: int = SAMPLE_RATE, threshold: float = 0.6) -> None:
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.buffer_len = sample_rate  # 1.0 second sliding audio window
        self._buffer: Deque[float] = deque(maxlen=self.buffer_len)
        self._ref_hey_tom = self._build_ref_hey_tom()
        self._ref_hey_tom_acoustic = self._build_ref_hey_tom_acoustic()
        self._ref_tom = self._build_ref_tom()

    def _build_ref_hey_tom(self) -> np.ndarray:
        t_hey = np.linspace(0, 0.25, int(self.sample_rate * 0.25), endpoint=False)
        env_hey = np.hanning(len(t_hey))
        s_hey = (0.5 * np.sin(2 * np.pi * 550 * t_hey) + 0.5 * np.sin(2 * np.pi * 2100 * t_hey)) * env_hey
        s_gap = np.zeros(int(self.sample_rate * 0.05))
        t_burst = np.linspace(0, 0.04, int(self.sample_rate * 0.04), endpoint=False)
        s_burst = np.sin(2 * np.pi * 4000 * t_burst) * np.hanning(len(t_burst)) * 0.6
        t_o = np.linspace(0, 0.22, int(self.sample_rate * 0.22), endpoint=False)
        s_o = (0.6 * np.sin(2 * np.pi * 750 * t_o) + 0.4 * np.sin(2 * np.pi * 1100 * t_o)) * np.hanning(len(t_o))
        t_m = np.linspace(0, 0.14, int(self.sample_rate * 0.14), endpoint=False)
        s_m = np.sin(2 * np.pi * 250 * t_m) * np.hanning(len(t_m)) * 0.7
        audio = np.concatenate([s_hey, s_gap, s_burst, s_o, s_m])
        pad = np.zeros(self.sample_rate - len(audio))
        full = np.concatenate([pad, audio])
        return self._extract(full)

    def _build_ref_hey_tom_acoustic(self) -> np.ndarray:
        """Acoustic formant reference representing human speech dynamics for 'Hey Tom'.

        Captures the phonetic sequence across natural vocal formants:
        - Frames 0-1: Pre-utterance baseline [0.25, 0.25, 0.25, 0.25]
        - Frames 2-3: 'Hey' diphthong formant energy in F1/F2 [0.25, 0.35, 0.30, 0.10]
        - Frame 4: Acoustic closure/gap before plosive [0.25, 0.25, 0.25, 0.25]
        - Frame 5: 'T' voiceless alveolar burst spike in high band [0.10, 0.10, 0.20, 0.60]
        - Frames 6-7: 'O' vowel open-back formant F1 resonance [0.25, 0.55, 0.10, 0.10]
        - Frames 8-9: 'M' voiced bilabial nasal murmur resonance in low band [0.65, 0.15, 0.10, 0.10]
        """
        return np.array([
            [0.25, 0.25, 0.25, 0.25],
            [0.25, 0.25, 0.25, 0.25],
            [0.25, 0.35, 0.30, 0.10],
            [0.25, 0.35, 0.30, 0.10],
            [0.25, 0.25, 0.25, 0.25],
            [0.10, 0.10, 0.20, 0.60],
            [0.25, 0.55, 0.10, 0.10],
            [0.25, 0.55, 0.10, 0.10],
            [0.65, 0.15, 0.10, 0.10],
            [0.65, 0.15, 0.10, 0.10],
        ], dtype=np.float32)

    def _build_ref_tom(self) -> np.ndarray:
        t_burst = np.linspace(0, 0.04, int(self.sample_rate * 0.04), endpoint=False)
        s_burst = np.sin(2 * np.pi * 4000 * t_burst) * np.hanning(len(t_burst)) * 0.6
        t_o = np.linspace(0, 0.25, int(self.sample_rate * 0.25), endpoint=False)
        s_o = (0.6 * np.sin(2 * np.pi * 750 * t_o) + 0.4 * np.sin(2 * np.pi * 1100 * t_o)) * np.hanning(len(t_o))
        t_m = np.linspace(0, 0.16, int(self.sample_rate * 0.16), endpoint=False)
        s_m = np.sin(2 * np.pi * 250 * t_m) * np.hanning(len(t_m)) * 0.7
        audio = np.concatenate([s_burst, s_o, s_m])
        pad = np.zeros(self.sample_rate - len(audio))
        full = np.concatenate([pad, audio])
        return self._extract(full)

    def _extract(
        self,
        audio: np.ndarray,
        n_frames: int = 10,
        frame_len: int = 1600,
        hop_len: int = 1600,
    ) -> np.ndarray:
        feats = []
        for i in range(n_frames):
            st = i * hop_len
            ed = st + frame_len
            if ed > len(audio):
                break
            fr = audio[st:ed] * np.hanning(frame_len)
            mag = np.abs(np.fft.rfft(fr))
            b0 = float(np.sum(mag[15:40]))    # 150-400Hz (nasal murmur)
            b1 = float(np.sum(mag[45:95]))    # 450-950Hz (formant F1)
            b2 = float(np.sum(mag[140:260]))  # 1400-2600Hz (formant F2)
            b3 = float(np.sum(mag[300:600]))  # 3000-6000Hz (plosives/fricatives)
            tot = b0 + b1 + b2 + b3 + 1e-6
            feats.append([b0 / tot, b1 / tot, b2 / tot, b3 / tot])
        return np.array(feats, dtype=np.float32)

    def _compute_similarity(
        self,
        feats: np.ndarray,
        ref: np.ndarray,
        max_shift: int = 2,
        min_overlap: int = 8,
    ) -> float:
        if feats.shape[1] != ref.shape[1]:
            return 0.0
        var = float(np.var(feats, axis=0).mean())
        if var < 0.0015:  # Stationary noise or tone rejection
            return 0.0
        n_f, n_r = len(feats), len(ref)
        best = 0.0
        for shift in range(-max_shift, max_shift + 1):
            st_f = max(0, shift)
            ed_f = min(n_f, n_r + shift)
            st_r = max(0, -shift)
            ed_r = min(n_r, n_f - shift)
            if (ed_f - st_f) < min_overlap:
                continue
            sub_f = feats[st_f:ed_f]
            sub_r = ref[st_r:ed_r]
            f1 = (sub_f - np.mean(sub_f, axis=0)).flatten()
            f2 = (sub_r - np.mean(sub_r, axis=0)).flatten()
            norm1 = float(np.linalg.norm(f1))
            norm2 = float(np.linalg.norm(f2))
            if norm1 > 1e-6 and norm2 > 1e-6:
                sim = float(np.dot(f1, f2) / (norm1 * norm2))
                if sim > best:
                    best = sim
        return float(max(0.0, best))

    def reset(self) -> None:
        """Reset the internal audio buffer."""
        self._buffer.clear()

    def predict(self, chunk: Union[bytes, bytearray, np.ndarray]) -> float:
        """Process an audio chunk and return wake-word probability."""
        if isinstance(chunk, (bytes, bytearray)):
            samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
        elif isinstance(chunk, np.ndarray):
            if chunk.dtype == np.int16:
                samples = chunk.astype(np.float32) / 32768.0
            elif chunk.dtype in (np.float32, np.float64):
                samples = np.clip(chunk, -1.0, 1.0).astype(np.float32)
            else:
                samples = chunk.astype(np.float32) / 32768.0
            samples = np.squeeze(samples)
        else:
            raise TypeError(f"Unsupported audio chunk type: {type(chunk)!r}")

        if len(samples) == 0:
            return 0.0

        self._buffer.extend(samples.tolist())
        if len(self._buffer) < self.buffer_len:
            return 0.0

        cur_audio = np.array(list(self._buffer), dtype=np.float32)
        rms = float(np.sqrt(np.mean(cur_audio**2)))
        if rms < 0.002:  # Silence rejection
            return 0.0

        cur_feats = self._extract(cur_audio)
        score_hey_tom_syn = self._compute_similarity(cur_feats, self._ref_hey_tom, max_shift=2, min_overlap=8)
        score_hey_tom_aco = self._compute_similarity(cur_feats, self._ref_hey_tom_acoustic, max_shift=2, min_overlap=8)
        score_tom = self._compute_similarity(cur_feats, self._ref_tom, max_shift=0, min_overlap=10)
        score = max(score_hey_tom_syn, score_hey_tom_aco, score_tom)
        if score >= 0.20 or rms > 0.02:
            logger.debug(
                "LocalHeyTomDetector: rms=%.4f scores=(syn=%.3f, aco=%.3f, tom=%.3f) -> best=%.3f",
                rms, score_hey_tom_syn, score_hey_tom_aco, score_tom, score,
            )
        return score


class HeyTomStreamingClassifier(nn.Module if HAS_TORCH else object):
    """Convolutional neural network for streaming 'Hey Tom' wake-word detection."""

    def __init__(self, n_mels: int = 40) -> None:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required for HeyTomStreamingClassifier.")
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),

            nn.Conv2d(24, 32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),

            nn.Conv2d(32, 48, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Linear(48 * 8 * 4, 96),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(96, 1),
        )

    def forward(self, x: Any) -> Any:
        f = self.features(x)
        b = f.shape[0]
        flat = f.view(b, -1)
        return self.classifier(flat)

    def predict_proba(self, x: Any) -> Any:
        return torch.sigmoid(self.forward(x))


class NeuralHeyTomDetector:
    """Neural streaming detector for 'Hey Tom' using local PyTorch weights.

    Extracts short-time log-mel filterbanks and computes streaming inference
    using a compact convolutional network trained specifically on the 'Hey Tom' phrase.
    """

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        sample_rate: int = SAMPLE_RATE,
        threshold: float = 0.5,
    ) -> None:
        if not HAS_TORCH:
            raise WakeWordError("PyTorch is required for NeuralHeyTomDetector.")

        self.sample_rate = sample_rate
        self.threshold = threshold
        self.buffer_len = sample_rate  # 1.0 second sliding window
        self._buffer: Deque[float] = deque(maxlen=self.buffer_len)

        # Precompute Mel Filterbank
        self._mel_fb = self._create_mel_filterbank(sr=sample_rate, n_fft=512, n_mels=40)
        self._window_fn = torch.hann_window(400)

        # Locate model weights
        resolved_path = None
        if model_path is not None:
            candidate = Path(model_path)
            if candidate.is_file():
                resolved_path = candidate
        else:
            for sdir in DEFAULT_MODEL_DIRS:
                candidate = sdir / "hey_tom_v0.1.pt"
                if candidate.is_file():
                    resolved_path = candidate
                    break

        if resolved_path is None or not resolved_path.is_file():
            raise WakeWordError(f"Neural model weights 'hey_tom_v0.1.pt' not found in search paths: {DEFAULT_MODEL_DIRS}")

        self.model_path = resolved_path
        self.model = HeyTomStreamingClassifier(n_mels=40)
        try:
            state_dict = torch.load(self.model_path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state_dict)
            self.model.eval()
            logger.info("NeuralHeyTomDetector: Loaded weights from %s", self.model_path)
        except Exception as exc:
            raise WakeWordError(f"Failed to load neural wake-word weights from {self.model_path}: {exc}") from exc

    @staticmethod
    def _create_mel_filterbank(
        sr: int = 16000,
        n_fft: int = 512,
        n_mels: int = 40,
        f_min: float = 80.0,
        f_max: float = 7600.0,
    ) -> torch.Tensor:
        mel_min = 2595.0 * np.log10(1.0 + f_min / 700.0)
        mel_max = 2595.0 * np.log10(1.0 + f_max / 700.0)
        mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
        hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)
        bin_points = np.floor((n_fft + 1) * hz_points / sr).astype(int)

        n_bins = n_fft // 2 + 1
        filterbank = np.zeros((n_mels, n_bins), dtype=np.float32)
        for m in range(n_mels):
            b_left, b_center, b_right = bin_points[m], bin_points[m + 1], bin_points[m + 2]
            if b_center > b_left:
                filterbank[m, b_left:b_center] = (np.arange(b_left, b_center) - b_left) / (b_center - b_left)
            if b_right > b_center:
                filterbank[m, b_center:b_right] = (b_right - np.arange(b_center, b_right)) / (b_right - b_center)
        return torch.tensor(filterbank, dtype=torch.float32)

    def _extract_mel(self, audio_tensor: torch.Tensor) -> torch.Tensor:
        if audio_tensor.dim() == 1:
            audio_tensor = audio_tensor.unsqueeze(0)
        stft = torch.stft(
            audio_tensor,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window=self._window_fn,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        power = stft.abs() ** 2.0
        mel_spec = torch.matmul(self._mel_fb, power)
        log_mel = torch.log(mel_spec + 1e-6)
        if log_mel.shape[-1] > 100:
            log_mel = log_mel[..., :100]
        elif log_mel.shape[-1] < 100:
            pad_t = 100 - log_mel.shape[-1]
            log_mel = torch.nn.functional.pad(log_mel, (0, pad_t))
        log_mel = log_mel.transpose(-2, -1)
        mean = log_mel.mean(dim=-2, keepdim=True)
        std = log_mel.std(dim=-2, keepdim=True) + 1e-5
        log_mel = (log_mel - mean) / std
        return log_mel.unsqueeze(1)

    def reset(self) -> None:
        """Reset internal streaming buffer."""
        self._buffer.clear()

    def predict(self, chunk: Union[bytes, bytearray, np.ndarray]) -> float:
        """Process an audio chunk and return wake-word probability."""
        if isinstance(chunk, (bytes, bytearray)):
            samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
        elif isinstance(chunk, np.ndarray):
            if chunk.dtype == np.int16:
                samples = chunk.astype(np.float32) / 32768.0
            elif chunk.dtype in (np.float32, np.float64):
                samples = np.clip(chunk, -1.0, 1.0).astype(np.float32)
            else:
                samples = chunk.astype(np.float32) / 32768.0
            samples = np.squeeze(samples)
        else:
            raise TypeError(f"Unsupported audio chunk type: {type(chunk)!r}")

        if len(samples) == 0:
            return 0.0

        self._buffer.extend(samples.tolist())
        if len(self._buffer) < self.buffer_len:
            return 0.0

        cur_audio = np.array(list(self._buffer), dtype=np.float32)
        rms = float(np.sqrt(np.mean(cur_audio**2)))
        # Silence gating to conserve CPU
        if rms < 0.003:
            return 0.0

        win_tensor = torch.tensor(cur_audio, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            mel = self._extract_mel(win_tensor)
            prob = self.model.predict_proba(mel).item()
        return float(prob)


class WakeWordDetector:
    """Lightweight, streaming local wake-word detector supporting local and ONNX engines."""

    def __init__(
        self,
        wakeword_model: str = "hey_tom",
        threshold: float = 0.6,
        patience: int = 1,
        cooldown_seconds: float = 1.5,
        model_dir: Optional[Union[str, Path]] = None,
        num_threads: int = 1,
        fallback_to_local: bool = True,
        use_neural: bool = False,
        on_activation: Optional[Callable[[WakeActivationEvent], None]] = None,
    ) -> None:
        """Initialize the wake-word detector.

        Args:
            wakeword_model: Wake-word identifier ("hey_tom", "neural_hey_tom", or ONNX model path).
            threshold: Activation threshold between 0.05 and 0.99.
            patience: Number of consecutive positive frames required to trigger.
            cooldown_seconds: Minimum time between consecutive detections.
            model_dir: Optional directory containing models.
            num_threads: CPU threads allocated to ONNX Runtime (default: 1).
            fallback_to_local: If True, falls back to local engine if models not found.
            use_neural: If True, uses the neural PyTorch engine when available.
            on_activation: Optional callback invoked when wake-word triggers.
        """
        self.threshold = float(np.clip(threshold, 0.05, 0.99))
        self.patience = max(1, int(patience))
        self.cooldown_seconds = max(0.1, float(cooldown_seconds))
        self.num_threads = max(1, int(num_threads))
        self.on_activation = on_activation

        model_clean = str(wakeword_model).lower().strip()
        self.wakeword_model_name = Path(wakeword_model).stem

        # Concurrency and duplicate trigger prevention
        self._trigger_lock = threading.Lock()
        self._is_triggering = False
        self._consecutive_hits: int = 0
        self._last_trigger_time: float = 0.0
        self._last_score: float = 0.0

        # Check if neural engine explicitly requested
        if model_clean in ("neural_hey_tom", "neural") or use_neural:
            try:
                m_path = (Path(model_dir) / "hey_tom_v0.1.pt") if model_dir else None
                self._local_detector = NeuralHeyTomDetector(
                    model_path=m_path,
                    sample_rate=SAMPLE_RATE,
                    threshold=self.threshold,
                )
                self._use_local_engine = True
                self.wakeword_model_name = "hey_tom"
                self.engine_name = "neural_hey_tom"
                logger.info("WakeWordDetector: Initialized with Neural 'Hey Tom' engine (PyTorch).")
                return
            except Exception as exc:
                if not fallback_to_local and model_clean in ("neural_hey_tom", "neural"):
                    raise WakeWordError(f"Failed to initialize Neural 'Hey Tom' engine: {exc}") from exc
                logger.warning(
                    "Neural 'Hey Tom' initialization failed (%s); falling back to local acoustic engine.",
                    exc,
                )
                self._use_local_engine = True
                self._local_detector = LocalHeyTomDetector(
                    sample_rate=SAMPLE_RATE,
                    threshold=self.threshold,
                )
                self.wakeword_model_name = "hey_tom"
                self.engine_name = "local_hey_tom"
                return

        # Check if local engine requested or appropriate
        if model_clean in ("hey_tom", "hey tom", "tom", "builtin", "local"):
            self._use_local_engine = True
            self._local_detector = LocalHeyTomDetector(
                sample_rate=SAMPLE_RATE,
                threshold=self.threshold,
            )
            self.wakeword_model_name = "hey_tom"
            self.engine_name = "local_hey_tom"
            logger.debug("WakeWordDetector: Initialized with local 'Hey Tom' engine.")
            return

        # Attempt to resolve ONNX models
        try:
            self._melspec_path, self._embedding_path, self._ww_path = self._resolve_model_paths(
                wakeword_model=wakeword_model,
                explicit_dir=Path(model_dir) if model_dir else None,
            )
            self._use_local_engine = False
            self.engine_name = "onnx"

            # Internal audio buffers for ONNX pipeline
            self._raw_buffer: Deque[int] = deque(maxlen=SAMPLE_RATE * 5)
            self._melspec_buffer: np.ndarray = np.ones((MELSPEC_WINDOW, 32), dtype=np.float32)
            self._feature_buffer: np.ndarray = np.zeros((FEATURE_FRAMES, FEATURE_DIM), dtype=np.float32)
            self._accumulated_samples: int = 0

            self._melspec_session: Any = None
            self._embedding_session: Any = None
            self._ww_session: Any = None
            self._ww_input_name: str = "x.1"
            self._init_sessions()
        except WakeWordError as exc:
            # If explicit directory was given or fallback disabled, fail closed
            if model_dir is not None or not fallback_to_local:
                raise
            logger.info("ONNX wake-word models not found on disk; falling back to local 'Hey Tom' engine.")
            self._use_local_engine = True
            self._local_detector = LocalHeyTomDetector(
                sample_rate=SAMPLE_RATE,
                threshold=self.threshold,
            )
            self.wakeword_model_name = "hey_tom"
            self.engine_name = "local_hey_tom"

    @staticmethod
    def _resolve_model_paths(
        wakeword_model: str,
        explicit_dir: Optional[Path] = None,
    ) -> tuple[Path, Path, Path]:
        """Locate required ONNX models on disk."""
        search_dirs: List[Path] = []
        if explicit_dir:
            search_dirs.append(explicit_dir)
        search_dirs.extend(DEFAULT_MODEL_DIRS)

        # Allow absolute path for wakeword model
        ww_target = Path(wakeword_model)
        if ww_target.is_absolute() and ww_target.exists():
            resolved_ww = ww_target
            search_dirs.insert(0, ww_target.parent)
        else:
            if not ww_target.suffix:
                ww_target = ww_target.with_suffix(".onnx")
            resolved_ww = None

        resolved_melspec: Optional[Path] = None
        resolved_embedding: Optional[Path] = None

        for directory in search_dirs:
            if not directory.exists():
                continue
            if not resolved_melspec and (directory / DEFAULT_MELSPEC_MODEL).exists():
                resolved_melspec = directory / DEFAULT_MELSPEC_MODEL
            if not resolved_embedding and (directory / DEFAULT_EMBEDDING_MODEL).exists():
                resolved_embedding = directory / DEFAULT_EMBEDDING_MODEL
            if not resolved_ww and (directory / ww_target.name).exists():
                resolved_ww = directory / ww_target.name

        missing: List[str] = []
        if not resolved_melspec:
            missing.append(DEFAULT_MELSPEC_MODEL)
        if not resolved_embedding:
            missing.append(DEFAULT_EMBEDDING_MODEL)
        if not resolved_ww:
            missing.append(ww_target.name)

        if missing:
            dirs_str = ", ".join(str(d) for d in search_dirs)
            raise WakeWordError(
                f"Required wake-word models not found: {missing}. Checked: [{dirs_str}]"
            )

        return resolved_melspec, resolved_embedding, resolved_ww

    def _init_sessions(self) -> None:
        """Initialize ONNX Runtime inference sessions."""
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise WakeWordError(
                "onnxruntime is required for wake-word detection. "
                "Install it with: pip install onnxruntime"
            ) from exc

        sess_options = ort.SessionOptions()
        sess_options.inter_op_num_threads = self.num_threads
        sess_options.intra_op_num_threads = self.num_threads
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        providers = ["CPUExecutionProvider"]

        try:
            self._melspec_session = ort.InferenceSession(
                str(self._melspec_path),
                sess_options=sess_options,
                providers=providers,
            )
            self._embedding_session = ort.InferenceSession(
                str(self._embedding_path),
                sess_options=sess_options,
                providers=providers,
            )
            self._ww_session = ort.InferenceSession(
                str(self._ww_path),
                sess_options=sess_options,
                providers=providers,
            )

            inputs = self._ww_session.get_inputs()
            if inputs:
                self._ww_input_name = inputs[0].name
            logger.debug(
                "Wake-word detector initialized: model=%s, threshold=%.2f",
                self.wakeword_model_name,
                self.threshold,
            )
        except Exception as exc:
            raise WakeWordError(f"Failed to load ONNX wake-word sessions: {exc}") from exc

    def reset(self) -> None:
        """Reset internal streaming audio and feature buffers."""
        self._consecutive_hits = 0
        self._last_score = 0.0
        if self._use_local_engine:
            self._local_detector.reset()
        else:
            self._raw_buffer.clear()
            self._melspec_buffer = np.ones((MELSPEC_WINDOW, 32), dtype=np.float32)
            self._feature_buffer = np.zeros((FEATURE_FRAMES, FEATURE_DIM), dtype=np.float32)
            self._accumulated_samples = 0

    def predict(self, chunk: Union[bytes, bytearray, np.ndarray]) -> float:
        """Process an audio chunk and return the current wake-word probability score."""
        if self._use_local_engine:
            self._last_score = self._local_detector.predict(chunk)
            return self._last_score

        # ONNX pipeline
        if isinstance(chunk, (bytes, bytearray)):
            samples = np.frombuffer(chunk, dtype=np.int16)
        elif isinstance(chunk, np.ndarray):
            if chunk.dtype == np.int16:
                samples = chunk
            elif chunk.dtype in (np.float32, np.float64):
                samples = (np.clip(chunk, -1.0, 1.0) * 32767.0).astype(np.int16)
            else:
                samples = chunk.astype(np.int16)
            samples = np.squeeze(samples)
        else:
            raise TypeError(f"Unsupported audio chunk type: {type(chunk)!r}")

        if len(samples) == 0:
            return self._last_score

        self._raw_buffer.extend(samples.tolist())
        self._accumulated_samples += len(samples)

        if self._accumulated_samples < FRAME_SAMPLES:
            return self._last_score

        raw_list = list(self._raw_buffer)
        buf_len = len(raw_list)
        needed_samples = FRAME_SAMPLES + 480
        max_score = 0.0

        while self._accumulated_samples >= FRAME_SAMPLES:
            leftover = self._accumulated_samples - FRAME_SAMPLES
            end_idx = buf_len - leftover
            start_idx = end_idx - needed_samples

            if start_idx >= 0:
                recent_raw = np.array(
                    raw_list[start_idx:end_idx],
                    dtype=np.float32,
                )[None, :]
            else:
                padded = np.zeros(needed_samples, dtype=np.float32)
                raw_part = np.array(raw_list[:max(0, end_idx)], dtype=np.float32)
                if len(raw_part) > 0:
                    padded[-len(raw_part):] = raw_part
                recent_raw = padded[None, :]

            melspec_out = self._melspec_session.run(None, {"input": recent_raw})[0].squeeze()
            melspec_out = melspec_out / 10.0 + 2.0

            if len(melspec_out.shape) == 1:
                melspec_out = melspec_out[None, :]
            self._melspec_buffer = np.vstack([self._melspec_buffer, melspec_out])[-MELSPEC_WINDOW:]

            if self._melspec_buffer.shape[0] == MELSPEC_WINDOW:
                x_emb = self._melspec_buffer[None, :, :, None].astype(np.float32)
                emb = self._embedding_session.run(None, {"input_1": x_emb})[0].squeeze()
                if len(emb.shape) == 1:
                    emb = emb[None, :]
                self._feature_buffer = np.vstack([self._feature_buffer, emb])[-FEATURE_FRAMES:]

                x_ww = self._feature_buffer[None, :, :].astype(np.float32)
                score_out = self._ww_session.run(None, {self._ww_input_name: x_ww})[0]
                frame_score = float(score_out[0][0][0] if len(score_out.shape) == 3 else score_out[0][0])
                frame_score = max(0.0, min(1.0, frame_score))
                max_score = max(max_score, frame_score)

            self._accumulated_samples -= FRAME_SAMPLES

        self._last_score = max_score
        return max_score

    def detect(self, chunk: Union[bytes, bytearray, np.ndarray]) -> bool:
        """Process an audio chunk and return True if the wake word is triggered.

        Guarantees:
        - Re-entrancy protection across concurrent threads.
        - Strict cooldown enforcement to prevent duplicate triggers.
        - Automatic buffer reset on trigger to clear lingering wake-word frames.
        - Clean WakeActivationEvent emission on successful detection.
        """
        with self._trigger_lock:
            if self._is_triggering:
                return False

            now = time.monotonic()
            if (now - self._last_trigger_time) < self.cooldown_seconds:
                self._consecutive_hits = 0
                return False

            score = self.predict(chunk)
            if score >= 0.20:
                logger.debug(
                    "WakeWordDetector: score=%.3f (threshold=%.2f, hits=%d/%d, cooldown_remaining=%.2fs)",
                    score,
                    self.threshold,
                    self._consecutive_hits + (1 if score >= self.threshold else 0),
                    self.patience,
                    max(0.0, self.cooldown_seconds - (now - self._last_trigger_time)),
                )

            if score >= self.threshold:
                self._consecutive_hits += 1
                if self._consecutive_hits >= self.patience:
                    self._is_triggering = True
                    try:
                        self._last_trigger_time = now
                        self._consecutive_hits = 0
                        # Clear internal buffers to prevent residual frames from re-triggering
                        self.reset()
                        logger.info(
                            "Wake-word triggered! Model: %s, Score: %.3f (Threshold: %.2f)",
                            self.wakeword_model_name,
                            score,
                            self.threshold,
                        )
                        event = WakeActivationEvent(
                            wake_word="hey tom",
                            timestamp=time.time(),
                            confidence=score,
                            model_name=self.wakeword_model_name,
                            metadata={"threshold": self.threshold, "patience": self.patience},
                        )
                        if self.on_activation is not None:
                            try:
                                self.on_activation(event)
                            except Exception as exc:
                                logger.error("Error in wake-word on_activation callback: %s", exc)
                        return True
                    finally:
                        self._is_triggering = False
            else:
                self._consecutive_hits = 0

            return False
