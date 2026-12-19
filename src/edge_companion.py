"""Lightweight edge resilience & offline companion helpers for Jetson Nano.

Designed to stay Python 3.6+ compatible (JetPack 4.6) with zero PyTorch
dependency. Uses only stdlib + numpy (optional onnxruntime / cv2).

Components:
  1. ServerEndpointFailover  - LAN-first server URL selection with automatic
                               fallback (e.g. Tailscale) and primary recovery.
  2. SonarMedianFilter       - 3-sample median noise filter for HC-SR04 sensors.
  3. EdgeSafetySupervisor    - Fast link-loss safe-stop watchdog (<1.2s) and
                               local <25 cm obstacle command guard.
  4. EdgeSpeechVAD + SpeechSegmenter
                             - Optional Silero VAD ONNX or zero-dependency
                               adaptive 300-3400 Hz speech-band VAD with
                               pre-roll buffer to reject motor/fan noise.
  5. OfflineCompanionCache   - Local reminder sync from /api/voice/status,
                               offline scheduler (daily prayers + one-shot),
                               and offline audio/chime resolver.
  6. BlackBoxRingBuffer      - 30s RAM JPEG ring buffer with disk-quota dump on
                               fall events or sudden server disconnects.
"""

from collections import deque
from datetime import datetime, timedelta
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import wave

import numpy as np

SAFE_STOP_COMMAND = '<S,0,0.500,0>\n'

_ISO_RE = re.compile(
    r'^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?'
    r'(?:Z|([+-]\d{2}):?(\d{2}))?$'
)


def parse_iso_local(value: str) -> Optional[datetime]:
    """Parse ISO-8601 timestamps into naive local datetime (Python 3.6 safe)."""
    if not value or not isinstance(value, str):
        return None
    m = _ISO_RE.match(value.strip())
    if not m:
        return None
    year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
    hour, minute = int(m.group(4)), int(m.group(5))
    second = int(m.group(6)) if m.group(6) else 0
    micro = int(m.group(7)[:6].ljust(6, '0')) if m.group(7) else 0
    try:
        return datetime(year, month, day, hour, minute, second, micro)
    except ValueError:
        return None


# ==============================================================================
# 1. LAN -> TAILSCALE ENDPOINT AUTO-FAILOVER
# ==============================================================================
class ServerEndpointFailover:
    """Manages ordered server URLs (e.g. LAN primary -> Tailscale fallback)."""

    def __init__(
        self,
        primary_url: str,
        fallback_urls: Optional[List[str]] = None,
        switch_after_failures: int = 3,
        primary_retry_interval_sec: float = 30.0,
    ):
        raw_urls = [primary_url] + list(fallback_urls or [])
        cleaned = []
        for u in raw_urls:
            if not u:
                continue
            for part in str(u).split(','):
                item = part.strip().rstrip('/')
                if item and item not in cleaned:
                    cleaned.append(item)
        if not cleaned:
            raise ValueError('At least one server URL is required')

        self.urls: List[str] = cleaned
        self.switch_after_failures = max(1, int(switch_after_failures))
        self.primary_retry_interval_sec = max(5.0, float(primary_retry_interval_sec))

        self._lock = threading.Lock()
        self._active_index = 0
        self._consecutive_failures = 0
        self._last_primary_probe = 0.0

    @property
    def primary_url(self) -> str:
        return self.urls[0]

    @property
    def current_url(self) -> str:
        with self._lock:
            return self.urls[self._active_index]

    @property
    def is_on_primary(self) -> bool:
        with self._lock:
            return self._active_index == 0

    def endpoint(self, path: str, base_url: Optional[str] = None) -> str:
        root = (base_url or self.current_url).rstrip('/')
        suffix = path if path.startswith('/') else '/' + path
        return root + suffix

    def record_success(self, url: Optional[str] = None) -> bool:
        """Reset failure streak; switch back to `url` if a primary probe succeeded."""
        with self._lock:
            self._consecutive_failures = 0
            if url:
                norm = url.rstrip('/')
                if norm in self.urls:
                    idx = self.urls.index(norm)
                    changed = idx != self._active_index
                    self._active_index = idx
                    return changed
            return False

    def record_failure(self, url: Optional[str] = None) -> Tuple[bool, str]:
        """Record failure for active endpoint; rotate after threshold."""
        with self._lock:
            if url and url.rstrip('/') != self.urls[self._active_index]:
                return False, self.urls[self._active_index]
            self._consecutive_failures += 1
            if len(self.urls) > 1 and self._consecutive_failures >= self.switch_after_failures:
                self._active_index = (self._active_index + 1) % len(self.urls)
                self._consecutive_failures = 0
                return True, self.urls[self._active_index]
            return False, self.urls[self._active_index]

    def should_probe_primary(self, now: Optional[float] = None) -> Optional[str]:
        """Return primary URL when currently on fallback and retry interval elapsed."""
        now_val = time.monotonic() if now is None else float(now)
        with self._lock:
            if self._active_index == 0 or len(self.urls) < 2:
                return None
            if now_val - self._last_primary_probe >= self.primary_retry_interval_sec:
                self._last_primary_probe = now_val
                return self.urls[0]
            return None


# ==============================================================================
# 2. SONAR MEDIAN NOISE FILTER & LOCAL SAFETY WATCHDOG
# ==============================================================================
class SonarMedianFilter:
    """Sliding median filter for 3x HC-SR04 ultrasonic channels."""

    def __init__(self, window_size: int = 3, max_valid_cm: float = 400.0):
        self.window_size = max(1, int(window_size))
        self.max_valid_cm = float(max_valid_cm)
        self._buffers = {
            'us_left': deque(maxlen=self.window_size),
            'us_center': deque(maxlen=self.window_size),
            'us_right': deque(maxlen=self.window_size),
        }
        self._filtered = {'us_left': 0.0, 'us_center': 0.0, 'us_right': 0.0}

    def update(self, us_left: float, us_center: float, us_right: float) -> Dict[str, float]:
        raw = {'us_left': us_left, 'us_center': us_center, 'us_right': us_right}
        for key, value in raw.items():
            try:
                val = float(value)
            except (TypeError, ValueError):
                val = 0.0
            if not math.isfinite(val) or val <= 0.0 or val > self.max_valid_cm:
                self._buffers[key].append(None)
            else:
                self._buffers[key].append(val)

            valid = [v for v in self._buffers[key] if v is not None]
            if valid:
                self._filtered[key] = round(float(np.median(valid)), 1)
            else:
                self._filtered[key] = 0.0
        return dict(self._filtered)

    def min_valid_distance_cm(self) -> float:
        valid = [v for v in self._filtered.values() if v > 0.0]
        return min(valid) if valid else 999.0


class EdgeSafetySupervisor:
    """Fast link-loss safe-stop watchdog and local obstacle command guard."""

    def __init__(
        self,
        watchdog_timeout_sec: float = 1.2,
        offline_grace_sec: float = 4.0,
        safe_stop_repeat_sec: float = 0.5,
        oa_trigger_cm: float = 25.0,
    ):
        self.watchdog_timeout_sec = max(0.3, float(watchdog_timeout_sec))
        self.offline_grace_sec = max(self.watchdog_timeout_sec, float(offline_grace_sec))
        self.safe_stop_repeat_sec = max(0.1, float(safe_stop_repeat_sec))
        self.oa_trigger_cm = max(5.0, float(oa_trigger_cm))

        self._lock = threading.Lock()
        self.ever_connected = False
        self.server_online = False
        self.offline_companion_active = False
        self.last_server_ack = 0.0
        self._last_safe_stop_sent = 0.0
        self._disconnected_since = 0.0

    def mark_server_ok(self, now: Optional[float] = None) -> Optional[str]:
        now_val = time.monotonic() if now is None else float(now)
        with self._lock:
            was_offline_companion = self.offline_companion_active
            was_online = self.server_online
            self.ever_connected = True
            self.server_online = True
            self.offline_companion_active = False
            self.last_server_ack = now_val
            self._disconnected_since = 0.0
            if was_offline_companion:
                return 'reconnected'
            if not was_online:
                return 'connected'
            return None

    def check_watchdog(self, now: Optional[float] = None) -> Dict[str, Any]:
        """Evaluate connection health; returns safe-stop trigger & state transitions."""
        now_val = time.monotonic() if now is None else float(now)
        with self._lock:
            if not self.ever_connected:
                if self._disconnected_since == 0.0:
                    self._disconnected_since = now_val
                elapsed_down = now_val - self._disconnected_since
                became_offline_mode = False
                if not self.offline_companion_active and elapsed_down >= self.offline_grace_sec:
                    self.offline_companion_active = True
                    became_offline_mode = True
                return {
                    'server_online': False,
                    'offline_companion_active': self.offline_companion_active,
                    'send_safe_stop': False,
                    'transition': 'offline_startup' if became_offline_mode else None,
                }

            age = now_val - self.last_server_ack
            if age <= self.watchdog_timeout_sec:
                return {
                    'server_online': True,
                    'offline_companion_active': False,
                    'send_safe_stop': False,
                    'transition': None,
                }

            transition = None
            if self.server_online:
                self.server_online = False
                self._disconnected_since = now_val
                transition = 'link_lost'

            send_stop = False
            if (now_val - self._last_safe_stop_sent) >= self.safe_stop_repeat_sec or transition == 'link_lost':
                self._last_safe_stop_sent = now_val
                send_stop = True

            if (
                not self.offline_companion_active
                and self._disconnected_since > 0.0
                and (now_val - self._disconnected_since) >= self.offline_grace_sec
            ):
                self.offline_companion_active = True
                transition = 'offline_companion_entered'

            return {
                'server_online': False,
                'offline_companion_active': self.offline_companion_active,
                'send_safe_stop': send_stop,
                'transition': transition,
            }

    def guard_motor_command(self, cmd_str: str, min_sonar_cm: float) -> Tuple[str, bool]:
        """Override FOLLOW commands to STOP locally if filtered sonar < oa_trigger_cm."""
        if not cmd_str:
            return cmd_str, False
        stripped = cmd_str.strip()
        if not (stripped.startswith('<') and stripped.endswith('>')):
            return cmd_str, False
        parts = stripped[1:-1].split(',')
        if len(parts) < 4:
            return cmd_str, False
        mode = parts[0].strip().upper()
        try:
            detected = int(parts[3].strip())
        except ValueError:
            detected = 0

        if mode == 'F' and detected == 1 and 0.0 < float(min_sonar_cm) <= self.oa_trigger_cm:
            return SAFE_STOP_COMMAND, True
        return cmd_str, False


# ==============================================================================
# 3. LOCAL SPEECH-AWARE VAD (OPTIONAL SILERO ONNX + ADAPTIVE SPEECH-BAND FALLBACK)
# ==============================================================================
class EdgeSpeechVAD:
    """Speech gate rejecting motor rumble, fan hum, and short impulsive clicks.

    Modes:
      - 'auto'     : uses Silero VAD ONNX if onnxruntime & model file are present,
                     otherwise uses built-in zero-dependency adaptive spectral VAD.
      - 'silero'   : requires Silero ONNX model + onnxruntime (falls back if unavailable).
      - 'spectral' : pure NumPy adaptive noise floor + 300-3400 Hz speech-band ratio + ZCR.
      - 'rms'      : legacy raw RMS energy threshold.
    """

    def __init__(
        self,
        mode: str = 'auto',
        model_path: Optional[str] = None,
        min_rms: float = 0.015,
        snr_multiplier: float = 2.5,
        min_speech_band_ratio: float = 0.45,
        silero_threshold: float = 0.50,
        noise_alpha: float = 0.05,
    ):
        self.requested_mode = str(mode or 'auto').lower()
        self.min_rms = max(0.001, float(min_rms))
        self.snr_multiplier = max(1.2, float(snr_multiplier))
        self.min_speech_band_ratio = max(0.05, min(0.95, float(min_speech_band_ratio)))
        self.silero_threshold = max(0.1, min(0.95, float(silero_threshold)))
        self.noise_alpha = max(0.005, min(0.5, float(noise_alpha)))

        self.active_mode = 'spectral'
        self._noise_floor = self.min_rms * 0.5
        self._ort_session = None
        self._silero_v5 = False
        self._silero_state = None
        self._silero_h = None
        self._silero_c = None

        if self.requested_mode == 'rms':
            self.active_mode = 'rms'
        elif self.requested_mode in ('auto', 'silero'):
            if self._try_init_silero(model_path):
                self.active_mode = 'silero'
            else:
                self.active_mode = 'spectral'
        else:
            self.active_mode = 'spectral'

    def _try_init_silero(self, model_path: Optional[str]) -> bool:
        candidates = []
        if model_path:
            candidates.append(Path(model_path))
        else:
            repo_root = Path(__file__).resolve().parent.parent
            candidates.extend([
                repo_root / 'models' / 'silero_vad.onnx',
                repo_root / 'data' / 'edge_cache' / 'silero_vad.onnx',
            ])
        chosen = None
        for p in candidates:
            if p.is_file():
                chosen = p
                break
        if chosen is None:
            return False

        try:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            self._ort_session = ort.InferenceSession(
                str(chosen),
                sess_options=opts,
                providers=['CPUExecutionProvider'],
            )
            input_names = [inp.name for inp in self._ort_session.get_inputs()]
            self._silero_v5 = 'state' in input_names
            self.reset_state()
            return True
        except Exception:
            self._ort_session = None
            return False

    def reset_state(self):
        if self._ort_session is not None:
            if self._silero_v5:
                self._silero_state = np.zeros((2, 1, 128), dtype=np.float32)
            else:
                self._silero_h = np.zeros((2, 1, 64), dtype=np.float32)
                self._silero_c = np.zeros((2, 1, 64), dtype=np.float32)

    @staticmethod
    def _resample_16k(chunk: np.ndarray, sample_rate: int) -> np.ndarray:
        flat = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if sample_rate == 16000 or flat.size == 0:
            return flat
        n_target = max(1, int(round(flat.size * 16000.0 / float(sample_rate))))
        x_old = np.linspace(0.0, 1.0, flat.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_target, endpoint=False)
        return np.interp(x_new, x_old, flat).astype(np.float32)

    def _score_silero(self, chunk_16k: np.ndarray) -> float:
        win = 512
        if chunk_16k.size < win:
            padded = np.zeros(win, dtype=np.float32)
            padded[:chunk_16k.size] = chunk_16k
            chunk_16k = padded
        max_prob = 0.0
        sr = np.array(16000, dtype=np.int64)
        for start in range(0, chunk_16k.size - win + 1, win):
            frame = chunk_16k[start:start + win][None, :]
            if self._silero_v5:
                out, self._silero_state = self._ort_session.run(
                    None,
                    {'input': frame, 'state': self._silero_state, 'sr': sr},
                )
            else:
                out, self._silero_h, self._silero_c = self._ort_session.run(
                    None,
                    {'input': frame, 'sr': sr, 'h': self._silero_h, 'c': self._silero_c},
                )
            prob = float(np.squeeze(out))
            if prob > max_prob:
                max_prob = prob
        return max_prob

    def evaluate_chunk(self, chunk: np.ndarray, sample_rate: int = 16000) -> Dict[str, Any]:
        """Classify a single audio chunk (~100 ms) as speech or non-speech."""
        flat = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if flat.size == 0:
            return {'is_speech': False, 'score': 0.0, 'rms': 0.0, 'band_ratio': 0.0, 'mode': self.active_mode}

        rms = float(math.sqrt(float(np.mean(flat * flat))))

        if self.active_mode == 'rms':
            is_speech = rms >= self.min_rms
            return {
                'is_speech': is_speech,
                'score': min(1.0, rms / max(1e-6, self.min_rms)),
                'rms': rms,
                'band_ratio': 1.0,
                'mode': 'rms',
            }

        if self.active_mode == 'silero' and self._ort_session is not None:
            chunk_16k = self._resample_16k(flat, sample_rate)
            prob = self._score_silero(chunk_16k)
            is_speech = (prob >= self.silero_threshold) and (rms >= self.min_rms * 0.5)
            return {
                'is_speech': is_speech,
                'score': prob,
                'rms': rms,
                'band_ratio': 1.0,
                'mode': 'silero',
            }

        # Adaptive speech-band spectral VAD (300-3400 Hz)
        centered = flat - float(np.mean(flat))
        windowed = centered * np.hanning(centered.size).astype(np.float32)
        spectrum = np.abs(np.fft.rfft(windowed)) ** 2
        freqs = np.fft.rfftfreq(centered.size, d=1.0 / float(sample_rate))

        total_power = float(np.sum(spectrum)) + 1e-12
        speech_mask = (freqs >= 300.0) & (freqs <= 3400.0)
        speech_power = float(np.sum(spectrum[speech_mask]))
        band_ratio = speech_power / total_power

        # Zero-crossing rate helps distinguish voice from low rumble or harsh hiss
        signs = np.signbit(centered)
        zcr = float(np.mean(signs[1:] != signs[:-1])) if centered.size > 1 else 0.0
        # Normalize ZCR to 16 kHz equivalent (voice typically 0.02 .. 0.45 at 16 kHz)
        zcr_16k = zcr * (float(sample_rate) / 16000.0)

        dynamic_thresh = max(self.min_rms, self._noise_floor * self.snr_multiplier)
        is_speech = (
            rms >= dynamic_thresh
            and band_ratio >= self.min_speech_band_ratio
            and 0.015 <= zcr_16k <= 0.48
        )

        # Track ambient noise floor slowly when non-speech
        if not is_speech:
            clamped_rms = min(rms, self.min_rms * 4.0)
            self._noise_floor = (1.0 - self.noise_alpha) * self._noise_floor + self.noise_alpha * clamped_rms

        score = min(1.0, (rms / max(1e-6, dynamic_thresh)) * band_ratio)
        return {
            'is_speech': is_speech,
            'score': round(float(score), 3),
            'rms': round(rms, 5),
            'band_ratio': round(float(band_ratio), 3),
            'zcr_16k': round(float(zcr_16k), 3),
            'noise_floor': round(float(self._noise_floor), 5),
            'mode': 'spectral',
        }


class SpeechSegmenter:
    """Turn chunk-level VAD decisions into clean utterances with pre-roll & debounce."""

    def __init__(
        self,
        vad: EdgeSpeechVAD,
        chunk_duration_sec: float = 0.1,
        pre_roll_chunks: int = 3,
        confirm_chunks: int = 2,
        silence_timeout_sec: float = 0.8,
        min_speech_sec: float = 0.4,
        max_record_sec: float = 10.0,
    ):
        self.vad = vad
        self.chunk_duration_sec = max(0.02, float(chunk_duration_sec))
        self.pre_roll = deque(maxlen=max(1, int(pre_roll_chunks)))
        self.confirm_chunks = max(1, int(confirm_chunks))
        self.silence_limit = max(1, int(round(silence_timeout_sec / self.chunk_duration_sec)))
        self.min_speech_chunks = max(1, int(round(min_speech_sec / self.chunk_duration_sec)))
        self.max_record_chunks = max(self.min_speech_chunks + 1, int(round(max_record_sec / self.chunk_duration_sec)))

        self.recording = False
        self._speech_streak = 0
        self._recorded: List[np.ndarray] = []
        self._speech_chunk_count = 0
        self._silence_chunks = 0

    def reset(self):
        self.recording = False
        self._speech_streak = 0
        self._recorded.clear()
        self._speech_chunk_count = 0
        self._silence_chunks = 0
        self.pre_roll.clear()
        self.vad.reset_state()

    def feed(self, chunk: np.ndarray, sample_rate: int = 16000) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """Feed one chunk; returns (completed_audio_1d_or_None, vad_info)."""
        info = self.vad.evaluate_chunk(chunk, sample_rate=sample_rate)
        is_speech = bool(info['is_speech'])

        if not self.recording:
            self.pre_roll.append(chunk.copy())
            if is_speech:
                self._speech_streak += 1
                if self._speech_streak >= self.confirm_chunks:
                    self.recording = True
                    self._recorded = list(self.pre_roll)
                    self._speech_chunk_count = self._speech_streak
                    self._silence_chunks = 0
                    self._speech_streak = 0
            else:
                self._speech_streak = 0
            return None, info

        self._recorded.append(chunk.copy())
        if is_speech:
            self._speech_chunk_count += 1
            self._silence_chunks = 0
        else:
            self._silence_chunks += 1

        if self._silence_chunks >= self.silence_limit or len(self._recorded) >= self.max_record_chunks:
            completed = None
            if self._speech_chunk_count >= self.min_speech_chunks:
                completed = np.concatenate(self._recorded, axis=0).reshape(-1)
            self.recording = False
            self._recorded.clear()
            self._speech_chunk_count = 0
            self._silence_chunks = 0
            self.pre_roll.clear()
            self.vad.reset_state()
            return completed, info

        return None, info


# ==============================================================================
# 4. OFFLINE COMPANION CACHE (REMINDER SYNC, OFFLINE SCHEDULER & AUDIO CHIMES)
# ==============================================================================
def synthesize_chime_wav(
    notes_hz: List[float],
    note_duration_sec: float = 0.11,
    gap_sec: float = 0.04,
    sample_rate: int = 16000,
    amplitude: int = 18000,
) -> bytes:
    """Pure-stdlib 16 kHz mono WAV chime generator for offline alerts."""
    frames = bytearray()
    tone_samples = max(1, int(sample_rate * note_duration_sec))
    gap_samples = max(0, int(sample_rate * gap_sec))
    amp = max(1000, min(30000, int(amplitude)))

    for freq in notes_hz:
        for i in range(tone_samples):
            env = 1.0 - (float(i) / float(tone_samples))
            sample = int(amp * env * math.sin(2.0 * math.pi * float(freq) * i / float(sample_rate)))
            sample = max(-32768, min(32767, sample))
            frames.extend(struct.pack('<h', sample))
        if gap_samples > 0:
            frames.extend(b'\x00\x00' * gap_samples)

    bio = io.BytesIO()
    with wave.open(bio, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return bio.getvalue()


class OfflineCompanionCache:
    """Syncs server reminders locally and drives offline reminders & voice prompts."""

    def __init__(self, cache_dir: Optional[str] = None, due_window_sec: float = 300.0):
        default_dir = Path(__file__).resolve().parent.parent / 'data' / 'edge_cache'
        self.cache_dir = Path(cache_dir) if cache_dir else default_dir
        self.reminders_path = self.cache_dir / 'offline_reminders.json'
        self.audio_dir = self.cache_dir / 'audio'
        self.due_window_sec = max(30.0, float(due_window_sec))

        self._lock = threading.Lock()
        self.reminders: List[Dict[str, Any]] = []
        self._fired_keys = set()
        self._load_cached_reminders()

    def _load_cached_reminders(self):
        if not self.reminders_path.is_file():
            return
        try:
            data = json.loads(self.reminders_path.read_text(encoding='utf-8'))
            if isinstance(data, list):
                self.reminders = [r for r in data if isinstance(r, dict)]
        except Exception:
            self.reminders = []

    def _save_reminders_locked(self):
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.reminders_path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(self.reminders, indent=2) + '\n', encoding='utf-8')
        os.replace(str(tmp), str(self.reminders_path))

    def sync_reminders(self, reminders: List[Dict[str, Any]]) -> int:
        """Persist latest reminder list fetched from server `/api/voice/status`."""
        if not isinstance(reminders, list):
            return 0
        cleaned = [dict(r) for r in reminders if isinstance(r, dict) and r.get('task')]
        with self._lock:
            self.reminders = cleaned
            self._save_reminders_locked()
            return len(self.reminders)

    def check_due_reminders(self, now: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """Evaluate cached reminders locally (call ONLY when server is offline)."""
        now_dt = now or datetime.now()
        today_key = now_dt.strftime('%Y-%m-%d')
        due_items: List[Dict[str, Any]] = []
        changed = False

        with self._lock:
            for item in self.reminders:
                rem_id = str(item.get('uuid') or item.get('task') or '')
                start_raw = item.get('startdate')
                start_dt = parse_iso_local(str(start_raw)) if start_raw else None
                if not rem_id or start_dt is None:
                    continue

                repeat_type = item.get('repeat_type')
                is_daily = (repeat_type == 1) or bool(item.get('is_prayer'))

                if is_daily:
                    # Daily recurring (e.g. prayer times): match today's wall-clock time
                    scheduled_today = now_dt.replace(
                        hour=start_dt.hour,
                        minute=start_dt.minute,
                        second=start_dt.second,
                        microsecond=0,
                    )
                    delta = (now_dt - scheduled_today).total_seconds()
                    fire_key = (rem_id, today_key)
                    if 0.0 <= delta <= self.due_window_sec and fire_key not in self._fired_keys:
                        self._fired_keys.add(fire_key)
                        due_items.append(dict(item))
                else:
                    if item.get('called_upon'):
                        continue
                    delta = (now_dt - start_dt).total_seconds()
                    fire_key = (rem_id, 'once')
                    if 0.0 <= delta <= self.due_window_sec and fire_key not in self._fired_keys:
                        self._fired_keys.add(fire_key)
                        item['called_upon'] = True
                        changed = True
                        due_items.append(dict(item))

            if changed:
                try:
                    self._save_reminders_locked()
                except Exception:
                    pass

        return due_items

    def resolve_audio_wav(self, key: str, fallback_text: str = '') -> bytes:
        """Load cached WAV -> try offline espeak-ng/espeak -> synthesize clear chime."""
        wav_path = self.audio_dir / (key + '.wav')
        if wav_path.is_file():
            try:
                data = wav_path.read_bytes()
                if len(data) > 100:
                    return data
            except Exception:
                pass

        # Optional offline Linux speech synthesis via espeak-ng / espeak (zero cloud)
        if fallback_text and sys.platform.startswith('linux'):
            for binary in ('espeak-ng', 'espeak'):
                if shutil.which(binary):
                    try:
                        res = subprocess.run(
                            [binary, '-v', 'id', '-s', '145', '--stdout', fallback_text],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL,
                            timeout=5,
                        )
                        if res.returncode == 0 and len(res.stdout) > 100:
                            return res.stdout
                    except Exception:
                        pass

        # Distinct offline musical chimes
        if key == 'connection_lost':
            return synthesize_chime_wav([783.99, 523.25], note_duration_sec=0.14)
        if key == 'connection_restored':
            return synthesize_chime_wav([523.25, 783.99, 1046.50], note_duration_sec=0.10)
        if 'prayer' in key:
            return synthesize_chime_wav([587.33, 739.99, 880.00, 1174.66], note_duration_sec=0.14)
        return synthesize_chime_wav([659.25, 783.99, 1046.50, 1318.51], note_duration_sec=0.11)

    def build_reminder_audio(self, reminder: Dict[str, Any]) -> Tuple[str, bytes]:
        task = str(reminder.get('task', 'jadwal Anda')).strip()
        rem_id = str(reminder.get('uuid', ''))
        is_prayer = bool(reminder.get('is_prayer')) or ('solat' in task.lower()) or ('shalat' in task.lower())
        is_med = 'obat' in task.lower()

        prompt = f'Pengingat offline: {task}.'
        # Priority: per-reminder cached WAV -> category WAV -> espeak/chime
        for key in (
            f'reminder_{rem_id}' if rem_id else '',
            'reminder_prayer' if is_prayer else ('reminder_medicine' if is_med else 'reminder_generic'),
        ):
            if key and (self.audio_dir / (key + '.wav')).is_file():
                return prompt, self.resolve_audio_wav(key, fallback_text=prompt)

        fallback_key = 'reminder_prayer' if is_prayer else ('reminder_medicine' if is_med else 'reminder_generic')
        return prompt, self.resolve_audio_wav(fallback_key, fallback_text=prompt)


# ==============================================================================
# 5. LOCAL BLACK-BOX RING BUFFER RECORDER
# ==============================================================================
class BlackBoxRingBuffer:
    """In-memory JPEG ring buffer (e.g. 30s) with bounded-quota SD card dump."""

    def __init__(
        self,
        output_dir: Optional[str] = None,
        max_seconds: float = 30.0,
        target_fps: float = 15.0,
        max_clips: int = 20,
        cooldown_sec: float = 15.0,
    ):
        default_dir = Path(__file__).resolve().parent.parent / 'data' / 'edge_cache' / 'blackbox'
        self.output_dir = Path(output_dir) if output_dir else default_dir
        self.target_fps = max(1.0, float(target_fps))
        self.max_frames = max(5, int(round(max_seconds * self.target_fps)))
        self.max_clips = max(1, int(max_clips))
        self.cooldown_sec = max(0.0, float(cooldown_sec))

        self._lock = threading.Lock()
        self._frames: deque = deque(maxlen=self.max_frames)
        self._last_dump_by_reason: Dict[str, float] = {}

    def push(self, jpeg_bytes: bytes, timestamp: Optional[float] = None) -> None:
        if not jpeg_bytes:
            return
        ts = time.time() if timestamp is None else float(timestamp)
        with self._lock:
            self._frames.append((ts, jpeg_bytes))

    def __len__(self) -> int:
        with self._lock:
            return len(self._frames)

    def _enforce_quota(self) -> None:
        if not self.output_dir.is_dir():
            return
        clips = sorted(
            [p for p in self.output_dir.iterdir() if p.is_file() and p.suffix.lower() in ('.avi', '.mjpeg')],
            key=lambda p: p.stat().st_mtime,
        )
        excess = len(clips) - self.max_clips
        for old_clip in clips[:max(0, excess)]:
            try:
                old_clip.unlink()
            except OSError:
                pass
            sidecar = old_clip.with_suffix('.json')
            if sidecar.is_file():
                try:
                    sidecar.unlink()
                except OSError:
                    pass

    def dump_clip(
        self,
        reason: str = 'event',
        now_monotonic: Optional[float] = None,
        async_write: bool = False,
    ) -> Optional[Path]:
        """Snapshot current ring buffer to disk (.avi via OpenCV MJPG, or .mjpeg)."""
        safe_reason = re.sub(r'[^a-zA-Z0-9_-]+', '_', str(reason or 'event')).strip('_') or 'event'
        now_mono = time.monotonic() if now_monotonic is None else float(now_monotonic)

        with self._lock:
            if not self._frames:
                return None
            last_ts = self._last_dump_by_reason.get(safe_reason, -1e9)
            if self.cooldown_sec > 0.0 and (now_mono - last_ts) < self.cooldown_sec:
                return None
            self._last_dump_by_reason[safe_reason] = now_mono
            snapshot = list(self._frames)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
        base_path = self.output_dir / f'{stamp}_{safe_reason}'

        def _write() -> Path:
            out_path = self._write_snapshot(base_path, safe_reason, snapshot)
            self._enforce_quota()
            return out_path

        if async_write:
            threading.Thread(target=_write, daemon=True).start()
            return base_path.with_suffix('.avi')
        return _write()

    def _write_snapshot(self, base_path: Path, reason: str, snapshot: List[Tuple[float, bytes]]) -> Path:
        out_path = base_path.with_suffix('.mjpeg')
        written_frames = 0
        width, height = 0, 0

        try:
            import cv2
            first_arr = np.frombuffer(snapshot[0][1], dtype=np.uint8)
            first_img = cv2.imdecode(first_arr, cv2.IMREAD_COLOR)
            if first_img is not None:
                height, width = first_img.shape[:2]
                avi_path = base_path.with_suffix('.avi')
                fourcc = cv2.VideoWriter_fourcc(*'MJPG')
                writer = cv2.VideoWriter(str(avi_path), fourcc, self.target_fps, (width, height))
                if writer.isOpened():
                    try:
                        for _, jpg in snapshot:
                            arr = np.frombuffer(jpg, dtype=np.uint8)
                            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                            if img is None:
                                continue
                            if img.shape[1] != width or img.shape[0] != height:
                                img = cv2.resize(img, (width, height))
                            writer.write(img)
                            written_frames += 1
                    finally:
                        writer.release()
                    if written_frames > 0 and avi_path.is_file():
                        out_path = avi_path
        except Exception:
            written_frames = 0

        if written_frames == 0:
            # Fallback raw concatenated MJPEG stream (always succeeds, zero decode cost)
            with out_path.open('wb') as handle:
                for _, jpg in snapshot:
                    handle.write(jpg)
                    written_frames += 1

        meta = {
            'reason': reason,
            'frames': written_frames,
            'target_fps': self.target_fps,
            'width': width,
            'height': height,
            'start_unix_sec': snapshot[0][0],
            'end_unix_sec': snapshot[-1][0],
            'duration_sec': round(max(0.0, snapshot[-1][0] - snapshot[0][0]), 2),
            'file': out_path.name,
        }
        base_path.with_suffix('.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
        return out_path
