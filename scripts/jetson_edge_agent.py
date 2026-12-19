#!/usr/bin/env python3
'''
jetson_edge_agent.py - Ultra-Low-Latency Edge Streamer & Voice Gateway for Jetson Nano.

Architecture:
  - Thread 1: Camera Grabber (Decoupled, continuous camera draining, 0 frame backlog).
  - Thread 2: Network Streamer (Persistent HTTP Session with Keep-Alive, 15 FPS pacing).
  - Thread 3: Arduino Serial Gateway (Bidirectional USB UART communications).
  - Thread 4: USB Microphone Voice Grabber & VAD (Energy-based speech segmenter with Auto-Device Discovery).
  - Thread 5: I2S Speaker Audio Playback Queue (MAX98357A 4W amplifier player with ALSA aplay).
  - Thread 6: Proactive Audio Poller (Receives fall alert prompts & scheduled reminders).

Usage:
  python3 scripts/jetson_edge_agent.py --server http://100.86.76.95:5000 --enable-voice
'''

import argparse
import base64
import io
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import wave

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.edge_companion import (
    BlackBoxRingBuffer,
    EdgeSafetySupervisor,
    EdgeSpeechVAD,
    OfflineCompanionCache,
    SAFE_STOP_COMMAND,
    ServerEndpointFailover,
    SonarMedianFilter,
    SpeechSegmenter,
)

try:
    import gi
    gi.require_version('Gst', '1.0')
    from gi.repository import Gst
    Gst.init(None)
    HAS_GST_PYTHON = True
except Exception:
    Gst = None
    HAS_GST_PYTHON = False

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False
    import urllib.request
    import urllib.error

try:
    import serial
except ImportError:
    serial = None

try:
    import sounddevice as sd
    HAS_SOUNDDEVICE = True
except ImportError:
    HAS_SOUNDDEVICE = False

def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    if orig_sr == target_sr:
        return audio
    num_orig = len(audio)
    num_target = int(round(num_orig * target_sr / orig_sr))
    x_orig = np.linspace(0, 1, num_orig, endpoint=False)
    x_target = np.linspace(0, 1, num_target, endpoint=False)
    return np.interp(x_target, x_orig, audio).astype(audio.dtype)



class JetsonEdgeAgent:
    def __init__(
        self,
        server_url: str = 'http://100.86.76.95:5000',
        fallback_servers: Optional[List[str]] = None,
        serial_port: str = '/dev/ttyUSB0',
        baudrate: int = 115200,
        camera_sensor_id: int = 0,
        camera_sensor_mode: int = -1,
        capture_width: int = 1280,
        capture_height: int = 720,
        capture_fps: int = 30,
        output_width: int = 640,
        output_height: int = 480,
        target_fps: float = 15.0,
        jpeg_quality: int = 60,
        enable_hw_jpeg: bool = True,
        enable_voice: bool = True,
        mic_device: Optional[str] = None,
        speaker_device: str = 'default',
        speaker_volume: float = 1.0,
        vad_threshold: float = 0.015,
        vad_mode: str = 'auto',
        vad_model: Optional[str] = None,
        silence_timeout: float = 0.8,
        watchdog_timeout: float = 1.2,
        offline_grace: float = 4.0,
        oa_trigger_cm: float = 25.0,
        cache_dir: Optional[str] = None,
        enable_blackbox: bool = True,
        blackbox_seconds: float = 30.0,
        blackbox_max_clips: int = 20,
    ):
        self.failover = ServerEndpointFailover(
            primary_url=server_url,
            fallback_urls=fallback_servers,
            switch_after_failures=3,
            primary_retry_interval_sec=30.0,
        )
        self.server_url = self.failover.current_url
        self.frame_endpoint = self.failover.endpoint('/api/robot/frame')
        self.voice_endpoint = self.failover.endpoint('/api/voice/interact')
        self.pending_audio_endpoint = self.failover.endpoint('/api/voice/pending_audio')

        self.serial_port = serial_port
        self.baudrate = baudrate

        self.camera_sensor_id = camera_sensor_id
        self.camera_sensor_mode = camera_sensor_mode
        self.capture_width = capture_width
        self.capture_height = capture_height
        self.capture_fps = capture_fps
        self.output_width = output_width
        self.output_height = output_height
        self.target_fps = max(1.0, float(target_fps))
        self.jpeg_quality = min(95, max(30, int(jpeg_quality)))
        self.enable_hw_jpeg = bool(enable_hw_jpeg)

        self.enable_voice = enable_voice
        self.mic_device = mic_device
        self.speaker_device = speaker_device
        self.speaker_volume = max(0.1, min(5.0, float(speaker_volume)))
        self.vad_threshold = float(vad_threshold)
        self.silence_timeout = float(silence_timeout)

        # Edge resilience subsystems (Speech Gate, Safety Supervisor, Offline Companion, Black-Box)
        self.vad = EdgeSpeechVAD(
            mode=vad_mode,
            model_path=vad_model,
            min_rms=self.vad_threshold,
        )
        self.speech_segmenter = SpeechSegmenter(
            vad=self.vad,
            chunk_duration_sec=0.1,
            pre_roll_chunks=3,
            confirm_chunks=2,
            silence_timeout_sec=self.silence_timeout,
            min_speech_sec=0.4,
            max_record_sec=10.0,
        )
        self.sonar_filter = SonarMedianFilter(window_size=3, max_valid_cm=400.0)
        self.safety = EdgeSafetySupervisor(
            watchdog_timeout_sec=watchdog_timeout,
            offline_grace_sec=offline_grace,
            safe_stop_repeat_sec=0.5,
            oa_trigger_cm=oa_trigger_cm,
        )
        self.offline_companion = OfflineCompanionCache(cache_dir=cache_dir)
        self.enable_blackbox = bool(enable_blackbox)
        self.blackbox = BlackBoxRingBuffer(
            output_dir=str(Path(cache_dir) / 'blackbox') if cache_dir else None,
            max_seconds=blackbox_seconds,
            target_fps=self.target_fps,
            max_clips=blackbox_max_clips,
        )

        self.running = True

        # Decoupled Camera Frame Buffer (Thread-safe, 0 latency)
        self.latest_frame = None
        self.latest_jpeg_bytes = None
        self.latest_frame_stamp = 0.0
        self.using_hw_jpeg = False
        self.frame_lock = threading.Lock()
        self.camera_ready = threading.Event()

        # Serial state
        self.serial_conn = None
        self.serial_lock = threading.Lock()
        self.latest_telemetry = {'state': 'IDLE', 'us_left': 0.0, 'us_center': 0.0, 'us_right': 0.0}
        self.telemetry_lock = threading.Lock()

        # Audio Queues & State
        self.outgoing_frame_queue = queue.Queue(maxsize=2)
        self.audio_playback_queue = queue.Queue(maxsize=30)
        self.is_speaking = threading.Event()
        self.remote_voice_enabled = bool(enable_voice)
        self.playback_lock = threading.Lock()
        self.playback_process = None
        self.is_uploading = False
        self.is_fetching_audio = False
        self.upload_lock = threading.Lock()  # Echo suppression gate
        self.network_stats_lock = threading.Lock()
        self.delivered_frame_times = []
        self.last_video_error = ''
        self._previous_is_fall = False
        self._reminder_sync_requested = threading.Event()

        # Dedicated Persistent HTTP Sessions (Zero Lock Contention)
        if HAS_REQUESTS:
            # Dedicated Session 1: High-Speed Video Streamer (15 FPS)
            self.video_session = requests.Session()
            v_adapter = requests.adapters.HTTPAdapter(pool_connections=2, pool_maxsize=4, max_retries=0)
            self.video_session.mount('http://', v_adapter)
            self.video_session.mount('https://', v_adapter)

            # Dedicated Session 2: Asynchronous Voice I/O & Reminder Sync
            self.voice_session = requests.Session()
            a_adapter = requests.adapters.HTTPAdapter(pool_connections=2, pool_maxsize=4, max_retries=1)
            self.voice_session.mount('http://', a_adapter)
            self.voice_session.mount('https://', a_adapter)
        else:
            self.video_session = None
            self.voice_session = None

        print('=' * 65)
        print('  HAFIBOT - Low-Latency Edge Streamer & Offline Companion (Jetson Nano)')
        print('=' * 65)
        print(f'  Server Pool   : {" -> ".join(self.failover.urls)}')
        print(f'  Arduino Serial: {self.serial_port} @ {self.baudrate} baud')
        print(f'  Stream Config : {self.output_width}x{self.output_height} @ {self.target_fps:.1f} FPS (JPEG Q={self.jpeg_quality}, HW-JPEG={"ON" if self.enable_hw_jpeg else "OFF"})')
        print(f'  Safety Guard  : Watchdog={self.safety.watchdog_timeout_sec:.1f}s | OfflineGrace={self.safety.offline_grace_sec:.1f}s | SonarOA<={self.safety.oa_trigger_cm:.0f}cm (3-med)')
        print(f'  Offline Cache : {len(self.offline_companion.reminders)} cached reminders | BlackBox={"ON (" + str(int(blackbox_seconds)) + "s)" if self.enable_blackbox else "OFF"}')
        print(f'  Voice Support : {"ENABLED (USB Mic + I2S Speaker)" if self.enable_voice else "DISABLED"}')
        if self.enable_voice:
            print(f'    Speaker ALSA: {self.speaker_device} (Volume Gain: {self.speaker_volume:.2f}x)')
            print(f'    Speech VAD  : Mode={self.vad.active_mode.upper()}, MinRMS={self.vad_threshold:.4f}, Silence={self.silence_timeout:.1f}s')
        print(f'  HTTP Engine   : {"Requests Session (HTTP Keep-Alive)" if HAS_REQUESTS else "Urllib (Legacy)"}')
        print('=' * 65)

    # ==========================================================================
    # 1. ARDUINO SERIAL BRIDGE
    # ==========================================================================
    def _connect_serial(self) -> bool:
        if serial is None:
            print('  [SERIAL WARNING] pyserial belum ter-install. Jalankan: pip3 install pyserial')
            return False
        with self.serial_lock:
            if self.serial_conn is not None and self.serial_conn.is_open:
                return True
            candidate_ports = [
                self.serial_port,
                '/dev/ttyUSB0', '/dev/ttyUSB1', '/dev/ttyUSB2',
                '/dev/ttyACM0', '/dev/ttyACM1',
            ]
            candidate_ports = list(dict.fromkeys(candidate_ports))

            for port in candidate_ports:
                if not os.path.exists(port):
                    continue
                try:
                    conn = serial.Serial(port, self.baudrate, timeout=0.05, write_timeout=0.2)
                    time.sleep(1.5)
                    conn.reset_input_buffer()
                    self.serial_conn = conn
                    self.serial_port = port
                    print(f'  [SERIAL SUCCESS] Connected to Arduino on {port}')
                    return True
                except Exception as e:
                    print(f'  [SERIAL ERROR] Gagal membuka {port}: {e}')
            return False

    def _write_serial(self, command_str: str):
        if not command_str:
            return
        with self.serial_lock:
            if self.serial_conn and self.serial_conn.is_open:
                try:
                    if not command_str.endswith('\n'):
                        command_str += '\n'
                    self.serial_conn.write(command_str.encode('ascii'))
                except Exception as e:
                    print(f'  [SERIAL ERROR] Write failed: {e}')
                    try:
                        self.serial_conn.close()
                    except Exception:
                        pass
                    self.serial_conn = None

    def _serial_reader_loop(self):
        while self.running:
            if not self._connect_serial():
                time.sleep(1.0)
                continue

            try:
                line = self.serial_conn.readline()
                if not line:
                    continue
                text = line.decode('ascii', errors='ignore').strip()
                if text.startswith('S,'):
                    parts = text.split(',')
                    if len(parts) >= 5:
                        state = parts[1][:24]
                        us_l = float(parts[2])
                        us_c = float(parts[3])
                        us_r = float(parts[4])
                        filtered = self.sonar_filter.update(us_l, us_c, us_r)
                        with self.telemetry_lock:
                            self.latest_telemetry.update({
                                'state': state,
                                'us_left': filtered['us_left'],
                                'us_center': filtered['us_center'],
                                'us_right': filtered['us_right'],
                            })
                elif text.startswith('#'):
                    print(f'  [ARDUINO] {text}')
            except Exception as e:
                with self.serial_lock:
                    if self.serial_conn:
                        try:
                            self.serial_conn.close()
                        except Exception:
                            pass
                        self.serial_conn = None
                time.sleep(0.5)

    # ==========================================================================
    # 2. CAMERA CAPTURE PIPELINE (DECOUPLED, ZERO-LATENCY BUFFER)
    # ==========================================================================
    def _build_gstreamer_pipeline(self) -> str:
        sensor_mode_clause = f'sensor-mode={self.camera_sensor_mode} ' if self.camera_sensor_mode >= 0 else ''
        return (
            f'nvarguscamerasrc sensor-id={self.camera_sensor_id} {sensor_mode_clause}! '
            f'video/x-raw(memory:NVMM), width=(int){self.capture_width}, '
            f'height=(int){self.capture_height}, format=(string)NV12, '
            f'framerate=(fraction){self.capture_fps}/1 ! '
            f'queue max-size-buffers=1 leaky=downstream ! '
            f'nvvidconv flip-method=0 ! '
            f'video/x-raw, width=(int){self.output_width}, '
            f'height=(int){self.output_height}, format=(string)BGRx ! '
            f'videoconvert ! '
            f'video/x-raw, format=(string)BGR ! '
            f'appsink max-buffers=1 drop=true sync=false'
        )

    def _open_camera(self):
        pipeline = self._build_gstreamer_pipeline()
        print('  [CAMERA] Opening GStreamer CSI pipeline...')
        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if cap.isOpened():
            for _ in range(5):
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    print('  [CAMERA SUCCESS] CSI camera streaming via GStreamer!')
                    return cap
                time.sleep(0.1)
            cap.release()

        print('  [CAMERA FALLBACK] Trying V4L2 /dev/video0...')
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.output_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.output_height)
        cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                print('  [CAMERA SUCCESS] Camera streaming via V4L2 (/dev/video0)!')
                return cap
            cap.release()

        return None

    def _restart_nvargus_daemon(self):
        print('  [RECOVERY] Restarting nvargus-daemon...')
        try:
            subprocess.run(['sudo', 'systemctl', 'restart', 'nvargus-daemon'], timeout=5)
            time.sleep(2.0)
            print('  [RECOVERY] nvargus-daemon restarted.')
        except Exception as e:
            print(f'  [RECOVERY] Could not auto-restart nvargus-daemon: {e}')

    def _build_hw_jpeg_pipeline(self) -> str:
        sensor_mode_clause = f'sensor-mode={self.camera_sensor_mode} ' if self.camera_sensor_mode >= 0 else ''
        return (
            f'nvarguscamerasrc sensor-id={self.camera_sensor_id} {sensor_mode_clause}! '
            f'video/x-raw(memory:NVMM), width=(int){self.capture_width}, '
            f'height=(int){self.capture_height}, format=(string)NV12, '
            f'framerate=(fraction){self.capture_fps}/1 ! '
            f'queue max-size-buffers=1 leaky=downstream ! '
            f'nvvidconv flip-method=0 ! '
            f'video/x-raw(memory:NVMM), width=(int){self.output_width}, '
            f'height=(int){self.output_height}, format=(string)I420 ! '
            f'nvjpegenc quality={self.jpeg_quality} ! '
            f'image/jpeg ! '
            f'appsink name=jpegsink emit-signals=false max-buffers=1 drop=true sync=false'
        )

    def _open_hw_jpeg_camera(self):
        """Open zero-CPU-encode NVMM->nvjpegenc pipeline via PyGObject GStreamer."""
        if not (self.enable_hw_jpeg and HAS_GST_PYTHON and sys.platform.startswith('linux')):
            return None, None
        pipeline_str = self._build_hw_jpeg_pipeline()
        try:
            print('  [CAMERA] Trying hardware NVMM + nvjpegenc GStreamer pipeline...')
            pipeline = Gst.parse_launch(pipeline_str)
            sink = pipeline.get_by_name('jpegsink')
            if sink is None:
                return None, None
            ret = pipeline.set_state(Gst.State.PLAYING)
            if ret == Gst.StateChangeReturn.FAILURE:
                pipeline.set_state(Gst.State.NULL)
                return None, None
            for _ in range(5):
                sample = sink.emit('try-pull-sample', 1000 * Gst.MSECOND)
                if sample is not None:
                    buf = sample.get_buffer()
                    ok, mapinfo = buf.map(Gst.MapFlags.READ)
                    if ok:
                        size = len(mapinfo.data)
                        buf.unmap(mapinfo)
                        if size > 500:
                            print('  [CAMERA SUCCESS] CSI streaming via hardware nvjpegenc (zero CPU JPEG encode)!')
                            return pipeline, sink
            pipeline.set_state(Gst.State.NULL)
        except Exception as e:
            print(f'  [CAMERA INFO] Hardware nvjpegenc unavailable ({e}); falling back to OpenCV.')
        return None, None

    def _camera_worker_loop(self):
        # 1. Try hardware NVMM -> nvjpegenc pipeline first on Jetson Linux
        gst_pipeline, gst_sink = self._open_hw_jpeg_camera()
        if gst_pipeline is not None and gst_sink is not None:
            self.using_hw_jpeg = True
            self.camera_ready.set()
            consecutive_cam_errors = 0
            try:
                while self.running:
                    sample = gst_sink.emit('try-pull-sample', 500 * Gst.MSECOND)
                    if sample is None:
                        consecutive_cam_errors += 1
                        if consecutive_cam_errors > 10:
                            print('  [CAMERA ERROR] nvjpegenc stream stalled. Reconnecting...')
                            gst_pipeline.set_state(Gst.State.NULL)
                            self._restart_nvargus_daemon()
                            gst_pipeline, gst_sink = self._open_hw_jpeg_camera()
                            consecutive_cam_errors = 0
                            if gst_pipeline is None:
                                break
                        continue
                    buf = sample.get_buffer()
                    ok, mapinfo = buf.map(Gst.MapFlags.READ)
                    if ok:
                        jpg_bytes = bytes(mapinfo.data)
                        buf.unmap(mapinfo)
                        if len(jpg_bytes) > 500:
                            consecutive_cam_errors = 0
                            now_stamp = time.time()
                            with self.frame_lock:
                                self.latest_jpeg_bytes = jpg_bytes
                                self.latest_frame_stamp = now_stamp
            finally:
                if gst_pipeline is not None:
                    try:
                        gst_pipeline.set_state(Gst.State.NULL)
                    except Exception:
                        pass
            if not self.running:
                print('  [CAMERA] Hardware JPEG camera worker stopped.')
                return
            self.using_hw_jpeg = False

        # 2. Fallback: OpenCV GStreamer (nvvidconv -> BGR) or V4L2
        cap = None
        for attempt in range(3):
            cap = self._open_camera()
            if cap is not None:
                break
            print(f'  [CAMERA RETRY] Attempt {attempt+1} failed. Resetting nvargus-daemon...')
            self._restart_nvargus_daemon()
            time.sleep(1.5)

        if cap is None:
            print('  [ERROR] Cannot open camera after 3 attempts. Exiting camera thread.')
            return

        consecutive_cam_errors = 0
        self.camera_ready.set()

        while self.running:
            ret, frame = cap.read()
            if not ret or frame is None:
                consecutive_cam_errors += 1
                if consecutive_cam_errors > 20:
                    print('  [CAMERA ERROR] Stream stalled. Reconnecting...')
                    cap.release()
                    self._restart_nvargus_daemon()
                    cap = self._open_camera()
                    consecutive_cam_errors = 0
                    if cap is None:
                        time.sleep(2.0)
                        continue
                time.sleep(0.01)
                continue

            consecutive_cam_errors = 0
            now_stamp = time.time()
            with self.frame_lock:
                self.latest_frame = frame
                self.latest_jpeg_bytes = None
                self.latest_frame_stamp = now_stamp

        cap.release()
        print('  [CAMERA] Camera worker stopped.')

    # ==========================================================================
    # 3. I2S SPEAKER PLAYBACK WORKER (MAX98357A AMPLIFIER)
    # ==========================================================================
    def _set_remote_voice_enabled(self, enabled: bool):
        enabled = bool(enabled) and self.enable_voice
        if enabled == self.remote_voice_enabled:
            return
        self.remote_voice_enabled = enabled
        state = 'ENABLED' if enabled else 'DISABLED'
        print(f'  [VOICE CONTROL] Laptop dashboard set voice to {state}')

        if not enabled:
            while True:
                try:
                    self.audio_playback_queue.get_nowait()
                    self.audio_playback_queue.task_done()
                except queue.Empty:
                    break
            with self.playback_lock:
                process = self.playback_process
            if process is not None and process.poll() is None:
                try:
                    process.terminate()
                except Exception:
                    pass
            if HAS_SOUNDDEVICE:
                try:
                    sd.stop()
                except Exception:
                    pass

    def _play_wav_bytes(self, wav_bytes: bytes, force_local: bool = False):
        """Plays WAV audio bytes on I2S ALSA hardware or sounddevice."""
        if (not force_local and not self.remote_voice_enabled) or not self.enable_voice or not wav_bytes or len(wav_bytes) < 100:
            return

        if self.speaker_volume != 1.0:
            try:
                bio_in = io.BytesIO(wav_bytes)
                with wave.open(bio_in, 'rb') as wf_in:
                    params = wf_in.getparams()
                    raw_frames = wf_in.readframes(wf_in.getnframes())
                    if params.sampwidth == 2:
                        samples = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32)
                        samples = np.clip(samples * self.speaker_volume, -32768, 32767).astype(np.int16)
                        bio_out = io.BytesIO()
                        with wave.open(bio_out, 'wb') as wf_out:
                            wf_out.setparams(params)
                            wf_out.writeframes(samples.tobytes())
                        wav_bytes = bio_out.getvalue()
            except Exception as e:
                print(f'  [SPEAKER GAIN ERROR] {e}')

        self.is_speaking.set()  # Enable echo suppression
        try:
            # 1. Try playing with ALSA aplay command directly (standard on Jetson)
            if sys.platform.startswith('linux'):
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tf:
                    tf.write(wav_bytes)
                    temp_path = tf.name
                try:
                    cmd = ['aplay', '-q']
                    if self.speaker_device and self.speaker_device != 'default':
                        cmd.extend(['-D', self.speaker_device])
                    cmd.append(temp_path)
                    process = subprocess.Popen(
                        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                    )
                    with self.playback_lock:
                        self.playback_process = process
                    if not self.remote_voice_enabled:
                        process.terminate()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                finally:
                    with self.playback_lock:
                        self.playback_process = None
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                return

            # 2. Cross-platform fallback: sounddevice
            if HAS_SOUNDDEVICE:
                bio = io.BytesIO(wav_bytes)
                with wave.open(bio, 'rb') as wf:
                    sr = wf.getframerate()
                    ch = wf.getnchannels()
                    data = wf.readframes(wf.getnframes())
                    samples = np.frombuffer(data, dtype=np.int16)
                    if ch > 1:
                        samples = samples.reshape((-1, ch))
                    sd.play(samples, samplerate=sr)
                    sd.wait()
        except Exception as e:
            print(f'  [SPEAKER ERROR] Playback failed: {e}')
        finally:
            time.sleep(0.3)
            self.is_speaking.clear()

    def _speaker_worker_loop(self):
        """Background thread playing audio from playback queue."""
        while self.running:
            try:
                item = self.audio_playback_queue.get(timeout=0.5)
                if item is None:
                    break
                wav_bytes = item if isinstance(item, bytes) else item.get('wav_bytes', b'')
                force_local = bool(isinstance(item, dict) and item.get('local_offline', False))
                if force_local or self.remote_voice_enabled:
                    self._play_wav_bytes(wav_bytes, force_local=force_local)
                self.audio_playback_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f'  [SPEAKER ERROR] {e}')

    # ==========================================================================
    # 4. USB MICROPHONE DISCOVERY & VOICE ACTIVITY DETECTION (VAD)
    # ==========================================================================
    def _find_input_device_and_samplerate(self):
        if not HAS_SOUNDDEVICE:
            return None, 16000

        chosen_device = None
        if self.mic_device is not None:
            try:
                chosen_device = int(self.mic_device)
            except ValueError:
                chosen_device = self.mic_device
        else:
            try:
                devices = sd.query_devices()
                for idx, dev in enumerate(devices):
                    if dev.get('max_input_channels', 0) > 0:
                        name = dev.get('name', '').lower()
                        if any(k in name for k in ['usb', 'mic', 'audio', 'uac', 'c-media', 'headset', 'realsense', 'camera']):
                            print(f"  [VOICE AUTO-SELECT] Detected USB Microphone [{idx}]: {dev['name']}")
                            chosen_device = idx
                            break

                if chosen_device is None:
                    default_in = sd.default.device[0]
                    if default_in is not None and default_in >= 0:
                        print(f"  [VOICE AUTO-SELECT] Using Default Input [{default_in}]: {devices[default_in]['name']}")
                        chosen_device = default_in
            except Exception as e:
                print(f"  [VOICE WARNING] Error discovering microphone: {e}")

        # Candidate sample rates to test on hardware
        candidate_rates = [16000, 44100, 48000, 32000, 22050, 8000]
        try:
            if chosen_device is not None:
                dev_info = sd.query_devices(chosen_device)
                def_rate = int(dev_info.get('default_samplerate', 44100))
                if def_rate not in candidate_rates:
                    candidate_rates.insert(1, def_rate)
        except Exception:
            pass

        for rate in candidate_rates:
            try:
                sd.check_input_settings(device=chosen_device, samplerate=rate, channels=1, dtype='float32')
                print(f"  [VOICE CONFIG] Hardware sample rate negotiated: {rate} Hz (Device={chosen_device})")
                return chosen_device, rate
            except Exception:
                continue

        print("  [VOICE WARNING] Falling back to 16000 Hz")
        return chosen_device, 16000

    def _send_audio_to_server(self, wav_bytes: bytes):
        if not self.remote_voice_enabled or not HAS_REQUESTS or self.voice_session is None:
            return
        with self.upload_lock:
            if self.is_uploading:
                return
            self.is_uploading = True

        def _worker():
            try:
                if not self.remote_voice_enabled:
                    return
                t0 = time.monotonic()
                files = {'audio': ('mic.wav', wav_bytes, 'audio/wav')}
                # Generic Qwen replies run on CPU to protect vision CUDA and may
                # take longer on their first lazy model load. Voice has its own
                # session/thread, so this does not block camera delivery.
                voice_url = self.failover.endpoint('/api/voice/interact')
                resp = self.voice_session.post(voice_url, files=files, timeout=(1.0, 45.0))
                if resp.status_code == 200:
                    data = resp.json()
                    transcript = data.get('transcript', '')
                    resp_text = data.get('response_text', '')
                    action = data.get('action', 'none')
                    audio_b64 = data.get('audio_base64', '')
                    rtt_ms = (time.monotonic() - t0) * 1000.0

                    if transcript:
                        print(f'  [VOICE SUCCESS] Heard: "{transcript}" -> Robot: "{resp_text}" (Action: {action}, {rtt_ms:.0f}ms)')
                    else:
                        print(f'  [VOICE UNRECOGNIZED] Robot: "{resp_text}" ({rtt_ms:.0f}ms)')

                    if audio_b64 and self.remote_voice_enabled:
                        audio_bytes = base64.b64decode(audio_b64)
                        self.audio_playback_queue.put(audio_bytes)
                else:
                    try:
                        error_data = resp.json()
                        if error_data.get('voice_enabled') is False:
                            self._set_remote_voice_enabled(False)
                    except Exception:
                        pass
                    print(f'  [VOICE HTTP ERROR] Server returned HTTP {resp.status_code}')
            except Exception as e:
                print(f'  [VOICE ERROR] Failed to send audio to server: {e}')
            finally:
                with self.upload_lock:
                    self.is_uploading = False
        self.is_fetching_audio = False

        threading.Thread(target=_worker, daemon=True).start()

    def _mic_vad_worker_loop(self):
        """C-callback non-blocking audio capture with zero ALSA xrun or GIL contention."""
        if not HAS_SOUNDDEVICE:
            print('  [VOICE WARNING] sounddevice is not available. Mic capture disabled.')
            return

        input_device, hw_samplerate = self._find_input_device_and_samplerate()
        chunk_size = int(hw_samplerate * 0.1)  # 100ms blocks
        audio_raw_queue = queue.Queue(maxsize=50)

        def _audio_callback(indata, frames, time_info, status):
            if self.remote_voice_enabled and indata is not None and not self.is_speaking.is_set():
                try:
                    audio_raw_queue.put_nowait(indata.copy())
                except queue.Full:
                    pass

        print(f'  [VOICE] Microphone listening at {hw_samplerate} Hz (SpeechGate={self.vad.active_mode.upper()}, MinRMS={self.vad_threshold:.4f})...')

        try:
            with sd.InputStream(
                device=input_device,
                samplerate=hw_samplerate,
                channels=1,
                dtype='float32',
                blocksize=chunk_size,
                callback=_audio_callback,
            ):
                was_recording = False
                while self.running:
                    if not self.remote_voice_enabled or not self.safety.server_online:
                        self.speech_segmenter.reset()
                        was_recording = False
                        while True:
                            try:
                                audio_raw_queue.get_nowait()
                            except queue.Empty:
                                break
                        time.sleep(0.1)
                        continue
                    try:
                        chunk = audio_raw_queue.get(timeout=0.2)
                    except queue.Empty:
                        continue

                    if self.is_speaking.is_set():
                        self.speech_segmenter.reset()
                        was_recording = False
                        continue

                    completed_audio, vad_info = self.speech_segmenter.feed(chunk, sample_rate=hw_samplerate)
                    if self.speech_segmenter.recording and not was_recording:
                        print(
                            f"  [MIC] Speech confirmed ({vad_info.get('mode')}, "
                            f"RMS={vad_info.get('rms', 0.0):.4f}, Band={vad_info.get('band_ratio', 0.0):.2f}), recording..."
                        )
                    was_recording = self.speech_segmenter.recording

                    if completed_audio is not None and completed_audio.size > 0:
                        duration_sec = float(completed_audio.size) / float(hw_samplerate)
                        print(f'  [MIC] Speech captured ({duration_sec:.1f}s, {hw_samplerate}Hz). Resampling to 16kHz & uploading...')
                        full_audio = completed_audio
                        if hw_samplerate != 16000:
                            full_audio = resample_audio(full_audio, hw_samplerate, 16000)
                        int_samples = (np.clip(full_audio, -1.0, 1.0) * 32767.0).astype(np.int16)
                        bio = io.BytesIO()
                        with wave.open(bio, 'wb') as wf:
                            wf.setnchannels(1)
                            wf.setsampwidth(2)
                            wf.setframerate(16000)
                            wf.writeframes(int_samples.tobytes())
                        self._send_audio_to_server(bio.getvalue())
        except Exception as e:
            print(f'  [VOICE ERROR] Microphone callback error: {e}')

    # ==========================================================================
    # PIPELINED NETWORK SENDER WORKER
    # ==========================================================================
    def _network_sender_loop(self):
        """Dedicated thread: continuously sends newest prepared frames with zero pacing block."""
        consecutive_net_errors = 0
        worker_session = None
        if HAS_REQUESTS:
            # Each worker owns its Session; requests.Session state is not shared
            # between concurrent threads, while HTTP keep-alive is preserved.
            worker_session = requests.Session()
            adapter = requests.adapters.HTTPAdapter(pool_connections=1, pool_maxsize=1, max_retries=0)
            worker_session.mount('http://', adapter)
            worker_session.mount('https://', adapter)
        try:
            while self.running:
                try:
                    item = self.outgoing_frame_queue.get(timeout=0.2)
                    jpeg_bytes, telem, capture_stamp = item
                except queue.Empty:
                    continue

                active_base = self.failover.current_url
                server_response = self._send_frame_http(
                    jpeg_bytes, telem, capture_stamp, worker_session, base_url=active_base
                )

                if server_response and server_response.get('success'):
                    consecutive_net_errors = 0
                    self.failover.record_success(active_base)
                    conn_event = self.safety.mark_server_ok()
                    if conn_event in ('connected', 'reconnected'):
                        self._reminder_sync_requested.set()
                        if conn_event == 'reconnected':
                            print(f'  [NETWORK] Server reconnected ({active_base}). Exiting offline companion mode.')
                            if self.enable_voice:
                                wav = self.offline_companion.resolve_audio_wav(
                                    'connection_restored',
                                    fallback_text='Koneksi ke server kembali normal.',
                                )
                                self._enqueue_local_audio(wav)

                    if 'voice_enabled' in server_response:
                        self._set_remote_voice_enabled(server_response['voice_enabled'])
                    now_mono = time.monotonic()
                    with self.network_stats_lock:
                        self.delivered_frame_times.append(now_mono)
                        cutoff = now_mono - 5.0
                        self.delivered_frame_times = [t for t in self.delivered_frame_times if t >= cutoff]

                    # Rising-edge Fall black-box dump to SD card
                    is_fall = bool(server_response.get('is_fall', False))
                    if is_fall and not self._previous_is_fall and self.enable_blackbox:
                        clip_path = self.blackbox.dump_clip('fall_detected', async_write=True)
                        if clip_path:
                            print(f'  [BLACKBOX] Saving pre-fall clip: {clip_path.name}')
                    self._previous_is_fall = is_fall

                    # Local <25cm obstacle guard before forwarding to Arduino
                    motor_cmd = server_response.get('command')
                    if motor_cmd:
                        min_sonar = self.sonar_filter.min_valid_distance_cm()
                        guarded_cmd, overridden = self.safety.guard_motor_command(motor_cmd, min_sonar)
                        if overridden:
                            print(f'  [SAFETY GUARD] Local obstacle override ({min_sonar:.0f}cm <= {self.safety.oa_trigger_cm:.0f}cm) -> STOP')
                        self._write_serial(guarded_cmd)
                    if server_response.get('has_voice_pending') and not self.is_fetching_audio:
                        self._fetch_pending_audio_async()
                else:
                    consecutive_net_errors += 1
                    switched, next_url = self.failover.record_failure(active_base)
                    if switched:
                        self.server_url = next_url
                        print(f'  [FAILOVER] Switching server endpoint: {active_base} -> {next_url}')
                    if consecutive_net_errors % 20 == 1:
                        detail = f' ({self.last_video_error})' if self.last_video_error else ''
                        print(f'  [NETWORK] Menunggu Server di {self.failover.current_url}{detail}...')

                self.outgoing_frame_queue.task_done()
        finally:
            if worker_session is not None:
                worker_session.close()

    def _delivered_fps(self) -> float:
        with self.network_stats_lock:
            times = list(self.delivered_frame_times)
        if len(times) < 2:
            return 0.0
        elapsed = times[-1] - times[0]
        return (len(times) - 1) / elapsed if elapsed > 0 else 0.0

    def _send_frame_http(self, jpeg_bytes: bytes, telemetry: dict, capture_stamp: float,
                         session=None, base_url: Optional[str] = None) -> Optional[dict]:
        if HAS_REQUESTS and session is not None:
            try:
                t_send_start = time.perf_counter()
                files = {'frame': ('camera.jpg', jpeg_bytes, 'image/jpeg')}
                data = {
                    'telemetry': json.dumps(telemetry),
                    'capture_stamp': str(capture_stamp),
                }
                endpoint = self.failover.endpoint('/api/robot/frame', base_url=base_url)
                resp = session.post(endpoint, files=files, data=data, timeout=(1.0, 1.5))
                rtt_ms = (time.perf_counter() - t_send_start) * 1000.0
                with self.telemetry_lock:
                    self.latest_telemetry['net_rtt_ms'] = round(rtt_ms, 1)
                if resp.status_code == 200:
                    self.last_video_error = ''
                    return resp.json()
                self.last_video_error = f'HTTP {resp.status_code}'
            except Exception as exc:
                self.last_video_error = str(exc)
                return None
        return None

    def _sync_reminders_from_server(self, session) -> bool:
        if not HAS_REQUESTS or session is None:
            return False
        try:
            status_url = self.failover.endpoint('/api/voice/status')
            resp = session.get(status_url, timeout=(1.0, 2.0))
            if resp.status_code == 200:
                payload = resp.json()
                reminders = payload.get('reminders')
                if isinstance(reminders, list):
                    count = self.offline_companion.sync_reminders(reminders)
                    print(f'  [OFFLINE SYNC] Synced {count} reminders to local Jetson cache.')
                    return True
        except Exception:
            pass
        return False

    def _enqueue_local_audio(self, wav_bytes: bytes):
        if not self.enable_voice or not wav_bytes:
            return
        try:
            self.audio_playback_queue.put_nowait({'wav_bytes': wav_bytes, 'local_offline': True})
        except queue.Full:
            pass

    def _watchdog_and_offline_loop(self):
        """10 Hz local safety watchdog, primary LAN probe, reminder sync & offline companion."""
        sync_session = requests.Session() if HAS_REQUESTS else None
        last_reminder_sync = 0.0
        last_sync_attempt = 0.0
        last_offline_check = 0.0
        try:
            while self.running:
                now_mono = time.monotonic()
                wd = self.safety.check_watchdog(now=now_mono)

                if wd['send_safe_stop']:
                    self._write_serial(SAFE_STOP_COMMAND)

                transition = wd['transition']
                if transition == 'link_lost':
                    print(f'  [WATCHDOG] Server link lost (>{self.safety.watchdog_timeout_sec:.1f}s) -> immediate SAFE STOP!')
                    if self.enable_blackbox:
                        clip_path = self.blackbox.dump_clip('server_disconnect', async_write=True)
                        if clip_path:
                            print(f'  [BLACKBOX] Saving pre-disconnect clip: {clip_path.name}')
                elif transition in ('offline_companion_entered', 'offline_startup'):
                    print('  [OFFLINE COMPANION] Server unreachable -> local reminder & safety mode ACTIVE.')
                    if self.enable_voice and transition == 'offline_companion_entered':
                        wav = self.offline_companion.resolve_audio_wav(
                            'connection_lost',
                            fallback_text='Koneksi ke server terputus. Robot berhenti aman dan pengingat lokal aktif.',
                        )
                        self._enqueue_local_audio(wav)

                if wd['server_online']:
                    # Sync reminders on startup/reconnect and every 60s (10s retry backoff on failure)
                    due_sync = (
                        self._reminder_sync_requested.is_set()
                        or (last_reminder_sync == 0.0 and (now_mono - last_sync_attempt >= 10.0))
                        or (last_reminder_sync > 0.0 and (now_mono - last_reminder_sync >= 60.0))
                    )
                    if due_sync and (now_mono - last_sync_attempt >= 5.0 or self._reminder_sync_requested.is_set()):
                        self._reminder_sync_requested.clear()
                        last_sync_attempt = now_mono
                        if self._sync_reminders_from_server(sync_session):
                            last_reminder_sync = now_mono

                    # If running on fallback (e.g. Tailscale), probe primary (LAN) periodically
                    probe_url = self.failover.should_probe_primary(now=now_mono)
                    if probe_url and sync_session is not None:
                        try:
                            resp = sync_session.get(
                                self.failover.endpoint('/api/voice/status', base_url=probe_url),
                                timeout=(0.8, 1.0),
                            )
                            if resp.status_code == 200:
                                self.failover.record_success(probe_url)
                                self.server_url = probe_url
                                print(f'  [FAILOVER] Primary LAN server recovered -> switching back to {probe_url}')
                        except Exception:
                            pass
                elif wd['offline_companion_active'] and (now_mono - last_offline_check >= 5.0):
                    last_offline_check = now_mono
                    due_items = self.offline_companion.check_due_reminders()
                    for item in due_items:
                        prompt, wav_bytes = self.offline_companion.build_reminder_audio(item)
                        print(f'  [OFFLINE REMINDER] Triggered: "{prompt}"')
                        self._enqueue_local_audio(wav_bytes)

                time.sleep(0.1)
        finally:
            if sync_session is not None:
                sync_session.close()

    def _fetch_pending_audio_async(self):
        if (not self.remote_voice_enabled or not HAS_REQUESTS
                or self.voice_session is None or self.is_fetching_audio):
            return
        self.is_fetching_audio = True

        def _fetcher():
            try:
                pending_url = self.failover.endpoint('/api/voice/pending_audio')
                resp = self.voice_session.get(pending_url, timeout=2.0)
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get('voice_enabled') is False:
                        self._set_remote_voice_enabled(False)
                    if (self.remote_voice_enabled and data.get('has_audio')
                            and data.get('audio_base64')):
                        audio_bytes = base64.b64decode(data['audio_base64'])
                        text = data.get('text', '')
                        reason = data.get('reason', '')
                        print(f'  [PROACTIVE VOICE] Playing {reason}: "{text}"')
                        self.audio_playback_queue.put(audio_bytes)
            except Exception:
                pass
            finally:
                self.is_fetching_audio = False

        threading.Thread(target=_fetcher, daemon=True).start()

    def run(self):
        serial_thread = threading.Thread(target=self._serial_reader_loop, daemon=True)
        serial_thread.start()

        cam_thread = threading.Thread(target=self._camera_worker_loop, daemon=True)
        cam_thread.start()

        # Dual-Worker Pipelined Streamers (Delivers 15+ FPS over network RTT)
        threading.Thread(target=self._network_sender_loop, daemon=True).start()
        threading.Thread(target=self._network_sender_loop, daemon=True).start()

        # Local Safety Watchdog + Offline Companion Thread
        threading.Thread(target=self._watchdog_and_offline_loop, daemon=True).start()

        if self.enable_voice:
            spk_thread = threading.Thread(target=self._speaker_worker_loop, daemon=True)
            spk_thread.start()

            mic_thread = threading.Thread(target=self._mic_vad_worker_loop, daemon=True)
            mic_thread.start()

        print('  [INIT] Waiting for camera initialization...')
        if not self.camera_ready.wait(timeout=25.0):
            print('  [ERROR] Camera initialization timeout.')
            self.running = False
            return

        print(f'  [STREAMING] Active at stable {self.target_fps:.1f} FPS. Sending to {self.frame_endpoint}...')
        frame_interval = 1.0 / self.target_fps
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]

        last_pacing_time = time.monotonic()
        fps_history = []
        last_fps_log_time = time.monotonic()

        try:
            while self.running:
                t_loop_start = time.monotonic()

                with self.frame_lock:
                    hw_jpeg = self.latest_jpeg_bytes
                    frame = None if hw_jpeg is not None else (
                        self.latest_frame.copy() if self.latest_frame is not None else None
                    )
                    capture_stamp = self.latest_frame_stamp

                if hw_jpeg is not None:
                    jpeg_bytes = hw_jpeg
                elif frame is not None:
                    success, buffer = cv2.imencode('.jpg', frame, encode_params)
                    if not success:
                        continue
                    jpeg_bytes = buffer.tobytes()
                else:
                    time.sleep(0.005)
                    continue

                if self.enable_blackbox:
                    self.blackbox.push(jpeg_bytes, capture_stamp)

                with self.telemetry_lock:
                    telem = dict(self.latest_telemetry)

                # Pipelined enqueue: discard old unsent frame if queue is full (0 latency guarantee)
                try:
                    self.outgoing_frame_queue.put_nowait((jpeg_bytes, telem, capture_stamp))
                except queue.Full:
                    try:
                        self.outgoing_frame_queue.get_nowait()
                        self.outgoing_frame_queue.task_done()
                    except queue.Empty:
                        pass
                    try:
                        self.outgoing_frame_queue.put_nowait((jpeg_bytes, telem, capture_stamp))
                    except queue.Full:
                        pass

                # Track FPS
                now_mono = time.monotonic()
                dt = now_mono - last_pacing_time
                last_pacing_time = now_mono
                if dt > 0:
                    fps_history.append(1.0 / dt)
                    if len(fps_history) > 30:
                        fps_history.pop(0)

                if now_mono - last_fps_log_time >= 2.0:
                    current_fps = sum(fps_history) / max(1, len(fps_history))
                    delivered_fps = self._delivered_fps()
                    link_tag = 'ONLINE' if self.safety.server_online else ('OFFLINE_COMPANION' if self.safety.offline_companion_active else 'CONNECTING')
                    enc_tag = 'HW' if self.using_hw_jpeg else 'CPU'
                    print(
                        f'  [STREAM] Cap:{current_fps:4.1f}({enc_tag}) | Deliv:{delivered_fps:4.1f} FPS | '
                        f'{link_tag}({self.failover.current_url}) | Arduino:{telem.get("state")} | '
                        f'Sonar:[{telem.get("us_left",0):.0f},{telem.get("us_center",0):.0f},{telem.get("us_right",0):.0f}]cm'
                    )
                    last_fps_log_time = now_mono

                elapsed = time.monotonic() - t_loop_start
                sleep_time = frame_interval - elapsed
                if sleep_time > 0.001:
                    time.sleep(sleep_time)
        except KeyboardInterrupt:
            print('\n  [SHUTDOWN] Exiting gracefully...')
        finally:
            self.running = False
            self._write_serial('<S,0,0.500,0>\n')
            with self.serial_lock:
                if self.serial_conn:
                    try:
                        self.serial_conn.close()
                    except Exception:
                        pass
            print('  [CLEANUP] Serial closed. Program terminated.')


def main():
    parser = argparse.ArgumentParser(description='Hafibot Low-Latency Edge Streamer & Offline Companion')
    parser.add_argument('--server', type=str, default='http://100.86.76.95:5000', help='Primary Laptop Server URL (prefer local LAN IP, e.g. http://192.168.1.10:5000)')
    parser.add_argument('--fallback-server', type=str, action='append', default=None, help='Optional fallback server URL(s) (e.g. Tailscale http://100.86.76.95:5000)')
    parser.add_argument('--serial', type=str, default='/dev/ttyUSB0', help='Arduino serial port (default: /dev/ttyUSB0)')
    parser.add_argument('--baud', type=int, default=115200, help='Serial baudrate (default: 115200)')
    parser.add_argument('--fps', type=float, default=15.0, help='Target streaming FPS (default: 15.0)')
    parser.add_argument('--quality', type=int, default=60, help='JPEG compression quality 30-95 (default: 60)')
    parser.add_argument('--resolution', type=str, default='640x480', help='Camera output resolution WxH, e.g. 640x480, 384x288, 1280x720 (default: 640x480)')
    parser.add_argument('--hw-jpeg', dest='enable_hw_jpeg', action='store_true', default=True, help='Use Jetson hardware nvjpegenc when available (default: enabled)')
    parser.add_argument('--no-hw-jpeg', dest='enable_hw_jpeg', action='store_false', help='Disable hardware nvjpegenc and force OpenCV CPU JPEG encode')
    parser.add_argument('--enable-voice', action='store_true', default=True, help='Enable USB mic capture & I2S speaker playback')
    parser.add_argument('--no-voice', dest='enable_voice', action='store_false', help='Disable voice subsystem')
    parser.add_argument('--mic-device', type=str, default=None, help='Microphone device name or index in sounddevice (default: auto-detect USB mic)')
    parser.add_argument('--speaker-device', type=str, default='default', help='ALSA speaker device (e.g. plughw:tegrasndt210ref,0 or default)')
    parser.add_argument('--speaker-volume', type=float, default=1.0, help='Speaker digital volume scale multiplier (e.g. 1.3 for +30%% volume)')
    parser.add_argument('--vad-mode', choices=['auto', 'silero', 'spectral', 'rms'], default='auto', help='Local speech gate mode (default: auto = Silero ONNX if present, else speech-band spectral)')
    parser.add_argument('--vad-model', type=str, default=None, help='Optional path to silero_vad.onnx model')
    parser.add_argument('--vad-threshold', type=float, default=0.015, help='Minimum speech RMS floor for VAD (default: 0.015)')
    parser.add_argument('--silence-timeout', type=float, default=0.8, help='VAD silence timeout in seconds (default: 0.8)')
    parser.add_argument('--watchdog-timeout', type=float, default=1.2, help='Seconds without server ack before immediate local SAFE STOP (default: 1.2)')
    parser.add_argument('--offline-grace', type=float, default=4.0, help='Seconds offline before activating offline companion mode (default: 4.0)')
    parser.add_argument('--oa-trigger-cm', type=float, default=25.0, help='Local sonar obstacle override threshold in cm (default: 25.0)')
    parser.add_argument('--cache-dir', type=str, default=None, help='Local directory for offline reminders, audio prompts, and black-box clips')
    parser.add_argument('--blackbox', dest='enable_blackbox', action='store_true', default=True, help='Enable 30s local black-box ring buffer (default: enabled)')
    parser.add_argument('--no-blackbox', dest='enable_blackbox', action='store_false', help='Disable local black-box ring buffer')
    parser.add_argument('--blackbox-seconds', type=float, default=30.0, help='Ring buffer duration in seconds (default: 30.0)')
    parser.add_argument('--blackbox-max-clips', type=int, default=20, help='Maximum black-box clips retained on disk (default: 20)')
    args = parser.parse_args()

    out_w, out_h = 640, 480
    if args.resolution and 'x' in args.resolution.lower():
        try:
            parts = args.resolution.lower().split('x')
            out_w, out_h = int(parts[0]), int(parts[1])
        except ValueError:
            pass

    agent = JetsonEdgeAgent(
        server_url=args.server,
        fallback_servers=args.fallback_server,
        capture_width=max(1280, out_w),
        capture_height=max(720, out_h),
        output_width=out_w,
        output_height=out_h,
        serial_port=args.serial,
        baudrate=args.baud,
        target_fps=args.fps,
        jpeg_quality=args.quality,
        enable_hw_jpeg=args.enable_hw_jpeg,
        enable_voice=args.enable_voice,
        mic_device=args.mic_device,
        speaker_device=args.speaker_device,
        speaker_volume=args.speaker_volume,
        vad_threshold=args.vad_threshold,
        vad_mode=args.vad_mode,
        vad_model=args.vad_model,
        silence_timeout=args.silence_timeout,
        watchdog_timeout=args.watchdog_timeout,
        offline_grace=args.offline_grace,
        oa_trigger_cm=args.oa_trigger_cm,
        cache_dir=args.cache_dir,
        enable_blackbox=args.enable_blackbox,
        blackbox_seconds=args.blackbox_seconds,
        blackbox_max_clips=args.blackbox_max_clips,
    )
    agent.run()


if __name__ == '__main__':
    main()
