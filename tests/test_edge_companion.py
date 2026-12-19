"""Unit tests for Jetson Nano edge resilience & offline companion modules."""

from datetime import datetime, timedelta
import io
import json
import math
from pathlib import Path
import sys
import time
import wave

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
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
    parse_iso_local,
    synthesize_chime_wav,
)


def _make_sine_chunk(freqs_hz, amp=0.20, sample_rate=16000, duration=0.1):
    n = int(round(sample_rate * duration))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    sig = np.zeros(n, dtype=np.float32)
    for f in freqs_hz:
        sig += np.sin(2.0 * math.pi * float(f) * t).astype(np.float32)
    sig = sig / max(1, len(freqs_hz))
    return (sig * float(amp)).astype(np.float32)


def _make_jpeg_frame(width=64, height=48, color=(40, 120, 200)):
    img = np.full((height, width, 3), color, dtype=np.uint8)
    ok, buf = cv2.imencode('.jpg', img)
    assert ok
    return buf.tobytes()


class TestServerEndpointFailover:
    def test_rotates_to_fallback_and_recovers_primary(self):
        fo = ServerEndpointFailover(
            primary_url='http://192.168.1.10:5000/',
            fallback_urls=['http://100.86.76.95:5000'],
            switch_after_failures=3,
            primary_retry_interval_sec=30.0,
        )
        assert fo.current_url == 'http://192.168.1.10:5000'
        assert fo.is_on_primary

        assert fo.record_failure('http://192.168.1.10:5000')[0] is False
        assert fo.record_failure('http://192.168.1.10:5000')[0] is False
        switched, new_url = fo.record_failure('http://192.168.1.10:5000')
        assert switched is True
        assert new_url == 'http://100.86.76.95:5000'
        assert not fo.is_on_primary

        # Primary probe allowed after interval
        assert fo.should_probe_primary(now=100.0) == 'http://192.168.1.10:5000'
        assert fo.should_probe_primary(now=110.0) is None
        assert fo.should_probe_primary(now=131.0) == 'http://192.168.1.10:5000'

        # Primary succeeds -> switches back cleanly
        changed = fo.record_success('http://192.168.1.10:5000')
        assert changed is True
        assert fo.current_url == 'http://192.168.1.10:5000'
        assert fo.is_on_primary


class TestSonarAndSafetySupervisor:
    def test_sonar_median_rejects_single_glitch_and_keeps_real_obstacle(self):
        sf = SonarMedianFilter(window_size=3, max_valid_cm=400.0)
        sf.update(120.0, 150.0, 140.0)
        sf.update(125.0, 12.0, 145.0)  # single glitch on center
        res = sf.update(122.0, 148.0, 142.0)
        assert res['us_center'] == 148.0
        assert sf.min_valid_distance_cm() == 122.0

        # Two consecutive real obstacle readings -> median drops below 25 cm
        sf.update(120.0, 18.0, 140.0)
        res = sf.update(120.0, 17.0, 140.0)
        assert res['us_center'] == 18.0
        assert sf.min_valid_distance_cm() == 18.0

    def test_sonar_ignores_invalid_values(self):
        sf = SonarMedianFilter(window_size=3)
        res = sf.update(0.0, -5.0, float('nan'))
        assert res == {'us_left': 0.0, 'us_center': 0.0, 'us_right': 0.0}
        assert sf.min_valid_distance_cm() == 999.0

    def test_watchdog_fast_safe_stop_and_offline_transition(self):
        sup = EdgeSafetySupervisor(
            watchdog_timeout_sec=1.2,
            offline_grace_sec=4.0,
            safe_stop_repeat_sec=0.5,
            oa_trigger_cm=25.0,
        )
        assert sup.mark_server_ok(now=10.0) == 'connected'
        wd = sup.check_watchdog(now=11.0)
        assert wd['server_online'] is True
        assert wd['send_safe_stop'] is False

        # Link lost at 11.3s (>1.2s without ack) -> immediate SAFE STOP
        wd = sup.check_watchdog(now=11.3)
        assert wd['server_online'] is False
        assert wd['send_safe_stop'] is True
        assert wd['transition'] == 'link_lost'
        assert wd['offline_companion_active'] is False

        # Repeat safe stop every 0.5s
        assert sup.check_watchdog(now=11.5)['send_safe_stop'] is False
        assert sup.check_watchdog(now=11.9)['send_safe_stop'] is True

        # Offline companion activates after offline_grace_sec (4.0s since 11.3s)
        wd = sup.check_watchdog(now=15.5)
        assert wd['offline_companion_active'] is True
        assert wd['transition'] == 'offline_companion_entered'

        # Server returns -> reconnected transition
        assert sup.mark_server_ok(now=16.0) == 'reconnected'
        assert sup.offline_companion_active is False

    def test_local_obstacle_guard_only_overrides_active_follow(self):
        sup = EdgeSafetySupervisor(oa_trigger_cm=25.0)
        cmd, overridden = sup.guard_motor_command('<F,220,0.500,1>\n', min_sonar_cm=19.0)
        assert overridden is True
        assert cmd == SAFE_STOP_COMMAND

        cmd, overridden = sup.guard_motor_command('<F,220,0.500,1>\n', min_sonar_cm=80.0)
        assert overridden is False
        assert cmd == '<F,220,0.500,1>\n'

        # Never override ESTOP / RESET / STOP
        for control_cmd in ('<E,0,0.500,0>\n', '<R,0,0.500,0>\n', '<S,0,0.500,0>\n'):
            cmd, overridden = sup.guard_motor_command(control_cmd, min_sonar_cm=10.0)
            assert overridden is False
            assert cmd == control_cmd


class TestSpeechGateVAD:
    def test_spectral_vad_rejects_motor_rumble_and_high_hiss(self):
        vad = EdgeSpeechVAD(mode='spectral', min_rms=0.015)
        # Loud 100 Hz mecanum motor rumble
        rumble = _make_sine_chunk([80.0, 120.0], amp=0.25, sample_rate=16000)
        res_rumble = vad.evaluate_chunk(rumble, sample_rate=16000)
        assert res_rumble['is_speech'] is False
        assert res_rumble['band_ratio'] < 0.2

        # Loud 6000 Hz high-frequency hiss
        hiss = _make_sine_chunk([5500.0, 6500.0], amp=0.25, sample_rate=16000)
        res_hiss = vad.evaluate_chunk(hiss, sample_rate=16000)
        assert res_hiss['is_speech'] is False

    @pytest.mark.parametrize('sample_rate', [16000, 48000])
    def test_spectral_vad_accepts_voice_band_and_segments_with_preroll(self, sample_rate):
        vad = EdgeSpeechVAD(mode='spectral', min_rms=0.015)
        seg = SpeechSegmenter(
            vad=vad,
            chunk_duration_sec=0.1,
            pre_roll_chunks=3,
            confirm_chunks=2,
            silence_timeout_sec=0.3,
            min_speech_sec=0.4,
        )
        quiet = np.zeros(int(sample_rate * 0.1), dtype=np.float32)
        voice = _make_sine_chunk([450.0, 900.0, 1450.0], amp=0.20, sample_rate=sample_rate)

        # Single transient voice chunk must NOT start recording
        seg.feed(quiet, sample_rate)
        seg.feed(voice, sample_rate)
        assert seg.recording is False
        seg.feed(quiet, sample_rate)
        assert seg.recording is False

        # Continuous utterance (5 chunks = 0.5s) + 3 silence chunks -> emits audio with pre-roll
        seg.feed(quiet, sample_rate)
        captured = None
        for _ in range(5):
            out, _ = seg.feed(voice, sample_rate)
            assert out is None
        assert seg.recording is True

        for _ in range(3):
            out, _ = seg.feed(quiet, sample_rate)
            if out is not None:
                captured = out
        assert captured is not None
        # Should include pre-roll + speech + trailing silence (>0.8s)
        assert float(captured.size) / float(sample_rate) >= 0.8


class TestOfflineCompanionCache:
    def test_iso_parser_handles_repo_reminder_formats(self):
        assert parse_iso_local('2026-12-04T04:45:00') == datetime(2026, 12, 4, 4, 45, 0)
        assert parse_iso_local('2026-08-28T17:09:35.518022') == datetime(2026, 8, 28, 17, 9, 35, 518022)
        assert parse_iso_local('2026-09-02T16:00:00+07:00') == datetime(2026, 9, 2, 16, 0, 0)
        assert parse_iso_local('invalid') is None

    def test_sync_persistence_and_offline_due_firing(self, tmp_path):
        cache = OfflineCompanionCache(cache_dir=str(tmp_path), due_window_sec=300.0)
        sample_reminders = [
            {
                'uuid': 'prayer-subuh',
                'task': 'Waktu Solat Subuh',
                'startdate': '2026-12-01T04:45:00',
                'repeat_type': 1,
                'called_upon': False,
                'is_prayer': True,
            },
            {
                'uuid': 'med-1',
                'task': 'Minum obat hipertensi',
                'startdate': '2026-12-07T14:30:00+07:00',
                'repeat_type': None,
                'called_upon': False,
                'is_prayer': False,
            },
        ]
        assert cache.sync_reminders(sample_reminders) == 2

        # Reload from disk to verify persistence across reboot
        reloaded = OfflineCompanionCache(cache_dir=str(tmp_path), due_window_sec=300.0)
        assert len(reloaded.reminders) == 2

        # Prayer fires at 04:46 on any later date, only once that day
        due = reloaded.check_due_reminders(now=datetime(2026, 12, 7, 4, 46, 0))
        assert [d['uuid'] for d in due] == ['prayer-subuh']
        assert reloaded.check_due_reminders(now=datetime(2026, 12, 7, 4, 47, 0)) == []

        # Prayer fires again next day
        due_next = reloaded.check_due_reminders(now=datetime(2026, 12, 8, 4, 45, 30))
        assert [d['uuid'] for d in due_next] == ['prayer-subuh']

        # One-shot medicine fires once and persists called_upon=True
        due_med = reloaded.check_due_reminders(now=datetime(2026, 12, 7, 14, 31, 0))
        assert [d['uuid'] for d in due_med] == ['med-1']
        assert reloaded.check_due_reminders(now=datetime(2026, 12, 7, 14, 32, 0)) == []

        persisted = json.loads((tmp_path / 'offline_reminders.json').read_text(encoding='utf-8'))
        med_saved = [r for r in persisted if r['uuid'] == 'med-1'][0]
        assert med_saved['called_upon'] is True

    def test_audio_resolver_uses_cached_wav_or_valid_chime(self, tmp_path):
        cache = OfflineCompanionCache(cache_dir=str(tmp_path))
        chime_bytes = cache.resolve_audio_wav('connection_lost')
        with wave.open(io.BytesIO(chime_bytes), 'rb') as wf:
            assert wf.getnchannels() == 1
            assert wf.getframerate() == 16000
            assert wf.getnframes() > 1000

        # Custom pre-cached WAV takes priority
        cache.audio_dir.mkdir(parents=True, exist_ok=True)
        custom_wav = synthesize_chime_wav([880.0], note_duration_sec=0.05)
        (cache.audio_dir / 'connection_lost.wav').write_bytes(custom_wav)
        assert cache.resolve_audio_wav('connection_lost') == custom_wav


class TestBlackBoxRingBuffer:
    def test_ring_buffer_dumps_avi_respects_cooldown_and_rotates_quota(self, tmp_path):
        bb = BlackBoxRingBuffer(
            output_dir=str(tmp_path),
            max_seconds=1.0,
            target_fps=10.0,
            max_clips=2,
            cooldown_sec=10.0,
        )
        jpg = _make_jpeg_frame()
        for i in range(15):  # exceeds max_frames=10
            bb.push(jpg, timestamp=1000.0 + i * 0.1)
        assert len(bb) == 10

        clip1 = bb.dump_clip('fall_detected', now_monotonic=100.0, async_write=False)
        assert clip1 is not None and clip1.is_file()
        meta1 = json.loads(clip1.with_suffix('.json').read_text(encoding='utf-8'))
        assert meta1['frames'] == 10
        assert meta1['reason'] == 'fall_detected'

        # Cooldown suppresses immediate duplicate for same reason
        assert bb.dump_clip('fall_detected', now_monotonic=105.0, async_write=False) is None

        # Different reason succeeds immediately
        time.sleep(0.02)
        clip2 = bb.dump_clip('server_disconnect', now_monotonic=105.0, async_write=False)
        assert clip2 is not None and clip2.is_file()

        # Third clip triggers quota rotation (max_clips=2 -> oldest clip1 deleted)
        time.sleep(0.02)
        clip3 = bb.dump_clip('fall_detected', now_monotonic=120.0, async_write=False)
        assert clip3 is not None and clip3.is_file()
        remaining = [p for p in tmp_path.iterdir() if p.suffix in ('.avi', '.mjpeg')]
        assert len(remaining) == 2
        assert not clip1.exists()
        assert not clip1.with_suffix('.json').exists()


class TestJetsonEdgeAgentIntegration:
    def test_agent_instantiation_with_failover_and_offline_companion(self, tmp_path):
        from scripts.jetson_edge_agent import JetsonEdgeAgent

        agent = JetsonEdgeAgent(
            server_url='http://192.168.1.50:5000',
            fallback_servers=['http://100.86.76.95:5000'],
            enable_voice=True,
            vad_mode='auto',
            cache_dir=str(tmp_path),
            blackbox_seconds=10.0,
        )
        assert agent.failover.urls == [
            'http://192.168.1.50:5000',
            'http://100.86.76.95:5000',
        ]
        assert agent.vad.active_mode in ('spectral', 'silero')
        assert agent.safety.watchdog_timeout_sec == 1.2
        assert agent.enable_blackbox is True
        assert 'nvjpegenc' in agent._build_hw_jpeg_pipeline()
