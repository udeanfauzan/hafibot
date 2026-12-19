# Hafibot Project Context & Technical History Handover

This document serves as a comprehensive, structured briefing designed for both human review and immediate ingestion by an AI coding assistant in future sessions.

---

## 1. Project Overview & System Identity
- **System Name**: Hafibot (Smart Elderly-Care Mobile Companion Robot).
- **Hardware Stack**:
  - Edge Computing: NVIDIA Jetson Nano Developer Kit (4GB, Tegra X1).
  - Low-level Controller: Arduino Mega 2560 Pro Mini (DC motors with optical encoders + 3x HC-SR04 ultrasonic sensors).
  - Vision: CSI Camera (IMX219 sensor, 160 deg Wide-Angle FOV).
  - Audio: MAX98357A I2S 3W D-Class amplifier + speaker + USB microphone.
  - Host AI Server: Laptop / Workstation with NVIDIA GPU (CUDA acceleration).
- **Active Clean Workspace**: `D:\Tugas Akhir\hafibot`
- **Legacy Workspace (Reference)**: `D:\Tugas Akhir\Fall Detection 1D CNN-LSTM`
- **GitHub Remote**: `https://github.com/udeanfauzan/hafibot.git` (branch: `main`).

---

## 2. Distributed Architecture (Crucial Paradigm Shift)

### Why Edge Inference Was Replaced by Distributed AI Server:
- **Jetson Nano Limitations**: The Jetson Nano (4GB) could not sustainably run concurrent MediaPipe/YOLO-Pose inference, 1D CNN-LSTM evaluation, Flask streaming, ROS nodes, and Voice Chatbot without hitting nvarguscamerasrc timeouts, GPU memory exhaustion, or significant video feed latency.
- **Distributed Solution**:
  - **Edge Robot (Jetson Nano + Arduino Mega)**:
    - Lightweight edge agent (`scripts/jetson_edge_agent.py`) captures CSI camera frames (640x480 @ 15 FPS JPEG) and streams them over LAN/Tailscale to the laptop server.
    - Relays serial commands `<M,speed,steer,flag>` to the Arduino motor controller.
    - Manages local speaker alert playback (`--enable-voice --speaker-device default`).
  - **Host AI Server (Laptop GPU)**:
    - Runs `src/server_app.py` on port 5000.
    - Performs pose estimation (YOLO11m-pose), 1D CNN-BiLSTM fall inference, geometric posture verification, adaptive PID human following calculations, voice chatbot service, and Web Push notifications.

---

## 3. Fall Detection Pipeline & Key Algorithmic Solutions

### 3.1 Neural Network Model
- **Input**: 30-frame temporal window (2.0 seconds at 15 FPS) of normalized 2D skeleton keypoints.
- **Model Architecture**: 1D Convolutional feature extractor + Bidirectional LSTM temporal dynamics + Self-Attention mechanism.
- **Active Weights**: `models/best_model.pt` with `models/scaler_params.npz`.

### 3.2 Evolution of Pose Estimators:
1. **MediaPipe Pose 0.8.5**: Initial setup; CPU bound on Windows and struggled with inverted/lying postures.
2. **YOLOv8n-pose**: Lightweight edge test, but showed jitter and false negatives during backward falls.
3. **YOLO11m-pose (`models/yolo11m-pose.pt`)**: Current active detector on GPU server. This configuration does not guarantee continuous pose visibility; the October re-extraction found 635 missing-pose frames out of 29,588.

### 3.3 Critical Problem 1: False Alarms When Leaving Camera Frame
- **Problem**: When a person stepped out of view, the inference buffer filled with zero/noisy values, causing fall probability to spike to 99% upon detecting any returning pose.
- **Solution**: Pose-loss handling logic in `src/inference.py`:
  - Does not evaluate the model when no pose is visible.
  - Forces displayed fall confidence to 0% during missing frames.
  - Requires 3 consecutive detected frames (~0.2s) before confirming state transitions upon re-entry.

### 3.4 Critical Problem 2: False Alarms on Sitting & Bending
- **Problem**: Walking away from the robot caused visual scale shrinkage and the low camera angle (21 cm off ground) triggered false positives even while sitting still.
- **Solution**: **Geometric Posture Gating** (`src/posture.py`):
  - Evaluates torso inclination angle relative to vertical axis using shoulder and hip keypoints.
  - Current code blocks a positive model prediction when posture is classified as upright or the hip trajectory is rising; it does not require a separate positive lying confirmation in every case.
  - Upright gating reduces false alarms but can also suppress true falls. The October replay still found an ADL false alarm with the active model, so do not treat this as a false-alarm-free guarantee.

---

## 4. Autonomous Human Following & Motor Control

### 4.1 Visual Distance Estimation via Shoulder Width
- Distance is estimated using pixel span between left and right shoulders (`kpt 5` & `kpt 6`):
  - $\text{Distance} = \frac{f \times W_{\text{real}}}{W_{\text{pixel}}}$
- Includes a calibration tool (`scripts/calibrate_shoulder_distance.py`) and Web Dashboard recalibration slider (`data/monitoring/shoulder_calibration.json`) to adjust for differing shoulder widths.

### 4.2 Smooth PID Steering Controller (`src/human_following.py`)
- **Problem**: Robot abruptly jerked and overshot the target when turning, causing target loss.
- **Solution**:
  - Applied PID controller with damping on lateral offset.
  - Angular rate slew-limiting for smooth steering transitions.
  - Target distance deadband set to 100-180 cm.
  - Safety override: Sonar obstacle detection (< 25 cm) halts robot forward drive.

---

## 5. Dataset Lifecycle & Training History

1. **Initial Raw Dataset (`data/raw/`)**: 191 videos recorded at 26 cm camera height.
2. **Timing-Repaired Realtime July Dataset (`data/dataset new july realtime/`)**: 81 videos. Fixed a 2x slow-motion recording artifact down to authentic 15 FPS real-time motion (`scripts/repair_slow_motion_dataset.py`).
3. **Robot Perspective 21 cm Dataset (`data/new dataset 20 aug/`)**: 60 videos recorded at exactly 21 cm ground height (matching real robot chassis) across 3 subjects.
4. **Extracted Features**: Pre-extracted YOLO features ready for rapid training (`data/processed_yolo*/`).

---

## 6. Directory Layout of Clean Repo (`D:\Tugas Akhir\hafibot`)

```text
hafibot/
|-- arduino/hafibot_motor_controller/    # Arduino Mega firmware (PWM, Sonar, Protocol)
|-- data/                                # Video datasets, YOLO features, annotations
|-- env_falldetect/                      # Virtual environment junction
|-- img/                                 # UI web icons and branding
|-- models/                              # Trained weights (1D CNN-LSTM, YOLO11m, Whisper)
|-- results/                             # Evaluation charts, confusion matrices, demo JSONs
|-- robotchatbot/                        # Voice chatbot engine & models (DistilBERT + Qwen)
|-- scripts/                             # Utility & edge scripts (jetson_edge_agent.py, etc.)
|-- src/                                 # Main backend codebase (server_app, inference, etc.)
|-- start_server.bat                     # Windows 1-click server runner
|-- requirements.txt                     # Dependencies list
|-- pytest.ini                           # Test suite configuration
|-- README.md                            # Comprehensive documentation
`-- PROJECT_HISTORY.md                   # This handover brief
```

---

## 7. Operational Instructions for Future Sessions

- **Starting AI Server (Laptop)**:
  ```cmd
  cd "D:\Tugas Akhir\hafibot"
  start_server.bat
  ```
  Web UI: `http://localhost:5000` (User: `caregiver`, Pass: `hafibot123`).
- **Starting Edge Robot (Jetson Nano)**:
  ```bash
  python3 scripts/jetson_edge_agent.py --server http://<LAPTOP_IP>:5000 --enable-voice --speaker-device default
  ```
- **Running Verification Tests**:
  ```powershell
  cd "D:\Tugas Akhir\hafibot"
  .\env_falldetect\Scripts\activate
  pytest tests/test_posture.py tests/test_model_architecture.py tests/test_fall_alarm.py tests/test_feature_pipeline.py
  ```

---

## 8. YOLO11m-Compatible Retraining Experiment (2026-10-10)

### Verified mismatch and implementation
- The active fall checkpoint's three extraction manifests identify **YOLOv8n-pose**, while the live server uses **YOLO11m-pose**. This retrains the **CNN-BiLSTM fall classifier**, not YOLO's pretrained pose weights.
- Offline extraction and live inference now share the configured YOLO11m weights, confidence 0.35, 640 input-size setting, selected 13 joints, target tracking, and anatomical rejection policy. Default deployment no longer silently falls back to a different pose model.
- New cache: `data/processed_yolo11m/{old,new_july,new_aug}/`. Old YOLOv8 caches remain untouched. Cache provenance binds weight/policy/source/array hashes; interrupted extraction is resumable, with atomic manifests and retries for transient Windows file locks.
- All **332 videos / 29,588 frames** were re-extracted and verified; 635 frames have no accepted pose. Counts: old 112 ADL + 79 Fall, July 53 ADL + 28 Fall, August 39 ADL + 21 Fall.
- Kept `legacy_v1` features/augmentation, 30-frame windows, 130 engineered features, CNN-BiLSTM architecture, seed 42, and video-stratified split. Video groups: 232 train / 50 validation / 50 test; eligible windows: 2,968 / 618 / 624. This is **not subject-disjoint** evaluation; August subject metadata remains incomplete.

### Training artifacts and evaluation
- Candidate: `models/candidates/yolo11m/best_model.pt`; paired scaler: `models/candidates/yolo11m/scaler_params.npz`. These are local, ignored binary artifacts, not included in Git.
- Training used the GTX 1650, ran 35 epochs, and stopped after 25 epochs without validation-loss improvement. Best epoch 10: validation loss ~0.1682, validation window accuracy 94.82%; final test argmax window accuracy 96.79% (not deployment-threshold or full-runtime accuracy).
- Threshold 0.93 was chosen on **validation classifier video maxima only**, before test evaluation. It is not a recommended deployment threshold based on this experiment.
- Compared both checkpoints on the same YOLO11m inputs and the same held-out 31 ADL + 19 Fall videos. Runtime replay uses actual `FallDetector` posture gates, pose-loss/reacquisition logic and latches, with synthetic 15 FPS source time. A detected Fall must overlap the annotated Fall interval.

| Checkpoint / threshold | Offline classifier video-max confusion [[TN,FP],[FN,TP]] | Runtime interval-replay confusion |
|---|---|---|
| Active baseline / 0.90 | [[27,4],[0,19]] | [[30,1],[1,18]] |
| YOLO11m candidate / 0.90 | [[30,1],[0,19]] | [[31,0],[2,17]] |
| YOLO11m candidate / validation 0.93 | [[30,1],[0,19]] | [[31,0],[4,15]] |

- At 0.90, the candidate removes the one runtime ADL false alarm but misses one additional Fall: **89.5% recall versus baseline 94.7%**. Do not promote it solely because offline video-max accuracy is 98%.
- At 0.93, two of the four interval misses produce alerts later in the clip, after the annotated interval. Report these as late alerts, not as clips with no alert at all.
- Diagnostic at 0.90: `old:Fall_ke_depan_9` has seven raw positive frames (33–39, max probability ~0.9919), all posture-gated, followed by substantial pose loss. `old:Fall_ke_belakang_3` has runtime maximum ~0.8999536, one missing pose at frame 47 and re-prime at 48. Do **not** tune the threshold on these test clips.
- Candidate tensors, embedded/external scaler pairing, finite history and disjoint video IDs were verified. Active checkpoint and scaler SHA-256 remain unchanged.
- **Candidate NOT activated.** Active fall weights remain `models/best_model.pt`, with threshold 0.90. Next work should calibrate/validate the full runtime state machine, audit pose-loss buffer resets and posture geometry, then test continuous ADL and controlled robot trials.

### Reproduction and caveats
- Run extraction/training as documented in README, then `python scripts/compare_pose_retraining.py`.
- Tracked summary: `results/yolo11m_retraining_comparison.json`. Detailed JSON, logs, history, plots and missed-Fall diagnostics: `results/logs/yolo11m_retrain/`.
- Full regression suite: **101 passed** (three existing dependency/fixture deprecation warnings). On this Windows environment use a fresh workspace-local pytest `--basetemp` and `-p no:cacheprovider` if the default temp directory denies access.
- Training completed its final evaluation and saved history, but the process then exited abnormally (`0xc0000409`, Windows event identified `ucrtbase.dll`). The root cause is unconfirmed. Subsequent independent checkpoint validation, calibration and all six comparison subprocesses exited normally; do not describe the training process itself as a clean exit.
- This is one training seed and a small correlated video-level holdout, not a significance test or field-reliability estimate. Replay excludes camera/network latency, unseen-person/room generalization, long-duration false alarms, and the external caregiver notification/motor-delivery chain.

---

## 9. Opt-in Runtime Candidates and Full-State Validation Calibration (2026-10-10)

### Scope and isolation
- User approved posture/temporal corrections, bounded short-gap history retention, and validation-only full-runtime calibration. Do not interpret this as permission to promise 100% field recall or activate a new model automatically.
- Active checkpoint/scaler and server default remain the legacy detector at 0.90. `src/inference.py` only adds an overridable geometry hook and optional `frame_size`; legacy decisions remain reproducible. Shared `src/yolo_detector.py` was not modified, preserving extraction provenance.
- New `src/runtime_candidate.py` contains frozen profiles: `geometry_v2`, `gap_v2`, `temporal_v2`. The original `legacy_v1` remains a control. No further NN training or feature dimension change was needed: brief gaps retain the raw zero rows already present in training rather than invented/interpolated keypoints.
- `geometry_v2` measures equal-scale image-plane pixel geometry and honors the configured angle, aspect and signed torso-height thresholds. Arrays/live objects use the same confidence cutoff; missing shoulder/hip anchors or degenerate geometry are unknown, not upright evidence. This does not calibrate physical 3D angles or fix fisheye/perspective/capture resizing.
- `gap_v2` retains compatible gaps up to 3 frames and 0.30 s, with sufficiently visible previous/current hips and bounded center displacement. Long/incompatible gaps, >0.50 s stream interruption, resolution changes or explicit `target_changed` discard motion evidence and rewarm actual frames, not 30 copies of the returning pose. Fast continuous downward motion alone is no longer a target-switch reset. Confirmed fall holds survive visual discontinuities; explicit new identity resets the detector latch.
- `temporal_v2` adds three consecutive raw positive observations, five-frame low-score upright recovery, and a timestamped nose + both-hip descending/rising gate. Reliable motion anchors are required to override upright; motion alone cannot create a Fall. Votes precede geometric veto, so previous positive scores during a transition can confirm on the first gate-permitted frame. Missing poses reset votes and never invoke the model or begin new alerts; pose reacquisition still requires three observations.
- Hip compatibility is not identity tracking. The candidate API accepts explicit `target_changed`, but current live YOLO does not supply a reliable person-ID signal to the server. Limit initial supervised trials to one person. Camera ego-motion can confound the temporal gate.

### Calibration and frozen results
- `scripts/calibrate_runtime.py` replays the full state machine for all four predefined profiles and thresholds 0.50 through 0.99 on **validation only**, using the checkpoint-bound 50-video manifest. Only identical hashed neural inputs/predictions are memoized; gate/vote/recovery/latch decisions are rerun at every point. Tests verify cache/direct replay equivalence and fail on input mismatch.
- Predeclared objective: maximum **fresh alert-onset recall inside the original Fall annotation**, then minimum false ADL videos/episodes, minimum premature episodes, minimum median onset delay, highest threshold, simpler profile. A false alert latched from before a Fall is not credited as a true onset; late alerts remain separate. No interval stretching and no test-based parameter selection.
- Frozen local audit: `results/logs/runtime_v2/calibration.json`. Exclusive creation prevents overwriting selections; checkpoint, pose policy, feature/source hashes, code hashes, annotations and validation manifest are recorded. Model-forward calls per profile: 2,916 legacy/geometry and 2,863 gap/temporal, reused safely for the 50 threshold points.

| YOLO11m candidate profile | Validation-selected threshold | Fresh-onset interval confusion [[TN,FP],[FN,TP]] | Median onset delay |
|---|---:|---|---:|
| legacy_v1 | 0.86 | [[30,1],[1,18]] | 1.10 s |
| geometry_v2 | 0.78 | [[30,1],[1,18]] | 0.90 s |
| gap_v2 | 0.78 | [[29,2],[1,18]] | 0.90 s |
| **temporal_v2** | **0.72** | **[[30,1],[1,18]]** | **0.70 s** |

- Global selection was `temporal_v2` / 0.72, with 18/19 validation Fall onsets and 1/31 false ADL video. The missed validation clip `old:Fall_ke_depan_8` has 59/76 missing accepted poses and zero neural evaluations in this replay; a score threshold cannot repair absent visual evidence. The false ADL was controlled lying (`old:ADL_Berbaring_controlled_2`). ADL validation exposure is only 193 seconds; false-alert/hour values are explicitly a short-clip proxy, not continuous monitoring estimates.

### Regression after freezing selection
- `scripts/compare_runtime_candidates.py` verifies calibration integrity before/after evaluation, uses identical regression video IDs for all scenarios, rejects overlap with validation, and checks active artifact hashes. The first orchestration attempt exposed a relative/absolute report-path bug after baseline evaluation; it was fixed in the comparison script without changing runtime code or validation selection. The complete comparison then exited successfully.
- Tracked summary: `results/runtime_v2_comparison.json`. Detailed six replay reports and logs: `results/logs/runtime_v2/` (ignored). All table entries use fresh alert onsets inside the same annotations; no pre-fall onsets occurred.

| Classifier/runtime | Threshold | Interval Fall onsets | False ADL videos | Median delay |
|---|---:|---:|---:|---:|
| Active original / legacy | 0.90 | 18/19 | 1/31 | 1.17 s |
| YOLO11m candidate / legacy | 0.90 | 17/19 | 0/31 | 1.07 s |
| YOLO11m candidate / geometry | 0.90 | 18/19 | 1/31 | 0.73 s |
| YOLO11m candidate / gap | 0.90 | 18/19 | 1/31 | 0.73 s |
| YOLO11m candidate / temporal | 0.90 | 18/19 | 0/31 | 0.80 s |
| **YOLO11m candidate / validation-selected temporal** | **0.72** | **19/19** | **1/31** | **0.73 s** |

- Gap/temporal at 0.90 each have one late-only alert (still an interval miss). Selected 0.72 has no late-only or premature episodes. **Do not claim 100% real-world recall:** these 19 falls were already inspected to diagnose prior runtime failures; this is a regression set, not a pristine unseen final test. Validation itself is still 18/19. All thresholds/settings remained unchanged after regression results were seen.
- Relative to the YOLO11m legacy candidate, the selected runtime gains two detected falls while adding one false ADL clip. Compared with the original active baseline it gains one fall with the same one false ADL clip. Small correlated video-disjoint samples do not establish significance or unseen-person/scene performance.

### Controlled access and verification
- Server opt-in only: set `HAFIBOT_FALL_RUNTIME_CALIBRATION` to the frozen audit path and restart. `src/runtime_loader.py` refuses changed code/settings, checkpoint or pose-extraction signature. With the variable unset, it constructs the original `FallDetector` and original threshold. `.env.example` only contains a commented example; no active configuration was changed.
- Server passes the actual decoded frame dimensions. Replay uses source time at 15 FPS; live network timing/frame loss and mobile-camera ego-motion are not simulated. External motor ESTOP latching, caregiver push delivery, capture-to-alert latency and multi-person tracking remain outside detector replay.
- Both active artifact hashes remained exactly those in section 8. Candidate scalers are embedded in their checkpoint and were independently verified. Existing unrelated `data/monitoring/reminders.json` edits were retained byte-for-byte: legacy chatbot integration tests advanced prayer dates, and the exact pre-test state/hash was restored rather than replacing user changes with Git's version.
- Full suite: **136 passed**, three existing deprecation warnings; syntax compilation and `git diff --check` passed. Calibration and complete comparison processes exited normally. Changes from this runtime task have **not been committed or pushed**.
- Next required evidence before promotion: fresh subject/room-disjoint recordings; difficult intentional lying/sitting/bending hard negatives; pose-visibility/low-angle occlusion audit; long continuous ADL stationary and moving-robot trials; real capture/network alert latency and full notification/ESTOP delivery. Keep any future model/profile tuning separated from the new final holdout.

---

## 10. Summary of Progress, Runtime Evaluation, and Next Steps (October 2026)

### Key Accomplishments & State of the Project
1. **Retrained YOLO11m-Compatible 1D CNN-BiLSTM Candidate**:
   - Re-extracted all 332 dataset videos (29,588 frames) with YOLO11m-pose to eliminate the mismatch between training (formerly YOLOv8n) and deployment (YOLO11m-pose).
   - Provenance tracking with SHA-256 caching verified under `data/processed_yolo11m/`.
   - Candidate model trained and evaluated; checkpoint stored at `models/candidates/yolo11m/best_model.pt`.

2. **Runtime Candidate Enhancements (`src/runtime_candidate.py`)**:
   - **`geometry_v2`**: Pixel-aspect-ratio corrected torso inclination angles and bounding box ratios using actual frame pixel dimensions.
   - **`gap_v2`**: Bounded gap history preservation (<= 3 frames / 0.30 s) with reliable hip anchors, preventing artificial velocity spikes upon target re-entry without hallucinating keypoints.
   - **`temporal_v2`**: Multi-frame temporal voting (3 consecutive positive frames), vertical downward motion gating (head + hip descending), and 5-frame stable upright recovery.

3. **Validation Calibration & Regression Replay Results**:
   - Swept thresholds from 0.50 to 0.99 across all profiles using held-out validation only.
   - Selected operating point: **`temporal_v2` at threshold 0.72** (18/19 validation falls detected, 1/31 false ADL video, 0.70 s median delay).
   - On the 50 regression clips, `temporal_v2` detected **19/19 fall onsets** with 1/31 false ADL clips (median delay 0.73 s), compared to the active baseline legacy at 0.90 (18/19 falls, 1/31 false ADL, 1.17 s median delay).

4. **Safety & Deployment Status**:
   - **The candidate model remains inactive by default.** The active production model is `models/best_model.pt` with legacy runtime and 0.90 threshold.
   - Added an opt-in switch via the `HAFIBOT_FALL_RUNTIME_CALIBRATION` environment variable through `src/runtime_loader.py` for safe, supervised evaluation.
   - Full test suite verified with 136 passing tests.

5. **Motor Dynamics & Human Following Enhancements**:
   - Diagnosed 4WD 1.7 kg skid-steer static friction and L298N forward voltage drop (~2-3V) causing motor stalls.
   - Defined breakaway kick-start pulse (PWM 255 for 100 ms) and deadband floor remapping (180-255 PWM) in motor controller architecture.
   - Refined motor controller firmware (`hafibot_motor_controller.ino`): configured gentle motion profile for 12.2V 3S LiPo (`SPEED_FORWARD_MIN = 145`, `SPEED_FORWARD_MAX = 185`, `PWM_RAMP_STEP = 6`, `KICKSTART_FEEDFORWARD_PWM = 175` for 60 ms), softened steering PID (`TURN_KP = 60`, `TURN_KD = 10`, `SPEED_TURN_MIN = 65`, `SPEED_TURN_MAX = 110`), widened center deadband to 0.080 (0.420 - 0.580, ~102 px comfort zone), and extended following standby range up to 300 cm (moves forward when user > 300 cm, glides to stop at 220 cm).
   - Hybrid Holonomic Mecanum Following Control: Upgraded 4WD motor controller (`hafibot_motor_controller.ino`) and python controller (`src/human_following.py`) with 4-wheel independent mecanum inverse kinematics and proportional vector normalization. Implemented three-zone control: deadband ($|error| \le 0.080$, pure forward/idle), holonomic strafe ($0.080 < |error| < 0.25$, lateral $v_y$ without yaw spin to keep camera oriented), and arc/pivot ($|error| \ge 0.25$, heading PID rotation). Calibrated strafe speed floor to Option A (`SPEED_STRAFE_MIN = 155`, `SPEED_STRAFE_MAX = 180`) to provide decisive lateral thrust overcoming 45-degree roller stiction under L298N voltage drop without wheel stall, while keeping forward cruise gentle (`SPEED_FORWARD_MIN = 145`, `SPEED_FORWARD_MAX = 185`). Updated distance tracking window: following triggers at `DIST_FORWARD_START = 200 cm`, stops at `DIST_FORWARD_STOP = 150 cm` (standby zone 150-200 cm), and emergency stop at `DIST_TOO_CLOSE = 100 cm`. Validated via 19 test cases in `tests/test_human_following_safety.py`.

### Recommended Next Steps
- **Supervised Robot Trials**: Run live trials with the camera feed and robot using the opt-in variable to test natural interaction (sitting, walking, bending, floor transfers) before promoting the candidate.
- **Continuous Multi-Hour ADL Benchmark**: Collect extended continuous ADL recordings to measure the true false-alarm rate per hour.
- **Low-Angle Occlusion Audit**: Investigate remaining edge cases where pose keypoints drop below threshold due to the 21 cm ground-level camera perspective.

---

## 11. Voice Chatbot Natural Response Restoration (October 2026)

### Root Causes Identified
1. **Missing Local HuggingFace Weights Snapshot**:
   - robotchatbot/m_qwen/response.py attempted to load snapshot weights from hafibot/.hf_cache/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17/.
   - During previous clean-repo migration, only config.json and model.safetensors.index.json were copied; the 1.74 GB model.safetensors-00001-of-00001.safetensors and tokenizer files were missing. This caused QwenResponse initialization to raise a FileNotFoundError, silently falling back to None in src/chatbot_service.py.
2. **Inverted Dialogue Routing in Server Service**:
   - In src/chatbot_service.py (DialogueGenerator.generate), 10+ deterministic if/elif blocks directly intercepted greetings, identity, status inquiries, gratitude, time, weather, news, and positive/negative sentiment, returning canned static phrases. Qwen was only called as a last resort after checking every common conversational intent, so natural LLM responses were bypassed for virtually all user speech.
3. **Middlelayer Context Construction Bugs**:
   - robotchatbot/m_middlelayer/middlelayer.py assigned the function object get_weather instead of invoking get_weather() into qwentext["context"]["weather"].
   - get_news lacked resilient exception handling and raised KeyError if the news API failed or returned an error dictionary.
   - Context triggers were tied solely to DistilBERT function labels (time, weather, news) without accounting for intents (nanya_waktu, nanya_cuaca, nanya_berita) or keyword triggers.
4. **TTS Verbalization of Markdown and Emojis**:
   - Fine-tuned Qwen generates markdown emphasis (e.g. **14:30**, bullet points) and emojis (e.g. waving hand), which caused gTTS to verbally read formatting tokens or fail on Windows character encodings.

### Solutions Implemented
1. **Local Model Snapshot Linkage & Robust Discovery (robotchatbot/m_qwen/response.py)**:
   - Linked the complete 1.74 GB model snapshot files (model.safetensors-00001-of-00001.safetensors, tokenizer files, vocab, merges) into hafibot/.hf_cache/.
   - Updated QwenResponse to scan multiple candidate directories (.hf_cache, HF_HOME, legacy workspace snapshot, and user home .cache/huggingface) and verify the actual presence of .safetensors before selecting the path.
   - Updated generation to use max_new_tokens=96 and strip any trailing thinking/prompt artifacts.
2. **Qwen-First Conversational Dialogue Routing (src/chatbot_service.py)**:
   - Reserved deterministic rules strictly for safety-critical hardware actions (START_FOLLOWING, STOP_FOLLOWING, RESET_ESTOP, emergency alarm) and reminder scheduling/querying.
   - Directed all conversational queries (greetings, identity, status, time, weather, news, and companionship) to Qwen first with enriched context.
   - Preserved deterministic responses as a safe fallback only if Qwen is disabled or fails.
   - Added background pre-warming of Qwen on server initialization to eliminate cold-start latency on the first query.
3. **Context Enrichment & Error Resilience (robotchatbot/m_middlelayer/middlelayer.py)**:
   - Fixed weather context by invoking get_weather() with timeout and fallback defaults.
   - Hardened get_news against API failures, always returning valid titles.
   - Expanded is_time, is_weather, and is_news recognition to cover both DistilBERT intents and natural language keywords.
   - Formatted human-readable Indonesian time string (day, date jam HH:MM WIB) in addition to ISO timestamp.
4. **TTS Audio Normalization (src/chatbot_service.py, robotchatbot/voice.py, robotchatbot/m_voice/voice_server.py)**:
   - Added regex text cleaner _clean_text_for_speech to strip markdown symbols (*, _, #, ~, bullets) and emojis prior to passing text to gTTS.
   - Fixed socket typo setsockpot -> setsockopt in robotchatbot/main_server.py.

### Verification
- Verified end-to-end inference and generation in ChatbotService: conversational queries successfully produce natural, persona-aligned responses from Qwen while hardware commands reliably trigger motion callbacks.
- Full integration test suite verified: 12 passed in tests/test_chatbot_integration.py.

---

## 12. Mobile Tailscale MagicDNS Stream Optimization (Anti-Lag Snapshot-Pull Mode) (October 2026)

### Problem Diagnosed
- Accessing web monitoring via Tailscale MagicDNS (`https://laptop-4d3id0ke.taile8b064.ts.net`) exhibited significant delay (5-15+ seconds) and lag on mobile phones (Samsung Galaxy A22) compared to laptop.
- Root causes:
  1. **Tailscale Relay Fallback (DERP)**: Cellular CGNAT forced traffic through the Singapore DERP relay rather than direct peer-to-peer.
  2. **TCP Head-of-Line Blocking on MJPEG**: 640x480 @ 15 FPS continuous MJPEG pushed 6-8 Mbps over TCP. Packet drops on mobile caused Waitress, Go reverse proxy, and mobile OS TCP buffers to queue frames sequentially.
  3. **High Mobile CPU/GPU Decoding Burden**: Continuous 15 FPS JPEG decompressions on a mobile Helio G80 processor choked UI rendering and blocked manual control responsiveness.
  4. **HTTP Polling Contention**: Aggressive 1.0s status polling saturated the same congested socket tunnel.

### Solutions Implemented
1. **Lightweight Mobile Pre-Compression (`src/server_app.py`)**:
   - Resizes annotated frames to 384x288 px with JPEG Quality 45 (`current_mobile_jpeg_bytes`).
   - Frame size reduced by ~85% (from ~55 KB to ~8-12 KB), cutting stream data rate from ~7 Mbps to ~300-400 Kbps.
2. **Zero-Latency Snapshot-Pull Architecture (`/api/camera/frame`)**:
   - Replaced continuous push MJPEG with an adaptive client-driven pull loop on mobile.
   - Self-pacing loop: client requests the next frame only after the current one has rendered, automatically skipping dropped frames during mobile network hiccups. Guarantees 0-second video lag.
   - Clean blob memory lifecycle using `URL.createObjectURL` and `URL.revokeObjectURL`.
3. **Interactive Stream Mode Badge & Local Preference**:
   - Added a stream mode toggle button (`Mode Lancar (Anti-Lag)` vs `Mode Penuh (MJPEG)`) with automatic mobile detection and `localStorage` persistence.
4. **Adaptive Status Polling**:
   - Throttled `/status` polling interval to 2000 ms on mobile devices to preserve bandwidth for manual D-pad controls.

### Verification
- Full unit test suite verified: 13 passed in `tests/test_flask_monitoring.py` (added authentication and mobile variant tests for `/api/camera/frame`).
- Full regression suite verified: 39 passed in `tests/test_posture.py`, `tests/test_model_architecture.py`, `tests/test_fall_alarm.py`, `tests/test_feature_pipeline.py`, `tests/test_human_following_safety.py`.
---

## 13. Voice Chatbot Volume Amplification & Edge Digital Gain (October 2026)

### Problem Diagnosed
- Output audio from the Jetson Nano Developer Kit played through the MAX98357A I2S Class-D amplifier was noticeably quiet during live chatbot interactions, proactive fall confirmations, and alarm announcements.
- Root causes:
  1. **gTTS Master Level Headroom**: Standard `gTTS` speech generation is mastered at approximately -18 to -20 dBFS, leaving extensive unused dynamic range before clipping.
  2. **No Hardware Mixer Registers on MAX98357A**: The MAX98357A I2S amplifier has no I2C control interface or hardware volume registers; its gain is fixed by the breakout board's GAIN pin wiring unless adjusted via software digital scaling.
  3. **Conservative Offline Tone Amplitude**: `_synthesize_offline_tone_wav` used a base amplitude of 14,000 out of a maximum 32,767 (only ~42% full-scale 16-bit range).

### Solutions Implemented
1. **Server Audio Pre-Amplification (`src/chatbot_service.py`)**:
   - Added `volume_boost_ratio` (default `1.30`, or configured via `HAFIBOT_VOICE_VOLUME_BOOST`) to `AudioEngine`.
   - In `synthesize_wav`, applies +2.28 dB digital gain to the 16 kHz mono WAV output via `pydub`, increasing conversational volume by 30% in linear amplitude without clipping.
   - In `_synthesize_offline_tone_wav`, boosted base chime amplitude by 30% (from 14,000 to 18,200) with hard-clipping guards (`[-32768, 32767]`).
2. **Edge Playback Gain Control (`scripts/jetson_edge_agent.py`)**:
   - Added `--speaker-volume` CLI flag (default `1.0`, configurable e.g. `--speaker-volume 1.3`).
   - In `_play_wav_bytes`, implemented real-time 16-bit PCM scaling and clipping on incoming WAV chunks before dispatching to ALSA `aplay`.

### Verification
- Verified with unit test `test_volume_boost_ratio` in `tests/test_chatbot_integration.py` confirming the 1.30x amplitude ratio.
- Verified test suite: `TestAudioEngine` passes completely with all assertions satisfied.

---

## 14. Subject-Independent LOSO Evaluation on Full 332-Video YOLO11m Dataset (November 2026)

### Dataset & Protocol Updates
- **Completed Subject Metadata (`data/subject_metadata.json`)**: Synced the complete 332-video pseudonymous subject manifest (adding all 60 `new_aug` 21 cm robot-perspective videos previously missing from the `hafibot` manifest; SHA-256 `58cb0dfa...0ee86bf`). Validated via `scripts/manage_subject_metadata.py --validate`: **332/332 assigned, 0 unassigned, 0 stale**.
  - Per-subject breakdown: `S01` = 160 videos (93 ADL, 67 Fall: 55 `old` + 81 `new_july` + 24 `new_aug`), `S02` = 60 videos (28 ADL, 32 Fall: 60 `old`), `S03` = 60 videos (42 ADL, 18 Fall: 43 `old` + 17 `new_aug`), `S04` = 52 videos (41 ADL, 11 Fall: 33 `old` + 19 `new_aug`).
- **Script Update (`src/train_loso.py`)**: Added optional `--feature-root` CLI argument (default `None` for backward compatibility) and recorded `feature_root`, per-source `extractors`, and `subject_metadata_sha256` into fold checkpoints and JSON output.
- **Evaluation Setup**: 4-fold Leave-One-Subject-Out (`S01`–`S04`) on `data/processed_yolo11m` (**YOLO11m-pose**, 332 videos, 4,210 eligible stride-5 windows: 3,090 ADL + 1,120 Fall; 121 ambiguous and 78 no-pose-end skipped), `legacy_v1` features (130 inputs) and augmentation, 1D CNN-BiLSTM Attention, GTX 1650 GPU, ~673 s total runtime. Each fold selects the smallest remaining subject for validation (`S04` for Folds 1–3; `S02` for Fold 4 via tie-break) and performs **validation-only safety-first video-max threshold calibration** (0.50–0.99). This evaluates the **offline classifier** without runtime posture gating or `temporal_v2`.

### Per-Fold & Aggregate Results

| Fold | Test | Val | Train | Videos (Tr/Val/Te) | Best Ep | Val Thr | Event CM `[[TN,FP],[FN,TP]]` | Event Acc | Fall Prec | Fall Rec | Fall F1 |
|---:|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | S01 | S04 | S02, S03 | 120 / 52 / 160 | 8 | 0.88 | `[[86, 7], [39, 28]]` | 71.25% | 80.00% | 41.79% | 54.90% |
| 2 | S02 | S04 | S01, S03 | 220 / 52 / 60 | 10 | 0.98 | `[[27, 1], [7, 25]]` | 86.67% | 96.15% | 78.12% | 86.21% |
| 3 | S03 | S04 | S01, S02 | 220 / 52 / 60 | 16 | 0.99 | `[[36, 6], [0, 18]]` | 90.00% | 75.00% | 100.00% | 85.71% |
| 4 | S04 | S02 | S01, S03 | 220 / 60 / 52 | 8 | 0.94 | `[[34, 7], [0, 11]]` | 86.54% | 61.11% | 100.00% | 75.86% |
| **Aggregate (Micro, 332 videos)** | — | — | — | — | — | — | **`[[183, 21], [46, 82]]`** | **79.82%** | **79.61%** | **64.06%** | **71.00%** |
| **Macro Mean ± SD (4 folds)** | — | — | — | — | — | — | — | **83.61% ± 7.27%** | **78.07% ± 12.53%** | **79.98% ± 23.79%** | **75.67% ± 12.68%** |

- **Aggregate Window-Level** (4,210 windows): Accuracy **82.33%**, Fall Precision **83.33%**, Fall Recall **41.96%**, Fall F1 **55.82%**, CM `[[2996, 94], [650, 470]]`.
- **Per-Source Event-Level Breakdown**:
  - `old` (191 videos): `[[97, 15], [22, 57]]` — Accuracy **80.63%**, Fall Recall **72.15%**, Fall Precision **79.17%**, Fall F1 **75.50%**.
  - `new_july` (81 videos, 100% `S01`): `[[49, 4], [18, 10]]` — Accuracy **72.84%**, Fall Recall **35.71%**, Fall Precision **71.43%**, Fall F1 **47.62%**.
  - `new_aug` (60 videos, 21 cm perspective across `S01`/`S03`/`S04`): `[[37, 2], [6, 15]]` — Accuracy **86.67%**, Fall Recall **71.43%**, Fall Precision **88.24%**, Fall F1 **78.95%** (0 FN on `S03` and `S04`; all 6 `new_aug` FNs occurred in Fold 1 `test=S01`).

### Key Findings & Caveats
1. **Subject & Domain Concentration Drives Fold 1 Drop**: `S01` represents **48.2% (160/332)** of all videos and **100% (81/81)** of `new_july`. Holding `S01` out leaves only 120 training videos with zero `new_july` exposure, producing **39 of 46 (84.8%)** total event false negatives. On Folds 2–4 (220 training videos each), event accuracy ranges from **86.54% to 90.00%** with 78.12%–100.00% fall recall.
2. **Single-Subject Validation Threshold Over-Tightening**: Calibrating the safety-first threshold on a single small validation subject (`S04` has only 11 Fall videos) selects high cutoffs (`0.88`–`0.99`) that suppress cross-subject recall on `S01` and `S02` (diagnostic check at threshold 0.50 recovers 60/67 Falls in Fold 1 and 30/32 in Fold 2, at the cost of higher ADL false positives).
3. **Hard-Negative ADLs Without Posture Gating**: The 21 offline ADL false positives are dominated by floor/low-posture movements (`ADL_Berbaring_controlled`: 7, `ADL_Bangun_dari_lantai`: 4, `ADL_Plank`: 3, `ADL_Duduk_di_kursi`: 3, `ADL_Jongkok`: 2, `ADL_Berjalan`: 1, `ADL_Membungkuk`: 1).
4. **Non-Comparability with Legacy 272-Video LOSO**: Do not directly compare percentages against the 2026-08-08 legacy 272-video LOSO run (79.41% event acc, 78.50% event fall recall), because pose extractor (`yolo11m-pose` vs pre-YOLO cache), July timing repair, and dataset composition all differ.
5. **Process Exit & Artifact Isolation**: Fold checkpoints (`models/candidates/loso_yolo11m/test_S0{1..4}.pt`) and detailed logs (`results/logs/loso_yolo11m/loso_results.json`) are local/gitignored; tracked summary is saved in `results/loso_yolo11m_summary.json`. Like Section 8, `train_loso.py` finished all 4 folds and wrote all outputs cleanly, then exited with code 1 during Windows PyTorch CUDA teardown. Independent verification confirmed valid JSON, all 332 unique test videos evaluated once with zero subject leakage, all 4 fold checkpoints loadable with finite weights/scalers, and **active production artifacts unchanged** (`models/best_model.pt` SHA-256 `24d6d30c...b46f`, `models/scaler_params.npz` SHA-256 `50a6e84c...73f6`).

### Reproduction & Verification
- Command:
  ```powershell
  python src/train_loso.py --feature-root data/processed_yolo11m --checkpoint-dir models/candidates/loso_yolo11m --output results/logs/loso_yolo11m/loso_results.json
  ```
- Verification: `scripts/manage_subject_metadata.py --validate` passed (332/332 assigned); `pytest tests/test_subject_metadata.py` passed (**10 passed**); independent checkpoint/leakage/SHA-256 verification passed.

---

## 15. Edge Feasibility Gate 1, Jetson Offline Companion & Robot Disconnect Push Monitor (December 2026)

### 15.1 Gate 1 Feasibility Benchmark: `yolov8n-pose` (640 & 416) vs `yolo11m-pose`
- Evaluated whether full fall detection could be deployed directly on the Jetson Nano 4GB (Tegra X1 Maxwell) using `yolov8n-pose` (`640x640` and `416x416`, `rect=True` letterbox, identical `YOLOPoseDetector` policy, conf 0.35) in an isolated experiment folder (subsequently cleaned up; active models untouched).
- **Pose Visibility & Jitter (332 videos / 29,588 frames)**:
  - `yolo11m_640` (Baseline): **97.85%** pose detected (635 missing; 278 Fall missing; backward fall 98.34% / 10 miss; `new_aug` 21 cm Fall 99.24% / 12 miss; ADL torso jitter med/p95 `1.88 / 9.24 px`; shoulder Δ `0.93 / 6.25 px`).
  - `yolov8n_640`: **94.97%** detected (**1,488 missing**; **877 Fall missing = 3.2×**; backward fall **90.38%** / 58 miss; `new_aug` Fall 96.41% / 57 miss; ADL jitter `2.04 / 10.56 px`).
  - `yolov8n_416`: **94.11%** detected (**1,743 missing**; **1,175 Fall missing = 4.2×**; backward fall **82.26%** / 107 miss; `new_aug` Fall 96.78% / 51 miss; ADL jitter `2.06 / 11.36 px`).
- **Full Runtime State-Machine Replay (50 Val / 50 Regression clips, retrained 1D CNN-BiLSTM)**:
  - `yolo11m_640` (`temporal_v2 @ 0.72`): Val **18/19** (1 FP, 0.70 s) | Reg **19/19** (1 FP, 0.73 s); `@ 0.90` Reg **18/19** (0 FP, 0.80 s).
  - `yolov8n_640`: Val-selected `geometry_v2 @ 0.85` collapsed on Regression to **12/19 (63.2% recall)** (0 FP, 1.07 s); even `temporal_v2 @ 0.74` reached only **16/19 (84.2%)** with median delay **1.30 s** (~2× slower).
  - `yolov8n_416`: Val-selected `legacy_v1 @ 0.56` yielded **17/19** with **3 Val FP (74.6 false-alert/h proxy)** and **2 Reg FP** (`ADL_Berbaring_controlled_13`/`14`), while `temporal_v2` dropped to **15/19** on validation and **16/19** (2 FP) on regression due to pose dropouts breaking consecutive-frame confirmation.
- **Decision**: **Gate 1 FAILED** for moving primary fall detection onto Jetson Nano 4GB. Kept the **Edge–Local Server Collaborative Architecture** (`yolo11m-pose` + CNN-BiLSTM on laptop GPU) and shifted Jetson Nano improvements to resilience, low-level safety, audio gating, and offline companion fallback.

### 15.2 Jetson Nano Edge Resilience & Offline Companion (`src/edge_companion.py`, `scripts/jetson_edge_agent.py`, `scripts/start_edge_agent.sh`)
- Created zero-PyTorch, Python 3.6+ (JetPack 4.6) compatible module `src/edge_companion.py` and integrated it into `scripts/jetson_edge_agent.py`:
  1. **LAN → Tailscale Auto-Failover (`ServerEndpointFailover`)**: Supports `--fallback-server` (and optional 3rd CLI arg in `scripts/start_edge_agent.sh`), switches endpoints after 3 consecutive failures, and probes primary LAN every 30 s to recover low-latency local routing automatically.
  2. **Local Speech Gate (`EdgeSpeechVAD`, `SpeechSegmenter`)**: Replaces naive RMS gating with optional **Silero VAD ONNX** (`models/silero_vad.onnx`, auto-detected) or built-in pure-NumPy **Adaptive 300–3400 Hz Speech-Band Spectral VAD** + 300 ms pre-roll + 2-chunk confirmation to reject mecanum motor rumble, high-frequency hiss, and impulse clicks.
  3. **Hardware Camera Pipeline + Local Safety Watchdog (`SonarMedianFilter`, `EdgeSafetySupervisor`)**:
     - Added optional NVMM → `nvjpegenc` PyGObject GStreamer pipeline (zero CPU JPEG encode on Jetson) with automatic OpenCV fallback.
     - Added 3-sample sliding median filter on 3× HC-SR04 sonar channels, 10 Hz link-loss watchdog (immediate `<S,0,0.500,0>` safe-stop after **1.2 s** without server ack, repeating every 0.5 s), and local ≤ 25 cm obstacle command override on active `<F,...,1>` drive commands (never altering `<E>`, `<R>`, or `<S>`).
  4. **Offline Companion Cache (`OfflineCompanionCache`)**: Periodically syncs reminders from existing `/api/voice/status` to `data/edge_cache/offline_reminders.json`. When server is unreachable > 4 s (`--offline-grace`), plays local disconnect audio/chime and activates local offline reminder scheduling (daily prayer repeats + one-shot tasks; resolves cached WAV → `espeak-ng -v id` → synthesized 16 kHz chimes), handing control cleanly back on reconnect.
  5. **Local Black-Box Ring Buffer (`BlackBoxRingBuffer`)**: Retains the latest 30 s of JPEG frames in RAM (~10–12 MB) and dumps `.avi` + `.json` metadata clips to `data/edge_cache/blackbox/` on rising-edge fall detections or sudden server disconnects, with per-reason cooldown and 20-clip disk quota rotation.

### 15.3 Server-Side Robot Disconnect & Reconnect Web Push Monitor (`src/server_app.py`)
- Extracted shared Web Push dispatcher `_dispatch_webpush_payload` (retaining 404/410 expired-subscription pruning) and added a background robot connection monitor (`_evaluate_robot_connection_monitor`, `_send_robot_connection_push`, `_start_robot_connection_monitor`):
  - **Initial-connection gate**: Only activates after the robot has sent at least one frame (`_current_frame_received_monotonic > 0`) and remains disconnected past `HAFIBOT_OFFLINE_PUSH_GRACE_SEC` (default **15 s**) to avoid startup spam and brief Wi-Fi hiccups.
  - **1-minute repeat + instant reconnect notice**: Sends Web Push every **60 s** (`HAFIBOT_OFFLINE_PUSH_INTERVAL_SEC`) while disconnected with elapsed offline duration and alert count, and immediately dispatches **1×** reconnect confirmation push via `image_callback` once frames resume.
  - **Fall-alert isolation**: Uses dedicated lock/timer separate from `PUSH_COOLDOWN_SEC` / `_last_push_time`, and updated `/sw.js` to use `tag: data.tag || 'hafibot-fall-alert'` so offline/reconnect alerts (`tag: 'hafibot-robot-offline'`) replace themselves cleanly without ever overwriting or blocking urgent fall notifications (`hafibot-fall-alert`).

### Verification
- `py_compile` passed on `src/edge_companion.py`, `scripts/jetson_edge_agent.py`, `src/server_app.py`, `tests/test_edge_companion.py`, and `tests/test_flask_monitoring.py`.
- `pytest tests/test_edge_companion.py tests/test_flask_monitoring.py tests/test_human_following_safety.py tests/test_jetson_recording.py`: **52 passed** (13 new edge companion tests + 16 Flask monitoring tests including 2 new offline/reconnect push isolation tests + 21 human following safety tests + 2 Jetson recording tests).
