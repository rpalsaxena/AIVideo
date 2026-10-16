# 🎬 LongCat Avatar Video Pipeline

An automated pipeline for generating **AI-driven avatar talking-head videos** from a static image and audio file, using [LongCat-Video-Avatar 1.5](https://github.com/meituan-longcat/LongCat-Video) on a single NVIDIA A100 GPU.

> **Intended Audience:** Junior engineers onboarding to this pipeline, and future microservice integration.

---

## 🎥 Demo

**Input image → Output video** (10s sample, generated in ~10 min on A100):

| Reference Avatar | Generated Video (10s) |
|:---:|:---:|
| ![Avatar](assets/avatar_original.jpg) | [▶ Watch sample_output_10s.mp4](assets/sample_output_10s.mp4) |

> *Full production run (~55s audio) generates in ~41 min. See [Section 5](#5-running-the-pipeline).*

---

## 📋 Table of Contents

1. [System Requirements](#1-system-requirements)
2. [Project Structure](#2-project-structure)
3. [Fresh Instance Setup (Bootstrap)](#3-fresh-instance-setup-bootstrap)
4. [Preparing Your Inputs](#4-preparing-your-inputs)
5. [Running the Pipeline](#5-running-the-pipeline)
6. [Understanding the Output](#6-understanding-the-output)
7. [Optimization Notes](#7-optimization-notes)
8. [Future: Microservice Architecture](#8-future-microservice-architecture)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. System Requirements

| Requirement | Minimum | Tested With |
|---|---|---|
| **GPU** | NVIDIA A100 40GB | A100-SXM4-40GB |
| **CUDA** | 12.4 | 12.4 |
| **Driver** | 550+ | 550.163.01 |
| **RAM** | 64 GB | 64 GB |
| **Disk** | 100 GB free | ~80 GB used (weights + venv) |
| **OS** | Ubuntu 20.04+ | Ubuntu 22.04 |
| **Python** | 3.12 | 3.12 |
| **Internet** | Required for setup | Not needed during inference |

> ⚠️ **The model will NOT run on consumer GPUs (RTX 3090/4090, etc.)** — the INT8 DiT requires at least 35 GB VRAM.

---

## 2. Project Structure

```
AIVideo/
├── inputs/
│   ├── audio/
│   │   ├── speech_10s.mp3          # Short test audio (~10s)
│   │   ├── speech_20s.mp3          # Medium test audio (~20s)
│   │   └── speech_full.mp3         # Full production audio (~55s)
│   ├── images/
│   │   └── avatar_original.jpg     # Reference avatar image (512×512)
│   ├── config_10s_square.json      # Config for 10s square test
│   ├── config_10s_landscape.json   # Config for 10s landscape test
│   ├── config_full_landscape.json  # Config for full landscape video
│   └── input_avatar_full.json      # ✅ Main production config
│
├── outputs/
│   ├── full_video/                 # Full-length video segments
│   │   ├── ai2v_demo_1.mp4         # Segment 1 (first 3.7s)
│   │   ├── video_continue_2.mp4    # Cumulative up to 7s
│   │   ├── ...
│   │   └── video_continue_18.mp4  # ✅ Final full video (~58s)
│   └── test_10s/                   # Short test outputs
│
├── scripts/
│   ├── bootstrap.sh                # ✅ Fresh instance setup (run this first)
│   ├── run_full.sh                 # ✅ Generate full production video
│   ├── run_10s_test.sh             # Quick validation test
│   ├── run_avatar_480p_distill.sh  # Alternate run script
│   ├── download_weights.sh         # Download weights only
│   └── setup_env.sh                # Environment setup only
│
├── weights/                        # Model weights (NOT in git — ~30 GB)
│   ├── LongCat-Video/              # Base: tokenizer, text_encoder, vae
│   └── LongCat-Video-Avatar-1.5/  # Avatar: DiT INT8, LoRA, Whisper
│
├── LongCat-Video/                  # Cloned model repo (NOT in git)
├── .venv/                          # Python virtualenv (NOT in git)
└── README.md                       # This file
```

---

## 3. Fresh Instance Setup (Bootstrap)

Run **once** on any new instance. This handles everything automatically.

```bash
cd /home/geekyrahul/AIVideo
bash scripts/bootstrap.sh
```

This will:
- ✅ Install system packages (`ffmpeg`, `git-lfs`, `build-essential`, etc.)
- ✅ Install `uv` (fast Python package manager)
- ✅ Clone [LongCat-Video](https://github.com/meituan-longcat/LongCat-Video) repo
- ✅ Create `.venv` with Python 3.12
- ✅ Install PyTorch 2.6.0 + CUDA 12.4, FlashAttention, all dependencies
- ✅ Download model weights from Hugging Face (~30 GB)
- ✅ Run a smoke test (verifies CUDA, GPU, all libraries)

**Estimated time:** ~45–70 min (dominated by weight download)

### Skip flags (for partial re-runs)

```bash
# Weights already downloaded — skip that step
bash scripts/bootstrap.sh --skip-weights

# Only redo the Python environment
bash scripts/bootstrap.sh --skip-repo --skip-weights

# Just re-run the smoke test
bash scripts/bootstrap.sh --skip-repo --skip-env --skip-weights
```

### Hugging Face Authentication

If the model repository requires authentication:

```bash
# Run once before bootstrap
/home/geekyrahul/AIVideo/.venv/bin/huggingface-cli login
# Or set token as environment variable
export HF_TOKEN="hf_your_token_here"
```

---

## 4. Preparing Your Inputs

Every generation requires a **JSON config file** that specifies three things:

```json
{
  "prompt": "Describe the character and scene in detail...",
  "cond_image": "/absolute/path/to/avatar.jpg",
  "cond_audio": {
    "person1": "/absolute/path/to/speech.mp3"
  }
}
```

### Input Image Guidelines

| Property | Requirement |
|---|---|
| **Format** | JPG or PNG |
| **Dimensions** | Any — pipeline auto-resizes to 480×832 |
| **Recommended size** | 512×512 px (current avatar) |
| **Content** | Clear face, front-facing, neutral expression |
| **Background** | Clean/simple backgrounds give better results |

### Audio Guidelines

| Property | Requirement |
|---|---|
| **Format** | MP3 or WAV |
| **Sample rate** | Any — resampled to 16kHz internally |
| **Language** | Any — Whisper-Large-V3 handles multilingual |
| **Content** | Voice only (pipeline auto-separates vocals) |
| **Max length** | ~60s per run (18 segments covers 58s) |

### Prompt Writing Tips

```
✅ Good: "An Arabian male animated 3D character with friendly brown eyes, neat black beard 
         and mustache, wearing white ghutra and thobe, speaking calmly in a modern studio,
         natural lip-synchronization, subtle head gestures, clean lighting."

❌ Avoid: Very short prompts, inconsistent descriptions, mentioning multiple people
```

### The Production Config

The main production config is at [`inputs/input_avatar_full.json`](inputs/input_avatar_full.json):

```json
{
  "prompt": "An Arabian male animated 3D character with friendly brown eyes, neat black beard 
             and mustache, wearing a crisp traditional white ghutra with black rope agal and 
             white thobe with tassel, standing and speaking calmly facing the camera in a 
             modern minimalist bright studio, high quality, natural lip-synchronization, 
             subtle lifelike head and shoulder gestures, clean studio lighting.",
  "cond_image": "/home/geekyrahul/AIVideo/inputs/images/avatar_original.jpg",
  "cond_audio": {
    "person1": "/home/geekyrahul/AIVideo/inputs/audio/speech_full.mp3"
  }
}
```

To use a different audio/image, create a new JSON config (or edit this file) with the correct absolute paths.

---

## 5. Running the Pipeline

### Step 1: Quick Smoke Test (~10 min)

Always run a quick test first on a new instance to confirm everything works:

```bash
bash scripts/run_10s_test.sh
```

Expected output: `outputs/test_10s/video_continue_3.mp4` (a ~10s video)

### Step 2: Full Production Video (~41 min)

```bash
bash scripts/run_full.sh
```

Expected output: `outputs/full_video/video_continue_18.mp4` (a ~58s video covering the full 55s audio)

### Running with Custom Inputs

```bash
# Pass a custom JSON config as first argument
bash scripts/run_full.sh /path/to/your/custom_config.json

# Custom config + custom segment count
bash scripts/run_full.sh /path/to/your/custom_config.json 12
```

### How to Calculate the Right Number of Segments

```
Segments needed = ceil((audio_duration_seconds - 3.72) / 3.2) + 1

Examples:
  10s audio  → 3 segments  → video_continue_3.mp4
  20s audio  → 6 segments  → video_continue_6.mp4
  55s audio  → 18 segments → video_continue_18.mp4
```

### Run with Logging (Recommended)

Always capture logs so you can debug failures:

```bash
bash scripts/run_full.sh 2>&1 | tee outputs/run_$(date +%Y%m%d_%H%M%S).log
```

---

## 6. Understanding the Output

### Why Are There Multiple Video Files?

The model generates video **autoregressively in segments**. Each segment is conditioned on the previous one to ensure temporal consistency (smooth motion, consistent face).

Each `video_continue_N.mp4` is **cumulative** — it contains the full video up to that point:

```
ai2v_demo_1.mp4       → 0s–3.7s   (segment 1)
video_continue_2.mp4  → 0s–6.9s   (segments 1–2)
video_continue_3.mp4  → 0s–10.1s  (segments 1–3)
...
video_continue_18.mp4 → 0s–58.1s  ← FINAL VIDEO (use this one)
```

**You only need the highest-numbered file.** The intermediate files are checkpoints — if the process crashes, you can see exactly how far it got.

### Timing Reference (A100 40GB, INT8 + DMD Distilled)

| Phase | Duration |
|---|---|
| Model loading (first run) | ~9 min |
| Per-segment inference | ~1m 52s |
| Full 18-segment video | ~41 min total |

---

## 7. Optimization Notes

### What Is Already Optimized

| Optimization | Detail |
|---|---|
| **INT8 quantization** | DiT weights quantized to INT8 (~2× memory reduction) |
| **DMD distillation** | 8 inference steps instead of 50 (~6× faster) |
| **480p resolution** | Lowest supported resolution |
| **Single A100** | All VRAM used efficiently |

### What Can Be Further Optimized

| Optimization | Estimated Gain | Complexity |
|---|---|---|
| `torch.compile` on DiT | 15–30% per segment | Medium |
| Pre-cache vocal separation | −1 min per run | Low |
| Persistent warm server | −9 min (model load) on repeat runs | High |
| 2nd A100 + context parallel | −50% per segment | Infrastructure |

### What Does NOT Help

- **Reducing input image dimensions** — the pipeline always resizes to 480p internally; smaller input files have zero effect on speed
- **Changing guidance scale** — forced to 1.0 by distilled mode
- **Fewer inference steps** — already at minimum (8)

---

## 8. Future: Microservice Architecture

The pipeline is designed to be wrapped as an async microservice. Here is the planned architecture:

```
                    ┌─────────────────────────────────┐
                    │         API Gateway              │
                    │  POST /generate-video            │
                    │  { image_url, audio_url, prompt }│
                    └────────────┬────────────────────┘
                                 │
                    ┌────────────▼────────────────────┐
                    │         Job Queue               │
                    │     (Redis / SQS / RabbitMQ)    │
                    └────────────┬────────────────────┘
                                 │
                    ┌────────────▼────────────────────┐
                    │       Worker Service             │
                    │  - Downloads image + audio       │
                    │  - Writes config JSON            │
                    │  - Calls run_full.sh             │
                    │  - Uploads output video          │
                    └────────────┬────────────────────┘
                                 │
                    ┌────────────▼────────────────────┐
                    │      Storage (S3 / GCS)         │
                    │  - Input assets                  │
                    │  - Output videos                 │
                    └─────────────────────────────────┘
```

### Recommended API Contract

**Request:**
```json
POST /api/v1/generate-avatar-video
{
  "job_id": "uuid-v4",
  "image_url": "https://storage.example.com/avatars/avatar.jpg",
  "audio_url": "https://storage.example.com/audio/speech.mp3",
  "prompt": "Description of the character and scene...",
  "webhook_url": "https://your-app.com/callback"
}
```

**Response (immediate):**
```json
{
  "job_id": "uuid-v4",
  "status": "queued",
  "estimated_duration_minutes": 41
}
```

**Webhook callback (on completion):**
```json
{
  "job_id": "uuid-v4",
  "status": "completed",
  "video_url": "https://storage.example.com/outputs/uuid-v4/video_final.mp4",
  "duration_seconds": 55.3,
  "processing_time_minutes": 41
}
```

### Key Considerations for Microservice

1. **One job at a time per GPU** — the model uses the full 40GB VRAM; no parallelism within a single card
2. **Model warm-up** — keeping the model loaded in memory saves ~9 min on repeat requests
3. **Output cleanup** — intermediate `video_continue_*.mp4` files (~8 MB each) should be cleaned up after the final video is uploaded
4. **Crash recovery** — if a job fails mid-generation, the highest-numbered `video_continue_N.mp4` shows where it stopped
5. **Health check** — expose a `/health` endpoint that checks GPU availability + model loaded status

---

## 9. Troubleshooting

### ❌ `CUDA out of memory`
```bash
# Clear any stale CUDA processes
sudo fuser -k /dev/nvidia*
# Then re-run
```

### ❌ `No vocal detected`
- The audio separator failed to isolate a voice track
- Ensure the audio has clear speech (not background music only)
- Check that `weights/LongCat-Video-Avatar-1.5/vocal_separator/Kim_Vocal_2.onnx` exists

### ❌ `Inference script not found`
```bash
# Re-run bootstrap with repo step
bash scripts/bootstrap.sh --skip-weights --skip-env
```

### ❌ `huggingface-cli: command not found`
```bash
/home/geekyrahul/AIVideo/.venv/bin/pip install huggingface_hub[cli]
```

### ❌ Video stops at segment N (before 18)
- Check disk space: `df -h /home/geekyrahul/AIVideo/outputs`
- Check GPU memory didn't get fragmented: re-run with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (already set in scripts)
- The last `video_continue_N.mp4` is valid — the process can be re-run and will overwrite from the start

### ❌ Poor lip sync / face quality
- Use a clear, front-facing, well-lit avatar image
- Ensure the audio has minimal background noise
- Make the prompt describe the character very specifically

---

## Quick Reference Card

```bash
# 1. Fresh instance setup
bash scripts/bootstrap.sh

# 2. Quick test (10s video, ~10 min)
bash scripts/run_10s_test.sh

# 3. Full production video (55s, ~41 min)
bash scripts/run_full.sh

# 4. Custom audio/image
# Edit inputs/input_avatar_full.json, then:
bash scripts/run_full.sh

# 5. View output
ls -lh outputs/full_video/
# Use the highest-numbered video_continue_N.mp4
```

---

*Pipeline built on [LongCat-Video-Avatar 1.5](https://github.com/meituan-longcat/LongCat-Video) by Meituan LongCat Team.*
