# Skaldr

**A fully local, end-to-end AI story-to-video pipeline for vertical audio stories (YouTube, TikTok, Reels).**

Skaldr writes the script, generates every scene as an image, optionally animates them, narrates the whole thing with a cloned voice, and assembles the final MP4 — all on your own machine. No cloud video APIs, no subscription art services, no uploaded training data.

---

## Pipeline

```
   ┌────────────────┐       ┌──────────────────┐
   │ episode_agent  │ ────► │ Scene JSON + txt │
   │  (LLM)         │       │ (episode script) │
   └────────────────┘       └─────┬────────────┘
                                  │
                                  ▼
   ┌────────────────────────────────────────────┐
   │ generate_images.py  →  ComfyUI (JuggXL)    │
   │  scene prompts → PNG per scene             │
   └────────────────┬───────────────────────────┘
                    │
                    ▼ (optional)
   ┌────────────────────────────────────────────┐
   │ wan_video.py  →  ComfyUI (Wan 2.2 I2V)     │
   │  PNG per scene → MP4 clip per scene        │
   └────────────────┬───────────────────────────┘
                    │
                    ▼
   ┌────────────────────────────────────────────┐
   │ youtube_assembler.py                        │
   │  VoxCPM2 narration + ffmpeg                 │
   │  → final vertical <stem>_youtube.mp4        │
   └────────────────────────────────────────────┘
```

Four stages, all Python, all local. Run them individually or with the included launcher.

---

## What each stage does

**1. `episode_agent.py`** — takes a loose prompt or premise, uses an LLM to break it into scenes (hook, body scenes, outro) with visual descriptions, narration lines, and metadata. Outputs `episodes/<stem>.txt` + `<stem>.json`.

**2. `generate_images.py`** — reads the scene JSON, submits each scene prompt to a running ComfyUI instance with the JuggernautXL workflow (`workflows/saga_images.json`). Includes FaceDetailer and 4x-UltraSharp upscale by default. Writes one 768x1280 PNG per scene into `episodes/<stem>/images/`.

**3. `wan_video.py`** *(optional, slow — ~5–10 min per clip on a 4090)* — takes each PNG and animates it via Wan 2.2 I2V (`workflows/wan_i2v.json`), two-pass high-noise/low-noise sampling. Produces ~5.5s MP4 clips per scene at 400x640 @ 20fps. Adds subtle cinematic motion (push-ins, wind, embers). If skipped, the assembler uses static images with Ken-Burns style pans.

**4. `youtube_assembler.py`** — generates narration for every line using [VoxCPM2](https://github.com/modelscope/voxcpm) voice cloning/description, stitches everything with ffmpeg, adds the clips (animated or static), and outputs a vertical `<stem>_youtube.mp4`. Auto-detects whether animated clips exist.

**Also included:**
- `loremaster.py` — character appearance extractor. Reads NPC/character JSONs, writes a `character_appearances.json` so image prompts stay visually consistent across episodes.
- `lore_rag.py` — ChromaDB-backed local RAG over story lore (MiniLM embeddings, fully local).
- `video_assembler.py` — legacy fallback using Microsoft Edge TTS + Ken-Burns static images (no VoxCPM2 needed).

---

## Requirements

### System
- **Python 3.10+**
- **ffmpeg** on PATH
- **ComfyUI** running locally at `http://127.0.0.1:8188` — [install guide](https://github.com/comfyanonymous/ComfyUI)
- **VoxCPM2** installed ([github.com/modelscope/voxcpm](https://github.com/modelscope/voxcpm)) — required for `youtube_assembler.py`
- **NVIDIA GPU** recommended (Wan 2.2 I2V and VoxCPM2 benefit significantly from CUDA)

### ComfyUI models / custom nodes
Open the workflow JSONs in `workflows/` to see exactly what's needed. Headline items:

**For `workflows/saga_images.json` (image gen):**
- `juggernautXL_ragnarokBy.safetensors` (checkpoint)
- `4x-UltraSharp.pth` (upscaler)
- ComfyUI-Impact-Pack (FaceDetailer)

**For `workflows/wan_i2v.json` (animation):**
- Wan 2.2 I2V GGUF models (high-noise + low-noise)
- VideoHelperSuite custom nodes

### Python deps
```bash
pip install -r requirements.txt
```

---

## Setup

```bash
git clone https://github.com/diettapwater/Skaldr.git
cd Skaldr
pip install -r requirements.txt
cp .env.example .env        # then fill in your LLM API key
```

Start ComfyUI in another terminal (it needs to be running at `127.0.0.1:8188`).

## Running the pipeline

Stage by stage:

```bash
# 1. Generate an episode script
python episode_agent.py

# 2. Render scene images via ComfyUI
python generate_images.py episodes/<stem>.json

# 3. (Optional) Animate each image via Wan 2.2 I2V
python wan_video.py episodes/<stem>.json

# 4. Generate narration and assemble final MP4
python youtube_assembler.py episodes/<stem>.json
# Override the voice:
python youtube_assembler.py episodes/<stem>.json --voice "sultry British narrator, low and smooth"
```

The legacy Edge TTS pipeline (no VoxCPM2):
```bash
python video_assembler.py episodes/<stem>.json --voice en-US-GuyNeural
```

---

## Output structure

```
episodes/
  <stem>.txt              — readable episode script
  <stem>.json             — structured scene data
  <stem>/
    images/               — PNG per scene (hook, scene_01..N, outro)
    clips/                — MP4 per scene from Wan I2V (if generated)
<stem>_youtube.mp4        — final assembled video
```

---

## Configuration

### `.env` keys

| Key | Used by | Notes |
|-----|---------|-------|
| `LOREMASTER_BACKEND` | episode_agent, loremaster | `nanogpt`, `openai`, `groq`, `openrouter`, `anthropic` |
| `LOREMASTER_MODEL` | episode_agent | Optional override |
| `NANOGPT_API_KEY` / `OPENAI_API_KEY` / `GROQ_API_KEY` / `OPENROUTER_API_KEY` / `ANTHROPIC_API_KEY` | episode_agent | Match your chosen backend |
| `COMFYUI_HOST` | generate_images, wan_video | Defaults to `http://127.0.0.1:8188` |

See `.env.example`.

### Voice persona
VoxCPM2 accepts a plain-English voice description via `--voice`. Default:
`"sultry British female narrator, smooth and low, slow seductive storytelling pace, rich dark tone"`.

For voice cloning from a reference WAV, drop a 10–30s clean clip and adapt the call in `youtube_assembler.py` to pass `reference_wav_path=`.

---

## Character consistency *(experimental)*

Run `loremaster.py` over a directory of character JSONs and it will build a `character_appearances.json` map (height, hair, clothing, distinctive features). Future work: inject these descriptions automatically into each scene's image prompt so characters look the same across every episode.

---

## Troubleshooting

- **`safetensors` segfault on Windows CUDA (VoxCPM2)** — pin `safetensors==0.4.3`. `0.7.0` crashes.
- **`torch.compile` crash on Windows (VoxCPM2)** — use `optimize=False` in `VoxCPM.from_pretrained`.
- **ComfyUI custom nodes failing** — Manager → Update All after long gaps.
- **Unicode in episode scripts breaks ffmpeg filter graphs** — em-dashes (`—`) corrupt. Prefer `-`.

---

## License

MIT — see [LICENSE](LICENSE)
