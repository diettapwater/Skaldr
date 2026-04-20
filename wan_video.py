#!/usr/bin/env python3
"""
wan_video.py - Phase 1.5: animate scene images via local Wan 2.2 I2V (ComfyUI)

Reads episode JSON + images from episodes/<stem>/images/,
animates each image using the workflows/wan_i2v.json ComfyUI workflow,
saves MP4 clips to episodes/<stem>/clips/.

Requires ComfyUI running at http://127.0.0.1:8188

Usage:
    python wan_video.py loremaster/episodes/EPISODE.json
"""

import copy
import json
import sys
import time
import urllib.request
import uuid
from pathlib import Path

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

COMFYUI_URL   = "http://127.0.0.1:8188"
WORKFLOW_PATH = Path(__file__).parent / "workflows/wan_i2v.json"

# Node IDs in workflows/wan_i2v.json
NODE_POSITIVE   = "6"   # CLIPTextEncode (motion prompt)
NODE_NEGATIVE   = "7"   # CLIPTextEncode (negative)
NODE_LOAD_IMAGE = "68"  # LoadImage (input frame)
NODE_KSAMPLER_A = "57"  # KSamplerAdvanced pass 1 (seed)
NODE_VHS_OUT    = "89"  # VHS_VideoCombine (output MP4, 20fps)

# LoRA nodes — disable bounce LoRAs for story pipeline
LORA_NODE_LOW  = "71"
LORA_NODE_HIGH = "72"
BOUNCE_LORA_SLOT = "lora_3"  # bounce_test_* is lora_3 in both nodes

# Motion prompt for fantasy story scenes
MOTION_PROMPT = (
    "cinematic slow push in, subtle atmospheric movement, "
    "hair gently moving in wind, dramatic lighting, embers floating, "
    "epic fantasy scene, photorealistic, slow motion"
)

NEGATIVE_PROMPT = "talking, fast motion, morphing, distortion, blurry, watermark"

POLL_INTERVAL = 3    # seconds between history polls
POLL_TIMEOUT  = 600  # seconds (Wan I2V is slow — 10 min budget per clip)

# ---------------------------------------------------------------------------
# ComfyUI API helpers
# ---------------------------------------------------------------------------

def _post(path: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{COMFYUI_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def _get(path: str) -> dict:
    with urllib.request.urlopen(f"{COMFYUI_URL}{path}", timeout=30) as resp:
        return json.loads(resp.read())


def _download(path: str) -> bytes:
    with urllib.request.urlopen(f"{COMFYUI_URL}{path}", timeout=120) as resp:
        return resp.read()


def check_comfyui() -> bool:
    try:
        _get("/system_stats")
        return True
    except Exception:
        return False


def upload_image(image_path: Path) -> str:
    """Upload a PNG to ComfyUI /upload/image, return the filename ComfyUI assigned."""
    boundary = uuid.uuid4().hex
    image_bytes = image_path.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{image_path.name}"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode() + image_bytes + f"\r\n--{boundary}--\r\n".encode()

    req = urllib.request.Request(
        f"{COMFYUI_URL}/upload/image",
        data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        result = json.loads(resp.read())
    return result["name"]


def submit_workflow(
    workflow: dict,
    uploaded_image_name: str,
    motion_prompt: str,
    seed: int,
    prefix: str,
) -> str:
    """Patch workflow and submit to ComfyUI. Returns prompt_id."""
    wf = copy.deepcopy(workflow)

    # Set input image
    wf[NODE_LOAD_IMAGE]["inputs"]["image"] = uploaded_image_name

    # Set motion prompt
    wf[NODE_POSITIVE]["inputs"]["text"] = motion_prompt
    wf[NODE_NEGATIVE]["inputs"]["text"]  = NEGATIVE_PROMPT

    # Set seed on first KSampler pass
    wf[NODE_KSAMPLER_A]["inputs"]["noise_seed"] = seed

    # Set output filename prefix
    wf[NODE_VHS_OUT]["inputs"]["filename_prefix"] = f"skaldr_{prefix}"

    # Disable bounce LoRAs — not appropriate for story pipeline
    for node_id in (LORA_NODE_LOW, LORA_NODE_HIGH):
        if BOUNCE_LORA_SLOT in wf[node_id]["inputs"]:
            wf[node_id]["inputs"][BOUNCE_LORA_SLOT]["on"] = False

    client_id = str(uuid.uuid4())
    result = _post("/prompt", {"prompt": wf, "client_id": client_id})
    return result["prompt_id"]


def wait_for_video(prompt_id: str) -> bytes:
    """Poll history until done, download and return MP4 bytes."""
    deadline = time.time() + POLL_TIMEOUT
    dots = 0
    while time.time() < deadline:
        history = _get(f"/history/{prompt_id}")
        if prompt_id in history:
            outputs = history[prompt_id].get("outputs", {})
            gifs = outputs.get(NODE_VHS_OUT, {}).get("gifs", [])
            if gifs:
                vid = gifs[0]
                filename  = vid["filename"]
                subfolder = vid.get("subfolder", "")
                params = f"filename={filename}&type=output"
                if subfolder:
                    params += f"&subfolder={subfolder}"
                return _download(f"/view?{params}")
        time.sleep(POLL_INTERVAL)
        dots += 1
        if dots % 10 == 0:
            elapsed = int(time.time() - (deadline - POLL_TIMEOUT))
            print(f"    ...{elapsed}s", end="", flush=True)
    raise TimeoutError(f"Job {prompt_id} did not finish within {POLL_TIMEOUT}s")

# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(episode_path: str | Path):
    episode_path = Path(episode_path)
    if not episode_path.exists():
        print(f"[!] Episode file not found: {episode_path}")
        return

    if not WORKFLOW_PATH.exists():
        print(f"[!] Workflow not found: {WORKFLOW_PATH}")
        return

    if not check_comfyui():
        print(f"[!] ComfyUI not reachable at {COMFYUI_URL} — is it running?")
        return

    workflow = json.loads(WORKFLOW_PATH.read_text(encoding="utf-8"))

    with open(episode_path, "r") as f:
        episode = json.load(f)

    stem       = episode_path.stem
    image_dir  = episode_path.parent / stem / "images"
    clips_dir  = episode_path.parent / stem / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    title  = episode.get("episode_title", stem)
    scenes = sorted(episode.get("scenes", []), key=lambda s: s.get("scene_number", 0))

    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"  Workflow: {WORKFLOW_PATH.name}")
    print(f"  Images:   {image_dir}")
    print(f"  Clips:    {clips_dir}")
    print(f"{'='*60}\n")

    def _animate(name: str, seed: int) -> None:
        clip_path  = clips_dir / f"{name}.mp4"
        image_path = image_dir / f"{name}.png"

        if clip_path.exists():
            print(f"  [{name}] clip exists, skipping")
            return

        if not image_path.exists():
            print(f"  [{name}] image missing, skipping (run generate_images.py first)")
            return

        print(f"  [{name}] uploading image...", end="", flush=True)
        try:
            img_name  = upload_image(image_path)
            prompt_id = submit_workflow(workflow, img_name, MOTION_PROMPT, seed, name)
            print(f" submitted ({prompt_id[:8]}...) generating", end="", flush=True)
            video_bytes = wait_for_video(prompt_id)
            clip_path.write_bytes(video_bytes)
            print(f" saved ({len(video_bytes) // 1024}KB)")
        except TimeoutError as e:
            print(f"\n  [{name}] TIMEOUT: {e}")
        except Exception as e:
            print(f"\n  [{name}] ERROR: {e}")

    # Hook
    if (image_dir / "hook.png").exists():
        print("[*] Animating hook...")
        _animate("hook", seed=1000)

    # Scenes
    for scene in scenes:
        n = scene.get("scene_number", 0)
        print(f"[*] Animating scene {n}...")
        _animate(f"scene_{n:02d}", seed=2000 + n)

    # Outro
    if (image_dir / "outro.png").exists():
        print("[*] Animating outro...")
        _animate("outro", seed=9999)

    print(f"\n[+] Done. Clips in: {clips_dir}")
    print("    Run youtube_assembler.py next to assemble with narration.")

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python wan_video.py <episode.json>")
        sys.exit(1)
    run(sys.argv[1])
