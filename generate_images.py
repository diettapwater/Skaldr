#!/usr/bin/env python3
"""
generate_images.py - Phase 1: generate AI scene images for a Skaldr episode

Reads episode JSON, builds image prompts from scene_description fields,
submits them to local ComfyUI (workflows/saga_images.json workflow), saves output
images to episodes/<stem>/images/, then opens the folder for review.

Requires ComfyUI running at http://127.0.0.1:8188

Usage:
    python generate_images.py loremaster/episodes/EPISODE.json
"""

import copy
import json
import os
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

COMFYUI_URL = "http://127.0.0.1:8188"
WORKFLOW_PATH = Path(__file__).parent / "workflows/saga_images.json"

# Node IDs in workflows/saga_images.json
NODE_POSITIVE = "6"   # CLIPTextEncode (positive)
NODE_NEGATIVE  = "5"  # CLIPTextEncode (negative)
NODE_KSAMPLER  = "4"  # KSampler (seed)
NODE_SAVE      = "24" # SaveImage (filename_prefix)

QUALITY_PREFIX = (
    "HDR, 8K, masterpiece, best quality, amazing quality, high resolution, "
    "highly detailed face and eyes, intricate details, dynamic lighting, "
    "volumetric fog, cinematic composition, sharp focus"
)

STYLE_SUFFIX = (
    "medieval Viking setting, warrior women in chainmail bikini armor, "
    "photorealistic, cinematic photography, shot on ARRI Alexa, "
    "dramatic chiaroscuro lighting, hyperrealistic skin and fabric detail, "
    "epic fantasy film still, vertical 9:16 composition"
)

NEGATIVE_PROMPT = (
    "bad quality, worst quality, worst detail, sketch, censored, watermark, "
    "signature, artist name, text, letters, words, writing, captions, subtitles, "
    "logo, cartoon, anime, illustration, painting, drawing, digital art, "
    "blurry, low quality, duplicate, deformed, plastic skin, overexposed, "
    "flat lighting, stock photo, animal head, monster head, lion head, beast features"
)

POLL_INTERVAL = 2   # seconds between history polls
POLL_TIMEOUT  = 300 # seconds before giving up

# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def build_prompt(description: str, style_notes: str, is_hook: bool = False) -> str:
    base = f"Dramatic fantasy title card scene: {description}" if is_hook else description
    style = style_notes.rstrip(".") + ". " if style_notes else ""
    return f"{QUALITY_PREFIX}, {style}{base}, {STYLE_SUFFIX}"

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
    with urllib.request.urlopen(f"{COMFYUI_URL}{path}", timeout=60) as resp:
        return resp.read()


def check_comfyui() -> bool:
    try:
        _get("/system_stats")
        return True
    except Exception:
        return False


def submit_workflow(workflow: dict, prompt: str, negative: str, seed: int, name: str) -> str:
    """Patch workflow with prompt/seed/name, submit to ComfyUI, return prompt_id."""
    wf = copy.deepcopy(workflow)
    wf[NODE_POSITIVE]["inputs"]["text"] = prompt
    wf[NODE_NEGATIVE]["inputs"]["text"]  = negative
    wf[NODE_KSAMPLER]["inputs"]["seed"]  = seed
    wf[NODE_SAVE]["inputs"]["filename_prefix"] = f"skaldr_{name}"

    client_id = str(uuid.uuid4())
    result = _post("/prompt", {"prompt": wf, "client_id": client_id})
    return result["prompt_id"]


def wait_for_image(prompt_id: str) -> bytes:
    """Poll /history until job done, then download and return the saved image bytes."""
    deadline = time.time() + POLL_TIMEOUT
    while time.time() < deadline:
        history = _get(f"/history/{prompt_id}")
        if prompt_id in history:
            outputs = history[prompt_id].get("outputs", {})
            images = outputs.get(NODE_SAVE, {}).get("images", [])
            if images:
                img = images[0]
                filename = img["filename"]
                subfolder = img.get("subfolder", "")
                params = f"filename={filename}&type=output"
                if subfolder:
                    params += f"&subfolder={subfolder}"
                return _download(f"/view?{params}")
        time.sleep(POLL_INTERVAL)
    raise TimeoutError(f"ComfyUI job {prompt_id} did not finish within {POLL_TIMEOUT}s")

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

    episode_title = episode.get("episode_title", "untitled")
    style_notes   = episode.get("style_notes", "")
    hook          = episode.get("hook", "")
    scenes        = sorted(episode.get("scenes", []), key=lambda s: s.get("scene_number", 0))

    stem      = episode_path.stem
    image_dir = episode_path.parent / stem / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  {episode_title}")
    print(f"  Workflow: {WORKFLOW_PATH.name}")
    print(f"  Output:   {image_dir}")
    print(f"{'='*60}\n")

    def _gen(name: str, prompt: str, seed: int) -> None:
        image_path = image_dir / f"{name}.png"
        if image_path.exists():
            print(f"  [{name}] exists, skipping")
            return
        print(f"  [{name}] submitting...", end="", flush=True)
        try:
            prompt_id = submit_workflow(workflow, prompt, NEGATIVE_PROMPT, seed, name)
            img_bytes = wait_for_image(prompt_id)
            image_path.write_bytes(img_bytes)
            print(f" saved ({len(img_bytes) // 1024}KB)")
        except TimeoutError as e:
            print(f"\n  [{name}] TIMEOUT: {e}")
        except Exception as e:
            print(f"\n  [{name}] ERROR: {e}")

    if hook:
        print(f"[*] Hook image...")
        _gen("hook", build_prompt(hook, style_notes, is_hook=True), seed=0)

    for scene in scenes:
        n           = scene.get("scene_number", 0)
        description = scene.get("scene_description", "")
        if not description:
            print(f"[*] Scene {n}: no description, skipping")
            continue
        print(f"[*] Scene {n}...")
        _gen(f"scene_{n:02d}", build_prompt(description, style_notes), seed=n)

    outro = episode.get("outro", "")
    if outro:
        print(f"[*] Outro image...")
        _gen("outro", build_prompt(outro, style_notes, is_hook=True), seed=99)

    print(f"\n[+] Done. Images in: {image_dir}")

    if sys.platform == "win32":
        os.startfile(image_dir)
    elif sys.platform == "darwin":
        subprocess.run(["open", image_dir])
    else:
        subprocess.run(["xdg-open", image_dir])

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python generate_images.py <episode.json>")
        sys.exit(1)
    run(sys.argv[1])
