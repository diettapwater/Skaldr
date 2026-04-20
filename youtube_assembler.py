#!/usr/bin/env python3
"""
youtube_assembler.py — Phase 2: assemble Skaldr episode into YouTube audio story MP4

Reads episode JSON + images from episodes/<stem>/images/, generates VoxCPM2 narration,
assembles static image clips with fade-to-black transitions -> final 9:16 MP4.

Requires: D:\\VoxCPM\\.venv (Python 3.11 + voxcpm + soundfile + torch)
  See installation instructions in CLAUDE.md.

Usage:
    python youtube_assembler.py loremaster/episodes/EPISODE.json
    python youtube_assembler.py loremaster/episodes/EPISODE.json --voice "young woman, warm British accent"

Voice desc examples (natural language, no parens needed):
    "deep male narrator, gravelly voice, British accent, slow dramatic storytelling pace"
    "young woman, warm and gentle, slight Irish lilt, fantasy audiobook narrator"
    "ancient elder, raspy and measured, world-weary, like a saga-teller by firelight"
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from voxcpm import VoxCPM
import soundfile as sf

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DEFAULT_VOICE = "sultry British female narrator, smooth and low, slow seductive storytelling pace, rich dark tone"

_model = None  # lazy singleton — loaded on first TTS call
FPS = 25
RESOLUTION = "1080x1920"
FADE_DURATION = 0.3

MOOD_COLORS = {
    "eerie":       "0x1a0a2e",
    "desperate":   "0x2e1a0a",
    "devastating": "0x0a1a2e",
    "triumphant":  "0x2e1f00",
    "cruel":       "0x2e0a0a",
    "cold":        "0x0a1a1a",
    "tense":       "0x1a1a0a",
    "hopeful":     "0x0a2e1a",
    "emotional":   "0x2e1a2e",
    "terrifying":  "0x1a0000",
}
DEFAULT_COLOR = "0x111111"

# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------

def tts(text: str, path: str, voice_desc: str = DEFAULT_VOICE) -> None:
    """Generate speech via VoxCPM2 Voice Design. voice_desc is plain-English description."""
    global _model
    if _model is None:
        print("  [VoxCPM] Loading model (first call — may download weights on first run)...")
        _model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False)
        print("  [VoxCPM] Model ready.")
    full_text = f"({voice_desc}){text}"
    wav = _model.generate(text=full_text, cfg_value=2.0, inference_timesteps=10)
    sf.write(path, wav, _model.tts_model.sample_rate)

# ---------------------------------------------------------------------------
# ffmpeg helpers
# ---------------------------------------------------------------------------

def probe_duration(path: str) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "error",
         "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True, check=True
    )
    return float(r.stdout.strip())


def make_placeholder(color: str, out: str) -> None:
    """Solid-color 1080x1920 PNG for missing scene images."""
    subprocess.run([
        "ffmpeg", "-y", "-f", "lavfi",
        "-i", f"color=c={color}:s={RESOLUTION}:d=1",
        "-frames:v", "1", out
    ], check=True, capture_output=True)


def make_static_clip(img: str, audio: str, out: str, duration: float) -> None:
    """Static image (scale-to-fill 1080x1920) + audio + fade in/out -> H264/AAC clip."""
    fade_out_start = max(duration - FADE_DURATION, FADE_DURATION)
    subprocess.run([
        "ffmpeg", "-y",
        "-loop", "1", "-i", img,
        "-i", audio,
        "-filter_complex",
        (
            f"[0:v]scale=1080:1920:force_original_aspect_ratio=increase,"
            f"crop=1080:1920,"
            f"fade=t=in:st=0:d={FADE_DURATION},"
            f"fade=t=out:st={fade_out_start:.3f}:d={FADE_DURATION}[v]"
        ),
        "-map", "[v]", "-map", "1:a",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "192k",
        "-r", str(FPS),
        "-shortest", "-t", str(duration + 0.15),
        out
    ], check=True, capture_output=True)


def make_animated_clip(video: str, audio: str, out: str, duration: float) -> None:
    """Wan-generated video clip (looped if needed) + audio + fade in/out -> H264/AAC clip."""
    fade_out_start = max(duration - FADE_DURATION, FADE_DURATION)
    subprocess.run([
        "ffmpeg", "-y",
        "-stream_loop", "-1", "-i", video,
        "-i", audio,
        "-filter_complex",
        (
            f"[0:v]scale=1080:1920:force_original_aspect_ratio=increase,"
            f"crop=1080:1920,"
            f"fade=t=in:st=0:d={FADE_DURATION},"
            f"fade=t=out:st={fade_out_start:.3f}:d={FADE_DURATION}[v]"
        ),
        "-map", "[v]", "-map", "1:a",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "192k",
        "-r", str(FPS),
        "-shortest", "-t", str(duration + 0.15),
        out
    ], check=True, capture_output=True)


def concat_clips(clip_paths: list[str], out: str) -> None:
    """Concatenate clips via ffmpeg concat demuxer (no re-encode)."""
    list_file = out.replace(".mp4", "_concat_list.txt")
    with open(list_file, "w") as f:
        for p in clip_paths:
            f.write(f"file '{p.replace(chr(92), '/')}'\n")
    try:
        subprocess.run([
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0",
            "-i", list_file,
            "-c", "copy", out
        ], check=True, capture_output=True)
    finally:
        if os.path.exists(list_file):
            os.remove(list_file)

# ---------------------------------------------------------------------------
# Main assembler
# ---------------------------------------------------------------------------

def assemble(episode_path: str, voice_desc: str = DEFAULT_VOICE) -> None:
    ep_file = Path(episode_path)
    ep = json.loads(ep_file.read_text(encoding="utf-8"))

    title = ep.get("episode_title", "Episode")
    images_dir = ep_file.parent / ep_file.stem / "images"
    clips_dir  = ep_file.parent / ep_file.stem / "clips"
    workdir = tempfile.mkdtemp(prefix="skaldr_yt_")
    clips: list[str] = []

    try:
        print(f"\n{'='*60}")
        print(f"  {title}")
        print(f"{'='*60}")
        print(f"  Voice:  {voice_desc}")
        print(f"  Clips:  {clips_dir} {'(found)' if clips_dir.exists() else '(none - using static images)'}")
        print(f"  Images: {images_dir}")
        print(f"  Tmp:    {workdir}\n")

        def get_wan_clip(name: str) -> str | None:
            p = clips_dir / f"{name}.mp4"
            return str(p) if p.exists() else None

        def get_image(name: str, mood: str = "") -> str:
            img_path = images_dir / f"{name}.png"
            if img_path.exists():
                return str(img_path)
            placeholder = f"{workdir}/{name}_placeholder.png"
            color = MOOD_COLORS.get(mood, DEFAULT_COLOR)
            make_placeholder(color, placeholder)
            print(f"  [{name}] image missing — using placeholder")
            return placeholder

        def make_scene_clip(name: str, text: str, mood: str = "") -> str | None:
            if not text.strip():
                return None
            audio = f"{workdir}/{name}.wav"
            tts(text, audio, voice_desc)
            dur = probe_duration(audio)
            out_clip = f"{workdir}/clip_{name}.mp4"

            wan_clip = get_wan_clip(name)
            if wan_clip:
                make_animated_clip(wan_clip, audio, out_clip, dur)
                print(f"  [{name}] {dur:.1f}s (animated)")
            else:
                img = get_image(name, mood)
                make_static_clip(img, audio, out_clip, dur)
                print(f"  [{name}] {dur:.1f}s (static)")
            return out_clip

        # Hook
        hook = ep.get("hook", "")
        if hook:
            clip = make_scene_clip("hook", hook)
            if clip:
                clips.append(clip)

        # Scenes
        for scene in sorted(ep.get("scenes", []), key=lambda s: s["scene_number"]):
            n = scene["scene_number"]
            mood = scene.get("mood", "")
            narration = scene.get("narration", "").strip()
            dialogue = scene.get("dialogue", "").strip()
            text = "  ".join(filter(None, [narration, dialogue]))
            clip = make_scene_clip(f"scene_{n:02d}", text, mood)
            if clip:
                clips.append(clip)

        # Outro
        outro = ep.get("outro", "")
        if outro:
            clip = make_scene_clip("outro", outro)
            if clip:
                clips.append(clip)

        # Concat
        stem = ep_file.stem
        out_path = str(ep_file.parent / f"{stem}_youtube.mp4")
        total = sum(probe_duration(c) for c in clips)
        print(f"\n  Concatenating {len(clips)} clips ({total:.1f}s total)...")
        concat_clips(clips, out_path)
        print(f"\n  Output: {out_path}")
        print(f"{'='*60}\n")

        if sys.platform == "win32":
            subprocess.Popen(["explorer", str(Path(out_path).parent)])
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(1)
    ep_file = args[0]
    voice_desc = DEFAULT_VOICE
    if "--voice" in args:
        idx = args.index("--voice")
        if idx + 1 >= len(args):
            print("Error: --voice requires a value")
            sys.exit(1)
        voice_desc = args[idx + 1]
    if not Path(ep_file).exists():
        print(f"File not found: {ep_file}")
        sys.exit(1)
    assemble(ep_file, voice_desc)
