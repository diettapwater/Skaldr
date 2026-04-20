#!/usr/bin/env python3
"""
video_assembler.py — assemble an episode JSON into a vertical draft .mp4

Each scene: Edge TTS narration + dialogue → colored placeholder image
            + slow Ken Burns zoom → H264 clip → concat all clips

Usage:
    python loremaster/video_assembler.py loremaster/episodes/EPISODE.json
    python loremaster/video_assembler.py loremaster/episodes/EPISODE.json --voice en-US-GuyNeural

Voices worth trying:
    en-GB-RyanNeural      — deep British male (default, cinematic)
    en-US-GuyNeural       — American male
    en-US-AriaNeural      — American female
    en-IE-ConnorNeural    — Irish male (great for fantasy)
    en-GB-SoniaNeural     — British female

Run:  pip install edge-tts
Req:  ffmpeg in PATH
"""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import edge_tts

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DEFAULT_VOICE = "en-GB-SoniaNeural"   # cinematic narrator
FPS = 25
RESOLUTION = "1080x1920"             # vertical 9:16

# Mood → dark background color for placeholder images
MOOD_COLORS = {
    "eerie":       "0x1a0a2e",   # deep purple
    "desperate":   "0x2e1a0a",   # dark amber
    "devastating": "0x0a1a2e",   # dark blue
    "triumphant":  "0x2e1f00",   # dark gold
    "cruel":       "0x2e0a0a",   # dark red
    "cold":        "0x0a1a1a",   # dark teal
    "tense":       "0x1a1a0a",   # dark olive
    "hopeful":     "0x0a2e1a",   # dark green
}
DEFAULT_COLOR = "0x111111"


# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------

async def tts(text: str, path: str, voice: str = DEFAULT_VOICE):
    comm = edge_tts.Communicate(text, voice)
    await comm.save(path)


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


def make_placeholder(color: str, out: str):
    """Solid-color 1080x1920 PNG placeholder (mood tinted)."""
    subprocess.run([
        "ffmpeg", "-y", "-f", "lavfi",
        "-i", f"color=c={color}:s={RESOLUTION}:d=1",
        "-frames:v", "1", out
    ], check=True, capture_output=True)


def make_clip(img: str, audio: str, out: str, duration: float):
    """Slow Ken Burns zoom + audio → H264/AAC clip."""
    frames = max(int(duration * FPS), FPS)   # at least 1 second of frames
    subprocess.run([
        "ffmpeg", "-y",
        "-loop", "1", "-i", img,
        "-i", audio,
        "-filter_complex",
        f"[0:v]zoompan=z='min(zoom+0.0008,1.3)':d={frames}:s={RESOLUTION}:fps={FPS}[v]",
        "-map", "[v]", "-map", "1:a",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-t", str(duration + 0.15),
        out
    ], check=True, capture_output=True)


def make_clip_from_video(video: str, audio: str, out: str, duration: float):
    """Mux a Kling video clip with TTS audio, trimmed/looped to audio duration."""
    subprocess.run([
        "ffmpeg", "-y",
        "-stream_loop", "-1", "-i", video,   # loop video if shorter than audio
        "-i", audio,
        "-vf", f"scale={RESOLUTION},setsar=1",
        "-map", "0:v", "-map", "1:a",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-t", str(duration + 0.15),
        out
    ], check=True, capture_output=True)


def concat_clips(clip_paths: list[str], out: str):
    """Concatenate clips via ffmpeg concat demuxer (no re-encode)."""
    list_file = out.replace(".mp4", "_concat_list.txt")
    with open(list_file, "w") as f:
        for p in clip_paths:
            # ffmpeg requires forward slashes
            f.write(f"file '{p.replace(chr(92), '/')}'\n")
    subprocess.run([
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", list_file,
        "-c", "copy", out
    ], check=True, capture_output=True)
    os.remove(list_file)


# ---------------------------------------------------------------------------
# Main assembler
# ---------------------------------------------------------------------------

async def assemble(episode_path: str, voice: str = DEFAULT_VOICE, use_kling: bool = False):
    ep = json.loads(Path(episode_path).read_text(encoding="utf-8"))
    title = ep.get("episode_title", "Episode")
    workdir = tempfile.mkdtemp(prefix="skaldr_")
    clips: list[str] = []

    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    print(f"  Voice:   {voice}")
    print(f"  Kling:   {'enabled' if use_kling else 'disabled (Ken Burns)'}")
    print(f"  Workdir: {workdir}\n")

    # --- Pre-generate Kling clips if requested ---
    kling_clips: dict[int, Path | None] = {}
    if use_kling:
        from dotenv import load_dotenv
        load_dotenv("env/.env")
        sys.path.insert(0, str(Path(__file__).parent))
        from kling_video_generator import generate_all_clips
        ep_path = Path(episode_path)
        assets_dir = ep_path.parent / ep_path.stem / "assets"
        print("  Generating Kling video clips...\n")
        kling_clips = await generate_all_clips(ep.get("scenes", []), assets_dir)
        print()

    # --- Hook (opening narration) ---
    hook = ep.get("hook", "")
    if hook:
        print(f"  [hook]   {hook[:60]}...")
        audio = f"{workdir}/hook.mp3"
        await tts(hook, audio, voice)
        dur = probe_duration(audio)
        img = f"{workdir}/hook.png"
        make_placeholder(DEFAULT_COLOR, img)
        clip = f"{workdir}/clip_00_hook.mp4"
        make_clip(img, audio, clip, dur)
        clips.append(clip)
        print(f"           {dur:.1f}s")

    # --- Scenes ---
    for scene in sorted(ep.get("scenes", []), key=lambda s: s["scene_number"]):
        n = scene["scene_number"]
        mood = scene.get("mood", "")
        color = MOOD_COLORS.get(mood, DEFAULT_COLOR)

        parts = []
        if scene.get("narration", "").strip():
            parts.append(scene["narration"].strip())
        if scene.get("dialogue", "").strip():
            parts.append(scene["dialogue"].strip())
        text = "  ".join(parts)
        if not text:
            print(f"  [scene {n}] (empty — skipped)")
            continue

        print(f"  [scene {n}] [{mood}]  {text[:55]}...")
        audio = f"{workdir}/scene_{n:02d}.mp3"
        await tts(text, audio, voice)
        dur = probe_duration(audio)

        clip = f"{workdir}/clip_{n:02d}.mp4"
        kling_clip = kling_clips.get(n)
        if kling_clip and kling_clip.exists():
            make_clip_from_video(str(kling_clip), audio, clip, dur)
            print(f"             {dur:.1f}s [kling]")
        else:
            img = f"{workdir}/scene_{n:02d}.png"
            make_placeholder(color, img)
            make_clip(img, audio, clip, dur)
            print(f"             {dur:.1f}s [ken burns]")
        clips.append(clip)

    # --- Outro ---
    outro = ep.get("outro", "")
    if outro:
        print(f"  [outro]  {outro[:60]}...")
        audio = f"{workdir}/outro.mp3"
        await tts(outro, audio, voice)
        dur = probe_duration(audio)
        img = f"{workdir}/outro.png"
        make_placeholder(DEFAULT_COLOR, img)
        clip = f"{workdir}/clip_99_outro.mp4"
        make_clip(img, audio, clip, dur)
        clips.append(clip)
        print(f"           {dur:.1f}s")

    # --- Concat ---
    stem = Path(episode_path).stem
    out_dir = Path(episode_path).parent
    out_path = str(out_dir / f"{stem}_draft.mp4")

    total = sum(probe_duration(c) for c in clips)
    print(f"\n  Concatenating {len(clips)} clips ({total:.1f}s total)...")
    concat_clips(clips, out_path)
    print(f"\n  Output: {out_path}")
    print(f"{'='*60}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(1)

    ep_file = args[0]
    voice = DEFAULT_VOICE
    use_kling = "--use-kling" in args
    if "--voice" in args:
        voice = args[args.index("--voice") + 1]

    if not Path(ep_file).exists():
        print(f"File not found: {ep_file}")
        sys.exit(1)

    asyncio.run(assemble(ep_file, voice, use_kling))
