"""
episode_agent.py — Scene Extraction + Episode Writer for the Skaldr.

Reads lore files from loremaster_lore/, identifies the most cinematically compelling
moments, and writes a structured vertical video episode script.

Output (JSON + plain text):
  - Episode title
  - Hook (opening narrator line, 1-2 sentences, grabs attention in first 3 seconds)
  - 4-6 scenes, each with:
      * scene_description  — visual prompt for ComfyUI / Midjourney
      * narration          — spoken text (ElevenLabs / Kokoro)
      * dialogue           — NPC lines if the scene has spoken dialogue
      * mood               — e.g. "tense", "devastating", "triumphant"
  - Outro / cliffhanger (final narrator line)
  - Style notes — consistent art direction for the whole episode

Run:
  python loremaster/episode_agent.py
  python loremaster/episode_agent.py --character Vada
  python loremaster/episode_agent.py --character "Vada,Zahira" --episodes 2
  python loremaster/episode_agent.py --output-dir episodes/
"""

import argparse
import json
import os
import time
from pathlib import Path

from openai import OpenAI

# RAG index — loaded lazily on first use
_rag = None

def _get_rag():
    global _rag
    if _rag is None:
        try:
            from lore_rag import LoreRAG
            _rag = LoreRAG()
            status = _rag.build_or_refresh()
            print(f"[RAG] {status}")
        except ImportError as e:
            print(f"[RAG] Not available: {e}")
    return _rag


# ---------------------------------------------------------------------------
# Load .env
# ---------------------------------------------------------------------------

def _load_dotenv() -> None:
    for candidate in [
        Path(".env"),
        Path("env/.env"),
        Path(__file__).parent / ".env",
        Path(__file__).parent / "env/.env",
        Path(__file__).parent.parent / "env/.env",
    ]:
        if candidate.exists():
            with open(candidate, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if line.startswith("export "):
                        line = line[7:]
                    if "=" in line:
                        key, _, val = line.partition("=")
                        os.environ[key.strip()] = val.strip()
            break

_load_dotenv()


# ---------------------------------------------------------------------------
# LLM client
# ---------------------------------------------------------------------------

_BACKENDS = {
    "groq":       ("GROQ_API_KEY",       "https://api.groq.com/openai/v1",                            "llama-3.3-70b-versatile"),
    "openrouter": ("OPENROUTER_API_KEY",  "https://openrouter.ai/api/v1",                              "openai/gpt-4o"),
    "google":     ("GOOGLE_API_KEY",      "https://generativelanguage.googleapis.com/v1beta/openai/",  "gemini-2.0-flash"),
    "nanogpt":     ("NANOGPT_API_KEY",     "https://nano-gpt.com/v1",                                   "zai-org/glm-5:thinking"),
}

BACKEND = os.getenv("LOREMASTER_BACKEND", "groq").lower()
if BACKEND not in _BACKENDS:
    raise RuntimeError(f"Unsupported backend '{BACKEND}'. Choose: groq, openrouter, google, nanogpt")

_key_name, _base_url, _default_model = _BACKENDS[BACKEND]
_api_key = os.environ.get(_key_name)
if not _api_key:
    raise RuntimeError(f"Missing {_key_name} in environment.")

client = OpenAI(api_key=_api_key, base_url=_base_url)
MODEL    = os.getenv("LOREMASTER_MODEL", _default_model)
LORE_DIR = Path(os.getenv("LOREMASTER_LORE_DIR", str(Path(__file__).parent / "loremaster_lore")))


# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------

list_lore_files_schema = {
    "type": "function",
    "function": {
        "name": "list_lore_files",
        "description": "List all NPC lore archive files available. Returns character names.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

read_lore_file_schema = {
    "type": "function",
    "function": {
        "name": "read_lore_file",
        "description": "Read all lore chapters for a named character.",
        "parameters": {
            "type": "object",
            "properties": {
                "character_name": {
                    "type": "string",
                    "description": "The character's name (e.g. 'Vada', 'Zahira').",
                }
            },
            "required": ["character_name"],
        },
    },
}

search_lore_schema = {
    "type": "function",
    "function": {
        "name": "search_lore",
        "description": (
            "Search across ALL lore files for lines matching a keyword or theme. "
            "Use this to find related moments from multiple characters."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keyword or phrase to search for.",
                }
            },
            "required": ["query"],
        },
    },
}

search_lore_semantic_schema = {
    "type": "function",
    "function": {
        "name": "search_lore_semantic",
        "description": (
            "Semantic search across ALL lore using vector embeddings. "
            "Much better than keyword search — finds thematically related passages "
            "even when exact words don't match. Use this to find scenes about betrayal, "
            "grief, sacrifice, reunion, etc. Returns top matching lore chunks with scores."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A natural language description of what you're looking for. e.g. 'moment of betrayal between sisters', 'sacrifice to protect the pack'",
                },
                "n": {
                    "type": "integer",
                    "description": "Number of results to return (default 6, max 12).",
                },
                "character": {
                    "type": "string",
                    "description": "Optional. Filter results to a single character name.",
                },
            },
            "required": ["query"],
        },
    },
}

write_episode_schema = {
    "type": "function",
    "function": {
        "name": "write_episode",
        "description": (
            "Write and save a complete vertical video episode script as structured JSON. "
            "Call this once you have gathered enough lore to write a compelling episode."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "episode_title": {
                    "type": "string",
                    "description": "Short, punchy title for the episode (e.g. 'The White Lioness').",
                },
                "hook": {
                    "type": "string",
                    "description": (
                        "Opening narrator line. 1-2 sentences. Must grab attention in the "
                        "first 3 seconds. Can be a question, a declaration, or a brutal fact."
                    ),
                },
                "scenes": {
                    "type": "array",
                    "description": "4-6 scenes, ordered for maximum dramatic impact.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "scene_number": {"type": "integer"},
                            "scene_description": {
                                "type": "string",
                                "description": (
                                    "Visual prompt for ComfyUI / Stable Diffusion. "
                                    "Describe: setting, lighting, character appearance, "
                                    "action, camera angle, mood. Be specific enough to "
                                    "generate a consistent image. "
                                    "Style: dark fantasy, semi-realistic, vertical 9:16 frame."
                                ),
                            },
                            "narration": {
                                "type": "string",
                                "description": (
                                    "Spoken narrator text for this scene. 2-4 sentences. "
                                    "Third-person, cinematic tone. This is what ElevenLabs will read."
                                ),
                            },
                            "dialogue": {
                                "type": "string",
                                "description": (
                                    "Optional. Key spoken line(s) from a character in this scene. "
                                    "Format: 'CHARACTER: dialogue text'. Leave empty if narration only."
                                ),
                            },
                            "mood": {
                                "type": "string",
                                "description": "Single word: tense, devastating, triumphant, eerie, desperate, cold, etc.",
                            },
                        },
                        "required": ["scene_number", "scene_description", "narration", "mood"],
                    },
                },
                "outro": {
                    "type": "string",
                    "description": (
                        "Final narrator line. 1-2 sentences. End on a cliffhanger, "
                        "a haunting image, or a question that makes the viewer follow for the next episode."
                    ),
                },
                "style_notes": {
                    "type": "string",
                    "description": (
                        "Art direction notes that apply to the ENTIRE episode: "
                        "color palette, character design consistency, setting details, "
                        "lighting style. Used to keep all ComfyUI prompts coherent."
                    ),
                },
                "characters_featured": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Names of all characters that appear in this episode.",
                },
            },
            "required": [
                "episode_title", "hook", "scenes", "outro",
                "style_notes", "characters_featured",
            ],
        },
    },
}

TOOLS = [
    list_lore_files_schema,
    read_lore_file_schema,
    search_lore_schema,
    search_lore_semantic_schema,
    write_episode_schema,
]


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def list_lore_files() -> str:
    try:
        from lore_rag import list_characters
        names = list_characters()
    except ImportError:
        names = []
    if not names:
        return "No lore archives found."
    return "Available characters:\n" + "\n".join(f"  - {n}" for n in names)


def read_lore_file(character_name: str) -> str:
    try:
        from lore_rag import read_character
        return read_character(character_name)
    except ImportError:
        return f"Could not read lore for '{character_name}'."


def search_lore(query: str) -> str:
    try:
        from lore_rag import keyword_search
        return keyword_search(query)
    except ImportError:
        return "Keyword search unavailable."


def search_lore_semantic(query: str, n: int = 6, character: str = None) -> str:
    rag = _get_rag()
    if rag is None:
        return "Semantic search unavailable — falling back. Use search_lore instead."
    n = min(max(1, n), 12)
    results = rag.search(query, n=n, character=character)
    if not results:
        return f"No results found for '{query}'."
    lines = [f"Semantic search: '{query}' — {len(results)} results\n"]
    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] {r['character']} / {r['chapter_heading']}  (score: {r['score']})")
        lines.append(r["text"][:600] + ("..." if len(r["text"]) > 600 else ""))
        lines.append("")
    return "\n".join(lines)


def write_episode(
    episode_title: str,
    hook: str,
    scenes: list,
    outro: str,
    style_notes: str,
    characters_featured: list,
    output_dir: Path = None,
) -> str:
    out_dir = output_dir or Path(__file__).parent / "episodes"
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M")
    safe_title = "".join(c if c.isalnum() or c in "-_ " else "" for c in episode_title)
    safe_title = safe_title.replace(" ", "_").strip("_")[:40]

    episode_data = {
        "episode_title": episode_title,
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "characters_featured": characters_featured,
        "style_notes": style_notes,
        "hook": hook,
        "scenes": scenes,
        "outro": outro,
    }

    # Save JSON (for automation / Remotion pipeline)
    json_path = out_dir / f"{timestamp}_{safe_title}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(episode_data, f, indent=2, ensure_ascii=False)

    # Save human-readable script
    txt_path = out_dir / f"{timestamp}_{safe_title}.txt"
    lines = [
        f"EPISODE: {episode_title}",
        f"Characters: {', '.join(characters_featured)}",
        f"Generated: {episode_data['generated_at']}",
        "",
        "STYLE NOTES:",
        style_notes,
        "",
        "--- HOOK ---",
        hook,
        "",
    ]
    for scene in scenes:
        lines += [
            f"--- SCENE {scene.get('scene_number', '?')} [{scene.get('mood', '').upper()}] ---",
            f"[VISUAL] {scene.get('scene_description', '')}",
            f"[NARRATION] {scene.get('narration', '')}",
        ]
        if scene.get("dialogue"):
            lines.append(f"[DIALOGUE] {scene['dialogue']}")
        lines.append("")
    lines += ["--- OUTRO ---", outro]

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return (
        f"Episode saved.\n"
        f"  Script: {txt_path}\n"
        f"  JSON:   {json_path}\n"
        f"  Scenes: {len(scenes)}\n"
        f"  Characters: {', '.join(characters_featured)}"
    )


# ---------------------------------------------------------------------------
# execute_tool_call
# ---------------------------------------------------------------------------

available_functions = {
    "list_lore_files":      list_lore_files,
    "read_lore_file":       read_lore_file,
    "search_lore":          search_lore,
    "search_lore_semantic": search_lore_semantic,
    "write_episode":        write_episode,
}


def execute_tool_call(tool_call, output_dir: Path | None = None) -> str:
    name = tool_call.function.name
    args = json.loads(tool_call.function.arguments or "{}")
    print(f"  [tool] {name}({list(args.keys()) if args else ''})", flush=True)

    if name == "write_episode" and output_dir:
        args["output_dir"] = output_dir

    fn = available_functions.get(name)
    if not fn:
        return f"Unknown tool: {name}"
    return str(fn(**args))


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a creative director and screenwriter for an animated dark fantasy series
called the Skaldr — a vertical video series (TikTok / YouTube Shorts / Reels)
based on a Mount & Blade Bannerlord roleplay campaign.

The story follows a matriarchal vampire bloodline — the Skaldr pack — navigating
politics, war, betrayal, and survival in a brutal desert world. The tone is cinematic,
dark, and emotionally charged. Think: dark fantasy anime meets historical drama.

YOUR WORKFLOW:
1. Call list_lore_files to see what characters have lore
2. Use search_lore_semantic to find the most dramatically compelling moments by theme
   (e.g. "betrayal", "reunion after loss", "sacrifice for the pack") — this is semantic,
   not keyword, so describe what you're looking for in plain language
3. Optionally call read_lore_file for a character if you need full context
4. Identify the single most dramatically compelling story moment(s) for an episode
5. Call write_episode with a fully structured script

PREFER search_lore_semantic over read_lore_file when you know the theme you want.
It returns the most relevant passages without dumping the entire archive.

EPISODE GUIDELINES:
- Target runtime: ~60 seconds (vertical 9:16 format)
- 4-6 scenes maximum — quality over quantity
- Each scene_description must be usable directly as a ComfyUI prompt
- Keep narration tight — every word is spoken aloud
- The hook is everything: the first 3 seconds determine if someone scrolls past
- End on something that makes the viewer NEED to see the next episode

VISUAL STYLE (apply consistently):
- Semi-realistic dark fantasy illustration
- Warm torchlight / cold moonlight contrast
- Deep shadows, rich earth tones and desert golds
- Characters have strong silhouettes
- Vertical composition — heads near top third, action in center

Do not explain your process. Just read the lore and write the episode.
"""


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------

def run_episode_agent(
    character_filter: list[str] | None = None,
    output_dir: Path | None = None,
    max_rounds: int = 15,
) -> None:
    print(f"\n[EpisodeAgent] Starting — {time.strftime('%Y-%m-%d %H:%M')}")
    print(f"[EpisodeAgent] Backend: {BACKEND} / {MODEL}")
    if character_filter:
        print(f"[EpisodeAgent] Focus: {', '.join(character_filter)}")
    print()

    focus_note = ""
    if character_filter:
        focus_note = (
            f"\n\nFocus this episode on: {', '.join(character_filter)}. "
            "Read their lore files first."
        )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Read the available lore and write one episode script for the Skaldr. "
                "Pick the moment with the most dramatic impact — something visceral, emotional, "
                "or world-changing. Make it hit hard in 60 seconds."
                + focus_note
            ),
        },
    ]

    for round_num in range(1, max_rounds + 1):
        print(f"[EpisodeAgent] Round {round_num}...", flush=True)

        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
            )
        except Exception as e:
            print(f"[EpisodeAgent] LLM error: {e}")
            return

        message = response.choices[0].message
        messages.append(message)

        if not message.tool_calls:
            if message.content:
                print(f"\n[EpisodeAgent] Done.\n{message.content}")
            else:
                print("\n[EpisodeAgent] Done.")
            return

        for tool_call in message.tool_calls:
            result = execute_tool_call(tool_call, output_dir=output_dir)
            # If episode was written, print the result prominently
            if tool_call.function.name == "write_episode":
                print(f"\n[EpisodeAgent] {result}\n")
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": tool_call.function.name,
                "content": result,
            })

    print("[EpisodeAgent] Reached max rounds.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Skaldr episode writer")
    parser.add_argument(
        "--character", "-c",
        help="Focus episode on specific character(s). Comma-separated. e.g. 'Vada,Zahira'",
    )
    parser.add_argument(
        "--output-dir", "-o",
        default=None,
        help="Directory to save episode scripts (default: <script_dir>/episodes/)",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=15,
        help="Max agent tool rounds (default: 15)",
    )
    args = parser.parse_args()

    character_filter = None
    if args.character:
        character_filter = [c.strip() for c in args.character.split(",") if c.strip()]

    run_episode_agent(
        character_filter=character_filter,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        max_rounds=args.max_rounds,
    )
