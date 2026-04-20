"""
AutonomousLoremaster — An autonomous background historian and memory manager
for RPG save-data.

Flow:
  1. Watchdog monitors a directory for JSON file changes.
  2. On change, Claude (claude-opus-4-6) semantically evaluates whether the
     current narrative arc has naturally concluded.
  3. If concluded: Claude generates a dense third-person narrative summary.
  4. The summary is embedded and stored in ChromaDB (RAG).
  5. The summary is appended as a new chapter to a per-NPC plain-text lore
     file in LORE_DIR — the original JSON is never modified.
  6. On future conversations, relevant past summaries are retrieved via RAG
     and noted in the lore file.
"""

import argparse
import json
import os
import time
import threading
import hashlib
from pathlib import Path
from typing import Optional

# Load .env file if present (searches current dir and env/ subfolder)
def _load_dotenv() -> None:
    for candidate in [Path(".env"), Path("env/.env"), Path(__file__).parent / ".env", Path(__file__).parent / "env/.env", Path(__file__).parent.parent / "env/.env"]:
        if candidate.exists():
            with open(candidate, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    # strip optional leading "export "
                    if line.startswith("export "):
                        line = line[7:]
                    if "=" in line:
                        key, _, val = line.partition("=")
                        os.environ.setdefault(key.strip(), val.strip())
            break

_load_dotenv()

import anthropic
import chromadb
from chromadb.utils import embedding_functions
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler, FileModifiedEvent

try:
    import openai as _openai_mod
    _OPENAI_AVAILABLE = True
except ImportError:
    _OPENAI_AVAILABLE = False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Only one file is processed at a time — prevents rate limit storms.
_API_SEMAPHORE = threading.Semaphore(1)

WATCH_DIR = os.getenv("LOREMASTER_WATCH_DIR", "./rpg_saves")
CHROMA_DIR = os.getenv("LOREMASTER_CHROMA_DIR", "./loremaster_db")
LORE_DIR = os.getenv("LOREMASTER_LORE_DIR", str(Path(__file__).parent / "loremaster_lore"))

# Backend selection: anthropic | groq | openrouter | google
BACKEND = os.getenv("LOREMASTER_BACKEND", "anthropic").lower()

_DEFAULT_MODELS = {
    "anthropic":  "claude-opus-4-6",
    "groq":       "llama-3.3-70b-versatile",
    "openrouter": "anthropic/claude-opus-4-6",
    "google":     "gemini-2.0-flash",
}
MODEL = os.getenv("LOREMASTER_MODEL", _DEFAULT_MODELS.get(BACKEND, "claude-opus-4-6"))

_OPENAI_BASE_URLS = {
    "groq":       "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "google":     "https://generativelanguage.googleapis.com/v1beta/openai/",
    "nanogpt":    "https://nano-gpt.com/api/v1",
}

# Minimum number of messages before arc evaluation is triggered.
MIN_MESSAGES_FOR_EVAL = 6

# How many top RAG results to inject into the active context.
RAG_TOP_K = 3


# ---------------------------------------------------------------------------
# LLM backend abstraction
# ---------------------------------------------------------------------------

class LLMBackend:
    """Common interface for all LLM providers."""

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> str:
        raise NotImplementedError


class AnthropicBackend(LLMBackend):
    """Anthropic Claude via the official SDK (supports extended thinking)."""

    def __init__(self, api_key: str, model: str) -> None:
        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model

    def complete(self, system: str, user: str, max_tokens: int = 5000) -> str:
        # Extended thinking requires max_tokens > budget_tokens.
        budget = 5000
        effective_max = max(max_tokens, budget + 512)
        response = self._client.messages.create(
            model=self._model,
            max_tokens=effective_max,
            thinking={"type": "enabled", "budget_tokens": budget},
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        for block in response.content:
            if block.type == "text":
                return block.text
        return ""


class OpenAICompatibleBackend(LLMBackend):
    """Groq, OpenRouter, or Google via their OpenAI-compatible endpoints."""

    def __init__(self, api_key: str, model: str, base_url: str) -> None:
        if not _OPENAI_AVAILABLE:
            raise RuntimeError(
                "openai package is required for this backend. Run: pip install openai"
            )
        self._client = _openai_mod.OpenAI(api_key=api_key, base_url=base_url)
        self._model = model

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return response.choices[0].message.content or ""


def build_backend() -> LLMBackend:
    """Construct the configured LLM backend from environment variables."""
    if BACKEND == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("Missing ANTHROPIC_API_KEY environment variable.")
        return AnthropicBackend(api_key, MODEL)

    if BACKEND in _OPENAI_BASE_URLS:
        env_key_names = {
            "groq":       "GROQ_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
            "google":     "GOOGLE_API_KEY",
            "nanogpt":    "NANOGPT_API_KEY",
        }
        env_var = env_key_names[BACKEND]
        api_key = os.getenv(env_var)
        if not api_key:
            raise RuntimeError(f"Missing {env_var} environment variable.")
        return OpenAICompatibleBackend(api_key, MODEL, _OPENAI_BASE_URLS[BACKEND])

    raise RuntimeError(
        f"Unknown backend '{BACKEND}'. Choose: anthropic, groq, openrouter, google, nanogpt"
    )


# ---------------------------------------------------------------------------
# ChromaDB setup
# ---------------------------------------------------------------------------

def get_chroma_collection(chroma_dir: str) -> chromadb.Collection:
    """Return (or create) the persistent ChromaDB collection."""
    client = chromadb.PersistentClient(path=chroma_dir)
    ef = embedding_functions.DefaultEmbeddingFunction()
    collection = client.get_or_create_collection(  # type: ignore[arg-type]
        name="lore_archive",
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


# ---------------------------------------------------------------------------
# Claude helpers
# ---------------------------------------------------------------------------

def evaluate_arc_conclusion(
    backend: LLMBackend,
    conversation: list[dict],
) -> bool:
    """
    Ask the LLM whether the current conversation represents a naturally
    concluded narrative arc.  Returns True if concluded, False otherwise.
    """
    formatted = "\n".join(
        msg if isinstance(msg, str) else f"[{msg['Speaker']}]: {msg['Text']}"
        for msg in conversation
    )
    result = backend.complete(
        system=(
            "You are a narrative analyst for an RPG. "
            "Your only job is to determine whether the current conversation "
            "represents a completed narrative arc — meaning the scene has "
            "reached a natural stopping point (e.g., a quest concluded, a "
            "deal was struck, the player departed, a revelation was made). "
            "Reply with exactly one word: CONCLUDED or ONGOING."
        ),
        user=f"Analyze this conversation and determine if it is CONCLUDED or ONGOING:\n\n{formatted}",
        max_tokens=64,
    )
    return "CONCLUDED" in result.upper()


def summarize_conversation(
    backend: LLMBackend,
    conversation: list[dict],
    npc_name: str,
    max_tokens: int = 2000,
) -> str:
    """
    Generate a dense, third-person narrative summary of the conversation,
    preserving critical permanent state changes.
    """
    formatted = "\n".join(
        msg if isinstance(msg, str) else f"[{msg['Speaker']}]: {msg['Text']}"
        for msg in conversation
    )
    return backend.complete(
        system=(
            "You are an expert lore archivist for an RPG world. "
            "Write a dense, third-person narrative summary of the provided "
            "conversation. Prioritize preserving:\n"
            "  - Promises, debts, or agreements made\n"
            "  - Physical injuries or permanent state changes\n"
            "  - Quests accepted, completed, or failed\n"
            "  - Key revelations or lore disclosed\n"
            "  - Items exchanged\n"
            "Omit idle chatter. Write in past tense. Be specific and factual."
        ),
        user=f"Summarize this conversation between the Player and {npc_name}:\n\n{formatted}",
        max_tokens=max_tokens,
    )


def _parse_section(text: str, start_marker: str, end_marker: str) -> str:
    """Extract content between two ===MARKER=== headers."""
    start = text.find(start_marker)
    if start == -1:
        return ""
    start += len(start_marker)
    end = text.find(end_marker, start)
    if end == -1:
        end = len(text)
    return text[start:end].strip()


def extract_appearance(
    backend: "LLMBackend",
    conversation: list,
    npc_name: str,
    char_description: str = "",
) -> dict | None:
    """
    Extract a physical appearance profile for image generation.
    Returns {"description": <prose>, "sd_prompt": <tags>} or None if no visual data.
    """
    formatted = "\n".join(
        msg if isinstance(msg, str) else f"[{msg['Speaker']}]: {msg['Text']}"
        for msg in conversation
    )
    has_desc = bool(char_description.strip())
    primary_block = (
        f"PRIMARY SOURCE — Character Description field (copy EVERY field verbatim):\n"
        f"{char_description}\n"
    ) if has_desc else "PRIMARY SOURCE — No existing description field; rely on conversation evidence.\n"

    result = backend.complete(
        system=(
            "You are converting character data into two image-generation formats. "
            "The PRIMARY SOURCE is the Character Description field. When it contains structured lines "
            "like 'Hair:', 'Skin Color:', 'Eye Color:', 'Height:', 'Body Type:', 'Breast Size:', "
            "'Battle Attire:', 'Civilian Attire:', 'Additional features:' — you MUST preserve EVERY "
            "value exactly as written. Do not summarize, do not paraphrase, do not omit, do not invent. "
            "Use the conversation only if the description field is missing fields. "
            "If a character has a metaphorical title (e.g. 'White Lioness'), describe them as a human "
            "with no animal features.\n\n"
            "Produce exactly two outputs using these exact headers:\n\n"
            "===DESCRIPTION===\n"
            "A single dense prose paragraph (200+ words) covering EVERY visual detail from the source: "
            "age, hair (color/length/style/texture), eyes (color/shape), skin tone, height, build, "
            "breast size, every piece of clothing/armor/weapons (both battle and civilian if listed), "
            "jewelry, scars/tattoos/piercings, makeup/warpaint, scent/aura details. Natural prose, no "
            "bullet points.\n\n"
            "===SD_PROMPT===\n"
            "A comma-separated tag list ready for Stable Diffusion / SDXL, ordered roughly: "
            "(subject + age), (hair tags), (eye tags), (skin/body tags), (face/makeup tags), "
            "(outfit tags — battle attire primary, with '(civilian alt: ...)' appended if applicable), "
            "(accessories), (weapons), (lighting/mood tags). Use booru-style compact tags. No prose.\n\n"
            "===END===\n\n"
            "If the description field AND conversation contain no visual data at all, reply with "
            "exactly: INSUFFICIENT_DATA"
        ),
        user=(
            f"Character: {npc_name}\n\n"
            f"{primary_block}\n"
            f"SECONDARY SOURCE — Conversation (supplement only if description is missing a field):\n{formatted}"
        ),
        max_tokens=8000,
    )

    result = result.strip()
    if "INSUFFICIENT_DATA" in result and len(result) < 50:
        return None

    description = _parse_section(result, "===DESCRIPTION===", "===SD_PROMPT===")
    sd_prompt = _parse_section(result, "===SD_PROMPT===", "===END===")

    if len(description) < 50 or len(sd_prompt) < 20:
        return None
    return {"description": description, "sd_prompt": sd_prompt}


def update_appearance_file(lore_dir: str, npc_name: str, appearance: dict) -> None:
    """
    Upsert the character's appearance entry in character_appearances.json.
    Entry format: {"description": <prose>, "sd_prompt": <tags>}.
    Only updates if the new entry has more total content than the existing one.
    """
    appearances_path = Path(lore_dir) / "character_appearances.json"

    data: dict = {}
    if appearances_path.exists():
        try:
            data = json.loads(appearances_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {}

    existing = data.get(npc_name)
    new_len = len(appearance.get("description", "")) + len(appearance.get("sd_prompt", ""))
    if isinstance(existing, dict):
        existing_len = len(existing.get("description", "")) + len(existing.get("sd_prompt", ""))
    elif isinstance(existing, str):
        existing_len = len(existing)
    else:
        existing_len = 0

    if new_len > existing_len:
        data[npc_name] = appearance
        appearances_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"[Loremaster] Appearance updated for {npc_name} in character_appearances.json")
    else:
        print(f"[Loremaster] Appearance for {npc_name} unchanged (existing is richer).")


def retrieve_relevant_lore(
    collection: chromadb.Collection,
    query_text: str,
    top_k: int = RAG_TOP_K,
) -> list[str]:
    """
    Query ChromaDB for summaries relevant to the current conversation context.
    Returns a list of summary strings.
    """
    count = collection.count()
    if count == 0:
        return []
    results = collection.query(
        query_texts=[query_text],
        n_results=min(top_k, count),
    )
    documents = results.get("documents", [[]])[0]
    return documents


# ---------------------------------------------------------------------------
# JSON file operations
# ---------------------------------------------------------------------------

def load_conversation_file(file_path: str) -> dict:
    """Load a JSON save file and return its contents."""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_saga_chapters(save_file_path: str, npc_name: str) -> list[dict]:
    """
    Load archived saga chapters for an NPC from the save slot's ChatSyncSagas
    folder. Returns a list of {chapter: int, content: str} dicts, or [] if none.
    """
    slot_dir = Path(save_file_path).parent
    sagas_path = slot_dir / "ChatSyncSagas" / f"{npc_name}.json"
    if not sagas_path.exists():
        return []
    try:
        data = json.loads(sagas_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        print(f"[Loremaster] Could not read saga file {sagas_path}: {e}")
        return []
    chapters = data.get("chapters", [])
    return [c for c in chapters if isinstance(c, dict) and c.get("content")]


def sync_saga_chapters(
    lore_dir: str,
    npc_name: str,
    chapters: list[dict],
    collection: chromadb.Collection,
    save_file_path: str,
) -> int:
    """
    Ensure every archived saga chapter is present in both the NPC's lore .txt
    and ChromaDB. Returns the number of chapters newly ingested this call.
    Idempotent — chapters already present (by saga-chapter marker) are skipped.
    """
    if not chapters:
        return 0

    safe_name = "".join(c if c not in r'\/:*?"<>|' else "_" for c in npc_name)
    lore_path = Path(lore_dir) / f"{safe_name}.txt"
    existing_text = lore_path.read_text(encoding="utf-8") if lore_path.exists() else ""

    ingested = 0
    for ch in chapters:
        ch_num = ch.get("chapter")
        content = (ch.get("content") or "").strip()
        if not content or ch_num is None:
            continue

        marker = f"== Saga Chapter {ch_num} =="
        if marker in existing_text:
            continue  # already synced

        block = f"\n{marker}\n{content}\n"
        with open(lore_path, "a", encoding="utf-8") as f:
            f.write(block)
        existing_text += block

        doc_id = hashlib.sha256(
            f"saga:{save_file_path}:{npc_name}:{ch_num}".encode()
        ).hexdigest()[:16]
        collection.upsert(
            ids=[doc_id],
            documents=[content],
            metadatas=[{
                "source_file": Path(save_file_path).name,
                "npc": npc_name,
                "saga_chapter": ch_num,
            }],
        )
        ingested += 1

    if ingested:
        print(f"[Loremaster] Synced {ingested} saga chapter(s) into {lore_path.name}")
    else:
        print(f"[Loremaster] All {len(chapters)} saga chapter(s) already synced for {npc_name}")
    return ingested


def append_to_lore_file(
    lore_dir: str,
    npc_name: str,
    summary: str,
    relevant_lore: list[str],
) -> None:
    """
    Append a new chapter to the NPC's plain-text lore file.
    The original JSON save file is never touched.
    """
    # Sanitize NPC name for use as a filename.
    safe_name = "".join(c if c not in r'\/:*?"<>|' else "_" for c in npc_name)
    lore_path = Path(lore_dir) / f"{safe_name}.txt"

    # Count existing chapters so we can number the new one.
    chapter_num = 1
    if lore_path.exists():
        text = lore_path.read_text(encoding="utf-8")
        chapter_num = text.count("== Chapter ") + 1

    timestamp = time.strftime("%Y-%m-%d %H:%M")
    lines = [
        f"\n== Chapter {chapter_num} — {timestamp} ==\n",
        summary,
    ]

    if relevant_lore:
        lines.append("\n-- Related Lore --")
        for entry in relevant_lore:
            lines.append(f"  * {entry}")

    lines.append("")  # trailing newline

    with open(lore_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"[Loremaster] Chapter {chapter_num} appended to {lore_path.name}")


# ---------------------------------------------------------------------------
# Core orchestration
# ---------------------------------------------------------------------------

def process_file(
    file_path: str,
    backend: LLMBackend,
    collection: chromadb.Collection,
    lore_dir: str = LORE_DIR,
) -> None:
    """
    Main processing pipeline for a modified JSON save file.
    """
    print(f"[Loremaster] Detected change: {Path(file_path).name}")

    try:
        data = load_conversation_file(file_path)
    except (json.JSONDecodeError, OSError) as e:
        print(f"[Loremaster] Could not read {file_path}: {e}")
        return

    conversation: list[dict] = data.get("ConversationHistory", [])

    # Filter out existing archive entries — only evaluate real dialogue.
    def _is_archive(msg) -> bool:
        if isinstance(msg, str):
            return msg.startswith("System: [MEMORY ARCHIVE]")
        return msg.get("Text", "").startswith("[MEMORY ARCHIVE]")

    real_dialogue = [msg for msg in conversation if not _is_archive(msg)]

    if len(real_dialogue) < MIN_MESSAGES_FOR_EVAL:
        print(
            f"[Loremaster] Only {len(real_dialogue)} messages — "
            f"waiting for at least {MIN_MESSAGES_FOR_EVAL}."
        )
        return

    print(f"[Loremaster] Queued: {Path(file_path).name} — waiting for API slot...")
    with _API_SEMAPHORE:
        try:
            # Step 1: Semantic arc evaluation.
            print(f"[Loremaster] Evaluating arc: {Path(file_path).name}")
            concluded = evaluate_arc_conclusion(backend, real_dialogue)

            if not concluded:
                print("[Loremaster] Arc is ONGOING — no action taken.")
                return

            print("[Loremaster] Arc CONCLUDED — beginning archival workflow.")

            # Step 2: Summarize the conversation.
            npc_name = data.get("NPCName") or data.get("Name", "Unknown NPC")
            summary = summarize_conversation(backend, real_dialogue, npc_name)
            print(f"[Loremaster] Summary generated ({len(summary)} chars).")

            # Step 2.5: Extract physical appearance for image generation.
            char_description = data.get("CharacterDescription", "")
            appearance = extract_appearance(backend, real_dialogue, npc_name, char_description)
            if appearance:
                update_appearance_file(lore_dir, npc_name, appearance)

            # Step 3: Store summary as vector embedding in ChromaDB.
            doc_id = hashlib.sha256(
                f"{file_path}:{summary[:64]}".encode()
            ).hexdigest()[:16]

            collection.upsert(
                ids=[doc_id],
                documents=[summary],
                metadatas=[{"source_file": Path(file_path).name, "npc": npc_name}],
            )
            print(f"[Loremaster] Summary stored in vector DB (id={doc_id}).")

            # Step 4: Retrieve relevant historical lore.
            recent_text = " ".join(
                msg if isinstance(msg, str) else msg.get("Text", "")
                for msg in real_dialogue[-4:]
            )
            relevant_lore = retrieve_relevant_lore(collection, recent_text)

            # Step 5: Append summary to the NPC's lore file (JSON is never modified).
            append_to_lore_file(lore_dir, npc_name, summary, relevant_lore)

        except Exception as e:
            print(f"[Loremaster] Error processing {Path(file_path).name}: {e}")


# ---------------------------------------------------------------------------
# One-shot processing (--file mode)
# ---------------------------------------------------------------------------

def process_file_once(
    file_path: str,
    backend: LLMBackend,
    collection: chromadb.Collection,
    lore_dir: str = LORE_DIR,
) -> None:
    """
    Process a single file immediately — no change detection, no message
    threshold, no arc evaluation. Summarizes the full conversation history.
    """
    print(f"[Loremaster] One-shot processing: {Path(file_path).name}")

    try:
        data = load_conversation_file(file_path)
    except (json.JSONDecodeError, OSError) as e:
        print(f"[Loremaster] Could not read {file_path}: {e}")
        return

    conversation = data.get("ConversationHistory", [])
    npc_name = data.get("NPCName") or data.get("Name", "Unknown NPC")

    # Pull every archived saga chapter for this NPC and sync any missing ones
    # into the lore file + ChromaDB before processing the current session.
    saga_chapters = load_saga_chapters(file_path, npc_name)
    if saga_chapters:
        print(f"[Loremaster] Found {len(saga_chapters)} archived saga chapter(s) for {npc_name}.")
        sync_saga_chapters(lore_dir, npc_name, saga_chapters, collection, file_path)

    if not conversation and not saga_chapters:
        print("[Loremaster] No conversation history or saga chapters found.")
        return

    # Build a combined narrative context from saga chapters + current conversation.
    # Used for appearance extraction so every visual detail ever recorded is in scope.
    saga_context: list = []
    for ch in saga_chapters:
        saga_context.append(f"[Saga Chapter {ch.get('chapter')}]: {ch.get('content', '')}")
    combined_context = saga_context + list(conversation)

    if conversation:
        print(f"[Loremaster] Found {len(conversation)} current messages. Summarizing...")
        summary = summarize_conversation(backend, conversation, npc_name, max_tokens=2000)
        print(f"[Loremaster] Summary generated ({len(summary)} chars).")
    else:
        # No current conversation, but we have saga chapters — use the latest chapter
        # as the summary so ChromaDB and lore-file linking below still work.
        summary = saga_chapters[-1].get("content", "")
        print("[Loremaster] No current conversation; using latest saga chapter as summary.")

    char_description = data.get("CharacterDescription", "")
    appearance = extract_appearance(backend, combined_context, npc_name, char_description)
    if appearance:
        update_appearance_file(lore_dir, npc_name, appearance)

    doc_id = hashlib.sha256(
        f"{file_path}:{summary[:64]}".encode()
    ).hexdigest()[:16]

    # Retrieve relevant lore BEFORE upserting so we don't get self-referential results.
    relevant_lore = retrieve_relevant_lore(collection, summary[:300])

    collection.upsert(
        ids=[doc_id],
        documents=[summary],
        metadatas=[{"source_file": Path(file_path).name, "npc": npc_name}],
    )
    print(f"[Loremaster] Stored in vector DB (id={doc_id}).")

    append_to_lore_file(lore_dir, npc_name, summary, relevant_lore)


# ---------------------------------------------------------------------------
# Watchdog event handler
# ---------------------------------------------------------------------------

class SaveFileHandler(FileSystemEventHandler):
    """Handles file-system events for the watched save directory."""

    def __init__(
        self,
        backend: LLMBackend,
        collection: chromadb.Collection,
        lore_dir: str = LORE_DIR,
    ) -> None:
        super().__init__()
        self.backend = backend
        self.collection = collection
        self.lore_dir = lore_dir
        # Debounce: track the last processed time per file to avoid double-fires.
        self._last_processed: dict[str, float] = {}
        self._lock = threading.Lock()

    def on_modified(self, event: FileModifiedEvent) -> None:
        if event.is_directory:
            return
        path = str(event.src_path)
        if not path.endswith(".json"):
            return

        now = time.monotonic()
        with self._lock:
            last = self._last_processed.get(path, 0)
            if now - last < 2.0:  # 2-second debounce
                return
            self._last_processed[path] = now

        # Run in a daemon thread so the watcher loop is never blocked.
        t = threading.Thread(
            target=process_file,
            args=(path, self.backend, self.collection, self.lore_dir),
            daemon=True,
        )
        t.start()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="AutonomousLoremaster")
    parser.add_argument(
        "--file", metavar="PATH",
        help="Process a single JSON file immediately and exit (skips watchdog).",
    )
    args = parser.parse_args()

    backend = build_backend()

    watch_dir = Path(WATCH_DIR)
    watch_dir.mkdir(parents=True, exist_ok=True)

    chroma_dir = Path(CHROMA_DIR)
    chroma_dir.mkdir(parents=True, exist_ok=True)

    lore_dir = Path(LORE_DIR)
    lore_dir.mkdir(parents=True, exist_ok=True)

    collection = get_chroma_collection(str(chroma_dir))

    print(f"[Loremaster] Backend: {BACKEND}")
    print(f"[Loremaster] Model:   {MODEL}")
    print(f"[Loremaster] Watching: {watch_dir.resolve()}")
    print(f"[Loremaster] Vector DB: {chroma_dir.resolve()}")
    print(f"[Loremaster] Lore files: {lore_dir.resolve()}")
    if args.file:
        process_file_once(args.file, backend, collection, str(lore_dir))
        return

    print("[Loremaster] Active. Press Ctrl+C to stop.\n")

    event_handler = SaveFileHandler(backend, collection, str(lore_dir))
    observer = Observer()
    observer.schedule(event_handler, str(watch_dir), recursive=True)
    observer.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[Loremaster] Shutting down...")
        observer.stop()

    observer.join()
    print("[Loremaster] Stopped.")


if __name__ == "__main__":
    main()
