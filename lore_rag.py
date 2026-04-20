"""
lore_rag.py — ChromaDB-backed RAG index for Skaldr lore.

Reads from ChatSyncSagas JSON files (primary) or loremaster_lore txt files (fallback).
Chunks by chapter, embeds with sentence-transformers (local, no API cost),
stores in a persistent ChromaDB collection.

Usage:
  from lore_rag import LoreRAG
  rag = LoreRAG()
  rag.build_or_refresh()
  results = rag.search("betrayal and blood oath", n=5)
  for r in results:
      print(r["character"], r["chapter_heading"])
      print(r["text"])
"""

import hashlib
import json
import os
import re
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# Primary source — ChatSyncSagas JSON files
def _find_sagas_dir() -> Path:
    """Dynamically find the most recently modified save slot's ChatSyncSagas folder."""
    env_override = os.getenv("CHATSYNC_SAGAS_DIR")
    if env_override:
        return Path(env_override)
    base = Path(r"F:\SteamLibrary\steamapps\common\Mount & Blade II Bannerlord"
                r"\Modules\AIInfluence\save_data")
    if not base.exists():
        return base / "ChatSyncSagas"
    slots = [d for d in base.iterdir() if d.is_dir() and not d.name.startswith(".")]
    if not slots:
        return base / "ChatSyncSagas"
    slot = max(slots, key=lambda d: d.stat().st_mtime)
    return slot / "ChatSyncSagas"

SAGAS_DIR = _find_sagas_dir()

# Fallback — old txt lore files
LORE_DIR = Path(os.getenv("LOREMASTER_LORE_DIR", str(Path(__file__).parent / "loremaster_lore")))

CHROMA_DIR  = Path(__file__).parent / "lore_chroma_db"
COLLECTION  = "skaldr_lore"
EMBED_MODEL = "all-MiniLM-L6-v2"


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def _chunks_from_json(path: Path) -> list[dict]:
    """Parse a ChatSyncSagas JSON file into per-chapter chunks."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    character = data.get("character", path.stem)
    chunks = []
    for ch in data.get("chapters", []):
        num     = ch.get("chapter", "?")
        content = ch.get("content", "").strip()
        if content:
            chunks.append({
                "character":       character,
                "chapter_heading": f"Chapter {num}",
                "text":            content,
                "source":          "json",
            })
    return chunks


def _chunks_from_txt(path: Path) -> list[dict]:
    """Parse an old loremaster txt file into per-chapter chunks."""
    character = path.stem
    text = path.read_text(encoding="utf-8")
    parts = re.split(r"(==\s*Chapter\s+\d+.*?==)", text)
    chunks = []
    heading = "Prologue"
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if re.match(r"==\s*Chapter\s+\d+", part):
            heading = part.strip("= ").strip()
        elif part:
            chunks.append({
                "character":       character,
                "chapter_heading": heading,
                "text":            part,
                "source":          "txt",
            })
    if not chunks and text.strip():
        chunks = [{"character": character, "chapter_heading": "Full Archive",
                   "text": text, "source": "txt"}]
    return chunks


def _collect_all_chunks() -> list[dict]:
    """Return all chunks from JSON (primary) or txt (fallback)."""
    if SAGAS_DIR.exists():
        chunks = []
        for path in sorted(SAGAS_DIR.glob("*.json")):
            chunks.extend(_chunks_from_json(path))
        if chunks:
            return chunks
    # Fallback to txt
    if LORE_DIR.exists():
        chunks = []
        for path in sorted(LORE_DIR.glob("*.txt")):
            chunks.extend(_chunks_from_txt(path))
        return chunks
    return []


def _chunk_id(character: str, heading: str) -> str:
    key = f"{character}::{heading}"
    return hashlib.md5(key.encode()).hexdigest()


# ---------------------------------------------------------------------------
# RAG class
# ---------------------------------------------------------------------------

class LoreRAG:
    def __init__(self):
        self._client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self._ef = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
        self._col = self._client.get_or_create_collection(  # type: ignore[arg-type]
            name=COLLECTION,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )

    def build_or_refresh(self) -> str:
        chunks = _collect_all_chunks()
        if not chunks:
            return "No lore source found (checked ChatSyncSagas JSON and loremaster_lore txt)."

        added = updated = skipped = 0

        for chunk in chunks:
            doc_id       = _chunk_id(chunk["character"], chunk["chapter_heading"])
            content      = chunk["text"]
            content_hash = hashlib.md5(content.encode()).hexdigest()

            existing = self._col.get(ids=[doc_id], include=["metadatas"])
            if existing["ids"]:
                if existing["metadatas"][0].get("content_hash") == content_hash:
                    skipped += 1
                    continue
                self._col.update(
                    ids=[doc_id],
                    documents=[content],
                    metadatas=[{
                        "character":       chunk["character"],
                        "chapter_heading": chunk["chapter_heading"],
                        "content_hash":    content_hash,
                        "source":          chunk.get("source", "unknown"),
                    }],
                )
                updated += 1
            else:
                self._col.add(
                    ids=[doc_id],
                    documents=[content],
                    metadatas=[{
                        "character":       chunk["character"],
                        "chapter_heading": chunk["chapter_heading"],
                        "content_hash":    content_hash,
                        "source":          chunk.get("source", "unknown"),
                    }],
                )
                added += 1

        total = self._col.count()
        return (
            f"Lore index ready — {total} chunks total. "
            f"Added: {added}, Updated: {updated}, Skipped (unchanged): {skipped}"
        )

    def search(self, query: str, n: int = 6, character: str = None) -> list[dict]:
        count = self._col.count()
        if count == 0:
            return []
        where  = {"character": character} if character else None
        kwargs = dict(
            query_texts=[query],
            n_results=min(n, count),
            include=["documents", "metadatas", "distances"],
        )
        if where:
            kwargs["where"] = where
        results = self._col.query(**kwargs)
        output = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            output.append({
                "character":       meta["character"],
                "chapter_heading": meta["chapter_heading"],
                "text":            doc,
                "score":           round(1 - dist, 3),
            })
        return output

    def count(self) -> int:
        return self._col.count()


# ---------------------------------------------------------------------------
# Direct-read helpers (used by episode_agent tools without embedding)
# ---------------------------------------------------------------------------

def list_characters() -> list[str]:
    """Return sorted list of character names from the JSON source."""
    if SAGAS_DIR.exists():
        names = []
        for p in sorted(SAGAS_DIR.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                names.append(data.get("character", p.stem))
            except Exception:
                names.append(p.stem)
        return names
    if LORE_DIR.exists():
        return [p.stem for p in sorted(LORE_DIR.glob("*.txt"))]
    return []


def read_character(name: str) -> str:
    """Return full lore text for a character, formatted for the LLM."""
    # Try JSON first
    if SAGAS_DIR.exists():
        candidates = list(SAGAS_DIR.glob("*.json"))
        match = next(
            (p for p in candidates if p.stem.lower() == name.lower()), None
        )
        if not match:
            # partial match
            match = next(
                (p for p in candidates if name.lower() in p.stem.lower()), None
            )
        if match:
            data = json.loads(match.read_text(encoding="utf-8"))
            char = data.get("character", match.stem)
            lines = [f"=== Lore Archive: {char} ===\n"]
            for ch in data.get("chapters", []):
                lines.append(f"--- Chapter {ch['chapter']} ---")
                lines.append(ch.get("content", "").strip())
                lines.append("")
            return "\n".join(lines)
    # Fallback to txt
    if LORE_DIR.exists():
        candidates = list(LORE_DIR.glob("*.txt"))
        match = next(
            (p for p in candidates if p.stem.lower() == name.lower()), None
        )
        if match:
            return f"=== Lore: {match.stem} ===\n\n{match.read_text(encoding='utf-8')}"
    return f"No lore found for '{name}'."


def keyword_search(query: str, max_results: int = 30) -> str:
    """Keyword search across all lore chunks."""
    keywords = query.lower().split()
    matches = []

    if SAGAS_DIR.exists():
        for path in sorted(SAGAS_DIR.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                char = data.get("character", path.stem)
                for ch in data.get("chapters", []):
                    content = ch.get("content", "")
                    for line in content.splitlines():
                        if any(kw in line.lower() for kw in keywords):
                            matches.append(f"[{char} / Ch.{ch['chapter']}] {line.strip()}")
            except Exception:
                continue
    elif LORE_DIR.exists():
        for path in sorted(LORE_DIR.glob("*.txt")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if any(kw in line.lower() for kw in keywords):
                    matches.append(f"[{path.stem}] {line.strip()}")

    if not matches:
        return f"No lore found matching '{query}'."
    if len(matches) > max_results:
        matches = matches[:max_results]
        matches.append("... (truncated)")
    return "\n".join(matches)
