"""Rebuild the memory_chunks index from the markdown files in memory/.

    python -m scripts.reindex                    # incremental: only changed files are re-embedded
    python -m scripts.reindex --reset-vectors    # after changing EMBEDDER / EMBED_MODEL
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.db import Database  # noqa: E402
from app.embeddings import get_embedder  # noqa: E402
from app.memory import Memory  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset-vectors", action="store_true", help="drop all embeddings (model or dimension changed)")
    a = ap.parse_args(argv)
    s = Settings.from_env()
    db = Database(s.database_url)
    emb = get_embedder(s.embedder, s.embed_model)
    if a.reset_vectors:
        db.execute("DROP TABLE IF EXISTS memory_chunks")
        if db.is_pg:
            db.execute("ALTER TABLE IF EXISTS messages DROP COLUMN IF EXISTS embedding")
            db.execute(f"ALTER TABLE IF EXISTS messages ADD COLUMN embedding vector({emb.dim})")
        else:
            db.execute("UPDATE messages SET embedding = NULL")
        db.execute("DELETE FROM kv WHERE key = 'embedder'") if _has_kv(db) else None
    db.migrate(emb.dim)
    db.kv_set("embedder", f"{emb.name}:{emb.dim}")
    mem = Memory(s.memory_dir, db, emb)
    print(mem.reindex())
    left = mem.example_markers()
    if left:
        print("Not indexed (still EXAMPLE seed text):", ", ".join(left))
    return 0


def _has_kv(db) -> bool:
    try:
        db.one("SELECT 1 AS x FROM kv LIMIT 1")
        return True
    except Exception:
        return False


if __name__ == "__main__":
    sys.exit(main())
