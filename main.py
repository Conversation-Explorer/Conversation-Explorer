"""Runtime search script. (Pretty much obsolete now that we have a web UI.)

`build.py` must be executed beforehand to prepare caches in `cache/` and
data artifacts in `data/`.

Supported operations here:
 - lexical_search
 - semantic_search

Edit the `operation` and `query` variables below or adapt into an argparse
CLI if desired.
"""

import hashlib
import json
import os
import pickle
import re
import time
from contextlib import contextmanager

import faiss
from sentence_transformers import SentenceTransformer

MODEL_NAME = "Alibaba-NLP/gte-multilingual-base"
CACHE_DIR = "./cache"
DATA_DIR = "./data"
TOP_K = 5
SNIPPET_LENGTH = 50
PREVIEW_LENGTH = 100

os.makedirs(CACHE_DIR, exist_ok=True)


@contextmanager
def timer(name: str):
    start = time.time()
    yield
    print(f"{name}: {(time.time()-start)*1000:.2f}ms")


def load_conversations():
    path = os.path.join(DATA_DIR, "conversations.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            "data/conversations.json not found. Please place your conversations file and run build.py first."
        )
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [c for c in data if c.get("name")]


# ---------------------------------------------------------------------------
# Configure desired operation & query here
# ---------------------------------------------------------------------------
# operation, query = "lexical_search", "banana"
operation, query = "semantic_search", "communal living with friends over modern individualism"

conversations = load_conversations()

if operation == "lexical_search":
    with timer("Lexical search"):
        matching_messages = []

        for conversation in conversations:
            for message in conversation["chat_messages"]:
                if query.lower() in message["text"].lower():
                    matching_messages.append(
                        {"conversationName": conversation["name"], "message": message}
                    )

        print(f'Found {len(matching_messages)} messages containing "{query}":')
        for match in matching_messages:
            print(f"\nConversation: {match['conversationName']}")
            message_text = match["message"]["text"]
            query_index = message_text.lower().find(query.lower())
            start = max(0, query_index - SNIPPET_LENGTH)
            end = min(len(message_text), query_index + len(query) + SNIPPET_LENGTH)
            snippet = message_text[start:end]

            highlighted_snippet = re.sub(
                re.escape(query),
                lambda m: f"\033[31m{m.group()}\033[0m",
                snippet,
                flags=re.IGNORECASE,
            )

            prefix = "..." if start > 0 else ""
            suffix = "..." if end < len(message_text) else ""
            print(f"Message: {prefix}{highlighted_snippet}{suffix}")
elif operation == "semantic_search":
    # Flatten messages deterministically to reproduce cache hash used in build
    with timer("Message flattening"):
        flat = []
        for conv in conversations:
            for msg in conv.get("chat_messages", []):
                flat.append({
                    "uuid": msg.get("uuid"),
                    "text": msg.get("text", ""),
                    "sender": msg.get("sender"),
                    "created_at": msg.get("created_at"),
                    "title": conv.get("name"),
                })

    content = json.dumps([m["text"] for m in flat], sort_keys=True)
    cache_hash = hashlib.md5(content.encode()).hexdigest()
    embeddings_path = f"{CACHE_DIR}/embeddings_{cache_hash}.pkl"
    index_path = f"{CACHE_DIR}/index_{cache_hash}.faiss"
    documents_path = f"{CACHE_DIR}/documents_{cache_hash}.pkl"

    # Load cache only; do not rebuild here
    try:
        with timer("Cache load"):
            with open(embeddings_path, "rb") as f:
                _emb = pickle.load(f)  # not used directly but sanity check
            index = faiss.read_index(index_path)
            with open(documents_path, "rb") as f:
                documents = pickle.load(f)
            print(f"Loaded cached embeddings for {len(documents)} messages")
    except Exception:
        raise RuntimeError(
            "Semantic search cache missing. Run build.py first to generate embeddings."
        )

    with timer("Model loading"):
        model = SentenceTransformer(MODEL_NAME, trust_remote_code=True)

    with timer("Semantic search"):
        q_emb = model.encode([query])
        faiss.normalize_L2(q_emb)
        scores, indices = index.search(q_emb, TOP_K)
        for score, idx in zip(scores[0], indices[0]):
            doc = documents[idx]
            text = doc["text"]
            preview = text[:PREVIEW_LENGTH] + ("..." if len(text) > PREVIEW_LENGTH else "")
            preview = f"\033[31m{preview}\033[0m"
            print(f"{float(score):.3f} - {preview} ({doc.get('title')})")
else:
    raise ValueError("Unsupported operation. Use 'lexical_search' or 'semantic_search'.")
