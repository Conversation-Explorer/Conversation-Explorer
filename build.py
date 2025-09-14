"""Build script to preprocess conversation data.

Responsibilities:
1. Load conversations from data/conversations.json
2. Generate & cache message-level embeddings + FAISS index (for semantic search)
3. Cluster conversations (conversation-level embeddings) and write data/clustering_results.json
4. Generate tags per conversation via OpenRouter and write data/tax_tag_results.json

This script is intended to be run manually (e.g. `python build.py`).
`main.py` will then perform fast lexical / semantic searches over the cached artifacts
and will refuse to run semantic search if the cache is missing (prompting a rebuild).
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import time
from contextlib import contextmanager
from datetime import datetime
from typing import List

import dotenv
import faiss
import hdbscan
import numpy as np
import requests
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from system_prompt import SYSTEM_PROMPT

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_NAME = "Alibaba-NLP/gte-multilingual-base"
CACHE_DIR = "./cache"
DATA_DIR = "./data"
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# Clustering configuration
MIN_CLUSTER_SIZE = 2
MIN_SAMPLES = 1
CLUSTER_SELECTION_EPSILON = 0.1


class TagsResponse(BaseModel):
    tags: List[str]


@contextmanager
def timer(operation_name: str):
    start_time = time.time()
    yield
    elapsed = (time.time() - start_time) * 1000
    print(f"{operation_name}: {elapsed:.2f}ms")


def load_conversations() -> List[dict]:
    path = os.path.join(DATA_DIR, "conversations.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Place your conversations.json inside the data directory."
        )
    with timer("File read"):
        with open(path, "r", encoding="utf-8") as f:
            conversations = json.load(f)
    # Filter out deleted / empty names
    conversations = [c for c in conversations if c.get("name")]
    return conversations


# ---------------------------------------------------------------------------
# Embedding + FAISS index build (message-level for semantic search)
# ---------------------------------------------------------------------------
def build_message_index(conversations: List[dict]):
    print("\nBuilding message-level embeddings (semantic search cache)...")

    # Flatten messages
    with timer("Message flattening"):
        flattened_messages = []
        for conversation in conversations:
            for message in conversation.get("chat_messages", []):
                flattened_messages.append(
                    {
                        "uuid": message.get("uuid"),
                        "text": message.get("text", ""),
                        "sender": message.get("sender"),
                        "created_at": message.get("created_at"),
                        "title": conversation.get("name"),
                    }
                )

    if not flattened_messages:
        print("No messages found to index.")
        return

    content = json.dumps([m["text"] for m in flattened_messages], sort_keys=True)
    cache_hash = hashlib.md5(content.encode()).hexdigest()

    embeddings_path = f"{CACHE_DIR}/embeddings_{cache_hash}.pkl"
    index_path = f"{CACHE_DIR}/index_{cache_hash}.faiss"
    documents_path = f"{CACHE_DIR}/documents_{cache_hash}.pkl"

    if all(os.path.exists(p) for p in (embeddings_path, index_path, documents_path)):
        print("Message-level cache already exists. Skipping rebuild.")
        return

    with timer("Model loading"):
        model = SentenceTransformer(MODEL_NAME, trust_remote_code=True)

    with timer("Embeddings + index creation"):
        texts = [doc["text"] for doc in flattened_messages]
        # embeddings = model.encode(texts)
        embeddings = model.encode(texts, batch_size=8, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)
        faiss.normalize_L2(embeddings)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        faiss.write_index(index, index_path)
        with open(embeddings_path, "wb") as f:
            pickle.dump(embeddings, f)
        with open(documents_path, "wb") as f:
            pickle.dump(flattened_messages, f)
    print("Message-level embeddings + index built.")


# ---------------------------------------------------------------------------
# Conversation-level clustering
# ---------------------------------------------------------------------------
def cluster_conversations(conversations: List[dict]):
    print("\nClustering conversations...")
    with timer("Conversation aggregation"):
        conversation_docs = []
        for conv in conversations:
            messages = conv.get("chat_messages", [])
            full_text = "".join(
                f"{m.get('sender')}: {m.get('text','')}\n\n" for m in messages
            )
            conversation_docs.append(
                {
                    "uuid": conv.get("uuid"),
                    "name": conv.get("name"),
                    "text": full_text.strip(),
                    "message_count": len(messages),
                    "first_message": messages[0]["created_at"] if messages else None,
                    "last_message": messages[-1]["created_at"] if messages else None,
                }
            )

    content = json.dumps([d["text"] for d in conversation_docs], sort_keys=True)
    cache_hash = hashlib.md5(content.encode()).hexdigest()
    embeddings_path = f"{CACHE_DIR}/conv_embeddings_{cache_hash}.pkl"
    documents_path = f"{CACHE_DIR}/conv_documents_{cache_hash}.pkl"

    try:
        with open(embeddings_path, "rb") as f:
            embeddings = pickle.load(f)
        cache_hit = True
        print("Loaded cached conversation embeddings.")
    except Exception:
        cache_hit = False

    if not cache_hit:
        with timer("Model loading"):
            model = SentenceTransformer(MODEL_NAME, trust_remote_code=True)
        with timer("Embedding creation"):
            texts = [d["text"] for d in conversation_docs]
            embeddings = model.encode(texts, batch_size=8, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)
            faiss.normalize_L2(embeddings)
            with open(embeddings_path, "wb") as f:
                pickle.dump(embeddings, f)
            with open(documents_path, "wb") as f:
                pickle.dump(conversation_docs, f)

    with timer("HDBSCAN clustering"):
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=MIN_CLUSTER_SIZE,
            min_samples=MIN_SAMPLES,
            cluster_selection_epsilon=CLUSTER_SELECTION_EPSILON,
            metric="euclidean",
        )
        cluster_labels = clusterer.fit_predict(embeddings)

    unique_labels = np.unique(cluster_labels)
    n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
    n_outliers = int(np.sum(cluster_labels == -1))

    clusters = {}
    outliers = []
    for doc, label in zip(conversation_docs, cluster_labels):
        if label == -1:
            outliers.append(doc)
        else:
            clusters.setdefault(int(label), []).append(doc)

    clustering_results = {
        "clustering_metadata": {
            "timestamp": datetime.now().isoformat(),
            "parameters": {
                "min_cluster_size": MIN_CLUSTER_SIZE,
                "min_samples": MIN_SAMPLES,
                "cluster_selection_epsilon": CLUSTER_SELECTION_EPSILON,
                "model_name": MODEL_NAME,
            },
            "statistics": {
                "total_conversations": len(conversation_docs),
                "number_of_clusters": n_clusters,
                "number_of_outliers": n_outliers,
                "clustering_efficiency_percent": round(
                    (len(conversation_docs) - n_outliers)
                    / max(1, len(conversation_docs))
                    * 100,
                    1,
                ),
            },
        },
        "clusters": [],
        "outliers": [],
    }

    if clusters:
        sizes = [len(v) for v in clusters.values()]
        clustering_results["clustering_metadata"]["statistics"].update(
            {
                "average_cluster_size": round(float(np.mean(sizes)), 1),
                "std_cluster_size": round(float(np.std(sizes)), 1),
                "largest_cluster_size": int(max(sizes)),
                "smallest_cluster_size": int(min(sizes)),
            }
        )

    for cid, docs in sorted(clusters.items(), key=lambda kv: len(kv[1]), reverse=True):
        clustering_results["clusters"].append(
            {
                "cluster_id": cid,
                "size": len(docs),
                "conversations": [
                    {
                        "uuid": d["uuid"],
                        "name": d["name"],
                        "message_count": d["message_count"],
                        "first_message": d["first_message"],
                        "last_message": d["last_message"],
                    }
                    for d in docs
                ],
            }
        )

    for o in outliers:
        clustering_results["outliers"].append(
            {
                "uuid": o["uuid"],
                "name": o["name"],
                "message_count": o["message_count"],
                "first_message": o["first_message"],
                "last_message": o["last_message"],
            }
        )

    output_path = os.path.join(DATA_DIR, "clustering_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(clustering_results, f, indent=2, ensure_ascii=False)
    print(
        f"Clustering complete. Clusters: {n_clusters}, Outliers: {n_outliers}. Saved -> {output_path}"
    )


# ---------------------------------------------------------------------------
# Tag generation
# ---------------------------------------------------------------------------

def prettify_conversation(conv: dict) -> str:
    out = []
    for msg in conv.get("chat_messages", []):
        sender = msg.get("sender")
        text = msg.get("text", "")
        if sender == "human":
            out.append(f"> Human: \n{text}\n")
        elif sender == "assistant":
            out.append(f"> Assistant: \n{text}\n")
    out.append(f"### Conversation Title: {conv.get('name')}")
    return "\n".join(out)


def parse_tags_from_response(raw_response):
    try:
        if hasattr(raw_response, "tags"):
            return raw_response.tags
        response_str = str(raw_response)
        json_match = re.search(r"\[([^\[\]]*(?:\"[^\"]*\"[^\"\[\]]*)*)\]", response_str)
        if json_match:
            try:
                tags = json.loads(json_match.group(0))
                if isinstance(tags, list):
                    return tags
            except json.JSONDecodeError:
                pass
        try:
            parsed = json.loads(response_str)
            if isinstance(parsed, list):
                return parsed
            if isinstance(parsed, dict) and "tags" in parsed:
                return parsed["tags"]
        except json.JSONDecodeError:
            pass
        return []
    except Exception:
        return []


def generate_tags(conversations: List[dict]):
    print("\nGenerating tags via OpenRouter (if API key provided)...")
    dotenv.load_dotenv()
    api_key = os.getenv("OR_KEY")
    if not api_key:
        print("No OR_KEY found in environment. Skipping tag generation.")
        return

    raw_responses = []
    model_name = "openai/gpt-oss-120b"
    for i, conv in enumerate(conversations):
        print(f"Processing {i+1}/{len(conversations)}: {conv.get('name')[:60]}")
        conv_text = prettify_conversation(conv)
        prompt = f"### Input Conversation:\n{conv_text}\n### Your JSON Output:"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        body = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "reasoning": {"effort": "low", "exclude": True},
            "provider": {"only": ["groq"]},
        }
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json=body,
                timeout=60,
            )
            if resp.status_code == 200:
                content = resp.json()["choices"][0]["message"]["content"]
            else:
                print(f"  Error {resp.status_code}: {resp.text[:120]}")
                content = None
        except Exception as e:
            print(f"  Exception: {e}")
            content = None

        tags = parse_tags_from_response(content) if content else []
        raw_responses.append(
            {
                "uuid": conv.get("uuid"),
                "original_name": conv.get("name"),
                "message_count": len(conv.get("chat_messages", [])),
                "first_message": conv.get("chat_messages", [{}])[0].get(
                    "created_at"
                )
                if conv.get("chat_messages")
                else None,
                "last_message": conv.get("chat_messages", [{}])[-1].get(
                    "created_at"
                )
                if conv.get("chat_messages")
                else None,
                "raw_response": content,
                "tags": tags,
            }
        )
        print(f"  Tags: {tags}")

    output = {
        "collection_metadata": {
            "timestamp": datetime.now().isoformat(),
            "model_used": model_name,
            "total_conversations_processed": len(conversations),
            "successful_responses": len([r for r in raw_responses if r["raw_response"]]),
            "failed_responses": len([r for r in raw_responses if not r["raw_response"]]),
            "successful_tag_extractions": len(
                [r for r in raw_responses if r["tags"]]
            ),
        },
        "raw_responses": raw_responses,
    }
    out_path = os.path.join(DATA_DIR, "tax_tag_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"Tag responses saved -> {out_path}")


def main():
    conversations = load_conversations()
    build_message_index(conversations)
    # cluster_conversations(conversations)
    # generate_tags(conversations)
    print("\nBuild complete.")


if __name__ == "__main__":
    main()
