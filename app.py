"""Flask web app for browsing conversations."""

import hashlib
import json
import os
import pickle
import re
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, date
from flask import Flask, render_template, abort, request, jsonify
import numpy as np

import dotenv
import faiss
import requests
from sentence_transformers import SentenceTransformer
from system_prompt import TAGS, SUMMARY_SYSTEM_PROMPT

app = Flask(__name__)

# Global template function for tag colors
@app.template_global()
def tag_color(tag_name):
    """Template function to get tag color."""
    return get_tag_color(tag_name)

DATA_DIR = "./data"
CACHE_DIR = "./cache"
SNIPPET_LENGTH = 50
PREVIEW_LENGTH = 100
MODEL_NAME = "Alibaba-NLP/gte-multilingual-base"
TOP_K = 999
DEFAULT_MSG_THRESHOLD = 0.65
DEFAULT_CONV_THRESHOLD = 0.7
THRESHOLD_STEP = 0.1

os.makedirs(CACHE_DIR, exist_ok=True)

# Global model cache
_model_cache = None

# Valid tags cache
_valid_tags_cache = None

# Conversation embeddings cache
_conv_emb_cache = None

def get_valid_tags():
    """Get the set of valid tags from system_prompt.py."""
    global _valid_tags_cache
    if _valid_tags_cache is None:
        # Parse tags from the TAGS string
        valid_tags = set()
        for line in TAGS.strip().split('\n'):
            tag = line.strip()
            if tag:  # Skip empty lines
                valid_tags.add(tag)
        _valid_tags_cache = valid_tags
    return _valid_tags_cache

def filter_valid_tags(tag_list):
    """Filter a list of tags to only include valid ones."""
    if not tag_list:
        return []
    
    valid_tags = get_valid_tags()
    return [tag for tag in tag_list if tag in valid_tags]

def get_model():
    """Get or load the SentenceTransformer model."""
    global _model_cache
    if _model_cache is None:
        print(f"Loading SentenceTransformer model: {MODEL_NAME}")
        _model_cache = SentenceTransformer(MODEL_NAME, trust_remote_code=True)
        print("Model loaded successfully")
    return _model_cache

@contextmanager
def timer(name: str):
    start = time.time()
    yield
    print(f"{name}: {(time.time()-start)*1000:.2f}ms")

def load_conversations():
    """Load conversations from data/conversations.json."""
    path = os.path.join(DATA_DIR, "conversations.json")
    if not os.path.exists(path):
        return []
    
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    # Filter out conversations without names and add metadata
    conversations = []
    for conv in data:
        if conv.get("name"):
            # Count messages
            message_count = len(conv.get("chat_messages", []))
            
            # Parse creation date
            created_at = conv.get("created_at", "")
            try:
                created_date = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                formatted_date = created_date.strftime("%Y-%m-%d %H:%M")
            except:
                formatted_date = created_at
            
            conversations.append({
                "uuid": conv["uuid"],
                "name": conv["name"],
                "created_at": formatted_date,
                "message_count": message_count,
                "chat_messages": conv.get("chat_messages", [])
            })
    
    return conversations

def _build_conv_cache_hash(conversations):
    """Reproduce the cache hash used in build.py for conversation-level embeddings."""
    # Build conversation_docs text the same way build.py.cluster_conversations does
    docs_texts = []
    for conv in conversations:
        messages = conv.get("chat_messages", [])
        full_text = "".join(f"{m.get('sender')}: {m.get('text','')}\n\n" for m in messages)
        docs_texts.append(full_text.strip())
    content = json.dumps(docs_texts, sort_keys=True)
    return hashlib.md5(content.encode()).hexdigest()

def get_conversation_embedding_cache():
    """Load conversation-level embeddings and documents from cache created by build.py.

    Returns dict with: embeddings (np.ndarray), documents (list[dict]), uuid_to_idx (dict), conv_lookup (dict)
    """
    global _conv_emb_cache
    if _conv_emb_cache is not None:
        return _conv_emb_cache

    conversations = load_conversations()
    cache_hash = _build_conv_cache_hash(conversations)
    embeddings_path = f"{CACHE_DIR}/conv_embeddings_{cache_hash}.pkl"
    documents_path = f"{CACHE_DIR}/conv_documents_{cache_hash}.pkl"

    try:
        with open(embeddings_path, "rb") as f:
            embeddings = pickle.load(f)
        with open(documents_path, "rb") as f:
            documents = pickle.load(f)
    except Exception as e:
        raise RuntimeError(
            "Conversation embeddings cache missing. Run build.py with clustering to generate embeddings."
        ) from e

    # Create lookup maps
    uuid_to_idx = {}
    for i, doc in enumerate(documents):
        uid = doc.get("uuid")
        if uid:
            uuid_to_idx[uid] = i

    conv_lookup = {c["uuid"]: c for c in conversations}

    _conv_emb_cache = {
        "embeddings": embeddings,
        "documents": documents,
        "uuid_to_idx": uuid_to_idx,
        "conv_lookup": conv_lookup,
    }
    return _conv_emb_cache

def get_similar_conversations(conversation_uuid: str, top_k: int = 5):
    """Return top-k most similar conversations to the given UUID using conversation-level embeddings.

    Returns a list of dicts: { uuid, name, similarity, message_count, created_at, tags }
    """
    cache = get_conversation_embedding_cache()
    embeddings: np.ndarray = cache["embeddings"]
    uuid_to_idx = cache["uuid_to_idx"]
    conv_lookup = cache["conv_lookup"]

    if conversation_uuid not in uuid_to_idx:
        return []

    idx = uuid_to_idx[conversation_uuid]
    vec = embeddings[idx]
    # Cosine similarity since embeddings were normalized during build
    scores = embeddings @ vec

    # Exclude self
    scores[idx] = -np.inf

    # Get top-k indices
    k = int(max(1, min(top_k, len(scores) - 1)))
    top_idx = np.argpartition(scores, -k)[-k:]
    # Sort those by score descending
    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

    # Load tags data once
    tags_data = load_tags_data()

    results = []
    for j in top_idx:
        # Map from doc uuid to full conversation from load_conversations for display fields
        doc_uuid = cache["documents"][j].get("uuid")
        conv = conv_lookup.get(doc_uuid)
        if not conv:
            continue
        item = {
            "uuid": conv.get("uuid"),
            "name": conv.get("name"),
            "message_count": conv.get("message_count", 0),
            "created_at": conv.get("created_at", ""),
            "similarity": float(scores[j]),
            "tags": get_conversation_tags(conv.get("uuid"), tags_data) if tags_data else [],
        }
        results.append(item)

    return results

def _same_calendar_day_last_year(target: date) -> date:
    """Return the same calendar day in the previous year, handling leap-year edge cases.

    If today is Feb 29 (leap day) and last year had no Feb 29, fall back to Feb 28.
    """
    try:
        return target.replace(year=target.year - 1)
    except ValueError:
        # Handle Feb 29 -> Feb 28 on non-leap years
        if target.month == 2 and target.day == 29:
            return date(target.year - 1, 2, 28)
        # Fallback: clamp to last day of month (rare path)
        for d in range(28, 31):
            try:
                return date(target.year - 1, target.month, d)
            except ValueError:
                continue
        # As a last resort, use March 1st previous year
        return date(target.year - 1, 3, 1)

def filter_conversations_same_day_last_year(conversations):
    """Split conversations into those from the same calendar day last year vs the rest.

    Returns (same_day_last_year_list, remaining_list).
    """
    today = datetime.now().date()
    target_day = _same_calendar_day_last_year(today)

    matches = []
    rest = []
    for conv in conversations:
        created_at = conv.get("created_at", "")
        try:
            created_dt = datetime.strptime(created_at, "%Y-%m-%d %H:%M").date()
            if created_dt == target_day:
                matches.append(conv)
            else:
                rest.append(conv)
        except Exception:
            # If parsing fails, consider it part of the remaining list
            rest.append(conv)
    return matches, rest

def load_clustering_results():
    """Load clustering results from data/clustering_results.json."""
    path = os.path.join(DATA_DIR, "clustering_results.json")
    if not os.path.exists(path):
        return None
    
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data

def load_tags_data():
    """Load tags data from data/tax_tag_results.json."""
    path = os.path.join(DATA_DIR, "tax_tag_results.json")
    if not os.path.exists(path):
        return None
    
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data

def load_tag_colors():
    """Load tag colors from data/tag_colors.json."""
    path = os.path.join(DATA_DIR, "tag_colors.json")
    if not os.path.exists(path):
        return {}
    
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("tags", {})
    except:
        return {}

def get_conversation_tags(uuid, tags_data=None):
    """Get tags for a specific conversation UUID."""
    if not tags_data:
        tags_data = load_tags_data()
    
    if not tags_data:
        return []
    
    for response in tags_data.get("raw_responses", []):
        if response.get("uuid") == uuid:
            raw_tags = response.get("tags", [])
            return filter_valid_tags(raw_tags)
    return []

def get_conversation_cluster(uuid, clustering_data=None):
    """Get cluster information for a specific conversation UUID."""
    if not clustering_data:
        clustering_data = load_clustering_results()
    
    if not clustering_data:
        return None
    
    clusters = clustering_data.get("clusters", [])
    for cluster in clusters:
        for conv in cluster.get("conversations", []):
            if conv.get("uuid") == uuid:
                return {
                    "cluster_id": cluster.get("cluster_id"),
                    "size": cluster.get("size", 0)
                }
    return None

def get_all_tags_with_frequency():
    """Get all tags with their frequency counts."""
    tags_data = load_tags_data()
    if not tags_data:
        return []
    
    valid_tags = get_valid_tags()
    tag_counts = {}
    for response in tags_data.get("raw_responses", []):
        for tag in response.get("tags", []):
            # Only count valid tags
            if tag in valid_tags:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
    
    # Sort by frequency (descending)
    return sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)

def get_conversations_by_tag(tag_name):
    """Get all conversations that have a specific tag."""
    # First check if the tag is valid
    valid_tags = get_valid_tags()
    if tag_name not in valid_tags:
        return []
    
    tags_data = load_tags_data()
    if not tags_data:
        return []
    
    conversations = load_conversations()
    conv_lookup = {conv["uuid"]: conv for conv in conversations}
    
    matching_convs = []
    for response in tags_data.get("raw_responses", []):
        if tag_name in response.get("tags", []):
            uuid = response.get("uuid")
            if uuid in conv_lookup:
                conv = conv_lookup[uuid].copy()
                # Filter tags to only include valid ones
                conv["tags"] = filter_valid_tags(response.get("tags", []))
                matching_convs.append(conv)
    
    # Don't sort here - let the route handle sorting
    return matching_convs

def get_tag_color(tag_name, tag_colors=None):
    """Get the color for a specific tag."""
    if not tag_colors:
        tag_colors = load_tag_colors()
    
    return tag_colors.get(tag_name, "#e74c3c")  # Default to red if no color found

def load_bookmarks():
    """Load bookmarks from data/bookmarks.json."""
    path = os.path.join(DATA_DIR, "bookmarks.json")
    if not os.path.exists(path):
        return {}
    
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Handle migration from old list format to new dict format
        if isinstance(data, list):
            # Convert old list format to new dict format with current timestamp
            current_time = datetime.now().isoformat()
            migrated_data = {uuid: current_time for uuid in data}
            save_bookmarks(migrated_data)
            return migrated_data
        return data if isinstance(data, dict) else {}
    except:
        return {}

def save_bookmarks(bookmarks):
    """Save bookmarks to data/bookmarks.json."""
    path = os.path.join(DATA_DIR, "bookmarks.json")
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(bookmarks, f, indent=2, ensure_ascii=False)
        return True
    except:
        return False

def is_bookmarked(conversation_uuid):
    """Check if a conversation is bookmarked."""
    bookmarks = load_bookmarks()
    return conversation_uuid in bookmarks

def add_bookmark(conversation_uuid):
    """Add a conversation to bookmarks."""
    bookmarks = load_bookmarks()
    if conversation_uuid not in bookmarks:
        bookmarks[conversation_uuid] = datetime.now().isoformat()
        return save_bookmarks(bookmarks)
    return True

def remove_bookmark(conversation_uuid):
    """Remove a conversation from bookmarks."""
    bookmarks = load_bookmarks()
    if conversation_uuid in bookmarks:
        del bookmarks[conversation_uuid]
        return save_bookmarks(bookmarks)
    return True

def get_bookmarked_conversations():
    """Get all bookmarked conversations with their full data, sorted by bookmark time."""
    bookmarks = load_bookmarks()
    if not bookmarks:
        return []
    
    conversations = load_conversations()
    conv_lookup = {conv["uuid"]: conv for conv in conversations}
    
    bookmarked_convs = []
    for uuid, bookmark_timestamp in bookmarks.items():
        if uuid in conv_lookup:
            conv = conv_lookup[uuid].copy()
            # Add tags to conversation
            conv["tags"] = get_conversation_tags(uuid)
            # Add bookmark timestamp for sorting
            conv["bookmark_timestamp"] = bookmark_timestamp
            bookmarked_convs.append(conv)
    
    # Sort by bookmark timestamp (most recent first)
    bookmarked_convs.sort(key=lambda x: x.get("bookmark_timestamp", ""), reverse=True)
    
    return bookmarked_convs

def load_summaries():
    """Load summaries from data/summaries.json."""
    path = os.path.join(DATA_DIR, "summaries.json")
    if not os.path.exists(path):
        return []
    
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except:
        return []

@app.route("/")
def index():
    """Home page showing list of all conversations."""
    conversations = load_conversations()
    
    # Get sort parameter from query string
    sort_by = request.args.get('sort', 'messages')
    
    # Sort all conversations first
    if sort_by == 'recent':
        conversations.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    else:  # default to 'messages'
        conversations.sort(key=lambda x: x.get("message_count", 0), reverse=True)

    # Filter conversations to only those from the same calendar day last year
    same_day_conversations, remaining_conversations = filter_conversations_same_day_last_year(conversations)

    # Add tags ONLY to the conversations we will render initially (perf)
    tags_data = load_tags_data()
    if tags_data:
        for conv in same_day_conversations:
            conv["tags"] = get_conversation_tags(conv["uuid"], tags_data)

    # Label for the target day shown
    target_day_label = _same_calendar_day_last_year(datetime.now().date()).strftime("%Y-%m-%d")

    return render_template(
        "index.html",
        conversations=same_day_conversations,
        sort_by=sort_by,
        has_more_conversations=len(remaining_conversations) > 0,
        total_conversations=len(conversations),
        showing_conversations=len(same_day_conversations),
        target_day_label=target_day_label,
    )

@app.route("/conversation/<uuid>")
def conversation_detail(uuid):
    """Show individual conversation details."""
    conversations = load_conversations()
    
    # Find the conversation by UUID
    conversation = None
    for conv in conversations:
        if conv["uuid"] == uuid:
            conversation = conv
            break
    
    if not conversation:
        abort(404)
    
    # Add tags to conversation
    conversation["tags"] = get_conversation_tags(uuid)
    
    # Add cluster information to conversation
    conversation["cluster"] = get_conversation_cluster(uuid)
    
    # Process messages for display
    messages = []
    for msg in conversation["chat_messages"]:
        # Parse message date
        created_at = msg.get("created_at", "")
        try:
            msg_date = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            formatted_date = msg_date.strftime("%Y-%m-%d %H:%M:%S")
        except:
            formatted_date = created_at
        
        messages.append({
            "text": msg.get("text", ""),
            "sender": msg.get("sender", "unknown"),
            "created_at": formatted_date
        })
    
    # Similar conversations filtered by threshold
    similar_error = None
    try:
        try:
            threshold = float(request.args.get('sim_threshold', DEFAULT_CONV_THRESHOLD))
        except Exception:
            threshold = DEFAULT_CONV_THRESHOLD
        # Reuse top-k generator then filter by threshold for initial display
        all_similar = get_similar_conversations(uuid, top_k=TOP_K)
        similar = [s for s in all_similar if s.get('similarity', 0) >= threshold]
        # Determine if there are more below current threshold (not only next band)
        has_more_similar = any((s.get('similarity', 0) < threshold) for s in all_similar)
    except Exception as e:
        similar = []
        has_more_similar = False
        similar_error = str(e)

    return render_template(
        "conversation.html",
        conversation=conversation,
        messages=messages,
        similar_conversations=similar,
    similar_error=similar_error,
    sim_threshold=threshold if 'threshold' in locals() else DEFAULT_CONV_THRESHOLD,
    sim_has_more=has_more_similar,
    )

@app.route("/search")
def search():
    """Search through conversations using lexical or semantic search."""
    query = request.args.get('q', '').strip()
    use_semantic = request.args.get('semantic') == 'on'
    
    if not query:
        return render_template("search_results.html", query="", results=[], 
                             use_semantic=use_semantic, search_type="")
    
    conversations = load_conversations()
    
    if use_semantic:
        # Perform semantic search
        all_results = perform_semantic_search(query, conversations)
        search_type = "semantic"
        # Threshold-based filtering for initial render
        threshold = DEFAULT_MSG_THRESHOLD
        results = [r for r in all_results if (r.get('score') is not None and r['score'] >= threshold)]
        # Is there more available in the next band?
        next_threshold = max(0.0, threshold - THRESHOLD_STEP)
        has_more = any((r.get('score') or 0) < threshold and (r.get('score') or 0) >= next_threshold for r in all_results)
    else:
        # Perform lexical search
        results = perform_lexical_search(query, conversations)
        search_type = "lexical"
    
    return render_template("search_results.html", 
                         query=query, 
                         results=results,
                         result_count=len(results),
                         use_semantic=use_semantic,
                         search_type=search_type,
                         threshold=(DEFAULT_MSG_THRESHOLD if use_semantic else None),
                         has_more=(has_more if use_semantic else False))

@app.route("/api/more-conversations")
def api_more_conversations():
    """API endpoint to load the rest of the conversations not shown by default.

    Default view shows conversations from the same calendar day last year; this
    endpoint returns all remaining conversations according to the selected sort.
    """
    conversations = load_conversations()
    
    # Add tags to conversations
    tags_data = load_tags_data()
    if tags_data:
        for conv in conversations:
            conv["tags"] = get_conversation_tags(conv["uuid"], tags_data)
    
    # Get sort parameter from query string
    sort_by = request.args.get('sort', 'messages')
    
    # Sort all conversations first
    if sort_by == 'recent':
        conversations.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    else:  # default to 'messages'
        conversations.sort(key=lambda x: x.get("message_count", 0), reverse=True)

    # Filter by same day last year and return the remaining ones
    same_day_conversations, remaining_conversations = filter_conversations_same_day_last_year(conversations)

    # Add tag colors to the response for client-side tag rendering
    tag_colors_map = {}
    for conv in remaining_conversations:
        if conv.get('tags'):
            for tag in conv['tags']:
                if tag not in tag_colors_map:
                    tag_colors_map[tag] = get_tag_color(tag)
    
    return jsonify({
        'conversations': remaining_conversations,
        'count': len(remaining_conversations),
        'tag_colors': tag_colors_map
    })

def perform_lexical_search(query, conversations):
    """Perform lexical search (adapted from main.py)."""
    matching_messages = []
    tags_data = load_tags_data()
    
    for conversation in conversations:
        for message in conversation.get("chat_messages", []):
            if query.lower() in message.get("text", "").lower():
                message_text = message.get("text", "")
                
                # Create snippet with highlighted query
                query_index = message_text.lower().find(query.lower())
                start = max(0, query_index - SNIPPET_LENGTH)
                end = min(len(message_text), query_index + len(query) + SNIPPET_LENGTH)
                snippet = message_text[start:end]
                
                # Create highlighted snippet for HTML display
                highlighted_snippet = re.sub(
                    re.escape(query),
                    lambda m: f'<mark>{m.group()}</mark>',
                    snippet,
                    flags=re.IGNORECASE,
                )
                
                prefix = "..." if start > 0 else ""
                suffix = "..." if end < len(message_text) else ""
                final_snippet = f"{prefix}{highlighted_snippet}{suffix}"
                
                # Parse message date
                created_at = message.get("created_at", "")
                try:
                    msg_date = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                    formatted_date = msg_date.strftime("%Y-%m-%d %H:%M")
                except:
                    formatted_date = created_at
                
                matching_messages.append({
                    "conversation_name": conversation["name"],
                    "conversation_uuid": conversation["uuid"],
                    "message": message,
                    "snippet": final_snippet,
                    "formatted_date": formatted_date,
                    "score": None,  # No score for lexical search
                    "conversation_tags": get_conversation_tags(conversation["uuid"], tags_data)  # Already filtered by get_conversation_tags
                })
    
    # Sort by most recent first
    matching_messages.sort(key=lambda x: x["message"].get("created_at", ""), reverse=True)
    return matching_messages

def perform_semantic_search(query, conversations):
    """Perform semantic search (adapted from main.py)."""
    tags_data = load_tags_data()
    try:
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
                        "conversation_uuid": conv.get("uuid")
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
        except Exception as e:
            print(f"Cache load error: {e}")
            raise RuntimeError(
                "Semantic search cache missing. Run build.py first to generate embeddings."
            )

        model = get_model()  # Use cached model

        with timer("Semantic search"):
            q_emb = model.encode([query])
            faiss.normalize_L2(q_emb)
            scores, indices = index.search(q_emb, TOP_K)
            
            matching_messages = []
            for score, idx in zip(scores[0], indices[0]):
                doc = documents[idx]
                text = doc["text"]
                preview = text[:PREVIEW_LENGTH] + ("..." if len(text) > PREVIEW_LENGTH else "")
                
                # Parse message date
                created_at = doc.get("created_at", "")
                try:
                    msg_date = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                    formatted_date = msg_date.strftime("%Y-%m-%d %H:%M")
                except:
                    formatted_date = created_at
                
                # Find the conversation UUID by looking up the conversation by title
                conversation_uuid = ""
                conversation_title = doc.get("title", "Unknown")
                for conv in conversations:
                    if conv.get("name") == conversation_title:
                        conversation_uuid = conv.get("uuid", "")
                        break
                
                # Create a message-like object for consistency
                message_obj = {
                    "text": text,
                    "sender": doc.get("sender", "unknown"),
                    "created_at": created_at,
                    "uuid": doc.get("uuid")
                }
                
                matching_messages.append({
                    "conversation_name": conversation_title,
                    "conversation_uuid": conversation_uuid,
                    "message": message_obj,
                    "snippet": preview,  # For semantic search, show preview instead of highlighted snippet
                    "formatted_date": formatted_date,
                    "score": float(score),
                    "conversation_tags": get_conversation_tags(conversation_uuid, tags_data)  # Already filtered by get_conversation_tags
                })
            
            return matching_messages
            
    except Exception as e:
        print(f"Semantic search error: {e}")
        # Fallback to empty results with error message
        return []

@app.route("/api/search/semantic")
def api_semantic_search_more():
    """Load semantic search results filtered by a score threshold window.

    Query params:
      - q: search query
      - threshold: include scores >= this threshold (float)
      - prev_threshold: optional, if provided, only return items with score < prev_threshold
    """
    query = request.args.get('q', '').strip()
    if not query:
        return jsonify({"results": [], "count": 0, "tag_colors": {}, "next_has_more": False})

    try:
        threshold = float(request.args.get('threshold', DEFAULT_MSG_THRESHOLD))
    except Exception:
        threshold = DEFAULT_MSG_THRESHOLD
    prev_threshold = request.args.get('prev_threshold')
    prev_threshold_val = None
    try:
        if prev_threshold is not None:
            prev_threshold_val = float(prev_threshold)
    except Exception:
        prev_threshold_val = None

    conversations = load_conversations()
    all_results = perform_semantic_search(query, conversations)
    # Filter by threshold (and previous upper bound if provided)
    filtered = []
    for r in all_results:
        sc = r.get('score')
        if sc is None:
            continue
        if sc >= threshold and (prev_threshold_val is None or sc < prev_threshold_val):
            filtered.append(r)

    # Compute next band availability
    next_threshold = max(0.0, threshold - THRESHOLD_STEP)
    next_has_more = any(((res.get('score') or 0) >= next_threshold) and ((res.get('score') or 0) < threshold) for res in all_results)

    # Tag color map for client-side tag rendering
    tag_colors_map = {}
    for r in filtered:
        for tag in (r.get('conversation_tags') or []):
            if tag not in tag_colors_map:
                tag_colors_map[tag] = get_tag_color(tag)

    return jsonify({
        'results': filtered,
        'count': len(filtered),
        'tag_colors': tag_colors_map,
        'next_has_more': next_has_more,
    })

@app.route("/api/conversation/<uuid>/similar")
def api_conversation_similar(uuid):
    """Load similar conversations for a given conversation using threshold windows.

    Query params:
      - threshold: include similarities >= this threshold (float)
      - prev_threshold: optional, if provided, only return items with similarity < prev_threshold
    """
    try:
        threshold = float(request.args.get('threshold', DEFAULT_CONV_THRESHOLD))
    except Exception:
        threshold = DEFAULT_CONV_THRESHOLD
    prev_threshold = request.args.get('prev_threshold')
    prev_val = None
    try:
        if prev_threshold is not None:
            prev_val = float(prev_threshold)
    except Exception:
        prev_val = None

    # Start from all similar and filter window
    try:
        all_similar = get_similar_conversations(uuid, top_k=TOP_K)
    except Exception as e:
        return jsonify({'results': [], 'count': 0, 'tag_colors': {}, 'next_has_more': False, 'error': str(e)}), 200

    window = []
    for s in all_similar:
        sc = s.get('similarity', 0.0)
        if sc >= threshold and (prev_val is None or sc < prev_val):
            window.append(s)

    # Compute next band availability
    # Indicate more if any items exist below the current threshold
    next_has_more = any((s.get('similarity', 0.0) < threshold) for s in all_similar)

    # Tag colors
    tag_colors_map = {}
    for s in window:
        for tag in (s.get('tags') or []):
            if tag not in tag_colors_map:
                tag_colors_map[tag] = get_tag_color(tag)

    return jsonify({
        'results': window,
        'count': len(window),
        'tag_colors': tag_colors_map,
        'next_has_more': next_has_more,
    })

@app.route("/clusters")
def clusters():
    """Show clusters overview with top 3 conversations per cluster."""
    clustering_data = load_clustering_results()
    
    if not clustering_data:
        return render_template("clusters.html", 
                             clusters=[], 
                             metadata=None, 
                             error="Clustering results not found. Run build.py first.")
    
    metadata = clustering_data.get("clustering_metadata", {})
    clusters = clustering_data.get("clusters", [])
    tags_data = load_tags_data()
    
    # Process clusters to show only top 3 conversations by message count
    processed_clusters = []
    for cluster in clusters:
        # Sort conversations by message count (descending) and take top 3
        conversations = sorted(
            cluster.get("conversations", []), 
            key=lambda x: x.get("message_count", 0), 
            reverse=True
        )
        top_conversations = conversations[:3]
        
        # Add tags to conversations
        for conv in top_conversations:
            conv["tags"] = get_conversation_tags(conv["uuid"], tags_data)
        
        processed_clusters.append({
            "cluster_id": cluster.get("cluster_id"),
            "size": cluster.get("size", 0),
            "top_conversations": top_conversations,
            "total_conversations": len(conversations)
        })
    
    return render_template("clusters.html", 
                         clusters=processed_clusters, 
                         metadata=metadata)

@app.route("/cluster/<int:cluster_id>")
def cluster_detail(cluster_id):
    """Show detailed view of a specific cluster."""
    clustering_data = load_clustering_results()
    
    if not clustering_data:
        return render_template("cluster_detail.html", 
                             cluster=None, 
                             error="Clustering results not found. Run build.py first.")
    
    # Find the specific cluster
    clusters = clustering_data.get("clusters", [])
    target_cluster = None
    for cluster in clusters:
        if cluster.get("cluster_id") == cluster_id:
            target_cluster = cluster
            break
    
    if not target_cluster:
        abort(404)
    
    # Sort conversations by message count (descending)
    conversations = sorted(
        target_cluster.get("conversations", []), 
        key=lambda x: x.get("message_count", 0), 
        reverse=True
    )
    
    # Add tags to conversations
    tags_data = load_tags_data()
    for conv in conversations:
        conv["tags"] = get_conversation_tags(conv["uuid"], tags_data)
    
    # Process dates for display
    for conv in conversations:
        for date_field in ["first_message", "last_message"]:
            if conv.get(date_field):
                try:
                    dt = datetime.fromisoformat(conv[date_field].replace("Z", "+00:00"))
                    conv[f"{date_field}_formatted"] = dt.strftime("%Y-%m-%d %H:%M")
                except:
                    conv[f"{date_field}_formatted"] = conv[date_field]
    
    return render_template("cluster_detail.html", 
                         cluster=target_cluster, 
                         conversations=conversations)

@app.route("/tags")
def tags_overview():
    """Show all tags sorted by frequency."""
    tags_with_freq = get_all_tags_with_frequency()
    tags_data = load_tags_data()
    
    metadata = None
    if tags_data:
        metadata = tags_data.get("collection_metadata", {})
    
    return render_template("tags.html", 
                         tags=tags_with_freq, 
                         metadata=metadata)

@app.route("/tag/<tag_name>")
def tag_detail(tag_name):
    """Show all conversations with a specific tag."""
    # Check if tag is valid first
    valid_tags = get_valid_tags()
    if tag_name not in valid_tags:
        abort(404)
    
    conversations = get_conversations_by_tag(tag_name)
    
    # Get sort parameter from query string
    sort_by = request.args.get('sort', 'messages')
    
    # Sort conversations based on parameter
    if sort_by == 'recent':
        conversations.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    else:  # default to 'messages'
        conversations.sort(key=lambda x: x.get("message_count", 0), reverse=True)
    
    # Add formatted dates and other metadata
    for conv in conversations:
        try:
            created_date = datetime.fromisoformat(conv.get("created_at", "").replace("Z", "+00:00"))
            conv["formatted_date"] = created_date.strftime("%Y-%m-%d %H:%M")
        except:
            conv["formatted_date"] = conv.get("created_at", "")
    
    return render_template("tag_detail.html", 
                         tag_name=tag_name, 
                         conversations=conversations,
                         sort_by=sort_by)

@app.route("/bookmarks")
def bookmarks_overview():
    """Show all bookmarked conversations."""
    conversations = get_bookmarked_conversations()  # Already sorted by bookmark time
    
    # Get sort parameter from query string
    sort_by = request.args.get('sort', 'bookmarked')
    
    # Sort conversations based on parameter
    if sort_by == 'messages':
        conversations.sort(key=lambda x: x.get("message_count", 0), reverse=True)
    elif sort_by == 'created':
        conversations.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    # else: default to 'bookmarked' - already sorted by bookmark timestamp
    
    # Add formatted dates and bookmark dates
    for conv in conversations:
        try:
            created_date = datetime.fromisoformat(conv.get("created_at", "").replace("Z", "+00:00"))
            conv["formatted_date"] = created_date.strftime("%Y-%m-%d %H:%M")
        except:
            conv["formatted_date"] = conv.get("created_at", "")
        
        # Format bookmark timestamp
        try:
            bookmark_date = datetime.fromisoformat(conv.get("bookmark_timestamp", "").replace("Z", "+00:00"))
            conv["formatted_bookmark_date"] = bookmark_date.strftime("%Y-%m-%d %H:%M")
        except:
            conv["formatted_bookmark_date"] = "Unknown"
    
    return render_template("bookmarks.html", 
                         conversations=conversations,
                         sort_by=sort_by)

@app.route("/summaries")
def summaries_overview():
    """Show all generated summaries."""
    summaries = load_summaries()
    
    # Add formatted timestamps for display
    for summary in summaries:
        try:
            timestamp = summary.get("timestamp", "")
            if timestamp:
                dt = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                summary["formatted_timestamp"] = dt.strftime("%Y-%m-%d %H:%M")
            else:
                summary["formatted_timestamp"] = "Unknown"
        except:
            summary["formatted_timestamp"] = "Unknown"
    
    return render_template("summaries.html", summaries=summaries)

@app.route("/api/bookmark/<uuid>", methods=["POST"])
def api_add_bookmark(uuid):
    """Add a conversation to bookmarks."""
    success = add_bookmark(uuid)
    return jsonify({"success": success, "bookmarked": True})

@app.route("/api/bookmark/<uuid>", methods=["DELETE"])
def api_remove_bookmark(uuid):
    """Remove a conversation from bookmarks."""
    success = remove_bookmark(uuid)
    return jsonify({"success": success, "bookmarked": False})

@app.route("/api/bookmark/<uuid>/status")
def api_bookmark_status(uuid):
    """Get bookmark status for a conversation."""
    bookmarked = is_bookmarked(uuid)
    return jsonify({"bookmarked": bookmarked})

def prettify_conversation(conv: dict) -> str:
    """Format a conversation for display, similar to build.py."""
    messages = conv.get("chat_messages", [])
    lines = []
    for msg in messages:
        sender = msg.get("sender", "unknown")
        text = msg.get("text", "")
        lines.append(f"{sender}: {text}")
    return "\n\n".join(lines)

@app.route("/api/summarize-conversations", methods=["POST"])
def api_summarize_conversations():
    """Generate AI summary of selected conversations using OpenRouter."""
    try:
        data = request.get_json()
        conversation_uuids = data.get("conversation_uuids", [])
        
        if not conversation_uuids:
            return jsonify({"success": False, "error": "No conversations provided"})
        
        # Load environment variables for API key
        dotenv.load_dotenv()
        api_key = os.getenv("OR_KEY")
        if not api_key:
            return jsonify({"success": False, "error": "OpenRouter API key not found in environment"})
        
        # Load conversations and filter to selected ones
        all_conversations = load_conversations()
        conv_lookup = {conv["uuid"]: conv for conv in all_conversations}
        
        selected_conversations = []
        total_words = 0
        
        for uuid in conversation_uuids:
            if uuid in conv_lookup:
                conv = conv_lookup[uuid]
                selected_conversations.append(conv)
                # Calculate word count
                for msg in conv.get("chat_messages", []):
                    total_words += len((msg.get("text", "")).split())
        
        if not selected_conversations:
            return jsonify({"success": False, "error": "No valid conversations found"})
        
        # Prepare conversations text for summarization
        conv_texts = []
        for conv in selected_conversations:
            conv_text = f"## {conv.get('name', 'Untitled')}\n{prettify_conversation(conv)}"
            conv_texts.append(conv_text)
        
        combined_text = "\n\n" + "="*50 + "\n\n".join(conv_texts)
        prompt = f"### Conversations to Summarize:\n{combined_text}\n\n### Your Summary:"
        
        # Call OpenRouter API
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        body = {
            "model": "openai/gpt-oss-120b",
            "messages": [
                {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "reasoning": {"effort": "low", "exclude": True},
            "provider": {"only": ["groq"]},
        }
        
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers=headers,
            json=body,
            timeout=120,  # Longer timeout for summarization
        )
        
        if response.status_code == 200:
            summary = response.json()["choices"][0]["message"]["content"]
            
            # Save summary to summaries.json
            summary_id = f"summary_{int(datetime.now().timestamp())}"
            summary_data = {
                "id": summary_id,
                "timestamp": datetime.now().isoformat(),
                "summary": summary,
                "word_count": total_words,
                "conversation_count": len(selected_conversations),
                "conversation_uuids": conversation_uuids,
                "conversation_titles": [conv.get("name", "Untitled") for conv in selected_conversations]
            }
            
            # Load existing summaries or create new list
            summaries_path = os.path.join(DATA_DIR, "summaries.json")
            try:
                if os.path.exists(summaries_path):
                    with open(summaries_path, "r", encoding="utf-8") as f:
                        summaries = json.load(f)
                else:
                    summaries = []
            except:
                summaries = []
            
            # Add new summary at the beginning (most recent first)
            summaries.insert(0, summary_data)
            
            # Save updated summaries
            try:
                with open(summaries_path, "w", encoding="utf-8") as f:
                    json.dump(summaries, f, indent=2, ensure_ascii=False)
            except Exception as e:
                return jsonify({"success": False, "error": f"Failed to save summary: {str(e)}"})
            
            return jsonify({
                "success": True,
                "summary_id": summary_id,
                "word_count": total_words,
                "conversations_processed": len(selected_conversations)
            })
        else:
            error_msg = f"OpenRouter API error {response.status_code}: {response.text[:200]}"
            return jsonify({"success": False, "error": error_msg})
            
    except Exception as e:
        return jsonify({"success": False, "error": f"Server error: {str(e)}"})

if __name__ == "__main__":
    import sys
    import os
    
    # Check if --no-preload flag is passed
    preload_model = "--no-preload" not in sys.argv
    
    # Only preload if we're not in Flask's reloader process
    if preload_model and not os.environ.get('WERKZEUG_RUN_MAIN'):
        print("Preloading SentenceTransformer model for faster semantic searches...")
        get_model()
        print("Model preloaded successfully!")
    elif not preload_model:
        print("Model preloading skipped (--no-preload flag detected)")
    
    if not os.environ.get('WERKZEUG_RUN_MAIN'):
        print("Starting Flask server...")
        print("Note: Use '--no-preload' flag to skip model preloading and save RAM")
    
    app.run(debug=True, host="127.0.0.1", port=5000)
    