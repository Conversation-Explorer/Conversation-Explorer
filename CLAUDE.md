# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a comprehensive Python conversation analysis and search platform that enables searching, browsing, clustering, tagging, bookmarking, and summarizing of ChatGPT and Claude conversation history. It features both command-line tools and a full-featured Flask web application with lexical search, semantic search, conversation clustering, AI-generated tagging, persistent bookmarking, and AI-powered bulk summarization capabilities.

## Core Architecture

### Main Components
- **build.py**: Preprocessing script that loads conversation data, generates embeddings, creates FAISS index, performs HDBSCAN clustering, and generates AI tags via OpenRouter
- **main.py**: Command-line search script that performs fast searches using cached artifacts
- **app.py**: Feature-rich Flask web application with conversation browsing, search, clustering, tagging, bookmarking, and AI summarization interfaces
- **Data Processing**: Loads and cleans conversation data from `data/conversations.json`
- **Search Capabilities**: 
  - **Lexical search**: Fast text matching with highlighted snippets
  - **Semantic search**: Vector embeddings using SentenceTransformer and FAISS similarity search
  - **Web search interface**: Interactive search with both modes and result filtering
- **Organization Features**:
  - **Conversation clustering**: HDBSCAN-based semantic grouping of related conversations
  - **AI-generated tagging**: Automated topic extraction and categorization
  - **Color-coded tags**: Visual organization with category-based color schemes
  - **Bookmarking system**: Persistent favorites with star icons across all conversation listings
  - **AI summarization**: Bulk conversation summarization using OpenRouter API with collapsible viewing
- **Web Interface**: Complete conversation management with browsing, sorting, searching, clustering, tagging, bookmarking, and summarizing
- **Caching System**: Efficient persistent cache in `./cache/` directory with data artifacts in `./data/`

### Key Technologies
- **FAISS**: Facebook AI Similarity Search for efficient vector similarity indexing
- **SentenceTransformers**: Using 'Alibaba-NLP/gte-multilingual-base' model for multilingual embeddings
- **HDBSCAN**: Hierarchical density-based clustering for conversation grouping
- **Flask**: Modern web framework for the browser interface with responsive design
- **OpenRouter API**: AI-powered tag generation and conversation summarization using GPT models
- **UV**: Fast Python package manager and virtual environment tool

### Data Flow
**Build Phase (build.py):**
1. Load conversations from `data/conversations.json`
2. Generate message-level embeddings using SentenceTransformer and create FAISS index for semantic search
3. Create conversation-level embeddings and perform HDBSCAN clustering
4. Generate AI tags per conversation via OpenRouter API using GPT models
5. Cache all artifacts (embeddings, indices, clusters, tags) in `./cache/` and `./data/`

**Runtime Phase (main.py):**
1. Load cached embeddings and FAISS index from cache
2. Perform lexical or semantic search based on operation
3. Return ranked results with highlighted snippets and similarity scores

**Web Application (app.py):**
1. Serve interactive web interface with navigation between conversations, bookmarks, summaries, clusters, and tags
2. Provide dual search modes (lexical/semantic) with real-time results
3. Display conversation clusters with preview of top conversations
4. Show color-coded tags with frequency-based organization
5. Enable bookmarking conversations with persistent storage
6. Generate AI summaries from selected bookmarked conversations
7. Enable sorting and filtering across all views

## Development Commands

### Running the Application

**Command Line Search:**
```bash
# First-time setup: preprocess conversation data
uv run build.py

# Then run searches
uv run main.py
```

**Web Interface:**
```bash
# Start the Flask web app (with model preloading for instant semantic search)
uv run app.py

# Or skip model preloading to save RAM
uv run app.py --no-preload

# Then open http://127.0.0.1:5000 in your browser
```

### Managing Dependencies
```bash
# Install dependencies
uv sync

# Add new dependency
uv add <package-name>

# Remove dependency
uv remove <package-name>

# Lock dependencies
uv lock
```

### Project Management
```bash
# Create virtual environment
uv venv

# Run with specific Python version
uv run --python 3.10 main.py
```

## Web Application Features

### Core Pages
- **Home (`/`)**: Browse all conversations with sorting by recency (default) or message count
- **Search (`/search`)**: Interactive search with lexical and semantic modes
- **Bookmarks (`/bookmarks`)**: View and manage bookmarked conversations with bulk summarization
- **Summaries (`/summaries`)**: Browse AI-generated summaries with collapsible viewing and copy-to-clipboard
- **Clusters (`/clusters`)**: View conversation clusters with top 3 conversations per cluster
- **Cluster Detail (`/cluster/<id>`)**: Full list of conversations in a specific cluster
- **Tags (`/tags`)**: Browse all tags sorted by frequency with usage statistics
- **Tag Detail (`/tag/<name>`)**: View all conversations with a specific tag
- **Conversation (`/conversation/<uuid>`)**: Read full conversation with all messages and bookmark button

### Search Features
- **Dual search modes**: Toggle between lexical (exact text) and semantic (meaning-based) search
- **Real-time results**: Instant search with highlighted snippets and similarity scores
- **Smart snippets**: Context-aware text previews with query highlighting
- **Result metadata**: Shows conversation, sender, dates, and related tags

### Organization & Browsing
- **Conversation clustering**: Discover related conversations grouped by semantic similarity
- **AI-generated tags**: Browse conversations by automatically extracted topics
- **Color-coded categories**: Visual organization with consistent category-based colors
- **Bookmarking system**: Star/unstar conversations from any listing page with persistent storage
- **Bulk summarization**: Select multiple bookmarked conversations for AI-generated summaries
- **Flexible sorting**: Sort by creation date (default) or message count across all views
- **Rich metadata**: Message counts, timestamps, and direct links to Claude.ai

### Bookmarking & Summarization
- **Universal bookmarking**: Star icons available on all conversation listings and individual conversation pages
- **Persistent storage**: Bookmarks saved to `data/bookmarks.json` with real-time sync
- **Bulk selection**: Multi-select conversations in bookmarks page with word count tracking
- **AI summarization**: Generate comprehensive summaries using OpenRouter API and GPT models
- **Summary management**: All summaries saved to `data/summaries.json` with metadata and timestamps
- **Collapsible viewing**: Summaries collapsed by default with 150-character preview
- **Copy functionality**: One-click copy-to-clipboard with visual feedback
- **Rich context**: Each summary includes conversation titles, word counts, and generation timestamps

### Performance Optimizations
- **Model preloading**: Optional SentenceTransformer model caching for instant semantic search
- **Efficient caching**: Persistent embeddings and indices with content-based invalidation
- **Smart loading**: Lazy loading and caching to minimize startup time and memory usage

## Code Structure

### Search Configuration (main.py)
The command-line search behavior is controlled by variables in main.py:56-57:
- `operation`: Either "lexical_search" or "semantic_search"
- `query`: The search term

### Data Management
- **Cache files**: Stored in `./cache/` directory (embeddings, FAISS indices)
- **Data artifacts**: Stored in `./data/` directory (conversations, clusters, tags, colors, bookmarks, summaries)
- **Cache invalidation**: Content-based hashing ensures cache consistency
- **Build dependency**: Run build.py when conversation data changes
- **Persistent user data**: Bookmarks and summaries automatically saved and restored

### Performance Monitoring
Comprehensive timing measurements for all major operations:
- File I/O and data loading
- Model loading and embedding generation
- FAISS index creation and search
- Clustering and tag generation
- Web request processing

## Input Data Format

### Required Files
The application requires these files in the `data/` directory:

**conversations.json** - Main conversation data:
```json
[
  {
    "uuid": "conversation_id",
    "name": "conversation_title",
    "created_at": "2024-01-01T00:00:00.000Z",
    "chat_messages": [
      {
        "uuid": "message_id",
        "text": "message_content",
        "sender": "human|assistant",
        "created_at": "timestamp"
      }
    ]
  }
]
```

### Generated Files (created by build.py)
**clustering_results.json** - Conversation clusters with metadata and statistics

**tax_tag_results.json** - AI-generated tags per conversation with extraction metadata

**tag_colors.json** - Color mapping for visual tag categorization:
```json
{
  "categoryColors": {
    "Software Development & Programming": "royalblue",
    "AI & Machine Learning": "darkorchid"
  },
  "tags": {
    "Python": "royalblue",
    "Machine Learning": "darkorchid"
  }
}
```

### User Data Files (created by web app)
**bookmarks.json** - User's bookmarked conversations with timestamps:
```json
{
  "conversation_uuid_1": "2024-01-01T12:00:00.000000",
  "conversation_uuid_2": "2024-01-02T15:30:00.000000"
}
```

**summaries.json** - AI-generated conversation summaries with metadata:
```json
[
  {
    "id": "summary_1704067200",
    "timestamp": "2024-01-01T00:00:00.000000",
    "summary": "Comprehensive AI-generated summary text...",
    "word_count": 1500,
    "conversation_count": 3,
    "conversation_uuids": ["uuid1", "uuid2", "uuid3"],
    "conversation_titles": ["Title 1", "Title 2", "Title 3"]
  }
]
```

## Getting Started

### Initial Setup
1. **Install dependencies**: `uv sync`
2. **Place conversations**: Add your `conversations.json` to `data/` directory
3. **Run preprocessing**: `uv run build.py` (generates embeddings, clusters, and tags)
4. **Start web app**: `uv run app.py`
5. **Browse**: Open http://127.0.0.1:5000

### Usage Tips
- **Search**: Use semantic search for concept-based queries, lexical for exact phrases
- **Clustering**: Discover conversation themes and related discussions
- **Tagging**: Browse by auto-generated topics and categories
- **Bookmarking**: Use star icons to save important conversations for quick access
- **Summarization**: Select multiple bookmarked conversations to generate AI summaries for research or review
- **Sorting**: Default to recency for chronological browsing, switch to message count for substantial conversations
- **Performance**: Enable model preloading for instant semantic search (uses ~500MB RAM)
- **API Key**: Set `OR_KEY` environment variable for tag generation and summarization features