# NotebookLM Clone — Restyled & Extended

An open-source implementation of Google's NotebookLM that grounds AI responses in your own documents with accurate, clickable citations — redesigned with a unified UI and extended with two new capabilities: AI-suggested follow-up questions in Chat, and AI-generated Show Notes in Studio.

> Originally built as part of the [AI Engineering Hub](https://github.com/patchy631/ai-engineering-hub) by [patchy631](https://github.com/patchy631). This fork restyles the UI and ships two feature extensions on top of the original RAG + podcast pipeline.

---

## ✨ What's New in This Version

**1. Unified design system** — Every screen (Sources, Chat, Studio) and the sidebar now shares one token-based design system: consistent color palette, card styling, typography, button/tab/input styling, instead of mismatched inline styles per screen.

**2. Smarter Chat** — After every answer, the assistant proposes 3 relevant follow-up questions as one-click chips, so you can keep exploring your sources without typing. The full conversation can also be exported as Markdown in one click.

**3. Richer Studio** — Alongside AI-generated podcasts, Studio now generates structured **Show Notes** (overview, key points, notable quotes) for any source — a fast, skimmable alternative to listening to audio. A session history panel tracks every podcast and show-notes set you've generated.

---

## Overview

NotebookLM Clone is a document-grounded AI assistant that lets you:

- Upload and process multiple document types (PDF, text, audio, YouTube videos, web pages)
- Ask questions and receive cited, verifiable answers — with AI-suggested follow-ups
- Maintain conversational context intelligently across sessions
- Generate AI podcasts *and* written show notes from your documents
- Use a clean, consistent interface across every screen

### Tech Stack

- PyMuPDF for complex document parsing with PDF, TXT and Markdown support
- AssemblyAI for audio transcription with speaker diarization
- Firecrawl for scraping and content extraction from websites
- Milvus vector database for efficient semantic search
- Zep's temporal knowledge graphs as the memory layer
- Kokoro as the open source Text-to-Speech model
- Streamlit for the interactive web UI

### UI

- Three-panel layout: Sources, Chat, Studio — now visually consistent end-to-end
- Interactive source citations with detailed metadata in chat responses
- AI-suggested follow-up questions after every chat response
- AI Podcast Generation: script generation + multi-speaker TTS
- AI Show Notes Generation: structured written summaries with key points and quotes

## Architecture

![architecture-diagram](assets/flow-diagram.jpg)

## Data Flow
1. Document Ingestion: User uploads PDF, audio, video, text, or web URL
2. Processing: Content extracted with metadata (page numbers, timestamps, and other metadata)
3. Chunking: Text split into overlapping segments preserving context
4. Embedding: Chunks converted to vector representations
5. Storage: Vectors stored in Milvus with citation metadata
6. Query: User asks question → Query embedded → Semantic search
7. Retrieval: Top-k relevant chunks retrieved with metadata
8. Generation: Agent generates cited response using memory, then proposes follow-up questions
9. Memory: Conversation saved to Zep for future context
10. Studio: On demand, the same retrieved content is turned into a podcast script + audio, or into structured show notes

## Installation & Setup

**Prerequisites**: Python 3.11

1. **Install dependencies:**
    First, install `uv` and set up the environment:
    ```bash
    # MacOS/Linux
    curl -LsSf https://astral.sh/uv/install.sh | sh

    # Windows
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    ```

    Install dependencies:
    ```bash
    uv venv
    source .venv/bin/activate  # MacOS/Linux
    .venv\Scripts\activate     # Windows

    uv sync

    # Additional steps (recommended)
    uv add -U yt-dlp           # for latest version
    uv pip install pip         # pip for TTS model dependencies
    ```

2. **Set up environment variables:**
   Create a `.env` file with your API keys as specified in `.env.example`:
   ```env
   OPENAI_API_KEY=<YOUR_OPENAI_API_KEY>
   ASSEMBLYAI_API_KEY=<YOUR_ASSEMBLYAI_API_KEY>
   FIRECRAWL_API_KEY=<YOUR_FIRECRAWL_API_KEY>
   ZEP_API_KEY=<YOUR_ZEP_API_KEY>
   ```

   Get the API keys here:
   - [Assembly AI →](https://www.assemblyai.com/)
   - [Zep AI →](https://www.getzep.com/)
   - [Firecrawl →](https://www.firecrawl.dev/)
   - [OpenAI →](https://openai.com)

## Usage
```bash
streamlit run app.py
```
The app will open at http://localhost:8501

![app UI](assets/app-UI.png)

## Project Structure
```
├── 📂 src/                            # Main source code
│   ├── 📂 audio_processing/           # Audio transcription and processing
│   ├── 📂 document_processing/        # Document parsing and chunking
│   ├── 📂 embeddings/                 # Vector embeddings generation
│   ├── 📂 generation/                 # RAG pipeline + follow-up question generation
│   │   └── 🤖 rag.py                  # generate_response() + generate_followup_questions()
│   ├── 📂 memory/                     # Zep conversation memory
│   ├── 📂 podcast/                    # Podcast script + TTS generation
│   ├── 📂 vector_database/            # Milvus vector storage and search
│   └── 📂 web_scraping/               # FireCrawl web scraping
│
├── 📱 app.py                          # Streamlit app — unified design system,
│                                       #   extended Chat (follow-ups + export) and
│                                       #   extended Studio (show notes + history)
├── 📋 pyproject.toml / uv.lock        # Dependencies
├── 📝 .env.example                    # Example configuration
└── 📝 README.md
```

## Key Features

- **Citation-First Approach** — every claim is backed by specific sources with page numbers and references, shown as interactive hover citations
- **AI-Suggested Follow-ups** — chat proposes your next question instead of leaving you with a blank box
- **Conversation Export** — download any chat thread as Markdown
- **Memory-Powered** — temporal knowledge graphs remember context and preferences across the session
- **Multi-Format Support** — PDFs, text files, audio, YouTube videos, and web content
- **AI Podcast Generation** — multi-speaker scripted audio discussions of your documents
- **AI Show Notes Generation** — structured written summaries (overview, key points, quotes) as a fast alternative to podcasts
- **Studio History** — every podcast and show-notes output is tracked for the session

## Credits

Built on top of the original [NotebookLM Clone](https://github.com/patchy631/ai-engineering-hub/tree/main/notebook-lm-clone) tutorial from the [AI Engineering Hub](https://github.com/patchy631/ai-engineering-hub). All credit for the original RAG pipeline, audio/podcast generation, and project scaffolding goes to the original author.

## Contribution

Contributions are welcome! Please fork the repository and submit a pull request with your improvements.
