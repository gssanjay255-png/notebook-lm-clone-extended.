import streamlit as st
import os
import tempfile
import time
import logging
from typing import List, Dict, Any
import uuid
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_interactive_citations(response_text: str, sources_used: List[Dict[str, Any]]) -> str:
    import re
    
    logger.info(f"Processing interactive citations for {len(sources_used)} sources")

    citation_map = {}
    for source in sources_used:
        ref = source.get('reference', '')
        if ref:
            match = re.search(r'\[(\d+)\]', ref)
            if match:
                num = match.group(1)
                citation_map[num] = source
    
    def replace_citation(match):
        """Replace citation number with interactive element"""
        full_match = match.group(0)  # e.g., '[1]'
        num = match.group(1)  # e.g., '1'
        
        if num in citation_map:
            source = citation_map[num]
            chunk_content = "Content not available"
            source_info = f"Source: {source.get('source_file', 'Unknown')}"
            
            if source.get('page_number'):
                source_info += f", Page: {source['page_number']}"
            
            try:
                if st.session_state.pipeline and st.session_state.pipeline['vector_db']:
                    chunk_id = source.get('chunk_id')
                    logger.info(f"Processing citation {num} with chunk_id: {chunk_id}")
                    
                    if chunk_id:
                        chunk_data = st.session_state.pipeline['vector_db'].get_chunk_by_id(chunk_id)
                        logger.info(f"Retrieved chunk data: {chunk_data is not None}")
                        
                        if chunk_data and chunk_data.get('content'):
                            chunk_content = chunk_data['content']
                            logger.info(f"Got chunk content: {len(chunk_content)} characters")
                            if len(chunk_content) > 300:
                                chunk_content = chunk_content[:300] + "..."
                        else:
                            chunk_content = "Chunk content not available"
                            logger.warning(f"Chunk data missing or no content: {chunk_data}")
                    else:
                        chunk_content = "No chunk ID provided"
                        logger.warning(f"No chunk_id in source: {source}")
                else:
                    chunk_content = "Vector database not available"
                    logger.warning("Pipeline or vector_db not available")
            except Exception as e:
                logger.error(f"Error retrieving chunk content for citation {num}: {e}")
                chunk_content = f"Error retrieving chunk content: {str(e)}"
            
            chunk_content_escaped = (chunk_content
                                    .replace('<', '&lt;')
                                    .replace('>', '&gt;')
                                    .replace('\n', '<br>')
                                    .replace('"', '&quot;'))
            source_info_escaped = (source_info
                                 .replace('<', '&lt;')
                                 .replace('>', '&gt;')
                                 .replace('"', '&quot;'))
            
            return f'''<span class="citation-number">
                {num}
                <div class="citation-tooltip">
                    <div class="tooltip-source">{source_info_escaped}</div>
                    <div class="tooltip-content">{chunk_content_escaped}</div>
                </div>
            </span>'''
        else:
            return full_match
    
    # Replace all citation patterns [1], [2], etc.
    interactive_text = re.sub(r'\[(\d+)\]', replace_citation, response_text)
    
    return interactive_text

from src.document_processing.doc_processor import DocumentProcessor
from src.embeddings.embedding_generator import EmbeddingGenerator
from src.vector_database.milvus_vector_db import MilvusVectorDB
from src.generation.rag import RAGGenerator
from src.memory.memory_layer import NotebookMemoryLayer
from src.audio_processing.audio_transcriber import AudioTranscriber
from src.audio_processing.youtube_transcriber import YouTubeTranscriber
from src.web_scraping.web_scraper import WebScraper
from src.podcast.script_generator import PodcastScriptGenerator
from src.podcast.text_to_speech import PodcastTTSGenerator

st.set_page_config(
    page_title="NotebookLM",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* ---------- Design tokens ---------- */
    :root {
        --bg-app: #0f1115;
        --bg-surface: #171a21;
        --bg-surface-2: #1f232c;
        --bg-surface-3: #262b35;
        --border-subtle: #2a2f3a;
        --border-strong: #383f4d;
        --accent: #7c6cf6;
        --accent-hover: #6857f4;
        --accent-soft: rgba(124, 108, 246, 0.14);
        --accent-2: #2dd4bf;
        --text-primary: #f3f4f8;
        --text-secondary: #a4abbd;
        --text-muted: #707790;
        --success: #34d399;
        --warning: #fbbf24;
        --danger: #f87171;
        --radius-sm: 8px;
        --radius-md: 12px;
        --radius-lg: 16px;
        --shadow-card: 0 1px 2px rgba(0,0,0,0.24), 0 8px 24px rgba(0,0,0,0.18);
        --font-stack: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    /* ---------- Base app surface ---------- */
    .stApp {
        background: radial-gradient(circle at 0% 0%, #1a1d27 0%, var(--bg-app) 45%) !important;
        font-family: var(--font-stack);
    }
    [data-testid="stSidebar"] {
        background: var(--bg-surface) !important;
        border-right: 1px solid var(--border-subtle);
    }
    [data-testid="stHeader"] { background: transparent; }

    /* ---------- Typography helpers ---------- */
    .app-title {
        font-size: 30px;
        font-weight: 700;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, var(--text-primary), var(--accent-2));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .app-subtitle {
        color: var(--text-secondary);
        font-size: 14px;
        margin-top: 2px;
    }
    .main-header {
        font-size: 20px;
        font-weight: 700;
        color: var(--text-primary);
        margin-bottom: 14px;
        display: flex;
        align-items: center;
        gap: 8px;
        letter-spacing: -0.01em;
    }
    .section-label {
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-size: 11px;
        font-weight: 700;
        color: var(--text-muted);
        margin: 18px 0 8px 0;
    }

    /* ---------- Cards (shared across all screens) ---------- */
    .card {
        background: var(--bg-surface-2);
        border: 1px solid var(--border-subtle);
        border-radius: var(--radius-md);
        padding: 16px 18px;
        box-shadow: var(--shadow-card);
    }

    /* ---------- Sources screen ---------- */
    .source-item {
        background: var(--bg-surface-2);
        border: 1px solid var(--border-subtle);
        border-radius: var(--radius-sm);
        padding: 12px 14px;
        margin: 8px 0;
        border-left: 3px solid var(--accent);
        transition: border-color 0.15s ease, transform 0.15s ease;
    }
    .source-item:hover {
        border-color: var(--accent);
        transform: translateX(2px);
    }
    .source-title {
        font-weight: 600;
        color: var(--text-primary);
        margin-bottom: 4px;
        font-size: 13.5px;
    }
    .source-meta {
        font-size: 11.5px;
        color: var(--text-muted);
    }
    .source-count {
        background: var(--accent-soft);
        color: var(--accent);
        border: 1px solid var(--accent);
        border-radius: 999px;
        padding: 3px 12px;
        font-size: 11.5px;
        font-weight: 700;
        display: inline-block;
    }
    .upload-area {
        border: 1.5px dashed var(--border-strong);
        border-radius: var(--radius-lg);
        padding: 40px;
        text-align: center;
        background: var(--bg-surface-2);
        margin: 20px 0;
    }
    .upload-text {
        color: var(--text-secondary);
        font-size: 15px;
        margin-bottom: 16px;
    }

    /* ---------- Chat screen ---------- */
    .chat-message {
        border-radius: var(--radius-md);
        padding: 14px 16px;
        margin: 10px 0;
        line-height: 1.5;
        font-size: 14.5px;
        box-shadow: var(--shadow-card);
    }
    .user-message {
        background: var(--accent);
        color: #ffffff;
        margin-left: 18%;
        border-radius: var(--radius-md) var(--radius-md) 4px var(--radius-md);
    }
    .assistant-message {
        background: var(--bg-surface-2);
        color: var(--text-primary);
        margin-right: 18%;
        border: 1px solid var(--border-subtle);
        border-left: 3px solid var(--accent-2);
        border-radius: var(--radius-md) var(--radius-md) var(--radius-md) 4px;
    }
    .citation {
        background: var(--bg-surface-3);
        border: 1px solid var(--border-subtle);
        border-radius: var(--radius-sm);
        padding: 4px 9px;
        font-size: 11px;
        color: var(--accent-2);
        margin: 2px;
        display: inline-block;
    }
    .citation-number {
        background: var(--accent);
        color: white;
        padding: 2px 7px;
        border-radius: var(--radius-sm);
        font-size: 11px;
        font-weight: 700;
        cursor: pointer;
        display: inline-block;
        margin: 0 2px;
        position: relative;
        transition: all 0.2s ease;
    }
    .citation-number:hover {
        background: var(--accent-hover);
        transform: scale(1.1);
    }
    .citation-tooltip {
        position: absolute;
        bottom: 100%;
        left: 50%;
        transform: translateX(-50%);
        background: var(--bg-surface-3);
        color: var(--text-primary);
        padding: 12px;
        border-radius: var(--radius-sm);
        box-shadow: var(--shadow-card);
        border: 1px solid var(--border-strong);
        max-width: 400px;
        width: max-content;
        z-index: 1000;
        font-size: 12px;
        line-height: 1.4;
        margin-bottom: 8px;
        opacity: 0;
        visibility: hidden;
        transition: opacity 0.3s ease, visibility 0.3s ease;
        pointer-events: none;
    }
    .citation-number:hover .citation-tooltip {
        opacity: 1;
        visibility: visible;
    }
    .citation-tooltip::after {
        content: '';
        position: absolute;
        top: 100%;
        left: 50%;
        transform: translateX(-50%);
        border: 6px solid transparent;
        border-top-color: var(--bg-surface-3);
    }
    .tooltip-source {
        font-weight: 700;
        color: var(--accent-2);
        margin-bottom: 6px;
        font-size: 11px;
    }
    .tooltip-content {
        max-height: 200px;
        overflow-y: auto;
        text-align: left;
    }
    .suggested-q {
        display: inline-block;
        background: var(--bg-surface-2);
        border: 1px solid var(--border-strong);
        color: var(--text-secondary);
        border-radius: 999px;
        padding: 6px 14px;
        margin: 4px 6px 4px 0;
        font-size: 12.5px;
    }

    /* ---------- Studio screen ---------- */
    .studio-card {
        background: var(--bg-surface-2);
        border: 1px solid var(--border-subtle);
        border-radius: var(--radius-md);
        padding: 18px 20px;
        margin: 10px 0;
        box-shadow: var(--shadow-card);
    }
    .studio-card.script-1 { border-left: 3px solid var(--accent); }
    .studio-card.script-2 { border-left: 3px solid var(--accent-2); }
    .podcast-history-item {
        background: var(--bg-surface-2);
        border: 1px solid var(--border-subtle);
        border-radius: var(--radius-sm);
        padding: 12px 14px;
        margin: 8px 0;
    }

    /* ---------- Shared form / button styling ---------- */
    .stButton > button {
        background: var(--accent);
        color: white;
        border-radius: var(--radius-sm);
        border: none;
        padding: 8px 22px;
        font-weight: 600;
        transition: background 0.15s ease, transform 0.1s ease;
    }
    .stButton > button:hover {
        background: var(--accent-hover);
        transform: translateY(-1px);
    }
    .stDownloadButton > button {
        background: var(--bg-surface-3);
        color: var(--text-primary);
        border: 1px solid var(--border-strong);
        border-radius: var(--radius-sm);
        font-weight: 600;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        border-bottom: 1px solid var(--border-subtle);
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: var(--radius-sm) var(--radius-sm) 0 0;
        color: var(--text-secondary);
        font-weight: 600;
        padding: 8px 16px;
    }
    .stTabs [aria-selected="true"] {
        color: var(--accent) !important;
        border-bottom: 2px solid var(--accent) !important;
    }
    [data-testid="stMetric"] {
        background: var(--bg-surface-2);
        border: 1px solid var(--border-subtle);
        border-radius: var(--radius-sm);
        padding: 10px 14px;
    }
    .stTextInput input, .stTextArea textarea, .stSelectbox div[data-baseweb="select"] {
        border-radius: var(--radius-sm) !important;
    }
    hr { border-color: var(--border-subtle) !important; }
</style>
""", unsafe_allow_html=True)

# Initialize session state
def init_session_state():
    if 'pipeline' not in st.session_state:
        st.session_state.pipeline = None
    if 'sources' not in st.session_state:
        st.session_state.sources = []
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'session_id' not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if 'show_source_dialog' not in st.session_state:
        st.session_state.show_source_dialog = False
    if 'pipeline_initialized' not in st.session_state:
        st.session_state.pipeline_initialized = False
    if 'podcast_history' not in st.session_state:
        st.session_state.podcast_history = []
    if 'show_notes_history' not in st.session_state:
        st.session_state.show_notes_history = []

def reset_chat():
    try:
        # Clear existing session from Zep if memory is available
        # if st.session_state.pipeline and st.session_state.pipeline['memory']:
        memory = st.session_state.pipeline['memory']
        try:
            memory.clear_session()
            st.success("✅ Zep session cleared and recreated")
        except Exception as e:
            st.warning(f"Could not clear Zep session: {str(e)}")
        
        st.session_state.chat_history = []
        st.session_state.session_id = str(uuid.uuid4())
        
        # Reinitialize memory with new session if available
        if st.session_state.pipeline and st.session_state.pipeline['memory']:
            new_memory = NotebookMemoryLayer(
                user_id="streamlit_user",
                session_id=st.session_state.session_id,
                create_new_session=True
            )
            st.session_state.pipeline['memory'] = new_memory
            st.success("✅ New Zep session initialized")
        
        st.success("✅ Chat reset successfully!")
        st.rerun()
        
    except Exception as e:
        st.error(f"❌ Error resetting chat: {str(e)}")

def initialize_pipeline():
    if st.session_state.pipeline_initialized:
        return True
    
    try:
        openai_key = os.getenv("OPENAI_API_KEY")
        assemblyai_key = os.getenv("ASSEMBLYAI_API_KEY")
        firecrawl_key = os.getenv("FIRECRAWL_API_KEY")
        zep_key = os.getenv("ZEP_API_KEY")
        
        with st.spinner("Initializing NotebookLM pipeline..."):
            doc_processor = DocumentProcessor()
            embedding_generator = EmbeddingGenerator()
            vector_db = MilvusVectorDB(
                db_path=f"./milvus_lite_{st.session_state.session_id[:8]}.db", 
                collection_name=f"collection_{st.session_state.session_id[:8]}"
            )
            
            rag_generator = RAGGenerator(
                embedding_generator=embedding_generator,
                vector_db=vector_db,
                openai_api_key=openai_key
            )
            
            audio_transcriber = AudioTranscriber(assemblyai_key) if assemblyai_key else None
            youtube_transcriber = YouTubeTranscriber(assemblyai_key) if assemblyai_key else None
            web_scraper = WebScraper(firecrawl_key) if firecrawl_key else None
            podcast_script_generator = PodcastScriptGenerator(openai_key) if openai_key else None
            
            try:
                podcast_tts_generator = PodcastTTSGenerator() if openai_key else None
                if podcast_tts_generator:
                    logger.info("PodcastTTSGenerator initialized successfully")
            except ImportError:
                logger.warning("Kokoro TTS not available. Podcast audio generation will be disabled.")
                podcast_tts_generator = None
            except Exception as e:
                logger.error(f"Error initializing TTS: {e}")
                podcast_tts_generator = None
            
            memory = None
            if zep_key:
                memory = NotebookMemoryLayer(
                    user_id="streamlit_user",
                    session_id=st.session_state.session_id,
                    create_new_session=True
                )
            
            st.session_state.pipeline = {
                'doc_processor': doc_processor,
                'embedding_generator': embedding_generator,
                'vector_db': vector_db,
                'rag_generator': rag_generator,
                'audio_transcriber': audio_transcriber,
                'youtube_transcriber': youtube_transcriber,
                'web_scraper': web_scraper,
                'podcast_script_generator': podcast_script_generator,
                'podcast_tts_generator': podcast_tts_generator,
                'memory': memory
            }
            
            st.session_state.pipeline_initialized = True
            st.success("✅ Pipeline initialized successfully!")
            return True
            
    except Exception as e:
        st.error(f"❌ Failed to initialize pipeline: {str(e)}")
        return False

def process_uploaded_files(uploaded_files):
    if not st.session_state.pipeline:
        return
    
    pipeline = st.session_state.pipeline

    with st.spinner(f"Processing {len(uploaded_files)} file(s)..."):
        for uploaded_file in uploaded_files:
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                    tmp_file.write(uploaded_file.getbuffer())
                    temp_path = tmp_file.name
                
                if uploaded_file.type.startswith('audio/'):
                    if pipeline['audio_transcriber']:
                        chunks = pipeline['audio_transcriber'].transcribe_audio(temp_path)
                        source_type = "Audio"
                        
                        for chunk in chunks:
                            chunk.source_file = uploaded_file.name
                    else:
                        st.warning(f"Audio processing not available for {uploaded_file.name}")
                        os.unlink(temp_path)
                        continue
                else:
                    chunks = pipeline['doc_processor'].process_document(temp_path)
                    source_type = "Document"
                    
                    for chunk in chunks:
                        chunk.source_file = uploaded_file.name
                
                if chunks:
                    embedded_chunks = pipeline['embedding_generator'].generate_embeddings(chunks)
                    
                    if len(st.session_state.sources) == 0:
                        pipeline['vector_db'].create_index(use_binary_quantization=False)
                    
                    pipeline['vector_db'].insert_embeddings(embedded_chunks)
                    
                    source_info = {
                        'name': uploaded_file.name,
                        'type': source_type,
                        'size': f"{len(uploaded_file.getbuffer()) / 1024:.1f} KB",
                        'chunks': len(chunks),
                        'uploaded_at': time.strftime("%Y-%m-%d %H:%M")
                    }
                    st.session_state.sources.append(source_info)
                    st.success(f"✅ Processed {uploaded_file.name}: {len(chunks)} chunks")
                
                os.unlink(temp_path)
                
            except Exception as e:
                st.error(f"❌ Failed to process {uploaded_file.name}: {str(e)}")
                if 'temp_path' in locals():
                    os.unlink(temp_path)

def process_urls(urls_text):
    if not st.session_state.pipeline or not st.session_state.pipeline['web_scraper']:
        st.warning("Web scraping not available (missing FIRECRAWL_API_KEY)")
        return
    
    urls = [url.strip() for url in urls_text.split('\n') if url.strip()]
    if not urls:
        return
    
    pipeline = st.session_state.pipeline
    
    with st.spinner(f"Scraping {len(urls)} URL(s)..."):
        for url in urls:
            try:
                chunks = pipeline['web_scraper'].scrape_url(url)
                
                if chunks:
                    for chunk in chunks:
                        chunk.source_file = url
                    
                    embedded_chunks = pipeline['embedding_generator'].generate_embeddings(chunks)
                    # Create index if first document
                    if len(st.session_state.sources) == 0:
                        pipeline['vector_db'].create_index(use_binary_quantization=False)
                    
                    pipeline['vector_db'].insert_embeddings(embedded_chunks)
                    source_info = {
                        'name': url,
                        'type': "Website",
                        'size': f"{len(chunks)} chunks",
                        'chunks': len(chunks),
                        'uploaded_at': time.strftime("%Y-%m-%d %H:%M")
                    }
                    st.session_state.sources.append(source_info)
                    st.success(f"✅ Scraped {url}: {len(chunks)} chunks")
                else:
                    st.warning(f"No content extracted from {url}")
                    
            except Exception as e:
                st.error(f"❌ Failed to scrape {url}: {str(e)}")

def process_youtube_video(youtube_url):
    if not st.session_state.pipeline or not st.session_state.pipeline['youtube_transcriber']:
        st.warning("YouTube processing not available (missing ASSEMBLYAI_API_KEY)")
        return
    
    pipeline = st.session_state.pipeline
    transcriber = pipeline['youtube_transcriber']
    
    with st.spinner("Processing YouTube video..."):
        try:
            chunks = transcriber.transcribe_youtube_video(youtube_url, cleanup_audio=True)
            
            if chunks:
                video_id = transcriber.extract_video_id(youtube_url)
                video_name = f"YouTube Video {video_id}"
                for chunk in chunks:
                    chunk.source_file = video_name
                
                embedded_chunks = pipeline['embedding_generator'].generate_embeddings(chunks)
                
                if len(st.session_state.sources) == 0:
                    pipeline['vector_db'].create_index(use_binary_quantization=False)
                
                pipeline['vector_db'].insert_embeddings(embedded_chunks)
                
                source_info = {
                    'name': video_name,
                    'type': "YouTube Video",
                    'size': f"{len(chunks)} utterances",
                    'chunks': len(chunks),
                    'uploaded_at': time.strftime("%Y-%m-%d %H:%M"),
                    'url': youtube_url,
                    'video_id': video_id
                }
                st.session_state.sources.append(source_info)
                st.success(f"✅ Processed YouTube video: {len(chunks)} utterances")
            else:
                st.warning("No transcript content extracted from the video")
                
        except Exception as e:
            st.error(f"❌ Failed to process YouTube video: {str(e)}")
            logger.error(f"YouTube processing error: {str(e)}")

def process_text(text_content):
    if not st.session_state.pipeline or not text_content.strip():
        return
    
    pipeline = st.session_state.pipeline
    
    with st.spinner("Processing text..."):
        try:
            with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as tmp_file:
                tmp_file.write(text_content)
                temp_path = tmp_file.name
            
            chunks = pipeline['doc_processor'].process_document(temp_path)
            
            original_name = f"Pasted Text ({time.strftime('%H:%M')})"
            for chunk in chunks:
                chunk.source_file = original_name
            
            if chunks:
                embedded_chunks = pipeline['embedding_generator'].generate_embeddings(chunks)
                
                if len(st.session_state.sources) == 0:
                    pipeline['vector_db'].create_index(use_binary_quantization=False)
                
                pipeline['vector_db'].insert_embeddings(embedded_chunks)
                
                source_info = {
                    'name': original_name,
                    'type': "Text",
                    'size': f"{len(text_content)} chars",
                    'chunks': len(chunks),
                    'uploaded_at': time.strftime("%Y-%m-%d %H:%M")
                }
                st.session_state.sources.append(source_info)
                st.success(f"✅ Processed text: {len(chunks)} chunks")
            
            os.unlink(temp_path)
            
        except Exception as e:
            st.error(f"❌ Failed to process text: {str(e)}")

def render_sources_sidebar():
    with st.sidebar:
        st.markdown('<div class="main-header">📚 Sources</div>', unsafe_allow_html=True)
        
        # if st.button("➕ Add", use_container_width=True):
        #     st.session_state.show_source_dialog = True
        
        # Display sources
        if st.session_state.sources:
            st.markdown(f'<div class="source-count">{len(st.session_state.sources)} sources</div>', unsafe_allow_html=True)
            
            for i, source in enumerate(st.session_state.sources):
                with st.container():
                    st.markdown(f'''
                    <div class="source-item">
                        <div class="source-title">{source['name']}</div>
                        <div class="source-meta">{source['type']} • {source['size']} • {source['chunks']} chunks</div>
                        <div class="source-meta">{source['uploaded_at']}</div>
                    </div>
                    ''', unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="card" style="text-align: center; color: var(--text-secondary);">
                <p style="margin: 0 0 4px 0;">Saved sources will appear here</p>
                <p style="font-size: 12.5px; color: var(--text-muted); margin: 0;">Click Add source above to add PDFs, websites, text, videos, or audio files.</p>
            </div>
            """, unsafe_allow_html=True)

def render_source_upload_dialog():
    st.markdown("### 📁 Add sources")
    st.markdown("""
    Sources let NotebookLM base its responses on the information that matters most to you.  
    (Examples: marketing plans, course reading, research notes, meeting transcripts, sales documents, etc.)
    """)
    
    # File upload section
    st.markdown("#### Upload sources")
    uploaded_files = st.file_uploader(
        "Drag & drop or choose file to upload",
        accept_multiple_files=True,
        type=['pdf', 'txt', 'md', 'mp3', 'wav', 'm4a', 'ogg'],
        help="Supported file types: PDF, .txt, Markdown, Audio (e.g. mp3)"
    )
    
    if uploaded_files:
        if st.button("Process Files"):
            process_uploaded_files(uploaded_files)
            st.rerun()
    
    # Tabs for different input methods
    tab1, tab2, tab3 = st.tabs(["🌐 Website", "🎥 YouTube", "📋 Paste text"])
    
    with tab1:
        st.markdown("#### Website URLs")
        urls_text = st.text_area(
            "Paste in Web URLs below to upload as sources",
            placeholder="https://example.com\nhttps://another-site.com",
            help="To add multiple URLs, separate with a space or new line.\nOnly the visible text on the website will be imported.\nPaid articles are not supported."
        )
        if st.button("Process URLs", key="url_btn") and urls_text.strip():
            process_urls(urls_text)
            st.rerun()
    
    with tab2:
        st.markdown("#### YouTube Videos")
        youtube_url = st.text_input(
            "Paste YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
            help="Paste a YouTube video URL to extract and transcribe its audio content"
        )
        
        if st.button("Process YouTube Video", key="youtube_btn") and youtube_url.strip():
            process_youtube_video(youtube_url.strip())
            st.rerun()
    
    with tab3:
        st.markdown("#### Paste copied text")
        text_content = st.text_area(
            "Paste your copied text below to upload as a source",
            placeholder="Paste text here...",
            height=200
        )
        if st.button("Process Text", key="text_btn") and text_content.strip():
            process_text(text_content)
            st.rerun()

def render_chat_interface():
    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        st.markdown('<div class="main-header">💬 Chat</div>', unsafe_allow_html=True)
    with col2:
        if st.session_state.chat_history:
            export_md = "\n\n".join(
                f"**{'You' if m['role'] == 'user' else 'Assistant'}:** {m['content']}"
                for m in st.session_state.chat_history
            )
            st.download_button(
                "⬇️ Export",
                data=export_md,
                file_name=f"chat_{int(time.time())}.md",
                mime="text/markdown",
                help="Download this conversation as Markdown",
                use_container_width=True,
            )
    with col3:
        if st.session_state.chat_history:
            if st.button("🗑️ Reset", help="Clear chat history and start new session", use_container_width=True):
                reset_chat()
    
    if not st.session_state.sources:
        st.markdown("""
        <div class="upload-area">
            <div class="upload-text">Add a source in the "Add Sources" tab to get started</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Display chat history
        pending_followup = None
        for idx, message in enumerate(st.session_state.chat_history):
            if message['role'] == 'user':
                st.markdown(f'''
                <div class="chat-message user-message">
                    <strong>You:</strong> {message['content']}
                </div>
                ''', unsafe_allow_html=True)
            else:
                content_to_display = message.get('interactive_content', message['content'])
                
                st.markdown(f'''
                <div class="chat-message assistant-message">
                    <strong>Assistant:</strong> {content_to_display}
                </div>
                ''', unsafe_allow_html=True)
                
                if 'citations' in message and not message.get('interactive_content'):
                    citation_html = "".join([f'<span class="citation">{cite}</span>' for cite in message['citations']])
                    st.markdown(f'<div style="margin-top: 8px;">{citation_html}</div>', unsafe_allow_html=True)

                followups = message.get('followups') or []
                if followups and idx == len(st.session_state.chat_history) - 1:
                    st.markdown('<div class="section-label">Suggested follow-ups</div>', unsafe_allow_html=True)
                    chip_cols = st.columns(len(followups))
                    for chip_col, suggestion in zip(chip_cols, followups):
                        with chip_col:
                            if st.button(suggestion, key=f"followup_{idx}_{suggestion[:20]}", use_container_width=True):
                                pending_followup = suggestion
        
        col1, col2 = st.columns([10, 1])
        with col1:
            query = st.text_input(
                "Upload a source to get started",
                value=pending_followup or "",
                placeholder="Ask me anything about your sources...",
                key="chat_input"
            )
        with col2:
            send_button = st.button("➤", key="send_btn")
        
        if (send_button or pending_followup) and (query.strip() or pending_followup) and st.session_state.pipeline:
            query = pending_followup or query
            with st.spinner("Thinking..."):
                try:
                    result = st.session_state.pipeline['rag_generator'].generate_response(query)
                    
                    # Add to chat history
                    st.session_state.chat_history.append({
                        'role': 'user',
                        'content': query
                    })
                    
                    interactive_response = None
                    if result.sources_used:
                        try:
                            interactive_response = create_interactive_citations(result.response, result.sources_used)
                            logger.info(f"Created interactive citations for {len(result.sources_used)} sources")
                        except Exception as e:
                            logger.error(f"Failed to create interactive citations: {e}")
                    else:
                        logger.info("No sources available for interactive citations")
                    
                    citations = []
                    for source in result.sources_used:
                        cite_text = f"Source: {source.get('source_file', 'Unknown')}"
                        if source.get('page_number'):
                            cite_text += f", Page: {source['page_number']}"
                        citations.append(cite_text)
                    
                    st.session_state.chat_history.append({
                        'role': 'assistant',
                        'content': result.response,
                        'interactive_content': interactive_response,
                        'citations': citations,
                        'sources_used': result.sources_used
                    })

                    try:
                        st.session_state.chat_history[-1]['followups'] = (
                            st.session_state.pipeline['rag_generator'].generate_followup_questions(
                                query, result.response
                            )
                        )
                    except Exception as e:
                        logger.warning(f"Follow-up suggestion generation skipped: {e}")
                    
                    if st.session_state.pipeline['memory']:
                        st.session_state.pipeline['memory'].save_conversation_turn(result)
                    
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"Error generating response: {str(e)}")

def generate_podcast(selected_source: str, podcast_style: str, podcast_length: str):
    if not st.session_state.pipeline or not st.session_state.pipeline['podcast_script_generator']:
        st.error("Podcast generation not available. Please check your OpenAI API key.")
        return
    
    pipeline = st.session_state.pipeline
    
    try:
        source_info = None
        for source in st.session_state.sources:
            if source['name'] == selected_source:
                source_info = source
                break
        
        if not source_info:
            st.error(f"Could not find source: {selected_source}")
            return
        
        # Gather content from the selected source
        with st.spinner(f"📚 Gathering content from {selected_source}..."):
            try:
                query_embedding = pipeline['embedding_generator'].generate_query_embedding(f"content from {selected_source}")
                search_results = pipeline['vector_db'].search(
                    query_embedding, 
                    limit=50,
                    filter_expr=f'source_file == "{selected_source}"'
                )
                
                if not search_results:
                    st.error(f"Could not find content for {selected_source}. Please try again.")
                    return
                
                search_results.sort(key=lambda x: x.get('chunk_index', 0))
                
            except Exception as e:
                st.error(f"Error retrieving content from {selected_source}: {e}")
                return
        
        with st.spinner("✍️ Generating podcast script..."):
            script_generator = pipeline['podcast_script_generator']
            
            if source_info['type'] == 'Website':
                # For websites, use the specialized website method
                from dataclasses import dataclass
                
                @dataclass
                class ChunkLike:
                    content: str
                
                chunks = [ChunkLike(content=result['content']) for result in search_results]
                
                podcast_script = script_generator.generate_script_from_website(
                    website_chunks=chunks,
                    source_url=selected_source,
                    podcast_style=podcast_style.lower(),
                    target_duration=podcast_length
                )
            else:
                # For documents, audio, text, etc., use the text method
                combined_content = "\n\n".join([result['content'] for result in search_results])
                
                podcast_script = script_generator.generate_script_from_text(
                    text_content=combined_content,
                    source_name=selected_source,
                    podcast_style=podcast_style.lower(),
                    target_duration=podcast_length
                )
            
            st.success(f"✅ Generated podcast script with {podcast_script.total_lines} dialogue segments!")
            
            # Store script in session state for audio generation
            st.session_state.current_podcast_script = podcast_script

            st.session_state.podcast_history.insert(0, {
                'source': selected_source,
                'style': podcast_style,
                'length': podcast_length,
                'total_lines': podcast_script.total_lines,
                'duration': podcast_script.estimated_duration,
                'created_at': time.strftime("%Y-%m-%d %H:%M"),
            })
        
        # Automatically generate audio if TTS is available
        tts_generator = pipeline.get('podcast_tts_generator')
        if tts_generator:
            with st.spinner("🎵 Generating podcast... This may take several minutes..."):
                try:
                    import tempfile
                    temp_dir = tempfile.mkdtemp(prefix="podcast_")
                    
                    # Generate audio
                    audio_files = tts_generator.generate_podcast_audio(
                        podcast_script=podcast_script,
                        output_dir=temp_dir,
                        combine_audio=True
                    )
                    
                    st.success(f"✅ Generated {len(audio_files)} audio files!")
                    
                    st.markdown("### 🎙️ Generated Podcast")
                    for audio_file in audio_files:
                        file_name = Path(audio_file).name
                        
                        if "complete_podcast" in file_name:
                            st.audio(audio_file, format="audio/wav")
                            
                            with open(audio_file, "rb") as f:
                                st.download_button(
                                    label="📥 Download Complete Podcast",
                                    data=f.read(),
                                    file_name=f"complete_podcast_{int(time.time())}.wav",
                                    mime="audio/wav"
                                )
                
                except Exception as e:
                    st.error(f"❌ Audio generation failed: {str(e)}")
                    logger.error(f"Audio generation error: {e}")
                    
                    if "No module named" in str(e):
                        st.error("🔧 Missing dependency. Please check the installation.")
                    elif "File" in str(e) and "not found" in str(e):
                        st.error("📁 File system error. Check permissions and disk space.")
        else:
            st.warning("⚠️ Audio generation not available - TTS not initialized.")
        
        # Display the generated script
        st.markdown("### 📝 Generated Podcast Script")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("📊 Total Lines", podcast_script.total_lines)
        with col2:
            st.metric("⏱️ Est. Duration", podcast_script.estimated_duration)
        with col3:
            st.metric("📚 Source Type", source_info['type'])
        
        # Display script content
        with st.expander("👀 View Complete Script", expanded=True):
            for i, line_dict in enumerate(podcast_script.script, 1):
                speaker, dialogue = next(iter(line_dict.items()))
                
                # Color code speakers
                if speaker == "Speaker 1":
                    st.markdown(f'<div class="studio-card script-1"><strong>👩 {speaker}:</strong> {dialogue}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="studio-card script-2"><strong>👨 {speaker}:</strong> {dialogue}</div>', unsafe_allow_html=True)
        
        script_json = podcast_script.to_json()
        st.download_button(
            label="📥 Download Script (JSON)",
            data=script_json,
            file_name=f"podcast_script_{int(time.time())}.json",
            mime="application/json"
        )
    
    except Exception as e:
        st.error(f"❌ Podcast generation failed: {str(e)}")
        logger.error(f"Podcast generation error: {e}")

def generate_show_notes(selected_source: str):
    """Generate structured written show notes/summary for a source.
    This is the second extension to the Studio feature: a fast, readable
    companion to the podcast — key points, themes, and quotes a user can
    skim or hand off instead of listening to audio.
    """
    if not st.session_state.pipeline or not st.session_state.pipeline.get('rag_generator'):
        st.error("Show notes generation not available. Please check your OpenAI API key.")
        return

    pipeline = st.session_state.pipeline

    try:
        with st.spinner(f"📚 Gathering content from {selected_source}..."):
            query_embedding = pipeline['embedding_generator'].generate_query_embedding(f"content from {selected_source}")
            search_results = pipeline['vector_db'].search(
                query_embedding,
                limit=50,
                filter_expr=f'source_file == "{selected_source}"'
            )
            if not search_results:
                st.error(f"Could not find content for {selected_source}. Please try again.")
                return
            search_results.sort(key=lambda x: x.get('chunk_index', 0))
            combined_content = "\n\n".join([r['content'] for r in search_results])[:12000]

        with st.spinner("✍️ Writing show notes..."):
            prompt = (
                "Summarize the following source material into structured show notes.\n"
                "Use this exact markdown layout:\n"
                "## Overview\n(2-3 sentence summary)\n\n"
                "## Key Points\n(5-8 bullet points)\n\n"
                "## Notable Quotes\n(1-3 short direct quotes if any stand out)\n\n"
                f"Source material:\n{combined_content}"
            )
            notes_markdown = pipeline['rag_generator'].llm.call(prompt)

        st.session_state.show_notes_history.insert(0, {
            'source': selected_source,
            'content': notes_markdown,
            'created_at': time.strftime("%Y-%m-%d %H:%M"),
        })
        st.success("✅ Show notes generated!")

    except Exception as e:
        st.error(f"❌ Show notes generation failed: {str(e)}")
        logger.error(f"Show notes generation error: {e}")


    st.markdown('<div class="main-header">🎙️ Studio</div>', unsafe_allow_html=True)
    
    if not st.session_state.sources:
        st.markdown("""
        <div class="card" style="text-align: center; padding: 40px; color: var(--text-secondary);">
            <p style="margin: 0 0 4px 0;">Studio output will be saved here.</p>
            <p style="font-size: 12.5px; color: var(--text-muted); margin: 0;">After adding sources, click to add Podcast Generation, Show Notes, and more!</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        col_podcast, col_notes = st.columns(2)

        with col_podcast:
            st.markdown("#### 🎙️ Generate Podcast")
            st.markdown("Create an AI-generated podcast discussion from your documents")

            source_names = [source['name'] for source in st.session_state.sources]
            selected_source = st.selectbox(
                "Select source for podcast",
                source_names,
                index=0 if source_names else None,
                help="Choose a document to create a podcast discussion about",
                key="podcast_source_select"
            )

            podcast_style = st.selectbox(
                "Podcast Style",
                ["Conversational", "Interview", "Debate", "Educational"]
            )
            podcast_length = st.selectbox(
                "Duration",
                ["5 minutes", "10 minutes", "15 minutes", "20 minutes"]
            )

            if st.button("🎙️ Generate Podcast", use_container_width=True):
                if selected_source:
                    generate_podcast(selected_source, podcast_style, podcast_length)
                else:
                    st.warning("Please select a source for the podcast")

        with col_notes:
            st.markdown("#### 📝 Generate Show Notes")
            st.markdown("Get a skimmable written summary with key points and quotes")

            notes_source = st.selectbox(
                "Select source for show notes",
                source_names,
                index=0 if source_names else None,
                help="Choose a document to summarize into show notes",
                key="notes_source_select"
            )

            if st.button("📝 Generate Show Notes", use_container_width=True):
                if notes_source:
                    generate_show_notes(notes_source)
                else:
                    st.warning("Please select a source for show notes")

        if st.session_state.show_notes_history:
            st.markdown('<div class="section-label">Latest show notes</div>', unsafe_allow_html=True)
            latest_notes = st.session_state.show_notes_history[0]
            st.markdown(f'<div class="studio-card script-2"><strong>{latest_notes["source"]}</strong> · {latest_notes["created_at"]}</div>', unsafe_allow_html=True)
            with st.expander("👀 View Show Notes", expanded=True):
                st.markdown(latest_notes['content'])
            st.download_button(
                "📥 Download Show Notes (Markdown)",
                data=latest_notes['content'],
                file_name=f"show_notes_{int(time.time())}.md",
                mime="text/markdown",
            )

        if st.session_state.podcast_history or st.session_state.show_notes_history:
            st.markdown('<div class="section-label">Studio history</div>', unsafe_allow_html=True)
            for p in st.session_state.podcast_history:
                st.markdown(f'''
                <div class="podcast-history-item">
                    🎙️ <strong>{p['source']}</strong> — {p['style']}, {p['length']}
                    <span class="source-meta">· {p['total_lines']} lines · {p['created_at']}</span>
                </div>
                ''', unsafe_allow_html=True)
            for n in st.session_state.show_notes_history:
                st.markdown(f'''
                <div class="podcast-history-item">
                    📝 <strong>{n['source']}</strong> show notes
                    <span class="source-meta">· {n['created_at']}</span>
                </div>
                ''', unsafe_allow_html=True)

def main():
    init_session_state()
    
    st.markdown("""
    <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 28px;">
        <div style="font-size: 34px;">🧠</div>
        <div>
            <h1 class="app-title">NotebookLM: Understand Anything</h1>
            <div class="app-subtitle">Sources → Chat → Studio. Turn any document, site, or recording into a grounded conversation and podcast.</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    if not initialize_pipeline():
        st.stop()
    
    render_sources_sidebar()
    
    tab1, tab2, tab3 = st.tabs(["📁 Add Sources", "💬 Chat", "🎙️ Studio"])
    with tab1:
        render_source_upload_dialog()
    with tab2:
        render_chat_interface()
    with tab3:
        render_studio_tab()
    
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: var(--text-muted); font-size: 11.5px;">
        NotebookLM can be inaccurate; please double check its responses.
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
