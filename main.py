"""
Unified FastAPI Server for LibreChat Integration
Supports: RAG Q&A, Course Generation, MCQ Generation with citations
"""

from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime
import json
import asyncio
import uuid
import os
import logging
import re

from src.platinum.rag_qa import query_rag
from src.gold.hybrid_retriever import format_sources_block
from src.platinum.course_orchestrator import EnhancedCourseOrchestrator
from src.platinum.mcq_generator import generate_mcqs_with_sources, format_mcq_with_sources
from src.core.config_loader import CONFIG
from src.core.domain_profile import CURRENT_DOMAIN

# ==========================================================
# FASTAPI APP SETUP
# ==========================================================

app = FastAPI(
    title=f"Unified {CURRENT_DOMAIN.domain_label} RAG Server",
    description="RAG Q&A, Course Generation, and MCQ Generation API with Citations",
    version="2.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = CONFIG.resolve("static")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# ==========================================================
# MODELS
# ==========================================================

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    stream: bool = True
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = None
    top_k: Optional[int] = 5

# ==========================================================
# AUTH
# ==========================================================

def get_valid_tokens() -> dict:
    """
    Get valid authentication tokens from config: "[auth] tokens =
    token1:user1,token2:user2" (or the BTP_AUTH_TOKENS env var).

    There is deliberately NO built-in default token any more: the previous
    'default_token:default_user' fallback was a publicly known credential
    whenever the key was missing. A blank value (which configparser returns
    as "" instead of applying a fallback) used to reject every request
    silently; it now logs a loud warning at startup instead.
    """
    tokens_str = CONFIG.get('auth', 'tokens', fallback='') or ''
    tokens = {}
    for token_pair in tokens_str.split(','):
        if ':' in token_pair:
            token, user = token_pair.strip().split(':', 1)
            tokens[token] = user
    if not tokens:
        logging.warning(
            "⚠️ No auth tokens configured — every authenticated request will be "
            "rejected with 401. Set [auth] tokens = token:user (or BTP_AUTH_TOKENS)."
        )
    return tokens

VALID_TOKENS = get_valid_tokens()

async def get_current_user(authorization: str = Header(None)):
    if not authorization:
        raise HTTPException(status_code=401, detail="Authorization header missing")
    token = authorization.replace("Bearer ", "")
    if token not in VALID_TOKENS:
        raise HTTPException(status_code=401, detail="Invalid token")
    return VALID_TOKENS[token]

# ==========================================================
# FILESYSTEM HELPERS
# ==========================================================

def _source_link(src: dict) -> str:
    """
    Link target for a source in the chat reply: the source page URL, else the
    image's own URL — but only if it's an http(s) URL. For PDF-embedded images
    image_ref is a path on the server's disk, which must never end up in a
    link shown to users.
    """
    url = src.get('url')
    if url and url != '#':
        return url
    ref = src.get('image_ref') or ''
    return ref if ref.startswith('http') else '#'


def sanitize_for_filename(text: str, max_length: int = 80) -> str:
    """
    Strips characters invalid in Windows filenames (\\ / : * ? " < > |) and
    collapses whitespace to underscores, so a subject string can safely
    become part of a folder name regardless of its punctuation.

    Windows raises WinError 267 ("Nom de répertoire non valide") on any of
    these characters appearing in a path component — a plain
    space-to-underscore replace (the previous behaviour of the course
    generation endpoint below) doesn't catch them, so a subject containing
    a colon, slash, or question mark crashed course generation entirely
    instead of just producing an oddly-named folder.

    max_length caps the sanitized subject so that, combined with the
    "_<timestamp>" suffix and the nested "course_<timestamp>_<hex>" folder
    CourseOrchestrator.run() creates inside this one, the full path stays
    well clear of Windows' path-length limits even for a long subject line.
    """
    cleaned = re.sub(r'[\\/:*?"<>|]', '', text)
    cleaned = re.sub(r'\s+', '_', cleaned.strip())
    return cleaned[:max_length] or "sans_titre"

# ==========================================================
# STREAMING HELPERS
# ==========================================================

async def create_stream_chunk(message_id: str, model: str, content: str = "", 
                              finish_reason: Optional[str] = None):
    """Create OpenAI-compatible streaming chunk."""
    chunk_data = {
        "id": message_id,
        "object": "chat.completion.chunk",
        "created": int(datetime.now().timestamp()),
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {"content": content} if content else {},
            "finish_reason": finish_reason
        }]
    }
    return f"data: {json.dumps(chunk_data)}\n\n"

async def create_heartbeat(message_id: str, model: str):
    """Create heartbeat chunk (empty delta)."""
    return await create_stream_chunk(message_id, model, content="", finish_reason=None)

# ==========================================================
# RAG ENDPOINTS
# ==========================================================

@app.get("/rag/models")
async def rag_models(current_user: dict = Depends(get_current_user)):
    return {
        "object": "list",
        "data": [{
            "id": "rag-hybrid",
            "object": "model",
            "created": int(datetime.now().timestamp()),
            "owned_by": "custom"
        }]
    }

@app.post("/rag/api/chat/completions")
async def rag_chat(request: ChatRequest, current_user: dict = Depends(get_current_user)):
    """RAG Q&A endpoint with citation support."""
    user_messages = [msg for msg in request.messages if msg.role == "user"]
    if not user_messages:
        raise HTTPException(status_code=400, detail="No user message found")

    question = user_messages[-1].content
    top_k = request.top_k or CONFIG.getint('rag', 'default_top_k', fallback=5)

    if request.stream:
        async def stream():
            message_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

            try:
                # Run the blocking RAG call (retrieval + LLM generation) in the
                # executor ourselves, and send heartbeats while it's pending —
                # stream_rag_response() awaits query_rag() in full before
                # yielding anything, which leaves the SSE connection silent
                # for however long generation takes. If that includes a rate
                # -limit wait (generate_structured_json is throttled to
                # calls_per_minute=4, plus a 60s backoff on 429s), the
                # connection can go quiet long enough for LibreChat / a proxy
                # to kill it as "terminated" even though the server eventually
                # succeeds. Heartbeats (empty deltas) keep the connection alive.
                loop = asyncio.get_running_loop()
                task = loop.run_in_executor(None, query_rag, question, top_k)

                heartbeat_interval = CONFIG.getint('rag', 'heartbeat_interval', fallback=10)
                # Open the stream immediately, then wake the moment the task
                # finishes (asyncio.wait returns early) instead of sleeping out
                # the rest of the interval after the answer is already ready.
                yield await create_heartbeat(message_id, request.model)
                while True:
                    done, _pending = await asyncio.wait({task}, timeout=heartbeat_interval)
                    if done:
                        break
                    yield await create_heartbeat(message_id, request.model)

                answer_with_links, used_sources = await task

                answer_with_links += format_sources_block(used_sources)

                chunk_size = CONFIG.getint('rag', 'chunk_size', fallback=5)
                stream_delay = CONFIG.getfloat('rag', 'stream_delay', fallback=0.01)
                for i in range(0, len(answer_with_links), chunk_size):
                    yield await create_stream_chunk(message_id, request.model, answer_with_links[i:i + chunk_size])
                    await asyncio.sleep(stream_delay)

                yield await create_stream_chunk(message_id, request.model, finish_reason="stop")
                yield "data: [DONE]\n\n"

            except Exception as e:
                error_msg = f"\n\nError: {str(e)}"
                yield await create_stream_chunk(message_id, request.model, error_msg, "stop")
                yield "data: [DONE]\n\n"
        
        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"
            }
        )
    else:
        # query_rag is blocking (retrieval + LLM, with rate-limit waits).
        # Calling it directly inside this async handler froze the whole event
        # loop -- every other request and heartbeat -- until it returned.
        loop = asyncio.get_running_loop()
        answer_with_links, used_sources = await loop.run_in_executor(
            None, query_rag, question, top_k
        )

        answer_with_links += format_sources_block(used_sources)

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(datetime.now().timestamp()),
            "model": request.model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": answer_with_links},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": len(question.split()),
                "completion_tokens": len(answer_with_links.split()),
                "total_tokens": len(question.split()) + len(answer_with_links.split())
            }
        }

# ==========================================================
# COURSE GENERATION ENDPOINTS
# ==========================================================

@app.get("/course/models")
async def course_models(current_user: dict = Depends(get_current_user)):
    return {
        "object": "list",
        "data": [{
            "id": "course-generator",
            "object": "model",
            "created": int(datetime.now().timestamp()),
            "owned_by": "custom"
        }]
    }

@app.post("/course/api/chat/completions")
async def course_chat(request: ChatRequest, current_user: dict = Depends(get_current_user)):
    """Course generation endpoint with progress tracking."""
    user_messages = [msg for msg in request.messages if msg.role == "user"]
    if not user_messages:
        raise HTTPException(status_code=400, detail="No user message found")

    subject = user_messages[-1].content.strip()
    if not subject:
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(datetime.now().timestamp()),
            "model": request.model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "Veuillez fournir un sujet pour le cours."},
                "finish_reason": "stop"
            }]
        }

    async def stream():
        message_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_base_dir = str(CONFIG.get_path('course_generator', 'output_base_dir', fallback='course_outputs'))
            # Sanitized rather than a plain space replace — see
            # sanitize_for_filename's docstring for why: a subject
            # containing any of \ / : * ? " < > | (a colon, in the case
            # that surfaced this) previously crashed folder creation with
            # WinError 267 on Windows instead of just producing an oddly
            # spelled folder name.
            output_dir = os.path.join(output_base_dir, f"{sanitize_for_filename(subject)}_{timestamp}")

            orchestrator_config = {
                # Key names must match what EnhancedCourseOrchestrator reads via
                # cfg.get(...) ('top_k_per_query' / 'enhance_iterations'). The old
                # 'retriever_top_k' / 'enhancer_iterations' were silently ignored,
                # so config.ini's enhancer_iterations never took effect.
                'top_k_per_query': CONFIG.getint('course_generator', 'retriever_top_k', fallback=5),
                'enhance_iterations': CONFIG.getint('course_generator', 'enhancer_iterations', fallback=2),
                'enhancer_top_k': CONFIG.getint('course_generator', 'enhancer_top_k', fallback=5),
                'output_dir': output_dir,
                'min_chapters': CONFIG.getint('course_generator', 'min_chapters', fallback=5),
                # How much knowledge base each generator call sees (defaults
                # match the previously hardcoded 6000 / 7000 characters).
                'kb_outline_chars': CONFIG.getint('course_generator', 'kb_outline_chars', fallback=6000),
                'kb_detail_chars': CONFIG.getint('course_generator', 'kb_detail_chars', fallback=7000),
                'quality_validation': CONFIG.getboolean('course_generator', 'quality_validation', fallback=True),
                'use_cache': CONFIG.getboolean('course_generator', 'use_cache', fallback=True)
            }

            orchestrator = EnhancedCourseOrchestrator(orchestrator_config)

            loop = asyncio.get_running_loop()
            task = loop.run_in_executor(None, orchestrator.run, subject)

            heartbeat_interval = CONFIG.getint('course_generator', 'heartbeat_interval', fallback=10)
            yield await create_heartbeat(message_id, request.model)
            while True:
                done, _pending = await asyncio.wait({task}, timeout=heartbeat_interval)
                if done:
                    break
                yield await create_heartbeat(message_id, request.model)

            results = await task

            server_port = CONFIG.getint('server', 'port', fallback=8080)
            # Orchestrator returns: status, docx, md, pdf, structure, source_count, output_dir
            docx_path = results.get("docx", "")
            download_link = f"http://localhost:{server_port}/course/download/{docx_path}" if docx_path else ""

            structure = results.get("structure", {})
            total_chapters = structure.get("total_chapters", 0) if structure else 0
            meta = structure.get("generation_metadata", {}) if structure else {}
            source_count = results.get("source_count") or meta.get("total_sources", 0)

            final_text = (
                f"✅ Le cours a été généré avec succès !\n\n"
                f"Statistiques :\n"
                f"- Nombre total de chapitres : {total_chapters}\n"
                f"- Nombre total de sources : {source_count}\n\n"
            )
            if download_link:
                final_text += f"📥 **[Télécharger le cours (Word)]({download_link})**\n\n"

            pdf_path = results.get("pdf", "")
            if pdf_path:
                pdf_link = f"http://localhost:{server_port}/course/download/{pdf_path}"
                final_text += f"📄 **[Télécharger le cours (PDF)]({pdf_link})**\n\n"

            yield await create_stream_chunk(message_id, request.model, final_text, "stop")
            yield "data: [DONE]\n\n"

        except Exception as e:
            error_msg = f"❌ Erreur lors de la génération : {str(e)}"
            yield await create_stream_chunk(message_id, request.model, error_msg, "stop")
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )

@app.get("/course/download/{filename:path}")
async def course_download(filename: str):
    """Download generated course file."""
    # Security: resolve to an absolute path and require it to actually live
    # inside the configured course output directory, rather than just
    # substring-checking for "course_outputs" anywhere in the (attacker
    # controlled) path string — the old check could be bypassed with e.g.
    # "../course_outputs_fake/../../etc/passwd" style paths that still
    # contain the substring "course_outputs" without being inside it.
    allowed_extensions = (".docx", ".md", ".pdf")
    if not filename.endswith(allowed_extensions):
        raise HTTPException(status_code=403, detail="Access denied")

    base_dir = str(CONFIG.get_path('course_generator', 'output_base_dir', fallback='course_outputs'))

    # filename may come in as an absolute path (Windows) or relative — resolve
    # both against the base dir the same way
    candidate = filename if os.path.isabs(filename) else os.path.join(base_dir, filename)
    file_path = os.path.abspath(candidate)

    if os.path.commonpath([file_path, base_dir]) != base_dir:
        raise HTTPException(status_code=403, detail="Access denied")
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")

    media_type = "application/octet-stream"
    if file_path.endswith('.docx'):
        media_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    elif file_path.endswith('.md'):
        media_type = "text/markdown"

    return FileResponse(
        path=file_path,
        media_type=media_type,
        filename=os.path.basename(file_path)
    )

# ==========================================================
# MCQ GENERATION ENDPOINTS
# ==========================================================

@app.get("/mcq/models")
async def mcq_models(current_user: dict = Depends(get_current_user)):
    return {
        "object": "list",
        "data": [{
            "id": "mcq-generator",
            "object": "model",
            "created": int(datetime.now().timestamp()),
            "owned_by": "custom"
        }]
    }

@app.post("/mcq/api/chat/completions")
async def mcq_chat(request: ChatRequest, current_user: dict = Depends(get_current_user)):
    """MCQ generation endpoint with PDF & Citation support."""
    user_messages = [msg for msg in request.messages if msg.role == "user"]
    if not user_messages:
        raise HTTPException(status_code=400, detail="No user message found")

    content = user_messages[-1].content.strip()
    
    # Parse input (Regex for quantity and topic). Falls back to the
    # [mcq_generator] config defaults — not hardcoded literals — when the
    # user's message doesn't specify a value.
    num_match = re.search(r'(\d+)\s*(?:mcqs?|questions?)', content, re.IGNORECASE)
    num_mcqs = int(num_match.group(1)) if num_match else CONFIG.getint('mcq_generator', 'default_num_mcqs', fallback=5)
    
    difficulty = CONFIG.get('mcq_generator', 'default_difficulty', fallback='Intermediate')
    if "beginner" in content.lower() or "débutant" in content.lower():
        difficulty = "Beginner"
    elif "advanced" in content.lower() or "avancé" in content.lower():
        difficulty = "Advanced"
    
    # Detect language from user's message — explicit keyword wins, then auto-detect
    language = CONFIG.get('mcq_generator', 'default_language', fallback='French')
    content_lower = content.lower()
    if "english" in content_lower or "anglais" in content_lower or "in english" in content_lower:
        language = "English"
    elif "german" in content_lower or "allemand" in content_lower or "auf deutsch" in content_lower:
        language = "German"
    else:
        # Auto-detect from the prompt text itself
        try:
            from langdetect import detect as _detect
            detected = _detect(content)
            if detected == "en":
                language = "English"
            elif detected == "de":
                language = "German"
            # default stays the configured default for fr or any other lang
        except Exception:
            pass  # fallback to configured default

    # Real toggle now — previously this config key existed but no code
    # ever read it, so quality validation always ran unconditionally.
    quality_validation = CONFIG.getboolean('mcq_generator', 'quality_validation', fallback=True)
    
    # Topic cleanup
    topic = re.sub(r'\d+\s*(?:mcqs?|questions?)', '', content, flags=re.IGNORECASE)
    topic = re.sub(r'\b(?:beginner|intermediate|advanced|débutant|intermédiaire|avancé)\b', '', topic, flags=re.IGNORECASE)
    topic = re.sub(r'\b(?:english|french|german|anglais|français|allemand)\b', '', topic, flags=re.IGNORECASE)
    topic = topic.strip()

    if not topic:
        # Domain-driven fallback instead of a hardcoded BTP-specific topic —
        # previously "General Construction" regardless of active domain.
        topic = f"Général {CURRENT_DOMAIN.domain_label}"

    async def stream():
        message_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        
        try:
            # Generate MCQs
            loop = asyncio.get_running_loop()
            task = loop.run_in_executor(
                None,
                generate_mcqs_with_sources,
                topic,
                num_mcqs,
                difficulty,
                language,
                quality_validation
            )

            # MCQ generation can take over a minute (2 attempts x generation +
            # entailment check, behind the shared LLM rate limiter). Unlike the
            # RAG and course streams, this one had no heartbeats, so a proxy or
            # LibreChat could drop the idle connection.
            heartbeat_interval = CONFIG.getint('mcq_generator', 'heartbeat_interval', fallback=10)
            yield await create_heartbeat(message_id, request.model)
            while True:
                done, _pending = await asyncio.wait({task}, timeout=heartbeat_interval)
                if done:
                    break
                yield await create_heartbeat(message_id, request.model)

            mcq_exam, sources = await task
            
            if not mcq_exam or (len(mcq_exam) == 1 and "error" in mcq_exam[0]):
                error_msg = mcq_exam[0].get("error", "Unknown error") if mcq_exam else "No MCQs generated"
                yield await create_stream_chunk(message_id, request.model, f"❌ Error: {error_msg}", "stop")
                yield "data: [DONE]\n\n"
                return
            
            # --- FORMATTING WITH PDF GENERATION ---
            # We pass 'topic' here so the PDF has a title, and the chat output gets the link
            full_output = format_mcq_with_sources(mcq_exam, sources, topic=topic)
            
            # Stream result
            chunk_size = 50
            for i in range(0, len(full_output), chunk_size):
                chunk = full_output[i:i+chunk_size]
                yield await create_stream_chunk(message_id, request.model, chunk)
                await asyncio.sleep(0.01)
            
            yield await create_stream_chunk(message_id, request.model, finish_reason="stop")
            yield "data: [DONE]\n\n"
        
        except Exception as e:
            error_msg = f"❌ Error: {str(e)}"
            yield await create_stream_chunk(message_id, request.model, error_msg, "stop")
            yield "data: [DONE]\n\n"
    
    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )
    

# ==========================================================
# ROOT ENDPOINT
# ==========================================================

@app.get("/")
async def root():
    return {
        "status": "ok",
        "service": f"Unified {CURRENT_DOMAIN.domain_label} RAG Server",
        "version": "2.1.0",
        "endpoints": {
            "rag": {
                "models": "/rag/models",
                "chat": "/rag/api/chat/completions",
                "description": "RAG Q&A with source citations"
            },
            "course": {
                "models": "/course/models",
                "chat": "/course/api/chat/completions",
                "download": "/course/download/{filepath}",
                "description": "Course generation with sources (Word + PDF + Markdown)"
            },
            "mcq": {
                "models": "/mcq/models",
                "chat": "/mcq/api/chat/completions",
                "description": "MCQ generation with chunk-level source citations"
            }
        },
        "features": [
            "LLM response caching (70% cost reduction)",
            "Multi-provider routing (Mistral/Groq/HuggingFace)",
            "Hybrid retrieval (Elasticsearch + Qdrant + Neo4j)",
            "Chunk-level source citations",
            "Automatic retry logic",
            "Quality validation",
            "LibreChat compatible"
        ]
    }

# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":
    import uvicorn
    server_host = CONFIG.get('server', 'host', fallback='0.0.0.0')
    server_port = CONFIG.getint('server', 'port', fallback=8080)
    log_level = CONFIG.get('server', 'log_level', fallback='info')

    print(f"""
    ╔══════════════════════════════════════════════════════════════════╗
    ║          Unified {CURRENT_DOMAIN.domain_label} RAG Server
    ║                                                                  ║
    ║  RAG Q&A:       /rag/api/chat/completions                        ║
    ║  Course Gen:    /course/api/chat/completions                     ║
    ║  MCQ Gen:       /mcq/api/chat/completions  [WITH SOURCES!]       ║
    ║                                                                  ║
    ║  Interactive docs: http://localhost:{server_port}/docs           ║
    ╚══════════════════════════════════════════════════════════════════╝
    """)
    
    uvicorn.run(app, host=server_host, port=server_port, log_level=log_level)