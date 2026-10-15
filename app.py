"""
CareerPilot FastAPI Application
Serves the REST API and the Interactive Web UI for:
1. Resume & Job Description Analyzer
2. RAG Knowledge Base Management
3. Skill-Gap Report Generator
4. Career Chat Assistant (Grounded Citations)
5. Interview Preparation Engine
"""

import os
import shutil
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, Request, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import Optional

import rag_engine

app = FastAPI(title="CareerPilot RAG", description="Evidence-Grounded Career & Interview Assistant")

# Setup directories
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"
DATA_DIR = BASE_DIR / "data"

STATIC_DIR.mkdir(exist_ok=True)
TEMPLATES_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

# Mount static files and templates
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


# ---------------------------------------------------------------------------
# Pydantic Request Models
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    query: str
    top_k: int = 4


class InterviewRequest(BaseModel):
    role: str = ""
    level: str = "Fresher"
    num_questions: int = 5
    format_type: str = "mixed"


class EvaluateAnswerRequest(BaseModel):
    question: str
    user_answer: str
    topic: str = ""
    level: str = "Fresher"


class SkillGapRequest(BaseModel):
    target_role: Optional[str] = None


class JobDescriptionTextRequest(BaseModel):
    title: str = "Job Description"
    content: str


# ---------------------------------------------------------------------------
# Page Route
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def serve_dashboard(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


# ---------------------------------------------------------------------------
# API: Status & Knowledge Base
# ---------------------------------------------------------------------------
@app.get("/api/status")
async def get_status():
    vs = rag_engine.VectorStoreManager()
    sources = vs.list_sources()
    total_chunks = vs.count()
    groq_k = os.getenv("GROQ_API_KEY", "").strip()
    gemini_k = os.getenv("GEMINI_API_KEY", "").strip()
    openai_k = os.getenv("OPENAI_API_KEY", "").strip()
    active_provider = "Vector Only"
    if groq_k and not groq_k.startswith("your_"):
        active_provider = "Groq Active"
    elif gemini_k and not gemini_k.startswith("your_"):
        active_provider = "Gemini Active"
    elif openai_k and not openai_k.startswith("your_") and not openai_k.startswith("#"):
        active_provider = "OpenAI Active"

    llm_ready = active_provider != "Vector Only"
    active_resume = vs.get_active_source("resume")
    active_job = vs.get_active_source("job_description")

    return {
        "status": "online",
        "total_chunks": total_chunks,
        "sources": sources,
        "llm_ready": llm_ready,
        "provider": active_provider,
        "active_resume": active_resume,
        "active_job": active_job,
    }


@app.post("/api/reindex-all")
async def reindex_all():
    """Clears and re-indexes all PDFs in the data folder."""
    all_docs = rag_engine.load_all_existing_data("data")
    if not all_docs:
        raise HTTPException(status_code=400, detail="No PDF files found in data folder.")

    chunks = rag_engine.chunk_documents(all_docs)
    vs = rag_engine.VectorStoreManager()
    
    # Reset collection
    try:
        vs.client.delete_collection(rag_engine.COLLECTION_NAME)
    except Exception:
        pass
    vs._init_chroma()

    added = vs.add_chunks(chunks)
    return {"message": f"Successfully re-indexed {len(all_docs)} pages into {added} chunks.", "total_chunks": vs.count()}


# ---------------------------------------------------------------------------
# API: 1. Resume & Job Description Analyzer
# ---------------------------------------------------------------------------
@app.post("/api/upload-resume")
async def upload_resume(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported for resumes.")

    save_path = DATA_DIR / file.filename
    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Process and index
    docs = rag_engine.load_pdf_file(save_path, document_type="resume")
    chunks = rag_engine.chunk_documents(docs)
    vs = rag_engine.VectorStoreManager()

    # Clear previous candidate resume chunks to isolate the new candidate
    vs.clear_document_type("resume")
    added = vs.add_chunks(chunks)

    # Preview text
    preview = docs[0].page_content[:500] if docs else ""
    return {
        "filename": file.filename,
        "document_type": "resume",
        "pages": len(docs),
        "chunks_indexed": added,
        "preview": preview,
        "message": f"Resume '{file.filename}' processed and set as active candidate."
    }


@app.post("/api/upload-job-description")
async def upload_job_description(
    file: UploadFile = File(None),
    job_text: str = Form(None),
    job_title: str = Form("Job Description")
):
    vs = rag_engine.VectorStoreManager()
    # Clear previous job descriptions to isolate the new specification
    vs.clear_document_type("job_description")

    if file and file.filename:
        if not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are supported for job descriptions.")
        save_path = DATA_DIR / file.filename
        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        docs = rag_engine.load_pdf_file(save_path, document_type="job_description")
        chunks = rag_engine.chunk_documents(docs)
        added = vs.add_chunks(chunks)
        preview = docs[0].page_content[:500] if docs else ""
        return {
            "source": file.filename,
            "document_type": "job_description",
            "chunks_indexed": added,
            "preview": preview,
            "message": f"Job description PDF '{file.filename}' uploaded and indexed."
        }
    elif job_text and job_text.strip():
        source_name = f"{job_title.strip().replace(' ', '_').lower()}.txt"
        docs = rag_engine.create_document_from_text(job_text, source_name=source_name, document_type="job_description")
        chunks = rag_engine.chunk_documents(docs)
        added = vs.add_chunks(chunks)
        return {
            "source": source_name,
            "document_type": "job_description",
            "chunks_indexed": added,
            "preview": job_text[:500],
            "message": f"Job description '{job_title}' indexed with {added} chunks."
        }
    else:
        raise HTTPException(status_code=400, detail="Please upload a PDF file or paste job description text.")


# ---------------------------------------------------------------------------
# API: 3. Skill-Gap Report
# ---------------------------------------------------------------------------
@app.post("/api/skill-gap")
async def get_skill_gap_report(payload: Optional[SkillGapRequest] = None):
    target_role = payload.target_role if payload else None
    report_data = rag_engine.generate_skill_gap_analysis(target_role=target_role)
    return report_data


# ---------------------------------------------------------------------------
# API: 4. Career Chat Assistant
# ---------------------------------------------------------------------------
@app.post("/api/chat")
async def chat_endpoint(payload: ChatRequest):
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    try:
        result = rag_engine.chat_with_careerpilot(payload.query, top_k=payload.top_k)
        return result
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            "answer": f"**Notice**: The assistant encountered an error ({str(e)}). Please check your internet connection and API keys.",
            "citations": []
        }


# ---------------------------------------------------------------------------
# API: 5. Interview Preparation
# ---------------------------------------------------------------------------
@app.post("/api/interview-prep")
async def interview_prep_endpoint(payload: InterviewRequest):
    result = rag_engine.generate_interview_prep(
        role=payload.role,
        level=payload.level,
        num_questions=payload.num_questions,
        format_type=payload.format_type or "mixed",
    )
    return result


@app.post("/api/evaluate-interview-answer")
async def evaluate_answer_endpoint(payload: EvaluateAnswerRequest):
    if not payload.user_answer.strip():
        raise HTTPException(status_code=400, detail="Answer cannot be empty.")
    result = rag_engine.evaluate_candidate_answer(
        question=payload.question,
        user_answer=payload.user_answer,
        topic=payload.topic,
        level=payload.level,
    )
    return result
