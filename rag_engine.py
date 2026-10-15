"""
CareerPilot RAG Engine
Domain-Agnostic, Evidence-Grounded Career & Interview Intelligence:
1. Universal Document Loading & Parsing (Resumes, Job Descriptions, Guides across any field)
2. Semantic Chunking (500 chars, 50 overlap)
3. Embedding Management (SentenceTransformers all-MiniLM-L6-v2)
4. Vector Store Management (ChromaDB with cosine distance)
5. Metadata-Filtered Semantic Retrieval with Verifiable Citations
6. Smart LLM Generation with multi-model failover (Groq -> Gemini -> OpenAI)
7. Domain-Agnostic Interview Preparation (Generates resume-driven questions)
8. Interactive Candidate Answer Evaluator (Scores and coaches candidate answers)
9. Personal Domain Career Mentor Assistant
"""

import os
import uuid
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

# Config
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = DATA_DIR / "vector_store"
COLLECTION_NAME = "pdf_documents"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# ---------------------------------------------------------------------------
# 1. Document Loading & Universal Type Detection
# ---------------------------------------------------------------------------
def detect_document_type(filename: str) -> str:
    fn = filename.lower()
    if "resume" in fn or "cv" in fn:
        return "resume"
    if "job" in fn or "description" in fn or "jd" in fn or "spec" in fn:
        return "job_description"
    if "interview" in fn or "practice" in fn:
        return "interview_guide"
    return "learning_resource"


def load_pdf_file(filepath: str | Path, document_type: str = None):
    from langchain_community.document_loaders import PyMuPDFLoader

    path = Path(filepath)
    doc_type = document_type or detect_document_type(path.name)
    loader = PyMuPDFLoader(str(path))
    raw_docs = loader.load()

    processed_docs = []
    for doc in raw_docs:
        raw_page = doc.metadata.get("page", 0)
        doc.metadata["page"] = int(raw_page) + 1  # 1-indexed for humans
        doc.metadata["source"] = path.name
        doc.metadata["document_type"] = doc_type
        processed_docs.append(doc)
    return processed_docs


def create_document_from_text(text: str, source_name: str, document_type: str = "job_description"):
    from langchain_core.documents import Document

    return [
        Document(
            page_content=text.strip(),
            metadata={
                "source": source_name,
                "page": 1,
                "document_type": document_type,
            },
        )
    ]


def load_all_existing_data(folder_path="data"):
    all_docs = []
    folder = Path(folder_path)
    if not folder.exists():
        return all_docs

    ignored_files = {"junior_genai_interview_practice.pdf", "rag_and_embeddings_learning_guide.pdf"}
    for file_path in sorted(folder.glob("*.pdf")):
        if file_path.name in ignored_files:
            continue
        docs = load_pdf_file(file_path)
        all_docs.extend(docs)
    return all_docs


# ---------------------------------------------------------------------------
# 2. Document Chunking
# ---------------------------------------------------------------------------
def chunk_documents(documents, chunk_size=500, chunk_overlap=50):
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(documents)


# ---------------------------------------------------------------------------
# 3. Embedding Manager
# ---------------------------------------------------------------------------
class EmbeddingManager:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(EmbeddingManager, cls).__new__(cls)
            cls._instance._init_model()
        return cls._instance

    def _init_model(self):
        from sentence_transformers import SentenceTransformer
        try:
            self.model = SentenceTransformer(EMBEDDING_MODEL_NAME, local_files_only=True)
        except Exception:
            self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    def encode(self, texts: list[str]):
        return self.model.encode(texts)


# ---------------------------------------------------------------------------
# 4. Vector Store Manager (ChromaDB with Cosine Metric)
# ---------------------------------------------------------------------------
class VectorStoreManager:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(VectorStoreManager, cls).__new__(cls)
            cls._instance._init_chroma()
        return cls._instance

    def _init_chroma(self):
        import chromadb

        os.makedirs(str(CHROMA_DIR), exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))

        try:
            col = self.client.get_collection(COLLECTION_NAME)
            if col.metadata.get("hnsw:space") != "cosine":
                self.client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine", "description": "CareerPilot vector store"},
        )

    def add_chunks(self, chunks):
        if not chunks:
            return 0

        embedder = EmbeddingManager()
        texts = [c.page_content for c in chunks]
        embeddings = embedder.encode(texts)

        ids, metadatas, documents = [], [], []
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            ids.append(f"doc_{uuid.uuid4()}")
            meta = dict(chunk.metadata)
            meta["doc_index"] = i
            meta["content_length"] = len(chunk.page_content)
            metadatas.append(meta)
            documents.append(chunk.page_content)

        self.collection.add(
            ids=ids,
            metadatas=metadatas,
            documents=documents,
            embeddings=embeddings.tolist(),
        )
        return len(chunks)

    def count(self):
        return self.collection.count()

    def clear_document_type(self, doc_type: str):
        """Removes all chunks of a specific type (e.g., 'resume' or 'job_description')"""
        try:
            self.collection.delete(where={"document_type": doc_type})
        except Exception as e:
            print(f"Notice: clearing {doc_type} returned: {e}")

    def get_active_source(self, doc_type: str) -> str:
        """Returns the active filename for a given document type"""
        sources = self.list_sources()
        for s in sources:
            if s.get("type") == doc_type:
                return s.get("source")
        return ""

    def list_sources(self):
        """Returns distinct source filenames, types, and chunk counts"""
        total = self.collection.count()
        if total == 0:
            return []

        data = self.collection.get(include=["metadatas"])
        sources_map = {}
        for meta in data.get("metadatas", []):
            src = meta.get("source", "unknown")
            doc_type = meta.get("document_type", "unknown")
            if src not in sources_map:
                sources_map[src] = {"source": src, "type": doc_type, "chunks": 0}
            sources_map[src]["chunks"] += 1
        return list(sources_map.values())


# ---------------------------------------------------------------------------
# 5. Semantic Retriever
# ---------------------------------------------------------------------------
def retrieve_evidence(query: str, top_k: int = 4, document_type: str = None, source: str = None) -> list[dict]:
    vs = VectorStoreManager()
    if vs.count() == 0:
        return []

    embedder = EmbeddingManager()
    query_vector = embedder.encode([query])[0].tolist()

    where_filter = None
    if document_type and source:
        where_filter = {"$and": [{"document_type": document_type}, {"source": source}]}
    elif document_type:
        where_filter = {"document_type": document_type}
    elif source:
        where_filter = {"source": source}

    query_params = {
        "query_embeddings": [query_vector],
        "n_results": min(top_k, vs.count()),
    }
    if where_filter:
        query_params["where"] = where_filter

    try:
        results = vs.collection.query(**query_params)
        if not results.get("documents") or not results["documents"][0]:
            if "where" in query_params:
                query_params.pop("where")
                results = vs.collection.query(**query_params)
    except Exception:
        query_params.pop("where", None)
        results = vs.collection.query(**query_params)

    evidence = []
    if results.get("documents") and results["documents"][0]:
        for i, (doc, dist, meta) in enumerate(
            zip(results["documents"][0], results["distances"][0], results["metadatas"][0])
        ):
            sim = 1.0 - float(dist)
            evidence.append({
                "rank": i + 1,
                "text": doc,
                "score": round(sim, 4),
                "source": meta.get("source", "unknown"),
                "page": meta.get("page", 1),
                "document_type": meta.get("document_type", "general"),
            })
    return evidence


# ---------------------------------------------------------------------------
# 6. Smart LLM Engine with Credit Checks & Multi-Model Failover
# ---------------------------------------------------------------------------
def execute_llm_with_smart_fallback(prompt: str) -> tuple[str, str]:
    """
    Tries configured LLMs in order:
    1. Groq (Free fast tier)
    2. Google Gemini (Generous free tier)
    3. OpenAI (Standard billing)
    Catches quota/credit issues and seamlessly falls back.
    """
    load_dotenv(dotenv_path=ENV_PATH, override=True)

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    candidate_providers = []

    # 1. Groq Candidates
    if groq_key and not groq_key.startswith("your_"):
        candidate_providers.append({
            "name": "Groq (openai/gpt-oss-120b)",
            "fn": lambda: _call_groq(groq_key, "openai/gpt-oss-120b", prompt),
        })
        candidate_providers.append({
            "name": "Groq (llama-3.1-8b-instant)",
            "fn": lambda: _call_groq(groq_key, "llama-3.1-8b-instant", prompt),
        })

    # 2. Gemini Candidate
    if gemini_key and not gemini_key.startswith("your_"):
        candidate_providers.append({
            "name": "Google Gemini (gemini-2.5-flash)",
            "fn": lambda: _call_gemini(gemini_key, "gemini-2.5-flash", prompt),
        })

    # 3. OpenAI Candidate
    if openai_key and not openai_key.startswith("your_") and not openai_key.startswith("#"):
        candidate_providers.append({
            "name": "OpenAI (gpt-4o-mini)",
            "fn": lambda: _call_openai(openai_key, "gpt-4o-mini", prompt),
        })

    errors_encountered = []

    for provider in candidate_providers:
        try:
            response_text = provider["fn"]()
            if response_text and response_text.strip():
                return response_text, provider["name"]
        except Exception as e:
            err_msg = str(e)
            errors_encountered.append(f"{provider['name']}: {err_msg[:90]}")

    error_summary = " | ".join(errors_encountered) if errors_encountered else "No active LLM API keys configured in .env"
    return None, error_summary


def _call_groq(api_key: str, model: str, prompt: str) -> str:
    from langchain_groq import ChatGroq
    llm = ChatGroq(groq_api_key=api_key, model_name=model, temperature=0.1)
    return llm.invoke(prompt).content


def _call_gemini(api_key: str, model: str, prompt: str) -> str:
    from langchain_google_genai import ChatGoogleGenerativeAI
    llm = ChatGoogleGenerativeAI(google_api_key=api_key, model=model, temperature=0.1)
    return llm.invoke(prompt).content


def _call_openai(api_key: str, model: str, prompt: str) -> str:
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(openai_api_key=api_key, model=model, temperature=0.1, max_tokens=1024)
    return llm.invoke(prompt).content


# ---------------------------------------------------------------------------
# 7. Domain-Agnostic Career Assistant (Personal Domain Helper)
# ---------------------------------------------------------------------------
def chat_with_careerpilot(question: str, top_k: int = 5) -> dict:
    """
    Answers user queries grounded in retrieved resume and reference evidence.
    Functions as an expert technical mentor for ANY domain (Web, Cloud, Data, AI, Mobile, Embedded, etc.).
    """
    vs = VectorStoreManager()
    active_resume = vs.get_active_source("resume")

    # If the user is asking about their resume, projects, or background, query the active resume directly
    q_lower = question.lower()
    is_resume_query = any(k in q_lower for k in ["resume", "project", "my", "skill", "strength", "experience", "education", "background", "career", "interview"])

    if active_resume and is_resume_query:
        evidence = retrieve_evidence(question, top_k=top_k, document_type="resume", source=active_resume)
        if not evidence:
            evidence = retrieve_evidence(question, top_k=top_k)
    else:
        evidence = retrieve_evidence(question, top_k=top_k)

    # Filter out synthetic demo files (junior_genai) if a real candidate resume is active
    if active_resume:
        clean_evidence = [x for x in evidence if not x.get("source", "").startswith("junior_genai")]
        if clean_evidence:
            evidence = clean_evidence

    if not evidence:
        return {
            "answer": "I could not find relevant context in your uploaded resume. Please upload your resume in Tab 1 (Intake).",
            "citations": [],
        }

    context_parts = []
    for item in evidence:
        context_parts.append(
            f"[Evidence {item['rank']}] Source: {item['source']} (Page {item['page']}):\n{item['text']}"
        )
    context_str = "\n\n".join(context_parts)

    prompt = f"""You are CareerPilot, a senior technical mentor and dedicated career assistant across all engineering and professional domains (Full-Stack, Cloud/DevOps, AI/ML, Data Engineering, Cyber, Mobile, Embedded, Product, Finance, etc.).

The candidate is seeking your guidance regarding their resume, domain doubts, technical concepts, project explanations, or interview strategy.

GUIDELINES:
1. Ground your advice directly in the candidate's actual projects, skills, education, and tools found in the evidence below.
2. If the user has doubts about technical concepts or tools on their resume, provide crystal-clear, domain-accurate explanations with practical examples and interview talking points.
3. If the user asks how to describe a project or explain a skill, provide structured advice (e.g., STAR framework: Situation, Task, Action, Result).
4. Do NOT refer to raw system file names like 'junior_genai_interview_practice' or synthetic file labels. Refer naturally to the candidate's verified resume and projects.
5. If something is NOT mentioned in their documents, be transparent and provide general industry best practices while noting it is not on their resume.

USER QUESTION:
{question}

RETRIEVED CANDIDATE & KNOWLEDGE EVIDENCE:
{context_str}

MENTOR RESPONSE:"""

    answer_text, model_used = execute_llm_with_smart_fallback(prompt)
    if not answer_text:
        answer_text = f"Notice: No active LLM provider was available ({model_used}). Here are the relevant passages retrieved from your documents:\n\n{context_str}"

    return {"answer": answer_text, "citations": evidence}


# ---------------------------------------------------------------------------
# 8. Domain-Agnostic Skill-Gap Assessment
# ---------------------------------------------------------------------------
def generate_skill_gap_analysis(target_role: str = None, candidate_source: str = None) -> dict:
    """Compares candidate's resume evidence against job description requirements for ANY domain."""
    vs = VectorStoreManager()
    active_resume = candidate_source or vs.get_active_source("resume")
    active_job_source = vs.get_active_source("job_description")

    # 1. Retrieve resume evidence strictly for the active candidate
    resume_evidence = retrieve_evidence(
        "Technical skills, projects, tools, frameworks, education, and practical experience",
        top_k=7,
        document_type="resume",
        source=active_resume if active_resume else None,
    )

    if not resume_evidence:
        return {
            "report": "### No Active Candidate Resume Found\n\nPlease upload a candidate resume PDF in Tab 1 (Document Intake) before running the competency audit.",
            "job_sources": [],
            "resume_sources": [],
            "candidate": "None",
            "target_role": target_role or "None",
        }

    # 2. Retrieve job description evidence
    use_job_source = None
    if active_job_source:
        if not target_role or any(w in active_job_source.lower() for w in target_role.lower().split() if len(w) > 3):
            use_job_source = active_job_source

    job_query = f"{target_role} required technical skills, qualifications, responsibilities, tools" if target_role else "Required technical skills, qualifications, responsibilities, tools, and experience for the role"
    job_evidence = []
    if use_job_source:
        job_evidence = retrieve_evidence(
            job_query,
            top_k=6,
            document_type="job_description",
            source=use_job_source,
        )

    if not job_evidence and target_role:
        job_evidence = retrieve_evidence(f"{target_role} core technical competencies, tools, frameworks, and architecture", top_k=5)

    job_text = "\n\n".join([f"[Job Req {i+1}] ({x['source']} p.{x['page']}): {x['text']}" for i, x in enumerate(job_evidence)])
    resume_text = "\n\n".join([f"[Resume {i+1}] ({x['source']} p.{x['page']}): {x['text']}" for i, x in enumerate(resume_evidence)])

    candidate_label = active_resume or "Candidate"
    role_label = target_role.strip() if target_role and target_role.strip() else (active_job_source or "Target Role")

    prompt = f"""You are CareerPilot's Skill-Gap Engine.
You are performing an objective, rigorous comparison for candidate '{candidate_label}' against the position '{role_label}'.

CRITICAL INSTRUCTIONS:
1. Base your evaluation EXCLUSIVELY on the CANDIDATE RESUME EVIDENCE provided below.
2. DO NOT hallucinate, assume, or borrow skills from external memory or other candidates. If the candidate lists Java, C, and PostgreSQL, evaluate those. If the candidate does NOT list tools (like RAG, Docker, or AWS), explicitly state that no evidence was found in their resume.
3. Keep the audit completely honest and customized to this exact candidate and target role.

Analyze and return a clean, structured report with these 5 sections:
1. ### 1. Strongly Supported Matches
   (Skills, tools, and experiences explicitly verified in this candidate's resume, citing evidence labels)
2. ### 2. Partial Matches & Developing Skills
   (Areas where the candidate shows foundational knowledge but needs deeper practical proof)
3. ### 3. Requirements Not Demonstrated
   (Requirements for this role with no evidence in the resume. Note: 'No evidence found in candidate resume')
4. ### 4. Prioritized Learning Recommendations
   (Actionable roadmap tailored specifically for this candidate to bridge the gap for this role)
5. ### 5. Resume Optimization Tips
   (Honest suggestions on highlighting existing strengths for this role without exaggeration)

TARGET JOB / ROLE:
Role: {role_label}
{job_text or 'Standard industry competencies and requirements for ' + role_label}

CANDIDATE RESUME EVIDENCE ({candidate_label}):
{resume_text}
"""

    report_text, model_used = execute_llm_with_smart_fallback(prompt)
    if not report_text:
        report_text = f"### Skill Gap Comparison (Evidence Retrieved)\n\n#### Job Requirements ({role_label}):\n{job_text}\n\n#### Resume Evidence ({candidate_label}):\n{resume_text}\n\n*(Notice: LLM call unavailable: {model_used})*"

    return {
        "report": report_text,
        "job_sources": job_evidence,
        "resume_sources": resume_evidence,
        "candidate": candidate_label,
        "target_role": role_label,
    }


# ---------------------------------------------------------------------------
# 9. Dynamic Resume-Driven Interview Preparation (Any Domain)
# ---------------------------------------------------------------------------
# 9. Dynamic Resume-Driven Interview Preparation (Mixed MCQ + Coding + Scenario)
# ---------------------------------------------------------------------------
def generate_interview_prep(role: str = None, level: str = "Fresher", num_questions: int = 5, candidate_source: str = None, format_type: str = "mixed") -> dict:
    """
    Generates domain-specific, randomized interview questions (MCQs, hands-on coding challenges,
    and scenario questions) based on the candidate's resume and target role.
    Strictly avoids retrieving from pre-existing curriculum or guide files.
    """
    vs = VectorStoreManager()
    active_resume = candidate_source or vs.get_active_source("resume")
    active_job_source = vs.get_active_source("job_description")

    # 1. Retrieve candidate's actual projects and skills
    resume_evidence = retrieve_evidence(
        "Technical skills, projects, tools, frameworks, system architecture, database, certifications, education",
        top_k=7,
        document_type="resume",
        source=active_resume if active_resume else None,
    )

    # 2. Retrieve job requirements if available
    job_evidence = []
    if active_job_source:
        job_evidence = retrieve_evidence(
            "Key responsibilities, technical requirements, core interview topics, problems",
            top_k=5,
            document_type="job_description",
            source=active_job_source,
        )

    all_evidence = resume_evidence + job_evidence
    context_str = "\n\n".join([f"[{x['document_type'].upper()} Evidence {i+1}] ({x['source']} p.{x['page']}):\n{x['text']}" for i, x in enumerate(all_evidence)])

    candidate_label = active_resume or "Candidate"
    role_str = role.strip() if role and role.strip() else "Target Professional Role"

    # Detect candidate primary language
    role_lower = (role_str + " " + context_str).lower()
    code_lang = "python"
    if "java" in role_lower and "javascript" not in role_lower:
        code_lang = "java"
    elif "javascript" in role_lower or "typescript" in role_lower or "react" in role_lower:
        code_lang = "javascript"
    elif "c++" in role_lower or "cpp" in role_lower:
        code_lang = "cpp"
    elif "sql" in role_lower and "python" not in role_lower:
        code_lang = "sql"

    if format_type == "mcq":
        type_instructions = f"""GENERATE {num_questions} TECHNICAL MULTIPLE CHOICE QUESTIONS (MCQs):
Each question must test practical programming syntax, tricky edge cases, runtime behavior, error handling, or core architecture relevant to '{role_str}' and the candidate's skills.
Structure each question exactly as:
### Question [N]: [MCQ] [Question Title]
- **Category**: Multiple Choice Question (MCQ)
- **Target Concept**: [Specific skill/concept tested]
- **The Question**: [Clear, unambiguous problem or code snippet]
- **Options**:
  - A) [Option A text]
  - B) [Option B text]
  - C) [Option C text]
  - D) [Option D text]
- **Correct Option**: [Write ONLY the single uppercase letter A, B, C, or D without asterisks, e.g. B]
- **Explanation**: [Detailed reasoning why the correct option is right and why others are wrong]
- **Revision Tip**: [Key documentation or concept to brush up on]
"""
    elif format_type == "coding":
        type_instructions = f"""GENERATE {num_questions} PRACTICAL CODING CHALLENGES:
Each question must be a realistic hands-on coding problem (data structures, algorithms, text/data manipulation, API routing, or database queries) tailored to '{role_str}' at the '{level}' level.
Structure each question exactly as:
### Question [N]: [Coding] [Problem Title]
- **Category**: Hands-on Coding Challenge
- **Target Concept**: [Algorithmic or implementation skill tested]
- **Problem Statement**: [Clear description of the challenge and edge cases]
- **Sample Input / Output**:
  - Input: [Sample input]
  - Output: [Expected output]
- **Constraints**: [Data boundaries, time/memory expectations]
- **Starter Template**:
```{code_lang}
def solution(...):
    # TODO: Write your implementation
    pass
```
- **Model Answer Outline**:
```{code_lang}
def solution(...):
    # Optimal, production-grade code
```
- **Complexity**: Time O(...), Space O(...)
- **Key Points to Cover**: [Edge cases, algorithmic efficiency, optimization trade-offs]
- **Revision Tip**: [Recommended pattern to practice]
"""
    elif format_type == "scenario":
        type_instructions = f"""GENERATE {num_questions} REAL-WORLD SYSTEM & SCENARIO QUESTIONS:
Each question must test real-world debugging, architecture, trade-offs, database optimization, or failure recovery for '{role_str}'.
Structure each question exactly as:
### Question [N]: [Scenario] [Topic Title]
- **Category**: Architecture & Real-World Scenario
- **Target Concept**: [Architecture or debugging concept]
- **The Question**: [The exact interview question]
- **What the Interviewer Evaluates**: [What the interviewer is testing for]
- **Key Points to Cover**: [Bullet points of what a high-scoring candidate mentions]
- **Model Answer Outline**: [A concise, professional answer demonstrating strong technical maturity]
- **Follow-up Question**: [Deeper follow-up probe]
- **Revision Tip**: [Architecture pattern to review]
"""
    else:  # "mixed" default
        type_instructions = f"""GENERATE A RANDOMIZED MIXED SET OF {num_questions} TECHNICAL INTERVIEW QUESTIONS:
Provide a dynamic, balanced combination of:
1. Multiple Choice Questions (MCQ) with 4 options (A, B, C, D), correct option, and detailed explanation.
2. Practical Coding Challenges with problem statement, constraints, sample inputs/outputs, starter code template, and optimal solution code with time/space complexity.
3. Real-World Architecture / Scenario Questions with model answer breakdown.

Ensure the mix includes at least 2 MCQs and at least 1-2 Coding Challenges.
Structure each question clearly using the appropriate format:

For MCQ questions:
### Question [N]: [MCQ] [Question Title]
- **Category**: Multiple Choice Question (MCQ)
- **Target Concept**: [Specific skill/concept tested]
- **The Question**: [Clear question text or code snippet]
- **Options**:
  - A) [Option A text]
  - B) [Option B text]
  - C) [Option C text]
  - D) [Option D text]
- **Correct Option**: [Write ONLY the single uppercase letter A, B, C, or D without asterisks, e.g. B]
- **Explanation**: [Clear explanation of why this option is correct and why other options are incorrect]
- **Revision Tip**: [Key documentation or concept to revise]

For Coding questions:
### Question [N]: [Coding] [Problem Title]
- **Category**: Hands-on Coding Challenge
- **Target Concept**: [Data structure, algorithm, or practical coding implementation]
- **Problem Statement**: [Clear problem description and requirements]
- **Sample Input / Output**:
  - Input: [Sample input]
  - Output: [Expected output]
- **Constraints**: [Data boundaries, time/memory expectations]
- **Starter Template**:
```{code_lang}
def solution(...):
    # TODO: Implement your solution here
    pass
```
- **Model Answer Outline**:
```{code_lang}
def solution(...):
    # Optimal code solution
```
- **Complexity**: Time O(...), Space O(...)
- **Key Points to Cover**: [Edge cases, algorithmic technique, error handling]
- **Revision Tip**: [Recommended practice or pattern]

For Scenario / System Design questions:
### Question [N]: [Scenario] [Topic Title]
- **Category**: Architecture & Real-World Scenario
- **Target Concept**: [System design, trade-offs, debugging, or database design]
- **The Question**: [Realistic scenario question the interviewer will ask]
- **What the Interviewer Evaluates**: [What the interviewer is testing for]
- **Key Points to Cover**: [Bullet points of what a high-scoring candidate mentions]
- **Model Answer Outline**: [A concise, professional answer demonstrating strong technical maturity]
- **Follow-up Question**: [Deeper follow-up probe]
- **Revision Tip**: [Documentation or architecture pattern to brush up on]
"""

    prompt = f"""You are CareerPilot's Senior Technical Interview Coach across all domains.
Your goal is to prepare candidate '{candidate_label}' for an interview for the role '{role_str}' at the '{level}' level.

CRITICAL INSTRUCTIONS:
1. Synthesize FRESH, DYNAMIC, RANDOMIZED questions targeting the candidate's verified skills and '{role_str}'.
2. DO NOT retrieve from pre-existing guides, curricula, or static demo documents. Generate questions on the fly.
3. Follow the requested format breakdown precisely.

{type_instructions}

CANDIDATE RESUME & ROLE EVIDENCE ({candidate_label}):
{context_str or 'Candidate profile: ' + role_str}
"""

    prep_text, model_used = execute_llm_with_smart_fallback(prompt)
    if not prep_text:
        prep_text = f"### Interview Topics for {role_str}\n\nNotice: LLM call unavailable ({model_used})."

    return {"prep": prep_text, "candidate": candidate_label, "format_type": format_type}


# ---------------------------------------------------------------------------
# 10. Interactive Candidate Answer Evaluator
# ---------------------------------------------------------------------------
def evaluate_candidate_answer(question: str, user_answer: str, topic: str = "", level: str = "Fresher") -> dict:
    """
    Evaluates the user's written answer to an interview question.
    Provides strengths, missed details, an objective rating, and a polished model response.
    """
    if not user_answer or not user_answer.strip():
        return {
            "evaluation": "Please provide an answer to evaluate.",
            "score": "N/A",
        }

    # Retrieve domain context strictly from resume if available (never from external guides)
    context_evidence = retrieve_evidence(f"{topic} {question}", top_k=3, document_type="resume")
    context_str = "\n\n".join([f"[{x['source']} p.{x['page']}]: {x['text']}" for x in context_evidence])

    prompt = f"""You are CareerPilot's Technical Interview Evaluator.
The candidate is interviewing at the '{level}' level.
The candidate was asked the following question and submitted their written response.

QUESTION:
{question}
TOPIC: {topic or 'Technical Domain'}

CANDIDATE'S SUBMITTED ANSWER:
"{user_answer}"

REFERENCE KNOWLEDGE:
{context_str or 'Standard industry best practices and technical rigor'}

EVALUATION TASK:
Evaluate the candidate's answer as a senior hiring manager. Provide constructive, encouraging, and razor-sharp feedback in this format:

### Assessment: [Rating e.g. Strong Answer (8.5/10) | Good Foundation (7/10) | Needs More Technical Depth (5/10)]

#### What You Did Well
- Highlight specific strengths, correct technical terminology, or good logic.

#### Key Points You Missed or Could Clarify
- Point out missing trade-offs, edge cases, implementation details, or architectural reasoning.

#### Polished Model Response (How to say it in the interview)
- Provide a concise, interview-ready phrasing using the STAR framework or clear technical exposition that will impress hiring managers.

#### Interview Tip
- One actionable communication or delivery tip for this specific type of question.
"""

    feedback_text, model_used = execute_llm_with_smart_fallback(prompt)
    if not feedback_text:
        feedback_text = "Notice: LLM evaluation currently unavailable. Please verify API configuration in .env."

    return {
        "feedback": feedback_text,
        "question": question,
        "submitted_answer": user_answer,
        "model_used": model_used,
    }
