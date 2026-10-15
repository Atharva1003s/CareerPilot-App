# 🚀 CareerPilot RAG

> **Evidence-Grounded Career Assessment, Competency Audit & Interactive Technical Interview Engine**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-orange.svg)](https://www.trychroma.com/)
[![SentenceTransformers](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-green.svg)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![LLM Support](https://img.shields.io/badge/LLM-Groq%20%7C%20Gemini%20%7C%20OpenAI-purple.svg)](https://console.groq.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📌 Overview

**CareerPilot** is an end-to-end Retrieval-Augmented Generation (RAG) platform designed to eliminate hallucinations in career intelligence and technical hiring readiness. 

Instead of relying on generic AI summaries, CareerPilot cross-references candidate résumé evidence against job descriptions through **dual-partition semantic vector retrieval**, generates strictly grounded competency audits, acts as an evidence-cited career mentor, and delivers an interactive hiring-manager interview sandbox with live coding and MCQ evaluations.

---

## ✨ Key Features

### 1. 📄 Universal Document Intake & Ingestion (Tab 1)
- Extracts, normalizes, and indexes candidate resumes (PDF) and target job specifications (Text / PDF).
- Chunks content semantically (500 characters, 50 overlap) with automated document-type tagging (`resume` vs. `job_description`).

### 2. 🗄️ Knowledge Base Registry (Tab 2)
- Real-time inspection of ChromaDB vector store partitions, total indexed chunks, and active document profiles.
- Provides one-click re-indexing and data synchronization.

### 3. 📊 Skill-Gap Assessment Audit (Tab 3)
- Performs **Targeted Semantic Retrieval (Dual Retrieval)**:
  1. Queries `job_description` space for target competencies and requirements.
  2. Queries `resume` space for corroborated candidate evidence and projects.
- Synthesizes findings into an **Executive Whitepaper Report**:
  - **Strongly Supported Matches** (with cited resume passages & page numbers).
  - **Partial Matches & Developing Skills**.
  - **Requirements Not Demonstrated** (unverified gaps).
  - **Prioritized Action Roadmap** with concrete project & learning recommendations.

### 4. 💬 Grounded Domain Career Mentor (Tab 4)
- 1-on-1 technical career mentor for any engineering or data domain.
- Answers questions regarding your resume projects, architecture trade-offs, and interview strategies with **clickable, verifiable source citations**.

### 5. 🎯 Interactive Technical Interview Preparation (Tab 5)
- **Dynamic Role-Based Generation**: Constructs fresh technical questions (MCQ, coding challenge, system design scenarios) tailored to the target role.
- **Interactive Quiz Sandbox**: Instant option validation (green for correct, red for incorrect) revealing official answers, hiring manager explanations, and key revision tips.
- **IDE-Grade Code Sandbox**: Candidate code editor (`JetBrains Mono`) with live hiring manager evaluation covering algorithmic correctness, edge cases, and Big-O time/space complexity.

### 6. 🎨 Human-Crafted SaaS User Interface
- Engineered with a clean, high-contrast SaaS aesthetic (inspired by Stripe, Linear, and GitHub).
- Includes an instant **Light Mode / Matte Dark Mode toggle** stored in `localStorage`.
- Zero tacky AI tropes (no neon haze, no spinning halos, no low-contrast text).

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Intake["1. Document Ingestion"]
        R[Candidate Resume PDF] --> Chunker[Semantic Chunker]
        JD[Job Specification Text/PDF] --> Chunker
    end

    subgraph Embedding["2. Vector Embedding"]
        Chunker --> SBERT[SentenceTransformers: all-MiniLM-L6-v2]
        SBERT --> Chroma[(ChromaDB: Cosine Space)]
    end

    subgraph Retrieval["3. Dual-Query Retrieval"]
        Chroma --> QR[Retrieve Resume Evidence]
        Chroma --> QJD[Retrieve Role Requirements]
    end

    subgraph Synthesis["4. Multi-LLM Inference"]
        QR & QJD --> Orchestrator{Smart Failover}
        Orchestrator -->|Priority 1| Groq[Groq Llama 3.3 70B]
        Orchestrator -->|Fallback 2| Gemini[Google Gemini 1.5/2.0]
        Orchestrator -->|Fallback 3| OpenAI[OpenAI GPT-4o]
    end

    subgraph Frontend["5. Interactive Web UI"]
        Synthesis --> UI[FastAPI Web Dashboard]
        UI --> Tab1[Tab 1: Intake & Analyzer]
        UI --> Tab2[Tab 2: Vector Registry]
        UI --> Tab3[Tab 3: Skill-Gap Audit]
        UI --> Tab4[Tab 4: Grounded Mentor]
        UI --> Tab5[Tab 5: Interactive Interview Sandbox]
    end
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| **Backend Framework** | [FastAPI](https://fastapi.tiangolo.com/) + [Uvicorn](https://www.uvicorn.org/) |
| **Vector Database** | [ChromaDB](https://www.trychroma.com/) (Persistent local store) |
| **Embeddings** | [SentenceTransformers](https://sbert.net/) (`all-MiniLM-L6-v2`) |
| **Document Parsing** | [PyMuPDF](https://pymupdf.readthedocs.io/) & [LangChain](https://www.langchain.com/) Splitters |
| **LLM Inference** | [Groq](https://console.groq.com) (Llama-3.3-70b-versatile) with fallback to Gemini & OpenAI |
| **Frontend** | HTML5, Modern CSS Design System (Light/Dark), Vanilla JS, [Lucide Icons](https://lucide.dev/), [Marked.js](https://marked.js.org/) |

---

## ⚡ Quickstart Guide

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/CareerPilot-RAG.git
cd CareerPilot-RAG
```

### 2. Create and Activate a Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy the example environment file and add at least one LLM API key (Groq is recommended and free):
```bash
cp .env.example .env
```
Open `.env` in your editor:
```env
GROQ_API_KEY=gsk_your_groq_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here     # Optional fallback
OPENAI_API_KEY=your_openai_api_key_here     # Optional fallback
```

### 5. Launch CareerPilot
```bash
uvicorn app:app --reload --port 8000
```
Open your browser at:
```
http://localhost:8000
```

---

## 📂 Project Structure

```plaintext
CareerPilot-RAG/
├── app.py                  # FastAPI server, REST API endpoints, routing & models
├── rag_engine.py           # Core RAG engine: ChromaDB, SBERT embeddings, LLM orchestration
├── requirements.txt        # Python package dependencies
├── .env.example            # Environment variables template (API keys)
├── .gitignore              # Git ignore rules (protects .env, chroma_db, and personal PDFs)
├── README.md               # Project documentation
│
├── templates/
│   └── index.html          # Dashboard single-page template with 5 view panels
│
├── static/
│   ├── app.js              # Client-side JavaScript (tab routing, API calls, quiz logic, theme)
│   └── style.css           # Human-crafted design system (Light/Dark themes, tables, sandboxes)
│
└── data/                   # Document intake storage (monitored by ChromaDB)
    └── .gitkeep
```

---

## 🔒 Security & Privacy Notice

- **API Keys**: Stored only in `.env` and excluded from git tracking via `.gitignore`.
- **Candidate Data**: Uploaded personal PDF files in `data/` and local vector stores in `data/vector_store/` are excluded from version control to protect candidate confidentiality.

---

## 🤝 Contributing

Contributions are welcome! If you would like to add features or improvements:
1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.
