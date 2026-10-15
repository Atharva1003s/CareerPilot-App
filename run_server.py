"""
Run CareerPilot FastAPI Server
"""

import uvicorn

if __name__ == "__main__":
    print("=" * 60)
    print("🚀 Starting CareerPilot RAG Server...")
    print("🌐 Dashboard UI: http://127.0.0.1:8000")
    print("📖 API Documentation: http://127.0.0.1:8000/docs")
    print("=" * 60)
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
