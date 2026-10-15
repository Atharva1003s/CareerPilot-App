import os
import sys
import uuid
from pathlib import Path
from dotenv import load_dotenv

# Reconfigure console output for Windows UTF-8 support
sys.stdout.reconfigure(encoding="utf-8")

# Load environment variables (.env)
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

DATA_DIR = Path("data")
VECTOR_STORE_DIR = DATA_DIR / "vector_store"
COLLECTION_NAME = "pdf_documents"


def load_all_pdfs(folder_path="data"):
    from langchain_community.document_loaders import PyMuPDFLoader

    all_docs = []
    num_docs = 0
    for filename in sorted(os.listdir(folder_path)):
        if filename.lower().endswith(".pdf"):
            full_path = os.path.join(folder_path, filename)
            loader = PyMuPDFLoader(full_path)
            docs = loader.load()
            all_docs.extend(docs)
            num_docs += 1
    print(f"Loaded {num_docs} PDF files ({len(all_docs)} total pages).")
    return all_docs


def split_docs(documents, chunk_size=500, chunk_overlap=50):
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} text chunks.")
    return chunks


class EmbeddingManager:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        print(f"Loading embedding model ({model_name})...")
        self.model = SentenceTransformer(model_name)

    def generate_embeddings(self, texts):
        return self.model.encode(texts)


class VectorStoreManager:
    def __init__(self, persist_directory=str(VECTOR_STORE_DIR), collection_name=COLLECTION_NAME):
        import chromadb

        self.persist_directory = persist_directory
        self.collection_name = collection_name
        os.makedirs(self.persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_directory)

        # Ensure collection uses cosine similarity
        try:
            existing = self.client.get_collection(name=self.collection_name)
            if existing.metadata.get("hnsw:space") != "cosine":
                self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine", "description": "Vector Store for storing embeddings of pdf"},
        )

    def add_docs(self, documents, embeddings):
        if len(documents) != len(embeddings):
            raise ValueError("Documents and embeddings length mismatch")

        ids, metadatas, documents_content, embeddings_list = [], [], [], []
        for i, (doc, emb) in enumerate(zip(documents, embeddings)):
            ids.append(f"doc_{uuid.uuid4()}")
            meta = dict(doc.metadata)
            meta["doc_index"] = i
            meta["content_length"] = len(doc.page_content)
            metadatas.append(meta)
            documents_content.append(doc.page_content)
            embeddings_list.append(emb.tolist())

        self.collection.add(
            ids=ids,
            metadatas=metadatas,
            documents=documents_content,
            embeddings=embeddings_list,
        )
        print(f"Indexed {len(documents_content)} chunks in vector store.")


class RAGRetrieval:
    def __init__(self, embedding_manager, vector_store):
        self.embedding_manager = embedding_manager
        self.vector_store = vector_store

    def retrieve(self, query, top_k=3, score_threshold=0.0):
        query_emb = self.embedding_manager.generate_embeddings([query])[0]
        results = self.vector_store.collection.query(
            query_embeddings=[query_emb.tolist()], n_results=top_k
        )

        retrieved_docs = []
        if results["documents"] and results["documents"][0]:
            ids = results["ids"][0]
            metadatas = results["metadatas"][0]
            distances = results["distances"][0]
            documents = results["documents"][0]

            for i, (doc_id, metadata, distance, document) in enumerate(
                zip(ids, metadatas, distances, documents)
            ):
                similarity_score = 1.0 - float(distance)
                if similarity_score >= score_threshold:
                    retrieved_docs.append({
                        "id": doc_id,
                        "metadata": metadata,
                        "distance": distance,
                        "document": document,
                        "rank": i + 1,
                        "similarity_score": similarity_score,
                    })
        return retrieved_docs


def init_llm():
    """Initializes LLM based on available keys in .env"""
    # 1. Groq (free fast API)
    if GROQ_API_KEY and not GROQ_API_KEY.startswith("your_"):
        try:
            from langchain_groq import ChatGroq
            return ChatGroq(
                groq_api_key=GROQ_API_KEY,
                model_name="openai/gpt-oss-120b",
                temperature=0.1,
            )
        except Exception:
            pass

    # 2. Google Gemini (free tier)
    if GEMINI_API_KEY and not GEMINI_API_KEY.startswith("your_"):
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            return ChatGoogleGenerativeAI(
                google_api_key=GEMINI_API_KEY,
                model="gemini-2.5-flash",
                temperature=0.1,
            )
        except Exception:
            pass

    # 3. OpenAI (requires credits)
    if OPENAI_API_KEY and not OPENAI_API_KEY.startswith("your_"):
        try:
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                openai_api_key=OPENAI_API_KEY,
                model="gpt-4o-mini",
                temperature=0.1,
                max_tokens=1024,
            )
        except Exception:
            pass

    return None


def ask_rag(query, retriever, llm, top_k=3):
    results = retriever.retrieve(query, top_k=top_k)
    if not results:
        return "No relevant context found in documents."

    context = "\n\n".join(
        [f"[Evidence {doc['rank']}] (Score: {doc['similarity_score']:.4f}, Source: {doc['metadata'].get('source', 'unknown')})\n{doc['document']}"
         for doc in results]
    )

    prompt = f"""Use the following retrieved context from the uploaded documents to answer the question accurately.
Context:
{context}

Query: {query}

Answer:"""

    if llm is not None:
        try:
            return llm.invoke(prompt).content
        except Exception as e:
            return f"(LLM error: {e})\n\nRetrieved context:\n{context}"
    else:
        return f"(No active LLM key in .env - showing retrieved context):\n\n{context}"


def main():
    print("=" * 60)
    print("   CareerPilot-RAG: Career & Learning Assistant")
    print("=" * 60)

    # 1. Load documents
    docs = load_all_pdfs("data")
    chunks = split_docs(docs)

    # 2. Embedding manager
    embedding_manager = EmbeddingManager()

    # 3. Vector store
    vector_store = VectorStoreManager()
    if vector_store.collection.count() == 0:
        embeddings = embedding_manager.generate_embeddings([c.page_content for c in chunks])
        vector_store.add_docs(chunks, embeddings)
    else:
        print(f"Vector store already ready ({vector_store.collection.count()} chunks indexed).")

    # 4. Retriever & LLM
    retriever = RAGRetrieval(embedding_manager, vector_store)
    llm = init_llm()

    # 5. Interactive query loop
    print("\nSystem ready! Type your question below (or 'exit' to quit):")
    sample_queries = [
        "What is RAG?",
        "What Python skills are mentioned in the resume?",
    ]
    print(f"Sample questions you can ask:")
    for sq in sample_queries:
        print(f" - {sq}")
    print("-" * 60)

    # Run default query first
    default_q = "What is RAG?"
    print(f"\n[Test Query]: {default_q}")
    answer = ask_rag(default_q, retriever, llm, top_k=3)
    print("\nAnswer:\n", answer)
    print("=" * 60)


if __name__ == "__main__":
    main()
