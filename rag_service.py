import os
from pathlib import Path
from typing import List, Dict

import fitz
import requests
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer


load_dotenv()

DATA_DIR = Path("data")
COLLECTION_NAME = "pdf_documents"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
qdrant_client = QdrantClient(url="http://localhost:6333")


def extract_pdf_pages(pdf_path: Path) -> List[Dict]:
    pages = []

    with fitz.open(pdf_path) as document:
        for page_index, page in enumerate(document):
            text = page.get_text("text").strip()

            if text:
                pages.append(
                    {
                        "document_name": pdf_path.name,
                        "page_number": page_index + 1,
                        "text": text,
                    }
                )

    return pages


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    cleaned_text = " ".join(text.split())
    chunks = []

    start = 0

    while start < len(cleaned_text):
        end = start + chunk_size
        chunk = cleaned_text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(cleaned_text):
            break

        start = end - overlap

    return chunks


def load_all_chunks() -> List[Dict]:
    all_chunks = []

    pdf_files = list(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError("No PDF files found inside the data folder.")

    for pdf_path in pdf_files:
        pages = extract_pdf_pages(pdf_path)

        for page in pages:
            page_chunks = chunk_text(page["text"])

            for chunk_index, chunk in enumerate(page_chunks):
                all_chunks.append(
                    {
                        "document_name": page["document_name"],
                        "page_number": page["page_number"],
                        "chunk_index": chunk_index,
                        "text": chunk,
                    }
                )

    return all_chunks


def create_collection(vector_size: int) -> None:
    existing_collections = [
        collection.name for collection in qdrant_client.get_collections().collections
    ]

    if COLLECTION_NAME in existing_collections:
        qdrant_client.delete_collection(COLLECTION_NAME)

    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE,
        ),
    )


def index_documents() -> int:
    chunks = load_all_chunks()

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    create_collection(vector_size=len(embeddings[0]))

    points = []

    for point_id, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        points.append(
            PointStruct(
                id=point_id,
                vector=embedding.tolist(),
                payload=chunk,
            )
        )

    batch_size = 64

    for start in range(0, len(points), batch_size):
        qdrant_client.upsert(
            collection_name=COLLECTION_NAME,
            points=points[start : start + batch_size],
        )

    return len(points)


def retrieve_chunks(question: str, limit: int = 4) -> List[Dict]:
    query_vector = embedding_model.encode(
        question,
        normalize_embeddings=True,
    ).tolist()

    results = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=limit,
        with_payload=True,
    ).points

    retrieved = []

    for result in results:
        payload = result.payload or {}

        retrieved.append(
            {
                "document_name": payload.get("document_name"),
                "page_number": payload.get("page_number"),
                "text": payload.get("text"),
                "score": result.score,
            }
        )

    return retrieved


def generate_answer(question: str, retrieved_chunks: List[Dict]) -> str:
    api_key = os.getenv("OPENROUTER_API_KEY")
    model_name = os.getenv("OPENROUTER_MODEL")

    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is missing in the .env file.")

    if not model_name:
        raise ValueError("OPENROUTER_MODEL is missing in the .env file.")

    context_parts = []

    for index, item in enumerate(retrieved_chunks, start=1):
        context_parts.append(
            f"""
Context {index}
Document: {item['document_name']}
Page: {item['page_number']}
Text: {item['text']}
"""
        )

    context = "\n".join(context_parts)

    prompt = f"""
You are a document question-answering assistant.

Answer the user's question using only the supplied context.

Rules:
1. Do not use outside knowledge.
2. Do not fabricate information.
3. If the answer is not supported by the context, respond exactly:
   The information is not available in the supplied documents.
4. Keep the answer concise and accurate.

User question:
{question}

Supplied context:
{context}
"""

    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            "temperature": 0,
        },
        timeout=60,
    )

    response.raise_for_status()

    data = response.json()
    return data["choices"][0]["message"]["content"]


def answer_question(question: str) -> Dict:
    retrieved_chunks = retrieve_chunks(question)
    answer = generate_answer(question, retrieved_chunks)

    return {
        "answer": answer,
        "sources": retrieved_chunks,
    }
def collection_is_ready() -> bool:
    try:
        collections = qdrant_client.get_collections().collections
        names = [collection.name for collection in collections]

        if COLLECTION_NAME not in names:
            return False

        info = qdrant_client.get_collection(COLLECTION_NAME)
        return (info.points_count or 0) > 0

    except Exception:
        return False