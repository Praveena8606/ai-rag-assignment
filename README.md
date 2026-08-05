# AI-Powered PDF RAG Assistant

## Project Overview

The AI-Powered PDF RAG (Retrieval-Augmented Generation) Assistant is an intelligent document question-answering system that enables users to interact with multiple PDF documents using natural language queries. Instead of relying solely on a large language model, the application retrieves the most relevant information from uploaded PDF documents and generates context-aware responses with source references.

The system is built using Python and Streamlit for the user interface, Qdrant as the vector database, Sentence Transformers for embedding generation, and OpenRouter for Large Language Model (LLM) inference. This architecture ensures that responses are generated based on the actual document content, improving accuracy and reducing hallucinations.

## Features

- Upload and process multiple PDF documents.
- Automatically extract and split document text into searchable chunks.
- Generate semantic embeddings using Sentence Transformers.
- Store embeddings efficiently in the Qdrant vector database.
- Perform semantic similarity search for user queries.
- Generate context-aware answers using an OpenRouter LLM.
- Display source document names, page numbers, and retrieved text for transparency.
- Interactive web interface built with Streamlit.

## Technology Stack

- Python 3.11
- Streamlit
- Qdrant Vector Database
- Sentence Transformers
- Hugging Face Transformers
- OpenRouter API
- Docker
- PyPDF2
- Requests
 ## Technologies and Libraries

- Python 3.11+
- Streamlit
- PyMuPDF
- Sentence Transformers
- Transformers
- PyTorch
- Qdrant Client
- Qdrant Docker
- Requests
- Python Dotenv
- OpenRouter API

## Project Workflow

1. PDF documents are placed inside the **data/** directory.
2. Text is extracted and divided into smaller chunks.
3. Sentence Transformer generates vector embeddings.
4. Embeddings are stored in the Qdrant vector database.
5. User submits a natural language question.
6. Relevant document chunks are retrieved using semantic search.
7. The retrieved context is sent to the LLM through OpenRouter.
8. The generated answer and supporting document references are displayed to the user.

## Project Structure

```
ai-rag-assignment/
│
├── app.py
├── rag_service.py
├── requirements.txt
├── .env
├── data/
├── README.md
└── venv/
```

## How to Run

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install dependencies.

```
pip install -r requirements.txt
```

4. Start the Qdrant container.

```
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant
```

5. Configure the OpenRouter API key inside the `.env` file.

6. Launch the application.

```
streamlit run app.py
```

7. Index the PDF documents and start asking questions.

## Sample Questions

- What is the Right to Privacy according to the Puttaswamy judgment?
- What did the Supreme Court state in the Lalita Kumari case regarding FIR registration?
- What is an Information Memorandum under the Insolvency Resolution Process?
- Summarize the main findings of the selected document.
## Demo Video

Google Drive Link:
https://drive.google.com/file/d/1KvxZSaqvNSWju3YdZANXpE2UsQ_ulW1w/view?usp=sharing

## Outcome

This project demonstrates how Retrieval-Augmented Generation (RAG) can be combined with vector search and modern Large Language Models to build an efficient AI-powered document assistant capable of answering questions from multiple legal PDF documents with supporting evidence.