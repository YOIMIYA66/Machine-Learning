# Knowledge Base Directory

Place your own machine learning study documents (`.md`, `.txt`, `.pdf`, `.docx`) in this directory.

When you start the application (or trigger a vector database rebuild from the UI / `rag_core.py`), ChromaDB will index the documents here into the local `chroma_db/` directory (which is excluded from Git via `.gitignore`).
