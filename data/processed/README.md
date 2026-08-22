# Processed RAG Files

These files are generated automatically when `CourseFAQAgent` starts:

- `chunks.json` contains each FAQ record and document chunk used for retrieval.
- `embeddings.json` contains the normalized embedding vector for each record in the same order as `chunks.json`.

The files are recreated whenever the agent starts, so add source documents under `data/raw_documents/` instead of editing these generated files.