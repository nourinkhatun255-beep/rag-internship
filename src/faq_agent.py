from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover
    SentenceTransformer = None


class CourseFAQAgent:
    """Simple retrieval-augmented FAQ assistant for course questions."""

    def __init__(
        self,
        corpus: Optional[List[Dict[str, str]]] = None,
        docs_dir: Optional[str] = None,
        model_name: str = "all-MiniLM-L6-v2",
        chunk_size: int = 500,
        chunk_overlap: int = 80,
        output_dir: Optional[str] = None,
    ):
        if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")

        self.model_name = model_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.docs_dir = Path(docs_dir) if docs_dir else self._default_docs_dir()
        self.output_dir = Path(output_dir) if output_dir else self._default_output_dir()
        source_corpus = self._load_default_corpus() if corpus is None else corpus
        self.corpus = self._normalize_corpus(source_corpus)
        self.corpus.extend(self._load_document_chunks())
        self._save_chunks()
        self.model = None
        self.embeddings = None

        if SentenceTransformer is not None:
            try:
                self.model = SentenceTransformer(self.model_name)
                self.embeddings = self._encode_texts(
                    [self._search_text(item) for item in self.corpus]
                )
                self._save_embeddings()
            except Exception:
                self.model = None
                self.embeddings = None

    def _default_docs_dir(self) -> Path:
        project_root = Path(__file__).resolve().parent.parent
        return project_root / "data"

    def _default_output_dir(self) -> Path:
        return self._default_docs_dir() / "processed"

    def _save_chunks(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        chunks_path = self.output_dir / "chunks.json"
        with chunks_path.open("w", encoding="utf-8") as handle:
            json.dump(self.corpus, handle, indent=2, ensure_ascii=True)

    def _save_embeddings(self) -> None:
        if self.embeddings is None:
            return
        embeddings_path = self.output_dir / "embeddings.json"
        with embeddings_path.open("w", encoding="utf-8") as handle:
            json.dump(self.embeddings.tolist(), handle)

    def _load_default_corpus(self) -> List[Dict[str, str]]:
        project_root = Path(__file__).resolve().parent.parent
        default_path = project_root / "data" / "course_faq_corpus.json"

        if default_path.exists():
            with open(default_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data, list):
                return data

        return [
            {
                "question": "What are the attendance requirements?",
                "answer": "Students must attend at least 80 percent of scheduled classes to remain eligible for the final grade.",
            },
            {
                "question": "How is the course graded?",
                "answer": "The final grade is based on assignments, quizzes, and a final exam with the weighting provided in the syllabus.",
            },
        ]

    def _normalize_corpus(
        self, corpus: Iterable[Dict[str, str]]
    ) -> List[Dict[str, str]]:
        normalized: List[Dict[str, str]] = []
        for item in corpus:
            if not isinstance(item, dict):
                continue
            question = str(item.get("question", "")).strip()
            answer = str(item.get("answer", "")).strip()
            if question and answer:
                normalized.append({
                    "question": question,
                    "answer": answer,
                    "source": str(item.get("source", "course FAQ")),
                })
        return normalized

    def _load_document_chunks(self) -> List[Dict[str, str]]:
        if not self.docs_dir.exists():
            return []

        chunks: List[Dict[str, str]] = []
        for path in sorted(self.docs_dir.rglob("*")):
            if not path.is_file() or path.name == "course_faq_corpus.json":
                continue
            if self.output_dir in path.parents:
                continue
            text = self._extract_text(path)
            for number, chunk in enumerate(self._chunk_text(text), start=1):
                chunks.append({
                    "question": path.stem,
                    "answer": chunk,
                    "source": f"{path.name} (chunk {number})",
                })
        return chunks

    def _extract_text(self, path: Path) -> str:
        if path.suffix.lower() == ".pdf":
            try:
                from pypdf import PdfReader

                return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
            except Exception:
                return ""
        if path.suffix.lower() in {".txt", ".md"}:
            try:
                return path.read_text(encoding="utf-8")
            except OSError:
                return ""
        return ""

    def _chunk_text(self, text: str) -> List[str]:
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return []
        chunks = []
        start = 0
        while start < len(cleaned):
            end = min(start + self.chunk_size, len(cleaned))
            if end < len(cleaned):
                boundary = cleaned.rfind(" ", start, end)
                if boundary > start:
                    end = boundary
            chunks.append(cleaned[start:end].strip())
            if end == len(cleaned):
                break
            start = end - self.chunk_overlap
        return chunks

    def _search_text(self, candidate: Dict[str, str]) -> str:
        return f"{candidate['question']} {candidate['answer']}"

    def _encode_texts(self, texts: List[str]) -> Optional["np.ndarray"]:
        if not texts or self.model is None or np is None:
            return None
        embeddings = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(embeddings, dtype=np.float32)

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"[a-zA-Z0-9]+", text.lower())

    def _keyword_score(self, question: str, candidate: Dict[str, str]) -> float:
        q_tokens = set(self._tokenize(question))
        answer_tokens = set(self._tokenize(self._search_text(candidate)))
        if not q_tokens or not answer_tokens:
            return 0.0
        overlap = len(q_tokens & answer_tokens)
        return overlap / len(q_tokens)

    def retrieve(self, question: str, top_k: int = 3) -> List[Dict[str, str]]:
        if not question.strip():
            return []

        if self.model is not None and self.embeddings is not None and len(self.embeddings) > 0:
            query_embedding = self.model.encode(question, convert_to_numpy=True, normalize_embeddings=True)
            query_embedding = np.asarray(query_embedding, dtype=np.float32)
            scores = self.embeddings @ query_embedding
            ranked_indices = np.argsort(scores)[::-1][:top_k]
            return [self.corpus[int(idx)] for idx in ranked_indices if idx < len(self.corpus)]

        ranked = sorted(
            self.corpus,
            key=lambda item: self._keyword_score(question, item),
            reverse=True,
        )
        return ranked[:top_k]

    def _fallback_answer(self, question: str, documents: List[Dict[str, str]]) -> str:
        if not documents:
            return (
                "I could not find an answer in the course materials. Please check the official syllabus "
                "or ask a question that appears in the course FAQ."
            )

        best = documents[0]
        answer = best["answer"]
        question_lower = question.lower()

        if "attendance" in question_lower or "attend" in question_lower:
            return answer
        if "grade" in question_lower or "grading" in question_lower or "marks" in question_lower:
            return answer
        if "assignment" in question_lower or "due" in question_lower:
            return answer
        if "exam" in question_lower or "examination" in question_lower:
            return answer
        if "topic" in question_lower or "covered" in question_lower or "course" in question_lower:
            return answer

        return (
            "Based on the course materials, the best match is: "
            f"{answer}"
        )

    def answer(self, question: str, top_k: int = 3) -> str:
        documents = self.retrieve(question, top_k=top_k)
        if not documents:
            return self._fallback_answer(question, [])

        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            try:
                from openai import OpenAI

                client = OpenAI(api_key=api_key)
                context = "\n\n".join(
                    f"Q: {doc['question']}\nA: {doc['answer']}"
                    for doc in documents
                )
                prompt = (
                    "You are a course FAQ assistant. Use only the provided course context to answer the question. "
                    "If the context does not contain the answer, say that the information is not available in the official course materials.\n\n"
                    f"Context:\n{context}\n\nQuestion: {question}"
                )
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "You are a helpful course FAQ assistant."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.2,
                )
                content = response.choices[0].message.content
                if content and content.strip():
                    return content.strip()
            except Exception:
                pass

        return self._fallback_answer(question, documents)


if __name__ == "__main__":
    agent = CourseFAQAgent()
    question = input("Ask a course FAQ question: ").strip()
    print(agent.answer(question))
