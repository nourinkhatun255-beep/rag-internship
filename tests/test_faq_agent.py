from src.faq_agent import CourseFAQAgent


def test_agent_chunks_and_retrieves_text_documents(tmp_path):
    document = tmp_path / "admission-guide.txt"
    document.write_text(
        "Applicants must submit the original migration certificate "
        "before enrollment. " * 8,
        encoding="utf-8",
    )

    agent = CourseFAQAgent(corpus=[], docs_dir=str(tmp_path), chunk_size=100, chunk_overlap=20)
    results = agent.retrieve("When is the migration certificate required?", top_k=1)

    assert len(agent.corpus) > 1
    assert "migration certificate" in results[0]["answer"].lower()
    assert results[0]["source"].startswith("admission-guide.txt")


def test_course_faq_agent_returns_course_answer():
    corpus = [
        {
            "question": "What are the attendance requirements?",
            "answer": "Students must attend at least 80 percent of classes to remain eligible for the final grade.",
        },
        {
            "question": "How is the course graded?",
            "answer": "The final grade is based on assignments, quizzes, and a final exam with weighted percentages.",
        },
        {
            "question": "When are assignments due?",
            "answer": "Assignments are submitted on Sundays at 11:59 PM according to the course schedule.",
        },
    ]

    agent = CourseFAQAgent(corpus=corpus)
    response = agent.answer("What is the attendance requirement for this course?")

    assert "attendance" in response.lower()
    assert "80 percent" in response.lower() or "80%" in response.lower()
    assert len(response) > 40
