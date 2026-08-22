from src.faq_agent import CourseFAQAgent


def main() -> None:
    agent = CourseFAQAgent()
    while True:
        question = input("\nAsk a course FAQ question (or type 'exit' to quit): ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break
        print(f"\nAnswer: {agent.answer(question)}")


if __name__ == "__main__":
    main()
