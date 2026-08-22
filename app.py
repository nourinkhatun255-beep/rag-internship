from flask import Flask, jsonify, render_template, request

from src.faq_agent import CourseFAQAgent

app = Flask(__name__)
agent = CourseFAQAgent()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()

    if not question:
        return jsonify({"answer": "Please enter a course FAQ question."}), 400

    answer = agent.answer(question)
    return jsonify({"answer": answer})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
