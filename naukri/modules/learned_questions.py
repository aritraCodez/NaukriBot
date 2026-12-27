import json
import re
from pathlib import Path


def _learned_questions_path(profile):
    if not profile or profile in {".", ".."} or Path(profile).name != profile:
        raise ValueError("Invalid chatbot profile name.")

    data_dir = Path(__file__).resolve().parents[1] / "data"
    profile_dir = (data_dir / profile).resolve()
    if profile_dir.parent != data_dir.resolve():
        raise ValueError("Chatbot profile must be a direct child of the data folder.")
    return profile_dir / "learned_questions.json"


def normalize_question(question):
    return " ".join(re.findall(r"\w+", question.casefold()))


def load_learned_questions(profile):
    path = _learned_questions_path(profile)
    if not path.exists():
        return []

    try:
        questions = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Saved learned questions are invalid JSON: {path}") from exc

    if not isinstance(questions, list):
        raise ValueError(f"Saved learned questions must be a JSON list: {path}")

    validated = []
    for index, item in enumerate(questions):
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("question"), str)
            or not isinstance(item.get("answer"), str)
            or not item["question"].strip()
            or not item["answer"].strip()
        ):
            raise ValueError(
                f"Invalid saved question/answer at entry {index + 1}: {path}"
            )
        validated.append(
            {
                "question": item["question"].strip(),
                "answer": item["answer"].strip(),
            }
        )
    return validated


def save_learned_question(profile, question, answer):
    question = question.strip()
    answer = answer.strip()
    if not question or not answer:
        raise ValueError("Both the question and answer are required to save learning.")

    questions = load_learned_questions(profile)
    normalized = normalize_question(question)
    for item in questions:
        if normalize_question(item["question"]) == normalized:
            item.update(question=question, answer=answer)
            break
    else:
        questions.append({"question": question, "answer": answer})

    path = _learned_questions_path(profile)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(questions, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return questions
