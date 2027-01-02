import json
import re
from datetime import date, timedelta
from pathlib import Path

import nltk
import numpy as np
import tensorflow as tf
from nltk.stem import WordNetLemmatizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from .learned_questions import (
    load_learned_questions,
    normalize_question,
    save_learned_question,
)
from .semantic_matcher import SemanticQuestionMatcher

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
LEGACY_CLASSIFIER_CONFIDENCE_THRESHOLD = 0.8
MULTI_CONDITION_QUESTION = re.compile(
    r"\b(?:and|or|but|plus|both)\b|\bas well as\b"
)
SKILL_EXPERIENCE_ALIASES = {
    "reactjs": ("react", "react js"),
    "fastapi": ("fast api",),
    "tailwind css": ("tailwind", "tailwindcss"),
    "sqlite": ("sql lite",),
    "postgresql": ("postgres",),
    "hugging face": ("huggingface",),
}
SKILL_PRESENCE_QUESTION = re.compile(
    r"^(?:have you|do you have)\b.*\b(?:experience|experienced|hands on|worked|working)\b"
)


def normalize_skill_groups(groups):
    if not isinstance(groups, dict):
        raise TypeError(
            "'Skill groups' must be a mapping of group names to skill lists."
        )

    normalized_groups = {}
    for group, skills in groups.items():
        if not isinstance(group, str) or not group.strip():
            raise ValueError("Skill group names must be non-empty strings.")
        if not isinstance(skills, list) or any(
            not isinstance(skill, str) or not skill.strip() for skill in skills
        ):
            raise TypeError(
                f"Skills in group '{group}' must be a list of non-empty strings."
            )

        normalized_group = normalize_question(group)
        if normalized_group in normalized_groups:
            raise ValueError(f"Duplicate skill group name after normalization: {group}")
        normalized_groups[normalized_group] = tuple(
            normalize_question(skill) for skill in skills
        )
    return normalized_groups


def resolve_answer_value(answer, input_type=""):
    """Format string or relative-date answers for form controls."""
    if isinstance(answer, dict):
        offset_days = answer.get("offset_days")
        if isinstance(offset_days, bool) or not isinstance(offset_days, int):
            raise ValueError("Date answer offset_days must be an integer")
        date_format = (
            "%Y-%m-%d"
            if input_type.casefold() == "date"
            else answer.get("format", "%d/%m/%Y")
        )
        return (date.today() + timedelta(days=offset_days)).strftime(date_format)
    if not isinstance(answer, str):
        raise ValueError("Configured answers must be strings or date objects")
    if input_type.casefold() == "date":
        match = re.fullmatch(r"(\d{2})/(\d{2})/(\d{4})", answer.strip())
        if match:
            day, month, year = match.groups()
            return f"{year}-{month}-{day}"
    return answer


def _extract_profile_answers(profile_data, skill_names):
    field_map = {
        "full_name": "Full name",
        "gender": "Gender",
        "mobile": "Mobile",
        "email": "Email",
        "location": "Location",
        "current_salary": "Salary",
        "first_name": "First name",
        "last_name": "Last name",
        "date_of_birth": "Date of birth",
        "expected_salary": "Expected salary",
        "preferred_location": "Preferred work location",
        "preferred_work_mode": "Preferred mode of work",
        "notice_period": "Notice period",
        "last_working_day": "Last working day",
        "current_experience": "Total experience",
        "salutation": "Salutation",
    }
    answers = {}
    for tag, key in field_map.items():
        if key in profile_data:
            value = profile_data[key]
            answers[tag] = value if isinstance(value, list) else str(value)
    if skill_names:
        answers["Skills"] = ", ".join(str(skill) for skill in skill_names)
    skills = profile_data.get("Skills", {})
    if isinstance(skills, dict):
        for skill, exp in skills.items():
            answers[f"{skill}_exp"] = str(exp)
    return answers


class ChatbotModel:
    def __init__(self, user_data, username):
        self.lemmatizer = WordNetLemmatizer()
        self.ignore_words = ["?", "!", ".", ","]
        self.user_data = user_data
        self.username = username
        self.words = []
        self.classes = []
        self.load_data()
        self.load_model()

    def load_data(self):
        for intent in self.user_data:
            for pattern in intent["patterns"]:
                word_list = nltk.word_tokenize(pattern)
                self.words.extend(word_list)
                if intent["tag"] not in self.classes:
                    self.classes.append(intent["tag"])
        self.words = sorted(
            set(
                self.lemmatizer.lemmatize(w.lower())
                for w in self.words
                if w not in self.ignore_words
            )
        )
        self.classes = sorted(set(self.classes))

    def load_model(self):
        model_path = DATA_DIR / self.username / "model.keras"
        self.model = tf.keras.models.load_model(str(model_path))

    def clean_up_sentence(self, sentence):
        sentence_words = nltk.word_tokenize(sentence)
        return [self.lemmatizer.lemmatize(word.lower()) for word in sentence_words]

    def bow(self, sentence, show_details=True):
        sentence_words = self.clean_up_sentence(sentence)
        bag = [0] * len(self.words)
        for s in sentence_words:
            for i, w in enumerate(self.words):
                if w == s:
                    bag[i] = 1
                    if show_details:
                        print("found in bag: %s" % w)
        return np.array(bag)

    def predict_class(self, sentence):
        p = self.bow(sentence, show_details=False)
        if not np.any(p):
            return []
        res = self.model.predict(np.array([p]))[0]
        ERROR_THRESHOLD = 0.25
        results = [[i, r] for i, r in enumerate(res) if r > ERROR_THRESHOLD]
        results.sort(key=lambda x: x[1], reverse=True)
        return [
            {"intent": self.classes[r[0]], "probability": str(r[1])}
            for r in results
        ]

    def get_response(self, ints):
        tag = ints[0]["intent"]
        result = None
        for intent in self.user_data:
            if intent["tag"] == tag:
                result = intent["answer"]
                break
        return "A" if result == " " else result

    def chatbot_response(self, msg):
        intents = self.predict_class(msg)
        if not intents:
            return None
        return self.get_response(intents)


class QuestionAnswerer:
    """Shared question-answering engine used by both Naukri and Indeed."""

    def __init__(self, username, data_dir=None):
        self.username = username
        base_dir = Path(data_dir) if data_dir is not None else DATA_DIR
        training_path = base_dir / username / "training_data.json"
        profile_path = base_dir / "user_data.json"

        with training_path.open("r", encoding="utf-8") as json_file:
            training_data = json.load(json_file)
        with profile_path.open("r", encoding="utf-8") as json_file:
            profile_data = json.load(json_file)

        skills = profile_data["Skills"]
        if skills == "":
            skills = []
        if isinstance(skills, dict):
            self.skill_experience = {
                normalize_question(skill): str(experience)
                for skill, experience in skills.items()
            }
            skill_names = list(skills.keys())
        elif isinstance(skills, list):
            self.skill_experience = {}
            skill_names = list(skills)
        else:
            raise TypeError(
                "Skills must be a list of skill names or a mapping of "
                "skills to experience."
            )
        self.skill_names = tuple(normalize_question(str(skill)) for skill in skill_names)
        self.skill_groups = normalize_skill_groups(
            profile_data.get("Skill groups", {})
        )

        current_answers = _extract_profile_answers(profile_data, skill_names)
        for intent in training_data:
            if intent["tag"] in current_answers:
                intent["answer"] = current_answers[intent["tag"]]

        self.model = ChatbotModel(training_data, username)
        self.semantic_matcher = SemanticQuestionMatcher(training_data)
        self.learned_questions = load_learned_questions(username)
        self.analyzer = SentimentIntensityAnalyzer()

    def answer_question(self, question, interactive=True, platform="application"):
        normalized = normalize_question(question)
        for item in self.learned_questions:
            if normalize_question(item["question"]) == normalized:
                print(f"Using a saved answer for this {platform} question.")
                return item["answer"]

        skill_presence_answer = self._skill_presence_answer(question)
        if skill_presence_answer is not None:
            return skill_presence_answer

        skill_answer = self._skill_experience_answer(question)
        if skill_answer is not None:
            return skill_answer

        intent = self.semantic_matcher.predict_intent(question)
        if intent is not None:
            return self.model.get_response([{"intent": intent}])

        if not MULTI_CONDITION_QUESTION.search(normalized):
            intents = self.model.predict_class(question)
            if (
                intents
                and float(intents[0]["probability"])
                >= LEGACY_CLASSIFIER_CONFIDENCE_THRESHOLD
            ):
                return self.model.get_response(intents)

        if not interactive:
            return None

        print(f"Unrecognized {platform} question: {question}")
        answer = input(
            "Enter your accurate answer (saved to this chatbot profile): "
        ).strip()
        if not answer:
            return None

        self.save_answer(question, answer)
        return answer

    def save_answer(self, question, answer):
        """Persist a new Q&A pair to the shared profile's learned_questions.json."""
        self.learned_questions = save_learned_question(
            self.username, question, answer
        )
        print("Saved this question and answer for future applications.")
        return answer

    def _skill_presence_answer(self, question):
        normalized = normalize_question(question)
        if not SKILL_PRESENCE_QUESTION.search(normalized):
            return None

        padded_question = f" {normalized} "
        for skill in self.skill_names:
            aliases = SKILL_EXPERIENCE_ALIASES.get(skill, ())
            if any(
                f" {normalize_question(variant)} " in padded_question
                for variant in (skill, *aliases)
            ):
                return "Yes"
        return None

    def _skill_experience_answer(self, question):
        normalized = normalize_question(question)
        skill_query = re.search(
            r"\bexperience\b.*\b(?:in|with|on|for)\s+(.+)$", normalized
        ) or re.search(r"\b(?:working|worked)\s+with\s+(.+)$", normalized)
        if not skill_query:
            return None

        normalized_question = f" {normalized} "
        for group, skills in self.skill_groups.items():
            if f" {group} " in normalized_question:
                experiences = [
                    self.skill_experience[skill]
                    for skill in skills
                    if skill in self.skill_experience
                ]
                if experiences:
                    return max(experiences, key=float)
                return "0"

        for skill, experience in self.skill_experience.items():
            aliases = SKILL_EXPERIENCE_ALIASES.get(skill, ())
            if any(
                f" {variant} " in normalized_question
                for variant in (skill, *aliases)
            ):
                return experience

        target = skill_query.group(1)
        if target.startswith(
            ("the ", "this ", "that ", "my ", "your ", "our ", "a ", "an ")
        ):
            return None
        return "0"

    def sentiment_score(self, text):
        score = self.analyzer.polarity_scores(text)
        return score["compound"]

    def match_by_sentiment(self, target, strings):
        target_sentiment = self.sentiment_score(target)
        sentiment_diffs = [
            (string, abs(target_sentiment - self.sentiment_score(string)))
            for string in strings
        ]
        best_match = min(sentiment_diffs, key=lambda x: x[1])
        return best_match[0], best_match[1]

    def match_option(self, answer, options, allow_contains=False):
        """Find matching option text(s) for an answer string or list of strings."""
        answer_values = answer if isinstance(answer, list) else [answer]
        matched = []
        for answer_value in answer_values:
            if not isinstance(answer_value, str):
                continue
            normalized_answer = normalize_question(answer_value)
            if not normalized_answer:
                continue
            exact = next(
                (
                    option
                    for option in options
                    if normalize_question(option) == normalized_answer
                ),
                None,
            )
            if exact is not None:
                if exact not in matched:
                    matched.append(exact)
                continue
            if allow_contains:
                padded_answer = f" {normalized_answer} "
                partial = next(
                    (
                        option
                        for option in options
                        if padded_answer in f" {normalize_question(option)} "
                        or f" {normalize_question(option)} " in padded_answer
                    ),
                    None,
                )
                if partial is not None and partial not in matched:
                    matched.append(partial)
        return matched
