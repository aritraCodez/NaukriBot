import os

import numpy as np


class SemanticQuestionMatcher:
    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(
        self,
        training_data,
        encoder=None,
        minimum_similarity=0.62,
        minimum_margin=0.08,
    ):
        if encoder is None:
            os.environ["USE_TF"] = "0"
            from sentence_transformers import SentenceTransformer

            encoder = SentenceTransformer(self.MODEL_NAME, device="cpu")

        self.encoder = encoder
        self.minimum_similarity = minimum_similarity
        self.minimum_margin = minimum_margin
        self.pattern_tags = []
        patterns = []
        for intent in training_data:
            for pattern in intent["patterns"]:
                patterns.append(pattern)
                self.pattern_tags.append(intent["tag"])

        if not patterns:
            raise ValueError("Semantic question matching requires training patterns.")

        self.pattern_embeddings = np.asarray(
            self.encoder.encode(patterns, normalize_embeddings=True)
        )

    def predict_intent(self, question):
        question_embedding = np.asarray(
            self.encoder.encode([question], normalize_embeddings=True)
        )[0]
        pattern_similarities = self.pattern_embeddings @ question_embedding

        intent_similarities = {}
        for tag, similarity in zip(self.pattern_tags, pattern_similarities):
            intent_similarities[tag] = max(
                intent_similarities.get(tag, float("-inf")),
                float(similarity),
            )

        ranked_intents = sorted(
            intent_similarities.items(),
            key=lambda item: item[1],
            reverse=True,
        )
        best_tag, best_similarity = ranked_intents[0]
        second_tag, second_similarity = (
            ranked_intents[1] if len(ranked_intents) > 1 else ("none", 0.0)
        )
        margin = best_similarity - second_similarity
        meets_similarity = best_similarity >= self.minimum_similarity
        meets_margin = margin >= self.minimum_margin
        decision = "ACCEPTED"
        if not meets_similarity or not meets_margin:
            reasons = []
            if not meets_similarity:
                reasons.append("below minimum similarity")
            if not meets_margin:
                reasons.append("below minimum margin")
            decision = f"REJECTED ({', '.join(reasons)})"

        print(
            f"Semantic model {self.MODEL_NAME}: "
            f"best intent={best_tag} cosine={best_similarity:.3f}; "
            f"runner-up={second_tag} cosine={second_similarity:.3f}; "
            f"margin={margin:.3f} "
            f"(minimum similarity={self.minimum_similarity:.3f}, "
            f"minimum margin={self.minimum_margin:.3f}) -> {decision}"
        )

        if not meets_similarity or not meets_margin:
            return None
        return best_tag
