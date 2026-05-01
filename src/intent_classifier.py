import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


class IntentClassifier:
    """
    Zero-shot purchase intent classifier using sentence embeddings.

    Classifies chat messages into High / Medium / Low purchase intent by
    computing cosine similarity between each message and a set of anchor
    phrases that define each intent tier.
    """

    INTENT_LABELS = ["Low", "Medium", "High"]

    ANCHOR_PHRASES = {
        "High": [
            "how do I buy this product",
            "what is the price of this item",
            "how to place an order",
            "add this to my cart",
            "where is the purchase link",
            "I want to buy this right now",
            "is this item in stock",
            "what payment methods do you accept",
            "how much does this cost",
            "can I order this online",
            "I would like to purchase",
            "checkout process",
            "discount code or coupon",
            "buy now button",
            "do you ship internationally",
        ],
        "Medium": [
            "this product looks really nice",
            "where is this item from",
            "what brand makes this",
            "I love the colour of this",
            "this is interesting tell me more",
            "what size does this come in",
            "what material is this made of",
            "does it come in other colours",
            "how long have you had this",
            "can you show me this again",
            "what are the specifications",
            "this looks good on you",
            "I have been looking at this",
            "my friend owns one of these",
        ],
        "Low": [
            "hi hello good evening",
            "lol haha funny",
            "first time watching just browsing",
            "just watching the stream",
            "hello everyone great stream",
            "nice stream love your content",
            "good vibes here",
            "thanks for going live",
            "greetings from another country",
            "long time viewer love it",
            "wow so cool amazing",
            "watching from work",
        ],
    }

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        print(f"Loading sentence-transformer model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self._anchor_centroids: dict[str, np.ndarray] = {}
        self._fit_anchors()

    # ------------------------------------------------------------------
    # Anchor encoding
    # ------------------------------------------------------------------

    def _fit_anchors(self) -> None:
        for intent, phrases in self.ANCHOR_PHRASES.items():
            embeddings = self.model.encode(phrases, normalize_embeddings=True)
            self._anchor_centroids[intent] = embeddings.mean(axis=0)
            # Re-normalise centroid
            norm = np.linalg.norm(self._anchor_centroids[intent])
            if norm > 0:
                self._anchor_centroids[intent] /= norm

    # ------------------------------------------------------------------
    # Cosine similarity
    # ------------------------------------------------------------------

    @staticmethod
    def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))

    # ------------------------------------------------------------------
    # Classify
    # ------------------------------------------------------------------

    def classify(self, messages: pd.Series, batch_size: int = 256) -> pd.DataFrame:
        """
        Classify a Series of message texts.

        Returns a DataFrame with columns:
            message_text, predicted_intent, confidence_score
        """
        texts = messages.tolist()
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        predictions = []
        confidence_scores = []

        for emb in embeddings:
            sims = {
                intent: self._cosine_sim(emb, centroid)
                for intent, centroid in self._anchor_centroids.items()
            }
            pred = max(sims, key=sims.get)
            # Softmax over similarities to get a confidence score
            sim_vals = np.array(list(sims.values()))
            exp_vals = np.exp(sim_vals * 5)  # temperature scaling
            confidence = exp_vals[list(sims.keys()).index(pred)] / exp_vals.sum()

            predictions.append(pred)
            confidence_scores.append(round(float(confidence), 4))

        return pd.DataFrame({
            "message_text": texts,
            "predicted_intent": predictions,
            "confidence_score": confidence_scores,
        })

    # ------------------------------------------------------------------
    # Run on full dataset
    # ------------------------------------------------------------------

    def run(self, data_path: str = "data/chat_messages.csv") -> pd.DataFrame:
        """Load chat messages, classify, and return enriched DataFrame."""
        df = pd.read_csv(data_path)
        print(f"Classifying {len(df):,} messages...")
        results = self.classify(df["message_text"])
        df["predicted_intent"] = results["predicted_intent"].values
        df["confidence_score"] = results["confidence_score"].values
        return df

    # ------------------------------------------------------------------
    # Session-level aggregation
    # ------------------------------------------------------------------

    def aggregate_to_sessions(self, classified_df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate message-level intent signals to session level.

        Returns DataFrame with:
            session_id, session_high_intent_ratio, session_avg_intent_score
        """
        intent_map = {"Low": 0.0, "Medium": 0.5, "High": 1.0}
        df = classified_df.copy()
        df["intent_numeric"] = df["predicted_intent"].map(intent_map)

        agg = df.groupby("session_id").agg(
            session_high_intent_ratio=("predicted_intent", lambda x: (x == "High").mean()),
            session_avg_intent_score=("intent_numeric", "mean"),
            message_count=("message_id", "count"),
        ).reset_index()

        return agg

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        classified_df: pd.DataFrame,
        save_dir: str = "outputs/figures",
    ) -> dict:
        """
        Compute accuracy, precision, recall, F1, and plot confusion matrix.

        Requires classified_df to have both 'true_intent' and 'predicted_intent'.
        """
        y_true = classified_df["true_intent"]
        y_pred = classified_df["predicted_intent"]

        acc = accuracy_score(y_true, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=self.INTENT_LABELS, average="weighted"
        )

        print("\n=== Intent Classifier Evaluation ===")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1:        {f1:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, labels=self.INTENT_LABELS))

        # Confusion matrix plot
        cm = confusion_matrix(y_true, y_pred, labels=self.INTENT_LABELS)
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=self.INTENT_LABELS,
            yticklabels=self.INTENT_LABELS,
            ax=ax,
        )
        ax.set_xlabel("Predicted Intent", fontsize=12)
        ax.set_ylabel("True Intent", fontsize=12)
        ax.set_title("Intent Classification — Confusion Matrix", fontsize=14)
        plt.tight_layout()

        Path(save_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(f"{save_dir}/confusion_matrix.png", dpi=150)
        plt.show()

        return {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "confusion_matrix": cm,
        }
