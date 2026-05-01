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
from transformers import pipeline
from tqdm import tqdm


# Maps zero-shot candidate labels to the project's three-tier intent schema
_LABEL_TO_INTENT = {
    "purchase intent": "High",
    "product inquiry": "Medium",
    "casual engagement": "Low",
}

_INTENT_TO_LABEL = {v: k for k, v in _LABEL_TO_INTENT.items()}


class LLMIntentClassifier:
    """
    Zero-shot purchase intent classifier using facebook/bart-large-mnli.

    Runs HuggingFace's zero-shot-classification pipeline with three candidate
    labels that map cleanly onto the High / Medium / Low intent tiers used
    across the project.

    generate_session_summary() aggregates the LLM's per-message scores into a
    natural-language paragraph describing viewer sentiment and purchase intent
    for a given session. Note: bart-large-mnli is an NLI classification model,
    not a generative model — the summary is template-driven, filled with
    statistics derived from the model's outputs.
    """

    INTENT_LABELS = ["Low", "Medium", "High"]
    CANDIDATE_LABELS = ["purchase intent", "product inquiry", "casual engagement"]

    def __init__(self, model_name: str = "facebook/bart-large-mnli", device: int = -1):
        """
        Parameters
        ----------
        model_name : HuggingFace model identifier
        device     : -1 for CPU, 0+ for GPU index
        """
        print(f"Loading zero-shot classification pipeline: {model_name}")
        self.model_name = model_name
        self._pipe = pipeline(
            "zero-shot-classification",
            model=model_name,
            device=device,
        )

    # ------------------------------------------------------------------
    # Classify
    # ------------------------------------------------------------------

    def classify(self, messages: pd.Series, batch_size: int = 32) -> pd.DataFrame:
        """
        Classify a Series of message texts via zero-shot NLI.

        Returns a DataFrame with columns:
            message_text, predicted_intent, confidence_score,
            score_purchase_intent, score_product_inquiry, score_casual_engagement
        """
        texts = messages.tolist()
        results = []

        for i in tqdm(range(0, len(texts), batch_size), desc="LLM classify"):
            batch = texts[i : i + batch_size]
            outputs = self._pipe(batch, candidate_labels=self.CANDIDATE_LABELS)
            # pipeline returns a dict when input is a single string, list otherwise
            if isinstance(outputs, dict):
                outputs = [outputs]
            results.extend(outputs)

        rows = []
        for text, out in zip(texts, results):
            # out["labels"] is sorted by score descending
            top_label = out["labels"][0]
            top_score = out["scores"][0]
            score_map = dict(zip(out["labels"], out["scores"]))

            rows.append({
                "message_text": text,
                "predicted_intent": _LABEL_TO_INTENT[top_label],
                "confidence_score": round(float(top_score), 4),
                "score_purchase_intent": round(float(score_map.get("purchase intent", 0.0)), 4),
                "score_product_inquiry": round(float(score_map.get("product inquiry", 0.0)), 4),
                "score_casual_engagement": round(float(score_map.get("casual engagement", 0.0)), 4),
            })

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Run on full / sampled dataset
    # ------------------------------------------------------------------

    def run(self, data_path: str = "data/chat_messages.csv", sample: int | None = None) -> pd.DataFrame:
        """
        Load chat messages, classify, and return enriched DataFrame.

        Parameters
        ----------
        sample : if set, randomly sample this many rows (for speed in notebooks)
        """
        df = pd.read_csv(data_path)
        if sample is not None:
            df = df.sample(n=min(sample, len(df)), random_state=42).reset_index(drop=True)
        print(f"Classifying {len(df):,} messages with {self.model_name}...")
        results = self.classify(df["message_text"])
        df["predicted_intent"] = results["predicted_intent"].values
        df["confidence_score"] = results["confidence_score"].values
        df["score_purchase_intent"] = results["score_purchase_intent"].values
        df["score_product_inquiry"] = results["score_product_inquiry"].values
        df["score_casual_engagement"] = results["score_casual_engagement"].values
        return df

    # ------------------------------------------------------------------
    # Session-level aggregation (same interface as IntentClassifier)
    # ------------------------------------------------------------------

    def aggregate_to_sessions(self, classified_df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate message-level intent to session level.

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
    # Evaluation (same interface as IntentClassifier)
    # ------------------------------------------------------------------

    def evaluate(
        self,
        classified_df: pd.DataFrame,
        save_dir: str = "outputs/figures",
        label_suffix: str = "llm",
    ) -> dict:
        """
        Compute accuracy, precision, recall, F1 and plot a confusion matrix.

        Requires classified_df to have 'true_intent' and 'predicted_intent'.
        """
        y_true = classified_df["true_intent"]
        y_pred = classified_df["predicted_intent"]

        acc = accuracy_score(y_true, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=self.INTENT_LABELS, average="weighted"
        )

        print(f"\n=== LLM Intent Classifier Evaluation ({self.model_name}) ===")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1:        {f1:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, labels=self.INTENT_LABELS))

        cm = confusion_matrix(y_true, y_pred, labels=self.INTENT_LABELS)
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Oranges",
            xticklabels=self.INTENT_LABELS,
            yticklabels=self.INTENT_LABELS,
            ax=ax,
        )
        ax.set_xlabel("Predicted Intent", fontsize=12)
        ax.set_ylabel("True Intent", fontsize=12)
        ax.set_title(f"LLM Intent Classifier — Confusion Matrix\n({self.model_name})", fontsize=13)
        plt.tight_layout()

        Path(save_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(f"{save_dir}/confusion_matrix_{label_suffix}.png", dpi=150)
        plt.show()

        return {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "confusion_matrix": cm,
        }

    # ------------------------------------------------------------------
    # Session summary
    # ------------------------------------------------------------------

    def generate_session_summary(
        self,
        session_id: str,
        classified_df: pd.DataFrame,
        top_n: int = 20,
    ) -> str:
        """
        Produce a natural language summary of viewer sentiment and purchase
        intent for a session, derived from the LLM's classification scores.

        Takes the top `top_n` messages ranked by confidence score, aggregates
        intent distribution and average per-label scores, then fills a
        structured narrative template with those statistics.

        Parameters
        ----------
        session_id     : the session to summarise
        classified_df  : output of run() — must contain score columns
        top_n          : number of messages to consider (default 20)
        """
        session_msgs = classified_df[classified_df["session_id"] == session_id]
        if session_msgs.empty:
            return f"No messages found for session {session_id}."

        # Use top messages by confidence to get the clearest signal
        top_msgs = session_msgs.nlargest(top_n, "confidence_score")

        total = len(top_msgs)
        n_high = (top_msgs["predicted_intent"] == "High").sum()
        n_med  = (top_msgs["predicted_intent"] == "Medium").sum()
        n_low  = (top_msgs["predicted_intent"] == "Low").sum()

        pct_high = n_high / total * 100
        pct_med  = n_med  / total * 100
        pct_low  = n_low  / total * 100

        avg_purchase_score  = top_msgs["score_purchase_intent"].mean()
        avg_inquiry_score   = top_msgs["score_product_inquiry"].mean()
        avg_casual_score    = top_msgs["score_casual_engagement"].mean()

        # Representative high-intent messages (up to 3)
        hi_examples = (
            top_msgs[top_msgs["predicted_intent"] == "High"]["message_text"]
            .head(3)
            .tolist()
        )
        hi_examples_str = (
            "; ".join(f'"{m}"' for m in hi_examples)
            if hi_examples else "none detected"
        )

        # Determine overall sentiment tone
        if pct_high >= 40:
            tone = "very strong purchase intent"
            action = "Prioritise surfacing this session to undecided viewers immediately."
        elif pct_high >= 25:
            tone = "moderate-to-strong purchase intent"
            action = "Consider featuring this session in the recommendation feed."
        elif pct_med >= 40:
            tone = "high product curiosity with emerging purchase interest"
            action = "Trigger a promotional nudge (e.g. limited-time discount banner) to convert curious viewers."
        else:
            tone = "predominantly casual engagement"
            action = "This session is building an audience; conversion likelihood is currently low."

        summary = (
            f"Session {session_id} — Viewer Intent Summary\n"
            f"{'─' * 55}\n"
            f"Analysis based on the top {total} messages by classification confidence.\n\n"
            f"Overall tone: {tone}.\n\n"
            f"Intent breakdown:\n"
            f"  • High (purchase intent):   {n_high:2d} messages ({pct_high:.0f}%)\n"
            f"  • Medium (product inquiry): {n_med:2d} messages ({pct_med:.0f}%)\n"
            f"  • Low (casual engagement):  {n_low:2d} messages ({pct_low:.0f}%)\n\n"
            f"Average model confidence scores:\n"
            f"  • Purchase intent score:  {avg_purchase_score:.3f}\n"
            f"  • Product inquiry score:  {avg_inquiry_score:.3f}\n"
            f"  • Casual engagement score: {avg_casual_score:.3f}\n\n"
            f"Representative high-intent messages: {hi_examples_str}\n\n"
            f"Recommended action: {action}"
        )

        return summary

    # ------------------------------------------------------------------
    # Comparison helper
    # ------------------------------------------------------------------

    @staticmethod
    def compare_classifiers(
        metrics_st: dict,
        metrics_llm: dict,
        save_dir: str = "outputs/figures",
    ) -> pd.DataFrame:
        """
        Build a side-by-side comparison DataFrame and accuracy bar chart
        for the sentence-transformer vs LLM classifiers.

        Parameters
        ----------
        metrics_st  : dict returned by IntentClassifier.evaluate()
        metrics_llm : dict returned by LLMIntentClassifier.evaluate()
        """
        comparison = pd.DataFrame({
            "Metric": ["Accuracy", "Precision (weighted)", "Recall (weighted)", "F1 (weighted)"],
            "SentenceTransformer\n(all-MiniLM-L6-v2)": [
                round(metrics_st["accuracy"], 4),
                round(metrics_st["precision"], 4),
                round(metrics_st["recall"], 4),
                round(metrics_st["f1"], 4),
            ],
            "LLM ZeroShot\n(bart-large-mnli)": [
                round(metrics_llm["accuracy"], 4),
                round(metrics_llm["precision"], 4),
                round(metrics_llm["recall"], 4),
                round(metrics_llm["f1"], 4),
            ],
        })

        # Bar chart
        metrics_list = ["Accuracy", "F1 (weighted)"]
        st_vals  = [metrics_st["accuracy"],  metrics_st["f1"]]
        llm_vals = [metrics_llm["accuracy"], metrics_llm["f1"]]

        x = np.arange(len(metrics_list))
        width = 0.35

        fig, ax = plt.subplots(figsize=(8, 5))
        bars_st  = ax.bar(x - width / 2, st_vals,  width, label="SentenceTransformer", color="steelblue")
        bars_llm = ax.bar(x + width / 2, llm_vals, width, label="BART zero-shot",      color="tomato")

        for bar in list(bars_st) + list(bars_llm):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{bar.get_height():.3f}",
                ha="center", va="bottom", fontsize=10,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(metrics_list, fontsize=12)
        ax.set_ylabel("Score", fontsize=12)
        ax.set_ylim(0, 1.15)
        ax.set_title("Intent Classifier Comparison — SentenceTransformer vs LLM", fontsize=13)
        ax.legend(fontsize=11)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        Path(save_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(f"{save_dir}/classifier_comparison.png", dpi=150)
        plt.show()

        return comparison
