import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def _ndcg_at_k(relevance: np.ndarray, k: int) -> float:
    """Compute NDCG@k for a single ranked list."""
    relevance = np.asarray(relevance, dtype=float)
    k = min(k, len(relevance))
    if k == 0:
        return 0.0
    top_k = relevance[:k]
    dcg = np.sum(top_k / np.log2(np.arange(2, k + 2)))
    ideal = np.sort(relevance)[::-1][:k]
    idcg = np.sum(ideal / np.log2(np.arange(2, k + 2)))
    return float(dcg / idcg) if idcg > 0 else 0.0


class Recommender:
    """
    LightGBM learning-to-rank model for live session recommendations.

    Uses session-level signals (viewer count, intent scores, creator stats,
    category, time-of-day) to rank sessions by predicted GMV relevance.
    """

    CATEGORY_COLS = ["Fashion", "Beauty", "Electronics", "Food", "Home"]
    TIME_COLS = ["Morning", "Afternoon", "Evening", "Night"]

    FEATURE_COLS = [
        "viewer_count",
        "duration_mins",
        "historical_conversion_rate",
        "creator_follower_count",
        "session_high_intent_ratio",
        "session_avg_intent_score",
        "cat_Fashion",
        "cat_Beauty",
        "cat_Electronics",
        "cat_Food",
        "cat_Home",
        "tod_Morning",
        "tod_Afternoon",
        "tod_Evening",
        "tod_Night",
    ]

    def __init__(self):
        self.model: lgb.Booster | None = None
        self._label_encoder = LabelEncoder()

    # ------------------------------------------------------------------
    # Feature engineering
    # ------------------------------------------------------------------

    def _build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        # One-hot category
        for cat in self.CATEGORY_COLS:
            out[f"cat_{cat}"] = (out["category"] == cat).astype(int)

        # One-hot time_of_day
        for tod in self.TIME_COLS:
            out[f"tod_{tod}"] = (out["time_of_day"] == tod).astype(int)

        # Log-scale large numerics
        out["viewer_count"] = np.log1p(out["viewer_count"])
        out["creator_follower_count"] = np.log1p(out["creator_follower_count"])

        return out

    # ------------------------------------------------------------------
    # GMV ranking label
    # ------------------------------------------------------------------

    @staticmethod
    def _rank_within_group(group_gmv: pd.Series, n_bins: int = 5) -> pd.Series:
        """Convert GMV to integer rank labels 0–(n_bins-1) within a group."""
        labels = pd.qcut(group_gmv, q=n_bins, labels=False, duplicates="drop")
        return labels.fillna(0).astype(int)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        sessions: pd.DataFrame,
        intent_agg: pd.DataFrame,
        n_query_groups: int = 20,
        save_dir: str = "outputs/figures",
    ) -> dict:
        """
        Train the LightGBM ranker and return evaluation metrics.

        Parameters
        ----------
        sessions    : sessions DataFrame
        intent_agg  : session-level intent aggregation from IntentClassifier
        """
        df = sessions.merge(intent_agg[
            ["session_id", "session_high_intent_ratio", "session_avg_intent_score"]
        ], on="session_id", how="left")

        # Fill sessions that had no messages (edge case)
        df["session_high_intent_ratio"] = df["session_high_intent_ratio"].fillna(0.0)
        df["session_avg_intent_score"] = df["session_avg_intent_score"].fillna(0.0)

        # Simulate viewer preference query groups
        df["query_group"] = (
            self._label_encoder.fit_transform(df["category"])
            * 4
            + pd.cut(
                np.log1p(df["viewer_count"]),
                bins=4,
                labels=False,
            ).fillna(0).astype(int)
        ) % n_query_groups

        df = self._build_features(df)

        # Rank label within each query group
        df["rank_label"] = df.groupby("query_group")["gmv"].transform(
            lambda x: self._rank_within_group(x)
        )

        X = df[self.FEATURE_COLS]
        y = df["rank_label"]
        groups = df["query_group"]

        # Train / test split — keep groups together
        unique_groups = groups.unique()
        n_train = int(len(unique_groups) * 0.8)
        train_groups = set(unique_groups[:n_train])
        test_groups = set(unique_groups[n_train:])

        train_mask = groups.isin(train_groups)
        test_mask = groups.isin(test_groups)

        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]
        groups_train = groups[train_mask]
        groups_test = groups[test_mask]

        train_group_sizes = groups_train.value_counts().sort_index().values
        test_group_sizes = groups_test.value_counts().sort_index().values

        train_data = lgb.Dataset(X_train, label=y_train, group=train_group_sizes)
        test_data = lgb.Dataset(X_test, label=y_test, group=test_group_sizes, reference=train_data)

        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [5, 10],
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_data_in_leaf": 5,
            "verbose": -1,
            "seed": 42,
        }

        callbacks = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=-1)]
        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=500,
            valid_sets=[test_data],
            callbacks=callbacks,
        )

        # Evaluate NDCG manually per group for interpretability
        preds_test = self.model.predict(X_test)
        df_test = X_test.copy()
        df_test["group"] = groups_test.values
        df_test["y_true"] = y_test.values
        df_test["y_pred"] = preds_test

        ndcg5_scores, ndcg10_scores = [], []
        for _, g in df_test.groupby("group"):
            sorted_g = g.sort_values("y_pred", ascending=False)
            ndcg5_scores.append(_ndcg_at_k(sorted_g["y_true"].values, 5))
            ndcg10_scores.append(_ndcg_at_k(sorted_g["y_true"].values, 10))

        ndcg5 = float(np.mean(ndcg5_scores))
        ndcg10 = float(np.mean(ndcg10_scores))
        print(f"\nNDCG@5:  {ndcg5:.4f}")
        print(f"NDCG@10: {ndcg10:.4f}")

        # Store for rank_sessions
        self._fitted_df = df

        # Feature importance plot
        self._plot_feature_importance(save_dir)

        return {"ndcg_at_5": ndcg5, "ndcg_at_10": ndcg10}

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def rank_sessions(
        self,
        viewer_profile: dict,
        sessions: pd.DataFrame | None = None,
        intent_agg: pd.DataFrame | None = None,
        top_n: int = 10,
    ) -> pd.DataFrame:
        """
        Return top-N ranked sessions for a given viewer profile.

        viewer_profile keys:
            preferred_category (str), age_group (str), platform (str)
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")

        if sessions is not None and intent_agg is not None:
            df = sessions.merge(
                intent_agg[["session_id", "session_high_intent_ratio", "session_avg_intent_score"]],
                on="session_id", how="left",
            )
            df["session_high_intent_ratio"] = df["session_high_intent_ratio"].fillna(0.0)
            df["session_avg_intent_score"] = df["session_avg_intent_score"].fillna(0.0)
        else:
            df = self._fitted_df.copy()

        df = self._build_features(df)

        # Bias viewer-count feature toward preferred category
        pref_cat = viewer_profile.get("preferred_category", None)
        if pref_cat and f"cat_{pref_cat}" in df.columns:
            df[f"cat_{pref_cat}"] = df[f"cat_{pref_cat}"] * 1.2

        X = df[self.FEATURE_COLS]
        df["predicted_score"] = self.model.predict(X)

        top = (
            df[["session_id", "category", "creator_id", "viewer_count", "gmv", "predicted_score"]]
            .sort_values("predicted_score", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )
        top.index += 1
        top.index.name = "rank"
        return top

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def _plot_feature_importance(self, save_dir: str) -> None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        importance = pd.Series(
            self.model.feature_importance(importance_type="gain"),
            index=self.FEATURE_COLS,
        ).sort_values(ascending=True)

        fig, ax = plt.subplots(figsize=(8, 6))
        importance.plot(kind="barh", ax=ax, color="steelblue")
        ax.set_title("LightGBM Feature Importance (Gain)", fontsize=14)
        ax.set_xlabel("Total Gain", fontsize=11)
        ax.set_ylabel("")
        plt.tight_layout()
        fig.savefig(f"{save_dir}/feature_importance.png", dpi=150)
        plt.show()

    def plot_rank_vs_gmv(
        self,
        sessions: pd.DataFrame,
        intent_agg: pd.DataFrame,
        save_dir: str = "outputs/figures",
    ) -> None:
        if self.model is None:
            raise RuntimeError("Model not trained.")

        df = sessions.merge(
            intent_agg[["session_id", "session_high_intent_ratio", "session_avg_intent_score"]],
            on="session_id", how="left",
        )
        df["session_high_intent_ratio"] = df["session_high_intent_ratio"].fillna(0.0)
        df["session_avg_intent_score"] = df["session_avg_intent_score"].fillna(0.0)
        df = self._build_features(df)
        df["predicted_score"] = self.model.predict(df[self.FEATURE_COLS])

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(
            df["predicted_score"],
            np.log1p(df["gmv"]),
            alpha=0.3,
            s=12,
            color="steelblue",
        )
        ax.set_xlabel("Predicted Rank Score", fontsize=12)
        ax.set_ylabel("log(GMV + 1)", fontsize=12)
        ax.set_title("Predicted Rank Score vs Actual GMV", fontsize=14)
        plt.tight_layout()
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(f"{save_dir}/rank_vs_gmv.png", dpi=150)
        plt.show()
