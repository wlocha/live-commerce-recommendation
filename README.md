# Live Commerce Recommendation System

A purchase-intent classification and session-ranking engine for live commerce streams, inspired by platforms like TikTok LIVE.

---

## Business Context

Live commerce is reshaping how small and medium businesses discover customers. Creators broadcast product showcases in real time, and the difference between a $500 session and a $50,000 session often comes down to whether the right viewers are watching. The core challenge is **session discovery**: viewers are shown a generic list sorted by popularity, but popularity is a lagging signal — it reflects who is already big, not who is selling right now.

This project builds a real-time recommendation pipeline that classifies viewer purchase intent from chat messages, aggregates those signals at the session level, and uses a learning-to-rank model to surface sessions most likely to convert for each viewer profile. An A/B test framework validates the business impact before any rollout.

---

## Project Architecture

```
Raw Data (synthetic)
        │
        ▼
┌───────────────────┐
│  DataGenerator    │  sessions.csv / chat_messages.csv / viewers.csv
└────────┬──────────┘
         │
         ▼
    ┌────────────────────────┐
    │  Intent Classification │
    └────────┬───────────────┘
             │
        ┌────┴────┐
        ▼         ▼
┌──────────────────────────┐    ┌──────────────────────────┐
│ IntentClassifier         │    │ LLMIntentClassifier      │
│ (SentenceTransformer)    │    │ (BART zero-shot)         │
│ ~3000 msg/sec            │    │ ~30 msg/sec              │
└────────┬─────────────────┘    └──────────┬───────────────┘
         │                                 │
         │ Production path                 │ Offline / analytics path
         └──────────┬──────────────────────┘
                    │
         session_high_intent_ratio
         session_avg_intent_score
                    │
                    ▼
         ┌───────────────────┐
         │   Recommender     │  LightGBM lambdarank
         │  (LTR model)      │  features: viewer count + intent + creator + category
         └────────┬──────────┘
                  │ ranked session list
                  ▼
         ┌───────────────────┐
         │    ABTester       │  30-day simulation · two-proportion z-test
         │                   │  power analysis · confidence intervals
         └───────────────────┘
```

---

## Notebooks

| Notebook | Business Question |
|---|---|
| [01_eda.ipynb](notebooks/01_eda.ipynb) | What does the baseline landscape of live sessions look like, and which signals correlate with high GMV? |
| [02_intent_classification.ipynb](notebooks/02_intent_classification.ipynb) | Can we identify purchase-ready viewers from their chat messages without labelled training data? |
| [03_recommendation_scoring.ipynb](notebooks/03_recommendation_scoring.ipynb) | Does combining intent signals with creator context improve session ranking beyond simple popularity? |
| [04_ab_testing.ipynb](notebooks/04_ab_testing.ipynb) | Is the lift from the LightGBM ranker statistically significant enough to justify a full rollout? |
| [05_llm_vs_embeddings.ipynb](notebooks/05_llm_vs_embeddings.ipynb) | Which intent classification approach — sentence embeddings or LLM zero-shot — gives better signal quality, and which should we deploy in production? |

---

## Key Results

| Metric | Value |
|---|---|
| Intent Classification Accuracy (SentenceTransformer) | 89.95% |
| Intent Classification F1 (weighted) | 0.8980 |
| LLM Zero-Shot Accuracy (BART) | 69.60% |
| LLM Zero-Shot F1 (weighted) | 0.6942 |
| NDCG@5 (LightGBM Ranker) | 0.9909 |
| NDCG@10 (LightGBM Ranker) | 0.9729 |
| A/B Relative Lift in Conversion Rate | 36.42% |
| A/B p-value | 0.000005 |
| A/B Statistical Significance | ✅ Yes (α = 0.05) |

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![LightGBM](https://img.shields.io/badge/LightGBM-Ranker-green)
![sentence--transformers](https://img.shields.io/badge/sentence--transformers-MiniLM-orange)
![HuggingFace](https://img.shields.io/badge/HuggingFace-BART-yellow?logo=huggingface)
![scipy](https://img.shields.io/badge/scipy-stats-purple)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)

---

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate synthetic datasets
python data/generate_data.py

# 3. Launch Jupyter and run notebooks in order
jupyter notebook notebooks/
```

Notebooks are designed to run top-to-bottom without modification. Notebook 02 downloads the `all-MiniLM-L6-v2` model (~80 MB) on first run.

---

## Next Steps

- **Real-time scoring pipeline**: Replace the batch classification loop with a streaming consumer (Kafka / Flink) that re-scores sessions every 60 seconds as chat volume accumulates, enabling the recommender to react to mid-stream intent spikes.

- **Personalisation layer**: Extend the ranker with viewer-level features (past purchase history, preferred categories, session dwell time) to move from session-centric ranking to true viewer × session affinity modelling.

- **Creator feedback loop**: Surface the session-level intent ratio back to creators as a live dashboard metric, so they can adjust their pitch in real time when intent drops — turning the ML signal into a coaching tool for SMB merchants.
