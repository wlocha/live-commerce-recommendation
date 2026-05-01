import numpy as np
import pandas as pd
from pathlib import Path
import random
import string
from datetime import datetime, timedelta


class DataGenerator:
    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        random.seed(seed)

        self.categories = ["Fashion", "Beauty", "Electronics", "Food", "Home"]
        self.times_of_day = ["Morning", "Afternoon", "Evening", "Night"]
        self.days_of_week = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        self.platforms = ["iOS", "Android", "Web"]
        self.age_groups = ["18-24", "25-34", "35-44", "45+"]
        self.genders = ["M", "F", "Other"]

        # Per-category conversion rate priors
        self.category_conversion = {
            "Beauty": 0.085,
            "Fashion": 0.078,
            "Home": 0.055,
            "Food": 0.050,
            "Electronics": 0.040,
        }

        # High-intent message templates (purchase-oriented)
        self.high_intent_templates = [
            "how do I buy this",
            "whats the price",
            "how to order",
            "add to cart",
            "where is the link",
            "can I buy now",
            "is this in stock",
            "payment method",
            "how much is it",
            "where do I purchase",
            "can I order this online",
            "what is the checkout process",
            "do you ship internationally",
            "discount code please",
            "how many left in stock",
            "can I pay by card",
            "is there a bundle deal",
            "do you accept PayPal",
            "price drop when",
            "limited edition available",
        ]

        # Medium-intent templates (interest-oriented)
        self.medium_intent_templates = [
            "this looks nice",
            "where is this from",
            "what brand is this",
            "love the colour",
            "interesting",
            "tell me more",
            "what size is that",
            "what material is it",
            "does it come in other colors",
            "how long have you had it",
            "is this new",
            "looks great on you",
            "can you show it again",
            "what are the specs",
            "how does it compare",
            "seen this before",
            "my friend has one",
            "would this suit me",
            "what do you think of it",
            "been eyeing this for a while",
        ]

        # Low-intent templates (social/filler)
        self.low_intent_templates = [
            "hi",
            "lol",
            "first time here",
            "just watching",
            "hello everyone",
            "nice stream",
            "good evening",
            "hello",
            "haha",
            "omg",
            "wow",
            "so cool",
            "thanks for streaming",
            "love your content",
            "following now",
            "stay safe",
            "greetings from NYC",
            "long time viewer",
            "watching from work shh",
            "great energy today",
        ]

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    def generate_sessions(self, n: int = 2000) -> pd.DataFrame:
        n_creators = 100
        creator_ids = [f"creator_{i:03d}" for i in range(n_creators)]
        creator_categories = {c: self.rng.choice(self.categories) for c in creator_ids}
        creator_followers = self._power_law(n_creators, min_val=500, max_val=5_000_000)
        creator_follower_map = dict(zip(creator_ids, creator_followers))
        creator_conversion = {
            c: self.category_conversion[creator_categories[c]] * self.rng.uniform(0.7, 1.3)
            for c in creator_ids
        }

        rows = []
        for i in range(n):
            session_id = f"sess_{i:05d}"
            creator_id = self.rng.choice(creator_ids)
            category = creator_categories[creator_id]

            viewer_count = int(self._power_law(1, min_val=50, max_val=50_000)[0])
            duration_mins = int(self.rng.uniform(15, 120))
            time_of_day = self.rng.choice(self.times_of_day)
            day_of_week = self.rng.choice(self.days_of_week)

            # Chat rate correlated with viewer count + noise
            base_chat_rate = np.log1p(viewer_count) * 0.4
            avg_chat_rate = max(0.1, base_chat_rate + self.rng.normal(0, base_chat_rate * 0.2))

            historical_conversion_rate = float(creator_conversion[creator_id])
            creator_follower_count = int(creator_follower_map[creator_id])

            avg_order_value = {
                "Fashion": 65, "Beauty": 45, "Electronics": 150, "Food": 30, "Home": 80
            }[category]
            conversion_noise = self.rng.uniform(0.7, 1.3)
            gmv = (
                viewer_count
                * historical_conversion_rate
                * avg_order_value
                * conversion_noise
            )

            rows.append({
                "session_id": session_id,
                "creator_id": creator_id,
                "category": category,
                "viewer_count": viewer_count,
                "duration_mins": duration_mins,
                "time_of_day": time_of_day,
                "day_of_week": day_of_week,
                "avg_chat_rate": round(avg_chat_rate, 3),
                "historical_conversion_rate": round(historical_conversion_rate, 4),
                "gmv": round(gmv, 2),
                "creator_follower_count": creator_follower_count,
            })

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Chat messages
    # ------------------------------------------------------------------

    def generate_chat_messages(
        self, sessions: pd.DataFrame, n: int = 20_000
    ) -> pd.DataFrame:
        session_ids = sessions["session_id"].tolist()
        rows = []
        message_id = 0

        # Distribute messages across sessions proportional to viewer_count
        weights = sessions["viewer_count"].values.astype(float)
        weights /= weights.sum()
        messages_per_session = self.rng.multinomial(n, weights)

        for sess_idx, count in enumerate(messages_per_session):
            session_id = session_ids[sess_idx]
            # Vary intent distribution slightly per session
            high_frac = self.rng.uniform(0.15, 0.28)
            med_frac = self.rng.uniform(0.30, 0.42)
            low_frac = 1.0 - high_frac - med_frac

            n_high = max(0, int(count * high_frac))
            n_med = max(0, int(count * med_frac))
            n_low = max(0, count - n_high - n_med)

            intent_pool = (
                [("High", t) for t in self.rng.choice(self.high_intent_templates, n_high)]
                + [("Medium", t) for t in self.rng.choice(self.medium_intent_templates, n_med)]
                + [("Low", t) for t in self.rng.choice(self.low_intent_templates, n_low)]
            )
            self.rng.shuffle(intent_pool)

            base_ts = datetime(2024, 1, 1) + timedelta(days=int(self.rng.integers(0, 365)))
            for intent, template in intent_pool:
                viewer_id = f"viewer_{self.rng.integers(0, 5000):05d}"
                ts = base_ts + timedelta(
                    seconds=int(self.rng.integers(0, 3600))
                )
                text = self._augment_message(template)
                rows.append({
                    "message_id": f"msg_{message_id:07d}",
                    "session_id": session_id,
                    "viewer_id": viewer_id,
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "message_text": text,
                    "true_intent": intent,
                })
                message_id += 1

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Viewers
    # ------------------------------------------------------------------

    def generate_viewers(self, n: int = 5000) -> pd.DataFrame:
        rows = []
        for i in range(n):
            viewer_id = f"viewer_{i:05d}"
            age_group = self.rng.choice(
                self.age_groups, p=[0.32, 0.38, 0.20, 0.10]
            )
            gender = self.rng.choice(self.genders, p=[0.38, 0.55, 0.07])
            preferred_category = self.rng.choice(
                self.categories, p=[0.28, 0.25, 0.18, 0.15, 0.14]
            )
            sessions_watched = int(
                self._power_law(1, min_val=1, max_val=500)[0]
            )
            total_purchases = int(
                sessions_watched * self.rng.uniform(0.02, 0.12)
            )
            platform = self.rng.choice(
                self.platforms, p=[0.38, 0.45, 0.17]
            )
            rows.append({
                "viewer_id": viewer_id,
                "age_group": age_group,
                "gender": gender,
                "preferred_category": preferred_category,
                "sessions_watched": sessions_watched,
                "total_purchases": total_purchases,
                "platform": platform,
            })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _power_law(
        self, n: int, min_val: float, max_val: float, exponent: float = 2.0
    ) -> np.ndarray:
        u = self.rng.uniform(0, 1, n)
        vals = min_val * (max_val / min_val) ** u
        vals = np.clip(vals, min_val, max_val)
        return vals

    def _augment_message(self, template: str) -> str:
        suffixes = ["!", "?", "!!", "???", " pls", " please", " ty", ""]
        prefixes = ["", "", "", "omg ", "hey ", "wait ", ""]
        text = random.choice(prefixes) + template + random.choice(suffixes)
        # Randomly drop punctuation / capitalise
        if random.random() < 0.3:
            text = text.upper()
        elif random.random() < 0.4:
            text = text.capitalize()
        # Random typo: double a letter
        if random.random() < 0.15 and len(text) > 4:
            idx = random.randint(1, len(text) - 2)
            text = text[:idx] + text[idx] + text[idx:]
        return text.strip()

    # ------------------------------------------------------------------
    # Save all datasets
    # ------------------------------------------------------------------

    def generate_all(self, output_dir: str = "data") -> dict:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        print("Generating sessions...")
        sessions = self.generate_sessions(2000)
        sessions.to_csv(output_path / "sessions.csv", index=False)
        print(f"  -> {len(sessions)} sessions saved")

        print("Generating chat messages...")
        chats = self.generate_chat_messages(sessions, 20_000)
        chats.to_csv(output_path / "chat_messages.csv", index=False)
        print(f"  -> {len(chats)} messages saved")

        print("Generating viewers...")
        viewers = self.generate_viewers(5000)
        viewers.to_csv(output_path / "viewers.csv", index=False)
        print(f"  -> {len(viewers)} viewers saved")

        return {"sessions": sessions, "chat_messages": chats, "viewers": viewers}
