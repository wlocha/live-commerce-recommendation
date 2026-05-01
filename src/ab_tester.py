import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from scipy import stats
from scipy.stats import norm


class ABTester:
    """
    Simulates a 30-day A/B test comparing two session-ranking strategies.

    Strategy A (control):   rank by viewer_count only
    Strategy B (treatment): rank by LightGBM recommender score

    Evaluates statistical significance via two-proportion z-test and
    provides power analysis utilities.
    """

    def __init__(
        self,
        base_conversion_a: float = 0.050,
        base_conversion_b: float = 0.065,
        viewers_per_day: int = 500,
        n_days: int = 30,
        seed: int = 42,
    ):
        self.base_conversion_a = base_conversion_a
        self.base_conversion_b = base_conversion_b
        self.viewers_per_day = viewers_per_day
        self.n_days = n_days
        self.rng = np.random.default_rng(seed)

        self.results_df: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------

    def run_simulation(self) -> pd.DataFrame:
        """
        Simulate daily conversions for groups A and B over n_days.

        Returns DataFrame with columns:
            day, conversions_a, trials_a, rate_a,
                 conversions_b, trials_b, rate_b
        """
        rows = []
        for day in range(1, self.n_days + 1):
            # Each day randomly split viewers ~50/50
            n_a = self.rng.binomial(self.viewers_per_day, 0.5)
            n_b = self.viewers_per_day - n_a

            # Daily noise: conversion rate fluctuates ±10%
            daily_noise_a = self.rng.uniform(0.90, 1.10)
            daily_noise_b = self.rng.uniform(0.90, 1.10)

            conv_a = self.rng.binomial(n_a, self.base_conversion_a * daily_noise_a)
            conv_b = self.rng.binomial(n_b, self.base_conversion_b * daily_noise_b)

            rows.append({
                "day": day,
                "conversions_a": int(conv_a),
                "trials_a": int(n_a),
                "rate_a": conv_a / n_a if n_a > 0 else 0.0,
                "conversions_b": int(conv_b),
                "trials_b": int(n_b),
                "rate_b": conv_b / n_b if n_b > 0 else 0.0,
            })

        self.results_df = pd.DataFrame(rows)
        return self.results_df

    # ------------------------------------------------------------------
    # Statistical test
    # ------------------------------------------------------------------

    def statistical_test(self) -> dict:
        """
        Run two-proportion z-test on cumulative trial results.

        Returns dict with: p_value, z_statistic, ci_lower, ci_upper,
                           relative_lift, total_a, total_b, significant
        """
        if self.results_df is None:
            self.run_simulation()

        total_a = self.results_df["trials_a"].sum()
        total_b = self.results_df["trials_b"].sum()
        conv_a = self.results_df["conversions_a"].sum()
        conv_b = self.results_df["conversions_b"].sum()

        p_a = conv_a / total_a
        p_b = conv_b / total_b

        # Pooled proportion z-test
        p_pool = (conv_a + conv_b) / (total_a + total_b)
        se = np.sqrt(p_pool * (1 - p_pool) * (1 / total_a + 1 / total_b))
        z = (p_b - p_a) / se
        p_value = float(2 * (1 - norm.cdf(abs(z))))  # two-tailed

        # 95% confidence interval for the difference
        se_diff = np.sqrt(p_a * (1 - p_a) / total_a + p_b * (1 - p_b) / total_b)
        diff = p_b - p_a
        ci_lower = diff - 1.96 * se_diff
        ci_upper = diff + 1.96 * se_diff

        relative_lift = (p_b - p_a) / p_a * 100

        result = {
            "p_value": round(p_value, 6),
            "z_statistic": round(float(z), 4),
            "conversion_rate_a": round(p_a, 5),
            "conversion_rate_b": round(p_b, 5),
            "absolute_diff": round(diff, 5),
            "ci_95_lower": round(ci_lower, 5),
            "ci_95_upper": round(ci_upper, 5),
            "relative_lift_pct": round(relative_lift, 2),
            "total_viewers_a": int(total_a),
            "total_viewers_b": int(total_b),
            "significant_at_0_05": p_value < 0.05,
        }

        print("\n=== A/B Test Results ===")
        print(f"Strategy A (control)  conversion rate: {p_a:.4%}")
        print(f"Strategy B (treatment) conversion rate: {p_b:.4%}")
        print(f"Relative lift: {relative_lift:.2f}%")
        print(f"Z-statistic: {z:.4f}  |  p-value: {p_value:.6f}")
        print(f"95% CI for difference: [{ci_lower:.5f}, {ci_upper:.5f}]")
        print(f"Statistically significant (α=0.05): {p_value < 0.05}")

        return result

    # ------------------------------------------------------------------
    # Sample size / power analysis
    # ------------------------------------------------------------------

    def sample_size_required(
        self,
        p1: float | None = None,
        p2: float | None = None,
        alpha: float = 0.05,
        power: float = 0.80,
    ) -> int:
        """
        Compute required sample size per group using normal approximation.

        Parameters
        ----------
        p1    : baseline conversion rate (default: base_conversion_a)
        p2    : expected treatment conversion rate (default: base_conversion_b)
        alpha : significance level
        power : desired statistical power
        """
        p1 = p1 or self.base_conversion_a
        p2 = p2 or self.base_conversion_b

        z_alpha = norm.ppf(1 - alpha / 2)
        z_beta = norm.ppf(power)

        p_bar = (p1 + p2) / 2
        n = (
            (z_alpha * np.sqrt(2 * p_bar * (1 - p_bar)) + z_beta * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
            / (p2 - p1) ** 2
        )
        return int(np.ceil(n))

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------

    def plot_daily_conversions(self, save_dir: str = "outputs/figures") -> None:
        """Plot daily conversion rates for A and B with 7-day rolling average."""
        if self.results_df is None:
            self.run_simulation()

        df = self.results_df.copy()
        df["roll_a"] = df["rate_a"].rolling(7, min_periods=1).mean()
        df["roll_b"] = df["rate_b"].rolling(7, min_periods=1).mean()

        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(df["day"], df["rate_a"], alpha=0.3, color="steelblue", linewidth=1)
        ax.plot(df["day"], df["rate_b"], alpha=0.3, color="tomato", linewidth=1)
        ax.plot(df["day"], df["roll_a"], color="steelblue", linewidth=2.5, label="Strategy A (control)")
        ax.plot(df["day"], df["roll_b"], color="tomato", linewidth=2.5, label="Strategy B (LightGBM)")
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.set_xlabel("Day", fontsize=12)
        ax.set_ylabel("Daily Conversion Rate", fontsize=12)
        ax.set_title("A/B Test — Daily Conversion Rates (7-day rolling avg)", fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
        plt.tight_layout()

        Path(save_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(f"{save_dir}/ab_daily_conversions.png", dpi=150)
        plt.show()

    def plot_bar_comparison(self, save_dir: str = "outputs/figures") -> None:
        """Bar chart comparing overall A vs B conversion with 95% CI error bars."""
        if self.results_df is None:
            self.run_simulation()

        total_a = self.results_df["trials_a"].sum()
        total_b = self.results_df["trials_b"].sum()
        conv_a = self.results_df["conversions_a"].sum()
        conv_b = self.results_df["conversions_b"].sum()

        p_a = conv_a / total_a
        p_b = conv_b / total_b
        se_a = np.sqrt(p_a * (1 - p_a) / total_a)
        se_b = np.sqrt(p_b * (1 - p_b) / total_b)

        labels = ["Strategy A\n(Viewer Count Rank)", "Strategy B\n(LightGBM Rank)"]
        rates = [p_a, p_b]
        errors = [1.96 * se_a, 1.96 * se_b]
        colors = ["steelblue", "tomato"]

        fig, ax = plt.subplots(figsize=(7, 5))
        bars = ax.bar(labels, rates, color=colors, width=0.4, yerr=errors,
                      capsize=6, error_kw={"linewidth": 2})
        for bar, rate in zip(bars, rates):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(errors) * 1.1,
                f"{rate:.3%}",
                ha="center", va="bottom", fontsize=11, fontweight="bold",
            )

        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.set_ylabel("Conversion Rate", fontsize=12)
        ax.set_title("A/B Test — Overall Conversion Rate with 95% CI", fontsize=14)
        ax.set_ylim(0, max(rates) * 1.35)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        fig.savefig(f"{save_dir}/ab_bar_comparison.png", dpi=150)
        plt.show()

    def plot_power_curve(
        self,
        save_dir: str = "outputs/figures",
        alpha: float = 0.05,
        p1: float | None = None,
    ) -> None:
        """Plot statistical power vs sample size for the observed effect."""
        p1 = p1 or self.base_conversion_a
        p2 = self.base_conversion_b
        z_alpha = norm.ppf(1 - alpha / 2)

        sample_sizes = np.arange(50, 5001, 50)
        powers = []
        for n in sample_sizes:
            p_bar = (p1 + p2) / 2
            se_null = np.sqrt(2 * p_bar * (1 - p_bar) / n)
            se_alt = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n)
            z_crit = z_alpha * se_null
            power_val = 1 - norm.cdf(z_crit / se_alt - (p2 - p1) / se_alt)
            powers.append(float(power_val))

        required_n = self.sample_size_required(p1=p1, p2=p2, alpha=alpha, power=0.80)

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(sample_sizes, powers, color="steelblue", linewidth=2.5)
        ax.axhline(0.80, color="gray", linestyle="--", label="80% power threshold")
        ax.axvline(required_n, color="tomato", linestyle="--",
                   label=f"Required n = {required_n:,} per group")
        ax.set_xlabel("Sample Size per Group", fontsize=12)
        ax.set_ylabel("Statistical Power", fontsize=12)
        ax.set_title(
            f"Power Curve (α={alpha}, p_A={p1:.3f}, p_B={p2:.3f})", fontsize=14
        )
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
        ax.set_ylim(0, 1.05)
        plt.tight_layout()
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(f"{save_dir}/power_curve.png", dpi=150)
        plt.show()
