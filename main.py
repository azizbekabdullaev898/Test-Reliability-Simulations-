from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def validate_inputs(
    n_students: int,
    test_lengths: Sequence[int],
    n_repetitions: int,
    low: float,
    high: float,
    discrepancy_threshold: float,
) -> None:
    if n_students < 3:
        raise ValueError("n_students must be at least 3.")
    if n_repetitions < 2:
        raise ValueError("n_repetitions must be at least 2.")
    if len(test_lengths) == 0:
        raise ValueError("test_lengths must contain at least one test length.")
    if any(
        isinstance(length, bool) or not isinstance(length, (int, np.integer)) or length <= 0
        for length in test_lengths
    ):
        raise ValueError("Every test length must be a positive integer.")
    if len(set(test_lengths)) != len(test_lengths):
        raise ValueError("test_lengths must not contain duplicates.")
    if not (0.0 <= low < high <= 1.0):
        raise ValueError("Ability bounds must satisfy 0 <= low < high <= 1.")
    if not (0.0 <= discrepancy_threshold <= 1.0):
        raise ValueError("discrepancy_threshold must be between 0 and 1.")


def generate_student_abilities(
    n_students: int,
    rng: np.random.Generator,
    low: float = 0.20,
    high: float = 0.98,
) -> np.ndarray:
    return rng.uniform(low=low, high=high, size=n_students)


def simulate_test_pair(
    abilities: np.ndarray,
    n_questions: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    correct_a = rng.binomial(n=n_questions, p=abilities)
    correct_b = rng.binomial(n=n_questions, p=abilities)
    return correct_a / n_questions, correct_b / n_questions


def safe_correlation(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def calculate_metrics(
    abilities: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    discrepancy_threshold: float,
) -> dict[str, float]:
    score_difference = np.abs(score_a - score_b)
    errors = score_a - abilities
    absolute_errors = np.abs(errors)

    return {
        "parallel_forms_corr": safe_correlation(score_a, score_b),
        "mean_abs_diff": float(np.mean(score_difference)),
        "pct_large_diff": float(np.mean(score_difference > discrepancy_threshold) * 100),
        "corr_with_true_ability": safe_correlation(score_a, abilities),
        "rmse_vs_true_ability": float(np.sqrt(np.mean(errors**2))),
        "mae_vs_true_ability": float(np.mean(absolute_errors)),
        "mean_error": float(np.mean(errors)),
    }


def summarize_repetitions(
    repetition_results: pd.DataFrame,
    metric_names: Sequence[str],
) -> pd.DataFrame:
    rows = []

    for n_questions, group in repetition_results.groupby("questions", sort=True):
        row: dict[str, float | int] = {"questions": int(n_questions)}

        for metric in metric_names:
            values = group[metric].dropna()
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
            row[f"{metric}_p025"] = float(values.quantile(0.025))
            row[f"{metric}_p975"] = float(values.quantile(0.975))

        rows.append(row)

    return pd.DataFrame(rows)


def run_experiment(
    n_students: int = 500,
    test_lengths: Sequence[int] = (5, 10, 20, 40, 80),
    n_repetitions: int = 100,
    discrepancy_threshold: float = 0.15,
    low_ability: float = 0.20,
    high_ability: float = 0.98,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, pd.DataFrame]]:
    validate_inputs(
        n_students=n_students,
        test_lengths=test_lengths,
        n_repetitions=n_repetitions,
        low=low_ability,
        high=high_ability,
        discrepancy_threshold=discrepancy_threshold,
    )

    lengths = sorted(int(length) for length in test_lengths)
    rng = np.random.default_rng(seed)
    metric_names = (
        "parallel_forms_corr",
        "mean_abs_diff",
        "pct_large_diff",
        "corr_with_true_ability",
        "rmse_vs_true_ability",
        "mae_vs_true_ability",
        "mean_error",
    )

    repetition_rows: list[dict[str, float | int]] = []
    example_records: dict[int, pd.DataFrame] = {}

    for repetition in range(n_repetitions):
        abilities = generate_student_abilities(
            n_students=n_students,
            rng=rng,
            low=low_ability,
            high=high_ability,
        )

        for n_questions in lengths:
            score_a, score_b = simulate_test_pair(
                abilities=abilities,
                n_questions=n_questions,
                rng=rng,
            )
            metrics = calculate_metrics(
                abilities=abilities,
                score_a=score_a,
                score_b=score_b,
                discrepancy_threshold=discrepancy_threshold,
            )

            repetition_rows.append(
                {
                    "repetition": repetition + 1,
                    "questions": n_questions,
                    **metrics,
                }
            )

            if repetition == 0:
                example_records[n_questions] = pd.DataFrame(
                    {
                        "student_id": np.arange(1, n_students + 1),
                        "true_success_probability": abilities,
                        "score_a": score_a,
                        "score_b": score_b,
                        "mean_of_two_forms": 0.5 * (score_a + score_b),
                        "absolute_difference": np.abs(score_a - score_b),
                        "error_on_form_a": score_a - abilities,
                        "absolute_error_on_form_a": np.abs(score_a - abilities),
                    }
                )

    repetition_df = pd.DataFrame(repetition_rows)
    summary_df = summarize_repetitions(repetition_df, metric_names)

    return summary_df, repetition_df, example_records


def add_simulation_interval(
    ax: plt.Axes,
    x: np.ndarray,
    summary_df: pd.DataFrame,
    metric: str,
    label: str,
    marker: str = "o",
) -> None:
    means = summary_df[f"{metric}_mean"].to_numpy(dtype=float)
    lower = summary_df[f"{metric}_p025"].to_numpy(dtype=float)
    upper = summary_df[f"{metric}_p975"].to_numpy(dtype=float)

    ax.plot(x, means, marker=marker, linewidth=2, label=label)
    ax.fill_between(x, lower, upper, alpha=0.16)


def plot_results(
    summary_df: pd.DataFrame,
    student_records: dict[int, pd.DataFrame],
    output_dir: Path,
    discrepancy_threshold: float = 0.15,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    x = summary_df["questions"].to_numpy(dtype=int)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    add_simulation_interval(
        axes[0], x, summary_df, "parallel_forms_corr", "Parallel-form correlation"
    )
    add_simulation_interval(
        axes[0], x, summary_df, "corr_with_true_ability", "Correlation with true probability", "s"
    )
    axes[0].set_title("Reliability and ability association")
    axes[0].set_xlabel("Questions per test")
    axes[0].set_ylabel("Correlation")
    axes[0].set_ylim(0, 1.02)
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    add_simulation_interval(
        axes[1], x, summary_df, "rmse_vs_true_ability", "RMSE", "o"
    )
    axes[1].set_title("Single-form measurement error")
    axes[1].set_xlabel("Questions per test")
    axes[1].set_ylabel("RMSE in score proportion")
    axes[1].grid(alpha=0.3)

    add_simulation_interval(
        axes[2], x, summary_df, "pct_large_diff", "Students exceeding threshold", "o"
    )
    axes[2].set_title(
        f"Large differences between forms (>{discrepancy_threshold:.0%})"
    )
    axes[2].set_xlabel("Questions per test")
    axes[2].set_ylabel("Students (%)")
    axes[2].set_ylim(bottom=0)
    axes[2].grid(alpha=0.3)

    fig.suptitle("How test length affects score consistency and accuracy", fontsize=14)
    fig.text(
        0.5,
        0.015,
        "Shaded bands show the 2.5th to 97.5th percentiles across simulation repetitions.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(output_dir / "reliability_vs_length.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    lengths = sorted(student_records)
    short_test, long_test = lengths[0], lengths[-1]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)

    for ax, n_questions in zip(axes, (short_test, long_test)):
        data = student_records[n_questions]
        correlation = safe_correlation(
            data["score_a"].to_numpy(), data["score_b"].to_numpy()
        )
        ax.scatter(data["score_a"], data["score_b"], alpha=0.35, s=18)
        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="black",
            linewidth=1,
            label="Equal scores on both forms",
        )
        ax.set_title(f"{n_questions}-question forms (r = {correlation:.2f})")
        ax.set_xlabel("Form A score")
        ax.set_ylabel("Form B score")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left")

    fig.suptitle("Agreement between two independently simulated test forms", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "parallel_form_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def inspect_sample_students(
    student_records: dict[int, pd.DataFrame],
    sample_indices: Sequence[int] | None = None,
) -> None:
    lengths = sorted(student_records)
    short_test, long_test = lengths[0], lengths[-1]
    base = student_records[short_test].sort_values("true_success_probability")

    if sample_indices is None:
        positions = np.linspace(0, len(base) - 1, 5, dtype=int)
        sample_ids = base.iloc[positions]["student_id"].tolist()
    else:
        sample_ids = list(sample_indices)

    short_data = student_records[short_test].set_index("student_id").loc[sample_ids]
    long_data = student_records[long_test].set_index("student_id").loc[sample_ids]

    comparison = pd.DataFrame(
        {
            "true_probability": short_data["true_success_probability"].round(2),
            f"{short_test}q_form_a": short_data["score_a"].round(2),
            f"{short_test}q_form_b": short_data["score_b"].round(2),
            f"{long_test}q_form_a": long_data["score_a"].round(2),
            f"{long_test}q_form_b": long_data["score_b"].round(2),
        }
    )

    print("\\nExample students from the first simulation repetition")
    print(comparison.to_string())


def main() -> None:
    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_df, repetition_df, student_records = run_experiment(
        n_students=500,
        test_lengths=(5, 10, 20, 40, 80),
        n_repetitions=100,
        discrepancy_threshold=0.15,
        low_ability=0.20,
        high_ability=0.98,
        seed=42,
    )

    summary_df.to_csv(output_dir / "summary_metrics.csv", index=False)
    repetition_df.to_csv(output_dir / "repetition_metrics.csv", index=False)
    plot_results(
        summary_df=summary_df,
        student_records=student_records,
        output_dir=output_dir,
        discrepancy_threshold=0.15,
    )

    display_columns = [
        "questions",
        "parallel_forms_corr_mean",
        "parallel_forms_corr_sd",
        "rmse_vs_true_ability_mean",
        "rmse_vs_true_ability_sd",
        "pct_large_diff_mean",
        "pct_large_diff_sd",
        "mean_error_mean",
    ]

    print("\\nSummary across Monte Carlo repetitions")
    print(summary_df[display_columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    inspect_sample_students(student_records)
    print(f"\\nSaved results and figures to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
