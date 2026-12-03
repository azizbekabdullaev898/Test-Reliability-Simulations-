# Test Reliability Simulation

A reproducible Monte Carlo simulation examining how the number of questions in a test affects score consistency and measurement error.

## Research question

How does test length affect the consistency of two independently generated parallel test forms, and how accurately does a single test score reflect a student's underlying probability of answering a question correctly?

## What the simulation does

The default experiment uses:

- 500 simulated students per repetition
- Test lengths of 5, 10, 20, 40, and 80 questions
- 100 Monte Carlo repetitions
- Student success probabilities sampled uniformly from 0.20 to 0.98
- A score-difference threshold of 0.15 (15 percentage points)
- Random seed 42 for reproducibility

For every repetition and test length, each student takes two independently simulated forms. Each question is modeled as a Bernoulli trial with that student's fixed success probability. The score is the proportion of questions answered correctly.

The experiment therefore generates 250,000 student-by-test-length observations and 500,000 form scores.

## Metrics

| Metric | Interpretation |
|---|---|
| Parallel-form correlation | Correlation between students' Form A and Form B scores |
| Mean absolute difference | Average absolute difference between the two form scores |
| Percentage above threshold | Percentage of students whose form-score difference exceeds 15 percentage points |
| Correlation with true ability | Association between Form A scores and the simulated success probabilities |
| RMSE | Root mean squared difference between Form A score and true probability |
| MAE | Mean absolute difference between Form A score and true probability |
| Mean error | Average signed difference between Form A score and true probability |

The CSV summary includes the mean, standard deviation, and 2.5th/97.5th percentiles of each metric across the 100 repetitions. These percentiles describe the distribution of repetition-level results; they are not confidence intervals for a real-world population parameter.

## Run it

Python 3.10 or newer is recommended.

```bash
python -m pip install -r requirements.txt
python main.py
```

The program creates an `outputs/` directory and writes:

- `summary_metrics.csv` — tidy summary: one row per test length and metric
- `repetition_metrics.csv` — one row per repetition and test length, with readable column names
- `results_readable.xlsx` — formatted Excel workbook with filters, frozen headers, and separate Summary / All repetitions sheets
- `reliability_vs_length.png`
- `parallel_form_comparison.png`

## Main findings from the included run

The following values are from the included run (seed 42):

| Questions | Parallel-form correlation | RMSE | MAE | Students above 15-point difference (%) |
|---:|---:|---:|---:|---:|
| 5 | 0.5673 | 0.1960 | 0.1562 | 68.60 |
| 10 | 0.7262 | 0.1385 | 0.1099 | 41.87 |
| 20 | 0.8413 | 0.0976 | 0.0768 | 29.58 |
| 40 | 0.9148 | 0.0689 | 0.0542 | 13.41 |
| 80 | 0.9551 | 0.0490 | 0.0384 | 3.66 |

The summary CSV is the authoritative source for all reported metrics.

The included outputs were generated with the default settings and seed. The summary CSV is the authoritative source for the exact numerical results. Broadly, longer tests are expected to reduce random score error and improve the stability of scores across parallel forms.

Do not interpret a higher parallel-form correlation as perfect score agreement. Correlation measures association/ranking, while agreement concerns how close the paired scores are.

## Model assumptions and limitations

This is an intentionally simplified measurement model, not a full Item Response Theory (IRT) calibration.

1. All items are assumed to have the same difficulty.
2. Items are independent conditional on a student's success probability.
3. Each student has one fixed success probability across all items and forms.
4. The two forms have identical item-generation properties.
5. The model does not include guessing behavior, omissions, speed, fatigue, learning, or item-position effects.
6. Student abilities are sampled from a uniform distribution; this is a modeling choice, not a claim about the distribution of real students' abilities.

The correlation between forms is not, by itself, a complete measure of reliability. A more advanced study could add item-specific difficulty and discrimination, estimate ability using an IRT model, and compare score agreement, rank-order consistency, and classification consistency.

## Repository structure

```text
test-reliability-simulation/
├── main.py
├── README.md
├── requirements.txt
├── .gitignore
└── outputs/
    ├── summary_metrics.csv
    ├── repetition_metrics.csv
    ├── reliability_vs_length.png
    └── parallel_form_comparison.png
```

## Reproducibility

The random number generator is initialized with seed `42` by default. Changing the seed produces a different simulated sample. The experiment is stochastic, so the exact outputs depend on the seed and configuration.

## License

This project is licensed under the MIT License.
