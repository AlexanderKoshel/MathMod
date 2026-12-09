"""Лабораторная 5, вариант 10. Решение СЛАУ методом Монте-Карло."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


A = np.array([[1.0, -0.5, 0.9], [0.1, 1.5, -0.1], [0.1, -0.8, 0.2]])
F = np.array([1.0, 3.0, -1.0])
SCALE = np.array([2.0, 1.0, 1.0])
LENGTHS = (0, 1, 2, 3, 4, 6, 8, 12, 16)
COUNTS = (100, 300, 1000, 3000, 10000, 20000)


def fixed_point():
    """Исключаем x₁ и x₂ в третьей строке и приводим систему к y = c + B y."""
    augmented = np.column_stack((A, F))
    third = augmented[2] - (A[2, 0] / A[0, 0]) * augmented[0]
    second = augmented[1] - (A[1, 0] / A[0, 0]) * augmented[0]
    third -= (third[1] / second[1]) * second
    third[:2] = 0.0
    augmented[2] = third

    coefficients = augmented[:, :3] * SCALE
    diagonal = np.diag(coefficients)
    matrix = np.eye(len(F)) - coefficients / diagonal[:, None]
    constant = augmented[:, -1] / diagonal
    return matrix, constant


def transitions(matrix):
    """Вероятности переходов пропорциональны модулям коэффициентов строки."""
    magnitudes = np.abs(matrix)
    masses = magnitudes.sum(axis=1)
    probabilities = np.divide(
        magnitudes, masses[:, None], out=np.zeros_like(matrix),
        where=masses[:, None] > 0,
    )
    absorbing = np.flatnonzero(masses == 0)
    probabilities[absorbing, absorbing] = 1.0
    weights = np.divide(matrix, probabilities, out=np.zeros_like(matrix),
                        where=probabilities > 0)
    cdf = probabilities.cumsum(axis=1)
    last = len(F) - 1 - np.argmax(probabilities[:, ::-1] > 0, axis=1)
    cdf[np.arange(len(F))[None, :] >= last[:, None]] = 1.0
    return probabilities, cdf, weights


def simulate(rng, cdf, weights, constant):
    """В каждой серии используем префиксы цепей для разных L и M."""
    estimates = np.empty((len(LENGTHS), len(COUNTS), len(F)))
    counts = np.asarray(COUNTS)
    for start in range(len(F)):
        states = np.full(COUNTS[-1], start, dtype=int)
        weight = np.ones(COUNTS[-1])
        total = np.full(COUNTS[-1], constant[start])
        length_index = 0
        for step in range(LENGTHS[-1] + 1):
            if step == LENGTHS[length_index]:
                estimates[length_index, :, start] = (
                    SCALE[start] * total.cumsum()[counts - 1] / counts
                )
                length_index += 1
            if step < LENGTHS[-1]:
                draws = rng.random(COUNTS[-1])
                following = np.sum(draws[:, None] >= cdf[states], axis=1)
                weight *= weights[states, following]
                total += weight * constant[following]
                states = following
    return estimates


def truncation_errors(matrix, constant, reference):
    """Точная ошибка для математического ожидания оценки при каждом L."""
    errors = []
    term = constant.copy()
    partial_sum = term.copy()
    for step in range(LENGTHS[-1] + 1):
        if step in LENGTHS:
            errors.append(np.linalg.norm(SCALE * partial_sum - reference))
        term = matrix @ term
        partial_sum += term
    return np.asarray(errors)


def save_plot(out, rmse, truncation):
    fig, (by_length, by_count) = plt.subplots(1, 2, figsize=(10, 4.1),
                                              layout="constrained")
    for count in (100, 1000, 20000):
        by_length.semilogy(LENGTHS, rmse[:, COUNTS.index(count)], "o-", label=f"M = {count}")
    visible = truncation >= 1e-5
    by_length.semilogy(np.asarray(LENGTHS)[visible], truncation[visible],
                       "k--", label="Ошибка усечения ≥ 10⁻⁵")
    for length in (2, 4, 16):
        by_count.loglog(COUNTS, rmse[LENGTHS.index(length)], "o-", label=f"L = {length}")
    by_length.set_xlabel("Длина цепи L (переходы)")
    by_count.set_xlabel("Число цепей M на координату")
    for axis in (by_length, by_count):
        axis.set_ylabel("RMSE решения по норме L₂")
        axis.grid(alpha=0.3, which="both")
        axis.legend()
    fig.savefig(out / "convergence.png", dpi=150)
    plt.close(fig)


def run(out, seed, repetitions):
    out.mkdir(parents=True, exist_ok=True)
    matrix, constant = fixed_point()
    probabilities, cdf, weights = transitions(matrix)
    reference = np.linalg.solve(A, F)
    truncation = truncation_errors(matrix, constant, reference)
    rng = np.random.default_rng(seed)
    trials = np.asarray([simulate(rng, cdf, weights, constant) for _ in range(repetitions)])
    rmse = np.sqrt(np.mean(np.sum((trials - reference) ** 2, axis=-1), axis=0))
    exemplar = trials[0, -1, -1]
    summary = {
        "seed": seed, "repetitions": repetitions, "lengths": LENGTHS, "counts": COUNTS,
        "A": A.tolist(), "f": F.tolist(), "scale": SCALE.tolist(),
        "B": matrix.tolist(), "c": constant.tolist(), "P": probabilities.tolist(),
        "B_infinity_norm": float(np.linalg.norm(matrix, ord=np.inf)),
        "reference": reference.tolist(), "estimate_first_run": exemplar.tolist(),
        "error_l2_first_run": float(np.linalg.norm(exemplar - reference)),
        "residual_l2_first_run": float(np.linalg.norm(A @ exemplar - F)),
        "rmse_final": float(rmse[-1, -1]),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out / "estimates.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["length", "chains_per_coordinate", "rmse_l2",
                         "truncation_error_l2", "first_x1", "first_x2", "first_x3"])
        for i, length in enumerate(LENGTHS):
            for j, count in enumerate(COUNTS):
                writer.writerow([length, count, rmse[i, j], truncation[i], *trials[0, i, j]])
    save_plot(out, rmse, truncation)
    print(f"Эталон: {reference}")
    print(f"Монте-Карло: {exemplar}, RMSE = {rmse[-1, -1]:.6g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--repetitions", type=int, default=24)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions должно быть положительным")
    run(args.out, args.seed, args.repetitions)


if __name__ == "__main__":
    main()
