#!/usr/bin/env python

import tyro
from pathlib import Path
import pandas as pd
import plotext as plt


def filter_outliers_per_generation(df, column='Score', threshold=1.5):
    """Filter outliers using IQR method within each generation."""
    def remove_outliers(group):
        Q1 = group[column].quantile(0.25)
        Q3 = group[column].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - threshold * IQR
        upper = Q3 + threshold * IQR
        return group[(group[column] >= lower) & (group[column] <= upper)]

    return df.groupby('Generation').apply(remove_outliers)[["Score", "Unimal_Id", "XML_Path"]].reset_index()


def generate_plot(csv_path: Path, /, interval: int = 1) -> None:
    df = pd.read_csv(csv_path)

    # Filter outliers per generation
    original_count = len(df)
    df = filter_outliers_per_generation(df)
    filtered_count = original_count - len(df)
    print(f"Filtered {filtered_count} outliers out of {original_count} rows ({filtered_count/original_count*100:.2f}%)")

    # Filter to every interval'th generation
    all_generations = sorted(df["Generation"].unique())
    selected_generations = all_generations[::interval]
    df = df[df["Generation"].isin(selected_generations)]

    # Compute mean and std per generation
    stats = df.groupby("Generation")["Score"].agg(["mean", "std"]).reset_index()
    gens = stats["Generation"].tolist()
    means = stats["mean"].tolist()
    stds = stats["std"].tolist()
    upper = [m + s for m, s in zip(means, stds)]
    lower = [m - s for m, s in zip(means, stds)]

    plt.clear_figure()
    plt.plot(gens, means, label="mean score", marker="braille")
    plt.plot(gens, upper, label="+1 std", marker="braille")
    plt.plot(gens, lower, label="-1 std", marker="braille")
    plt.xlabel("Generation")
    plt.ylabel("Score")
    plt.title("Evolution: Generation vs Score")
    plt.show()


if __name__ == "__main__":
    tyro.cli(generate_plot)
