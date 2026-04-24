#!/usr/bin/env python

import tyro
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from asi.unimal.render_unimal import draw_unimal
import pandas as pd
from tqdm import tqdm
from itertools import islice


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


def generate_plot(csv_path: Path, /, draw: bool = False, interval: int = 1) -> str:
    suffix = f".{interval}_gen.pdf" if interval > 1 else ".pdf"
    pdf_path = csv_path.with_suffix(suffix)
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

    with PdfPages(pdf_path) as pdf:
        # generation vs score
        fig, ax = plt.subplots(dpi=300)
        sns.pointplot(df, x="Generation", y="Score", ax=ax)
        pdf.savefig()
        plt.close()
        if draw:
            # picture for each selected generation
            for gen in tqdm(selected_generations, desc="drawing unimals..."):
                fig, axs = plt.subplots(8, 4, figsize=(4 * 3, 8 * 3))
                axs = axs.flatten()
                subset = df[df["Generation"] == gen]
                for i, (_, row) in enumerate(islice(subset.iterrows(), 32)):
                    draw_unimal(msg=f"{row.loc['Unimal_Id']}, score: {row.loc['Score']:.1f}", xml_path=row.loc["XML_Path"], ax=axs[i])
                fig.suptitle(f"Generation {gen}")
                pdf.savefig()
                plt.close()

    return pdf_path


if __name__ == "__main__":
    pdf_path = tyro.cli(generate_plot)
    print(pdf_path)