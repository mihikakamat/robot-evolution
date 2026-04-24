#!/usr/bin/env python

import tyro
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from asi.unimal.render_unimal import draw_unimal
import pandas as pd


def render_generations(csv_path: Path, output_path: Path | None = None) -> Path:
    """
    Render first and last generation morphologies from a log CSV.

    Args:
        csv_path: Path to the log CSV file
        output_path: Optional output PDF path (defaults to csv_path with .pdf extension)

    Returns:
        Path to the generated PDF
    """
    if output_path is None:
        output_path = csv_path.with_suffix(".first_last_gen.pdf")

    df = pd.read_csv(csv_path)

    # Get first and last generation numbers
    first_gen = df["Generation"].min()
    last_gen = df["Generation"].max()

    print(f"First generation: {first_gen}")
    print(f"Last generation: {last_gen}")

    with PdfPages(output_path) as pdf:
        # Render first generation
        first_gen_df = df[df["Generation"] == first_gen]
        print(f"\nRendering first generation ({len(first_gen_df)} morphologies)...")
        render_generation_pages(first_gen_df, first_gen, pdf)

        # Render last generation
        last_gen_df = df[df["Generation"] == last_gen]
        print(f"\nRendering last generation ({len(last_gen_df)} morphologies)...")
        render_generation_pages(last_gen_df, last_gen, pdf)

    print(f"\nPDF saved to: {output_path}")
    return output_path


def render_generation_pages(gen_df: pd.DataFrame, gen_num: int, pdf: PdfPages):
    """
    Render all morphologies from a generation across multiple pages if needed.
    Each page has a 4x8 grid (32 morphologies per page).

    Args:
        gen_df: DataFrame containing morphologies for this generation
        gen_num: Generation number for the title
        pdf: PdfPages object to save figures to
    """
    morphologies_per_page = 32  # 4 columns x 8 rows
    num_morphologies = len(gen_df)
    num_pages = (num_morphologies + morphologies_per_page - 1) // morphologies_per_page

    for page_idx in range(num_pages):
        fig, axs = plt.subplots(8, 4, figsize=(4 * 3, 8 * 3))
        axs = axs.flatten()

        # Get morphologies for this page
        start_idx = page_idx * morphologies_per_page
        end_idx = min(start_idx + morphologies_per_page, num_morphologies)
        page_morphologies = gen_df.iloc[start_idx:end_idx]

        # Draw each morphology
        for i, (_, row) in enumerate(page_morphologies.iterrows()):
            draw_unimal(
                msg=f"{row['Unimal_Id']}, score: {row['Score']:.1f}",
                xml_path=Path(row["XML_Path"]),
                ax=axs[i]
            )
            # Force garbage collection to free memory
            import gc
            gc.collect()

        # Hide unused subplots
        for i in range(len(page_morphologies), morphologies_per_page):
            axs[i].axis('off')

        # Set title
        if num_pages > 1:
            fig.suptitle(f"Generation {gen_num} - Page {page_idx + 1}/{num_pages}", fontsize=16)
        else:
            fig.suptitle(f"Generation {gen_num}", fontsize=16)

        plt.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    output_path = tyro.cli(render_generations)
    print(f"Done! PDF saved to: {output_path}")
