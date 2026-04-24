#!/usr/bin/env python

import tyro
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from asi.unimal.render_unimal import draw_unimal
import pandas as pd
from tqdm import tqdm
from typing import Literal


def render_generations(
    csv_path: Path,
    output_path: Path | None = None,
    mode: Literal["interval", "first_last", "all"] = "interval",
    interval: int = 5,
    sample_size: int | None = None,
    seed: int | None = None,
    top_performers: bool = False
) -> Path:
    """
    Render morphologies from evolution log CSV.

    Args:
        csv_path: Path to the log CSV file
        output_path: Optional output PDF path (defaults to csv_path with mode-specific suffix)
        mode: Which generations to render:
              - "interval": Every Nth generation (controlled by interval parameter)
              - "first_last": Only first and last generations
              - "all": All generations
        interval: Interval between generations when mode="interval" (default: 5)
        sample_size: Number of morphologies to sample per generation.
                     If None, renders all morphologies.
        seed: Random seed for reproducible sampling. Only used if sample_size is set
              and top_performers is False.
        top_performers: If True, selects top N by score instead of random sampling.
                        Only used if sample_size is set.

    Returns:
        Path to the generated PDF
    """
    if output_path is None:
        suffix_map = {
            "interval": f".every_{interval}_gen.pdf",
            "first_last": ".first_last_gen.pdf",
            "all": ".all_gen.pdf"
        }
        output_path = csv_path.with_suffix(suffix_map[mode])

    df = pd.read_csv(csv_path)

    # Get first and last generation numbers
    first_gen = df["Generation"].min()
    last_gen = df["Generation"].max()

    print(f"First generation: {first_gen}")
    print(f"Last generation: {last_gen}")

    # Determine which generations to render based on mode
    if mode == "first_last":
        gen_to_render = [first_gen, last_gen]
    elif mode == "all":
        gen_to_render = sorted(df["Generation"].unique())
    elif mode == "interval":
        gen_to_render = list(range(first_gen, last_gen + 1, interval))
        if last_gen not in gen_to_render:
            gen_to_render.append(last_gen)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    print(f"Rendering {len(gen_to_render)} generations: {gen_to_render}")

    if sample_size is not None:
        mode_str = "top performers" if top_performers else f"random (seed={seed})"
        print(f"Sampling {sample_size} morphologies per generation ({mode_str})")

    with PdfPages(output_path) as pdf:
        for gen_num in tqdm(gen_to_render, desc="Rendering generations"):
            gen_df = df[df["Generation"] == gen_num]

            # Sample if requested
            if sample_size is not None and len(gen_df) > sample_size:
                if top_performers:
                    # Sort by score descending and take top N
                    gen_df = gen_df.nlargest(sample_size, 'Score')
                else:
                    # Random sample
                    gen_df = gen_df.sample(n=sample_size, random_state=seed)

            if len(gen_df) == 0:
                print(f"\nSkipping Generation {gen_num} (no data)")
                continue

            print(f"Rendering Generation {gen_num} ({len(gen_df)} morphologies)")
            render_generation_pages(gen_df, gen_num, pdf)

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
