"""Export the 7 paper figures for journal submission.

Re-renders the SAME plots as make_print_figures.py (same JSONs in ../results,
same labels, colours, axis ranges, same 6.85 in width) and writes:

  figures/submission/Fig<N>.pdf    vector text, TrueType (Type 42) embedded
  figures/submission/Fig<N>.tiff   600 dpi, RGB, LZW

The figures/*.png files used by the Word manuscript are NOT touched.

Run with the matplotlib-enabled interpreter:
  C:\\Users\\Windows\\miniconda3\\python.exe figures/make_submission_figures.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# TrueType (Type 42) font embedding: no Type-3 bitmaps in the PDF.
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["pdf.use14corefonts"] = False
matplotlib.rcParams["svg.fonttype"] = "none"

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "submission")
os.makedirs(OUT, exist_ok=True)

sys.path.insert(0, HERE)
import make_print_figures as mpf  # noqa: E402  (sets the print rcParams)

TIF_DPI = 600

# manuscript figure number -> source png produced by make_print_figures
FIG_FILES = {
    1: "fig_seed_variance.png",
    2: "fig_seed_variance_bars.png",
    3: "fig_training_budget.png",
    4: "fig_cka_heatmap.png",
    5: "fig_representation_vs_score_sigma.png",
    6: "fig_normalization_sigma.png",
    7: "fig_score_ordering_heatmap.png",
}
PNG2NUM = {v: k for k, v in FIG_FILES.items()}


def _rgb_tiff(path):
    """Flatten alpha onto white and rewrite as RGB with LZW, 600 dpi tags."""
    from PIL import Image

    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im, mask=im.split()[-1])
        im = bg
    else:
        im = im.convert("RGB")
    im.save(path, format="TIFF", compression="tiff_lzw", dpi=(TIF_DPI, TIF_DPI))
    return Image.open(path)


def save(fig, name):
    """Replacement for mpf.save: same figure, PDF + TIFF instead of PNG."""
    n = PNG2NUM[name]
    pdf = os.path.join(OUT, "Fig%d.pdf" % n)
    tif = os.path.join(OUT, "Fig%d.tiff" % n)

    # exact final size: figsize is already 6.85 in wide
    w_in, h_in = fig.get_size_inches()
    assert abs(w_in - mpf.W) < 1e-6, (name, w_in)

    fig.savefig(pdf, format="pdf", dpi=mpf.DPI,
                metadata={"Title": "Figure %d" % n,
                          "Subject": name,
                          "Creator": "matplotlib",
                          "Producer": "matplotlib pdf backend"})
    fig.savefig(tif, format="tiff", dpi=TIF_DPI)
    plt.close(fig)

    im = _rgb_tiff(tif)
    print("%-40s -> Fig%d.pdf (%d B), Fig%d.tiff %dx%d %s %.0f dpi %d B"
          % (name, n, os.path.getsize(pdf), n, im.size[0], im.size[1],
             im.mode, im.info.get("dpi", (0,))[0], os.path.getsize(tif)))


def main():
    mpf.save = save
    # same call order as make_print_figures.__main__
    mpf.fig_seed_variance()                      # Fig 1
    mpf.fig_seed_variance_bars()                 # Fig 2
    mpf.fig_training_budget()                    # Fig 3
    mpf.fig_cka_heatmap()                        # Fig 4
    mpf.fig_normalization_sigma()                # Fig 6 (rendered 5th)
    mpf.fig_score_ordering_heatmap()             # Fig 7
    mpf.fig_representation_vs_score_sigma()      # Fig 5 (rendered last)
    print("done: 7 PDFs + 7 TIFFs in", OUT)


if __name__ == "__main__":
    main()
