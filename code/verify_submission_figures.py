"""Verify the submission figure set: PDF geometry/fonts/text, TIFF pixels/dpi,
and layout identity against the approved 400 dpi PNGs.

Read-only with respect to figures/*.png and MANUSCRIPT.md.
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "submission")
TMP = os.path.join(os.environ.get("TEMP", HERE), "fig_layout_check")

sys.path.insert(0, HERE)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import fitz  # PyMuPDF

import make_print_figures as mpf

W_IN = 6.85
NUM2PNG = {
    1: "fig_seed_variance.png",
    2: "fig_seed_variance_bars.png",
    3: "fig_training_budget.png",
    4: "fig_cka_heatmap.png",
    5: "fig_representation_vs_score_sigma.png",
    6: "fig_normalization_sigma.png",
    7: "fig_score_ordering_heatmap.png",
}

fanout = {
    1: mpf.fig_seed_variance,
    2: mpf.fig_seed_variance_bars,
    3: mpf.fig_training_budget,
    4: mpf.fig_cka_heatmap,
    5: mpf.fig_representation_vs_score_sigma,
    6: mpf.fig_normalization_sigma,
    7: mpf.fig_score_ordering_heatmap,
}

EXPECT_TEXT = {
    1: ["alpha", "AUROC", "SVHN", "CIFAR100", "Energy", "z-sum-kappa"],
    2: ["AUROC", "SVHN", "CIFAR100", "alpha=0.5", "alpha=0.1"],
    3: ["communication rounds", "(a) ID clean accuracy",
        "(d) seed spread (max - min)", "CIFAR-10 test accuracy", "20r"],
    4: ["Pooled 2k", "ID only", "OOD only", "linear CKA", "s1 fix21"],
    5: ["3-seed AUROC std", "fixed partition", "redrawn partition",
        "representation-based", "score-network / logits"],
    6: ["V0 raw", "V4 z+L2", "Mahalanobis class-min", "3-seed AUROC std", "deg"],
    7: ["pooled ID+OOD Spearman", "Energy", "MSP", "norm(s)", "z-sum-kappa"],
}


def png_sha():
    d = {}
    for f in sorted(os.listdir(HERE)):
        if f.endswith(".png"):
            with open(os.path.join(HERE, f), "rb") as fh:
                d[f] = hashlib.sha256(fh.read()).hexdigest()
    return d


def render_reference(num, path):
    """Render the same figure at 400 dpi to compare layout with the PNG."""
    def _save(fig, name):
        fig.savefig(path, dpi=400)
        plt.close(fig)
    mpf.save = _save
    fanout[num]()


def main():
    os.makedirs(TMP, exist_ok=True)
    before = png_sha()
    rows = []
    problems = []

    for n in range(1, 8):
        pdf = os.path.join(OUT, "Fig%d.pdf" % n)
        tif = os.path.join(OUT, "Fig%d.tiff" % n)
        src_png = os.path.join(HERE, NUM2PNG[n])

        # ---------- PDF ----------
        doc = fitz.open(pdf)
        page = doc[0]
        pw_in, ph_in = page.rect.width / 72.0, page.rect.height / 72.0
        fonts = page.get_fonts(full=True)
        font_info = []
        for f in fonts:
            xref, ext, ftype, basefont = f[0], f[1], f[2], f[3]
            name, etype, eext, content = doc.extract_font(xref)
            font_info.append((basefont, ftype, ext, len(content)))
            if ftype == "Type3":
                problems.append("Fig%d: Type-3 font %s" % (n, basefont))
            if not content:
                problems.append("Fig%d: font %s not embedded" % (n, basefont))
        text = page.get_text()
        missing = [t for t in EXPECT_TEXT[n] if t not in text]
        if missing:
            problems.append("Fig%d: text not selectable/extractable %r"
                            % (n, missing))
        nimg = len(page.get_images(full=True))
        doc.close()

        # ---------- TIFF ----------
        with Image.open(tif) as im:
            im.verify()
        im = Image.open(tif)
        comp = im.tag_v2.get(259)
        dpi = im.info.get("dpi", (0, 0))
        px = im.size
        mode = im.mode
        im.close()
        if mode != "RGB":
            problems.append("Fig%d: TIFF mode %s" % (n, mode))
        if not (abs(dpi[0] - 600) < 1 and abs(dpi[1] - 600) < 1):
            problems.append("Fig%d: TIFF dpi %r" % (n, dpi))
        if comp not in (5, 1):
            problems.append("Fig%d: TIFF compression %r" % (n, comp))
        for p in (pdf, tif):
            if os.path.getsize(p) == 0:
                problems.append("Fig%d: zero-size %s" % (n, p))

        # ---------- layout vs approved PNG ----------
        ref = os.path.join(TMP, "ref_%d.png" % n)
        render_reference(n, ref)
        a = np.asarray(Image.open(src_png).convert("RGB"), dtype=np.int16)
        b = np.asarray(Image.open(ref).convert("RGB"), dtype=np.int16)
        same_shape = a.shape == b.shape
        if same_shape:
            mad = float(np.abs(a - b).mean())
            frac_same = float((a == b).all(axis=2).mean())
        else:
            mad, frac_same = float("nan"), 0.0

        # content bounding box inside the page (clipping check in PDF space)
        pix = page_pix = None
        doc = fitz.open(pdf)
        pg = doc[0]
        # ink bbox: render mask of non-white pixels
        pm = pg.get_pixmap(dpi=72)
        arr = np.frombuffer(pm.samples, dtype=np.uint8).reshape(pm.h, pm.w, pm.n)
        ink = (arr[:, :, :3] < 250).any(axis=2)
        ys, xs = np.where(ink)
        margins = (xs.min(), ys.min(), pm.w - 1 - xs.max(), pm.h - 1 - ys.max())
        if min(margins) <= 0:
            problems.append("Fig%d: ink touches page edge, margins %r"
                            % (n, margins))
        doc.close()

        rows.append(dict(n=n, png=NUM2PNG[n], pdf=pdf, tif=tif,
                         pdf_bytes=os.path.getsize(pdf),
                         tif_bytes=os.path.getsize(tif),
                         page_in=(round(pw_in, 3), round(ph_in, 3)),
                         px=px, dpi=tuple(round(d, 1) for d in dpi),
                         mode=mode, comp=comp, fonts=font_info,
                         n_images=nimg, text_chars=len(text),
                         png_shape=(a.shape[1], a.shape[0]),
                         ref_shape=(b.shape[1], b.shape[0]),
                         same_shape=same_shape, mad=mad,
                         frac_same=frac_same, margins=margins))

    after = png_sha()
    unchanged = before == after

    print("=" * 100)
    for r in rows:
        print("Fig%d  %s" % (r["n"], r["png"]))
        print("   PDF  %8d B  page %.3f x %.3f in  (%.1f x %.1f cm)  "
              "images=%d  chars=%d"
              % (r["pdf_bytes"], r["page_in"][0], r["page_in"][1],
                 r["page_in"][0] * 2.54, r["page_in"][1] * 2.54,
                 r["n_images"], r["text_chars"]))
        for basefont, ftype, ext, clen in r["fonts"]:
            print("        font %-34s type=%-9s ext=%-4s embedded=%d B"
                  % (basefont, ftype, ext, clen))
        print("   TIFF %8d B  %dx%d px  %s  %.0f dpi  comp=%s"
              % (r["tif_bytes"], r["px"][0], r["px"][1], r["mode"],
                 r["dpi"][0], r["comp"]))
        print("   layout vs PNG: png %dx%d vs ref %dx%d  identical_shape=%s  "
              "mean|diff|=%.3f/255  identical_px=%.2f%%"
              % (r["png_shape"][0], r["png_shape"][1], r["ref_shape"][0],
                 r["ref_shape"][1], r["same_shape"], r["mad"],
                 r["frac_same"] * 100))
        print("   ink margins L/T/R/B px @72dpi: %r" % (r["margins"],))
    print("=" * 100)
    print("existing figures/*.png unchanged:", unchanged)
    if not unchanged:
        problems.append("figures/*.png hashes changed")
    print("PROBLEMS:", problems if problems else "none")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
