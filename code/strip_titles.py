"""Remove figure-level titles from the paper figures.

Springer submission guidelines: "Do not include titles or captions within your
illustrations."  Panel labels stay; only figure-level titles are neutralised.

Run:  python figures/strip_titles.py
"""
import io
import os

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(HERE, "make_print_figures.py")

src = io.open(TARGET, encoding="utf-8").read()

if "NOTITLE =" not in src:
    src = src.replace("import matplotlib", "NOTITLE = lambda *a, **k: None\nimport matplotlib", 1)

src = src.replace("fig.suptitle(", "NOTITLE(")
src = src.replace('ax.set_title("Seed variance: representation scores',
                  'NOTITLE("Seed variance: representation scores')

io.open(TARGET, "w", encoding="utf-8").write(src)
print("fig.suptitle left:", src.count("fig.suptitle("))
print("NOTITLE calls:", src.count("NOTITLE("))
