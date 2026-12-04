"""Convert quant_engine.py (# %% cell markers) into quant_engine.ipynb for Colab."""
import re, sys, nbformat
from pathlib import Path

root = Path(__file__).resolve().parent.parent
src = (root / "quant_engine.py").read_text()
nb = nbformat.v4.new_notebook()
nb.metadata = {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"},
               "language_info": {"name": "python"}}
for chunk in re.split(r"^# %%", src, flags=re.M)[1:]:
    header, _, body = chunk.partition("\n")
    if "[markdown]" in header:
        md = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip().splitlines())
        nb.cells.append(nbformat.v4.new_markdown_cell(md))
    else:
        nb.cells.append(nbformat.v4.new_code_cell(body.strip("\n")))
nbformat.write(nb, root / "quant_engine.ipynb")
print(f"wrote {len(nb.cells)} cells")
