"""Render the equations (matplotlib mathtext, Computer Modern) and crop the plot panels used by
build_slice_002_slides.js. Writes docs/slides/assets/*.png and assets/sizes.json (pixel sizes, 300 dpi).
Run: ~/miniconda3/envs/exoplanets-jax/bin/python docs/slides/render_assets.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).parent
OUT = HERE / "assets"
OUT.mkdir(exist_ok=True)
DPI = 300
INK = "#1A1A1A"

plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["cmr10"],
                     "axes.formatter.use_mathtext": True})

EQUATIONS = {
    "nll": r"$\mathcal{L}_i=\sum_{t=1}^{6}\left[\frac{(y_t-\mu_{i,t})^2}{2\sigma_{i,t}^2}+\frac{1}{2}\log\sigma_{i,t}^2\right]$",
    "ens_mean": r"$\bar{\mu}=\dfrac{1}{M}\sum_{i=1}^{M}\mu_i$",
    "ens_syst": r"$\sigma^2_{\mathrm{syst}}=\dfrac{1}{M}\sum_{i=1}^{M}\sigma_i^2$",
    "ens_stat": r"$\sigma^2_{\mathrm{stat}}=\mathrm{Var}_i\,\mu_i$",
    "ens_tot": r"$\sigma^2_{\mathrm{tot}}=\sigma^2_{\mathrm{syst}}+\sigma^2_{\mathrm{stat}}$",
    "loss": r"$\mathcal{L}=\sum_{i=1}^{M}\mathcal{L}_i\;+\;\frac{\beta}{N_{\mathrm{train}}}\sum_{i=1}^{M}\log\sum_{j=1}^{M}\exp\left(-\frac{\Vert f_i-\mathrm{sg}(f_j)\Vert^2}{h}\right)$",
    "bandwidth": r"$h=\mathrm{med}_{i<j}\,\Vert f_i-f_j\Vert^2\,/\,\log M$",
    "features": r"$f_i\in\left\{\,\mu_i,\;\;(\mu_i,\log\sigma_i^2),\;\;\log\mathcal{N}(y\,|\,\mu_i,\sigma_i^2)\,\right\}$",
    "var_a": r"$\mathrm{(a)}\quad\sigma^2_{\mathrm{tot}}=\overline{\sigma_i^2}+\mathrm{Var}_i\,\mu_i$",
    "var_ad": r"$\mathrm{(a{+}d)}\quad\sigma^2_{\mathrm{tot}}\;\to\;s_t\,\sigma^2_{\mathrm{tot}}$",
    "var_cd": r"$\mathrm{(c{+}d)}\quad\sigma^2_{\mathrm{tot}}=s_t\,(\sigma^2_{\mathrm{head}}+\sigma^2_{\mathrm{stat}})$",
    "pull": r"$t=\frac{\bar{\mu}-y}{\sigma_{\mathrm{tot}}}\;\sim\;\mathcal{N}(0,1)$",
    "ence": r"$\mathrm{ENCE}=\dfrac{1}{B}\sum_{b=1}^{B}\frac{|\,\sigma_b-\mathrm{RMSE}_b\,|}{\sigma_b}$",
}


def render(name, tex, fontsize=22):
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=fontsize, color=INK)
    fig.savefig(OUT / f"{name}.png", dpi=DPI, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


for name, tex in EQUATIONS.items():
    render(name, tex)

# plot panels from the notebook's summary figure (without their headings)
fig = Image.open(HERE.parent / "figures" / "slice_002_summary.png")
fig.crop((0, 136, 700, 940)).save(OUT / "panel_coverage.png")
fig.crop((1570, 136, 2386, 975)).save(OUT / "panel_repulsion.png")

sizes = {p.stem: Image.open(p).size for p in sorted(OUT.glob("*.png"))}
(OUT / "sizes.json").write_text(json.dumps(sizes, indent=1))
print(json.dumps(sizes))
