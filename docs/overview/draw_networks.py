"""Draw the network figures of notebooks/slice_016_overview.py (SVG) and count the weights of the built models.

Run from the repo root (CPU, seconds):
    JAX_PLATFORMS=cpu ~/miniconda3/envs/exoplanets-jax/bin/python docs/overview/draw_networks.py

Writes docs/overview/data/net_{cnn,pipeline,encoders}.svg and network_sizes.csv (tracked). Redrawn from slice 002 (CNN) and slice 013
(section 4), plus the GRU encoder of slice 012. Layer sizes and weight counts are read from the configs of the runs.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import equinox as eqx
import jax
import polars as pl

REPO = Path(__file__).resolve().parents[2]
MAIN = REPO if (REPO / "runs/2026_12_12_model_improvements/out_dec200_st_s0").exists() else REPO.parent / "Exoplanets_Marco"
OUT = REPO / "docs/overview/data"
sys.path.insert(0, str(REPO))
from source_jax.binning.model import DeepSetsGaussian, SetConfig  # noqa: E402
from source_jax.models.cnn import CNNConfig, CNNRegressor  # noqa: E402

BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#191919", "#9aa0a6"
count = lambda tree: int(sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(tree, eqx.is_inexact_array))))


class Figure:
    def __init__(self, name, width, height):
        self.name, self.width, self.height, self.parts = name, width, height, []

    def text(self, x, y, s, size=13, bold=False, color=INK, anchor="middle", italic=False):
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{"600" if bold else "400"}" fill="{color}" text-anchor="{anchor}"'
                          + (' font-style="italic"' if italic else "") + f">{s}</text>")

    def box(self, x, y, w, h, title, lines=(), kind="fixed", color=BLUE, size=12.5):
        """kind: data (solid outline), fixed (dashed: a formula, nothing learned), learned (filled)."""
        style = {"learned": f'fill="{color}" fill-opacity="0.13" stroke="{color}" stroke-width="1.8"', "data": f'fill="white" stroke="{INK}" stroke-width="1.5"',
                 "fixed": f'fill="white" stroke="{GREY}" stroke-width="1.5" stroke-dasharray="6 4"'}[kind]
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" {style}/>')
        top = y + h / 2 - 8.5 * len(lines) + 5
        self.text(x + w / 2, top, title, 13.5, True)
        for k, line in enumerate(lines):
            self.text(x + w / 2, top + 17 * (k + 1), line, size)
        return x + w

    def arrow(self, *points):
        path = "M" + " L".join(f"{x},{y}" for x, y in points)
        self.parts.append(f'<path d="{path}" fill="none" stroke="#555" stroke-width="1.5" marker-end="url(#{self.name}-tip)"/>')

    def legend(self, x, y, color=BLUE):
        self.parts.append(f'<rect x="{x}" y="{y}" width="24" height="14" rx="3" fill="{color}" fill-opacity="0.25" stroke="{color}"/>')
        self.text(x + 31, y + 12, "learned", anchor="start")
        self.parts.append(f'<rect x="{x + 105}" y="{y}" width="24" height="14" rx="3" fill="white" stroke="{GREY}" stroke-dasharray="5 3"/>')
        self.text(x + 136, y + 12, "fixed formula", anchor="start")

    def save(self):
        tip = (f'<defs><marker id="{self.name}-tip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
               '<path d="M0,0 L10,5 L0,10 z" fill="#555"/></marker></defs>')
        (OUT / f"net_{self.name}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" width="100%" style="max-width:{self.width}px;font-family:Helvetica,Arial,sans-serif">'
            f'<rect width="100%" height="100%" fill="white"/>{tip}{"".join(self.parts)}</svg>\n')


# ---------- sizes ----------
RUNS = MAIN / "runs"
cnn_cfg = CNNConfig.from_dict(json.loads((RUNS / "2026_11_24_nodropout/out/beta0_seed0/config_resolved.json").read_text())["model"])
cnn = eqx.nn.make_with_state(CNNRegressor)(cnn_cfg, key=jax.random.PRNGKey(0))[0]
cnn_parts = dict(conv=count(cnn.convs) + count(cnn.bns), dense=count(cnn.fc_encoder), heads=count(cnn.heads))


def build(run):
    cfg = SetConfig(**json.loads((RUNS / run / "meta.json").read_text())["set_config"])
    model = DeepSetsGaussian(cfg, key=jax.random.PRNGKey(0))
    return dict(cfg=cfg, encoder=count(model.phi if model.enc is None else model.enc), rho=count(model.rho), total=count(model))


NETS = {
    "Deep Sets (011)": build("2026_12_09_atmo_deepsets/out_dec200_g_s0"),
    "wider Deep Sets (012)": build("2026_12_12_model_improvements/out_ds2d_s0"),
    "GRU (012)": build("2026_12_12_model_improvements/out_gru_s0"),
    "Set Transformer (012, final)": build("2026_12_12_model_improvements/out_dec200_st_s0"),
    "bigger Set Transformer (012)": build("2026_12_12_model_improvements/out_stbig_s0"),
    "flat MLP, Ariel bins only (012)": build("2026_12_12_model_improvements/out_flatnorm_s0"),
}
pl.DataFrame([dict(network="CNN, 51 bins only (002–008)", encoder=cnn_parts["conv"] + cnn_parts["dense"], head=cnn_parts["heads"], total=count(cnn), members=10)]
             + [dict(network=k, encoder=v["encoder"], head=v["rho"], total=v["total"], members=5) for k, v in NETS.items()]).write_csv(OUT / "network_sizes.csv")
print(cnn_parts, {k: (v["encoder"], v["rho"], v["total"]) for k, v in NETS.items()})
millions = lambda n: f"{n / 1e6:.2f} M"

# ---------- the CNN of the error-bar slices ----------
f = Figure("cnn", 1100, 400)
f.box(8, 165, 92, 70, "spectrum", [f"{cnn_cfg.in_length} bins"], "data")
f.box(124, 160, 112, 80, "normalize", ["(x − mean) / sd", "per spectrum"])
f.arrow((100, 200), (122, 200))
length, x = cnn_cfg.in_length, 282
for i in range(cnn_cfg.num_blocks):
    length = (length + 1) // 2
    f.box(x, 50, 118, 84, f"conv block {i + 1}", [f"{cnn_cfg.base_channels * 2**i} channels", f"{length} positions"], "learned")
    if i < cnn_cfg.num_blocks - 1:
        f.arrow((x + 118, 92), (x + 140, 92))
    x += 142
f.arrow((x - 24, 92), (x - 2, 92))
f.box(x, 50, 104, 84, "pool", ["mean and max", "over positions", "→ 512"])
f.arrow((236, 188), (258, 188), (258, 92), (280, 92))
f.arrow((236, 212), (258, 212), (258, 320), (322, 320))
f.box(324, 285, 160, 70, "dense layer", [f"{cnn_cfg.in_length} → {cnn_cfg.fc_enc_hidden_dims[0]}"], "learned", ORANGE)
f.arrow((484, 320), (530, 320))
f.box(532, 285, 160, 70, "dense layer", [f"{cnn_cfg.fc_enc_hidden_dims[0]} → 512"], "learned", ORANGE)
f.parts.append(f'<circle cx="842" cy="200" r="15" fill="white" stroke="#555" stroke-width="1.5"/>')
f.text(842, 206, "+", 18)
f.arrow((x + 104, 92), (842, 92), (842, 183))
f.arrow((692, 320), (842, 320), (842, 217))
f.text(282, 38, f"convolutions: local shapes ({millions(cnn_parts['conv'])} weights)", anchor="start", color=BLUE, bold=True)
f.text(324, 273, f"dense: all bins at once ({millions(cnn_parts['dense'])} weights)", anchor="start", color="#c4501a", bold=True)
for i, name in enumerate(["T", "H₂O", "CO₂", "CH₄", "CO", "NH₃"]):
    y = 38 + 56 * i
    f.box(905, y, 100, 42, f"head {name}", [], "learned")
    f.parts.append(f'<path d="M857,200 C882,200 880,{y + 21} 903,{y + 21}" fill="none" stroke="#555" stroke-width="1.5" marker-end="url(#cnn-tip)"/>')
    f.arrow((1005, y + 21), (1030, y + 21))
    f.text(1036, y + 26, "μ, σ²", 14, anchor="start")
f.text(905, 25, f"6 heads ({millions(cnn_parts['heads'])})", anchor="start", color=BLUE, bold=True)
f.text(905, 386, "each 512 → " + " → ".join(map(str, cnn_cfg.feature_heads_dims)) + " → 2", 12, anchor="start")
f.legend(8, 376)
f.save()

# ---------- one network for any binning: the general structure ----------
final = NETS["Set Transformer (012, final)"]
c = final["cfg"]
f = Figure("pipeline", 1100, 200)
gap, y, h, x = 24, 30, 120, 6
boxes = [
    (112, "spectrum", ["n bins, any n,", "any order; per bin:", "edges, depth y,", "error bar σ"], "data", BLUE),
    (124, "normalize", ["c = mean depth", "s = size of features", "(y/c − 1) / s"], "fixed", BLUE),
    (136, "one token per bin", [f"{c.n_token} numbers:", "position, width,", "depth, error bar"], "fixed", BLUE),
    (146, "ENCODER", ["n tokens → 1 vector", "4 versions, see below", f"{final['encoder']:,} weights"], "learned", BLUE),
    (136, "MLP", [f"{c.rho_depth} layers × {c.rho_width}", f"{final['rho']:,}", "weights"], "learned", ORANGE),
    (136, "6-D Gaussian", ["6 means,", "covariance Σ = L Lᵀ", "(21 numbers)"], "fixed", BLUE),
    (142, "ensemble", ["5 networks, own", "random starts → mean,", "total covariance"], "fixed", BLUE),
]
for i, (w, title, lines, kind, color) in enumerate(boxes):
    if i:
        f.arrow((x + 2, y + h / 2), (x + gap - 2, y + h / 2))
        x += gap
    if title == "ENCODER":
        encoder_x = x
    if title == "MLP":
        f.arrow((6 + 112 + gap + 62, y + h + 2), (6 + 112 + gap + 62, y + h + 24), (x + w / 2, y + h + 24), (x + w / 2, y + h + 3))
        f.text((6 + 112 + gap + 62 + x + w / 2) / 2, y + h + 40, "c and s go around the encoder, so the absolute depth is not lost", 12.5, color="#555")
    x = f.box(x, y, w, h, title, lines, kind, color, 12)
f.legend(6, 6)
f.save()

# ---------- the encoders ----------
ds, gru, flat = NETS["Deep Sets (011)"], NETS["GRU (012)"], NETS["flat MLP, Ariel bins only (012)"]
rows = [
    ("Deep Sets", ds["encoder"], "bins never see each other", [
        ("small MLP, per bin", [f"{ds['cfg'].phi_depth} layers × {ds['cfg'].phi_width}", f"→ {ds['cfg'].code_dim} numbers"], "learned"),
        ("sum over the bins", ["then log compression"], "fixed")]),
    ("Recurrent (GRU)", gru["encoder"], "reads the bins one after the other", [
        ("embed, per bin", [f"linear {gru['cfg'].n_token} → {gru['cfg'].d_model}", "sorted by wavelength"], "learned"),
        ("two GRUs", ["one blue → red,", "one red → blue"], "learned"),
        ("last states + mean", [f"4 × {gru['cfg'].d_model} numbers"], "fixed")]),
    ("Set Transformer (final)", final["encoder"], "every bin looks at every other bin", [
        ("embed, per bin", [f"linear {c.n_token} → {c.d_model}"], "learned"),
        (f"{c.n_layers} × self-attention", [f"{c.n_heads} heads", "+ small MLP per bin"], "learned"),
        ("pool by attention", [f"{c.n_seeds} learned queries", f"→ {c.n_seeds} × {c.d_model} numbers"], "learned")]),
    ("Flat MLP (control)", flat["encoder"], "only for the 52 Ariel bins", [
        ("52 depths in a row", ["normalized, + c and s", "no λ, no σ"], "fixed"),
        ("MLP", [f"{flat['cfg'].phi_depth} layers × {flat['cfg'].rho_width}", f"→ {flat['cfg'].d_model} numbers"], "learned")]),
]
f = Figure("encoders", 1100, 30 + 100 * len(rows))
for i, (name, weights, note, steps) in enumerate(rows):
    y = 34 + 100 * i
    f.text(6, y + 26, name, 15, True, BLUE, "start")
    f.text(6, y + 46, f"{weights:,} weights", 13, anchor="start")
    f.text(6, y + 65, note, 13, color="#555", anchor="start", italic=True)
    x = 290
    for k, (title, lines, kind) in enumerate(steps):
        if k:
            f.arrow((x + 2, y + 41), (x + 38, y + 41))
            x += 40
        x = f.box(x, y, 190, 82, title, lines, kind)
    f.arrow((x + 2, y + 41), (x + 38, y + 41))
    f.text(x + 46, y + 46, "to the MLP", 13, anchor="start")
f.legend(6, 6)
f.save()
