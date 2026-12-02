"""
Network figure of docs/plans/BinningIndependent.tex -> docs/plans/figures/binning_network.{pdf,png}.

How one network reads a binned spectrum of any length (Sec. "One network for all binnings"):
  a  the two binnings of Figure 1 (same toy atmosphere, same noise draw),
  b  one token per bin, t_i = (log lambda_i, log dlambda_i/lambda_i, y_i, log sigma_i),
  c  the encoder: a list of any length in, a fixed number of numbers (the summary h) out; three ways to build it below:
     c1 sum over bins (Deep Sets, h = rho(sum_i phi(t_i))), c2 attention (Transformer, pooled by a learned query),
     c3 recurrent (GRU / LSTM, reads the bins in wavelength order),
  d  the summary h: D numbers for both binnings,
  e  the output q turns h into a posterior (Gaussian with full covariance, later a flow),
  f  the posterior q(theta | h); shown here is the exact posterior of Figure 1d, i.e. what the network is trained to return.
The token colours are the toy's numbers; h is the Deep Sets summary of an untrained random phi (illustration only).

No data are read. Run from the repo root (Carlito font from the exoplanets-jax env):
    ~/miniconda3/envs/exoplanets-jax/bin/python docs/plans/make_network_figure.py
"""

import numpy as np

from make_concept_figure import (BLUE, EDGES_COARSE, EDGES_FINE, GRAY, INK, LAM, ORANGE, OUT, PRIOR_MEAN, PRIOR_SD, TRUTH,
                                 binned, draw_bins, ellipse, posterior, setup, template)

D = 8                                   # code length shown (the real one is larger)
N_FREQ = 3                              # positional-encoding frequencies shown
CELL_W, CELL_H, CODE_W = 2.5, 1.12, 1.3  # table cells, in figure units (1 unit = 1/135 of the width)
ROW_Y = {"fine": 47.5, "coarse": 14.5}  # vertical centre of each row
HIGHLIGHT = {"fine": 4, "coarse": 1}    # the bin whose token is outlined


def tokens(t):
    """Token per bin: (log lambda, log dlambda/lambda, depth, log sigma)."""
    width = np.diff(t["edges"])
    return np.column_stack([np.log(t["centre"]), np.log(width / t["centre"]), t["y"], np.log(t["sigma"])])


def random_phi(seed=3):
    """An untrained phi: positional encoding of log lambda + the other three inputs -> tanh MLP -> D numbers."""
    rng = np.random.default_rng(seed)
    n_in = 2 * N_FREQ + 3
    w1, b1 = rng.normal(0, 1.0, (n_in, 16)), rng.normal(0, 0.3, 16)
    w2, b2 = rng.normal(0, 0.5, (16, D)), rng.normal(0, 0.2, D)
    lo, hi = np.log(LAM[0]), np.log(LAM[-1])

    def phi(tok, scale):
        u = (tok[:, 0] - lo) / (hi - lo)
        pe = np.concatenate([f(2 * np.pi * k * u)[:, None] for k in range(1, N_FREQ + 1) for f in (np.sin, np.cos)], axis=1)
        rest = (tok[:, 1:] - scale[0][1:]) / scale[1][1:]
        return np.tanh(np.concatenate([pe, rest], axis=1) @ w1 + b1) @ w2 + b2

    return phi


def cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("ink", ["#f5f7fb", "#9fb0cf", INK])


def table(ax, x0, yc, values, cell_w, edge, vmin, vmax, highlight=None):
    """Draw a table of coloured cells centred vertically at yc; return (top, bottom, right edge)."""
    from matplotlib.patches import Rectangle

    cm = cmap()
    n, m = values.shape
    top = yc + n * CELL_H / 2
    z = np.clip((values - vmin) / (vmax - vmin), 0, 1)
    for i in range(n):
        for j in range(m):
            ax.add_patch(Rectangle((x0 + j * cell_w, top - (i + 1) * CELL_H), cell_w, CELL_H, fc=cm(0.08 + 0.84 * z[i, j]),
                                   ec="white", lw=0.6, zorder=3))
    ax.add_patch(Rectangle((x0, top - n * CELL_H), m * cell_w, n * CELL_H, fc="none", ec=edge, lw=1.6, zorder=4))
    if highlight is not None:
        ax.add_patch(Rectangle((x0 - 0.25, top - (highlight + 1) * CELL_H - 0.05), m * cell_w + 0.5, CELL_H + 0.1, fc="none",
                               ec=edge, lw=2.2, zorder=5))
    return top, top - n * CELL_H, x0 + m * cell_w


def mlp_glyph(ax, cx, cy, w, h, layers):
    """A small drawing of a fully connected network."""
    xs = np.linspace(cx - w / 2, cx + w / 2, len(layers))
    pts = [np.column_stack([np.full(n, x), np.linspace(cy - h / 2 * n / max(layers), cy + h / 2 * n / max(layers), n)])
           for x, n in zip(xs, layers)]
    for a, b in zip(pts[:-1], pts[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], color="#b9c2d6", lw=0.5, zorder=3)
    for p in pts:
        ax.scatter(p[:, 0], p[:, 1], s=16, c="white", edgecolors=INK, linewidths=0.9, zorder=4)


def network_box(ax, x0, x1, y0, y1, lines, glyph=True, fontsize=12):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.2", fc="#f3f5fa", ec=INK,
                                lw=1.3, zorder=2))
    xc = 0.5 * (x0 + x1)
    ax.text(xc, 0.5 * (ROW_Y["fine"] + ROW_Y["coarse"]), lines, ha="center", va="center", fontsize=fontsize, color="#444444",
            linespacing=1.15, zorder=4)
    if glyph:
        for yc in ROW_Y.values():
            mlp_glyph(ax, xc, yc, 0.55 * (x1 - x0), 7.5, [4, 6, 6, 4])


def arrow(ax, p, q, color, lw=1.8, rad=0.0, ms=13):
    from matplotlib.patches import FancyArrowPatch

    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, zorder=6,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def small_box(ax, x, y, w, h, text, fc="white", fontsize=10.5, ec=INK):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.4", fc=fc, ec=ec, lw=1.0,
                                zorder=5))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=INK, zorder=6)


def token_cells(ax, xs, ys, vals, w=2.0, h=1.4):
    """Small token squares (one colour per token) at the given centres."""
    from matplotlib.patches import Rectangle

    cm = cmap()
    for x, y, v in zip(xs, ys, vals):
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=cm(0.15 + 0.7 * v), ec=INK, lw=0.8, zorder=5))


def h_bar(ax, x, yc, vals, w=1.6, cell=0.85):
    """The summary h as a vertical bar of D cells."""
    from matplotlib.patches import Rectangle

    cm = cmap()
    top = yc + len(vals) * cell / 2
    for i, v in enumerate(vals):
        ax.add_patch(Rectangle((x - w / 2, top - (i + 1) * cell), w, cell, fc=cm(0.08 + 0.84 * v), ec="white", lw=0.5, zorder=5))
    ax.add_patch(Rectangle((x - w / 2, top - len(vals) * cell), w, len(vals) * cell, fc="none", ec=INK, lw=1.0, zorder=6))


def variants(ax, y_top, h01):
    """Bottom strip: three ways to build the encoder."""
    from matplotlib.patches import Circle, FancyBboxPatch

    note = dict(fontsize=12, color="#444444", linespacing=1.15, ha="left", va="top")
    tok_v = np.array([0.2, 0.75, 0.45, 0.9, 0.3])
    panels = [(3.0, "c1", "sum over bins (Deep Sets)"), (52.0, "c2", "attention (Transformer)"), (101.0, "c3", "recurrent (GRU, LSTM)")]
    pw, ph = 46.0, 30.5
    for x0, tag, title in panels:
        ax.add_patch(FancyBboxPatch((x0, y_top - ph), pw, ph, boxstyle="round,pad=0,rounding_size=1.0", fc="#fafbfd", ec="#b9c2d6",
                                    lw=1.0, zorder=1))
        ax.text(x0 + 1.5, y_top - 1.2, rf"$\mathbf{{{tag}}}$  {title}", ha="left", va="top", fontsize=13.5, color=INK)
    ys = np.linspace(y_top - 6.5, y_top - 18.5, 5)
    ym = ys.mean()

    # c1: phi on each token, sum, rho
    x0 = panels[0][0]
    token_cells(ax, np.full(5, x0 + 4), ys, tok_v)
    for y in ys:
        arrow(ax, (x0 + 5.2, y), (x0 + 8.6, y), INK, lw=1.0, ms=8)
        small_box(ax, x0 + 10.5, y, 3.4, 1.7, r"$\phi$")
        ax.plot([x0 + 12.3, x0 + 21.2], [y, ym + 0.45 * (y - ym) / 6], color=INK, lw=0.9, zorder=4)
    ax.add_patch(Circle((x0 + 22.8, ym), 1.6, fc="white", ec=INK, lw=1.1, zorder=5))
    ax.text(x0 + 22.8, ym, "+", ha="center", va="center", fontsize=15, color=INK, zorder=6)
    arrow(ax, (x0 + 24.5, ym), (x0 + 27.4, ym), INK, lw=1.0, ms=8)
    small_box(ax, x0 + 29.5, ym, 3.6, 2.2, r"$\rho$", fontsize=12)
    arrow(ax, (x0 + 31.4, ym), (x0 + 34.6, ym), INK, lw=1.0, ms=8)
    h_bar(ax, x0 + 36.0, ym, h01)
    ax.text(x0 + 38.0, ym, r"$h$", ha="left", va="center", fontsize=13, color=INK)
    ax.text(x0 + 1.5, y_top - 21.5, "a code per bin, then the sum: information\nadds up like the log-likelihood; order-free;\n"
            "cost grows like " r"$n$" ".  The plan starts here.", **note)

    # c2: self-attention between tokens, then attention pooling with a learned query
    x0 = panels[1][0]
    xa, xb, xq = x0 + 4, x0 + 16, x0 + 28
    for ya in ys:
        for yb in ys:
            ax.plot([xa + 1.0, xb - 1.0], [ya, yb], color="#9fb0cf", lw=0.7, zorder=3)
    token_cells(ax, np.full(5, xa), ys, tok_v)
    token_cells(ax, np.full(5, xb), ys, np.clip(0.25 + 0.5 * tok_v[::-1], 0, 1))
    ax.text(0.5 * (xa + xb), ys[0] + 1.3, r"$\times L$ layers", ha="center", va="bottom", fontsize=11, color="#444444")
    for yb in ys:
        ax.plot([xb + 1.0, xq - 1.3], [yb, ym], color="#9fb0cf", lw=0.9, zorder=3)
    small_box(ax, xq, ym, 2.6, 2.2, "Q", fc="#e9f6ef", fontsize=11.5, ec=INK)
    ax.text(xq, ym + 1.6, "learned\nquery", ha="center", va="bottom", fontsize=10.5, color="#444444", linespacing=1.0)
    arrow(ax, (xq + 1.4, ym), (x0 + 34.6, ym), INK, lw=1.0, ms=8)
    h_bar(ax, x0 + 36.0, ym, h01)
    ax.text(x0 + 38.0, ym, r"$h$", ha="left", va="center", fontsize=13, color=INK)
    ax.text(x0 + 1.5, y_top - 21.5, "every bin looks at every other bin, then a learned\nquery collects them; sees shapes, overlaps,\n"
            "correlated noise; cost grows like " r"$n^2$" ".  Comparison.", **note)

    # c3: recurrent cells in wavelength order
    x0 = panels[2][0]
    xs = x0 + 4 + 6.2 * np.arange(5)
    yt, yc_ = y_top - 16.0, y_top - 9.0
    token_cells(ax, xs, np.full(5, yt), tok_v)
    for i, x in enumerate(xs):
        arrow(ax, (x, yt + 0.8), (x, yc_ - 1.1), INK, lw=1.0, ms=8)
        small_box(ax, x, yc_, 3.6, 2.0, "cell", fontsize=10)
        if i < 4:
            arrow(ax, (x + 1.85, yc_), (xs[i + 1] - 1.85, yc_), INK, lw=1.0, ms=8)
    arrow(ax, (xs[-1] + 1.85, yc_), (x0 + 34.6, ym), INK, lw=1.0, ms=8)
    h_bar(ax, x0 + 36.0, ym, h01)
    ax.text(x0 + 38.0, ym, r"$h$", ha="left", va="center", fontsize=13, color=INK)
    arrow(ax, (xs[0] - 1.0, yt - 2.0), (xs[-1] + 1.0, yt - 2.0), "#888888", lw=0.9, ms=8)
    ax.text(xs[2], yt - 2.4, r"wavelength order", ha="center", va="top", fontsize=10.5, color="#666666")
    ax.text(x0 + 1.5, y_top - 21.5, "reads the bins one by one, sorted by wavelength;\nthe last state is " r"$h$" "; not parallel, and must carry\n"
            "everything through 10" r"$^3$" " steps.  Not planned.", **note)


def main():
    plt = setup()
    from matplotlib.patches import ConnectionPatch, FancyBboxPatch, Polygon, Rectangle

    f = template()
    depth = TRUTH[0] + TRUTH[1] * f
    rng = np.random.default_rng(7)                                   # same draw as Figure 1
    spec = {"fine": binned(EDGES_FINE, f, rng), "coarse": binned(EDGES_COARSE, f, rng)}
    col = {"fine": BLUE, "coarse": ORANGE}
    tok = {k: tokens(t) for k, t in spec.items()}
    both = np.vstack(list(tok.values()))
    tmin, tmax = both.min(0), both.max(0)
    phi = random_phi()
    latent = {k: phi(v, (both.mean(0), both.std(0) + 1e-9)).sum(0) for k, v in tok.items()}
    h01 = {k: 0.5 + 0.5 * v / np.abs(v).max() for k, v in latent.items()}
    post = {k: posterior(t) for k, t in spec.items()}

    W, YLO, YHI = 150.0, -36.0, 68.0
    H = YHI - YLO
    fig = plt.figure(figsize=(13.0, 13.0 * H / W))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(YLO, YHI); ax.axis("off")
    note = dict(fontsize=13, color="#444444", linespacing=1.15, ha="center")

    def fig_box(x0, y0, x1, y1):
        return [x0 / W, (y0 - YLO) / H, (x1 - x0) / W, (y1 - y0) / H]

    xt = 33.5                       # tokens
    ENC = (48.0, 89.0)              # encoder box
    xh = 92.5                       # summary h
    HEAD = (97.0, 112.0)            # output q
    PX = (119.5, 141.5)             # posterior axes
    x_tok_end = xt + 4 * CELL_W
    H_W, H_CELL = 2.4, CELL_H

    heads = [(16.0, "a", "binned spectrum"), (xt + 2 * CELL_W, "b", "one token\nper bin"),
             (sum(ENC) / 2, "c", "encoder: any number of\ntokens in, fixed size out"), (xh - 0.3, "d", r"$h$"),
             (sum(HEAD) / 2, "e", "output " r"$q$"), (sum(PX) / 2 + 2, "f", "posterior")]
    for x, letter, text in heads:
        ax.text(x, 64.3, rf"$\mathbf{{{letter}}}$  {text}", ha="center", va="bottom", fontsize=15, color=INK, linespacing=1.05)

    # a: the two binned spectra (as in Figure 1b, c)
    ax_s = {}
    for key, (y0, y1) in {"fine": (37.0, 58.0), "coarse": (4.0, 25.0)}.items():
        a = fig.add_axes(fig_box(5.0, y0, 27.0, y1))
        draw_bins(a, spec[key], depth, col[key], 0.85)
        a.set_xlim(LAM[0], LAM[-1]); a.set_ylim(0.85, depth.max() * 1.08)
        a.set_yticks([1, 2, 3]); a.tick_params(labelsize=11.5)
        a.set_ylabel("depth", fontsize=12.5, labelpad=1)
        a.text(0.98, 0.97, f"{key}: {len(spec[key]['y'])} bins", transform=a.transAxes, ha="right", va="top", fontsize=13,
               color=col[key], fontweight="bold")
        i = HIGHLIGHT[key]
        lo, hi = spec[key]["edges"][i], spec[key]["edges"][i + 1]
        a.add_patch(Rectangle((lo, 0.86), hi - lo, depth.max() * 1.06 - 0.86, fc="none", ec=col[key], lw=1.4, ls=(0, (3, 2)), zorder=7))
        ax_s[key] = a
    ax_s["coarse"].set_xlabel("wavelength", fontsize=12.5, labelpad=1)
    ax_s["fine"].set_xticklabels([])

    # b: tokens
    tops = {}
    for key, yc in ROW_Y.items():
        top, bot, right = table(ax, xt, yc, tok[key], CELL_W, col[key], tmin, tmax, highlight=HIGHLIGHT[key])
        tops[key] = (top, bot)
        ax.text(xt + 2 * CELL_W, bot - 0.7, f"{len(tok[key])} tokens", va="top", fontsize=13, color=col[key], ha="center")
        for j, lab in enumerate([r"$\log\lambda$", r"$\log\Delta\lambda/\lambda$", r"$y$", r"$\log\sigma$"]):
            ax.text(xt + (j + 0.5) * CELL_W, top + 0.5, lab, ha="left", va="bottom", fontsize=11.5, color="#444444", rotation=55,
                    rotation_mode="anchor")
        i = HIGHLIGHT[key]
        hi = spec[key]["edges"][i + 1]
        fig.add_artist(ConnectionPatch((hi, depth.max() * 1.06), (xt - 0.3, top - (i + 0.5) * CELL_H), coordsA=ax_s[key].transData,
                                       coordsB=ax.transData, arrowstyle="-|>", mutation_scale=12, color=col[key], lw=1.3,
                                       connectionstyle="arc3,rad=-0.15", zorder=8))
    ax.text(xt + 2 * CELL_W, 28.5, "one token per bin:\nwhere, how wide,\nhow deep, how sure", va="center", **note)

    # c: the encoder as a funnel per row (any length in, D numbers out)
    ax.add_patch(FancyBboxPatch((ENC[0], 1.0), ENC[1] - ENC[0], 60.0, boxstyle="round,pad=0,rounding_size=1.2", fc="#f3f5fa", ec=INK,
                                lw=1.3, zorder=2))
    hh = D * H_CELL / 2
    fx0, fx1 = ENC[0] + 1.5, ENC[1] - 1.5
    for key, yc in ROW_Y.items():
        top, bot = tops[key]
        ax.add_patch(Polygon([(fx0, top), (fx1, yc + hh), (fx1, yc - hh), (fx0, bot)], closed=True, fc=col[key], alpha=0.14, ec="none",
                             zorder=3))
        ax.add_patch(Polygon([(fx0, top), (fx1, yc + hh), (fx1, yc - hh), (fx0, bot)], closed=True, fc="none", ec=col[key], lw=1.2,
                             alpha=0.8, zorder=3))
        arrow(ax, (x_tok_end + 0.5, yc), (fx0 - 0.2, yc), col[key])
        n = len(tok[key])
        ax.text(0.5 * (fx0 + fx1), yc, f"{n} tokens in,\n{D} numbers out", ha="center", va="center", fontsize=13, color=INK,
                linespacing=1.15, zorder=4)
    ax.text(sum(ENC) / 2, 0.5 * (ROW_Y["fine"] + ROW_Y["coarse"]) + 0.3,
            "same weights for every binning;\nthree ways to build it: c1 to c3 below", ha="center", va="center", fontsize=12.5,
            color="#444444", linespacing=1.15, zorder=4)

    # d: summary h (same size for both rows)
    for key, yc in ROW_Y.items():
        arrow(ax, (fx1 + 0.2, yc), (xh - H_W / 2 - 0.2, yc), col[key])
        table(ax, xh - H_W / 2, yc, h01[key][:, None], H_W, col[key], 0, 1)

    # e: output q
    network_box(ax, *HEAD, 1.0, 61.0, r"$q(\theta\,|\,h)$" ":\nGaussian with\nfull covariance\n(Stage 0a),\nlater a flow")
    for key, yc in ROW_Y.items():
        arrow(ax, (xh + H_W / 2 + 0.3, yc), (HEAD[0] - 0.2, yc), col[key])

    # f: posterior
    ap = fig.add_axes(fig_box(PX[0], 16.0, PX[1], 51.0))
    ellipse(ap, PRIOR_MEAN, np.diag(PRIOR_SD ** 2), 2, fc="none", ec=GRAY, lw=1.1, ls=(0, (4, 3)), zorder=1)
    for key in ("coarse", "fine"):
        mean, P = post[key]
        ellipse(ap, mean, P, 2, fc=col[key], ec="none", alpha=0.18, zorder=2)
        ellipse(ap, mean, P, 1, fc=col[key], ec="none", alpha=0.45, zorder=3)
        ellipse(ap, mean, P, 2, fc="none", ec=col[key], lw=1.5, zorder=4)
    ap.plot(*TRUTH, marker="*", ms=14, mfc="white", mec=INK, mew=1.4, zorder=6, ls="none")
    ap.set_xlim(0.2, 1.8); ap.set_ylim(0.0, 2.2)
    ap.set_xlabel(r"continuum level $r$", fontsize=12.5, labelpad=1)
    ap.set_ylabel(r"band strength $a$", fontsize=12.5, labelpad=2)
    ap.yaxis.tick_right(); ap.yaxis.set_label_position("right")
    ap.tick_params(labelsize=11.5)
    ap.grid(color="#e6e6e6", lw=0.7, zorder=0)
    ap.text(0.5, 1.03, "trained to match\nthe exact posterior", transform=ap.transAxes, va="bottom", **note)
    ap.text(0.03, 0.98, "dashed: prior", transform=ap.transAxes, ha="left", va="top", fontsize=11.5, color="#666666")
    for key, yc in ROW_Y.items():
        fig.add_artist(ConnectionPatch((HEAD[1] + 0.2, yc), (-0.02, 0.74 if key == "fine" else 0.26), coordsA=ax.transData,
                                       coordsB=ap.transAxes, arrowstyle="-|>", mutation_scale=13, color=col[key], lw=1.8,
                                       connectionstyle="arc3,rad=" + ("-0.2" if key == "fine" else "0.2"), zorder=8))
    ax.text(sum(PX) / 2 + 2, 6.0, "encoder and output are trained\ntogether, once, on many binnings;\nensemble: M copies",
            va="top", **note)

    # c1 to c3
    variants(ax, -2.5, h01["fine"])

    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"binning_network.{ext}", bbox_inches="tight", pad_inches=0.05)
    print("tokens per binning:", {k: len(v) for k, v in tok.items()}, "| summary size:", {k: v.shape for k, v in latent.items()})
    print("wrote", OUT / "binning_network.pdf")


if __name__ == "__main__":
    main()
