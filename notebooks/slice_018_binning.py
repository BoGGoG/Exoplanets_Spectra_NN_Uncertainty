import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    import os
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    os.environ.setdefault("JAX_PLATFORMS", "cpu")     # no GPU needed

    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT))
    from source_jax.binning.instruments import layout
    from source_jax.binning.layouts import log_edges, mixed_layout, random_layout
    from source_jax.platon_sim import generate, loader, store

    BLUE, ORANGE, AQUA, PALE = "#257de0", "#f47230", "#00b894", "#9dc8f7"
    INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID, "legend.frameon": False})
    bench = json.loads((ROOT / "runs/2026_12_21_nine_gas_loader/out/result.json").read_text())
    fresh = json.loads((ROOT / "runs/2026_12_21_nine_gas_loader/out/mixed.json").read_text())
    return (
        AQUA,
        BLUE,
        INK,
        MUTED,
        ORANGE,
        PALE,
        ROOT,
        bench,
        fresh,
        generate,
        layout,
        loader,
        log_edges,
        mixed_layout,
        mo,
        np,
        plt,
        random_layout,
        store,
    )


@app.cell
def _(bench, mo):
    _b = bench["random layouts, R 0.5-100|cpu"]["median"]
    mo.md(f"""
    # From stored spectra to training batches (slice 018, step 7)

    - We store **one fine, noise-free spectrum per planet** (R = 5,000, 0.2–29 µm). Bins and noise are drawn new for every training batch.
    - **Binning is not a bottleneck:** a batch of 512 spectra takes **{_b:.1f} ms** if the layouts are drawn beforehand, a training step 20 ms or more (section 3).
    - **New recipe for random binnings** (`mixed_layout`): the old one almost never gave a layout like NIRSpec, NIRISS or WFC3 (section 2).
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. How one spectrum is binned in training
    1. **Move the bin edges** to the nearest stored edge. The network gets the moved edges, so its input is correct.
    2. **Cumulative sum** of depth × cell width, once per spectrum.
    3. **Bin average** = (sum at the right edge − sum at the left edge) / bin width. Two look-ups per bin, however wide the bin is.
    4. **Add noise** for each bin.

    Below: a small piece of one pilot spectrum with five made-up bins.
    """)


@app.cell
def _(ROOT, generate, np, store):
    data, meta = generate.load(ROOT / "runs/2026_12_21_nine_gas_database/out/data", unpack=False)
    edges = np.array(meta["edges_um"])
    size = data["step"] * 65535 * 1e6                                    # ppm, largest minus smallest depth
    planet = int(np.argsort(size)[int(0.7 * len(size))])                 # a planet with clear features
    depth = store.unpack(*(data[_k][planet:planet + 1] for _k in ("depth", "offset", "step")))[0].astype(float) * 1e6
    names = [_p.replace("log_", "") for _p in meta["param_names"]]
    theta = data["theta"][planet]
    about = f"{theta[0]:.0f} K, {data['rp'][planet]:.2f} R_J, {data['mp'][planet]:.2f} M_J; most abundant: " + ", ".join(f"{names[_i]} {theta[_i]:.1f}" for _i in 1 + np.argsort(-theta[1:])[:3])
    return about, data, depth, edges, planet


@app.cell
def _(
    BLUE,
    INK,
    MUTED,
    ORANGE,
    about,
    data,
    depth,
    edges,
    loader,
    np,
    planet,
    plt,
):
    def _figure():
        first = int(np.searchsorted(edges, 4.20)); cells = slice(first, first + 30); e = edges[first:first + 31]; width = np.diff(e)
        wanted = e[0] + np.array([0.075, 0.21, 0.455, 0.58, 0.79, 0.955]) * (e[-1] - e[0])
        ia, ib = loader.snap(edges, wanted[:-1], wanted[1:]); a, b = edges[ia], edges[ib]
        average = loader.bin_cpu(data["depth"], data["offset"], data["step"], np.array([planet]), edges, ia[None], ib[None], np.array([len(ia)], np.int32))[0] * 1e6
        base = depth[cells].min(); cum = np.r_[0, np.cumsum((depth[cells] - base) * width)]; at = lambda i: cum[i - first]
        assert np.allclose(base + (at(ib) - at(ia)) / (b - a), average, atol=0.02)          # the drawing shows what the loader computes
        fig, ax = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True, layout="constrained", height_ratios=[1.2, 1, 1.2])
        for x in ax[:2]:
            x.vlines(np.r_[a, b[-1]], 0, 1, transform=x.get_xaxis_transform(), color=BLUE, lw=1.2, label="moved bin edges")
        ax[0].stairs(depth[cells], e, baseline=None, color=INK, lw=1.5, label="stored cells (R = 5,000)")
        ax[0].vlines(wanted, 0, 1, transform=ax[0].get_xaxis_transform(), color=ORANGE, lw=1.2, ls="--", label="wanted bin edges")
        ax[0].set_title("Step 1: move the wanted edges to the nearest stored edge", loc="left", fontsize=10); ax[0].set_ylabel("depth (ppm)")
        ax[1].plot(e, cum, color=MUTED, lw=1.5); ax[1].plot(np.r_[a, b[-1]], at(np.r_[ia, ib[-1]]), "o", ms=8, color=BLUE, mec="white")
        k = 1; right = b[k]
        ax[1].plot([a[k], right], [at(ia[k])] * 2, color=INK, lw=1); ax[1].annotate("", (right, at(ib[k])), (right, at(ia[k])), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.2))
        ax[1].text(right + 0.2 * width[0], (at(ia[k]) + at(ib[k])) / 2, f"this difference / bin width\n+ {base:.0f} ppm = average of bin 2", va="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=2), zorder=5)
        ax[1].set_title("Steps 2 and 3: cumulative sum, read only at the bin edges", loc="left", fontsize=10); ax[1].set_ylabel(f"sum of (depth − {base:.0f} ppm)\n× cell width")
        center = (a + b) / 2; sigma = np.sqrt(center / (b - a) / 100); noisy = average + sigma * np.random.default_rng(3).normal(size=len(a))
        ax[2].stairs(depth[cells], e, baseline=None, color="#c8c8c8", lw=1.2, label="stored cells")
        ax[2].hlines(average, a, b, color=BLUE, lw=3, label="bin average, noise-free")
        ax[2].errorbar(center, noisy, sigma, fmt="o", ms=7, color=ORANGE, mec="white", ecolor=ORANGE, label="with noise (1 ppm at R = 100)")
        for i, (c, v) in enumerate(zip(center, average)):
            ax[2].annotate(f"bin {i + 1}", (c, 0.02), xycoords=ax[2].get_xaxis_transform(), ha="center", fontsize=9, color=MUTED)
        ax[2].set_title("Step 4: bin averages, then noise", loc="left", fontsize=10); ax[2].set_ylabel("depth (ppm)"); ax[2].set_xlabel("wavelength (µm)")
        for x in (ax[0], ax[2]):
            x.legend(fontsize=9, loc="lower right", bbox_to_anchor=(1, 1), ncols=3, borderaxespad=0.1)
        fig.suptitle(f"Pilot planet {planet}: {about}", x=0.01, ha="left", fontsize=11)
        return fig

    _figure()


@app.cell
def _(mo):
    mo.md(r"""
    ### The same planet in four binnings
    - Every time a planet is used in training, it gets **another binning and other noise**.
    - Here 30 ppm noise for a bin of R = 100; narrower bins get more, wider bins less.
    """)


@app.cell
def _(
    ORANGE,
    data,
    depth,
    edges,
    layout,
    loader,
    mixed_layout,
    np,
    planet,
    plt,
):
    def _figure():
        rng = np.random.default_rng(5); mid = np.sqrt(edges[1:] * edges[:-1]); draws = [mixed_layout(rng, p_instrument=0.0) for _ in range(400)]
        wide = next(d for d in draws if 8 <= len(d[0]) <= 14 and d[0][0] < 0.3); fine = next(d for d in draws if 90 <= len(d[0]) <= 200)
        shown = {"Ariel": layout("ariel"), "NIRSpec PRISM": layout("nirspec_prism"), "random layout, few bins": wide, "random layout, many bins": fine}
        fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), sharex=True, sharey=True, layout="constrained")
        for ax, (name, (lo, hi)) in zip(axes.flat, shown.items()):
            ia, ib = loader.snap(edges, lo, hi); a, b = edges[ia], edges[ib]; c = (a + b) / 2; sigma = 30 * np.sqrt(c / (b - a) / 100)
            y = loader.bin_cpu(data["depth"], data["offset"], data["step"], np.array([planet]), edges, ia[None], ib[None], np.array([len(ia)], np.int32))[0] * 1e6
            ax.plot(mid, depth, color="#c8c8c8", lw=0.4, rasterized=True)
            ax.errorbar(c, y + sigma * rng.normal(size=len(c)), sigma, xerr=(b - a) / 2, fmt="o", ms=4, color=ORANGE, mec="white", mew=0.4, elinewidth=1)
            ax.set_title(f"{name}: {len(c)} bins", loc="left", fontsize=10); ax.set_xscale("log"); ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20], ["0.2", "0.5", "1", "2", "5", "10", "20"]); ax.minorticks_off(); ax.grid(axis="y"); ax.set_axisbelow(True)
        for ax in axes[1]:
            ax.set_xlabel("wavelength (µm)")
        for ax in axes[:, 0]:
            ax.set_ylabel("depth (ppm)")
        fig.suptitle("Grey: stored spectrum. Orange: bins with noise (horizontal bar = bin width)", x=0.01, ha="left", fontsize=11)
        return fig

    _figure()


@app.cell
def _(mo):
    mo.md(r"""
    ### Why move the edges in training?
    The usual way is to **split a cell** that lies across a bin edge, in proportion to the overlap (`spectres`, and our `store.rebin`).

    | | split the cell | move the edge |
    |---|---|---|
    | bin edges | exactly as asked | shifted by at most half a cell |
    | bin average | approximate: assumes a flat depth inside the cell | **exact for the shifted bin** |

    - In training **no particular edge is needed**: the layouts are random anyway, and the network gets the shifted edges.
    - **Wide bins (R ≤ 100):** hardly any difference, 50 or more cells per bin.
    - **Finest bins (G395H, ≈ 1.4 stored cells):** splitting stored cells shifts a parameter by more than half its uncertainty for 10 % of the planets (MIRI MRS 21 %), moving the edges for 0 % (estimate of step 2, 30 ppm noise).
    - **Price:** very narrow training bins are always whole cells wide (1 or 2, never 1.4). Whether this harms the network for real grating data is **not tested**.

    ### When the layout is given: exact edges
    Real data and our fixed test sets: the instrument sets the edges, so they must not be moved.

    1. Start from PLATON's **full resolution** (R = 20,000), four times narrower cells than the stored ones.
    2. **Split** the cells at the bin edges in proportion to the overlap.
    3. Average (`store.rebin`, the same cumulative sum, read between two cell edges).

    Below: real NIRSpec G395H edges and one planet of step 2 that is strongly affected (only 5 % are affected more).
    """)


@app.cell
def _(ROOT, layout, np, store):
    fine = np.load(ROOT / "runs/2026_12_21_nine_gas_resolution/out/full.npz")
    fine_lam, fine_depth = fine["lam"].astype(float), fine["depth"].astype(float) * 1e6
    fine_edges, cell_edges = store.coarse_edges(fine_lam, 1), store.coarse_edges(fine_lam, 4)
    g_lo, g_hi = layout("nirspec_g395h")
    exact_all = store.rebin(fine_edges, fine_depth, g_lo, g_hi)
    split_all = store.rebin(cell_edges, store.coarsen(fine_depth, 4), g_lo, g_hi)
    rms_all = np.sqrt(((split_all - exact_all) ** 2).mean(1))
    chosen = int(np.argsort(rms_all)[int(0.95 * len(rms_all))])
    return (
        chosen,
        exact_all,
        fine_depth,
        fine_edges,
        g_hi,
        g_lo,
        rms_all,
        split_all,
    )


@app.cell
def _(
    BLUE,
    INK,
    ORANGE,
    PALE,
    chosen,
    exact_all,
    fine_depth,
    fine_edges,
    g_hi,
    g_lo,
    np,
    plt,
    split_all,
):
    def _figure():
        y = fine_depth[chosen]; first = int(np.searchsorted(g_lo, 4.30)); use = np.arange(first, first + 8)
        cell = np.searchsorted(fine_edges, g_lo[use[1:]]) - 1; left = (g_lo[use[1:]] - fine_edges[cell]) / (fine_edges[cell + 1] - fine_edges[cell])
        k = int(np.argmin(np.abs(left - 0.35))); c, part, edge = cell[k], left[k], g_lo[use[1:]][k]            # an edge that cuts its cell clearly
        a, b = fine_edges[c], fine_edges[c + 1]; near = slice(c - 3, c + 4); floor = y[near].min() - 0.35 * np.ptp(y[near])
        fig, (top, low) = plt.subplots(2, 1, figsize=(11, 7.4), layout="constrained")
        top.stairs(y[near], fine_edges[c - 3:c + 5], baseline=floor, color=INK, lw=1.5)
        top.fill_between([a, edge], floor, y[c], color=PALE, lw=0); top.fill_between([edge, b], floor, y[c], color="#fbc9ad", lw=0); top.axvline(edge, color=BLUE, lw=2)
        top.set_ylim(floor, y[near].max() + 0.35 * np.ptp(y[near])); top.ticklabel_format(useOffset=False)
        for text, dx, side in ((f"{part:.0%} of this cell to the left bin", -8, "right"), (f"{1 - part:.0%} to the right bin", 8, "left")):
            top.annotate(text, (edge, y[near].max() + 0.2 * np.ptp(y[near])), xytext=(dx, 0), textcoords="offset points", ha=side, va="center", fontsize=10)
        top.set_title("One exact bin edge (blue) cuts a cell of the full resolution (R = 20,000)", loc="left", fontsize=10)
        inside = (fine_edges[1:] > g_lo[use[0]]) & (fine_edges[:-1] < g_hi[use[-1]]); i0, i1 = np.where(inside)[0][[0, -1]]
        low.vlines(np.r_[g_lo[use], g_hi[use[-1]]], 0, 1, transform=low.get_xaxis_transform(), color="#d0d0d0", lw=1)
        low.stairs(y[i0:i1 + 1], fine_edges[i0:i1 + 2], baseline=None, color="#9a9a9a", lw=1, label="full resolution")
        low.hlines(exact_all[chosen, use], g_lo[use], g_hi[use], color=BLUE, lw=4, label="exact edges, from R = 20,000 (what we do)")
        low.hlines(split_all[chosen, use], g_lo[use], g_hi[use], color=ORANGE, lw=2.5, ls=(0, (2, 1)), label="exact edges, from the stored R = 5,000")
        low.set_title("Eight G395H bins", loc="left", fontsize=10); low.legend(fontsize=9, loc="lower right", bbox_to_anchor=(1, 1), ncols=3, borderaxespad=0.1); low.ticklabel_format(useOffset=False)
        for ax in (top, low):
            ax.set_ylabel("depth (ppm)")
        low.set_xlabel("wavelength (µm)")
        # by hand: sum of overlap x depth, must agree with store.rebin
        i = use[2]; overlap = np.clip(np.minimum(fine_edges[1:], g_hi[i]) - np.maximum(fine_edges[:-1], g_lo[i]), 0, None)
        assert np.isclose((overlap * y).sum() / overlap.sum(), exact_all[chosen, i], rtol=1e-9)
        return fig

    _figure()


@app.cell
def _(chosen, mo, np, rms_all):
    mo.md(f"""
    - **Difference between the two** (blue against orange), rms over all 1,520 G395H bins: {rms_all[chosen]:.1f} ppm for this planet, {np.median(rms_all):.2f} ppm for the median of {len(rms_all)} planets.
    - So the stored R = 5,000 spectra are **not** used for exact narrow bins. The test sets get their own full-resolution spectra (10,000 spectra ≈ 2 GB).
    - Splitting is still an approximation at R = 20,000, but with cells four times narrower.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. How the binnings are drawn
    New recipe `mixed_layout`; the old `random_layout` stays for older runs.

    | step | what | old recipe | **new recipe** |
    |---|---|---|---|
    | 0 | real instrument | never | **25 %** of the layouts: one of 12, all its bins, R capped at 10–300 (Ariel: its 52 bins) |
    | 1 | wavelength range | 50 % everything; else a piece ≥ 1.5 µm, uniform in µm | 20 % everything (0.2–29 µm); else a piece with last / first wavelength ≥ 1.4, **uniform in log wavelength** |
    | 2 | resolution R | 0.5–100, uniform in log R | 0.5–**300**, uniform in log R |
    | 3 | move the edges | each by up to 30 % of a neighbouring bin | same |
    | 4 | merge neighbours | in half of the layouts; up to 30 % of the inner edges removed | same |
    | 5 | drop bins | in half of the layouts; up to 30 % of the bins | same |
    | 6 | one gap | in 30 % of the layouts; up to a third of the bins | same |

    - Steps 1–6 are for the layouts that are not a real instrument.
    - **25 %, 20 %, 1.4 and the cap from 10 are first choices, not tuned.** No network has been trained with them yet.
    """)


@app.cell
def _(log_edges, mixed_layout, np):
    LAM = (0.2, 29.0)

    def draw_in_steps(seed):
        """The random numbers of mixed_layout one by one (no real instrument), keeping the layout after every step; compared with the real function."""
        rng = np.random.default_rng(seed); out = []
        rng.random(); a, b = LAM                                 # first number: real instrument or not
        if rng.random() >= 0.2:
            full = np.log(LAM[1] / LAM[0]); span = rng.uniform(np.log(1.4), full)
            a = max(LAM[0], LAM[0] * float(np.exp(rng.uniform(0.0, full - span)))); b = min(a * float(np.exp(span)), LAM[1])
        rng.random(); R = float(np.exp(rng.uniform(*np.log((0.5, 300.0))))); e = log_edges(a, b, R); out += [(np.array([a]), np.array([b])), (e[:-1], e[1:])]
        inner = e[1:-1]; left, right = inner - e[:-2], e[2:] - inner
        e = np.r_[e[0], np.sort(inner + rng.uniform(-0.3, 0.3, inner.size) * np.where(rng.random(inner.size) < 0.5, left, right)), e[-1]]
        lo, hi = e[:-1], e[1:]; out.append((lo, hi))
        if rng.random() < 0.5:
            keep = rng.random(lo.size - 1) >= rng.uniform(0, 0.3); lo, hi = lo[np.r_[True, keep]], hi[np.r_[keep, True]]
        out.append((lo, hi))
        if rng.random() < 0.5:
            drop = rng.random(lo.size) < rng.uniform(0, 0.3); lo, hi = lo[~drop], hi[~drop]
        out.append((lo, hi))
        if lo.size > 2 and rng.random() < 0.3:
            g0 = rng.integers(lo.size); g1 = min(lo.size, g0 + 1 + rng.integers(max(1, lo.size // 3))); keep = np.ones(lo.size, bool); keep[g0:g1] = False; lo, hi = lo[keep], hi[keep]
        out.append((lo, hi))
        return R, out

    def good_example(R, s):
        count = [len(x[0]) for x in s]
        return 5 < R < 12 and s[0][0][0] > 0.4 and s[0][0][0] < 2 and s[0][1][0] < 27 and 15 < count[1] < 32 and count[3] < count[2] - 2 and count[4] < count[3] - 1 and count[5] < count[4] - 2

    example_seed = next(_s for _s in range(100000) if good_example(*draw_in_steps(_s)))
    example_R, example = draw_in_steps(example_seed)
    _real = mixed_layout(np.random.default_rng(example_seed), p_instrument=0.0)
    assert np.array_equal(_real[0], example[-1][0]) and np.array_equal(_real[1], example[-1][1])
    return LAM, example, example_R


@app.cell
def _(BLUE, INK, MUTED, PALE, example, example_R, np, plt):
    def draw_bins(ax, y, lo, hi, height=0.62):
        """Bins as blocks in two shades of blue, so that neighbours can be told apart."""
        ax.barh(np.full(len(lo), y), hi - lo, left=lo, height=height, color=[BLUE, PALE] * (len(lo) // 2) + [BLUE] * (len(lo) % 2), lw=0)

    def wavelength_axis(ax):
        ax.set_xscale("log"); ax.set_xlim(0.19, 31); ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20], ["0.2", "0.5", "1", "2", "5", "10", "20"]); ax.minorticks_off(); ax.set_xlabel("wavelength (µm)")

    def _figure():
        labels = ["1. wavelength range", f"2. equal bins, R = {example_R:.1f}", "3. edges moved", "4. neighbours merged", "5. bins dropped", "6. one gap = final layout"]
        fig, ax = plt.subplots(figsize=(11, 3.8), layout="constrained")
        for i, (lo, hi) in enumerate(example):
            draw_bins(ax, i, lo, hi); ax.text(32, i, f"{len(lo)} bin{'s' if len(lo) > 1 else ''}", va="center", fontsize=9, color=MUTED)
        ax.set_yticks(range(6), labels, color=INK); ax.invert_yaxis(); wavelength_axis(ax); ax.set_title("One random layout, step by step (neighbouring bins in two shades)", loc="left", fontsize=11)
        return fig

    _figure()
    return draw_bins, wavelength_axis


@app.cell
def _(MUTED, draw_bins, mixed_layout, np, plt, wavelength_axis):
    def _figure():
        rng = np.random.default_rng(0); fig, ax = plt.subplots(figsize=(11, 6.2), layout="constrained")
        for i in range(24):
            lo, hi = mixed_layout(rng); draw_bins(ax, i, lo, hi, 0.7); ax.text(32, i, f"{len(lo)}", va="center", fontsize=9, color=MUTED)
        ax.text(32, -1.1, "bins", va="center", fontsize=9, color=MUTED); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.invert_yaxis(); wavelength_axis(ax)
        ax.set_title("The first 24 layouts of the new recipe for one seed, not selected", loc="left", fontsize=11)
        return fig

    _figure()


@app.cell
def _(LAM, mixed_layout, np, random_layout):
    def _statistics(draw):
        rng = np.random.default_rng(1); many = [draw(rng) for _ in range(10000)]; count = np.array([len(x[0]) for x in many])
        first, last = np.array([(x[0][0], x[1][-1]) for x in many]).T
        return dict(first=first, last=last, below=np.mean(last <= 5.5), no_nir=np.mean([not (x[1] < 5.3).any() for x in many]), median=np.median(count),
                    p95=np.quantile(count, 0.95), most=count.max(), few=np.mean(count <= 3))

    recipes = {"old": _statistics(lambda rng: random_layout(rng, r_range=(0.5, 100.0), lam_range=LAM)), "new": _statistics(mixed_layout)}
    return (recipes,)


@app.cell
def _(mo, recipes):
    _o, _n = recipes["old"], recipes["new"]
    mo.md(f"""
    ### Does this fit the instruments?
    | 10,000 layouts each | old recipe | **new recipe** |
    |---|---|---|
    | end below 5.5 µm, as WFC3, NIRISS and NIRSpec do | {_o['below']:.0%} | **{_n['below']:.0%}** |
    | not a single whole bin below 5.3 µm | {_o['no_nir']:.0%} | **{_n['no_nir']:.0%}** |
    | at most 3 bins | {_o['few']:.0%} | {_n['few']:.0%} |
    | bins: median / 95 % / most | {_o['median']:.0f} / {_o['p95']:.0f} / {_o['most']} | {_n['median']:.0f} / {_n['p95']:.0f} / {_n['most']} |

    - **Price:** layouts with up to ≈ 1,500 bins, so more memory and time in the network.
    - **Still missing:** the NIRSpec gratings and MRS at their full R (up to 3,700), planned for later.
    """)


@app.cell
def _(BLUE, INK, ORANGE, layout, plt, recipes):
    def _figure():
        names = {"wfc3_g141": ("WFC3 G141", 8, -4), "niriss_soss_o1": ("NIRISS SOSS", 8, -4), "nirspec_prism": ("NIRSpec PRISM", -8, 7), "nirspec_g395h": ("NIRSpec G395H", 8, -4), "ariel": ("Ariel", -8, 7), "miri_lrs": ("MIRI LRS", 8, -4), "miri_mrs": ("MIRI MRS", 8, -14)}
        fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True, layout="constrained"); ticks = [0.2, 0.5, 1, 2, 5, 10, 20]
        for ax, key, title in zip(axes, ("old", "new"), ("Old recipe", "New recipe")):
            ax.axhspan(0.2, 5.5, color="#f0efec", lw=0, zorder=0); ax.text(0.95, 0.26, "layouts ending below 5.5 µm", fontsize=9, color=INK)
            ax.plot(recipes[key]["first"], recipes[key]["last"], ".", ms=3, color=BLUE, alpha=0.35, mew=0, rasterized=True)
            for name, (label, dx, dy) in names.items():
                lo, hi = layout(name); ax.plot(lo[0], hi[-1], "o", ms=10, color=ORANGE, mec="white", mew=1.5)
                ax.annotate(label, (lo[0], hi[-1]), xytext=(dx, dy), textcoords="offset points", fontsize=9, ha="left" if dx > 0 else "right", color=INK, bbox=dict(fc="white", ec="none", pad=1, alpha=0.8))
            ax.set(xscale="log", yscale="log", xlim=(0.19, 31), ylim=(0.2, 31), xlabel="first wavelength of the layout (µm)")
            ax.set_xticks(ticks, ticks); ax.set_yticks(ticks, ticks); ax.minorticks_off(); ax.grid(); ax.set_axisbelow(True); ax.set_title(title, loc="left", fontsize=11)
        axes[0].set_ylabel("last wavelength of the layout (µm)"); fig.suptitle("Blue: 10,000 layouts each. Orange: real instruments", x=0.01, ha="left", fontsize=11)
        return fig

    _figure()


@app.cell
def _(bench, fresh, mo):
    _b = bench["random layouts, R 0.5-100|cpu"]; _w = bench["wait|random layouts, R 0.5-100"]
    mo.md(f"""
    ## 3. Is it a bottleneck? Not if the layouts are drawn beforehand
    - Measured with 300,000 spectra (15 GB) in normal RAM; a batch = 512 random planets, each with a layout from 5,000 drawn beforehand (old recipe, R ≤ 100).
    - **{_b['median']:.1f} ms per batch**, 95 % of the batches below {_b['p95']:.1f} ms.
    - **Compared with our fastest network:** Deep Sets needs ≈ 22 ms per step (slice 011, one run alone), the Set Transformer ≈ 70–85 ms (slice 012).
    - **The next batch is made while the GPU trains on the present one.** So the GPU does not wait for binning at all, as long as a batch takes less time than a step.
    - Test with 40 ms per step: the trainer waited **{_w:.1f} ms** per step. The step was a pause here, not a real training.
    - **Drawing all layouts new for every batch is slow:** old recipe {fresh['old']['median']:.0f} ms, new recipe **{fresh['new']['median']:.0f} ms** per batch (CPU part only), of which
      the binning is {fresh['new']['parts'][2]:.1f} ms; the rest is drawing, padding and moving edges in Python. So draw many layouts once and reuse them, as in this test.
    """)


@app.cell
def _(INK, MUTED, ORANGE, PALE, bench, np, plt):
    def _figure():
        step, make = 22.0, bench["random layouts, R 0.5-100|cpu"]["median"]
        fig, ax = plt.subplots(figsize=(11, 2.7), layout="constrained")
        for i in range(4):
            ax.barh(0, step - 0.4, left=i * step, height=0.6, color=PALE); ax.text((i + 0.5) * step, 0, f"training on batch {i + 1}", ha="center", va="center", fontsize=9, color=INK)
            ax.barh(1, make, left=i * step, height=0.6, color=ORANGE); ax.text(i * step + make + 0.4, 1, f"batch {i + 2} ready after {make:.1f} ms", va="center", fontsize=9, color=INK)
        ax.set_yticks([0, 1], ["GPU: training", "CPU: next batch"], color=INK); ax.invert_yaxis(); ax.set_xlabel("time (ms)"); ax.set_xticks(np.arange(5) * step); ax.set_xlim(0, 4 * step)
        ax.set_title("Making the next batch takes a small part of a training step (drawn from the measured times, 22 ms per step)", loc="left", fontsize=11); ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False); ax.xaxis.label.set_color(MUTED)
        return fig

    _figure()


@app.cell
def _(mo):
    mo.md(r"""
    ### Where the time goes, and what happens with finer bins
    - **Binning itself (orange) stays at 1–2 ms**, however fine the bins are.
    - Only very fine layouts get slow, because large, mostly empty arrays are copied. Grouping layouts of similar length should help (not measured).
    - We have no network for so many bins yet; its steps would probably be longer than 22 ms too.
    """)


@app.cell
def _(AQUA, BLUE, INK, MUTED, ORANGE, bench, np, plt):
    def _figure():
        names = {"random layouts, R 0.5-100": "random, R 0.5–100\n(old recipe)", "G395H": "NIRSpec G395H", "MRS": "MIRI MRS", "random layouts, R 100-3000": "random, R 100–3,000"}
        fig, ax = plt.subplots(figsize=(11, 3.6), layout="constrained"); left = np.zeros(4)
        parts = np.array([bench[f"{n}|cpu"]["parts"] for n in names])
        for v, c, label in zip(parts.T, (BLUE, ORANGE, AQUA), ("choose planets and layouts", "bin the spectra", "send to the GPU, add noise")):
            ax.barh(range(4), v, left=left, height=0.55, color=c, edgecolor="white", lw=1, label=label); left += v
        for i, n in enumerate(names):
            ax.text(left[i] + 0.5, i, f"{left[i]:.1f} ms (arrays for {bench[f'{n}|cpu']['n_pad']:,} bins)", va="center", fontsize=9, color=INK)
        ax.axvline(22, color=MUTED, ls="--", lw=1.2); ax.text(22.4, -0.62, "one training step of our fastest network (22 ms)", fontsize=9, color=MUTED, va="center")
        ax.set_yticks(range(4), names.values(), color=INK); ax.set_ylim(3.5, -0.9); ax.set_xlim(0, 62); ax.grid(axis="x"); ax.set_axisbelow(True); ax.set_xlabel("time per batch of 512 spectra (ms)")
        ax.legend(fontsize=9, loc="center right", bbox_to_anchor=(1, 0.66))
        return fig

    _figure()


@app.cell
def _(bench, mo):
    def _table():
        names = {"random layouts, R 0.5-100": "random, R 0.5–100", "G395H": "NIRSpec G395H", "MRS": "MIRI MRS", "random layouts, R 100-3000": "random, R 100–3,000"}
        rows = [f"| {v} | **{bench[k + '|cpu']['median']:.1f}** | {bench[k + '|gpu']['median']:.1f} | {bench[k + '|cpu']['err_ppm']:.3f} | {bench[k + '|gpu']['err_ppm']:.3f} |" for k, v in names.items()]
        return mo.md("### Why on the CPU and not on the GPU?\n- **Faster:** the GPU way must first send the whole fine spectra.\n- **More exact:** 64-bit instead of 32-bit numbers.\n- The 15 GB do not have to fit on the GPU.\n\n"
                     "| layouts | CPU (ms) | GPU (ms) | largest error CPU (ppm) | largest error GPU (ppm) |\n|---|---|---|---|---|\n" + "\n".join(rows))

    _table()


@app.cell
def _(mo):
    mo.md(r"""
    ## Summary
    - **Speed:** no bottleneck if the layouts are drawn beforehand (3 ms with the old recipe, against 22 ms or more, and in the background).
    - **Not tested yet:** a real training with this loader. The full-size array was the pilot copied 30 times, and the noise a simple model.
    - **Training:** edges moved to stored edges. **Given layout** (real data, test sets): exact edges, cells split, from full resolution.
    - **Binnings:** the new recipe covers the near-infrared instruments, up to R = 300. Its shares are first choices; finer gratings come later.
    """)


if __name__ == "__main__":
    app.run()
