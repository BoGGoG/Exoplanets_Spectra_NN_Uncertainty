import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    ROOT = Path(__file__).resolve().parents[1]
    return ROOT, mo, np, plt


@app.cell
def _(mo):
    mo.md(r"""
    # Which planets and gases make the top pressure matter?

    - Follow-up to `slice_018_top_pressure.py`: ending the atmosphere at 1e-6 bar instead of 1e-9 bar changes the strong bands of some planets. **Which planets, which gases?**
    - **Decided (Marco, 2026-12-22): the database goes up to 1e-9 bar, with 143 layers** (as thick as 100 layers to 1e-6 bar).
    - **Difference** in Ariel bin $b$: $d_b = D_b(10^{-9}\,\text{bar}, 143\text{ layers}) - D_b(10^{-6}\,\text{bar}, 100\text{ layers})$, $D_b$ = transit depth (equally thick layers, so only the top differs).
    - Each gas $g$ left out once ($\log X_g = -30$), giving $d_b^{(-g)}$. **Part of gas $g$** in bin $b$: $d_b - d_b^{(-g)}$.
    - **Share of gas $g$** in a planet: $s_g = 1 - \sum_b \big(d_b^{(-g)}/\sigma_b\big)^2 \big/ \sum_b \big(d_b/\sigma_b\big)^2$, the part of the noise-weighted difference that disappears without $g$. Shares need not add up to 100 % (bands overlap).
    - Same 150 random planets as the top-pressure notebook (147 accepted by PLATON): uniform in $T$ 300–3000 K, $R_p$ 0.1–2 $R_J$, $M_p$ 0.01–5 $M_J$, $R_\star$ 0.5–2 $R_\odot$, $\log X$ −9 to −3 for all nine gases.
      Assumed noise $\sigma_b = 30\,\text{ppm}\,\sqrt{R_b/100}$, $R_b$ = resolution of bin $b$ (our choice, not Ariel's).
    - Computed by `runs/2026_12_21_nine_gas_layers/gases.py` (GPU, < 1 min) → `out/gases.npz`.
    """)


@app.cell
def _(ROOT, np, plt):
    INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID, "legend.frameon": False})

    run = np.load(ROOT / "runs/2026_12_21_nine_gas_layers/out/gases.npz")
    GASES = [str(g) for g in run["gases"]]
    COLOR = dict(zip(GASES, ["#257de0", "#f47230", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#bcbd22", "#17becf", "#d62728"]))
    d, without, sigma, ok = run["d"], run["without"], run["s"], run["ok"]
    T, rp, mp, rs, logx = run["T"], run["rp"], run["mp"], run["rs"], run["logx"]
    center = (run["lo"] + run["hi"]) / 2
    TICKS = [0.5, 1, 2, 3, 4, 5, 7]

    part = d[None] - without                                    # gas, planet, bin (ppm)
    share = 1 - ((without / sigma) ** 2).sum(2) / ((d / sigma) ** 2).sum(1)      # gas, planet
    worst = np.abs(d / sigma).max(1)                             # largest difference in any bin, in sigma
    hit = ok & (worst > 1)
    main = np.array([GASES[g] for g in share.argmax(0)])         # gas with the largest share
    # scale height at 10 bar: k T / (mu m_u g), mu = 2.3, g = 24.79 m/s^2 x M_p / R_p^2 (Jupiter units)
    height = 1.380649e-23 * T / (2.3 * 1.66054e-27 * 24.79 * mp / rp**2) / 1e3     # km

    def planet_text(i, per_line=5):
        gases = [f"{g} {x:.2f}" for g, x in zip(GASES, logx[i])]
        lines = [f"T = {T[i]:.0f} K, R_p = {rp[i]:.3f} R_J, M_p = {mp[i]:.3f} M_J, R_s = {rs[i]:.3f} R_sun, scale height {height[i]:.0f} km"]
        return "\n".join(lines + ["log X: " + ", ".join(gases[k:k + per_line]) for k in range(0, 9, per_line)])

    SHARED = ("All planets: atmosphere from 10 bar to the top, 100 layers to 1e-6 bar, 143 to 1e-9 bar (equally thick layers). Ariel bins.\n"
              "Isothermal, R_p at 10 bar, rest H2 and He (He / H2 = 0.17), no clouds or haze; PLATON 7. Assumed noise 30 ppm at R = 100 (our choice).")
    return (
        COLOR,
        GASES,
        INK,
        MUTED,
        SHARED,
        T,
        TICKS,
        center,
        d,
        height,
        hit,
        logx,
        main,
        ok,
        part,
        planet_text,
        rp,
        rs,
        share,
        sigma,
        worst,
    )


@app.cell
def _(d, height, hit, mo, np, ok, worst):
    _big = ok & (height > 500)
    _small = ok & (height < 200)
    mo.md(rf"""
    ## 1. Which planets: the puffy ones
    - **Puffy** = an extended atmosphere, i.e. a large scale height H (hot and low gravity: light for its size). The upper layers reach far out,
      so the thin gas above 1e-6 bar covers a larger area of the star.
    - **{hit.sum()} of {ok.sum()} planets** differ by more than 1σ in at least one Ariel bin.
    - **The scale height decides how much** (correlation of log worst difference and log scale height: {np.corrcoef(np.log(worst[ok]), np.log(height[ok]))[0, 1]:.2f}).
      Scale height > 500 km: **{hit[_big].sum()} of {_big.sum()}** affected; < 200 km: {hit[_small].sum()} of {_small.sum()}.
    - The puffiest planets differ enormously: up to **{np.abs(d[ok]).max():,.0f} ppm** ({worst[ok].max():,.0f}σ). They stay in the prior for now (Marco, 2026-12-22).
    - **One point = one planet.**
    - **x: how puffy the planet is.** Its scale height $H = \dfrac{{k_B T}}{{\mu\, m_u\, g}}$: the height over which the pressure drops by a factor $e$ ($\mu = 2.3$, $g$ at 10 bar from $M_p$ and $R_p$).
      Jupiter: ≈ 25 km.
    - **y: how much the top pressure changes its spectrum:** $\max_b |d_b| / \sigma_b$ over the 52 Ariel bins, with $d_b$ and $\sigma_b$ as defined at the top.
      y = 10 means: in one bin the two spectra differ by ten times the noise. Dashed line: 1σ.
    - **Color:** the gas with the largest share, i.e. the gas whose removal makes most of the difference disappear (gray: planets below 1σ).
    """)


@app.cell
def _(COLOR, GASES, INK, MUTED, SHARED, height, hit, main, ok, plt, worst):
    def _figure():
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        ax.axhline(1, color=MUTED, lw=1, ls="--")
        quiet = ok & ~hit
        ax.plot(height[quiet], worst[quiet], "o", ms=5, color="#c8c8c8", mec="white", mew=0.4, label="below 1σ")
        for g in GASES:
            m = hit & (main == g)
            if m.any():
                ax.plot(height[m], worst[m], "o", ms=6, color=COLOR[g], mec="white", mew=0.4, label=f"{g} ({m.sum()})")
        ax.text(0.6, 1.25, "difference = assumed noise (1σ)", color=MUTED, fontsize=8)
        ax.set(xscale="log", yscale="log", xlabel="scale height H of the planet (km)   →  puffier",
               ylabel="largest |depth(1e-9 bar) − depth(1e-6 bar)|\nover the Ariel bins, in units of the noise σ",
               title="Effect of the top pressure on each planet's spectrum, against how puffy the planet is")
        ax.title.set_fontsize(10)
        ax.grid(True)
        ax.legend(fontsize=9, loc="lower right", ncol=2, title="gas with the largest share (number of planets)", title_fontsize=9)
        fig.supxlabel(SHARED, fontsize=8, color=INK)
        return fig

    _figure()


@app.cell
def _(mo):
    mo.md(r"""
    ### What "puffy" looks like, and why the thin gas matters there
    - **Pressure falls by a factor $e$ every scale height $H$:** $p(z) = p_0\, e^{-z/H}$. From 10 bar to 1e-6 bar: $z = H \ln 10^7 \approx 16\,H$. From 1e-6 to 1e-9 bar: $H \ln 10^3 \approx 6.9\,H$ more.
    - So **the gas the 1e-6 bar model leaves out is a shell $6.9\,H$ thick.** For a typical planet a few hundred km (nothing, next to a radius of 50,000 km), for the puffiest ~25,000 km.
    - Below: three of the planets **to scale** (gray: the planet below 10 bar; blue: atmosphere to 1e-6 bar; orange: the shell up to 1e-9 bar).
      Constant g assumed for the drawing; g falls outward, so the real shells are even thicker.
    """)


@app.cell
def _(INK, d, height, np, ok, plt, rp, rs, worst):
    def _figure():
        R_J, R_SUN = 71492.0, 695700.0                    # km
        z6, z9 = np.log(1e7), np.log(1e10)                # height of 1e-6 and 1e-9 bar above 10 bar, in scale heights
        order = np.where(ok)[0][np.argsort(worst[ok])]
        cases = [(order[int(0.5 * (len(order) - 1))], "typical (50 % of the list)"), (order[int(0.95 * (len(order) - 1))], "95 % of the list"),
                 (int(np.argmax(np.where(ok, height, 0))), "the puffiest")]
        fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), layout="constrained")
        for ax, (i, name) in zip(axes, cases):
            R, H = rp[i] * R_J / 1e3, height[i] / 1e3            # 1000 km
            ax.add_patch(plt.Circle((0, 0), R + z9 * H, color="#f47230", lw=0))
            ax.add_patch(plt.Circle((0, 0), R + z6 * H, color="#9dc8f7", lw=0))
            ax.add_patch(plt.Circle((0, 0), R, color="#bdbdbd", lw=0))
            lim = 1.05 * (R + z9 * H)
            ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", xlabel="1000 km")
            ring = ((R + z9 * H) ** 2 - (R + z6 * H) ** 2) / (rs[i] * R_SUN / 1e3) ** 2 * 1e6
            ax.set_title(f"{name}: planet {i}\nH = {height[i]:,.0f} km, shell 1e-6 to 1e-9 bar: {(z9 - z6) * height[i]:,.0f} km\n"
                         f"this ring covers {ring:,.0f} ppm of the star\nlargest difference d: {np.abs(d[i]).max():,.0f} ppm", loc="left", fontsize=9)
        axes[0].set_ylabel("1000 km")
        fig.supxlabel("To scale. Gray: planet below 10 bar (R_p). Blue: atmosphere 10 to 1e-6 bar. Orange: shell 1e-6 to 1e-9 bar, missing in the 1e-6 bar model.\n"
                      "Ring area / star area = the largest extra transit depth the shell could give (if fully opaque); d stays below it because the shell is opaque only in strong lines.",
                      fontsize=8, color=INK)
        return fig

    _figure()


@app.cell
def _(mo):
    mo.md(r"""
    - **Why such thin gas still blocks light:** starlight crosses the limb sideways, on a long path through the shell, $\approx \sqrt{2\pi R H}$
      (≈ 4,300 km for the typical planet, ≈ 50,000 km for the puffiest). Along this path, gas above 1e-6 bar can still be opaque in the **strongest lines** of an abundant gas (checked for the three examples of section 4: optical depth along the ray up to 17 at 1e-6 bar; `runs/2026_12_21_nine_gas_layers/Readme.md`).
    - In the continuum and in weak lines the shell stays transparent: this is why only the strong bands change (section 3).
    - Schematic below (not to scale).
    """)


@app.cell
def _(INK, MUTED, np, plt):
    def _figure():
        R, top6, top9, y = 30.0, 2.0, 3.2, 2.6              # arbitrary units, not to scale; y = height of the ray (inside the orange shell)
        x = np.linspace(-14, 14, 400)
        half = np.sqrt((R + top9) ** 2 - (R + y) ** 2)      # where the ray enters / leaves the shell
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), layout="constrained")
        for ax, strong in zip(axes, (True, False)):
            for r, color in ((R + top9, "#f47230"), (R + top6, "#9dc8f7"), (R, "#bdbdbd")):
                ax.fill_between(x, -2, np.sqrt(np.maximum(r**2 - x**2, 0)) - R, color=color, lw=0)
            ax.text(0, -1.2, "planet (below 10 bar)", ha="center", fontsize=8.5, color=INK)
            ax.text(0, 0.9, "atmosphere to 1e-6 bar", ha="center", fontsize=8.5, color=INK)
            ax.text(0, 2.05, "shell 1e-6 to 1e-9 bar", ha="center", fontsize=8.5, color="white")
            ax.annotate("", xy=(-half, y), xytext=(-14, y), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5))
            ax.text(-14, y + 0.25, "starlight", fontsize=8.5, color=INK)
            if strong:
                ax.plot([-half, -half / 3], [y, y], color=INK, lw=1.5)
                ax.plot(-half / 3, y, "x", ms=10, mew=2.5, color="#a33c0c")
                ax.set_title("In a strong line (e.g. CS2 6.8 µm): blocked inside the shell\n→ the planet looks larger at this wavelength", fontsize=9.5, loc="left")
            else:
                ax.plot([-half, half], [y, y], color=INK, lw=1.5)
                ax.annotate("", xy=(14, y), xytext=(half, y), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5))
                ax.text(14, y + 0.25, "to the telescope", fontsize=8.5, color=INK, ha="right")
                ax.set_title("In the continuum or a weak line: passes the shell\n→ the shell does not matter here", fontsize=9.5, loc="left")
            ax.annotate("", xy=(half, y + 1.05), xytext=(-half, y + 1.05), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1))
            ax.text(0, y + 1.25, "path through the shell ≈ √(2π R H): long", ha="center", fontsize=8.5, color=MUTED)
            ax.set(xlim=(-14.5, 14.5), ylim=(-2, 4.6)); ax.axis("off")
        fig.supxlabel("Seen from the side: starlight grazing the planet's limb on its way to the telescope. Schematic, not to scale "
                      "(the real shell is 1 % (typical planet) to 22 % (puffiest) of the planet radius).", fontsize=8, color=INK)
        return fig

    _figure()


@app.cell
def _(GASES, hit, logx, main, mo, share):
    _rows = []
    for _k, _g in enumerate(GASES):
        _m = hit & (share[_k] > 0.25)
        _rows.append(f"| {_g} | {(hit & (main == _g)).sum()} | {_m.sum()} | " + (f"{logx[_m, _k].min():.1f}" if _m.any() else "–") + " |")
    mo.md(f"""
    ## 2. Which gases: abundant ones with strong bands
    - Largest share: **CS2, CO2, SO2**, far ahead of the rest. CO never has the largest share.
    - **A share above 25 % only for log X ≳ −4.5** (CS2 from −5.2): the gas must be abundant enough that its strongest lines are still opaque above 1e-6 bar.

    | gas | planets where it has the largest share | planets where its share > 25 % | lowest log X with a share > 25 % |
    |---|---|---|---|
    """ + "\n".join(_rows) + f"""

    Counts among the {hit.sum()} planets above 1σ. Below: share against the abundance of the gas, the same planets, one panel per gas.
    """)


@app.cell
def _(COLOR, GASES, INK, SHARED, hit, logx, plt, share):
    def _figure():
        fig, axes = plt.subplots(3, 3, figsize=(11, 7.5), sharex=True, sharey=True, layout="constrained")
        for k, (ax, g) in enumerate(zip(axes.flat, GASES)):
            ax.axhspan(0.25, 1.05, color="#f0efec", lw=0, zorder=0)
            ax.plot(logx[hit, k], share[k, hit], "o", ms=5, color=COLOR[g], mec="white", mew=0.4)
            ax.set(ylim=(-0.05, 1.05), title=g); ax.grid(True, axis="y")
        for ax in axes[-1]:
            ax.set_xlabel("log X of the gas")
        for ax in axes[:, 0]:
            ax.set_ylabel("share")
        fig.supxlabel(SHARED + " Only planets above 1σ. Shaded: share > 25 %.", fontsize=8, color=INK)
        return fig

    _figure()


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Where in the spectrum
    - Fraction of the 147 planets where the part of a gas exceeds 1σ, per Ariel bin.
    - **The strongest bands:** CO2 4.3 µm and CS2 6.8 µm (14 % of the planets each), CS2 6.4 µm (11 %), SO2 7.3 µm (10 %), CO2 4.6 µm (8 %), HCN 3.0 and 7.3 µm (6 %). Mostly beyond 3 µm.
    - H2O, CH4, CO (4.6–4.9 µm), NH3 and C2H2: ≤ 4 % of the planets in any bin.
    """)


@app.cell
def _(COLOR, GASES, INK, SHARED, TICKS, center, ok, part, plt, sigma):
    def _figure():
        fig, ax = plt.subplots(figsize=(11, 3.8), layout="constrained")
        for k, g in enumerate(GASES):
            frac = (part[k][ok] / sigma > 1).mean(0)
            if frac.max() > 0:
                ax.plot(center, 100 * frac, "o-", ms=3, lw=1.2, color=COLOR[g], label=g)
        ax.set(xscale="log", xlabel="wavelength (µm)", ylabel="planets with part > 1σ (%)")
        ax.set_xticks(TICKS, TICKS); ax.minorticks_off(); ax.grid(True, axis="y")
        ax.legend(ncol=5, fontsize=9, loc="upper left")
        fig.supxlabel(SHARED, fontsize=8, color=INK)
        return fig

    _figure()


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Three planets
    - Same examples as the top-pressure notebook: planets sorted by the largest difference in a bin, at 50, 85 and 95 % of the list.
    - Black points: the full difference d. Lines: part of the three gases with the largest shares. Gray: ±1σ.
    - **50 %:** CO2 and CS2, far below the noise (0.2σ). **85 %:** SO2 alone, 7.3 µm (3.7σ). **95 %:** CS2 and HCN (23σ).
    """)


@app.cell
def _(
    COLOR,
    GASES,
    INK,
    SHARED,
    TICKS,
    center,
    d,
    np,
    ok,
    part,
    planet_text,
    plt,
    share,
    sigma,
    worst,
):
    def _figure():
        order = np.where(ok)[0][np.argsort(worst[ok])]
        examples = [order[int(q * (len(order) - 1))] for q in (0.5, 0.85, 0.95)]
        fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True, layout="constrained")
        for ax, i, q in zip(axes, examples, (50, 85, 95)):
            ax.fill_between(center, -sigma, sigma, color="#d9d9d9", lw=0, label="assumed noise, ±1σ")
            for k in np.argsort(-share[:, i])[:3]:
                ax.plot(center, part[k, i], lw=1.5, color=COLOR[GASES[k]], label=f"part of {GASES[k]} (share {share[k, i]:.0%})")
            ax.plot(center, d[i], "o", ms=4, color=INK, mec="white", mew=0.5, label="d = 1e-9 bar − 1e-6 bar")
            ax.set_title(f"{q} % of the list (planet {i}, {worst[i]:.1f}σ)\n{planet_text(i)}", loc="left", fontsize=9)
            ax.set_ylabel("ppm"); ax.legend(loc="upper left", fontsize=8)
        axes[-1].set(xscale="log", xlabel="wavelength (µm)"); axes[-1].set_xticks(TICKS, TICKS); axes[-1].minorticks_off()
        fig.supxlabel(SHARED, fontsize=8, color=INK)
        return fig

    _figure()


@app.cell
def _(ROOT, T, height, mo, np):
    conv = np.load(ROOT / "runs/2026_12_22_top_pressure_convergence/out/convergence.npz")
    assert np.allclose(conv["T"], T)                                # the same 150 planets as above
    tops_bar, conv_depth, conv_bad, conv_sigma = conv["tops_bar"], conv["depth"], conv["bad"], conv["s"]
    DECADES = [0, 3, 6, 9, 10, 11, 12]                              # indices of 1e-6, 1e-7, ..., 1e-12 bar
    bound9 = ~conv_bad[:10].any((0, 1))                             # bound (accepted by PLATON) at every top down to 1e-9 bar
    # change per decade of top pressure: largest |depth(next decade) - depth(this one)| over the Ariel bins, in sigma; NaN if unbound
    per_decade = np.array([np.where(conv_bad[b, 0] | conv_bad[a, 0], np.nan, np.abs((conv_depth[b, 0] - conv_depth[a, 0]) / conv_sigma).max(1))
                           for a, b in zip(DECADES[:-1], DECADES[1:])])
    # numerical check: the effect 1e-6 -> 1e-9 bar with twice the layers against the normal number, relative to the size of the effect
    _e1 = (conv_depth[9, 0] - conv_depth[0, 0]) / conv_sigma
    _e2 = (conv_depth[9, 1] - conv_depth[0, 1]) / conv_sigma
    _size = np.abs(_e1).max(1)
    _use = bound9 & (_size > 1)
    layer_rel = np.abs(_e2 - _e1).max(1)[_use] / _size[_use]
    _ratio = per_decade[2] / per_decade[1]
    _m = bound9 & (per_decade[1] > 0.5)
    mo.md(rf"""
    ## 5. Is it numerical? Does it converge?
    - **New run** `runs/2026_12_22_top_pressure_convergence/`: top pressure from 1e-6 to 1e-9 bar in 10 steps, continued to **1e-12 bar**. Same planets, Ariel bins, equally thick layers.
    - **Beyond 1e-9 bar** PLATON has no opacity data (its tables end there). The model holds the cross sections at their 1e-9 bar values. Fine physically: up there the lines are
      Doppler-broadened, so the cross sections hardly depend on pressure.
    - **How the change is measured** (all statements and both figures below). For one planet: $D_b(p)$ = its noise-free transit depth (ppm) in Ariel bin $b$
      when the model atmosphere ends at top pressure $p$; $\sigma_b$ = the assumed noise of bin $b$.
        - **Change since 1e-6 bar:** $\Delta(p) = \max_b \dfrac{{|D_b(p) - D_b(10^{{-6}}\,\text{{bar}})|}}{{\sigma_b}}$
        - **Change per decade** (top moved one decade higher): $\delta(p) = \max_b \dfrac{{|D_b(p/10) - D_b(p)|}}{{\sigma_b}}$
        - $\max_b$ over the 52 Ariel bins: one number per planet and top, from the bin where the two spectra differ most (it can differ between planets). $\Delta = 5$: there the spectra differ by 5× the assumed noise.
    - **Not numerical:** with **twice the layers** the effect 1e-6 → 1e-9 bar changes by at most **{100 * layer_rel.max():.0f} %** of its size (median {100 * np.median(layer_rel):.1f} %; the {_use.sum()} planets with an effect > 1σ).
      And the change shrinks steadily from decade to decade (below), as expected from physics, not like noise.
    - **It converges:** each further decade of top pressure changes the spectrum about **{1 / np.median(_ratio[_m]):.0f}× less** than the one before (median; at least {1 / np.nanmax(_ratio[_m]):.1f}×; {_m.sum()} planets with a change > 0.5σ from 1e-7 to 1e-8 bar).
    - **Is 1e-9 bar enough?** From 1e-8 to 1e-9 bar: > 1σ for {(per_decade[2][bound9] > 1).sum()} of {bound9.sum()} planets.
      From 1e-9 to 1e-10 bar: median {np.nanmedian(per_decade[3]):.4f}σ, > 1σ for **{(per_decade[3] > 1).sum()} planets** (scale heights {', '.join(f'{h:,.0f}' for h in sorted(height[per_decade[3] > 1]))} km); the puffiest planet (121) is already unbound at 1e-10 bar and not counted.
    - **The puffiest planets do not converge:** PLATON calls them **unbound** once the atmosphere reaches higher: the top of the hydrostatic atmosphere (with $g$ falling as $1/r^2$) would lie beyond the planet's
      **Hill radius**, where the star's gravity wins (orbit estimated from $T$ and the star), or the radius diverges. Gas there is not held by the planet, so the model breaks down for them anyway.
    """)
    return (
        DECADES,
        bound9,
        conv_bad,
        conv_depth,
        conv_sigma,
        per_decade,
        tops_bar,
    )


@app.cell
def _(
    INK,
    MUTED,
    bound9,
    conv_bad,
    conv_depth,
    conv_sigma,
    height,
    np,
    plt,
    tops_bar,
):
    def _figure():
        fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
        cmap = plt.get_cmap("viridis")
        lh = np.log10(np.clip(height, 10, 5000))
        total = np.abs((conv_depth[:, 0] - conv_depth[:1, 0]) / conv_sigma).max(-1)          # top, planet: change since 1e-6 bar, sigma
        total = np.where(conv_bad[:, 0], np.nan, total)
        shown = bound9 & (total[9] > 0.1)
        for i in np.where(shown)[0][np.argsort(height[shown])]:
            ax.plot(tops_bar[1:], total[1:, i], "o-", ms=3, lw=1.2, color=cmap((lh[i] - 1) / (np.log10(5000) - 1)), alpha=0.9)
        ax.axhline(1, color=MUTED, lw=1, ls="--")
        ax.axvspan(1e-12, 1e-9, color="#f0efec", lw=0, zorder=0); ax.axvline(1e-9, color=MUTED, lw=1)
        ax.text(9e-10, 2.2e3, "← beyond PLATON's tables", fontsize=8.5, color=INK, va="top")
        ax.set(xscale="log", yscale="log", xlim=(1e-6, 5e-13), ylim=(0.1, 3e3), xlabel="top pressure (bar)   →  atmosphere ends higher up",
               ylabel="Δ(p): change since 1e-6 bar\n= max over bins of |D(p) − D(1e-6 bar)| / σ", title="Total change since a top of 1e-6 bar: levels off")
        ax.title.set_fontsize(10)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(1, np.log10(5000)))
        cb = fig.colorbar(sm, ax=ax, pad=0.01); cb.set_label("scale height H (km)")
        cb.set_ticks(np.log10([10, 100, 1000, 5000]), labels=["10", "100", "1,000", "5,000"])
        fig.supxlabel("One line = one planet (those changing by > 0.1σ up to 1e-9 bar). 10 tops from 1e-6 to 1e-9 bar, then 1e-10, 1e-11, 1e-12 bar. Lines end where PLATON calls the planet unbound.\n"
                      "Ariel bins, assumed noise 30 ppm at R = 100 (our choice). Equally thick layers (100 layers for 10 bar to 1e-6 bar).", fontsize=8, color=INK)
        return fig

    _figure()


@app.cell
def _(mo):
    mo.md(r"""
    **The gray region beyond PLATON's tables (above 1e-9 bar): what the model does there, and how far to trust it**
    - PLATON's opacity tables end at 1e-9 bar. Beyond, the model takes each molecule's **cross section at 1e-9 bar** and multiplies it by the **actual, lower gas density** of each layer.
      So the gas thins out correctly; only the **shape of the lines** is frozen at its 1e-9 bar value.
    - **The line shape no longer changes up there:** pressure broadening $\propto p$, negligible next to Doppler broadening.
      Checked in PLATON's own tables: in the strongest 1 % of wavelengths (0.5–8 µm), the cross sections of CO2, CS2, SO2, HCN, H2O and CH4 (500, 1500, 2500 K) change by
      **1e-8 to 4e-7** (relative, median; at most 1.2e-3) from 1e-8 to 1e-9 bar. The change grows 10× per decade toward higher pressure (as pressure broadening does), so above 1e-9 bar
      it is smaller still (extrapolated). Freezing them is exact for our purpose.
    - Collision-induced absorption ($\propto n^2$, $n$ = number density), H⁻ ($\propto p^2$) and Rayleigh scattering ($\propto n$) come from the actual density, not from a table.
    - **So the gray region is trustworthy as a test of our model's convergence.** Not as physics of a real planet: up there real atmospheres are not isothermal,
      with constant composition (photochemistry, ionization, escape). Same caveat as at 1e-9 bar.
    """)


@app.cell
def _(
    DECADES,
    INK,
    MUTED,
    bound9,
    conv_bad,
    height,
    np,
    per_decade,
    plt,
    tops_bar,
):
    def _figure():
        fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
        x = tops_bar[DECADES]
        mid = np.sqrt(x[:-1] * x[1:])                               # plotted between the two tops
        cmap = plt.get_cmap("viridis")
        lh = np.log10(np.clip(height, 10, 5000))
        shown = bound9 & (np.nan_to_num(per_decade[0]) > 0.1)
        for i in np.where(shown)[0][np.argsort(height[shown])]:
            ax.plot(mid, per_decade[:, i], "o-", ms=3, lw=1.2, color=cmap((lh[i] - 1) / (np.log10(5000) - 1)), alpha=0.9)
        ax.axhline(1, color=MUTED, lw=1, ls="--"); ax.text(4e-12, 1.2, "1σ", color=MUTED, fontsize=9)
        ax.axvspan(1e-12, 1e-9, color="#f0efec", lw=0, zorder=0)
        ax.axvline(1e-9, color=MUTED, lw=1)
        ax.text(9e-10, 3e3, "PLATON's opacity tables end here (our top since 2026-12-22)\n← beyond: cross sections held at 1e-9 bar values", fontsize=8.5, color=INK, va="top")
        ax.set(xscale="log", yscale="log", xlim=(2e-6, 5e-13), ylim=(1e-4, 5e3), xlabel="top pressure (bar)   →  atmosphere ends higher up",
               ylabel="δ(p): change per decade\n= max over bins of |D(p / 10) − D(p)| / σ",
               title="Each further decade of top pressure changes the spectrum less: it converges", )
        ax.title.set_fontsize(10)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(1, np.log10(5000)))
        cb = fig.colorbar(sm, ax=ax, pad=0.01); cb.set_label("scale height H (km)")
        cb.set_ticks(np.log10([10, 100, 1000, 5000]), labels=["10", "100", "1,000", "5,000"])
        n_unbound = (conv_bad[-1, 0] & bound9).sum()
        fig.supxlabel(f"One line = one planet (those changing by > 0.1σ in the first decade). Points between the two tops they compare. Lines end where PLATON calls the planet unbound "
                      f"({n_unbound} more planets by 1e-12 bar).\nBelow ≈ 1e-3σ (0.005–0.02 ppm): numerical noise (single precision), hence the rise in the last decade. Ariel bins, assumed noise 30 ppm at R = 100 (our choice). Equally thick layers (100 layers for 10 bar to 1e-6 bar).",
                      fontsize=8, color=INK)
        return fig

    _figure()


@app.cell
def _(mo):
    mo.md(r"""
    ## Summary
    - **How much:** set by the scale height. Every planet above 500 km is affected; the puffiest by thousands of ppm.
    - **Where:** the strongest bands of **abundant gases** (log X ≳ −4.5): **CS2, CO2, SO2**, sometimes HCN, C2H2. Water, CH4, NH3 rarely, CO never the main gas.
    - Gaurav's prior allows log X up to −3 for all nine gases and very puffy planets, so many planets are affected.
    - **Physical, not numerical**, and it **converges**: with 1e-9 bar (decided) the spectra are converged for all but the puffiest planets (scale height > 1,000 km).
      A lower top would not help those: PLATON calls them unbound soon after. They stay in the prior for now (Marco, 2026-12-22).
    """)


if __name__ == "__main__":
    app.run()
