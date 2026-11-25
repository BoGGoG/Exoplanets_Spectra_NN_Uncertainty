// Builds repulsive_ensembles.pptx. Run make_figures.py first; numbers in the text come from assets/numbers.json
// and docs/RESULTS.md (2026-11-11 ... 25).
// Run: PPTX_SKILL_DIR=<pptx skill dir> NODE_PATH=~/.cache/pptx_build/node_modules node build_deck.js
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.PPTX_SKILL_DIR + "/scripts/apply_theme.js");
const A = path.join(__dirname, "assets");
const SIZES = require(path.join(A, "sizes.json"));
const NUM = require(path.join(A, "numbers.json"));
const r2 = ([a, b]) => `${a.toFixed(2)}–${b.toFixed(2)}`;
// DECK_OUT: write somewhere else, e.g. while the deck is open in PowerPoint
const OUT = process.env.DECK_OUT || path.join(__dirname, "repulsive_ensembles.pptx");
const THEME = {
  name: "Plain talk", headFontFace: "Calibri", bodyFontFace: "Calibri",
  colors: { dk1: "000000", lt1: "FFFFFF", dk2: "555555", lt2: "EEEEEE", accent1: "2A6FB0", accent2: "C2185B", accent3: "7A7A7A", accent4: "D9780F", accent5: "6F42A8", accent6: "1BAF7A", hlink: "2A6FB0", folHlink: "6F42A8" },
};
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "Repulsive ensembles: status";
pres.author = "Marco Knipfer";
pres.theme = { headFontFace: "Calibri", bodyFontFace: "Calibri" };
const C = pres.SchemeColor, W = 13.333, MX = 0.6, CW = W - 2 * MX;

pres.defineSlideMaster({ title: "TITLE", background: { color: C.background1 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 1, y: 2.2, w: W - 2, h: 1.3, fontSize: 38, color: C.text1, align: "center", valign: "bottom", margin: 0 }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: 1, y: 3.8, w: W - 2, h: 1.6, fontSize: 20, color: C.text1, align: "center", valign: "top", margin: 0 }, text: "" } } ] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: C.background1 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.3, w: CW, h: 0.75, fontSize: 30, color: C.text1, align: "left", valign: "middle", margin: 0 }, text: "" } } ],
  slideNumber: { x: W - MX - 0.6, y: 7.05, w: 0.6, h: 0.3, fontSize: 12, color: C.text2, align: "right", margin: 0 } });

function rich(str) { // _{..} subscript, ^{..} superscript, **bold**
  return str.split(/(_\{[^}]*\}|\^\{[^}]*\}|\*\*[^*]*\*\*)/).filter(Boolean).map((p) =>
    p.startsWith("_{") ? { text: p.slice(2, -1), options: { subscript: true } }
    : p.startsWith("^{") ? { text: p.slice(2, -1), options: { superscript: true } }
    : p.startsWith("**") ? { text: p.slice(2, -2), options: { bold: true } } : { text: p, options: {} });
}
function list(slide, items, x, y, w, h, o = {}) {
  const runs = items.flatMap((it, i) => {
    const sub = Array.isArray(it), r = rich(sub ? it[0] : it);
    r[0].options.bullet = sub ? { characterCode: "2013", indent: 16 } : { indent: 16 };
    if (sub) r[0].options.indentLevel = 1;
    if (i < items.length - 1) r[r.length - 1].options.breakLine = true;
    return r;
  });
  slide.addText(runs, { x, y, w, h, fontSize: 18, color: C.text1, valign: "top", margin: 0, paraSpaceAfter: 6, isTextBox: true, ...o });
}
function text(slide, str, x, y, w, h, o = {}) {
  slide.addText(rich(str), { x, y, w, h, fontSize: 18, color: C.text1, valign: "top", margin: 0, isTextBox: true, ...o });
}
function fig(slide, name, alt, { x, y, w, h }) { // fit into the box, centered
  const [pw, ph] = SIZES[name], s = Math.min(w / pw, h / ph), fw = pw * s, fh = ph * s;
  slide.addImage({ path: path.join(A, name + ".png"), x: x + (w - fw) / 2, y: y + (h - fh) / 2, w: fw, h: fh, altText: alt, objectName: name });
}
function eq(slide, name, x, y, sc = 0.9) {
  const [pw, ph] = SIZES[name];
  slide.addImage({ path: path.join(A, name + ".png"), x, y, w: (pw / 300) * sc, h: (ph / 300) * sc, altText: name, objectName: name });
}
function slide(section, title) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}
function dropNote(s) { text(s, "Dropout 0.1 (slice 002 runs)", MX, 7.05, 6, 0.3, { fontSize: 12, color: C.text2 }); }
const WIDE = { x: MX, y: 1.15, w: CW, h: 4.0 }, TALL = { x: MX, y: 1.1, w: CW, h: 4.75 };

(async () => {
  let s;
  pres.addSection({ title: "Intro" });
  s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Intro" });
  s.addText("Repulsive ensembles for atmospheric retrieval", { placeholder: "title" });
  s.addText([{ text: "Status of slices 002 and 005", options: { breakLine: true } }, { text: "Marco Knipfer, 25 November 2026" }], { placeholder: "body" });

  s = slide("Intro", "The problem: our error bars are much too wide");
  fig(s, "fig_problem", "Observed vs nominal coverage, and pull distributions, of the PyTorch deep ensemble", WIDE);
  list(s, [
    "PyTorch deep ensemble (M = 15), test set: 68 % intervals contain **93–100 %** of the truths; pull widths **0.28–0.51** instead of 1",
    "Ensemble spread is small: σ_{stat}/σ_{syst} = 0.08–0.15",
    "Can repulsion between the members give a meaningful σ_{stat} and calibrated errors?",
  ], MX, 5.3, CW, 1.7);
  s.addNotes("2025_09_10/ensemble_2, re-predicted through the JAX port. N_train = 67768, N_val = 16941, N_test = 21178; spectra are noise-free.");

  s = slide("Intro", "Method: push the members apart in function space");
  list(s, ["Each member predicts μ_{i} and σ_{i}^{2} for T and five log abundances:"], MX, 1.25, CW, 0.4);
  eq(s, "eq_nll", 1.0, 1.7); eq(s, "eq_tot", 6.6, 1.85);
  list(s, ["All M = 10 members trained together, with RBF kernel repulsion between their outputs f_{i} (sg = stop-gradient):"], MX, 2.8, CW, 0.4);
  eq(s, "eq_loss", 1.0, 3.4); eq(s, "eq_h", 8.6, 3.6, 0.85);
  list(s, [
    "What is f_{i}?  Three choices tested:  μ_{i},   (μ_{i}, log σ_{i}^{2}),   and the per-sample log-likelihood",
    "β = 1 is the Bayesian value, i.e. a weight of only 1/N_{train} ≈ 1.5·10^{−5}; scanned up to β = 10^{5}",
    "Expectation from Bahl et al. 2026 (2509.00155): β hardly matters above N_{train} ~ 10^{5}. We have 6.8·10^{4}",
  ], MX, 4.5, CW, 1.6);
  text(s, "D’Angelo & Fortuin 2021 (repulsive ensembles as a gradient flow to the posterior);  Bahl et al. 2025, 2412.12069 (loss form, log-likelihood repulsion)", MX, 6.45, CW, 0.4, { fontSize: 14, color: C.text2 });

  s = slide("Intro", "JAX implementation reproduces the PyTorch ensemble");
  fig(s, "fig_port", "Validation NLL of the 10 JAX members vs epoch, ending at the PyTorch value", { x: MX, y: 1.2, w: 6.6, h: 4.6 });
  const line = (pt) => ({ type: "solid", pt, color: "000000" }), no = { type: "none" };
  const rows = [["RMSE", "JAX, M = 10", "PyTorch, M = 15"], ["T [K]", "68.9", "68.7"], ["H₂O [dex]", "0.150", "0.150"], ["CO₂", "0.043", "0.042"], ["CH₄", "0.144", "0.144"], ["CO", "0.044", "0.044"], ["NH₃", "0.241", "0.240"], ["member val. NLL", "−17.746", "−17.745"]];
  s.addTable(rows.map((r, i) => r.map((t, j) => ({ text: t, options: { align: j ? "center" : "left", border: [i === 0 ? line(1.5) : no, no, i === 0 ? line(0.75) : i === rows.length - 1 ? line(1.5) : i === rows.length - 2 ? line(0.75) : no, no] } }))),
    { x: 7.6, y: 1.35, w: 5.1, colW: [1.9, 1.5, 1.7], fontSize: 16, color: "000000", fontFace: "Calibri", margin: [3, 5, 3, 5] });
  list(s, ["Same weights give the same output to 10^{−9} (float64)", "10 members in 32 min, about 3 × faster than one by one", "Same over-wide error bars as PyTorch"], 7.6, 4.75, 5.1, 1.6);
  text(s, "Jumps: learning-rate restarts of the cosine schedule.", MX, 5.95, 6.6, 0.35, { fontSize: 14, color: C.text2 });

  pres.addSection({ title: "Repulsion" });
  s = slide("Repulsion", "β scan: only log-likelihood repulsion at β = 10⁴ helps");
  dropNote(s);
  fig(s, "fig_scan", "Change of member validation NLL vs beta for three repulsion spaces", { x: MX, y: 1.2, w: 7.6, h: 5.3 });
  list(s, [
    "Up to β = 10^{3}: nothing happens in any space (|Δ| < 0.02)",
    "μ: breaks at 10^{4};  (μ, log σ^{2}): slightly worse at 10^{4}, breaks at 10^{5}",
    "Log-likelihood:",
    ["10^{4}: Δ = −0.13 to −0.14, all 3 seeds"], ["10^{5}: stable, but clearly worse (+0.46)"],
  ], 8.6, 1.6, W - MX - 8.6, 4.2);
  text(s, "Seed 0, except log-likelihood at 10⁴ (seeds 0–2). y axis linear below 0.2, logarithmic above.", MX, 6.55, 9, 0.35, { fontSize: 14, color: C.text2 });

  s = slide("Repulsion", "In μ space the members escape instead of spreading out");
  dropNote(s);
  fig(s, "fig_collapse", "Outlier fraction per member at beta 1e4, and kernel bandwidth vs epoch", WIDE);
  list(s, [
    "β = 10^{4}: 4 of 10 members predict T ~ 10^{6} K for 2.6–3.7 % of the spectra. The bulk is untouched (median error still ≈ 2.7 K)",
    "The median bandwidth follows the outliers (h → 10^{7}, at β = 10^{5} → 4·10^{12}), so the kernel no longer sees the bulk",
    "Log-likelihood space: h stays ≈ 100 and no outliers appear. A fixed or robust h in μ space is untested",
  ], MX, 5.3, CW, 1.7);

  s = slide("Repulsion", "β = 10⁴ in log-likelihood: better NLL, RMSE gain near the scatter");
  dropNote(s);
  fig(s, "fig_gain", "Member test NLL and ensemble RMSE changes, log-likelihood 1e4 vs weak repulsion runs", WIDE);
  list(s, [
    "Member test NLL: −0.13 to −0.14 in all 3 seeds; the 7 runs with no / weak repulsion scatter by only 0.02",
    "RMSE: clearly better only for CH₄ (0.6–1.3 %); H₂O, CO₂, NH₃ overlap or touch the scatter; T and CO not significant",
    "**Caveat:** all 7 grey runs use seed 0, so the true seed scatter is probably larger. β = 0 with seeds 1, 2 is missing",
  ], MX, 5.3, CW, 1.7);
  s.addNotes("All changes are relative to the beta = 0, seed 0 run, which itself lies at the upper edge of the grey RMSE scatter for H2O, CO and NH3. The grey T point at -1.1 % is mu, beta = 1e3.");

  s = slide("Repulsion", "The repulsion does not produce a useful spread");
  dropNote(s);
  fig(s, "fig_diversity", "sigma_stat over sigma_syst and stat pull width per target", WIDE);
  list(s, [
    "β = 10^{4}: σ_{stat} essentially unchanged, so the NLL gain is in the fit of the single members (acts like a regularizer)",
    "β = 10^{5}: σ_{stat}/σ_{syst} × 3.5–4.7 for H₂O, CH₄, NH₃, and stat. pulls move towards 1 (2.4–4.4 instead of 3.1–7.1) …",
    "… but RMSE is 1–6 % worse (except CO) and the NLL is worse too",
  ], MX, 5.3, CW, 1.7);

  pres.addSection({ title: "Calibration" });
  s = slide("Calibration", "Why too wide? Every single network is already too wide");
  dropNote(s);
  fig(s, "fig_diagnosis", "Pull width of single members and of the ensemble; correlation of member errors", WIDE);
  list(s, [
    "Pull width of single members: 0.31–0.53;  of the ensemble: 0.28–0.51. The combination is not the cause",
    "Members make nearly the same errors (Pearson 0.95–0.99, Spearman 0.78–0.90): averaging gains only 0.4–2 % in RMSE",
    "So each σ_{i} is too large by a factor of about 2–3, and more diversity alone would not fix it",
  ], MX, 5.3, CW, 1.7);
  s.addNotes("beta = 0, seed 0, test set. The right-hand plot has symlog axes (linear within 10 K). This replaces the earlier reading in RESULTS.md (2026-11-11) that averaging sigma^2 misses a factor 1/M.");

  s = slide("Calibration", "Confirmed: dropout makes σ too wide");
  fig(s, "fig_modes", "Member pull width with dropout on or off, and training vs validation NLL", WIDE);
  list(s, [
    "Same trained networks, no training: with dropout **on** the pulls have width 0.99–1.00; with dropout off (evaluation) 0.30–0.52",
    "BatchNorm is not the cause (0.32–0.53). The heads learned σ for dropout-noisy residuals; at evaluation that noise is gone",
    "Final training NLL is 2.4 worse than validation NLL (−15.3 vs −17.7). What happens when we train without dropout?",
  ], MX, 5.3, CW, 1.7);
  s.addNotes("beta0_seed0 of slice 002, 8192 validation spectra, script runs/2026_11_24_nodropout/checks/dropout_modes.py.");

  s = slide("Calibration", "Pulls of the same networks with dropout on and off");
  fig(s, "fig_pulls_dropout", "Pull histograms of the six targets with dropout on and off, compared with a unit Gaussian", TALL);
  list(s, [
    "Dropout on: the pulls follow the unit Gaussian closely. Dropout off: narrow spikes, the error bars are far too wide",
  ], MX, 6.0, CW, 0.9, { fontSize: 17 });
  s.addNotes("10 networks of slice 002 (beta0_seed0), 8192 validation spectra, runs/2026_11_24_nodropout/checks/dropout_modes.py.");

  s = slide("Calibration", "And the repulsion kernel saw dropout noise");
  fig(s, "fig_kernel", "Member spread and kernel bandwidth with and without dropout, training mode vs evaluation", WIDE);
  list(s, [
    "With dropout the spread in training mode is 7–9 × the real one; bandwidth h is 40 × (μ) and 160 × (log-lik.) larger",
    "So the previous β scan mostly repelled noise samples, not functions; its β values do not carry over",
    "Without dropout the spread in training mode and at evaluation agrees within about 1.2 ×",
  ], MX, 5.3, CW, 1.7);
  s.addNotes("Bandwidths are medians over batches of 32 of the first 2048 validation spectra (kernel_spread.py).");

  s = slide("Calibration", "Without dropout: calibrated members and better accuracy");
  fig(s, "fig_nodrop", "Validation NLL, member pull width and RMSE ratio without dropout, 3 seeds", { x: MX, y: 1.15, w: CW, h: 3.9 });
  list(s, [
    "Member validation NLL: −17.75 → **−27.2** in all 3 seeds. Best epochs 119–122; little overfitting (train / val NLL differ by 0.2–0.4)",
    "Single-member pulls: 0.31–0.53 → **0.97–1.04**",
    "Ensemble RMSE: T −15 %, NH₃ −31 %, CH₄ −28 %, H₂O −40 %, CO₂ −56 %, CO −61 %",
    "Noise-free simulated spectra; for noisy or real spectra (WASP-39b) untested",
  ], MX, 5.15, CW, 1.85, { fontSize: 17 });
  s.addNotes("runs/2026_11_24_nodropout/out/beta0_seed0..2, M = 10, 123 epochs, only model.dropout = 0 changed. RMSE relative to beta0_seed0 with dropout. Numbers: assets/numbers.json, docs/RESULTS.md 2026-11-24.");

  s = slide("Calibration", "Pulls without dropout: right width, small shift");
  fig(s, "fig_pulls_nodrop", "Pull histograms without dropout for single members and the plain ensemble, compared with a unit Gaussian", TALL);
  list(s, [
    "Single members have the right width, the plain ensemble (a) is too narrow a histogram, i.e. too wide an error bar",
    "The histograms are shifted: mean pull of the (a+d) ensemble 0.08–0.32 for five targets (CO: −0.01 to 0.08), in all 3 seeds. Cause unknown; bias at most 8 % of the RMSE",
  ], MX, 5.9, CW, 1.1, { fontSize: 16 });
  s.addNotes("Seed 0, test set. Mean pulls: docs/RESULTS.md 2026-11-25. A standard deviation does not see the shift.");

  s = slide("Calibration", "The ensemble is still too wide, for a different reason");
  fig(s, "fig_comb", "Pull widths and coverage without dropout", WIDE);
  list(s, [
    "Members are calibrated but their errors only partly correlated (rank corr. 0.41–0.64): the mean beats a single member (RMSE 0.83–0.99 ×), averaging σ_{i}^{2} does not see that (Bahl et al. 2026)",
    "One factor per target (a+d): 68 % coverage **0.67–0.74**, ENCE **0.06–0.15** (with dropout 0.20–0.50)",
    "σ_{stat}/σ_{syst} = 0.17–0.60, but still too small: statistical pull 1.5–2.6. This is what repulsion should address",
  ], MX, 5.3, CW, 1.7, { fontSize: 17 });

  s = slide("Calibration", "After the correction: good core, heavy tails");
  fig(s, "fig_pulls_fixed", "Pull histograms of the corrected ensembles on a logarithmic axis, compared with a unit Gaussian", TALL);
  list(s, [
    "Corrected ensembles, (a+d) and (c+d): 0.3–1.0 % of the spectra beyond 3σ with (a+d), a Gaussian allows 0.27 %. Largest |pull| 8–14",
  ], MX, 6.0, CW, 0.9, { fontSize: 17 });
  s.addNotes("Seed 0, test set. The numbers are for (a+d): docs/RESULTS.md 2026-11-25.");

  s = slide("Calibration", "Without dropout, repulsion does not help (log-lik. space, seed 0)");
  fig(s, "fig_scan_nd", "Change of member validation NLL vs beta and sigma_stat over sigma_syst per target, no dropout", WIDE);
  list(s, [
    "β = 10^{2} … 10^{4}: validation NLL within about 0.03 of the β = 0 mean; the 3 β = 0 seeds differ by 0.04. No gain, and practically no extra spread",
    "β = 10^{5}: NLL worse by 1.2, single members break (RMSE CO₂ 7.7 in one, NH₃ 9.9 in another; the others ≤ 0.021 and ≤ 0.201)",
    "One seed per β, no candidate for more seeds. β = 3·10^{4} and μ space (10^{3}, 10^{4}) are running",
  ], MX, 5.3, CW, 1.7, { fontSize: 17 });
  s.addNotes("runs/2026_11_24_nodropout/out/beta{100,1000,1e4,1e5}_loglik_seed0. Criterion fixed beforehand: gain larger than the spread of the beta = 0 seeds, in 3 seeds. RMSE CO2, NH3 of the members in dex.");

  s = slide("Calibration", "With dropout: a separate global σ network also calibrates");
  fig(s, "fig_head", "Coverage, reliability for NH3, and ENCE per target for three variants", { x: MX, y: 1.1, w: CW, h: 3.75 });
  list(s, ["Extra network, trained on the residuals of the ensemble mean (Bahl et al. 2026):"], MX, 5.0, CW, 0.4);
  eq(s, "eq_head", 9.1, 4.97, 0.75);
  list(s, [
    "One validation-fitted factor per target (a+d): mean width right, but 68 % coverage 0.71–0.79, and ENCE 0.20–0.50",
    "Head + factor (c+d): coverage **0.67–0.72**, ENCE **0.12–0.25**. Without the factor the head is 1.1–1.5 × too wide",
    "Dropout 0.1, β = 0, one seed. Without dropout: next slide",
  ], MX, 5.5, CW, 1.5, { fontSize: 17 });
  s.addNotes("ENCE: mean over 15 equal-count bins of |predicted sigma - RMSE| / predicted sigma. (a) mean of member variances + spread; (d) variance factor fitted on validation; (c) global head.");

  {
    const H = NUM.nd_head;
    s = slide("Calibration", "Without dropout: the head still helps a little");
    fig(s, "fig_head_nd", "Ensemble pull width and ENCE per target for the variants, no dropout", { x: MX, y: 1.15, w: CW, h: 3.9 });
    list(s, [
      `Same members, with and without the head (${H.seeds} seed${H.seeds > 1 ? "s" : ""}): (c+d) ENCE **${r2(H["c+d"].ence)}** against ${r2(H["a+d"].ence)} for (a+d)`,
      `(c+d) lower in ENCE for ${H.ence_lower[0]} of ${H.ence_lower[1]} seed × target pairs, lower in test NLL for ${H.nll_lower[0]} of ${H.nll_lower[1]}`,
      `Without the factor, head + σ_{stat} (c) is still too wide (pull ${r2(H.c.pull)}); the head alone is slightly too narrow (${r2(H.headonly_pull)})`,
    ], MX, 5.2, CW, 1.8, { fontSize: 17 });
    s.addNotes("beta0_gsig_seed0.. of runs/2026_11_24_nodropout: M = 10 members plus the head, test set. Factors fitted on validation.");
  }

  pres.addSection({ title: "Summary" });
  s = slide("Summary", "Summary and next steps");
  text(s, "So far", MX, 1.3, 5.8, 0.4, { fontSize: 20, bold: true });
  list(s, [
    "Over-wide error bars came from dropout: σ fits dropout-noisy residuals",
    "Without dropout: members calibrated, NLL 9.4 better, RMSE 15–61 % lower (3 seeds)",
    "The ensemble needs one factor per target; that gives ENCE 0.06–0.15",
    "Repulsion with dropout acted on noise: small gain in log-lik. space (β = 10^{4}, NLL −0.13), no useful spread",
    "Repulsion without dropout (log-lik., seed 0): no gain up to β = 10^{4}, breaks at 10^{5}",
    `Global head: small improvement over one factor per target (${NUM.nd_head.seeds} seed${NUM.nd_head.seeds > 1 ? "s" : ""})`,
  ], MX, 1.85, 5.8, 4.8);
  text(s, "Next", 7.0, 1.3, 5.7, 0.4, { fontSize: 20, bold: true });
  const next = ["Running: log-lik. β = 3·10^{4}, μ space, learning rate schedule tests. Keep the global head?", "N_{train} scan: 1k – 30k. Repulsion should matter at small N", "Noise: spectra and labels with noise, WASP-39b", "Re-think the paper results, which use dropout"];
  s.addText(next.flatMap((t, i) => { const r = rich(t); r[0].options.bullet = { type: "number", indent: 24 }; if (i < next.length - 1) r[r.length - 1].options.breakLine = true; return r; }),
    { x: 7.0, y: 1.85, w: 5.7, h: 4.8, fontSize: 18, color: C.text1, valign: "top", margin: 0, paraSpaceAfter: 6, isTextBox: true });

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
})();
