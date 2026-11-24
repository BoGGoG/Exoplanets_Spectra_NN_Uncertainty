// Builds docs/slides/slice_002_jax_runs.pptx (physics-talk style): setup and main results of
// notebooks/slice_002_jax_runs.py. Numbers from the notebook's findings, docs/RESULTS.md (2026-11-11 ... 13) and
// `source_jax.eval.report` on runs/2026_11_11_jax_ensemble/out/beta0_gsig_seed0.
// Equations and plot panels: run render_assets.py first (exoplanets-jax env).
// Run: PPTX_SKILL_DIR=<pptx skill dir> NODE_PATH=~/.cache/pptx_build/node_modules node docs/slides/build_slice_002_slides.js
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.PPTX_SKILL_DIR + "/scripts/apply_theme.js");

const OUT = path.join(__dirname, "slice_002_jax_runs.pptx");
const ASSETS = path.join(__dirname, "assets");
const SIZES = JSON.parse(fs.readFileSync(path.join(ASSETS, "sizes.json")));
const FIG = path.join(__dirname, "..", "figures", "slice_002_summary.png");

const THEME = {
  name: "Slice 002 Physics Talk",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1A1A1A", lt1: "FFFFFF", dk2: "5A5A5A", lt2: "F2F2F2",
    accent1: "1F3A68", // navy: titles, emphasis
    accent2: "E08A1E", // (a+d) rescaled
    accent3: "8C8C8C", // (a) standard
    accent4: "C2185B", // log-likelihood repulsion
    accent5: "3A78B5", // mu repulsion
    accent6: "6F42A8", // (c+d) global head
    hlink: "1F3A68", folHlink: "6F42A8",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "Repulsive deep ensembles for exoplanet atmospheric retrieval";
pres.author = "Marco Knipfer";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const W = 13.333, MX = 0.6, CW = W - 2 * MX;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "TITLE",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 1.0, y: 1.9, w: W - 2.0, h: 1.5, fontSize: 36, bold: true, color: C.accent1, align: "center", valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 1.0, y: 3.6, w: W - 2.0, h: 2.6, fontSize: 20, color: C.text1, align: "center", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, MX, 0.7, MX],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.3, w: CW, h: 0.8, fontSize: 28, bold: true, color: C.accent1, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "M. Knipfer · Repulsive deep ensembles for atmospheric retrieval · slice 002", options: { x: MX, y: 7.05, w: 8, h: 0.3, fontSize: 10, color: C.text2, margin: 0 } } },
  ],
  slideNumber: { x: W - MX - 0.6, y: 7.05, w: 0.6, h: 0.3, fontSize: 10, color: C.text2, align: "right", margin: 0 },
});

// ---------- helpers ----------
// "σ_{stat}" -> subscript run, "10^{4}" -> superscript run
function rich(str, base = {}) {
  const out = [];
  for (const part of str.split(/(_\{[^}]*\}|\^\{[^}]*\})/)) {
    if (!part) continue;
    if (part.startsWith("_{")) out.push({ text: part.slice(2, -1), options: { ...base, subscript: true } });
    else if (part.startsWith("^{")) out.push({ text: part.slice(2, -1), options: { ...base, superscript: true } });
    else out.push({ text: part, options: { ...base } });
  }
  return out;
}
// one paragraph; level 0 = bullet, 1 = en-dash sub-bullet, "none" = plain
function para(str, { level = 0, last = false, bold = false, color, size } = {}) {
  const base = {};
  if (bold) base.bold = true;
  if (color) base.color = color;
  if (size) base.fontSize = size;
  const runs = rich(str, base);
  if (level === 0) runs[0].options.bullet = { indent: 18 };
  else if (level === 1) Object.assign(runs[0].options, { bullet: { characterCode: "2013", indent: 18 }, indentLevel: 1 });
  if (!last) runs[runs.length - 1].options.breakLine = true;
  return runs;
}
function paras(list) {
  return list.flatMap((p, i) => {
    const [s, o] = Array.isArray(p) ? p : [p, {}];
    return para(s, { ...o, last: i === list.length - 1 });
  });
}
function body(slide, list, x, y, w, h, extra = {}) {
  slide.addText(paras(list), { x, y, w, h, fontSize: 18, color: C.text1, valign: "top", margin: 0, paraSpaceAfter: 8, isTextBox: true, ...extra });
}
// equation image at natural size (22 pt render) times scale; centered on cx if given
function eq(slide, name, x, y, scale = 1, center = false) {
  const [pw, ph] = SIZES[name];
  const w = (pw / 300) * scale, h = (ph / 300) * scale;
  slide.addImage({ path: path.join(ASSETS, name + ".png"), x: center ? x - w / 2 : x, y, w, h, objectName: "equation " + name, altText: "equation " + name });
  return { w, h };
}
function caption(slide, str, x, y, w, h = 0.5) {
  slide.addText(rich(str), { x, y, w, h, fontSize: 12, color: C.text2, italic: true, margin: 0, valign: "top", isTextBox: true });
}
// booktabs-style table: rules above/below header and at the bottom, no fills
function booktabs(slide, header, rows, opts) {
  const rule = (top, bottom) => ({ border: [top, { type: "none" }, bottom, { type: "none" }] });
  const heavy = { type: "solid", pt: 1.5, color: HEX.dk1 }, light = { type: "solid", pt: 0.75, color: HEX.dk1 }, none = { type: "none" };
  const cellOpts = (o, r, n) => ({ ...rule(r === 0 ? heavy : none, r === 0 ? light : r === n - 1 ? heavy : none), valign: "middle", ...o });
  const all = [header, ...rows];
  const n = all.length;
  const data = all.map((row, r) =>
    row.map((c, ci) => {
      const align = (opts.align || [])[ci] || "left";
      const cell = typeof c === "string" ? { text: rich(c), options: {} } : { text: rich(c.text, c.bold ? { bold: true } : {}), options: c.options || {} };
      cell.options = cellOpts({ align, bold: r === 0, ...cell.options }, r, n);
      return cell;
    })
  );
  slide.addTable(data, { fontSize: opts.fontSize || 16, color: HEX.dk1, fontFace: THEME.bodyFontFace, margin: [3, 6, 3, 6], ...opts.table });
}
// plain, framed chart (no gridlines, inward ticks, serif labels)
function sciChart(extra) {
  return Object.assign(
    {
      catAxisLabelColor: HEX.dk1, valAxisLabelColor: HEX.dk1,
      catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
      catAxisLabelFontSize: 13, valAxisLabelFontSize: 13,
      catAxisLineShow: true, valAxisLineShow: true,
      catAxisLineColor: HEX.dk1, valAxisLineColor: HEX.dk1,
      valAxisMajorTickMark: "in", catAxisMajorTickMark: "none",
      valGridLine: { style: "none" }, catGridLine: { style: "none" },
      plotArea: { border: { pt: 1, color: HEX.dk1 }, fill: { color: "FFFFFF" } },
      showLegend: true, legendPos: "t", legendFontFace: "+mn-lt", legendFontSize: 13, legendColor: HEX.dk1,
      showTitle: false,
      showValAxisTitle: true, valAxisTitleFontFace: "+mn-lt", valAxisTitleFontSize: 13, valAxisTitleColor: HEX.dk1,
    },
    extra
  );
}

(async () => {
  // ===== 1. Title =====
  pres.addSection({ title: "Introduction" });
  let s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Introduction" });
  s.addText("Repulsive deep ensembles for exoplanet atmospheric retrieval", { placeholder: "title" });
  s.addText(
    [
      { text: "Calibration of neural-network uncertainties · status of slice 002", options: { breakLine: true } },
      { text: " ", options: { breakLine: true, fontSize: 12 } },
      { text: "Marco Knipfer", options: { breakLine: true } },
      { text: "24 November 2026", options: { fontSize: 16, color: C.text2 } },
    ],
    { placeholder: "body" }
  );
  s.addNotes("Status of slice 002: jointly trained deep ensembles in JAX, with and without function-space repulsion, and an extra global uncertainty head. All numbers on the simulated test set (21,178 spectra), seed 0 unless noted.");

  // ===== 2. Problem and questions =====
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
  s.addText("Problem and questions", { placeholder: "title" });
  body(s, [
    "Retrieval: transmission spectrum (51 bins) → θ = (T, log X_{H₂O}, log X_{CO₂}, log X_{CH₄}, log X_{CO}, log X_{NH₃})",
    "Each network predicts a Gaussian 𝒩(μ_{t}, σ_{t}^{2}) per target t, trained on the heteroscedastic NLL",
  ], MX, 1.35, CW, 1.1);
  eq(s, "nll", W / 2, 2.5, 0.95, true);
  body(s, [
    "Deep ensemble of M = 10 networks: spread of the members ↔ epistemic uncertainty",
    "Questions",
    ["(i) Are the predicted error bars calibrated, on average and per spectrum?", { level: 1 }],
    ["(ii) Does function-space repulsion turn the ensemble spread into a meaningful uncertainty?", { level: 1 }],
  ], MX, 3.55, CW, 2.4);
  s.addNotes("Targets are standardized during training; all metrics are reported in original units (K for T, dex for the log mixing ratios).");

  // ===== 3. Data and network =====
  pres.addSection({ title: "Setup" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Setup" });
  s.addText("Data, network and training", { placeholder: "title" });
  body(s, [
    "Simulated, noise-free spectra",
    ["N_{train} = 67 768,  N_{val} = 16 941,  N_{test} = 21 178", { level: 1 }],
    ["targets standardized for training; metrics in K and dex", { level: 1 }],
    "M = 10 members trained jointly (one vmapped JAX program)",
    ["123 epochs, Adam, cosine schedule with restarts", { level: 1 }],
    ["best epoch per member by validation NLL", { level: 1 }],
    "JAX port validated against PyTorch: float64 outputs agree to 10^{−9}",
  ], MX, 1.4, 5.3, 5.2);
  s.addText("Architecture of one member", { x: 6.2, y: 1.4, w: W - MX - 6.2, h: 0.4, fontSize: 18, bold: true, color: C.text1, margin: 0, isTextBox: true });
  booktabs(s, ["block", "layers", "output"], [
    ["conv branch", "3 × Conv1d (k = 7, s = 2, d = 1, 2, 4), BN, SiLU, dropout", "avg ⊕ max pool → 512"],
    ["dense branch", "51 → 450 → 512, ELU, dropout", "512, added"],
    ["heads (× 6)", "512 → 300 → 500 → 400 → 2, ELU, dropout", "μ_{t}, σ_{t}^{2} (softplus)"],
    ["total", "dropout 0.1 everywhere", "3.58 M parameters"],
  ], { fontSize: 15, align: ["left", "left", "left"], table: { x: 6.2, y: 1.9, w: W - MX - 6.2, colW: [1.45, 3.05, 2.03] } });
  caption(s, "85 % of the parameters sit in the six heads.", 6.2, 4.6, W - MX - 6.2);
  s.addNotes("Every member is a port of the PyTorch CNNTimeSeriesRegressor. Joint training of all members in one program is what makes function-space repulsion possible.");

  // ===== 4. Uncertainties and repulsion =====
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Setup" });
  s.addText("Ensemble uncertainties and repulsive training", { placeholder: "title" });
  {
    const y = 1.35, sc = 0.85;
    eq(s, "ens_mean", 1.3, y, sc);
    eq(s, "ens_syst", 3.9, y, sc);
    const st = eq(s, "ens_stat", 7.0, y + 0.3, sc);
    eq(s, "ens_tot", 9.9, y + 0.28, sc);
    caption(s, "ensemble prediction", 1.3, 2.25, 2.3, 0.35);
    caption(s, "networks' own σ: aleatoric, “syst”", 3.9, 2.25, 2.9, 0.35);
    caption(s, "member spread: epistemic, “stat”", 7.0, 2.25, 2.8, 0.35);
    caption(s, "quoted error bar", 9.9, 2.25, 2.4, 0.35);
  }
  body(s, ["Repulsive ensemble: kernel term pushes the members apart in function space (sg = stop-gradient)"], MX, 2.95, CW, 0.5);
  eq(s, "loss", W / 2, 3.5, 0.9, true);
  body(s, ["Repulsion space and bandwidth (median heuristic):"], MX, 4.55, CW, 0.45);
  eq(s, "features", 1.0, 5.05, 0.85);
  eq(s, "bandwidth", 7.8, 5.07, 0.85);
  body(s, [
    "Scan: β ∈ {0, 1, 10^{2}, 10^{3}, 10^{4}, 10^{5}} × 3 spaces; + global σ head; seeds 0–2 for the best point (14 runs)",
  ], MX, 5.75, CW, 0.8);
  s.addNotes("The effective weight of the repulsion is beta over N_train, so beta = 1e4 corresponds to about 0.15 per sample. With the right beta the members should behave like samples from the posterior (D'Angelo & Fortuin), so that sigma_stat becomes a meaningful epistemic uncertainty.");

  // ===== 5. Coverage =====
  pres.addSection({ title: "Calibration" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Calibration" });
  s.addText("Calibration: the standard ensemble is under-confident", { placeholder: "title" });
  {
    const [pw, ph] = SIZES.panel_coverage;
    const h = 4.95, w = (h * pw) / ph, x = W - MX - w;
    s.addImage({ path: path.join(ASSETS, "panel_coverage.png"), x, y: 1.3, w, h, objectName: "coverage panel", altText: "Observed versus nominal coverage of ±kσ intervals for the standard ensemble, the rescaled ensemble and the global head." });
    caption(s, "Observed vs nominal coverage of μ̄ ± kσ_{tot}; line: mean over 6 targets, band: range. β = 0 + head, seed 0, test set.", x, 6.3, w, 0.65);
    const lw = x - MX - 0.3;
    body(s, ["Calibrated ⇔ pulls are standard normal:"], MX, 1.35, lw, 0.45);
    eq(s, "pull", MX + 0.4, 1.85, 0.85);
    body(s, ["Three ways to combine the members:"], MX, 2.45, lw, 0.45);
    eq(s, "var_a", MX + 0.4, 2.95, 0.8);
    eq(s, "var_ad", MX + 0.4, 3.45, 0.8);
    eq(s, "var_cd", MX + 0.4, 3.9, 0.8);
    body(s, [
      ["s_{t}: one factor per target, fitted on the validation set; σ_{head}: extra network trained with the ensemble", { size: 14 }],
      "(a): 68 % coverage 0.93–1.00, pull width 0.30–0.51 → σ too large by 2–3.5",
      "(a+d): width ≈ 1, but coverage 0.71–0.79 (heavy tails)",
      "(c+d): 0.67–0.72, within 0.04 of nominal",
    ], MX, 4.45, lw, 2.4, { fontSize: 16 });
  }
  s.addNotes("Pull width (a) per target: T 0.30, H2O 0.42, CO2 0.33, CH4 0.35, CO 0.44, NH3 0.51. Inverse-variance weighting (b, not shown) is close for T, CO2, CH4 but over-confident for H2O, CO, NH3 (pull width 1.3-1.5).");

  // ===== 6. Diagnosis =====
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Calibration" });
  s.addText("Diagnosis: each member over-estimates its own σ", { placeholder: "title" });
  booktabs(s, ["quantity", "definition", "expected", "measured (β = 0)"], [
    ["ensemble gain", "RMSE(μ̄) / ⟨RMSE(μ_{i})⟩", "1/√M ≈ 0.32 (indep. errors)", { text: "0.99", bold: true }],
    ["member pull width", "std[(μ_{i} − y)/σ_{i}]", "1", { text: "0.3 – 0.5", bold: true }],
    ["member error correlation", "⟨ρ_{S}(μ_{i} − y, μ_{j} − y)⟩_{i≠j}", "0 (indep. errors)", { text: "0.8 – 0.9", bold: true }],
    ["stat. pull width", "std[(μ_{i} − y)/σ_{stat}]", "1 (posterior samples)", { text: "3.5 – 7.0", bold: true }],
  ], { fontSize: 17, align: ["left", "left", "left", "center"], table: { x: MX, y: 1.4, w: CW, colW: [3.0, 3.9, 3.2, 2.03] } });
  body(s, [
    "The over-wide σ_{tot} is not an averaging effect: the members make nearly identical errors, and every σ_{i} is already 2–3.5 × too large",
    "σ_{stat} ≪ member error: the members agree far more with each other than with the truth → what repulsion is supposed to fix",
    "Hypothesis: σ_{i} is learned from residuals with dropout on (training), which exceed the residuals at evaluation (dropout off) → train without dropout",
  ], MX, 3.65, CW, 2.6);
  s.addNotes("Ranges are over the six targets. Stat pull width per target (beta = 0 + head run): T 3.5, H2O 5.1, CO2 3.7, CH4 4.8, CO 4.0, NH3 7.0. That inverse-variance weighting roughly calibrates T is then a coincidence: its factor of about 1/M happens to be close to the over-estimate.");

  // ===== 7. ENCE =====
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Calibration" });
  s.addText("Per-spectrum calibration: the global σ head", { placeholder: "title" });
  {
    const lw = 5.2;
    eq(s, "ence", MX + 0.3, 1.35, 0.85);
    body(s, [
      "Sort test spectra by predicted σ, B = 15 equal-size bins; σ_{b}: predicted, RMSE_{b}: actual",
      "(a+d) fixes the mean width but not the slope: NH₃ easiest bin has 3 × less error than predicted",
      "(c+d): ENCE 0.12–0.25 vs 0.20–0.50, sharper (median σ_{T} 4.1 → 3.8 K), lowest NLL on all 6 targets",
      "Head alone still 1.1–1.5 × too wide → needs s_{t}",
    ], MX, 2.25, lw, 4.6, { fontSize: 16 });
    const labels = ["T", "H₂O", "CO₂", "CH₄", "CO", "NH₃"];
    s.addChart(
      pres.charts.BAR,
      [
        { name: "(a) standard", labels, values: [0.698, 0.609, 0.668, 0.687, 0.535, 0.558] },
        { name: "(a+d) rescaled", labels, values: [0.353, 0.379, 0.195, 0.421, 0.196, 0.503] },
        { name: "(c+d) global head", labels, values: [0.251, 0.189, 0.12, 0.161, 0.136, 0.21] },
      ],
      sciChart({
        x: 6.1, y: 1.3, w: W - MX - 6.1, h: 5.0,
        barDir: "col", barGrouping: "clustered", barGapWidthPct: 70,
        chartColors: [HEX.accent3, HEX.accent2, HEX.accent6],
        valAxisTitle: "ENCE", valAxisMinVal: 0, valAxisMaxVal: 0.8, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0",
        objectName: "ENCE chart", altText: "Clustered bar chart of ENCE per target: standard 0.54 to 0.70, rescaled 0.20 to 0.50, global head 0.12 to 0.25.",
      })
    );
    caption(s, "ENCE per target (0 = ideal). β = 0 + head, seed 0, test set.", 6.1, 6.35, W - MX - 6.1);
  }
  s.addNotes("Coverage checks sigma on average; ENCE checks whether the model knows which spectra are hard. The reliability diagram of (a+d) is steeper than the diagonal: correct ranking but too weak. The head follows the diagonal much more closely. Only seed 0 so far.");

  // ===== 8. Heavy tails =====
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Calibration" });
  s.addText("Heavy-tailed residuals", { placeholder: "title" });
  booktabs(s, ["quantity", "measured", "Gaussian / ideal"], [
    ["median |μ̄ − y| / RMSE, target T", "2.4 K / 69 K ≈ 0.035", "0.674"],
    ["largest |t| in the Q-Q plot after rescaling (a+d)", "4 – 6  (T: 8)", "≈ 3.5"],
    ["σ_{tot} / RMSE for T, 1000 – 2200 K  (a+d)", "≈ 1.4", "1"],
    ["σ_{tot} / RMSE for T, > 2800 K  (a+d)", "≈ 0.45", "1"],
  ], { fontSize: 17, align: ["left", "center", "center"], table: { x: MX, y: 1.4, w: CW, colW: [6.1, 3.3, 2.73] } });
  body(s, [
    "Narrow core + heavy tails: a single factor s_{t} cannot calibrate all interval sizes → σ must vary per spectrum",
    "σ_{stat} of the plain ensemble does grow where data are sparse: σ_{stat,T} ≈ 1 K at 900 K → ≈ 40 K above 3000 K (2 % of the data)",
    "(c+d) stays close to σ_{tot}/RMSE ≈ 1 in all temperature bins, including hot planets",
  ], MX, 3.65, CW, 2.5);
  s.addNotes("The median error is 20-30 times smaller than the RMSE for all targets. The overall pull width after rescaling is still about 1 because the RMSE in a bin is dominated by the few spectra in the tails. Binning on the true T biases the edge bins for the target T itself.");

  // ===== 9. Repulsion scan =====
  pres.addSection({ title: "Repulsion" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Repulsion" });
  s.addText("Repulsion scan: only log-likelihood space stays stable", { placeholder: "title" });
  {
    const tw = 7.4;
    booktabs(s, ["space", "β = 1", "10^{2}", "10^{3}", "10^{4}", "10^{5}"], [
      ["μ", "−0.007", "−0.002", "−0.009", "+0.17 †", "+2.8 †"],
      ["(μ, log σ²)", "–", "–", "−0.008", "+0.022", "+2.5 †"],
      ["log 𝒩", "–", "–", "−0.019", { text: "−0.13 … −0.14", bold: true, options: { color: HEX.accent4 } }, "+0.46"],
    ], { fontSize: 16, align: ["left", "center", "center", "center", "center", "center"], table: { x: MX, y: 1.4, w: tw, colW: [1.5, 1.0, 1.0, 1.0, 1.65, 1.25] } });
    s.addText(
      rich("Δ⟨val. NLL⟩ of the members w.r.t. β = 0 (−17.746), standardized units; lower is better. Bold: 3 seeds. † broken: a few members predict T ≈ 10^{6} K for 3–8 % of spectra; h follows them (up to 10^{12})."),
      { x: MX, y: 3.25, w: tw, h: 0.85, fontSize: 12, color: C.text2, italic: true, margin: 0, valign: "top", isTextBox: true }
    );
    body(s, [
      "μ and (μ, log σ²): no effect up to 10^{3}, then collapse into outlier members instead of a calibrated spread",
      "log 𝒩: bounded, no outliers up to 10^{5}",
      ["10^{5}: spread × 3–5 (H₂O, CH₄, NH₃), stat. pull width closer to 1, but RMSE +1–6 %, median error +20–30 %, NLL worse", { level: 1 }],
      ["10^{4}: the only improvement (next slide)", { level: 1 }],
    ], MX, 4.25, tw, 2.6, { fontSize: 16 });
    const [pw, ph] = SIZES.panel_repulsion;
    const w = W - MX - (MX + tw + 0.35), h = (w * ph) / pw;
    s.addImage({ path: path.join(ASSETS, "panel_repulsion.png"), x: W - MX - w, y: 1.35, w, h, objectName: "repulsion panel", altText: "Change of the members' validation NLL versus repulsion strength for the three repulsion spaces." });
    caption(s, "Same data as the table (crosses: broken runs).", W - MX - w, 1.4 + h, w);
  }
  s.addNotes("Seed 0 unless noted. In mu space the effective weight beta/N is negligible up to 1e3 and then the repulsion is satisfied by a few members sending a few percent of spectra to absurd values; the median-heuristic bandwidth follows those outliers and stops constraining the bulk.");

  // ===== 10. loglik 1e4 =====
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Repulsion" });
  s.addText("Log-likelihood repulsion at β = 10⁴: a small, consistent gain", { placeholder: "title" });
  {
    const labels = ["μ, 1", "μ, 10²", "μ, 10³", "(μ, log σ²), 10³", "log 𝒩, 10³", "(μ, log σ²), 10⁴", "log 𝒩, 10⁴, seed 0", "log 𝒩, 10⁴, seed 1", "log 𝒩, 10⁴, seed 2"];
    s.addChart(
      pres.charts.BAR,
      [
        { name: "weak repulsion (seed 0)", labels, values: [-0.007, -0.002, -0.009, -0.008, -0.019, 0.022, 0, 0, 0] },
        { name: "log 𝒩, β = 10⁴", labels, values: [0, 0, 0, 0, 0, 0, -0.144, -0.129, -0.131] },
      ],
      sciChart({
        x: MX, y: 1.3, w: 6.9, h: 5.0,
        barDir: "bar", barGrouping: "stacked", barGapWidthPct: 50,
        chartColors: [HEX.accent3, HEX.accent4],
        valAxisTitle: "Δ⟨val. NLL⟩ w.r.t. β = 0", valAxisMinVal: -0.16, valAxisMaxVal: 0.04, valAxisMajorUnit: 0.04, valAxisLabelFormatCode: "0.00",
        catAxisOrientation: "maxMin", catAxisLabelPos: "low",
        objectName: "loglik chart", altText: "Horizontal bars: weak-repulsion runs change validation NLL by −0.019 to +0.022; log-likelihood β = 1e4 by −0.129 to −0.144 in three seeds.",
      })
    );
    caption(s, "Members' validation NLL, standardized units; lower is better.", MX, 6.35, 6.9);
    body(s, [
      "Δ⟨val. NLL⟩ = −0.13 … −0.14 in all 3 seeds; every weakly repulsive run lies within ±0.02",
      "Test set, same sign in every seed:",
      ["RMSE_{T}: −0.2 to −0.3 K", { level: 1 }],
      ["H₂O, CH₄, NH₃: ≈ −1 %", { level: 1 }],
      ["NLL lower for 4–5 of 6 targets", { level: 1 }],
      "σ_{stat} unchanged → acts as a regularizer of the members, not as a source of diversity",
      "Caveat: β = 0 has only one seed so far",
    ], 7.9, 1.4, W - MX - 7.9, 5.4, { fontSize: 17 });
  }
  s.addNotes("Member validation NLL for the three seeds: -17.890, -17.875, -17.877 versus -17.746 at beta = 0. The spread of the weak-repulsion runs (0.02) is a rough proxy for the seed scatter until beta = 0 seeds 1 and 2 exist.");

  // ===== 11. Summary =====
  pres.addSection({ title: "Summary" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Summary" });
  s.addText("Summary and outlook", { placeholder: "title" });
  s.addText("Summary", { x: MX, y: 1.35, w: 5.8, h: 0.45, fontSize: 20, bold: true, color: C.text1, margin: 0, isTextBox: true });
  body(s, [
    "JAX ensemble reproduces PyTorch; error bars 2–3.5 × too wide, already per member",
    "Global σ head + validation rescaling: calibrated on average and per spectrum",
    "Heavy tails require a per-spectrum σ; a global rescaling is not enough",
    "Repulsion: only log-likelihood space at β = 10^{4} helps, slightly, as a regularizer",
  ], MX, 1.9, 5.8, 4.9);
  s.addText("Outlook", { x: 6.95, y: 1.35, w: W - MX - 6.95, h: 0.45, fontSize: 20, bold: true, color: C.text1, margin: 0, isTextBox: true });
  s.addText(
    [
      "β = 0 with seeds 1, 2 (baseline scatter)",
      "log 𝒩 at β = 3·10^{3}, 3·10^{4} (bracket the optimum)",
      "log 𝒩 at β = 10^{4} + global head",
      "Training without dropout (origin of the over-wide σ_{i})",
      "N_{train}, noise and M scans with ≥ 3 seeds → paper",
    ].flatMap((str, i, a) => {
      const r = rich(str);
      r[0].options.bullet = { type: "number", indent: 22 };
      if (i < a.length - 1) r[r.length - 1].options.breakLine = true;
      return r;
    }),
    { x: 6.95, y: 1.9, w: W - MX - 6.95, h: 4.9, fontSize: 18, color: C.text1, valign: "top", margin: 0, paraSpaceAfter: 8, isTextBox: true }
  );
  s.addNotes("Items 1 and 2 are about two hours of GPU time on the RTX 4090.");

  // ===== 12. Backup =====
  pres.addSection({ title: "Backup" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Backup" });
  s.addText("Backup: summary figure from the notebook", { placeholder: "title" });
  {
    const w = CW, h = (w * 980) / 2386;
    s.addImage({ path: FIG, x: MX, y: 1.4 + (5.3 - h) / 2, w, h, objectName: "summary figure", altText: "Slice 002 summary figure: coverage curves, ENCE per target, and change in validation NLL versus repulsion strength." });
  }
  s.addNotes("docs/figures/slice_002_summary.png, exported by notebooks/slice_002_jax_runs.py.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
