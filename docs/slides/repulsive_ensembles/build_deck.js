// Builds repulsive_ensembles.pptx (group talk: intro to uncertainties, then our results; details in backup).
// Run toy_models.py, make_intro_figures.py and make_figures.py first; numbers in the text come from assets/numbers.json,
// assets/intro_numbers.json and docs/RESULTS.md (2026-11-11 ... 25).
// Run: PPTX_SKILL_DIR=<pptx skill dir> NODE_PATH=~/.cache/pptx_build/node_modules node build_deck.js
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.PPTX_SKILL_DIR + "/scripts/apply_theme.js");
const A = path.join(__dirname, "assets");
const SIZES = require(path.join(A, "sizes.json"));
const NUM = require(path.join(A, "numbers.json"));
const INUM = require(path.join(A, "intro_numbers.json"));
const r2 = ([a, b]) => `${a.toFixed(2)}–${b.toFixed(2)}`;
// DECK_OUT: write somewhere else, e.g. while the deck is open in PowerPoint
const OUT = process.env.DECK_OUT || path.join(__dirname, "repulsive_ensembles.pptx");
const THEME = {
  name: "Plain talk", headFontFace: "Calibri", bodyFontFace: "Calibri",
  colors: { dk1: "000000", lt1: "FFFFFF", dk2: "555555", lt2: "EEEEEE", accent1: "2A6FB0", accent2: "C2185B", accent3: "7A7A7A", accent4: "D9780F", accent5: "6F42A8", accent6: "1BAF7A", hlink: "2A6FB0", folHlink: "6F42A8" },
};
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "How sure is my network?";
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
  const [pw, ph] = SIZES[name], dpi = name.startsWith("ieq_") ? 600 : 300;
  slide.addImage({ path: path.join(A, name + ".png"), x, y, w: (pw / dpi) * sc, h: (ph / dpi) * sc, altText: name, objectName: name });
}
function eqc(slide, name, y, sc = 2.0) { // LaTeX equation (600 dpi), centered
  const [pw, ph] = SIZES[name], w = (pw / 600) * sc, h = (ph / 600) * sc;
  slide.addImage({ path: path.join(A, name + ".png"), x: (W - w) / 2, y, w, h, altText: name, objectName: name });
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
  const part = (section, head, sub) => {
    pres.addSection({ title: section });
    const p = pres.addSlide({ masterName: "TITLE", sectionTitle: section });
    p.addText(head, { placeholder: "title" }); p.addText(sub, { placeholder: "body" });
  };
  const src = (str) => text(s, str, MX, 7.05, 11, 0.3, { fontSize: 12, color: C.text2 });
  const toy = "Toy data: 160 points, noise grows with x, nothing between −1.2 and 0.8. Dashed: truth";

  pres.addSection({ title: "Intro" });
  s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Intro" });
  s.addText("How sure is my network?", { placeholder: "title" });
  s.addText([{ text: "Error bars from neural networks, repulsive ensembles, and what happened to ours", options: { breakLine: true } }, { text: "Marco Knipfer, group meeting, November 2026" }], { placeholder: "body" });

  s = slide("Intro", "Plan");
  s.addText(["What “uncertainty” can mean, with examples", "Where the NLL loss comes from", "Ensembles, and why one would let networks repel each other", "How to check an error bar", "Our exoplanet networks: wrong error bars, a suspect, and a surprise"].flatMap((t, i, a) => [{ text: t, options: { bullet: { type: "number", indent: 28 }, breakLine: i < a.length - 1 } }]),
    { x: MX, y: 1.4, w: CW, h: 3.2, fontSize: 24, color: C.text1, valign: "top", margin: 0, paraSpaceAfter: 10, isTextBox: true });
  text(s, "**How to read the plots:** wobbly lines are cartoons, straight lines are computed. Orange = the aleatoric part, blue = the epistemic part (in the parts 1 to 3).", MX, 5.2, CW, 0.9);
  text(s, "Please interrupt. Ask anything.", MX, 6.2, CW, 0.4);

  s = slide("Intro", "A network always answers");
  fig(s, "intro_number", "A network fit to toy data, extrapolating without any warning", { x: MX, y: 1.2, w: 7.4, h: 5.2 });
  list(s, ["Where there are data it does fine", "Where there are none it draws something, with the same confidence. Wrong in the gap, lucky at the edges", "If all I get is one number, I cannot tell the two cases apart", "And on the right the data scatter, but the curve does not tell me how much", "A measurement without an error bar is not a measurement. Same for a network"], 8.4, 1.6, W - MX - 8.4, 4.6, { fontSize: 20 });
  src(toy);

  s = slide("Intro", "So let it predict a distribution instead");
  fig(s, "intro_spectrum", "A simulated transmission spectrum and the predicted distributions for T and water", { x: MX, y: 1.2, w: CW, h: 3.3 });
  list(s, [
    "Our case: transmission spectrum (51 bins) in; temperature and log abundances of H₂O, CO₂, CH₄, CO, NH₃ out",
    "Per target two outputs: μ(x) and σ^{2}(x), read as a Gaussian",
    "Nobody tells the network what σ is. There are no “σ labels” in the training data. So how can it learn it?",
  ], MX, 4.8, CW, 1.9, { fontSize: 20 });
  src("One of our simulated test spectra. Ensemble without dropout, one variance factor per target (see part 5)");
  s.addNotes("Row " + INUM.example_row + " of the test set, runs/2026_11_24_nodropout/out/beta0_seed0, variant (a+d).");

  part("Two kinds", "1.  Two ways of not knowing", "The data are fuzzy, or I have not seen enough of them");

  s = slide("Two kinds", "Both kinds in one picture");
  fig(s, "intro_two_kinds", "Toy fit with aleatoric and epistemic bands", { x: MX, y: 1.1, w: 8.3, h: 4.5 });
  list(s, ["**Aleatoric** (alea = die): even a perfect network could not know better from this x", "**Epistemic** (episteme = knowledge): I could know, I just have not learned it", "First question to ask: would more training data help?", "Far left and far right: even the blue band misses the truth. Nobody guarantees that ten networks extrapolate differently enough"], 9.2, 1.4, W - MX - 9.2, 4.4);
  text(s, "Ten networks with learned σ(x). The next parts explain how the two bands are made.", MX, 5.95, 8.3, 0.4, { fontSize: 14, color: C.text2 });
  src(toy);

  s = slide("Two kinds", "Asking seven experts");
  fig(s, "intro_experts", "Cartoon: experts who agree on being uncertain, and experts who are sure but disagree", { x: MX, y: 1.15, w: CW, h: 4.2 });
  list(s, [
    "Left: aleatoric. All of them studied the case, and all quote the same large error bar",
    "Right: epistemic. Small error bars that contradict each other. They cannot all be right, so the spread is the honest uncertainty",
    "Danger: seven experts from the same school. They agree, and all are wrong",
  ], MX, 5.45, CW, 1.6);

  s = slide("Two kinds", "Examples");
  {
    const line = (pt) => ({ type: "solid", pt, color: "000000" }), no = { type: "none" };
    const rows = [["", "Aleatoric: in the data", "Epistemic: in my head"],
      ["Dice", "fair die: the next roll. A million rolls do not help", "is the die loaded? A million rolls do help"],
      ["Lab", "photon counting noise in one exposure", "detector calibrated with three points only"],
      ["Everyday", "is the bus two or five minutes late today?", "I have never seen the timetable"],
      ["Spectra", "NH₃ so rare that it leaves no trace in the spectrum", "planets hotter than 3000 K: only 2 % of our training set"],
      ["Spectra", "noise on the observed spectrum; two atmospheres with the same spectrum", "a kind of planet that was not in the simulation grid"],
      ["Does it shrink?", "with better data (smaller noise, more bins)", "with more data, roughly like 1/√N"]];
    s.addTable(rows.map((r, i) => r.map((t, j) => ({ text: t, options: { bold: i === 0 || j === 0, color: i === 0 && j === 1 ? "D9780F" : i === 0 && j === 2 ? "2A6FB0" : "000000", border: [i === 0 ? line(1.5) : no, no, i === 0 ? line(0.75) : i === rows.length - 1 ? line(1.5) : i === rows.length - 2 ? line(0.75) : no, no] } }))),
      { x: MX, y: 1.3, w: CW, colW: [1.9, 5.1, 5.13], fontSize: 18, fontFace: "Calibri", margin: [5, 6, 5, 6] });
    text(s, "The border is not sharp: with another wavelength range, “no trace of NH₃” may stop being true. It depends on what I call x.", MX, 6.3, CW, 0.5);
  }

  s = slide("Two kinds", "Test: what happens with more data?");
  fig(s, "intro_moredata", "Toy: sigma_syst stays at the true noise, sigma_stat falls with N", { x: MX, y: 1.15, w: 7.4, h: 5.2 });
  list(s, [
    "Orange: goes to the true noise and stays there",
    "Blue: falls, roughly like 1/√N",
    "But look at grey, the actual error of the ensemble mean: 2.4 to 4.4 times **larger** than blue",
    "Why: all ten networks see the same data, with the same fluctuations. They make the same mistake, so the spread does not show it",
    "Keep this in mind for repulsion",
  ], 8.4, 1.5, W - MX - 8.4, 4.8, { fontSize: 19 });
  src("Toy data, 10 networks each, 3 data sets per N (dots), lines: means. The small-N values are noisy");

  s = slide("Two kinds", "The same thing in our spectra");
  fig(s, "intro_info", "Learned sigmas vs true NH3 abundance and temperature in the test set", { x: MX, y: 1.15, w: CW, h: 4.1 });
  list(s, [
    "NH₃: below about 10^{−8} there is hardly any NH₃ signal; σ_{syst} rises from 0.003 to 0.17 dex. The network noticed by itself",
    "T: both parts get larger above 2000 K. Only 10 % of the training planets are there, so part of it is probably missing data",
    "The actual error (dashed) follows roughly. That is what we want from an error bar",
  ], MX, 5.4, CW, 1.6);
  src("Test set, no dropout, β = 0, seed 0, plain ensemble; medians in 15 bins with equal counts");

  s = slide("Two kinds", "The names are a mess");
  {
    const line = (pt) => ({ type: "solid", pt, color: "000000" }), no = { type: "none" };
    const rows = [["", "learned by σ(x)", "spread of the networks"], ["ML people", "aleatoric, data uncertainty", "epistemic, model uncertainty"], ["Heidelberg (Bahl et al.), this talk", "systematic, σ_{syst}", "statistical, σ_{stat}"], ["our paper draft", "aleatoric", "“systematic” (!)"]];
    s.addTable(rows.map((r, i) => r.map((t, j) => ({ text: rich(t), options: { bold: i === 0, color: "000000", border: [i === 0 ? line(1.5) : no, no, i === 0 ? line(0.75) : i === rows.length - 1 ? line(1.5) : no, no] } }))),
      { x: MX, y: 1.3, w: 11, colW: [4.0, 3.5, 3.5], fontSize: 18, fontFace: "Calibri", margin: [4, 6, 4, 6] });
  }
  list(s, [
    "Our training spectra have **no noise**. So what is “aleatoric” there? What the learned σ collects is then: ambiguous spectra, a network that is too small, training that is not finished. That is why Bahl et al. call it systematic",
    "In the limit of infinite data σ_{stat} vanishes and σ_{syst} reaches a plateau",
  ], MX, 3.5, CW, 1.6);
  text(s, "**Not in either of them: the simulator is wrong.** Star spots, clouds we did not model, instrument effects (real WASP-39b!). All networks learn the same wrong physics and agree happily. No loss function knows about this.", MX, 5.3, CW, 1.2, { fontSize: 20 });

  part("NLL", "2.  Where does the NLL loss come from?", "Likelihood, Bayes, and a minus sign");

  s = slide("NLL", "Maximum likelihood, and done");
  list(s, ["Assume: each y is drawn from a Gaussian, whose mean and width the network predicts. Data points independent:"], MX, 1.25, CW, 0.5);
  eqc(s, "ieq_like", 1.85, 2.2);
  list(s, ["Best network = the one that makes our data most probable. Take −log, products become sums:"], MX, 3.1, CW, 0.5);
  eqc(s, "ieq_log", 3.7, 2.2);
  list(s, [
    "That is the **negative log-likelihood** (NLL) loss. Nothing else goes in",
    "You can do this with any distribution: Poisson counts, Student-t for outliers, mixtures if there are two solutions, a full covariance if targets are correlated",
    "It is the same thing as a χ^{2} fit, except that the error bars are fitted too. Then the normalization log σ can no longer be dropped",
  ], MX, 5.0, CW, 2.0);

  s = slide("NLL", "You have used it all along");
  list(s, ["**MSE** is the NLL if you decide that every point has the same error bar:"], MX, 1.25, CW, 0.4);
  eqc(s, "ieq_mse", 1.75, 2.0);
  list(s, ["**L1 loss** is the NLL of a Laplace distribution (here with learned width b):"], MX, 2.8, CW, 0.4);
  eqc(s, "ieq_lap", 3.25, 2.0);
  list(s, ["Bayes adds a prior on the weights. A Gaussian prior gives L2 regularization, i.e. **weight decay**:"], MX, 4.15, CW, 0.4);
  eqc(s, "ieq_bayes", 4.65, 2.0); 
  eqc(s, "ieq_prior", 5.85, 1.8);

  s = slide("NLL", "The two terms fight about σ");
  fig(s, "intro_nllterms", "The two NLL terms as a function of sigma, and the loss for three residuals", { x: MX, y: 1.15, w: CW, h: 4.2 });
  list(s, [
    "Large σ: “I did not know, sorry” is cheap in the first term but costs log σ in the second",
    "For one point the optimum is σ = |r|. Being too confident costs a lot (left wall), being too modest only a little",
    "If r → 0 the loss goes to −∞: a network that memorizes the training data will claim σ = 0. Watch the validation loss",
  ], MX, 5.45, CW, 1.6);

  s = slide("NLL", "How it learns σ without labels");
  list(s, ["Many training points with similar x. Keep μ fixed, average, look for the minimum:"], MX, 1.3, CW, 0.4);
  eqc(s, "ieq_sopt", 1.95, 2.2);
  list(s, [
    "The network learns **its own mean squared residual** at this x",
    "No labels for σ needed: the residuals are the labels",
    "Good sanity check: if σ is right, (y − μ)^{2}/σ^{2} is 1 on average",
    "**Remember the box.** Half of part 5 is the question: the residual of what, exactly?",
  ], MX, 3.4, CW, 2.6, { fontSize: 20 });

  s = slide("NLL", "MSE against NLL");
  fig(s, "intro_msenll", "The same toy data fitted with MSE and with NLL", { x: MX, y: 1.15, w: CW, h: 4.3 });
  list(s, [
    "MSE gives one error bar (the residual rms): too wide on the left, too narrow on the right",
    "NLL finds out that the right side is noisy",
    "In the gap and beyond the data both are overconfident. σ(x) was never trained there",
  ], MX, 5.55, CW, 1.5);
  src(toy);

  s = slide("NLL", "Small print");
  list(s, [
    "σ^{2} has to be positive. Predict log σ^{2}, or use a softplus (that is what we do). Plus a tiny constant",
    "The gradient for μ is divided by σ^{2}:",
  ], MX, 1.3, CW, 1.1, { fontSize: 20 });
  eqc(s, "ieq_grad", 2.45, 2.2);
  list(s, [
    "Nice: noisy points are ignored automatically",
    "Not so nice: a point that is hard at the start gets a large σ, then nearly no gradient, then stays hard. “β-NLL” by Seitzer et al. is one cure (that β has nothing to do with ours)",
    "A σ that is too small makes the loss explode (the left wall). We see loss spikes early in some runs; suspect: learning rate",
    "Gaussian is an assumption. Our tails are heavier (part 5)",
    "Six separate σ means that correlations between the targets (T against H₂O) are lost",
  ], MX, 3.5, CW, 3.2, { fontSize: 20 });

  part("Ensembles", "3.  Ensembles and repulsion", "How to get the blue band");

  s = slide("Ensembles", "One network does not know what it does not know");
  fig(s, "intro_ensemble", "One network vs ten networks in the data gap", { x: MX, y: 1.15, w: CW, h: 4.3 });
  list(s, [
    "Left: one network, narrow band in the gap. It sees no reason to worry",
    "Right: ten networks, only the random start differs. They all fit the data, and in the gap they disagree",
    "**Deep ensemble** (Lakshminarayanan et al. 2017): use the disagreement as the epistemic uncertainty. Simple",
  ], MX, 5.55, CW, 1.5);
  src(toy);

  s = slide("Ensembles", "The Bayesian version of the story");
  list(s, ["Data do not pick one network. They give a distribution over networks, p(θ|D). Prediction = average over all of them:"], MX, 1.3, CW, 0.5);
  eqc(s, "ieq_pred", 1.9, 2.2);
  list(s, ["Orange: noise of one network, blue: “which network?”. The variance splits in two (law of total variance):"], MX, 3.15, CW, 0.5);
  eqc(s, "ieq_tot", 3.75, 2.1);
  list(s, [
    "Mean of the variances + variance of the means. That is all there is to aleatoric + epistemic",
    "The catch is in the ≈: are my M networks really **samples from p(θ|D)**? For a plain ensemble nobody promises that",
  ], MX, 5.4, CW, 1.4);

  s = slide("Ensembles", "How people get several networks");
  {
    const line = (pt) => ({ type: "solid", pt, color: "000000" }), no = { type: "none" };
    const rows = [["", "Idea", "Good", "Bad"],
      ["MC dropout", "leave dropout on when predicting, run 50 times", "for free", "crude; spread depends on the dropout rate"],
      ["Bayesian NN", "every weight gets a mean and a width, train with KL term", "principled", "twice the weights, usually independent Gaussians only"],
      ["Deep ensemble", "train M times from different starts", "simple, robust", "M × the cost; members may be too similar"],
      ["Repulsive ensemble", "train M together, with a force between them", "samples the posterior (in theory)", "kernel, bandwidth, β, and where to compare"]];
    s.addTable(rows.map((r, i) => r.map((t, j) => ({ text: t, options: { bold: i === 0 || j === 0, color: "000000", border: [i === 0 ? line(1.5) : no, no, i === 0 ? line(0.75) : i === rows.length - 1 ? line(1.5) : no, no] } }))),
      { x: MX, y: 1.4, w: CW, colW: [2.3, 4.2, 2.4, 3.23], fontSize: 18, fontFace: "Calibri", margin: [6, 6, 6, 6] });
    text(s, "We use the last two, with M = 10. All of them can be combined with the learned σ(x) from part 2.", MX, 5.8, CW, 0.5);
  }

  s = slide("Ensembles", "Why repulsion? Networks as particles");
  fig(s, "intro_particles", "Twelve particles in a banana-shaped posterior, with and without repulsion", { x: MX, y: 1.15, w: CW, h: 3.75 });
  list(s, [
    "Grey: posterior of a “network” with two weights. Gradient descent rolls everybody to the top, and then the spread is zero",
    "With a repulsive force they share the space. If the force is right, they are distributed like the posterior",
    "Real networks have many minima, so plain ensembles do not collapse like this. But nothing makes their spread the right one either",
  ], MX, 5.1, CW, 1.8);
  src("Computed: 12 particles, the two update rules of the next slide");

  s = slide("Ensembles", "Where the force comes from");
  list(s, ["Cloud of particles with density q. Move them so that q becomes the posterior p, always in the direction in which the KL divergence falls fastest:"], MX, 1.25, CW, 0.75);
  eqc(s, "ieq_kl", 2.1, 2.05);
  list(s, [
    "Physicists know this: −log p is the potential. The second term is the **pressure of a gas**: entropy keeps it from all falling into the minimum",
    "At equilibrium the two cancel and q = p (temperature 1)",
    "With ten particles we do not know q. Put a bump (kernel) on each of them:",
  ], MX, 3.3, CW, 1.6);
  eqc(s, "ieq_kde", 4.95, 2.05);
  text(s, "So: a push away from each neighbour, strongest for those within about √h.", MX, 6.1, CW, 0.4);
  src("D’Angelo & Fortuin 2021 (2106.11642)");

  s = slide("Ensembles", "Distance between what?");
  fig(s, "intro_permute", "Cartoon: two networks with shuffled hidden neurons compute the same function", { x: MX, y: 1.1, w: 7.6, h: 3.6 });
  list(s, ["Shuffle the hidden neurons: far apart in weight space, but exactly the **same function**", "Repulsion between weights can be satisfied without changing any prediction", "So compare the outputs: f_{i} = what network i says on the current batch"], 8.6, 1.5, W - MX - 8.6, 3.4);
  list(s, [
    "Which output? (1) the means μ,  (2) μ and log σ^{2},  (3) the log-likelihood of each training point (Bahl et al.)",
    "Again: f_{i} is only evaluated **at the training points**",
  ], MX, 5.1, CW, 1.2);

  s = slide("Ensembles", "The loss of a repulsive ensemble");
  eqc(s, "ieq_loss", 1.35, 2.3);
  list(s, [
    "sg = stop-gradient: network i moves away from j, and j does not see it here (it has its own term)",
    "Bandwidth: the typical distance itself:",
    "Why 1/N_{train}? The posterior has N terms from the data but the crowd term only once. We divide everything by N",
    "β = 1 is the Bayesian value. For us 1/N_{train} ≈ 1.5·10^{−5}: a very gentle push. We scanned up to β = 10^{5}",
    "Bahl et al. 2026: β hardly matters above N_{train} ~ 10^{5}. We have 6.8·10^{4}",
  ], MX, 3.4, CW, 2.9, { fontSize: 20 });
  eq(s, "ieq_h", 5.6, 3.8, 1.85);

  s = slide("Ensembles", "What it does in the toy");
  fig(s, "intro_rep_toy", "Toy ensembles without repulsion, with repulsion at the data points, and everywhere", { x: MX, y: 1.15, w: CW, h: 3.75 });
  {
    const t = INUM.toy_spread, f3 = (v) => v.toFixed(3), f2 = (v) => v.toFixed(2);
    list(s, [
      `Compared at the data points (what we do), β = 1: spread in the data ${f3(t.nll[0])} → ${f3(t.rep[0])}; in the gap nearly the same (${f2(t.nll[1])} → ${f2(t.rep[1])})`,
      `Compared everywhere: huge spread in the gap (${f2(t.repgap[1])}): “no idea”. How huge depends on kernel and prior`,
      `Too strong, β = 30 at the data points: spread in the data ${f2(t.rep30[0])}, twice the true noise. The fit is destroyed`,
    ], MX, 5.1, CW, 1.8);
  }
  src(toy + ". μ space, median bandwidth, one seed");

  part("Checking", "4.  Can I trust an error bar?", "Pulls, coverage, and one more");

  s = slide("Checking", "Pulls and coverage");
  fig(s, "intro_pulls", "Pull distributions and coverage for too large, right and too small sigma", { x: MX, y: 1.15, w: CW, h: 4.2 });
  eq(s, "ieq_pull", MX, 5.55, 2.0);
  list(s, [
    "Right error bars: pulls have mean 0 and width 1. Width **below** 1: error bars too wide. Above 1: too narrow",
    "Coverage: in how many cases is the truth inside? For 1σ it should be 68 %",
    "Needs the truth, so it works on simulations, not on WASP-39b",
  ], 2.4, 5.5, W - MX - 2.4, 1.5);

  s = slide("Checking", "Right on average is not enough");
  fig(s, "intro_ence", "Two models with pull width one, only one of them knows easy from hard", { x: MX, y: 1.15, w: CW, h: 4.2 });
  list(s, [
    "Both have pull width 1.00. Blue claims nearly the same σ for easy and hard cases, and is wrong for both",
    "So: sort by the claimed σ, bin, compare with the actual error in each bin. It should follow the diagonal",
    "**ENCE** = mean relative deviation from the diagonal. 0 is perfect",
  ], MX, 5.5, CW, 1.5);
  src("Made-up numbers");

  part("Our story", "5.  Our networks", "A crime story");

  s = slide("Our story", "The problem: our error bars are much too wide");
  fig(s, "fig_problem", "Observed vs nominal coverage, and pull distributions, of the PyTorch deep ensemble", WIDE);
  list(s, [
    "68 % intervals contain **93–100 %** of the truths; pull widths **0.28–0.51** instead of 1",
    "And the ten to fifteen networks hardly differ: σ_{stat}/σ_{syst} = 0.08–0.15",
    "Idea: repulsion → more honest spread → better error bars?",
  ], MX, 5.3, CW, 1.6);
  src("PyTorch ensemble, M = 15, test set. All spectra simulated and noise-free. The JAX version gives the same (backup)");
  s.addNotes("2025_09_10/ensemble_2, re-predicted through the JAX port. N_train = 67768, N_val = 16941, N_test = 21178.");

  s = slide("Our story", "First attempt: repulsion does very little, then it breaks");
  fig(s, "fig_scan", "Change of member validation NLL vs beta for three repulsion spaces", { x: MX, y: 1.2, w: 7.4, h: 5.3 });
  list(s, [
    "Up to β = 10^{3}: nothing",
    "μ and (μ, log σ^{2}): worse, then broken. In μ space some networks run away to T ~ 10^{6} K, and the bandwidth runs after them",
    "Log-likelihood, β = 10^{4}: NLL 0.13–0.14 better, in all 3 seeds. But the spread does not change",
    "Looks like a bit of regularization, but not what we wanted. Why?",
  ], 8.4, 1.5, W - MX - 8.4, 4.8, { fontSize: 19 });
  src("With dropout 0.1. Seed 0, except log-likelihood at 10⁴ (seeds 0–2). y axis linear below 0.2, logarithmic above. Details: backup");

  s = slide("Our story", "The suspect: dropout");
  fig(s, "intro_dropout", "Cartoon: dropout kills neurons in training, all neurons are active in use", { x: MX, y: 1.1, w: CW, h: 3.5 });
  list(s, ["Box from part 2: σ^{2} = mean squared residual. **Of what?** Of the wobbly network, the one being trained:"], MX, 4.75, CW, 0.5);
  eqc(s, "ieq_drop", 5.3, 1.9);
  text(s, "Our data have no noise, so s is small and d can win. Width 0.3–0.5 needs d ≈ 1.6–3.2 s. Testable without any new training: leave dropout on.", MX, 6.3, CW, 0.7);

  s = slide("Our story", "Guilty");
  fig(s, "fig_pulls_dropout", "Pull histograms of the six targets with dropout on and off, compared with a unit Gaussian", TALL);
  list(s, [
    "Same trained networks. Dropout on: width **0.99–1.00**, a perfect Gaussian. Dropout off, as we use them: 0.30–0.52",
    "The networks did nothing wrong. We used the quiet network with the error bars of the wobbly one",
  ], MX, 6.0, CW, 1.0);
  s.addNotes("10 networks of slice 002 (beta0_seed0), 8192 validation spectra, runs/2026_11_24_nodropout/checks/dropout_modes.py. BatchNorm is not the cause: backup.");

  s = slide("Our story", "And it fooled the repulsion as well");
  fig(s, "fig_kernel", "Member spread and kernel bandwidth with and without dropout, training mode vs evaluation", WIDE);
  list(s, [
    "Every network has its own dropout noise. Even two identical networks look different to the kernel",
    "Spread in training 7–9 × the real one; bandwidth h 40 × (μ) and 160 × (log-lik.) larger",
    "So our first scan mostly repelled noise. Its β values do not carry over",
  ], MX, 5.3, CW, 1.7);
  s.addNotes("Bandwidths are medians over batches of 32 of the first 2048 validation spectra (kernel_spread.py).");

  s = slide("Our story", "Without dropout: calibrated, and much better");
  fig(s, "fig_nodrop", "Validation NLL, member pull width and RMSE ratio without dropout, 3 seeds", { x: MX, y: 1.15, w: CW, h: 3.9 });
  list(s, [
    "Only change: dropout = 0. Validation NLL −17.75 → **−27.2** in all 3 seeds, little overfitting",
    "Pulls of single networks: 0.31–0.53 → **0.97–1.04**",
    "RMSE: T −15 %, NH₃ −31 %, CH₄ −28 %, H₂O −40 %, CO₂ −56 %, CO −61 %",
    "Careful: noise-free spectra. With noise dropout may well help again. Not tested",
  ], MX, 5.15, CW, 1.85);
  s.addNotes("runs/2026_11_24_nodropout/out/beta0_seed0..2, M = 10, 123 epochs, only model.dropout = 0 changed. docs/RESULTS.md 2026-11-24.");

  s = slide("Our story", "But the ensemble is still too wide. Now it is the averaging");
  fig(s, "intro_corr", "Error of the mean of M correlated networks, and the expected ensemble pull width", { x: MX, y: 1.1, w: CW, h: 3.7 });
  list(s, ["Errors e_{i} with variance s^{2} and correlation ρ. Averaging helps, but σ_{tot} does not know (it uses the mean of the σ_{i}^{2}):"], MX, 4.95, CW, 0.5);
  eqc(s, "ieq_corr", 5.5, 1.9);
  text(s, "With our ρ (0.45–0.68 for the pulls) it predicts 0.59–0.76, we measure 0.59–0.77. Nothing else is needed (same effect: Bahl et al. 2026).", MX, 6.4, CW, 0.6);
  s.addNotes("Formula vs measured per target (seed 0): T 0.757/0.771, H2O 0.631/0.631, CO2 0.590/0.587, CH4 0.603/0.604, CO 0.619/0.614, NH3 0.671/0.678. The left panel is the idealized formula, the formula values include the measured member pull widths. docs/notes/repulsive_ensembles.tex.");

  s = slide("Our story", "One factor per target repairs it");
  fig(s, "fig_comb", "Pull widths and coverage without dropout", WIDE);
  list(s, [
    "Rescale σ_{tot}^{2} with one number per target, fitted on validation (a+d): coverage **0.67–0.74**, ENCE **0.06–0.15**",
    "With dropout the same trick gave ENCE 0.20–0.50: width fixed, but it could not tell easy from hard",
    "σ_{stat} is still too small: errors of single networks are 1.5–2.6 × the spread. That is the job for repulsion",
    "Not perfect: 0.3–1.0 % beyond 3σ (Gauss: 0.27 %), mean pulls up to 0.32, reason unknown (backup)",
  ], MX, 5.25, CW, 1.8, { fontSize: 17 });

  s = slide("Our story", "Second attempt at repulsion: no");
  fig(s, "fig_scan_nd", "Change of member validation NLL vs beta and sigma_stat over sigma_syst per target, no dropout, log-likelihood and mu space", WIDE);
  list(s, [
    "Log-lik. 10^{2} … 10^{4}: nothing. 3·10^{4}: a little more spread, but the NLL is 0.08 worse. 10^{5}: members break",
    "μ space: 10^{3} typical spread unchanged; 10^{4} runs away again, as with dropout",
    "Rules were fixed beforehand and no run passes. One seed per β, so this is “no visible effect”, not a proof",
    "Possible reading (see toy): compared at the training points, with plenty of data, there is little room. Small N is the next test",
  ], MX, 5.25, CW, 1.8, { fontSize: 17 });
  s.addNotes("runs/2026_11_24_nodropout/out/beta{100,1000,1e4,3e4,1e5}_loglik_seed0, beta{1000,1e4}_mu_seed0. Rules: docs/slices/005; numbers: RESULTS 2026-11-25.");

  {
    const H = NUM.nd_head;
    s = slide("Our story", "An extra network only for the error bar");
    fig(s, "fig_head_nd", "Ensemble pull width and ENCE per target for the variants, no dropout", { x: MX, y: 1.1, w: CW, h: 3.75 });
    list(s, ["The box again. Train σ on the residual **of the ensemble mean** (Bahl et al. 2026):"], MX, 5.0, 9, 0.4);
    eq(s, "eq_head", 9.4, 4.97, 0.75);
    list(s, [
      `With an extra factor per target (c+d): ENCE **${r2(H["c+d"].ence)}** against ${r2(H["a+d"].ence)} for the factor alone (a+d); better in ${H.ence_lower[0]} of ${H.ence_lower[1]} seed × target pairs`,
      `Small but consistent gain (test NLL better in ${H.nll_lower[0]} of ${H.nll_lower[1]}). One factor per target does most of the work`,
      `Head + σ_{stat} without factor (c) is too wide (${r2(H.c.pull)}), head alone slightly too narrow (${r2(H.headonly_pull)}): the residual is probably counted twice`,
    ], MX, 5.5, CW, 1.5, { fontSize: 17 });
    s.addNotes("beta0_gsig_seed0..2 of runs/2026_11_24_nodropout: M = 10 members plus the head, test set. Factors fitted on validation.");
  }

  s = slide("Our story", "Still running: is it the learning rate schedule?");
  {
    const line = (pt) => ({ type: "solid", pt, color: "000000" }), no = { type: "none" };
    const rows = [["β = 0, no dropout", "epochs", "member val. NLL", "loss spikes"], ["reference, seeds 0 / 1 / 2", "123", "−27.19 / −27.22 / −27.20", "seed 0: one, at epoch 7"], ["peak lr 3·10⁻⁴ (instead of 10⁻³), seed 0", "123", "−27.25", "none"], ["10 warmup epochs (instead of 3), seed 0", "130", "−27.28", "none"], ["one more lr cycle, seeds 0–2", "198", "running", ""], ["one long cosine, seed 0", "198", "queued", ""]];
    s.addTable(rows.map((r, i) => r.map((t, j) => ({ text: t, options: { align: j ? "center" : "left", bold: i === 0, color: "000000", border: [i === 0 ? line(1.5) : no, no, i === 0 ? line(0.75) : i === rows.length - 1 ? line(1.5) : no, no] } }))),
      { x: MX, y: 1.4, w: CW, colW: [5.0, 1.3, 3.2, 2.63], fontSize: 18, fontFace: "Calibri", margin: [5, 6, 5, 6] });
  }
  list(s, [
    "Best epochs are the last ones, so the training is not converged",
    "A gentler start removes the spike and gains 0.07–0.09 compared with seed 0 (the three seeds differ by 0.04). **Preliminary:** one seed each, 10 warmup epochs also means 7 epochs more",
    "Longer training could change the spread, too. If it does in 3 seeds, we repeat the repulsion runs",
  ], MX, 4.5, CW, 2.0, { fontSize: 19 });
  src("Status 25 November 2026, 14:40. runs/2026_11_25_lr_schedule");

  pres.addSection({ title: "Summary" });
  s = slide("Summary", "To take home");
  text(s, "In general", MX, 1.25, 5.8, 0.4, { fontSize: 20, bold: true });
  list(s, [
    "Aleatoric: in the data. Epistemic: more data would help. Wrong simulator: in neither",
    "NLL = Gaussian likelihood. It makes σ equal to the rms residual of **whatever is being trained**",
    "Ensemble: mean of the variances + variance of the means",
    "Repulsion: gas pressure, so that the networks sample the posterior",
    "Always look at pulls, coverage, and bins of σ",
  ], MX, 1.8, 5.8, 4.8);
  text(s, "For us", 7.0, 1.25, 5.7, 0.4, { fontSize: 20, bold: true });
  list(s, [
    "Too wide error bars came from dropout",
    "Without: single networks calibrated, RMSE 15–61 % lower",
    "Ensemble: one factor per target fixes the width, the head is slightly better still",
    "Repulsion: no useful effect at full N_{train}",
    "Next: finish lr tests; N_{train} = 1k–30k; noisy spectra, WASP-39b; paper results (they use dropout!)",
  ], 7.0, 1.8, 5.7, 4.8);

  s = slide("Summary", "If you want to read more");
  list(s, [
    "Nix & Weigend 1994: networks that predict their own variance",
    "Kendall & Gal 2017 (1703.04977): aleatoric and epistemic, with many pictures",
    "Lakshminarayanan et al. 2017 (1612.01474): deep ensembles. Short, read this first",
    "Seitzer et al. 2022 (2203.09168): what goes wrong with the NLL",
    "Liu & Wang 2016 (1608.04471): particles with a kernel (SVGD)",
    "D’Angelo & Fortuin 2021 (2106.11642): repulsive ensembles and the gradient flow",
    "Bahl et al. 2025 (2412.12069): learned uncertainties for amplitudes. Closest to our setup",
    "Bahl et al. 2026 (2509.00155): β at large N, averaging σ, the extra σ network",
    "Our own notes with all derivations: docs/notes/repulsive_ensembles.pdf",
  ], MX, 1.3, CW, 5.2, { fontSize: 20 });

  pres.addSection({ title: "Backup" });
  s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Backup" });
  s.addText("Backup", { placeholder: "title" }); s.addText("Details of the runs", { placeholder: "body" });

  s = slide("Backup", "JAX implementation reproduces the PyTorch ensemble");
  fig(s, "fig_port", "Validation NLL of the 10 JAX members vs epoch, ending at the PyTorch value", { x: MX, y: 1.2, w: 6.6, h: 4.6 });
  const line = (pt) => ({ type: "solid", pt, color: "000000" }), no = { type: "none" };
  const rows = [["RMSE", "JAX, M = 10", "PyTorch, M = 15"], ["T [K]", "68.9", "68.7"], ["H₂O [dex]", "0.150", "0.150"], ["CO₂", "0.043", "0.042"], ["CH₄", "0.144", "0.144"], ["CO", "0.044", "0.044"], ["NH₃", "0.241", "0.240"], ["member val. NLL", "−17.746", "−17.745"]];
  s.addTable(rows.map((r, i) => r.map((t, j) => ({ text: t, options: { align: j ? "center" : "left", border: [i === 0 ? line(1.5) : no, no, i === 0 ? line(0.75) : i === rows.length - 1 ? line(1.5) : i === rows.length - 2 ? line(0.75) : no, no] } }))),
    { x: 7.6, y: 1.35, w: 5.1, colW: [1.9, 1.5, 1.7], fontSize: 16, color: "000000", fontFace: "Calibri", margin: [3, 5, 3, 5] });
  list(s, ["Same weights give the same output to 10^{−9} (float64)", "10 members in 32 min, about 3 × faster than one by one", "Same over-wide error bars as PyTorch"], 7.6, 4.75, 5.1, 1.6);
  text(s, "Jumps: learning-rate restarts of the cosine schedule.", MX, 5.95, 6.6, 0.35, { fontSize: 14, color: C.text2 });

  s = slide("Backup", "In μ space the members escape instead of spreading out");
  dropNote(s);
  fig(s, "fig_collapse", "Outlier fraction per member at beta 1e4, and kernel bandwidth vs epoch", WIDE);
  list(s, [
    "β = 10^{4}: 4 of 10 members predict T ~ 10^{6} K for 2.6–3.7 % of the spectra. The bulk is untouched (median error still ≈ 2.7 K)",
    "The median bandwidth follows the outliers (h → 10^{7}, at β = 10^{5} → 4·10^{12}), so the kernel no longer sees the bulk",
    "Log-likelihood space: h stays ≈ 100 and no outliers appear. A fixed or robust h in μ space is untested",
  ], MX, 5.3, CW, 1.7);

  s = slide("Backup", "β = 10⁴ in log-likelihood: better NLL, RMSE gain near the scatter");
  dropNote(s);
  fig(s, "fig_gain", "Member test NLL and ensemble RMSE changes, log-likelihood 1e4 vs weak repulsion runs", WIDE);
  list(s, [
    "Member test NLL: −0.13 to −0.14 in all 3 seeds; the 7 runs with no / weak repulsion scatter by only 0.02",
    "RMSE: clearly better only for CH₄ (0.6–1.3 %); H₂O, CO₂, NH₃ overlap or touch the scatter; T and CO not significant",
    "**Caveat:** all 7 grey runs use seed 0, so the true seed scatter is probably larger. β = 0 with seeds 1, 2 was never run with dropout",
  ], MX, 5.3, CW, 1.7);
  s.addNotes("All changes are relative to the beta = 0, seed 0 run, which itself lies at the upper edge of the grey RMSE scatter for H2O, CO and NH3. The grey T point at -1.1 % is mu, beta = 1e3.");

  s = slide("Backup", "The repulsion does not produce a useful spread");
  dropNote(s);
  fig(s, "fig_diversity", "sigma_stat over sigma_syst and stat pull width per target", WIDE);
  list(s, [
    "β = 10^{4}: σ_{stat} essentially unchanged, so the NLL gain is in the fit of the single members (acts like a regularizer)",
    "β = 10^{5}: σ_{stat}/σ_{syst} × 3.5–4.7 for H₂O, CH₄, NH₃, and stat. pulls move towards 1 (2.4–4.4 instead of 3.1–7.1) …",
    "… but RMSE is 1–6 % worse (except CO) and the NLL is worse too",
  ], MX, 5.3, CW, 1.7);

  s = slide("Backup", "Why too wide? Every single network is already too wide");
  dropNote(s);
  fig(s, "fig_diagnosis", "Pull width of single members and of the ensemble; correlation of member errors", WIDE);
  list(s, [
    "Pull width of single members: 0.31–0.53;  of the ensemble: 0.28–0.51. The combination is not the cause",
    "Members make nearly the same errors (Pearson 0.95–0.99, Spearman 0.78–0.90): averaging gains only 0.4–2 % in RMSE",
    "So each σ_{i} is too large by a factor of about 2–3, and more diversity alone would not fix it",
  ], MX, 5.3, CW, 1.7);
  s.addNotes("beta = 0, seed 0, test set. The right-hand plot has symlog axes (linear within 10 K). This replaces the earlier reading in RESULTS.md (2026-11-11) that averaging sigma^2 misses a factor 1/M.");

  s = slide("Backup", "Confirmed: dropout makes σ too wide");
  fig(s, "fig_modes", "Member pull width with dropout on or off, and training vs validation NLL", WIDE);
  list(s, [
    "Same trained networks, no training: with dropout **on** the pulls have width 0.99–1.00; with dropout off (evaluation) 0.30–0.52",
    "BatchNorm is not the cause (0.32–0.53). The heads learned σ for dropout-noisy residuals; at evaluation that noise is gone",
    "Final training NLL is 2.4 worse than validation NLL (−15.3 vs −17.7). ",
  ], MX, 5.3, CW, 1.7);
  s.addNotes("beta0_seed0 of slice 002, 8192 validation spectra, script runs/2026_11_24_nodropout/checks/dropout_modes.py.");

  s = slide("Backup", "Pulls without dropout: right width, small shift");
  fig(s, "fig_pulls_nodrop", "Pull histograms without dropout for single members and the plain ensemble, compared with a unit Gaussian", TALL);
  list(s, [
    "Single members have the right width, the plain ensemble (a) is too narrow a histogram, i.e. too wide an error bar",
    "The histograms are shifted: mean pull of the (a+d) ensemble 0.08–0.32 for five targets (CO: −0.01 to 0.08), in all 3 seeds. Cause unknown; bias at most 8 % of the RMSE",
  ], MX, 5.9, CW, 1.1, { fontSize: 16 });
  s.addNotes("Seed 0, test set. Mean pulls: docs/RESULTS.md 2026-11-25. A standard deviation does not see the shift.");

  s = slide("Backup", "After the correction: good core, heavy tails");
  fig(s, "fig_pulls_fixed", "Pull histograms of the corrected ensembles on a logarithmic axis, compared with a unit Gaussian", TALL);
  list(s, [
    "Corrected ensembles, (a+d) and (c+d): 0.3–1.0 % of the spectra beyond 3σ with (a+d), a Gaussian allows 0.27 %. Largest |pull| 8–14",
  ], MX, 6.0, CW, 0.9, { fontSize: 17 });
  s.addNotes("Seed 0, test set. The numbers are for (a+d): docs/RESULTS.md 2026-11-25.");

  s = slide("Backup", "With dropout: a separate global σ network also calibrates");
  fig(s, "fig_head", "Coverage, reliability for NH3, and ENCE per target for three variants", { x: MX, y: 1.1, w: CW, h: 3.75 });
  list(s, ["Extra network, trained on the residuals of the ensemble mean (Bahl et al. 2026):"], MX, 5.0, CW, 0.4);
  eq(s, "eq_head", 9.1, 4.97, 0.75);
  list(s, [
    "One validation-fitted factor per target (a+d): mean width right, but 68 % coverage 0.71–0.79, and ENCE 0.20–0.50",
    "Head + factor (c+d): coverage **0.67–0.72**, ENCE **0.12–0.25**. Without the factor the head is 1.1–1.5 × too wide",
    "Dropout 0.1, β = 0, one seed. Without dropout: main part",
  ], MX, 5.5, CW, 1.5, { fontSize: 17 });
  s.addNotes("ENCE: mean over 15 equal-count bins of |predicted sigma - RMSE| / predicted sigma. (a) mean of member variances + spread; (d) variance factor fitted on validation; (c) global head.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
})();
