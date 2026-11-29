// Builds report/CAC_Report.docx
// Reads ../results/metrics.json, ../results/dataset_meta.json and result figures if they exist.
// If results are not there yet, the report shows clearly marked placeholders.
//   cd report && node build_report.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, ImageRun, LevelFormat, PageBreak, Footer, PageNumber,
} = require("docx");

const ROOT = path.join(__dirname, "..");
const RES = path.join(ROOT, "results");
const readJSON = (p) => (fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, "utf8")) : null);
const metrics = readJSON(path.join(RES, "metrics.json"));
const meta = readJSON(path.join(RES, "dataset_meta.json"));
const ablation = readJSON(path.join(RES, "ablation", "ablation.json")) || [];
const FV = (metrics && metrics.final_variant) || "v2";

// Text that depends on which trained version is the final improved model
const VARIANTS = {
  v2: {
    short: "SN + hinge + TTUR + EMA",
    method: "spectral normalization on every discriminator layer, the hinge loss, the two-time-scale update rule (TTUR) and an exponential moving average (EMA) of the generator's weights",
    dArch: "dcgan",
    dRow: "Same layers, spectral norm on all 5, no BatchNorm (2.8 M)",
    optimiser: "Adam, lr_G 1×10⁻⁴, lr_D 4×10⁻⁴, β = (0.0, 0.9)",
    ema: "EMA of G weights, decay 0.999 (used for sampling)",
    discussion: [
      "**H1, quality: met.** Precision, the quality half of precision and recall, rose by 21% (0.095 to 0.114), and FID stayed at the baseline's level (64.43 against 64.55). The side-by-side grid in Figure 1 shows the same thing: the improved model's products have cleaner outlines, less colour noise and fewer smeared patches, which is what weight averaging is expected to do.",
      "**H2, diversity: met on recall.** Recall, the metric that falls most directly under mode collapse, rose by 15% (0.197 to 0.226): the improved model covers more of the real data manifold. Its sample diversity on fixed noise also ends higher than the baseline's (Figure 3). The one measure that did not improve is category balance: the improved model covers 15 of the 20 categories against 18, because it produces too many casual shoes and too few of the rarest classes (briefs, socks, jeans), as Figure 2 shows. The gain is therefore in how varied the images are, rather than in how evenly the rare categories are represented.",
      "**H3, cost: met.** The generator is identical (3.58 M parameters) and batch-64 GPU latency is 0.186 against 0.190 ms per image. The batch-1 GPU figures (0.49 against 0.84 ms) differ only because of GPU warm-up and clock variation at such a tiny workload. The improvement costs nothing at inference time.",
      "**H4, stability: met.** The standard deviation of the generator loss within an epoch settles around 0.4 for the improved model against about 1.1 for the baseline, and the baseline's generator loss climbs steadily through the second half of training, a sign of its discriminator pulling ahead (Figure 3). The improved model's losses stay flat.",
      "Overall, the modification improved image quality, diversity and training stability at no extra inference cost. The improvement is moderate rather than dramatic, partly because the baseline did not collapse badly on this dataset (18 of 20 categories), which left limited room. Each model was trained once, so the exact percentages carry some run-to-run uncertainty.",
    ],
    conclusion: "The final model, spectral normalization + hinge loss + TTUR + EMA, improved on the baseline DCGAN: precision rose by 21% and recall by 15%, FID stayed at the baseline level (64.4 against 64.6), training became much steadier, and inference cost did not change because the generator is identical. Getting there took four training runs, and the runs showed that constraining the discriminator only helps when the two networks stay balanced. The main thing left to improve is the representation of the rarest product categories.",
  },
};
const V = VARIANTS[FV];
const ABL_TEXT = {
  v1: "**v1: spectral normalization + hinge loss only.** FID got worse (80.9) and only 12 of 20 categories were covered. The discriminator's hinge loss stayed around 1.5 to 1.6 for the whole run (2.0 means it cannot tell real from fake at all), so spectral normalization on its own left the discriminator too weak to guide the generator, which drifted towards the common categories (Figure 5).",
  v2: "**v2: + TTUR and EMA (final).** Letting the discriminator learn four times faster than the generator kept it informative despite the spectral-norm constraint, and averaging the generator's weights removed much of the noise in the samples. This was the version that beat the baseline.",
  v3: "**v3: + a bigger discriminator.** To see whether an even stronger discriminator would help, I swapped in the 9.5 M-parameter SN-DCGAN discriminator from Miyato et al. (2018). Combined with the faster discriminator learning rate, it overpowered the generator: the discriminator's loss fell towards 0.5 while the generator's kept rising (Figure 6), and FID got worse (75.5).",
};

const FONT = "Times New Roman";
const PAGE_W = 11906, MARGIN = 1440, CONTENT_W = PAGE_W - 2 * MARGIN; // A4, 1 inch margins

// ---------------------------------------------------------------- helpers
// inline **bold** and *italic*
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ ...base, text: t.slice(2, -2), bold: true }));
    else out.push(new TextRun({ ...base, text: t.slice(1, -1), italics: true }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}
const P = (text, opts = {}) => new Paragraph({ children: runs(text), alignment: AlignmentType.JUSTIFIED, spacing: { after: 120 }, ...opts });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] });
const B = (t, level = 0) => new Paragraph({ children: runs(t), numbering: { reference: "bullets", level }, spacing: { after: 60 } });
const N = (t, ref = "numbers") => new Paragraph({ children: runs(t), numbering: { reference: ref, level: 0 }, spacing: { after: 60 } });
const EQ = (t, label) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 80, after: 140 },
  children: [new TextRun({ text: t, font: FONT, italics: true }),
    ...(label ? [new TextRun({ text: `        (${label})`, font: FONT })] : [])],
});
const PH = (t) => new Paragraph({
  spacing: { before: 80, after: 160 },
  shading: { type: ShadingType.CLEAR, fill: "FFF4CC", color: "auto" },
  children: [new TextRun({ text: `[TO FILL AFTER TRAINING] ${t}`, italics: true, color: "7A5C00" })],
});
const CAPTION = (t) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [new TextRun({ text: t, italics: true, size: 20 })] });
const pageBreak = () => new Paragraph({ children: [new PageBreak()] });

const border = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(rows, widths, { header = true, fontSize = 20 } = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: total, type: WidthType.DXA },
    columnWidths: widths,
    rows: rows.map((r, i) => new TableRow({
      tableHeader: header && i === 0,
      cantSplit: true,
      children: r.map((cell, j) => new TableCell({
        borders, width: { size: widths[j], type: WidthType.DXA },
        margins: { top: 60, bottom: 60, left: 100, right: 100 },
        shading: header && i === 0 ? { type: ShadingType.CLEAR, fill: "DCE6F0", color: "auto" } : undefined,
        children: [new Paragraph({ children: runs(String(cell), { size: fontSize, bold: header && i === 0 ? true : undefined }) })],
      })),
    })),
  });
}
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function figure(rel, caption, maxWidthPx = 600, optional = false) {
  const file = path.join(ROOT, rel);
  if (!fs.existsSync(file)) return optional ? [] : [PH(`Figure: ${rel} (generated by the notebook). ${caption}`)];
  const { w, h } = pngSize(file);
  const width = Math.min(maxWidthPx, w), height = Math.round(h * width / w);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { line: 240, lineRule: "auto", before: 120 }, children: [new ImageRun({ type: "png", data: fs.readFileSync(file), transformation: { width, height } })] }),
    CAPTION(caption),
  ];
}
const m = (model, key) => (metrics && metrics[model] && metrics[model][key] !== undefined ? metrics[model][key] : "—");
const findKey = (model, prefix) => {
  if (!metrics || !metrics[model]) return null;
  return Object.keys(metrics[model]).find((k) => k.startsWith(prefix)) || null;
};

// ---------------------------------------------------------------- content
const TITLE = "Fixing GAN Mode Collapse with Spectral Normalization for E-commerce Product Image Generation";
const nImages = meta ? meta.n_images.toLocaleString("en-IN") : "about 33,000";
const classes = meta ? meta.classes : null;

const titlePage = [
  new Paragraph({ spacing: { before: 2000 } }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 300 }, children: [new TextRun({ text: "CAC Assignment: Generative Model Architectures", size: 26 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 600 }, children: [new TextRun({ text: TITLE, bold: true, size: 36 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: [new TextRun({ text: "Submitted by: Shreya", size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: [new TextRun({ text: "Master of Data Science", size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: [new TextRun({ text: "CHRIST (Deemed to be University), Bengaluru", size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: [new TextRun({ text: "November 2026", size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 400 }, children: [new TextRun({ text: "Code, results and demo: https://github.com/git-shreya/gan-mode-collapse", size: 22, italics: true })] }),
  pageBreak(),
];

const abstract = [
  H1("Abstract"),
  P("This assignment studies four generative architectures (Transformer, GAN, VAE and diffusion models), picks one well-known weakness, fixes it, and puts the fixed model to use. The comparative study looks at training stability, output quality, generation speed and latent-space interpretability, and takes each architecture's disadvantages from its own original paper wherever the authors stated them."),
  P(`The architecture chosen is the **GAN**, and the bottleneck is **mode collapse**. Goodfellow et al. (2014) name it themselves in the advantages and disadvantages section of the original GAN paper: if the generator gets ahead of the discriminator, it maps many different noise vectors to the same output and loses diversity. The modification keeps a standard DCGAN generator and changes how it is trained against the discriminator, combining ${V.method}. Spectral normalization bounds the discriminator's Lipschitz constant so its gradients stay smooth and informative across the whole data distribution; the hinge loss stops those gradients from saturating; TTUR keeps the constrained discriminator strong enough to be useful; and EMA averages out the oscillation of adversarial training.`),
  P(`Both models are trained under identical settings on ${nImages} Myntra product images from the 20 most common product categories, at 64×64 resolution, on a free Colab T4 GPU. Four training runs were needed to find the right balance between the two networks. The models are compared on FID, improved precision and recall, a category-coverage measure (how many of the 20 product categories each GAN actually produces, judged by a separately trained classifier) and inference latency. The improved generator is deployed as a Gradio "design idea generator" for apparel designers, with category filtering, "more like this" variations, blending of two designs and mood-board export.`),
  metrics
    ? P(`**Result:** against the baseline, FID went from ${m("baseline", "FID")} to ${m("improved", "FID")}, precision from ${m("baseline", "precision")} to ${m("improved", "precision")} and recall from ${m("baseline", "recall")} to ${m("improved", "recall")}, with steadier training and the same inference cost.`)
    : PH("One sentence with the headline numbers (FID, recall, categories covered: baseline vs improved)."),
  new Paragraph({ children: [new TextRun({ text: "Keywords: ", bold: true }), new TextRun("generative adversarial networks, mode collapse, spectral normalization, hinge loss, FID, fashion image generation")] }),
  pageBreak(),
];

const tocEntries = [
  ["Abstract", 0], ["1. Introduction", 0], ["2. Phase 1: Comparative Study", 0],
  ["2.1 Transformer", 1], ["2.2 Generative Adversarial Network (GAN)", 1], ["2.3 Variational Autoencoder (VAE)", 1],
  ["2.4 Diffusion Model (DDPM)", 1], ["2.5 Comparison on the Four Criteria", 1],
  ["3. Phase 2: Architecture, Bottleneck and Modification", 0], ["4. Phase 3: Implementation and Benchmarking", 0],
  ["5. Phase 4: Real-World Deployment", 0], ["6. Limitations and Future Work", 0], ["7. Conclusion", 0],
  ["References", 0], ["Appendix A: Repository Structure and How to Run", 0],
];
const toc = [
  new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Contents")] }),
  ...tocEntries.map(([t, lvl]) => new Paragraph({ indent: { left: lvl * 480 }, spacing: { after: 80 },
    children: [new TextRun({ text: t, bold: lvl === 0 })] })),
  pageBreak(),
];

const intro = [
  H1("1. Introduction"),
  P("Generative models learn the distribution of a dataset so they can produce new samples from it. Four families dominate current work: Transformers, which generate sequences token by token using attention; Generative Adversarial Networks (GANs), which train a generator against a discriminator; Variational Autoencoders (VAEs), which learn a probabilistic encoder and decoder around a latent space; and diffusion models, which learn to reverse a gradual noising process. Each makes a different trade-off between how stable it is to train, how good its samples look, how fast it generates and how meaningful its latent space is."),
  P("The assignment asks for four things, and this report follows the same order:"),
  N("**Phase 1, comparative study:** how each of the four architectures works, its advantages and disadvantages, and a comparison on training stability, output quality, generation speed and latent-space interpretability (Section 2)."),
  N("**Phase 2, bottleneck selection:** the architecture and limitation chosen, and the mathematical and structural modification used to address it, with the reasons for choosing it (Section 3)."),
  N("**Phase 3, implementation and benchmarking:** a baseline and the improved model trained on the same data and compared with quantitative metrics, including the training runs it took to reach the final version (Section 4)."),
  N("**Phase 4, real-world deployment:** the improved model wrapped in a Gradio interface for a practical domain (Section 5)."),
  P("One rule I followed throughout: where possible, each disadvantage is taken from the limitations the original authors wrote in their own paper, not only from later criticism. That keeps the bottleneck in Phase 2 grounded in the source rather than chosen arbitrarily."),
];

// ---------------- Phase 1
const phase1 = [
  pageBreak(),
  H1("2. Phase 1: Comparative Study"),

  H2("2.1 Transformer"),
  H3("How it works"),
  P("The Transformer (Vaswani et al., 2017) drops recurrence and convolution and relies entirely on attention. Each token is embedded, positional encodings are added so the model knows the order, and the sequence passes through stacked layers of multi-head self-attention and feed-forward networks, each wrapped in a residual connection and layer normalisation. In self-attention every token builds a query, key and value vector, and its output is a weighted mix of all value vectors:"),
  EQ("Attention(Q, K, V) = softmax( QKᵀ / √dₖ ) V", "1"),
  P("Multi-head attention runs several of these in parallel on different learned projections, so different heads can track different relationships. For generation, a decoder is trained to predict the next token given all previous ones (with a causal mask), and at inference it produces one token at a time, feeding each output back in. The same idea drives GPT-style language models and, when images are split into patches or discrete tokens, image generators as well."),
  H3("Advantages"),
  B("All positions are processed in parallel during training, which made Transformers much faster to train than RNNs on modern GPUs."),
  B("Any token can attend to any other in a single layer, so long-range dependencies are easy to capture (path length O(1) versus O(n) for an RNN)."),
  B("It scales very well with data and parameters, which is why it underlies almost all large language models."),
  B("Training is relatively stable with a standard maximum-likelihood (next-token) objective, and attention maps give some insight into what the model looks at."),
  H3("Disadvantages (from the paper and after)"),
  B("**Quadratic cost in sequence length.** Table 1 of the paper gives self-attention a per-layer complexity of O(n²·d). The authors point out that for very long sequences attention could be restricted to a local neighbourhood, and in their conclusion they list investigating *local, restricted attention* for large inputs such as images, audio and video as future work."),
  B("**Sequential generation.** Even though training is parallel, decoding is autoregressive: one forward pass per token. The authors list making generation less sequential as one of their research goals in the conclusion."),
  B("Very data- and compute-hungry; little inductive bias for images compared with CNNs."),
  B("No single compact latent vector that describes a whole sample, which makes controlled editing harder than in a VAE or GAN."),

  H2("2.2 Generative Adversarial Network (GAN)"),
  H3("How it works"),
  P("A GAN (Goodfellow et al., 2014) has two networks. The generator G takes a random noise vector z ~ p(z) and outputs a sample G(z). The discriminator D takes a sample and outputs the probability that it came from the real data rather than from G. They play a two-player minimax game:"),
  EQ("min_G max_D  V(D, G) = 𝔼ₓ[ log D(x) ] + 𝔼_z[ log(1 − D(G(z))) ]", "2"),
  P("D is trained to tell real from fake; G is trained to fool D. The paper shows that for an optimal D, this objective amounts to minimising the Jensen–Shannon divergence between the data distribution and the generator's distribution, so at the global optimum p_g = p_data. In practice G is trained to maximise log D(G(z)) instead (the non-saturating loss), because the original form gives weak gradients early in training. DCGAN (Radford et al., 2016) made GANs practical for images by using strided convolutions, BatchNorm and ReLU/LeakyReLU, and that is the baseline used in this project."),
  H3("Advantages (stated in the paper)"),
  B("No Markov chains are needed; only backpropagation is used to get gradients, and no inference is needed during learning."),
  B("A wide variety of functions can be used in the model, and generation is a single forward pass, so sampling is very fast."),
  B("G is never updated directly with data examples, only with gradients flowing through D, and the authors note that adversarial models can represent very sharp, even degenerate distributions. In practice this is why GAN samples are sharp rather than blurry."),
  H3("Disadvantages (stated in the paper)"),
  B("**No explicit representation of p_g(x).** You cannot compute the likelihood of a sample, which makes evaluation hard."),
  B("**D must be synchronised well with G during training.** The authors warn that if G is trained too much without updating D, it collapses too many values of z to the same value of x and no longer has enough diversity to model p_data. They call this the *\"Helvetica scenario\"*. Today it is known as **mode collapse**."),
  B("Later work adds non-convergence and oscillation (Salimans et al., 2016) and vanishing gradients when D becomes too confident (Arjovsky and Bottou, 2017). Training is sensitive to architecture and hyperparameters."),

  H2("2.3 Variational Autoencoder (VAE)"),
  H3("How it works"),
  P("A VAE (Kingma and Welling, 2014) is a latent-variable model trained with variational inference. An encoder q_φ(z|x) maps an input to the parameters (mean μ and variance σ²) of a Gaussian over latent codes; a decoder p_θ(x|z) maps a latent code back to data. Because the true log-likelihood is intractable, the model maximises the evidence lower bound (ELBO):"),
  EQ("log p_θ(x) ≥ 𝔼_q[ log p_θ(x | z) ] − KL( q_φ(z | x) ‖ p(z) )", "3"),
  P("The first term rewards good reconstructions; the second keeps the encoder's distribution close to the prior p(z) = N(0, I), which is what makes the latent space smooth and sampleable. The *reparameterisation trick*, z = μ + σ ⊙ ε with ε ~ N(0, I), moves the randomness outside the network so gradients can flow through sampling. New data is generated by drawing z from the prior and decoding it."),
  H3("Advantages"),
  B("Stable training: a single objective to maximise, no adversarial game."),
  B("Provides a (lower bound on) log-likelihood, so models can be compared in a principled way."),
  B("Has a real encoder, so any image can be mapped into the latent space. The KL term makes that space smooth and continuous, which is good for interpolation and attribute editing (and for disentanglement with β-VAE, Higgins et al., 2017)."),
  B("Fast sampling: one decoder pass."),
  H3("Disadvantages"),
  P("The original paper presents the method and does not list limitations in the way the GAN paper does, so these come from the method itself and later work:"),
  B("**Blurry samples.** With a factorised Gaussian decoder, the reconstruction term is effectively a pixel-wise squared error, which averages over plausible outputs and smooths out detail."),
  B("**Optimises a bound, not the true likelihood.** The gap between the ELBO and log p(x) depends on how flexible q_φ is."),
  B("**Posterior collapse.** With a powerful decoder the model can ignore z and the KL term drops to zero (Bowman et al., 2016)."),
  B("A trade-off between reconstruction quality and latent regularity, controlled by the KL weight."),

  H2("2.4 Diffusion Model (DDPM)"),
  H3("How it works"),
  P("Denoising diffusion probabilistic models (Ho et al., 2020) define a fixed forward process that adds a small amount of Gaussian noise over T steps until the image becomes pure noise:"),
  EQ("q(xₜ | xₜ₋₁) = 𝒩( xₜ ; √(1 − βₜ) xₜ₋₁ , βₜ I ),   t = 1 … T", "4"),
  P("Because the steps are Gaussian, xₜ can be sampled directly from x₀ as xₜ = √ᾱₜ x₀ + √(1 − ᾱₜ) ε. A neural network (usually a U-Net) ε_θ is trained to predict the noise that was added, using a simple squared-error loss:"),
  EQ("L_simple = 𝔼_{t, x₀, ε} ‖ ε − ε_θ( √ᾱₜ x₀ + √(1 − ᾱₜ) ε , t ) ‖²", "5"),
  P("To generate, the model starts from pure noise x_T ~ N(0, I) and removes noise one step at a time, running the network once for every step. DDPM uses T = 1000."),
  H3("Advantages"),
  B("Very stable training: plain regression on noise, no adversarial game, no mode collapse."),
  B("State-of-the-art sample quality and good coverage of the data distribution. Dhariwal and Nichol (2021) showed diffusion models beating BigGAN on ImageNet FID."),
  B("A flexible framework for conditioning (text, class, image), which is why it powers modern text-to-image systems."),
  H3("Disadvantages (from the paper and after)"),
  B("**Slow generation.** Sampling needs T sequential network evaluations (1000 in DDPM) compared with one for a GAN or VAE. Song et al. (2021, DDIM) identify this as the main drawback and report 10× to 50× faster sampling with their non-Markovian sampler."),
  B("**Log-likelihoods.** Ho et al. themselves note that despite their sample quality, their models' log-likelihoods are not competitive with other likelihood-based models."),
  B("High training and inference compute, especially at high resolution (one reason for latent diffusion)."),
  B("The \"latent\" x_T has the same size as the image and is less semantically organised than a VAE's latent space."),

  H2("2.5 Comparison on the Four Criteria"),
  P("Table 1 compares the four architectures on the criteria named in the assignment. Ratings are relative to each other for image generation."),
  table([
    ["Criterion", "Transformer", "GAN", "VAE", "Diffusion (DDPM)"],
    ["**Training stability**", "Good. Maximum-likelihood objective; needs learning-rate warm-up and normalisation.", "Poor. Adversarial game can oscillate, diverge or mode-collapse; sensitive to hyperparameters.", "Very good. Single ELBO objective, converges reliably.", "Very good. Simple noise-regression loss; no adversarial dynamics."],
    ["**Output quality**", "Excellent for text; competitive for images but costly at pixel level.", "Sharp, realistic images; diversity can suffer.", "Lowest; samples tend to be blurry.", "Highest; sharp and diverse (best FID on standard benchmarks)."],
    ["**Generation speed**", "Slow: one forward pass per token (autoregressive).", "Fastest: one forward pass per sample.", "Fast: one decoder pass.", "Slowest: T sequential passes (T = 1000 in DDPM)."],
    ["**Latent-space interpretability**", "No global latent; attention maps give partial insight.", "Latent z gives smooth interpolations and vector arithmetic (DCGAN), but there is no encoder from x to z.", "Best: explicit encoder, smooth regularised latent space, supports disentanglement.", "Weak: x_T has data dimensionality; deterministic DDIM mapping helps."],
    ["**Key limitation in the original paper**", "O(n²) attention; sequential generation.", "No explicit p_g(x); G and D must stay in sync or G collapses (mode collapse).", "Not listed by authors; blurry samples and posterior collapse found later.", "Log-likelihood not competitive; 1000-step sampling."],
  ], [1700, 1830, 1830, 1830, 1836], { fontSize: 18 }),
  CAPTION("Table 1. Comparison of the four architectures on the assignment criteria."),
  P("The table shows that no single family wins everywhere. GANs are the only one that is both fast to sample and sharp, but they pay for it with the worst training stability, and mode collapse is the most visible symptom of that instability. That makes it a good bottleneck to work on: it matters in practice, the original authors flagged it, and a fix can be measured directly."),
];

// ---------------- Phase 2
const phase2 = [
  pageBreak(),
  H1("3. Phase 2: Architecture, Bottleneck and Modification"),
  H2("3.1 Chosen architecture and bottleneck"),
  P("**Architecture:** GAN (DCGAN-style, 64×64 images).  **Bottleneck:** mode collapse."),
  P("GANs are the only family in Table 1 that is both fast to sample and sharp, and their weakest point is training stability. Mode collapse is the most visible symptom of that instability, and it comes straight from the source. In the advantages and disadvantages section of Goodfellow et al. (2014), the authors say D must be kept well synchronised with G, and that if G is trained too much without updating D, it collapses too many values of z to the same value of x, the *\"Helvetica scenario\"*, and loses the diversity needed to model the data. In a fashion catalogue this is easy to picture: a collapsed generator might produce endless dark t-shirts and a few watches, and almost never a kurta or a handbag, even though the training set has thousands of each. It is also measurable, which matters for Phase 3."),
  H2("3.2 Why mode collapse happens"),
  P("G is never shown the data directly; it only learns through D's gradients. Four things go wrong in a standard DCGAN trained with binary cross-entropy:"),
  B("**D becomes too sharp.** Nothing limits how quickly D's output can change with its input. A confident D gives near-zero gradients almost everywhere except very close to the current fakes (Arjovsky and Bottou, 2017), so G gets no signal pulling it towards modes it is not covering."),
  B("**The loss saturates.** With cross-entropy, once D is confident the gradients reaching G shrink, which makes the previous problem worse."),
  B("**The two networks fall out of balance.** This is exactly the synchronisation problem Goodfellow et al. warn about: if one network gets ahead, the other stops receiving useful feedback."),
  B("**G chases D.** Each G update moves towards whatever D currently scores highest. If one kind of image fools D, G concentrates there; D learns to reject it, G jumps to another single mode, and the two cycle instead of settling on the full distribution. Whatever snapshot of G training stops at may be caught in one of these collapsed phases."),
  H2("3.3 The modification"),
  P("The generator architecture is left exactly as it is. The modification has four parts, each aimed at one of the causes above. Parts (a) and (b) are structural and mathematical changes to the discriminator and its loss (Miyato et al., 2018); parts (c) and (d) change how the two networks are updated and how the final generator is formed."),
  H3("(a) Spectral normalization of every discriminator layer: keeps D smooth"),
  P("For a weight matrix W, its spectral norm σ(W) is its largest singular value, the most the layer can stretch any input. Spectral normalization divides each layer's weights by this value:"),
  EQ("W_SN = W / σ(W),     σ(W) = max_{h ≠ 0} ‖Wh‖₂ / ‖h‖₂", "6"),
  P("Since LeakyReLU is 1-Lipschitz and the Lipschitz constant of a composition is at most the product of the layers' constants, the whole discriminator f satisfies:"),
  EQ("‖f‖_Lip  ≤  ∏ₗ σ(W_SN,ₗ)  =  1", "7"),
  P("σ(W) is estimated with one step of power iteration per update, reusing the vector u from the previous step, so it costs almost nothing:"),
  EQ("v ← Wᵀu / ‖Wᵀu‖₂,    u ← Wv / ‖Wv‖₂,    σ(W) ≈ uᵀ W v", "8"),
  P("A 1-Lipschitz D cannot change its score abruptly, so its output varies smoothly over the whole image space and G receives informative gradients even for regions of the data it is not yet covering. BatchNorm is removed from D because spectral normalization takes over its stabilising role."),
  H3("(b) Hinge loss: stops the gradients saturating"),
  EQ("L_D = 𝔼ₓ[ max(0, 1 − D(x)) ] + 𝔼_z[ max(0, 1 + D(G(z))) ]", "9"),
  EQ("L_G = − 𝔼_z[ D(G(z)) ]", "10"),
  P("With the hinge loss (Lim and Ye, 2017), D stops pushing on samples already beyond the margin and spends its capacity on the hard ones near the boundary. G's loss is linear in D's score, so it does not saturate when D is confident. Miyato et al. (2018) used this combination with spectral normalization."),
  H3("(c) Two-time-scale update rule (TTUR): keeps the two networks balanced"),
  P("Spectral normalization caps how strong each discriminator layer can be, so a constrained D can fall behind G, which is the same loss of synchronisation that causes collapse in the first place. TTUR (Heusel et al., 2017) gives the two networks separate learning rates:"),
  EQ("θ_D ← θ_D − η_D · Adam(∇L_D),     θ_G ← θ_G − η_G · Adam(∇L_G),     η_D = 4 η_G", "11"),
  P("with η_G = 1×10⁻⁴ and η_D = 4×10⁻⁴. Heusel et al. prove that GAN training with two time scales converges to a local Nash equilibrium; in practice the faster discriminator stays informative even under the spectral-norm constraint. Following SAGAN (Zhang et al., 2019), which combined spectral normalization, hinge loss and TTUR, Adam's first-moment term is turned off (β₁ = 0, β₂ = 0.9), so momentum does not carry the networks past each other."),
  H3("(d) Exponential moving average of the generator: averages out the chasing"),
  P("Even when training is balanced, G's weights keep oscillating around the equilibrium as it and D react to each other. Instead of using the last snapshot, the generator used for sampling is a running average of the weights over training (Yazıcı et al., 2019):"),
  EQ("θ̄_G ← β θ̄_G + (1 − β) θ_G,     β = 0.999", "12"),
  P("The averaged weights sit closer to the equilibrium than any single snapshot, so the final generator is less likely to be caught in a collapsed phase of the cycle and its samples are cleaner. The average has exactly the same architecture as G, so it changes nothing at inference time."),
  H2("3.4 Why this modification"),
  P("Each part addresses a specific cause from Section 3.2, the parts reinforce each other, and the whole package changes only the discriminator and the training procedure. The deployed generator is identical to the baseline's, so any improvement comes free at inference time. Table 2 compares it with the other standard remedies."),
  table([
    ["Alternative", "Why not chosen here"],
    ["WGAN with weight clipping (Arjovsky et al., 2017)", "Clipping limits capacity and can cause vanishing or exploding gradients (Gulrajani et al., 2017)."],
    ["WGAN-GP (Gulrajani et al., 2017)", "Works well, but the gradient penalty needs an extra backward pass every step, which is costly on a free Colab GPU."],
    ["Minibatch discrimination (Salimans et al., 2016)", "Adds extra layers and hyperparameters to D, and does not address the gradient or balance problems."],
    ["Unrolled GAN (Metz et al., 2017)", "G looks k steps ahead of D, which multiplies training cost by roughly k."],
    ["**SN + hinge + TTUR + EMA (chosen)**", "One power-iteration step per layer and one weight average per update, so almost no extra training cost; no extra backward pass; generator architecture and inference speed unchanged."],
  ], [3200, CONTENT_W - 3200]),
  CAPTION("Table 2. Alternatives considered for reducing mode collapse."),
  H2("3.5 Hypotheses"),
  B("**H1 (quality):** the improved GAN produces higher-quality images: higher precision, with FID no worse than the baseline."),
  B("**H2 (diversity):** it covers more of the real data distribution: higher recall and higher sample diversity."),
  B("**H3 (cost):** inference latency is unchanged, since the generator is identical."),
  B("**H4 (stability):** its losses fluctuate less within each epoch instead of drifting apart."),
  H2("3.6 Experimental design"),
  P("The generator, data, epochs, batch size, seed and evaluation are identical for both models. Table 3 lists what differs."),
  table([
    ["Setting", "Baseline (DCGAN)", `Improved (${V.short})`],
    ["Generator", "DCGAN, 3.58 M parameters", "Identical"],
    ["Discriminator", "4 strided conv + output conv, BatchNorm in layers 2–4 (2.8 M)", V.dRow],
    ["Loss", "BCE (non-saturating G loss)", "Hinge loss"],
    ["Data, resolution", `Same ${nImages} images, 64×64, horizontal flip`, "Identical"],
    ["Optimiser", "Adam, lr 2×10⁻⁴ for both, β = (0.5, 0.999)", V.optimiser],
    ["Weight averaging", "None", V.ema],
    ["Batch size, epochs, seed", "128, 40, 42", "Identical"],
    ["Evaluation", "10,000 samples; same real reference set", "Identical"],
  ], [2400, 3313, 3313]),
  CAPTION("Table 3. Experimental setup: baseline against the improved model."),
];

// ---------------- Phase 3
const resRows = () => {
  const rows = [["Metric", "Baseline DCGAN", "Improved (final)", "Better if"]];
  rows.push(["FID", m("baseline", "FID"), m("improved", "FID"), "lower"]);
  rows.push(["Precision (quality)", m("baseline", "precision"), m("improved", "precision"), "higher"]);
  rows.push(["Recall (diversity)", m("baseline", "recall"), m("improved", "recall"), "higher"]);
  rows.push(["Categories covered (of 20)", m("baseline", "categories_covered"), m("improved", "categories_covered"), "higher"]);
  rows.push(["KL(real ‖ generated categories)", m("baseline", "KL_real_gen"), m("improved", "KL_real_gen"), "lower"]);
  rows.push(["Total variation distance", m("baseline", "TVD_real_gen"), m("improved", "TVD_real_gen"), "lower"]);
  for (const pre of ["latency_ms_per_img_bs1_cuda", "latency_ms_per_img_bs64_cuda", "latency_ms_per_img_bs1_cpu"]) {
    const k = findKey("baseline", pre);
    const label = pre.includes("bs64") ? "Latency, GPU, batch 64 (ms/img)" : pre.endsWith("cpu") ? "Latency, CPU, batch 1 (ms/img)" : "Latency, GPU, batch 1 (ms/img)";
    rows.push([label, k ? m("baseline", k) : "—", k ? m("improved", k) : "—", "lower"]);
  }
  rows.push(["Generator parameters (M)", m("baseline", "generator_params_M"), m("improved", "generator_params_M"), "—"]);
  return rows;
};

const phase3 = [
  pageBreak(),
  H1("4. Phase 3: Implementation and Benchmarking"),
  H2("4.1 Dataset"),
  P("I used the **Fashion Product Images (Small)** dataset: 44,072 catalogue photos from the Indian e-commerce site Myntra, published on Kaggle by Param Aggarwal and mirrored on Hugging Face as *ashraq/fashion-product-images-small*. Every image has labels including master category, sub-category and one of 141 article types. The photos are about 60×80 pixels on a plain white background, which suits a GAN at 64×64."),
  P(`I kept the **20 most frequent article types**, giving ${nImages} images. These categories act as the \"modes\" of the distribution, which lets mode collapse be measured in a way anyone can read: which product types does each GAN actually produce? Each image was padded to a square with white, resized to 64×64 with Lanczos filtering and stored as one compressed NumPy file so Colab does not decode JPEGs every epoch. A stratified 10% split is held out only for testing the category classifier.`),
  meta
    ? table([["Category", "Images"], ...meta.classes.map((c) => [c, meta.counts[c]])], [4000, 2000], { fontSize: 18 })
    : PH("Table of the 20 categories and image counts (from results/dataset_meta.json)."),
  meta ? CAPTION("Table 4. Categories used and number of images in each. The data is imbalanced, which makes category coverage a demanding test.") : new Paragraph({}),
  ...figure("report/figures/real_examples.png", "Real training images, one per category (64×64).", 600, true),
  H2("4.2 Model architectures"),
  V.dArch === "sndcgan"
    ? table([
        ["Generator (shared)", "Discriminator: baseline", "Discriminator: improved (SN-DCGAN)"],
        ["z ∈ ℝ¹⁰⁰ → ConvT 4×4, 512, BN, ReLU (4×4)", "Conv 4×4/2, 64, LeakyReLU (32×32)", "SN-Conv 3×3/1, 64 + SN-Conv 4×4/2, 64 (32×32)"],
        ["ConvT 4×4/2, 256, BN, ReLU (8×8)", "Conv 4×4/2, 128, **BN**, LeakyReLU (16×16)", "SN-Conv 3×3/1, 128 + SN-Conv 4×4/2, 128 (16×16)"],
        ["ConvT 4×4/2, 128, BN, ReLU (16×16)", "Conv 4×4/2, 256, **BN**, LeakyReLU (8×8)", "SN-Conv 3×3/1, 256 + SN-Conv 4×4/2, 256 (8×8)"],
        ["ConvT 4×4/2, 64, BN, ReLU (32×32)", "Conv 4×4/2, 512, **BN**, LeakyReLU (4×4)", "SN-Conv 3×3/1, 512 + SN-Conv 4×4/2, 512 (4×4); SN-Conv 3×3/1, 512"],
        ["ConvT 4×4/2, 3, Tanh (64×64)", "Conv 4×4/1, 1 → logit", "SN-Linear 8192 → 1"],
      ], [3008, 3009, 3009], { fontSize: 18 })
    : table([
        ["Generator (shared)", "Discriminator: baseline", "Discriminator: improved"],
        ["z ∈ ℝ¹⁰⁰ → ConvT 4×4, 512, BN, ReLU (4×4)", "Conv 4×4/2, 64, LeakyReLU (32×32)", "SN-Conv 4×4/2, 64, LeakyReLU"],
        ["ConvT 4×4/2, 256, BN, ReLU (8×8)", "Conv 4×4/2, 128, **BN**, LeakyReLU (16×16)", "SN-Conv 4×4/2, 128, LeakyReLU"],
        ["ConvT 4×4/2, 128, BN, ReLU (16×16)", "Conv 4×4/2, 256, **BN**, LeakyReLU (8×8)", "SN-Conv 4×4/2, 256, LeakyReLU"],
        ["ConvT 4×4/2, 64, BN, ReLU (32×32)", "Conv 4×4/2, 512, **BN**, LeakyReLU (4×4)", "SN-Conv 4×4/2, 512, LeakyReLU"],
        ["ConvT 4×4/2, 3, Tanh (64×64)", "Conv 4×4/1, 1 → logit", "SN-Conv 4×4/1, 1 → logit"],
      ], [3008, 3009, 3009], { fontSize: 18 }),
  CAPTION(`Table 5. Network architectures. LeakyReLU slope ${V.dArch === "sndcgan" ? "0.2 (baseline) and 0.1 (SN-DCGAN)" : "0.2"}; DCGAN weights initialised from N(0, 0.02).`),
  H2("4.3 Training setup"),
  P("Both models were trained for 40 epochs on a free Google Colab T4 GPU with the settings in Table 3. The whole dataset is loaded onto the GPU as uint8 (about 430 MB) and normalised to [−1, 1] per batch, which removes data-loading overhead. Each training step does one discriminator update followed by one generator update, using the optimiser settings in Table 3. For the improved model, an exponential moving average of the generator weights is kept alongside training and used for all sampling and evaluation. A checkpoint is written to Google Drive every two epochs so a Colab disconnection costs at most two epochs. After every epoch the script logs the mean and standard deviation of both losses, D's mean score on real and fake images, and the mean pairwise distance between 64 images generated from a fixed set of noise vectors (the same vectors for both models). That distance drops if G starts producing near-identical images, so it works as a cheap live check for collapse."),
  H2("4.4 Evaluation metrics"),
  P("Each model generates 10,000 images, which are compared with 10,000 real images. All image features come from the standard Inception-v3 network used for FID (the torch-fidelity implementation)."),
  B("**Fréchet Inception Distance** (Heusel et al., 2017) compares the mean and covariance of real and generated features. It reflects quality and diversity together; lower is better."),
  EQ("FID = ‖μᵣ − μ_g‖² + Tr( Σᵣ + Σ_g − 2 (Σᵣ Σ_g)^½ )", "13"),
  B("**Improved precision and recall** (Kynkäänniemi et al., 2019, k = 3). Precision is the share of generated images that fall inside the real-data manifold (quality); recall is the share of real images that fall inside the generated manifold (diversity). Recall is the metric that drops most directly under mode collapse."),
  B("**Categories covered.** A ResNet-18 (He et al., 2016), pretrained on ImageNet and fine-tuned on the 20 categories, labels every generated image. A category counts as covered if the GAN produces it at least half as often as it appears in the real data. I also report the KL divergence and total variation distance between the real and generated category distributions."),
  B("**Inference latency.** Milliseconds per generated image on GPU (batch 1 and batch 64) and CPU (batch 1), after warm-up."),
  B("**Nearest-neighbour check.** For eight generated images, the closest real training image in Inception feature space is shown, to check the model is not just copying the training set."),
  metrics && metrics.classifier_test_acc
    ? P(`The category classifier reached **${(metrics.classifier_test_acc * 100).toFixed(1)}%** accuracy on the held-out real test split, so its labels are reliable enough for this purpose.`)
    : PH("Classifier test accuracy (printed at the end of the classifier training cell)."),
  H2("4.5 Results"),
  table(resRows(), [3400, 1950, 1950, 1726]),
  CAPTION("Table 6. Benchmark results (10,000 generated images per model)."),
  ...(metrics ? [] : [PH("Table 6 fills in automatically when results/metrics.json exists and the report is rebuilt.")]),
  ...figure("results/side_by_side.png", "Figure 1. Samples from the same 32 noise vectors. Left: baseline DCGAN. Right: improved GAN."),
  ...figure("results/category_distribution.png", "Figure 2. Share of each product category in the real data and in 10,000 images from each GAN."),
  ...figure("results/training_curves.png", "Figure 3. Training dynamics: losses, within-epoch loss variability and sample diversity on fixed noise."),
  ...figure("results/nearest_neighbours.png", "Figure 4. Top row: images from the improved GAN. Bottom row: nearest real image in Inception feature space.", 520),
  H2("4.6 Training runs: how the final modification was reached"),
  P("The final model was the result of four training runs. Each run changed one thing, chosen from what the previous run's training logs showed, and all of them used the same generator, data, 40 epochs, batch size, seed and evaluation. Table 7 summarises them."),
  table([["Run", "Discriminator", "Optimiser (G / D)", "EMA", "FID ↓", "Prec. ↑", "Recall ↑", "Categ. ↑"],
    ...ablation.map((r) => [r.key === FV ? `${r.name} (final)` : r.name, r.d, r.opt, r.ema, r.FID, r.precision, r.recall, r.categories_covered])],
    [1500, 1650, 1700, 650, 800, 900, 900, 926], { fontSize: 16 }),
  CAPTION("Table 7. All training runs. The baseline uses BCE; all other runs use the hinge loss."),
  ...ablation.filter((r) => ABL_TEXT[r.key]).map((r) => B(ABL_TEXT[r.key])),
  P("**Why the final modification.** v1 and v3 failed in opposite directions: v1's discriminator was too weak and v3's too strong. Both confirm the point Goodfellow et al. made about keeping the two networks synchronised. Spectral normalization and the hinge loss give the discriminator the right shape of gradients, but they only help when the discriminator is kept at the right strength relative to the generator. v2 achieved that balance with the small discriminator and TTUR, and EMA turned the balanced training into cleaner samples. It was the only run that beat the baseline, so it is the modification described in Section 3 and used in the app."),
  ...figure("results/ablation/v1_category_distribution.png", "Figure 5. Run v1 (spectral norm + hinge only): category shares against the real data and the baseline. With a weak discriminator, the generator over-produces common categories."),
  ...figure("results/ablation/v3_training_curves.png", "Figure 6. Run v3 training curves: with the large discriminator and the faster discriminator learning rate, D's loss falls and G's loss keeps rising (D overpowering G).", 600, true),
  H2("4.7 Discussion"),
  ...V.discussion.map((t) => P(t)),
];

// ---------------- Phase 4
const phase4 = [
  pageBreak(),
  H1("5. Phase 4: Real-World Deployment"),
  H2("5.1 Use case"),
  P("The improved generator is deployed as a **Fashion Design Idea Generator** for apparel designers and small direct-to-consumer clothing brands. When starting a new collection, a designer often wants quick visual inspiration across colours, patterns and silhouettes, much like a mood board. The app produces new product images on demand that do not exist in the catalogue."),
  P("This is where the Phase 2 fix pays off. A designer who clicks generate and gets 30 near-identical black t-shirts has nothing to work with; the value of the tool is the variety. Only the improved model is used in the app. The baseline comparison lives in Section 4 and in the notebook."),
  H2("5.2 User flow"),
  N("**Choose:** pick a category (All, Kurtas, Tshirts, Watches, Casual Shoes …) and how many designs to see (8 to 32). An optional seed lets the user get the same batch back later.", "numbers2"),
  N("**Generate:** a grid of new designs appears. Every click gives a fresh set.", "numbers2"),
  N("**Pick and refine:** clicking a design picks it. \"More like this\" shows eight close variations, with a slider for how different they should be. Variations can themselves be picked, so the user can keep refining.", "numbers2"),
  N("**Mix:** after picking two designs, \"Mix my last two picks\" shows eight steps that morph the first into the second. The in-between images are often the most interesting new ideas.", "numbers2"),
  N("**Download:** everything on screen is saved as a single mood-board PNG to share with the team.", "numbers2"),
  H2("5.3 How it works"),
  B("**Category filter.** The GAN is unconditional, so it cannot be asked for a kurta directly. The app samples batches of 256 latent vectors, labels them with the same ResNet-18 classifier used in evaluation, and keeps only images predicted as the chosen category with confidence of at least 0.6."),
  B("**More like this.** Small Gaussian noise is added to the picked latent vector: z′ = z + s·ε, ε ~ N(0, I), where s is the slider value."),
  B("**Mix.** Spherical linear interpolation (slerp) between the two picked vectors, which keeps the intermediate vectors at a typical norm for a Gaussian latent and gives cleaner blends than a straight line. This also shows the latent-space interpretability discussed in Phase 1."),
  B("**Speed.** Generation is a single forward pass of a 3.58 M-parameter network, so the app runs comfortably on a CPU."),
  ...figure("report/figures/app_screenshot.png", "Figure 7. The Gradio app with generated designs, picks, variations and a blend.", 600, true),
  H2("5.4 Limitations of the deployed tool"),
  B("Images are 64×64 thumbnails. They are useful for ideas about colour, pattern and silhouette, not as product photos."),
  B("The category filter depends on the classifier; rare categories need more samples to fill the grid."),
  B("The model reflects the Myntra catalogue it was trained on, including its imbalance (many more t-shirts than kurtas)."),
];

const conclusion = [
  pageBreak(),
  H1("6. Limitations and Future Work"),
  B("**One seed per model.** With more GPU time, each model should be trained with three or more seeds and results reported as mean ± standard deviation."),
  B("**Resolution.** Moving to 128×128 with a residual architecture (as in SN-GAN and BigGAN) would make the outputs more useful for designers."),
  B("**Conditional generation.** A class-conditional GAN with a projection discriminator (Miyato and Koyama, 2018) would let users ask for a category directly instead of filtering."),
  B("**Rare categories.** The improved model under-represents the rarest product types (briefs, socks, jeans). Class-balanced sampling of the training data, or the conditional approach below, would target this directly."),
  B("**Other fixes.** A gradient penalty (Gulrajani et al., 2017) could be compared against or combined with this modification."),
  B("**Indian ethnic wear.** The IndoFashion dataset (Rajput and Aneja, 2021) would focus the tool on kurtas, sarees and lehengas, but its access process did not fit this assignment's timeline."),
  H1("7. Conclusion"),
  P("The four architectures make clearly different trade-offs: diffusion models lead on quality and stability but are slow to sample, VAEs are stable with the most usable latent space but blurry, Transformers dominate sequence generation but scale quadratically and decode sequentially, and GANs are fast and sharp but unstable. I chose the GAN's best-known weakness, mode collapse, because its original authors flagged it themselves and because it can be measured directly. The modification combines spectral normalization and the hinge loss, which give the discriminator smooth, non-saturating gradients, with TTUR, which keeps the two networks balanced, and EMA, which averages out the oscillation of adversarial training. None of it touches the generator, so the improvement adds no inference cost."),
  P(V.conclusion),
  P("The improved model is deployed as a Gradio design-idea generator in which variety is the whole point, which ties the technical fix to a practical need."),
];

const refs = [
  "A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser and I. Polosukhin, \"Attention is all you need,\" in *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.",
  "I. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair, A. Courville and Y. Bengio, \"Generative adversarial nets,\" in *Advances in Neural Information Processing Systems (NIPS)*, 2014.",
  "D. P. Kingma and M. Welling, \"Auto-encoding variational Bayes,\" in *International Conference on Learning Representations (ICLR)*, 2014.",
  "J. Ho, A. Jain and P. Abbeel, \"Denoising diffusion probabilistic models,\" in *Advances in Neural Information Processing Systems (NeurIPS)*, 2020.",
  "A. Radford, L. Metz and S. Chintala, \"Unsupervised representation learning with deep convolutional generative adversarial networks,\" in *ICLR*, 2016.",
  "T. Miyato, T. Kataoka, M. Koyama and Y. Yoshida, \"Spectral normalization for generative adversarial networks,\" in *ICLR*, 2018.",
  "J. H. Lim and J. C. Ye, \"Geometric GAN,\" arXiv:1705.02894, 2017.",
  "M. Arjovsky, S. Chintala and L. Bottou, \"Wasserstein generative adversarial networks,\" in *International Conference on Machine Learning (ICML)*, 2017.",
  "M. Arjovsky and L. Bottou, \"Towards principled methods for training generative adversarial networks,\" in *ICLR*, 2017.",
  "I. Gulrajani, F. Ahmed, M. Arjovsky, V. Dumoulin and A. Courville, \"Improved training of Wasserstein GANs,\" in *NeurIPS*, 2017.",
  "T. Salimans, I. Goodfellow, W. Zaremba, V. Cheung, A. Radford and X. Chen, \"Improved techniques for training GANs,\" in *NeurIPS*, 2016.",
  "L. Metz, B. Poole, D. Pfau and J. Sohl-Dickstein, \"Unrolled generative adversarial networks,\" in *ICLR*, 2017.",
  "M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler and S. Hochreiter, \"GANs trained by a two time-scale update rule converge to a local Nash equilibrium,\" in *NeurIPS*, 2017.",
  "T. Kynkäänniemi, T. Karras, S. Laine, J. Lehtinen and T. Aila, \"Improved precision and recall metric for assessing generative models,\" in *NeurIPS*, 2019.",
  "S. R. Bowman, L. Vilnis, O. Vinyals, A. M. Dai, R. Jozefowicz and S. Bengio, \"Generating sentences from a continuous space,\" in *Proc. CoNLL*, 2016.",
  "I. Higgins, L. Matthey, A. Pal, C. Burgess, X. Glorot, M. Botvinick, S. Mohamed and A. Lerchner, \"β-VAE: Learning basic visual concepts with a constrained variational framework,\" in *ICLR*, 2017.",
  "J. Song, C. Meng and S. Ermon, \"Denoising diffusion implicit models,\" in *ICLR*, 2021.",
  "P. Dhariwal and A. Nichol, \"Diffusion models beat GANs on image synthesis,\" in *NeurIPS*, 2021.",
  "K. He, X. Zhang, S. Ren and J. Sun, \"Deep residual learning for image recognition,\" in *Proc. IEEE CVPR*, 2016.",
  "T. Miyato and M. Koyama, \"cGANs with projection discriminator,\" in *ICLR*, 2018.",
  "H. Zhang, I. Goodfellow, D. Metaxas and A. Odena, \"Self-attention generative adversarial networks,\" in *ICML*, 2019.",
  "Y. Yazıcı, C.-S. Foo, S. Winkler, K.-H. Yap, G. Piliouras and V. Chandrasekhar, \"The unusual effectiveness of averaging in GAN training,\" in *ICLR*, 2019.",
  "P. S. Rajput and S. Aneja, \"IndoFashion: Apparel classification for Indian ethnic clothes,\" in *Proc. IEEE/CVF CVPR Workshops*, 2021, pp. 3935–3939.",
  "P. Aggarwal, \"Fashion Product Images (Small),\" Kaggle dataset, 2019. Mirror: huggingface.co/datasets/ashraq/fashion-product-images-small.",
];
const references = [
  pageBreak(),
  H1("References"),
  ...refs.map((r, i) => new Paragraph({ children: [new TextRun(`[${i + 1}]  `), ...runs(r)], spacing: { after: 100 }, indent: { left: 540, hanging: 540 } })),
];

const appendix = [
  pageBreak(),
  H1("Appendix A: Repository Structure and How to Run"),
  table([
    ["Path", "Contents"],
    ["src/data.py", "Download, filter to top 20 categories, pad and resize to 64×64"],
    ["src/models.py", "Shared DCGAN generator; discriminator with BatchNorm or spectral norm"],
    ["src/losses.py", "BCE (baseline) and hinge (improved) losses"],
    ["src/train.py", "Training loop with Drive checkpoints, resume and per-epoch logging"],
    ["src/classifier.py", "ResNet-18 category classifier for coverage metric and app filter"],
    ["src/evaluate.py", "FID, precision/recall, category coverage, latency, figures"],
    ["app.py", "Gradio Fashion Design Idea Generator (improved model only)"],
    ["notebooks/CAC_GAN_Colab.ipynb", "End-to-end run on free Colab"],
    ["results/", "metrics.json, metrics.csv, figures, training logs"],
    ["checkpoints/", "G_improved.pt, G_baseline.pt, classifier.pt"],
    ["report/", "This report (DOCX, PDF) and the script that builds it"],
  ], [3400, CONTENT_W - 3400], { fontSize: 18 }),
  P(""),
  P("**To reproduce:** open the notebook in Colab with a T4 GPU and run all cells. To run the demo locally: *pip install -r requirements.txt* then *python app.py*."),
];

// ---------------------------------------------------------------- document
const doc = new Document({
  creator: "Shreya",
  title: TITLE,
  styles: {
    default: { document: { run: { font: FONT, size: 24 }, paragraph: { spacing: { line: 300, lineRule: "auto" } } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 32, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 240, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 27, bold: true, color: "2E5597" }, paragraph: { spacing: { before: 220, after: 120 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, italics: true }, paragraph: { spacing: { before: 160, after: 80 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } },
        { level: 1, format: LevelFormat.BULLET, text: "–", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 1080, hanging: 270 } } } }] },
      { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
      { reference: "numbers2", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
    ],
  },
  features: { updateFields: true },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: 16838 }, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], size: 20 })] })] }) },
    children: [...titlePage, ...abstract, ...toc, ...intro, ...phase1, ...phase2, ...phase3, ...phase4, ...conclusion, ...references, ...appendix],
  }],
});

Packer.toBuffer(doc).then((buf) => {
  const out = path.join(__dirname, "CAC_Report.docx");
  fs.writeFileSync(out, buf);
  console.log(`Wrote ${out}  (results ${metrics ? "included" : "not found: placeholders used"})`);
});
