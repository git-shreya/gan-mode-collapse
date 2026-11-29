# Fixing GAN Mode Collapse with Spectral Normalization for E-commerce Product Image Generation

**CAC Assignment: Generative Model Architectures** · Shreya · Master of Data Science, CHRIST (Deemed to be University), Bengaluru

The assignment: study four generative architectures (Transformer, GAN, VAE, Diffusion), pick one disadvantage, fix it, prove the fix with numbers, and use the fixed model in a real-world app.

| Phase | What I did | Where |
|---|---|---|
| 1. Comparative study | Working, advantages and disadvantages of all four architectures, compared on training stability, output quality, generation speed and latent-space interpretability. Disadvantages taken from each original paper where the authors stated them. | [`report/CAC_Report.pdf`](report/CAC_Report.pdf), Section 2 |
| 2. Bottleneck selection | **GAN → mode collapse**, the "Helvetica scenario" named in Goodfellow et al. (2014). Modification: **spectral normalization** on every discriminator layer + **hinge loss** + **TTUR** (balanced learning rates) + **EMA** of generator weights. | Report, Section 3 |
| 3. Implementation & benchmarking | Baseline DCGAN vs improved GAN, same generator, data and evaluation. Four training runs, each changing one thing, to reach the final modification. | [`src/`](src), [`results/`](results), [`notebooks/`](notebooks), Report Section 4 |
| 4. Deployment | **Fashion Design Idea Generator** in Gradio (improved model only): generate by category, "more like this", mix two designs, download a mood board. | [`app.py`](app.py), Report Section 5 |

## Results

Final improved model: **spectral norm + hinge loss + TTUR + EMA of generator weights** (v2). 10,000 generated images per model, 33,090 Myntra images in 20 categories, 64×64, free Colab T4.

| Metric | Baseline DCGAN | Improved (final) | |
|---|---|---|---|
| FID ↓ | 64.55 | **64.43** | tie |
| Precision ↑ (quality) | 0.095 | **0.114** | +21% |
| Recall ↑ (diversity) | 0.197 | **0.226** | +15% |
| Categories covered ↑ | **18/20** | 15/20 | worse |
| Generator loss std within epoch ↓ | ~1.1 | **~0.4** | steadier |
| GPU latency, batch 64 (ms/img) | 0.190 | 0.186 | same generator |

The improved model gives cleaner images and covers more of the real data distribution (recall), trains far more steadily and costs nothing extra at inference. It still over-produces casual shoes and under-produces the rarest categories (briefs, socks, jeans), which is the main limitation.

![Baseline (left) vs improved (right), same noise vectors](results/side_by_side.png)
![Category distribution](results/category_distribution.png)
![Training curves](results/training_curves.png)

### Training runs

| Version | What changed | FID ↓ | Precision ↑ | Recall ↑ | Categories ↑ |
|---|---|---|---|---|---|
| Baseline | DCGAN, BatchNorm D, BCE loss | 64.55 | 0.095 | 0.197 | 18/20 |
| v1 | SN on every D layer + hinge | 80.9 | 0.104 | 0.144 | 12/20 |
| **v2 (final)** | + TTUR (lr_D 4× lr_G, β = 0, 0.9) + EMA | **64.43** | **0.114** | **0.226** | 15/20 |
| v3 | + bigger SN-DCGAN discriminator (Miyato et al.) | 75.5 | 0.095 | 0.213 | 15/20 |

v1's discriminator was too weak (hinge loss stuck near 1.5; 2.0 = random guessing), v3's was too strong (D loss fell, G loss kept rising). v2 balanced the two. Details in Report Section 4.6 and in [`results/ablation/`](results/ablation).

## The idea in one paragraph

A GAN's generator only learns through the discriminator's gradients. If the discriminator becomes too sharp, those gradients vanish everywhere except near the current fakes, and the generator piles onto whatever currently fools it. That's mode collapse. Spectral normalization divides each discriminator weight matrix by its largest singular value, so the discriminator is 1-Lipschitz and its score changes smoothly across the whole image space. The generator keeps getting useful gradients towards parts of the data it isn't covering yet. The hinge loss stops the discriminator over-pushing easy samples and doesn't saturate. **Only the discriminator changes, so the generator used in the app is exactly as fast as before.**

## Dataset

[Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small): 44,072 Myntra catalogue photos, loaded from the Hugging Face mirror `ashraq/fashion-product-images-small`. I keep the 20 most common article types (Tshirts, Shirts, Kurtas, Watches, Casual Shoes, …), pad each image to a white square and resize to 64×64. The 20 categories are the "modes" used to measure collapse: a ResNet-18 classifier labels every generated image, and I count which categories each GAN actually produces.

## Run it (Google Colab, free T4)

- [`notebooks/CAC_GAN_Colab.ipynb`](notebooks/CAC_GAN_Colab.ipynb): data preparation, baseline, v1, classifier and evaluation (with outputs).
- [`notebooks/experiments/`](notebooks/experiments): the v2 and v3 runs, with outputs.
- [`notebooks/export_checkpoints.ipynb`](notebooks/export_checkpoints.ipynb): exports the final checkpoints.

From a terminal with a GPU:

```bash
pip install -r requirements.txt
python -m src.data --out data/fashion64.npz --top_k 20
python -m src.train --model baseline --epochs 40
python -m src.train --model improved --out runs/improved_v2 --epochs 40 \
    --lr_g 1e-4 --lr_d 4e-4 --betas 0.0 0.9 --ema 0.999
python -m src.classifier
python -m src.evaluate --improved runs/improved_v2/G_final.pt --improved_run improved_v2
python app.py            # uses checkpoints/G_improved.pt; add --share for a public link
```

To rebuild the report: `cd report && npm install docx && node build_report.js`.

## Repository structure

```
├── app.py                      Gradio demo (improved model only)
├── src/
│   ├── data.py                 download + preprocess (64×64, top-20 categories)
│   ├── models.py               shared DCGAN generator; D with BatchNorm or spectral norm
│   ├── losses.py               BCE (baseline) and hinge (improved)
│   ├── train.py                training with checkpoints, resume, per-epoch logs
│   ├── classifier.py           ResNet-18 category classifier (metric + app filter)
│   └── evaluate.py             FID, precision/recall, coverage, latency, figures
├── notebooks/CAC_GAN_Colab.ipynb
├── results/                    metrics.json/csv, figures, training logs
├── checkpoints/                G_improved.pt, G_baseline.pt, classifier.pt
└── report/                     CAC_Report.docx / .pdf + build_report.js
```

## Limitations

64×64 images are thumbnails, good for ideas on colour, pattern and silhouette but not for product photos. Each model was trained with one seed because of Colab time limits, and the improved model does not yet balance the rarest categories. The category filter in the app depends on the classifier.

## Key references

- Goodfellow et al., *Generative Adversarial Nets*, NeurIPS 2014
- Radford et al., *Unsupervised Representation Learning with Deep Convolutional GANs*, ICLR 2016
- Miyato et al., *Spectral Normalization for Generative Adversarial Networks*, ICLR 2018
- Lim & Ye, *Geometric GAN*, arXiv 2017
- Heusel et al., *GANs Trained by a Two Time-Scale Update Rule…* (FID), NeurIPS 2017
- Kynkäänniemi et al., *Improved Precision and Recall Metric for Assessing Generative Models*, NeurIPS 2019

Full reference list in the report.
