# Week 1: Noise → Data

**Due:** start of your next 2-hour practice · **Worth:** up to 8 pts (Assignment 1 portfolio) · **Agents:** expected

## The idea
A generative model makes two promises: **`fit(data)`** and **`sample(n)`**. Some also make a third: **`log_prob(x)`**, *how likely is this point?*
Every model in this course (VAE, GAN, GPT, diffusion) keeps the same promises. This week you build the simplest ones, in 2D, where you can *see* the whole distribution.

## Setup
```
pip install -r requirements.txt
python grader.py models.Memorizer
```
**Before you run it:** write down whether you think the Memorizer will pass. Then run it and explain the result in your `NOTES.md`.

**Feedback on every push:** open the **Actions** tab → latest *feedback* run → the summary shows your tier per class on the public datasets. Locally: `python grade_all.py`.
Your **official** grade comes from the same checks on hidden datasets, run on your last commit before the deadline. Editing `grader.py` in your repo changes nothing: the official run uses the instructor's copy.

## Tasks (in `models.py`)

| Tier | Task | Points |
|---|---|---|
| 🥉 BRONZE | `Gaussian`: fit, sample, log_prob, **numpy only** | 4 |
| 🥈 SILVER | `Mixture`: a mixture of Gaussians that passes on **datasets you'll never see** (the grader has hidden ones). How do you choose K for data you've never seen? | 6 |
| 🥇 GOLD | `TwoTokenGPT`: a neural autoregressive model in PyTorch. A GPT whose "sentence" is 2 tokens long. Its `log_prob` must be a real density (it integrates to 1, and the grader checks) | 8 |

Your grade = the best tier among your classes, as graded by CI on hidden datasets.

## What the grader measures
- **detective**: a k-nearest-neighbour classifier tries to tell your samples from real ones. 0.50 = it can't (perfect). Silver/gold need **< 0.62 on every dataset**.
- **copy**: share of your samples that are near-copies of training points. Must be **< 0.10**. (Now you know why the Memorizer fails.)
- **integral**: your density summed over the plane. Must be **1 ± 0.05**.
- **budget**: `fit` gets 60 s per dataset.

## Deliverables (in your repo)
1. `models.py`: your classes.
2. `NOTES.md`, max 1 page:
   - Memorizer: your prediction vs. what happened, and why.
   - How you chose K (silver) / the number of bins B (gold), with evidence.
   - One thing your agent got wrong, and how you noticed.
3. `grade_<Class>.png` from `python grader.py models.<Class> --plot`.
4. **Dataset scout** (for your future studio): pick a modality (images/sprites, animation, music, text, 3D). Find or make a tiny dataset (≥ 200 items, a license you can name: CC0 or self-made). Describe it in `NOTES.md`: source, license, size, format, what's weird about it.

**Submit:** push everything to your repo, then submit the repo link on Moodle before the deadline. Full instructions: https://absadykovd.github.io/gm-practice/week01/handout.html

## Defense next week
Random spot checks, 5 minutes, no agent. You may be asked to:
- predict what changes when a parameter changes, *then* run it;
- explain any line in your `models.py`;
- break your model on purpose and explain the symptom.

Can't explain it → that week's points × 0 (partial → × 0.5). Who typed the code doesn't matter. Whether you understand it does.

## Hints (read only if stuck)
<details><summary>Silver</summary>Look up BIC / AIC. Or hold out part of the training data and pick K by validation log-likelihood: the same idea as early stopping.</details>
<details><summary>Gold</summary>The probability of a token is not a density. If a cell has width w₁ and height w₂ and you spread its probability uniformly inside, what's the density at a point in it?</details>
<details><summary>Gold, still bad?</summary>With 64 bins and 2,000 points, each column has ~30 points. A separate embedding per bin learns each column alone. What if the network saw the bin's <i>position</i> instead, so neighbouring bins share information?</details>
