# LLM-as-a-Judge Statistical Calibration Kit

![CI](https://github.com/leticiacosta-tech/llm-judge-calibration-kit/actions/workflows/ci.yml/badge.svg)

Lightweight **NumPy** statistical toolkit for post-training & benchmark QA teams to calibrate **LLM-as-a-Judge** evaluators against human gold annotations, correcting false-positive/negative prevalence bias and auditing pairwise position & verbosity biases.

## Calibration Workflow

```mermaid
flowchart LR
    Gold[Human Gold + Judge Labels] --> Metrics[Sensitivity q1, Specificity q0 & Cohen's Kappa]
    Unlabeled[Unlabeled Judge Scores] --> Raw[Raw Pass Rate p_obs]
    Metrics --> RG[Rogan-Gladen Prevalence Estimator]
    Raw --> RG
    RG --> Boot[Vectorized Stratified Bootstrap 95% CI]
```

## Key Statistical Capabilities

- **Rogan-Gladen Prevalence Debiasing:** Adjusts raw automated pass rates using judge sensitivity ($q_1$) and specificity ($q_0$) measured on a human-audited calibration split:
  $$\hat{\theta} = \text{clip}\left(\frac{p_{\text{obs}} + q_0 - 1}{q_1 + q_0 - 1},\ 0,\ 1\right)$$
- **Vectorized Stratified Bootstrap CIs:** Propagates uncertainty from both the finite human calibration set and the unlabeled benchmark slice in milliseconds on CPU.
- **Pairwise Swap & Verbosity Auditing:** Evaluates `(A, B)` vs. `(B, A)` presentation swaps to separate genuine model superiority from Slot-1 primacy bias and response-length favoritism.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -v
```
