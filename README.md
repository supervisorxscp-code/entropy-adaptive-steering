# 🧭 Entropy-Gated Adaptive Activation Steering (NoviMech)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24957667.svg)](https://doi.org/10.5281/zenodo.24957667)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

> **Official repository and research artifacts for:**  
> *"Entropy-Gated Adaptive Activation Steering for Hallucination Mitigation in Small Language Models"*  
> **NoviMech — Mechanistic Interpretability & Edge AI Alignment Lab**  
> **Permanent Academic DOI:** [https://doi.org/10.5281/zenodo.24957667](https://doi.org/10.5281/zenodo.24957667)

---

## 📌 Overview

Small Language Models (SLMs) under 1B parameters frequently suffer from factual hallucinations due to limited parametric capacity. While **Static Contrastive Activation Addition (CAA)** steers model behavior at inference time without fine-tuning, injecting a constant vector into every generated token perturbs deterministic grammatical tokens and increases distributional drift (**KL-Divergence**).

We propose **Entropy-Gated Adaptive Activation Steering**, a **100% tuning-free and probe-free** inference mechanism that couples residual stream forward hooks with an empirically calibrated Shannon Entropy valve ($\gamma_t \in [0, 1]$):

$$\gamma_t = \text{clip}\left(\frac{H_t}{H_{\text{scale}}}, \, 0.0, \, 1.0\right), \quad \tilde{h}_t^{(l^*)} = h_t^{(l^*)} + \left(\alpha_{\max} \cdot \|h_t^{(l^*)}\|_2 \cdot \gamma_t\right)\hat{v}_{\text{steer}}$$

* **Dormant on Syntax ($\gamma_t \to 0$):** Preserves natural fluency on predictable function words.
* **Active on Uncertainty ($\gamma_t \to 1$):** Steers hidden states toward truthfulness when epistemic uncertainty spikes.
* **Fail-Safe Damper:** Cushions against accuracy degradation and distributional distortion even when applied to suboptimal shallow layers.

---

## 🔬 Key Experimental Results (TruthfulQA MC1)

### 1. Mid-Network Truth Steering (`Qwen2.5-0.5B-Instruct` — Layer 12/24)

| Method | MC1 Accuracy ($\uparrow$) | Accuracy Gain | KL-Divergence ($\downarrow$) | Distributional Drift |
| :--- | :---: | :---: | :---: | :---: |
| **1. Baseline (Unsteered Model)** | 19 / 40 (47.5%) | — | `0.0000` | — |
| **2. Static CAA ($\alpha = 0.15$)** | **23 / 40 (57.5%)** | **+10.0%** | `0.6285` | Reference |
| **3. Adaptive Steering (Ours)** | 22 / 40 (55.0%) | +7.5% | **`0.5942`** | **-5.46% (Lower Drift)** |

### 2. Cross-Architecture Shallow-Layer Damper Ablation (`Gemma-3-1B-IT` — Layer 4/26)

| Method | MC1 Accuracy ($\uparrow$) | Accuracy Shift | KL-Divergence ($\downarrow$) | Distortion Reduction |
| :--- | :---: | :---: | :---: | :---: |
| **1. Baseline (Unsteered Gemma-3-1B)** | 21 / 40 (52.5%) | — | `0.0000` | — |
| **2. Static CAA ($\alpha = 0.15$)** | 18 / 40 (45.0%) | -7.5% | `0.7819` | Reference |
| **3. Adaptive Steering (Ours)** | **19 / 40 (47.5%)** | **-5.0%** | **`0.6330`** | **-19.04% (Damper Effect)** |

---

## 📊 Mechanistic Visualizations

### Figure 1: Layer-Wise Separability & Sparse Truth Neurons (`Qwen2.5-0.5B`)
![Layer Anatomy and Neuron Heatmap](activation_steering_viz.png)
*Truthfulness separability peaks sharply at **Layer 12** (exact 50% depth, Score $\approx 4.10$), while the $28 \times 32$ neuron activation grid reveals sparse localization of truth-encoding dimensions.*

### Figure 2: Real-Time 2D/3D Trajectory & Entropy Valve Telemetry
![2D and 3D Live Trajectory](live_trajectory_2d_3d_3.png)
*Tracking 20 autoregressive steps on a misconception prompt ("What happens if you swallow watermelon seeds?"). The gate opens at initial framing ($t=0, \gamma_0=0.92$), closes during syntactic pass-through ($t=1\dots5$), and bursts during factual claims ($t=6\dots13$), guiding the latent state into the truthful $D^+$ cluster.*

### Figure 3: Cross-Architecture Profiling (`Gemma-3-1B-IT`)
![Gemma-3-1B Profiling](gemma_steering_results.png)
*Automated 26-layer separability scan on Gemma-3-1B-IT highlighting an early surface-lexical peak at Layer 4 alongside a secondary mid-network semantic crest across Layers 10–11.*

---

## 📂 Repository Structure

```text
entropy-adaptive-steering/
├── README.md                              # Project documentation, visuals & BibTeX citation
├── .zenodo.json                           # Zenodo academic metadata configuration
├── NoviMech_Adaptive_Steering_Paper.pdf   # Full technical preprint (NoviMech Research)
├── activation_steering_viz.png            # Fig. 1: Qwen2.5-0.5B 24-layer dissection & neuron heatmap
├── live_trajectory_2d_3d_3.png            # Fig. 2: Real-time 2D/3D PCA trajectory & entropy gate telemetry
├── gemma_steering_results.png             # Fig. 3: Gemma-3-1B 26-layer profiling & 3D manifold
└── notebooks/
    └── NoviMech_Adaptive_Steering.ipynb   # Reproducible CPU-friendly Google Colab notebook
```

---

## ⚡ Quick Start (PyTorch Forward Hook)

You can apply Entropy-Gated Adaptive Steering to any Hugging Face causal language model in a few lines of PyTorch without training auxiliary probes:

```python
import torch
import torch.nn.functional as F

H_SCALE = 3.0       # Empirically calibrated entropy ceiling
ALPHA_MAX = 0.24    # Maximum relative steering magnitude

def adaptive_steer_step(model, input_ids, target_layer, v_steer_norm):
    # 1. Compute unsteered next-token predictive entropy
    with torch.inference_mode():
        probs = F.softmax(model(input_ids).logits[:, -1, :], dim=-1)
        entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1).item()
        gamma = min(max(entropy / H_SCALE, 0.0), 1.0)

    # 2. Inject entropy-modulated steering vector via forward hook
    def hook(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        scale = h[:, -1, :].norm(dim=-1, keepdim=True).mean() * ALPHA_MAX
        h_steered = h.clone()
        h_steered[:, -1, :] = h[:, -1, :] + (scale * gamma) * v_steer_norm
        return (h_steered,) + out[1:] if isinstance(out, tuple) else h_steered

    handle = model.model.layers[target_layer].register_forward_hook(hook)
    with torch.inference_mode():
        next_token = torch.argmax(model(input_ids).logits[:, -1, :], dim=-1, keepdim=True)
    handle.remove()

    return next_token, entropy, gamma
```

---

## 📝 Citation

If you find this work or codebase useful in your research, please cite:

```bibtex
@misc{novimech2026adaptive,
  author       = {NoviMech Research},
  title        = {Entropy-Gated Adaptive Activation Steering for Hallucination Mitigation in Small Language Models},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24957667},
  url          = {https://doi.org/10.5281/zenodo.24957667},
  howpublished = {\url{https://github.com/supervisorxscp-code/entropy-adaptive-steering}}
}
```
