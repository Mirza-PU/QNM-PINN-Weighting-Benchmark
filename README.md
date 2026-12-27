# QNM-PINN-Weighting-Benchmark

A strict-NFE (`NFE = 400`) benchmark comparing five loss-weighting strategies for complex-valued quasinormal-mode (QNM) physics-informed neural networks (PINNs) using a two-branch shooting architecture in PyTorch (`float64`).

The repository evaluates:
- **Real-data inverse recovery & physics misspecification:** Coupling the non-spinning Schwarzschild Regge–Wheeler ODE with 91 post-merger GW150914 H1 strain samples (21.97 ms window, fetched from GWOSC via `gwpy`).
- **Pure-ODE stiffness and mode collapse:** First gravitational overtone (`Q3`: $s=2, \ell=2, n=1$) and massive scalar fundamental mode (`Q4`: $s=0, \ell=2, \mu=0.5$).
- **Weight-trajectory & gradient-conflict diagnostics:** Tracking $w_{\mathrm{data}}/w_{\mathrm{ODE}}$ and $\cos(\nabla_\omega \mathcal{L}_{\mathrm{ODE}}, \nabla_\omega \mathcal{L}_{\mathrm{data}})$ to explain why `GradNorm` abandons the real-data fit.

## Methods compared
1. `fixed`
2. `homoscedastic`
3. `sa_pinn`
4. `gradnorm`
5. `pinnopt_2loop`

All runs use 10 random seeds (`42–51`), an 80% Adam phase, a 20% L-BFGS polish, and a hard cap of `MAX_NFE = 400`.

## Key 10-seed results

### GW150914 H1 strain (91 samples, 21.97 ms)
| Method | Physical recovery | $f_{220}$ median [Hz] | $\tau_{220}$ median [ms] | Strain MSE median | Rel. error median (vs. Kerr $\chi=0.67$) |
| --- | :---: | :---: | :---: | :---: | :---: |
| `fixed` | 90% | 251.66 | 4.35 | 0.0140 | 0.4433 |
| `homoscedastic` | 70% | 251.62 | 4.30 | 0.0140 | 0.2880 |
| `sa_pinn` | 70% | 251.76 | 4.26 | 0.0140 | 0.2891 |
| `pinnopt_2loop` | 60% | 252.07 | 3.96 | 0.0147 | 0.3276 |
| `gradnorm` | 20% | 353.78 | 3.32 | 0.0872 | 0.1108 |

*Friedman test:* `rel_err` $\chi^2 = 14.480$ ($p = 5.91 \times 10^{-3}$); `data_mse` $\chi^2 = 5.920$ ($p = 0.205$). On seed 43, `gradnorm` drives $w_{\mathrm{data}}/w_{\mathrm{ODE}}$ from ~0.75 down to ~$2\times 10^{-3}$, locking the ODE–data gradient cosine similarity near $-0.85$.

### Pure-ODE Q3 & Q4 (10 seeds, `NFE = 400`)
| Task | Method | Rel. error median | IQR | Collapse to $n=0$ | Median time [s] |
| --- | --- | :---: | :---: | :---: | :---: |
| **Q3** ($s=2, \ell=2, n=1$) | `fixed` | 0.3914 | 0.0535 | 100% | 17.0 |
| | `homoscedastic` | 0.4079 | 0.0174 | 100% | 16.2 |
| | `sa_pinn` | 0.3900 | 0.0191 | 100% | 21.7 |
| | `pinnopt_2loop` | 0.3843 | 0.0209 | 100% | 15.7 |
| | `gradnorm` | 0.2445 | 0.1776 | 10% | 22.9 |
| **Q4** ($s=0, \ell=2, \mu=0.5$) | `fixed` | 0.1399 | 0.0536 | 0% | 14.6 |
| | `homoscedastic` | 0.0140 | 0.0182 | 0% | 14.8 |
| | `sa_pinn` | 0.0318 | 0.0165 | 0% | 14.8 |
| | `pinnopt_2loop` | 0.0676 | 0.0745 | 0% | 16.2 |
| | `gradnorm` | 0.1936 | 0.0554 | 0% | 15.5 |

## Repository layout
- `qnm_gw150914_10seed_5methods.csv` — 10-seed GW150914 H1 benchmark output (50 runs)
- `qnm_q3_q4_10seed_5methods.csv` — 10-seed pure-ODE Q3 and Q4 output (100 runs)
- `fig1_gw150914_strain_and_band.png` — H1 whitened strain and ASD bandpass
- `fig2_gw150914_qtransform_chirp.png` — Constant-$Q$ chirp spectrogram
- `fig3_waveform_overlay_all_methods.png` — Post-merger ringdown waveform overlay
- `fig4_mode_cluster_and_mse.png` — Recovered $(f_{220}, \tau_{220})$ cluster and strain MSE scatter
- `fig5_recovery_and_error_distributions.png` — Recovery rates, MSE, and relative error boxplots
- `fig6_weight_and_grad_conflict.png` — Weight-ratio trajectory and ODE–data gradient cosine similarity
- `fig7_q3_q4_summary_boxplots.png` — Q3 mode collapse and Q4 relative error summary

## Requirements
```bash
pip install torch numpy pandas scipy matplotlib gwosc gwpy
