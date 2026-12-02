# FedClinic-Fair: A Lower-Tail Evaluation of Personalized Federated Learning on MedMNIST

Official code, experimental results, and Author-Accepted Manuscript for **FedClinic-Fair**, accepted at the **29th International Conference on Computer and Information Technology (IEEE ICCIT 2026)**, Cox's Bazar, Bangladesh.

**Authors:** Ahetasham Shifat, Md. Ashique Anjam Rupom, and Rafia Zarin Alisha  
**Affiliation:** Department of Computer Science and Engineering, BRAC University, Dhaka, Bangladesh  
**Publication Status:** Accepted; camera-ready version submitted (awaiting conference presentation and IEEE Xplore indexing; DOI pending)  
**Accepted Manuscript:** [FedClinic_Fair_Accepted_Manuscript.pdf](docs/FedClinic_Fair_Accepted_Manuscript.pdf)

---

## Overview

Aggregate client averages in federated learning (FL) can obscure poor predictive performance on disadvantaged clients under non-IID label skew. **FedClinic-Fair** evaluates **eight federated learning methods** across **five simulated clients** with class-conditional Dirichlet partitions ($\alpha = 0.3$) on three MedMNIST v2 benchmarks (**PneumoniaMNIST**, **BreastMNIST**, and **BloodMNIST**), prioritizing **lower-tail performance**—specifically worst-client and bottom-two client Macro-F1—alongside calibration (ECE) and communication payloads.

### Compared Methods

- **Global & Fairness-Oriented:** `FedAvg`, `FedProx`-style (tensor-normalized proximal penalty), `q-FedAvg` ($q$-FFL objective with local SGD)
- **Personalized:** `FedPer` (shared adapter + private client head), `Head-FT` (frozen FedAvg adapter + local head fine-tuning), `Ditto`-style
- **Warm-Start Ablation & Extension:**
  - `WarmFedPer` — initializes both the shared adapter and private client heads from a validation-selected `FedAvg` checkpoint, then runs 10 personalization rounds with shared adapter updates and zero proximal penalty.
  - `ProxHead` — applies the identical `FedAvg` warm start and personalization schedule while adding a tensor-normalized proximal penalty anchoring each local head toward the `FedAvg` reference head.

---

## Key Results

### 1. Fresh-Confirmation Macro-F1 (Mean ± Std Across Paired Seeds)

Hyperparameters were selected strictly on validation splits of development seed `42` and frozen for fresh confirmation runs (`10` seeds on PneumoniaMNIST; `5` each on BreastMNIST and BloodMNIST).

| Method | PneumoniaMNIST (`Bottom-2`) | PneumoniaMNIST (`Mean`) | BreastMNIST (`Bottom-2`) | BreastMNIST (`Mean`) | BloodMNIST (`Bottom-2`) | BloodMNIST (`Mean`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `FedAvg` | `.4912 ± .1369` | `.6365 ± .0985` | `.4023 ± .1022` | `.4854 ± .1153` | `.5044 ± .0362` | `.5710 ± .0237` |
| `FedProx`-style | `.5020 ± .1398` | `.6383 ± .0992` | `.4023 ± .1022` | `.4854 ± .1153` | `.5065 ± .0361` | `.5651 ± .0269` |
| `q-FedAvg` | `.5648 ± .0921` | `.6748 ± .0741` | **`.4847 ± .0436`** | **`.6046 ± .0333`** | `.3712 ± .0603` | `.4282 ± .0261` |
| `FedPer` | **`.5800 ± .0990`** | **`.6996 ± .0817`** | `.4689 ± .0373` | `.5351 ± .0743` | `.4795 ± .0750` | `.5496 ± .0635` |
| `Head-FT` | `.5426 ± .1108` | `.6730 ± .0884` | `.4776 ± .0837` | `.5263 ± .1102` | `.5806 ± .0613` | `.6565 ± .0665` |
| `WarmFedPer` | `.5734 ± .0964` | `.6820 ± .0852` | `.4228 ± .1480` | `.4924 ± .1310` | `.5820 ± .0608` | `.6542 ± .0478` |
| `Ditto`-style | `.5522 ± .0739` | `.6954 ± .0583` | `.4438 ± .0490` | `.5257 ± .0665` | `.4206 ± .0427` | `.5063 ± .0232` |
| `ProxHead` | `.5480 ± .0904` | `.6584 ± .0934` | `.4228 ± .1480` | `.4939 ± .1344` | **`.5900 ± .0620`** | **`.6653 ± .0544`** |

<p align="center">
  <img src="reports/figures/confirmation_macro_f1.png" alt="Fresh-confirmation mean, worst-client, and bottom-two Macro-F1 across MedMNIST tasks" width="95%">
</p>

### 2. Paired Lower-Tail Comparison: `WarmFedPer` vs `FedAvg`

| Dataset | Δ Bottom-2 Macro-F1 | Seeds Improved | 95% Bootstrap CI | Wilcoxon p | Holm-Adjusted p |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PneumoniaMNIST | `+0.0822` | `9 / 10` | `[0.0470, 0.1230]` | `0.0039` | **`0.0117`** |
| BreastMNIST | `+0.0205` | `1 / 5` | `[0.0000, 0.0615]` | `1.0000` | `1.0000` |
| BloodMNIST | `+0.0776` | `5 / 5` | `[0.0492, 0.1102]` | `0.0625` | `0.1250` |

- **Task-dependent winners:** `FedPer` leads PneumoniaMNIST (`0.5800`), `q-FedAvg` leads BreastMNIST (`0.4847`), and `ProxHead` leads BloodMNIST (`0.5900`) by bottom-two Macro-F1.
- **Effect of head-level proximal penalty (`ProxHead` vs `WarmFedPer`):** Mixed across datasets (`-0.0254` on PneumoniaMNIST, `0.0000` tie on BreastMNIST, `+0.0080` on BloodMNIST).
- **Heterogeneity sensitivity (PneumoniaMNIST, 3 seeds):** Under severe skew ($\alpha = 0.1$), `ProxHead` records the highest mean bottom-two Macro-F1 (`0.5032` vs `0.2941` for `FedAvg`), while `FedPer` leads at $\alpha = 0.3$ (`0.6256`) and $\alpha = 1.0$ (`0.7622`).
- **Communication cost (binary model, 32-bit payloads):** `FedAvg` and `q-FedAvg` transfer `50.49 MiB` over 20 global rounds (`FedPer`: `50.29 MiB`); `WarmFedPer` and `ProxHead` transfer `75.64 MiB` across the 20 global rounds plus 10 adapter-sharing personalization rounds.

<p align="center">
  <img src="reports/figures/heterogeneity_sensitivity.png" alt="PneumoniaMNIST bottom-two Macro-F1 across Dirichlet alpha values" width="60%">
</p>

---

## Experimental Setup

| Parameter | Configuration |
| :--- | :--- |
| Backbone & Features | Frozen ImageNet-pretrained ResNet-18 (`512`-d features, precomputed at `96×96`) |
| Trainable Classifier | `512 → 128` adapter (`LayerNorm`, `ReLU`, `Dropout(0.15)`) + `128 → C` linear head |
| Trainable Parameters (Binary) | `65,920` adapter + `258` head (`66,178` total) |
| Clients & Heterogeneity | `5` simulated clients, Dirichlet α = 0.3 (sensitivity: α ∈ {0.1, 0.3, 1.0}) |
| Schedule | `20` global rounds, `10` personalization rounds, `1` local epoch, batch size `64` |
| Optimizer | `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`) for adapter methods; local `SGD` for `q-FedAvg` |

---

## Repository Structure

```text
fedclinic-fair/
├── docs/
│   └── FedClinic_Fair_Accepted_Manuscript.pdf   # Author-Accepted Manuscript (pre-Xplore)
├── notebooks/
│   └── fedclinic_fair_experiments.ipynb   # Full Colab-ready experimental pipeline & outputs
├── reports/
│   └── figures/                           # Exported study figures
├── src/
│   ├── config.py                          # Datasets, seeds, rounds, and hyperparameter grids
│   ├── fl_methods.py                      # Local AdamW/proximal updates and q-FedAvg aggregation
│   ├── metrics.py                         # Lower-tail aggregation, ECE, and Brier score
│   ├── models.py                          # FeatureClassifier and FedAvg parameter averaging
│   ├── partitioning.py                    # Reproducible Dirichlet client allocation & checks
│   └── stats.py                           # Percentile bootstrap CI, Holm adjustment, payload math
├── tests/
│   └── test_metrics_and_stats.py          # Unit tests for metrics, Holm p-values, and payloads
├── requirements.txt
└── README.md
```

---

## Reproducibility & Verification

Run the unit tests locally (standard library only):

```bash
python3 -m unittest discover -s tests -v
```

To reproduce the full multi-dataset federated experiments, install the dependencies in `requirements.txt` (or open [`notebooks/fedclinic_fair_experiments.ipynb`](notebooks/fedclinic_fair_experiments.ipynb) in Google Colab with a T4 GPU):

```bash
pip install -r requirements.txt
```

---

## Scope & Limitations

- Clients are simulated from label-skewed Dirichlet partitions of MedMNIST v2 rather than cross-hospital clinical silos.
- Frozen ImageNet-pretrained ResNet-18 features are extracted centrally; no formal differential privacy guarantees are implemented, and client-level lower-tail metrics do not measure demographic fairness.
- An exact-pixel audit detected `45` duplicate image groups (`18` spanning two official MedMNIST splits); their client-resolved effect remains unquantified under the official splits.

---

## Citation & IEEE Copyright Notice

This paper has been accepted for presentation at the **29th International Conference on Computer and Information Technology (IEEE ICCIT 2026)** (18–20 December 2026, Cox's Bazar, Bangladesh). The camera-ready version has been submitted and is currently awaiting conference presentation and IEEE Xplore indexing; the official IEEE Xplore URL and DOI will be linked here once published.

The [Author-Accepted Manuscript](docs/FedClinic_Fair_Accepted_Manuscript.pdf) is hosted in this repository in accordance with IEEE's post-acceptance self-archiving policy:

> © 2026 IEEE. Personal use of this material is permitted. Permission from IEEE must be obtained for all other uses, in any current or future media, including reprinting/republishing this material for advertising or promotional purposes, creating new collective works, for resale or redistribution to servers or lists, or reuse of any copyrighted component of this work in other works.

```bibtex
@inproceedings{shifat2026fedclinicfair,
  title     = {FedClinic-Fair: A Lower-Tail Evaluation of Personalized Federated Learning on MedMNIST},
  author    = {Shifat, Ahetasham and Rupom, Md. Ashique Anjam and Alisha, Rafia Zarin},
  booktitle = {2026 29th International Conference on Computer and Information Technology (ICCIT)},
  year      = {2026},
  address   = {Cox's Bazar, Bangladesh},
  organization = {IEEE}
}
```
