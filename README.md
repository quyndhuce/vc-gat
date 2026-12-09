# Uncertainty-Aware Graph Reasoning and Evidence-to-Language Transfer in Knowledge-Grounded Video Captioning

Official code and reproducibility repository for the paper:  
**"Uncertainty-Aware Graph Reasoning and Evidence-to-Language Transfer in Knowledge-Grounded Video Captioning"**  
Submitted to the *International Journal of Approximate Reasoning* (IJAR), Elsevier.

- **Anonymous Code Repository:** [https://anonymous.4open.science/r/vc-gat-E1C7/](https://anonymous.4open.science/r/vc-gat-E1C7/)
- **Dataset Archive (Figshare DOI):** [10.6084/m9.figshare.35113231](https://doi.org/10.6084/m9.figshare.35113231)
- **Dataset & Video Mirror (Google Drive):** [https://drive.google.com/drive/folders/1iTEHWfA5XfYW5Y1KvoFMofbhSpki2Dwv?usp=sharing](https://drive.google.com/drive/folders/1iTEHWfA5XfYW5Y1KvoFMofbhSpki2Dwv?usp=sharing)

---

## 📌 Executive Summary & Theoretical Structure (Section 5)

Cultural-heritage video captioning requires external historical and architectural knowledge, but **selecting clip-relevant facts**, **estimating deductive support and shared-premise dependencies**, and **expressing evidence with calibrated linguistic commitment** are distinct challenges. Our framework combines bounded visual--relational graph ranking (`VC-GAT`), operational fuzzy Horn aggregation with anytime shared-premise dependency screening, and decision-certified partial inference, followed by evidence-conditioned caption generation ($R(f) \in \{\texttt{OMIT}, \texttt{HEDGE}, \texttt{ASSERT}\}$).

```text
   Predicted Landmark (mu_L) & Local Fuzzy Heritage KG
             │
             ▼
┌───────────────────────────────────────────────────────────┐
│  Stage 1: Structural A1 Check & Decision-Certified Horn   │
│  (Indexed Prop. 3 / Unindexed DP C1--C2 Theorem 1 + Cor. 2)│
└────────────────────────────┬──────────────────────────────┘
                             │ c(f) = mu_L * mu_F_hat
                             ▼
┌───────────────────────────────────────────────────────────┐
│  Stage 2: 3-Regime Commitment + Dependency Screen         │
│  (R in {OMIT, HEDGE, ASSERT}; Prop. 2 U_bar_k >= tau_D)   │
└────────────────────────────┬──────────────────────────────┘
                             │ Top-K Selection via VC-GAT s(V, f)
                             ▼
┌───────────────────────────────────────────────────────────┐
│  Stage 3: Evidence-Conditioned Caption Generation (LoRA)  │
│  (Prompted Top-5 packet -> natural language caption Y)    │
└───────────────────────────────────────────────────────────┘
```

> **Semantics Separation Note:** Operational fuzzy support $\mu_F(B) = 1 - (1 - w_0)\prod_{D \in \mathcal{D}_L(B)}(1 - \operatorname{val}(D))$ (used for runtime regime assignment with $(\theta_M, \theta_H) = (0.25, 0.65)$ inclusive in SFT captioning, and $(0.50, 0.80)$ strict in standalone reasoning stress tests) is kept strictly distinct from Section 5.2's auxiliary Bernoulli possible-world model $\pi(B)$ (which screens shared-premise confidence inflation via anytime conditioning at $\tau_D = 0.70$).

### Theoretical Analysis Overview (Section 5 of Manuscript)

1. **Section 5.1 — Visual--Relational Ranking Dynamics (Theory A):**
   - **Lemma 1 (Bounded Pairwise Ranking Stability):** Visual pairs with margin $|D_{ij}| > t\,\delta_{\max}(\lambda_i + \lambda_j)$ strictly preserve their visual order under bounded graph residuals ($|\delta_i| \le 0.80$, $t_{\mathrm{dep}} = 0.40$).
   - **Boundary-Conditioned Local Sensitivity:** For $t \to 0^+$, pairwise accuracy follows $a(t) = a(0) + t\beta + o(t)$ with $\beta = f_D(0)\mathbb{E}[G \mid D=0]$.
   - **Exact Top-$K$ Crossing Identity:** Decomposes $\mathrm{nDCG}@K(t) - \mathrm{nDCG}@K(0)$ into Top-$K$ boundary replacements and internal Top-$K$ reorderings.
2. **Section 5.2 — Dependency-Aware Evidence Commitment (Theory B):**
   - **Proposition 1 & Corollary 1 (Dependency Inflation & Shared-Bottleneck Saturation):** Within the auxiliary possible-world model, noisy-OR upper-bounds union probability ($\pi(B) \le \nu_\vee(B)$), and shared premises cap $\pi_m \to x$ even as $\nu_m \to 1$.
   - **Proposition 2 (Anytime Dependency Envelope):** Conditioning on up to $k \le 3$ shared premises yields nested bounds $\bar L_k \le \pi(B) \le \bar U_k$, classifying candidates into \emph{admissible} ($\bar L_k \ge \tau_D$), \emph{rejected under the auxiliary model} ($\bar U_k < \tau_D$), or \emph{undecided}.
3. **Section 5.3 — Evidence-to-Language Transfer (Theory C):**
   - **Exact Recall & Reclassification Identities:** $R_C = R_A \cdot U + R_X$ partitions total recall into prompted availability $R_A$, generator utilisation $U$, and extra-evidence recall $R_X$, separating bookkeeping reclassification $\Delta_{\mathrm{reclass}}$ from net content shifts.
   - **6-Cell Claim Partition & Precision Trade-Off:** $\mathrm{CSR} = \mathrm{FP}\cdot\rho_{\mathrm{adj}}$ and $\Delta P = \frac{F_0\Delta T - T_0\Delta F}{N_0 N_1}$ explain macro vs.\ micro precision divergence.
   - **Joint Commitment Sensitivity:** $\eta_{AH} = \mathbb{P}(Y=\mathrm{Assert}\mid\mathrm{do}(\tau_A)) - \mathbb{P}(Y=\mathrm{Assert}\mid\mathrm{do}(\tau_H)) = \Delta_{\mathrm{Omit}} + \Delta_{\mathrm{Hedge}}$ measures net outcome redistribution under coupled directive--certainty cues.
4. **Section 5.4 — Decision-Certified Partial Inference:**
   - **Proposition 3 (Indexed Residual Bound):** Unconditional prefix upper bound $U_k^{\mathrm{adm}} = 1 - (1-L_k)(1-q_k)^{m-k}$ using sorted descending supports.
   - **Proposition 4 & Theorem 1 (Unindexed DP Bound & Structural A1 Certificate):** Inside-value upper bound $U_k^{\mathrm{DP}}$ holds whenever acyclic/disjoint checks C1--C2 certify Witness Assumption A1 ($33/34$ multi-support targets; remaining DAG triggers exact fallback).
   - **Corollary 2 (Decision-Certified Early Stopping):** Guarantees $\mathrm{Regime}(\mu_L\hat\mu_F) = \mathrm{Regime}(\mu_L\mu_F)$ whenever $[\mu_L L_k, \mu_L U_k]$ lies inside a single regime cell.
5. **Appendix G (Inherited Post-Hoc Diagnostics):** Documents cluster-level marginal false-admission risk control ($30/30$ parent-video splits), Bayes utility thresholds, and split conformal over-assertion risk control as standalone offline diagnostics rather than end-to-end caption guarantees.

### Scope Boundaries & Assurance Guardrails

- **Per-Fact Regime Preservation (Corollary 2):** Certifies discrete symbolic regime invariance under valid interval bounds; does *not* imply continuous ranking invariance without pairwise interval separation ($500/500$ Top-5 agreement in Hanoi hybrid mode is an empirical benchmark result).
- **Evidence-to-Language Limits:** Symbolic certification does *not* enforce surface decoding compliance or guarantee factual correctness of generated captions (in the 400-generation intervention on E6, $\eta_{AH}=+0.1900$ shifts outcomes $84.2\%$ toward omission rather than hedging).
- **Cross-Region Evaluation Scope:** HCMC-300 evaluation uses 3-fold parent-video-grouped *landmark-recogniser adaptation* (Recall@1 $91.33\%$) while freezing VC-GAT, Horn rules, thresholds, and LoRA weights from Hanoi; this is **not** fully zero-shot transfer.

---

## 📊 Key Benchmark Results (Matching Current Manuscript Tables 2–9)

All results below are recomputed directly from raw per-clip files and KG derivation stores via `python3 reproduce_all.py`:

| Manuscript Table | Benchmark / Evaluation Slice | Key Recomputed Metrics |
|:---|:---|:---|
| **Table 2 (Hanoi-500, `E1`–`E6`)** | `E6 Proposed (Full LoRA)` vs. `E5 Base` | FP: $0.7679$ vs. $0.8093$; CSR: $\mathbf{0.4642}$ vs. $0.2454$; BKR@5: $\mathbf{0.6813}$ vs. $0.5683$; KR: $\mathbf{0.3917}$ vs. $0.3195$; VSP: $0.6282$; VFAR: $0.2613$ |
| **Table 3 (VC-GAT Ranking)** | Same-checkpoint ($t=0 \to 0.40$) / vs. Cross-Attn | $\mathrm{nDCG}@5$: $0.3501 \to \mathbf{0.3899}$ ($+0.03984$, boundary repl. $+0.02268$, internal $+0.01716$); vs. Cross-Attn ($0.3038$): $\Delta=+0.0861$ [$+0.0432, +0.1335$] |
| **Table 4 (Controlled A4)** | Open-subgraph predicted-landmark `A0 / A1 / A2` | $R_A$: $0.1186 \to 0.1423$; $\Delta\mathrm{KR}=-0.0029$ ($p=0.7469$); `A2` operational: $\mathrm{FP}=0.6815$, $\mathrm{CSR}=0.3133$, $\mathrm{KR}=0.2553$, $\mathrm{VFAR}=0.3195$ |
| **Table 5 (Dependency X3/X3b)** | $N=98$ X3b tractable & $N=376$ shared-premise | X3b width $W_0=0.1521 \to W_3=0.0290$, resolved $81.6\% \to 96.9\%$; $45/47$ resolved shared-premise cases rejected under auxiliary model |
| **Table 6 (Commitment Interv.)** | $400$-gen paired $\mathrm{do}(\tau_A)\to\mathrm{do}(\tau_H)$ | E6 $\eta_{AH}=+0.1900$ ($p<0.001$): $\Delta_{\mathrm{Omit}}=+0.1600$ ($p<0.001$), $\Delta_{\mathrm{Hedge}}=+0.0300$ (n.s.) |
| **Table 8 (Certified Horn X2)** | Hybrid vs. Exhaustive ($12{,}391$ derivs) | $4{,}096$ derivs ($-66.94\%$ saved), $0$ flips, $500/500$ Top-5 set & order; SSD SQLite $25.39\to 16.44$\,ms ($1.54\times$ warm), `dbm` $87.83\to 62.32$\,ms ($1.41\times$) |
| **Table 9 (HCMC-300, Sec. 6.7)** | `E6 Proposed` vs. `E2 Text-RAG` & `E5 Base` | `E6`: FP $0.8920$, CSR $\mathbf{0.7196}$, BKR@5 $0.8744$, VSP $0.5125$, VFAR $\mathbf{0.0596}$ (vs. `Text-RAG` BKR@5 $0.9437$, VSP $0.3370$) |

---

## 📂 Repository Directory Layout

```text
TransMTL_OntoKG-main/
├── README.md                             # Publication guide & reproduction documentation
├── requirements.txt                      # Dependencies tiered by reproduction vs. full training
├── config.yaml                           # Master system configuration and default hyperparameters
│
├── src/                                  # Reusable core library for reasoning, grounding & evaluation
│   ├── reasoning/                        # Fuzzy Horn reasoning, monotone bounds & solver
│   │   ├── bounds.py                     # Proposition 2, 2a, Corollary 1 bounding routines
│   │   ├── horn_rules.py                 # Ontology Horn rules and attenuation factors (lambda=0.90)
│   │   ├── engine.py                     # DecisionCertifiedHornSolver (Analytical + BnB + Fallback)
│   │   └── persistent_store.py           # Disk-backed B-Tree storage store on NVMe SSD
│   ├── grounding/                        # Visual grounding and graph attention modules
│   │   ├── vc_gat.py                     # Degree-debiased attention (gamma=0.40) & hub dampening
│   │   └── landmark_gate.py              # Visual landmark gate, temperature scaling & calibration
│   ├── conformal/                        # Conformal risk control (Propositions 5 & 6)
│   │   └── risk_control.py               # Distribution-free finite-sample calibration
│   ├── captioning/                       # Prompt formatting & epistemic regimes
│   │   └── prompt_builder.py             # Assert / Hedge / Omit prompt compilation
│   └── evaluation/                       # Evaluation metrics and statistical testing
│       ├── metrics.py                    # nDCG@K, Precision@K, Recall@K, BKR@K, VFAR, CSR
│       └── bootstrap.py                  # Hierarchical parent-video cluster bootstrap (B=10,000)
│
├── experiments/                          # Zero-hardcode reproduction runners computing metrics from raw outputs
│   ├── reproduce_all.sh                  # Master bash script running all 10 raw-data verification steps
│   ├── reproduce_table3_certified_horn.py # Protocol X2: Certified Horn inference & NVMe SSD benchmark
│   ├── reproduce_table4_derivation_depth.py # Theory B / X3 / X3b: Anytime conditioning, WMC & tier shifts
│   ├── reproduce_table5_vcgat_ranking.py # Theory A + A4: VC-GAT ranking, paired bootstrap & downstream A0-A2
│   ├── reproduce_table6_landmark_calibration.py # X4a / X4b / X5 & 30/30 parent-video conformal evidence admission
│   ├── reproduce_table7_end2end_captioning.py # Hanoi-500 (E1-E6, packet adherence & ablations from raw captions)
│   ├── reproduce_table11_cross_domain_hcmc.py # HCMC-300 (E1-E6 cross-region transfer from raw captions)
│   ├── reproduce_theory_c_and_intervention.py # Theory C recall/precision decomposition & 400-gen intervention
│   ├── reproduce_proposition_2b_2c_stress.py # Stress tests for bounded residuals & degree damping
│   ├── reproduce_persistent_storage_benchmark.py # Physical NVMe SSD persistent storage benchmark
│   ├── reproduce_figure2_certification_dependency.py # Certification & conditioning figure data check
│   ├── reproduce_figure3_conformal_risk.py # Conformal risk-coverage figure data check
│   ├── phase1/
│   │   ├── evaluation_engine_v3_frozen.py # Canonical v3 per-clip evaluator (Hanoi/HCMC + VSP/EAP/OVR)
│   │   └── run_comprehensive_evaluator_and_tables.py # Identical v3 comprehensive table generator
│   ├── audit/
│   │   └── run_dual_eval_audit_and_export.py # Hanoi-500 conditional & all-clip bootstrap audit
│   └── outputs/                          # JSON reports and benchmark logs
│
├── tests/                                # Automated integrity & theoretical property unit tests
│   ├── test_checkpoint_hashes.py         # SHA-256 verification of frozen checkpoints, raw captions & evaluators
│   ├── test_proposition_2_solver_certification.py # Solver correctness & zero-flip guarantee
│   ├── test_proposition_2b_2c_stress.py  # Bounded-residual & degree-damping empirical stress tests
│   ├── test_proposition_5_6_conformal_risk.py # Conformal risk bounds & finite-sample coverage
│   ├── test_theory_properties.py         # Numerical validation on 10,000 Horn programs
│   ├── test_gate_check_m0_assumptions.py # Verification of Assumption A1 structural conditions
│   └── test_persistent_storage.py        # NVMe SSD disk store speedup verification
│
├── data/                                 # Datasets, Ground Truth FKGs, and Manifests
│   ├── fkg_per_kb/                       # Fused heritage knowledge graphs (Hanoi & HCMC)
│   ├── caption_dataset/                  # Benchmark captions (Hanoi-500, HCMC-300, Val-149)
│   ├── unified_coco_dataset/             # Grounding annotations and bounding boxes
│   └── scene_conditioned_gold/           # Gold-standard scene-conditioned Horn evidence
│
├── figures/                              # Publication vector PDF and high-res PNG figures
│   ├── Figure1_overall_architecture.png  # System architecture diagram
│   ├── Figure2_theory_certification_dependency.pdf # Early stopping dependency envelope
│   └── Figure3_conformal_risk_coverage.pdf # Conformal risk-coverage calibration curve
│
├── tables/                               # Generated publication LaTeX table snippets
├── results/                              # Benchmark CSV summaries and raw metric logs
└── legacy_archive/                       # Safely archived exploratory and historical scripts
```

---

## 💾 Dataset & Video Clips Download

The complete cultural heritage knowledge graph, verified scene-conditioned Horn evidence, benchmark splits, and 4,346 cut video clips are accessible via:

1. **Google Drive Mirror (Clean Benchmark Package & Cut Video Clips):**  
   🔗 **[Google Drive Dedicated Folder](https://drive.google.com/drive/folders/1iTEHWfA5XfYW5Y1KvoFMofbhSpki2Dwv?usp=sharing)**
   - `vc_gat_dataset_clean_462M.tar.gz` (2.24 GB): Master benchmark archive containing:
     - `data/caption_dataset/`: Benchmark captions across epistemic regimes (Hanoi-500, HCMC-300, Val-149).
     - `data/fkg_per_kb/`: Complete fused fuzzy knowledge graphs (13,553 facts across 4,093 cultural landmarks).
     - `data/unified_coco_dataset/annotations/`: Object and concept grounding annotations with bounding boxes.
     - `data/dataset_splits_scheme_A_parent.json`: Canonical parent-video disjoint train/val/test splits.
     - `scene_conditioned_gold/`: Ground-truth Horn-complete evidence and contrastive challenge pairs.
     - `experiments/features/`: Pre-extracted visual scene graph features (`.pkl`, `.npy`), enabling instant reproduction without raw video decoding.
   - `videos/` (50.6 GB): Complete 4,346 cut video clips (Train: 3,227 clips, Test: 1,119 clips) directly fed into the multimodal models.

2. **Figshare Open Science Repository (DOI):**  
   🔗 **[Figshare Dataset Record (DOI: 10.6084/m9.figshare.35113231)](https://doi.org/10.6084/m9.figshare.35113231)**  
   Permanent academic repository for long-term open access preservation.

---

## ⚡ Quickstart

### 1. Installation

To reproduce the paper's theoretical validations, benchmarks, and statistical evaluations on CPU, install Tier 1 dependencies:

```bash
# Clone the repository (or unpack the supplementary archive)
git clone <ANONYMIZED_REPOSITORY_URL>
cd vc-gat

# Create environment (Python 3.10+)
python3 -m venv venv
source venv/bin/activate

# Install reproduction dependencies
pip install -r requirements.txt
```

### 2. Scientific Integrity & Zero-Hardcode Verification Guarantee

Every metric, confidence interval, and hypothesis test produced by `reproduce_all.py` and `experiments/reproduce_all.sh` is **recomputed dynamically from raw per-clip predictions, raw KG derivations (`experiments/fkg_certainty_redesign/fused_facts_dst_v2.json`), and frozen checkpoints** — **no summary table contains hardcoded values**. All uncertainty intervals use hierarchical parent-video cluster bootstrap ($B = 10{,}000$, `seed = 42`; `60` Hanoi source videos, `26` HCMC source videos).

#### Raw Prediction & Evaluation Artifact Manifest

| Benchmark / Suite | Reproduction Command (Server CPU) | Raw Prediction / Input Files | SHA-256 Prefix | Bootstrap Unit |
|:---|:---|:---|:---|:---|
| **Hanoi-500 Captioning (`E1`–`E6` + Ablations)** | `python3 experiments/reproduce_table7_end2end_captioning.py` | `experiments/phase1/hanoi/captions.jsonl` (`3,000` lines)<br>`data/caption_dataset/test_500_balanced_all_models_captions_scientific_vcgat.json` | `9ed54425...`<br>`83e54122...` | `60` parent videos ($B=10{,}000$) |
| **HCMC-300 Cross-Region (`E1`–`E6`)** | `python3 experiments/reproduce_table11_cross_domain_hcmc.py` | `experiments/phase1/hcmc/captions.jsonl` (`1,800` lines)<br>`data/hcmc_benchmark/hcmc_300_x5_dataset.jsonl` | `b389b3ca...`<br>`f1eed74e...` | `26` parent videos ($B=10{,}000$) |
| **VC-GAT Ranking, Theory A & A4 Downstream (`A0`–`A2`)** | `python3 experiments/reproduce_table5_vcgat_ranking.py` | `table22_per_clip_metrics.csv`<br>`research/theory_A/results/candidate_scores.parquet`<br>`research/theory_A/results/task3_a4_captions.json` (`1,500` captions) | `bcb176dd...`<br>—<br>`c45f40fa...` | `60` parent videos ($B=10{,}000$) |
| **Certified Horn Inference (Protocol X2, RAM & NVMe SSD)** | `python3 experiments/reproduce_table3_certified_horn.py` | `experiments/fkg_certainty_redesign/fused_facts_dst_v2.json` | — | `500` clips / 10 SSD trials |
| **Anytime Conditioning, WMC & Theory B Tier Shifts** | `python3 experiments/reproduce_table4_derivation_depth.py` | `results/X3_extended_conditioning_and_wmc_details.json` (`384` facts)<br>`experiments/fkg_certainty_redesign/fused_facts_dst_v2.json` | `b1216750...`<br>— | Exact per-fact / `9,007` candidates |
| **Calibration, Conformal Risk & Evidence Admission (`X4/X5`)** | `python3 experiments/reproduce_table6_landmark_calibration.py` | `data/caption_dataset/generated_captions_test_balanced_500_vcgat.jsonl`<br>`audit_artifacts_reconciliation/raw_candidate_predictions_hanoi500.csv` | —<br>`de4a471a...` | `30/30` video splits ($B=10{,}000$) |
| **Theory C Decomposition & 400-Gen Intervention** | `python3 experiments/reproduce_theory_c_and_intervention.py` | `experiments/phase1/hanoi/captions.jsonl`<br>`research/theory_C/results/commitment_intervention_per_clip.csv` (`400` captions) | `9ed54425...`<br>`8e3aeb2e...` | `60` parent videos ($B=10{,}000$) |

> **Table 2 (Hanoi-500) & Table 9 (HCMC-300, Section 6.7) Frozen Evaluator Specification:**
> - **Code Version & Evaluators:** Both `experiments/phase1/evaluation_engine_v3_frozen.py` and `experiments/phase1/run_comprehensive_evaluator_and_tables.py` are byte-for-byte identical (`SHA-256: bdd6ff24...`). Hanoi-500 main/ablation metrics (`FP`, `CSR`, `BKR@5`, `KR`, `VFAR`, 95% CIs, Holm-Bonferroni p-values) use shared bootstrap replicates in `experiments/audit/run_dual_eval_audit_and_export.py` (`SHA-256: 60cc2d41...`, output: `experiments/phase1/audit/hanoi500_cluster_bootstrap_dual_summary.json`) plus `VSP` from `evaluation_engine_v3_frozen.py` (`experiments/phase1/tables/table7a_hanoi_comprehensive.csv`). HCMC-300 metrics use `evaluation_engine_v3_frozen.py` (`experiments/phase1/tables/table7b_hcmc_comprehensive.csv`).
> - **Counting Rules & Clusters:** All v3 caption evaluators strip the repeated template sentence containing `"distinguished heritage architecture"` prior to claim matching (consistent across Table 2, Table 9, Theory C recall/precision decomposition, and Appendix observational counts: `685` E5 and `979 = 823 + 156` E6 realisations) and resample at the parent-video level (`60` Hanoi clusters; `26` HCMC clusters; `B = 10,000`, `RandomState(42)`). Deprecated v1 outputs (`experiments/phase1/{hanoi,hcmc}/metrics_summary.json` from `evaluation_engine.py`) are excluded from manuscript tables.
> - **Minimal Domain Recomputation Commands (including `CSR` and `BKR@5` for `E5`/`E6` + 95% CI):**
>   - Hanoi-500: `python3 experiments/reproduce_table7_end2end_captioning.py` (reads `experiments/phase1/hanoi/captions.jsonl`)
>   - HCMC-300: `python3 experiments/reproduce_table11_cross_domain_hcmc.py` (reads `experiments/phase1/hcmc/captions.jsonl`)

### 3. Four Tiers of Reproducibility

| Tier | Scope | Hardware | Execution Time | Command |
|:---|:---|:---:|:---:|:---|
| **Level 1: Cryptographic Integrity** | SHA-256 verification of all frozen checkpoints, raw captions, and evaluators | Any CPU | < 2 sec | `python3 tests/test_checkpoint_hashes.py` |
| **Level 2: Raw-to-Metric Recomputation** | Recomputes all tables, cluster bootstraps & p-values from raw predictions/KG stores (zero hardcoding) | Server CPU | ~2–4 min | `python3 reproduce_all.py` or `bash experiments/reproduce_all.sh` |
| **Level 3: Fresh Model Inference (Optional)** | Re-runs neural forward passes & decoding (`--from-checkpoints`, Phase 1 pipeline, A4, or 400-gen GPU runs) | GPU + CUDA | 5–20 min | `python3 experiments/phase1/run_phase1_pipeline.py` |
| **Level 4: Full Training from Scratch** | Retrains landmark recogniser, VC-GAT ranker, and Qwen2.5-3B LoRA adapter | GPU (A100 / 5090) | 4–6 hrs | See `experiments/phase1/` & `experiments/fact_to_caption/` scripts |

### 4. Run Automated Integrity & Property Tests

```bash
# Verify untampered checkpoints and raw prediction artifacts (SHA-256)
python3 tests/test_checkpoint_hashes.py

# Verify theoretical properties (Witness A1, C1/C2, Harris-FKG, BnB, CRC, persistent store)
python3 -m unittest discover tests/

# Verify Theory A synthetic properties (7/7 scenarios, including exact endpoint ties at t=0.40)
python3 research/theory_A/tests/test_theory_A.py
```

### 5. One-Click Master Reproduction on Server (Level 1 + Level 2)

```bash
# Runs hash checks, unit tests, and full raw-data recomputation across all manuscript tables
python3 reproduce_all.py

# Equivalent shell entrypoint (includes stress tests and figure data verification)
bash experiments/reproduce_all.sh
```

---

## 🔬 Table-by-Table Reproduction Guide

Every benchmark can be recomputed individually on the server directly from raw prediction and derivation artifacts:

### 1. Decision-Certified Partial Horn Reasoning Benchmark (Protocol X2)
Recomputes derivation counts, epistemic regime flips, Top-5 contender agreement, RAM runtime, and NVMe SSD wall-clock latency (`SQLite WITHOUT ROWID` and `dbm` across warm and `POSIX_FADV_DONTNEED`-evicted cold caches) directly from `fused_facts_dst_v2.json`:
```bash
python3 experiments/reproduce_table3_certified_horn.py
```

### 2. Anytime Conditioning, Exact WMC Gaps & Theory B Tier Shifts (Protocols X3 / X3b)
Recomputes nested interval widths $W_k = \bar U_k - \bar L_k$, $\tau_D=0.70$ decision resolution on all $376$ shared-premise facts and $N=98$ X3b facts, exact WMC optimism gaps across $362/384$ solved targets, and all $1{,}687/9{,}007$ dependency-screening candidate tier shifts:
```bash
python3 experiments/reproduce_table4_derivation_depth.py
```

### 3. VC-GAT Grounding, Theory A Ranking Dynamics & Controlled A4 Downstream
Recomputes paired Cross-Attention vs.\ VC-GAT cluster bootstrap statistics across all 6 evaluation slices (`table22_per_clip_metrics.csv`, or pass `--from-checkpoints` to re-run PyTorch checkpoint forward passes), runs Theory A same-checkpoint analyses (`run_theory_A.py`), and evaluates controlled frozen-generator `A0/A1/A2` captions (`task3_a4_captions.json`):
```bash
python3 experiments/reproduce_table5_vcgat_ranking.py
# Or re-run VC-GAT / Cross-Attention checkpoint forward passes before bootstrapping:
python3 experiments/reproduce_table5_vcgat_ranking.py --from-checkpoints
# Audit 5-fold & matched-ratio strictly parent-video-disjoint Train/Val retraining (GPU/CPU):
python3 research/theory_A/scripts/verify_pv_disjoint_split.py
```

### 4. Calibration, Bayes Utility Thresholds & Conformal Risk Control (Protocols X4a / X4b / X5)
Recomputes claim-level AUROC/AURC/ECE (`X4a`), Bayes-optimal thresholds (`X4b`), split conformal over-assertion risk (`X5`), and `30/30` parent-video cluster evidence admission across `78,800` candidate rows:
```bash
python3 experiments/reproduce_table6_landmark_calibration.py
```

### 5. Hanoi-500 End-to-End Captioning, Packet Adherence & Retrained Ablations
Recomputes `FP`, `CSR` (conditional and all-clip), `BKR@5`, `KR`, `VSP`, `VFAR`, packet adherence (`EAP`, `OARgen`, `OVR`), and Holm-Bonferroni corrected contrasts for `E1`–`E6` and all retrained ablations directly from raw captions (`experiments/phase1/hanoi/captions.jsonl`):
```bash
python3 experiments/reproduce_table7_end2end_captioning.py
```

### 6. HCMC-300 Cross-Region Transfer (with Supervised Landmark-Recognizer Adaptation)
Recomputes `E1`–`E6` metrics, paired `E6 - E5` contrasts, and packet adherence directly from raw HCMC captions (`experiments/phase1/hcmc/captions.jsonl`) over `26` parent-video clusters (using 3-fold grouped recogniser adaptation rather than zero-shot transfer):
```bash
python3 experiments/reproduce_table11_cross_domain_hcmc.py
```

### 7. Theory C Recall/Precision Decomposition & 400-Generation Commitment Intervention
Recomputes per-clip recall decomposition $R_C = R_A U + R_X$, the disjoint claim partition, the $264$-clip precision trade-off check, and re-classifies all $400$ controlled intervention captions (`ASSERT` vs.\ `HEDGE`) directly from raw caption text with $B=10{,}000$ cluster bootstrap:
```bash
python3 experiments/reproduce_theory_c_and_intervention.py
```

### 8. Figure Verification & Legacy Stress Tests
```bash
python3 experiments/reproduce_proposition_2b_2c_stress.py
python3 experiments/reproduce_figure2_certification_dependency.py
python3 experiments/reproduce_figure3_conformal_risk.py
```

---

## 🛠 Citation & Contact

```bibtex
@article{anonymous2026uncertainty,
  title={Uncertainty-Aware Graph Reasoning and Evidence-to-Language Transfer in Knowledge-Grounded Video Captioning},
  author={Anonymous Authors},
  journal={Submitted to International Journal of Approximate Reasoning},
  year={2026}
}
```

*Note: Author identities, contact emails, and institutional affiliations have been omitted for double-blind peer review.*
