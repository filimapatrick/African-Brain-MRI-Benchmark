# African Clinical Brain MRI Benchmark for Robust AI Evaluation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MONAI](https://img.shields.io/badge/MONAI-v1.3-blue)](https://monai.io/)
[![TorchIO](https://img.shields.io/badge/TorchIO-v0.18-green)](https://torchio.github.io/)

Medical AI has achieved remarkable success in brain MRI analysis. However, most publicly available benchmarks are derived from homogeneous research datasets acquired using standardized imaging protocols, high-field MRI scanners, and carefully controlled acquisition environments. These benchmarks often fail to represent the severe imaging variability encountered in routine clinical practice, particularly within resource-limited settings such as low- and middle-income countries (LMICs).

This repository introduces the **African Clinical Brain MRI Benchmark (Afri-Brain-Bench)**, a standardized benchmark ecosystem designed to evaluate the robustness, generalizability, calibration, and explainability of machine learning and deep learning models under realistic clinical imaging conditions in Africa.

Rather than merely maximizing predictive accuracy on clean, homogeneous datasets, this benchmark shifts the focus to establishing rigorous, reproducible evaluation protocols for developing clinically resilient AI systems capable of handling real-world domain shifts.

---

## Table of Contents
- [Overview](#overview)
- [Motivation & Clinical Domain Shift](#motivation--clinical-domain-shift)
- [Benchmark Goals](#benchmark-goals)
- [Research Questions](#research-questions)
- [Benchmark Contributions](#benchmark-contributions)
- [Clinical Dataset Details](#clinical-dataset-details)
  - [Institutional Profiles](#institutional-profiles)
  - [Disease Distribution](#disease-distribution)
  - [Dataset Characteristics](#dataset-characteristics)
- [Benchmark Tasks](#benchmark-tasks)
- [Standardized Preprocessing Pipeline](#standardized-preprocessing-pipeline)
- [Baseline Models](#baseline-models)
- [Benchmark Metrics](#benchmark-metrics)
- [Evaluation Rules](#evaluation-rules)
- [Explainability Benchmark](#explainability-benchmark)
- [Statistical Evaluation Framework](#statistical-evaluation-framework)
- [Project Structure](#project-structure)
- [Expected Figures & Tables](#expected-figures--tables)
- [Expected Outcomes](#expected-outcomes)
- [Limitations & Future Work](#limitations--future-work)
- [Citation](#citation)

---

## Overview

Artificial intelligence systems in neuroimaging are notoriously sensitive to domain shift. While models trained on research repositories (e.g., ADNI, UK Biobank) achieve high performance locally, their accuracy drops precipitously when deployed in clinical environments with heterogeneous scanners, varying acquisition parameters, and lower image quality.

This project addresses this issue by introducing a retrospective, anonymized structural brain MRI dataset of **225 subjects** collected from three Nigerian hospitals. The benchmark provides a complete framework—encompassing standardized preprocessing, pre-defined cross-hospital splits, calibration assessments, post-hoc explainability, and statistical significance checks—to evaluate whether AI models are ready for real-world deployment in African clinical environments.

---

## Motivation & Clinical Domain Shift

Clinical MRI acquisitions in Sub-Saharan Africa and other LMICs exhibit significant technical heterogeneity. Standardizing scan parameters is often challenging due to clinical throughput pressures, urgent scanner maintenance constraints, and differing equipment resources. 

The primary sources of clinical domain shift evaluated in this benchmark include:
* **Hardware Diversity:** Heterogeneous scanner manufacturers (GE, Siemens, Philips) and varying field strengths (predominantly $\le$ 1.5T clinical systems).
* **Acquisition Heterogeneity:** Variable voxel spacing, slice thickness, and predominantly 2D acquisitions rather than isotropic 3D scans.
* **Clinical Artifacts:** High prevalence of patient motion artifacts, blur, susceptibility artifacts, and severe intensity non-uniformity (bias fields).

Afri-Brain-Bench deliberately preserves these sources of clinical variability, providing a testbed for evaluating the true clinical utility and safety of neuroimaging AI models.

---

## Benchmark Goals

The benchmark is organized around five primary objectives:

```mermaid
graph TD
    A[Afri-Brain-Bench Goals] --> B(Goal 1: Standardized Clinical Dataset)
    A --> C(Goal 2: Reproducible Evaluation Protocols)
    A --> D(Goal 3: Prioritize Robustness over Pure Accuracy)
    A --> E(Goal 4: Joint Calibration & Explainability Metrics)
    A --> F(Goal 5: Multi-Institution Framework)
```

1. **Standardized African Dataset:** Provide a representative clinical brain MRI dataset reflecting real-world African neuroimaging practices.
2. **Reproducible Evaluation Protocols:** Establish strict, non-overlapping train/validation/test splits and standardized pipelines.
3. **Robust AI Promotion:** Penalize overfitted, brittle models and reward architectures that maintain stable performance under distribution shift.
4. **Calibration & Explainability:** Evaluate *how* models make decisions (via Grad-CAM) and their confidence reliability (via calibration metrics) alongside standard diagnostic performance.
5. **Multi-Institution Comparison:** Facilitate transparent benchmarks across models, preprocessing toolkits, and clinical sites.

---

## Research Questions

### Primary Question
* Can deep learning models maintain robust diagnostic performance when evaluated on heterogeneous clinical brain MRI scans from Sub-Saharan Africa?

### Secondary Questions
1. Which neural network architectures generalize best to out-of-distribution clinical cohorts?
2. Which neurological conditions are easiest to classify, and which remain highly vulnerable to clinical image artifacts?
3. How does clinical image quality (motion, SNR, slice thickness) quantitatively influence model performance?
4. How much performance variability is induced by changing the clinical center (hospital-level domain shift)?
5. Which models are best calibrated (i.e., communicate their uncertainty reliably)?
6. How anatomically stable and clinically plausible are post-hoc explainability maps (e.g., Grad-CAM) under clinical domain shift?

---

## Benchmark Contributions

Afri-Brain-Bench offers a complete diagnostic benchmark ecosystem:
* **Multi-Centre African MRI:** Sourced from three distinct clinical institutions in Nigeria.
* **Multiple Neurological Conditions:** Covers major clinical indications (Hydrocephalus, Parkinson's Disease, Dementia, Epilepsy, and Healthy Controls).
* **Real-World Clinical Quality:** Intentionally includes standard clinical artifacts and protocol variations.
* **Standardized Preprocessing Pipeline:** Out-of-the-box scripts for bias correction, brain extraction, and intensity alignment.
* **Fixed Benchmark Splits:** No-leakage, patient-level train/validation/test splits.
* **Extensive Baseline Suite:** Machine learning (SVM, RF) and deep learning (ResNet, DenseNet, EfficientNet, ConvNeXt) baselines.
* **Calibration & Uncertainty Scoring:** Pre-built evaluation for Expected Calibration Error (ECE) and Brier Score.
* **Explainability Evaluation:** Integrated Grad-CAM visualization scripts with targeted anatomical ROI analysis.
* **Rigorous Statistical Suite:** Bootstrap confidence intervals, McNemar tests, and mixed-effects model testing.

---

## Clinical Dataset Details

### Institutional Profiles

MRI examinations were retrospectively collected from three representative clinical centers in Nigeria:

| Hospital | Code | Type | Clinical Context & Infrastructure |
| :--- | :--- | :--- | :--- |
| **LifeBridge Hospital** | `lifebridge` | Private Diagnostic Centre | High throughput, modern diagnostic imaging suite, variable protocols. |
| **University of Port Harcourt Teaching Hospital** | `upth` | Federal Teaching Hospital | Tertiary referral center, diverse patient demographics, older hardware constraints. |
| **Rivers State University Teaching Hospital** | `rsuth` | State Teaching Hospital | Public healthcare facility, wide clinical pathology distribution, challenging acquisition environments. |

### Disease Distribution

The benchmark dataset comprises **225 clinical MRI examinations** categorized across five distinct cohorts:

| Target Class | Description | Subjects | Clinical Focus Area |
| :--- | :--- | :--- | :--- |
| **Hydrocephalus** | Ventricular enlargement & CSF dynamics | 70 | Large structural changes, high clinical visibility |
| **Dementia** | Cortical and hippocampal atrophy | 40 | Regional tissue loss, subtle structural markers |
| **Parkinson's Disease** | Subcortical and brainstem pathology | 35 | Microscopic/subtle changes on structural scans |
| **Epilepsy** | Mesial temporal sclerosis / structural anomalies | 30 | Focal structural alterations, challenging detection |
| **Healthy Controls** | Asymptomatic / negative clinical reports | 50 | Baseline structural reference |
| **Total** | **All cohorts** | **225** | **Heterogeneous real-world clinical mix** |

### Dataset Characteristics

Unlike standardized research cohorts, Afri-Brain-Bench is characterized by high technical variance:
* **Sequences:** Predominantly 2D T1-weighted structural MRI.
* **Scanners:** Mostly 1.5T scanners and below, spanning multiple scanner generations.
* **Resolution:** Highly varying voxel spacing and slice thickness (coarse axial/sagittal slices).
* **Artifacts:** Retained clinical motion artifacts, blur, susceptibility artifacts, and field inhomogeneities.

---

## Benchmark Tasks

Models are evaluated on seven standardized tasks:

```
                      ┌──────────────────────────────────────────────┐
                      │            Afri-Brain-Bench Tasks            │
                      └──────────────────────┬───────────────────────┘
                                             │
      ┌──────────────────┬───────────────────┼───────────────────┬──────────────────┐
      ▼                  ▼                   ▼                   ▼                  ▼
┌───────────┐      ┌───────────┐       ┌───────────┐       ┌───────────┐      ┌───────────┐
│  Task 1   │      │  Task 2   │       │  Task 3   │       │  Task 4   │      │  Task 5   │
│5-Class Clf│      │Binary Det │       │Disease-Sp.│       │Cross-Hosp │      │   LOHO    │
└───────────┘      └───────────┘       └───────────┘       └───────────┘      └───────────┘
                                             │                   │
                                             ▼                   ▼
                                       ┌───────────┐       ┌───────────┐
                                       │  Task 6   │       │  Task 7   │
                                       │Quality Rob│       │Explainable│
                                       └───────────┘       └───────────┘
```

* **Task 1: Multi-class Disease Classification:** Classify input scans into one of five categories (Hydrocephalus, Parkinson's, Dementia, Epilepsy, or Healthy).
* **Task 2: Binary Disease Detection:** Predict whether a subject has a neurological pathology vs. a Healthy Control.
* **Task 3: Disease-Specific Classification:** Individual binary classification experiments (e.g., Hydrocephalus vs. Healthy, Dementia vs. Healthy).
* **Task 4: Cross-Hospital Evaluation:** Train on data from one hospital (e.g., `lifebridge`) and test on another (e.g., `upth`) to assess domain transfer.
* **Task 5: Leave-One-Hospital-Out (LOHO):** Train on two hospitals (e.g., `lifebridge` + `upth`) and evaluate generalization on the third (`rsuth`).
* **Task 6: Image Quality Robustness:** Evaluate performance stratified across image quality cohorts (High vs. Moderate vs. Low quality).
* **Task 7: Explainability Evaluation:** Assess the spatial stability and biological correctness of post-hoc explanation maps (e.g., Grad-CAM) under acquisition variations.

---

## Standardized Preprocessing Pipeline

To ensure comparative fairness, all submitted models must use the identical preprocessing pipeline implemented in the `preprocessing/` module. The pipeline converts heterogeneous raw MRI scans into standardized tensors:

```
  Heterogeneous MRI
         │
         ▼
 ┌───────────────┐
 │   DICOM/NIfTI │ ──► Standardizes raw file formats
 └───────────────┘
         │
         ▼
 ┌───────────────┐
 │  Orientation  │ ──► Conforms orientation to RAS/LPS coordinates
 └───────────────┘
         │
         ▼
 ┌───────────────┐
 │ N4 Bias Corr. │ ──► Corrects magnetic field non-uniformity
 └───────────────┘
         │
         ▼
 ┌───────────────┐
 │Skull Stripping│ ──► Extracts brain parenchymal tissue
 └───────────────┘
         │
         ▼
 ┌───────────────┐
 │   Intensity   │ ──► Standardizes voxel intensity ranges
 └───────────────┘
         │
         ▼
 ┌───────────────┐
 │   Resampling  │ ──► Resamples to isotropic voxel grid
 └───────────────┘
         │
         ▼
 ┌───────────────┐
 │Resize & Norm. │ ──► Rescales spatial dimensions & performs Z-Score normalization
 └───────────────┘
         │
         ▼
   Model Ready
```

---

## Baseline Models

We provide pre-implemented baseline models in the `baselines/` directory:

### Classical Machine Learning Baselines
* **Logistic Regression:** Trained on flattened raw voxel inputs or radiomics features.
* **Support Vector Machine (SVM):** Linear and RBF kernel classifiers.
* **Random Forest:** Ensemble of decision trees trained on extracted brain feature maps.

### Deep Learning Baselines
* **ResNet-18 (2D/3D):** Standard residual learning architecture.
* **DenseNet-121 (2D/3D):** Feature-reuse architecture highly suited for medical images.
* **EfficientNet-B0 (2D/3D):** Parameter-efficient, compound-scaled baseline.
* **ConvNeXt Tiny (2D/3D):** Modernized convolutional architecture.

---

## Benchmark Metrics

Models are evaluated across five distinct performance axes:

| Evaluation Axis | Metric | Target Behavior |
| :--- | :--- | :--- |
| **Classification** | Accuracy, Precision, Recall, F1-score, ROC-AUC, PR-AUC | Diagnostic discriminative ability |
| **Calibration** | Expected Calibration Error (ECE), Brier Score | Reliability of model confidence probabilities |
| **Robustness** | Cross-hospital accuracy decay ($\Delta$ F1-score) | Model resilience under direct domain shifts |
| **Generalization** | Leave-One-Hospital-Out performance degradation | Zero-shot performance on unobserved clinical sites |
| **Explainability** | Grad-CAM Attention Consistency & Spatial ROI Overlap | Alignment of saliency maps with clinical pathology |
| **Statistical Stability** | 95% Bootstrap Confidence Intervals | Stability of reported performance metrics |

---

## Evaluation Rules

> [!IMPORTANT]
> To maintain leaderboard integrity and ensure fair comparison, participants must adhere to the following rules:
> 1. **No Patient Leakage:** Splitting must be performed at the subject level. Under no circumstances should slices from the same subject appear in both the training and testing sets.
> 2. **Identical Preprocessing:** Models must be trained and tested on outputs generated by the provided preprocessing pipeline. No custom manual editing or data curation is permitted.
> 3. **Report All Metrics:** Submissions must include all classification, calibration, robustness, and explainability metrics.
> 4. **Report Confidence Intervals:** All main performance statistics must include 95% bootstrap confidence intervals (calculated using 1,000 iterations).

---

## Explainability Benchmark

To pass the explainability benchmark, a model's Grad-CAM saliency maps must align with the primary anatomical Regions of Interest (ROIs) defined by radiologists for each pathology:

```
┌──────────────────────┬──────────────────────────────────────────────────────┐
│ Pathology            │ Expected Saliency Target                             │
├──────────────────────┼──────────────────────────────────────────────────────┤
│ Hydrocephalus        │ Ventricular enlargement (lateral & third ventricles) │
│ Dementia             │ Hippocampus, temporal lobe atrophy                   │
│ Parkinson's Disease  │ Midbrain, substantia nigra, subcortical areas        │
│ Epilepsy             │ Temporal lobe structures, mesial temporal lobe       │
└──────────────────────┴──────────────────────────────────────────────────────┘
```

We evaluate spatial consistency by measuring the intersection-over-union (IoU) of the model's high-activation Grad-CAM regions with standard anatomical masks.

---

## Statistical Evaluation Framework

Model comparison is evaluated using standard statistical methods:
* **McNemar Tests:** For comparing binary classification predictions between baseline models.
* **Permutation Tests:** To check if performance differences between architectures are statistically significant.
* **Mixed-Effects Regression Models:** Modeling hospital and scanner fields as random effects to evaluate institutional bias.
* **Multiple Comparison Correction:** FDR (Benjamini-Hochberg) or Bonferroni adjustments applied to all reported p-values.

---

## Project Structure

The repository is structured as follows:

```
african_brain_mri_benchmark/
├── dataset/                  # Dataset directories (Raw DICOM/NIfTI inputs)
│   ├── lifebridge/           # LifeBridge Hospital clinical scans
│   ├── upth/                 # University of Port Harcourt Teaching Hospital scans
│   └── rsuth/                # Rivers State University Teaching Hospital scans
├── metadata/                 # Demographic, scanner, and clinical metadata CSVs
├── preprocessing/            # Preprocessing pipeline implementations
│   ├── conversion.py         # DICOM to NIfTI converter
│   ├── bias_correction.py    # N4 Bias Field correction utility
│   ├── brain_extraction.py   # Skull stripping implementation
│   └── normalization.py      # Intensity scale and spatial normalization
├── benchmark/                # Benchmark control and data splits
│   ├── splits/               # Predefined cross-hospital & cross-validation json splits
│   ├── protocols/            # Evaluation task implementations
│   └── evaluation/           # Metrics calculation and scoring engine
├── baselines/                # Pre-implemented classical and deep baselines
│   ├── logistic_regression/
│   ├── svm/
│   ├── random_forest/
│   ├── resnet18/
│   ├── densenet121/
│   └── efficientnet/
├── explainability/           # Grad-CAM and saliency map utilities
├── leaderboard/              # Automated reporting scripts & challenge leaderboard
├── notebooks/                # Jupyter tutorials for loading data and running baselines
├── scripts/                  # Utility scripts for training and running pipeline jobs
├── config.yaml               # Global configuration parameters
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## Expected Figures & Tables

To aid in writing publications and analyzing benchmark results, the pipeline is designed to generate the following figures and tables:

### Expected Figures
* **Figure 1: Benchmark Workflow:** Schematic of dataset collection, preprocessing, tasks, and evaluations.
* **Figure 2: Scan Heterogeneity:** Representative MRI scans illustrating scanner-specific artifacts and slice thickness differences.
* **Figure 3: Disease Prevalence:** Bar charts demonstrating cohort distributions.
* **Figure 4: Institutional Makeup:** Distribution of scanner manufacturers and field strengths by hospital.
* **Figure 5: Evaluation Pipeline:** Summary diagram of the diagnostic, calibration, and explainability assessment paths.
* **Figure 6: ROC & PR Curves:** Performance curves for deep learning baselines across all tasks.
* **Figure 7: Domain Shift Matrix:** Heatmap detailing cross-hospital evaluation degradation.
* **Figure 8: Calibration Curves:** Reliability diagrams and ECE scores for the deep models.
* **Figure 9: Saliency Overlays:** Visual examples of Grad-CAM attention maps overlaying anatomical structures.
* **Figure 10: Model Leaderboard:** Comparative performance summary of all baseline architectures.

### Expected Tables
* **Table 1:** Demographic characteristics of the dataset (age, sex, clinical indication).
* **Table 2:** MRI acquisition parameters grouped by hospital (field strength, manufacturer, acquisition type, voxel size).
* **Table 3:** Details of diagnostic cohort breakdown.
* **Table 4:** Quantitative specifications of train/val/test splits.
* **Table 5:** Multi-class classification results for baseline models.
* **Table 6:** Cross-hospital classification performance matrices.
* **Table 7:** Quantitative calibration metric comparison (ECE & Brier).
* **Table 8:** Grad-CAM ROI spatial overlap scores.
* **Table 9:** Pairwise statistical significance values (p-values) across models.
* **Table 10:** Current global benchmark leaderboard summary.

---

## Expected Outcomes

Based on preliminary evaluation of heterogeneous clinical neuroimaging datasets, we anticipate the following outcomes:
1. **Performance Drop under Domain Shift:** Diagnostic metrics (e.g., F1-score) will drop substantially when evaluated on external clinical sites compared to internal, single-site validation.
2. **Calibration vs. Accuracy Trade-offs:** Architectures showing equivalent classification accuracy can differ significantly in calibration quality, where complex models might produce overconfident, poorly calibrated predictions.
3. **Macro-structural vs. Micro-structural Pathology:** Conditions presenting large structural alterations (e.g., Hydrocephalus) will show higher robustness to clinical artifacts than diseases with subtle structural changes (e.g., Parkinson's).
4. **Acquisition Dependency:** Image resolution (voxel spacing) and slice thickness will remain critical confounders, showing statistically significant correlations with prediction errors.

---

## Limitations & Future Work

### Limitations
* **Dataset Size:** A sample size of 225 subjects is highly effective for methodological benchmarking and testing generalization, but insufficient for training massive deep networks from scratch. Transfer learning remains a requirement.
* **Retrospective Selection:** Retrospective clinical collection introduces class imbalances and institutional scanning biases.
* **Pulse Sequence Focus:** The benchmark is focused on 2D structural T1-weighted imaging. Other protocols (T2, FLAIR, DWI) are currently not included.
* **Metadata Gaps:** Scanner metadata from older DICOM files may be incomplete or inconsistent.

### Future Work
* **Expansion:** Recruiting additional neuroimaging sites across Sub-Saharan Africa to expand the dataset.
* **Multimodal Imaging:** Adding T2-weighted, FLAIR, and diffusion-weighted MRI modalities.
* **Federated Learning:** Setting up a secure, federated evaluation infrastructure to allow testing on clinical data that cannot leave institutional boundaries.
* **Public Challenge Platform:** Transitioning the leaderboard into an online challenge format with hosted evaluation servers.

---

## Citation

If you use this benchmark dataset or baseline code in your research, please cite the following work:

```bibtex
@article{afri_brain_bench2026,
  title={African Clinical Brain MRI Benchmark for Robust AI Evaluation},
  author={Filima, Patrick and et al.},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2026}
}
```
# African-Brain-MRI-Benchmark
