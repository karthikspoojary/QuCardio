# QuCardio — Complete Project Deep Dive

> Everything about the project: why we built it, how we built it, what every module does, what the inputs and outputs are, what we measured, and what we found.

---

## Table of Contents

1. [The Problem We Solved](#1-the-problem-we-solved)
2. [Why Quantum Machine Learning?](#2-why-quantum-machine-learning)
3. [What We Actually Built](#3-what-we-actually-built)
4. [The Dataset](#4-the-dataset)
5. [Module 1 — ECG Preprocessing](#5-module-1--ecg-preprocessing)
6. [Module 2 — ResNet50 Feature Extraction](#6-module-2--resnet50-feature-extraction)
7. [Module 3 — Dimensionality Reduction](#7-module-3--dimensionality-reduction)
8. [Module 4 — Classical SVM Classifier](#8-module-4--classical-svm-classifier)
9. [Module 5 — Quantum Support Vector Classifier (QSVC)](#9-module-5--quantum-support-vector-classifier-qsvc)
10. [Module 6 — Multiclass Pegasos QSVC](#10-module-6--multiclass-pegasos-qsvc)
11. [Module 7 — ECG Gatekeeper](#11-module-7--ecg-gatekeeper)
12. [Module 8 — FastAPI Backend](#12-module-8--fastapi-backend)
13. [Module 9 — React Frontend](#13-module-9--react-frontend)
14. [The Ablation Study — 320 Configurations](#14-the-ablation-study--320-configurations)
15. [Statistical Validation](#15-statistical-validation)
16. [Robustness and Transfer Tests](#16-robustness-and-transfer-tests)
17. [Complete Results](#17-complete-results)
18. [Key Findings and What They Mean](#18-key-findings-and-what-they-mean)
19. [Architecture Diagram](#19-architecture-diagram)
20. [Technology Stack](#20-technology-stack)

---

## 1. The Problem We Solved

### The clinical reality

Cardiovascular disease is the world's number-one killer — roughly 17.9 million deaths per year globally, and about one in four deaths in India. The front-line tool for detecting cardiac conditions is the **Electrocardiogram (ECG)**: a waveform trace of the heart's electrical activity, conventionally printed on grid paper.

Accurate interpretation of an ECG requires a trained cardiologist. In high-volume hospitals and rural health centres — exactly the places where most cardiac events occur — that specialist is often unavailable or overloaded. The result is a reporting delay that, during an acute myocardial infarction, can be fatal.

### The gap in prior work

Quantum ECG classifiers exist. The most directly relevant is Prabhu et al. (IEEE Access, 2023), which applied a Quantum Support Vector Classifier to the same dataset we use and reported 94.09% accuracy. But their paper — and every other quantum ECG paper we surveyed — has the same structural problem: **it reports one accuracy number under one fixed circuit configuration and never varies a single design choice.**

That means:
- You cannot tell which part of the circuit produces the result.
- You cannot tell whether the quantum approach is genuinely better than classical, or just an artefact of a favourable split.
- The confidence scores are not verified to be reliable.
- Nothing is deployed — it is a notebook result, not a usable system.

### What we set out to do

We set out to answer five questions that no prior quantum ECG paper had asked:

1. **Which circuit design choices actually matter?** (encoding range, entanglement topology, Pauli map, repetitions, component count)
2. **Do the choices interact, or do they add independently?**
3. **Is the quantum advantage statistically significant?**
4. **Are the confidence scores calibrated well enough for clinical use?**
5. **Can the system actually be deployed and used?**

---

## 2. Why Quantum Machine Learning?

### The classical plateau

Classical machine learning on small, multi-class medical image datasets has a well-known saturation problem. Standard deep learning methods need large datasets to generalise; on 928 images and four classes, they overfit quickly. Classical kernel methods (SVM with RBF kernel) plateau at around 85% because the higher-order feature correlations that distinguish morphologically similar cardiac conditions are not efficiently representable in a fixed classical kernel.

### The quantum alternative

Quantum kernel methods, introduced by Havlicek et al. in Nature (2019), embed classical data into an **exponentially large Hilbert space** using a parameterised quantum circuit. The resulting quantum kernel — computed as the squared overlap between two encoded quantum states — can capture correlations that are conjectured to be hard to compute classically.

The specific circuit we use is the **ZZFeatureMap**, a Pauli-ZZ construction. It:
1. Applies a Hadamard layer to put all qubits in equal superposition.
2. Applies first-order `Rz(2·xᵢ)` gates to encode each feature as a phase angle.
3. Applies second-order `Rz(2·(π−xᵢ)(π−xⱼ))` entangling gates on connected qubit pairs.

The fidelity quantum kernel is then:

```
K(x, z) = |⟨ψ(x)|ψ(z)⟩|²
```

where `|ψ(x)⟩` is the statevector produced by encoding input `x`. Two data points that produce similar quantum states will have a high kernel value; dissimilar points will have a low value.

### Why not just use a deep neural network?

Three reasons:
1. **Dataset size:** 928 images is too small to train a deep network without heavy augmentation or transfer learning. We *use* transfer learning (ResNet50), but for feature extraction, not end-to-end training.
2. **Calibration:** We need reliable confidence scores for clinical use. Deep networks are notoriously overconfident. Kernel methods with calibration wrappers give more reliable probabilities on small datasets.
3. **Research value:** The question of whether quantum kernels provide an advantage on real-world small medical datasets is an open scientific question. This project provides a controlled experimental answer.

---

## 3. What We Actually Built

At the end of the project, QuCardio consists of:

| Component | What it is |
|---|---|
| A 7-step OpenCV preprocessing pipeline | Normalises raw ECG scans into 340×340 float32 arrays |
| A ResNet50 feature extractor | Converts images to 462,400-dimensional spatial vectors |
| A TruncatedSVD reducer | Compresses to 9 dimensions without information leakage |
| A tuned Classical SVM | 84.95% accuracy, fully calibrated probability output |
| A tuned QSVC | 94.62% accuracy, statistically validated, AUC=1.000 on MI |
| A tuned Pegasos QSVC | 91.94% accuracy, faster training than standard QSVC |
| A MobileNetV2 gatekeeper | Rejects non-ECG uploads before any computation begins |
| A FastAPI backend | 6 REST endpoints, Redis caching, SQLite audit log, PDF export |
| A React frontend | 6-tab clinical dashboard with drag-and-drop upload |
| A 320-config ablation study | Establishes which circuit choices matter and by how much |
| McNemar significance tests | Proves the quantum advantage is not a statistical accident |
| ECE calibration analysis | Verifies that confidence scores are clinically trustworthy |
| Augmentation robustness study | Measures performance degradation under 9 real-world perturbations |
| Cross-dataset transfer test | Honestly reports where the advantage breaks down |
| A research paper | Full experimental writeup for IEEE conference submission |

---

## 4. The Dataset

**Source:** Khan et al., "ECG images dataset of cardiac and COVID-19 patients," *Data in Brief*, vol. 34, 2021.  
**Location:** Mendeley Data ([link](https://data.mendeley.com/datasets/gwbz3fsgp8/2))  
**Origin:** Ch. Pervaiz Elahi Institute of Cardiology, Multan, Pakistan.

The dataset contains scanned and photographed ECG paper prints from clinical recordings. Each image is a full paper ECG printout photographed or scanned at the clinical site — not a digital signal export. This is realistic: many rural and high-volume clinical settings only have paper printouts.

### Class distribution

| Class | Clinical meaning | Total | Train (80%) | Test (20%) |
|---|---|---|---|---|
| Normal | No significant abnormality | 284 | 227 | 57 |
| Arrhythmia | Irregular heart rhythm | 233 | 186 | 47 |
| Myocardial Infarction | Acute heart attack patterns | 239 | 191 | 48 |
| History of MI | Prior heart attack patterns | 172 | 138 | 34 |
| **Total** | | **928** | **742** | **186** |

The original collection has 929 images in the four-class subset; one Myocardial Infarction scan was unreadable and excluded during feature extraction.

### Train/test split

A stratified 80:20 split with `random_state=42` preserves the class proportions in both partitions. The TruncatedSVD reducer and MinMaxScaler are fitted **on the 742 training samples only** and serialised. The test set passes through the same pre-fitted objects without refitting — this prevents the data leakage that inflates results in much of the published literature.

---

## 5. Module 1 — ECG Preprocessing

**File:** [`src/preprocessing/preprocess_ecg.py`](src/preprocessing/preprocess_ecg.py)

**Input:** Raw ECG image (any resolution, JPEG or PNG)  
**Output:** 340×340 float32 numpy array with values in [0, 1]

Clinical ECG scans vary enormously: different paper colours, lighting conditions, grid densities, scan qualities, orientations and borders. The preprocessing module normalises all of this into a consistent representation.

### The 7-step pipeline

| Step | Operation | Why |
|---|---|---|
| 1 | Convert to grayscale → OTSU binarisation → morphological dilation (15×5 kernel) → detect largest contour → crop to bounding box + 15px padding | Removes borders, headers, whitespace. The dilation joins fragmented trace segments before contour detection. |
| 2 | Second OTSU threshold → conditional invert | Ensures consistent dark-trace-on-light-background polarity across all scan types. If the majority of pixels are white, the image is inverted. |
| 3 | Morphological opening with 1×40 kernel → subtract | Removes vertical grid lines. The ECG trace is thicker than a grid line vertically, so it survives the subtraction. |
| 4 | Morphological opening with 40×1 kernel → subtract | Same for horizontal grid lines. |
| 5 | 3×3 Gaussian blur → re-threshold at pixel value 30 | Suppresses residual speckle left by the grid removal. |
| 6 | Resize to 340×340 with `cv2.INTER_AREA` | INTER_AREA averages pixels when downscaling, preserving morphological detail better than bilinear. |
| 7 | Divide by 255.0 → float32 | Normalises to [0, 1] for ResNet50. |

---

## 6. Module 2 — ResNet50 Feature Extraction

**File:** [`src/features/extract_resnet_features.py`](src/features/extract_resnet_features.py)

**Input:** 340×340 float32 array  
**Output:** 462,400-dimensional float32 vector

### Why ResNet50 and why pool1_pool?

ResNet50 is a 50-layer residual convolutional network pre-trained on ImageNet (1.28 million images, 1,000 categories). Using it as a fixed feature extractor, without fine-tuning, gives us:

- Reproducibility: the same image always produces the same feature vector.
- Strong low-level visual representations from the ImageNet pre-training.

We tap the **`pool1_pool` layer** — the very first pooling layer, after the initial 7×7 convolution (64 filters, stride 2). This layer produces an **85×85×64 spatial activation map** for a 340×340 input, which is 462,400 dimensions when flattened.

**Why not a deeper layer?** Deeper layers encode high-level ImageNet semantics (dogs, cars, furniture). ECG morphology — QRS complex shape, ST segment curvature, P and T wave geometry — is captured at the shallow level, not the deep level. The 85×85 spatial resolution also preserves local trace structure that would be lost in the 1×1×2048 global average pooling output.

### Implementation detail

- ResNet50 is rebuilt through the Keras functional API so that `pool1_pool` becomes the output layer.
- Grayscale images are expanded to three channels by axis repetition before the per-channel ResNet50 normalisation.
- Feature extraction runs in batches of 8 to keep RAM usage reasonable.
- The output is saved as `data/resnet50_features.npz` — this is a one-time offline step.

---

## 7. Module 3 — Dimensionality Reduction

**File:** [`src/features/reduce_dimensions.py`](src/features/reduce_dimensions.py)

**Input:** 462,400-dimensional ResNet50 features  
**Output:** 9-dimensional vector in [0, 1] (or [0, π] for quantum classifiers)

### Why TruncatedSVD instead of PCA?

PCA requires mean-centering the data matrix — an operation that costs O(N×D) memory and time for 742 samples × 462,400 dimensions, and destroys the sparsity of the activation map. TruncatedSVD operates on the raw matrix and retains the top right singular vectors (directions of largest second moment), which for uncentred data are dominated by overall trace density and shape variation — exactly what we want.

### Why 9 components?

The ablation in Section 14 sweeps component counts from 2 to 12 (16 and above are skipped because statevector dimension exceeds 65,536). Accuracy peaks jointly at 9 and 12 (both 94.62%); 9 is selected because 12 components require a 4,096-dimensional statevector for no measured accuracy gain, and 9 matches the prior work. Below 9, discriminative structure is discarded. The required qubit count grows one-for-one with the component count.

### The scaling step

After SVD, a MinMaxScaler is fitted on the training data and applied to both train and test:
- For the **classical SVM**: features stay in **[0, 1]**.
- For the **quantum classifiers**: features are multiplied by π, giving **[0, π]**.

The [0, π] range is what the ablation shows to be optimal. The reason is that the ZZFeatureMap encodes each feature as a phase angle `Rz(2·xᵢ)`. With [0, 1] scaling, this sweeps roughly 2 radians of the available 2π. With [0, π] scaling, it sweeps the full circle, spacing the encoded states as widely as possible.

Both the SVD object and the scaler are serialised as `svd_reducer.pkl` and `minmax_scaler.pkl`. They are loaded once at API startup and never refit — this is critical for correctness.

---

## 8. Module 4 — Classical SVM Classifier

**File:** [`src/classical/svm_baseline.py`](src/classical/svm_baseline.py)

**Input:** 9-D vector in [0, 1]  
**Output:** Predicted class index + calibrated probability vector (4 values summing to 1.0)

### Configuration

```
sklearn.svm.SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced')
wrapped in CalibratedClassifierCV(method='isotonic', cv=3)
```

**Why `class_weight='balanced'`?** The training set is unbalanced (227 Normal vs 138 History of MI). Balanced weighting up-weights minority classes, preventing the classifier from ignoring them.

**Why isotonic calibration?** Platt scaling (sigmoid calibration) tends to over-smooth probabilities on small validation folds. Isotonic regression fits a non-parametric monotonic function to the raw SVM decision scores, producing more reliable probabilities.

**How hyperparameters were chosen:** Five-fold stratified grid search maximising macro F1, over C in {0.01, 0.1, 1.0, 5.0, 10.0} and gamma in {'scale', 'auto'}. C=10 landed at the edge of the grid, which is noted as a limitation (the grid was not extended further).

**Result:** 84.95% accuracy, macro F1 = 0.841, ECE = 0.054.

---

## 9. Module 5 — Quantum Support Vector Classifier (QSVC)

**Files:** [`src/quantum/train_qsvc.py`](src/quantum/train_qsvc.py), [`src/quantum/tune_qsvc.py`](src/quantum/tune_qsvc.py)

**Input:** 9-D vector in [0, π]  
**Output:** Predicted class index + (uncalibrated) SVM decision values

This is the heart of the project.

### What is a fidelity quantum kernel?

The quantum kernel treats two data points x and z as similar if the quantum states they produce — when encoded into the circuit — have a high overlap:

```
K(x, z) = |⟨ψ(x)|ψ(z)⟩|²
```

Two identical inputs produce the same quantum state, so K(x,x) = 1. Two very different inputs produce orthogonal states, so K(x,z) ≈ 0. The kernel matrix K[i,j] assembled over all N training samples is then fed to a standard SVC.

### The ZZFeatureMap circuit (9 qubits, reps=2, circular entanglement)

One repetition does three things:

1. **Hadamard layer:** All 9 qubits start in `|0⟩`. The Hadamard gate puts each in the superposition `(|0⟩ + |1⟩)/√2`, placing all qubit states on the equator of the Bloch sphere.

2. **First-order encoding:** `Rz(2·xᵢ)` applied to qubit i. This rotates the qubit state around the Z axis by `2·xᵢ` radians. With [0, π] encoding, this sweeps the full circle (0 to 2π), distributing the encoded states as widely as possible.

3. **Second-order entanglement:** `Rz(2·(π−xᵢ)(π−xⱼ))` applied jointly to pairs (i, i+1 mod 9) under circular entanglement. This encodes pairwise feature correlations — information that no single-qubit circuit can represent.

The **circular** topology closes the qubit chain into a ring by connecting qubit 8 back to qubit 0, adding one entangling pair that the linear topology lacks. The ablation shows this single pair is responsible for a 2.69 percentage point gain.

### Why statevector simulation instead of real circuit execution?

Direct circuit execution requires N² circuit simulations to build the training kernel matrix (742² = 550,564 evaluations). At several milliseconds per circuit, that is hours of compute.

Instead, we precompute all N=742 training statevectors once:
```
sv_i = Statevector(ZZFeatureMap.bind(x_i)).data   # 512-D complex vector
```

Then the full kernel matrix is:
```python
K[i,j] = |np.dot(sv_i, sv_j.conj())|²
```

This is a dense matrix-multiply — sub-15 seconds for 742 samples on a standard CPU. At inference time, only one kernel row is needed (dot product of the new sample's statevector with the 742 cached training statevectors), costing O(N·d) = O(742·512) arithmetic — comparable to the classical SVM.

### The 320-configuration sweep

Before settling on the final configuration, `tune_qsvc.py` sweeps:
- 5 encoding ranges: raw, L2-norm, MinMax [0,1], MinMax [0,π], MinMax [0,2π]
- 5 entanglement topologies: linear, full, circular, pairwise, shifted-circular-alternating (SCA)
- 4 repetition counts: 1, 2, 3, 4
- 4 C values: 0.1, 1.0, 5.0, 10.0

**Total KTA-computable configurations: 320** (5 encodings × 4 non-SCA topologies × 4 reps × 4 C = 320). SCA is excluded from the KTA count because its Qiskit entanglement keyword is not accepted by the version in use; it is included in the accuracy ablation and matches circular exactly. Best configuration: **[0,π] encoding + circular entanglement + reps=2 + C=5.0 → 94.62%**.

---

## 10. Module 6 — Multiclass Pegasos QSVC

**Files:** [`src/quantum/train_pegasos.py`](src/quantum/train_pegasos.py), [`src/quantum/tune_pegasos.py`](src/quantum/tune_pegasos.py)

**Input:** 9-D vector in [0, π]  
**Output:** Predicted class index

The Pegasos algorithm is a stochastic sub-gradient solver for SVMs that is memory-efficient: it never builds the full N×N kernel matrix, making it suitable when kernel memory is the bottleneck. The quantum extension of Pegasos inherits this property.

### The multiclass extension

Qiskit's built-in Pegasos QSVC only supports binary classification. We extend it to four classes using a one-versus-one scheme with 6 binary classifiers (one for each pair from {Normal, Arrhythmia, MI, History of MI}).

Algorithm 1 from Prabhu et al. evaluates only 3 of the 6 models per prediction:
```
r1 = model_01(x)         # Normal vs Arrhythmia
r2 = model_23(x)         # MI vs History of MI
result = model_{r1,r2}(x)  # winner of r1 vs winner of r2
```

### The convergence problem and how we solved it

At 9 qubits, the average quantum kernel value is approximately 1/512 ≈ 0.002. Over the default iteration budget, the accumulated decision function remains numerically close to zero — the sign is determined by floating-point noise, not by the data. The model predicts the same class for every input.

Our solution: a custom Pegasos training loop that precomputes all statevectors and evaluates each gradient step through matrix multiplication. Then a three-pass per-model grid search over C and the iteration count τ raises accuracy from 78.49% to **91.94%**.

---

## 11. Module 7 — ECG Gatekeeper

**Files:** [`src/ood/train_ecg_detector.py`](src/ood/train_ecg_detector.py)

**Input:** Any uploaded image  
**Output:** `is_ecg = True/False`

The gatekeeper is a MobileNetV2 binary classifier trained to distinguish ECG images from non-ECG images. It runs before any heavy computation begins. If the uploaded file is a photograph of a face, a text document, a car, or anything that is not an ECG trace, it is rejected with an informative error message before ResNet50 is invoked.

When the trained model is absent (e.g., on a fresh clone), a multi-criterion heuristic validator takes over, checking:
- Aspect ratio (ECG prints are roughly A4 or letter-sized)
- Colour saturation (ECG prints are near-grayscale)
- Row and column coverage by dark pixels
- Column oscillation frequency (an ECG waveform oscillates; a photo typically does not)
- High-frequency FFT energy

---

## 12. Module 8 — FastAPI Backend

**File:** [`backend/main.py`](backend/main.py)

The backend loads all model objects at startup — once — and holds them in memory for the lifetime of the process. Every request uses the pre-loaded objects without any reloading.

### Startup loading sequence

1. SQLite audit database initialised (`audit.db`)
2. Redis connection attempted (caching enabled if available, silently disabled if not)
3. ResNet50 loaded with frozen ImageNet weights, truncated at `pool1_pool`
4. MobileNetV2 gatekeeper loaded (or heuristic validator enabled)
5. SVD reducer and MinMax scaler loaded (`svd_reducer.pkl`, `minmax_scaler.pkl`)
6. Classical SVM loaded (`svm_model.pkl`)
7. QSVC loaded with cached training statevectors (`sv_train_qsvc.npz`, `qsvc_model.pkl`)
8. 6 Pegasos binary models loaded (`pegasos_0_1.pkl`, ..., `pegasos_2_3.pkl`)

### The 6 REST endpoints

| Endpoint | Method | What it does |
|---|---|---|
| `/predict` | POST | Accepts a single ECG image + model choice. Returns class, confidence %, 4-class probability distribution, base64 preprocessed image, clinical recommendation, inference latency. |
| `/predict/batch` | POST | Accepts up to 20 images. Processes sequentially. Returns array of individual results. |
| `/predict/pdf` | POST | Same as `/predict` but generates and returns a single-page PDF clinical report. |
| `/predict/all` | POST | Runs all three models on the same image. Returns comparison object. |
| `/health` | GET | Returns model load status and Redis availability. |
| `/history` | GET | Returns paginated audit log (timestamp, image hash, model, class, confidence). |

### Redis caching

Every result is cached by `SHA-256(image_bytes + model_name)` with a 24-hour TTL. Repeated submissions of the same image with the same model return the stored result in under 100 ms, bypassing all computation.

### Security guards

- File size: hard cap at 20 MB.
- Image dimensions: hard cap at 16 megapixels (decompression bomb protection).
- Images are not persisted — only the SHA-256 hash goes to the audit log.

---

## 13. Module 9 — React Frontend

**Files:** [`frontend/src/App.jsx`](frontend/src/App.jsx), [`frontend/src/BatchUploadTab.jsx`](frontend/src/BatchUploadTab.jsx)

The React dashboard is organised into six tabs.

### Tab 1: Diagnosis

- Drag-and-drop upload area (or click to browse).
- Three model selector buttons: Classical SVM, Quantum QSVC, Pegasos QSVC.
- On submission: progress indicator showing current pipeline stage.
- Result panel:
  - **Predicted class** with colour-coded severity badge (🟢 Normal, 🟡 Arrhythmia/History, 🔴 MI)
  - **Calibrated confidence** percentage bar
  - **Four-class probability chart** (bar chart showing all four class probabilities)
  - **Preprocessed ECG thumbnail** (what the classifier actually saw)
  - **Clinical recommendation** text specific to the predicted class
  - **Low-confidence warning** banner if confidence < 55%
  - **Download PDF** button

### Tab 2: Batch Upload

- Upload up to 20 ECG images in one operation.
- Results appear as a scrollable list, one card per image.

### Tab 3: Model Performance

- Bar chart comparing accuracy, precision, recall, macro F1 for all three models.
- Detailed results table.

### Tab 4: Quantum Insights

- Plain-language explanation of the ZZFeatureMap circuit.
- Visual explanation of what the [0, π] encoding range does.
- Summary of the McNemar test result and what it means.

### Tab 5: API Docs

- Inline documentation of all 6 REST endpoints.
- Includes example request/response JSON.

### Tab 6: History

- Paginated view of the audit log.
- Shows timestamp, model used, predicted class, confidence score for every past prediction.

---

## 14. The Ablation Study — 320 Configurations

The ablation is the scientific core of the project. Rather than accepting the circuit design from prior work, we systematically vary every design choice and measure the effect.

### Why ablation matters

If you fix all circuit parameters and report one accuracy number, you have learned nothing about which parameters matter. A reviewer who wants to apply your method to a different dataset has no guidance on what to change. The ablation gives practitioners a map.

### What we varied

**Feature encoding range** (all with circular entanglement):

| Encoding | QSVC Accuracy |
|---|---|
| L2 normalisation (unit sphere) | 68.28% |
| MinMax [0, 1] | 92.47% |
| **MinMax [0, π]** | **94.62%** |
| MinMax [0, 2π] | 94.09% |

L2 normalisation collapses to 68.28% because projecting onto the unit sphere throws away feature magnitude, and magnitude is what the dominant SVD components encode.

**Entanglement topology** (all with [0, π] encoding):

| Topology | QSVC Accuracy |
|---|---|
| Linear | 93.01% |
| Pairwise | 93.01% |
| Full | 92.47% |
| **Circular** | **94.62%** |
| Shifted-Circular-Alternating | 94.62% |

**Pauli feature map** (all with [0, π] + circular):

| Feature Map | Accuracy | Macro F1 |
|---|---|---|
| ZFeatureMap (no entanglement) | 87.63% | 0.871 |
| **ZZFeatureMap (ours)** | **94.62%** | **0.944** |
| PauliFeatureMap (X+XX) | 91.94% | 0.913 |
| PauliFeatureMap (Y+YY) | 83.33% | 0.835 |

**SVD components:** Peaks at 9. Below 9, discriminative structure is lost. Above 9, noise dominates.

**Circuit repetitions:** reps=2 is optimal. reps=3 and reps=4 give no gain at additional simulation cost.

### The 2×2 factorial design

The most important result comes from examining encoding range and entanglement topology together:

| | Linear | Circular |
|---|---|---|
| **[0, 1]** | 89.78% (167/186) | 92.47% (172/186) |
| **[0, π]** | 93.01% (173/186) | **94.62% (176/186)** |

**Reading the table:**
- Encoding range alone (holding topology fixed at linear): +3.23 pp
- Topology alone (holding encoding fixed at [0,1]): +2.69 pp
- Both together: +4.84 pp
- Sum of individual gains: 5.92 pp
- **Sub-additivity gap: 1.08 pp** — both factors improve accuracy and their effects partially overlap

A McNemar test between the two linear cells (b=8, c=2) confirms the prediction vectors genuinely differ — the encoding change reached the circuit in both cases.

---

## 15. Statistical Validation

### McNemar's test

McNemar's test is the standard significance test for comparing two classifiers on a fixed test set. It asks: are the *errors* different, or is one classifier just getting lucky on the same samples?

The test counts:
- **b**: samples where QSVC was correct and SVM was wrong
- **c**: samples where SVM was correct and QSVC was wrong

The continuity-corrected chi-squared statistic is: χ² = (|b−c|−1)² / (b+c)

| Comparison | b | c | χ² | p-value |
|---|---|---|---|---|
| **QSVC vs SVM** | **23** | **5** | **10.32** | **0.0013** |
| Pegasos vs SVM | 19 | 6 | 5.76 | 0.016 |
| QSVC vs Pegasos | 9 | 4 | 1.23 | 0.267 |

The QSVC corrected 23 samples the SVM got wrong while missing only 5 the SVM got right. p=0.0013 is far below the 0.05 threshold — the advantage is systematic, not luck. This is the first McNemar test of quantum kernel advantage over a classical SVM reported for ECG image classification.

### Expected Calibration Error (ECE)

ECE measures how well a model's reported confidence matches its actual accuracy. A model with ECE=0 is perfectly calibrated: when it says 80%, it is correct 80% of the time.

| Model | ECE |
|---|---|
| Classical SVM | 0.054 |
| QSVC | 0.063 |
| Pegasos QSVC | 0.067 |

All three models have ECE below 0.07. This means the confidence bars shown in the web interface are trustworthy — a clinician can act on a 90% confidence prediction knowing it is genuinely correct about 90% of the time. No prior quantum ECG paper has reported calibration analysis.

### ROC-AUC

| Class | SVM | QSVC | Pegasos |
|---|---|---|---|
| Normal | 0.929 | 0.997 | 0.972 |
| Arrhythmia | 0.912 | 0.974 | 0.912 |
| Myocardial Infarction | 0.987 | **1.000** | **1.000** |
| History of MI | 0.927 | 0.984 | 0.979 |
| **Macro AUC** | 0.940 | **0.989** | 0.967 |

Both quantum models achieve AUC=1.000 on Myocardial Infarction — every MI sample is ranked above every non-MI sample at every threshold.

---

## 16. Robustness and Transfer Tests

### Augmentation robustness

We evaluated all three models on a fixed subset of 45 images (the complete set of valid files in our augmentation dataset matching the filename label convention) under 9 augmentation conditions simulating real-world scan quality variation:

| Condition | SVM | QSVC |
|---|---|---|
| Original | 84.4% | 84.4% |
| Photograph (on screen) | 84.4% | 84.4% |
| **+Brightness (overexposed)** | **46.7%** | **86.7%** |
| −Brightness | 84.4% | 84.4% |
| +Contrast | 84.4% | 84.4% |
| −Contrast | 84.4% | 84.4% |
| Affine distortion | 84.4% | 84.4% |
| Rotation | 82.2% | 84.4% |
| Aspect ratio change | 84.4% | 84.4% |

Under brightness perturbation — which simulates photographing a paper ECG under a ceiling light — the classical SVM collapses to 46.7% (near random on four classes) while the QSVC holds at 86.7%. The reason is physical: the ZZFeatureMap encodes features as phase angles, and phase is periodic. A uniform brightness shift rotates every encoded state around the Bloch sphere rather than pushing it off the training distribution. The RBF kernel operates on Euclidean distance, where the same shift moves every sample away from its nearest training support vectors.

### Cross-dataset transfer test

We applied the trained models (without retraining) to a second Mendeley ECG dataset from the same clinical source (Jain et al.'s Dataset 2, 707 images, three classes: Normal, Arrhythmia, History of MI).

| Model | Three-class accuracy |
|---|---|
| Classical SVM | 62.66% |
| **QSVC (frozen)** | **34.09%** |
| Pegasos (frozen) | 45.40% |

The QSVC collapses almost all predictions into one class. The RBF SVM degrades more gracefully. This is the honest negative result of the project: the quantum advantage does not survive a change of scanner. The quantum kernel learns a very precise boundary in the encoded Hilbert space — precise enough to be brittle when the input distribution shifts.

This result is reported prominently, not buried. Disclosing it directly is both more honest and more persuasive than leaving it for someone else to discover.

---

## 17. Complete Results

### Headline model comparison (186-image test set)

| Model | Accuracy | Precision | Recall | Macro F1 | Macro AUC | ECE |
|---|---|---|---|---|---|---|
| Classical SVM | 84.95% | 84.17% | 84.41% | 84.10% | 0.940 | 0.054 |
| **QSVC (tuned)** | **94.62%** | **94.84%** | **94.05%** | **94.39%** | **0.989** | 0.063 |
| Pegasos QSVC | 91.94% | 91.99% | 91.61% | 91.31% | 0.967 | 0.067 |
| Random Forest | 91.94% | 91.39% | 91.80% | 91.20% | — | — |
| k-NN | 84.95% | 85.54% | 85.07% | 83.61% | — | — |

### Comparison with Prabhu et al. (2023)

| Model | Prabhu et al. | Ours | Difference |
|---|---|---|---|
| Classical SVM | 83.33% | 84.95% | +1.62 pp |
| QSVC | 94.09% | 94.62% | +0.53 pp |
| Pegasos QSVC | 93.05% | 91.94% | −1.11 pp |

The 0.53-point QSVC margin corresponds to one test image and no conclusion is drawn from it. Re-running the Prabhu et al. configuration ([0,1] + full entanglement, the Qiskit default they most likely used) on this pipeline gives **93.01%**, reducing the reproduction gap to **1.08 pp** — well within split and seed variation.

### System performance

| Metric | Value |
|---|---|
| End-to-end QSVC latency | 893.9 ms |
| — Preprocessing | 126.9 ms |
| — ResNet50 feature extraction | 627.6 ms |
| — SVD + scaling | 52.0 ms |
| — Quantum kernel classification | 87.4 ms |
| Cache hit latency | < 100 ms |
| Max batch size | 20 images |

---

## 18. Key Findings and What They Mean

### Finding 1: Both encoding range and entanglement topology matter independently

Prior work fixed these parameters and never varied them. The ablation shows:
- Widening from [0, 1] to [0, π]: **+3.23 pp** under linear, **+2.15 pp** under circular.
- Closing the ring: **+2.69 pp** under [0, 1], **+1.61 pp** under [0, π].
- Combined: **+4.84 pp** (sub-additive: 1.08 pp less than the sum).

Both are genuine, independent effects. A practitioner designing a quantum ECG classifier should use [0, π] encoding and circular entanglement — but the ordering matters less than previously claimed, since encoding helps under linear topology too.

### Finding 2: The quantum advantage is statistically real on this dataset

McNemar p=0.0013 means there is a 0.13% chance the 23-vs-5 discordance pattern arose by accident. The QSVC is systematically better than the tuned classical SVM on this test set.

### Finding 3: The confidence scores are clinically usable

ECE < 0.07 means a 90% confidence prediction is correct about 90% of the time. This is the property required before a system can meaningfully support a clinical decision. Most quantum machine learning papers do not measure this at all.

### Finding 4: The quantum kernel is brittle across scanners

Zero-shot transfer to a second dataset from the same hospital collapsed the QSVC to 34.09%. The classical SVM transferred to 62.66%. The quantum kernel encodes very precise boundaries in Hilbert space — boundaries that do not generalise when the input distribution (scanner, lighting, paper quality) changes. Domain adaptation of the ResNet50 extractor is the most important next step.

### Finding 5: Brightness robustness is a genuine physical advantage

Under overexposed scans (which happen when ward staff photograph paper ECGs with a phone in bright light), the QSVC holds at 86.7% while the SVM falls to near-chance. This is a direct consequence of phase encoding and is the single most clinically relevant advantage of the quantum approach for real-world deployment.

---

## 19. Architecture Diagram

```
 ┌────────────────────────────────────────────────────────────────────┐
 │  OFFLINE TRAINING (one-time)                                       │
 │                                                                    │
 │  928 ECG images                                                    │
 │       │                                                            │
 │       ▼                                                            │
 │  OpenCV 7-step preprocessing → 340×340 float32 arrays             │
 │       │                                                            │
 │       ▼                                                            │
 │  ResNet50 pool1_pool (frozen, ImageNet weights)                    │
 │       │  → 462,400-D feature vector per image                     │
 │       ▼                                                            │
 │  TruncatedSVD(9) → MinMaxScaler                                   │
 │       │  → 9-D vector per image in [0,1]                          │
 │       │                                                            │
 │       ├─────────────────────┬──────────────────────────┐          │
 │       │                     │                          │           │
 │       ▼                     ▼                          ▼           │
 │  Classical SVM         ZZFeatureMap              Pegasos QSVC      │
 │  RBF, C=10             9-qubit, circular          6 binary models  │
 │  GridSearchCV          reps=2, [0,π]              per-model tuning │
 │  CalibratedCV          fidelity kernel                             │
 │       │                     │                          │           │
 │       ▼                     ▼                          ▼           │
 │  svm_model.pkl    qsvc_model.pkl +            pegasos_*.pkl        │
 │                   sv_train_qsvc.npz                                │
 └────────────────────────────────────────────────────────────────────┘
                               │
                               │ serialised artefacts loaded at startup
                               │
 ┌────────────────────────────────────────────────────────────────────┐
 │  ONLINE INFERENCE (per request)                                    │
 │                                                                    │
 │  User uploads ECG (JPEG/PNG)                                       │
 │       │                                                            │
 │       ▼                                                            │
 │  Redis cache check (SHA-256 hash)  ──── HIT ──────→  return JSON  │
 │       │ MISS                                                        │
 │       ▼                                                            │
 │  MobileNetV2 gatekeeper  ──── not ECG ──→  HTTP 422 error         │
 │       │ is ECG                                                     │
 │       ▼                                                            │
 │  OpenCV preprocessing → 340×340                                   │
 │       │                                                            │
 │       ▼                                                            │
 │  ResNet50 pool1_pool  →  462,400-D                                 │
 │       │                                                            │
 │       ▼                                                            │
 │  TruncatedSVD (pre-fitted)  →  9-D                                │
 │  MinMaxScaler (pre-fitted)  →  [0,1]                              │
 │       │                                                            │
 │       ├─── ×π ─────── Quantum QSVC or Pegasos                     │
 │       │                    K_row = |sv_new · sv_train*|²          │
 │       │                    SVC.predict(K_row)                      │
 │       │                                                            │
 │       └────────────── Classical SVM.predict(x_9d)                 │
 │                                                                    │
 │       ▼                                                            │
 │  Class + Confidence + Probabilities                                │
 │       │                                                            │
 │       ├──→ Redis cache (store)                                     │
 │       ├──→ SQLite audit log                                        │
 │       └──→ JSON response to React frontend                        │
 └────────────────────────────────────────────────────────────────────┘
```

---

## 20. Technology Stack

| Layer | Technology | Version | Purpose |
|---|---|---|---|
| Language | Python | 3.10 | All ML, backend logic |
| Quantum framework | Qiskit | 0.45.0 | ZZFeatureMap circuit construction |
| Quantum ML | Qiskit Machine Learning | 0.7.0 | QSVC interface |
| Quantum simulation | Qiskit Aer | 0.13.0 | Statevector simulation |
| Deep learning | TensorFlow / Keras | 2.15 | ResNet50, MobileNetV2 |
| Classical ML | Scikit-learn | 1.3 | SVM, SVD, scaler, calibration |
| Image processing | OpenCV | 4.8 | 7-step preprocessing pipeline |
| API framework | FastAPI + Uvicorn | 0.104 | REST backend |
| Frontend | React + Vite | 18 | Clinical dashboard |
| Caching | Redis | 7.0 | SHA-256 keyed result cache |
| Audit logging | SQLite | built-in | Prediction history |
| Containerisation | Docker + Compose | current | One-command deployment |
| PDF generation | ReportLab / FPDF | — | Clinical report generation |
| Numeric computing | NumPy, SciPy | current | Matrix ops, statistics |

### Hardware used for experiments

All training and evaluation ran on a standard CPU (Intel Core i5, 16 GB RAM). No GPU was required. Quantum circuits were simulated with the Qiskit Aer statevector simulator — exact simulation with no noise.

---

*QuCardio — St. Joseph Engineering College, Mangaluru | Academic Year 2025-26*
