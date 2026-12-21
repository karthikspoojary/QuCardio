import re

file_path = '/home/karthik/projects/QuCardio/Doc/Latex/Report/QuCardio_Report_v9.md'
with open(file_path, 'r') as f:
    content = f.read()

# 1. Replace Abstract
abstract_new = """## ABSTRACT

Cardiovascular diseases are the leading cause of death worldwide, and early diagnosis through electrocardiogram analysis remains the most accessible tool for detecting cardiac conditions. In many clinical settings, ECG recordings exist as paper prints rather than digital signals, and classifying these images automatically is far more challenging than processing raw 1D waveforms due to scan variability, limited dataset sizes and complex visual boundaries between classes. This project proposes a hybrid classical-quantum machine learning pipeline that takes paper ECG images as input and classifies them into four diagnostic categories: Normal, Arrhythmia, Myocardial Infarction and History of MI.

Prior work on automated ECG classification has focused almost entirely on 1D signal datasets and has not addressed the paper image classification problem with statistical rigour. Quantum machine learning has emerged as a promising alternative to classical kernel methods, but existing quantum ECG classifiers report isolated accuracy figures without systematic circuit design analysis or significance testing. This project addresses both gaps. A three-gate validation layer using MobileNetV2 and a Mahalanobis out-of-distribution guard ensures only valid ECG images reach the classifier. Feature extraction through a frozen ResNet50 followed by Truncated SVD compression feeds a 9-qubit ZZFeatureMap Quantum Support Vector Classifier, tuned across a 320-configuration ablation sweep. Evaluated on a 928-image clinical dataset, the QSVC achieves 94.62% accuracy, significantly outperforming a classical SVM at 84.95% with McNemar p = 0.0013.

The results confirm that the [0, pi] encoding range with circular entanglement provides a statistically verified advantage over classical kernel methods on this dataset, with calibrated confidence scores making predictions suitable for clinical decision support. The pipeline is fully deployed as a React-FastAPI web application, reducing the dependence on specialist availability in resource-constrained environments and moving quantum ECG classification from a proof of concept towards a practical, usable system.

**Keywords:** Quantum Machine Learning, Quantum Support Vector Classifier, ZZFeatureMap, ECG Classification, ResNet50."""

content = re.sub(r'## ABSTRACT\n\n.*?\*\*Keywords:\*\*.*?\n', abstract_new + '\n', content, flags=re.DOTALL)


# 2. Replace Chapter 3
chapter3_new = """# CHAPTER 3: SOFTWARE REQUIREMENTS SPECIFICATION

## 3.1 Functional Requirements

The system shall fulfil the following functional requirements:

**Image Upload:**
Accept ECG images in JPEG or PNG format through a drag-and-drop web interface. File size is capped at 10 MB and pixel area at 16 megapixels to prevent processing of oversized or corrupt files.

**Gating Layer Validation:**
Validate every upload through three sequential gates before producing a prediction.
- Gate 1, MobileNetV2 gatekeeper: classifies the upload as ECG or non-ECG and returns HTTP 422 on rejection.
- Gate 2, Periodicity filter: checks aspect ratio, colour saturation, dark-pixel coverage, column oscillation frequency and high-frequency FFT energy; returns HTTP 422 if any criterion fails.
- Gate 3, Mahalanobis guard: computes the Mahalanobis distance of the nine-dimensional compressed vector from the training distribution and, when it exceeds the 99th-percentile threshold of 4.59, appends an ood_flag to the response without blocking the prediction.

**Image Preprocessing:**
Process valid ECG images through a seven-step OpenCV pipeline producing a 340x340 pixel normalised greyscale output with grid lines and background removed.

**Feature Extraction and Classification:**
Extract a 462,400-dimensional feature vector from ResNet50's pool1_pool layer, reduce it to nine dimensions using a pre-fitted Truncated SVD, and scale it with MinMaxScaler. Allow the user to select one of three classifiers: the classical SVM (RBF kernel, C=10), the QSVC (nine-qubit ZZFeatureMap, circular entanglement, [0, pi] encoding), or the Multiclass Pegasos QSVC (six one-versus-one binary models).

**Prediction Output:**
Return the predicted cardiovascular class, the calibrated confidence percentage, the four-class probability distribution, the preprocessed ECG image and a class-specific clinical recommendation. Display a low-confidence flag for any prediction below 55%.

**PDF Report Generation:**
Generate a downloadable single-page PDF clinical report containing the prediction, confidence scores, probability distribution and the preprocessed ECG image.

**Batch Processing:**
Accept up to 20 ECG images in a single batch request and return individual results for each image.

**Audit Logging and History:**
Log every prediction to a SQLite database recording the timestamp, SHA-256 image hash, model used, predicted class and confidence score. Expose a paginated history endpoint for reviewing past predictions.

---

## 3.2 Non-Functional Requirements

**Reliability:**
Malformed images, oversized files and non-ECG uploads shall be handled with structured HTTP error responses. A Redis cache with a 24-hour TTL, keyed by the SHA-256 image hash and model name, avoids redundant computation for repeated submissions.

**Scalability:**
The FastAPI backend supports asynchronous request handling and is containerisable through Docker for horizontal deployment.

**Security:**
- Pixel area is capped at 16 megapixels to prevent decompression bomb attacks.
- Model files are loaded once at startup, not per request.
- Uploaded images are not persisted beyond the cache lifetime; only the image hash is stored in the audit log.

**Usability:**
The frontend displays a progress indicator for requests exceeding one second and reports per-stage processing times (preprocessing, feature extraction, classification) once the result is available.

**Maintainability:**
All three classifiers expose a common predict(x) interface so that a new model can be added without changing the API layer.

---

## 3.3 User Interface Requirements

The web interface is intended for clinical users who may not have a technical background. The following requirements apply:

**Diagnosis Tab:**
Accept ECG images by drag-and-drop or file picker. Display results with colour-coded severity: green for Normal, orange for Arrhythmia and History of MI, and red for Myocardial Infarction. Predictions below 55% confidence trigger a banner recommending manual review.

**Batch Upload Tab:**
Accept up to 20 images simultaneously and display individual results per image in a scrollable list.

**Model Performance Tab:**
Present the accuracy, precision, recall and F1 score of all classifiers as a bar chart and a summary table.

**Quantum Insights Tab:**
Explain the ZZFeatureMap circuit, the [0, pi] encoding range and the McNemar test result in non-specialist language.

**Ablation Explorer Tab:**
Let the user browse the circuit ablation results across encoding range, entanglement topology, Pauli feature map and repetition depth interactively.

**General:**
All result views include a download button for the PDF report and a statement that the output is decision support requiring confirmation by a qualified clinician.

---

## 3.4 Hardware Requirements

- **Processor:** Intel Core i5 8th generation or AMD Ryzen 5 equivalent at minimum; Intel Core i7 recommended for training.
- **RAM:** 8 GB is the functional minimum for inference; 16 GB is recommended for running offline training.
- **Storage:** 10 GB of free disk space for model files, dataset and Docker images.
- **GPU:** Not required for inference; optional for accelerating batch feature extraction during training.
- **Network:** Broadband connection for communication between the frontend and backend containers.

The processor and memory specifications are driven by the ResNet50 forward pass and the statevector kernel computation, both of which run on the CPU. A GPU reduces feature extraction time during offline training but provides no benefit to quantum kernel evaluation.

---

## 3.5 Software Requirements

- **Python 3.10 or later:** Backend language for all preprocessing, machine learning and API logic.
- **OpenCV 4.8 or later:** Implements the seven-step ECG image preprocessing pipeline.
- **TensorFlow / Keras 2.15 or later:** Used for loading the frozen ResNet50 model and extracting pool1_pool features.
- **Scikit-learn 1.3 or later:** Provides the SVM, TruncatedSVD, MinMaxScaler and CalibratedClassifierCV implementations.
- **Qiskit 0.45.0:** Constructs the ZZFeatureMap quantum circuit used by both quantum classifiers.
- **Qiskit Machine Learning 0.7.0:** Provides the QSVC and Pegasos QSVC implementations.
- **Qiskit Aer 0.13.0:** Runs the statevector simulator for quantum kernel computation.
- **FastAPI with Uvicorn 0.104 or later:** Serves the asynchronous REST API backend.
- **React with Vite 18 or later:** Powers the clinical dashboard frontend.
- **Redis 7.0 or later:** Stores prediction results keyed by SHA-256 image hash and model name.
- **SQLite (bundled with Python):** Maintains the persistent prediction audit log.
- **Docker and Docker Compose (current release):** Packages and runs the system as containerised services.
- **NumPy and SciPy (current release):** Handle matrix operations and statistical testing throughout the pipeline.

Qiskit and Qiskit Machine Learning are pinned to the versions listed because the quantum kernel and Pegasos interfaces changed across major releases, and all results in Chapter 7 were produced with these specific versions.

---

## 3.6 Performance Requirements

**Single Prediction:**
- Classical SVM: end-to-end latency below two seconds.
- Quantum QSVC: measured end-to-end latency of 208.6 ms (preprocessing 141.5 ms, ResNet50 extraction 59.2 ms, SVD projection 1.3 ms, quantum classification 6.6 ms). The dominant cost across all models is ResNet50 feature extraction, which all three share.

**Batch Prediction:**
Up to 20 images processed sequentially, with total time proportional to the per-image latency of the selected model.

**Cache Hit:**
Repeated submission of the same image with the same model returns the stored result in under 100 ms.

**Offline Training Time:**
The complete offline training step, from loading the 9-dimensional feature vectors to fitting the QSVC with a precomputed 742x742 quantum kernel, completes in approximately 3 seconds on a standard CPU. The dominant cost is computing the 742 training statevectors (2.83 s); the kernel matrix build and SVC.fit() together take under 0.1 s. ResNet50 feature extraction across all 928 images is a one-time upstream step run separately and saved to disk.

**PDF Generation:**
Report produced in under three seconds after the classification result is available.

**Concurrency:**
The asynchronous FastAPI backend serves multiple simultaneous connections, with requests queued under high load.

---

## 3.7 Design Constraints

**Qubit Limit:**
The quantum circuit is limited to nine qubits. Each additional qubit doubles the memory required and the cost of every kernel evaluation, making exact statevector simulation impractical beyond this count on available hardware.

**No Physical Hardware:**
Execution on physical quantum hardware is not supported. NISQ-era gate noise and limited qubit connectivity would degrade the fidelity kernel below the accuracy levels reported in Chapter 7.

**Single-Hospital Dataset:**
The dataset comprises 928 images from one hospital. Results are bounded to that acquisition domain; Section 7.6 quantifies the transfer limitation directly through a cross-scanner evaluation.

**Gating Layer Margins:**
ECG prints with unusually large whitespace headers may fail the row-coverage check, and digital ECG plots with wide axis margins may fail the oscillation checks. These edge cases are documented in Section 3.7 of the implementation notes.

**Static Model Loading:**
Model files and precomputed training statevectors must be present at startup. The backend does not support dynamic loading or runtime retraining.

---

## 3.8 Other Requirements

- **Dataset licence:** The ECG image dataset is publicly available on Mendeley Data under a Creative Commons Attribution 4.0 International licence, permitting reuse and redistribution with attribution.
- **Patient privacy:** The dataset is fully anonymised and no patient-identifying information is processed, transmitted or stored by the system at any stage.
- **Clinical disclaimer:** The application is a decision-support tool and not a certified diagnostic device; every result view carries a statement that the output requires confirmation by a qualified clinician.
- **Audit trail:** Every prediction is logged with a timestamp, image hash, model name and predicted class to support accountability and retrospective review."""

content = re.sub(r'# CHAPTER 3: SOFTWARE REQUIREMENTS SPECIFICATION\n\n.*?---\n\n# CHAPTER 4: SYSTEM DESIGN', chapter3_new + '\n\n---\n\n# CHAPTER 4: SYSTEM DESIGN', content, flags=re.DOTALL)


# 3. Replace Chapter 4
chapter4_new = """# CHAPTER 4: SYSTEM DESIGN

## 4.1 System Architecture

Figure 4.1 lays the pipeline out as two blocks: a Gating Layer that decides whether an upload is worth processing, and a Classification Engine that turns a validated image into a diagnosis. Everything downstream of the Gating Layer only ever sees images that have already been accepted.

**Figure 4.1: System architecture showing the Gating Layer and the Classification Engine**

![System architecture](../../Doc/report/extracted_images/qucardio_architecture_ieee%20(2).png)

Inside the Gating Layer, an uploaded image runs through Gate 1, the MobileNetV2 gatekeeper, and Gate 2, the periodicity filter. Both can hard-reject: anything either one turns down is returned as HTTP 422 without reaching the Classification Engine. An image that clears both gates enters the seven-step OpenCV pipeline from Section 5.2, which produces a standard 340x340 greyscale array. The Classification Engine then extracts a 462,400-dimensional feature vector from ResNet50's pool1_pool layer, compresses it to nine dimensions with Truncated SVD, checks the Mahalanobis distance for an out-of-distribution flag via Gate 3, scales the vector to [0, 1] with MinMaxScaler, and routes it to whichever classifier the user has selected.

## 4.2 Use Case Diagram

Figure 4.2 shows the two actors and the use cases each one owns. The Clinician initiates every primary use case through the web interface, while the System Backend handles the computational steps automatically.

**Figure 4.2: Use case diagram**

![Use case diagram](../../Doc/report/extracted_images/qucardio_use_case_v2_bw%20(1).png)

The include relationships enforce two invariants: every upload triggers validation through the Gating Layer, and every classification triggers the full feature extraction chain. Select Classifier connects to three mutually exclusive extend relationships, one for each model, reflecting the decision to expose all three through a single upload interface. View Prediction History reads directly from the audit log and stands apart from the upload flow entirely.

## 4.3 Data Flow Diagram

Figure 4.3 traces how the data representation changes at each processing stage, from a raw image file at the system boundary to a four-element probability distribution returned to the clinician.

**Figure 4.3: Level-1 data flow diagram**

![Level-1 data flow diagram](../../Doc/report/extracted_images/fig4_3_dfd_ieee%20(1).png)

The five processes handle validation, preprocessing, feature extraction, scaling and classification in sequence, with the SVD and scaler objects loaded from the Model Store data store rather than refitted at inference. The Redis cache operates at the response level rather than within the pipeline, so a repeated submission of the same image with the same model returns without invoking any of the five processes. Both data stores are written on first encounter and read on every subsequent hit, making them side effects of the pipeline rather than stages within it.

## 4.4 Class Diagram

Figure 4.4 shows the main classes and their relationships. FastAPIApp aggregates all functional modules and serves as the entry point for every API request.

**Figure 4.4: Class diagram**

![Class diagram](../../Doc/report/extracted_images/fig4_4_class_diagram_ieee%20(1).png)

ECGGatekeeper covers Gate 1 and Gate 2, PreprocessingModule implements the seven OpenCV steps, and FeatureExtractor wraps ResNet50, SVD and MinMaxScaler together with the Mahalanobis guard. All three classifier classes expose the same predict(x) interface, so the FastAPI endpoint dispatches to any model through a single code path. QSVCClassifier holds a cache of precomputed training statevectors, which removes quantum circuit simulation from the inference path and keeps prediction cost to 742 dense inner products.

## 4.5 Sequence Diagram

Figure 4.5 traces the message flow for a single POST /predict request from the React client through to the returned JSON response.

**Figure 4.5: Sequence diagram for the POST /predict request**

![Sequence diagram for the POST /predict request](../../Doc/report/extracted_images/fig4_5_sequence_diagram.png)

A cache hit at step 2 bypasses the entire pipeline and returns the stored result in under 100 ms. On a cache miss, the request flows through the gatekeeper, the preprocessing and feature extraction chain, the pi scaling step and the selected classifier, before the result is returned and the audit log and cache are updated as non-blocking side effects. The SHA-256 hash computed at the FastAPI layer serves both as the Redis cache key and as the deduplication identifier in the SQLite audit log."""

content = re.sub(r'# CHAPTER 4: SYSTEM DESIGN\n\n.*?---\n\n# CHAPTER 5: IMPLEMENTATION', chapter4_new + '\n\n---\n\n# CHAPTER 5: IMPLEMENTATION', content, flags=re.DOTALL)


# 4. Replace Chapter 6
chapter6_new = """# CHAPTER 6: SYSTEM TESTING

## 6.1 Test Objectives

Testing here aims to verify each pipeline module in isolation, confirm correct end-to-end behaviour from upload to prediction, validate handling of invalid inputs, and establish that the deployed models reproduce the accuracy outputs reported in Chapter 7. For a clinical decision-support tool this matters directly: a missed Myocardial Infarction or an incorrect Normal result can delay treatment.

## 6.2 Types of Testing Conducted

### 6.2.1 Unit Testing

**Table 6.1: Unit Test Cases**

| ID | Module | Test description | Expected outcome | Observed outcome | Status |
|---|---|---|---|---|---|
| UT-01 | Preprocessing | Output shape after resize | Array of shape (340, 340) | (340, 340) float32 | PASS |
| UT-02 | Preprocessing | Normalisation range | All values within [0.0, 1.0] | Minimum 0.0, maximum 1.0 | PASS |
| UT-03 | Feature extraction | pool1_pool output shape | Shape (1, 462400) | (1, 462400) | PASS |
| UT-04 | Dimensionality reduction | Scaling by pi | All values within [0.0, pi] | Maximum equals pi | PASS |
| UT-05 | QSVC | Kernel row computation | 742-element row, values in [0, 1] | Values within range | PASS |
| UT-06 | ECG gatekeeper | Rejection of non-ECG image | is_ecg = False | False | PASS |
| UT-07 | ECG gatekeeper | Acceptance of valid ECG image | is_ecg = True | True | PASS |
| UT-08 | PDF generator | Output validity | Non-empty PDF with valid header | Valid PDF produced | PASS |
| UT-09 | Audit database | Log entry creation | Row inserted with correct fields | Row present in database | PASS |

### 6.2.2 Integration Testing

**Table 6.2: Integration Test Cases**

| ID | Test description | Expected outcome | Observed outcome | Status |
|---|---|---|---|---|
| IT-01 | Full pipeline to QSVC prediction | Class Normal, confidence above 0.80 | Normal, 94.1% | PASS |
| IT-02 | Full pipeline, batch of five images | Five individual result objects | Five results returned | PASS |
| IT-03 | Redis cache hit | Second response without pipeline re-run | Cache hit confirmed in logs | PASS |
| IT-04 | Gatekeeper rejection then valid upload | HTTP 422, then a valid result | Correct behaviour in both cases | PASS |
| IT-05 | PDF generation flow | Downloadable PDF with class and confidence | PDF downloaded successfully | PASS |

### 6.2.3 System Testing

**Table 6.3: System Test Cases**

| ID | Test description | Expected outcome | Observed outcome | Status |
|---|---|---|---|---|
| ST-01 | Diagnosis using the QSVC | Class, confidence bar, probability chart and clinical note displayed | All elements displayed | PASS |
| ST-02 | Upload of a non-ECG image | Error message shown | Error shown correctly | PASS |
| ST-03 | Batch upload of ten images | Ten individual results | Ten results shown | PASS |
| ST-04 | Low confidence warning | Warning banner below 55% confidence | Banner visible | PASS |
| ST-05 | Health check endpoint | JSON with status and model load state | Correct JSON response | PASS |

### 6.2.4 Acceptance Testing

**Table 6.4: Acceptance Test Cases**

| ID | Requirement | Acceptance criterion | Observed outcome | Status |
|---|---|---|---|---|
| AT-01 | FR-1, FR-9 | Upload flow completed and result read without consulting source code | Task completed using the interface alone | PASS |
| AT-02 | FR-9 | Low-confidence predictions visibly flagged | Banner displayed in every low-confidence case | PASS |
| AT-03 | FR-2, FR-3 | Non-ECG image rejected with an actionable message | Rejection message displayed | PASS |
| AT-04 | Section 3.6 | Quantum prediction wait time communicated via a progress indicator | Progress indicator and stage timings shown | PASS |

Acceptance testing was performed internally by the project team against the functional requirements. No external clinical evaluation was conducted, which is stated as a limitation in Chapter 8.

## 6.3 Results and Discussion

All unit, integration, system and acceptance test cases passed. Defects found and corrected clustered in two areas. First, light-background ECG scans initially went un-inverted, producing feature vectors far outside the training distribution; this was resolved by the polarity check in Section 5.2. Second, the Pegasos convergence failure described in Section 5.7 was caught because prediction checks returned a constant class for every input.

The gatekeeper's initial version accepted some line-art images whose global statistics resemble an ECG trace, because the original training negatives were natural photographs only. It was retrained with 600 hard negatives (300 line charts and 300 UML diagrams), reaching validation accuracy of 1.000 after the first training phase. A Mahalanobis distance guard was then added as Gate 3, flagging any test sample beyond the 99th-percentile threshold of 4.59 without blocking the prediction.

**Table 6.5: Model Accuracy Validation**

| Model | Test accuracy | Macro F1 | MI recall | Status |
|---|---|---|---|---|
| Classical SVM | 84.95% | 0.841 | 1.000 | PASS |
| QSVC (tuned) | 94.62% | 0.944 | 1.000 | PASS |
| Pegasos QSVC | 91.94% | 0.913 | 1.000 | PASS |

All three deployed models produce calibrated probabilities with macro Expected Calibration Error below 0.07. Recall on Myocardial Infarction, the class where a missed detection carries the greatest clinical cost, is 100% for every deployed classifier."""

content = re.sub(r'# CHAPTER 6: SYSTEM TESTING\n\n.*?---\n\n# CHAPTER 7: RESULTS AND DISCUSSION', chapter6_new + '\n\n---\n\n# CHAPTER 7: RESULTS AND DISCUSSION', content, flags=re.DOTALL)

with open(file_path, 'w') as f:
    f.write(content)

print("Updated Report successfully.")
