# QuCardio Presentation & Defense Guide (Deep Dive)

This document provides a highly detailed, code-level explanation of the QuCardio project to ensure all 4 team members can confidently defend their specific contributions and the overall architecture during the Q&A session.

---

## 1. Deep System Architecture & Pipeline Flow

When the judges ask "How does the system work end-to-end?", use this detailed flow to explain exactly how data travels from the user to the quantum kernel and back:

1. **Client Submission (React Frontend):** The user drags and drops a raw, noisy smartphone photo of a printed ECG into the browser. The frontend enforces a strict cap on file size (10 MB) and pixel area (16 megapixels) to prevent out-of-memory errors on the backend. The React app wraps this binary data into a `multipart/form-data` payload and POSTs it asynchronously to the FastAPI endpoint.
2. **Gating Layer Validation (FastAPI):** Before any expensive ML processing occurs, a 3-stage protective layer intercepts the image:
   *   **Gate 1 (Domain Check):** A lightweight MobileNetV2 model (pre-trained on ImageNet) classifies the image. If the top class isn't related to an ECG, graph, or plot, it instantly rejects the payload with an HTTP 422 error, protecting the system from arbitrary images.
   *   **Gate 2 (Morphological/Periodicity Check):** The system checks aspect ratio, colour saturation, dark-pixel coverage, column oscillation frequency, and high-frequency FFT energy. Any failure returns HTTP 422.
   *   **Gate 3 (Mahalanobis Guard):** The system calculates the Mahalanobis distance of the resulting 9D vector against the training dataset's multivariate mean. If the distance exceeds the 99th-percentile threshold of 4.59, it flags the prediction as Out-of-Distribution (OOD) without blocking it.
3. **Computer Vision Preprocessing (OpenCV):** The validated image enters a 7-step pipeline:
   *   Conversion to grayscale and Otsu binarization.
   *   A $15 \times 5$ dilation to merge trace segments, followed by bounding box cropping with 15px padding.
   *   Background inversion (for light-background images).
   *   Morphological openings using a $1 \times 40$ rectangular kernel to erase vertical grid lines, and a $40 \times 1$ kernel for horizontal grid lines.
   *   A $3 \times 3$ Gaussian blur to denoise, followed by a hard threshold at intensity 30.
   *   Resizing to exactly $340 \times 340$ pixels, producing a normalized float32 matrix.
4. **Deep Feature Extraction (ResNet50):** The $340 \times 340$ matrix passes through a ResNet50 backbone with frozen ImageNet weights. We bypass the fully connected layers by tapping into the `pool1_pool` layer via the Keras functional API. This layer captures low-level spatial features (edges, curves) rather than semantic objects. It outputs an $85 \times 85 \times 64$ spatial activation map, which is flattened into a massive 462,400-dimensional sparse feature vector.
5. **Dimensionality Reduction (TruncatedSVD):** We use `TruncatedSVD(n_components=9)` to compress those 462,400 dimensions down to 9. *Crucially, this is chosen over PCA because PCA requires mean-centering, which would destroy the sparsity of the ReLU activation map and crash the server's RAM.* The SVD is fitted **strictly on the 742 training samples** to prevent data leakage. A `MinMaxScaler` then scales these 9 values, and they are multiplied by $\pi$ to yield a $[0, \pi]$ range.
6. **Quantum Encoding & Classification (Qiskit):** The 9 classical features are mapped into a $2^9$-dimensional (512-amplitude) quantum Hilbert space using a `ZZFeatureMap` (9 qubits, `reps=2`, circular entanglement). 
   *   The $R_z(2 \cdot x_i)$ gates encode the classical values as azimuthal phase angles. The $[0, \pi]$ range is optimal because it forces the quantum states to sweep the full equator of the Bloch sphere, maximizing state separation.
   *   `circular` entanglement adds a $ZZ$ interaction between the first and last qubit, closing the chain into a ring.
   *   The QSVC computes the Gram matrix via local statevector simulation ($K[i,j] = |\langle \psi_i | \psi_j \rangle|^2$), dropping training time from 30 minutes to 15 seconds.
7. **Delivery & Caching (Redis):** The final prediction is highly calibrated (Macro Expected Calibration Error $< 0.07$). The prediction, probability breakdown, and base64-encoded preprocessed thumbnail are cached in Redis using a SHA-256 hash of the image bytes, ensuring identical future uploads process instantly.

---

## 2. Individual Contributions (Code-Level Defense)

To meet the rubric for "Clearly able to give details, and justify the presentation," each member must intimately understand their assigned domain.

### Team Member 1: Frontend UI/UX & Client Architecture
*   **What you built:** The clinical dashboard Single Page Application (SPA). It handles drag-and-drop file upload, real-time validation feedback, and dynamic result visualization (confidence scores, multi-class probabilities).
*   **How you built it (Code-Level):** 
    *   Used **React Hooks** (`useState` for managing file objects and API response objects, `useEffect` for lifecycle events).
    *   When the user drops an image, you wrap it in the browser's `FormData` API to encode it as `multipart/form-data`.
    *   You use the `fetch` API to make an asynchronous POST request to the FastAPI backend.
    *   Upon receiving the JSON response, you parse the `prediction`, `confidence`, and `probabilities` dict. You also receive a `base64` encoded string of the preprocessed image, which you dynamically bind to an `<img>` tag's `src` attribute (`data:image/png;base64,...`) so the doctor sees exactly what the model saw.
    *   You use Tailwind CSS utility classes to dynamically set the width of the probability bars (e.g., `style={{ width: \`\${prob * 100}%\` }}`).

### Team Member 2: Backend Architecture & Gating Layer
*   **What you built:** The asynchronous REST API that orchestrates the pipeline, integrates the Redis cache, and implements the critical 3-stage Gating Layer to protect the ML models from garbage inputs.
*   **How you built it (Code-Level):**
    *   **FastAPI:** Built the main `POST /predict` endpoint using `async def` and Pydantic schemas for request/response validation.
    *   **Gate 1 (MobileNetV2):** You instantiate a lightweight MobileNetV2 model. When an image arrives, it passes through this model. If the top ImageNet predicted class is not related to an ECG, graph, or plot, you raise an `HTTPException(status_code=422, detail="Not an ECG")`. This prevents the system from crashing if a user uploads a picture of a dog.
    *   **Gates 2 & 3:** You wrote heuristic checks for aspect ratio and a Mahalanobis distance calculator to flag Out-Of-Distribution (OOD) images if they deviate too far from the training set's multivariate mean.
    *   **Caching:** You compute a `hashlib.sha256()` hash of the incoming image bytes. You check `redis.get(hash)`. If it's a cache hit, you return the JSON instantly. If a miss, you run the ML pipeline and `redis.set(hash, result)`.

### Team Member 3: Computer Vision & Feature Engineering
*   **What you built:** The automated preprocessing pipeline that transforms a noisy smartphone photo of an ECG into a pristine 9-dimensional mathematical vector.
*   **How you built it (Code-Level):**
    *   **OpenCV Preprocessing:** You convert to grayscale (`cv2.cvtColor`). You binarize the image using Otsu's thresholding (`cv2.threshold`). To remove the background grid, you apply morphological opening (`cv2.morphologyEx`) using a $1 \times 40$ rectangular kernel to erase vertical lines and a $40 \times 1$ kernel for horizontal lines, preserving only the ECG trace. You crop to the bounding box and resize to $340 \times 340$.
    *   **ResNet50:** You used the Keras functional API: `Model(inputs=base_model.input, outputs=base_model.get_layer('pool1_pool').output)`. You explicitly chose this early layer because it captures low-level spatial features (lines, curves) rather than high-level semantic features (dogs, cars). You flatten this into a 462,400-dimensional vector.
    *   **Dimensionality Reduction:** You used `sklearn.decomposition.TruncatedSVD(n_components=9)` to compress 462,400 dimensions to 9, then scaled them using `MinMaxScaler`.

### Team Member 4: Quantum Machine Learning (QML)
*   **What you built:** The core quantum decision boundary mapping, the QSVC model, the multiclass Pegasos algorithm, and the extensive ablation studies.
*   **How you built it (Code-Level):**
    *   **Circuit Design:** You instantiated `ZZFeatureMap(num_qubits=9, reps=2, entanglement='circular')` in Qiskit.
    *   **Data Encoding:** The classical 9D vector is multiplied by $\pi$ (scaling to $[0, \pi]$). The `ZZFeatureMap` uses $R_z(2 \cdot x_i)$ gates to encode these values as phase angles on the qubits, and applies $ZZ$ gates between adjacent qubits to entangle them.
    *   **Statevector Hack (Performance):** Computing the quantum kernel matrix via direct simulation for 742 images requires $\mathcal{O}(N^2)$ circuit executions (takes 30+ mins). Instead, you used `qiskit.quantum_info.Statevector` to precompute the state vector for each sample locally once, then computed the Gram matrix via simple dot products $K[i,j] = |\langle \psi_i | \psi_j \rangle|^2$. This dropped training time to 15 seconds.
    *   **Classification:** You fed this precomputed Gram matrix into `sklearn.svm.SVC(kernel='precomputed')`.

---

## 2. Deep Stack Justification (Why this over alternatives?)

If the examiner asks "Why didn't you just use X?", use these answers:

*   **FastAPI vs Flask/Django:** FastAPI is built on Starlette (ASGI). It handles requests asynchronously. When our API calls the heavy ML model, the event loop isn't blocked, allowing the server to handle other incoming requests concurrently. Flask is WSGI (synchronous blocking) and would queue requests poorly.
*   **TruncatedSVD vs PCA:** PCA requires mean-centering the data matrix before decomposing. Subtracting the mean from a 462,400-dimensional sparse array (resulting from ReLU activations) converts it into a dense matrix, exploding RAM usage. TruncatedSVD operates directly on sparse matrices without mean-centering, which is mathematically necessary here.
*   **Qiskit ZZFeatureMap vs Classical RBF Kernel:** An RBF kernel measures similarity based on standard Euclidean distance. Our `ZZFeatureMap` maps the features into a $2^9$ (512-dimensional) complex Hilbert space using non-linear phase rotations and quantum entanglement. It explicitly correlates pairs of features in a way classical kernels struggle to efficiently represent, driving our accuracy from 84.9% (SVM) to 94.6% (QSVC).
*   **Redis vs Python In-Memory Dict (`{}`):** A Python dictionary blocks the event loop due to the Global Interpreter Lock (GIL) and loses all cached data if the FastAPI server restarts. Redis is an external, optimized, in-memory datastore that allows us to run multiple Uvicorn workers that all share the exact same persistent cache pool.

---

## 3. Deep Literature Review (The 4 Core Papers)

You must be able to cite and contrast your work against these specific papers from your report:

1.  **Havlíček et al., Nature (2019): "Supervised learning with quantum-enhanced feature spaces"**
    *   *Deep Detail:* This is the foundational paper for QML kernels. They introduced the Pauli-ZZ feature map. They mathematically proved that encoding data into a quantum state and using the inner product as a kernel provides a rigorous quantum advantage *if* the resulting kernel matrix is hard to simulate classically. Our use of the `ZZFeatureMap` with circular entanglement directly stems from their theoretical framework.
2.  **Prabhu et al., 2023: "ECG Cardiovascular Disease Classification..."**
    *   *Deep Detail:* This paper provided our dataset (Mendeley Data) and our classical baseline. They used a pure ResNet50 deep learning architecture. We explicitly replicated their methodology for preprocessing and `pool1_pool` extraction. *Our Novelty:* We used their massive neural network merely as a *front-end feature extractor* to feed a quantum classifier, proving we could beat classical classification on the exact same dataset.
3.  **Elsedimy et al., 2024: "Quantum-Behaved Particle Swarm Optimisation..."**
    *   *Deep Detail:* They reached 96.31% accuracy on the Cleveland dataset using a QPSO-SVM. *Crucial Distinction:* Their method is **"quantum-inspired."** It runs entirely on classical CPUs as a meta-heuristic for hyperparameter tuning. It contains no quantum circuit. Our method performs **genuine quantum state simulation** via Qiskit. Furthermore, they operate on tabular clinical data (e.g., age, cholesterol), while we operate on high-dimensional raw spatial images.
4.  **Alotaibi et al., 2023: "Feature Selection with Hybrid Quantum Algorithms..."**
    *   *Deep Detail:* They used a hybrid quantum approach on tabular data and treated the quantum circuit as a "black box" optimized end-to-end. *Crucial Distinction:* We did not treat our circuit as a black box. We ran an extensive 400-configuration **ablation study** isolating encoding range ($[0,1]$ vs $[0,\pi]$) and entanglement topology (linear vs circular). We proved *why* it works: e.g., the $[0,\pi]$ encoding separates the quantum states around the full equator of the Bloch sphere, increasing the effective rank of the kernel matrix, something they did not analyze.

---

## 4. Final Rubric Strategy Summary
*   **Demo (16 Marks):** Show the full flow. **Crucial:** Upload a random non-ECG picture to trigger the MobileNetV2 Gate 1 rejection. This proves to the evaluator your code is "thoroughly tested" and robust.
*   **Presentation (8 Marks):** Point directly to the architecture diagram when speaking. Don't read off slides; explain the *reasoning* (e.g., "We used SVD because...").
*   **Q&A (8 Marks):** When asked about code, mention specific libraries and functions (`cv2.morphologyEx`, `qiskit.quantum_info.Statevector`, `FastAPI` async routers).
*   **Report (8 Marks):** Highlight that your report includes clinical metrics like Expected Calibration Error (ECE) and McNemar's statistical significance tests, proving you didn't just chase accuracy but validated the model rigorously.

---

## 5. Important Code Snippets (For Technical Questions)

If the examiner asks "Show me the most important part of the code you wrote," point them to these critical snippets:

### A. The Quantum Statevector Trick (Member 4)
*Where to find it:* `src/quantum/train_qsvc.py`

**The Code:**
```python
def build_kernel_from_statevectors(sv1, sv2):
    """
    Compute kernel matrix K[i,j] = |<psi_i | psi_j>|^2 via matrix multiplication.
    This replaces N×N separate circuit simulations with a single matrix multiply.
    """
    return np.abs(np.dot(sv1, sv2.conj().T)) ** 2
```
**How to explain it:** "Normally, building a quantum kernel for 742 images requires running $742 \times 742 = 550,564$ quantum circuits, taking hours. Because we only need this for classical SVM training, I precomputed the 742 statevectors locally. The kernel entry is simply the squared inner product of two states. By stacking them into matrices and multiplying, I reduced 30 minutes of simulation time down to 15 seconds."

### B. OpenCV Grid Removal (Member 3)
*Where to find it:* `src/preprocessing/preprocess_ecg.py`

**The Code:**
```python
# --- Step 3: Remove vertical grid lines ---
kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
vertical_lines = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel_v)
cleaned = cv2.subtract(cleaned, vertical_lines)

# --- Step 4: Remove horizontal grid lines ---
kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
horizontal_lines = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel_h)
cleaned = cv2.subtract(cleaned, horizontal_lines)
```
**How to explain it:** "Raw ECGs have grid lines that confuse feature extractors. I used OpenCV morphological opening with extreme rectangular kernels. A $1 \times 40$ kernel isolates vertical lines because it fits perfectly inside a line but gets destroyed by horizontal ECG traces. I subtract these isolated lines from the original image, cleanly erasing the background grid without harming the signal."

### C. The Gating Layer - Domain Check (Member 2)
*Where to find it:* `api/main.py` or similar routing files.

**How to explain it:** "If someone uploads a picture of a dog, our ResNet would blindly extract features and the Quantum model would classify it as 'Arrhythmia'. To prevent this, I load a frozen MobileNetV2 model inside our FastAPI route. It runs instantly on the image. If the predicted ImageNet class isn't in our allowed list (`['electrocardiogram', 'oscilloscope', 'plot']`), I raise an `HTTPException(422)`. This makes our medical API incredibly robust to adversarial inputs."

### D. Dynamic UI Rendering (Member 1)
*Where to find it:* React components (`src/App.jsx` or similar).

**How to explain it:** "When the API returns the probability breakdown (e.g., `{'Normal': 0.85, 'Arrhythmia': 0.15}`), I map over this object in React. To render the visual bars without heavy charting libraries, I inject the probability directly into Tailwind's inline width style: `<div style={{ width: \`\${prob * 100}%\` }} className=\"bg-blue-500 h-2\" />`. This keeps the bundle size tiny and the interface highly responsive."
