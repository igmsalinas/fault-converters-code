# Response to Reviewers

**Manuscript Title:** *Validated TensorRT Optimization of Self-Supervised Power-Converter Anomaly Detectors on Jetson Nano*  
**Authors:** Ignacio Martin-Salinas, Jose A. Belloch, Adrián Amor-Martín, Pablo Zumel, and Cristina Fernandez  
**Target Venue:** *The Journal of Supercomputing*

---

Dear Editor and Reviewers,

We sincerely thank the Editor and both Reviewers for their constructive, thoughtful, and encouraging evaluation of our manuscript. We are very pleased that Reviewer 1 finds the study clearly written, carefully executed, and suitable for the special issue, and that Reviewer 2 appreciates the breadth of the multi-architecture and multi-precision benchmark.

We have carefully addressed every single point raised by both reviewers. All changes in the revised manuscript are highlighted in blue in the accompanying marked-up version, and all exact numbers and tables have been verified automatically via our open-source code repository (`https://github.com/igmsalinas/fault-converters-code`) against the persisted Jetson Nano measurement logs archived in our companion data repository (`https://github.com/igmsalinas/fault-converters-data`). Below we provide a detailed point-by-point response referencing exact sections, tables, and page numbers of the revised manuscript.

---

## Response to Reviewer 1

> **Overall comment:** *This is a clearly written and carefully executed study that addresses a relevant, practical question... I consider the paper suitable for the special issue. I have a few comments, listed below, which I believe the authors can address easily and which would further strengthen the manuscript.*

We thank Reviewer 1 for this very positive assessment and for the four concrete suggestions, which substantially improved both the self-containedness and the real-time protection analysis of the manuscript.

---

### Reviewer 1 — Comment 1: Calibration of decision threshold $\gamma$ and definition of healthy data (Section 3)

> *1. Calibration of the decision threshold $\gamma$ and definition of healthy data (Section 3, p. 5). The text states that $\gamma$ "is a decision threshold calibrated on healthy validation data", but does not explain how this calibration is done (for example, a percentile of the healthy validation scores, a target false-alarm rate, or optimisation of a metric) or what exactly is considered a "healthy" sample. Since the whole fidelity analysis depends on how close the scores are to $\gamma$, I kindly ask the authors to:*
> - *describe the calibration procedure and the resulting value or criterion;*
> - *define what counts as a healthy operating condition (e.g., the range of component tolerances, operating points, or nominal parameter variations included in the healthy class).*
> *A brief summary would suffice, even if the full details are in the companion study [3], so that the paper can be read on its own.*

**Response:**  
We fully agree that the paper should stand cleanly on its own. We have removed the reference to the previously cited unpublished companion manuscript and substantially expanded **Section 3** into three self-contained subsections (**Sections 3.1–3.3, pp. 3–6**):

1. **Definition of healthy operating condition (Section 3.1, p. 4):** We now explicitly specify the monitored synchronous buck converter operating in continuous conduction mode (CCM) at $f_s = 100\text{ kHz}$, $V_{\mathrm{in}} = 50\text{ V}$, $V_{\mathrm{out}} = 20\text{ V}$, fixed nominal load resistance $R_{\mathrm{out}} = 4\,\Omega$, and nominal parameters ($L = 0.2\text{ mH}$, $C_{\mathrm{out}} = 100\,\mu\text{F}$, $R_{\mathrm{ESR},L} = 100\text{ m}\Omega$, $R_{\mathrm{ESR},C} = 20\text{ m}\Omega$, $R_{\mathrm{ds},1} = R_{\mathrm{ds},2} = 10\text{ m}\Omega$). We state the exact set-membership definition: a sample is labeled **healthy** if and only if *all six* component multipliers reside simultaneously inside their manufacturing/thermal tolerance intervals ($C_{\mathrm{out}}, L \in [0.80, 1.20]$; $R_{\mathrm{ESR},C} \in [0.50, 2.00]$; $R_{\mathrm{ESR},L} \in [0.85, 1.40]$; $R_{\mathrm{ds},1}, R_{\mathrm{ds},2} \in [1.00, 2.20]$ relative to nominal, sampled via Latin Hypercube Sampling), whereas an **anomalous** state has at least one parameter in its disjoint degradation band ($C_{\mathrm{out}} \in [0.30, 0.70]$, $L \in [0.40, 0.70]$, $R_{\mathrm{ESR},C} \in [3.00, 8.00]$, $R_{\mathrm{ESR},L} \in [2.00, 6.00]$, or $R_{\mathrm{ds},1}, R_{\mathrm{ds},2} \in [3.00, 15.00]$). We also state that ESR degradation appears only in combination with other faults, so the dataset contains no isolated ESR faults. We summarize the exact deduplicated dataset partitions ($2{,}419$ healthy train, $518$ healthy validation, $1{,}036$ balanced fit-validation, and $1{,}268$ held-out test states).
2. **Calibration procedure and resulting values (Section 3.3, Eq. (1), and Table 1, pp. 5–6):** We describe the exact joint grid-search calibration executed on the balanced fit-validation split ($518$ healthy + $518$ anomalous states). Candidate scoring metrics (Euclidean $k$-NN with $k\in\{1,3,5,10,20,50\}$, cosine, centroid, and regularized Mahalanobis with $\boldsymbol{\Sigma}_{\mathrm{reg}} = \boldsymbol{\Sigma} + 10^{-6}\mathbf{I}$ fitted strictly on $\mathcal{B}_{\mathrm{train}}$) and candidate empirical healthy quantiles $\gamma_p = Q_p(s_{\mathrm{val,healthy}})$ over $p \in \{70, 80, 90, 95, 98, 99, 99.5, 99.9\}$ are evaluated jointly to maximize fit-validation F1-score, then frozen before touching the held-out test set. Table 1 lists the exact selected scorer, percentile, and calibrated threshold $\gamma$ for all five models: Conv1D-AE (Mahalanobis, $p_{98}$, $\gamma = 15.649$), MLP-AE (Mahalanobis, $p_{95}$, $\gamma = 15.371$), Transformer-AE (Mahalanobis, $p_{95}$, $\gamma = 13.762$), GRU-AE (Mahalanobis, $p_{95}$, $\gamma = 7.214$), and LSTM-AE ($1$-NN, $p_{95}$, $\gamma = 0.115$). We also quantify the score density around $\gamma$: $2.1\%\text{--}3.7\%$ of test samples lie within $\pm 5\%$ of $\gamma$ ($3.6\%\text{--}8.2\%$ within $\pm 10\%$, peaking at $8.2\%$ for LSTM-AE), directly explaining the sensitivity to low-precision rounding.

---

### Reviewer 1 — Comment 2: Latency variability and worst-case behavior (Section 6 & Section 7.2)

> *2. Latency variability (Section 6, "Unified Timing and Latency Protocol", p. 7). The timing protocol (15 warm-up iterations followed by 150 timed runs) is well described, but the results seem to report only mean latencies. For real-time protection applications, worst-case behaviour matters as much as the average. I suggest reporting the spread of the 150 timed runs, for example the standard deviation and a tail percentile such as p99 (or the maximum), at least for the validated configurations. This would make the claims about meeting real-time deadlines more convincing.*

**Response:**  
We completely agree that the slowest executions matter as much as the mean for converter protection. We have addressed this thoroughly in **Section 6 (p. 8)** and **Section 7.2 / Table 7 (pp. 12–15)**:

1. **Protocol clarification (Section 6, p. 8):** We clarify that the Jetson Nano timing harness records exact summary statistics (`mean`, `std`, `min`, and `max`) over the 150 timed runs without storing raw per-iteration timestamp arrays; the observed maximum (`max`) is no smaller than the empirical $p_{99}$ of those runs, although it does not bound future executions. In addition, each of the three isolated resource-profiling repetitions records 150 runs of the model plus host scoring, and we report the largest value observed across the 450 timed runs ($3\times 150$). This latency starts from a prepared input and excludes acquisition, preprocessing, and the threshold comparison, which the manuscript now states.
2. **New Table 7 (p. 15):** We added a dedicated table reporting `Mean`, `Std`, `CV (%)`, `Min`, and `Max` of the neural backbone $t_{\mathrm{NN}}$ (150 timed runs) together with model-plus-scoring `Eval Mean ± Std` and `3-Rep Max` for **all 37 fidelity-validated configurations**.
3. **Latency findings (Section 7.2, pp. 12–14):** The observed maxima refine our deployment recommendations and reveal a bottleneck invisible from mean latencies alone:
   - Validated feedforward paths in TFLite (`MLP FP32`: $0.168\pm 0.010\text{ ms}$, max $0.235\text{ ms}$, detector 3-rep max $5.554\text{ ms}$; `Conv1D FP16`: $0.492\pm 0.045\text{ ms}$, max $0.710\text{ ms}$, detector max $4.342\text{ ms}$) and TensorRT (`MLP`/`Conv1D` FP32/FP16 and `Transformer FP32`: $2.993\pm 0.049\text{ ms}$, max $3.192\text{ ms}$, detector max $5.396\text{ ms}$) **keep the largest observed model-plus-scoring latency below 10 ms** ($4.342\text{--}6.956\text{ ms}$ across 450 runs). We have been careful not to present these maxima as a hard real-time guarantee: Sections 7.2 and 9.1 state that such a claim would require a worst-case execution-time analysis of the complete signal chain.
   - Conversely, although ONNX Runtime CPU achieves fast mean kernel latencies for MLP ($0.174\text{ ms}$) and Conv1D ($0.544\text{ ms}$), its detector loop suffers severe tail jitter ($34.268\text{ ms}$ and $32.037\text{ ms}$ 3-rep max) which may reflect interactions between the runtime and the host scorer, although their individual contributions were not isolated, so its observed maxima exceed 10 ms.
   - Validated recurrent TensorRT GPU paths ($26.94\text{--}56.12\text{ ms}$ largest observed model-plus-scoring latency: `LSTM TRT FP16` max $23.109\text{ ms}$ NN / $27.479\text{ ms}$ detector; `GRU TRT FP16` max $29.952\text{ ms}$ / $56.116\text{ ms}$; and $23.51\text{ ms}$ for `LSTM ONNX FP32` on CPU) are explicitly positioned for slower $15\text{--}40\text{ Hz}$ supervisory monitoring loops rather than for loops with a 10 ms period.

---

### Reviewer 1 — Comment 3: Justification of the 1% discordance threshold, sensitivity, and flip direction (Section 6 & Section 7.1)

> *3. Justification of the 1% discordance threshold (Section 6, "Numerical Acceptance and Fidelity Gate", p. 8). A configuration is rejected if its decision discordance exceeds 1.0%. The idea of a decision-level gate is very good, but the choice of 1% is not justified in the manuscript. I would appreciate a short discussion of why this value was chosen: whether it comes from application requirements, from the inherent variability of the baseline, or is an engineering convention. The authors could also discuss how sensitive the validated/rejected split is to this choice. It would also be helpful to say whether the discordant decisions are mainly healthy$\to$anomalous (false alarms) or anomalous$\to$healthy (missed faults), since these have very different consequences in a protection setting.*

**Response:**  
Thank you for highlighting these three crucial aspects of the fidelity gate. We have added a complete discussion and exact quantitative breakdown in **Section 6 (p. 9)** and **Section 7.1 / Table 5 (pp. 10–12)**:

1. **Rationale for the 1.0% threshold (Section 6, p. 9):** We explain that the $1.0\%$ cutoff ($\le 12/1{,}268$ states) is an engineering convention for agreement with the FP32 reference. It does not come from an application requirement and is not a safety limit. It was set below the nominal healthy false-positive rate of the detectors ($2\%\text{--}5\%$, because thresholds $\gamma$ are calibrated at the 95th–98th healthy percentiles). We also state its limitation: it caps the total number of changed decisions but does not bound false alarms and missed faults separately (12 changes concentrated in the 520 healthy test states would shift the false-positive rate by 2.3 percentage points). This is why the sensitivity and directional analyses below accompany it.
2. **Sensitivity of the 37/8 split (Section 7.1, p. 11):** Across the 45 core FP32/FP16 configurations, measured discordances exhibit a clean **$2.1\times$ separation gap** between the highest validated path (`Conv1D TensorRT FP16` at $0.71\%$, $9/1{,}268$; next highest $0.24\%$) and the lowest rejected path (`Transformer ONNX FP16` at $1.50\%$, $19/1{,}268$). Therefore, **the 37/8 validated/rejected split is the same for any gate value from $0.71\%$ to $1.49\%$**. Tightening the gate to $0.5\%$ changes only one configuration (36/9), and relaxing it to $2.0\%$ changes only one configuration (38/7).
3. **Directional flip analysis — False Alarms vs. Missed Faults (Section 7.1 and new Table 5, pp. 11–12):** Table 5 reports the exact integer counts of `0→1` (*healthy$\to$anomalous*, false-alarm direction) and `1→0` (*anomalous$\to$healthy*, missed-fault direction) transitions alongside net $\Delta\mathrm{FP}$ and $\Delta\mathrm{FN}$ against ground truth:
   - **100.0% of CPU INT8 flips** ($6{,}558/6{,}558$) and **93.4% of rejected FP32/FP16 flips** ($730/782$) are *healthy$\to$anomalous* (`0→1`), driven by outward radial perturbation from the compact healthy manifold (amplified by $\boldsymbol{\Sigma}_{\mathrm{reg}}^{-1}$ under Mahalanobis scoring), causing severe nuisance-trip storms (all 10 INT8 paths flag 100% of samples anomalous; Transformer TRT FP16 adds $+248$ false positives). The manuscript now explains that such a flip is a new false alarm only when the state is healthy: the other 84 of the 332 Transformer TRT FP16 flips correct faults that the reference had missed.
   - Crucially, recurrent conversion failures are **not** universally conservative: `LSTM TFLite FP32` splits nearly symmetrically ($16$ `0→1` vs. $13$ `1→0`), and `LSTM ONNX FP16` flips predominantly *anomalous$\to$healthy* ($23/34 = 67.6\%$ `1→0`, net $\Delta\mathrm{FN} = +2$ missed faults), posing a direct converter-protection hazard.
   - Across all **37 validated configurations**, discrepancies never exceed 9 samples and **zero validated configurations increase net missed faults ($\Delta\mathrm{FN} \le 0$ for all 37 paths)**.

---

### Reviewer 1 — Comment 4: Claims about Quantization-Aware Training and LSQ (Section 8, point 4 & Section 9.1)

> *4. Claims about Quantization-Aware Training (Section 8, point 4, p. 15). The discussion suggests that Quantization-Aware Training (QAT) with Learnable Step Size Quantization (LSQ) "could adaptively preserve the narrow metric separation around the decision threshold $\gamma$". This is an interesting direction, but the manuscript gives no measurements or references supporting this statement for one-class anomaly detectors. I suggest either supporting it with appropriate references or a small preliminary experiment, or rephrasing it more cautiously as a hypothesis or future work.*

**Response:**  
We appreciate this important methodological correction. We have revised **Section 8 (point 4, pp. 18–19)** and **Section 9.1 (item 1, p. 19)** and added verified references in `references.bib`:
- We now cite **Esser et al. (ICLR 2020)** [31] for *Learned Step Size Quantization (LSQ)* (also correcting the term from "Learnable" to "Learned") and **Nagel et al. (2021)** [30] alongside **Jacob et al. (2018)** [11] for QAT foundations.
- We explicitly state that while QAT/LSQ has demonstrated effectiveness in supervised classification benchmarks, its ability to preserve narrow metric separation around $\gamma$ in one-class anomaly detectors without compromising healthy-manifold compactness has **not** yet been empirically demonstrated and is formulated explicitly as an **open hypothesis for future work** on Ampere-class edge SoCs.

---

## Response to Reviewer 2

> **Reviewer 2:** *The paper is very extensive in the way different AI techniques over different platforms are evaluated. However I have the feeling that without a more in-depth description of the different autoencoder approaches (LSTM, Transformer, MLP, ...) it would be difficult to assess what would be the better approach. Which is the content of reference (3) which is not available yet. In any case it is a good description of how many different architectures can be used with different quantization methods. One small question, has the models been trained using quantized aware training? In any case thanks for your paper.*

We sincerely thank Reviewer 2 for the positive feedback on the breadth of our multi-architecture and multi-runtime evaluation, and for two very helpful points that allowed us to make the paper fully self-contained and unambiguous.

---

### Reviewer 2 — Comment 1: In-depth description and diagnostic comparison of the five autoencoder approaches (Section 3.2 & Table 1)

**Response:**  
To ensure the manuscript stands completely on its own—and having removed the previously cited unpublished companion manuscript from the bibliography—we have expanded **Section 3.2 (pp. 4–6)** and added **Table 1 (p. 5)** so that readers can evaluate *both* diagnostic effectiveness and embedded deployment cost directly within this manuscript:
- **Self-supervised framework overview (Section 3.2, p. 4):** We summarize the CARLA contrastive autoencoder structure (shared encoder backbone $f_{\boldsymbol{\theta}}$, training-only reconstruction decoder $h_{\boldsymbol{\psi}}$, and two-layer $L_2$-normalized projection head $g_{\boldsymbol{\phi}}$ trained via composite reconstruction + physics-informed two-logit InfoNCE loss using analytic small-signal transfer-ratio negatives; decoder discarded at deployment).
- **Exact architecture breakdown (Section 3.2 and Table 1, p. 5):** We detail the exact layer configurations, latent/projection dimensions ($d_{\mathrm{lat}}, d_{\mathrm{proj}}$), and exact deployed parameter counts for all five backbones: `Conv1D-AE` ($313{,}856$ params), `MLP-AE` ($173{,}952$ params), `Transformer-AE` ($313{,}280$ params), `LSTM-AE` (3 stacked unidirectional layers, $584{,}608$ params), and `GRU-AE` (2 stacked unidirectional layers with `reset_after=True`, $1{,}429{,}920$ params). *(Note: during this verification pass we also corrected an earlier wording slip in Section 3 that referred to the CARLA GRU/LSTM encoders as bidirectional, ensuring full consistency with our public code and checkpoints.)*
- **Baseline diagnostic performance comparison (Table 1, p. 5):** We now report unquantized FP32 test-set Accuracy, Precision, Recall, F1, ROC-AUC, and PR-AUC for all five models alongside their deployment footprints. This makes the architectural trade-off immediately transparent: coordinate-aware feedforward/convolutional encoders clearly outperform recurrent architectures (`Conv1D-AE`: F1 $0.8897$, PR-AUC $0.9570$; `MLP-AE`: F1 $0.8815$, ROC-AUC $0.9161$ with the fewest parameters; `Transformer-AE`: F1 $0.8808$) versus `LSTM-AE` (F1 $0.8442$) and `GRU-AE` (F1 $0.8218$), explaining why `MLP-AE` (TFLite FP32) and `Conv1D-AE` (TFLite FP16) dominate the overall accuracy--latency--energy Pareto frontier.

---

### Reviewer 2 — Comment 2: Were the models trained using Quantization-Aware Training (QAT)?

**Response:**  
**No.** All five encoder--projection models were trained in standard **FP32 precision without Quantization-Aware Training (QAT)**, and every reduced-precision deployment pathway evaluated in this study (FP16 and INT8 across TFLite, ONNX Runtime, TensorRT, and Keras GPU) applies **strict Post-Training Quantization (PTQ)** to the frozen FP32 checkpoints.

To make this completely unambiguous for readers, we have stated this explicitly in the **Abstract (p. 1)**, **Section 4.1 ("Model Conversion and Graph Lowering", p. 6)**, **Section 8 (point 4, pp. 18–19)**, and **Section 9 (p. 19)**, and framed QAT with Learned Step Size Quantization (LSQ) [11, 30, 31] strictly as a hypothesis for future work on Ampere-class edge SoCs.

---

We thank the Editor and both Reviewers once again for their insightful comments, which have significantly strengthened the clarity, completeness, and rigor of the manuscript. We hope that the revised manuscript is now fully satisfactory for publication in *The Journal of Supercomputing*.

Sincerely,  
**Ignacio Martin-Salinas, Jose A. Belloch, Adrián Amor-Martín, Pablo Zumel, and Cristina Fernandez**  
Department of Electronic Technology, Universidad Carlos III de Madrid
