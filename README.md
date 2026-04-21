
# 🛡️ Project Documentation: Credit Card Fraud Detection
**Architectural Framework:** LightGBM + SMOTE + SHAP Explainability
**Deployment Status:** Production-Ready via Streamlit

## 1. Executive Summary
This project delivers a high-precision solution for detecting fraudulent transactions within a dataset of **284,807 transactions**. By addressing an extreme class imbalance (0.172% fraud) through **SMOTE** and deploying an optimized **LightGBM** classifier, the system maximizes the detection of rare fraud events. The integration of **SHAP** ensures that every prediction is explainable, meeting the transparency requirements of the financial industry.

---

## 2. Phase I: Research & Deep Data Exploration (EDA)
*This phase focused on uncovering the hidden statistical signatures of fraud through rigorous investigative analysis.*

### 2.1. Temporal Dynamics Analysis
* **The Analysis:** The raw `Time` data was a linear sequence of seconds. We performed a **Modular Arithmetic Transformation** to map these seconds into a cyclic 24-hour window ($0-23$ hours).
* **Key Finding:** We conducted a **Comparative Frequency Analysis** between classes. Legitimate transactions peaked during daylight hours and plummeted at night, while fraudulent transactions remained relatively constant or increased during late-night "low-traffic" periods.
* **Engineering Impact:** This research confirmed that `Hour` is a high-variance feature that helps the model distinguish between a "normal" midnight purchase and a suspicious one.


### 2.2. Dimensionality & Feature Signal Research
* **The Analysis:** Using **Kernel Density Estimation (KDE) Plots**, we audited the distribution of $V1$ through $V28$ (PCA components). 
* **Key Finding:** Most features showed nearly identical distributions for both classes (meaning they offer little "predictive power"). However, features **V14, V17, and V12** showed dramatic "Separation Peaks." 
* **Engineering Impact:** We prioritized these features for model training and included them as the primary inputs in the Streamlit "Verify" tool, as they contain the strongest fraud signals.


### 2.3. Statistical Profiling & Outlier Strategy
* **The Analysis:** We used **Univariate Boxplot Analysis** to examine the `Amount` feature. We observed extreme right-skewness, where most transactions were small, but a few "outliers" were massive.
* **Key Finding:** Standard normalization would cause these outliers to "squash" the rest of the data, losing valuable information.
* **Engineering Impact:** We implemented **Robust Scaling** (using Interquartile Range) to ensure the model maintains sensitivity to typical transaction sizes while still recognizing the threat level of large, unusual amounts.

---

## 3. Phase II: Optimized Model Development
*Applying advanced machine learning techniques to solve the data imbalance and performance bottlenecks.*

### 3.1. Imbalance Resolution (SMOTE)
* **The Problem:** The "Accuracy Paradox"—a model can be 99.8% accurate by simply ignoring all fraud.
* **The Solution:** We applied **SMOTE (Synthetic Minority Over-sampling Technique)**.
* **The Process:** SMOTE generates synthetic fraud examples by creating "neighborhoods" around existing fraud points. This expanded our training set from a few hundred fraud cases to a balanced dataset where the model could clearly define the "boundaries" of criminal behavior.


### 3.2. Champion Model Selection: LightGBM
* **The Logic:** After testing XGBoost and CatBoost, **LightGBM** was chosen for its **GOSS (Gradient-based One-Side Sampling)** and **Leaf-wise tree growth**.
* **Performance Impact:** It converged faster and was more memory-efficient when handling the 280,000+ records. By growing leaves vertically, it captured deep, non-linear interactions within the PCA features that traditional models might miss.

---

## 4. Phase III: Governance & Explainable AI (XAI)
*Moving from "Black Box" predictions to a "Glass Box" system that provides human-readable reasons.*

### 4.1. SHAP (SHapley Additive exPlanations)
* **The Analysis:** We integrated **SHAP** to calculate the "marginal contribution" of each feature to every specific fraud probability score.
* **Operational Value:** If the system flags a transaction, it doesn't just say "Fraud." It provides a breakdown: *"This was flagged because V14 deviated by 3 standard units and the Amount was in the top 5th percentile."*


### 4.2. Precision-Recall Calibration
* **The Analysis:** We plotted the **Precision-Recall Curve** and the **F1-Score** across different thresholds.
* **The Decision:** We lowered the decision threshold to **0.2**. In financial fraud, the "Cost of a Miss" (letting fraud pass) is much higher than the "Cost of a False Alarm" (calling a customer to verify). This calibration maximized our **Recall** score.

---

## 5. Phase IV: Application Architecture & Deployment
*The technical stack used to transform the research into a user-facing tool.*

### 5.1. The Technical Stack
* **Language:** Python 3.12 (Optimized for speed).
* **Package Manager:** `uv` (For ultra-fast, isolated environment management).
* **Persistence:** `joblib` (Efficiently storing the trained LightGBM model).
* **UI Framework:** Streamlit (For the "Guardian AI" dashboard).

### 5.2. Frontend Functionality
* **Dashboard:** Visualizes transaction volatility and system-wide detection rates.
* **Single Check:** Allows manual input of $V$ features for instant fraud probability.
* **Batch Analysis:** Enables uploading CSV files for rapid automated screening of bulk data.

## 6. Conclusion
The **Credit Card Fraud Detection** system represents a complete transition from raw data exploration to a deployable AI product. By combining the temporal insights from the research phase with advanced synthetic over-sampling and explainable AI, we have created a tool that is not only mathematically accurate but also operationally useful for fraud investigators.
Conclusion on our above experiments and analysis...
We investigated the data, checking for data unbalancing, visualizing the features and understanding the relationship between different features. The dataset was split into train, validation, and test sets. For the first three models, we only used train and test splits.

 RandomForestClassifier achieved a Test AUC of 0.85.  AdaBoostClassifier followed with a lower Test AUC of 0.83. CatBoostClassifier improved slightly, reaching Test AUC of 0.86 after 500 iterations.  XGBoost excelled, with a Validation AUC of 0.984 and Test AUC of 0.974.  LightGBM showed strong validation (~0.974), but slightly weaker test scores (0.946) and 0.93 with cross-validation.

Overall, XGBoost delivered the best performance, while LightGBM was a close runner-up. Random Forest, AdaBoost, and CatBoost provided useful baselines but underperformed compared to gradient boosting methods.

I am using LightGBM as a final model
Here is the breakdown of why I choose LightGBM as the "heart" of my project:
1. Speed and Memory EfficiencyXGBoost is powerful, but LightGBM is designed to be faster and use less memory.XGBoost traditionally grows trees level-wise (horizontally).LightGBM grows trees leaf-wise (vertically). It chooses the leaf that will reduce the most loss, which leads to much faster convergence.For a dataset with nearly 300,000 rows, LightGBM will train in seconds, whereas XGBoost might take minutes.
2. Built-in Handling of ImbalanceWhile we are using SMOTE to balance the data, LightGBM has a very robust parameter called is_unbalance=True or scale_pos_weight. It is exceptionally good at "focusing" on the minority class (Fraud) without losing performance on the majority class. In my experience, LightGBM’s implementation of these weights is slightly more stable when combined with PCA features ($V1$–$V28$).
3. Handling Large DatasetsLightGBM uses a technique called GOSS (Gradient-based One-Side Sampling). Instead of looking at every single data point to calculate the gradient, it keeps the points with large gradients (the ones the model is "struggling" with) and takes a random sample of the points with small gradients. This makes it ideal for the high-volume transaction data you have.4. Better Compatibility with SHAPSince you want a "dashing" frontend with explanations, LightGBM’s tree structure is highly optimized for the SHAP TreeExplainer. It calculates the SHapley values significantly faster than the XGBoost version, which means your Streamlit app won't "hang" when a user clicks "Analyze Transaction."