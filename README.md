# IDENTIFICATION OF LAMBDA PROMPT HYPERONS WITH MACHINE LEARNING TECHNIQUES

► Overview

This project presents a Machine Learning approach for the identification and classification of Lambda (Λ) hyperons in proton-proton collisions using data from the ALICE experiment at CERN. The study focuses on the development of a Boosted Decision Tree (BDT) classifier based on the XGBoost algorithm to distinguish three categories of reconstructed Lambda candidates:
* Prompt: Lambda hyperons produced directly in the primary collision or through strong and electromagnetic decays.
* Non-Prompt: Lambda hyperons originating from weak decays of heavier strange particles, such as Xi and Omega baryons.
* Background: Reconstructed candidates that are not matched to a true Monte Carlo Lambda particle.

► Scientific Context

The analysis uses proton-proton collision data at a centre-of-mass energy of √s = 13.6 TeV, collected by the ALICE experiment at the Large Hadron Collider (LHC). The main objective is to improve the identification of Lambda hyperons using multivariate Machine Learning techniques.

► Methodology

The analysis consists of several stages:
1. Data preparation and candidate selection.
2. Exploratory analysis of input variables.
3. Training of an XGBoost classifier.
4. Hyperparameter optimization using Optuna.
5. Model evaluation using ROC curves and AUC metrics.
6. Model interpretation using SHAP values.
7. Application of the trained model to experimental data.
8. Data-Monte Carlo comparison and smearing studies.
9. Signal extraction and lifetime analysis.

► Machine Learning Model

The classification task is performed using an XGBoost Boosted Decision Tree, the model is trained to distinguish three classes:
* Background
* Prompt
* Non-Prompt

► The input features include:

* DcaPosPV    (Distance of closest approach positive from the primary vertex)
* DcaNegPV    (Distance of closest approach negative from the primary vertex)
* DcaV0Tracks (Distance of closest approach from the secondary vertex V0 and the two tracks)
* CosPA       (Cosine of pointing angle : angle between the transverse momentum and de decay line of lambda)
* DcaV0PV     (Distance of closest approach from the secondary vertex V0 and the primary vertex)
* NB : These input features are useful to describe the decay topology of the prompt and non-prompt lambda hyperons. Their structure images are included in the results/directory.

► Hyperparameter optimization is performed using Optuna, model performance is evaluated using:

* ROC curves
* Area Under the Curve (AUC)
* Confusion matrix
* SHAP feature importance

► Results

The model achieves promising classification performance, with a multi-class ROC-AUC score obtained during the optimization and evaluation process, the analysis also investigates the application of the classifier to experimental data and its impact on signal extraction and lifetime measurements. Selected figures and numerical results are available in the results/directory.

► Software and Libraries

The project uses the following tools and libraries:
* Python
* ROOT
* XGBoost
* hipe4ml
* Optuna
* SHAP
* NumPy
* Pandas
* Matplotlib
* Scikit-learn

► Data Availability

The experimental and Monte Carlo datasets used in this analysis are not included in this repository.
Access to the data is subject to the relevant ALICE collaboration policies and permissions.

► Author

Master’s thesis project in Physics of Complex Systems.
University of Turin
Department of Physics
Academic Year 2025–2026

► Acknowledgements

This work was carried out in the context of the ALICE experiment at CERN.
