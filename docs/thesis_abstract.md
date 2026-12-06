
The identification of Λ hyperons in high-energy particle collisions contributes
to the investigation of strange-hadron production and of the properties of
strongly interacting matter. In this thesis, machine learning techniques are
investigated for the identification of Λ hyperons in proton-proton collisions
recorded by the ALICE experiment at the CERN LHC at √s = 13.6 TeV.
The analysis focuses on the separation of reconstructed candidates into
prompt, non-prompt and background candidates. The prompt Λ hyperons
are produced at the primary collision vertex, while non-prompt Λ hyperons
originate from secondary vertices.
A multiclass boosted decision tree (BDT) based on the XGBoost algorithm
is trained using the sub-samples of Monte Carlo simulated data for the prompt
and non-prompt Λ production, and a sub-sample of experimental data for the
background. These sub-samples have been prepared and selected according to
specific topological variables related to the reconstructed Λ decay for prompt
and non-prompt samples, and the invariant mass sideband for the background
sample. The classifier is optimized to distinguish the three candidates and
is subsequently applied to an independent experimental data sample. The
composition of the experimental sample is determined using template fits
of the BDT score, with Monte Carlo templates describing the prompt, non-
prompt, and background contributions. To improve the agreement between
simulation and experimental data, a smearing procedure is applied to the
distribution of the reconstructed variable that represents the distance of the
closest approach between the primary vertex and the decay position of the
candidate Λ (DCAV0
,PV). This quantity turned out to be one of the most
effective variables used by the classifier. The corrected templates show a
substantially improved agreement with the experimental data.
Moreover, a set of physical observable is extracted from the data to
validate the analysis procedure. First, a threshold is applied to the output
score of the model SBDT, corresponding to the probability that the candidate
belongs to a certain class, to select predominantly prompt Λ candidates. The
corresponding number of signal candidates is extracted from invariant-mass
fits and studied as a function of transverse momentum, pT, and proper decay
length, ct. The extracted raw yields are corrected for the reconstruction
efficiency and normalized to the number of analyzed events. Finally, the
correctedctdistributionisfittedwithanexponentialfunctiontodeterminethe
meanproperdecaylengthoftheΛ. Theobtainedvalueiscτ = 7.68±0.029 cm,
corresponding to a lifetime of τ = (2.562 ±0.010) ×10−10 s. This result is
of the same order of magnitude of the known Λ lifetime, providing an initial
validation of the developed analysis strategy.
