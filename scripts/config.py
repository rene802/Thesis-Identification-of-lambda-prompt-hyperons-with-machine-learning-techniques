#----------------------------------------------------------------------------------------------------
# This script contains the main parameter configurations and settings used throughout the analysis.
# It defines the directory structure, transverse momentum (Pt) and proper decay length (Ct) bins,
# histogram settings, collision parameters, event selection criteria, and BDT output regions.
# These configurations are imported and reused by the different scripts involved in the analysis. 
#----------------------------------------------------------------------------------------------------

import os
import pickle
from hipe4ml.model_handler import ModelHandler

#=====================================
# PARAMETERS CONFIGURATIONS
#=====================================

 # Directory structure for results
base_dir = "content"
model_dir = os.path.join(base_dir, "model")
plot_dir = os.path.join(base_dir, "plots")
root_dir = os.path.join(base_dir, "root_files")
data_dir = os.path.join(base_dir, "data_files")
predictions_dir = os.path.join(base_dir, "predictions_files")

for d in [model_dir, plot_dir, root_dir]:
    os.makedirs(d, exist_ok=True)

 # Pt bins of transverse momentum
pt_bins = [(1.0, 1.5),(1.5, 2.0),(2.0, 2.5),(2.5, 3.0),(3.0, 3.5),(3.5, 4.0)]

 # Ct bins of lambda lifetime
ct_bins = [(5,6),(6,7),(7,8),(8,9),(9,10),(10,11),(11,12),(12,13),(13,14),(14,15)]

 # Histograms configurations
Nbins = 200
bdt_range = (0.0, 1.0)
mass_range = (1.095, 1.135)

 # Collisions parameters
Nev = 1586017100 # 1, number of collision
br = 0.641 # 1, branch ratio

#============================================================
# DEFINE PROMPT, NON-PROMPT, BACKGROUND, AND FIT SAMPLES
#============================================================
ct_cut = "Ct > 1 and Ct < 30" # Lifetime distance interval
pt_cut = "Pt > 1 and Pt < 4"  # transverse momentum interval
prompt_selection = ("IsReco == 1 and Radius > 3 and CosPA > 0.97 and abs(PDGCode) == 3122 and abs(PDGCodeMother) != 3312 and abs(PDGCodeMother) != 3322 and abs(PDGCodeMother) != 3334")
nonprompt_selection = ("IsReco == 1 and Radius > 3 and CosPA > 0.97 and abs(PDGCode) == 3122 and (abs(PDGCodeMother) == 3312 or abs(PDGCodeMother) == 3322 or abs(PDGCodeMother) == 3334)")
background_selection = ("(Mass < 1.095 or Mass > 1.135) and Radius > 3 and CosPA > 0.97")
fit_selection = ("Mass > 1.095 or Mass < 1.135")

 # Boosted Decision Tree output regions limites
bdt_cut_p = 0.6 # lambda Λ prompt region limite
bdt_cut_np = 0.1 # lambda Λ non-prompt region limite
