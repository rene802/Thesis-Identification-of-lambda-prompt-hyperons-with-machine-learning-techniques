#-------------------------------------------------------------------------------------------------------------------------------------------------------
# The main goal of this script is to load, preprocess, and prepare the experimental and Monte Carlo datasets for the Machine Learning analysis.
# First, the MC and experimental data are loaded from ROOT files using TreeHandler. The prefix “f” is then removed from the variable names
# to ensure consistency throughout the analysis. The datasets are subsequently divided into four samples: Prompt, Non-Prompt, Background,
# and data_fit, according to the corresponding selection criteria defined in the configuration file. The transverse momentum (Pt) and proper
# decay length (Ct) selections are then applied to all four samples. The three MC-based training classes (Background, Prompt, and Non-Prompt)
# are combined and randomly split into training and test datasets using a 50% test fraction. Finally, the training and test datasets are saved
# in a pickle file, while the independent experimental data-fitting sample is saved separately for subsequent model application and signal extraction.
#-------------------------------------------------------------------------------------------------------------------------------------------------------


import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from hipe4ml.tree_handler import TreeHandler
from hipe4ml.analysis_utils import train_test_generator
from config import *

#============================================================
# FUNCTION: REMOVE "f" PREFIX FROM ALL VARIABLES
#============================================================
def remove_f_prefix(df):
    df = df.copy()
    df.columns = [col[1:] if isinstance(col, str) and col.startswith("f") else col for col in df.columns]
    return df

#============================================================
# LOAD DATA (Experimental and Monte Carlo data)
#============================================================
MC_Data = TreeHandler('AO2D_687783_MC_merged.root','DF_2364001568637363/O2mclambdatableml') # Simulated Monte carlo data 
Real_Data = TreeHandler('AO2D_696965_6969909_merged.root','DF_2397126245708832/O2lambdatableml') # Experimental data

print("\n================ DATASET SIZE ================")
print(f"MC data   : {len(MC_Data)}")
print(f"Real data : {len(Real_Data)}")
print("===============================================\n")
print()
df_mc = MC_Data.get_data_frame()
print("MC :", df_mc.shape)
print()
df_real = Real_Data.get_data_frame()
print("Real :", df_real.shape)
print()

#============================================================
# REMOVE "f" FROM ALL COLUMN NAMES
#============================================================
print("Renaming variables...")
# Get DataFrames from TreeHandlers
df_mc = MC_Data.get_data_frame()
df_real = Real_Data.get_data_frame()
print()

# Remove the "f" prefix
df_mc = remove_f_prefix(df_mc)
df_real = remove_f_prefix(df_real)
print("\nExample of variables after conversion:")
print(df_mc.columns.tolist())
print()

#============================================================
# REBUILD TREEHANDLERS WITH RENAMED VARIABLES
#============================================================
MC_Data = TreeHandler()
MC_Data.set_data_frame(df_mc)

Real_Data = TreeHandler()
Real_Data.set_data_frame(df_real)
print("\nVariables now used by the analysis:")
print(MC_Data.get_data_frame().columns.tolist())
print()

# ============================================================
# CREATE TRAINING CLASSES
# ============================================================
Prompt = MC_Data.get_subset(prompt_selection)
Non_Prompt = MC_Data.get_subset(nonprompt_selection)
Background = Real_Data.get_subset(background_selection)
data_fit = Real_Data.get_subset(fit_selection)


print("size of prompt before pt and ct cuts")
r1 = len(Prompt)
print(f"prompt_before : {r1}\n")
print()

# Apply Pt selection
Prompt = Prompt.get_subset(pt_cut)
Non_Prompt = Non_Prompt.get_subset(pt_cut)
Background = Background.get_subset(pt_cut)
data_fit = data_fit.get_subset(pt_cut)

# Apply Ct selection
Prompt = Prompt.get_subset(ct_cut)
Non_Prompt = Non_Prompt.get_subset(ct_cut)
Background = Background.get_subset(ct_cut)
data_fit = data_fit.get_subset(ct_cut)
print("============= TRAINING SAMPLES ===============")
print(f"Prompt     : {len(Prompt)}")
print(f"Non-Prompt : {len(Non_Prompt)}")
print(f"Background : {len(Background)}")
print(f"data-fitting : {len(data_fit)}")
print("===============================================\n")
print()

train_test_data = train_test_generator([Background, Prompt, Non_Prompt],[0, 1, 2],test_size=0.5,random_state=42)
x_train, y_train, x_test, y_test = train_test_data

#============================================================
# CHECK FINAL TRAINING VARIABLES
#============================================================
print("\n=========== FINAL TRAINING VARIABLES ===========")
print("x_train:")
print(x_train.columns.tolist())
print("\nx_test:")
print(x_test.columns.tolist())
print("=================================================\n")

# Save the data for training and testing
output_file = os.path.join(model_dir, "train_test_data.pkl")
pickle.dump(train_test_data, open(output_file, "wb"))
print()

# Save independent fitting sample
with open(os.path.join(model_dir, "data_fit.pkl"), "wb") as f:
    pickle.dump(data_fit, f)
