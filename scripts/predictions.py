#---------------------------------------------------------------------------------------------------------------------
# The main goal of this script is to apply the previously trained Machine Learning model to two different datasets,
# experimental data (data_fit) and Monte Carlo test data (x_test). The trained model is loaded from the saved model
# handler (model.pkl) and used to predict the class probabilities for each candidate, distinguishing between
# prompt, non-prompt and background classes. For the experimental data, the prediction are stored in parquet file
# for further analysis and signal extraction. For the test data, the original MC labels are preserved alongside
# the model predictions, allowing a comparison between the predicted and true classes to evaluate the model's
# classification performance. Both datasets are processed  separately, and their predictions are saved in
# parquet file for subsequent analyses.
#---------------------------------------------------------------------------------------------------------------------

from hipe4ml.model_handler import ModelHandler
from hipe4ml.tree_handler import TreeHandler
import os
import numpy as np
import pandas as pd
from train_test_fit_data import data_fit, x_train, y_train, x_test, y_test
from config import model_dir, plot_dir, root_dir, plot_dir, predictions_dir

#============================================
# LOADING THE TRAINED MODEL
#============================================
model_hdl = ModelHandler()
model_hdl.load_model_handler(os.path.join(model_dir, "model.pkl"))

#============================================
# CREATION OF PARQUET FILE FOR REAL DATA
#============================================
real_parquet_file = os.path.join(predictions_dir,"data_parquet.gzip")

 # Check if the parquet file already exists, if not create it
if not os.path.exists(real_parquet_file):
    print("\nCreating parquet file...\n")
    handler = data_fit
    handler.apply_model_handler(model_hdl, output_margin=False)
    handler.write_df_to_parquet_files(os.path.join(predictions_dir, "data"))
    print("\nParquet created.\n")

#===========================================
# CREATION OF PARQUET FILE FOR TEST DATA
#===========================================
test_parquet_file = os.path.join(predictions_dir,"test_parquet.gzip")
if not os.path.exists(test_parquet_file):
    print("\nCreating test parquet file...\n")
    df_test = pd.DataFrame(x_test.copy())
    df_test["label"] = y_test
    df_test = df_test.copy()
    test_hdl = TreeHandler()
    test_hdl.set_data_frame(df_test)
    test_hdl.apply_model_handler(model_hdl, output_margin=False)
    test_hdl.write_df_to_parquet_files(os.path.join(predictions_dir, "test"))
    print("\nTest parquet created.\n")
else:
    print("\nLoading test parquet...\n")
    df_test = pd.read_parquet(test_parquet_file)
