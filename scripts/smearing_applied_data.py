#-------------------------------------------------------------------------------------------------------------------------------------------------------
# This script applies the previously trained XGBoost model to the MC test dataset after performing the Pt dependent smearing
# procedure. First, the trained model is loaded from the saved model file (model.pkl). The Pt smeared MC test dataset is then
# retrieved from the corresponding parquet file, and the original MC class labels are restored. A TreeHandler is created from
# the smeared dataset, and the trained model is applied to obtain the class probabilities for each candidate, distinguishing
# between background, prompt, and non-prompt classes. Finally, the resulting dataset, containing the smeared input variables
# original MC labels, and updated model predictions, is saved in parquet format.
#-------------------------------------------------------------------------------------------------------------------------------------------------------

from hipe4ml.model_handler import ModelHandler
from hipe4ml.tree_handler import TreeHandler
from pathlib import Path
from data_preparations import y_test
from config import model_dir
from smearing_procedure_pt import load_df_test_sm


MODEL_DIR = Path(model_dir)
MODEL_PATH = MODEL_DIR / "model.pkl"

def load_model():
    model_hdl = ModelHandler()
    model_hdl.load_model_handler(MODEL_PATH)
    return model_hdl


def apply_model():
    model_hdl = load_model()
    df_test_sm = load_df_test_sm()
    df_test_sm["label"] = y_test

    test_hdl = TreeHandler()
    test_hdl.set_data_frame(df_test_sm)
    test_hdl.apply_model_handler(model_hdl,output_margin=False)
    test_hdl.write_df_to_parquet_files(MODEL_DIR / "data_applied_sm_pt")
    print("\nModel applied on smeared dataset")
    
    return test_hdl.get_data_frame()
if __name__ == "__main__":
    df = apply_model()
    print(df.head())
