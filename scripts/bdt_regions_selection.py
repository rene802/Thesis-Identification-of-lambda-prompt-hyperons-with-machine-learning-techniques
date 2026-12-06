#-----------------------------------------------------------------------------------------------------------------------------------
# This script loads and selects BDT-enriched regions from the experimental data and MC test dataset using the predictions
# provided by the trained classifier. First, the Parquet files containing the experimental data and MC test data are loaded.
# The BDT output probabilities are then used to define two selection regions: a prompt-enriched region, obtained by
# selecting candidates with a prompt probability above the defined threshold (model_output_1 > 0.6), and a non-prompt
# enriched region, obtained by selecting candidates with a prompt probability below the defined threshold (model_output_1 < 0.1).
# For the MC test dataset, the original class labels are also used to select the corresponding
# prompt and non-prompt candidates. Finally, the four selected samples (experimental prompt-enriched, MC prompt, experimental
# non-prompt-enriched, and MC non-prompt) are returned for subsequent data-MC comparisons and smearing procedures.
#-----------------------------------------------------------------------------------------------------------------------------------

import pandas as pd
from pathlib import Path
from config import *

REAL_FILE = Path(model_dir) / "data.parquet.gzip"
TEST_FILE = Path(model_dir) / "test.parquet.gzip"

def load_bdt_regions():
    print("\nLoading only BDT regions...\n")

    rd_df = pd.read_parquet(REAL_FILE)
    test_df = pd.read_parquet(TEST_FILE)

    # BDT regions 
    rd_prompt = rd_df[rd_df["model_output_1"] > bdt_cut_p].copy()
    test_prompt = test_df[(test_df["label"] == 1) & (test_df["model_output_1"] > bdt_cut_p)].copy()
    rd_nprompt = rd_df[rd_df["model_output_1"] < 0.1].copy()
    test_nprompt = test_df[(test_df["label"] == 2) & (test_df["model_output_1"] < bdt_cut_np)].copy()

    print("Prompt region loaded:")
    print("Real :", len(rd_prompt))
    print("MC   :", len(test_prompt))

    print("\nNonprompt region loaded:")
    print("Real :", len(rd_nprompt))
    print("MC   :", len(test_nprompt))

    return rd_prompt, test_prompt, rd_nprompt, test_nprompt
