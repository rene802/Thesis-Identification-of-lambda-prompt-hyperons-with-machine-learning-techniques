#--------------------------------------------------------------------------------------------------------------------------------------------------
# Here, the goal of this script is to apply a Pt dependent smearing procedure to the Monte Carlo test data in order to reduce the discrepancies
# between the experimental data and MC distributions of the DCAV0PV variable, the most important variable designed by
# SHAP (SHapley Additive exPlanations), which evaluates the contributions of the variables used by the BDT. This method performs the
# correction independently in each transverse momentum (Pt) bin, allowing the differences between the two datasets to be taken into account
# as a function of Pt. For each Pt interval, the mean and standard deviation of the experimental and MC distributions are calculated separately
# for prompt and non-prompt candidates. The corresponding mean shift (delta_mu) and additional Gaussian width (delta_sigma) are then determined.
# These corrections are applied to the DCAV0PV values of the corresponding prompt and non-prompt candidates in the MC test dataset by introducing
# an additional Gaussian smearing. The corrected values are constrained to be non-negative. Finally, the Pt-binned smearing parameters are stored
# in a report, and the resulting smeared test dataset is saved in a Parquet file for subsequent analysis.
#--------------------------------------------------------------------------------------------------------------------------------------------------

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from data_preparations import x_test, y_test
from bdt_regions_selection import load_bdt_regions
from config import model_dir


#====================
# PATHS
#====================
SMEAR_FILE = Path(model_dir) / "data_smeared_pt_bin.parquet.gzip"
REPORT_FILE = Path(model_dir) / "smearing_pt_bin_report.txt"

#====================
# PT BINS
#====================
fpt_bins = [(1.0, 1.5),(1.5, 2.0),(2.0, 2.5),(2.5, 3.0),(3.0, 3.5),(3.5, 4.0),]

#======================
# SMEARING PARAMETERS
#======================
def sm_params(data, mc):
    if len(data) == 0 or len(mc) == 0:
        return None
    mu_data = np.mean(data)
    sigma_data = np.std(data)
    mu_mc = np.mean(mc)
    sigma_mc = np.std(mc)
    delta_mu = mu_data - mu_mc
    delta_sigma = np.sqrt(max(sigma_data**2 - sigma_mc**2, 0.0))
    return {"mu_data": mu_data,"sigma_data": sigma_data,"mu_mc": mu_mc,"sigma_mc": sigma_mc,"delta_mu": delta_mu,"delta_sigma": delta_sigma,}

#========================================
# BUILD SMEARED DATAFRAME (PT-BINNED)
#========================================
def build_smeared_df():
    df = pd.DataFrame(x_test.copy())
    df["label"] = y_test
    rd_prompt, test_prompt, rd_nprompt, test_nprompt = load_bdt_regions()
    original_dtype = df["DcaV0PV"].dtype
    rng = np.random.default_rng(42)

    all_params_prompt = {}
    all_params_nonprompt = {}

    for pt_min, pt_max in fpt_bins:
        print(f"Processing pT bin [{pt_min}, {pt_max})")

#===========================       
# PROMPT BIN SELECTION
#===========================
        rd_prompt_bin = rd_prompt[(rd_prompt["Pt"] >= pt_min) & (rd_prompt["Pt"] < pt_max)]
        test_prompt_bin = test_prompt[(test_prompt["Pt"] >= pt_min) & (test_prompt["Pt"] < pt_max)]
        params_p = sm_params(rd_prompt_bin["DcaV0PV"].to_numpy(),test_prompt_bin["DcaV0PV"].to_numpy())
        all_params_prompt[(pt_min, pt_max)] = params_p

#===========================        
# NONPROMPT BIN SELECTION
#===========================
        rd_nprompt_bin = rd_nprompt[(rd_nprompt["Pt"] >= pt_min) & (rd_nprompt["Pt"] < pt_max)]
        test_nprompt_bin = test_nprompt[(test_nprompt["Pt"] >= pt_min) & (test_nprompt["Pt"] < pt_max)]

        params_np = sm_params(rd_nprompt_bin["DcaV0PV"].to_numpy(),test_nprompt_bin["DcaV0PV"].to_numpy())
        all_params_nonprompt[(pt_min, pt_max)] = params_np

#=============================        
# APPLY SMEARING TO PROMPT
#=============================
        if params_p is not None:
            mask_p = ((df["label"] == 1) & (df["Pt"] >= pt_min) & (df["Pt"] < pt_max))

            vals_p = df.loc[mask_p,"DcaV0PV"].to_numpy(dtype=np.float64)
            vals_p = (vals_p + params_p["delta_mu"] + rng.normal(loc=0.0,scale=params_p["delta_sigma"],size=len(vals_p)))
            vals_p = np.clip(vals_p, 0, None)
            vals_p = vals_p.astype(original_dtype)

            df.loc[mask_p, "DcaV0PV"] = vals_p

#==============================        
# APPLY SMEARING TO NONPROMPT
#==============================
        if params_np is not None:
            mask_np = ((df["label"] == 2) & (df["Pt"] >= pt_min) & (df["Pt"] < pt_max))

            vals_np = df.loc[mask_np,"DcaV0PV"].to_numpy(dtype=np.float64)
            vals_np = (vals_np + params_np["delta_mu"] + rng.normal(loc=0.0,scale=params_np["delta_sigma"],size=len(vals_np)))
            vals_np = np.clip(vals_np, 0, None)
            vals_np = vals_np.astype(original_dtype)

            df.loc[mask_np, "DcaV0PV"] = vals_np
    return df, all_params_prompt, all_params_nonprompt


#============
# REPORT
#============
def save_report(df_before, df_after, params_prompt, params_nonprompt):
    lines = []
    lines.append("=" * 100)
    lines.append("PT-BINNED SMEARING REPORT")
    lines.append("=" * 100)
    lines.append(f"Generated: {datetime.now()}")
    lines.append("")
    for pt_bin in fpt_bins:

        lines.append(f"PT BIN {pt_bin}")
        lines.append("-" * 100)

        for name, params_dict in [("PROMPT", params_prompt),("NONPROMPT", params_nonprompt)]:
            params = params_dict[pt_bin]
            lines.append(name)
            if params is None:
                lines.append("No entries.")
                lines.append("")
                continue
            for k, v in params.items():
                lines.append(f"{k:<15}: {v:.8f}")
            lines.append("")

    with open(REPORT_FILE, "w") as f:
        f.write("\n".join(lines))

    print(f"Report saved -> {REPORT_FILE}")

#==================
# RUN SMEARING
#==================
def run_smearing():
    df_before = pd.DataFrame(x_test.copy())
    df_before["label"] = y_test
    df_sm, params_p, params_np = build_smeared_df()
    df_sm.to_parquet(SMEAR_FILE)
    print(f"\nSaved -> {SMEAR_FILE}")
    save_report(df_before,df_sm,params_p,params_np)
    return df_sm

#==================
# SAFE LOADER
#==================
def load_df_test_sm():
    if SMEAR_FILE.exists():
        return pd.read_parquet(SMEAR_FILE)
    return run_smearing()

  # CLI
if __name__ == "__main__":
    run_smearing()
