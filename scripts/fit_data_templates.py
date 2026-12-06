#-------------------------------------------------------------------------------------------------------------------
# In this script, after getting the trained model from XGBoost and applied it to unseen experimental data, the main
# purpose here is to produce a fit model between the experimental data and Monte Carlo (MC) data with prompt,
# non-prompt, and background templates, using ROOTFIT. I also produce a pull distribution graph to evaluate
# the discrepancies regions in function of Boosted decision Tree score (BDT) on the x-axis.
#-------------------------------------------------------------------------------------------------------------------

import pandas as pd
import ROOT
import numpy as np
import os
from config import *

 # Configuration path
data_parquet = os.path.join(predictions_dir,"data.parquet.gzip")
test_parquet = os.path.join(predictions_dir,"test.parquet.gzip")
output_root = os.path.join(root_dir,"fit_bdt_prompt_pull.root")

#==============================================================
# FUNCTION FOR DISPLAYING LEGEND INFORMATIONS 
#==============================================================
def add_thesis_text(canvas):
    latex = ROOT.TLatex()
    latex.SetNDC()
    latex.SetTextSize(0.040)
    latex.DrawLatex(0.18, 0.80, "pp #sqrt{s} = 13.6 TeV")
    latex.DrawLatex(0.18, 0.74, "#it{This Thesis}")
    latex.DrawLatex(0.18, 0.68, "1 < #it{p}_{T} < 4 GeV/#it{c}")
    latex.DrawLatex(0.18, 0.62, "1 < #it{ct} < 30 cm")

    canvas.Modified()
    canvas.Update()

#============================================================
# FUNCTION TO CONSTRUCT HISTOGRAMS
#============================================================
def ndarray2th1(arr, name, nbins, xmin, xmax):
    if xmin == xmax:
        xmax += 1e-6
    hist = ROOT.TH1F(name, name, nbins, xmin, xmax)
    hist.Sumw2()
    hist.SetDirectory(0)
    for x in np.asarray(arr).flatten():
        if np.isfinite(x) and xmin <= x <= xmax:
            hist.Fill(float(x))
    return hist

#=========================================================
# FUNCTION TO NORMALIZE HISTOGRAMS
#=========================================================
def normalize(h):
    n = h.Integral()
    if n > 0:
        h.Scale(1.0 / n)
    for i in range(1, h.GetNbinsX() + 1):
        if h.GetBinContent(i) == 0:
            h.SetBinContent(i, 1e-6)

#=========================================================
# CHI-SQUARED FUNCTION
#=========================================================
def compute_chi2_th1(h_data, h_model, npar):
    chi2 = 0.0
    nused = 0
    for i in range(1, h_data.GetNbinsX()+1):
        obs = h_data.GetBinContent(i)
        exp = h_model.GetBinContent(i)
        err = h_data.GetBinError(i)
        if err <= 0:
            if obs > 0:
                err = np.sqrt(obs)
            else:
                continue
        chi2 += ((obs-exp)/err)**2
        nused += 1
    ndf = max(nused-npar,1)
    return chi2, ndf, chi2/ndf                       

  # Read parquet file for experimental data in pandas dataframe
df_parquet = pd.read_parquet(data_parquet)
print("################ PARQUET CHECK ##################### ")
print(f"Entries in parquet BEFORE cuts : {len(df_parquet)}")
rd_df = df_parquet.copy()

  # Read parquet file for test data in pandas dataframe
df_test = pd.read_parquet(test_parquet)
df_test = df_test.copy()

#==========================================================
# EXTRACT BDT OUTPUT FOR PROMPT CANDIDATES
#==========================================================
x_rd_bdt = rd_df["model_output_1"].to_numpy()

print("################ FIT SAMPLE ##################")
print(f"Entries used for fit : {len(x_rd_bdt)}")
print("############################################\n")

y_pred_test_prompt_out = (df_test[df_test["label"] == 1]["model_output_1"].to_numpy())
y_pred_test_nprompt_out = (df_test[df_test["label"] == 2]["model_output_1"].to_numpy())
y_pred_test_bkg_out = (df_test[df_test["label"] == 0]["model_output_1"].to_numpy())

  # Creation of the variables to fit
bdt_out = ROOT.RooRealVar("bdt_output", "BDT output", 0, 1)
bdt_out.setBins(Nbins)
print("Prompt entries :", len(y_pred_test_prompt_out))
print("Non prompt entries :", len(y_pred_test_nprompt_out))
print("Background entries :", len(y_pred_test_bkg_out))

  # Conditions to get prompt, non-prompt and background templates
if len(y_pred_test_prompt_out) == 0:
    raise ValueError("Prompt template empty")
if len(y_pred_test_nprompt_out) == 0:
    raise ValueError("Non-prompt template empty")
if len(y_pred_test_bkg_out) == 0:
    raise ValueError("Background template empty")

#=====================================================
# CREATION OF ROOT HISTOGRAMS
#=====================================================
h_rd = ndarray2th1(x_rd_bdt, "h_rd", Nbins, 0, 1)
h_prompt = ndarray2th1(y_pred_test_prompt_out, "h_prompt", Nbins, 0, 1)
h_nprompt = ndarray2th1(y_pred_test_nprompt_out, "h_nprompt", Nbins, 0, 1)
h_bkg = ndarray2th1(y_pred_test_bkg_out, "h_bkg", Nbins, 0, 1)

  # Set templates colors
h_rd.SetLineColor(ROOT.kBlack)
h_rd.SetLineWidth(2)
h_prompt.SetLineColor(ROOT.kRed)
h_prompt.SetLineWidth(2)
h_nprompt.SetLineColor(ROOT.kGreen + 2)
h_nprompt.SetLineWidth(2)
h_bkg.SetLineColor(ROOT.kBlue + 2)
h_bkg.SetLineWidth(2)

  # Axis titles
h_rd.GetXaxis().SetTitle("BDT prompt score")
h_rd.GetYaxis().SetTitle("Entries")
h_prompt.GetXaxis().SetTitle("BDT prompt score")
h_prompt.GetYaxis().SetTitle("Normalized entries")
h_nprompt.GetXaxis().SetTitle("BDT prompt score")
h_nprompt.GetYaxis().SetTitle("Normalized entries")
h_bkg.GetXaxis().SetTitle("BDT prompt score")
h_bkg.GetYaxis().SetTitle("Normalized entries")

  # Normalization of histograms
for h in [h_prompt, h_nprompt, h_bkg]:
    normalize(h)

#=====================================================================
# CREATION OF THE RooDataHist FOR REAL DATA AND TEMPLATES
#=====================================================================
bdt_rd = ROOT.RooDataHist("real_data", "real_data", ROOT.RooArgList(bdt_out), h_rd)
dh_prompt = ROOT.RooDataHist("dh_prompt", "dh_prompt", ROOT.RooArgList(bdt_out), h_prompt)
dh_nprompt = ROOT.RooDataHist("dh_nprompt", "dh_nprompt", ROOT.RooArgList(bdt_out), h_nprompt)
dh_bkg = ROOT.RooDataHist("dh_bkg", "dh_bkg", ROOT.RooArgList(bdt_out), h_bkg)

#==========================================================================
# CREATION OF THE PDFs FOR THE PROMPT, NON-PROMPT AND BACKGROUND TEMPLATES
#==========================================================================
pdf_prompt = ROOT.RooHistPdf("pdf_prompt", "pdf_prompt", ROOT.RooArgSet(bdt_out), dh_prompt)
pdf_nprompt = ROOT.RooHistPdf("pdf_nprompt", "pdf_nprompt", ROOT.RooArgSet(bdt_out), dh_nprompt)
pdf_bkg = ROOT.RooHistPdf("pdf_bkg", "pdf_bkg", ROOT.RooArgSet(bdt_out), dh_bkg)

#=======================================
# FITTING OF THE MODEL TO THE DATA
#=======================================
n_tot = len(x_rd_bdt)
n_prompt = ROOT.RooRealVar("n_prompt", "n_prompt", 0.7 * n_tot, 0, n_tot)
n_nprompt = ROOT.RooRealVar("n_nprompt", "n_nprompt", 0.3 * n_tot, 0, n_tot)
n_bkg = ROOT.RooRealVar("n_bkg", "n_bkg", 0.1 * n_tot, 0, n_tot)

model = ROOT.RooAddPdf("model", "", ROOT.RooArgList(pdf_prompt, pdf_nprompt, pdf_bkg), ROOT.RooArgList(n_prompt, n_nprompt, n_bkg))
fit_result = model.fitTo(bdt_rd, ROOT.RooFit.Extended(True), ROOT.RooFit.Save(True))
fit_result.Print()

  # Main frame for plotting
frame = bdt_out.frame(ROOT.RooFit.Title("BDT output fit"))
frame.GetYaxis().SetTitle("Entries")
frame.GetYaxis().SetTitleSize(0.05)
frame.GetYaxis().SetTitleOffset(1.0)
frame.GetXaxis().SetLabelSize(0.04)

  # Plotting of the real data
bdt_rd.plotOn(frame, ROOT.RooFit.Name("data"), ROOT.RooFit.MarkerStyle(20), ROOT.RooFit.MarkerSize(0.8))
model.plotOn(frame, ROOT.RooFit.Name("model"), ROOT.RooFit.LineColor(ROOT.kBlack), ROOT.RooFit.LineWidth(2))

  # Components plotting
model.plotOn(frame,ROOT.RooFit.Components("pdf_prompt"),ROOT.RooFit.LineColor(ROOT.kOrange + 2),ROOT.RooFit.LineStyle(ROOT.kDashed),ROOT.RooFit.LineWidth(2),ROOT.RooFit.Name("prompt"))
model.plotOn(frame,ROOT.RooFit.Components("pdf_nprompt"),ROOT.RooFit.LineColor(ROOT.kGreen + 2),ROOT.RooFit.LineWidth(3),ROOT.RooFit.Name("nprompt"))
model.plotOn(frame,ROOT.RooFit.Components("pdf_bkg"),ROOT.RooFit.LineColor(ROOT.kBlue + 2),ROOT.RooFit.LineStyle(ROOT.kDotted),ROOT.RooFit.LineWidth(3),ROOT.RooFit.Name("bkg"))

#=========================================
# CHI2 CALCULATION FROM TH1 HISTOGRAMS
#=========================================
npar = fit_result.floatParsFinal().getSize()

  # Histogram of fitted model
h_model = model.createHistogram("h_model",bdt_out,ROOT.RooFit.Binning(Nbins))
h_model.SetDirectory(0)

  # normalize to fitted yield
Nfit = (n_prompt.getVal() + n_nprompt.getVal() + n_bkg.getVal())
if h_model.Integral() > 0:
    h_model.Scale(Nfit/h_model.Integral())
chi2_raw, ndf, chi2 = compute_chi2_th1(h_rd,h_model,npar)

# =================================
# CANVAS FOR BDT TEMPLATES
# =================================
c_templates = ROOT.TCanvas("c_templates","BDT templates",900,700)
c_templates.SetTopMargin(0.12)
c_templates.SetLeftMargin(0.12)
c_templates.SetRightMargin(0.05)
c_templates.SetBottomMargin(0.12)

  # Legend
legend = ROOT.TLegend(0.60, 0.60, 0.88, 0.88)
legend.SetBorderSize(0)
legend.SetFillStyle(0)
legend.SetTextSize(0.028)
legend.AddEntry(frame.findObject("data"), "real data", "lep")
legend.AddEntry(frame.findObject("model"), "total fit", "l")
legend.AddEntry(frame.findObject("prompt"), "prompt", "l")
legend.AddEntry(frame.findObject("nprompt"), "non_prompt", "l")
legend.AddEntry(frame.findObject("bkg"), "background", "l")




  # Pave text with fit results
pave = ROOT.TPaveText(0.40, 0.45, 0.6, 0.58, "NDC")
pave.SetFillStyle(0)
pave.SetBorderSize(0)
pave.SetTextSize(0.028)
pave.SetTextAlign(12)
pave.AddText(f"#chi^{{2}}/ndf = {chi2:.2f}")
pave.AddText(f"#chi^{{2}} = {chi2_raw:.1f}")
pave.AddText(f"ndf = {ndf}")
pave.AddText(f"n_prompt = {n_prompt.getVal():.2f} #pm {n_prompt.getError():.2f}")
pave.AddText(f"n_nprompt = {n_nprompt.getVal():.2f} #pm {n_nprompt.getError():.2f}")
pave.AddText(f"n_bkg = {n_bkg.getVal():.2f} #pm {n_bkg.getError():.2f}")

#======================
# PULL HISTOGRAM
#======================
pullHist = frame.pullHist("data", "model")

  # Distribution of pull values
h_pull_dist = ROOT.TH1F("h_pull_dist","Pull distribution;Pull;Entries",100,-100,100)

  # Fill pull distribution from pull histogram bins
for i in range(pullHist.GetN()):
    pull_value = pullHist.GetY()[i]
    if np.isfinite(pull_value):
        h_pull_dist.Fill(pull_value)

  # Canvas for pull distribution
c_pull_dist = ROOT.TCanvas("c_pull_dist","Pull distribution",800,600)

  # Style
h_pull_dist.SetTitle("Pull distribution")
h_pull_dist.GetXaxis().SetTitle("Pull")
h_pull_dist.GetYaxis().SetTitle("Entries")
h_pull_dist.SetLineColor(ROOT.kBlue + 1)
h_pull_dist.SetLineWidth(2)
h_pull_dist.Draw("HIST")

  # save image
c_pull_dist.SaveAs(os.path.join(plot_dir,"pull_distribution.png"))

  # Pull frame
pullFrame = bdt_out.frame()
pullFrame.SetTitle("")
pullFrame.addPlotable(pullHist, "P")
pullFrame.GetYaxis().SetTitle("n#sigma")
pullFrame.GetYaxis().SetNdivisions(505)
pullFrame.GetYaxis().SetTitleSize(0.10)
pullFrame.GetYaxis().SetTitleOffset(0.4)
pullFrame.GetYaxis().SetLabelSize(0.08)
pullFrame.GetXaxis().SetTitle("BDT score")
pullFrame.GetXaxis().SetTitleSize(0.12)
pullFrame.GetXaxis().SetLabelSize(0.10)
pullFrame.SetMinimum(-100)
pullFrame.SetMaximum(100)


  # Fit canvas
ROOT.gROOT.SetBatch(True)
c_fit = ROOT.TCanvas("c_fit","",800,800)

  # Create pads
pad1 = ROOT.TPad("pad1","pad1",0,0.30,1,1)
pad2 = ROOT.TPad("pad2","pad2",0,0,1,0.30)

pad1.SetBottomMargin(0.10)
pad1.SetTopMargin(0.10)
pad2.SetTopMargin(0.04)
pad2.SetBottomMargin(0.25)

pad1.Draw()
pad2.Draw()

  # Upper pad : fit
pad1.cd()
frame.GetXaxis().SetLabelSize(0)
frame.Draw()
legend.Draw()
pave.Draw()

  # Lower pad : pull
pad2.cd()
pullFrame.Draw()
line = ROOT.TLine(0,0,1,0)
line.SetLineColor(ROOT.kBlack)
line.SetLineStyle(2)
line.Draw("same")

  # Save the combined canvas
c_fit.SaveAs(os.path.join(plot_dir,"fit_with_pull.png"))


  # Template for experimental data
c_rd = ROOT.TCanvas("c_rd", "Real Data", 900, 700)
c_rd.SetTopMargin(0.12)
c_rd.SetLeftMargin(0.12)
c_rd.SetRightMargin(0.05)
c_rd.SetBottomMargin(0.12)

h_rd.SetTitle("")
h_rd.GetXaxis().SetTitle("BDT prompt score")
h_rd.GetYaxis().SetTitle("Entries")

h_rd.Draw("HIST")
add_thesis_text(c_rd)

  # Template for prompt
c_prompt = ROOT.TCanvas("c_prompt", "Prompt", 900, 700)
c_prompt.SetTopMargin(0.12)
c_prompt.SetLeftMargin(0.12)
c_prompt.SetRightMargin(0.05)
c_prompt.SetBottomMargin(0.12)

h_prompt.SetTitle("")
h_prompt.GetXaxis().SetTitle("BDT prompt score")
h_prompt.GetYaxis().SetTitle("Normalized entries")

h_prompt.Draw("HIST")
add_thesis_text(c_prompt)

  # Template for non-prompt
c_nprompt = ROOT.TCanvas("c_nprompt", "Non-prompt", 900, 700)
c_nprompt.SetTopMargin(0.12)
c_nprompt.SetLeftMargin(0.12)
c_nprompt.SetRightMargin(0.05)
c_nprompt.SetBottomMargin(0.12)

h_nprompt.SetTitle("")
h_nprompt.GetXaxis().SetTitle("BDT prompt score")
h_nprompt.GetYaxis().SetTitle("Normalized entries")

h_nprompt.Draw("HIST")
add_thesis_text(c_nprompt)
c_nprompt.Write()

  # Template for background
c_bkg = ROOT.TCanvas("c_bkg", "Background", 900, 700)
c_bkg.SetTopMargin(0.12)
c_bkg.SetLeftMargin(0.12)
c_bkg.SetRightMargin(0.05)
c_bkg.SetBottomMargin(0.12)

h_bkg.SetTitle("")
h_bkg.GetXaxis().SetTitle("BDT prompt score")
h_bkg.GetYaxis().SetTitle("Normalized entries")

h_bkg.Draw("HIST")
add_thesis_text(c_bkg)

c_rd.SaveAs(os.path.join(plot_dir, "template_rd.pdf"))
c_prompt.SaveAs(os.path.join(plot_dir, "template_prompt.pdf"))
c_nprompt.SaveAs(os.path.join(plot_dir, "template_nprompt.pdf"))
c_bkg.SaveAs(os.path.join(plot_dir, "template_bkg.pdf"))

  # Save ROOT file with histograms and canvases
outfile = ROOT.TFile(output_root, "RECREATE")
h_rd.Write()
h_prompt.Write()
h_nprompt.Write()
h_bkg.Write()

c_rd.Write()
c_prompt.Write()
c_nprompt.Write()
c_bkg.Write()

h_pull_dist.Write()
c_pull_dist.Write()
c_fit.Write()
outfile.Close()

  # Print results
tot = (n_prompt.getVal() + n_nprompt.getVal() + n_bkg.getVal())
print()
print(f"χ²       = {chi2_raw:.2f}")
print(f"ndf      = {ndf}")
print(f"χ²/ndf   = {chi2:.2f}")
print()
print("Prompt     :", n_prompt.getVal())
print("Non prompt :", n_nprompt.getVal())
print("Background :", n_bkg.getVal())
print("Total      :", tot)

#================================================
# FEATURES HISTOGRAMS AFTER BDT CUT, BDT REGIONS
#================================================

  # Non-prompt enriched region
rd_nprompt = rd_df[(rd_df["model_output_1"] < bdt_cut_np)]  
test_nprompt_nonpromptRegion = df_test[(df_test["label"] == 2) & (df_test["model_output_1"] < bdt_cut_np)] 


  # Prompt enriched region
rd_prompt = rd_df[(rd_df["model_output_1"] > bdt_cut_p)]
test_prompt_promptRegion = df_test[(df_test["label"] == 1)  & (df_test["model_output_1"] > bdt_cut_p)]

regions_p = {"prompt_region": (rd_prompt,test_prompt_promptRegion)}
regions_np = {"nprompt_region": (rd_nprompt,test_nprompt_nonpromptRegion)}
x_labels = {
    'DcaPosPV': r'$\mathrm{DCA}_{\mathrm{Pos,PV}}$ (cm)',  
    'DcaNegPV': r'$\mathrm{DCA}_{\mathrm{Neg,PV}}$ (cm)',
    'DcaV0Tracks': r'$\mathrm{DCA}_{\mathrm{V^0,Tracks}}$ (cm)',
    'CosPA': r'$\cos\theta_p$',
    'DcaV0PV': r'$\mathrm{DCA}_{\mathrm{V^0,PV}}$ (cm)', 
    'Mass': r'$Mass$ (GeV/$c^2$)'}
vars_to_plot = ['DcaPosPV','DcaNegPV','DcaV0Tracks','DcaV0PV','CosPA']
outfile_features = ROOT.TFile(os.path.join(root_dir,"features_after_bdt_cut.root"),"RECREATE")

  # Histograms for enriched prompt region
for region_name_p, (rd_sel_p, prompt_sel) in regions_p.items():
    for var in vars_to_plot:
        xmin_p = min(rd_sel_p[var].min(), prompt_sel[var].min())
        xmax_p = max(rd_sel_p[var].max(), prompt_sel[var].max())
        h_rd_p = ndarray2th1(rd_sel_p[var].to_numpy(),f"h_rd_{var}_{region_name_p}",Nbins, xmin_p, xmax_p)
        h_prompt = ndarray2th1(prompt_sel[var].to_numpy(),f"h_prompt_{var}_{region_name_p}",Nbins, xmin_p, xmax_p)
        h_rd_p.SetDirectory(0)
        h_prompt.SetDirectory(0)
        normalize(h_rd_p)
        normalize(h_prompt)
        ks_prompt = h_rd_p.KolmogorovTest(h_prompt, "M")
        print(f"{var} KS prompt = {ks_prompt:.5f}")
        h_rd_p.SetMarkerStyle(20)
        h_prompt.SetLineColor(ROOT.kRed + 1)
        h_prompt.SetMarkerColor(ROOT.kRed + 1)
        c_prompt = ROOT.TCanvas(f"c_prompt_{var}_{region_name_p}",f"{var} prompt",900,700)

        max_y_prompt = max(h_rd_p.GetMaximum(),h_prompt.GetMaximum())

        h_rd_p.SetMaximum(1.3 * max_y_prompt)
        h_rd_p.SetTitle(f"{var} : Real data vs Prompt after bdt cuts > 0.6")
        h_rd_p.GetXaxis().SetTitle(x_labels.get(var,var))
        h_rd_p.GetYaxis().SetTitle("Normalized entries")
        h_rd_p.Draw("E")
        h_prompt.Draw("PE SAME")
        legend_prompt = ROOT.TLegend(0.60, 0.70, 0.88, 0.88)
        legend_prompt.AddEntry(h_rd_p, "Real data", "lep")
        legend_prompt.AddEntry(h_prompt, "Prompt MC", "lep")
        legend_prompt.SetBorderSize(0)
        legend_prompt.SetFillStyle(0)
        legend_prompt.Draw()

        stats_prompt = ROOT.TPaveText(0.60, 0.55, 0.88, 0.65, "NDC")
        stats_prompt.SetFillStyle(0)
        stats_prompt.SetBorderSize(0)
        stats_prompt.AddText(f"KS prompt = {ks_prompt:.4f}")
        stats_prompt.Draw()
        add_thesis_text(c_prompt)
    
        c_prompt.SaveAs(os.path.join(plot_dir,f"{var}_{region_name_p}_prompt.png"))
        outfile_features.cd()

        h_rd_p.Write()
        h_prompt.Write()
        c_prompt.Write()
        c_prompt.Close()
        del c_prompt
        del h_rd_p
        del h_prompt
        
        # Histograms for enriched non-prompt region
for region_name_np, (rd_sel_np, nprompt_sel) in regions_np.items():            
    for var in vars_to_plot:                
        xmin_np = min(rd_sel_np[var].min(), nprompt_sel[var].min())
        xmax_np = max(rd_sel_np[var].max(), nprompt_sel[var].max())
        h_rd_np = ndarray2th1(rd_sel_np[var].to_numpy(),f"h_rd_{var}_{region_name_np}",Nbins, xmin_np,xmax_np)
        h_nprompt = ndarray2th1(nprompt_sel[var].to_numpy(),f"h_nprompt_{var}_{region_name_np}",Nbins, xmin_np, xmax_np)
        
        # Avoid ROOT ownership issues
        h_rd_np.SetDirectory(0)
        h_nprompt.SetDirectory(0)
        
        # Normalize
        normalize(h_rd_np)
        normalize(h_nprompt)

        # KS tests
        ks_nprompt = h_rd_np.KolmogorovTest(h_nprompt, "M")        
        print(f"{var} KS nonprompt = {ks_nprompt:.5f}")
        
        # Style
        h_rd_np.SetMarkerStyle(20)
        h_nprompt.SetLineColor(ROOT.kGreen + 1)
        h_nprompt.SetMarkerColor(ROOT.kGreen + 1)
        
        # Canvas non-prompt
        c_nprompt = ROOT.TCanvas(f"c_nprompt_{var}_{region_name_np}",f"{var} nonprompt",900,700)

        max_y_nprompt = max(h_rd_np.GetMaximum(),h_nprompt.GetMaximum())

        h_rd_np.SetMaximum(1.3 * max_y_nprompt)
        h_rd_np.SetTitle(f"{var} : Real data vs Non-prompt after bdt cuts bdt < 0.1")
        h_rd_np.GetXaxis().SetTitle(x_labels.get(var,var))
        h_rd_np.GetYaxis().SetTitle("Normalized entries")
        h_rd_np.Draw("E")
        h_nprompt.Draw("PE SAME")

        legend_nprompt = ROOT.TLegend(0.60, 0.70, 0.88, 0.88)
        legend_nprompt.AddEntry(h_rd_np, "Real data", "lep")
        legend_nprompt.AddEntry(h_nprompt, "Non-prompt MC", "lep")
        legend_nprompt.SetBorderSize(0)
        legend_nprompt.SetFillStyle(0)
        legend_nprompt.Draw()

        stats_nprompt = ROOT.TPaveText(0.60, 0.55, 0.88, 0.65, "NDC")
        stats_nprompt.SetFillStyle(0)
        stats_nprompt.SetBorderSize(0)
        stats_nprompt.AddText(f"KS nonprompt = {ks_nprompt:.4f}")
        stats_nprompt.Draw()
        add_thesis_text(c_nprompt)

        c_nprompt.SaveAs(os.path.join(plot_dir,f"{var}_{region_name_np}_nonprompt.png"))

        outfile_features.cd()
        h_rd_np.Write()
        h_nprompt.Write()
        c_nprompt.Write()
        c_nprompt.Close()
        del c_nprompt
        del h_rd_np
        del h_nprompt
        
outfile_features.Close()
