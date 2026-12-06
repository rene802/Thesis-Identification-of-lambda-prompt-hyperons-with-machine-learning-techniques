"""
--------------------------------------------------------------------------------------------------
===============================================================================
Lambda signal extraction, Reconstruction, Efficiency and Lifetime Analysis
===============================================================================

Description:
    This script performs the signal extraction and lifetime analysis of
    Lambda (Λ) hyperons using experimental data and Monte Carlo simulations
    from the ALICE experiment at the LHC.

Main steps:
    1. Load Monte Carlo and experimental data.
    2. Select generated Lambda particles within the defined transverse
       momentum and proper decay length ranges.
    3. Apply the trained BDT classifier to select Lambda candidates.
    4. Perform invariant mass fits using RooFit with a Double-Sided
       Crystal Ball (DSCB) function for the signal and an exponential
       function for the background.
    5. Extract the signal yields from Monte Carlo and real data.
    6. Calculate the reconstruction efficiency and correction factors
       in each proper decay length (Ct) bin.
    7. Correct the raw signal yields for efficiency, bin width,
       number of events and branching ratio.
    8. Perform an exponential fit to the corrected Ct distribution
       to extract the Lambda proper decay length (c*tau) and lifetime.
    9. Evaluate the fit quality using the chi-square per degree of freedom.
   10. Produce and save mass fit distributions, lifetime fits,
       efficiency plots, corrected Ct spectra and efficiency tables.

Output:
    - Invariant mass fit plots for each Ct bin.
    - Corrected Lambda Ct spectrum.
    - Lambda reconstruction efficiency as a function of Ct.
    - Extracted Lambda lifetime and proper decay length.
    - ROOT output file containing histograms, graphs and canvases.
    - PDF and LaTeX tables summarizing the reconstruction efficiency.
---------------------------------------------------------------------------------------------
"""

import os
import numpy as np
import pandas as pd
import ROOT
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from hipe4ml.tree_handler import TreeHandler
from hipe4ml.analysis_utils import train_test_generator
from configN_analysis import *
ROOT.gInterpreter.ProcessLine('#include "RooDSCBShape.h"')
ROOT.gInterpreter.ProcessLine('.L RooDSCBShape.cxx')
#print(ROOT.RooDSCBShape)

def compute_chi2_th1(h_data, h_model, npar):
    chi2 = 0.0
    nused = 0
    for i in range(1, h_data.GetNbinsX() + 1):
        obs = h_data.GetBinContent(i)
        err = h_data.GetBinError(i)
        exp = h_model.GetBinContent(i)
        # Ignore bins without a valid model expectation
        if exp <= 0:
            continue
        # Use the statistical uncertainty of the data
        if err <= 0:
            continue
        chi2 += (obs - exp)**2 / (err**2)
        nused += 1
    ndf = nused - npar
    if ndf > 0:
        chi2_ndf = chi2 / ndf
    else:
        chi2_ndf = 0.0
    return chi2, ndf, chi2_ndf

#####################
# GENERATED LAMBDA
#####################
  # Load data 
MC_Data = TreeHandler('AO2D_687783_MC_merged.root', 'DF_2364001568637363/O2mclambdatableml')
df_mc = MC_Data.get_data_frame()
print(df_mc.columns.tolist())

  # Selection of generated lambda
GenLambda = MC_Data.get_subset("1 < fGenPt < 4 and fPDGCode == 3122 and (abs(fPDGCodeMother) != 3312 and abs(fPDGCodeMother) != 3322 and abs(fPDGCodeMother) != 3334)")
df_gen = GenLambda.get_data_frame()


  # Efficiency storage
eff_vals = []
eff_errs = []
corr_vals = []
corr_errs = []
Ngen_vals = []
Nreco_vals = []
yield_vals = []
yield_err_vals = []

  # Selection of generated lambda
for ctmin, ctmax in ct_bins:
    N_gen = len(df_gen[(df_gen["fGenCt"] >= ctmin) & (df_gen["fGenCt"] < ctmax)])
    Ngen_vals.append(N_gen)
    print(ctmin, ctmax, N_gen)


#####################################################################################################################################################################################################

########################
# RECONSTRUCTED LAMBDA
########################

  # Imput parquet
test_parquet = os.path.join(model_dir,"data_applied_sm_pt.parquet.gzip")
print("\nLoading parquet...\n")
df = pd.read_parquet(test_parquet)

  # Array for final spectrum
x_vals = []
y_vals = []
x_errs = []
y_errs = []


  # Ouput file
out = ROOT.TFile(os.path.join(root_dir, "mass_spectrum_roofit.root"),"RECREATE")

  # Real data from parquet file  
real_parquet = os.path.join(model_dir,"data.parquet.gzip")
print("\nLoading parquet...\n")
df_data = pd.read_parquet(real_parquet)
print(df_data.columns.tolist())

  # Loop over Ct bins
for ctmin, ctmax in ct_bins:
    print("\n====================================")
    print(f"Processing Ct bin: {ctmin} - {ctmax}")
    print(f"BDT cut = {bdt_cut}")
    print("====================================")

    # Selection
    df_bin = df[(df["Ct"] >= ctmin) & (df["Ct"] < ctmax) & (df["model_output_1"] > bdt_cut)]
    masses = df_bin["Mass"].to_numpy()

    # Mass histogram
    h_mass = ROOT.TH1F(f"h_mass_{ctmin}_{ctmax}",f"{ctmin} < C_{{T}} < {ctmax};M (GeV/c^{{2}});Entries",Nbins, *mass_range)
    for m in masses:
        if np.isfinite(m):
            h_mass.Fill(m)
    
    # Variable masse
    mass_mc = ROOT.RooRealVar(f"mass_mc_{ctmin}_{ctmax}","M(p#pi)",mass_range[0],mass_range[1])

    # Conversion histogram -> RooDataHist
    roo_data_mc = ROOT.RooDataHist(f"roo_data_mc_{ctmin}_{ctmax}","",ROOT.RooArgList(mass_mc),h_mass)


    # Signal PDF
    mean = ROOT.RooRealVar(f"mean_{ctmin}_{ctmax}","mean",1.1157,1.113,1.118)
    sigma = ROOT.RooRealVar(f"sigma_{ctmin}_{ctmax}","sigma",0.0012,0.0005,0.005)

    alphaL = ROOT.RooRealVar(f"alphaL_{ctmin}_{ctmax}","alphaL",1.5,0.,5.)
    alphaR = ROOT.RooRealVar(f"alphaR_{ctmin}_{ctmax}","alphaR",2.0,0.,5.)

    nL = ROOT.RooRealVar(f"nL_{ctmin}_{ctmax}","nL",5.,1.,30.)
    nR = ROOT.RooRealVar(f"nR_{ctmin}_{ctmax}","nR",5.,1.,30.)

    signal_pdf = ROOT.RooDSCBShape(f"signal_pdf_{ctmin}_{ctmax}","",mass_mc,mean,sigma,alphaL,nL,alphaR,nR)


    # Background PDF (Exponential)
    tau = ROOT.RooRealVar(f"tau_{ctmin}_{ctmax}","tau",-30,-100,100)
    background = ROOT.RooExponential(f"background_{ctmin}_{ctmax}","",mass_mc,tau)

    # Yields
    Nsig = ROOT.RooRealVar(f"Nsig_{ctmin}_{ctmax}","signal yield",0.8*h_mass.Integral(),0,10*h_mass.Integral())
    Nbkg = ROOT.RooRealVar(f"Nbkg_{ctmin}_{ctmax}","background yield",0.2*h_mass.Integral(),0,10*h_mass.Integral())

    # Total model
    model = ROOT.RooAddPdf(f"model_{ctmin}_{ctmax}","signal+bkg",ROOT.RooArgList(signal_pdf, background),ROOT.RooArgList(Nsig, Nbkg))

    # Extended fit
    fit_result = model.fitTo(roo_data_mc,ROOT.RooFit.Save(),ROOT.RooFit.Extended(True),ROOT.RooFit.PrintLevel(-1))
    
    mc_mean = mean.getVal()
    mc_sigma = sigma.getVal()
    mc_mean_err = mean.getError()
    mc_sigma_err = sigma.getError()
    
    mc_alphaL = alphaL.getVal()
    mc_alphaR = alphaR.getVal()
    
    mc_nL = nL.getVal()  
    mc_nR = nR.getVal()

    print("Saved MC shape:")
    print(mc_mean, mc_sigma)
    

    # Results
    signal_yield = Nsig.getVal()
    signal_yield_err = Nsig.getError()
    print()
    print("===== ROOFIT =====")
    print("Yield =", signal_yield)
    print("Yield err =", signal_yield_err)
    print("mean =", mean.getVal())
    print("sigma =", sigma.getVal())
    print("==================")
    print()

    # Signal yields from ROOFIT
    print()
    print("----- SIGNAL EXTRACTION (ROOFIT) -----")
    print(f"mu            = {mean.getVal():.6f}")
    print(f"sigma         = {sigma.getVal():.6f}")
    print(f"Nsignal       = {signal_yield:.1f} ± {signal_yield_err:.1f}")
    print(f"Nbackground   = {Nbkg.getVal():.1f}")
    print("--------------------------------------")
    print()

    # Efficiency
    N_gen = len(df_gen[(df_gen["fGenCt"] >= ctmin) & (df_gen["fGenCt"] < ctmax)])
    N_gen_test = 0.5 * N_gen
    efficiency = signal_yield / N_gen_test

    if efficiency > 0:
        efficiency_error = signal_yield_err / N_gen 
    else:
        efficiency_error = 0

    # Store efficiency information
    eff_vals.append(efficiency)
    eff_errs.append(efficiency_error)

    Nreco_vals.append(signal_yield)

    if efficiency > 0:
        correction = 1.0 / efficiency
        correction_error = (efficiency_error / efficiency**2)
    else:
        correction = 0
        correction_error = 0

    corr_vals.append(correction)
    corr_errs.append(correction_error)

    print("----- EFFICIENCY -----")
    print("Ngen =", N_gen)
    print("Nreco =", signal_yield)
    print("epsilon =", efficiency)
    print("---------------------")
    

    # Fill dNraw/dpT spectrum
    ct_center = 0.5 * (ctmin + ctmax)
    
    # half bin width for x error
    ct_width = 0.5 * (ctmax - ctmin)

    # full bin width ΔpT
    delta_ct = ctmax - ctmin
    
    # selection of lambda candidates in data
    df_bin_data = df_data[(df_data["Ct"] >= ctmin) & (df_data["Ct"] < ctmax) & (df_data["model_output_1"] > bdt_cut)]
    mass_raw = df_bin_data["Mass"].to_numpy()
    # histogram of mass_raw
    h_mass_raw = ROOT.TH1F(f"h_mass_raw_{ctmin}_{ctmax}",f"{ctmin} < ct < {ctmax};M (GeV/c^{{2}});Entries",Nbins, *mass_range)
    for m in mass_raw:
        if np.isfinite(m):
            h_mass_raw.Fill(m)

    # ROOFIT signal extraction on real data
    mass = ROOT.RooRealVar(f"mass_{ctmin}_{ctmax}","M(GeV/c^{2})",mass_range[0],mass_range[1])
    roo_data_raw = ROOT.RooDataHist(f"roo_data_raw_{ctmin}_{ctmax}","",ROOT.RooArgList(mass),h_mass_raw)

    # Signal PDF
    mean_raw = ROOT.RooRealVar(f"mean_raw_{ctmin}_{ctmax}","mean",1.1157,1.112,1.118)
    sigma_raw = ROOT.RooRealVar(f"sigma_raw_{ctmin}_{ctmax}","sigma",0.0012,0.0005,0.005)

    alphaL_raw = ROOT.RooRealVar(f"alphaL_raw_{ctmin}_{ctmax}","",alphaL.getVal(),0.,5)
    nL_raw = ROOT.RooRealVar(f"nL_raw_{ctmin}_{ctmax}","",nL.getVal(),1,30)

    alphaR_raw = ROOT.RooRealVar(f"alphaR_raw_{ctmin}_{ctmax}","",alphaR.getVal(),0.,5)
    nR_raw = ROOT.RooRealVar(f"nR_raw_{ctmin}_{ctmax}","",nR.getVal(), 1,30)

    signal_pdf_raw = ROOT.RooDSCBShape(f"signal_pdf_raw_{ctmin}_{ctmax}","",mass,mean_raw,sigma_raw,alphaL_raw,nL_raw,alphaR_raw,nR_raw)
    
    # Use the signal shape got on the MC 
    mean_raw.setVal(mc_mean)
    sigma_raw.setVal(mc_sigma)

    #mean_raw.setRange(mc_mean-0.0003,mc_mean+0.0003)

    alphaL_raw.setVal(mc_alphaL)
    alphaR_raw.setVal(mc_alphaR)

    #alphaL_raw.setConstant(True)
    #alphaR_raw.setConstant(True)
    
    nL_raw.setVal(mc_nL)
    nR_raw.setVal(mc_nR)
    
    #nL_raw.setConstant(True)
    #nR_raw.setConstant(True)

    #sigma_raw.setRange(0.8*mc_sigma, 1.2*mc_sigma)
    sigma_raw.setConstant(False)
    mean_raw.setConstant(False)

    # Background PDF (Exponential)
    tau_raw = ROOT.RooRealVar(f"tau_raw_{ctmin}_{ctmax}","tau",-30,-100,100)
    background_pdf_raw = ROOT.RooExponential(f"background_pdf_raw_{ctmin}_{ctmax}","",mass,tau_raw)

    #c1_raw = ROOT.RooRealVar(f"c1_raw_{ctmin}_{ctmax}","c1",0.0,-1.0,1.0)
    #background_pdf_raw = ROOT.RooChebychev(f"background_pdf_raw_{ctmin}_{ctmax}","Background",mass,ROOT.RooArgList(c1_raw))
     
    # Yields
    nentries_raw = h_mass_raw.Integral()
    nsig_raw = ROOT.RooRealVar(f"nsig_raw_{ctmin}_{ctmax}","signal yield",0.8*nentries_raw,0,2*nentries_raw)
    nbkg_raw = ROOT.RooRealVar(f"nbkg_raw_{ctmin}_{ctmax}","background yield",0.2*nentries_raw,0,2*nentries_raw)

    model_raw = ROOT.RooAddPdf(f"model_raw_{ctmin}_{ctmax}","",ROOT.RooArgList(signal_pdf_raw,background_pdf_raw),ROOT.RooArgList(nsig_raw,nbkg_raw))
    fit_result_raw = model_raw.fitTo(roo_data_raw,ROOT.RooFit.Save(),ROOT.RooFit.Extended(True),ROOT.RooFit.PrintLevel(-1))

    # Extract signal yield
    N_raw_data = nsig_raw.getVal()
    N_raw_data_err = nsig_raw.getError()
    print()
    print("----- DATA SIGNAL EXTRACTION -----")
    print(f"Nsignal = {N_raw_data:.0f} ± {N_raw_data_err:.0f}")
    print(f"Nbkg    = {nbkg_raw.getVal():.0f}")
    print(f"mu      = {mean_raw.getVal():.6f}")
    print(f"sigma   = {sigma_raw.getVal():.6f}")
    print("----------------------------------")
    print()

   # Compute chi2 using the fitted RooFit model
    h_model_raw = model_raw.createHistogram(f"h_model_raw_{ctmin}_{ctmax}",mass,ROOT.RooFit.Binning(Nbins,mass_range[0],mass_range[1]),ROOT.RooFit.Extended(False))

   # Normalize the model to the fitted number of events
    model_integral = h_model_raw.Integral()
    if model_integral > 0:
        h_model_raw.Scale(fit_result_raw.floatParsFinal().find(f"nsig_raw_{ctmin}_{ctmax}").getVal() + fit_result_raw.floatParsFinal().find(f"nbkg_raw_{ctmin}_{ctmax}").getVal())

   # Number of free parameters in the fit
    npar = 9
    chi2, ndf, chi2_ndf = compute_chi2_th1(h_mass_raw,h_model_raw,npar)
    print(f"Chi2 = {chi2:.2f}")
    print(f"NDF = {ndf}")
    print(f"Chi2/NDF = {chi2_ndf:.2f}")    
        
    # Correction and error correction
    if N_raw_data > 0 and efficiency > 0:        
        yield_density = (N_raw_data /delta_ct /efficiency/Nev/br)
        yield_density_err = (yield_density * np.sqrt((N_raw_data_err/N_raw_data)**2 + (efficiency_error/efficiency)**2))
    else:
        yield_density_err = 0
        yield_density = 0
        
    # holding 
    x_vals.append(ct_center)
    y_vals.append(yield_density)
    x_errs.append(ct_width)
    y_errs.append(yield_density_err)

    yield_vals.append(yield_density)
    yield_err_vals.append(yield_density_err)

    # Draw mass histogram
    c_mass = ROOT.TCanvas(f"c_mass_{ctmin}_{ctmax}","",800,600)

    ROOT.gStyle.SetOptStat(0)
    ROOT.TGaxis.SetMaxDigits(3)

    frame = mass.frame(ROOT.RooFit.Title(f"#Lambda candidates, {ctmin:.1f} < ct < {ctmax:.1f} (cm)"))
    frame.GetXaxis().SetTitle("Mass (GeV/c^{2})")
    frame.GetXaxis().SetTitleSize(0.045)
    frame.GetXaxis().SetLabelSize(0.040)
    frame.SetTitleFont(42)
    frame.SetTitleSize(0.07)
    roo_data_raw.plotOn(frame)
    model_raw.plotOn(frame)
    model_raw.plotOn(frame,ROOT.RooFit.Components(background_pdf_raw.GetName()),ROOT.RooFit.LineStyle(ROOT.kDashed))
    model_raw.plotOn(frame,ROOT.RooFit.Components(signal_pdf_raw.GetName()),
    ROOT.RooFit.LineColor(ROOT.kRed),
    ROOT.RooFit.LineStyle(ROOT.kDashed))

    # Objets displied in RooPlot
    dataCurve = frame.getObject(0)
    totalFit = frame.getObject(1)
    backgroundFit = frame.getObject(2)
    signalFit = frame.getObject(3)
    c = ROOT.TCanvas(f"c_raw_{ctmin}_{ctmax}","",1400,800)
    c.SetBottomMargin(0.16)

    frame.Draw()
    latex = ROOT.TLatex()
    latex.SetNDC()
    latex.SetTextSize(0.05)
    
    latex.DrawLatex(0.18,0.80, "pp #sqrt{s} = 13.6 TeV")
    latex.DrawLatex(0.18,0.86,"This Thesis")
    latex.DrawLatex(0.56,0.83,f"#mu = {mean_raw.getVal():.5f} #pm {mean_raw.getError():.5f} GeV/c^{{2}}")
    latex.DrawLatex(0.56,0.77,f"#sigma = {sigma_raw.getVal():.5f} #pm {sigma_raw.getError():.5f} GeV/c^{{2}}")
    latex.DrawLatex(0.56,0.71,f"N_{{sig}} = {N_raw_data:.0f} #pm {N_raw_data_err:.0f}")
    latex.DrawLatex(0.56,0.65,f"N_{{bkg}} = {nbkg_raw.getVal():.0f} #pm {nbkg_raw.getError():.0f}")
    latex.DrawLatex(0.56,0.59,f"#chi^{{2}}/ndf = {chi2_ndf:.2f}")


    # Legend
    legend = ROOT.TLegend(0.12,0.56,0.38,0.78)
    legend.SetBorderSize(0)
    legend.SetFillStyle(0)
    legend.SetTextSize(0.04)

    legend.AddEntry(dataCurve,"Data","pe")
    legend.AddEntry(totalFit,"fit","l")
    legend.AddEntry(backgroundFit,"Background","l")
    legend.AddEntry(signalFit,"Signal","l")

    legend.Draw()

    out.cd()
    c.Write()
    c.SaveAs(os.path.join(plot_dir,f"mass_roofit_{ctmin}_{ctmax}.png"))

   # Final Ct spectrum
x_vals = np.array(x_vals, dtype=np.float64)
y_vals = np.array(y_vals, dtype=np.float64)
x_errs = np.array(x_errs, dtype=np.float64)
y_errs = np.array(y_errs, dtype=np.float64)


graph = ROOT.TGraphErrors(len(x_vals),x_vals,y_vals,x_errs,y_errs)
graph.SetTitle(";ct (cm);dN_{}/dct (cm)^{-1}")

graph.SetMarkerStyle(20)
graph.SetMarkerSize(1.3)
graph.SetLineWidth(2)

# ============================================================
# LAMBDA LIFETIME EXTRACTION
# ============================================================
  # Create histogram from the corrected Ct spectrum
h_ct = ROOT.TH1D("h_ct","Corrected #Lambda spectrum;ct (cm);dN_{corr}/dct (cm^{-1})",len(ct_bins),ct_bins[0][0],ct_bins[-1][1])

for i, (y, yerr) in enumerate(zip(y_vals, y_errs), start=1):
    h_ct.SetBinContent(i, y)
    h_ct.SetBinError(i, yerr)

  # Exponential fit
fit_exp = h_ct.Fit("expo", "S")

  # Extract fit parameters
expo = h_ct.GetFunction("expo")
if not expo:
    raise RuntimeError("Could not retrieve exponential fit function.")
p0 = expo.GetParameter(0)
p0_err = expo.GetParError(0)

slope = expo.GetParameter(1)
slope_err = expo.GetParError(1)


print("\n======================================")
print("BIN-BY-BIN EXPONENTIAL FIT CHECK")
print("======================================")
for i in range(1, h_ct.GetNbinsX() + 1):
    ct = h_ct.GetBinCenter(i)
    y = h_ct.GetBinContent(i)
    err = h_ct.GetBinError(i)

    yfit = expo.Eval(ct)
    residual = y - yfit

    if err > 0:
        pull = residual / err
        chi2_bin = pull**2
    else:
        pull = 0
        chi2_bin = 0
    print(f"Ct = {ct:4.1f} cm | "f"data = {y:.6e} | "f"fit = {yfit:.6e} | "f"pull = {pull:7.2f} | "f"chi2 = {chi2_bin:8.2f}")

  # Speed of light in cm/s
c_light = 2.99792458e10

  # Proper decay length c*tau
ctau = -1.0 / slope
ctau_err = slope_err / (slope * slope)

  # Lambda lifetime
lifetime = ctau / c_light
lifetime_err = ctau_err / c_light
print("\n======================================")
print("      LAMBDA LIFETIME EXTRACTION")
print("======================================")
print(f"Exponential amplitude = {p0:.5f} ± {p0_err:.5f}")
print(f"Slope                = {slope:.6f} ± {slope_err:.6f} cm^-1")
print(f"c*tau                = {ctau:.4f} ± {ctau_err:.4f} cm")
print(f"Lifetime              = {lifetime:.4e} ± {lifetime_err:.4e} s")
print("======================================\n")


# ============================================================
# DRAW LIFETIME FIT
# ============================================================
c_lifetime = ROOT.TCanvas("c_lifetime", "Lambda lifetime", 900, 700)
ROOT.gStyle.SetOptStat(0)
h_ct.SetMarkerStyle(20)
h_ct.SetMarkerSize(1.2)
h_ct.SetLineWidth(2)
h_ct.Draw("E1")

chi2 = expo.GetChisquare()
ndf = expo.GetNDF()
print(f"Chi2 = {chi2:.2f}/{ndf}")
print(f"Chi2/NDF = {chi2/ndf:.3f}")

  # Legend
legend_lifetime = ROOT.TLegend(0.50, 0.72, 0.88, 0.88)
legend_lifetime.SetBorderSize(0)
legend_lifetime.SetFillStyle(0)
legend_lifetime.SetTextSize(0.035)
legend_lifetime.AddEntry(h_ct, "Corrected #Lambda spectrum", "pe")
legend_lifetime.AddEntry(expo, "Exponential fit", "l")
legend_lifetime.Draw()

  # Text with fit results
latex = ROOT.TLatex()
latex.SetNDC()
latex.SetTextSize(0.035)
latex.DrawLatex(0.50, 0.68,f"#tau = {lifetime:.3e} #pm {lifetime_err:.3e} s")
latex.DrawLatex(0.50, 0.63,f"c#tau = {ctau:.3f} #pm {ctau_err:.3f} cm")
latex.DrawLatex(0.50, 0.58,f"#chi^{{2}}/NDF = {chi2/ndf:.2f}")
latex.DrawLatex(0.18, 0.45, "This Thesis")
latex.DrawLatex(0.18, 0.40, "pp #sqrt{s} = 13.6 TeV")
latex.DrawLatex(0.18, 0.35, "1 < #it{p}_{T} < 4 GeV/#it{c}")

out.cd()
h_ct.Write()
c_lifetime.Write()
c_lifetime.SaveAs(os.path.join(plot_dir, "lambda_lifetime_fit.png"))
c_lifetime.SaveAs(os.path.join(plot_dir, "lambda_lifetime_fit.pdf"))

  # Draw final Ct spectrum
c_spectrum = ROOT.TCanvas("c_spectrum","",900,700)

#ROOT.gPad.SetLogy()
graph.Draw("AP")

legend_ct = ROOT.TLegend(0.55,0.75,0.88,0.88)
legend_ct.SetBorderSize(0)
legend_ct.SetFillStyle(0)

legend_ct.AddEntry(graph,f"BDT > {bdt_cut}","p")

latex = ROOT.TLatex()
latex.SetNDC()
latex.SetTextSize(0.045)
latex.DrawLatex(0.18,0.45,"This Thesis")
latex.DrawLatex(0.18,0.40, "pp #sqrt{s} = 13.6 TeV")
latex.DrawLatex(0.18,0.35, "1 < #it{p}_{T} < 4 GeV/#it{c}")

legend_ct.Draw()

out.cd()
graph.Write()
c_spectrum.Write()
c_spectrum.SaveAs(os.path.join(plot_dir,"ct_spectrum_roofit.png"))

# ============================================================
# Efficiency VS Ct
# ============================================================

  # Pt bin centers and half-widths
ct_centers = np.array([0.5 * (ctmin + ctmax) for ctmin, ctmax in ct_bins],dtype=np.float64)
ct_errs = np.array([0.5 * (ctmax - ctmin) for ctmin, ctmax in ct_bins],dtype=np.float64)

eff_vals_np = np.array(eff_vals, dtype=np.float64)
eff_errs_np = np.array(eff_errs, dtype=np.float64)

graph_eff = ROOT.TGraphErrors(len(ct_centers),ct_centers,eff_vals_np,ct_errs,eff_errs_np)
graph_eff.SetTitle("Efficiency Vs #it{ct}; #it{ct} (cm); Efficiency")
graph_eff.SetMarkerStyle(20)
graph_eff.SetMarkerSize(1.3)
graph_eff.SetLineWidth(2)

  # Canvas
c_eff = ROOT.TCanvas("c_eff","Efficiency",900,700)

graph_eff.Write("efficiency_vs_ct")
c_eff.Write()
ROOT.gStyle.SetOptStat(0)
graph_eff.Draw("AP")
ROOT.gPad.SetTicks()

  # Automatic Y range
ymax = np.max(eff_vals_np + eff_errs_np)
graph_eff.GetYaxis().SetRangeUser(0.0,1.25 * ymax)

graph_eff.GetYaxis().SetTitleOffset(1.2)
graph_eff.GetXaxis().SetTitleOffset(1.1)

  # Thesis label
latex = ROOT.TLatex()
latex.SetNDC()
latex.SetTextSize(0.045)
latex.DrawLatex(0.18,0.50,"This Thesis")
latex.DrawLatex(0.18,0.45, "pp #sqrt{s} = 13.6 TeV")
latex.DrawLatex(0.18,0.40, "1 < #it{p}_{T} < 4 GeV/#it{c}")


  # Legend
legend_eff = ROOT.TLegend(0.55,0.75,0.88,0.88)

legend_eff.SetBorderSize(0)
legend_eff.SetFillStyle(0)
legend_eff.AddEntry(graph_eff,"Reconstruction efficiency","p")
legend_eff.Draw()

  # Save
out.cd()

graph_eff.Write("efficiency_vs_ct")
c_eff.Write()

c_eff.SaveAs(os.path.join(plot_dir, "efficiency_vs_ct.png"))
c_eff.SaveAs(os.path.join(plot_dir, "efficiency_vs_ct.pdf"))

print("Efficiency plot saved.")


  # Save efficiency table
eff_table = pd.DataFrame({
    "cT_min": [x[0] for x in ct_bins],
    "cT_max": [x[1] for x in ct_bins],
    "cT_center": x_vals,
    "N_generated": Ngen_vals,
    "N_reconstructed": Nreco_vals,
    "Efficiency": eff_vals,
    "Efficiency_error": eff_errs,
    "Correction_factor": corr_vals,
    "Correction_error": corr_errs,
    "(1/ε) dNraw/dcT/Nev": yield_vals,
    "(1/ε) dNraw/dcT_error": yield_err_vals})

  # Save table as PDF
pdf_file = os.path.join(plot_dir, "Lambda_efficiency_table.pdf")
doc = SimpleDocTemplate(pdf_file,pagesize=(29.7*cm, 21.0*cm))

styles = getSampleStyleSheet()
elements = []

title = Paragraph("<b>Lambda reconstruction efficiency as a function of transverse momentum</b>",styles["Heading2"])
elements.append(title)

  # Colomun
table_data = [["cT min","cT max","cT center","Ngen","Nreco","Efficiency","Err(Eff)","1/Eff","Err(1/Eff)","(1/ε) dNraw/dcT/Nev","(1/ε) dNraw/dcT_error"]]

  # Lignes
for _, row in eff_table.iterrows():
    table_data.append([
        f"{row['cT_min']:.1f}",
        f"{row['cT_max']:.1f}",
        f"{row['cT_center']:.2f}",
        f"{int(row['N_generated'])}",
        f"{int(row['N_reconstructed'])}",
        f"{row['Efficiency']:.5f}",
        f"{row['Efficiency_error']:.5f}",
        f"{row['Correction_factor']:.3f}",
        f"{row['Correction_error']:.3f}",
        f"{row['(1/ε) dNraw/dcT/Nev']:.8f}",
        f"{row['(1/ε) dNraw/dcT_error']:.8f}"
    ])

table = Table(table_data)

table.setStyle(TableStyle([
    ('BACKGROUND',(0,0),(-1,0),colors.lightgrey),
    ('TEXTCOLOR',(0,0),(-1,0),colors.black),
    ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),
    ('FONTSIZE',(0,0),(-1,-1),10),
    ('ALIGN',(0,0),(-1,-1),'CENTER'),
    ('GRID',(0,0),(-1,-1),0.5,colors.black),
    ('BOTTOMPADDING',(0,0),(-1,0),8),
    ('BACKGROUND',(0,1),(-1,-1),colors.white)]))

elements.append(table)
doc.build(elements)

print(f"\nPDF table saved in:\n{pdf_file}")
eff_table.to_latex(os.path.join(plot_dir,"Lambda_efficiency_table.tex"),index=False,float_format="%.5f",caption="Reconstruction efficiency as function of transverse momentum",label="tab:efficiency")
print("\nEfficiency table saved:")
print(eff_table)

out.Close()

print("\nDone. Spectrum extracted with RooFit.")
