"""Fill note_template.tex with the numbers of the toy run. Usage: python3 make_tex.py OUTDIR"""
import json
import sys

out = sys.argv[1]
N = json.load(open(f"{out}/numbers.json"))
D = json.load(open(f"{out}/decile_composition.json"))
cpp = json.load(open(f"{out}/cpp_check.json"))
ex = N["worked_example"]
n = N["n_candidates"]
prec = N["width_stat_precision_coeff"]

V = {}
V["NCAND"] = f"{n:,}".replace(",", "\\,")
V["PREC_COEFF"] = f"{prec:.2f}"
V["PREC_N"] = f"{prec / n ** 0.5:.3f}"
V["PREC_SCAN"] = f"{prec / 100000 ** 0.5:.3f}"
V["JAC"] = f"{N['jacobian_max_rel_err']:.1e}".replace("e-0", "\\times10^{-") + "}"
V["WIDTH_MC"] = f"{N['mass_width_MeV']['mc']:.1f}"
V["WIDTH_DATA"] = f"{N['mass_width_MeV']['data']:.1f}"
V["SIG_LO"], V["SIG_HI"] = (f"{x:.1f}" for x in N["sigma_range_MeV_5_95"])
V["SIG_MED"] = f"{N['median_sigma_MeV']['data_with_cal']:.2f}"
L = N["linearity"]
V["LIN_MEAN"] = f"{L['mean_ratio']:.5f}"
V["LIN_STD"] = f"{L['std_ratio']:.4f}"
V["LIN_EXP"] = f"{L['expected_stat_spread']:.4f}"
V["LIN_NC"] = str(L["n_candidates"])
V["LIN_NR"] = str(L["n_resamples"])
V["LIN_MEAN_ERR"] = f"{L['std_ratio'] / L['n_candidates'] ** 0.5:.4f}"
F = N["variance_fractions"]
V["F_PI_QP"] = f"{100 * F['pi']['qp']:.0f}"
V["F_K_QP"] = f"{100 * (F['K1']['qp'] + F['K2']['qp']):.0f}"
V["F_QP"] = f"{100 * N['variance_fraction_qp_total']:.0f}"
V["F_ANG"] = f"{100 * N['variance_fraction_angles_total']:.0f}"
V["F_CORR"] = f"{100 * N['variance_fraction_corr_total']:.1f}"
V["F_PI_ALL"] = f"{100 * sum(F['pi'].values()):.0f}"
P = N["pull_width"]
for k in "ABCD":
    V["PULL_" + k] = f"{P[k]:.3f}"
dec = N["pull_width_deciles"]
V["B_DEC1"] = f"{dec['B'][0]:.3f}"
V["B_DEC10"] = f"{dec['B'][9]:.3f}"
V["C_DEC_MIN"] = f"{min(dec['C']):.3f}"
V["C_DEC_MAX"] = f"{max(dec['C']):.3f}"
V["PREC_DEC"] = f"{prec / (n / 10) ** 0.5:.3f}"
V["FWD_7"] = f"{100 * D[6]['frac_pion_forward']:.0f}"
V["FWD_10"] = f"{100 * D[9]['frac_pion_forward']:.0f}"
V["CEN_12"] = f"{100 * min(D[0]['frac_pion_central'], D[1]['frac_pion_central']):.0f}"
S = N["scan"]
V["SCAN_R1"] = f"{S['pull_without_cal'][2]:.3f}"
V["SCAN_R2"] = f"{S['pull_without_cal'][4]:.3f}"
V["SCAN_R3"] = f"{S['pull_without_cal'][5]:.3f}"
V["SCAN_C_MIN"] = f"{min(S['pull_with_cal'][:5]):.3f}"
V["SCAN_C_MAX"] = f"{max(S['pull_with_cal'][:5]):.3f}"
V["SCAN_C3"] = f"{S['pull_with_cal'][5]:.3f}"
V["SCAN_C3_DEV"] = f"{(1 - S['pull_with_cal'][5]) / (prec / 100000 ** 0.5):.1f}"
V["SLOPE_R"] = f"{N['width_vs_sigma_slope']['without_cal']:.3f}"
V["SLOPE_C"] = f"{N['width_vs_sigma_slope']['with_cal']:.3f}"
V["MIGR"] = f"{100 * N['migration']['fraction_changing_decile']:.0f}"
V["MED_RATIO"] = f"{N['migration']['median_ratio_sigma_cal_over_reported']:.3f}"
V["A_DEV"] = f"{(1 - P['A']) / (prec / n ** 0.5):.1f}"
M = N["model"]
V["AR0"], V["AR1"], V["AR2"] = (f"{1e3 * x:.0f}" for x in M["a_r"])
V["CR"] = f"{1e4 * M['c_r']:.1f}"
V["ACAL0"], V["ACAL1"] = (f"{1e3 * x:.2f}" for x in M["a_cal"][:2])
V["CCAL"] = f"{1e4 * M['c_cal']:.2f}"
V["CPP_DIFF"] = f"{cpp['max_rel_diff']:.0e}".replace("e-", "\\times10^{-") + "}"

rows = []
for t in ex["tracks"]:
    var_mev2 = 1e6 * t["var_contrib_cal"]
    nm = {"K1": "$K_1$", "K2": "$K_2$", "pi": "$\\pi$"}[t["name"]]
    rows.append(f"{nm} & ${t['q']:+d}$ & {t['p']:.3f} & {t['pt']:.3f} & ${t['eta']:+.3f}$ & ${t['phi']:+.3f}$ & "
                f"{1e3 * t['sig_qp_rel_rep']:.2f} & {1e3 * t['sig_qp_rel_tot']:.2f} & "
                f"${t['J'][0]:+.3f}$ & ${t['J'][1]:+.3f}$ & ${t['J'][2]:+.3f}$ & {var_mev2:.2f} \\\\")
V["EX_ROWS"] = "\n".join(rows)
V["EX_M"] = f"{1e3 * ex['m']:.2f}"
V["EX_SR"] = f"{1e3 * ex['sigma_reported']:.3f}"
V["EX_SC"] = f"{1e3 * ex['sigma_with_cal']:.3f}"
V["EX_SC2"] = f"{1e6 * ex['sigma_with_cal'] ** 2:.2f}"

Sn = N["sensitivity"]
V["SENS_A1"] = f"{Sn['A1_mc_qp_10pc_larger']:.3f}"
V["SENS_A2"] = f"{Sn['A2_data_reported_qp_10pc_larger']:.3f}"
V["SENS_A3"] = f"{Sn['A3_data_angles_20pc_larger']:.3f}"
V["SENS_ALL"] = f"{Sn['all_hold']:.3f}"
V["SHORT2"] = f"{N['qp_shortfall_central']['2.0']:.2f}"
V["SHORT5"] = f"{N['qp_shortfall_central']['5.0']:.2f}"

tex = open("note_template.tex").read()
for k, v in V.items():
    tex = tex.replace("@@" + k + "@@", v)
left = [w for w in tex.split("@@")[1::2]]
assert not left, f"unfilled placeholders: {left}"
open(f"{out}/note.tex", "w").write(tex)
print("filled", len(V), "placeholders")
