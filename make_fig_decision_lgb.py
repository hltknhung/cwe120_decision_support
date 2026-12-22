"""Fig. 2 of the paper with LightGBM, in the paper's style (full LLNCS text width, text at about 7-8 pt).
Reads the outputs of rq4_lightgbm.py.  Run: RES=results_rq4_lgb OUT=results_rq4_lgb python make_fig_decision_lgb.py"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
RES = os.environ.get("RES", "results_rq4_lgb"); OUT = os.environ.get("OUT", RES)
costs = pd.read_csv(f"{RES}/costs_with_lightgbm.csv"); rb = pd.read_csv(f"{RES}/review_budgets_with_lightgbm.csv")
plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.3})
# (colour, line style, marker, line width, alpha); LightGBM M1 is omitted because it is dominated by LightGBM M2 and M3
sty = {"R-any": ("#999999", ":", "o", 1.0, 1), "R-copy": ("#8172B2", "-.", "o", 1.0, 1), "FF-120": ("#C44E52", ":", "o", 1.1, 1),
       "LR M1": ("#4C72B0", "-", "o", 0.9, 0.6), "LR M2": ("#DD8452", "--", "o", 0.9, 0.6), "LR M3": ("#55A868", "-", "o", 0.9, 0.6),
       "LGB M2": ("#C05A10", "--", "^", 1.3, 1), "LGB M3": ("#1B7A3A", "-", "^", 1.3, 1)}
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.0), dpi=400, gridspec_kw={"wspace": 0.28})
for name, (c, ls, mk, lw, al) in sty.items():
    d = costs[costs.policy == name].sort_values("r")
    a.plot(d.r, d.norm_cost, ls, color=c, marker=mk, ms=2.2, lw=lw, alpha=al, label=name)
a.axhline(1.0, color="grey", lw=0.6, ls=":")
a.set_xscale("log"); rs = sorted(costs.r.unique())
a.set_xticks(rs); a.set_xticklabels(["" if x == 1.5 else f"{x:g}" for x in rs]); a.minorticks_off()
a.set_ylim(0, 2.3); a.set_xlabel(r"Cost ratio $r=C_{FN}/C_{FP}$"); a.set_ylabel("Normalized cost")
a.text(0.03, 0.04, "(a) Expected cost", transform=a.transAxes, fontsize=7.5); a.grid(alpha=0.3, lw=0.4)
bud = {"LR M1": "LR M1", "LR M2": "LR M2", "LR M3": "LR M3", "LGB M2": "LGB M2", "LGB M3": "LGB M3", "Flawfinder": "FF-120"}  # FF-120 ranked by risk level
for name, key in bud.items():
    c, ls, mk, lw, al = sty[key]; d = rb[rb.config == name].sort_values("budget")
    b.plot(100 * d.budget, d.recall, ls, color=c, marker=mk, ms=2.2, lw=lw, alpha=al, label=None)
b.set_ylim(0, 1.0); b.set_xticks([0, 2, 4, 6, 8, 10]); b.set_xlabel("Functions reviewed (% of test set)"); b.set_ylabel("Recall")
b.text(0.03, 0.96, "(b) Review budget", transform=b.transAxes, fontsize=7.5, va="top"); b.grid(alpha=0.3, lw=0.4)
h, l = a.get_legend_handles_labels()   # one legend for both panels; panel (b) uses the same styles
fig.legend(h, l, ncol=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.97), handlelength=1.9, columnspacing=0.8, fontsize=5.8)
fig.savefig(f"{OUT}/fig_decision_paper.png", bbox_inches="tight", pad_inches=0.02); print("saved", f"{OUT}/fig_decision_paper.png")
