from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Research_Presentation_Full_Run_Results.pptx"
FIG = ROOT / "report_figures"
RUN = ROOT / "outputs" / "runs" / "full"
ABL = ROOT / "outputs" / "ablations"
FIG.mkdir(exist_ok=True)

NAVY = "14243A"
INK = "24364B"
MUTED = "5C6D7E"
TEAL = "087E83"
TEAL_LIGHT = "DDF1EF"
BLUE = "4875B8"
BLUE_LIGHT = "E8EFF9"
GOLD = "C98A22"
GOLD_LIGHT = "FBF0D9"
RED = "B85756"
RED_LIGHT = "F8E7E5"
BG = "F7F8FA"
WHITE = "FFFFFF"
LINE = "DCE2E8"
GREEN = "407B62"
GREEN_LIGHT = "E6F1EA"
FONT = "Aptos"
PALETTE = {"iterative": "087E83", "missforest": "4875B8", "mean_mode": "C98A22",
           "median_mode": "B85756", "mixed_knn": "687C92"}
METHOD_LABELS = {"iterative": "Iterative", "missforest": "Forest-chained",
                 "mean_mode": "Mean/mode", "median_mode": "Median/mode",
                 "mixed_knn": "Mixed KNN"}


def c(h):
    return RGBColor.from_string(h)


def chart_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 13, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#9BA8B4", "axes.labelcolor": "#24364B",
        "text.color": "#14243A", "xtick.color": "#5C6D7E", "ytick.color": "#5C6D7E",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "grid.color": "#DCE2E8",
    })


def savefig(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def make_figures():
    chart_style()
    scores = pd.read_csv(RUN / "full_scores.csv")
    paired = pd.read_csv(RUN / "tables" / "full_paired_vs_complete_reference.csv")
    native = pd.read_csv(RUN / "tables" / "full_paired_vs_native_nan.csv")
    quality = pd.read_csv(RUN / "full_imputation_quality.csv")
    quality = quality.drop_duplicates(["dataset", "fold", "mechanism", "rate", "imputer"])
    # Figure 1: matched decline relative to the complete-data reference.
    gap = paired.groupby(["dataset", "rate"], as_index=False)["macro_f1_difference_vs_complete"].mean()
    fig, ax = plt.subplots(figsize=(10.7, 4.7))
    ds_colors = {"Adult": "#087E83", "Red Wine Quality": "#B85756",
                 "Dry Bean": "#4875B8", "Breast Cancer Wisconsin": "#C98A22"}
    ds_labels = {"Adult": "Adult", "Red Wine Quality": "Red wine",
                 "Dry Bean": "Dry bean", "Breast Cancer Wisconsin": "Breast cancer"}
    for ds, g in gap.groupby("dataset"):
        g = g.sort_values("rate")
        ax.plot(g.rate * 100, g.macro_f1_difference_vs_complete, marker="o", linewidth=2.4,
                markersize=6, color=ds_colors[ds], label=ds_labels[ds])
    ax.axhline(0, color="#536273", lw=1.0, ls="--")
    ax.set_xticks([10, 20, 30, 50])
    ax.set_xlabel("Predictor cells synthetically masked (%)")
    ax.set_ylabel("Paired Macro-F1 difference vs complete-data reference")
    ax.set_title("Prediction performance declines as the missingness rate rises")
    ax.grid(axis="y", alpha=0.65)
    ax.legend(frameon=False, ncol=4, loc="lower left")
    savefig(fig, "macro_f1_gap_by_rate")

    # Figure 2: win count and average paired loss for the five explicit methods.
    cond = pd.read_csv(RUN / "tables" / "full_summary_by_condition.csv")
    cond = cond[(cond.rate > 0) & cond.imputer.isin(METHOD_LABELS)]
    winners = cond.loc[cond.groupby(["dataset", "mechanism", "rate", "model"]).macro_f1_mean.idxmax()]
    win_count = winners.imputer.value_counts().reindex(METHOD_LABELS, fill_value=0)
    delta = paired.groupby("strategy").macro_f1_difference_vs_complete.mean().reindex(METHOD_LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    methods = list(METHOD_LABELS)
    labels = [METHOD_LABELS[m] for m in methods]
    colors = [f"#{PALETTE[m]}" for m in methods]
    axes[0].barh(labels[::-1], win_count.reindex(methods[::-1]).values, color=colors[::-1], height=0.68)
    axes[0].set_title("Highest mean Macro-F1")
    axes[0].set_xlabel("Configurations won (of 192)")
    axes[0].set_xlim(0, 100)
    for y, m in enumerate(methods[::-1]):
        axes[0].text(win_count[m] + 2, y, str(int(win_count[m])), va="center", color="#24364B", fontsize=9)
    axes[0].grid(axis="x", alpha=0.65)
    axes[1].barh(labels[::-1], delta.reindex(methods[::-1]).values, color=colors[::-1], height=0.68)
    axes[1].axvline(0, color="#536273", lw=1)
    axes[1].set_title("Mean paired difference vs complete")
    axes[1].set_xlabel("Macro-F1 difference (all paired conditions)")
    axes[1].grid(axis="x", alpha=0.65)
    fig.suptitle("Iterative and forest-chained methods led overall, with dataset-specific variation", y=1.04, fontsize=14)
    fig.tight_layout()
    savefig(fig, "method_performance_summary")

    # Figure 3: XGBoost native NaN reference versus explicit imputation.
    nd = native.groupby(["dataset", "strategy"], as_index=False).macro_f1_difference.mean()
    datasets = ["Adult", "Breast Cancer Wisconsin", "Dry Bean", "Red Wine Quality"]
    methods = list(METHOD_LABELS)
    fig, axes = plt.subplots(1, 4, figsize=(12.2, 4.25), sharex=True, sharey=True)
    for ax, ds in zip(axes, datasets):
        sub = nd[nd.dataset == ds].set_index("strategy").reindex(methods)
        ys = np.arange(len(methods))
        ax.barh(ys, sub.macro_f1_difference, color=[f"#{PALETTE[m]}" for m in methods], height=0.66)
        ax.axvline(0, color="#536273", lw=1)
        ax.set_yticks(ys, [METHOD_LABELS[m] for m in methods])
        ax.invert_yaxis()
        ax.set_title(ds.replace("Breast Cancer Wisconsin", "Breast cancer"))
        ax.grid(axis="x", alpha=0.6)
    axes[0].set_ylabel("Explicit XGBoost preprocessing")
    fig.supxlabel("Paired Macro-F1 difference vs native-NaN XGBoost")
    fig.suptitle("Native-NaN XGBoost was competitive; the direction depended on the dataset", y=1.04, fontsize=14)
    fig.tight_layout()
    savefig(fig, "xgboost_native_vs_imputation")

    # Figure 4: Adult categorical reconstruction on unique test masks.
    adult = quality[(quality.dataset == "Adult") & quality.categorical_accuracy.notna()]
    cat = adult.groupby(["rate", "imputer"]).categorical_accuracy.mean().reset_index()
    fig, ax = plt.subplots(figsize=(9.6, 4.5))
    for method in ["iterative", "missforest", "mixed_knn", "mean_mode"]:
        sub = cat[cat.imputer == method].sort_values("rate")
        ax.plot(sub.rate * 100, sub.categorical_accuracy, marker="o", lw=2.2,
                color=f"#{PALETTE[method]}", label=METHOD_LABELS[method])
    ax.set_xticks([10, 20, 30, 50])
    ax.set_ylim(0.4, 0.82)
    ax.set_xlabel("Predictor cells synthetically masked (%)")
    ax.set_ylabel("Exact recovery accuracy on hidden categories")
    ax.set_title("Adult: chained methods recovered hidden categories better than mode fill")
    ax.grid(axis="y", alpha=0.65)
    ax.legend(frameon=False, ncol=4)
    savefig(fig, "adult_categorical_recovery")

    # Figure 5: paired indicator gains by dataset and predictor model.
    gains = pd.read_csv(ABL / "tables" / "indicator_ablation_paired_differences.csv")
    ind = gains.groupby(["dataset", "model"]).macro_f1_gain_with_indicators.mean().reset_index()
    fig, ax = plt.subplots(figsize=(8.8, 4.45))
    dsets = ["Adult", "Breast Cancer Wisconsin"]
    xs = np.arange(2)
    width = 0.32
    for i, model in enumerate(["logistic_regression", "random_forest"]):
        vals = [float(ind[(ind.dataset == ds) & (ind.model == model)].macro_f1_gain_with_indicators.iloc[0]) for ds in dsets]
        ax.bar(xs + (i - 0.5) * width, vals, width, label=model.replace("_", " ").title(),
               color=["#087E83", "#4875B8"][i])
    ax.axhline(0, color="#536273", lw=1)
    ax.set_xticks(xs, ["Adult", "Breast cancer"])
    ax.set_ylabel("Paired Macro-F1 gain with indicators")
    ax.set_title("Missingness indicators helped Adult, but not consistently across datasets")
    ax.grid(axis="y", alpha=0.65)
    ax.legend(frameon=False)
    savefig(fig, "indicator_ablation_effect")

    # Figure 6: median total time per prediction evaluation, robust to long tails.
    runtime = scores[(scores.rate > 0) & scores.status.eq("ok")].groupby("imputer").total_seconds.median()
    runtime = runtime.sort_values()
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    labels = [METHOD_LABELS.get(m, "Native-NaN XGBoost") for m in runtime.index]
    cols = [f"#{PALETTE.get(m, '687C92')}" for m in runtime.index]
    ax.barh(labels, runtime.values, color=cols, height=0.66)
    ax.set_xlabel("Median total seconds per fold-level score row (log scale)")
    ax.set_xscale("log")
    ax.set_title("Forest-chained imputation had the largest median per-evaluation cost")
    ax.grid(axis="x", alpha=0.65, which="both")
    for y, val in enumerate(runtime.values):
        ax.text(val * 1.04, y, f"{val:.2f}s", va="center", fontsize=9)
    savefig(fig, "runtime_median_by_method")


prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)


def textbox(slide, x, y, w, h, text, size=16, color=INK, bold=False,
            align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, margin=0.03, italic=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    p.space_after = Pt(0)
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = c(color)
    return box


def rect(slide, x, y, w, h, fill=WHITE, outline=LINE, rounded=True):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                                   Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = c(fill)
    shape.line.color.rgb = c(outline)
    shape.line.width = Pt(0.8)
    return shape


def line(slide, x1, y1, x2, y2, color=LINE, width=1):
    sh = slide.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    sh.line.color.rgb = c(color)
    sh.line.width = Pt(width)


def pill(slide, x, y, w, text, fill=TEAL_LIGHT, color=TEAL):
    rect(slide, x, y, w, 0.33, fill, fill)
    textbox(slide, x + 0.05, y + 0.01, w - 0.1, 0.28, text, 10.5, color, True,
            align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=0)


def footer(slide, n, source=""):
    line(slide, 0.62, 7.12, 12.73, 7.12, LINE, 0.7)
    if source:
        textbox(slide, 0.66, 7.16, 10.9, 0.17, source, 8.5, MUTED, margin=0)
    textbox(slide, 12.12, 7.15, 0.55, 0.2, f"{n:02d}", 9, MUTED, True, align=PP_ALIGN.RIGHT, margin=0)


def base(title, subtitle="", source=""):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = c(BG)
    textbox(slide, 0.63, 0.35, 12.0, 0.55, title, 28, NAVY, True)
    if subtitle:
        textbox(slide, 0.66, 0.96, 12.0, 0.35, subtitle, 13, MUTED)
    footer(slide, len(prs.slides), source)
    return slide


def card(slide, x, y, w, h, title, body, accent=TEAL, fill=WHITE, body_size=14):
    rect(slide, x, y, w, h, fill, LINE)
    rect(slide, x, y, 0.075, h, accent, accent, False)
    textbox(slide, x + 0.22, y + 0.18, w - 0.4, 0.4, title, 16, NAVY, True)
    textbox(slide, x + 0.22, y + 0.68, w - 0.4, h - 0.82, body, body_size, INK)


def picture(slide, path, x, y, w):
    slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w))


def bullets(slide, x, y, w, lines, size=15, color=INK, gap=0.72):
    for i, item in enumerate(lines):
        yy = y + i * gap
        pill(slide, x, yy + 0.04, 0.42, f"{i+1:02d}", TEAL_LIGHT, TEAL)
        textbox(slide, x + 0.62, yy, w - 0.65, gap - 0.1, item, size, color, valign=MSO_ANCHOR.MIDDLE)


def build_slides():
    # 1 — title
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = c(NAVY)
    rect(s, 9.0, 0, 4.333, 7.5, "1C334C", "1C334C", False)
    for r in range(6):
        for col in range(5):
            missing = (r * 3 + col * 2) % 5 == 0 or (r == 4 and col in (1, 3))
            rect(s, 9.65 + col * 0.58, 1.38 + r * 0.59, 0.39, 0.39,
                 TEAL if missing else "2B4865", TEAL if missing else "2B4865")
    textbox(s, 0.82, 0.68, 7.7, 0.35, "FULL EXPERIMENT RESULTS • ACADEMIC PRESENTATION", 11, "9FD8D4", True)
    textbox(s, 0.82, 1.38, 7.8, 1.45, "Missing Data Mechanisms\nand Imputation Strategies", 32, WHITE, True)
    textbox(s, 0.85, 3.08, 7.45, 0.94,
            "Effects on machine-learning predictive performance, reconstruction, and cost", 19, "DCE7F0")
    line(s, 0.86, 4.42, 6.0, 4.42, TEAL, 2.2)
    textbox(s, 0.86, 4.72, 7.15, 0.63,
            "Four datasets • Four mechanisms • 10%–50% missingness", 15, "DCE7F0")
    pill(s, 0.86, 5.66, 2.3, "FULL RUN COMPLETED", GREEN_LIGHT, GREEN)
    textbox(s, 0.86, 6.57, 7.6, 0.32,
            "Presenter: [Your name]   |   Machine Learning   |   December 2026", 10.5, "B4C2D1")
    textbox(s, 9.6, 5.72, 3.05, 0.74, "OBSERVED DATA\n+ CONTROLLED MASKS", 12, WHITE, True, align=PP_ALIGN.CENTER)

    # 2 — problem and purpose
    s = base("The problem: missingness can change what a model learns",
             "Filling blanks is a modeling decision whose impact can depend on why values are missing.")
    card(s, 0.8, 1.55, 3.77, 2.12, "Incomplete predictors",
         "Operational and survey datasets often have missing feature values; removing rows can waste data.", TEAL)
    card(s, 4.78, 1.55, 3.77, 2.12, "Different mechanisms",
         "Random, observed-driver, and value-dependent missingness remove information in different ways.", BLUE)
    card(s, 8.76, 1.55, 3.77, 2.12, "Different objectives",
         "Reconstructing a hidden value well does not guarantee the best prediction or the lowest runtime.", GOLD)
    rect(s, 0.8, 4.12, 11.73, 1.55, NAVY, NAVY)
    textbox(s, 1.08, 4.39, 1.9, 0.35, "PURPOSE", 12, "9FD8D4", True)
    textbox(s, 2.88, 4.31, 9.2, 0.95,
            "Test how mechanism and rate affect prediction, recovery of deliberately hidden values, and computational cost across established strategies.",
            20, WHITE, True, valign=MSO_ANCHOR.MIDDLE)
    textbox(s, 0.88, 6.02, 11.5, 0.4,
            "Research problem: no single missing-data strategy is expected to be best for every dataset and model.", 15, MUTED, True)

    # 3 — RQs
    s = base("Research questions answered by the experiment", "The design provides matched fold-level evidence for each question.")
    qs = [
        "Does the missingness mechanism change which handling strategy performs best?",
        "How does increasing missingness from 10% to 50% affect Macro-F1?",
        "Do iterative and forest-chained imputers improve on mean/mode and median/mode?",
        "Can XGBoost's native handling of numeric NaNs compete with imputation?",
        "Do missingness indicators or multiple stochastic completions help in selected cases?",
    ]
    bullets(s, 0.94, 1.5, 11.3, qs, 15, INK, 0.92)

    # 4 — datasets
    s = base("Datasets span task type, scale, and feature composition", "All targets are classification tasks in this experiment.",
             "Data sources: UCI Machine Learning Repository; see references in final slide.")
    cols = [(0.87, 2.7, "DATASET"), (3.72, 1.05, "N"), (4.92, 2.3, "FEATURES"),
            (7.42, 2.0, "TARGET"), (9.62, 2.45, "ROLE")]
    for x, w, label in cols:
        textbox(s, x, 1.48, w, 0.28, label, 10, MUTED, True)
    rows = [
        ("Breast Cancer Wisconsin\n(Diagnostic)", "569", "30 numeric", "Benign / malignant", "Small binary task"),
        ("Red Wine Quality", "1,599", "11 numeric", "Quality ≥6 / <6", "Binary; duplicates"),
        ("Dry Bean", "13,611", "16 numeric", "7 bean classes", "Multiclass"),
        ("Adult Census Income", "48,842", "6 numeric +\n8 categorical", "Income ≤50K / >50K", "Mixed type; natural '?'"),
    ]
    for i, row in enumerate(rows):
        y = 1.85 + i * 0.93
        rect(s, 0.78, y, 11.76, 0.78, WHITE, LINE)
        xs = [0.96, 3.72, 4.92, 7.42, 9.62]
        ws = [2.52, 1.0, 2.28, 2.0, 2.45]
        for j, (x, w, val) in enumerate(zip(xs, ws, row)):
            textbox(s, x, y + 0.1, w, 0.58, val, 12 if j else 12.2, NAVY if j == 0 else INK,
                    j == 0, valign=MSO_ANCHOR.MIDDLE)
    rect(s, 0.86, 5.92, 11.53, 0.6, GOLD_LIGHT, GOLD_LIGHT)
    textbox(s, 1.08, 6.04, 11.1, 0.34,
            "Adult's 6,465 original '?' cells remain missing; they are excluded from synthetic masking and recovery scores.", 12.5, INK, True)

    # 5 — design / masks
    s = base("Experimental design: controlled missingness", "The outcome is never masked or used to create missingness masks.")
    mech = [
        ("MCAR", "Equal chance for every eligible predictor cell.", TEAL, TEAL_LIGHT),
        ("MAR", "Risk depends on an observed driver; that driver stays visible.", BLUE, BLUE_LIGHT),
        ("Threshold MNAR", "Preferentially hides high or low feature values.", GOLD, GOLD_LIGHT),
        ("Self-logistic MNAR", "Risk changes smoothly with the value itself.", RED, RED_LIGHT),
    ]
    for i, (name, body, ac, fill) in enumerate(mech):
        x = 0.83 + (i % 2) * 6.03
        y = 1.5 + (i // 2) * 1.55
        rect(s, x, y, 5.63, 1.22, WHITE, LINE)
        pill(s, x + 0.2, y + 0.17, 1.72, name, fill, ac)
        textbox(s, x + 2.1, y + 0.16, 3.25, 0.79, body, 13.2, INK, valign=MSO_ANCHOR.MIDDLE)
    textbox(s, 0.92, 4.94, 1.95, 0.34, "MASKING RATES", 11, MUTED, True)
    for i, rate in enumerate(["10%", "20%", "30%", "50%"]):
        pill(s, 3.08 + i * 1.72, 4.84, 1.34, rate, BLUE_LIGHT, BLUE)
    rect(s, 0.86, 5.64, 11.52, 0.78, GREEN_LIGHT, GREEN_LIGHT)
    textbox(s, 1.1, 5.79, 11.0, 0.45,
            "Repeated stratified grouped 5-fold CV × 2 repeats = 10 evaluation folds per dataset; exact requested mask sizes; same masks shared across methods.",
            13, GREEN, True, valign=MSO_ANCHOR.MIDDLE)

    # 6 — methods & metrics
    s = base("Methods compared and what is measured", "Five explicit imputation methods plus a native-NaN XGBoost comparison.")
    methods = [
        ("Simple", "Mean/mode and median/mode"),
        ("Neighbor", "Mixed Gower-style KNN; k=5"),
        ("Chained", "Iterative single imputation"),
        ("Forest", "MissForest-style chained ExtraTrees"),
        ("Native NaN", "XGBoost numeric NaNs passed directly"),
    ]
    for i, (name, body) in enumerate(methods):
        y = 1.45 + i * 0.72
        pill(s, 0.9, y + 0.04, 1.23, name, TEAL_LIGHT if i < 4 else GOLD_LIGHT, TEAL if i < 4 else GOLD)
        textbox(s, 2.34, y, 4.45, 0.48, body, 14, INK, valign=MSO_ANCHOR.MIDDLE)
    rect(s, 7.28, 1.48, 5.04, 4.39, NAVY, NAVY)
    textbox(s, 7.64, 1.82, 4.35, 0.36, "PREDICTORS + METRICS", 12, "9FD8D4", True)
    textbox(s, 7.64, 2.35, 4.28, 0.7, "Logistic Regression\nRandom Forest\nXGBoost", 16, WHITE, True)
    line(s, 7.62, 3.42, 11.9, 3.42, "536A82", 0.9)
    textbox(s, 7.64, 3.68, 4.28, 1.78,
            "Prediction: Macro-F1 (primary), balanced accuracy, ROC-AUC\n\nRecovery: numeric MAE/RMSE/scaled RMSE; categorical exact accuracy\n\nEfficiency: imputer + model stage runtimes",
            12.6, "DCE7F0")
    textbox(s, 0.96, 5.57, 5.95, 0.62,
            "HyperImpute excluded: its current transform path refits on supplied data, risking held-out fold leakage.", 11.5, MUTED)

    # 7 — pipeline
    s = base("Pipeline and safeguards", "All learned transformations are fitted on the training fold only.")
    steps = [
        ("1", "Load + audit", "Types, targets, duplicates"), ("2", "Grouped folds", "Keep identical predictors together"),
        ("3", "Mask predictors", "Mechanism × rate; same masks for all"), ("4", "Fit imputer", "Training predictors only"),
        ("5", "Predict + score", "Test labels and hidden values"), ("6", "Summarize", "Paired comparisons + figures"),
    ]
    coords = [(0.84,1.68),(4.56,1.68),(8.28,1.68),(8.28,4.12),(4.56,4.12),(0.84,4.12)]
    for (num, head, body), (x,y) in zip(steps, coords):
        rect(s, x, y, 3.08, 1.54, WHITE, LINE)
        pill(s, x + 0.18, y + 0.17, 0.42, num, TEAL_LIGHT, TEAL)
        textbox(s, x + 0.73, y + 0.13, 2.13, 0.36, head, 15, NAVY, True)
        textbox(s, x + 0.22, y + 0.66, 2.64, 0.65, body, 12.6, INK)
    for xy in [(3.98,2.45,4.35,2.45),(7.7,2.45,8.08,2.45),(9.82,3.34,9.82,3.98),
               (8.07,4.91,7.71,4.91),(4.35,4.91,3.98,4.91)]:
        line(s, *xy, TEAL, 1.5)
    rect(s, 0.87, 6.12, 11.48, 0.56, GREEN_LIGHT, GREEN_LIGHT)
    textbox(s, 1.06, 6.23, 11.1, 0.32,
            "Test values place known synthetic masks and score recovery only; they do not fit the imputer or model.", 12, GREEN, True)

    # 8 — completed outputs
    s = base("Full run completed; outputs are reproducible and saved", "640 / 640 dataset–fold–mechanism–rate blocks completed; every prediction row status is OK.")
    stats = [("10,360", "prediction score rows"), ("5,170", "raw imputation-quality rows"),
             ("320", "indicator ablation rows"), ("80", "multiple-imputation rows")]
    for i, (value, label) in enumerate(stats):
        x = 0.85 + (i % 2) * 3.02
        y = 1.5 + (i // 2) * 1.23
        rect(s, x, y, 2.7, 0.93, WHITE, LINE)
        textbox(s, x + 0.13, y + 0.13, 2.44, 0.39, value, 23, TEAL, True, align=PP_ALIGN.CENTER)
        textbox(s, x + 0.13, y + 0.56, 2.44, 0.24, label, 10.5, MUTED, align=PP_ALIGN.CENTER)
    rect(s, 7.14, 1.5, 5.22, 3.35, NAVY, NAVY)
    textbox(s, 7.5, 1.83, 4.48, 0.36, "OUTPUT MAP", 12, "9FD8D4", True)
    textbox(s, 7.5, 2.35, 4.5, 2.18,
            "outputs/runs/full/full_scores.csv\nFold-level predictive performance + time\n\noutputs/runs/full/tables/\nCondition summaries, paired comparisons\n\noutputs/runs/full/figures/\nOriginal PNG/PDF result figures\n\noutputs/ablations/\nIndicator + multiple-completion outputs",
            12.2, WHITE)
    rect(s, 0.86, 4.52, 5.93, 0.86, GOLD_LIGHT, GOLD_LIGHT)
    textbox(s, 1.05, 4.65, 5.58, 0.57,
            "Integrity note: quality CSV has 5,170 rows but 3,200 unique mask–fold–imputer conditions. Repeated recovery metrics were counted once in summaries; timing remains in score rows.",
            11.5, INK, True, valign=MSO_ANCHOR.MIDDLE)
    textbox(s, 0.95, 5.82, 11.4, 0.6,
            "Full grid runtime: 458.8 minutes. All 320 indicator and 80 multiple-imputation rows completed successfully.", 14, MUTED, True)

    # 9 — rate result
    s = base("Finding 1: increasing missingness reduced predictive performance", "Paired Macro-F1 difference vs no additional simulated masking; Adult retains its natural '?' values.",
             "Source: full_paired_vs_complete_reference.csv; average over methods, models, mechanisms, and 10 folds.")
    picture(s, FIG / "macro_f1_gap_by_rate.png", 1.55, 1.48, 10.25)
    rect(s, 0.9, 6.15, 11.4, 0.58, BLUE_LIGHT, BLUE_LIGHT)
    textbox(s, 1.1, 6.27, 11.0, 0.31,
            "At 50% missingness the average paired loss was −0.103 Macro-F1 for Adult and −0.096 for Red Wine; WDBC was least affected (−0.026).",
            12.4, BLUE, True)

    # 10 — method comparisons
    s = base("Finding 2: iterative and forest-chained methods led, but no method won everywhere", "Two descriptive views of the five explicit imputers; all results are paired at matched conditions.",
             "Source: full_summary_by_condition.csv and paired complete-reference comparisons.")
    picture(s, FIG / "method_performance_summary.png", 1.42, 1.52, 10.5)
    rect(s, 0.92, 5.9, 11.35, 0.72, TEAL_LIGHT, TEAL_LIGHT)
    textbox(s, 1.12, 6.03, 10.96, 0.44,
            "Iterative was best in 80/192 conditions and forest-chained in 59/192; their mean losses vs complete data were both about −0.028.",
            13, TEAL, True, valign=MSO_ANCHOR.MIDDLE)

    # 11 — native xgb
    s = base("Finding 3: native-NaN XGBoost was a competitive baseline", "Bars show explicit-imputation XGBoost minus native-NaN XGBoost Macro-F1; negative means native-NaN scored higher.",
             "Source: paired XGBoost rows in full_paired_vs_native_nan.csv; 640 matched comparisons per imputer.")
    picture(s, FIG / "xgboost_native_vs_imputation.png", 0.67, 1.52, 12.0)
    textbox(s, 0.94, 5.95, 11.6, 0.72,
            "Across all datasets, the native baseline led by small margins on average (iterative −0.0016; forest-chained −0.0025). Iterative/forest imputation did better on average for Breast Cancer and Dry Bean.",
            13, INK, True)

    # 12 — reconstruction
    s = base("Finding 4: recovery quality and prediction quality are different outcomes", "Adult categorical recovery illustrates how an imputer can restore values differently from its predictive ranking.",
             "Source: full_imputation_quality.csv; unique dataset/fold/mechanism/rate/imputer observations.")
    picture(s, FIG / "adult_categorical_recovery.png", 2.09, 1.53, 9.15)
    rect(s, 0.92, 5.93, 11.4, 0.69, GOLD_LIGHT, GOLD_LIGHT)
    textbox(s, 1.11, 6.05, 10.98, 0.42,
            "At 10% masking, iterative/forest-chained recovered ≈0.764 of hidden categories vs 0.577 for mode; at 50%, recovery fell to ≈0.59 vs 0.46.",
            12.8, INK, True, valign=MSO_ANCHOR.MIDDLE)

    # 13 — ablations
    s = base("Finding 5: indicators and multiple completion helped only in selected settings", "Targeted ablations: Adult and Breast Cancer Wisconsin, 30% MCAR or self-logistic MNAR.",
             "Source: indicator_ablation_paired_differences.csv and mice_ablation.csv; differences are descriptive.")
    picture(s, FIG / "indicator_ablation_effect.png", 0.78, 2.05, 6.35)
    card(s, 7.35, 1.8, 4.98, 1.72, "Indicator result",
         "Indicators gained about +0.007 Macro-F1 in Adult; effects were near zero or negative in Breast Cancer, especially for Logistic Regression.", TEAL, TEAL_LIGHT, 13)
    card(s, 7.35, 3.88, 4.98, 1.9, "Five stochastic completions",
         "MICE-style pooling modestly helped Adult Random Forest (+0.006 to +0.008), but did not improve WDBC overall. Mean paired change vs single forest imputation was −0.0017.", BLUE, BLUE_LIGHT, 12.5)

    # 14 — runtime
    s = base("Efficiency trade-off: advanced imputation can cost more", "Median total seconds per fold-level prediction row, across all scored datasets and models.",
             "Source: full_scores.csv; median is reported to reduce the influence of long-tail runs.")
    picture(s, FIG / "runtime_median_by_method.png", 2.15, 1.54, 9.1)
    textbox(s, 1.02, 5.95, 11.2, 0.55,
            "Median totals: simple fill ≈0.31s, iterative ≈0.47s, mixed KNN ≈1.49s, forest-chained ≈5.42s per evaluation. Five-completion Adult ablation averaged ≈266s for fit + transform.",
            13.2, NAVY, True)

    # 15 — answers and synthesis
    s = base("What can we answer from this experiment?", "Conclusions are specific to these data, mechanisms, model implementations, and masking design.")
    answers = [
        ("RQ1", "Yes. Mechanism changed the average impact and method ranking; threshold-MNAR showed the largest pooled loss, close to MAR."),
        ("RQ2", "Yes. Mean paired loss grew from −0.009 at 10% to −0.069 at 50% across the full design."),
        ("RQ3", "Often. Iterative and forest-chained led most frequently; simple mean/mode still led some Adult tree-model conditions."),
        ("RQ4", "Yes. Native-NaN XGBoost was competitive overall; explicit methods had dataset-dependent wins."),
        ("RQ5", "Sometimes. Indicators helped Adult, not WDBC; multiple completion helped some Adult RF conditions but not consistently."),
    ]
    for i, (tag, text) in enumerate(answers):
        y = 1.42 + i * 0.94
        pill(s, 0.94, y + 0.1, 0.72, tag, TEAL_LIGHT, TEAL)
        rect(s, 1.9, y, 10.38, 0.74, WHITE, LINE)
        textbox(s, 2.14, y + 0.08, 9.9, 0.58, text, 13.1, INK, valign=MSO_ANCHOR.MIDDLE)

    # 16 — limitations
    s = base("Limits on interpretation", "The results compare controlled synthetic masks; they do not identify real-world missingness mechanisms.")
    card(s, 0.85, 1.55, 5.65, 3.8, "What is supported",
         "• Within-design paired comparisons\n• Dataset-specific patterns across four benchmarks\n• Prediction, reconstruction, and runtime trade-offs\n• Reproducible condition-level outputs", GREEN, GREEN_LIGHT, 14)
    card(s, 6.82, 1.55, 5.65, 3.8, "What is not supported",
         "• A universal best imputer\n• Generalization to all real-world tables\n• Causal claims about missingness\n• Formal significance from overlapping repeated folds\n• HyperImpute comparison (excluded for leakage risk)", GOLD, GOLD_LIGHT, 14)
    rect(s, 0.88, 5.78, 11.5, 0.65, NAVY, NAVY)
    textbox(s, 1.1, 5.91, 11.0, 0.38,
            "Use the confidence intervals as descriptive fold summaries; repeated CV folds are not independent datasets.", 13, WHITE, True)

    # 17 — references
    s = base("Selected references", "Dataset sources and foundational imputation references.")
    refs = [
        "Wolberg et al. Breast Cancer Wisconsin (Diagnostic). UCI ML Repository, dataset 17. doi:10.24432/C5DW2B.",
        "Cortez et al. (2009). Modeling wine preferences by data mining from physicochemical properties. Decision Support Systems, 47(4), 547–553.",
        "Koklu & Ozkan (2020). Multiclass classification of dry beans using computer vision and machine learning. Computers and Electronics in Agriculture, 174, 105507.",
        "Kohavi (1996). Scaling up the accuracy of Naive-Bayes classifiers: a decision-tree hybrid. (Adult benchmark.)",
        "Little & Rubin (2019). Statistical Analysis with Missing Data (3rd ed.). Wiley.",
        "van Buuren & Groothuis-Oudshoorn (2011). mice: Multivariate Imputation by Chained Equations in R. Journal of Statistical Software, 45(3).",
        "Stekhoven & Bühlmann (2012). MissForest—non-parametric missing value imputation for mixed-type data. Bioinformatics, 28(1), 112–118.",
    ]
    for i, text in enumerate(refs):
        y = 1.46 + i * 0.67
        pill(s, 0.91, y + 0.08, 0.45, f"{i+1}", BLUE_LIGHT, BLUE)
        textbox(s, 1.61, y, 10.87, 0.58, text, 11.4, INK)
    textbox(s, 0.97, 6.33, 11.3, 0.34,
            "UCI records: archive.ics.uci.edu/dataset/17 (WDBC), /186 (Wine), /2 (Adult), /602 (Dry Bean).", 10.2, MUTED, italic=True)

    # 18 — Q&A
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = c(NAVY)
    textbox(s, 0.95, 1.12, 3.5, 0.32, "CONCLUSION", 12, "9FD8D4", True)
    textbox(s, 0.95, 1.8, 10.8, 1.45,
            "Missing-data handling should be evaluated as part of the predictive workflow—not selected from reconstruction accuracy alone.",
            30, WHITE, True)
    line(s, 0.97, 3.7, 6.1, 3.7, TEAL, 2.2)
    textbox(s, 0.98, 4.08, 10.5, 0.72,
            "Results show clear rate effects, context-dependent method rankings, and measurable cost trade-offs.", 19, "DCE7F0")
    textbox(s, 0.98, 5.64, 6.2, 0.62, "Questions & discussion", 25, "9FD8D4", True)
    textbox(s, 0.98, 6.52, 9.0, 0.32,
            "Study outputs and full analysis: RESULTS_REPORT.md", 11, "B4C2D1")


if __name__ == "__main__":
    make_figures()
    build_slides()
    prs.save(OUT)
    print(f"Saved {OUT.name}: {len(prs.slides)} slides")
    print(f"Saved result figures in {FIG}")
