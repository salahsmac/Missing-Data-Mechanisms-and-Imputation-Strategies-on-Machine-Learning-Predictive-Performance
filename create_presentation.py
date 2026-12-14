from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt
from pptx.enum.dml import MSO_THEME_COLOR


OUT = "Research_Presentation_Missing_Data_Study.pptx"
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

# Restrained academic palette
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


def rgb(h):
    return RGBColor.from_string(h)


def set_bg(slide, color=BG):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb(color)


def textbox(slide, x, y, w, h, text, size=18, color=INK, bold=False,
            font=FONT, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP,
            margin=0.02, italic=False, fit=True):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(margin)
    tf.margin_right = Inches(margin)
    tf.margin_top = Inches(margin)
    tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    p.space_after = Pt(0)
    r = p.add_run()
    r.text = text
    r.font.name = font
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = rgb(color)
    return box


def rect(slide, x, y, w, h, fill=WHITE, line=LINE, radius=True):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(fill)
    sh.line.color.rgb = rgb(line)
    sh.line.width = Pt(0.8)
    return sh


def line(slide, x1, y1, x2, y2, color=LINE, width=1.3, arrow=False):
    sh = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    sh.line.color.rgb = rgb(color)
    sh.line.width = Pt(width)
    return sh


def pill(slide, x, y, w, text, fill=TEAL_LIGHT, color=TEAL):
    rect(slide, x, y, w, 0.34, fill, fill, True)
    textbox(slide, x + 0.06, y + 0.015, w - 0.12, 0.27, text, 10.5, color, True,
            align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)


def footer(slide, n, source=""):
    line(slide, 0.58, 7.12, 12.76, 7.12, LINE, 0.7)
    if source:
        textbox(slide, 0.65, 7.16, 10.7, 0.18, source, 8.5, MUTED)
    textbox(slide, 12.15, 7.16, 0.55, 0.18, f"{n:02d}", 9, MUTED, True, align=PP_ALIGN.RIGHT)


def base(title, subtitle=None, source=""):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(s)
    textbox(s, 0.62, 0.36, 12.1, 0.58, title, 29, NAVY, True)
    if subtitle:
        textbox(s, 0.65, 0.98, 12.0, 0.36, subtitle, 13.5, MUTED)
    footer(s, len(prs.slides), source)
    return s


def card(slide, x, y, w, h, heading, body, accent=TEAL, fill=WHITE,
         heading_size=17, body_size=13.5):
    rect(slide, x, y, w, h, fill, LINE, True)
    rect(slide, x, y, 0.08, h, accent, accent, False)
    textbox(slide, x + 0.22, y + 0.18, w - 0.4, 0.42, heading, heading_size, NAVY, True)
    textbox(slide, x + 0.22, y + 0.69, w - 0.42, h - 0.82, body, body_size, INK)


def add_bullet(tf, text, size=15, color=INK, bold_prefix=None, space=7):
    p = tf.add_paragraph()
    p.text = "•  " + text
    p.font.name = FONT
    p.font.size = Pt(size)
    p.font.color.rgb = rgb(color)
    p.space_after = Pt(space)
    p.level = 0
    return p


# 1 — title
s = prs.slides.add_slide(prs.slide_layouts[6])
set_bg(s, NAVY)
rect(s, 9.05, 0, 4.28, 7.5, "1C334C", "1C334C", False)
# Abstract missingness grid, deliberately non-data artwork
for r in range(6):
    for c in range(5):
        x, y = 9.75 + c * 0.56, 1.45 + r * 0.58
        missing = (r * 3 + c * 2) % 5 == 0 or (r == 4 and c in (1, 3))
        rect(s, x, y, 0.38, 0.38, TEAL if missing else "2B4865", TEAL if missing else "2B4865", True)
textbox(s, 0.82, 0.72, 7.7, 0.36, "MACHINE LEARNING RESEARCH PRESENTATION", 11, "9FD8D4", True)
textbox(s, 0.82, 1.55, 7.8, 1.65, "Missing Data Mechanisms\nand Imputation Strategies", 34, WHITE, True)
textbox(s, 0.85, 3.48, 7.2, 0.9,
        "How missingness patterns and handling choices shape predictive performance", 21, "DCE7F0")
line(s, 0.86, 4.78, 6.2, 4.78, TEAL, 2.2)
textbox(s, 0.85, 5.03, 6.5, 0.72,
        "A controlled comparison across four tabular datasets", 16, "DCE7F0")
textbox(s, 0.85, 6.34, 7.5, 0.35,
        "Presenter: [Your name]     Course: Machine Learning     Date: December 2026", 11, "B4C2D1")
textbox(s, 9.7, 5.95, 2.95, 0.68, "OBSERVED DATA\n+ CONTROLLED MASKS", 12, WHITE, True, align=PP_ALIGN.CENTER)

# 2 — problem
s = base("The research problem", "Predictive systems often receive incomplete predictors, yet the consequences depend on why values are absent.")
card(s, 0.75, 1.65, 3.78, 2.16, "Incomplete predictors",
     "Real tabular data can contain missing fields. Many workflows fill them with a default without checking whether that choice changes model behavior.", TEAL)
card(s, 4.78, 1.65, 3.78, 2.16, "Mechanism matters",
     "Missing completely at random, driven by observed variables, or driven by the value itself can produce different information loss.", BLUE)
card(s, 8.81, 1.65, 3.78, 2.16, "One score is not enough",
     "An imputer can reconstruct values well but still produce weaker predictions—or consume much more computation.", GOLD)
rect(s, 0.75, 4.25, 11.84, 1.55, NAVY, NAVY, True)
textbox(s, 1.05, 4.53, 2.05, 0.5, "PROBLEM", 12, "9FD8D4", True)
textbox(s, 3.0, 4.48, 9.1, 0.84,
        "There is no universal answer to which missing-data strategy is best for prediction across mechanisms, data types, and missingness rates.", 22, WHITE, True, valign=MSO_ANCHOR.MIDDLE)
textbox(s, 0.86, 6.16, 11.7, 0.42,
        "This study makes the comparison controlled: methods face the same folds and the same simulated masks.", 14, MUTED)

# 3 — purpose/objectives
s = base("Purpose and objectives", "The study evaluates established approaches; it does not introduce a new imputation algorithm.")
rect(s, 0.8, 1.55, 4.1, 4.75, NAVY, NAVY, True)
textbox(s, 1.12, 1.9, 3.42, 0.35, "OVERALL PURPOSE", 12, "9FD8D4", True)
textbox(s, 1.12, 2.5, 3.35, 2.45,
        "Measure how missingness mechanism and rate affect predictive performance, reconstruction quality, and computational cost.", 24, WHITE, True)
objectives = [
    ("01", "Compare", "simple, neighbor-based, chained, forest-based, and native-NaN handling."),
    ("02", "Vary", "mechanism and missingness rate under one reproducible design."),
    ("03", "Evaluate", "predictions, recovery of hidden test values, and runtime."),
    ("04", "Probe", "whether indicators or multiple stochastic completions add value."),
]
for i, (num, head, body) in enumerate(objectives):
    y = 1.58 + i * 1.13
    pill(s, 5.35, y + 0.08, 0.56, num, TEAL_LIGHT, TEAL)
    textbox(s, 6.12, y, 2.0, 0.38, head, 18, NAVY, True)
    textbox(s, 8.0, y, 4.25, 0.78, body, 15, INK)

# 4 — research questions
s = base("Research questions", "Each question is answerable from paired fold-level comparisons produced by the experiment.")
questions = [
    ("RQ1", "Does the missingness mechanism change which handling strategy performs best?"),
    ("RQ2", "How does increasing simulated missingness from 10% to 50% change predictive performance?"),
    ("RQ3", "Do iterative or forest-based imputers improve on mean/mode and median/mode baselines?"),
    ("RQ4", "Can XGBoost’s native handling of numeric NaNs compete with explicit imputation?"),
    ("RQ5", "Do missingness indicators or multiple stochastic completions help in selected cases?"),
]
for i, (tag, q) in enumerate(questions):
    y = 1.5 + i * 0.98
    pill(s, 0.92, y + 0.12, 0.78, tag, BLUE_LIGHT, BLUE)
    rect(s, 1.95, y, 10.35, 0.74, WHITE, LINE, True)
    textbox(s, 2.18, y + 0.08, 9.85, 0.55, q, 17, INK, True, valign=MSO_ANCHOR.MIDDLE)

# 5 — data
s = base("Four datasets provide complementary challenges", "Dataset variety helps reveal whether patterns persist across sample sizes, feature types, and classification tasks.",
         "Sources: UCI Machine Learning Repository dataset records; see references.")
headers = [(0.82, 2.45, "DATASET"), (3.35, 1.25, "ROWS"), (4.72, 2.6, "PREDICTORS"), (7.5, 2.15, "TARGET"), (9.85, 2.55, "DESIGN ROLE")]
for x, w, t in headers:
    textbox(s, x, 1.55, w, 0.3, t, 10, MUTED, True)
data = [
    ("Breast Cancer Wisconsin\n(Diagnostic)", "569", "30 numeric", "Benign / malignant", "Small, clinical-style\nbinary task"),
    ("Red Wine Quality", "1,599", "11 numeric", "Quality ≥6 vs <6", "Binary task; repeated\nfeature rows"),
    ("Dry Bean", "13,611", "16 numeric", "7 bean classes", "Multiclass task;\nclass imbalance"),
    ("Adult Census Income", "48,842", "6 numeric +\n8 categorical", "Income ≤50K / >50K", "Largest, mixed-type;\noriginal '?' values"),
]
for i, row in enumerate(data):
    y = 1.95 + i * 0.98
    rect(s, 0.72, y, 11.9, 0.82, WHITE, LINE, True)
    cells = [0.9, 3.35, 4.72, 7.5, 9.85]
    widths = [2.25, 1.1, 2.5, 2.2, 2.55]
    for j, (x, w, val) in enumerate(zip(cells, widths, row)):
        textbox(s, x, y + 0.12, w, 0.58, val, 13 if j != 0 else 12.5, NAVY if j == 0 else INK,
                j == 0, valign=MSO_ANCHOR.MIDDLE)
rect(s, 0.8, 6.0, 11.8, 0.54, GOLD_LIGHT, GOLD_LIGHT, True)
textbox(s, 1.02, 6.12, 11.35, 0.3,
        "Adult's original '?' entries remain missing; they are excluded from additional masking and reconstruction scoring.", 12.5, INK, True)

# 6 — mechanisms
s = base("Missingness is manipulated in a controlled way", "Within each dataset/fold/condition, every method receives the same generated train and test masks.")
mechs = [
    ("MCAR", "Missing Completely at Random", "Equal selection chance for each eligible predictor cell.", TEAL, TEAL_LIGHT),
    ("MAR", "Missing at Random", "Risk depends on an observed driver; the driver stays visible.", BLUE, BLUE_LIGHT),
    ("Threshold MNAR", "Value-dependent threshold", "Preferentially hides high or low values; direction alternates by feature.", GOLD, GOLD_LIGHT),
    ("Self-logistic MNAR", "Smooth value dependence", "Missingness probability changes smoothly with the feature value.", RED, RED_LIGHT),
]
for i, (name, sub, body, ac, fill) in enumerate(mechs):
    x = 0.8 + (i % 2) * 6.08
    y = 1.55 + (i // 2) * 1.92
    rect(s, x, y, 5.72, 1.58, WHITE, LINE, True)
    pill(s, x + 0.22, y + 0.18, 1.55, name, fill, ac)
    textbox(s, x + 1.98, y + 0.16, 3.48, 0.35, sub, 15, NAVY, True)
    textbox(s, x + 0.24, y + 0.72, 5.18, 0.62, body, 13.5, INK)
textbox(s, 0.9, 5.58, 2.15, 0.36, "SIMULATED RATE", 11, MUTED, True)
rates = ["10%", "20%", "30%", "50%"]
for i, rate in enumerate(rates):
    x = 3.04 + i * 1.75
    rect(s, x, 5.5, 1.42, 0.58, BLUE_LIGHT if i < 3 else TEAL_LIGHT, BLUE_LIGHT if i < 3 else TEAL_LIGHT, True)
    textbox(s, x + 0.05, 5.61, 1.32, 0.32, rate, 18, BLUE if i < 3 else TEAL, True, align=PP_ALIGN.CENTER)
textbox(s, 0.9, 6.34, 11.55, 0.36,
        "Mask sampling targets the requested cell count; labels are never masked or used to construct masks.", 13, MUTED)

# 7 — methods
s = base("Methods: imputation and prediction", "A baseline-to-complexity comparison, plus a native-missingness tree baseline.")
rect(s, 0.78, 1.48, 7.26, 4.95, WHITE, LINE, True)
textbox(s, 1.05, 1.73, 6.5, 0.35, "MISSING-DATA HANDLING", 12, TEAL, True)
methods = [
    ("Simple baselines", "Mean/mode; median/mode"),
    ("Neighbor method", "Mixed Gower-style KNN (k=5)"),
    ("Chained equations", "Single iterative completion; numeric + categorical models"),
    ("Forest chained", "MissForest-style ExtraTrees completion"),
    ("Native-NaN baseline", "XGBoost receives numeric NaNs directly"),
]
for i, (h, b) in enumerate(methods):
    y = 2.22 + i * 0.78
    pill(s, 1.08, y + 0.03, 0.36, f"{i+1}", TEAL_LIGHT, TEAL)
    textbox(s, 1.62, y, 2.2, 0.34, h, 14.5, NAVY, True)
    textbox(s, 3.78, y, 3.83, 0.56, b, 13, INK)
rect(s, 8.32, 1.48, 4.22, 4.95, NAVY, NAVY, True)
textbox(s, 8.68, 1.78, 3.48, 0.4, "PREDICTION MODELS", 12, "9FD8D4", True)
for i, (name, body) in enumerate([
    ("Logistic Regression", "Linear probabilistic baseline"),
    ("Random Forest", "Ensemble tree model"),
    ("XGBoost", "Boosted trees; also evaluated with native numeric NaNs"),
]):
    y = 2.48 + i * 1.12
    textbox(s, 8.7, y, 3.3, 0.36, name, 18, WHITE, True)
    textbox(s, 8.7, y + 0.42, 3.32, 0.56, body, 12.5, "DCE7F0")
textbox(s, 1.0, 6.57, 11.45, 0.3,
        "Project implementations are described as MissForest-style / chained methods—not exact reproductions of named packages.", 11.5, MUTED)

# 8 — pipeline
s = base("Experimental pipeline and leakage controls", "The split happens before fitting; all learned preprocessing stays inside the training fold.")
steps = [
    ("1", "Load + audit", "Types, labels, duplicates"),
    ("2", "Create folds", "Repeated stratified grouped 5-fold CV"),
    ("3", "Apply masks", "Same condition-specific masks for all methods"),
    ("4", "Fit on train", "Imputer and preprocessing see training predictors only"),
    ("5", "Predict + score", "Test labels score prediction; hidden test values score recovery"),
    ("6", "Summarize", "Paired differences, intervals, tables, figures"),
]
coords = [(0.85,1.75),(4.55,1.75),(8.25,1.75),(8.25,4.2),(4.55,4.2),(0.85,4.2)]
for i, ((num, head, body), (x,y)) in enumerate(zip(steps, coords)):
    rect(s, x, y, 3.05, 1.55, WHITE, LINE, True)
    pill(s, x + 0.2, y + 0.16, 0.45, num, TEAL_LIGHT, TEAL)
    textbox(s, x + 0.78, y + 0.13, 2.0, 0.38, head, 15, NAVY, True)
    textbox(s, x + 0.22, y + 0.68, 2.6, 0.7, body, 12, INK)
for a,b in [((3.92,2.52),(4.4,2.52)),((7.62,2.52),(8.1,2.52)),((9.77,3.38),(9.77,4.07)),((8.08,4.98),(7.66,4.98)),((4.38,4.98),(3.96,4.98))]:
    line(s, *a, *b, TEAL, 1.7, True)
rect(s, 0.87, 6.13, 11.25, 0.56, GREEN_LIGHT, GREEN_LIGHT, True)
textbox(s, 1.05, 6.24, 10.9, 0.32,
        "Leakage guardrail: test values are used only to place synthetic masks and evaluate recovery—not to fit the imputer.", 12, GREEN, True)

# 9 — scale and metrics
s = base("Design scale and evaluation", "Repeated folds give paired comparisons under matched conditions; they do not create new independent datasets.")
counts = [("4", "datasets"), ("4", "mechanisms"), ("4", "rates"), ("10", "fold evaluations")]
for i, (n, label) in enumerate(counts):
    x = 0.82 + i * 2.23
    rect(s, x, 1.55, 1.9, 1.12, WHITE, LINE, True)
    textbox(s, x + 0.12, 1.68, 1.66, 0.46, n, 27, TEAL, True, align=PP_ALIGN.CENTER)
    textbox(s, x + 0.12, 2.18, 1.66, 0.26, label, 11, MUTED, True, align=PP_ALIGN.CENTER)
textbox(s, 9.9, 1.72, 2.05, 0.7, "= 640", 27, NAVY, True)
textbox(s, 9.88, 2.23, 2.5, 0.27, "dataset–fold–mechanism–rate conditions", 10.5, MUTED)
metrics = [
    ("Prediction", "Macro-F1 (primary)\nBalanced accuracy · ROC-AUC"),
    ("Reconstruction", "Numeric: MAE, RMSE, scaled RMSE\nCategorical: exact accuracy"),
    ("Efficiency", "Imputer fit/transform time\nModel fit + prediction time"),
]
for i, (h,b) in enumerate(metrics):
    card(s, 0.82 + i * 4.1, 3.28, 3.76, 2.0, h, b, [TEAL, BLUE, GOLD][i], heading_size=17, body_size=14)
rect(s, 0.82, 5.72, 11.8, 0.64, BLUE_LIGHT, BLUE_LIGHT, True)
textbox(s, 1.04, 5.86, 11.35, 0.35,
        "Interpretation: compare methods against complete-data and native-NaN references using the same fold conditions.", 12.5, BLUE, True)

# 10 — ablations
s = base("Focused ablations ask two additional questions", "These smaller studies investigate whether missingness itself or stochastic uncertainty carries useful signal.")
card(s, 0.85, 1.65, 5.55, 3.3, "A. Missingness indicators",
     "Compare imputation with and without a binary indicator for each feature that is actually missing.\n\nDatasets: Adult and Breast Cancer Wisconsin\nConditions: 30% MCAR and self-logistic MNAR\nModels: Logistic Regression and Random Forest\nImputers: mean/mode and forest-chained", TEAL, heading_size=18, body_size=14)
card(s, 6.82, 1.65, 5.55, 3.3, "B. Multiple stochastic completions",
     "Create five stochastic chained-forest completions, fit a model per completion, then average predicted class probabilities.\n\nDatasets: Adult and Breast Cancer Wisconsin\nConditions: 30% MCAR and self-logistic MNAR\nInterpretation: predictive probability pooling—not Rubin’s parameter pooling rules.", BLUE, heading_size=18, body_size=14)
rect(s, 0.85, 5.43, 11.52, 0.84, GOLD_LIGHT, GOLD_LIGHT, True)
textbox(s, 1.1, 5.6, 11.0, 0.48,
        "Why focused? These comparisons add compute and are most informative after the core method × model grid establishes a baseline.", 14, INK, True, valign=MSO_ANCHOR.MIDDLE)

# 11 — expectations
s = base("Expected outcomes to test—not findings", "The experiment is designed to confirm, qualify, or reject these plausible patterns.")
hypotheses = [
    ("H1", "More missing cells may reduce predictive quality", "The magnitude may vary by dataset, model, and mechanism.", TEAL, TEAL_LIGHT),
    ("H2", "Value-dependent MNAR may be harder than MCAR", "Especially when informative feature values are systematically hidden.", RED, RED_LIGHT),
    ("H3", "Complex imputers may help on some structures", "Potential gains should be weighed against fit and transform cost.", BLUE, BLUE_LIGHT),
    ("H4", "Native-NaN XGBoost may remain competitive", "Tree models can route missing values without explicit imputation.", GOLD, GOLD_LIGHT),
    ("H5", "Best reconstruction need not mean best prediction", "Accurate recovery and useful decision boundaries are distinct goals.", GREEN, GREEN_LIGHT),
]
for i, (tag, h, b, ac, fill) in enumerate(hypotheses):
    y = 1.5 + i * 0.96
    pill(s, 0.93, y + 0.1, 0.62, tag, fill, ac)
    textbox(s, 1.83, y + 0.05, 4.8, 0.38, h, 15.5, NAVY, True)
    textbox(s, 6.75, y + 0.05, 5.5, 0.54, b, 13.2, INK)

# 12 — validity and limitations
s = base("Validity safeguards and important limitations", "A transparent comparison is useful only when its design boundaries are explicit.")
card(s, 0.82, 1.55, 5.72, 3.95, "Safeguards in the implementation",
     "• Outcome excluded from mask construction\n• Same masks for all compared methods\n• Fold-local imputer/preprocessing fit\n• Duplicate predictor rows grouped in folds\n• Synthetic test masks used for recovery scoring\n• Adult’s original '?' cells are retained and excluded from recovery scoring", GREEN, GREEN_LIGHT, 17, 13.5)
card(s, 6.82, 1.55, 5.72, 3.95, "Limits on conclusions",
     "• Four dataset families cannot represent all tabular problems\n• Synthetic mechanisms approximate, but do not recreate every real missingness process\n• Repeated CV folds are dependent evaluations\n• Project forest/chained methods are MissForest-style implementations\n• HyperImpute excluded because its current transform path risks test-fold refitting", GOLD, GOLD_LIGHT, 17, 13.5)
textbox(s, 0.95, 5.92, 11.45, 0.5,
        "The results support a comparative conclusion for this design—not a universal ranking or causal claim.", 17, NAVY, True, align=PP_ALIGN.CENTER)

# 13 — code/run status
s = base("Code, outputs, and current status", "The repository separates experiment logic from raw fold-level outputs and reports.")
code = [
    ("run_experiment.py", "Run pilot, full grid, or ablations"),
    ("src/data_loading.py + missingness.py", "Load/audit data; make reproducible masks"),
    ("src/imputers.py + models.py", "Fit handling methods and prediction models"),
    ("src/experiment.py + ablations.py", "Execute the core grid and focused studies"),
    ("src/analysis.py", "Summaries, paired differences, and figures"),
]
for i, (f, what) in enumerate(code):
    y = 1.52 + i * 0.68
    rect(s, 0.85, y, 7.1, 0.54, WHITE, LINE, True)
    textbox(s, 1.05, y + 0.08, 3.32, 0.34, f, 12.5, TEAL, True)
    textbox(s, 4.43, y + 0.08, 3.3, 0.34, what, 12, INK)
rect(s, 8.32, 1.52, 4.12, 3.26, NAVY, NAVY, True)
textbox(s, 8.67, 1.85, 3.45, 0.34, "RUN STATUS", 12, "9FD8D4", True)
textbox(s, 8.67, 2.38, 3.35, 1.5,
        "The full run is in progress. Current CSVs are checkpoints; final summaries and plots are generated after the relevant run phases finish.", 16, WHITE, True)
pill(s, 8.67, 4.14, 2.7, "NO FINAL FINDINGS YET", GOLD_LIGHT, GOLD)
rect(s, 0.85, 5.32, 11.59, 0.85, TEAL_LIGHT, TEAL_LIGHT, True)
textbox(s, 1.1, 5.49, 11.1, 0.49,
        "Planned deliverables: fold-level CSVs • summary tables • paired comparisons • PNG/PDF figures • final interpretation", 14, TEAL, True, valign=MSO_ANCHOR.MIDDLE)

# 14 — closing
s = prs.slides.add_slide(prs.slide_layouts[6])
set_bg(s, NAVY)
textbox(s, 0.95, 0.74, 3.5, 0.32, "TAKEAWAY", 12, "9FD8D4", True)
textbox(s, 0.95, 1.45, 10.8, 1.55,
        "Missing-data handling should be evaluated as part of the predictive workflow—not chosen by imputation accuracy alone.", 32, WHITE, True)
line(s, 0.97, 3.43, 6.2, 3.43, TEAL, 2.2)
textbox(s, 0.98, 3.8, 10.4, 0.8,
        "The experiment asks when, for which data, and at what computational cost each strategy is useful.", 20, "DCE7F0")
textbox(s, 0.98, 5.5, 6.1, 0.65, "Questions & discussion", 25, "9FD8D4", True)
textbox(s, 0.98, 6.45, 8.8, 0.34,
        "Research plan and expected patterns only; conclusions await the completed run.", 11.5, "B4C2D1")

# 15 — selected references
s = base("Selected references and dataset sources", "Dataset descriptions and foundational method references.")
refs = [
    "Wolberg, W. H., Mangasarian, O. L., Street, W. N., & Street, W. H. Breast Cancer Wisconsin (Diagnostic). UCI ML Repository, dataset 17. doi:10.24432/C5DW2B.",
    "Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Modeling wine preferences by data mining from physicochemical properties. Decision Support Systems, 47(4), 547–553. doi:10.1016/j.dss.2009.05.016.",
    "Koklu, M., & Ozkan, I. A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. Computers and Electronics in Agriculture, 174, 105507. doi:10.1016/j.compag.2020.105507.",
    "Kohavi, R. (1996). Scaling up the accuracy of Naive-Bayes classifiers: a decision-tree hybrid. KDD. (Adult/Census Income benchmark dataset.)",
    "Little, R. J. A., & Rubin, D. B. (2019). Statistical Analysis with Missing Data (3rd ed.). Wiley.",
    "van Buuren, S., & Groothuis-Oudshoorn, K. (2011). mice: Multivariate Imputation by Chained Equations in R. Journal of Statistical Software, 45(3). doi:10.18637/jss.v045.i03.",
    "Stekhoven, D. J., & Bühlmann, P. (2012). MissForest—non-parametric missing value imputation for mixed-type data. Bioinformatics, 28(1), 112–118. doi:10.1093/bioinformatics/btr597.",
]
for i, ref in enumerate(refs):
    y = 1.53 + i * 0.68
    pill(s, 0.9, y + 0.08, 0.48, f"{i+1}", BLUE_LIGHT, BLUE)
    textbox(s, 1.62, y, 10.8, 0.58, ref, 11.5, INK)
textbox(s, 0.93, 6.43, 11.3, 0.32,
        "UCI dataset records: archive.ics.uci.edu/dataset/{17, 186, 2, 602}", 10.5, MUTED, italic=True)

prs.save(OUT)
print(f"Saved {OUT} ({len(prs.slides)} slides)")
