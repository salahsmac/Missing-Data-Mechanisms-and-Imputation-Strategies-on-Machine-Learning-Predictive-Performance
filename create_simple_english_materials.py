from pathlib import Path

from docx import Document
from docx.shared import Inches as DocInches, Pt as DocPt, RGBColor as DocRGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parent
FIG = ROOT / "report_figures"
PPT_PATH = ROOT / "Research_Presentation_Simple_English.pptx"
DOCX_PATH = ROOT / "PRESENTATION_SCRIPT_SIMPLE_ENGLISH.docx"
MD_PATH = ROOT / "PRESENTATION_SCRIPT_SIMPLE_ENGLISH.md"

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


def rgb(value):
    return RGBColor.from_string(value)


def add_text(slide, x, y, w, h, text, size=16, color=INK, bold=False,
             align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, margin=0.03):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    para = tf.paragraphs[0]
    para.alignment = align
    para.space_after = Pt(0)
    run = para.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = rgb(color)
    return shape


def box(slide, x, y, w, h, fill=WHITE, outline=LINE, rounded=True):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    shape.line.color.rgb = rgb(outline)
    shape.line.width = Pt(0.8)
    return shape


def rule(slide, x1, y1, x2, y2, color=LINE, width=1):
    shape = slide.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    shape.line.color.rgb = rgb(color)
    shape.line.width = Pt(width)


def pill(slide, x, y, w, label, fill=TEAL_LIGHT, color=TEAL):
    box(slide, x, y, w, 0.34, fill, fill)
    add_text(slide, x + 0.04, y + 0.015, w - 0.08, 0.28, label, 10.5, color, True,
             PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, 0)


def new_slide(prs, title, subtitle="", source=""):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(BG)
    add_text(slide, 0.62, 0.35, 12.0, 0.54, title, 27, NAVY, True)
    if subtitle:
        add_text(slide, 0.66, 0.96, 12.0, 0.36, subtitle, 13.2, MUTED)
    rule(slide, 0.62, 7.1, 12.72, 7.1, LINE, 0.7)
    if source:
        add_text(slide, 0.67, 7.14, 10.8, 0.17, source, 8.2, MUTED, margin=0)
    add_text(slide, 12.14, 7.13, 0.5, 0.17, f"{len(prs.slides):02d}", 9, MUTED, True,
             PP_ALIGN.RIGHT, margin=0)
    return slide


def card(slide, x, y, w, h, title, body, accent=TEAL, fill=WHITE, body_size=14):
    box(slide, x, y, w, h, fill, LINE)
    box(slide, x, y, 0.07, h, accent, accent, False)
    add_text(slide, x + 0.22, y + 0.16, w - 0.4, 0.39, title, 16, NAVY, True)
    add_text(slide, x + 0.22, y + 0.65, w - 0.4, h - 0.76, body, body_size, INK)


def add_picture(slide, name, x, y, width):
    slide.shapes.add_picture(str(FIG / name), Inches(x), Inches(y), width=Inches(width))


def create_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # 1. Cover
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(NAVY)
    box(s, 9.0, 0, 4.333, 7.5, "1C334C", "1C334C", False)
    for row in range(6):
        for col in range(5):
            marked = (row * 3 + col * 2) % 5 == 0 or (row == 4 and col in (1, 3))
            box(s, 9.65 + col * 0.58, 1.38 + row * 0.59, 0.39, 0.39,
                TEAL if marked else "2B4865", TEAL if marked else "2B4865")
    add_text(s, 0.82, 0.7, 7.7, 0.35, "MACHINE LEARNING PROJECT • FULL RESULTS", 11, "9FD8D4", True)
    add_text(s, 0.82, 1.45, 7.8, 1.36, "Missing Data and Ways\nto Fill It In", 34, WHITE, True)
    add_text(s, 0.85, 3.15, 7.6, 0.88,
             "What happens to machine-learning predictions when some data is missing?", 19, "DCE7F0")
    rule(s, 0.86, 4.45, 6.15, 4.45, TEAL, 2.2)
    add_text(s, 0.86, 4.78, 7.35, 0.6,
             "Four datasets • Four missing-data patterns • Four missing-data rates", 15, "DCE7F0")
    pill(s, 0.86, 5.65, 2.05, "FULL RUN FINISHED", GREEN_LIGHT, GREEN)
    add_text(s, 0.86, 6.55, 7.5, 0.32,
             "Presenter: [Your name]   |   Machine Learning   |   December 2026", 10.5, "B4C2D1")
    add_text(s, 9.62, 5.75, 3.05, 0.74, "DATA WITH VALUES\n+ PLANNED BLANKS", 12, WHITE, True, PP_ALIGN.CENTER)

    # 2. Problem
    s = new_slide(prs, "What problem are we studying?", "Machine-learning data can have blank values, and how we fill them may change a prediction.")
    card(s, 0.8, 1.55, 3.75, 2.12, "Blank values",
         "Some records are missing one or more features. Dropping every incomplete record can waste useful data.", TEAL)
    card(s, 4.78, 1.55, 3.75, 2.12, "Different reasons",
         "A value may be missing by chance, because of another feature, or because of the value itself.", BLUE)
    card(s, 8.76, 1.55, 3.75, 2.12, "Different results",
         "A method may fill blanks well but still make weaker predictions or take longer to run.", GOLD)
    box(s, 0.82, 4.1, 11.65, 1.46, NAVY, NAVY)
    add_text(s, 1.08, 4.36, 1.7, 0.35, "OUR GOAL", 12, "9FD8D4", True)
    add_text(s, 2.75, 4.28, 9.2, 0.92,
             "Find out when each way of handling missing data works well, and what it costs.",
             21, WHITE, True, valign=MSO_ANCHOR.MIDDLE)
    add_text(s, 0.9, 5.95, 11.2, 0.5,
             "We compare prediction scores, how well hidden values are recovered, and computer time.", 15, MUTED, True)

    # 3. Questions
    s = new_slide(prs, "Questions this study tries to answer", "The experiment compares the same data splits and missing-value patterns for each method.")
    qs = [
        "Does the reason a value is missing change which method works best?",
        "Do predictions get worse when more values are hidden?",
        "Do advanced filling methods beat simple averages or middle values?",
        "Can XGBoost work well with blank numbers left as they are?",
        "Do blank-value flags or several filled copies help in some cases?",
    ]
    for i, question in enumerate(qs):
        y = 1.48 + i * 0.94
        pill(s, 0.94, y + 0.12, 0.72, f"Q{i+1}", TEAL_LIGHT, TEAL)
        box(s, 1.92, y, 10.32, 0.73, WHITE, LINE)
        add_text(s, 2.15, y + 0.08, 9.84, 0.56, question, 16, INK, True, valign=MSO_ANCHOR.MIDDLE)

    # 4. Data
    s = new_slide(prs, "The four datasets", "They include different sizes, feature types, and prediction tasks.",
                  "Dataset sources: UCI Machine Learning Repository; full citations are in the final slide.")
    headings = [(0.88,2.75,"DATA"),(3.75,1.05,"ROWS"),(4.93,2.25,"INPUT FEATURES"),(7.36,2.05,"PREDICT"),(9.6,2.6,"WHY INCLUDED")]
    for x,w,t in headings: add_text(s,x,1.48,w,0.28,t,10,MUTED,True)
    rows = [
        ("Breast Cancer\nWisconsin", "569", "30 number features", "Benign or malignant", "Small health-data task"),
        ("Red Wine Quality", "1,599", "11 number features", "Quality below 6 or 6+", "Repeated rows"),
        ("Dry Bean", "13,611", "16 number features", "One of 7 bean types", "Many classes"),
        ("Adult Income", "48,842", "6 number +\n8 category features", "Income ≤50K or >50K", "Largest, mixed data"),
    ]
    for i,row in enumerate(rows):
        y=1.84+i*0.91
        box(s,0.8,y,11.7,0.77,WHITE,LINE)
        xx=[0.97,3.75,4.93,7.36,9.6]; ww=[2.58,1.0,2.25,2.05,2.55]
        for j,(x,w,val) in enumerate(zip(xx,ww,row)):
            add_text(s,x,y+0.08,w,0.6,val,12.2,NAVY if j==0 else INK,j==0,valign=MSO_ANCHOR.MIDDLE)
    box(s,0.87,5.68,11.48,0.75,GOLD_LIGHT,GOLD_LIGHT)
    add_text(s,1.06,5.81,11.1,0.48,
             "Adult already has some '?' entries. We kept them missing and only added planned blanks to other available values.",
             12.5,INK,True,valign=MSO_ANCHOR.MIDDLE)

    # 5. Missingness patterns
    s = new_slide(prs, "How did we make values missing?", "We hid feature values in four planned ways, at rates of 10%, 20%, 30%, and 50%.")
    patterns = [
        ("Random chance", "Every allowed value has an equal chance of being hidden.", TEAL, TEAL_LIGHT),
        ("Linked to another feature", "A value is more likely to be hidden for some observed feature values.", BLUE, BLUE_LIGHT),
        ("Hidden value is high or low", "The value itself helps decide whether it is hidden.", GOLD, GOLD_LIGHT),
        ("Hidden value changes the chance", "The value affects the chance of being hidden in a gradual way.", RED, RED_LIGHT),
    ]
    for i,(h,b,ac,fill) in enumerate(patterns):
        x=0.82+(i%2)*6.02; y=1.52+(i//2)*1.55
        card(s,x,y,5.62,1.24,h,b,ac,WHITE,13)
        pill(s,x+0.24,y+0.9,2.15,["MCAR","MAR","Threshold MNAR","Smooth MNAR"][i],fill,ac)
    add_text(s,0.94,4.92,2.0,0.32,"MISSING RATES",11,MUTED,True)
    for i,r in enumerate(["10%","20%","30%","50%"]): pill(s,3.02+i*1.75,4.83,1.32,r,BLUE_LIGHT,BLUE)
    box(s,0.9,5.57,11.45,0.78,GREEN_LIGHT,GREEN_LIGHT)
    add_text(s,1.1,5.72,11.0,0.48,
             "We never hide the answer label. Each method gets the same planned blanks, so the comparison is fair.",
             13,GREEN,True,valign=MSO_ANCHOR.MIDDLE)

    # 6. Methods
    s = new_slide(prs, "Ways of handling missing values", "We compare five filling methods with one tree model that can use blank numbers directly.")
    method_rows = [
        ("Average / most common", "Fill numbers with an average; fill categories with the most common value."),
        ("Middle value / most common", "Use the middle number, or the most common category."),
        ("Nearest rows", "Find similar records and use their values to fill blanks."),
        ("Step-by-step prediction", "Use other features to predict missing values, then repeat."),
        ("Tree-based filling", "Use small decision-tree groups to predict missing values."),
        ("Use blanks directly", "XGBoost gets numeric blanks without filling them first."),
    ]
    for i,(h,b) in enumerate(method_rows):
        y=1.4+i*0.72
        pill(s,0.9,y+0.08,0.45,f"{i+1}",TEAL_LIGHT if i<5 else GOLD_LIGHT,TEAL if i<5 else GOLD)
        add_text(s,1.55,y,2.65,0.5,h,13.5,NAVY,True,valign=MSO_ANCHOR.MIDDLE)
        add_text(s,4.23,y,7.85,0.55,b,13,INK,valign=MSO_ANCHOR.MIDDLE)
    box(s,0.92,5.93,11.45,0.55,NAVY,NAVY)
    add_text(s,1.12,6.03,11.0,0.34,
             "Prediction models: Logistic Regression, Random Forest, and XGBoost.",13,WHITE,True,valign=MSO_ANCHOR.MIDDLE)

    # 7. Pipeline
    s = new_slide(prs, "The experiment steps", "We used five data groups, repeated twice, for ten evaluations per dataset.")
    steps=[("1","Load data","Check columns and labels"),("2","Split data","Keep matching rows together"),
           ("3","Hide some values","Use the planned pattern"),("4","Fill using training rows","Do not learn from test rows"),
           ("5","Train and score","Measure predictions and recovery"),("6","Save results","Tables, graphs, and run times")]
    pos=[(0.84,1.63),(4.56,1.63),(8.28,1.63),(8.28,4.05),(4.56,4.05),(0.84,4.05)]
    for (n,h,b),(x,y) in zip(steps,pos):
        box(s,x,y,3.08,1.5,WHITE,LINE)
        pill(s,x+0.18,y+0.16,0.42,n,TEAL_LIGHT,TEAL)
        add_text(s,x+0.74,y+0.12,2.13,0.37,h,14.5,NAVY,True)
        add_text(s,x+0.22,y+0.62,2.62,0.63,b,12.5,INK)
    for coords in [(3.98,2.4,4.34,2.4),(7.7,2.4,8.07,2.4),(9.82,3.25,9.82,3.91),
                   (8.07,4.82,7.7,4.82),(4.34,4.82,3.98,4.82)]: rule(s,*coords,TEAL,1.5)
    box(s,0.88,5.97,11.49,0.65,GREEN_LIGHT,GREEN_LIGHT)
    add_text(s,1.08,6.08,11.1,0.43,
             "Important: the filling method learns from training data only. Test data is used to score the final result.",
             12.5,GREEN,True,valign=MSO_ANCHOR.MIDDLE)

    # 8. Metrics and run
    s = new_slide(prs, "What did we measure?", "The full experiment and both extra checks are finished.")
    card(s,0.88,1.52,3.7,1.66,"Prediction score",
         "Macro-F1 gives each class a fair share. We also record balanced accuracy and ROC-AUC.",TEAL,body_size=13)
    card(s,4.83,1.52,3.7,1.66,"Value recovery",
         "We check numeric errors and whether a hidden category was filled correctly.",BLUE,body_size=13)
    card(s,8.78,1.52,3.7,1.66,"Time needed",
         "We record the time to fill values, train, and predict.",GOLD,body_size=13)
    stats=[("640 / 640","main experiment groups finished"),("10,360","prediction results; all succeeded"),
           ("320 + 80","successful extra-check results")]
    for i,(v,lbl) in enumerate(stats):
        x=0.9+i*4.05
        box(s,x,3.7,3.68,1.15,WHITE,LINE)
        add_text(s,x+0.1,3.83,3.48,0.42,v,23,TEAL,True,PP_ALIGN.CENTER)
        add_text(s,x+0.12,4.31,3.44,0.35,lbl,11,MUTED,align=PP_ALIGN.CENTER)
    box(s,0.9,5.24,11.56,0.88,GOLD_LIGHT,GOLD_LIGHT)
    add_text(s,1.1,5.4,11.15,0.55,
             "The main run took about 7 hours 39 minutes. The Adult reference still contains its original '?' entries; it just has no extra planned blanks.",
             12.5,INK,True,valign=MSO_ANCHOR.MIDDLE)

    # 9. Main rate result
    s = new_slide(prs, "Finding 1: more missing values lowered prediction scores",
                  "Each line compares a masked run with the same data split before extra values were hidden.",
                  "Figure uses paired averages across methods, models, missing-value patterns, and folds.")
    add_picture(s,"macro_f1_gap_by_rate.png",1.55,1.48,10.25)
    box(s,0.9,6.15,11.48,0.58,BLUE_LIGHT,BLUE_LIGHT)
    add_text(s,1.08,6.25,11.1,0.37,
             "At 50% missingness, Adult and Red Wine had the biggest average drops; Breast Cancer had the smallest.",
             12.8,BLUE,True,valign=MSO_ANCHOR.MIDDLE)

    # 10. Which method
    s = new_slide(prs, "Finding 2: no one filling method won every time",
                  "The left graph counts which explicit filling method had the highest average score.",
                  "There are 192 dataset/pattern/rate/model combinations in this comparison.")
    add_picture(s,"method_performance_summary.png",1.42,1.52,10.5)
    box(s,0.9,5.91,11.48,0.71,TEAL_LIGHT,TEAL_LIGHT)
    add_text(s,1.08,6.03,11.1,0.48,
             "Iterative filling led 80 times; tree-based filling led 59 times. Simple average filling was best in some cases.",
             12.6,TEAL,True,valign=MSO_ANCHOR.MIDDLE)

    # 11. XGBoost
    s = new_slide(prs, "Finding 3: XGBoost can handle blank numbers directly",
                  "The graph compares filling first with giving XGBoost the blanks as they are.",
                  "A negative bar means the direct-blank version scored higher on average.")
    add_picture(s,"xgboost_native_vs_imputation.png",0.67,1.52,12.0)
    add_text(s,0.95,5.94,11.45,0.73,
             "The direct-blank method was slightly ahead overall. But filling first worked better for some datasets, including Breast Cancer and Dry Bean.",
             13,INK,True)

    # 12. Recovery
    s = new_slide(prs, "Finding 4: some methods filled Adult categories better",
                  "This graph checks whether the hidden category was filled with the correct answer.",
                  "Original '?' entries in Adult are not included; this is only for values hidden by our experiment.")
    add_picture(s,"adult_categorical_recovery.png",2.09,1.53,9.15)
    box(s,0.92,5.94,11.45,0.68,GOLD_LIGHT,GOLD_LIGHT)
    add_text(s,1.1,6.05,11.1,0.46,
             "At 10% missingness, chained methods recovered about 76% of hidden categories; simple most-common filling recovered about 58%.",
             12.3,INK,True,valign=MSO_ANCHOR.MIDDLE)

    # 13. Extra studies
    s = new_slide(prs, "Extra checks: missing-value flags and repeated filling",
                  "These smaller checks used Adult and Breast Cancer, with 30% of values hidden.",
                  "The results are averages from the chosen extra-check settings, not a test for every situation.")
    add_picture(s,"indicator_ablation_effect.png",0.78,2.05,6.35)
    card(s,7.35,1.8,4.98,1.72,"Missing-value flags",
         "A flag says whether a value was missing. It helped Adult by about 0.007 Macro-F1, but did not help every model on Breast Cancer.",TEAL,TEAL_LIGHT,12.5)
    card(s,7.35,3.88,4.98,1.9,"Five filled copies",
         "Using five different filled versions helped some Adult Random Forest runs. It did not help overall, and it took much longer.",BLUE,BLUE_LIGHT,12.5)

    # 14. Runtime
    s = new_slide(prs, "Finding 5: better filling can take more time",
                  "Bars show the middle run time for one prediction result across the tested datasets and models.",
                  "Run times depend on the computer and dataset size; these are from this project run.")
    add_picture(s,"runtime_median_by_method.png",2.15,1.54,9.1)
    add_text(s,1.02,5.94,11.28,0.58,
             "Simple filling took about 0.31 seconds; tree-based filling took about 5.42 seconds per result.",
             13.4,NAVY,True,PP_ALIGN.CENTER)

    # 15. Summary answers
    s = new_slide(prs,"What are the short answers?","These answers describe the four datasets and the missing values we created.")
    answers=[
        "Yes, the missing-value pattern changed the result.",
        "Yes, more missing values usually lowered the prediction score.",
        "Often, iterative and tree-based filling did well; simple filling still won sometimes.",
        "Yes, XGBoost using blanks directly was a strong option.",
        "Sometimes: missing-value flags helped Adult; five fills had mixed results.",
    ]
    for i,text in enumerate(answers):
        y=1.47+i*0.92
        pill(s,0.95,y+0.1,0.66,f"Q{i+1}",TEAL_LIGHT,TEAL)
        box(s,1.87,y,10.37,0.72,WHITE,LINE)
        add_text(s,2.1,y+0.08,9.9,0.56,text,14.2,INK,True,valign=MSO_ANCHOR.MIDDLE)

    # 16. Limits
    s = new_slide(prs,"What should we be careful about?","The experiment gives useful comparisons, but it does not answer every missing-data question.")
    card(s,0.86,1.55,5.68,3.9,"What we can say",
         "• Which method worked better in these tests\n• How scores changed as more values were hidden\n• How recovery quality and time differed",GREEN,GREEN_LIGHT,14)
    card(s,6.8,1.55,5.68,3.9,"What we cannot claim",
         "• One method is best for all datasets\n• These planned patterns match every real dataset\n• The repeated data splits are fully independent\n• The results prove what caused real data to be missing",GOLD,GOLD_LIGHT,14)
    box(s,0.9,5.83,11.48,0.67,NAVY,NAVY)
    add_text(s,1.1,5.95,11.1,0.4,
             "The results are best read as a careful comparison, not a universal rule.",13,WHITE,True,PP_ALIGN.CENTER,MSO_ANCHOR.MIDDLE)

    # 17. References
    s = new_slide(prs,"Sources and references","The datasets come from UCI; the books and papers describe the methods.")
    refs=[
        "Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository, dataset 17.",
        "Wine Quality. Cortez et al. (2009). Decision Support Systems, 47(4), 547–553.",
        "Dry Bean. Koklu & Ozkan (2020). Computers and Electronics in Agriculture, 174, 105507.",
        "Adult dataset. Kohavi (1996), UCI Machine Learning Repository benchmark.",
        "Little & Rubin (2019). Statistical Analysis with Missing Data, third edition.",
        "van Buuren & Groothuis-Oudshoorn (2011). Chained-equation imputation. Journal of Statistical Software.",
        "Stekhoven & Bühlmann (2012). Forest-based imputation. Bioinformatics, 28(1), 112–118.",
    ]
    for i,ref in enumerate(refs):
        y=1.45+i*0.67
        pill(s,0.92,y+0.08,0.45,str(i+1),BLUE_LIGHT,BLUE)
        add_text(s,1.6,y,10.85,0.57,ref,11.5,INK,valign=MSO_ANCHOR.MIDDLE)
    add_text(s,0.98,6.28,11.15,0.35,
             "Dataset pages: archive.ics.uci.edu/dataset/17, /186, /2, and /602.",10.5,MUTED)

    # 18. Q&A
    s=prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid(); s.background.fill.fore_color.rgb=rgb(NAVY)
    add_text(s,0.95,1.05,3.8,0.35,"MAIN MESSAGE",12,"9FD8D4",True)
    add_text(s,0.95,1.72,10.9,1.48,
             "How we handle missing values can change both predictions and computer time.",32,WHITE,True)
    rule(s,0.98,3.55,6.12,3.55,TEAL,2.2)
    add_text(s,1.0,3.95,10.6,0.85,
             "The best choice depends on the data, the missing-value pattern, and what matters most.",19,"DCE7F0")
    add_text(s,1.0,5.55,5.8,0.65,"Questions?",26,"9FD8D4",True)
    add_text(s,1.0,6.5,9.2,0.32,"Full results and speaking notes are in the project folder.",11,"B4C2D1")

    prs.save(PPT_PATH)
    print(f"Saved {PPT_PATH.name} with {len(prs.slides)} slides")


SPEAKER_NOTES = [
    ("Opening", "Hello. My project studies what happens when some information is missing from machine-learning data. I will explain the problem, the experiment, and the main results."),
    ("What problem are we studying?", "Many datasets have blank values. We can fill those blanks in different ways. The choice can change the computer's prediction, how well it recovers values, and how long the work takes."),
    ("Questions this study tries to answer", "I asked five questions. I wanted to know whether the reason for missing values matters, whether more missing values hurt predictions, and whether advanced methods are worth using. I also checked XGBoost, missing-value flags, and repeated filling."),
    ("The four datasets", "I used four public datasets. They cover health, wine, beans, and income. They have different sizes and different prediction tasks. Adult also has some missing entries before our experiment begins."),
    ("How did we make values missing?", "To compare the methods fairly, I hid values in four planned ways. Some blanks were random. Some depended on another feature. Others depended on the value being hidden. I tested four rates, from ten percent to fifty percent."),
    ("Ways of handling missing values", "I compared simple filling, filling from similar rows, repeated prediction-based filling, and tree-based filling. I also tested XGBoost with blank numbers left in the data. The prediction models were Logistic Regression, Random Forest, and XGBoost."),
    ("The experiment steps", "First, the program checked the data and made five groups. It repeated this split twice, so each dataset had ten evaluations. Then it hid some feature values. Each filling method learned from training data only. Finally, the models made predictions and the program saved scores and run times."),
    ("What did we measure?", "I measured three things. For prediction, I used Macro-F1 as the main score, plus balanced accuracy and ROC-AUC. I also checked whether hidden values were filled correctly and how long each method took. All six hundred forty main experiment groups finished, and all prediction results succeeded."),
    ("Finding 1: more missing values lowered prediction scores", "This graph compares each run with the same data split before extra values were hidden. The average drop was about 0.01 points at ten percent missing and about 0.07 at fifty percent. At fifty percent, Adult and Red Wine had the biggest drops. Breast Cancer had the smallest drop."),
    ("Finding 2: no one filling method won every time", "The left side counts how often each method had the best average score. Iterative filling led in eighty of the one hundred ninety-two cases. Tree-based filling led in fifty-nine. Simple average filling also won in some cases, so no method won everywhere."),
    ("Finding 3: XGBoost can handle blank numbers directly", "This figure compares filling missing values first with giving the blanks to XGBoost. The differences are small overall, and the answer changes by dataset. Using XGBoost directly can be a good choice, but it is not always the best choice."),
    ("Finding 4: some methods filled Adult categories better", "Here I check only values that we hid on purpose. The iterative and tree-based methods recovered more Adult categories correctly than filling every blank with the most common category. Recovery became harder when more values were hidden."),
    ("Extra checks: missing-value flags and repeated filling", "A missing-value flag tells the model that a value was blank. This helped on Adult but did not help every model on Breast Cancer. Using five filled copies helped some Adult Random Forest results, but it was not a clear overall improvement."),
    ("Finding 5: better filling can take more time", "Simple filling was the fastest. Tree-based filling took longer on the middle run in this experiment. Using five filled copies took several minutes for an Adult condition. So a small score gain may not always be worth the extra time."),
    ("What are the short answers?", "In short, the missing-value pattern mattered. More missing values usually lowered scores. Iterative and tree-based filling often did well, and XGBoost could also handle blanks directly. Extra flags and repeated filling helped only in some cases."),
    ("What should we be careful about?", "This project tested four datasets and planned missing-value patterns. Real data may be different. The repeated train and test splits also overlap, so they are not fully independent. The results should guide comparisons, not be treated as a rule for every dataset."),
    ("Sources and references", "These are the data and method sources used in the project. The datasets come from the UCI Machine Learning Repository. The papers and book explain chained filling, forest filling, and missing-data analysis."),
    ("Main message", "The main message is that missing values can change predictions and run time. The best method depends on the dataset and on what matters most. Thank you. I am happy to answer questions."),
]


def create_scripts():
    # Markdown copy for quick reading and editing.
    md = ["# Speaking script — simple English", "", "This script follows the 18-slide simple-English presentation. Read it as a guide; it is fine to use your own words.", ""]
    for i,(title,text) in enumerate(SPEAKER_NOTES,1):
        md.extend([f"## Slide {i}: {title}", "", text, ""])
    MD_PATH.write_text("\n".join(md), encoding="utf-8")

    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = DocInches(0.72)
    sec.bottom_margin = DocInches(0.72)
    sec.left_margin = DocInches(0.82)
    sec.right_margin = DocInches(0.82)
    title = doc.add_heading("Speaking Script", 0)
    title.runs[0].font.color.rgb = DocRGBColor(20, 36, 58)
    p = doc.add_paragraph("Simple English • Missing Data and Ways to Fill It In")
    p.runs[0].italic = True
    doc.add_paragraph("This script follows the 18-slide presentation. Use it as a guide, and pause briefly when showing each graph.")
    for i,(heading,text) in enumerate(SPEAKER_NOTES,1):
        doc.add_heading(f"Slide {i}: {heading}", level=2)
        para = doc.add_paragraph(text)
        para.paragraph_format.space_after = DocPt(8)
    for style_name in ["Normal", "Heading 1", "Heading 2"]:
        style=doc.styles[style_name]
        style.font.name="Aptos"
    doc.styles["Normal"].font.size=DocPt(11)
    doc.styles["Heading 2"].font.color.rgb=DocRGBColor(8,126,131)
    doc.save(DOCX_PATH)
    print(f"Saved {DOCX_PATH.name} and {MD_PATH.name}")


if __name__ == "__main__":
    create_deck()
    create_scripts()
