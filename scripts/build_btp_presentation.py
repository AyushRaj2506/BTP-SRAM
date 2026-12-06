"""Build a factual 15-slide BTP presentation aligned with the 45-corner INDIACom benchmark.

Writes under `reports/experiments/btp_presentation/BTP_Presentation.pptx` so
canonical reports remain untouched.
"""

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

ROOT = Path(__file__).resolve().parent.parent
PAPER_FIG_DIR = ROOT / "INDIACom-2027" / "figures"
PRES_FIG_DIR = ROOT / "reports" / "experiments" / "btp_presentation"
REPORT_FIG_DIR = ROOT / "reports" / "figures"
OUTPUT_PPTX = PRES_FIG_DIR / "BTP_Presentation.pptx"

NAVY = RGBColor(15, 23, 42)
SLATE = RGBColor(71, 85, 105)
BLUE = RGBColor(37, 99, 235)
GREEN = RGBColor(5, 150, 105)
LIGHT_BG = RGBColor(248, 250, 252)
WHITE = RGBColor(255, 255, 255)
BORDER_GRAY = RGBColor(203, 213, 225)


def _find_fig(name: str) -> Path:
    for d in (PRES_FIG_DIR, PAPER_FIG_DIR, REPORT_FIG_DIR):
        p = d / name
        if p.exists():
            return p
    return PAPER_FIG_DIR / name


def add_slide_header(slide, title_text, category="FINAL YEAR BTP — 6T SRAM FAULT DIAGNOSIS"):
    """Create a consistent header banner for slides."""
    banner = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.15))
    banner.fill.solid()
    banner.fill.fore_color.rgb = NAVY
    banner.line.color.rgb = NAVY

    cat_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.12), Inches(11.5), Inches(0.3))
    tf_c = cat_box.text_frame
    tf_c.word_wrap = True
    p_c = tf_c.paragraphs[0]
    p_c.text = category.upper()
    p_c.font.size = Pt(13)
    p_c.font.bold = True
    p_c.font.color.rgb = BLUE

    title_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.38), Inches(11.5), Inches(0.65))
    tf_t = title_box.text_frame
    tf_t.word_wrap = True
    p_t = tf_t.paragraphs[0]
    p_t.text = title_text
    p_t.font.size = Pt(30)
    p_t.font.bold = True
    p_t.font.color.rgb = WHITE


def add_bullet_point(text_frame, bold_prefix, text_content, font_size=24, space_after=14):
    """Add bullet point with minimum 24pt font."""
    p = text_frame.add_paragraph()
    p.space_after = Pt(space_after)
    p.level = 0

    run_bold = p.add_run()
    run_bold.text = "• " + bold_prefix + ": "
    run_bold.font.bold = True
    run_bold.font.size = Pt(font_size)
    run_bold.font.color.rgb = NAVY

    run_text = p.add_run()
    run_text.text = text_content
    run_text.font.bold = False
    run_text.font.size = Pt(font_size)
    run_text.font.color.rgb = NAVY


def build_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # SLIDE 1: Title
    s1 = prs.slides.add_slide(blank_layout)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.color.rgb = NAVY

    t_box = s1.shapes.add_textbox(Inches(1.0), Inches(0.9), Inches(11.333), Inches(2.2))
    tf = t_box.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.text = "Reference-Normalized Diagnosis of Parametric Faults in 6T SRAM Across Operating Corners"
    p1.font.size = Pt(34)
    p1.font.bold = True
    p1.font.color.rgb = WHITE
    p1.alignment = PP_ALIGN.LEFT

    p_sub = tf.add_paragraph()
    p_sub.text = "B.Tech Project (ECE) | 180 nm Level-1 CMOS SPICE Benchmark Across 45 PVT Corners"
    p_sub.font.size = Pt(22)
    p_sub.font.color.rgb = BLUE
    p_sub.space_before = Pt(14)

    card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.0), Inches(3.5), Inches(11.333), Inches(3.4))
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT_BG
    card.line.color.rgb = BORDER_GRAY

    d_box = s1.shapes.add_textbox(Inches(1.3), Inches(3.65), Inches(10.7), Inches(3.1))
    tf_d = d_box.text_frame
    tf_d.word_wrap = True

    add_bullet_point(tf_d, "Project Members", "Archit Gupta (2023UEC2558), Ayush Raj (2023UEC2575), Debasish Dhungana (2023UEC2571), Vansh Singh (2023UEC2550)", font_size=22, space_after=10)
    add_bullet_point(tf_d, "Project Supervisor", "Dr. Shweta Gautam, Associate Professor, Department of ECE, NSUT", font_size=22, space_after=10)
    add_bullet_point(tf_d, "Institution", "Netaji Subhas University of Technology (NSUT), New Delhi", font_size=22, space_after=10)
    add_bullet_point(tf_d, "Target Manuscript", "INDIACom 2027 6-Page Conference Paper (45 Corners, 1,350 Samples)", font_size=22, space_after=0)

    # SLIDE 2: Introduction
    s2 = prs.slides.add_slide(blank_layout)
    add_slide_header(s2, "Introduction: Motivation & Diagnostic Problem")
    tf2 = s2.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(11.7), Inches(5.4)).text_frame
    tf2.word_wrap = True
    add_bullet_point(tf2, "Operating Drift", "Process, voltage, and temperature (PVT) shifts alter SRAM timing, swing, current, and stability margins.", font_size=24, space_after=16)
    add_bullet_point(tf2, "Functional Pass Ambiguity", "In this benchmark, 1,009 of 1,080 open and threshold-shift cells pass all four binary hold/write/read/bistable checks.", font_size=24, space_after=16)
    add_bullet_point(tf2, "Raw Feature Collapse", "Raw measurements drop to 73.56%–77.56% LOCO accuracy (worst corner 36.67%–50.00%) across 45 corners.", font_size=24, space_after=16)
    add_bullet_point(tf2, "Reference Normalization", "Dividing each target response by a matched healthy simulation at the same corner restores cross-corner stability.", font_size=24, space_after=0)

    # SLIDE 3: Objectives
    s3 = prs.slides.add_slide(blank_layout)
    add_slide_header(s3, "Project Objectives & Scope")
    tf3 = s3.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(11.7), Inches(5.4)).text_frame
    tf3.word_wrap = True
    add_bullet_point(tf3, "Automated Netlist & Batch Flow", "Compose fault-injected 6T SRAM decks and dispatch LTspice runs across 45 corners (9,765 total analyses).", font_size=24, space_after=16)
    add_bullet_point(tf3, "Dynamic & Static Extraction", "Measure IDDQ, write delay, sense delay, bitline swing, read bump, and inscribed-square Hold/Read SNM.", font_size=24, space_after=16)
    add_bullet_point(tf3, "Cross-Corner ML Evaluation", "Benchmark Random Forest, HistGB, Decision Tree, and Logistic Regression on identical 45-fold LOCO splits.", font_size=24, space_after=16)
    add_bullet_point(tf3, "Controls & Attribution", "Compare ratio vs difference/log-ratio controls, test severity/joint holdouts, and compute Tree SHAP attributions.", font_size=24, space_after=0)

    # SLIDE 4: 6T Cell & SNM
    s4 = prs.slides.add_slide(blank_layout)
    add_slide_header(s4, "Circuit Design & Butterfly SNM Extraction")
    tf4 = s4.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(6.8), Inches(5.4)).text_frame
    tf4.word_wrap = True
    add_bullet_point(tf4, "180 nm Level-1 Core", "M1/M2 (360 nm), M3/M4 (720 nm), M5/M6 (540 nm), L=180 nm; CR=1.333, PR=0.667, 1 fF node caps.", font_size=24, space_after=14)
    add_bullet_point(tf4, "Global Corners", "TT (VTO +-0.45 V, KP 250/100 uA/V^2), FF (0.9x |VTO|, 1.1x KP), SS (1.1x |VTO|, 0.9x KP).", font_size=24, space_after=14)
    add_bullet_point(tf4, "Inscribed-Square SNM", "Pure NumPy search (4,001 grid points, 50 bisection steps) over 1 mV DC sweeps.", font_size=24, space_after=14)
    add_bullet_point(tf4, "Nominal Golden Checks", "Hold SNM = 470.06 mV, Read SNM = 263.69 mV at TT, 1.0 V, 27 C.", font_size=24, space_after=0)
    snm_img = _find_fig("snm_butterfly_diagram.png")
    if snm_img.exists():
        s4.shapes.add_picture(str(snm_img), Inches(7.8), Inches(1.55), Inches(4.8), Inches(5.2))

    # SLIDE 5: Fault Taxonomy
    s5 = prs.slides.add_slide(blank_layout)
    add_slide_header(s5, "Injected Single-Defect Taxonomy (29 Faults + Healthy / Corner)")
    tf5 = s5.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(6.8), Inches(5.4)).text_frame
    tf5.word_wrap = True
    add_bullet_point(tf5, "Class 1: Access Open", "Series Rfault on BL (M5) or BLB (M6) bitline side: 0.2, 0.5, 1, 2, 5, 10 kOhm (12/corner).", font_size=24, space_after=14)
    add_bullet_point(tf5, "Class 2: Storage Bridge", "Shunt Rbridge across Q and Qb: 0.5, 1, 2, 5, 10 kOhm (5/corner).", font_size=24, space_after=14)
    add_bullet_point(tf5, "Class 3: Storage Vth Drift", "|VTO| increased by 5% to 30% on M1–M4; PMOS VTO more negative (6/corner).", font_size=24, space_after=14)
    add_bullet_point(tf5, "Class 4: Access Vth Drift", "|VTO| increased by 5% to 30% on access NMOS M5 and M6 (6/corner).", font_size=24, space_after=0)
    circ_img = _find_fig("sram_architecture_faults.png")
    if circ_img.exists():
        s5.shapes.add_picture(str(circ_img), Inches(7.7), Inches(1.55), Inches(5.0), Inches(4.8))

    # SLIDE 6: Literature Basis
    s6 = prs.slides.add_slide(blank_layout)
    add_slide_header(s6, "Literature Context & Reference Basis")
    tf6 = s6.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(11.7), Inches(5.4)).text_frame
    tf6.word_wrap = True
    add_bullet_point(tf6, "E. Seevinck et al. (JSSC 1987)", "Butterfly-curve Static Noise Margin formulation for MOS SRAM cells.", font_size=24, space_after=16)
    add_bullet_point(tf6, "van de Goor & Hamdioui (1993–2003)", "March testing, formal functional fault taxonomy, and dynamic faults in SRAM.", font_size=24, space_after=16)
    add_bullet_point(tf6, "Pavlov et al. (ITC 2004) & Sabade/Walker (ICVD 2004)", "Weak-cell SNM screening and current-ratio vs delta-IDDQ outlier comparison.", font_size=24, space_after=16)
    add_bullet_point(tf6, "Venkatesan et al. (ICACCS 2024)", "ML/DL SRAM fault diagnosis motivation; we isolate PVT drift via matched healthy references.", font_size=24, space_after=0)

    # SLIDE 7: Why Reference Ratios Matter
    s7 = prs.slides.add_slide(blank_layout)
    add_slide_header(s7, "Matched Normalization vs Additive & Raw Controls")
    tf7 = s7.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(11.7), Inches(5.4)).text_frame
    tf7.word_wrap = True
    add_bullet_point(tf7, "5 Raw Base Inputs (Table IV)", "Random Forest achieves 73.48% LOCO accuracy (36.67% worst corner).", font_size=24, space_after=16)
    add_bullet_point(tf7, "5 Raw + 5 Reference Inputs", "Concatenating raw target and reference features yields 76.74% (max_features=2) or 79.56% (sqrt).", font_size=24, space_after=16)
    add_bullet_point(tf7, "5 Differences vs 5 Ratios", "Target minus reference reaches 98.52% (80.00% floor); ratio normalization reaches 99.11% (83.33% floor).", font_size=24, space_after=16)
    add_bullet_point(tf7, "Full Invariant & Ratios-Only", "8 ratios achieve 99.48% (90.00% floor); 8 ratios + 4 flags achieve 99.33% (90.00% floor).", font_size=24, space_after=0)

    # SLIDE 8: End-to-End Pipeline
    s8 = prs.slides.add_slide(blank_layout)
    add_slide_header(s8, "Automated End-to-End Simulation & ML Pipeline")
    tf8 = s8.shapes.add_textbox(Inches(0.8), Inches(1.35), Inches(5.6), Inches(5.6)).text_frame
    tf8.word_wrap = True
    add_bullet_point(tf8, "1. Fault Injection", "Modifies clean 180 nm template per corner without compounding.", font_size=22, space_after=12)
    add_bullet_point(tf8, "2. PVT Composition", "Scales VDD, pulses, ICs, DC bounds, and .temp across 45 corners.", font_size=22, space_after=12)
    add_bullet_point(tf8, "3. LTspice Batch Runner", "Executes 9,765 runs with log parsing and DC monotonicity checks.", font_size=22, space_after=12)
    add_bullet_point(tf8, "4. Feature Normalization", "Forms 5 reference-normalized and 3 internal dimensionless ratios.", font_size=22, space_after=12)
    add_bullet_point(tf8, "5. Benchmark & SHAP", "Evaluates LOCO, LOSO, joint holdouts, noise, and Tree SHAP.", font_size=22, space_after=0)
    flow_img = _find_fig("methodology_flowchart.png")
    if flow_img.exists():
        s8.shapes.add_picture(str(flow_img), Inches(6.6), Inches(1.5), Inches(6.1), Inches(4.5))

    # SLIDE 9: Dataset & Numerical Audits
    s9 = prs.slides.add_slide(blank_layout)
    add_slide_header(s9, "Benchmark Dataset Completeness & Row Status")
    tf9 = s9.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(11.7), Inches(5.4)).text_frame
    tf9.word_wrap = True
    add_bullet_point(tf9, "1,350 Observations x 34 Columns", "3 process corners x 3 VDD x 5 temperatures = 45 corners x 30 configs; 0 NaNs/Infs.", font_size=24, space_after=16)
    add_bullet_point(tf9, "Convergence & Fallbacks", "1,327 rows marked converged, 23 nonconverged; 225 bridges use 20 ns delay fallback codes.", font_size=24, space_after=16)
    add_bullet_point(tf9, "Flagged Read-SNM Corner", "TT, 0.9 V, 0 C healthy row marked converged despite 106 mV nonmonotonic sweep; omitted in check (99.32%).", font_size=24, space_after=16)
    add_bullet_point(tf9, "Bridge-Free Complete Subset", "Excluding bridges, flagged corner, and nonconverged/fallback rows leaves 1,049 rows (RF 99.62% normalized).", font_size=24, space_after=0)

    # SLIDE 10: Dispersion Suppression
    s10 = prs.slides.add_slide(blank_layout)
    add_slide_header(s10, "Cross-Corner Dispersion at Fixed 5 kOhm Open")
    tf10 = s10.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(6.0), Inches(5.4)).text_frame
    tf10.word_wrap = True
    add_bullet_point(tf10, "M5 5 kOhm Open (43 rows)", "Write-delay CV falls from 15.05% to 3.66%; bitline-swing CV falls from 36.38% to 2.28%.", font_size=24, space_after=14)
    add_bullet_point(tf10, "M6 5 kOhm Open (41 rows)", "Write-delay CV falls from 17.28% to 2.50%; bitline-swing CV falls from 37.01% to 2.30%.", font_size=24, space_after=14)
    add_bullet_point(tf10, "Signature Preservation", "Mean write-delay ratios stay 1.311 (M5) and 1.382 (M6); swing ratio stays 0.978.", font_size=24, space_after=14)
    add_bullet_point(tf10, "Read SNM Clean Check", "Omitting TT 0.9 V 0 C gives 1.00% (M5) and 1.03% (M6) read-SNM CV.", font_size=24, space_after=0)
    disp_img = _find_fig("fig1_feature_dispersion_comparison.png")
    if disp_img.exists():
        s10.shapes.add_picture(str(disp_img), Inches(6.9), Inches(1.8), Inches(5.9), Inches(3.2))

    # SLIDE 11: LOCO Results
    s11 = prs.slides.add_slide(blank_layout)
    add_slide_header(s11, "Four-Classifier 45-Fold LOCO Results (Table III)")
    tf11 = s11.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(6.2), Inches(5.4)).text_frame
    tf11.word_wrap = True
    add_bullet_point(tf11, "Random Forest", "75.11% -> 99.33% pooled (+24.22 pp); worst-corner floor rises 50.00% -> 90.00% (39/45 perfect).", font_size=24, space_after=14)
    add_bullet_point(tf11, "HistGradientBoosting", "77.56% -> 99.41% pooled (+21.85 pp; 8 errors); worst-corner 40.00% -> 86.67%.", font_size=24, space_after=14)
    add_bullet_point(tf11, "Decision Tree", "73.56% -> 98.44% pooled (+24.89 pp); worst-corner 36.67% -> 63.33%.", font_size=24, space_after=14)
    add_bullet_point(tf11, "Logistic Regression (Scaled)", "Training-fold StandardScaler: 75.63% -> 86.22% (+10.59 pp); worst-corner 40.00% -> 63.33%.", font_size=24, space_after=0)
    loco_img = _find_fig("fig2_cross_pvt_loco_accuracy.png")
    if loco_img.exists():
        s11.shapes.add_picture(str(loco_img), Inches(7.1), Inches(1.65), Inches(5.6), Inches(3.7))

    # SLIDE 12: Generalization & Holdout
    s12 = prs.slides.add_slide(blank_layout)
    add_slide_header(s12, "Severity & Joint Corner-Parameter Holdout")
    tf12 = s12.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(6.1), Inches(5.4)).text_frame
    tf12.word_wrap = True
    add_bullet_point(tf12, "LOSO Interior (S2–S5)", "99.11% (S2, S3), 99.56% (S4), and 100.00% (S5, S6) accuracy with eight ratios.", font_size=24, space_after=14)
    add_bullet_point(tf12, "LOSO Boundary S1", "88.89% (200/225); 200 Ohm opens account for 21 of 25 errors (69/90 = 76.67%).", font_size=24, space_after=14)
    add_bullet_point(tf12, "Joint Corner + Parameter Holdout", "Withholding corner + S3/S4 yields 446/450 = 99.11% pooled accuracy (99.03% balanced).", font_size=24, space_after=14)
    add_bullet_point(tf12, "Confusion Errors (1,350 rows)", "Normalized RF makes only 9 errors across all 45 held-out folds (99.33%).", font_size=24, space_after=0)
    cm_img = _find_fig("fig5_confusion_matrix.png")
    if cm_img.exists():
        s12.shapes.add_picture(str(cm_img), Inches(7.1), Inches(1.45), Inches(5.4), Inches(5.4))

    # SLIDE 13: SHAP & Noise Sensitivity
    s13 = prs.slides.add_slide(blank_layout)
    add_slide_header(s13, "Tree SHAP Attribution & Row-Wise Noise Sensitivity")
    tf13 = s13.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(6.0), Inches(5.4)).text_frame
    tf13.word_wrap = True
    add_bullet_point(tf13, "Top Global SHAP Features", "t_write_norm (0.0789), dv_bl_norm (0.0776), and snm_read_norm (0.0567) lead full-data attribution.", font_size=24, space_after=14)
    add_bullet_point(tf13, "Class Physical Alignment", "Swing leads opens (0.1414); read SNM/swing lead access drift; write delay/hold SNM lead storage drift.", font_size=24, space_after=14)
    add_bullet_point(tf13, "Row-Wise Noise Sensitivity", "Shared multiplier N(1, sigma^2) across 8 ratios gives 94.22% pooled at sigma=5% and 90.67% at sigma=15%.", font_size=24, space_after=14)
    add_bullet_point(tf13, "Timing Pilot (35 Decks)", "One worker gave the lowest median time (52.11 s vs 81.82 s at 8 workers) on the tested 4-core laptop.", font_size=24, space_after=0)
    noise_img = _find_fig("fig6_reference_mismatch_sensitivity.png")
    if noise_img.exists():
        s13.shapes.add_picture(str(noise_img), Inches(7.0), Inches(1.75), Inches(5.7), Inches(4.0))

    # SLIDE 14: Verification & Limitations
    s14 = prs.slides.add_slide(blank_layout)
    add_slide_header(s14, "Automated Verification & Scope Boundaries")
    tf14 = s14.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(11.7), Inches(5.4)).text_frame
    tf14.word_wrap = True
    add_bullet_point(tf14, "Automated Regression & Physics Checks", "63/63 pytest unit and live LTspice tests pass; 7/7 validation checkpoints pass.", font_size=24, space_after=16)
    add_bullet_point(tf14, "Reproduction Script", "scripts/reproduce_manuscript_checks.py reproduces Table II, Table III, Table IV, fallbacks, and SHAP.", font_size=24, space_after=16)
    add_bullet_point(tf14, "Scope Limits", "Deterministic 180 nm Level-1 models and global corners; silicon variability requires Monte Carlo realizations.", font_size=24, space_after=16)
    add_bullet_point(tf14, "Conference Submission Status", "6-page anonymous INDIACom-2027 US Letter PDF verified; check portal for .docx / MSW_A4_format requirements.", font_size=24, space_after=0)

    # SLIDE 15: References
    s15 = prs.slides.add_slide(blank_layout)
    add_slide_header(s15, "Key References Used in INDIACom Manuscript")
    tf15 = s15.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(11.7), Inches(5.4)).text_frame
    tf15.word_wrap = True
    add_bullet_point(tf15, "[1] E. Seevinck, F. J. List, J. Lohstroh", "\"Static-noise margin analysis of MOS SRAM cells,\" IEEE JSSC, vol. SC-22, no. 5, 1987.", font_size=22, space_after=14)
    add_bullet_point(tf15, "[2] S. Mukhopadhyay, Q. Chen, K. Roy", "\"Memories in scaled technologies,\" Proc. IEEE 10th DDECS, pp. 1–6, 2007.", font_size=22, space_after=14)
    add_bullet_point(tf15, "[3] S. S. Sabade & D. M. H. Walker", "\"Comparison of effectiveness of current ratio and delta-IDDQ tests,\" ICVD, pp. 889–894, 2004.", font_size=22, space_after=14)
    add_bullet_point(tf15, "[4] F. Pedregosa et al. & S. M. Lundberg / S.-I. Lee", "\"Scikit-learn,\" JMLR 12, 2011; \"Tree SHAP / Unified Predictions,\" NeurIPS, 2017.", font_size=22, space_after=14)
    add_bullet_point(tf15, "[5] C. Venkatesan et al.", "\"Deep learning based fault detection and classification in SRAM cells,\" ICACCS, 2024.", font_size=22, space_after=0)

    OUTPUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUTPUT_PPTX))
    print(f"BTP Presentation saved at: {OUTPUT_PPTX}")


if __name__ == "__main__":
    build_presentation()
