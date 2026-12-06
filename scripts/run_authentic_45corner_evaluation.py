"""Evaluate four classifiers on the stored 1,350-row, 45-corner PVT dataset.

Runs the leave-one-corner-out benchmark, normalization ablation, severity and
joint holdouts, normalized-feature noise sensitivity, and Tree SHAP analysis.
Writes independent rerun outputs to reports/experiments/evaluation_45corner.
For the corrected manuscript's dispersion, Random Forest sensitivity checks,
and SHAP rankings without rewriting figures, use reproduce_manuscript_checks.py.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, recall_score,
    confusion_matrix, classification_report
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.reproduce_manuscript_checks import (
    FLAGS, RAW_BASE, RATIO_INPUTS, RAW_INPUTS, joint_holdout_predictions, loco_predictions,
    matched_control_inputs, paper_classifiers, severity_holdout, shap_importance,
)

DATA_PATH = PROJECT_ROOT / "data" / "sram_fault_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "experiments" / "evaluation_45corner"


def save_figure(fig, filename):
    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches='tight')
    print(f"  [SAVED] {path}")


def save_shap_outputs(data, class_names):
    ranking = shap_importance(data)
    global_scores = ranking["Global"].rename("Mean_Abs_SHAP").rename_axis("Feature").reset_index()
    global_scores["Rank"] = global_scores.index + 1
    global_scores.to_csv(OUTPUT_DIR / "table5_shap_importance.csv", index=False)
    print(global_scores.head(6).to_string(index=False))

    figure, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(data=global_scores, x="Mean_Abs_SHAP", y="Feature", hue="Feature",
                palette="viridis", legend=False, ax=ax)
    ax.set_title("Global feature importance via Tree SHAP")
    ax.set_xlabel("Mean absolute SHAP value (probability units)")
    save_figure(figure, "fig4a_shap_summary.png")
    plt.close(figure)

    scores_by_class = ranking.drop(columns="Global")
    scores_by_class.columns = class_names
    figure, ax = plt.subplots(figsize=(8, 5))
    scores_by_class.plot(kind="barh", stacked=True, ax=ax, colormap="tab10")
    ax.invert_yaxis()
    ax.set_title("Feature importance by class output")
    ax.set_xlabel("Sum of per-class mean absolute SHAP values (probability units)")
    ax.legend(title="Fault class")
    save_figure(figure, "fig4b_shap_class_importance.png")
    plt.close(figure)


def main():
    print("=" * 70)
    print("AUTHENTIC 45-CORNER (1,350 SAMPLES) ML EVALUATION & BENCHMARKING")
    print("=" * 70)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    n_samples = len(df)
    n_corners = df['corner_id'].nunique()
    print(f"Loaded dataset: {n_samples} samples across {n_corners} corners.")
    if 'process_corner' in df.columns:
        print("Process corner breakdown:\n", df['process_corner'].value_counts().to_string())
    print("\nFault class breakdown:\n", df['fault_name'].value_counts().to_string())

    # Feature subsets
    inv_8 = RATIO_INPUTS[:-len(FLAGS)]
    inv_12 = RATIO_INPUTS
    raw_5 = RAW_BASE
    raw_all = RAW_INPUTS
    flags_only = FLAGS

    # -----------------------------------------------------------------------
    # 1. LOCO Helper
    # -----------------------------------------------------------------------
    def run_loco_eval(model_fn, data_df, features):
        all_trues, all_preds = loco_predictions(data_df, features, model_fn)
        correct = pd.Series(all_trues == all_preds, index=data_df.index)
        corner_accs = correct.groupby(data_df['corner_id']).mean().to_dict()

        c_vals = list(corner_accs.values())
        acc = accuracy_score(all_trues, all_preds)
        bal_acc = balanced_accuracy_score(all_trues, all_preds)
        macro_f1 = f1_score(all_trues, all_preds, average='macro')

        return {
            'accuracy': acc,
            'balanced_accuracy': bal_acc,
            'macro_f1': macro_f1,
            'corner_mean': np.mean(c_vals),
            'corner_std': np.std(c_vals),
            'corner_min': np.min(c_vals),
            'corner_max': np.max(c_vals),
            'corner_dict': corner_accs,
            'perfect_corners': sum(a >= 0.9999 for a in c_vals),
            'trues': all_trues,
            'preds': all_preds
        }

    # -----------------------------------------------------------------------
    # 3. Model Benchmark across 45 Corners (Table III)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 50)
    print("CROSS-PVT LOCO BENCHMARK ACROSS 45 CORNERS")
    print("=" * 50)

    models = paper_classifiers()

    table_iii_rows = []
    loco_results_store = {}

    for name, model_fn in models.items():
        res_raw = run_loco_eval(model_fn, df, df[raw_all])
        res_inv = run_loco_eval(model_fn, df, df[inv_12])
        loco_results_store[name] = {'raw': res_raw, 'inv': res_inv}

        gain = (res_inv['accuracy'] - res_raw['accuracy']) * 100

        row = {
            'Model': name,
            'Raw_Acc': res_raw['accuracy'],
            'Raw_Min': res_raw['corner_min'],
            'Inv_Acc': res_inv['accuracy'],
            'Inv_Min': res_inv['corner_min'],
            'Gain_Pct': gain,
            'Perfect_Corners': f"{res_inv['perfect_corners']}/{n_corners}",
            'Inv_BalAcc': res_inv['balanced_accuracy'],
            'Inv_MacroF1': res_inv['macro_f1']
        }
        table_iii_rows.append(row)
        print(f"{name:22s} | Raw: {res_raw['accuracy']*100:6.2f}% (Min {res_raw['corner_min']*100:5.2f}%) | "
              f"Inv: {res_inv['accuracy']*100:6.2f}% (Min {res_inv['corner_min']*100:5.2f}%) | "
              f"Gain: +{gain:5.2f}% | Perfect: {res_inv['perfect_corners']}/{n_corners}")

    df_table_iii = pd.DataFrame(table_iii_rows)
    df_table_iii.to_csv(OUTPUT_DIR / "table3_loco_benchmark.csv", index=False)

    # -----------------------------------------------------------------------
    # 4. Controlled Normalization Operator Ablation (Table III Ablation)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 50)
    print("3. CONTROLLED FEATURE NORMALIZATION ABLATION")
    print("=" * 50)

    rf_fn = models["Random Forest"]
    matched_rf = lambda: rf_fn().set_params(max_features=2)
    ablation = {
        name: run_loco_eval(matched_rf, df, features)
        for name, features in matched_control_inputs(df).items()
    }
    res_full12 = loco_results_store["Random Forest"]["inv"]
    ablation.update({
        "Ratios only (8)": run_loco_eval(rf_fn, df, df[inv_8]),
        "Ratios and flags (12)": res_full12,
        "Flags only (4)": run_loco_eval(rf_fn, df, df[flags_only]),
    })

    ablation_rows = [
        {
            "Config": name, "LOCO_Acc": result["accuracy"], "Bal_Acc": result["balanced_accuracy"],
            "Macro_F1": result["macro_f1"], "Worst_Corner": result["corner_min"],
        }
        for name, result in ablation.items()
    ]
    df_ablation_summary = pd.DataFrame(ablation_rows)
    print(df_ablation_summary.to_string(index=False), flush=True)
    df_ablation_summary.to_csv(OUTPUT_DIR / "table4_rf_controls.csv", index=False)

    # -----------------------------------------------------------------------
    # 5. Defect Severity Generalization (Table V)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 50)
    print("4. LEAVE-ONE-SEVERITY-OUT (LOSO) ANALYSIS")
    print("=" * 50)

    loso_results = []
    for rank, test, predictions in severity_holdout(df):
        correct = int((predictions == test["fault_class"]).sum())
        loso_results.append({
            "Rank": rank,
            "Correct": correct,
            "Fault_Acc": correct / len(test),
            "Fault_Samples": len(test),
        })

    df_loso = pd.DataFrame(loso_results)
    print(df_loso.to_string(index=False), flush=True)
    df_loso.to_csv(OUTPUT_DIR / "table5_loso_generalization.csv", index=False)

    # -----------------------------------------------------------------------
    # 6. Joint Holdout Stress Test (Experiment C)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 50)
    print("5. JOINT PVT & SEVERITY HOLDOUT")
    print("=" * 50)

    joint_trues, joint_preds, _ = joint_holdout_predictions(df, inv_8)
    exp_c_acc = accuracy_score(joint_trues, joint_preds)
    exp_c_bal = recall_score(
        joint_trues, joint_preds, labels=np.unique(joint_trues), average="macro", zero_division=0
    )
    print(f"Joint corner and severity holdout across {len(joint_trues)} samples:")
    print(f"  Accuracy:          {exp_c_acc*100:.2f}%")
    print(f"  Balanced Accuracy: {exp_c_bal*100:.2f}%")

    # -----------------------------------------------------------------------
    # 7. Exact Confusion Matrix (Fig. 5)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 50)
    print("6. POOLED CONFUSION MATRIX (EXACT COUNTS ON 1,350 SAMPLES)")
    print("=" * 50)

    cm = confusion_matrix(res_full12['trues'], res_full12['preds'])
    print("Confusion Matrix Counts (Rows=True, Cols=Pred):")
    print(cm)
    total_samples = int(np.sum(cm))
    correct = int(np.trace(cm))
    misclass = total_samples - correct
    print(f"Total samples: {total_samples}")
    print(f"Correct:       {correct} ({correct/total_samples*100:.2f}%)")
    print(f"Misclassified: {misclass} ({misclass/total_samples*100:.2f}%)")

    # Per-class metrics
    class_names = ['Healthy', 'Open', 'Bridge', 'Store Vth', 'Access Vth']
    report = classification_report(res_full12['trues'], res_full12['preds'], target_names=class_names, digits=4)
    print("\nDetailed Per-Class Report:\n", report)

    # Plot Fig 5
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    fig5, ax5 = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='Blues', ax=ax5,
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Normalized Recall'})
    ax5.set_title(f'Pooled Cross-PVT LOCO Confusion Matrix\n({n_corners} PVT Corners, {n_samples} SPICE Samples, Acc={res_full12["accuracy"]*100:.2f}%)', fontsize=11, pad=12)
    ax5.set_xlabel('Predicted Fault Class', fontsize=11)
    ax5.set_ylabel('Ground Truth Physical Class', fontsize=11)
    save_figure(fig5, 'fig5_confusion_matrix.png')
    plt.close(fig5)

    # -----------------------------------------------------------------------
    # 8. Row-wise feature-noise study (conference Fig. 8)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 50)
    print("7. ROW-WISE FEATURE NOISE SENSITIVITY")
    print("=" * 50)

    sigmas = [0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.12, 0.15]
    pert_records = []

    for s in sigmas:
        np.random.seed(42)
        df_pert = df.copy()
        noise = np.random.normal(0, s, size=len(df_pert))
        for col in inv_8:
            df_pert[col] = df_pert[col] * (1.0 + noise)

        res_s = run_loco_eval(rf_fn, df_pert, df_pert[inv_8])
        pert_records.append({
            'Noise_Sigma': s,
            'Accuracy': res_s['accuracy'],
            'Balanced_Acc': res_s['balanced_accuracy'],
            'Worst_Corner': res_s['corner_min']
        })
        print(f"Noise sigma={s*100:4.1f}% | Acc: {res_s['accuracy']*100:6.2f}% | Worst Corner Floor: {res_s['corner_min']*100:5.2f}%")

    df_pert_res = pd.DataFrame(pert_records)
    df_pert_res.to_csv(OUTPUT_DIR / "feature_noise_sensitivity.csv", index=False)

    fig6, ax6 = plt.subplots(figsize=(7, 4.5))
    ax6.plot(df_pert_res['Noise_Sigma']*100, df_pert_res['Accuracy']*100, marker='o', color='#1f77b4', lw=2, label='Mean LOCO Accuracy')
    ax6.plot(df_pert_res['Noise_Sigma']*100, df_pert_res['Worst_Corner']*100, marker='s', color='#d62728', lw=2, linestyle='--', label='Worst-Corner Floor')
    ax6.plot(df_pert_res["Noise_Sigma"] * 100, df_pert_res["Balanced_Acc"] * 100,
             marker="^", color="#e87d20", lw=2, label="Balanced Accuracy")
    ax6.set_xlabel('Row-wise Gaussian feature-noise SD (%)', fontsize=11)
    ax6.set_ylabel('Diagnostic Accuracy [%]', fontsize=11)
    ax6.set_title('Row-wise feature noise with refitting at each level', fontsize=11)
    ax6.grid(True, linestyle='--', alpha=0.6)
    ax6.legend(frameon=True, loc='lower left')
    save_figure(fig6, 'feature_noise_sensitivity.png')
    plt.close(fig6)

    # -----------------------------------------------------------------------
    # 9. Tree SHAP Explainability & Global Importance (Fig. 4 & Table V)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 50)
    print("8. TREE SHAP EXPLAINABILITY ANALYSIS")
    print("=" * 50)
    try:
        save_shap_outputs(df, class_names)
    except ModuleNotFoundError as exc:
        if exc.name != "shap":
            raise
        print("Install shap to generate the attribution plots.")

    # -----------------------------------------------------------------------
    # 10. Generate Fig 1 (Dispersion Comparison) & Fig 2 (LOCO Accuracy Bars) & Fig 3 (Heatmap)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 50)
    print("9. REGENERATING FIGURES 1, 2, AND 3")
    print("=" * 50)

    # Fig 1: Raw vs Invariant CV comparison (Dispersion on Healthy Cells across 45 corners)
    df_h = df[df['fault_class'] == 0]
    cv_raw = [df_h[col].std() / df_h[col].mean() * 100 for col in raw_5]
    cv_inv = [df_h[col].std() / df_h[col].mean() * 100 for col in inv_8[:5]]

    # Clean subset for IDDQ annotation
    df_clean = df_h[df_h['converged'] == True]
    cv_inv_clean = [df_clean[col].std() / df_clean[col].mean() * 100 for col in inv_8[:5]]

    fig1, ax1 = plt.subplots(figsize=(8, 5))
    x = np.arange(len(raw_5))
    w = 0.35
    rects1 = ax1.bar(x - w/2, cv_raw, w, label='Raw Dynamic Features (Healthy)', color='#d62728', alpha=0.88, edgecolor='black', linewidth=0.8)
    rects2 = ax1.bar(x + w/2, cv_inv, w, label='Physics-Normalized Invariants (Healthy)', color='#2ca02c', alpha=0.88, edgecolor='black', linewidth=0.8)

    # Annotate bar values
    for rect in rects1:
        h = rect.get_height()
        ax1.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 4), textcoords='offset points',
                     ha='center', va='bottom', fontsize=9.5, fontweight='bold', color='#a01e1e')
    for idx, rect in enumerate(rects2):
        h = rect.get_height()
        txt = f'{h:.1f}%\n({cv_inv_clean[idx]:.1f}% converged)' if idx == 0 else f'{h:.1f}%'
        ax1.annotate(txt, xy=(rect.get_x() + rect.get_width() / 2, max(h, 1)),
                     xytext=(0, 4), textcoords='offset points',
                     ha='center', va='bottom', fontsize=9.5, fontweight='bold', color='#1b6e1b')

    ax1.set_xticks(x)
    ax1.set_xticklabels(['$I_{\\mathrm{DDQ}}$', '$t_{\\mathrm{write}}$', '$\\Delta V_{\\mathrm{BL}}$', '$\\mathrm{SNM}_{\\mathrm{Hold}}$', '$\\mathrm{SNM}_{\\mathrm{Read}}$'], fontsize=11, fontweight='bold')
    ax1.set_ylabel('Coefficient of Variation (CV) across 45 PVT Corners [%]', fontsize=11, fontweight='bold')
    ax1.set_title(f'Cross-PVT Dispersion Suppression (Healthy Cells, {n_corners} Corners)', fontsize=12, fontweight='bold', pad=12)
    ax1.set_ylim(0, 230)
    ax1.legend(frameon=True, fontsize=10, loc='upper right')
    ax1.grid(True, linestyle='--', alpha=0.4, axis='y')
    save_figure(fig1, 'healthy_feature_dispersion.png')
    plt.close(fig1)

    # Fig 2: Cross-PVT LOCO Accuracy comparison across models
    fig2, ax2 = plt.subplots(figsize=(8, 4.5))
    models_list = list(models.keys())
    x = np.arange(len(models_list))
    raw_means = [loco_results_store[m]['raw']['accuracy']*100 for m in models_list]
    inv_means = [loco_results_store[m]['inv']['accuracy']*100 for m in models_list]
    raw_mins = [loco_results_store[m]['raw']['corner_min']*100 for m in models_list]
    inv_mins = [loco_results_store[m]['inv']['corner_min']*100 for m in models_list]

    ax2.bar(x - w/2, raw_means, w, label='Raw Features (Mean)', color='#ff7f0e', alpha=0.85)
    ax2.bar(x + w/2, inv_means, w, label='Invariant Features (Mean)', color='#1f77b4', alpha=0.85)
    # Add error/floor markers
    for i in range(len(models_list)):
        ax2.plot([x[i] - w/2], [raw_mins[i]], marker='v', color='darkred', markersize=7)
        ax2.plot([x[i] + w/2], [inv_mins[i]], marker='^', color='darkblue', markersize=7)

    ax2.plot([], [], marker='v', color='darkred', linestyle='None', label='Raw Min Floor')
    ax2.plot([], [], marker='^', color='darkblue', linestyle='None', label='Invariant Min Floor')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models_list, fontsize=10)
    ax2.set_ylabel('LOCO Generalization Accuracy [%]', fontsize=11)
    ax2.set_ylim([40, 105])
    ax2.set_title(f'Cross-PVT LOCO Diagnostic Generalization Across Models\n({n_corners} Folds, {n_samples} Authentic SPICE Samples)', fontsize=11)
    ax2.legend(frameon=True, loc='lower right')
    ax2.grid(True, linestyle='--', alpha=0.5, axis='y')
    save_figure(fig2, 'loco_accuracy.png')
    plt.close(fig2)

    # Fig 3: RF PVT corner accuracy heatmap (3 panels for TT, FF, SS)
    rf_corner_dict = loco_results_store['Random Forest']['inv']['corner_dict']
    voltages = [0.9, 1.0, 1.1]
    temps = [-40, 0, 27, 75, 125]

    fig3, axes3 = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    procs = ['TT', 'FF', 'SS']

    for p_idx, p_name in enumerate(procs):
        grid = np.zeros((len(voltages), len(temps)))
        for v_i, v in enumerate(voltages):
            for t_i, t in enumerate(temps):
                t_str = f"M{abs(t)}C" if t < 0 else f"{t}C"
                v_str = f"{v:.1f}".replace('.', 'P') + 'V'
                c_id = f"{p_name}_C_{t_str}_{v_str}"
                grid[v_i, t_i] = rf_corner_dict[c_id] * 100

        ax = axes3[p_idx]
        sns.heatmap(grid, annot=True, fmt='.1f', cmap='Blues', vmin=90, vmax=100,
                    xticklabels=[f"{t}°C" for t in temps],
                    yticklabels=[f"{v:.1f}V" for v in voltages] if p_idx == 0 else False,
                    ax=ax, cbar=p_idx == 2, cbar_kws={'label': 'LOCO Accuracy [%]'} if p_idx == 2 else None)
        ax.set_title(f'Process: {p_name}', fontsize=11)
        ax.set_xlabel('Temperature', fontsize=10)
        if p_idx == 0:
            ax.set_ylabel('Supply Voltage ($V_{DD}$)', fontsize=10)

    fig3.suptitle(f'Random Forest LOCO Accuracy across all 45 PVT Corners\n(Mean Acc = {res_full12["accuracy"]*100:.2f}%, Worst Floor = {res_full12["corner_min"]*100:.2f}%)', fontsize=12, y=1.03)
    save_figure(fig3, 'fig3_rf_pvt_corner_heatmap.png')
    plt.close(fig3)

    print("\n" + "=" * 70)
    print("ALL 45-CORNER AUTHENTIC EVALUATIONS & FIGURE GENERATIONS COMPLETE!")
    print("=" * 70)


if __name__ == '__main__':
    main()
