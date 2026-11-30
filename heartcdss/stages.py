"""The eight stages of the manuscript framework (Fig. 1, CRISP-DM) and the
pipeline steps, output tables and calculation files that implement each one.

    python scripts/stage4_model_comparison.py     # runs stages 1-4 and prints stage 4
"""
from .config import load_config
from .pipeline import STEPS, Run

STAGES = {
    1: dict(name="Data acquisition (UCI)", steps=["step_01_data", "step_02_eda"],
            manuscript="Sec. Dataset; Table 1 (features); Results para. 1; Table 4; Fig. feature distribution",
            tables=["table1_data_dictionary", "table4_descriptive", "pearson_feature_target", "class_medians"],
            calc=["01_data_acquisition.md", "02_exploratory_analysis.md"]),
    2: dict(name="Preprocessing", steps=["step_03_split", "step_04_preprocessing"],
            manuscript="Table 2 (imputation, one-hot, StandardScaler fitted on training rows only)",
            tables=["preprocessing_scaler_train"], calc=["04_preprocessing.md"]),
    3: dict(name="Stratified splitting (60/20/20)", steps=["step_03_split"],
            manuscript="Table 2 (data splitting); Sec. Statistical Analysis (243 + 60)",
            tables=["split_assignment"], calc=["03_stratified_split.md"]),
    4: dict(name="Model comparison (9 algorithms)", steps=["step_05_model_comparison", "step_06_delong"],
            manuscript="Table 3; Table 5 (DeLong + Holm); Figs. stability violin, model comparison, AUC comparison",
            tables=["table3_model_comparison_cv", "cv_folds_all_seeds", "validation_set_metrics",
                    "table5_delong_oof_train", "table5_delong_validation"],
            calc=["05_model_comparison_cv.md", "06_delong_holm.md"]),
    5: dict(name="Hyperparameter tuning (GridSearchCV)", steps=["step_07_tuning"],
            manuscript="Sec. Hyperparameter Optimization; Table 6; 2.3 % AUC gain; computational cost",
            tables=["table6_hyperparameters", "grid_svm_rbf", "grid_adaboost", "grid_logreg", "grid_svm_linear"],
            calc=["07_hyperparameter_tuning.md"]),
    6: dict(name="Final model", steps=["step_08_final_model"],
            manuscript="Sec. Final Evaluation para. 1 (selection, refit on 243 rows)",
            tables=["final_model_selection"], calc=["08_final_model.md"]),
    7: dict(name="Final evaluation (independent test set)", steps=["step_09_test_evaluation"],
            manuscript="Table 7; ROC curve; Youden cut-off; confusion matrix",
            tables=["table7_final_test", "roc_curve_test", "test_predictions"],
            calc=["09_final_test_evaluation.md"]),
    8: dict(name="Interpretability (permutation importance)", steps=["step_10_importance"],
            manuscript="Table 8; Figs. top-10 importance, cumulative contribution, feature distribution",
            tables=["table8_permutation_importance", "permutation_importance_all_repeats"],
            calc=["10_permutation_importance.md"]),
}


def required_steps(stage):
    """All pipeline steps needed to compute `stage` (its own plus every earlier one)."""
    last = max(STEPS.index(s) for s in STAGES[stage]["steps"])
    return STEPS[: last + 1]


def run_stage(stage, out=None):
    """Writes to outputs/stages/stage<N>/ so the canonical outputs/ of run_all.py are never overwritten."""
    import pandas as pd

    st = STAGES[stage]
    print(f"=== Stage {stage}: {st['name']} ===\nmanuscript: {st['manuscript']}")
    run = Run(load_config(), out or f"outputs/stages/stage{stage}").run_steps(required_steps(stage))
    run.save()
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.precision", 4):
        for t in st["tables"]:
            df = pd.read_csv(run.out / "tables" / f"{t}.csv")
            print(f"\n--- outputs/stages/stage{stage}/tables/{t}.csv ({len(df)} rows) ---")
            print(df.head(15).to_string(index=False))
    print("\ncalculation demonstration: " + ", ".join(f"calculations/{c}" for c in st["calc"]))
    return run
