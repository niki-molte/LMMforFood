"""
tables.py
=========
Summary tables printed to the terminal during the evaluation.
Macronutrient cells report MAE±SD (MAE%), where SD is the sample standard
deviation (ddof=1) of per-recipe absolute errors.
"""
from . import style as st
from .data_utils import parse_model_name


def _fmt_macro_cell(m: dict, field: str) -> str:
    mae = m.get(f"{field}_MAE", 0.0)
    mae_pct = m.get(f"{field}_MAE_%", 0.0)
    sd = m.get(f"{field}_MAE_sd")
    if sd is not None:
        return f"{mae:.1f}±{sd:.1f} ({mae_pct:.1f}%)"
    return f"{mae:.1f} ({mae_pct:.1f}%)"


def print_summary_tables(all_nlp_results: dict, all_macro_results: dict, variants: list):
    """Per-model table (hardware group x strategy)."""
    print("\n" + "=" * 155)
    print(" " * 60 + "METRICS SUMMARY TABLE")
    print("=" * 155)

    models = list(all_macro_results.keys())
    models_sorted = []
    variant_order = list(variants) + ["Standard Optuna", "Two-Step Optuna", "YOLO Optuna"]
    for g in st.GROUPS:
        for v in variant_order:
            for m in models:
                mg, mv = parse_model_name(m)
                if mg == g and mv == v:
                    models_sorted.append(m)

    if all_nlp_results:
        print("\n--- NLP METRICS ---")
        header = f"{'Group':<10} | {'Variant':<25} | {'F1':<6} | {'F1 (Std)':<8} | {'IoU':<6} | {'IoU (Std)':<9}"
        print("-" * len(header))
        print(header)
        print("-" * len(header))
        for mod in models_sorted:
            if mod in all_nlp_results:
                g, v = parse_model_name(mod)
                res = all_nlp_results[mod]
                f1_ns = res["Non-Standardized"]["F1"]
                f1_s = res["Standardized"]["F1"]
                iou_ns = res["Non-Standardized"]["IoU"]
                iou_s = res["Standardized"]["IoU"]
                print(f"{g:<10} | {v:<25} | {f1_ns:.4f} | {f1_s:.4f}   | {iou_ns:.4f} | {iou_s:.4f}")
        print("-" * len(header))

    if all_macro_results:
        for subset in ["overall", "exact_match"]:
            title = ("MACRONUTRIENTS METRICS (OVERALL) — MAE±SD (MAE%)"
                     if subset == "overall" else
                     "MACRONUTRIENTS METRICS (EXACT MATCH) — MAE±SD (MAE%)")
            print(f"\n--- {title} ---")
            header = (f"{'Group':<10} | {'Variant':<25} | {'Calories':<22} | {'Mass':<22} | "
                      f"{'Fat':<22} | {'Carbs':<22} | {'Protein':<22}")
            print("-" * len(header))
            print(header)
            print("-" * len(header))

            if subset == "overall":
                b = st.BASELINE
                cal_str = _fmt_macro_cell(b, "calories")
                mass_str = _fmt_macro_cell(b, "mass")
                fat_str = _fmt_macro_cell(b, "fat")
                carb_str = _fmt_macro_cell(b, "carbohydrates")
                prot_str = _fmt_macro_cell(b, "protein")
                print(f"{'Baseline':<10} | {'Nutrition 5k (2D Direct)':<25} | {cal_str:<22} | "
                      f"{mass_str:<22} | {fat_str:<22} | {carb_str:<22} | {prot_str:<22}")
                print("-" * len(header))

            for mod in models_sorted:
                if mod in all_macro_results:
                    g, v = parse_model_name(mod)
                    r = all_macro_results[mod][subset]
                    cal_str = _fmt_macro_cell(r, "calories")
                    mass_str = _fmt_macro_cell(r, "mass")
                    fat_str = _fmt_macro_cell(r, "fat")
                    carb_str = _fmt_macro_cell(r, "carbohydrates")
                    prot_str = _fmt_macro_cell(r, "protein")
                    print(f"{g:<10} | {v:<25} | {cal_str:<22} | {mass_str:<22} | {fat_str:<22} | "
                          f"{carb_str:<22} | {prot_str:<22}")
            print("-" * len(header))
            print()


def print_optuna_strategy_tables(results: dict, strategies: list):
    """One table for each Optuna strategy with MAE±SD (MAE%)."""
    for strategy in strategies:
        label = st.OPTUNA_STRATEGY_LABELS.get(strategy, strategy)
        print(f"\n{'=' * 165}")
        print(f"{' ' * 50}OPTUNA STRATEGY: {label.upper()}")
        print("=" * 165)

        for subset, subset_title in [("overall", "OVERALL MAE±SD (MAE %)"),
                                     ("exact_match", "EXACT MATCH MAE±SD (MAE %)")]:
            print(f"\n--- {subset_title} ---")
            header = (
                f"{'Group':<12} | {'Variant':<25} | "
                f"{'Calories':<22} | {'Mass':<22} | "
                f"{'Fat':<22} | {'Carbs':<22} | {'Protein':<22}"
            )
            sep = "-" * len(header)
            print(sep)
            print(header)
            print(sep)

            def _fmt(entry):
                if entry is None or "macro" not in entry or subset not in entry["macro"]:
                    return "N/A", "N/A", "N/A", "N/A", "N/A"
                m = entry["macro"][subset]
                return (
                    _fmt_macro_cell(m, "calories"),
                    _fmt_macro_cell(m, "mass"),
                    _fmt_macro_cell(m, "fat"),
                    _fmt_macro_cell(m, "carbohydrates"),
                    _fmt_macro_cell(m, "protein"),
                )

            col_specs = [
                ("Standard",         lambda g, p, s=strategy: results.get(g, {}).get(f"{p} ({st.STANDARD_BASE_KEY})")),
                ("Standard Optuna",  lambda g, p, s=strategy: results.get(g, {}).get(f"{p} ({s}_std)")),
                ("Two-Step",         lambda g, p, s=strategy: results.get(g, {}).get(f"{p} ({st.TWOSTEP_BASE_KEY})")),
                ("Two-Step Optuna",  lambda g, p, s=strategy: results.get(g, {}).get(f"{p} ({s}_ts)")),
                ("YOLO",             lambda g, p, s=strategy: results.get(g, {}).get(f"{p} ({st.YOLO_BASE_KEY})")),
                ("YOLO Optuna",      lambda g, p, s=strategy: results.get(g, {}).get(f"{p} ({s})")),
            ]

            for g in st.GROUPS:
                for prefix in st.EXAMPLES:
                    for col_label, getter in col_specs:
                        variant_label = f"{prefix} ({col_label})"
                        cal, mass, fat, carbs, prot = _fmt(getter(g, prefix))
                        print(
                            f"{g:<12} | {variant_label:<25} | "
                            f"{cal:<22} | {mass:<22} | "
                            f"{fat:<22} | {carbs:<22} | {prot:<22}"
                        )

            print(sep)


def print_few_shot_summary_tables(all_few_shot_results: dict, few_shot_variants: list):
    """Few-shot table (NLP + Macro overall/exact_match with MAE±SD)."""
    print("\n" + "=" * 165)
    print(" " * 65 + "FEW-SHOT SUMMARY TABLE")
    print("=" * 165)

    print("\n--- FEW-SHOT NLP METRICS ---")
    header_nlp = (f"{'Group':<12} | {'Variant':<25} | {'F1 (Non-Std)':<12} | {'F1 (Std)':<10} | "
                  f"{'IoU (Non-Std)':<13} | {'IoU (Std)':<10}")
    print("-" * len(header_nlp))
    print(header_nlp)
    print("-" * len(header_nlp))
    for g in st.GROUPS:
        for v in few_shot_variants:
            res = all_few_shot_results.get(g, {}).get(v)
            if res and "nlp" in res and "Standardized" in res["nlp"]:
                f1_s = res["nlp"]["Standardized"]["F1"]
                iou_s = res["nlp"]["Standardized"]["IoU"]
                f1_ns = res["nlp"]["Non-Standardized"]["F1"]
                iou_ns = res["nlp"]["Non-Standardized"]["IoU"]
                print(f"{g:<12} | {v:<25} | {f1_ns:<12.4f} | {f1_s:<10.4f} | {iou_ns:<13.4f} | {iou_s:<10.4f}")
            else:
                print(f"{g:<12} | {v:<25} | {'N/A':<12} | {'N/A':<10} | {'N/A':<13} | {'N/A':<10}")
    print("-" * len(header_nlp))

    header_macro = (f"{'Group':<12} | {'Variant':<25} | {'Calories':<22} | {'Mass':<22} | "
                     f"{'Fat':<22} | {'Carbs':<22} | {'Protein':<22}")

    for subset, title in [("overall", "Overall MAE±SD (MAE %)"), ("exact_match", "Exact Match MAE±SD (MAE %)")]:
        print(f"\n--- FEW-SHOT MACRO METRICS ({title}) ---")
        print("-" * len(header_macro))
        print(header_macro)
        print("-" * len(header_macro))
        for g in st.GROUPS:
            for v in few_shot_variants:
                res = all_few_shot_results.get(g, {}).get(v)
                if res and "macro" in res and subset in res["macro"]:
                    m = res["macro"][subset]
                    cal = _fmt_macro_cell(m, "calories")
                    mass = _fmt_macro_cell(m, "mass")
                    fat = _fmt_macro_cell(m, "fat")
                    carbs = _fmt_macro_cell(m, "carbohydrates")
                    prot = _fmt_macro_cell(m, "protein")
                    print(f"{g:<12} | {v:<25} | {cal:<22} | {mass:<22} | {fat:<22} | {carbs:<22} | {prot:<22}")
                else:
                    print(f"{g:<12} | {v:<25} | {'N/A':<22} | {'N/A':<22} | {'N/A':<22} | {'N/A':<22} | {'N/A':<22}")
        print("-" * len(header_macro))


def print_prompting_technique_comparison_table(results: dict):
    """Single table for Standard, Standard Optuna, Two-Step, Two-Step Optuna, YOLO and YOLO Optuna."""
    strategies = ["Standard", "Standard Optuna", "Two-Step", "Two-Step Optuna", "YOLO", "YOLO Optuna"]
    print("\n" + "=" * 165)
    print(" " * 55 + "PROMPTING + OPTUNA SUMMARY TABLE")
    print("=" * 165)

    for subset, title in [("overall", "OVERALL MAE±SD (MAE %)"),
                          ("exact_match", "EXACT MATCH MAE±SD (MAE %)")]:
        print(f"\n--- {title} ---")
        header = (
            f"{'Group':<12} | {'Variant':<25} | "
            f"{'Calories':<22} | {'Mass':<22} | "
            f"{'Fat':<22} | {'Carbs':<22} | {'Protein':<22}"
        )
        sep = "-" * len(header)
        print(sep)
        print(header)
        print(sep)

        for g in st.GROUPS:
            for prefix in st.EXAMPLES:
                for strategy in strategies:
                    variant_label = f"{prefix} ({strategy})"
                    entry = results.get(g, {}).get(variant_label)
                    if entry and "macro" in entry and subset in entry["macro"]:
                        m = entry["macro"][subset]
                        cal   = _fmt_macro_cell(m, "calories")
                        mass  = _fmt_macro_cell(m, "mass")
                        fat   = _fmt_macro_cell(m, "fat")
                        carbs = _fmt_macro_cell(m, "carbohydrates")
                        prot  = _fmt_macro_cell(m, "protein")
                    else:
                        cal = mass = fat = carbs = prot = "N/A"
                    print(
                        f"{g:<12} | {variant_label:<25} | "
                        f"{cal:<22} | {mass:<22} | "
                        f"{fat:<22} | {carbs:<22} | {prot:<22}"
                    )

        print(sep)
