"""
runners.py
==========
Evaluation orchestration: reads the predictions, computes the metrics
(via Nutrition5kEvaluator), manages the CSV/JSON cache and calls the
charts in plots.py.
"""
import os
import csv
import json

from . import style as st
from .evaluator import Nutrition5kEvaluator
from .data_utils import parse_model_name
from . import plots


def _is_twostep_file(filename):
    """Pure Two-Step file (hybrid variants are NOT included: they have no Optuna scalars)."""
    low = filename.lower()
    return "twostep" in low and "hybrid" not in low


def _entry_has_sd(entry):
    """True if a cached result already contains the dispersion (sample SD) values."""
    try:
        return "mass_MAE_sd" in entry["macro"]["overall"]
    except (KeyError, TypeError):
        return False


NLP_KEYS = ["P", "R", "F1", "IoU"]


def _csv_has_sd(path):
    """True if the CSV cache already has the *_sd columns (otherwise it is recomputed)."""
    with open(path, 'r', encoding='utf-8') as f:
        header = next(csv.reader(f), [])
    return any(c.endswith("_sd") for c in header)


def _sd_fieldnames(prefix_nlp=True):
    names = []
    for m_key in ["overall", "exact_match"]:
        names += [f"macro_{m_key}_{fn}_{metric}_sd" for fn in st.MACRO_FIELDS for metric in ["MAE", "MAE_%"]]
    return names


def _norm_key(text):
    return text.lower().replace("_", "").replace("-", "")


def _load_optuna_scalars_for_model(folder, filename, strategy):
    """Load per-model Optuna scalars and match them to a prediction file."""
    is_yolo = "yolo" in filename.lower()
    is_twostep = _is_twostep_file(filename)
    if is_yolo:
        technique_dir = "few_shot_yolo"
    elif is_twostep:
        technique_dir = "few_shot_twostep"
    else:
        technique_dir = "few_shot_standard"

    # Folder candidates: the Two-Step optuna folders use the "_semantic" suffix
    # instead of "_semantic_matching".
    folder_candidates = [folder]
    if folder.endswith("_semantic_matching"):
        folder_candidates.append(folder[:-len("_matching")])

    summary_path = os.path.join("data", "optuna", technique_dir, folder_candidates[0],
                                strategy, "optuna_summary.json")
    for cand in folder_candidates:
        cand_path = os.path.join("data", "optuna", technique_dir, cand, strategy, "optuna_summary.json")
        if os.path.exists(cand_path):
            summary_path = cand_path
            break

    if not os.path.exists(summary_path):
        print(f"[DEBUG] File missing on disk: {summary_path}")
        return None, summary_path

    try:
        with open(summary_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"[DEBUG] JSON read error in {summary_path}: {e}")
        return None, summary_path

    # Clean extraction (strip everything to get the bare model name)
    core_model_name = filename.replace('test_predictions_nutrition5k_', '')
    core_model_name = core_model_name.replace('.json', '')
    core_model_name = core_model_name.replace('yolo_', '')
    clean_model_name = core_model_name.replace('_tb', '')

    if is_twostep:
        # Tolerant match (ignores "_" and "-", e.g. "gemma_4e2b_q4" == "gemma4_e2b_q4")
        target = _norm_key(clean_model_name.replace('twostep_', ''))
        for key, entry in data.items():
            if key.startswith("_"):
                continue
            k = key.replace('optuna_train_twostep_prediction_', '').replace('.json', '').replace('_tb', '')
            if _norm_key(k) == target:
                if isinstance(entry, dict) and 'optimal_scalars' in entry:
                    return entry['optimal_scalars'], summary_path
                print(f"[DEBUG] Found key {key} but 'optimal_scalars' is missing")
                return None, summary_path
        print(f"[DEBUG] Two-Step key not found for '{clean_model_name}'. Keys available: {list(data.keys())}")
        return None, summary_path

    if is_yolo:
        # For YOLO, the JSON has the _tb suffix
        lookup_key = f"optuna_train_predictions_{clean_model_name}_tb.json"
        fallback_key = f"optuna_train_predictions_{clean_model_name}.json"
    else:
        # For Standard, the JSON usually does NOT have the _tb suffix
        lookup_key = f"optuna_train_standard_predictions_{clean_model_name}.json"
        fallback_key = f"optuna_train_standard_predictions_{clean_model_name}_tb.json"

    for key in (lookup_key, fallback_key):
        if key in data:
            entry = data[key]
            if isinstance(entry, dict) and 'optimal_scalars' in entry:
                return entry['optimal_scalars'], summary_path
            print(f"[DEBUG] Found key {key} but 'optimal_scalars' is missing")
            return None, summary_path

    print(f"[DEBUG] Key not found. Looked for '{lookup_key}' or '{fallback_key}'. "
          f"Keys available in the JSON: {list(data.keys())}")
    return None, summary_path


def _variant_label_for_file(prefix, v_type):
    """Map (example prefix, parsed variant type) to the canonical few-shot variant key."""
    if "v2hybrid" in v_type.lower() or "Hybrid v2" in v_type:
        return f"{prefix} (Hybrid v2)"
    if "Hybrid" in v_type:
        return f"{prefix} (Hybrid v1)"
    if "Two-Step" in v_type:
        return f"{prefix} (Two-Step)"
    if "yolo" in v_type.lower():
        return f"{prefix} (YOLO)"
    return f"{prefix} (Standard)"


# ---------------------------------------------------------------------------
# 1) Few-shot learning (NLP + Macro), 1/5/10 examples
# ---------------------------------------------------------------------------
def evaluate_few_shot_learning(resources, threshold,
                                few_shot_variants, base_dir="data/prediction",
                                folders=None, folder_to_prefix=None, output_dir=None,
                                csv_suffix="", run_label="1, 5, 10 Examples",
                                optuna_strategy="linear_all5"):
    if folders is None:
        folders = ["one_example", "five_example", "ten_example"]
    if folder_to_prefix is None:
        folder_to_prefix = {"one_example": "1 Example", "five_example": "5 Examples", "ten_example": "10 Examples"}
    if output_dir is None:
        output_dir = os.path.join("data/evaluation", "few_shot_metrics")

    print(f"\n{'=' * 70}\nSTARTING FEW-SHOT EVALUATION ({run_label})\nFolders: {folders}\n{'=' * 70}")

    all_results = {g: {v: None for v in few_shot_variants} for g in st.GROUPS}

    fs_csv_path = os.path.join(
        "data/evaluation", f"few_shot_evaluation{csv_suffix}_{optuna_strategy}.csv"
    )

    def load_fs_csv(path):
        if not os.path.exists(path):
            return False
        if not _csv_has_sd(path):
            print(f"[INFO] {path} has no macro *_sd columns: everything will be re-evaluated.")
            return False
        with open(path, 'r', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                g, v = row['Group'], row['Variant']
                if g in all_results:
                    all_results[g][v] = {
                        "nlp": {
                            sk: {k: float(row[f"nlp_{sk}_{k}"]) for k in NLP_KEYS}
                            for sk in ["Non-Standardized", "Standardized"]
                        },
                        "macro": {
                            m: {**{f"{fn}_{metric}": float(row[f"macro_{m}_{fn}_{metric}"])
                                   for fn in st.MACRO_FIELDS for metric in ["MAE", "MAE_%"]},
                                **{f"{fn}_{metric}_sd": float(row[f"macro_{m}_{fn}_{metric}_sd"])
                                   for fn in st.MACRO_FIELDS for metric in ["MAE", "MAE_%"]
                                   if row.get(f"macro_{m}_{fn}_{metric}_sd")}}
                            for m in ["overall", "exact_match"]
                        }
                    }
        return True

    loaded_fs = load_fs_csv(fs_csv_path)
    updated_fs = False

    for folder in folders:
        folder_path = os.path.join(base_dir, folder)
        if not os.path.exists(folder_path):
            continue

        for filename in os.listdir(folder_path):
            if not filename.endswith('.json') or 'optuna' in filename.lower():
                continue
            pred_path = os.path.join(folder_path, filename)
            g, v_type = parse_model_name(filename)
            if g not in st.GROUPS:
                continue

            prefix = folder_to_prefix[folder]
            var_name = _variant_label_for_file(prefix, v_type)

            is_yolo = "YOLO" in var_name
            is_standard = var_name.endswith("(Standard)")
            is_twostep = var_name.endswith("(Two-Step)")
            optuna_variant = "YOLO Optuna" if is_yolo else ("Two-Step Optuna" if is_twostep else "Standard Optuna")
            var_name_optuna = f"{prefix} ({optuna_variant})"

            needs_base = not (loaded_fs and all_results[g].get(var_name) is not None)
            needs_optuna = (is_yolo or is_standard or is_twostep) and not (
                loaded_fs and all_results[g].get(var_name_optuna) is not None
            )

            if not needs_base and not needs_optuna:
                continue

            try:
                if needs_base:
                    print(f"Evaluating Few-Shot: {var_name} - {g}")
                    evaluator = Nutrition5kEvaluator(pred_path, resources.nlp_model, resources.vocabulary, resources.vocab_embeddings, threshold)
                    all_results[g][var_name] = {
                        "nlp": evaluator.evaluate_nlp_metrics(),
                        "macro": evaluator.evaluate_macronutrients(),
                    }
                    updated_fs = True

                if needs_optuna:
                    print(f"Evaluating Few-Shot: {var_name_optuna} - {g}")
                    optuna_scalars, optuna_summary_path = _load_optuna_scalars_for_model(
                        folder, filename, optuna_strategy
                    )
                    if optuna_scalars:
                        evaluator_opt = Nutrition5kEvaluator(
                            pred_path, resources.nlp_model, resources.vocabulary,
                            resources.vocab_embeddings, threshold,
                            optuna_scalars=optuna_scalars
                        )
                        all_results[g][var_name_optuna] = {
                            "nlp": evaluator_opt.evaluate_nlp_metrics(),
                            "macro": evaluator_opt.evaluate_macronutrients(),
                        }
                        updated_fs = True
                    else:
                        print(f"[!] Could not find unambiguous optuna scalars for {filename} in {optuna_summary_path}")
            except Exception as e:
                print(f"[!] Error in {pred_path}: {e}")

    def save_fs_csv(path):
        print(f"Saving {path}...")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, 'w', encoding='utf-8', newline='') as f:
            fieldnames = ['Group', 'Variant']
            for std_key in ["Non-Standardized", "Standardized"]:
                fieldnames += [f"nlp_{std_key}_{k}" for k in ["P", "R", "F1", "IoU"]]
            for m_key in ["overall", "exact_match"]:
                fieldnames += [f"macro_{m_key}_{fn}_{metric}" for fn in st.MACRO_FIELDS for metric in ["MAE", "MAE_%"]]
            fieldnames += _sd_fieldnames()

            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for grp in st.GROUPS:
                for var, res in all_results[grp].items():
                    if not res:
                        continue
                    row = {'Group': grp, 'Variant': var}
                    for std_key in ["Non-Standardized", "Standardized"]:
                        for k in ["P", "R", "F1", "IoU"]:
                            row[f"nlp_{std_key}_{k}"] = res["nlp"][std_key][k]
                    for m_key in ["overall", "exact_match"]:
                        for fn in st.MACRO_FIELDS:
                            for metric in ["MAE", "MAE_%"]:
                                row[f"macro_{m_key}_{fn}_{metric}"] = res["macro"][m_key][f"{fn}_{metric}"]
                                row[f"macro_{m_key}_{fn}_{metric}_sd"] = res["macro"][m_key].get(f"{fn}_{metric}_sd", "")
                    writer.writerow(row)

    if updated_fs:
        save_fs_csv(fs_csv_path)

    # --- Charts (few-shot style, Version 1: clean dot-plots without error bars) ---
    nlp_dir = os.path.join(output_dir, "nlp_metrics")
    mae_dir = os.path.join(output_dir, "mae_metrics")
    for std_key, suffix in [("Standardized", "std"), ("Non-Standardized", "non_std")]:
        plots.plot_few_shot_nlp(
            {g: all_results[g] for g in st.GROUPS}, nlp_dir, std_key, suffix
        )

    macro_specs = [
        ("MAE", "mae_abs", "Mean Absolute Error (Value)", "Absolute MAE (Overall)", "overall", True, False),
        ("MAE_%", "mae_perc", "Mean Absolute Error (%)", "Percentage MAE (Overall)", "overall", True, False),
        ("MAE", "mae_abs", "Mean Absolute Error (Value)", "Absolute MAE (Exact Match)", "exact_match", True, False),
        ("MAE_%", "mae_perc", "Mean Absolute Error (%)", "Percentage MAE (Exact Match)", "exact_match", True, False),
        ("MAE", "mae_abs", "Mean Absolute Error (Value)", "Absolute MAE (Overall)", "overall", True, True),
        ("MAE_%", "mae_perc", "Mean Absolute Error (%)", "Percentage MAE (Overall)", "overall", True, True),
        ("MAE", "mae_abs", "Mean Absolute Error (Value)", "Absolute MAE (Exact Match)", "exact_match", True, True),
        ("MAE_%", "mae_perc", "Mean Absolute Error (%)", "Percentage MAE (Exact Match)", "exact_match", True, True),
    ]
    for metric_suffix, file_suffix, ylabel, title_prefix, subset, plot_baseline, log_scale in macro_specs:
        plots.plot_few_shot_macro(all_results, mae_dir, metric_suffix, file_suffix, ylabel,
                                   title_prefix, subset, plot_baseline, log_scale)

    print(f"Few-shot charts saved in {output_dir}")

    from . import tables
    tables.print_few_shot_summary_tables(all_results, few_shot_variants)
    tables.print_prompting_technique_comparison_table(all_results)

    comparison_dir = os.path.join(output_dir, "prompting_comparison")
    comparison_specs = [
        ("MAE", "mae_abs", "Mean Absolute Error (Value)", "Absolute MAE (Overall)", "overall", True, False),
        ("MAE_%", "mae_perc", "Mean Absolute Error (%)", "Percentage MAE (Overall)", "overall", True, False),
        ("MAE", "mae_abs", "Mean Absolute Error (Value)", "Absolute MAE (Exact Match)", "exact_match", False, False),
        ("MAE_%", "mae_perc", "Mean Absolute Error (%)", "Percentage MAE (Exact Match)", "exact_match", False, False),
        ("MAE", "mae_abs", "Mean Absolute Error (Value)", "Absolute MAE (Overall)", "overall", True, True),
        ("MAE_%", "mae_perc", "Mean Absolute Error (%)", "Percentage MAE (Overall)", "overall", True, True),
        ("MAE", "mae_abs", "Mean Absolute Error (Value)", "Absolute MAE (Exact Match)", "exact_match", False, True),
        ("MAE_%", "mae_perc", "Mean Absolute Error (%)", "Percentage MAE (Exact Match)", "exact_match", False, True),
    ]
    for metric_suffix, file_suffix, ylabel, title_prefix, subset, plot_baseline, log_scale in comparison_specs:
        plots.plot_yolo_optuna_metrics(
            all_results, comparison_dir, metric_suffix, file_suffix, ylabel, title_prefix,
            subset, plot_baseline, log_scale,
            strategies=['Standard', 'Standard Optuna', 'Two-Step', 'Two-Step Optuna', 'YOLO', 'YOLO Optuna'],
            comparison_label="Standard vs Two-Step vs YOLO (with/without Optuna)",
            file_prefix="prompting_comparison",
        )

    return all_results


# ---------------------------------------------------------------------------
# 1b) Per-recipe error distribution boxplots (Version 3)
# ---------------------------------------------------------------------------
def evaluate_error_boxplots(
    threshold,
    base_dir="data/prediction",
    folders=None,
    folder_to_prefix=None,
    output_dir=None,
    csv_suffix="",
    run_label="Normal files",
    optuna_strategy="piecewise_all5",
    strategies=None,
):
    """
    Collect per-recipe absolute errors (reusing the same prediction-file and
    Optuna-scalar discovery logic as evaluate_few_shot_learning), cache them to
    JSON, and generate per-recipe error boxplots for each example count and subset.

    Does NOT load SentenceTransformer (only macronutrient errors are computed).
    """
    if folders is None:
        folders = ["one_example", "five_example", "ten_example"]
    if folder_to_prefix is None:
        folder_to_prefix = {"one_example": "1 Example", "five_example": "5 Examples", "ten_example": "10 Examples"}
    if output_dir is None:
        output_dir = os.path.join("data/evaluation", "few_shot_metrics", "error_boxplots")
    if strategies is None:
        strategies = ['Standard', 'Standard Optuna', 'Two-Step', 'Two-Step Optuna', 'YOLO', 'YOLO Optuna']

    print(f"\n{'=' * 70}\nGENERATING PER-RECIPE ERROR BOXPLOTS ({run_label})\n{'=' * 70}")

    cache_path = os.path.join(
        "data/evaluation", f"per_recipe_errors{csv_suffix}_{optuna_strategy}.json"
    )
    errors_by_group = {g: {} for g in st.GROUPS}
    if os.path.exists(cache_path):
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                errors_by_group = json.load(f)
            print(f"Loaded per-recipe error cache from {cache_path}")
        except (json.JSONDecodeError, ValueError) as e:
            print(f"[!] Corrupted per-recipe error cache ({e}), recreating.")
            errors_by_group = {g: {} for g in st.GROUPS}

    for g in st.GROUPS:
        errors_by_group.setdefault(g, {})

    updated = False

    for folder in folders:
        folder_path = os.path.join(base_dir, folder)
        if not os.path.exists(folder_path):
            continue

        prefix = folder_to_prefix[folder]
        for filename in sorted(os.listdir(folder_path)):
            if not filename.endswith('.json') or 'optuna' in filename.lower():
                continue

            g, v_type = parse_model_name(filename)
            if g not in st.GROUPS:
                continue

            var_name = _variant_label_for_file(prefix, v_type)
            is_yolo = var_name.endswith("(YOLO)")
            is_standard = var_name.endswith("(Standard)")
            is_twostep = var_name.endswith("(Two-Step)")

            if not (is_yolo or is_standard or is_twostep):
                continue

            optuna_variant = "YOLO Optuna" if is_yolo else ("Two-Step Optuna" if is_twostep else "Standard Optuna")
            var_name_optuna = f"{prefix} ({optuna_variant})"
            pred_path = os.path.join(folder_path, filename)

            if var_name not in errors_by_group[g]:
                try:
                    ev = Nutrition5kEvaluator(pred_path, None, None, None, threshold)
                    ev.evaluate_macronutrients()
                    errors_by_group[g][var_name] = ev.per_recipe_errors
                    updated = True
                except Exception as e:
                    print(f"[!] Boxplot error (base) in {pred_path}: {e}")

            if var_name_optuna not in errors_by_group[g]:
                try:
                    optuna_scalars, summary_path = _load_optuna_scalars_for_model(
                        folder, filename, optuna_strategy
                    )
                    if optuna_scalars:
                        ev_opt = Nutrition5kEvaluator(
                            pred_path, None, None, None, threshold,
                            optuna_scalars=optuna_scalars,
                        )
                        ev_opt.evaluate_macronutrients()
                        errors_by_group[g][var_name_optuna] = ev_opt.per_recipe_errors
                        updated = True
                    else:
                        print(f"[!] Boxplot: optuna scalars not found for {filename} in {summary_path}")
                except Exception as e:
                    print(f"[!] Boxplot error (Optuna) in {pred_path}: {e}")

    if updated:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(errors_by_group, f)
        print(f"Saved per-recipe error cache to {cache_path}")

    os.makedirs(output_dir, exist_ok=True)
    for example_label in st.EXAMPLES:
        for subset, plot_baseline in [("overall", True), ("exact_match", False)]:
            # 1) Linear scale (IQR + whiskers + median + mean, no extreme fliers squashing boxes)
            plots.plot_error_boxplots(
                errors_by_group, output_dir, example_label,
                subset=subset, strategies=strategies,
                plot_baseline=plot_baseline, show_fliers=False, symlog=False,
                title_prefix=f"Error Distribution ({run_label})",
            )
            # 2) Symlog scale (full distribution including outliers and exact 0 errors)
            plots.plot_error_boxplots(
                errors_by_group, output_dir, example_label,
                subset=subset, strategies=strategies,
                plot_baseline=plot_baseline, show_fliers=True, symlog=True,
                title_prefix=f"Error Distribution ({run_label})",
            )

    print(f"Error boxplots saved in {output_dir}")
    return errors_by_group


# ---------------------------------------------------------------------------
# 2) Optuna strategy comparison (dot-plot, few-shot style)
# ---------------------------------------------------------------------------
def evaluate_optuna_strategy_comparison(resources, threshold,
                                         semantic_matching=False, strategies=None, base_dir="data/prediction"):
    strategies = strategies or st.OPTUNA_STRATEGIES
    run_label = "Semantic Matching" if semantic_matching else "non-Semantic Matching"
    print(f"\n{'=' * 70}\nOPTUNA STRATEGY COMPARISON ({run_label})\nStrategies: {strategies}\n{'=' * 70}")

    if semantic_matching:
        folders = ["one_example_semantic_matching", "five_example_semantic_matching", "ten_example_semantic_matching"]
        folder_to_prefix = {"one_example_semantic_matching": "1 Example", "five_example_semantic_matching": "5 Examples",
                             "ten_example_semantic_matching": "10 Examples"}
        cache_path = "data/evaluation/optuna_strategy_comparison_semantic_matching.json"
        output_dir = "data/evaluation/optuna_strategy_metrics_semantic_matching"
    else:
        folders = ["one_example", "five_example", "ten_example"]
        folder_to_prefix = {"one_example": "1 Example", "five_example": "5 Examples", "ten_example": "10 Examples"}
        cache_path = "data/evaluation/optuna_strategy_comparison.json"
        output_dir = "data/evaluation/optuna_strategy_metrics"

    results = {g: {} for g in st.GROUPS}
    if os.path.exists(cache_path):
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                results = json.load(f)
            print(f"Cache loaded from {cache_path}")
        except (json.JSONDecodeError, ValueError) as e:
            print(f"[!] Corrupted cache ({e}), it will be recreated.")
            results = {g: {} for g in st.GROUPS}


    # Old caches without macro dispersion (SD): drop entries so they are re-evaluated.
    for _g in list(results):
        for _k in [k for k, v in results[_g].items() if not _entry_has_sd(v)]:
            del results[_g][_k]

    updated = False

    for folder in folders:
        prefix = folder_to_prefix[folder]
        pred_folder = os.path.join(base_dir, folder)
        if not os.path.exists(pred_folder):
            print(f"[!] Predictions folder not found: {pred_folder}")
            continue

        for filename in sorted(os.listdir(pred_folder)):
            if not filename.endswith('.json') or 'optuna' in filename.lower():
                continue
            is_yolo = 'yolo' in filename.lower()
            is_twostep = _is_twostep_file(filename)
            # Hybrid files are excluded (no Optuna scalars); pure Two-Step is handled separately
            if not is_yolo and not is_twostep and any(x in filename.lower() for x in ('hybrid', 'twostep')):
                continue
            if not is_yolo and is_twostep is False and 'hybrid' in filename.lower():
                continue

            g, _ = parse_model_name(filename)
            if g not in st.GROUPS:
                continue

            pred_path = os.path.join(pred_folder, filename)
            results.setdefault(g, {})

            if is_yolo:
                # --- YOLO base ---
                yolo_base_var = f"{prefix} ({st.YOLO_BASE_KEY})"
                if results[g].get(yolo_base_var) is None:
                    print(f"  Evaluating [YOLO base] {yolo_base_var} - {g}")
                    try:
                        ev = Nutrition5kEvaluator(pred_path, resources.nlp_model, resources.vocabulary,
                                                  resources.vocab_embeddings, threshold)
                        results[g][yolo_base_var] = {"macro": ev.evaluate_macronutrients()}
                        updated = True
                    except Exception as e:
                        print(f"[!] YOLO base error on {pred_path}: {e}")

                # --- YOLO Optuna for each strategy ---
                for strategy in strategies:
                    var_name = f"{prefix} ({strategy})"
                    if results.get(g, {}).get(var_name) is not None:
                        continue
                    optuna_scalars, summary_path = _load_optuna_scalars_for_model(folder, filename, strategy)
                    if not optuna_scalars:
                        print(f"[!] YOLO scalars not found for {filename} / {strategy} in {summary_path}")
                        continue
                    print(f"  Evaluating [YOLO {strategy}] {var_name} - {g}")
                    try:
                        ev = Nutrition5kEvaluator(pred_path, resources.nlp_model, resources.vocabulary,
                                                  resources.vocab_embeddings, threshold,
                                                  optuna_scalars=optuna_scalars)
                        results[g][var_name] = {"macro": ev.evaluate_macronutrients()}
                        updated = True
                    except Exception as e:
                        print(f"[!] YOLO {strategy} error on {pred_path}: {e}")

            elif is_twostep:
                # --- Two-Step base ---
                ts_base_var = f"{prefix} ({st.TWOSTEP_BASE_KEY})"
                if results[g].get(ts_base_var) is None:
                    print(f"  Evaluating [Two-Step base] {ts_base_var} - {g}")
                    try:
                        ev = Nutrition5kEvaluator(pred_path, resources.nlp_model, resources.vocabulary,
                                                  resources.vocab_embeddings, threshold)
                        results[g][ts_base_var] = {"macro": ev.evaluate_macronutrients()}
                        updated = True
                    except Exception as e:
                        print(f"[!] Two-Step base error on {pred_path}: {e}")

                # --- Two-Step Optuna for each strategy ---
                for strategy in strategies:
                    var_name = f"{prefix} ({strategy}_ts)"
                    if results.get(g, {}).get(var_name) is not None:
                        continue
                    optuna_scalars, summary_path = _load_optuna_scalars_for_model(folder, filename, strategy)
                    if not optuna_scalars:
                        print(f"[!] Two-Step scalars not found for {filename} / {strategy} in {summary_path}")
                        continue
                    print(f"  Evaluating [Two-Step {strategy}] {var_name} - {g}")
                    try:
                        ev = Nutrition5kEvaluator(pred_path, resources.nlp_model, resources.vocabulary,
                                                  resources.vocab_embeddings, threshold,
                                                  optuna_scalars=optuna_scalars)
                        results[g][var_name] = {"macro": ev.evaluate_macronutrients()}
                        updated = True
                    except Exception as e:
                        print(f"[!] Two-Step {strategy} error on {pred_path}: {e}")

            else:
                # --- Standard base ---
                std_base_var = f"{prefix} ({st.STANDARD_BASE_KEY})"
                if results[g].get(std_base_var) is None:
                    print(f"  Evaluating [Standard base] {std_base_var} - {g}")
                    try:
                        ev = Nutrition5kEvaluator(pred_path, resources.nlp_model, resources.vocabulary,
                                                  resources.vocab_embeddings, threshold)
                        results[g][std_base_var] = {"macro": ev.evaluate_macronutrients()}
                        updated = True
                    except Exception as e:
                        print(f"[!] Standard base error on {pred_path}: {e}")

                # --- Standard Optuna for each strategy ---
                for strategy in strategies:
                    var_name = f"{prefix} ({strategy}_std)"
                    if results.get(g, {}).get(var_name) is not None:
                        continue
                    optuna_scalars, summary_path = _load_optuna_scalars_for_model(folder, filename, strategy)
                    if not optuna_scalars:
                        print(f"[!] Standard scalars not found for {filename} / {strategy} in {summary_path}")
                        continue
                    print(f"  Evaluating [Standard {strategy}] {var_name} - {g}")
                    try:
                        ev = Nutrition5kEvaluator(pred_path, resources.nlp_model, resources.vocabulary,
                                                  resources.vocab_embeddings, threshold,
                                                  optuna_scalars=optuna_scalars)
                        results[g][var_name] = {"macro": ev.evaluate_macronutrients()}
                        updated = True
                    except Exception as e:
                        print(f"[!] Standard {strategy} error on {pred_path}: {e}")

    if updated:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=4)
        print(f"Cache saved in {cache_path}")

    os.makedirs(output_dir, exist_ok=True)
    specs = [
        ("MAE", "mae_abs", "Mean Absolute Error (Value)", "Optuna Strategies - Absolute MAE (Overall)", "overall", True, False),
        ("MAE_%", "mae_perc", "Mean Absolute Error (%)", "Optuna Strategies - Percentage MAE (Overall)", "overall", True, False),
        ("MAE", "mae_abs", "Mean Absolute Error (Value)", "Optuna Strategies - Absolute MAE (Exact Match)", "exact_match", False, False),
        ("MAE_%", "mae_perc", "Mean Absolute Error (%)", "Optuna Strategies - Percentage MAE (Exact Match)", "exact_match", False, False),
        ("MAE", "mae_abs", "Mean Absolute Error (Value)", "Optuna Strategies - Absolute MAE (Overall)", "overall", True, True),
        ("MAE_%", "mae_perc", "Mean Absolute Error (%)", "Optuna Strategies - Percentage MAE (Overall)", "overall", True, True),
        ("MAE", "mae_abs", "Mean Absolute Error (Value)", "Optuna Strategies - Absolute MAE (Exact Match)", "exact_match", False, True),
        ("MAE_%", "mae_perc", "Mean Absolute Error (%)", "Optuna Strategies - Percentage MAE (Exact Match)", "exact_match", False, True),
    ]
    for metric_suffix, file_suffix, ylabel, title_prefix, subset, plot_baseline, log_scale in specs:
        plots.plot_optuna_strategy_metrics(results, output_dir, metric_suffix, file_suffix, ylabel,
                                            title_prefix, subset, plot_baseline, log_scale)

    print(f"Optuna Strategy charts saved in {output_dir}")

    from . import tables
    tables.print_optuna_strategy_tables(results, strategies)

    return results


# ---------------------------------------------------------------------------
# 3) Threshold study (threshold loop over all the one-example models)
# ---------------------------------------------------------------------------
def evaluate_threshold_study(resources, pred_json_paths,
                              thresholds, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    study_json_path = os.path.join(output_dir, "threshold_study_results.json")

    if os.path.exists(study_json_path):
        print(f"Loading existing threshold study from {study_json_path}...")
        with open(study_json_path, 'r', encoding='utf-8') as f:
            threshold_study_results = json.load(f)
    else:
        threshold_study_results = {}

    updated = False
    for pred_path in pred_json_paths:
        model_name = os.path.basename(pred_path).replace('test_predictions_nutrition5k_', '').replace('.json', '')
        if model_name in threshold_study_results :
            continue

        print(f"Computing threshold study for missing model: {model_name}...")
        updated = True
        threshold_study_results[model_name] = {'F1': [], 'IoU': []}

        try:
            evaluator = Nutrition5kEvaluator(pred_path, resources.nlp_model, resources.vocabulary, resources.vocab_embeddings, threshold=1.0)
            for thr in thresholds:
                evaluator.threshold = thr
                nlp_res = evaluator.evaluate_nlp_metrics()
                if nlp_res and "Standardized" in nlp_res:
                    threshold_study_results[model_name]['F1'].append(nlp_res["Standardized"]["F1"])
                    threshold_study_results[model_name]['IoU'].append(nlp_res["Standardized"]["IoU"])
                else:
                    for _k in ('F1', 'IoU'):
                        threshold_study_results[model_name][_k].append(0.0)
        except Exception as e:
            print(f"[!] Error during the threshold study of file {pred_path}: {e}")
            threshold_study_results.pop(model_name, None)

    if updated:
        with open(study_json_path, 'w', encoding='utf-8') as f:
            json.dump(threshold_study_results, f, indent=4)

    plots.plot_threshold_study(thresholds, threshold_study_results, output_dir, parse_model_name)
    return threshold_study_results


# ---------------------------------------------------------------------------
# 4) Per-model evaluation (one_example): feeds the NLP metrics plot
#    (bar chart) and the summary tables. Uses the same CSV cache
#    (nlp_evaluation.csv): if a model is already present it is not
#    recomputed, so the NLP model may never be loaded.
# ---------------------------------------------------------------------------
def evaluate_single_run_models(resources, threshold, pred_json_paths, eval_csv_path, similarity_dir=None, optuna_strategy="linear_all5"):
    all_nlp_results = {}
    all_macro_results = {}

    if os.path.exists(eval_csv_path) and not _csv_has_sd(eval_csv_path):
        print(f"[INFO] {eval_csv_path} has no macro *_sd columns: models will be re-evaluated.")
    elif os.path.exists(eval_csv_path):
        print(f"Loading existing evaluation results from {eval_csv_path}...")
        with open(eval_csv_path, 'r', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                m_name = row['model_name']
                all_nlp_results[m_name] = {
                    sk: {k: float(row[f"nlp_{sk}_{k}"]) for k in NLP_KEYS}
                    for sk in ["Non-Standardized", "Standardized"]
                }
                all_macro_results[m_name] = {"overall": {}, "exact_match": {}}
                for fn in st.MACRO_FIELDS:
                    for m_key in ["overall", "exact_match"]:
                        all_macro_results[m_name][m_key][f"{fn}_MAE"] = float(row[f"macro_{m_key}_{fn}_MAE"])
                        all_macro_results[m_name][m_key][f"{fn}_MAE_%"] = float(row[f"macro_{m_key}_{fn}_MAE_%"])
                        for _sfx in ("MAE", "MAE_%"):
                            _v = row.get(f"macro_{m_key}_{fn}_{_sfx}_sd")
                            if _v:
                                all_macro_results[m_name][m_key][f"{fn}_{_sfx}_sd"] = float(_v)

    updated = False

    for pred_path in pred_json_paths:
        model_name = os.path.basename(pred_path).replace('test_predictions_nutrition5k_', '').replace('.json', '')
        is_yolo = "yolo" in model_name.lower()
        is_standard = "optuna" not in model_name.lower() and not any(
            x in model_name.lower() for x in ("twostep", "hybrid")
        ) and not is_yolo
        optuna_label = "YOLO Optuna" if is_yolo else "Standard Optuna"
        model_name_optuna = model_name + "_optuna"

        needs_base = model_name not in all_nlp_results or model_name not in all_macro_results
        needs_optuna = (is_yolo or is_standard) and (
            model_name_optuna not in all_nlp_results or model_name_optuna not in all_macro_results
        )

        if not needs_base and not needs_optuna:
            continue

        print(f"\n{'=' * 70}\nMODEL EVALUATION: {model_name}\n{'=' * 70}")
        updated = True

        try:
            if needs_base:
                evaluator = Nutrition5kEvaluator(pred_path, resources.nlp_model, resources.vocabulary,
                                                  resources.vocab_embeddings, threshold)
                nlp_res = evaluator.evaluate_nlp_metrics()
                all_nlp_results[model_name] = nlp_res

                if similarity_dir:
                    os.makedirs(similarity_dir, exist_ok=True)
                    sim_path = os.path.join(similarity_dir, f"similarity_analysis_{model_name}.json")
                    evaluator.export_similarity_log_to_json(sim_path)
                    evaluator.print_similarity_summary()

                all_macro_results[model_name] = evaluator.evaluate_macronutrients()

            if needs_optuna:
                print(f"--- Evaluating {optuna_label} variant: {model_name_optuna} ---")
                optuna_scalars, optuna_summary_path = _load_optuna_scalars_for_model(
                    "one_example", os.path.basename(pred_path), optuna_strategy
                )
                if optuna_scalars:
                    evaluator_opt = Nutrition5kEvaluator(
                        pred_path, resources.nlp_model, resources.vocabulary,
                        resources.vocab_embeddings, threshold,
                        optuna_scalars=optuna_scalars
                    )
                    all_nlp_results[model_name_optuna] = evaluator_opt.evaluate_nlp_metrics()
                    all_macro_results[model_name_optuna] = evaluator_opt.evaluate_macronutrients()
                else:
                    print(f"[!] Could not find unambiguous optuna scalars for {model_name} in {optuna_summary_path}")
        except Exception as e:
            print(f"\n[!] Error during the execution of file {pred_path}:\n{e}")

    if updated:
        print(f"Saving evaluation results to {eval_csv_path}...")
        os.makedirs(os.path.dirname(eval_csv_path) or ".", exist_ok=True)
        with open(eval_csv_path, 'w', encoding='utf-8', newline='') as f:
            fieldnames = ['model_name']
            for std_key in ["Non-Standardized", "Standardized"]:
                fieldnames += [f"nlp_{std_key}_{k}" for k in ["P", "R", "F1", "IoU"]]
            for m_key in ["overall", "exact_match"]:
                for fn in st.MACRO_FIELDS:
                    fieldnames += [f"macro_{m_key}_{fn}_MAE", f"macro_{m_key}_{fn}_MAE_%"]
            fieldnames += _sd_fieldnames()

            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for m_name in all_nlp_results:
                if m_name not in all_macro_results:
                    continue
                row = {'model_name': m_name}
                for std_key in ["Non-Standardized", "Standardized"]:
                    for k in ["P", "R", "F1", "IoU"]:
                        row[f"nlp_{std_key}_{k}"] = all_nlp_results[m_name][std_key][k]
                for m_key in ["overall", "exact_match"]:
                    for fn in st.MACRO_FIELDS:
                        row[f"macro_{m_key}_{fn}_MAE"] = all_macro_results[m_name][m_key][f"{fn}_MAE"]
                        row[f"macro_{m_key}_{fn}_MAE_%"] = all_macro_results[m_name][m_key][f"{fn}_MAE_%"]
                        row[f"macro_{m_key}_{fn}_MAE_sd"] = all_macro_results[m_name][m_key].get(f"{fn}_MAE_sd", "")
                        row[f"macro_{m_key}_{fn}_MAE_%_sd"] = all_macro_results[m_name][m_key].get(f"{fn}_MAE_%_sd", "")
                writer.writerow(row)

    return all_nlp_results, all_macro_results


def evaluate_prompting_technique_comparison(few_shot_results: dict, output_dir: str,
                                             comparison_label: str = "Standard vs YOLO vs YOLO Optuna"):
    os.makedirs(output_dir, exist_ok=True)
    strategies = ['Standard', 'Standard Optuna', 'Two-Step', 'Two-Step Optuna', 'YOLO', 'YOLO Optuna']

    specs = [
        ("MAE", "mae_abs", "Mean Absolute Error (Value)", "Absolute MAE (Overall)", "overall", True, False),
        ("MAE_%", "mae_perc", "Mean Absolute Error (%)", "Percentage MAE (Overall)", "overall", True, False),
        ("MAE", "mae_abs", "Mean Absolute Error (Value)", "Absolute MAE (Exact Match)", "exact_match", False, False),
        ("MAE_%", "mae_perc", "Mean Absolute Error (%)", "Percentage MAE (Exact Match)", "exact_match", False, False),
        ("MAE", "mae_abs", "Mean Absolute Error (Value)", "Absolute MAE (Overall)", "overall", True, True),
        ("MAE_%", "mae_perc", "Mean Absolute Error (%)", "Percentage MAE (Overall)", "overall", True, True),
        ("MAE", "mae_abs", "Mean Absolute Error (Value)", "Absolute MAE (Exact Match)", "exact_match", False, True),
        ("MAE_%", "mae_perc", "Mean Absolute Error (%)", "Percentage MAE (Exact Match)", "exact_match", False, True),
    ]
    for metric_suffix, file_suffix, ylabel, title_prefix, subset, plot_baseline, log_scale in specs:
        plots.plot_yolo_optuna_metrics(
            few_shot_results, output_dir, metric_suffix, file_suffix, ylabel, title_prefix,
            subset, plot_baseline, log_scale,
            strategies=strategies, comparison_label=comparison_label,
            file_prefix="prompting_comparison",
        )

    print(f"Prompting technique comparison charts saved in {output_dir}")
    return None


def evaluate_all_strategies_combined(resources, threshold, output_dir, optuna_strategy="linear_all5"):
    """
    Reads the CSVs produced by evaluate_few_shot_learning (normal and semantic_matching) and generates
    8 combined charts (same structure as the prompting_comparison charts).
    """
    import csv as _csv
    import matplotlib
    matplotlib.use('Agg')
    from .plots import plot_yolo_optuna_metrics

    base_eval_dir = "data/evaluation"
    csv_normal = os.path.join(base_eval_dir, f"few_shot_evaluation_{optuna_strategy}.csv")
    csv_semantic_matching = os.path.join(base_eval_dir, f"few_shot_evaluation_semantic_matching_{optuna_strategy}.csv")

    NORMAL_MAP = {
        'Standard':        'Standard',
        'Standard Optuna': 'Standard Optuna',
        'Two-Step':        'Two-Step',
        'Two-Step Optuna': 'Two-Step Optuna',
        'YOLO':            'YOLO',
        'YOLO Optuna':     'YOLO Optuna',
    }
    SEMANTIC_MATCHING_MAP = {
        'Standard':        'Standard Matching',
        'Standard Optuna': 'Standard Optuna Matching',
        'Two-Step':        'Two-Step Matching',
        'Two-Step Optuna': 'Two-Step Optuna Matching',
        'YOLO':            'YOLO Matching',
        'YOLO Optuna':     'YOLO Optuna Matching',
    }

    all_results = {g: {} for g in st.GROUPS}

    def process_csv(csv_path, strategy_map):
        if not os.path.exists(csv_path):
            print(f"[WARNING] CSV file not found: {csv_path}")
            return
        with open(csv_path, 'r', encoding='utf-8') as f:
            for row in _csv.DictReader(f):
                g       = row.get('Group', '')
                variant = row.get('Variant', '')
                if g not in st.GROUPS or ' (' not in variant:
                    continue
                prefix, rest = variant.split(' (', 1)
                strat_raw = rest.rstrip(')')
                if strat_raw not in strategy_map:
                    continue
                mapped = strategy_map[strat_raw]
                key    = f"{prefix} ({mapped})"

                macro = {}
                for subset in ('overall', 'exact_match'):
                    macro[subset] = {}
                    for field in st.MACRO_FIELDS:
                        for metric in ('MAE', 'MAE_%'):
                            col = f"macro_{subset}_{field}_{metric}"
                            if col in row and row[col]:
                                macro[subset][f"{field}_{metric}"] = float(row[col])
                            if f"{col}_sd" in row and row[f"{col}_sd"]:
                                macro[subset][f"{field}_{metric}_sd"] = float(row[f"{col}_sd"])

                all_results[g][key] = {"macro": macro}

    process_csv(csv_normal, NORMAL_MAP)
    process_csv(csv_semantic_matching, SEMANTIC_MATCHING_MAP)

    if not any(v for v in all_results.values()):
        print("[WARNING] No valid data found to generate the combined charts.")
        return

    os.makedirs(output_dir, exist_ok=True)

    strategies = [
        'Standard', 'Standard Optuna',
        'Standard Matching', 'Standard Optuna Matching',
        'Two-Step', 'Two-Step Optuna',
        'Two-Step Matching', 'Two-Step Optuna Matching',
        'YOLO', 'YOLO Optuna',
        'YOLO Matching', 'YOLO Optuna Matching',
    ]
    legend_strats = ['Standard', 'Standard Matching', 'Two-Step', 'Two-Step Matching', 'YOLO', 'YOLO Matching']

    specs = [
        ("MAE",   "mae_abs",  "MAE (Value)", "Absolute MAE (Overall)",       "overall",     True,  False),
        ("MAE_%", "mae_perc", "MAE (%)",     "Percentage MAE (Overall)",      "overall",     True,  False),
        ("MAE",   "mae_abs",  "MAE (Value)", "Absolute MAE (Exact Match)",    "exact_match", False, False),
        ("MAE_%", "mae_perc", "MAE (%)",     "Percentage MAE (Exact Match)",  "exact_match", False, False),
        ("MAE",   "mae_abs",  "MAE (Value)", "Absolute MAE (Overall)",        "overall",     True,  True),
        ("MAE_%", "mae_perc", "MAE (%)",     "Percentage MAE (Overall)",      "overall",     True,  True),
        ("MAE",   "mae_abs",  "MAE (Value)", "Absolute MAE (Exact Match)",    "exact_match", False, True),
        ("MAE_%", "mae_perc", "MAE (%)",     "Percentage MAE (Exact Match)",  "exact_match", False, True),
    ]
    for ms, fs, yl, tp, sub, pb, ls in specs:
        plot_yolo_optuna_metrics(
            all_results, output_dir, ms, fs, yl, tp,
            subset=sub, plot_baseline=pb, log_scale=ls,
            strategies=strategies,
            comparison_label="Strategy Comparison: Standard / Two-Step / YOLO / Semantic Matching",
            file_prefix="combined_strategies",
            legend_strategies=legend_strats,
        )

    print(f"[INFO] 8 combined charts generated in: {output_dir}")


def evaluate_piecewise_thresholds(output_dir=None):
    """Dot-plots of the Optuna thresholds of the piecewise_all5 strategy."""
    from . import piecewise_thresholds as pt
    pt.plot_thresholds(pt.load_thresholds(), output_dir or pt.OUTPUT_DIR)
    print(f"[INFO] Piecewise threshold charts generated in: {output_dir or pt.OUTPUT_DIR}")
