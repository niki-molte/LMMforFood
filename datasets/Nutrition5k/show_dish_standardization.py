"""Mostra per un piatto: GT, predizione grezza, standardizzazione (semantic matching), totali ed errori.

Uso:
  python3 show_dish_standardization.py dish_1562691032 dish_1568401233
  python3 show_dish_standardization.py dish_1568401233 --config twostep_gemma4_e4b_q8_tb
  python3 show_dish_standardization.py dish_1568401233 --all-configs
  python3 show_dish_standardization.py dish_1568401233 --md > out.md   # tabelle markdown
"""
import argparse, glob, json, os
P = os.path.dirname(os.path.abspath(__file__))
RAW, STD = (os.path.join(P, "data/prediction", d) for d in ("five_example", "five_example_semantic_matching"))
K = ("calories", "fat", "carbohydrates", "protein"); L = ("kcal", "fat", "carb", "prot")
PFX = "test_predictions_nutrition5k_"

def items(e):
    n = e.get("predicted_nutrition_step2") or e.get("predicted_nutrition") or {}
    return (n.get("visible_ingredients") or []) + (n.get("hidden_ingredients") or [])
def nm(i): return (i.get("name") or i.get("ingredient") or "").strip().lower()
def mac(i, k): return float((i.get("macronutrients") or {}).get(k, 0) or 0)
def tot(its): return {k: sum(mac(i, k) for i in its) for k in K}
def prf(p, g):
    tp = len(p & g); pr = tp / len(p) if p else 0; rc = tp / len(g) if g else 0
    return tp, len(p - g), len(g - p), pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0)
def find(d, f, dish):
    p = os.path.join(d, f)
    return next((e for e in json.load(open(p)) if e["food_id"] == dish), None) if os.path.exists(p) else None

def table(headers, rows, md):
    w = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
    if md:
        print("| " + " | ".join(headers) + " |\n|" + "|".join("---" for _ in headers) + "|")
        for r in rows: print("| " + " | ".join(map(str, r)) + " |")
    else:
        print("  ".join(str(h).ljust(x) for h, x in zip(headers, w))); print("  ".join("-" * x for x in w))
        for r in rows: print("  ".join(str(c).ljust(x) for c, x in zip(r, w)))
    print()

def show(dish, cfg, md, full=True):
    f = PFX + cfg + ".json"; r = find(RAW, f, dish); s = find(STD, f, dish)
    if not r or not s or "semantic_matching_validated_ingredients" not in s:
        print(f"[{dish}] nessun dato per {cfg}"); return
    gt = s["ground_truth_ingredients"]; g = tot(gt); gset = {nm(i) for i in gt}
    ri = items(r); vi = s["semantic_matching_validated_ingredients"]
    t = tot(ri); d = s["deterministic_total_macronutrients"]
    h = "## " if md else "=== "
    print(f"{h}{dish} — {cfg}\n")
    if full:
        print(f"GT: {len(gt)} ingredienti, {sum(i['weight_grams'] for i in gt):.0f} g (immagine: {s['image_path']})\n")
        table(["Ingrediente GT", "g", *L], [[i["name"], f"{i['weight_grams']:.1f}", *[f"{i['macronutrients'][k]:.1f}" for k in K]] for i in sorted(gt, key=lambda i: -i["weight_grams"])] + [["TOTALE", f"{sum(i['weight_grams'] for i in gt):.1f}", *[f"{g[k]:.1f}" for k in K]]], md)
        rows = []
        for i, v in zip(ri, vi):
            m = v["matched_ingredient"]; same = (m or "").lower() == nm(i)
            rows.append([nm(i), f"{v['weight_grams']:.0f}", f"{mac(i,'calories'):.1f}", m or "-", f"{v['similarity_score']:.2f}", v["status"],
                         "=" if same else "cambiato", "sì" if (m or nm(i)).lower() in gset else "no", f"{v['deterministic_macronutrients']['calories']:.1f}"])
        print("Predizione LLM -> standardizzazione")
        table(["Predetto", "g", "kcal LLM", "Matched", "cos", "stato", "nome", "in GT", "kcal std"], rows, md)
    pr = {nm(i) for i in ri}; ps = {(v["matched_ingredient"] or v["original_prediction"]).lower() for v in vi}
    a = prf(pr, gset); b = prf(ps, gset)
    table(["", "TP", "FP", "FN", "P", "R", "F1"], [["senza std", a[0], a[1], a[2], *[f"{x:.2f}" for x in a[3:]]], ["con std", b[0], b[1], b[2], *[f"{x:.2f}" for x in b[3:]]]], md)
    rows = [["GT", *[f"{g[k]:.1f}" for k in K], ""], ["senza std", *[f"{t[k]:.1f}" for k in K], ""], ["con std", *[f"{d[k]:.1f}" for k in K], ""]]
    for n, x in (("err senza", t), ("err con", d)):
        rows.append([n, *[f"{abs(x[k]-g[k]):.1f}" for k in K], f"{100*abs(x['calories']-g['calories'])/g['calories']:.0f}% kcal"])
    table(["Macronutrienti", *L, ""], rows, md)
    ek, es = abs(t["calories"] - g["calories"]), abs(d["calories"] - g["calories"])
    print(f"Esito: la standardizzazione {'MIGLIORA' if es < ek else 'PEGGIORA'} l'errore kcal ({ek:.0f} -> {es:.0f}).\n")

ap = argparse.ArgumentParser()
ap.add_argument("dishes", nargs="+"); ap.add_argument("--config", default="yolo_gemma4_e4b_q8_tb")
ap.add_argument("--all-configs", action="store_true", help="tabella riassuntiva su tutte le configurazioni"); ap.add_argument("--md", action="store_true")
a = ap.parse_args()
for dish in a.dishes:
    if a.all_configs:
        for f in sorted(glob.glob(os.path.join(STD, PFX + "*.json"))):
            show(dish, os.path.basename(f)[len(PFX):-5], a.md, full=False)
    else: show(dish, a.config, a.md)
