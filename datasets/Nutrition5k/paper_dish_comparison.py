"""Ground truth vs semantic-matching comparison for a dish (markdown output for the paper)."""
import json, sys, glob, os
dish = sys.argv[1]; d = sys.argv[2] if len(sys.argv) > 2 else "data/prediction/five_example_semantic_matching"
def tot(items):
    return {k: sum(i["macronutrients"][k] for i in items) for k in ("calories","fat","carbohydrates","protein")}
rows=[]; gt=None
for f in sorted(glob.glob(os.path.join(d,"*.json"))):
    e = next((x for x in json.load(open(f)) if x.get("food_id")==dish), None)
    if not e or "deterministic_total_macronutrients" not in e: continue
    gt = gt or e["ground_truth_ingredients"]
    rows.append((os.path.basename(f).replace("test_predictions_nutrition5k_","").replace(".json",""), e))
if not rows: sys.exit(f"{dish}: nessuna predizione trovata in {d}")
g = tot(gt); gm = sum(i["weight_grams"] for i in gt)
print(f"## {dish}\n\n### Ground truth (massa {gm:.1f} g)\n\n| Ingrediente | g | kcal | Fat | Carb | Prot |\n|---|---|---|---|---|---|")
for i in sorted(gt,key=lambda i:-i["weight_grams"]):
    m=i["macronutrients"]; print(f"| {i['name']} | {i['weight_grams']:.1f} | {m['calories']:.1f} | {m['fat']:.1f} | {m['carbohydrates']:.1f} | {m['protein']:.1f} |")
print(f"| **Totale** | {gm:.1f} | {g['calories']:.1f} | {g['fat']:.1f} | {g['carbohydrates']:.1f} | {g['protein']:.1f} |\n")
print("### Macronutrienti totali: GT vs semantic matching\n\n| Config | kcal | Fat | Carb | Prot | MAE kcal | MAE fat | MAE carb | MAE prot |\n|---|---|---|---|---|---|---|---|---|")
print(f"| GT | {g['calories']:.1f} | {g['fat']:.1f} | {g['carbohydrates']:.1f} | {g['protein']:.1f} | | | | |")
for n,e in rows:
    p=e["deterministic_total_macronutrients"]; a=lambda k:abs(p[k]-g[k])
    print(f"| {n} | {p['calories']:.1f} | {p['fat']:.1f} | {p['carbohydrates']:.1f} | {p['protein']:.1f} | {a('calories'):.1f} | {a('fat'):.1f} | {a('carbohydrates'):.1f} | {a('protein'):.1f} |")
gtn={i["name"] for i in gt}
print("\n### Ingredienti: predetto -> matchato (GT hit = presente nel GT)\n")
for n,e in rows:
    print(f"**{n}**\n\n| Predetto | g | Matched | cos | Stato | In GT |\n|---|---|---|---|---|---|")
    for v in e["semantic_matching_validated_ingredients"]:
        print(f"| {v['original_prediction']} | {v['weight_grams']:.1f} | {v['matched_ingredient'] or '-'} | {v['similarity_score']:.2f} | {v['status']} | {'sì' if v['matched_ingredient'] in gtn else 'no'} |")
    print()
