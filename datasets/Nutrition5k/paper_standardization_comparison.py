"""Con/senza standardizzazione (semantic matching) vs ground truth, per piatto. Output markdown."""
import json, glob, os, sys
R='data/prediction/five_example/'; S='data/prediction/five_example_semantic_matching/'
K=('calories','fat','carbohydrates','protein')
def items(e):
    n=e.get('predicted_nutrition_step2') or e.get('predicted_nutrition') or {}
    return (n.get('visible_ingredients') or [])+(n.get('hidden_ingredients') or [])
def nm(i): return (i.get('name') or i.get('ingredient') or '').strip().lower()
def tot(its): return {k:sum(float((i.get('macronutrients') or {}).get(k,0) or 0) for i in its) for k in K}
def prf(p,g):
    tp=len(p&g); pr=tp/len(p) if p else 0; rc=tp/len(g) if g else 0
    return pr,rc,(2*pr*rc/(pr+rc) if pr+rc else 0)
def load(d,f,dish): return next((e for e in json.load(open(d+f)) if e['food_id']==dish),None)
details=sys.argv[2].split(',')
def run(dish):
    files=sorted(os.path.basename(f) for f in glob.glob(S+'*.json')); rows=[]; gt=None
    for f in files:
        r=load(R,f,dish); s=load(S,f,dish)
        if not r or not s or 'deterministic_total_macronutrients' not in s: continue
        gt=s['ground_truth_ingredients']
        if f.replace('test_predictions_nutrition5k_','').replace('.json','') in details: rows.append((f.replace('test_predictions_nutrition5k_','').replace('.json',''),r,s))
    g=tot(gt); gset={nm(i) for i in gt}
    print(f"\n## {dish}\n\nGround truth: {len(gt)} ingredienti, {sum(i['weight_grams'] for i in gt):.0f} g — "+", ".join(f"{k} {g[k]:.1f}" for k in K)+"\n")
    print("| Config | kcal raw | kcal std | err raw | err std | Prot err raw/std | Fat err raw/std | Carb err raw/std | F1 ingr. raw | F1 ingr. std |\n|---|---|---|---|---|---|---|---|---|---|")
    ar=as_=0
    for n,r,s in rows:
        t=tot(items(r)); d=s['deterministic_total_macronutrients']
        pr={nm(i) for i in items(r)}; ps={v['matched_ingredient'] or v['original_prediction'].lower() for v in s['semantic_matching_validated_ingredients']}
        er=abs(t['calories']-g['calories']); es=abs(d['calories']-g['calories']); ar+=er; as_+=es
        e=lambda k:f"{abs(t[k]-g[k]):.1f}/{abs(d[k]-g[k]):.1f}"
        print(f"| {n} | {t['calories']:.0f} | {d['calories']:.0f} | {er:.0f} | {es:.0f} | {e('protein')} | {e('fat')} | {e('carbohydrates')} | {prf(pr,gset)[2]:.2f} | {prf(ps,gset)[2]:.2f} |")
    for n,r,s in rows:
      if True:
          print(f"\n### Dettaglio ingredienti — {n}\n\nGT: {', '.join(sorted(gset))}\n\n| Predetto (LLM) | g | kcal LLM | Matched | cos | stato | kcal std |\n|---|---|---|---|---|---|---|")
          ri=items(r)
          for i,v in zip(ri,s['semantic_matching_validated_ingredients']):
              print(f"| {nm(i)} | {v['weight_grams']:.0f} | {float((i.get('macronutrients') or {}).get('calories',0) or 0):.1f} | {v['matched_ingredient'] or '-'} | {v['similarity_score']:.2f} | {v['status']} | {v['deterministic_macronutrients']['calories']:.1f} |")
          t=tot(ri); d=s['deterministic_total_macronutrients']
          print(f"| **Totale** | | {t['calories']:.1f} | | | | {d['calories']:.1f} |")

print("# Confronto con/senza standardizzazione")
for dish in sys.argv[1].split(','): run(dish)
