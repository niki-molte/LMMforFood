# Confronto con/senza standardizzazione

## dish_1562691032

Ground truth: 6 ingredienti, 415 g — calories 419.7, fat 22.0, carbohydrates 39.1, protein 17.9

| Config | kcal raw | kcal std | err raw | err std | Prot err raw/std | Fat err raw/std | Carb err raw/std | F1 ingr. raw | F1 ingr. std |
|---|---|---|---|---|---|---|---|---|---|
| gemma4_e4b_q8_tb | 677 | 658 | 257 | 238 | 15.9/9.7 | 21.7/24.4 | 12.2/6.4 | 0.36 | 0.73 |
| twostep_gemma4_e4b_q8_tb | 724 | 682 | 305 | 262 | 16.5/11.4 | 8.7/21.0 | 41.5/5.7 | 0.33 | 0.50 |
| yolo_gemma4_e4b_q8_tb | 472 | 416 | 53 | 4 | 0.4/0.3 | 0.8/0.0 | 10.3/1.0 | 0.43 | 0.71 |

### Dettaglio ingredienti — gemma4_e4b_q8_tb

GT: berries, broccoli, olive oil, pineapple, roasted potatoes, scrambled eggs

| Predetto (LLM) | g | kcal LLM | Matched | cos | stato | kcal std |
|---|---|---|---|---|---|---|
| scrambled eggs | 230 | 345.0 | scrambled eggs | 1.00 | accepted | 340.4 |
| potatoes (roasted/fried) | 130 | 195.0 | roasted potatoes | 0.88 | accepted | 183.3 |
| broccoli (steamed/sautéed) | 80 | 30.0 | broccoli | 0.81 | accepted | 28.0 |
| olive oil | 12 | 106.8 | olive oil | 1.00 | accepted | 106.1 |
| salt | 3 | 0.0 | salt | 1.00 | accepted | 0.0 |
| **Totale** | | 676.8 | | | | 657.8 |

### Dettaglio ingredienti — twostep_gemma4_e4b_q8_tb

GT: berries, broccoli, olive oil, pineapple, roasted potatoes, scrambled eggs

| Predetto (LLM) | g | kcal LLM | Matched | cos | stato | kcal std |
|---|---|---|---|---|---|---|
| scrambled eggs | 231 | 345.7 | scrambled eggs | 1.00 | accepted | 341.9 |
| potatoes (roasted) | 194 | 308.8 | roasted potatoes | 0.96 | accepted | 273.5 |
| broccoli | 87 | 32.9 | broccoli | 1.00 | accepted | 30.4 |
| butter | 5 | 36.8 | butter | 1.00 | accepted | 35.9 |
| salt | 1 | 0.0 | salt | 1.00 | accepted | 0.0 |
| pepper | 0 | 0.1 | pepper | 1.00 | accepted | 0.1 |
| **Totale** | | 724.3 | | | | 681.8 |

### Dettaglio ingredienti — yolo_gemma4_e4b_q8_tb

GT: berries, broccoli, olive oil, pineapple, roasted potatoes, scrambled eggs

| Predetto (LLM) | g | kcal LLM | Matched | cos | stato | kcal std |
|---|---|---|---|---|---|---|
| pineapple | 61 | 54.0 | pineapple | 1.00 | accepted | 30.6 |
| potatoes (cooked) | 71 | 89.1 | baked potatoes | 0.83 | accepted | 65.8 |
| scrambled eggs | 143 | 219.8 | scrambled eggs | 1.00 | accepted | 212.2 |
| broccoli (cooked) | 57 | 20.3 | broccoli | 0.87 | accepted | 19.9 |
| mixed berries | 61 | 35.9 | berries | 0.82 | accepted | 34.9 |
| blueberry | 3 | 1.6 | blueberries | 0.89 | accepted | 1.6 |
| olive oil | 6 | 51.6 | olive oil | 1.00 | accepted | 50.7 |
| salt | 0 | 0.0 | salt | 1.00 | accepted | 0.0 |
| **Totale** | | 472.3 | | | | 415.6 |

## dish_1565020867

Ground truth: 5 ingredienti, 325 g — calories 255.8, fat 6.2, carbohydrates 35.7, protein 13.9

| Config | kcal raw | kcal std | err raw | err std | Prot err raw/std | Fat err raw/std | Carb err raw/std | F1 ingr. raw | F1 ingr. std |
|---|---|---|---|---|---|---|---|---|---|
| gemma4_e4b_q8_tb | 680 | 543 | 424 | 287 | 22.1/20.8 | 44.9/33.6 | 19.5/25.4 | 0.00 | 0.20 |
| twostep_gemma4_e4b_q8_tb | 578 | 513 | 322 | 257 | 29.8/21.5 | 29.6/25.2 | 10.4/13.1 | 0.22 | 0.22 |
| yolo_gemma4_e4b_q8_tb | 311 | 298 | 55 | 42 | 4.6/3.0 | 14.5/13.8 | 19.0/23.6 | 0.17 | 0.67 |

### Dettaglio ingredienti — gemma4_e4b_q8_tb

GT: bacon, berries, egg whites, olive oil, sweet potato

| Predetto (LLM) | g | kcal LLM | Matched | cos | stato | kcal std |
|---|---|---|---|---|---|---|
| strawberries | 64 | 32.8 | strawberries | 1.00 | accepted | 21.1 |
| blackberries | 43 | 32.4 | blackberries | 1.00 | accepted | 18.5 |
| bacon strips | 91 | 506.8 | bacon | 0.74 | accepted | 492.3 |
| butter | 2 | 107.5 | butter | 1.00 | accepted | 10.8 |
| salt | 0 | 0.0 | salt | 1.00 | accepted | 0.0 |
| **Totale** | | 679.5 | | | | 542.7 |

### Dettaglio ingredienti — twostep_gemma4_e4b_q8_tb

GT: bacon, berries, egg whites, olive oil, sweet potato

| Predetto (LLM) | g | kcal LLM | Matched | cos | stato | kcal std |
|---|---|---|---|---|---|---|
| strawberries | 102 | 33.9 | strawberries | 1.00 | accepted | 33.7 |
| raspberries | 87 | 48.8 | raspberries | 1.00 | accepted | 46.1 |
| bacon | 63 | 339.7 | bacon | 1.00 | accepted | 340.8 |
| cottage cheese | 94 | 155.9 | cottage cheese | 1.00 | accepted | 92.1 |
| **Totale** | | 578.3 | | | | 512.7 |

### Dettaglio ingredienti — yolo_gemma4_e4b_q8_tb

GT: bacon, berries, egg whites, olive oil, sweet potato

| Predetto (LLM) | g | kcal LLM | Matched | cos | stato | kcal std |
|---|---|---|---|---|---|---|
| mixed berries | 54 | 31.2 | berries | 0.82 | accepted | 30.8 |
| egg product (scrambled) | 22 | 32.2 | scrambled eggs | 0.81 | accepted | 32.6 |
| sweet potato cubes | 19 | 27.3 | sweet potato | 0.73 | accepted | 14.4 |
| raspberry | 2 | 1.2 | raspberries | 0.75 | accepted | 1.2 |
| bacon strips | 38 | 205.6 | bacon | 0.74 | accepted | 205.6 |
| olive oil | 2 | 13.5 | olive oil | 1.00 | accepted | 13.3 |
| salt | 0 | 0.0 | salt | 1.00 | accepted | 0.0 |
| **Totale** | | 311.0 | | | | 297.7 |
