# Confronto con/senza standardizzazione

## dish_1561148042

Ground truth: 24 ingredienti, 245 g — calories 370.8, fat 20.0, carbohydrates 25.6, protein 22.7

| Config | kcal raw | kcal std | err raw | err std | Prot err raw/std | Fat err raw/std | Carb err raw/std | F1 ingr. raw | F1 ingr. std |
|---|---|---|---|---|---|---|---|---|---|
| gemma4_e2b_q4_tb | 798 | 394 | 427 | 23 | 3.8/10.1 | 25.3/3.4 | 56.6/8.6 | 0.19 | 0.19 |
| gemma4_e2b_q8_tb | 342 | 145 | 29 | 226 | 10.3/16.2 | 4.7/12.5 | 11.8/12.5 | 0.21 | 0.21 |
| gemma4_e4b_q4_tb | 512 | 548 | 141 | 177 | 37.4/42.8 | 11.6/8.2 | 12.5/17.5 | 0.14 | 0.14 |
| gemma4_e4b_q8_tb | 324 | 325 | 47 | 45 | 21.8/20.1 | 7.1/7.6 | 14.0/14.7 | 0.21 | 0.21 |
| hybrid_twostep_gemma4_e2b_q4_tb | 794 | 442 | 423 | 71 | 6.3/1.3 | 13.9/3.3 | 60.1/12.0 | 0.29 | 0.29 |
| hybrid_twostep_gemma4_e2b_q8_tb | 616 | 364 | 246 | 7 | 2.0/5.1 | 2.2/5.6 | 54.1/15.8 | 0.30 | 0.30 |
| hybrid_twostep_gemma4_e4b_q4_tb | 420 | 421 | 49 | 50 | 33.8/28.0 | 7.1/8.9 | 1.0/2.6 | 0.31 | 0.31 |
| hybrid_twostep_gemma4_e4b_q8_tb | 616 | 553 | 246 | 182 | 41.2/34.3 | 9.5/1.0 | 1.8/11.6 | 0.18 | 0.30 |
| twostep_gemma4_e2b_q4_tb | 964 | 484 | 593 | 114 | 16.8/2.7 | 30.0/7.0 | 91.3/10.0 | 0.30 | 0.30 |
| twostep_gemma4_e2b_q8_tb | 412 | 211 | 41 | 160 | 9.1/14.9 | 10.6/14.6 | 46.1/7.4 | 0.24 | 0.24 |
| twostep_gemma4_e4b_q4_tb | 516 | 509 | 146 | 138 | 36.2/35.0 | 4.1/4.5 | 2.9/7.7 | 0.30 | 0.30 |
| twostep_gemma4_e4b_q8_tb | 576 | 508 | 205 | 137 | 14.5/8.2 | 11.5/9.4 | 16.2/6.6 | 0.24 | 0.30 |
| v2hybrid_twostep_gemma4_e2b_q4_tb | 888 | 634 | 517 | 264 | 10.2/6.1 | 22.2/14.5 | 66.2/32.2 | 0.20 | 0.20 |
| v2hybrid_twostep_gemma4_e2b_q8_tb | 531 | 247 | 160 | 123 | 9.7/13.8 | 13.5/14.7 | 77.4/16.2 | 0.35 | 0.35 |
| v2hybrid_twostep_gemma4_e4b_q4_tb | 357 | 341 | 14 | 30 | 2.1/0.8 | 7.0/4.3 | 17.4/14.6 | 0.14 | 0.14 |
| v2hybrid_twostep_gemma4_e4b_q8_tb | 356 | 354 | 14 | 17 | 25.5/23.3 | 6.1/5.8 | 15.6/15.9 | 0.21 | 0.21 |
| yolo_gemma4_e2b_q4_tb | 11024 | 5873 | 10653 | 5502 | 361.9/587.5 | 320.0/269.5 | 1114.5/382.7 | 0.25 | 0.31 |
| yolo_gemma4_e2b_q8_tb | 284 | 86 | 87 | 285 | 10.4/15.8 | 11.7/15.5 | 2.1/19.2 | 0.19 | 0.25 |
| yolo_gemma4_e4b_q4_tb | 378 | 361 | 7 | 9 | 15.7/15.3 | 6.0/8.1 | 2.4/2.8 | 0.25 | 0.25 |
| yolo_gemma4_e4b_q8_tb | 168 | 177 | 203 | 193 | 9.9/11.1 | 6.3/9.5 | 11.7/15.8 | 0.06 | 0.19 |
| **Media (20 config)** | | | **712** | **388** | | | | | |

### Dettaglio ingredienti — twostep_gemma4_e4b_q8_tb

GT: almonds, arugula, blueberries, carrot, celery, chard, cheese pizza, chive, cream, eggs, garlic, green beans, ground turkey, kale, mushroom, mustard, olive oil, onions, raspberries, salt, thyme, vinegar, white rice, zucchini

| Predetto (LLM) | g | kcal LLM | Matched | cos | stato | kcal std |
|---|---|---|---|---|---|---|
| green beans | 134 | 67.0 | green beans | 1.00 | accepted | 41.5 |
| meatloaf patty | 178 | 328.2 | meatloaf | 0.84 | accepted | 322.2 |
| mixed greens salad | 62 | 14.5 | mixed greens | 0.83 | accepted | 17.4 |
| onion | 5 | 2.1 | onions | 0.89 | accepted | 2.1 |
| garlic | 1 | 2.0 | garlic | 1.00 | accepted | 2.0 |
| ketchup | 19 | 56.8 | ketchup | 1.00 | accepted | 21.3 |
| mayonnaise | 7 | 51.1 | mayonnaise | 1.00 | accepted | 47.6 |
| olive oil | 6 | 54.5 | olive oil | 1.00 | accepted | 53.5 |
| salt | 3 | 0.0 | salt | 1.00 | accepted | 0.0 |
| **Totale** | | 576.2 | | | | 507.6 |

## dish_1568305198

Ground truth: 1 ingredienti, 82 g — calories 311.4, fat 23.0, carbohydrates 2.5, protein 23.9

| Config | kcal raw | kcal std | err raw | err std | Prot err raw/std | Fat err raw/std | Carb err raw/std | F1 ingr. raw | F1 ingr. std |
|---|---|---|---|---|---|---|---|---|---|
| gemma4_e2b_q4_tb | 468 | 724 | 157 | 412 | 3.5/16.7 | 2.3/34.3 | 1.4/6.3 | 0.00 | 0.00 |
| gemma4_e2b_q8_tb | 426 | 561 | 114 | 250 | 7.9/5.1 | 6.0/22.9 | 1.5/3.8 | 0.00 | 0.00 |
| gemma4_e4b_q4_tb | 1355 | 1448 | 1044 | 1136 | 61.1/61.4 | 67.0/92.2 | 8.5/9.4 | 0.00 | 0.00 |
| gemma4_e4b_q8_tb | 533 | 575 | 222 | 264 | 12.7/8.4 | 17.4/22.5 | 0.6/4.5 | 0.00 | 0.00 |
| hybrid_twostep_gemma4_e2b_q4_tb | 1044 | 1972 | 732 | 1661 | 18.2/63.0 | 44.9/129.8 | 1.4/16.4 | 0.00 | 0.00 |
| hybrid_twostep_gemma4_e2b_q8_tb | 279 | 522 | 32 | 211 | 6.4/3.2 | 1.6/19.7 | 2.5/3.3 | 0.00 | 0.00 |
| hybrid_twostep_gemma4_e4b_q4_tb | 1478 | 1206 | 1167 | 895 | 87.6/43.7 | 86.6/72.5 | 7.5/12.2 | 0.00 | 0.00 |
| hybrid_twostep_gemma4_e4b_q8_tb | 686 | 947 | 374 | 635 | 8.0/4.7 | 1.0/1.7 | 122.8/157.7 | 0.00 | 0.00 |
| twostep_gemma4_e2b_q4_tb | 882 | 1443 | 570 | 1131 | 12.5/49.5 | 34.1/95.7 | 1.4/13.5 | 0.00 | 0.00 |
| twostep_gemma4_e2b_q8_tb | 206 | 206 | 106 | 106 | 9.8/9.8 | 7.1/7.1 | 2.0/2.0 | 0.00 | 0.00 |
| twostep_gemma4_e4b_q4_tb | 694 | 706 | 382 | 395 | 41.4/15.7 | 25.1/32.9 | 27.7/6.1 | 0.00 | 0.00 |
| twostep_gemma4_e4b_q8_tb | 427 | 476 | 116 | 164 | 18.3/2.8 | 4.5/14.6 | 1.7/3.3 | 0.00 | 0.00 |
| v2hybrid_twostep_gemma4_e2b_q4_tb | 759 | 1157 | 448 | 846 | 25.4/42.6 | 25.8/68.2 | 1.9/10.9 | 0.00 | 0.00 |
| v2hybrid_twostep_gemma4_e2b_q8_tb | 514 | 1078 | 203 | 767 | 6.5/34.0 | 11.1/63.9 | 1.0/10.1 | 0.00 | 0.00 |
| v2hybrid_twostep_gemma4_e4b_q4_tb | 745 | 904 | 434 | 593 | 49.1/24.7 | 28.0/46.9 | 17.5/16.5 | 0.00 | 0.00 |
| v2hybrid_twostep_gemma4_e4b_q8_tb | 980 | 996 | 668 | 684 | 31.1/24.4 | 55.9/60.2 | 7.5/8.2 | 0.00 | 0.00 |
| yolo_gemma4_e2b_q4_tb | 661 | 599 | 350 | 288 | 3.1/1.8 | 25.0/25.2 | 0.8/2.0 | 0.00 | 0.00 |
| yolo_gemma4_e2b_q8_tb | 400 | 671 | 89 | 360 | 5.7/11.3 | 8.9/31.6 | 0.4/5.1 | 0.00 | 0.00 |
| yolo_gemma4_e4b_q4_tb | 459 | 664 | 148 | 352 | 6.1/12.8 | 13.0/29.8 | 0.5/5.4 | 0.00 | 0.00 |
| yolo_gemma4_e4b_q8_tb | 482 | 553 | 170 | 242 | 17.5/7.1 | 9.7/20.8 | 0.3/4.2 | 0.00 | 0.00 |
| **Media (20 config)** | | | **376** | **570** | | | | | |

### Dettaglio ingredienti — twostep_gemma4_e4b_q8_tb

GT: turkey bacon

| Predetto (LLM) | g | kcal LLM | Matched | cos | stato | kcal std |
|---|---|---|---|---|---|---|
| sausage slices | 138 | 426.9 | sausage | 0.84 | accepted | 475.5 |
| **Totale** | | 426.9 | | | | 475.5 |
