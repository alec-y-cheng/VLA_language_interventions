## Held-out success by condition

Successes/episodes (rate) [Wilson 95% interval].

| Condition | Rewriter | Cleanup | Overall | Original | Paraphrase |
|---|---|---|---|---|---|
| identity | none | no | 107/120 (89.2%) [82.3, 93.6] | 19/20 (95.0%) [76.4, 99.1] | 88/100 (88.0%) [80.2, 93.0] |
| identity-canon | none | yes | 109/120 (90.8%) [84.3, 94.8] | 20/20 (100.0%) [83.9, 100.0] | 89/100 (89.0%) [81.4, 93.8] |
| seed | Qwen, starting prompt | no | 51/120 (42.5%) [34.0, 51.4] | 12/20 (60.0%) [38.7, 78.1] | 39/100 (39.0%) [30.0, 48.8] |
| seed-canon | Qwen, starting prompt | yes | 114/120 (95.0%) [89.5, 97.7] | 20/20 (100.0%) [83.9, 100.0] | 94/100 (94.0%) [87.5, 97.2] |
| gepa | Qwen, GEPA prompt | yes | 113/120 (94.2%) [88.4, 97.2] | 20/20 (100.0%) [83.9, 100.0] | 93/100 (93.0%) [86.2, 96.6] |
| pb | Qwen, PromptBreeder prompt | yes | 111/120 (92.5%) [86.4, 96.0] | 20/20 (100.0%) [83.9, 100.0] | 91/100 (91.0%) [83.8, 95.2] |

## Paired comparisons

Same test cases; differences in percentage points with cluster-bootstrap 95% intervals.

| Comparison | Subset | Baseline | Intervention | Paired diff. (pts) | 95% CI (pts) | Improved | Regressed |
|---|---|---|---|---|---|---|---|
| seed-canon vs identity | Overall | 89.2% | 95.0% | +5.8 | [+0.8, +11.7] | 9 | 2 |
| seed-canon vs identity | Original | 95.0% | 100.0% | +5.0 | [0.0, +15.0] | 1 | 0 |
| seed-canon vs identity | Paraphrase | 88.0% | 94.0% | +6.0 | [0.0, +12.0] | 8 | 2 |
| seed vs identity | Overall | 89.2% | 42.5% | −46.7 | [−56.7, −37.5] | 3 | 59 |
| seed vs identity | Original | 95.0% | 60.0% | −35.0 | [−60.0, −10.0] | 1 | 8 |
| seed vs identity | Paraphrase | 88.0% | 39.0% | −49.0 | [−60.0, −38.0] | 2 | 51 |
| identity-canon vs identity | Overall | 89.2% | 90.8% | +1.7 | [−1.7, +5.0] | 3 | 1 |
| identity-canon vs identity | Original | 95.0% | 100.0% | +5.0 | [0.0, +15.0] | 1 | 0 |
| identity-canon vs identity | Paraphrase | 88.0% | 89.0% | +1.0 | [−2.0, +4.0] | 2 | 1 |
| gepa vs seed-canon | Overall | 95.0% | 94.2% | −0.8 | [−4.2, +1.7] | 1 | 2 |
| gepa vs seed-canon | Original | 100.0% | 100.0% | 0.0 | [0.0, 0.0] | 0 | 0 |
| gepa vs seed-canon | Paraphrase | 94.0% | 93.0% | −1.0 | [−5.0, +2.0] | 1 | 2 |
| pb vs seed-canon | Overall | 95.0% | 92.5% | −2.5 | [−6.7, +1.7] | 2 | 5 |
| pb vs seed-canon | Original | 100.0% | 100.0% | 0.0 | [0.0, 0.0] | 0 | 0 |
| pb vs seed-canon | Paraphrase | 94.0% | 91.0% | −3.0 | [−8.0, +2.0] | 2 | 5 |
| pb vs gepa | Overall | 94.2% | 92.5% | −1.7 | [−5.0, +1.7] | 1 | 3 |
| pb vs gepa | Original | 100.0% | 100.0% | 0.0 | [0.0, 0.0] | 0 | 0 |
| pb vs gepa | Paraphrase | 93.0% | 91.0% | −2.0 | [−6.0, +2.0] | 1 | 3 |
| gepa vs identity | Overall | 89.2% | 94.2% | +5.0 | [−0.8, +10.8] | 9 | 3 |
| gepa vs identity | Original | 95.0% | 100.0% | +5.0 | [0.0, +15.0] | 1 | 0 |
| gepa vs identity | Paraphrase | 88.0% | 93.0% | +5.0 | [−1.0, +12.0] | 8 | 3 |
| pb vs identity | Overall | 89.2% | 92.5% | +3.3 | [−1.7, +9.2] | 8 | 4 |
| pb vs identity | Original | 95.0% | 100.0% | +5.0 | [0.0, +15.0] | 1 | 0 |
| pb vs identity | Paraphrase | 88.0% | 91.0% | +3.0 | [−3.0, +10.0] | 7 | 4 |

## Paraphrase success by LIBERO-Para group

| Paraphrase group | identity | identity-canon | seed | seed-canon | gepa | pb |
|---|---|---|---|---|---|---|
| bddl_files | 88/100 | 89/100 | 39/100 | 94/100 | 93/100 | 91/100 |
