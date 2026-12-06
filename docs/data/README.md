# Data behind the interactive page

The page reads three small JSON files. They hold group-level aggregates only. No participant row from `tables/neural_efficiency.csv` is copied into `docs/`, and no Human Connectome Project imaging data is redistributed. Run `python docs/data/build_data.py` from the repository root to rebuild them; the script asserts every quantity that exists both in a repository file and in the camera-ready paper.

## `stage.json` (the three-dimensional graph and its readouts)

Group means and standard deviations of Fisher-z connectivity inside each of the six networks and between network pairs, computed from `tables/neural_efficiency.csv` over 100 participants per group and 0-back and 2-back. The table holds 6 within-network values and 9 of the 15 between-network pairs (frontoparietal with the five other networks, default mode with the four remaining ones); the other six pairs are not tabulated in the repository, so the page draws them as absent. Modularity Q, global and local efficiency and the change in Q come from the same table at the original threshold |z| > 0.15. The per-region effect sizes (Cohen's d, high minus low efficiency, at 0-back and 2-back) and the seven-of-fourteen "precise activation" pattern come from `camera_ready/cr03_results.json`.

Parcel-level connectivity matrices are not in the repository (`fc30.npz` is untracked), so the graph shows networks as clusters. A cluster's dots are the 30 Schaefer parcels placed on a fixed template, not measured positions. The layout is a spring model: the distance between two networks is the inverse of their group-mean Fisher-z, and the load slider interpolates linearly between the measured 0-back and 2-back values. The "exaggerate differences" slider multiplies each deviation from the four-condition mean and is labelled "not to scale" on the page. The twelve graph constructions cannot move the graph, because only the table above exists at network level.

## `constructions.json` (the forest of twelve graphs)

Cohen's d and Welch p for the whole-run modularity gap and for the group difference in the change of Q, for each construction, from `camera_ready/cr02_results.json`, with the printed values of Table III of the camera-ready PDF alongside. The 95% intervals are computed in `build_data.py` from d and the group sizes (the usual large-sample standard error sqrt((n1 + n2)/(n1 n2) + d^2 / (2(n1 + n2))), which for 100 and 100 is sqrt(0.02 + d^2/400)). The paper does not report them, and the page says so. "11 of 12" and "3 of 12" are counted from this table in the browser.

## `paper.json` (behaviour, activation, classifiers, leakage)

Accuracy, reaction time, activation counts, classifier accuracy, AUC, permutation nulls and FDR p-values, the label-leakage audit (three feature-set combinations), the agreement between a median split on IES in 2-back and the efficiency label, ridge regression R^2 and the density comparison. They are typed from Tables II to IV and the text of the camera-ready PDF and, where `cr02_results.json` or `cr03_results.json` holds the same quantity, asserted against it. Leakage combinations the paper did not run are shown as "not reported" and never filled in.

## Illustrations

Two things on the page are drawn from formulas and labelled as illustrations: the two bell curves under the forest (equal-width normals whose centres are d standard deviations apart; overlap and best-guess accuracy are 2 Phi(-d/2) and Phi(d/2)), and the correlation widget in the leakage section (agreement of two median splits, 1/2 + arcsin(rho)/pi, for two bell-shaped scores).
