<div align="center">

# Iris KNN playground

**Pick any two of the four iris measurements, move k, and watch the k-nearest-neighbour decision regions and the cross-validated accuracy change. Streamlit, scikit-learn, one CSV.**

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-KNN-F7931E?logo=scikitlearn&logoColor=white)
![data](https://img.shields.io/badge/data-150%20rows%20%C3%97%204%20features-lightgrey)

</div>

![The playground at k = 5](screenshots/playground.png)

The original notebook trains a KNN classifier on all four measurements and prints an accuracy. That number hides what KNN is actually doing. This app shows it: two axes at a time, the whole plane coloured by which species a KNN with the current k would predict there, and the 150 flowers drawn on top.

## What you can do

- **Choose the axes.** Any two of sepal length, sepal width, petal length, petal width. The default pair is petal length × petal width.
- **Move k.** A slider from 1 to 25 redraws the regions live. At k = 1 the regions wrap around single flowers; by k = 15 they are broad blocks.
- **Read the accuracy for that pair and that k**, as the mean of a stratified 5-fold split, with the spread across folds next to it.
- **Compare all six pairs** at the current k, so the weak ones are visible rather than implied.

![Accuracy against k, and what the data will not support](screenshots/accuracy-and-caveat.png)

## Running it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app reads `1) iris.csv` from the same folder (the filename is the one committed here). Nothing else is needed: no API key, no download, no model file.

`02_knn_iris_classifier.py` is the original script that loads the CSV, does an 80/20 split, fits KNN at k = 3 and loops over a few k values. It still runs:

```bash
python "02_knn_iris_classifier.py"
```

On the committed 80/20 split it prints **1.0000 at k = 3, 5, 9 and 11** and 0.9667 at k = 7. That is the number to be suspicious of: the test set is 30 flowers, so a single misclassified flower costs 3.3 points, and 1.0 here means the split happened to be easy, not that the model is perfect. The playground's 5-fold numbers are steadier for the same reason.

## What the numbers actually mean

| Pair of measurements | 5-fold accuracy at k = 5 |
| --- | --- |
| Sepal length × sepal width | 76.0% |
| Sepal length × petal length | 95.3% |
| Sepal length × petal width | 96.0% |
| Sepal width × petal length | 94.7% |
| Sepal width × petal width | 95.3% |
| Petal length × petal width | 96.0% |

Two things follow from that table, and the app says both out loud rather than in a footnote.

**Setosa is free.** It separates from the other two species on any pair of measurements, so roughly a third of the accuracy comes from a boundary that no model can get wrong. The interesting boundary is versicolor against virginica, and on every pair of axes those two overlap.

**150 rows is thin.** Each species has 50 flowers, so a 5-fold split tests on 30 at a time and one flipped flower moves the score by about three points. The `±` on the metric card is there for that reason. A number like 96% here is a statement about three species of iris, not evidence that KNN is a strong model.

**The regions and the score come from the same data.** The boundary is drawn by training on all 150 flowers and classifying a grid; the accuracy comes from cross-validation on those same 150. That is fine for a teaching view, but it is not a held-out estimate of how the pair would do on new flowers.

## Files

| File | What it is |
| --- | --- |
| `app.py` | The Streamlit playground: axis pickers, k slider, decision-region plot, accuracy readouts. |
| `1) iris.csv` | The dataset, 150 rows, columns `sepal_length`, `sepal_width`, `petal_length`, `petal_width`, `species`. |
| `02_knn_iris_classifier.py` | The original KNN script: load, split, fit at k = 3, compare several k values. |
| `notebooks/01_first_look_and_discovery.ipynb` | The first-look notebook. |
| `requirements.txt` | Five packages, no more. |

## Notes on the implementation

- The decision regions are a 240 × 240 grid classified by a `KNeighborsClassifier` fitted on the two chosen columns only. Nothing about the other two measurements leaks in.
- Accuracy is `cross_val_score` with `StratifiedKFold(5, shuffle=True, random_state=42)`, so it is the same split every time you move the slider and pairs are comparable.
- Species colours are fixed across the app (setosa blue, versicolor orange, virginica green) and the regions use the same hues at low opacity, so the point sitting in the wrong colour is easy to spot.
