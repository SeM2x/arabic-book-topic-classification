# Reference paper notes

**Paper:** T. Sabri, O. El Beggar and M. Kissi, “Comparative study of Arabic text
classification using feature vectorization methods,” *Procedia Computer Science*,
vol. 198, pp. 269–275, 2022. DOI: 10.1016/j.procs.2021.12.239.

## What was verified from the public metadata/abstract

- Two Arabic datasets: `cnn_arabic` and `osac_uft8` (spelling as in the abstract).
- Three text representations: word count (BoW), TF-IDF, and Word2Vec.
- Five classifiers: SVM, decision tree, random forest, KNN, and logistic regression.
- Main finding: SVM and logistic regression are the strongest and most stable;
  RF, KNN, and DT are more sensitive to representation and dataset size.
- Suggested direction: combine feature-vectorisation methods.

The full text was behind a publisher access wall in this environment; no result
numbers, dataset sizes, or hyperparameters were invented. The report presents the
paper at the level supported by the abstract and clearly states that our corpus is
independent, so numerical comparison with the paper's datasets is not claimed.

## Replication / adaptation choices

| Aspect | Reference paper | This project | Why |
|---|---|---|---|
| Datasets | `cnn_arabic`, `osac_uft8` | 61 Arabic books from Safahat (Politics 34, Business Administration 27) | Assignment requires a newly built Safahat corpus |
| Representations | BoW, TF-IDF, Word2Vec | Same three + AOH-TF-IDF | Implement the paper and propose a fourth anti-OOV representation |
| Classifiers | SVM, DT, RF, KNN, LR | Same five families | Direct conceptual replication |
| Evaluation | Paper-specific protocol | 5-fold stratified book-level CV, seed 42, identical folds for all methods | Rigorous internal comparison; no claim of reproducing paper numbers |
| Preprocessing | Paper-specific | Shared Arabic normalisation + conservative clitic stripping; no stemming/stopword removal | Reproducible, no leakage, keeps all representations comparable |
