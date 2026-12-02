from pathlib import Path

import argparse
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from GaussianMixtureEM import GaussianMixtureEM

from helperFunc import save_cluster_plot, compare_clusters, parse_size


FEATURES = ["Reviews", "Price", "Category", "Size", "Content Rating"]
NUMERIC_FEATURES = ["Reviews", "Price", "Size"]
CATEGORICAL_FEATURES = ["Category", "Content Rating"]




def GaussianMixture(random_state):
    csv_path = Path(__file__).with_name("googleplaystore.csv")
    df = pd.read_csv(csv_path)

    df["Reviews"] = pd.to_numeric(
        df["Reviews"].astype(str).str.replace(",", "", regex=False),
        errors="coerce",
    )
    df["Price"] = pd.to_numeric(
        df["Price"].astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False),
        errors="coerce",
    )
    df["Size"] = df["Size"].map(parse_size)
    df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")

    # Rating is the external evaluation label, so keep only valid labeled rows.
    df = df[df["Rating"].between(1, 5)].copy()

    # Used only for post-fit comparison with the inferred components.
    df["rating_band"] = pd.cut(
        df["Rating"],
        bins=[0, 3.5, 4.2, 5],
        labels=["low", "medium", "high"],
        include_lowest=True,
    )

    train_df, remainder_df = train_test_split(
        df,
        test_size=0.4,
        random_state=random_state,
    )
    validation_df, test_df = train_test_split(
        remainder_df,
        test_size=0.5,
        random_state=random_state,
    )

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            drop="first",
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        sparse_threshold=0,
    )

    # Fit preprocessing on training data only; reuse it for validation and test.
    X_train = preprocessor.fit_transform(train_df[FEATURES])
    X_validation = preprocessor.transform(validation_df[FEATURES])
    X_test = preprocessor.transform(test_df[FEATURES])

    # Pick the best training-BIC run for each component count.
    results = []
    for k in range(1, 8):
        runs = []
        for seed in (11, 23, 37):
            model = GaussianMixtureEM(
                n_components=k,
                random_state=seed,
            ).fit(X_train)
            runs.append((model.bic(X_train), model))

        train_bic, best_run = min(runs, key=lambda result: result[0])
        validation_log_likelihood = best_run.score_samples(X_validation).mean()
        results.append((k, train_bic, validation_log_likelihood, best_run))

        print(
            f"K={k}: train BIC={train_bic:.2f}, "
            f"validation mean log-likelihood={validation_log_likelihood:.4f}"
        )

    # Select K using BIC; use validation likelihood as a generalization check.
    best_k, best_bic, _, best_model = min(results, key=lambda result: result[1])
    print(f"\nSelected K={best_k} by training BIC ({best_bic:.2f})")

    validation_best_k, _, best_validation_log_likelihood, validation_best_model = max(
        results,
        key=lambda result: result[2],
    )
    print(
        f"Selected K={validation_best_k} by validation mean log-likelihood "
        f"({best_validation_log_likelihood:.4f})"
    )

    # Compare each selected model with the external rating labels after fitting.
    test_clusters = compare_clusters(
        "BIC-selected",
        best_model,
        X_test,
        test_df,
    )
    validation_best_clusters = compare_clusters(
        "Validation-log-likelihood-selected",
        validation_best_model,
        X_test,
        test_df,
    )

    plot_path = Path(__file__).with_name("gmm_clusters_pca.png")
    save_cluster_plot(
        X_train,
        X_test,
        test_clusters,
        test_df["Rating"].to_numpy(),
        best_k,
        "training BIC",
        plot_path,
    )
    print(f"\nSaved cluster visualization to: {plot_path}")

    validation_plot_path = Path(__file__).with_name(
        "gmm_clusters_validation_ll_pca.png"
    )
    save_cluster_plot(
        X_train,
        X_test,
        validation_best_clusters,
        test_df["Rating"].to_numpy(),
        validation_best_k,
        "validation log-likelihood",
        validation_plot_path,
    )
    print(f"Saved validation log-likelihood cluster visualization to: {validation_plot_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type = int, default = 0)
    parser.add_argument("--noisy_output", type = Path, default = Path(__file__).resolve().parent / "results" / "noisy",)
    
    args = parser.parse_args()


    GaussianMixture(args.seed)

if __name__ == "__main__":
    main()