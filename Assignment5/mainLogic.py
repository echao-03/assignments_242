from pathlib import Path

import argparse
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from GaussianMixtureEM import GaussianMixtureEM
from SimpleNeuralNetwork import SimpleNeuralNetwork

from helperFunc import save_cluster_plot, compare_clusters, parse_size, neural_network_sanity_check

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


def NeuralNetwork(random_state, epoch, sanity_check):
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
    df = df[df["Rating"].between(1, 5)].copy()

    df["rating_band"] = pd.cut(
        df["Rating"],
        bins=[0, 3.5, 4.2, 5],
        labels=["low", "medium", "high"],
        include_lowest=True,
    )
    label_ids = {"low": 0, "medium": 1, "high": 2}
    df["rating_label"] = df["rating_band"].map(label_ids).astype(int)

    train_df, remainder_df = train_test_split(
        df,
        # test_size from 0.4 to 0.5
        test_size=0.5,
        random_state=random_state,
        stratify=df["rating_label"],
    )
    validation_df, test_df = train_test_split(
        remainder_df,
        # test_size from 0.5 to 0.4
        test_size=0.4,
        random_state=random_state,
        stratify=remainder_df["rating_label"],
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

    # Fit preprocessing on training data only, then transpose for the network.
    X_train = preprocessor.fit_transform(train_df[FEATURES]).T
    X_validation = preprocessor.transform(validation_df[FEATURES]).T
    X_test = preprocessor.transform(test_df[FEATURES]).T
    y_train = train_df["rating_label"].to_numpy(dtype=int)
    y_validation = validation_df["rating_label"].to_numpy(dtype=int)
    y_test = test_df["rating_label"].to_numpy(dtype=int)

    if sanity_check == True:
        sanity_check = neural_network_sanity_check(
            X_train,
            y_train,
            random_state,
            num_classes=len(label_ids),
        )

    class_priors = np.bincount(y_train, minlength=len(label_ids)) / y_train.size
    baseline_predictions = np.full(y_test.shape, np.argmax(class_priors))
    baseline_loss = -np.mean(
        np.log(np.clip(class_priors[y_test], 1e-12, 1.0))
    )
    baseline_accuracy = np.mean(baseline_predictions == y_test)

    model = SimpleNeuralNetwork(
        input_dim=X_train.shape[0],
        hidden_dim=32,
        output_dim=len(label_ids),
        random_state=random_state,
    )
    history = model.fit(
        X_train,
        y_train,
        X_val=X_validation,
        y_val=y_validation,
        epochs=epoch,
        learning_rate=0.01,
    )

    test_probabilities, _ = model.forward(X_test)
    test_loss = model.loss(test_probabilities, y_test)
    test_predictions = np.argmax(test_probabilities, axis=0)
    test_accuracy = np.mean(test_predictions == y_test)

    print("Training-prior baseline:")
    print(f"Test loss: {baseline_loss:.4f}")
    print(f"Test accuracy: {baseline_accuracy:.4f}")
    print("Neural network:")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")

    return {
        "model": model,
        "history": history,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "y_test": y_test,
        "y_pred": test_predictions,
        "sanity_check": sanity_check,
        "baseline": {
            "class_priors": class_priors,
            "test_loss": baseline_loss,
            "test_accuracy": baseline_accuracy,
            "y_pred": baseline_predictions,
        },
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--seed", type = int, default = 0)
    parser.add_argument("--noisy_output", type = Path, default = Path(__file__).resolve().parent / "results" / "noisy",)
    parser.add_argument("--gaussian", type = bool, default = False)
    parser.add_argument("--neural", type = bool, default = False)
    parser.add_argument("--sanity", type = bool, default = False, help = "Set to True if want to test current neural network model with MLPClassifer")
    args = parser.parse_args()

    if args.gaussian == True:
        GaussianMixture(args.seed)

    if args.neural == True:
        NeuralNetwork(args.seed, args.epoch, args.sanity)

if __name__ == "__main__":
    main()