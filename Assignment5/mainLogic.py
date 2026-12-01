from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from GaussianMixtureEM import GaussianMixtureEM


FEATURES = ["Reviews", "Price", "Category", "Size", "Content Rating"]
NUMERIC_FEATURES = ["Reviews", "Price", "Size"]
CATEGORICAL_FEATURES = ["Category", "Content Rating"]


def parse_size(value):
    if pd.isna(value):
        return np.nan

    text = str(value).strip().lower().replace(",", "").rstrip("+")
    if text == "varies with device":
        return np.nan
    if text.endswith("m"):
        return float(text[:-1]) * 1_000_000
    if text.endswith("k"):
        return float(text[:-1]) * 1_000
    return pd.to_numeric(text, errors="coerce")


def save_cluster_plot(X_train, X_test, clusters, ratings, n_components, output_path):
    pca = PCA(n_components=2)
    pca.fit(X_train)
    test_projection = pca.transform(X_test)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)

    cluster_plot = axes[0].scatter(
        test_projection[:, 0],
        test_projection[:, 1],
        c=clusters,
        cmap="tab10",
        s=18,
        alpha=0.7,
    )
    axes[0].set_title("Test apps by GMM cluster")
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    fig.colorbar(
        cluster_plot,
        ax=axes[0],
        ticks=np.unique(clusters),
        label="Cluster",
    )

    rating_plot = axes[1].scatter(
        test_projection[:, 0],
        test_projection[:, 1],
        c=ratings,
        cmap="viridis",
        vmin=1,
        vmax=5,
        s=18,
        alpha=0.7,
    )
    axes[1].set_title("Same test apps colored by rating")
    axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    fig.colorbar(rating_plot, ax=axes[1], label="Rating")

    fig.suptitle(f"GMM test-set clusters (K={n_components})")
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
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

    # Used only to make the splits preserve a similar rating distribution.
    df["rating_band"] = pd.cut(
        df["Rating"],
        bins=[0, 3.5, 4.2, 5],
        labels=["low", "medium", "high"],
        include_lowest=True,
    )

    train_df, remainder_df = train_test_split(
        df,
        test_size=0.4,
        random_state=42,
        stratify=df["rating_band"],
    )
    validation_df, test_df = train_test_split(
        remainder_df,
        test_size=0.5,
        random_state=42,
        stratify=remainder_df["rating_band"],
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

    # Final evaluation on the untouched test set.
    test_responsibilities = best_model.predict_proba(X_test)
    test_clusters = test_responsibilities.argmax(axis=1)
    test_rating_bands = test_df["rating_band"].astype(str).to_numpy()

    print(
        "Test mean log-likelihood:",
        best_model.score_samples(X_test).mean(),
    )
    print(
        "Test ARI vs. rating bands:",
        adjusted_rand_score(test_rating_bands, test_clusters),
    )
    print(
        "Test NMI vs. rating bands:",
        normalized_mutual_info_score(test_rating_bands, test_clusters),
    )

    test_summary = pd.DataFrame({
        "cluster": test_clusters,
        "Rating": test_df["Rating"].to_numpy(),
    })
    print("\nTest rating summary by cluster:")
    print(test_summary.groupby("cluster")["Rating"].agg(
        ["count", "mean", "median", "std"]
    ))

    plot_path = Path(__file__).with_name("gmm_clusters_pca.png")
    save_cluster_plot(
        X_train,
        X_test,
        test_clusters,
        test_df["Rating"].to_numpy(),
        best_k,
        plot_path,
    )
    print(f"\nSaved cluster visualization to: {plot_path}")


if __name__ == "__main__":
    main()