import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.decomposition import PCA
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from SimpleNeuralNetwork import SimpleNeuralNetwork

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


def save_cluster_plot(
    X_train,
    X_test,
    clusters,
    ratings,
    n_components,
    selection_method,
    output_path,
):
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

    fig.suptitle(
        f"GMM test-set clusters: {selection_method} selected (K={n_components})"
    )
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def compare_clusters(name, model, X_test, test_df):
    clusters = model.predict_proba(X_test).argmax(axis=1)
    rating_bands = test_df["rating_band"].astype(str).to_numpy()

    print(f"\n{name} model test results:")
    print("Mean log-likelihood:", model.score_samples(X_test).mean())
    print("ARI vs. rating bands:", adjusted_rand_score(rating_bands, clusters))
    print("NMI vs. rating bands:", normalized_mutual_info_score(rating_bands, clusters))
    print("Rating-band proportions within each cluster:")
    cluster_ids = pd.Series(clusters, index=test_df.index, name="cluster")
    print(pd.crosstab(
        test_df["rating_band"].astype(str),
        cluster_ids,
        normalize="columns",
    ))

    test_summary = test_df[["Rating"]].copy()
    test_summary["cluster"] = clusters
    print("Raw rating summary by cluster:")
    print(test_summary.groupby("cluster")["Rating"].agg(
        ["count", "mean", "median", "std"]
    ))

    return clusters

def neural_network_sanity_check(X_train, y_train, random_state, num_classes):
    subset_size = 60
    subset_indices, _ = train_test_split(
        np.arange(y_train.size),
        train_size=subset_size,
        random_state=random_state,
        stratify=y_train,
    )
    X_subset = X_train[:, subset_indices]
    y_subset = y_train[subset_indices]

    scratch_model = SimpleNeuralNetwork(
        input_dim=X_subset.shape[0],
        hidden_dim=32,
        output_dim=num_classes,
        random_state=random_state,
    )
    scratch_history = scratch_model.fit(
        X_subset,
        y_subset,
        epochs=3000,
        learning_rate=0.05,
    )
    scratch_probabilities, _ = scratch_model.forward(X_subset)
    scratch_loss = scratch_model.loss(scratch_probabilities, y_subset)
    scratch_accuracy = np.mean(
        np.argmax(scratch_probabilities, axis=0) == y_subset
    )

    sklearn_model = MLPClassifier(
        hidden_layer_sizes=(32,),
        activation="relu",
        solver="lbfgs",
        alpha=0.0,
        max_iter=1000,
        random_state=random_state,
    )
    sklearn_model.fit(X_subset.T, y_subset)
    sklearn_probabilities = sklearn_model.predict_proba(X_subset.T)
    sklearn_loss = scratch_model.loss(sklearn_probabilities.T, y_subset)
    sklearn_accuracy = np.mean(sklearn_model.predict(X_subset.T) == y_subset)

    print(f"\nSanity check on the same {subset_size} training examples:")
    print(
        f"From-scratch NN: loss={scratch_loss:.4f}, "
        f"accuracy={scratch_accuracy:.4f}"
    )
    print(
        f"sklearn MLPClassifier: loss={sklearn_loss:.4f}, "
        f"accuracy={sklearn_accuracy:.4f}"
    )

    return {
        "subset_size": subset_size,
        "y_subset": y_subset,
        "from_scratch": {
            "model": scratch_model,
            "history": scratch_history,
            "loss": scratch_loss,
            "accuracy": scratch_accuracy,
        },
        "sklearn_mlp": {
            "model": sklearn_model,
            "loss": sklearn_loss,
            "accuracy": sklearn_accuracy,
        },
    }