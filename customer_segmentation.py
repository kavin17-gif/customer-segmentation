import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

OUTPUT_DIR = "outputs"
DATA_PATH = os.path.join("data", "customer_data.csv")
POWERBI_EXPORT_PATH = os.path.join(OUTPUT_DIR, "customer_segments_powerbi.csv")


def generate_sample_data(num_customers=300):
    rng = np.random.default_rng(42)
    ages = rng.normal(40, 12, num_customers).clip(18, 75).astype(int)
    incomes = rng.normal(65000, 22000, num_customers).clip(20000, 150000).astype(int)
    spending = rng.integers(10, 100, size=num_customers)
    frequency = rng.integers(1, 30, size=num_customers)
    recency = rng.integers(1, 90, size=num_customers)
    tenure = rng.integers(1, 120, size=num_customers)
    gender = rng.choice(["Male", "Female", "Other"], num_customers, p=[0.48, 0.48, 0.04])
    categories = rng.choice(["Basic", "Premium", "Luxury", "Discount"], num_customers, p=[0.35, 0.30, 0.20, 0.15])
    loyalty = rng.choice(["Email", "App", "Online", "In-store"], num_customers)

    data = pd.DataFrame({
        "CustomerID": np.arange(1, num_customers + 1),
        "Age": ages,
        "AnnualIncome": incomes,
        "SpendingScore": spending,
        "Frequency": frequency,
        "Recency": recency,
        "Tenure": tenure,
        "Gender": gender,
        "PreferredProductCategory": categories,
        "LoyaltyChannel": loyalty,
    })

    return data


def load_data(path: str) -> pd.DataFrame:
    if os.path.exists(path):
        print(f"Loading customer data from {path}")
        return pd.read_csv(path)

    print("No dataset found. Generating synthetic sample data.")
    return generate_sample_data()


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    required_cols = ["Age", "AnnualIncome", "SpendingScore", "Frequency", "Recency", "Tenure", "Gender", "PreferredProductCategory"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df.copy()
    df = pd.get_dummies(df, columns=["Gender", "PreferredProductCategory"], drop_first=True)
    features = [col for col in df.columns if col not in ["CustomerID"]]

    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[features])
    return pd.DataFrame(scaled, columns=features), features


def select_best_k(scaled_df: pd.DataFrame, min_k=2, max_k=8):
    results = []
    for k in range(min_k, max_k + 1):
        model = KMeans(n_clusters=k, random_state=42)
        labels = model.fit_predict(scaled_df)
        score = silhouette_score(scaled_df, labels)
        results.append((k, score))
        print(f"k={k}, silhouette={score:.4f}")

    best_k = max(results, key=lambda x: x[1])[0]
    print(f"Best k based on silhouette score: {best_k}")
    return best_k, results


def cluster_customers(scaled_df: pd.DataFrame, k: int):
    model = KMeans(n_clusters=k, random_state=42)
    labels = model.fit_predict(scaled_df)
    return model, labels


def profile_segments(original_df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    df = original_df.copy()
    df["Segment"] = labels
    profile = df.groupby("Segment").agg(
        Count=("CustomerID", "count"),
        AvgAge=("Age", "mean"),
        AvgIncome=("AnnualIncome", "mean"),
        AvgSpending=("SpendingScore", "mean"),
        AvgFrequency=("Frequency", "mean"),
        AvgRecency=("Recency", "mean"),
        AvgTenure=("Tenure", "mean"),
    )
    profile = profile.round(1).reset_index()

    top_categories = df.groupby(["Segment", "PreferredProductCategory"]).size().reset_index(name="Count")
    top_categories = top_categories.sort_values(["Segment", "Count"], ascending=[True, False])
    top_categories = top_categories.groupby("Segment").first().reset_index()[["Segment", "PreferredProductCategory"]]
    top_categories.rename(columns={"PreferredProductCategory": "TopCategory"}, inplace=True)

    return profile.merge(top_categories, on="Segment")


def export_powerbi_dataset(df: pd.DataFrame, output_path: str):
    df.to_csv(output_path, index=False)
    print(f"Power BI-ready dataset saved to {output_path}")


def plot_segment_visuals(df: pd.DataFrame, labels: np.ndarray, output_dir: str):
    df_plot = df.copy()
    df_plot["Segment"] = labels

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=df_plot,
        x="AnnualIncome",
        y="SpendingScore",
        hue="Segment",
        palette="tab10",
        alpha=0.8,
    )
    plt.title("Customer Segments by Income and Spending Score")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "income_vs_spending.png"))
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.countplot(data=df_plot, x="Segment", palette="tab10")
    plt.title("Customer Count by Segment")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "segment_counts.png"))
    plt.close()


def plot_pca(df: pd.DataFrame, labels: np.ndarray, output_dir: str):
    pca = PCA(n_components=2, random_state=42)
    components = pca.fit_transform(df)
    pca_df = pd.DataFrame(components, columns=["PC1", "PC2"])
    pca_df["Segment"] = labels

    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="Segment", palette="tab10", alpha=0.8)
    plt.title("PCA View of Customer Segments")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "pca_segments.png"))
    plt.close()


def ensure_output_dir(path: str):
    os.makedirs(path, exist_ok=True)


def main():
    ensure_output_dir(OUTPUT_DIR)
    customer_df = load_data(DATA_PATH)
    scaled_data, features = preprocess_data(customer_df)

    best_k, silhouette_scores = select_best_k(scaled_data)
    model, labels = cluster_customers(scaled_data, best_k)

    customer_df["Segment"] = labels
    profile = profile_segments(customer_df, labels)
    profile.to_csv(os.path.join(OUTPUT_DIR, "cluster_profiles.csv"), index=False)
    export_powerbi_dataset(customer_df, POWERBI_EXPORT_PATH)

    print("Segment profile summary:")
    print(profile.to_string(index=False))

    plot_segment_visuals(customer_df, labels, OUTPUT_DIR)
    plot_pca(scaled_data, labels, OUTPUT_DIR)

    print(f"Output files written to {OUTPUT_DIR}")
    print("Review the generated PNG charts and the segment profile CSV.")


if __name__ == "__main__":
    main()
