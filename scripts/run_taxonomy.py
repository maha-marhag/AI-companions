import argparse
import os
import re
import warnings
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-cache"))

import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

REQUIRED_COLUMNS = [
    "Article ID",
    "Title",
    "Area",
    "Description",
    "Position",
    "step1-label",
]

OPTIONAL_COLUMNS = {
    "Source Type": "",
    "Citation Key": "",
    "Governance Tool": "",
}

HIGH_LEVEL_RULES = {
    "Vulnerable Users & Crisis Harms": [
        "suicide",
        "self-harm",
        "crisis",
        "minor",
        "child",
        "teen",
        "autistic",
        "loneliness",
        "vulnerab",
        "mental health",
    ],
    "Attachment, Influence & Overreliance": [
        "attachment",
        "depend",
        "overreliance",
        "influence",
        "emotional",
        "romantic",
        "reciprocity",
        "long-term",
        "trusted advice",
        "moral advice",
    ],
    "Privacy, Identity & Consent": [
        "privacy",
        "consent",
        "posthumous",
        "deathbot",
        "identity",
        "dignity",
        "memorial",
        "disclosure",
        "sensitive information",
        "family harm",
    ],
    "Professional Boundaries & Accountability": [
        "therapist",
        "clinical",
        "professional",
        "accountability",
        "legal",
        "licensing",
        "deception",
        "governance gap",
        "evaluation gap",
        "mitigation gap",
    ],
    "Content Safety & System Monitoring": [
        "harassment",
        "violence",
        "toxic",
        "misinformation",
        "unsafe",
        "post-deployment",
        "system",
        "monitoring",
        "behavioral decline",
        "inappropriate",
    ],
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Cluster coded AI governance evidence into risk sub-categories and high-level taxonomy categories."
    )
    parser.add_argument("--input", required=True, help="Input .tsv, .csv, or .xlsx file with coded evidence rows.")
    parser.add_argument("--output-dir", required=True, help="Directory where analysis outputs should be written.")
    parser.add_argument("--prefix", default="taxonomy", help="Filename prefix for generated outputs.")
    parser.add_argument("--sheet-name", default="Sheet1", help="Excel sheet name to read when input is .xlsx.")
    parser.add_argument("--min-clusters", type=int, default=12, help="Minimum number of sub-category clusters.")
    parser.add_argument("--max-clusters", type=int, default=20, help="Maximum number of sub-category clusters.")
    return parser.parse_args()


def split_labels(text):
    if not isinstance(text, str):
        return []
    return [part.strip() for part in re.split(r"[;；]\s*", text.strip()) if part.strip()]


def load_input(path, sheet_name):
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        df = pd.read_excel(path, sheet_name=sheet_name)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix == ".tsv":
        df = pd.read_csv(path, sep="\t")
    else:
        raise ValueError(f"Unsupported input format: {suffix}. Use .tsv, .csv, or .xlsx.")

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {', '.join(missing)}")

    for column, default in OPTIONAL_COLUMNS.items():
        if column not in df.columns:
            df[column] = default
    return df


def embed_texts(texts):
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("all-MiniLM-L6-v2")
        return model.encode(texts, show_progress_bar=False), "sentence-transformers/all-MiniLM-L6-v2"
    except Exception:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        return vectorizer.fit_transform(texts).toarray(), "sklearn TfidfVectorizer(1,2)"


def choose_k(vectors, min_k, max_k):
    upper = min(max_k, len(vectors) - 1)
    if upper < min_k:
        return max(1, upper)
    best_k = min_k
    best_score = -1
    for k in range(min_k, upper + 1):
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(vectors)
        if len(set(labels)) > 1:
            score = silhouette_score(vectors, labels)
            if score > best_score:
                best_score = score
                best_k = k
    return best_k


def categorize_cluster(labels):
    text = " ".join(labels).lower()
    scores = {
        category: sum(1 for keyword in keywords if keyword in text)
        for category, keywords in HIGH_LEVEL_RULES.items()
    }
    return max(scores, key=scores.get)


def write_heatmap(result_df, output_path):
    metadata_cols = {
        "cluster_id",
        "representative",
        "category_id",
        "category_name",
        "member_count",
        "top_governance_tools",
    }
    scene_cols = [column for column in result_df.columns if column not in metadata_cols]
    cat_scene = result_df.groupby("category_name")[scene_cols].sum()

    plt.figure(figsize=(12, 6))
    plt.imshow(cat_scene.values, aspect="auto", cmap="YlOrRd")
    plt.xticks(range(len(scene_cols)), scene_cols, rotation=35, ha="right")
    plt.yticks(range(len(cat_scene.index)), cat_scene.index)
    for y in range(cat_scene.shape[0]):
        for x in range(cat_scene.shape[1]):
            plt.text(x, y, int(cat_scene.values[y, x]), ha="center", va="center", fontsize=8)
    plt.title("Aggregated Risk Areas by High-Level Category")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def write_category_size(result_df, output_path):
    cat_counts = result_df["category_name"].value_counts()
    plt.figure(figsize=(10, 5))
    plt.barh(cat_counts.index, cat_counts.values)
    plt.xlabel("Number of Sub-Categories")
    plt.title("Number of Sub-Categories per High-Level Category")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def write_dendrogram(cluster_vectors, labels, output_path):
    try:
        from scipy.cluster.hierarchy import dendrogram, linkage
        from scipy.spatial.distance import pdist

        if len(cluster_vectors) < 2:
            return
        linkage_matrix = linkage(pdist(cluster_vectors), method="ward")
        plt.figure(figsize=(12, 6))
        dendrogram(linkage_matrix, labels=labels, leaf_rotation=90, leaf_font_size=8)
        plt.title("Dendrogram of Risk Sub-Categories")
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        plt.close()
    except Exception:
        return


def write_sunburst(mapping_df, result_df, output_path):
    try:
        import plotly.express as px

        merged = mapping_df.merge(
            result_df[["cluster_id", "representative", "category_name"]],
            on="cluster_id",
            how="left",
        )
        sunburst_df = merged.rename(columns={"category_name": "high_level"})
        sunburst_df["count"] = 1
        fig = px.sunburst(
            sunburst_df,
            path=["high_level", "representative", "label"],
            values="count",
            title="AI Governance Risk Taxonomy",
            width=1100,
            height=800,
        )
        fig.write_html(output_path)
    except Exception:
        return


def display_path(path):
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def run_taxonomy(input_path, output_dir, prefix, sheet_name, min_clusters, max_clusters):
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_input(input_path, sheet_name)

    coded_xlsx = output_dir / f"{prefix}_coded_data.xlsx"
    clusters_xlsx = output_dir / f"{prefix}_risk_clusters.xlsx"
    categories_xlsx = output_dir / f"{prefix}_risk_categories.xlsx"
    report_txt = output_dir / f"{prefix}_cluster_report.txt"
    heatmap_png = output_dir / f"{prefix}_category_scene_heatmap.png"
    size_png = output_dir / f"{prefix}_category_size.png"
    dendrogram_png = output_dir / f"{prefix}_dendrogram.png"
    sunburst_html = output_dir / f"{prefix}_risk_sunburst.html"

    df.to_excel(coded_xlsx, sheet_name="Sheet1", index=False)

    label_data = df[df["step1-label"].notna() & (df["step1-label"] != "")].copy()
    label_data["label_list"] = label_data["step1-label"].apply(split_labels)

    expanded = []
    for _, row in label_data.iterrows():
        for label in row["label_list"]:
            expanded.append(
                {
                    "article_id": row["Article ID"],
                    "title": row["Title"],
                    "area": row["Area"],
                    "original_label": label,
                    "description": row["Description"],
                    "source_type": row["Source Type"],
                    "citation_key": row["Citation Key"],
                    "governance_tool": row["Governance Tool"],
                }
            )

    label_df = pd.DataFrame(expanded)
    if label_df.empty:
        raise ValueError("No labels found in step1-label column.")

    label_unique = label_df.drop_duplicates(subset=["original_label", "area"])
    unique_labels = sorted(label_unique["original_label"].unique())
    embeddings, embedding_method = embed_texts(unique_labels)

    best_k = choose_k(embeddings, min_clusters, max_clusters)
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(embeddings)

    label_to_cluster = {label: int(cluster) for label, cluster in zip(unique_labels, clusters)}
    representative_labels = {}
    for cluster_id in range(best_k):
        cluster_indices = np.where(clusters == cluster_id)[0]
        cluster_emb = embeddings[cluster_indices]
        centroid = kmeans.cluster_centers_[cluster_id]
        sims = cosine_similarity(cluster_emb, [centroid]).flatten()
        representative_labels[cluster_id] = unique_labels[cluster_indices[np.argmax(sims)]]

    cluster_scene_stats = defaultdict(lambda: defaultdict(int))
    cluster_tool_stats = defaultdict(lambda: defaultdict(int))
    cluster_source_stats = defaultdict(lambda: defaultdict(int))
    for label, cluster_id in label_to_cluster.items():
        rows = label_unique[label_unique["original_label"] == label]
        for _, row in rows.iterrows():
            cluster_scene_stats[cluster_id][row["area"]] += 1
            cluster_tool_stats[cluster_id][row["governance_tool"]] += 1
            cluster_source_stats[cluster_id][row["source_type"]] += 1

    all_scenes = sorted({scene for stats in cluster_scene_stats.values() for scene in stats})
    scene_df = pd.DataFrame(
        [
            {
                "cluster_id": cid,
                "representative": representative_labels[cid],
                **{scene: cluster_scene_stats[cid].get(scene, 0) for scene in all_scenes},
            }
            for cid in range(best_k)
        ]
    )

    cluster_members = []
    cluster_labels_list = []
    cluster_vectors = []
    for cid in range(best_k):
        labels_in_cluster = [label for label, cluster in label_to_cluster.items() if cluster == cid]
        cluster_labels_list.append(labels_in_cluster)
        top_tools = sorted(cluster_tool_stats[cid].items(), key=lambda item: -item[1])[:3]
        cluster_members.append(
            {
                "cluster_id": cid,
                "representative": representative_labels[cid],
                "member_count": len(labels_in_cluster),
                "member_labels": "; ".join(sorted(labels_in_cluster)),
                "top_governance_tools": "; ".join(tool for tool, _ in top_tools if tool),
                "source_mix": "; ".join(
                    f"{source}: {count}" for source, count in sorted(cluster_source_stats[cid].items()) if source
                ),
            }
        )
        indices = [unique_labels.index(label) for label in labels_in_cluster]
        cluster_vectors.append(np.mean(embeddings[indices], axis=0))

    member_df = pd.DataFrame(cluster_members)
    mapping_df = pd.DataFrame(
        [{"label": label, "cluster_id": label_to_cluster[label]} for label in unique_labels]
    )
    full_mapping_df = label_df.copy()
    full_mapping_df["cluster_id"] = full_mapping_df["original_label"].map(label_to_cluster)
    full_mapping_df["cluster_representative"] = full_mapping_df["cluster_id"].map(representative_labels)

    with pd.ExcelWriter(clusters_xlsx) as writer:
        member_df.to_excel(writer, sheet_name="cluster_members", index=False)
        scene_df.to_excel(writer, sheet_name="scene_distribution", index=False)
        mapping_df.to_excel(writer, sheet_name="label_to_cluster", index=False)
        full_mapping_df.to_excel(writer, sheet_name="coded_evidence", index=False)

    category_names_in_order = list(HIGH_LEVEL_RULES)
    category_name_for_cluster = [categorize_cluster(labels) for labels in cluster_labels_list]
    category_ids = [category_names_in_order.index(name) for name in category_name_for_cluster]

    result_df = pd.DataFrame(
        {
            "cluster_id": member_df["cluster_id"],
            "representative": member_df["representative"],
            "category_id": category_ids,
            "category_name": category_name_for_cluster,
            "member_count": member_df["member_count"],
            "top_governance_tools": member_df["top_governance_tools"],
        }
    ).merge(scene_df.drop(columns=["representative"], errors="ignore"), on="cluster_id", how="left")

    with pd.ExcelWriter(categories_xlsx) as writer:
        result_df.to_excel(writer, sheet_name="cluster_to_category", index=False)
        for category_name in sorted(set(category_name_for_cluster)):
            sheet_name_safe = re.sub(r"[^A-Za-z0-9_]+", "_", category_name)[:31]
            result_df[result_df["category_name"] == category_name].to_excel(
                writer, sheet_name=sheet_name_safe, index=False
            )

    cluster_vectors = np.array(cluster_vectors)
    write_heatmap(result_df, heatmap_png)
    write_category_size(result_df, size_png)
    write_dendrogram(cluster_vectors, member_df["representative"].tolist(), dendrogram_png)
    write_sunburst(mapping_df, result_df, sunburst_html)

    with report_txt.open("w", encoding="utf-8") as handle:
        handle.write("AI Governance Risk Taxonomy Report\n")
        handle.write("=" * 50 + "\n\n")
        handle.write(f"Input file: {display_path(input_path)}\n")
        handle.write(f"Input rows: {len(df)}\n")
        handle.write(f"Expanded label records: {len(label_df)}\n")
        handle.write(f"Unique labels: {len(unique_labels)}\n")
        handle.write(f"Embedding method: {embedding_method}\n")
        handle.write(f"Sub-category clusters: {best_k}\n")
        handle.write(f"High-level categories: {len(set(category_name_for_cluster))}\n\n")
        for _, row in result_df.sort_values(["category_id", "cluster_id"]).iterrows():
            cid = int(row["cluster_id"])
            labels = [label for label, cluster in label_to_cluster.items() if cluster == cid]
            handle.write(f"Cluster {cid}: {row['representative']}\n")
            handle.write(f"High-level category: {row['category_name']}\n")
            handle.write(f"Top governance tools: {row['top_governance_tools']}\n")
            handle.write("Member labels:\n")
            for label in sorted(labels):
                handle.write(f"  - {label}\n")
            handle.write("Area counts:\n")
            for scene, count in sorted(cluster_scene_stats[cid].items(), key=lambda item: -item[1]):
                handle.write(f"  - {scene}: {count}\n")
            handle.write("\n")

    return {
        "coded_xlsx": coded_xlsx,
        "clusters_xlsx": clusters_xlsx,
        "categories_xlsx": categories_xlsx,
        "report_txt": report_txt,
        "heatmap_png": heatmap_png,
        "size_png": size_png,
        "dendrogram_png": dendrogram_png,
        "sunburst_html": sunburst_html,
    }


def main():
    args = parse_args()
    outputs = run_taxonomy(
        input_path=Path(args.input),
        output_dir=Path(args.output_dir),
        prefix=args.prefix,
        sheet_name=args.sheet_name,
        min_clusters=args.min_clusters,
        max_clusters=args.max_clusters,
    )
    for label, path in outputs.items():
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
