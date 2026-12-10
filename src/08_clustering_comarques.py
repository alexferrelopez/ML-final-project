# -*- coding: utf-8 -*-
"""Pas 6 (complementari, no supervisat): tipologies de comarques segons el seu règim d'incendis.

Per a cada comarca resumim com són els seus incendis (quants n'hi ha, en quina època,
quina proporció són grans, en quines condicions meteorològiques) i les agrupem amb KMeans.
Triem k amb el mètode del colze i la silueta, i ho contrastem amb un dendrograma (Ward).
És una anàlisi descriptiva: no es fa servir com a variable del model supervisat.
"""

import matplotlib.pyplot as plt
import pandas as pd
import scipy.cluster.hierarchy as shc
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from config import DATA_PROCESSED, FIGURES, RANDOM_STATE

sns.set_theme(style="whitegrid")
pd.set_option("display.width", 200)

df = pd.read_csv(DATA_PROCESSED / "dataset_incendis.csv", parse_dates=["data"])
n_anys = df["any"].nunique()

perfil = df.groupby("comarca").agg(
    incendis_per_any=("incendi_gran", lambda s: len(s) / n_anys),
    pct_grans=("incendi_gran", "mean"),
    pct_estiu=("mes", lambda m: m.between(6, 9).mean()),
    pct_hivern=("mes", lambda m: m.isin([12, 1, 2, 3]).mean()),
    hr_min_mediana=("hr_min", "median"),
    pluja_90d_mediana=("pluja_90d", "median"),
    ratxa_mediana=("ratxa_max", "median"),
)
# Amb menys de 30 incendis el perfil és massa sorollós per agrupar
perfil = perfil[df["comarca"].value_counts().reindex(perfil.index) >= 30]
X = StandardScaler().fit_transform(perfil)

ks = range(2, 9)
wcss, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=RANDOM_STATE).fit(X)
    wcss.append(km.inertia_)
    sil.append(silhouette_score(X, km.labels_))
k_opt = list(ks)[sil.index(max(sil))]
print("k | WCSS | silueta")
for k, w, s in zip(ks, wcss, sil):
    print(f"{k} | {w:7.1f} | {s:.3f}")
print(f"k escollit (silueta màxima): {k_opt}")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].plot(list(ks), wcss, marker="o")
axes[0].set(title="Mètode del colze", xlabel="k", ylabel="WCSS")
axes[1].plot(list(ks), sil, marker="o", color="#c44e52")
axes[1].set(title="Silueta", xlabel="k", ylabel="Silueta mitjana")
shc.dendrogram(shc.linkage(X, method="ward"), labels=perfil.index.tolist(), ax=axes[2],
               leaf_rotation=90, leaf_font_size=7)
axes[2].set_title("Dendrograma (Ward)")
plt.tight_layout()
plt.savefig(FIGURES / "15_clustering_k.png", dpi=150)
plt.close()

km = KMeans(n_clusters=k_opt, init="k-means++", n_init=20, random_state=RANDOM_STATE).fit(X)
perfil["cluster"] = km.labels_
print("\n=== Perfil mitjà de cada grup ===")
print(perfil.groupby("cluster").mean().round(2).to_string())
print("\n=== Comarques de cada grup ===")
for c, comarques in perfil.groupby("cluster").groups.items():
    print(f"Grup {c}: {', '.join(comarques)}")

pcs = PCA(n_components=2).fit(X)
coords = pcs.transform(X)
plt.figure(figsize=(11, 8))
sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=perfil["cluster"].astype(str), palette="Set1", s=80)
for (x, y), nom in zip(coords, perfil.index):
    plt.text(x + 0.05, y + 0.05, nom, fontsize=7)
plt.xlabel(f"PC1 ({pcs.explained_variance_ratio_[0]:.0%} variància)")
plt.ylabel(f"PC2 ({pcs.explained_variance_ratio_[1]:.0%} variància)")
plt.title(f"Tipologies de comarques segons el règim d'incendis (KMeans, k={k_opt})")
plt.legend(title="Grup")
plt.tight_layout()
plt.savefig(FIGURES / "16_clusters_comarques.png", dpi=150)
plt.close()

perfil.to_csv(DATA_PROCESSED / "clusters_comarques.csv")
print("\nFigures guardades a", FIGURES)
