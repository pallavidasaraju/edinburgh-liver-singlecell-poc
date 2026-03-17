"""
Synthetic data generator for Single Cell Liver Disease Multi-omics Dashboard.
Simulates the University of Edinburgh MRC Human Genetics Unit pipeline:
scRNA-seq cell-type annotation, spatial transcriptomics, differential expression,
and multi-omics biomarker scoring for liver disease and cancer research.
"""
import random
import pandas as pd
import numpy as np

random.seed(42)
np.random.seed(42)

# ─── Constants ──────────────────────────────────────────────────────────────

# Liver cell types (MRC HGU liver disease research focus)
CELL_TYPES = [
    "Hepatocyte",
    "Portal Hepatocyte",
    "Central Hepatocyte",
    "Hepatic Stellate Cell",
    "Kupffer Cell",
    "Cholangiocyte",
    "Sinusoidal Endothelial Cell",
    "Portal Endothelial Cell",
    "B Cell",
    "T Cell",
    "NK Cell",
    "Monocyte",
    "Dendritic Cell",
    "Biliary Epithelial Cell",
    "Hepatic Progenitor Cell",
]

# Disease states
DISEASE_STATES = ["Healthy", "NAFLD", "Cirrhosis", "HCC"]

# Key liver marker genes (subset for simulation)
MARKER_GENES = {
    "Hepatocyte":               ["ALB", "CYP3A4", "APOE", "HNF4A", "TTR"],
    "Portal Hepatocyte":        ["CPS1", "HAL", "ASS1", "G6PC", "PCK1"],
    "Central Hepatocyte":       ["CYP1A2", "CYP2E1", "GLUL", "LGR5", "AXIN2"],
    "Hepatic Stellate Cell":    ["ACTA2", "COL1A1", "LRAT", "PDGFRB", "BAMBI"],
    "Kupffer Cell":             ["CD68", "TIMD4", "VSIG4", "MARCO", "C1QA"],
    "Cholangiocyte":            ["KRT19", "SOX9", "EPCAM", "ANXA4", "CFTR"],
    "Sinusoidal Endothelial Cell": ["STAB1", "STAB2", "OIT3", "LYVE1", "CLEC4G"],
    "Portal Endothelial Cell":  ["PECAM1", "CDH5", "CLEC1B", "THBD", "FCN3"],
    "B Cell":                   ["CD79A", "MS4A1", "IGHM", "CD19", "BANK1"],
    "T Cell":                   ["CD3D", "CD3E", "TRAC", "CD8A", "CD4"],
    "NK Cell":                  ["GNLY", "NKG7", "KLRD1", "NCAM1", "GZMB"],
    "Monocyte":                 ["LYZ", "S100A8", "S100A9", "VCAN", "FCN1"],
    "Dendritic Cell":           ["FCER1A", "CD1C", "CLEC9A", "LAMP3", "IRF8"],
    "Biliary Epithelial Cell":  ["TFF1", "MUC5B", "DEFB1", "AQP1", "SLC4A2"],
    "Hepatic Progenitor Cell":  ["PROM1", "CD44", "KRT7", "ALDH1A1", "ABCG2"],
}

ALL_GENES = sorted({g for genes in MARKER_GENES.values() for g in genes})

# Disease-associated differential expression: genes up-regulated in disease
DISEASE_UP = {
    "NAFLD":     ["ACTA2", "COL1A1", "S100A8", "S100A9", "VCAN"],
    "Cirrhosis": ["ACTA2", "COL1A1", "PDGFRB", "CD68", "LYZ", "BAMBI"],
    "HCC":       ["LGR5", "AXIN2", "PROM1", "CD44", "ALDH1A1", "ABCG2"],
}

# Cell proportions per disease state
CELL_PROPS = {
    "Healthy": {
        "Hepatocyte": 0.25, "Portal Hepatocyte": 0.12, "Central Hepatocyte": 0.10,
        "Hepatic Stellate Cell": 0.05, "Kupffer Cell": 0.08,
        "Cholangiocyte": 0.05, "Sinusoidal Endothelial Cell": 0.08,
        "Portal Endothelial Cell": 0.05, "B Cell": 0.03, "T Cell": 0.05,
        "NK Cell": 0.03, "Monocyte": 0.03, "Dendritic Cell": 0.02,
        "Biliary Epithelial Cell": 0.03, "Hepatic Progenitor Cell": 0.03,
    },
    "NAFLD": {
        "Hepatocyte": 0.20, "Portal Hepatocyte": 0.10, "Central Hepatocyte": 0.09,
        "Hepatic Stellate Cell": 0.10, "Kupffer Cell": 0.10,
        "Cholangiocyte": 0.04, "Sinusoidal Endothelial Cell": 0.07,
        "Portal Endothelial Cell": 0.04, "B Cell": 0.03, "T Cell": 0.07,
        "NK Cell": 0.03, "Monocyte": 0.06, "Dendritic Cell": 0.02,
        "Biliary Epithelial Cell": 0.02, "Hepatic Progenitor Cell": 0.03,
    },
    "Cirrhosis": {
        "Hepatocyte": 0.15, "Portal Hepatocyte": 0.08, "Central Hepatocyte": 0.06,
        "Hepatic Stellate Cell": 0.15, "Kupffer Cell": 0.10,
        "Cholangiocyte": 0.06, "Sinusoidal Endothelial Cell": 0.06,
        "Portal Endothelial Cell": 0.04, "B Cell": 0.04, "T Cell": 0.09,
        "NK Cell": 0.04, "Monocyte": 0.06, "Dendritic Cell": 0.03,
        "Biliary Epithelial Cell": 0.02, "Hepatic Progenitor Cell": 0.02,
    },
    "HCC": {
        "Hepatocyte": 0.12, "Portal Hepatocyte": 0.06, "Central Hepatocyte": 0.06,
        "Hepatic Stellate Cell": 0.08, "Kupffer Cell": 0.08,
        "Cholangiocyte": 0.04, "Sinusoidal Endothelial Cell": 0.05,
        "Portal Endothelial Cell": 0.04, "B Cell": 0.05, "T Cell": 0.12,
        "NK Cell": 0.05, "Monocyte": 0.07, "Dendritic Cell": 0.04,
        "Biliary Epithelial Cell": 0.03, "Hepatic Progenitor Cell": 0.11,
    },
}


def generate_cells(n_cells: int = 800) -> pd.DataFrame:
    """Synthetic scRNA-seq cell dataset for liver disease multi-omics."""
    records = []
    n_per_disease = n_cells // len(DISEASE_STATES)

    for disease in DISEASE_STATES:
        props = CELL_PROPS[disease]
        cell_types = list(props.keys())
        probs = np.array(list(props.values()))
        probs = probs / probs.sum()  # normalise

        assigned_types = np.random.choice(cell_types, size=n_per_disease, p=probs)

        for i, ct in enumerate(assigned_types):
            # Generate 2D UMAP coordinates (cell-type clustered)
            ct_idx = CELL_TYPES.index(ct)
            angle = 2 * np.pi * ct_idx / len(CELL_TYPES)
            radius = 3.5 + np.random.normal(0, 0.5)
            umap1 = radius * np.cos(angle) + np.random.normal(0, 0.4)
            umap2 = radius * np.sin(angle) + np.random.normal(0, 0.4)

            # Total counts (log-normal)
            total_counts = int(np.random.lognormal(7.5, 0.6))
            n_genes = int(np.random.lognormal(6.5, 0.5))
            pct_mito = round(max(0, min(30, np.random.lognormal(1.5, 0.6))), 2)

            records.append({
                "cell_id": f"{disease[:3].upper()}{i+1:04d}",
                "disease_state": disease,
                "cell_type": ct,
                "umap_1": round(umap1, 4),
                "umap_2": round(umap2, 4),
                "total_counts": total_counts,
                "n_genes_detected": n_genes,
                "pct_mito": pct_mito,
                "cluster_id": ct_idx,
            })

    return pd.DataFrame(records)


def generate_gene_expression(cells_df: pd.DataFrame) -> pd.DataFrame:
    """Gene expression matrix: cells × marker genes with disease-state perturbation."""
    records = []
    for _, cell in cells_df.iterrows():
        ct = cell["cell_type"]
        disease = cell["disease_state"]
        row = {"cell_id": cell["cell_id"], "cell_type": ct, "disease_state": disease}

        for gene in ALL_GENES:
            # Base expression: higher for marker genes of this cell type
            is_marker = gene in MARKER_GENES.get(ct, [])
            base = np.random.lognormal(3.5, 0.6) if is_marker else np.random.lognormal(0.5, 0.8)

            # Disease fold-change
            fc = 1.0
            disease_genes = DISEASE_UP.get(disease, [])
            if gene in disease_genes:
                fc = np.random.uniform(2.0, 5.0)

            expr = round(max(0, base * fc + np.random.normal(0, base * 0.1)), 2)
            row[gene] = expr

        records.append(row)

    return pd.DataFrame(records)


def generate_differential_expression(expr_df: pd.DataFrame) -> pd.DataFrame:
    """Pseudo-differential expression: disease state vs Healthy for each gene."""
    records = []
    healthy = expr_df[expr_df["disease_state"] == "Healthy"]

    for disease in ["NAFLD", "Cirrhosis", "HCC"]:
        disease_cells = expr_df[expr_df["disease_state"] == disease]
        for gene in ALL_GENES:
            h_vals = healthy[gene].values
            d_vals = disease_cells[gene].values
            mean_h = np.mean(h_vals) + 1e-9
            mean_d = np.mean(d_vals) + 1e-9
            log2fc = np.log2(mean_d / mean_h)
            # Pseudo p-value via t-test approximation
            pooled_se = np.sqrt(np.var(h_vals) / len(h_vals) + np.var(d_vals) / len(d_vals) + 1e-9)
            t_stat = (mean_d - mean_h) / pooled_se
            # Convert t-stat to pseudo p-value (Gaussian approximation)
            from scipy.special import ndtr
            p_val = 2 * (1 - ndtr(abs(t_stat)))
            p_adj = min(1.0, p_val * len(ALL_GENES))  # Bonferroni
            records.append({
                "comparison": f"{disease}_vs_Healthy",
                "gene": gene,
                "log2fc": round(log2fc, 4),
                "p_value": round(max(p_val, 1e-15), 6),
                "p_adj": round(max(p_adj, 1e-10), 6),
                "mean_healthy": round(mean_h, 3),
                "mean_disease": round(mean_d, 3),
                "significant": abs(log2fc) > 1.0 and p_adj < 0.05,
            })

    return pd.DataFrame(records)


def generate_spatial_data(n_spots: int = 400) -> pd.DataFrame:
    """Visium-style spatial transcriptomics grid: spots with coordinates and cell composition."""
    grid_size = int(np.ceil(np.sqrt(n_spots)))
    records = []
    for i in range(grid_size):
        for j in range(grid_size):
            if len(records) >= n_spots:
                break
            # Assign dominant disease zone spatially
            # Portal zone (top-left), Central zone (bottom-right), Periportal (middle)
            frac = (i + j) / (2 * grid_size)
            if frac < 0.33:
                zone = "Portal Zone"
                dominant_ct = np.random.choice(
                    ["Portal Hepatocyte", "Cholangiocyte", "Portal Endothelial Cell"], p=[0.5, 0.3, 0.2]
                )
            elif frac < 0.66:
                zone = "Midzonal"
                dominant_ct = np.random.choice(
                    ["Hepatocyte", "Kupffer Cell", "Sinusoidal Endothelial Cell"], p=[0.5, 0.3, 0.2]
                )
            else:
                zone = "Central Zone"
                dominant_ct = np.random.choice(
                    ["Central Hepatocyte", "Hepatic Stellate Cell", "Sinusoidal Endothelial Cell"], p=[0.5, 0.3, 0.2]
                )

            # Fibrosis score: higher in stellate cell-dominant spots
            fibrosis = round(
                (0.8 if dominant_ct == "Hepatic Stellate Cell" else 0.2) * np.random.beta(2, 3) + 0.1, 3
            )
            # Inflammation score
            inflammation = round(np.random.beta(2, 4) + (0.3 if dominant_ct in ["Kupffer Cell", "Monocyte"] else 0), 3)
            inflammation = min(1.0, inflammation)

            records.append({
                "spot_id": f"SPOT{len(records)+1:04d}",
                "array_row": i,
                "array_col": j,
                "x_coord": i * 100 + np.random.randint(-10, 10),
                "y_coord": j * 100 + np.random.randint(-10, 10),
                "dominant_cell_type": dominant_ct,
                "tissue_zone": zone,
                "fibrosis_score": fibrosis,
                "inflammation_score": inflammation,
                "total_umi": int(np.random.lognormal(7.0, 0.5)),
                "n_genes": int(np.random.lognormal(6.2, 0.4)),
            })
    return pd.DataFrame(records)


def generate_proteomics(cells_df: pd.DataFrame) -> pd.DataFrame:
    """Simulated proteomics data: protein abundance per cell type + disease state."""
    PROTEINS = ["ALB", "CYP3A4", "COL1A1", "ACTA2", "CD68", "KRT19", "PCAM1", "CD3D", "GNLY", "PROM1"]
    records = []
    cell_types = cells_df["cell_type"].unique()
    diseases = cells_df["disease_state"].unique()

    for ct in cell_types:
        for disease in diseases:
            for protein in PROTEINS:
                # Base abundance
                is_marker_prot = protein in [g for g in MARKER_GENES.get(ct, [])]
                base_abund = np.random.lognormal(4.0, 0.8) if is_marker_prot else np.random.lognormal(1.5, 0.7)
                # Disease effect
                if protein in DISEASE_UP.get(disease, []):
                    base_abund *= np.random.uniform(1.5, 3.0)
                records.append({
                    "cell_type": ct,
                    "disease_state": disease,
                    "protein": protein,
                    "abundance": round(base_abund, 3),
                    "log2_abundance": round(np.log2(base_abund + 1), 3),
                })
    return pd.DataFrame(records)


def generate_all():
    cells = generate_cells(800)
    expression = generate_gene_expression(cells)
    de_results = generate_differential_expression(expression)
    spatial = generate_spatial_data(400)
    proteomics = generate_proteomics(cells)
    return cells, expression, de_results, spatial, proteomics


if __name__ == "__main__":
    cells, expression, de_results, spatial, proteomics = generate_all()
    cells.to_csv("cells.csv", index=False)
    expression.to_csv("gene_expression.csv", index=False)
    de_results.to_csv("differential_expression.csv", index=False)
    spatial.to_csv("spatial.csv", index=False)
    proteomics.to_csv("proteomics.csv", index=False)
    print(f"Generated: {len(cells)} cells, {len(expression.columns)-3} genes, "
          f"{len(de_results)} DE results, {len(spatial)} spatial spots, {len(proteomics)} proteomics rows")
