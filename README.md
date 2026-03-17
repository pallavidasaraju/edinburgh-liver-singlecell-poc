# Single Cell Liver Disease Multi-omics Dashboard

An interactive Streamlit dashboard simulating the **MRC Human Genetics Unit (University of Edinburgh)** pipeline for single cell transcriptomics and multi-omics data analysis in liver disease and cancer research.

## Overview

This proof-of-concept demonstrates end-to-end bioinformatics support for a wet-lab liver disease research team — directly aligned with the MRC HGU Bioinformatician role requirements.

## Features

| Module | Description |
|--------|-------------|
| **scRNA-seq Overview** | UMAP cell-type annotation, disease-state clustering, QC metrics, cell composition analysis |
| **Spatial Transcriptomics** | Visium-style liver tissue map — fibrosis scores, inflammation, tissue zonation (portal/midzonal/central) |
| **Differential Expression** | Volcano plots for NAFLD/Cirrhosis/HCC vs Healthy; Bonferroni-corrected p-values |
| **Multi-omics Integration** | Transcriptomics + proteomics cross-modal analysis; disease biomarker heatmaps |
| **Cell Type Explorer** | Per-cell-type marker gene expression, disease-stratified profiles |

## Synthetic Data Pipeline

```
generate_cells()                → 800 cells × 4 disease states × 15 liver cell types
generate_gene_expression()      → 75-gene expression matrix with disease-state fold changes
generate_differential_expression() → DE results (NAFLD, Cirrhosis, HCC vs Healthy)
generate_spatial_data()         → 400 Visium-style spots with tissue zone + fibrosis scores
generate_proteomics()           → 10-protein abundance per cell type × disease state
```

**Cell types (15):** Hepatocyte, Portal Hepatocyte, Central Hepatocyte, Hepatic Stellate Cell, Kupffer Cell, Cholangiocyte, Sinusoidal Endothelial Cell, Portal Endothelial Cell, B/T/NK cells, Monocyte, Dendritic Cell, Biliary Epithelial Cell, Hepatic Progenitor Cell

**Disease states:** Healthy, NAFLD, Cirrhosis, HCC

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

## Running Tests

```bash
pytest tests/ -v
```

## Tech Stack

- **Python:** Pandas, NumPy, Streamlit, Plotly, SciPy
- **Domain:** Single Cell Transcriptomics, Spatial Transcriptomics, Liver Disease, Cancer Biology
- **Pipeline:** MRC HGU-style scRNA-seq + spatial + proteomics integration workflow

## Relevance to MRC HGU Bioinformatician Role

This dashboard demonstrates:
- scRNA-seq analysis with UMAP clustering and cell-type annotation (Seurat/Scanpy equivalent workflow)
- Spatial transcriptomics data handling (Visium-style spot coordinates and tissue zonation)
- Differential expression analysis (liver disease vs healthy comparisons)
- Multi-omics integration (transcriptomics + proteomics)
- Clear visualisation and communication of complex analysis to wet-lab teams
- Reproducible Python-based pipeline following research best practices

---
*Built as a portfolio POC for the Bioinformatician role at the MRC Human Genetics Unit, University of Edinburgh.*
