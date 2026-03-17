"""
Tests for the MRC HGU Liver Disease Multi-omics synthetic data generator.
"""
import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sample_data import (
    generate_cells, generate_gene_expression, generate_differential_expression,
    generate_spatial_data, generate_proteomics, generate_all,
    CELL_TYPES, DISEASE_STATES, ALL_GENES, MARKER_GENES,
)


@pytest.fixture(scope="module")
def cells():
    return generate_cells(200)

@pytest.fixture(scope="module")
def expression(cells):
    return generate_gene_expression(cells)

@pytest.fixture(scope="module")
def de_results(expression):
    return generate_differential_expression(expression)

@pytest.fixture(scope="module")
def spatial():
    return generate_spatial_data(100)

@pytest.fixture(scope="module")
def proteomics(cells):
    return generate_proteomics(cells)


class TestGenerateCells:

    def test_returns_dataframe(self, cells):
        assert isinstance(cells, pd.DataFrame)

    def test_correct_row_count(self, cells):
        # 200 cells split across 4 disease states = 50 each
        assert len(cells) == 200

    def test_required_columns(self, cells):
        required = {"cell_id", "disease_state", "cell_type", "umap_1", "umap_2",
                    "total_counts", "n_genes_detected", "pct_mito", "cluster_id"}
        assert required.issubset(cells.columns)

    def test_cell_ids_unique(self, cells):
        assert cells["cell_id"].nunique() == len(cells)

    def test_disease_states_valid(self, cells):
        assert set(cells["disease_state"].unique()).issubset(set(DISEASE_STATES))

    def test_cell_types_valid(self, cells):
        assert set(cells["cell_type"].unique()).issubset(set(CELL_TYPES))

    def test_all_disease_states_represented(self, cells):
        for ds in DISEASE_STATES:
            assert ds in cells["disease_state"].values

    def test_total_counts_positive(self, cells):
        assert (cells["total_counts"] > 0).all()

    def test_n_genes_positive(self, cells):
        assert (cells["n_genes_detected"] > 0).all()

    def test_pct_mito_range(self, cells):
        assert (cells["pct_mito"] >= 0).all()
        assert (cells["pct_mito"] <= 30).all()

    def test_umap_numeric(self, cells):
        assert pd.api.types.is_numeric_dtype(cells["umap_1"])
        assert pd.api.types.is_numeric_dtype(cells["umap_2"])

    def test_no_nulls(self, cells):
        assert cells.isnull().sum().sum() == 0


class TestGeneExpression:

    def test_returns_dataframe(self, expression):
        assert isinstance(expression, pd.DataFrame)

    def test_has_all_genes(self, expression):
        for gene in ALL_GENES:
            assert gene in expression.columns

    def test_required_metadata_columns(self, expression):
        assert {"cell_id", "cell_type", "disease_state"}.issubset(expression.columns)

    def test_expression_non_negative(self, expression):
        gene_cols = [c for c in expression.columns if c in ALL_GENES]
        assert (expression[gene_cols] >= 0).all().all()

    def test_row_count_matches_cells(self, cells, expression):
        assert len(expression) == len(cells)

    def test_no_nulls(self, expression):
        assert expression.isnull().sum().sum() == 0

    def test_marker_genes_higher_in_cell_type(self, expression):
        # Hepatocyte ALB should be higher in Hepatocyte than average
        hep_alb = expression[expression["cell_type"] == "Hepatocyte"]["ALB"].mean()
        other_alb = expression[expression["cell_type"] != "Hepatocyte"]["ALB"].mean()
        assert hep_alb > other_alb


class TestDifferentialExpression:

    def test_returns_dataframe(self, de_results):
        assert isinstance(de_results, pd.DataFrame)

    def test_required_columns(self, de_results):
        required = {"comparison", "gene", "log2fc", "p_value", "p_adj",
                    "mean_healthy", "mean_disease", "significant"}
        assert required.issubset(de_results.columns)

    def test_three_comparisons(self, de_results):
        comparisons = de_results["comparison"].unique()
        assert len(comparisons) == 3
        expected = {"NAFLD_vs_Healthy", "Cirrhosis_vs_Healthy", "HCC_vs_Healthy"}
        assert set(comparisons) == expected

    def test_all_genes_tested(self, de_results):
        for comp in de_results["comparison"].unique():
            genes_in_comp = set(de_results[de_results["comparison"] == comp]["gene"].unique())
            assert set(ALL_GENES).issubset(genes_in_comp)

    def test_p_values_in_range(self, de_results):
        assert (de_results["p_value"] >= 0).all()
        assert (de_results["p_value"] <= 1).all()

    def test_significant_is_bool(self, de_results):
        assert de_results["significant"].dtype == bool

    def test_disease_upregulated_genes_detected(self, de_results):
        # COL1A1 should be upregulated in Cirrhosis
        cirr = de_results[(de_results["comparison"] == "Cirrhosis_vs_Healthy") &
                          (de_results["gene"] == "COL1A1")]
        assert len(cirr) > 0
        assert cirr.iloc[0]["log2fc"] > 0

    def test_no_nulls(self, de_results):
        assert de_results.isnull().sum().sum() == 0


class TestSpatialData:

    def test_returns_dataframe(self, spatial):
        assert isinstance(spatial, pd.DataFrame)

    def test_correct_count(self, spatial):
        assert len(spatial) == 100

    def test_required_columns(self, spatial):
        required = {"spot_id", "array_row", "array_col", "x_coord", "y_coord",
                    "dominant_cell_type", "tissue_zone", "fibrosis_score",
                    "inflammation_score", "total_umi", "n_genes"}
        assert required.issubset(spatial.columns)

    def test_spot_ids_unique(self, spatial):
        assert spatial["spot_id"].nunique() == len(spatial)

    def test_scores_in_range(self, spatial):
        assert (spatial["fibrosis_score"] >= 0).all()
        assert (spatial["fibrosis_score"] <= 1.2).all()
        assert (spatial["inflammation_score"] >= 0).all()
        assert (spatial["inflammation_score"] <= 1.0).all()

    def test_tissue_zones_valid(self, spatial):
        valid = {"Portal Zone", "Midzonal", "Central Zone"}
        assert set(spatial["tissue_zone"].unique()).issubset(valid)

    def test_umi_positive(self, spatial):
        assert (spatial["total_umi"] > 0).all()

    def test_no_nulls(self, spatial):
        assert spatial.isnull().sum().sum() == 0


class TestProteomics:

    def test_returns_dataframe(self, proteomics):
        assert isinstance(proteomics, pd.DataFrame)

    def test_required_columns(self, proteomics):
        required = {"cell_type", "disease_state", "protein", "abundance", "log2_abundance"}
        assert required.issubset(proteomics.columns)

    def test_abundance_positive(self, proteomics):
        assert (proteomics["abundance"] > 0).all()

    def test_log2_abundance_non_negative(self, proteomics):
        assert (proteomics["log2_abundance"] >= 0).all()

    def test_no_nulls(self, proteomics):
        assert proteomics.isnull().sum().sum() == 0


class TestGenerateAll:

    def test_returns_five_dataframes(self):
        result = generate_all()
        assert len(result) == 5
        for df in result:
            assert isinstance(df, pd.DataFrame)

    def test_default_cell_count(self):
        cells, *_ = generate_all()
        assert len(cells) == 800

    def test_reproducibility(self):
        import random
        random.seed(42); np.random.seed(42)
        c1, e1, d1, s1, p1 = generate_all()
        random.seed(42); np.random.seed(42)
        c2, e2, d2, s2, p2 = generate_all()
        pd.testing.assert_frame_equal(c1, c2)
        pd.testing.assert_frame_equal(s1, s2)
