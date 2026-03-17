"""
Single Cell Liver Disease Multi-omics Dashboard
Simulates the University of Edinburgh MRC Human Genetics Unit pipeline:
scRNA-seq cell-type annotation, spatial transcriptomics (Visium-style),
differential expression analysis, and multi-omics biomarker scoring
for liver disease and cancer research.
"""
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sample_data import generate_all, ALL_GENES, CELL_TYPES, DISEASE_STATES

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MRC HGU Liver Disease Multi-omics",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.kpi-card { background:#f0f4f8; border-left:4px solid #003366; padding:0.7rem 1rem; border-radius:4px; margin-bottom:0.4rem; }
</style>
""", unsafe_allow_html=True)

# ─── Data Loading ─────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    return generate_all()

cells_df, expr_df, de_df, spatial_df, prot_df = load_data()

# ─── Sidebar ─────────────────────────────────────────────────────────────────
st.sidebar.title("🔬 MRC HGU Liver Dashboard")
st.sidebar.markdown("**Single Cell Multi-omics · Liver Disease & Cancer**")
st.sidebar.markdown("---")

disease_filter = st.sidebar.multiselect(
    "Disease State", options=DISEASE_STATES, default=DISEASE_STATES
)
cell_type_filter = st.sidebar.multiselect(
    "Cell Types", options=CELL_TYPES, default=CELL_TYPES
)

filtered_cells = cells_df[
    cells_df["disease_state"].isin(disease_filter) &
    cells_df["cell_type"].isin(cell_type_filter)
]

st.sidebar.markdown("---")
st.sidebar.metric("Cells in view", len(filtered_cells))
st.sidebar.metric("Cell types", filtered_cells["cell_type"].nunique())
st.sidebar.metric("Disease states", filtered_cells["disease_state"].nunique())

# ─── Header ──────────────────────────────────────────────────────────────────
st.title("🔬 Single Cell Liver Disease Multi-omics Dashboard")
st.markdown(
    "**MRC Human Genetics Unit — University of Edinburgh** · "
    "scRNA-seq · Spatial Transcriptomics · Differential Expression · Proteomics Integration"
)
st.markdown("---")

# ─── Tabs ────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🧬 scRNA-seq Overview",
    "🗺️ Spatial Transcriptomics",
    "📈 Differential Expression",
    "🔗 Multi-omics Integration",
    "🔍 Cell Type Explorer",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — scRNA-seq OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Single Cell Transcriptomics — Liver Cell Atlas")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Cells", len(filtered_cells))
    k2.metric("Cell Types", filtered_cells["cell_type"].nunique())
    k3.metric("Median Genes/Cell", int(filtered_cells["n_genes_detected"].median()))
    k4.metric("Median UMI/Cell", int(filtered_cells["total_counts"].median()))

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        # UMAP coloured by cell type
        fig_umap = px.scatter(
            filtered_cells, x="umap_1", y="umap_2",
            color="cell_type",
            title="UMAP — Cell Type Annotation",
            labels={"umap_1": "UMAP 1", "umap_2": "UMAP 2", "cell_type": "Cell Type"},
            opacity=0.7, height=450,
        )
        fig_umap.update_traces(marker=dict(size=4))
        fig_umap.update_layout(margin=dict(t=40, b=10), legend=dict(font=dict(size=9)))
        st.plotly_chart(fig_umap, use_container_width=True)

    with col2:
        # UMAP coloured by disease state
        fig_umap2 = px.scatter(
            filtered_cells, x="umap_1", y="umap_2",
            color="disease_state",
            title="UMAP — Disease State",
            labels={"umap_1": "UMAP 1", "umap_2": "UMAP 2", "disease_state": "State"},
            color_discrete_map={
                "Healthy": "#2ecc71", "NAFLD": "#f39c12",
                "Cirrhosis": "#e74c3c", "HCC": "#8e44ad",
            },
            opacity=0.7, height=450,
        )
        fig_umap2.update_traces(marker=dict(size=4))
        fig_umap2.update_layout(margin=dict(t=40, b=10))
        st.plotly_chart(fig_umap2, use_container_width=True)

    # Cell type proportions by disease state
    st.markdown("#### Cell Type Composition by Disease State")
    comp = (
        filtered_cells
        .groupby(["disease_state", "cell_type"])
        .size()
        .reset_index(name="count")
    )
    comp["pct"] = comp.groupby("disease_state")["count"].transform(lambda x: x / x.sum() * 100)
    fig_bar = px.bar(
        comp, x="disease_state", y="pct", color="cell_type",
        title="Cell Type Proportion (%) per Disease State",
        labels={"disease_state": "Disease State", "pct": "% of Cells"},
        barmode="stack", height=380,
    )
    fig_bar.update_layout(margin=dict(t=40, b=10), legend=dict(font=dict(size=9)))
    st.plotly_chart(fig_bar, use_container_width=True)

    # QC metrics
    st.markdown("#### QC Metrics — Counts & Genes per Cell")
    col3, col4 = st.columns(2)
    with col3:
        fig_counts = px.violin(
            filtered_cells, x="disease_state", y="total_counts", color="disease_state",
            box=True, points=False,
            title="Total UMI Counts by Disease State",
            labels={"total_counts": "UMI Counts", "disease_state": ""},
            log_y=True,
        )
        fig_counts.update_layout(showlegend=False, margin=dict(t=40, b=10))
        st.plotly_chart(fig_counts, use_container_width=True)
    with col4:
        fig_genes = px.violin(
            filtered_cells, x="disease_state", y="n_genes_detected", color="disease_state",
            box=True, points=False,
            title="Genes Detected by Disease State",
            labels={"n_genes_detected": "Genes", "disease_state": ""},
        )
        fig_genes.update_layout(showlegend=False, margin=dict(t=40, b=10))
        st.plotly_chart(fig_genes, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — SPATIAL TRANSCRIPTOMICS
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Spatial Transcriptomics — Visium-style Liver Tissue Map")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Spots", len(spatial_df))
    c2.metric("Tissue Zones", spatial_df["tissue_zone"].nunique())
    c3.metric("Median UMI/Spot", int(spatial_df["total_umi"].median()))
    c4.metric("High Fibrosis Spots", len(spatial_df[spatial_df["fibrosis_score"] > 0.5]))

    st.markdown("---")
    spatial_colour = st.radio(
        "Colour spots by:",
        options=["Dominant Cell Type", "Tissue Zone", "Fibrosis Score", "Inflammation Score"],
        horizontal=True,
    )

    colour_col = {
        "Dominant Cell Type": "dominant_cell_type",
        "Tissue Zone": "tissue_zone",
        "Fibrosis Score": "fibrosis_score",
        "Inflammation Score": "inflammation_score",
    }[spatial_colour]

    if colour_col in ("fibrosis_score", "inflammation_score"):
        fig_spatial = px.scatter(
            spatial_df, x="x_coord", y="y_coord",
            color=colour_col,
            color_continuous_scale="RdYlGn_r",
            title=f"Spatial Distribution — {spatial_colour}",
            labels={"x_coord": "X (µm)", "y_coord": "Y (µm)"},
            hover_data=["spot_id", "dominant_cell_type", "tissue_zone"],
            height=500, opacity=0.85,
        )
    else:
        fig_spatial = px.scatter(
            spatial_df, x="x_coord", y="y_coord",
            color=colour_col,
            title=f"Spatial Distribution — {spatial_colour}",
            labels={"x_coord": "X (µm)", "y_coord": "Y (µm)"},
            hover_data=["spot_id", "fibrosis_score", "inflammation_score"],
            height=500, opacity=0.85,
        )

    fig_spatial.update_traces(marker=dict(size=7))
    fig_spatial.update_layout(margin=dict(t=40, b=10))
    st.plotly_chart(fig_spatial, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        # Fibrosis score by zone
        fig_fib = px.box(
            spatial_df, x="tissue_zone", y="fibrosis_score", color="tissue_zone",
            title="Fibrosis Score by Tissue Zone",
            labels={"tissue_zone": "", "fibrosis_score": "Fibrosis Score"},
        )
        fig_fib.update_layout(showlegend=False, margin=dict(t=40, b=10))
        st.plotly_chart(fig_fib, use_container_width=True)
    with col2:
        # Cell type dominance by zone
        zone_ct = (
            spatial_df.groupby(["tissue_zone", "dominant_cell_type"])
            .size().reset_index(name="spots")
        )
        fig_zone = px.bar(
            zone_ct, x="tissue_zone", y="spots", color="dominant_cell_type",
            title="Dominant Cell Types per Tissue Zone",
            labels={"tissue_zone": "Zone", "spots": "Spot Count"},
            barmode="stack",
        )
        fig_zone.update_layout(margin=dict(t=40, b=10), legend=dict(font=dict(size=9)))
        st.plotly_chart(fig_zone, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — DIFFERENTIAL EXPRESSION
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Differential Expression — Disease State vs Healthy")

    comparison = st.selectbox(
        "Comparison",
        options=de_df["comparison"].unique().tolist(),
        format_func=lambda x: x.replace("_vs_", " vs "),
    )

    de_sel = de_df[de_df["comparison"] == comparison].copy()
    de_sel["-log10(p_adj)"] = -np.log10(de_sel["p_adj"].clip(lower=1e-10))

    sig_up = len(de_sel[(de_sel["significant"]) & (de_sel["log2fc"] > 0)])
    sig_down = len(de_sel[(de_sel["significant"]) & (de_sel["log2fc"] < 0)])

    c1, c2, c3 = st.columns(3)
    c1.metric("Up-regulated", sig_up)
    c2.metric("Down-regulated", sig_down)
    c3.metric("Total Genes Tested", len(de_sel))

    # Volcano plot
    de_sel["category"] = "Not Significant"
    de_sel.loc[(de_sel["log2fc"] > 1) & (de_sel["p_adj"] < 0.05), "category"] = "Up (sig.)"
    de_sel.loc[(de_sel["log2fc"] < -1) & (de_sel["p_adj"] < 0.05), "category"] = "Down (sig.)"

    fig_volcano = px.scatter(
        de_sel, x="log2fc", y="-log10(p_adj)",
        color="category",
        text="gene",
        title=f"Volcano Plot — {comparison.replace('_vs_', ' vs ')}",
        labels={"log2fc": "log₂ Fold Change", "-log10(p_adj)": "-log₁₀(adjusted p-value)"},
        color_discrete_map={
            "Up (sig.)": "#e74c3c",
            "Down (sig.)": "#2176ae",
            "Not Significant": "#aaaaaa",
        },
        height=480,
    )
    fig_volcano.add_vline(x=1, line_dash="dash", line_color="grey", opacity=0.5)
    fig_volcano.add_vline(x=-1, line_dash="dash", line_color="grey", opacity=0.5)
    fig_volcano.add_hline(y=-np.log10(0.05), line_dash="dash", line_color="grey", opacity=0.5)
    fig_volcano.update_traces(textposition="top center", textfont_size=8)
    fig_volcano.update_layout(margin=dict(t=40, b=10))
    st.plotly_chart(fig_volcano, use_container_width=True)

    # DE table
    st.markdown("#### Significant Differentially Expressed Genes")
    sig_de = de_sel[de_sel["significant"]].sort_values("log2fc", ascending=False)[
        ["gene", "log2fc", "p_value", "p_adj", "mean_healthy", "mean_disease", "category"]
    ].rename(columns={
        "gene": "Gene", "log2fc": "log₂FC", "p_value": "p-value",
        "p_adj": "Adj. p-value", "mean_healthy": "Mean (Healthy)",
        "mean_disease": "Mean (Disease)", "category": "Direction",
    })
    st.dataframe(sig_de, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — MULTI-OMICS INTEGRATION
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("Multi-omics Integration — Transcriptomics + Proteomics")

    protein = st.selectbox("Select protein/gene:", options=sorted(prot_df["protein"].unique()))

    col1, col2 = st.columns(2)
    with col1:
        # Protein abundance by cell type
        prot_sel = prot_df[prot_df["protein"] == protein]
        fig_prot = px.box(
            prot_sel, x="cell_type", y="log2_abundance", color="disease_state",
            title=f"{protein} — Protein Abundance by Cell Type",
            labels={"cell_type": "", "log2_abundance": "log₂ Abundance"},
            color_discrete_map={
                "Healthy": "#2ecc71", "NAFLD": "#f39c12",
                "Cirrhosis": "#e74c3c", "HCC": "#8e44ad",
            },
        )
        fig_prot.update_xaxes(tickangle=-45, tickfont_size=8)
        fig_prot.update_layout(margin=dict(t=40, b=10), legend=dict(font=dict(size=9)))
        st.plotly_chart(fig_prot, use_container_width=True)

    with col2:
        # Gene expression for same gene (if in ALL_GENES)
        if protein in ALL_GENES:
            expr_sel = expr_df[["cell_type", "disease_state", protein]].copy()
            expr_sel.columns = ["cell_type", "disease_state", "expression"]
            fig_expr = px.box(
                expr_sel, x="cell_type", y="expression", color="disease_state",
                title=f"{protein} — mRNA Expression (scRNA-seq)",
                labels={"cell_type": "", "expression": "Expression (CPM-like)"},
                color_discrete_map={
                    "Healthy": "#2ecc71", "NAFLD": "#f39c12",
                    "Cirrhosis": "#e74c3c", "HCC": "#8e44ad",
                },
                log_y=True,
            )
            fig_expr.update_xaxes(tickangle=-45, tickfont_size=8)
            fig_expr.update_layout(margin=dict(t=40, b=10), showlegend=False)
            st.plotly_chart(fig_expr, use_container_width=True)
        else:
            st.info(f"{protein} is not in the scRNA-seq gene panel for this demo.")

    # Cross-omics correlation heatmap
    st.markdown("#### Multi-omics Biomarker Heatmap — Disease State × Cell Type")
    # For each disease state and cell type, compute mean fibrosis-associated protein score
    prot_heatmap = (
        prot_df[prot_df["protein"].isin(["COL1A1", "ACTA2", "PROM1", "CD68", "ALB"])]
        .groupby(["disease_state", "cell_type"])["log2_abundance"]
        .mean()
        .reset_index()
        .pivot(index="disease_state", columns="cell_type", values="log2_abundance")
        .fillna(0)
    )
    fig_heat = px.imshow(
        prot_heatmap,
        title="Mean Protein Abundance (5-marker panel: COL1A1, ACTA2, PROM1, CD68, ALB)",
        color_continuous_scale="RdBu_r",
        aspect="auto", height=280,
        labels={"color": "log₂ Abundance"},
    )
    fig_heat.update_xaxes(tickangle=-40, tickfont_size=8)
    fig_heat.update_layout(margin=dict(t=40, b=10))
    st.plotly_chart(fig_heat, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — CELL TYPE EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.subheader("Cell Type Explorer")

    selected_ct = st.selectbox("Select cell type:", options=CELL_TYPES)
    ct_cells = cells_df[cells_df["cell_type"] == selected_ct]
    ct_expr = expr_df[expr_df["cell_type"] == selected_ct]

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Cells", len(ct_cells))
    c2.metric("Median Genes", int(ct_cells["n_genes_detected"].median()))
    c3.metric("Median UMI", int(ct_cells["total_counts"].median()))

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        # Cell count by disease state
        ct_disease = ct_cells["disease_state"].value_counts().reset_index()
        ct_disease.columns = ["Disease State", "Count"]
        fig_ct_d = px.bar(
            ct_disease, x="Disease State", y="Count",
            color="Disease State",
            title=f"{selected_ct} — Count by Disease State",
            color_discrete_map={
                "Healthy": "#2ecc71", "NAFLD": "#f39c12",
                "Cirrhosis": "#e74c3c", "HCC": "#8e44ad",
            },
        )
        fig_ct_d.update_layout(showlegend=False, margin=dict(t=40, b=10))
        st.plotly_chart(fig_ct_d, use_container_width=True)

    with col2:
        # Top expressed marker genes for this cell type
        from sample_data import MARKER_GENES
        markers = MARKER_GENES.get(selected_ct, [])
        if markers:
            mean_expr = ct_expr[markers].mean().reset_index()
            mean_expr.columns = ["Gene", "Mean Expression"]
            mean_expr = mean_expr.sort_values("Mean Expression", ascending=False)
            fig_markers = px.bar(
                mean_expr, x="Gene", y="Mean Expression",
                title=f"{selected_ct} — Marker Gene Expression",
                color="Mean Expression", color_continuous_scale="Blues",
            )
            fig_markers.update_layout(showlegend=False, margin=dict(t=40, b=10))
            st.plotly_chart(fig_markers, use_container_width=True)

    # Disease-stratified expression heatmap for this cell type
    if markers:
        st.markdown(f"#### {selected_ct} — Marker Gene Expression by Disease State")
        expr_heat = (
            ct_expr.groupby("disease_state")[markers].mean()
        )
        fig_ct_heat = px.imshow(
            expr_heat,
            title=f"{selected_ct} Marker Expression Heatmap",
            color_continuous_scale="Viridis",
            aspect="auto", height=250,
            labels={"color": "Mean Expression"},
        )
        fig_ct_heat.update_layout(margin=dict(t=40, b=10))
        st.plotly_chart(fig_ct_heat, use_container_width=True)

# ─── Footer ──────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "**Single Cell Liver Disease Multi-omics Dashboard** — "
    "POC simulating MRC Human Genetics Unit, University of Edinburgh pipeline. "
    "All data is synthetic. Built with Python · Streamlit · Plotly."
)
