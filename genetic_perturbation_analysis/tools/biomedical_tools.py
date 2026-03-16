# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========


def perform_reactome_pathway_analysis(
    h5ad_file_path: str,
    output_excel_path: str = "output/reactome_pathway_results.xlsx",
    output_image_path: str = "output/reactome_pathway_visualization.png",
):
    """
    Performs Reactome pathway analysis on marker genes extracted from an h5ad file.
    Saves results to an Excel file and a UMAP plot to a PNG file.
    """

    class ReactomePathwayAnalysis:
        def __init__(self):
            self.reactome_base_url = "https://reactome.org/AnalysisService"
            self.reactome_content_url = "https://reactome.org/ContentService"

        def load_adata_and_extract_markers(self, file_path: str):
            """
            Loads h5ad file and extracts marker genes.
            If marker genes are not found, computes them using Wilcoxon test.
            """
            import scanpy as sc

            print("Loading single-cell data...")
            adata = sc.read_h5ad(file_path)

            # Check for marker genes information
            if "rank_genes_groups" not in adata.uns:
                print("No marker genes found. Computing marker genes...")
                # If no marker genes, recompute
                sc.tl.rank_genes_groups(adata, "leiden", method="wilcoxon")

            # Extract marker genes for each cluster
            marker_dict = {}
            result = adata.uns["rank_genes_groups"]

            for cluster in result["names"].dtype.names:
                # Get top 100 marker genes (adjustable)
                genes = result["names"][cluster][:100]
                pvals = result["pvals_adj"][cluster][:100]

                # Filter significant genes (adjusted p-value < 0.05)
                significant_genes = [
                    gene for gene, pval in zip(genes, pvals) if pval < 0.05
                ]
                marker_dict[f"Cluster_{cluster}"] = significant_genes

            print(f"Extracted marker genes for {len(marker_dict)} clusters")
            return marker_dict, adata

        def convert_to_reactome_format(self, gene_list):
            """
            Converts a list of genes to the format required by the Reactome API.
            """
            return "\n".join(gene_list)

        def submit_to_reactome(self, gene_data: str, species: str = "Homo sapiens"):
            """
            Submits a gene list to Reactome for analysis.
            """
            import requests

            url = f"{self.reactome_base_url}/identifiers/"

            headers = {"Content-Type": "text/plain", "Accept": "application/json"}

            params = {
                "species": species,
                "interactors": "false",
                "sortBy": "ENTITIES_PVALUE",
                "order": "ASC",
                "resource": "TOTAL",
            }

            try:
                response = requests.post(
                    url, data=gene_data, headers=headers, params=params
                )
                response.raise_for_status()

                result = response.json()
                return result["summary"]["token"]

            except requests.exceptions.RequestException as e:
                print(f"Error submitting to Reactome: {e}")
                return None

        def get_pathway_results(self, token: str, species: str = "Homo sapiens"):
            """
            Retrieves pathway analysis results.
            """
            import requests
            import pandas as pd

            url = f"{self.reactome_base_url}/token/{token}"

            try:
                response = requests.get(url)
                response.raise_for_status()

                pathways = response.json()

                # Convert to DataFrame
                pathway_data = []
                for pathway in pathways["pathways"]:
                    pathway_data.append(
                        {
                            "pathway_id": pathway["stId"],
                            "pathway_name": pathway["name"],
                            "entities_found": pathway["entities"]["found"],
                            "entities_total": pathway["entities"]["total"],
                            "entities_ratio": pathway["entities"]["ratio"],
                            "entities_pvalue": pathway["entities"]["pValue"],
                            "entities_fdr": pathway["entities"]["fdr"],
                            "reactions_found": pathway["reactions"]["found"],
                            "reactions_total": pathway["reactions"]["total"],
                        }
                    )

                return pd.DataFrame(pathway_data)

            except requests.exceptions.RequestException as e:
                print(f"Error getting pathway results: {e}")
                return pd.DataFrame()

        def analyze_cluster_pathways(self, marker_dict, species: str = "Homo sapiens"):
            """
            Performs pathway analysis for marker genes of all clusters.
            """
            import time

            results = {}

            for cluster_name, genes in marker_dict.items():
                print(f"Analyzing pathways for {cluster_name} ({len(genes)} genes)...")

                if len(genes) == 0:
                    print(f"No genes found for {cluster_name}")
                    continue

                # Format gene list
                gene_data = self.convert_to_reactome_format(genes)

                # Submit to Reactome
                token = self.submit_to_reactome(gene_data, species)

                if token:
                    # Get results
                    pathway_df = self.get_pathway_results(token, species)

                    if not pathway_df.empty:
                        # Filter significant pathways (FDR < 0.05)
                        significant_pathways = pathway_df[
                            pathway_df["entities_fdr"] < 0.05
                        ]
                        results[cluster_name] = significant_pathways

                        print(
                            f"Found {len(significant_pathways)} significant pathways for {cluster_name}"
                        )
                    else:
                        print(f"No pathways found for {cluster_name}")

                # Add delay to avoid too frequent API calls
                time.sleep(1)

            return results

        def visualize_pathway_results(
            self,
            results,
            top_n: int = 10,
            output_file: str = "reactome_pathway_visualization.png",
        ):
            """
            Visualizes pathway analysis results.
            """
            import matplotlib.pyplot as plt
            import numpy as np
            import pandas as pd
            import seaborn as sns

            plt.figure(figsize=(16, 8))

            # 1. Number of significant pathways per cluster
            cluster_counts = {cluster: len(df) for cluster, df in results.items()}

            plt.subplot(1, 2, 1)
            clusters = list(cluster_counts.keys())
            counts = list(cluster_counts.values())

            plt.bar(clusters, counts)
            plt.title("Number of Significant Pathways per Cluster")
            plt.xlabel("Cluster")
            plt.ylabel("Number of Pathways")
            plt.xticks(rotation=45, ha="right")

            # 2. Top pathways heatmap
            plt.subplot(1, 2, 2)

            # Collect all pathways and select top pathways
            all_pathways = []
            for cluster, df in results.items():
                if not df.empty:
                    # Sort by FDR and take top_n
                    df_sorted = df.sort_values(by="entities_fdr").head(top_n)
                    for _, row in df_sorted.iterrows():
                        all_pathways.append(
                            {
                                "cluster": cluster,
                                "pathway": row["pathway_name"][
                                    :50
                                ],  # Truncate long names
                                "pvalue": -np.log10(row["entities_pvalue"]),
                            }
                        )

            if all_pathways:
                pathway_df = pd.DataFrame(all_pathways)

                # Create pivot table for heatmap
                pivot_table = pathway_df.pivot_table(
                    index="pathway", columns="cluster", values="pvalue", fill_value=0
                )

                sns.heatmap(
                    pivot_table,
                    annot=False,
                    cmap="Reds",
                    cbar_kws={"label": "-log10(p-value)"},
                )
                plt.title(f"Top {top_n} Pathways Heatmap")
                plt.ylabel("Pathway")
                plt.xlabel("Cluster")
                plt.yticks(rotation=0)
                plt.xticks(rotation=45, ha="right")
            else:
                plt.text(
                    0.5,
                    0.5,
                    "No significant pathways to visualize",
                    horizontalalignment="center",
                    verticalalignment="center",
                    transform=plt.gca().transAxes,
                )

            plt.tight_layout()
            plt.savefig(output_file)
            print(f"Pathway visualization saved to {output_file}")

        def save_pathway_results(
            self, results, output_file="output/reactome_pathway_results.xlsx"
        ):
            """
            Saves results to an Excel file.
            """
            import os
            import pandas as pd

            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
                # Create summary table
                summary_data = []
                for cluster, df in results.items():
                    summary_data.append(
                        {
                            "Cluster": cluster,
                            "Total_Significant_Pathways": len(df),
                            "Top_Pathway": df.iloc[0]["pathway_name"]
                            if len(df) > 0
                            else "None",
                            "Top_Pathway_FDR": df.iloc[0]["entities_fdr"]
                            if len(df) > 0
                            else "N/A",
                        }
                    )

                summary_df = pd.DataFrame(summary_data)
                summary_df.to_excel(writer, sheet_name="Summary", index=False)

                # Create separate sheet for each cluster
                for cluster, df in results.items():
                    sheet_name = cluster.replace("_", " ")[
                        :31
                    ]  # Excel sheet name limit
                    df.to_excel(writer, sheet_name=sheet_name, index=False)

            print(f"Reactome pathway analysis results saved to {output_file}")

    analyzer = ReactomePathwayAnalysis()

    # Load data and extract marker genes
    marker_dict, adata = analyzer.load_adata_and_extract_markers(h5ad_file_path)

    # Perform pathway analysis
    print("\nStarting Reactome pathway analysis...")
    pathway_results = analyzer.analyze_cluster_pathways(marker_dict)

    # Visualize results
    if pathway_results:
        analyzer.visualize_pathway_results(
            pathway_results, output_file=output_image_path
        )
        # Save results
        analyzer.save_pathway_results(pathway_results, output_file=output_excel_path)
        print("Reactome pathway analysis complete. Results saved.")
    else:
        print("No significant pathways found for any cluster.")

    return "Reactome pathway analysis completed. Check output files for results."


def gene_set_guideline():
    """
    Return general guidelines for choosing gene sets in enrichment analysis.
    Applicable to any single-cell or perturbation dataset.

    Returns:
        guideline (str): the string guideline for selecting gene set, only for reference
    """

    guideline = """
If no gene set is specified by the user, here are some guidelines for selecting gene sets in enrichment analysis:

1. Broad overview (general biology, concise set):
   - Hallmark sets → Good first step for any dataset.

2. Pathway mechanisms (signaling, metabolism, immune, cancer, etc.):
   - Reactome (fine-grained, curated)
   - KEGG (classical, widely recognized)
   - WikiPathways(community-driven, broader coverage)

3. Functional ontology:
   - Gene Ontology (BP, CC, MF) → comprehensive biological functions, localization, and activities.

4. Disease /phenotype relevance:
   - GWAS / ClinVar / OMIM → link genes to human diseases and traits.

5. Regulatory perspective:
   - Transcription factor targets (ChEA, ENCODE) or miRNA-target sets (miRTarBase_2017) → upstream regulatory mechanisms.

Suggestion:
- Start with Hallmark for overview.
- Then select Reactome/KEGG/WikiPathway for mechanistic depth.
- Add GO terms if broader functional context is needed.
- Add Disease/TF sets depending on your biological question.

Always choose gene_sets aligned with the **scientific question** you are asking, not by python default.
If some gene set is already specified by the user, stick to user's request.
"""
    return guideline
