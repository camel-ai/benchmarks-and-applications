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
import torch
import numpy as np
import sys
import os

import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import auc, precision_recall_curve, roc_curve, pairwise_distances
import warnings

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from LLMHistPert.src.gene_embedding import MultipleGeneEmbeddings


def get_true_mean_dict(adata):
    """
    Compute the mean expression vector for each perturbation condition in a dataset.

    This function groups single-cell data by perturbation identity and computes
    the mean expression profile (across genes) for each perturbation. The output
    is a dictionary mapping perturbation names to mean gene-expression tensors.

    Args:
        adata (anndata.AnnData): Annotated data matrix containing gene expression data.
            Must include `obs['condition']` column specifying perturbation labels.

    Returns:
        dict[str, torch.Tensor]:
            A dictionary mapping each perturbation name (string) to a 1D tensor
            of shape (n_genes,), representing the mean expression vector.

    Notes:
        - The function automatically removes "+ctrl" suffixes from perturbation names.
        - Perturbations are grouped using pandas groupby indices.
        - Control samples (if any) are included in the output.
    """

    adata_raw = adata.obs.copy()
    adata_raw["condition"] = adata_raw["condition"].str.replace(
        r"\+ctrl", "", case=False, regex=True
    )
    adata_idx_by_perts = adata_raw.groupby("condition").indices

    true_means_dict = dict()
    for p, row_idx in adata_idx_by_perts.items():
        required_rows = adata.X[row_idx, :]
        true_means_dict[np.str_(p)] = torch.Tensor(required_rows.mean(axis=0)).ravel()

    return true_means_dict


def get_pred_mean_dict(
    adata_perts,
    model_path="/kanglu/LLMHistPert/saved_model/mlp_mean/replogle_rpe1_essential/uniprot+GPT/double_perts=False/hist_n_bins=15/hist_include_ctrl_in_bins=True/seed=42/n_folds=9/fold=1/model.pt",
    embedding_type="uniprot+GPT",
    embedding_dir="/kanglu/LLMHistPert/embeddings",
):
    """
    Generate predicted mean expression vectors for each perturbation using a pre-trained MeanMLP model.

    This function loads a pre-trained MLP Mean model that predicts per-gene mean
    expression profiles for given perturbation embeddings. It computes embeddings
    for all perturbations, passes them through the model, and collects predictions
    into a dictionary.

    Args:
        adata_perts (list[str]): List of unique perturbed genes to predict, e.g. ['UBL5', 'TIMM9', ...]. Important: The list should exclude ctrl.
        model_path (str): File path to the trained model (.pt).
        embedding_type (str, optional): Type of gene embeddings to use
            (e.g., "uniprot", "GPT", "uniprot+GPT"). Default is "uniprot+GPT".
        embedding_dir (str, optional): Gene embedding directory (default is at /kanglu/LLMHistPert/embeddings)

    Returns:
        dict[str, torch.Tensor]:
            A dictionary mapping perturbation names to predicted mean expression
            vectors (shape: n_genes,).

    Notes:
        - Automatically skips perturbations without valid embeddings.
        - The model is evaluated on CPU and set to eval mode before inference.
        - Requires that `MultipleGeneEmbeddings` supports the specified `embedding_type`.
    """

    model = torch.load(model_path, map_location=torch.device("cpu"), weights_only=False)
    model.eval()
    gene_embeddings = MultipleGeneEmbeddings(
        embedding_type=embedding_type, embeddings_dir=embedding_dir
    )

    # 把所有有的perts存起来变成tensor
    import numpy as np

    adata_emb_ls = []
    adata_perts_remain = []
    for p in adata_perts:
        try:
            emb = gene_embeddings.get_embedding(p)
            adata_emb_ls.append(emb)
        except Exception:
            continue
        adata_perts_remain.append(p)
    adata_emb_ls = np.array(adata_emb_ls)
    adata_emb_tensor = torch.Tensor(adata_emb_ls)

    # 预测出来结果
    adata_mean_pred, adata_delta_pred = model(adata_emb_tensor)
    adata_mean_pred = adata_mean_pred.detach()

    # 转成dict方便后面运算
    adata_mean_pred_dict = dict()
    for i, p in enumerate(adata_perts_remain):
        adata_mean_pred_dict[np.str_(p)] = adata_mean_pred[i, ...]

    return adata_mean_pred_dict


def get_pred_hist_mean_dict(
    adata_X,
    adata_perts,
    model_path,
    embedding_type="uniprot+GPT",
    embedding_dir="/kanglu/LLMHistPert/embeddings",
):
    """
    Generate predicted mean expression vectors based on histogram-prediction model (HistMLP).

    This function loads a pre-trained histogram-based model (MLP Hist) that predicts
    a full histogram distribution per gene under each perturbation. The mean expression
    for each gene is then computed as the expectation over predicted histogram bins.

    Args:
        adata_X (scipy.sparse.csr_matrix): Expression matrix (adata.X).
        adata_perts (list[str]): List of unique perturbed genes to predict, e.g. ['UBL5', 'TIMM9', ...]. Important: The list should exclude ctrl.
        model_path (str): Path to the saved histogram model checkpoint (.pt).
        embedding_type (str, optional): Type of gene embedding representation to use
            (e.g., "uniprot+GPT"). Default is "uniprot+GPT".
        embedding_dir (str, optional): Gene embedding directory (default is at /kanglu/LLMHistPert/embeddings)

    Returns:
        dict[str, torch.Tensor]:
            Dictionary mapping perturbation names to predicted mean expression
            tensors (shape: n_genes,).

    Notes:
        - Uses `_calculate_histogram()` to compute per-gene bin edges and midpoints.
        - The model output `adata_hist_pred` represents per-bin probability distributions.
        - The per-gene mean is computed as the weighted sum of bin midpoints.
        - Perturbations without valid embeddings are skipped automatically.
    """

    model = torch.load(model_path, map_location=torch.device("cpu"), weights_only=False)
    model.eval()
    gene_embeddings = MultipleGeneEmbeddings(
        embedding_type=embedding_type, embeddings_dir=embedding_dir
    )

    # edge of the bins
    pert_expression_matrix_bins = torch.tensor(adata_X.toarray())
    bin_edges, _ = _calculate_histogram(pert_expression_matrix_bins, n_bins=15)
    bin_mids = ((bin_edges[1:, :] - bin_edges[:-1, :]) / 2) + bin_edges[
        :-1, :
    ]  # small + (large - small) / 2

    # save perts as tensors
    import numpy as np

    adata_emb_ls = []
    adata_perts_remain = []
    for p in adata_perts:
        try:
            emb = gene_embeddings.get_embedding(p)
            adata_emb_ls.append(emb)
        except Exception:
            continue
        adata_perts_remain.append(p)
    adata_emb_ls = np.array(adata_emb_ls)
    adata_emb_tensor = torch.Tensor(adata_emb_ls)

    # get predictions
    adata_hist_pred, adata_delta_pred = model(adata_emb_tensor)
    adata_hist_pred = adata_hist_pred.detach()

    full_bin_mids = bin_mids.unsqueeze(0).expand(adata_hist_pred.size(0), -1, -1)

    # calculate expectations from pred hist
    adata_mean_pred = (adata_hist_pred * full_bin_mids).sum(axis=1)

    # 转成dict方便后面运算
    adata_hist_mean_pred_dict = dict()
    for i, p in enumerate(adata_perts_remain):
        adata_hist_mean_pred_dict[np.str_(p)] = adata_mean_pred[i, ...]

    return adata_hist_mean_pred_dict


def _calculate_histogram(data, n_bins=None, bin_edges=None, arbitrary_max=0.25):
    n_samples, n_genes = data.shape  # n_samples x n_features (n_genes)

    assert (n_bins is None) == (bin_edges is not None)

    if bin_edges is not None:  # (n_bins+1) x n_genes
        n_bins = bin_edges.shape[0] - 1
        heights = torch.zeros(
            (n_bins, n_genes)
        )  # histogram over m_pert examples for each feature (gene)
        for i in range(n_genes):
            heights[:, i], _ = torch.histogram(
                data[:, i], bins=bin_edges[:, i], density=True
            )

        bin_edges = bin_edges.clone()

    else:
        bin_edges = torch.zeros((n_bins + 1, n_genes))
        heights = torch.zeros((n_bins, n_genes))

        const_genes = 0
        for i in range(n_genes):
            max_i = data[:, i].max().item()
            min_i = data[:, i].min().item()

            if max_i > min_i:
                eps_i = (max_i - min_i) / (
                    2 * n_bins - 2
                )  # make first bin [min_i - eps_i, min_i + eps_i]
                heights[:, i], bin_edges[:, i] = torch.histogram(
                    data[:, i],
                    bins=n_bins,
                    density=True,
                    range=(min_i - eps_i, max_i + eps_i),
                )

                assert abs(bin_edges[:2, i].mean() - min_i) < 1e-6
                assert abs((bin_edges[1, i] - bin_edges[0, i]) - 2 * eps_i) < 1e-6
                assert bin_edges[-2, i] < max_i < bin_edges[-1, i]

            elif max_i == min_i:
                assert min_i == 0
                const_genes += 1
                eps_i = (arbitrary_max - min_i) / (2 * n_bins - 1)
                heights[:, i], bin_edges[:, i] = torch.histogram(
                    data[:, i],
                    bins=n_bins,
                    density=True,
                    range=(min_i - eps_i, arbitrary_max),
                )

        if const_genes > 0:
            print(f"Warning: {const_genes}/{n_genes} genes have constant expression")

    # (heights * bin_widths).sum(dim=0) --> [1] * n_genes
    bin_widths = torch.diff(
        bin_edges, dim=0
    )  # n_bins x n_genes ( = bin_edges[1:, :]-bin_edges[:-1, :])
    bin_probs = heights * bin_widths  # n_bins x n_genes (sparse): each column sums to 1

    return bin_edges, bin_probs  # (n_bins+1) x n_genes, n_bins x n_genes


def perturbation_dict_to_adata(pred_dict, genes):
    """Stack the perturbation expression dictionary to perturbation expression matrix, and make an adata object
    Args:
        pred_dict: a dictionary, keys are perturbation target genes, values are corresponding post-perturbation downstream gene expressions.
        genes: a list of downstream gene names or ids. e.g., ['ENSG00000237491', 'ENSG00000188290', ...] or ['LINC01409', 'HES4', ...]

    Returns:
        adata_pred: the predicted adata, comprising the predicted expression matrix in the shape of n_pert x n_gene, the perturbation names and the gene names.
    """
    pert_keys = list(set(pred_dict.keys()))
    pred_matrix = np.vstack([np.array(pred_dict[p]) for p in pert_keys])

    import anndata as ad

    adata_pred = ad.AnnData(
        X=pred_matrix, obs=pd.DataFrame(index=pert_keys), var=pd.DataFrame(index=genes)
    )

    return adata_pred


class PerturbationEvaluator:
    """
    An evaluation class for perturbation prediction performance.
    Compatible with perturbation dictionaries containing gene expression vectors.

    This class provides multiple quantitative metrics to evaluate the quality
    of predicted perturbation effects compared to ground truth data.
    Metrics include direction match, correlation, discrimination score,
    and AUC-based measures.

    Args:
        gene_names (list[str]): List of downstream gene names corresponding
            to the dimensions of each expression vector.
        control_key (str, optional): Name of the control perturbation
            (default: "CTRL"). Used to compute fold changes relative to baseline.

    Example:
        > adata_gene_names = adata.var['gene_name'].tolist()
        > # Initialize evaluator
        > evaluator = PerturbationEvaluator(gene_names=adata_gene_names)
        > # Compute all metrics
        > adata_results = adata_evaluator.compute_all_metrics(adata_pred_dict, true_means_dict)
        > evaluator.print_summary(adata_results)
    """

    def __init__(self, gene_names, control_key="CTRL"):
        self.gene_names = np.array(gene_names)
        self.control_key = control_key
        self.n_genes = len(gene_names)

    def _prepare_data(self, pred_dict, true_dict):
        """Prepare data matrices from dictionaries."""
        # Get common perturbations
        common_perts = set(pred_dict.keys()) & set(true_dict.keys())
        if not common_perts:
            raise ValueError(
                "No common perturbations found between predicted and true data"
            )

        common_perts = sorted(list(common_perts))  # 1059 length
        print(len(pred_dict))
        # Stack into matrices
        pred_matrix = np.vstack(
            [
                pred_dict[p].cpu().numpy()
                if hasattr(pred_dict[p], "cpu")
                else np.array(pred_dict[p])
                for p in common_perts
            ]
        )
        true_matrix = np.vstack(
            [
                true_dict[p].cpu().numpy()
                if hasattr(true_dict[p], "cpu")
                else np.array(true_dict[p])
                for p in common_perts
            ]
        )

        return pred_matrix, true_matrix, common_perts

    def _get_control_expression(self, data_dict):
        """Get control expression if available."""
        control_keys = [
            k for k in data_dict.keys() if k.upper() in ["CTRL", "CONTROL", "CTL"]
        ]
        if control_keys:
            ctrl_expr = data_dict[control_keys[0]]
            if hasattr(ctrl_expr, "cpu"):
                return ctrl_expr.cpu().numpy()
            return np.array(ctrl_expr)
        return None

    def de_direction_match(self, pred_dict, true_dict):
        """
        Compute agreement in direction of DE gene changes.

        Args:
            pred_dict: Dictionary of predicted perturbation effects
            true_dict: Dictionary of true perturbation effects
            fdr_threshold: FDR threshold for significance

        Returns:
            Dictionary mapping perturbation names to direction match scores
        """
        pred_matrix, true_matrix, common_perts = self._prepare_data(
            pred_dict, true_dict
        )

        # Get control expressions if available
        # pred_ctrl = self._get_control_expression(pred_dict)
        true_ctrl = self._get_control_expression(true_dict)

        matches = {}

        for i, pert in enumerate(common_perts):
            pred_expr = pred_matrix[i]
            true_expr = true_matrix[i]

            # if pred_ctrl is not None and true_ctrl is not None:
            if true_ctrl is not None:  # 我改的
                # print("true_ctrl", true_ctrl)
                pred_fc = pred_expr - true_ctrl
                true_fc = true_expr - true_ctrl
                # print("pred_fc", pred_fc)
                # print("true_fc", true_fc)
            else:
                pred_fc = pred_expr
                true_fc = true_expr

            # Find significant genes (above threshold)
            # significant_mask = np.abs(true_fc) > fold_change_threshold
            # print(significant_mask)

            # if significant_mask.sum() == 0:
            #     matches[pert] = np.nan
            #     continue

            direction_match = (np.sign(pred_fc) == np.sign(true_fc)).mean()
            matches[pert] = float(direction_match)
            # print("matches", matches)

        return matches

    def de_spearman_lfc(self, pred_dict, true_dict):
        """
        Compute Spearman correlation on log fold changes of significant genes.

        Args:
            pred_dict: Dictionary of predicted perturbation effects
            true_dict: Dictionary of true perturbation effects
            fdr_threshold: FDR threshold for significance (not used here)
            fold_change_threshold: Minimum fold change to consider significant

        Returns:
            Dictionary mapping perturbation names to Spearman correlations
        """
        pred_matrix, true_matrix, common_perts = self._prepare_data(
            pred_dict, true_dict
        )

        # Get control expressions if available
        # pred_ctrl = self._get_control_expression(pred_dict)
        true_ctrl = self._get_control_expression(true_dict)

        correlations = {}

        for i, pert in enumerate(common_perts):
            pred_expr = pred_matrix[i]
            true_expr = true_matrix[i]

            # Calculate fold changes
            # if pred_ctrl is not None and true_ctrl is not None:
            if true_ctrl is not None:  # 我改的
                pred_fc = pred_expr - true_ctrl
                true_fc = true_expr - true_ctrl
            else:
                pred_fc = pred_expr
                true_fc = true_expr

            corr, _ = spearmanr(pred_fc, true_fc)
            correlations[pert] = float(corr)

        return correlations

    def discrimination_score(
        self, pred_dict, true_dict, metric="l1", exclude_target_gene=True
    ):
        """
        Compute discrimination score - how well predictions can identify correct perturbation.

        Args:
            pred_dict: Dictionary of predicted perturbation effects
            true_dict: Dictionary of true perturbation effects
            metric: Distance metric ('l1', 'l2', 'cosine', etc.)
            exclude_target_gene: Whether to exclude target gene from calculation

        Returns:
            Dictionary mapping perturbation names to normalized ranks (1.0 = perfect, 0.0 = worst)
        """
        pred_matrix, true_matrix, common_perts = self._prepare_data(
            pred_dict, true_dict
        )
        # print()
        # print(f'{pred_matrix.shape=}')
        # print(f'{true_matrix.shape=}')
        # print()

        # Get control expressions and calculate effects
        # pred_ctrl = self._get_control_expression(pred_dict)
        true_ctrl = self._get_control_expression(true_dict)

        if true_ctrl is not None:  # 我改的
            pred_effects = pred_matrix - true_ctrl
            true_effects = true_matrix - true_ctrl
        else:
            pred_effects = pred_matrix
            true_effects = true_matrix

        # Take absolute values
        pred_effects = np.abs(pred_effects)
        true_effects = np.abs(true_effects)

        norm_ranks = {}

        for i, pert in enumerate(common_perts):
            # Determine features to include
            if exclude_target_gene:
                # Try to find target gene index
                target_idx = None
                if pert in self.gene_names:
                    target_idx = np.where(self.gene_names == pert)[0]
                    if len(target_idx) > 0:
                        target_idx = target_idx[0]

                if target_idx is not None:
                    include_mask = np.ones(self.n_genes, dtype=bool)
                    include_mask[target_idx] = False
                else:
                    include_mask = np.ones(self.n_genes, dtype=bool)
            else:
                include_mask = np.ones(self.n_genes, dtype=bool)

            # print(pred_effects.shape)
            # Compute distances from predicted effect to all true effects
            # print(f"{pred_effects.shape=}")
            # print(f"{pred_effects[i, include_mask].shape=}")
            pred_effect = pred_effects[i, include_mask].reshape(1, -1)
            # print("pred_effect.shape", pred_effect.shape)
            true_effects_subset = true_effects[:, include_mask]
            # print("true_effects_subset.shape", true_effects_subset.shape)

            distances = pairwise_distances(
                true_effects_subset, pred_effect, metric=metric
            ).flatten()

            # Sort by distance and find rank of correct perturbation
            sorted_indices = np.argsort(distances)
            rank = np.where(sorted_indices == i)[0][0]

            # Normalize rank (1.0 = best rank, 0.0 = worst rank)
            norm_rank = 1 - (rank / len(common_perts))
            norm_ranks[pert] = float(norm_rank)

        return norm_ranks

    def _compute_auc_scores(
        self, pred_dict, true_dict, method="pr", fold_change_threshold=0.5
    ):
        """
        Compute AUC scores for significant gene recovery.

        Args:
            pred_dict: Dictionary of predicted perturbation effects
            true_dict: Dictionary of true perturbation effects
            method: 'pr' for precision-recall AUC, 'roc' for ROC AUC
            fold_change_threshold: Threshold to define significant genes

        Returns:
            Dictionary mapping perturbation names to AUC scores
        """
        pred_matrix, true_matrix, common_perts = self._prepare_data(
            pred_dict, true_dict
        )

        # Get control expressions
        # pred_ctrl = self._get_control_expression(pred_dict)
        true_ctrl = self._get_control_expression(true_dict)

        results = {}

        for i, pert in enumerate(common_perts):
            pred_expr = pred_matrix[i]
            true_expr = true_matrix[i]

            # Calculate fold changes
            # if pred_ctrl is not None and true_ctrl is not None:
            if true_ctrl is not None:  # 我改的
                pred_fc = np.abs(pred_expr - true_ctrl)
                true_fc = np.abs(true_expr - true_ctrl)
            else:
                pred_fc = np.abs(pred_expr)
                true_fc = np.abs(true_expr)

            # Create binary labels based on true fold changes
            labels = (true_fc > fold_change_threshold).astype(int)
            print("labels length", len(labels))
            # Use predicted fold changes as scores
            scores = pred_fc

            # Skip if no positive or no negative examples
            if labels.sum() == 0 or labels.sum() == len(labels):
                results[pert] = np.nan
                continue

            try:
                if method == "pr":
                    precision, recall, _ = precision_recall_curve(labels, scores)
                    auc_score = auc(recall, precision)
                elif method == "roc":
                    false_positive_rate, true_positive_rate, _ = roc_curve(
                        labels, scores
                    )
                    auc_score = auc(false_positive_rate, true_positive_rate)
                else:
                    raise ValueError(f"Invalid method: {method}")

                results[pert] = float(auc_score)
            except Exception as e:
                warnings.warn(f"Could not compute AUC for {pert}: {e}")
                results[pert] = np.nan

        return results

    def compute_pr_auc(self, pred_dict, true_dict, fold_change_threshold=0.5):
        """Compute precision-recall AUC for significant gene recovery."""
        return self._compute_auc_scores(
            pred_dict, true_dict, "pr", fold_change_threshold
        )

    def compute_roc_auc(self, pred_dict, true_dict, fold_change_threshold=0.5):
        """Compute ROC AUC for significant gene recovery."""
        return self._compute_auc_scores(
            pred_dict, true_dict, "roc", fold_change_threshold
        )

    def compute_all_metrics(
        self, pred_dict, true_dict, fold_change_threshold=0.5, exclude_target_gene=True
    ):
        """
        Compute all available metrics.

        Returns:
            Dictionary containing all metric results
        """
        results = {
            "direction_match": self.de_direction_match(pred_dict, true_dict),
            "spearman_lfc": self.de_spearman_lfc(pred_dict, true_dict),
            "discrimination_score": self.discrimination_score(
                pred_dict, true_dict, exclude_target_gene=exclude_target_gene
            ),
            # 'pr_auc': self.compute_pr_auc(pred_dict, true_dict,
            #                             fold_change_threshold=fold_change_threshold),
            # 'roc_auc': self.compute_roc_auc(pred_dict, true_dict,
            #                               fold_change_threshold=fold_change_threshold)
        }

        return results

    def print_summary(self, results):
        """Print a summary of all metrics."""
        print("Perturbation Evaluation Summary")
        print("=" * 40)

        for metric_name, metric_results in results.items():
            if isinstance(metric_results, dict):
                valid_scores = [v for v in metric_results.values() if not np.isnan(v)]
                if valid_scores:
                    mean_score = np.mean(valid_scores)
                    std_score = np.std(valid_scores)
                    print(
                        f"{metric_name}: {mean_score:.4f} ± {std_score:.4f} (n={len(valid_scores)})"
                    )
                else:
                    print(f"{metric_name}: No valid scores")

        print("\nDetailed per-perturbation results:")
        # Create a DataFrame for easier viewing
        df_data = {}
        for metric_name, metric_results in results.items():
            if isinstance(metric_results, dict):
                df_data[metric_name] = metric_results

        if df_data:
            df = pd.DataFrame(df_data)
            print(df.round(4))
