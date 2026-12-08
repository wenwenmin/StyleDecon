import copy
import os
import random
import time

import numpy as np
import pandas as pd
import scanpy as sc
import torch
import scvi
from scipy.sparse import csr_matrix
from scvi.external import RNAStereoscope, SpatialStereoscope


def set_global_seed(seed):
    """Set random seed for reproducible Stereoscope runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    try:
        scvi.settings.seed = seed
    except Exception:
        pass


def check_and_convert_to_integers(tensor):
    if not torch.all(tensor == tensor.to(torch.int)):
        print("输入数据包含浮点数，正在转换为整数...")
        tensor = tensor.to(torch.int)
    return tensor


def round_counts_to_int_sparse_or_dense(x):
    """Round count matrix to non-negative integer values while preserving sparse format when possible."""
    if hasattr(x, "toarray"):
        counts_dense = x.toarray()
        counts_rounded = np.round(counts_dense).astype(int)
        counts_rounded[counts_rounded < 0] = 0
        return csr_matrix(counts_rounded)
    else:
        counts_rounded = np.round(x).astype(int)
        counts_rounded[counts_rounded < 0] = 0
        return counts_rounded


def main(a, b, cell_key):
    start_time = time.time()
    seed_list = [42, 2021, 3407, 1234, 5678]

    for i in range(a, b):
        sc_file = "/home/dgj/paper/MACD-main/MACD_github/Datasets/preproced_data/" + "Real_dataset" + str(i) + "/Scdata_filter.h5ad"
        st_file = "/home/dgj/paper/MACD-main/MACD_github/Datasets/preproced_data/" + "Real_dataset" + str(i) + "/Real_STdata_filter.h5ad"

        celltype_key = cell_key
        output_path = "/home/dgj/paper/MACD-main/MACD_github/Baseline/Stereoscope/Result/" + "Real_dataset" + str(i)
        if not os.path.exists(output_path):
            os.makedirs(output_path)

        sc_adata1 = sc.read_h5ad(sc_file)
        st_adata1 = sc.read_h5ad(st_file)

        sc_adata = copy.deepcopy(sc_adata1)
        st_adata = copy.deepcopy(st_adata1)

        sc.pp.filter_genes(sc_adata, min_counts=10)

        non_mito_genes_list = [name for name in sc_adata.var_names if not name.startswith("MT-")]
        sc_adata = sc_adata[:, non_mito_genes_list].copy()

        sc_adata.layers["counts"] = sc_adata.X.copy()
        sc.pp.normalize_total(sc_adata, target_sum=1e5)
        sc.pp.log1p(sc_adata)
        sc_adata.raw = sc_adata

        sc.pp.highly_variable_genes(
            sc_adata,
            n_top_genes=7000,
            subset=True,
            layer="counts",
            flavor="seurat_v3",
            span=1,
        )

        if len(set(st_adata.var_names)) != len(st_adata.var_names):
            print("Removing duplicate genes from st_ad")
            mask = ~st_adata.var_names.duplicated()
            st_adata = st_adata[:, mask].copy()

        intersect = np.intersect1d(sc_adata.var_names, st_adata.var_names)
        st_adata = st_adata[:, intersect].copy()
        sc_adata = sc_adata[:, intersect].copy()

        # Ensure count matrices are integer counts.
        sc_adata.layers["counts"] = round_counts_to_int_sparse_or_dense(sc_adata.layers["counts"])

        st_adata.layers["counts"] = st_adata.X.copy()
        st_adata.layers["counts"] = round_counts_to_int_sparse_or_dense(st_adata.layers["counts"])

        print(f"\n{'=' * 40}")
        print(f"Running Stereoscope for Real_dataset{i}")
        print(f"scRNA shape after preprocessing: {sc_adata.shape}")
        print(f"ST shape after preprocessing: {st_adata.shape}")
        print(f"Seeds: {seed_list}")
        print(f"{'=' * 40}")

        all_seed_results = []

        for seed in seed_list:
            print(f"\n----- Stereoscope seed = {seed} -----")
            set_global_seed(seed)

            seed_output_path = os.path.join(output_path, f"seed_{seed}")
            if not os.path.exists(seed_output_path):
                os.makedirs(seed_output_path)

            # Fresh copies for each seed to avoid state contamination.
            sc_seed = copy.deepcopy(sc_adata)
            st_seed = copy.deepcopy(st_adata)

            RNAStereoscope.setup_anndata(sc_seed, layer="counts", labels_key=celltype_key)
            stereo_sc_model = RNAStereoscope(sc_seed)
            stereo_sc_model.train(max_epochs=20)

            SpatialStereoscope.setup_anndata(st_seed, layer="counts")
            spatial_model = SpatialStereoscope.from_rna_model(st_seed, stereo_sc_model)
            spatial_model.train(max_epochs=1000)

            proportions = spatial_model.get_proportions()

            seed_result_path = os.path.join(seed_output_path, f"Stereoscope_result_seed_{seed}.csv")
            proportions.to_csv(seed_result_path)
            print(f"Saved seed result to: {seed_result_path}")

            all_seed_results.append(proportions)

            try:
                stereo_sc_model.history.to_csv(os.path.join(seed_output_path, f"rna_history_seed_{seed}.csv"))
            except Exception:
                pass

            try:
                spatial_model.history.to_csv(os.path.join(seed_output_path, f"spatial_history_seed_{seed}.csv"))
            except Exception:
                pass

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        pred_stack = np.stack([df.values for df in all_seed_results], axis=0)

        mean_df = pd.DataFrame(
            pred_stack.mean(axis=0),
            index=all_seed_results[0].index,
            columns=all_seed_results[0].columns,
        )

        std_df = pd.DataFrame(
            pred_stack.std(axis=0),
            index=all_seed_results[0].index,
            columns=all_seed_results[0].columns,
        )

        mean_path = os.path.join(output_path, "Stereoscope_result_mean_5seeds.csv")
        std_path = os.path.join(output_path, "Stereoscope_result_std_5seeds.csv")

        mean_df.to_csv(mean_path)
        std_df.to_csv(std_path)

        print(f"\nSaved 5-seed mean result to: {mean_path}")
        print(f"Saved 5-seed std result to: {std_path}")

    end_time = time.time()
    total_time = end_time - start_time
    print(f"stereoscope Total time taken: {total_time:.2f} seconds")


if __name__ == "__main__":
    # main(1, 2, "cell_type")
    # main(2, 3, "cell_types")
    main(3, 4, "celltype_new")
    # main(4, 5, "label")
