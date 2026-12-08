"""https://github.com/QuKunLab/SpatialBenchmarking/blob/main/Codes/Deconvolution/Tangram_pipeline.py#L9"""

import copy
import os
import random
import time

import tangram as tg
import anndata as ad
import anndata
import pandas as pd
import scanpy as sc
import numpy as np
import torch


def set_global_seed(seed):
    """
    Set random seed for Tangram repeated training.
    Tangram internally uses PyTorch, so torch seed is important.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def normalize_density(celltype_density):
    """
    Normalize each spatial spot so that predicted cell-type proportions sum to 1.
    """
    row_sum = celltype_density.sum(axis=1)
    row_sum = row_sum.replace(0, np.nan)
    norm_density = celltype_density.div(row_sum, axis=0)
    norm_density = norm_density.fillna(0)
    return norm_density


def main(a, b, cell_key):
    start_time = time.time()

    seed_list = [42, 2021, 3407, 1234, 5678]
    # seed_list = [42]

    for i in range(a, b):
        print(f"\n{'=' * 40}")
        print(f"Running Tangram for sim_dataset{i}")
        print(f"{'=' * 40}")

        sc_file = f"/home/dgj/paper/MACD-main/MACD_github/Datasets/preproced_data/dataset{i}/Scdata_filter.h5ad"
        st_file = f"/home/dgj/paper/MACD-main/MACD_github/Datasets/preproced_data/dataset{i}/Real_STdata_filter.h5ad"
        output_file_path = f"/home/dgj/paper/MACD-main/MACD_github/Baseline/Tangram/Result/sim_dataset{i}"

        os.makedirs(output_file_path, exist_ok=True)

        celltype_key = cell_key

        ad_sc1 = sc.read_h5ad(sc_file)
        ad_sp1 = sc.read_h5ad(st_file)

        # -----------------------------
        # Step 1. Prepare data once
        # -----------------------------
        ad_sc_base = copy.deepcopy(ad_sc1)
        ad_sp_base = copy.deepcopy(ad_sp1)

        # Keep this consistent across all seeds.
        sc.pp.normalize_total(ad_sc_base)

        celltype_counts = ad_sc_base.obs[celltype_key].value_counts()
        celltype_drop = celltype_counts.index[celltype_counts < 2]
        print(f"Drop celltype {list(celltype_drop)} contain less than 2 samples")

        ad_sc_base = ad_sc_base[~ad_sc_base.obs[celltype_key].isin(celltype_drop), :].copy()

        # Marker gene selection is performed once and reused for all seeds.
        sc.tl.rank_genes_groups(ad_sc_base, groupby=celltype_key, use_raw=False)
        markers_df = pd.DataFrame(ad_sc_base.uns["rank_genes_groups"]["names"]).iloc[0:200, :]
        genes_sc = np.unique(markers_df.melt().value.values)
        genes_st = ad_sp_base.var_names.values
        genes = list(set(genes_sc).intersection(set(genes_st)))

        print(f"Used marker genes: {len(genes)}")

        all_seed_results = []

        # -----------------------------
        # Step 2. Repeat Tangram with 5 seeds
        # -----------------------------
        for seed in seed_list:
            print(f"\nRunning Tangram with seed = {seed}")

            set_global_seed(seed)

            seed_output_dir = os.path.join(output_file_path, f"seed_{seed}")
            os.makedirs(seed_output_dir, exist_ok=True)

            # Important: use fresh copies for every seed.
            ad_sc = copy.deepcopy(ad_sc_base)
            ad_sp = copy.deepcopy(ad_sp_base)

            tg.pp_adatas(ad_sc, ad_sp, genes=genes)

            ad_map = tg.map_cells_to_space(
                ad_sc,
                ad_sp,
                mode="clusters",
                cluster_label=celltype_key,
            )

            tg.project_cell_annotations(
                ad_map,
                ad_sp,
                annotation=celltype_key,
            )

            celltype_density = ad_sp.obsm["tangram_ct_pred"]
            celltype_density = normalize_density(celltype_density)

            seed_result_path = os.path.join(seed_output_dir, f"Tangram_result_seed_{seed}.csv")
            celltype_density.to_csv(seed_result_path)

            print(f"Saved seed result to: {seed_result_path}")

            all_seed_results.append(celltype_density)

        # -----------------------------
        # Step 3. Save mean and std across seeds
        # -----------------------------
        pred_stack = np.stack([df.values for df in all_seed_results], axis=0)

        mean_values = pred_stack.mean(axis=0)
        std_values = pred_stack.std(axis=0)

        mean_df = pd.DataFrame(
            mean_values,
            index=all_seed_results[0].index,
            columns=all_seed_results[0].columns,
        )

        std_df = pd.DataFrame(
            std_values,
            index=all_seed_results[0].index,
            columns=all_seed_results[0].columns,
        )

        mean_path = os.path.join(output_file_path, "Tangram_result_mean_5seeds.csv")
        std_path = os.path.join(output_file_path, "Tangram_result_std_5seeds.csv")

        mean_df.to_csv(mean_path)
        std_df.to_csv(std_path)

        print(f"\nSaved 5-seed mean result to: {mean_path}")
        print(f"Saved 5-seed std result to: {std_path}")

    end_time = time.time()
    total_time = end_time - start_time
    print(f"Tangram Total time taken: {total_time:.2f} seconds")

if __name__ == '__main__':
    for i in range(1, 33):
        if i == 16:
            main(i, i+1, "cell_ontology_class")
        else:
            main(i, i+1, "celltype_final")