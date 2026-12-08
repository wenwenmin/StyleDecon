import os
import random
import shutil
import time

import numpy as np
import pandas as pd
import torch

from STdGCN.STdGCN import run_STdGCN


SEED_LIST = [42, 2021, 3407, 1234, 5678]

# Choose one:
# PARAM_MODE = "official_tutorial"
PARAM_MODE = "current_uploaded"


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_parameter_sets(param_mode: str):
    """Return STdGCN parameter dictionaries."""
    if param_mode == "official_tutorial":
        find_marker_genes_paras = {
            "preprocess": True,
            "normalize": True,
            "log": True,
            "highly_variable_genes": False,
            "highly_variable_gene_num": None,
            "regress_out": False,
            "PCA_components": 30,
            "marker_gene_method": "logreg",
            "top_gene_per_type": 100,
            "filter_wilcoxon_marker_genes": True,
            "pvals_adj_threshold": 0.10,
            "log_fold_change_threshold": 1,
            "min_within_group_fraction_threshold": None,
            "max_between_group_fraction_threshold": None,
        }

        pseudo_spot_simulation_paras = {
            "spot_num": 30000,
            "min_cell_num_in_spot": 8,
            "max_cell_num_in_spot": 12,
            "generation_method": "celltype",
            "max_cell_types_in_spot": 4,
        }

    elif param_mode == "current_uploaded":
        find_marker_genes_paras = {
            "preprocess": True,
            "normalize": False,
            "log": False,
            "highly_variable_genes": False,
            "highly_variable_gene_num": None,
            "regress_out": False,
            "PCA_components": 30,
            "marker_gene_method": "logreg",
            "top_gene_per_type": 100,
            "filter_wilcoxon_marker_genes": True,
            "pvals_adj_threshold": 0.10,
            "log_fold_change_threshold": 1,
            "min_within_group_fraction_threshold": None,
            "max_between_group_fraction_threshold": None,
        }

        pseudo_spot_simulation_paras = {
            "spot_num": 10000,
            "min_cell_num_in_spot": 8,
            "max_cell_num_in_spot": 12,
            "generation_method": "celltype",
            "max_cell_types_in_spot": 4,
        }

    else:
        raise ValueError("PARAM_MODE must be 'official_tutorial' or 'current_uploaded'.")

    data_normalization_paras = {
        "normalize": True,
        "log": True,
        "scale": False,
    }

    integration_for_adj_paras = {
        "batch_removal_method": None,
        "dim": 30,
        "dimensionality_reduction_method": "PCA",
        "scale": True,
    }

    inter_exp_adj_paras = {
        "find_neighbor_method": "MNN",
        "dist_method": "cosine",
        "corr_dist_neighbors": 20,
    }

    real_intra_exp_adj_paras = {
        "find_neighbor_method": "MNN",
        "dist_method": "cosine",
        "corr_dist_neighbors": 10,
        "PCA_dimensionality_reduction": False,
        "dim": 50,
    }

    pseudo_intra_exp_adj_paras = {
        "find_neighbor_method": "MNN",
        "dist_method": "cosine",
        "corr_dist_neighbors": 20,
        "PCA_dimensionality_reduction": False,
        "dim": 50,
    }

    spatial_adj_paras = {
        "link_method": "soft",
        "space_dist_threshold": 2,
    }

    integration_for_feature_paras = {
        "batch_removal_method": None,
        "dimensionality_reduction_method": None,
        "dim": 80,
        "scale": True,
    }

    GCN_paras = {
        "epoch_n": 3000,
        "dim": 80,
        "common_hid_layers_num": 1,
        "fcnn_hid_layers_num": 1,
        "dropout": 0,
        "learning_rate_SGD": 2e-1,
        "weight_decay_SGD": 3e-4,
        "momentum": 0.9,
        "dampening": 0,
        "nesterov": True,
        "early_stopping_patience": 20,
        "clip_grad_max_norm": 1,
        "print_loss_epoch_step": 20,
    }

    return (
        find_marker_genes_paras,
        pseudo_spot_simulation_paras,
        data_normalization_paras,
        integration_for_adj_paras,
        inter_exp_adj_paras,
        spatial_adj_paras,
        real_intra_exp_adj_paras,
        pseudo_intra_exp_adj_paras,
        integration_for_feature_paras,
        GCN_paras,
    )


def run_one_seed(dataset_id: int, seed: int, base_output: str, gcn_device: str = "GPU"):
    set_global_seed(seed)

    seed_output = os.path.join(base_output, f"seed_{seed}")
    os.makedirs(seed_output, exist_ok=True)

    paths = {
        "sc_path": os.path.join(base_output, "sc_data"),
        "ST_path": os.path.join(base_output, "ST_data"),
        "output_path": seed_output,
    }

    (
        find_marker_genes_paras,
        pseudo_spot_simulation_paras,
        data_normalization_paras,
        integration_for_adj_paras,
        inter_exp_adj_paras,
        spatial_adj_paras,
        real_intra_exp_adj_paras,
        pseudo_intra_exp_adj_paras,
        integration_for_feature_paras,
        GCN_paras,
    ) = get_parameter_sets(PARAM_MODE)

    print(f"\n----- STdGCN Real_dataset{dataset_id}, seed={seed} -----")
    print(f"PARAM_MODE={PARAM_MODE}")
    print(f"output_path={seed_output}")
    print(f"spot_num={pseudo_spot_simulation_paras['spot_num']}")

    results = run_STdGCN(
        paths,
        load_test_groundtruth=False,
        use_marker_genes=True,
        external_genes=False,
        find_marker_genes_paras=find_marker_genes_paras,
        generate_new_pseudo_spots=True,
        pseudo_spot_simulation_paras=pseudo_spot_simulation_paras,
        data_normalization_paras=data_normalization_paras,
        integration_for_adj_paras=integration_for_adj_paras,
        inter_exp_adj_paras=inter_exp_adj_paras,
        spatial_adj_paras=spatial_adj_paras,
        real_intra_exp_adj_paras=real_intra_exp_adj_paras,
        pseudo_intra_exp_adj_paras=pseudo_intra_exp_adj_paras,
        integration_for_feature_paras=integration_for_feature_paras,
        GCN_paras=GCN_paras,
        fraction_pie_plot=False,
        cell_type_distribution_plot=False,
        n_jobs=-1,
        GCN_device=gcn_device,
    )

    results_h5ad = os.path.join(seed_output, "results.h5ad")
    results.write_h5ad(results_h5ad)

    pred_path = os.path.join(seed_output, "predict_result.csv")
    renamed_pred_path = os.path.join(seed_output, f"STdGCN_result_seed_{seed}.csv")

    if not os.path.exists(pred_path):
        raise FileNotFoundError(f"STdGCN did not generate predict_result.csv: {pred_path}")

    shutil.copy(pred_path, renamed_pred_path)
    print(f"Saved seed result to: {renamed_pred_path}")

    pred_df = pd.read_csv(renamed_pred_path, index_col=0)
    pred_df = pred_df.apply(pd.to_numeric, errors="coerce").fillna(0.0)

    return pred_df


def save_5seed_summary(all_seed_results, base_output: str):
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

    mean_path = os.path.join(base_output, "STdGCN_result_mean_5seeds.csv")
    std_path = os.path.join(base_output, "STdGCN_result_std_5seeds.csv")

    mean_df.to_csv(mean_path)
    std_df.to_csv(std_path)

    print(f"\nSaved 5-seed mean result to: {mean_path}")
    print(f"Saved 5-seed std result to: {std_path}")


def main(a: int, b: int, gcn_device: str = "GPU"):
    start_time = time.time()

    for dataset_id in range(a, b):
        base_output = f"/home/dgj/paper/MACD-main/MACD_github/Baseline/STdGCN/Result/Real_dataset{dataset_id}"
        os.makedirs(base_output, exist_ok=True)

        print(f"\n{'=' * 40}")
        print(f"Running STdGCN for Real_dataset{dataset_id}")
        print(f"Base output: {base_output}")
        print(f"Seeds: {SEED_LIST}")
        print(f"{'=' * 40}")

        all_seed_results = []
        for seed in SEED_LIST:
            pred_df = run_one_seed(
                dataset_id=dataset_id,
                seed=seed,
                base_output=base_output,
                gcn_device=gcn_device,
            )
            all_seed_results.append(pred_df)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        save_5seed_summary(all_seed_results, base_output)

    total_time = time.time() - start_time
    print(f"STdGCN total time taken: {total_time:.2f} seconds")


if __name__ == "__main__":
    main(1, 2, gcn_device="GPU")
    main(2, 3, gcn_device="GPU")
    main(3, 4, gcn_device="GPU")
    main(4, 5, gcn_device="GPU")
