import os
import time
import random

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from scipy import stats
from scipy.spatial import distance_matrix
import tangram as tg

from spaotsc import SpaOTsc


SEED_LIST = [42, 2021, 3407, 1234, 5678]

# Choose one:
# PARAM_MODE = "current_uploaded"
# PARAM_MODE = "spaotsc_default"
PARAM_MODE = "spatialbenchmarking"
# PARAM_MODE = "cytospace_benchmark"


def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def get_transport_params(param_mode: str):
    if param_mode == "current_uploaded":
        return dict(alpha=0.0, rho=1.0, epsilon=1.0, scaling=False)
    if param_mode == "spaotsc_default":
        return dict(alpha=0.1, rho=100.0, epsilon=1.0, scaling=False)
    if param_mode == "spatialbenchmarking":
        return dict(alpha=0.0, rho=1.0, epsilon=0.1, scaling=False)
    if param_mode == "cytospace_benchmark":
        return dict(alpha=0.1, rho=100.0, epsilon=1.0, scaling=False)
    raise ValueError(
        "PARAM_MODE must be one of: current_uploaded, spaotsc_default, "
        "spatialbenchmarking, cytospace_benchmark"
    )


def compute_cost_and_correlation(df_sc: pd.DataFrame, df_is: pd.DataFrame):
    """
    Match uploaded code:
        gene overlap
        astype float16
        stats.spearmanr(a, b, axis=1)
        mcc = rho[-len(df_sc):, 0:len(df_is)]
        C = exp(1 - mcc)
    """
    gene_is = df_is.columns.tolist()
    gene_sc = df_sc.columns.tolist()
    gene_overlap = list(set(gene_is).intersection(gene_sc))

    a = df_is[gene_overlap].astype(np.float16)
    b = df_sc[gene_overlap].astype(np.float16)

    print(f"Overlap matrix shapes: ST={a.shape}, SC={b.shape}")

    rho, pval = stats.spearmanr(a, b, axis=1)
    rho[np.isnan(rho)] = 0

    mcc = rho[-len(df_sc):, 0:len(df_is)]
    C = np.exp(1 - mcc)
    return C, mcc


def run_one_seed(ad_sc, ad_sp, celltype_key, x, y, output_dir, seed, transport_params):
    print(f"\n----- SpaOTsc seed = {seed} -----")
    set_global_seed(seed)

    seed_output_dir = os.path.join(output_dir, f"seed_{seed}")
    os.makedirs(seed_output_dir, exist_ok=True)

    df_sc = ad_sc.to_df()
    df_is = ad_sp.to_df()

    pts = ad_sp.obs[[x, y]].values
    is_dmat = distance_matrix(pts, pts)

    C, mcc = compute_cost_and_correlation(df_sc, df_is)

    issc = SpaOTsc.spatial_sc(
        sc_data=df_sc,
        is_data=df_is,
        is_dmat=is_dmat,
    )

    issc.transport_plan(
        C ** 2,
        cor_matrix=mcc,
        alpha=transport_params["alpha"],
        rho=transport_params["rho"],
        epsilon=transport_params["epsilon"],
        scaling=transport_params["scaling"],
    )

    gamma = issc.gamma_mapping.copy()

    # Normalize each spatial spot column so cell weights sum to 1.
    for j in range(gamma.shape[1]):
        col_sum = np.sum(gamma[:, j])
        if col_sum > 0:
            gamma[:, j] = gamma[:, j] / col_sum

    ad_map = sc.AnnData(gamma, obs=ad_sc.obs.copy(), var=ad_sp.obs.copy())
    tg.project_cell_annotations(ad_map, ad_sp, annotation=celltype_key)

    result = ad_sp.obsm["tangram_ct_pred"].copy()

    result_path = os.path.join(seed_output_dir, f"SpaOTsc_decon_seed_{seed}.csv")
    gamma_path = os.path.join(seed_output_dir, f"SpaOTsc_gamma_seed_{seed}.csv")

    result.to_csv(result_path)
    pd.DataFrame(gamma, index=ad_sc.obs_names, columns=ad_sp.obs_names).to_csv(gamma_path)

    print(f"Saved seed result to: {result_path}")
    print(f"Saved gamma mapping to: {gamma_path}")

    return result


def save_5seed_summary(all_seed_results, output_dir):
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

    mean_path = os.path.join(output_dir, "SpaOTsc_decon_mean_5seeds.csv")
    std_path = os.path.join(output_dir, "SpaOTsc_decon_std_5seeds.csv")

    mean_df.to_csv(mean_path)
    std_df.to_csv(std_path)

    print(f"\nSaved 5-seed mean result to: {mean_path}")
    print(f"Saved 5-seed std result to: {std_path}")


def main(a, b, cell_key, x, y):
    transport_params = get_transport_params(PARAM_MODE)

    for i in range(a, b):
        print(f"\n{'=' * 40}")
        print(f"Running SpaOTsc for sim_dataset{i}")
        print(f"PARAM_MODE={PARAM_MODE}")
        print(f"Transport parameters={transport_params}")
        print(f"Seeds={SEED_LIST}")
        print(f"{'=' * 40}")

        start_time = time.time()

        # Current project path style.
        # sc_file = os.path.join("Datasets", "preproced_data", f"Real_dataset{i}", "Scdata_filter.h5ad")
        # st_file = os.path.join("Datasets", "preproced_data", f"Real_dataset{i}", "Real_STdata_filter.h5ad")
        # output_dir = os.path.join("Baselines", "SpaOTsc-master", "Result", f"Real_dataset{i}")
        sc_file = f"/home/dgj/paper/MACD-main/MACD_github/Datasets/preproced_data/dataset{i}/Scdata_filter.h5ad"
        st_file = f"/home/dgj/paper/MACD-main/MACD_github/Datasets/preproced_data/dataset{i}/Real_STdata_filter.h5ad"
        output_dir = f"/home/dgj/paper/MACD-main/MACD_github/Baseline/SpaOTsc-master/Result/sim_dataset{i}"
        os.makedirs(output_dir, exist_ok=True)

        ad_sc = sc.read(sc_file)
        ad_sp = sc.read(st_file)

        all_seed_results = []
        for seed in SEED_LIST:
            # Use a fresh copy of spatial AnnData because tangram writes to ad_sp.obsm.
            ad_sp_seed = ad_sp.copy()
            result = run_one_seed(
                ad_sc=ad_sc,
                ad_sp=ad_sp_seed,
                celltype_key=cell_key,
                x=x,
                y=y,
                output_dir=output_dir,
                seed=seed,
                transport_params=transport_params,
            )
            all_seed_results.append(result)

        save_5seed_summary(all_seed_results, output_dir)

        total_time = time.time() - start_time
        print(f"SpaOTsc Total time taken for sim_dataset{i}: {total_time:.2f} seconds")


if __name__ == "__main__":
    for i in range(1, 33):
        if i == 16:
            main(i, i+1, "cell_ontology_class")
        else:
            main(i, i+1, "celltype_final")
