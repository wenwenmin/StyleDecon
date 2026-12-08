import os
import time
import random

import numpy as np
import pandas as pd
import scanpy as sc
import torch
import tangram as tg
import novosparc as nc
from scipy.spatial.distance import cdist


SEED_LIST = [42, 2021, 3407, 1234, 5678]

# Keep current uploaded settings by default.
# PARAM_MODE = "current_uploaded"
PARAM_MODE = "official_reconstruct_default"

# If False, repeated runs are usually deterministic.
# If True, gromov_wasserstein_adjusted_norm uses random initialization when supported.
RANDOM_INI = True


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


def get_params(param_mode: str):
    """
    current_uploaded:
        exactly matches uploaded code core settings:
        alpha_linear=0.5, epsilon=5e-3, top HVG=2000, neighbors=5/5.

    official_reconstruct_default:
        closer to the official Tissue.reconstruct default epsilon:
        epsilon=5e-4, neighbors=5/5.
        alpha_linear is still dataset-dependent and must be specified by user;
        here we keep 0.5 because your code uses marker atlas information.
    """
    if param_mode == "current_uploaded":
        return {
            "alpha_linear": 0.5,
            "epsilon": 5e-3,
            "n_hvg": 2000,
            "num_neighbors_source": 5,
            "num_neighbors_target": 5,
        }

    if param_mode == "official_reconstruct_default":
        return {
            "alpha_linear": 0.5,
            "epsilon": 5e-4,
            "n_hvg": 2000,
            "num_neighbors_source": 5,
            "num_neighbors_target": 5,
        }

    raise ValueError("PARAM_MODE must be 'current_uploaded' or 'official_reconstruct_default'.")


def prepare_novosparc_inputs(ad_sc, ad_sp, x, y, params):
    gene_names = np.array(ad_sc.var.index.values)
    dge = ad_sc.to_df().values
    num_cells = dge.shape[0]

    # Uploaded code: select top 2000 by variance/mean score.
    hvg_score = np.divide(np.var(dge, axis=0), np.mean(dge, axis=0) + 0.0001)
    hvg = np.argsort(hvg_score)
    n_hvg = min(params["n_hvg"], dge.shape[1])
    dge_hvg = dge[:, hvg[-n_hvg:]]

    locations = ad_sp.obs[[x, y]].values
    num_locations = locations.shape[0]

    p_location, p_expression = nc.rc.create_space_distributions(num_locations, num_cells)

    cost_expression, cost_locations = nc.rc.setup_for_OT_reconstruction(
        dge_hvg,
        locations,
        num_neighbors_source=params["num_neighbors_source"],
        num_neighbors_target=params["num_neighbors_target"],
    )

    gene_is = ad_sp.var.index.tolist()
    gene_sc = ad_sc.var.index.tolist()
    insitu_genes = list(set(gene_is).intersection(gene_sc))

    markers_in_sc = np.array([], dtype="int")
    for marker in insitu_genes:
        marker_index = np.where(gene_names == marker)[0]
        if len(marker_index) > 0:
            markers_in_sc = np.append(markers_in_sc, marker_index[0])

    if len(markers_in_sc) == 0:
        raise ValueError("No overlapping marker genes were found between scRNA and ST data.")

    insitu_matrix = np.array(ad_sp.to_df()[insitu_genes])

    sc_marker = dge[:, markers_in_sc]
    st_marker = insitu_matrix

    sc_max = np.amax(sc_marker)
    st_max = np.amax(st_marker)

    if sc_max <= 0 or st_max <= 0:
        raise ValueError("Marker expression matrix has non-positive maximum; cannot normalize.")

    cost_marker_genes = cdist(sc_marker / sc_max, st_marker / st_max)

    return {
        "cost_marker_genes": cost_marker_genes,
        "cost_expression": cost_expression,
        "cost_locations": cost_locations,
        "p_expression": p_expression,
        "p_location": p_location,
        "dge_shape": dge.shape,
        "locations_shape": locations.shape,
        "n_insitu_genes": len(insitu_genes),
        "n_hvg_used": n_hvg,
    }


def run_one_seed(ad_sc, ad_sp, cell_key, x, y, output_dir, seed, params):
    print(f"\n----- novoSpaRc seed = {seed} -----")
    set_global_seed(seed)

    seed_output_dir = os.path.join(output_dir, f"seed_{seed}")
    os.makedirs(seed_output_dir, exist_ok=True)

    prepared = prepare_novosparc_inputs(ad_sc, ad_sp, x, y, params)

    print(
        f"dge_shape={prepared['dge_shape']}, "
        f"locations_shape={prepared['locations_shape']}, "
        f"n_hvg_used={prepared['n_hvg_used']}, "
        f"n_insitu_genes={prepared['n_insitu_genes']}"
    )

    # Try random_ini when available. Some novosparc versions support it,
    # while older versions may not. Fall back automatically.
    try:
        gw = nc.rc._GWadjusted.gromov_wasserstein_adjusted_norm(
            prepared["cost_marker_genes"],
            prepared["cost_expression"],
            prepared["cost_locations"],
            params["alpha_linear"],
            prepared["p_expression"],
            prepared["p_location"],
            "square_loss",
            epsilon=params["epsilon"],
            verbose=True,
            random_ini=RANDOM_INI,
        )
    except TypeError:
        print("[Warning] This novosparc version does not support random_ini in the low-level function. Falling back without random_ini.")
        gw = nc.rc._GWadjusted.gromov_wasserstein_adjusted_norm(
            prepared["cost_marker_genes"],
            prepared["cost_expression"],
            prepared["cost_locations"],
            params["alpha_linear"],
            prepared["p_expression"],
            prepared["p_location"],
            "square_loss",
            epsilon=params["epsilon"],
            verbose=True,
        )

    gamma = np.asarray(gw).copy()

    # Normalize each spatial spot column so cell weights sum to 1.
    col_sum = gamma.sum(axis=0, keepdims=True)
    col_sum[col_sum <= 0] = 1.0
    gamma = gamma / col_sum

    ad_map = sc.AnnData(gamma, obs=ad_sc.obs.copy(), var=ad_sp.obs.copy())
    tg.project_cell_annotations(ad_map, ad_sp, annotation=cell_key)

    result = ad_sp.obsm["tangram_ct_pred"].copy()

    result_path = os.path.join(seed_output_dir, f"novoSpaRc_decon_seed_{seed}.csv")
    gamma_path = os.path.join(seed_output_dir, f"novoSpaRc_gamma_seed_{seed}.csv")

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

    mean_path = os.path.join(output_dir, "novoSpaRc_decon_mean_5seeds.csv")
    std_path = os.path.join(output_dir, "novoSpaRc_decon_std_5seeds.csv")

    mean_df.to_csv(mean_path)
    std_df.to_csv(std_path)

    print(f"\nSaved 5-seed mean result to: {mean_path}")
    print(f"Saved 5-seed std result to: {std_path}")


def main(a, b, cell_key, x, y):
    params = get_params(PARAM_MODE)

    for i in range(a, b):
        print(f"\n{'=' * 40}")
        print(f"Running novoSpaRc for Real_dataset{i}")
        print(f"PARAM_MODE={PARAM_MODE}")
        print(f"RANDOM_INI={RANDOM_INI}")
        print(f"params={params}")
        print(f"Seeds={SEED_LIST}")
        print(f"{'=' * 40}")

        start_time = time.time()

        # Project-style paths.
        # sc_file = os.path.join("Datasets", "preproced_data", f"Real_dataset{i}", "Scdata_filter.h5ad")
        # st_file = os.path.join("Datasets", "preproced_data", f"Real_dataset{i}", "Real_STdata_filter.h5ad")
        # output_file_path = os.path.join("Baselines", "novoSpaRc", "Result", f"Real_dataset{i}")
        sc_file = f"/home/dgj/paper/MACD-main/MACD_github/Datasets/preproced_data/Real_dataset{i}/Scdata_filter.h5ad"
        st_file = f"/home/dgj/paper/MACD-main/MACD_github/Datasets/preproced_data/Real_dataset{i}/Real_STdata_filter.h5ad"
        output_file_path = f"/home/dgj/paper/MACD-main/MACD_github/Baseline/novoSpaRc/Result/Real_dataset{i}"
        os.makedirs(output_file_path, exist_ok=True)

        ad_sc = sc.read(sc_file)
        ad_sp = sc.read(st_file)

        all_seed_results = []
        for seed in SEED_LIST:
            # Fresh spatial object because tangram writes to ad_sp.obsm.
            ad_sp_seed = ad_sp.copy()
            result = run_one_seed(
                ad_sc=ad_sc,
                ad_sp=ad_sp_seed,
                cell_key=cell_key,
                x=x,
                y=y,
                output_dir=output_file_path,
                seed=seed,
                params=params,
            )
            all_seed_results.append(result)

        save_5seed_summary(all_seed_results, output_file_path)

        total_time = time.time() - start_time
        print(f"novoSpaRc Total time taken for Real_dataset{i}: {total_time:.2f} seconds")


if __name__ == "__main__":
    main(1, 2, "cell_type", "x", "y")
    main(2, 3, "cell_types", "array_row", "array_col")
    main(3, 4, "celltype_new", "spatial_x", "spatial_y")
    main(4, 5, "label", "x", "y")
