import os
import time
import copy
import random
from collections import Counter

import numpy as np
import pandas as pd
import anndata
import anndata as ad

try:
    import torch
except ImportError:
    torch = None

from SpaDAMA_model import SpaDAMA
from data_prepare import *



SEED_LIST = [42, 2021, 3407, 1234, 5678]
# SEED_LIST = [42]



def get_celltype_names(sm_label, sm_labelad, real_sc_adata, cell_key):
    """
    Get cell-type names for prediction columns.
    """
    if isinstance(sm_label, pd.DataFrame):
        return list(sm_label.columns)

    if "celltype_names" in sm_labelad.uns:
        return list(sm_labelad.uns["celltype_names"])

    return list(real_sc_adata.obs[cell_key].value_counts().index)


def main(a, b, cell_key):
    total_start_time = time.time()

    for i in range(a, b):
        dataset_start_time = time.time()

        print("\n" + "=" * 80)
        print(f"Running SpaDAMA 5 seeds on Real_dataset{i}")
        print("=" * 80)

        st_file = os.path.join(
            "/home/dgj/paper/MACD-main/MACD_github/Datasets/Real_datasets",
            f"dataset{i}",
            "Spatial.h5ad",
        )

        sc_file = os.path.join(
            "/home/dgj/paper/MACD-main/MACD_github/Datasets/Real_datasets",
            f"dataset{i}",
            "scRNA.h5ad",
        )

        outfile = os.path.join(
            "/home/dgj/paper/MACD-main/MACD_github/Baseline/SpaDAMA/Result",
            f"Real_dataset{i}",
        )

        datafile = outfile

        os.makedirs(outfile, exist_ok=True)
        os.makedirs(datafile, exist_ok=True)


        print("Loading original data...")
        st_data1 = ad.read_h5ad(st_file)
        sc_data1 = ad.read_h5ad(sc_file)

        sc_data = copy.deepcopy(sc_data1)
        st_data = copy.deepcopy(st_data1)

        print("Preparing SpaDAMA input data...")

        data_prepare(
            sc_ad=sc_data,
            st_ad=st_data,
            celltype_key=cell_key,
            h5ad_file_path=outfile,
            data_file_path=datafile,
            n_layers=2,
            n_latent=2048,
        )

        sc_adata = anndata.read_h5ad(os.path.join(datafile, "sm_scvi_ad.h5ad"))
        st_adata = anndata.read_h5ad(os.path.join(datafile, "st_scvi_ad.h5ad"))
        real_sc_adata = anndata.read_h5ad(os.path.join(datafile, "Scdata_filter.h5ad"))
        sm_labelad = anndata.read_h5ad(os.path.join(datafile, "Sm_STdata_filter.h5ad"))

        sm_data = pd.DataFrame(
            data=sc_adata.X,
            columns=sc_adata.var_names,
            index=sc_adata.obs_names,
        )

        st_data = pd.DataFrame(
            data=st_adata.X,
            columns=st_adata.var_names,
            index=st_adata.obs_names,
        )

        sm_label = sm_labelad.obsm["label"]

        if isinstance(sm_label, pd.DataFrame):
            sm_label_df = sm_label.copy()
        else:
            celltype_names = get_celltype_names(sm_label, sm_labelad, real_sc_adata, cell_key)
            sm_label_df = pd.DataFrame(
                sm_label,
                columns=celltype_names,
                index=sm_labelad.obs_names,
            )

        celltype_names = list(sm_label_df.columns)

        count_ct_dict = Counter(list(real_sc_adata.obs[cell_key]))
        celltypenum = len(count_ct_dict)

        print(f"sm_data shape: {sm_data.shape}")
        print(f"st_data shape: {st_data.shape}")
        print(f"sm_label shape: {sm_label_df.shape}")
        print(f"cell type number: {celltypenum}")
        print(f"cell types: {celltype_names}")


        all_seed_preds = []
        runtime_records = []

        for seed in SEED_LIST:
            print("\n" + "-" * 80)
            print(f"Start SpaDAMA training: Real_dataset{i}, seed={seed}")
            print("-" * 80)


            seed_start_time = time.time()

            seed_outdir = os.path.join(outfile, f"seed_{seed}")
            os.makedirs(seed_outdir, exist_ok=True)

            model_da = SpaDAMA(
                celltypenum,
                outdirfile=seed_outdir,
                used_features=list(sm_data.columns),
                num_epochs=200,
                seed=seed,
            )

            model_da.double_train(
                sm_data=sm_data,
                st_data=st_data,
                sm_label=sm_label_df,
                mask_retio=0.3,
            )

            final_preds_target = model_da.prediction()

            final_preds_target = pd.DataFrame(final_preds_target)
            final_preds_target.columns = celltype_names

            if len(final_preds_target) == len(st_data.index):
                final_preds_target.index = st_data.index
                final_preds_target.index.name = "SpotID"

            seed_pred_path = os.path.join(seed_outdir, f"final_pro_seed_{seed}.csv")
            final_preds_target.to_csv(seed_pred_path, index=True)

            all_seed_preds.append(final_preds_target.copy())

            seed_time = time.time() - seed_start_time

            runtime_records.append({
                "Dataset": i,
                "Seed": seed,
                "Prediction": seed_pred_path,
                "Runtime_seconds": seed_time,
            })

            print(f"Saved seed prediction to: {seed_pred_path}")
            print(f"Seed {seed} runtime: {seed_time:.2f} seconds")

            del model_da


        pred_stack = np.stack([df.values for df in all_seed_preds], axis=0)

        mean_df = pd.DataFrame(
            pred_stack.mean(axis=0),
            index=all_seed_preds[0].index,
            columns=all_seed_preds[0].columns,
        )

        std_df = pd.DataFrame(
            pred_stack.std(axis=0),
            index=all_seed_preds[0].index,
            columns=all_seed_preds[0].columns,
        )

        mean_path = os.path.join(outfile, "final_pro_mean_5seeds.csv")
        std_path = os.path.join(outfile, "final_pro_std_5seeds.csv")

        mean_df.to_csv(mean_path, index=True)
        std_df.to_csv(std_path, index=True)

        # 为兼容旧代码，也额外保存一个 final_pro.csv，代表 5 seeds 平均结果
        mean_df.to_csv(os.path.join(outfile, "final_pro.csv"), index=True)

        runtime_df = pd.DataFrame(runtime_records)
        runtime_path = os.path.join(outfile, "runtime_5seeds.csv")
        runtime_df.to_csv(runtime_path, index=False)

        dataset_time = time.time() - dataset_start_time

        print("\n" + "=" * 80)
        print(f"Finished Real_dataset{i}")
        print(f"Saved 5-seed mean prediction to: {mean_path}")
        print(f"Saved 5-seed std prediction to: {std_path}")
        print(f"Saved compatible mean prediction to: {os.path.join(outfile, 'final_pro.csv')}")
        print(f"Saved runtime summary to: {runtime_path}")
        print(f"Dataset runtime: {dataset_time:.2f} seconds")
        print("=" * 80)

    total_time = time.time() - total_start_time
    print(f"\nSpaDAMA total time taken: {total_time:.2f} seconds")


if __name__ == "__main__":
    # for i in range(19, 33):
    #     if i == 16:
    #         main(i, i+1, "cell_ontology_class")
    #     else:
    #         main(i, i+1, "celltype_final")
    main(3, 4, "celltype_new")