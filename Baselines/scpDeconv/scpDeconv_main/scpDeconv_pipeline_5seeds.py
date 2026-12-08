import copy
import os
import random
import time
from collections import Counter

import anndata
import numpy as np
import pandas as pd
import torch

from model.DANN_model import DANN


SEED_LIST = [42, 2021, 3407, 1234, 5678]

def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def to_dataframe(adata, keep_index=True):
    if hasattr(adata.X, "toarray"):
        x = adata.X.toarray()
    else:
        x = adata.X

    index = adata.obs_names if keep_index else None
    return pd.DataFrame(data=x, columns=adata.var_names, index=index)


def load_sm_label(sm_labelad, real_sc_adata, cell_key):
    raw = sm_labelad.obsm["label"]

    if isinstance(raw, pd.DataFrame):
        sm_label = raw.copy()
    else:
        if "celltype_names" in sm_labelad.uns:
            celltype_names = list(sm_labelad.uns["celltype_names"])
        else:
            print(
                "[Warning] sm_labelad.uns['celltype_names'] not found. "
                "Falling back to real_sc_adata.obs[cell_key].value_counts().index."
            )
            celltype_names = list(real_sc_adata.obs[cell_key].value_counts().index)

        sm_label = pd.DataFrame(raw, columns=celltype_names, index=sm_labelad.obs_names)

    sm_label = sm_label.astype(np.float32)
    sm_label = sm_label.div(sm_label.sum(axis=1) + 1e-8, axis=0)
    return sm_label


def main(a, b, cell_key):
    start_time = time.time()

    for i in range(a, b):
        print(f"\n{'=' * 40}")
        print(f"Running scpDeconv DANN for sim_dataset{i}")
        print(f"Seeds: {SEED_LIST}")
        print(f"{'=' * 40}")

        # Project-style paths. If your project uses dataset{i} instead of Real_dataset{i}, edit here.
        # sc_file = os.path.join("Datasets", "preproced_data", f"Real_dataset{i}", "Scdata_filter.h5ad")
        # sm_labelfile = os.path.join("Datasets", "preproced_data", f"Real_dataset{i}", "Sm_STdata_filter.h5ad")
        # st_datafile = os.path.join("Datasets", "preproced_data", f"Real_dataset{i}", "Real_STdata_filter.h5ad")

        sc_file = f"/home/dgj/paper/MACD-main/MACD_github/Datasets/preproced_data/dataset{i}/Scdata_filter.h5ad"
        sm_labelfile = f"/home/dgj/paper/MACD-main/MACD_github/Datasets/preproced_data/dataset{i}/Sm_STdata_filter.h5ad"
        st_datafile = f"/home/dgj/paper/MACD-main/MACD_github/Datasets/preproced_data/dataset{i}/Real_STdata_filter.h5ad"
        st_adata1 = anndata.read_h5ad(st_datafile)
        real_sc_adata1 = anndata.read_h5ad(sc_file)
        sm_labelad1 = anndata.read_h5ad(sm_labelfile)

        # output_root = os.path.join("Baselines", "scpDeconv", "Result", f"Real_dataset{i}")
        output_root = f"/home/dgj/paper/MACD-main/MACD_github/Baseline/scpDeconv/Result/sim_dataset{i}"
        os.makedirs(output_root, exist_ok=True)

        all_seed_predictions = []

        for seed in SEED_LIST:
            print(f"\n----- scpDeconv DANN seed = {seed} -----")

            set_global_seed(seed)

            seed_outdir = os.path.join(output_root, f"seed_{seed}")
            os.makedirs(seed_outdir, exist_ok=True)

            st_adata = copy.deepcopy(st_adata1)
            real_sc_adata = copy.deepcopy(real_sc_adata1)
            sm_labelad = copy.deepcopy(sm_labelad1)

            sm_data = to_dataframe(sm_labelad, keep_index=True)
            st_data = to_dataframe(st_adata, keep_index=True)
            sm_label = load_sm_label(sm_labelad, real_sc_adata, cell_key)

            # Safety check: gene order must match.
            if list(sm_data.columns) != list(st_data.columns):
                raise ValueError("Simulated source genes and real ST genes are not in the same order.")

            celltypenum = sm_label.shape[1]
            print(f"sm_data={sm_data.shape}, sm_label={sm_label.shape}, st_data={st_data.shape}")
            print(f"cell types: {list(sm_label.columns)}")

            # The DANN constructor hard-codes seed=2021 internally, so reset seed again after initialization.
            model_da = DANN(celltype_num=celltypenum, outdirfile=seed_outdir)
            model_da.seed = seed
            model_da.labels = list(sm_label.columns)
            set_global_seed(seed)

            print("------Start Running Stage 3 : Training DANN model------")
            model_da.train(st_data=st_data, sm_data=sm_data, sm_label=sm_label)
            print("Stage 3 : DANN model training finished!")

            print("------Start Running Stage 4 : Inference for target data------")
            final_preds_target = model_da.prediction()
            final_preds_target.columns = sm_label.columns.tolist()
            final_preds_target.index = st_data.index
            final_preds_target.index.name = "SpotID"

            seed_pred_path = os.path.join(seed_outdir, f"scpDeconv_final_preds_seed_{seed}.csv")
            final_preds_target.to_csv(seed_pred_path)
            print(f"Saved seed prediction to: {seed_pred_path}")

            all_seed_predictions.append(final_preds_target)

            del model_da
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Save mean and std across five seeds.
        pred_stack = np.stack([df.values for df in all_seed_predictions], axis=0)

        mean_df = pd.DataFrame(
            pred_stack.mean(axis=0),
            index=all_seed_predictions[0].index,
            columns=all_seed_predictions[0].columns,
        )
        std_df = pd.DataFrame(
            pred_stack.std(axis=0),
            index=all_seed_predictions[0].index,
            columns=all_seed_predictions[0].columns,
        )

        mean_path = os.path.join(output_root, "scpDeconv_final_preds_mean_5seeds.csv")
        std_path = os.path.join(output_root, "scpDeconv_final_preds_std_5seeds.csv")

        mean_df.to_csv(mean_path)
        std_df.to_csv(std_path)

        print(f"\nSaved 5-seed mean prediction to: {mean_path}")
        print(f"Saved 5-seed std prediction to: {std_path}")

    total_time = time.time() - start_time
    print(f"scpDeconv Total time taken: {total_time:.2f} seconds")


if __name__ == "__main__":
    for i in range(1, 33):
        if i == 16:
            main(i, i+1, "cell_ontology_class")
        else:
            main(i, i+1, "celltype_final")
