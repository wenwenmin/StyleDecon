import copy
import os
import random
import time

import anndata as ad
import numpy as np
import pandas as pd
import torch
import scvi

from model import init_model
# import model

SEED_LIST = [42, 2021, 3407, 1234, 5678]
# SEED_LIST = [42]

# Choose one:
# "current" keeps your uploaded baseline settings.
# "author_doc" uses settings closer to official SPACEL/Spoint documentation/tutorial, with sm_size fixed to 10000.
PARAM_MODE = "current"

if PARAM_MODE == "current":
    N_TOP_MARKERS = 100
    N_TOP_HVG = 2500
    MAX_STEPS = 100          # local model_train default in uploaded code
    BATCH_SIZE = 1024
    SM_LR = 0.01
    ST_LR = 0.01
    SM_SIZE = 10000           # local init_model default in uploaded code
elif PARAM_MODE == "author_doc":
    N_TOP_MARKERS = 200
    N_TOP_HVG = None
    MAX_STEPS = 5000
    BATCH_SIZE = 1024
    SM_LR = None              # use model default
    ST_LR = None              # use model default
    SM_SIZE = 10000           # fixed to match our model simulated pseudo-spot number
else:
    raise ValueError("PARAM_MODE must be 'current' or 'author_doc'.")


def set_global_seed(seed: int):
    """Set seed for Python, NumPy, PyTorch, CUDA and scvi-tools."""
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


def main(a, b, cell_key):
    start_time = time.time()

    for i in range(a, b):
        print(f"\n{'=' * 40}")
        print(f"Running Spoint for Real_dataset{i}")
        print(f"PARAM_MODE={PARAM_MODE}")
        print(f"Seeds={SEED_LIST}")
        print(f"{'=' * 40}")

        # Current project-style paths.
        # sc_file = os.path.join("Datasets", "preproced_data", f"Real_dataset{i}", "Scdata_filter.h5ad")
        # st_file = os.path.join("Datasets", "preproced_data", f"Real_dataset{i}", "Real_STdata_filter.h5ad")

        # If you need the original uploaded script's path style, replace the two lines above with:
        # sc_file = os.path.join("Datasets", "Real_datasets", f"dataset{i}", "scRNA.h5ad")
        # st_file = os.path.join("Datasets", "Real_datasets", f"dataset{i}", "Spatial.h5ad")

        # output_path = os.path.join("Baseline", "Spoint", "Result", f"Real_dataset{i}")
        sc_file = f"/home/dgj/paper/MACD-main/MACD_github/Datasets/preproced_data/Real_dataset{i}/Scdata_filter.h5ad"
        st_file = f"/home/dgj/paper/MACD-main/MACD_github/Datasets/preproced_data/Real_dataset{i}/Real_STdata_filter.h5ad"
        output_path = f"/home/dgj/paper/MACD-main/MACD_github/Baseline/Spoint/Result/Real_dataset{i}"
        os.makedirs(output_path, exist_ok=True)

        st_ad1 = ad.read_h5ad(st_file)
        sc_data1 = ad.read_h5ad(sc_file)

        all_seed_preds = []

        for seed in SEED_LIST:
            print(f"\n----- Spoint seed = {seed} -----")
            set_global_seed(seed)

            seed_output_path = os.path.join(output_path, f"seed_{seed}")
            os.makedirs(seed_output_path, exist_ok=True)

            # Fresh copies per seed to prevent state contamination.
            st_ad = copy.deepcopy(st_ad1)
            sc_data = copy.deepcopy(sc_data1)

            model = init_model(
                sc_ad=sc_data,
                st_ad=st_ad,
                celltype_key=cell_key,
                n_top_markers=N_TOP_MARKERS,
                n_top_hvg=N_TOP_HVG,
                sm_size=SM_SIZE,
                seed=seed,
            )

            train_kwargs = dict(
                max_steps=MAX_STEPS,
                batch_size=BATCH_SIZE,
                save_mode="best",
                save_path=seed_output_path,
                prefix=f"seed_{seed}",
            )

            # In current benchmark mode, keep the uploaded code's explicit lr=0.01.
            # In author_doc mode, leave lr as package/model defaults.
            if SM_LR is not None:
                train_kwargs["sm_lr"] = SM_LR
            if ST_LR is not None:
                train_kwargs["st_lr"] = ST_LR

            model.model_train(**train_kwargs)

            pre = model.deconv_spatial()
            result_path = os.path.join(seed_output_path, f"Spoint_result_seed_{seed}.csv")
            pre.to_csv(result_path)
            print(f"Saved seed result to: {result_path}")

            try:
                model.history.to_csv(os.path.join(seed_output_path, f"Spoint_history_seed_{seed}.csv"), index=False)
            except Exception:
                pass

            all_seed_preds.append(pre)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Save mean/std across seeds.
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

        mean_path = os.path.join(output_path, "Spoint_result_mean_5seeds.csv")
        std_path = os.path.join(output_path, "Spoint_result_std_5seeds.csv")

        mean_df.to_csv(mean_path)
        std_df.to_csv(std_path)

        print(f"\nSaved 5-seed mean result to: {mean_path}")
        print(f"Saved 5-seed std result to: {std_path}")

    total_time = time.time() - start_time
    print(f"Spoint Total time taken: {total_time:.2f} seconds")


if __name__ == "__main__":
    main(3, 4, "celltype_new")