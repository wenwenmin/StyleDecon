#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Measure the computational cost of SpaDAMA on one specified real dataset.

Reported metrics
----------------
Time : Total runtime from data loading to prediction, in seconds.
Mem. : Average CPU RSS memory during the complete run, in MB.
Peak : Peak CPU RSS memory during the complete run, in MB.
GPU  : Peak PyTorch CUDA reserved memory during the complete run, in MB.

Benchmark scope
---------------
The measurement includes:

1. Reading the original scRNA-seq and spatial transcriptomics datasets.
2. SpaDAMA data preparation.
3. Generation and reading of the temporary processed data.
4. Conversion of expression matrices to pandas DataFrames.
5. SpaDAMA model initialization.
6. SpaDAMA double-stage training.
7. Cell-type proportion prediction.

Notes
-----
1. Only one random seed is used: 42.
2. Only one real dataset is processed in each run.
3. No final prediction, mean, standard deviation, runtime CSV, or permanent
   intermediate file is saved.
4. Files required internally by data_prepare and SpaDAMA are written to a
   temporary directory and automatically deleted after the benchmark.
5. The benchmark is executed in an isolated subprocess.
"""

import copy
import gc
import multiprocessing as mp
import os
import random
import tempfile
import threading
import time
import traceback
from collections import Counter
from queue import Empty

import anndata as ad
import numpy as np
import pandas as pd
import psutil
import torch
from scipy.sparse import issparse

try:
    import scvi
except ImportError:
    scvi = None

from SpaDAMA_model import SpaDAMA
from data_prepare import data_prepare


# ============================================================
# 1. Benchmark configuration
# ============================================================

SEED = 42

# SpaDAMA settings retained from the original pipeline.
N_LAYERS = 2
N_LATENT = 2048
NUM_EPOCHS = 200
MASK_RATIO = 0.3

# CPU RSS sampling interval, in seconds.
CPU_MEMORY_SAMPLE_INTERVAL = 0.1


# ============================================================
# 2. Real-dataset configuration
# ============================================================

# ------------------------------------------------------------
# Fill in the information for one real dataset here.
#
# Only this dataset will be processed when the script is run.
# ------------------------------------------------------------

REAL_DATASET_CONFIG = {
    # TODO: Fill in the dataset name.
    #
    # Example:
    # "name": "Real_dataset3",
    "name": "MLN",

    # TODO: Fill in the complete path of the original scRNA-seq h5ad file.
    #
    # Example using your SpaDAMA input data:
    # "sc_file": (
    #     "/home/dgj/paper/MACD-main/MACD_github/"
    #     "Datasets/Real_datasets/dataset3/scRNA.h5ad"
    # ),
    #
    # Alternatively, fill in the preprocessed-data path if that is
    # the input consistently used by all methods.
    "sc_file": "/home/dgj/paper/MACD-main/MACD_github/Datasets/Real_datasets/dataset2/scRNA.h5ad",

    # TODO: Fill in the complete path of the original spatial h5ad file.
    #
    # Example:
    # "st_file": (
    #     "/home/dgj/paper/MACD-main/MACD_github/"
    #     "Datasets/Real_datasets/dataset3/Spatial.h5ad"
    # ),
    "st_file": "/home/dgj/paper/MACD-main/MACD_github/Datasets/Real_datasets/dataset2/Spatial.h5ad",

    # TODO: Fill in the cell-type annotation column in sc_adata.obs.
    #
    # Examples for the four real datasets:
    # Real_dataset1: "cell_type"
    # Real_dataset2: "cell_types"
    # Real_dataset3: "celltype_new"
    # Real_dataset4: "label"
    "celltype_key": "cell_types",
}


# ============================================================
# 3. Reproducibility
# ============================================================

def set_global_seed(seed: int) -> None:
    """
    Set random seeds for Python, NumPy, PyTorch, CUDA and scvi-tools.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if scvi is not None:
        try:
            scvi.settings.seed = seed
        except Exception:
            pass


# ============================================================
# 4. CPU memory monitoring
# ============================================================

class CPUMemoryMonitor:
    """
    Periodically sample RSS memory of the current process and child processes.

    Mem.
        Average sampled RSS memory.

    Peak
        Maximum sampled RSS memory.
    """

    def __init__(self, interval: float = 0.1):
        self.interval = interval
        self.process = psutil.Process(os.getpid())

        self.samples_mb = []

        self._stop_event = threading.Event()
        self._thread = None
        self._running = False

    def _get_total_rss_mb(self) -> float:
        """
        Return total RSS memory of the current process and its children.
        """
        total_rss_bytes = 0

        try:
            total_rss_bytes += self.process.memory_info().rss
        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied,
            psutil.ZombieProcess,
        ):
            pass

        try:
            children = self.process.children(recursive=True)
        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied,
            psutil.ZombieProcess,
        ):
            children = []

        for child in children:
            try:
                total_rss_bytes += child.memory_info().rss
            except (
                psutil.NoSuchProcess,
                psutil.AccessDenied,
                psutil.ZombieProcess,
            ):
                continue

        return total_rss_bytes / (1024 ** 2)

    def _monitor_loop(self) -> None:
        """
        Sample CPU RSS memory until monitoring is stopped.
        """
        while not self._stop_event.is_set():
            self.samples_mb.append(
                self._get_total_rss_mb()
            )

            self._stop_event.wait(self.interval)

    def start(self) -> None:
        """
        Start memory monitoring.
        """
        if self._running:
            return

        self.samples_mb = []
        self._stop_event.clear()

        # Record the initial RSS memory.
        self.samples_mb.append(
            self._get_total_rss_mb()
        )

        self._thread = threading.Thread(
            target=self._monitor_loop,
            daemon=True,
        )

        self._thread.start()
        self._running = True

    def stop(self) -> tuple[float, float]:
        """
        Stop monitoring and return average and peak RSS memory.

        Returns
        -------
        average_memory_mb
            Average sampled CPU RSS memory.

        peak_memory_mb
            Maximum sampled CPU RSS memory.
        """
        if not self._running:
            return 0.0, 0.0

        self._stop_event.set()

        if self._thread is not None:
            self._thread.join()

        # Record the final RSS state.
        self.samples_mb.append(
            self._get_total_rss_mb()
        )

        self._running = False

        if not self.samples_mb:
            return 0.0, 0.0

        average_memory_mb = float(
            np.mean(self.samples_mb)
        )

        peak_memory_mb = float(
            np.max(self.samples_mb)
        )

        return average_memory_mb, peak_memory_mb

    @property
    def is_running(self) -> bool:
        return self._running


# ============================================================
# 5. GPU memory measurement
# ============================================================

def prepare_cuda_measurement() -> str:
    """
    Clear unused CUDA cache and reset peak-memory statistics.

    Returns
    -------
    device_description
        Available CUDA device description or "cpu".
    """
    if not torch.cuda.is_available():
        return "cpu"

    torch.cuda.set_device(0)
    torch.cuda.synchronize(0)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    return f"cuda:0 ({torch.cuda.get_device_name(0)})"


def get_peak_gpu_memory_mb() -> float:
    """
    Return peak PyTorch CUDA reserved memory in MB.
    """
    if not torch.cuda.is_available():
        return 0.0

    torch.cuda.synchronize(0)

    peak_gpu_bytes = torch.cuda.max_memory_reserved(0)

    return float(
        peak_gpu_bytes / (1024 ** 2)
    )


# ============================================================
# 6. Configuration validation
# ============================================================

def check_dataset_config(config: dict) -> None:
    """
    Validate the real-dataset configuration.
    """
    required_keys = [
        "name",
        "sc_file",
        "st_file",
        "celltype_key",
    ]

    for key in required_keys:
        if key not in config:
            raise KeyError(
                f"Missing configuration item: {key}"
            )

        value = str(config[key]).strip()

        if not value:
            raise ValueError(
                f"Configuration item '{key}' is empty."
            )

        if value.startswith("PLEASE_FILL"):
            raise ValueError(
                f"Please fill in REAL_DATASET_CONFIG['{key}'] "
                "before running the script."
            )

    if not os.path.isfile(config["sc_file"]):
        raise FileNotFoundError(
            "The scRNA-seq input file does not exist:\n"
            f"{config['sc_file']}"
        )

    if not os.path.isfile(config["st_file"]):
        raise FileNotFoundError(
            "The spatial transcriptomics input file does not exist:\n"
            f"{config['st_file']}"
        )


# ============================================================
# 7. Data utilities
# ============================================================

def get_celltype_names(
    sm_label,
    sm_label_adata: ad.AnnData,
    real_sc_adata: ad.AnnData,
    celltype_key: str,
) -> list:
    """
    Obtain the cell-type names corresponding to prediction columns.
    """
    if isinstance(sm_label, pd.DataFrame):
        return list(sm_label.columns)

    if "celltype_names" in sm_label_adata.uns:
        return list(
            sm_label_adata.uns["celltype_names"]
        )

    return list(
        real_sc_adata.obs[celltype_key]
        .value_counts()
        .index
    )


def expression_to_dataframe(
    adata: ad.AnnData,
) -> pd.DataFrame:
    """
    Convert an AnnData expression matrix to a DataFrame.

    Sparse matrices are explicitly converted to dense arrays because
    SpaDAMA expects a dense pandas DataFrame in the original pipeline.
    """
    expression = adata.X

    if issparse(expression):
        expression = expression.toarray()
    else:
        expression = np.asarray(expression)

    return pd.DataFrame(
        data=expression,
        columns=adata.var_names,
        index=adata.obs_names,
    )


def labels_to_dataframe(
    sm_label,
    sm_label_adata: ad.AnnData,
    real_sc_adata: ad.AnnData,
    celltype_key: str,
) -> pd.DataFrame:
    """
    Convert the simulated-spot label matrix to a DataFrame.
    """
    if isinstance(sm_label, pd.DataFrame):
        return sm_label.copy()

    celltype_names = get_celltype_names(
        sm_label=sm_label,
        sm_label_adata=sm_label_adata,
        real_sc_adata=real_sc_adata,
        celltype_key=celltype_key,
    )

    if issparse(sm_label):
        label_values = sm_label.toarray()
    else:
        label_values = np.asarray(sm_label)

    if label_values.ndim != 2:
        raise ValueError(
            "The simulated-spot label matrix must be two-dimensional, "
            f"but its shape is {label_values.shape}."
        )

    if label_values.shape[1] != len(celltype_names):
        raise ValueError(
            "The number of simulated-label columns does not match the "
            "number of inferred cell-type names.\n"
            f"Label columns: {label_values.shape[1]}\n"
            f"Cell-type names: {len(celltype_names)}"
        )

    return pd.DataFrame(
        data=label_values,
        columns=celltype_names,
        index=sm_label_adata.obs_names,
    )


def prediction_to_numpy(prediction) -> np.ndarray:
    """
    Convert the SpaDAMA prediction to a two-dimensional NumPy array.
    """
    if isinstance(prediction, pd.DataFrame):
        prediction_values = prediction.to_numpy()

    elif isinstance(prediction, torch.Tensor):
        prediction_values = (
            prediction.detach()
            .cpu()
            .numpy()
        )

    else:
        prediction_values = np.asarray(prediction)

    if prediction_values.ndim != 2:
        raise ValueError(
            "SpaDAMA prediction must be two-dimensional, "
            f"but its shape is {prediction_values.shape}."
        )

    if not np.isfinite(prediction_values).all():
        raise ValueError(
            "SpaDAMA prediction contains NaN or infinite values."
        )

    return prediction_values


def check_temporary_files(
    work_dir: str,
) -> dict:
    """
    Check whether data_prepare generated all files required by SpaDAMA.
    """
    required_files = {
        "sm_scvi": os.path.join(
            work_dir,
            "sm_scvi_ad.h5ad",
        ),
        "st_scvi": os.path.join(
            work_dir,
            "st_scvi_ad.h5ad",
        ),
        "filtered_sc": os.path.join(
            work_dir,
            "Scdata_filter.h5ad",
        ),
        "simulated_st": os.path.join(
            work_dir,
            "Sm_STdata_filter.h5ad",
        ),
    }

    missing_files = [
        path
        for path in required_files.values()
        if not os.path.isfile(path)
    ]

    if missing_files:
        raise FileNotFoundError(
            "data_prepare did not generate all required files:\n"
            + "\n".join(missing_files)
        )

    return required_files


# ============================================================
# 8. SpaDAMA benchmark worker
# ============================================================

def benchmark_spadama_real_dataset(
    config: dict,
    result_queue,
) -> None:
    """
    Run SpaDAMA once on one specified real dataset.

    The function executes in an isolated subprocess. All intermediate
    data and model files are stored in a temporary directory.
    """
    memory_monitor = None

    try:
        check_dataset_config(config)
        set_global_seed(SEED)

        dataset_name = config["name"]
        sc_file = config["sc_file"]
        st_file = config["st_file"]
        celltype_key = config["celltype_key"]

        gc.collect()

        device_description = prepare_cuda_measurement()

        print()
        print("=" * 92)
        print(
            f"Running SpaDAMA on real dataset: "
            f"{dataset_name}"
        )
        print(f"Random seed       : {SEED}")
        print(f"Available device  : {device_description}")
        print(f"Cell-type column  : {celltype_key}")
        print(f"Number of layers  : {N_LAYERS}")
        print(f"Latent dimension  : {N_LATENT}")
        print(f"Training epochs   : {NUM_EPOCHS}")
        print(f"Mask ratio        : {MASK_RATIO}")
        print(f"scRNA-seq file    : {sc_file}")
        print(f"Spatial data file : {st_file}")
        print("=" * 92)

        # --------------------------------------------------------
        # Begin complete computational-cost measurement.
        # --------------------------------------------------------
        memory_monitor = CPUMemoryMonitor(
            interval=CPU_MEMORY_SAMPLE_INTERVAL
        )

        memory_monitor.start()

        start_time = time.perf_counter()

        # --------------------------------------------------------
        # Use a temporary directory for:
        #
        # 1. data_prepare output files;
        # 2. SpaDAMA model checkpoints;
        # 3. any other intermediate files created by the method.
        #
        # The directory is deleted automatically after completion.
        # --------------------------------------------------------
        with tempfile.TemporaryDirectory(
            prefix="spadama_benchmark_"
        ) as temporary_dir:

            data_dir = os.path.join(
                temporary_dir,
                "prepared_data",
            )

            model_dir = os.path.join(
                temporary_dir,
                "model_output",
            )

            os.makedirs(
                data_dir,
                exist_ok=True,
            )

            os.makedirs(
                model_dir,
                exist_ok=True,
            )

            # ----------------------------------------------------
            # Step 1: Read original input data
            # ----------------------------------------------------
            print()
            print("-" * 92)
            print("Loading original data")
            print("-" * 92)

            original_st_adata = ad.read_h5ad(
                st_file
            )

            original_sc_adata = ad.read_h5ad(
                sc_file
            )

            print(
                f"Original scRNA-seq shape : "
                f"{original_sc_adata.n_obs} cells × "
                f"{original_sc_adata.n_vars} genes"
            )

            print(
                f"Original spatial shape   : "
                f"{original_st_adata.n_obs} spots × "
                f"{original_st_adata.n_vars} genes"
            )

            if (
                celltype_key
                not in original_sc_adata.obs.columns
            ):
                raise KeyError(
                    f"Cell-type column '{celltype_key}' was not found "
                    "in the original scRNA-seq AnnData object.\n"
                    f"Available columns: "
                    f"{list(original_sc_adata.obs.columns)}"
                )

            missing_labels = int(
                original_sc_adata.obs[
                    celltype_key
                ].isna().sum()
            )

            if missing_labels > 0:
                raise ValueError(
                    f"The cell-type column '{celltype_key}' contains "
                    f"{missing_labels} missing values."
                )

            # Preserve the original pipeline's explicit deep copies.
            sc_data = copy.deepcopy(
                original_sc_adata
            )

            st_data = copy.deepcopy(
                original_st_adata
            )

            # ----------------------------------------------------
            # Step 2: Run SpaDAMA data preparation
            # ----------------------------------------------------
            print()
            print("-" * 92)
            print("Preparing SpaDAMA input data")
            print("-" * 92)

            data_prepare(
                sc_ad=sc_data,
                st_ad=st_data,
                celltype_key=celltype_key,
                h5ad_file_path=data_dir,
                data_file_path=data_dir,
                n_layers=N_LAYERS,
                n_latent=N_LATENT,
            )

            generated_files = check_temporary_files(
                data_dir
            )

            # ----------------------------------------------------
            # Step 3: Read the generated SpaDAMA input files
            # ----------------------------------------------------
            print()
            print("-" * 92)
            print("Reading prepared SpaDAMA data")
            print("-" * 92)

            simulated_adata = ad.read_h5ad(
                generated_files["sm_scvi"]
            )

            spatial_adata = ad.read_h5ad(
                generated_files["st_scvi"]
            )

            filtered_sc_adata = ad.read_h5ad(
                generated_files["filtered_sc"]
            )

            simulated_label_adata = ad.read_h5ad(
                generated_files["simulated_st"]
            )

            if (
                celltype_key
                not in filtered_sc_adata.obs.columns
            ):
                raise KeyError(
                    f"Cell-type column '{celltype_key}' was not found "
                    "in the filtered scRNA-seq AnnData object.\n"
                    f"Available columns: "
                    f"{list(filtered_sc_adata.obs.columns)}"
                )

            if "label" not in simulated_label_adata.obsm:
                raise KeyError(
                    "The prepared simulated-spot AnnData object does "
                    "not contain obsm['label']."
                )

            # ----------------------------------------------------
            # Step 4: Convert prepared expression matrices
            # ----------------------------------------------------
            print()
            print("-" * 92)
            print("Converting prepared expression matrices")
            print("-" * 92)

            simulated_data_df = expression_to_dataframe(
                simulated_adata
            )

            spatial_data_df = expression_to_dataframe(
                spatial_adata
            )

            simulated_labels = (
                simulated_label_adata.obsm["label"]
            )

            simulated_label_df = labels_to_dataframe(
                sm_label=simulated_labels,
                sm_label_adata=simulated_label_adata,
                real_sc_adata=filtered_sc_adata,
                celltype_key=celltype_key,
            )

            celltype_names = list(
                simulated_label_df.columns
            )

            celltype_counter = Counter(
                filtered_sc_adata.obs[
                    celltype_key
                ].tolist()
            )

            celltype_number = len(
                celltype_counter
            )

            if celltype_number < 2:
                raise ValueError(
                    "SpaDAMA requires at least two cell types, "
                    f"but only {celltype_number} was found."
                )

            if (
                simulated_label_df.shape[1]
                != celltype_number
            ):
                raise ValueError(
                    "The number of SpaDAMA label columns does not match "
                    "the number of cell types in the filtered reference.\n"
                    f"Label columns: {simulated_label_df.shape[1]}\n"
                    f"Reference cell types: {celltype_number}"
                )

            if (
                simulated_data_df.shape[0]
                != simulated_label_df.shape[0]
            ):
                raise ValueError(
                    "The number of simulated expression profiles does "
                    "not match the number of simulated labels.\n"
                    f"Expression rows: {simulated_data_df.shape[0]}\n"
                    f"Label rows: {simulated_label_df.shape[0]}"
                )

            if (
                list(simulated_data_df.columns)
                != list(spatial_data_df.columns)
            ):
                raise ValueError(
                    "The prepared simulated and spatial expression "
                    "matrices do not have identical gene columns."
                )

            print(
                f"Simulated data shape : "
                f"{simulated_data_df.shape}"
            )

            print(
                f"Spatial data shape   : "
                f"{spatial_data_df.shape}"
            )

            print(
                f"Label matrix shape   : "
                f"{simulated_label_df.shape}"
            )

            print(
                f"Number of cell types : "
                f"{celltype_number}"
            )

            print(
                f"Cell types           : "
                f"{celltype_names}"
            )

            # ----------------------------------------------------
            # Step 5: Initialize SpaDAMA
            # ----------------------------------------------------
            print()
            print("-" * 92)
            print("Initializing SpaDAMA")
            print("-" * 92)

            model_da = SpaDAMA(
                celltype_number,
                outdirfile=model_dir,
                used_features=list(
                    simulated_data_df.columns
                ),
                num_epochs=NUM_EPOCHS,
                seed=SEED,
            )

            # ----------------------------------------------------
            # Step 6: Train SpaDAMA
            # ----------------------------------------------------
            print()
            print("-" * 92)
            print("Training SpaDAMA")
            print("-" * 92)

            model_da.double_train(
                sm_data=simulated_data_df,
                st_data=spatial_data_df,
                sm_label=simulated_label_df,
                mask_retio=MASK_RATIO,
            )

            # ----------------------------------------------------
            # Step 7: Predict spatial cell-type proportions
            # ----------------------------------------------------
            print()
            print("-" * 92)
            print("Running SpaDAMA prediction")
            print("-" * 92)

            final_prediction = model_da.prediction()

            prediction_values = prediction_to_numpy(
                final_prediction
            )

            expected_prediction_shape = (
                spatial_data_df.shape[0],
                celltype_number,
            )

            if (
                prediction_values.shape
                != expected_prediction_shape
            ):
                raise ValueError(
                    "Unexpected SpaDAMA prediction shape.\n"
                    f"Expected: {expected_prediction_shape}\n"
                    f"Received: {prediction_values.shape}"
                )

            prediction_rows = int(
                prediction_values.shape[0]
            )

            prediction_columns = int(
                prediction_values.shape[1]
            )

            # Prediction is deliberately not written to disk.
            # All files created inside temporary_dir will be deleted.

        # Ensure all asynchronous CUDA operations have completed.
        if torch.cuda.is_available():
            torch.cuda.synchronize(0)

        elapsed_time = (
            time.perf_counter() - start_time
        )

        average_cpu_memory_mb, peak_cpu_memory_mb = (
            memory_monitor.stop()
        )

        peak_gpu_memory_mb = get_peak_gpu_memory_mb()

        result_queue.put(
            {
                "success": True,
                "dataset": dataset_name,
                "method": "SpaDAMA",
                "seed": SEED,
                "device": device_description,
                "time_seconds": elapsed_time,
                "memory_mb": average_cpu_memory_mb,
                "peak_memory_mb": peak_cpu_memory_mb,
                "gpu_memory_mb": peak_gpu_memory_mb,
                "original_sc_cells": int(
                    original_sc_adata.n_obs
                ),
                "original_sc_genes": int(
                    original_sc_adata.n_vars
                ),
                "original_st_spots": int(
                    original_st_adata.n_obs
                ),
                "original_st_genes": int(
                    original_st_adata.n_vars
                ),
                "simulated_spots": int(
                    simulated_data_df.shape[0]
                ),
                "prepared_st_spots": int(
                    spatial_data_df.shape[0]
                ),
                "prepared_genes": int(
                    simulated_data_df.shape[1]
                ),
                "n_celltypes": celltype_number,
                "prediction_rows": prediction_rows,
                "prediction_columns": prediction_columns,
                "n_layers": N_LAYERS,
                "n_latent": N_LATENT,
                "num_epochs": NUM_EPOCHS,
                "mask_ratio": MASK_RATIO,
            }
        )

        # --------------------------------------------------------
        # Explicit cleanup
        # --------------------------------------------------------
        del prediction_values
        del final_prediction
        del model_da

        del simulated_label_df
        del simulated_labels
        del simulated_data_df
        del spatial_data_df

        del simulated_adata
        del spatial_adata
        del filtered_sc_adata
        del simulated_label_adata

        del sc_data
        del st_data
        del original_sc_adata
        del original_st_adata

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    except Exception as error:
        if (
            memory_monitor is not None
            and memory_monitor.is_running
        ):
            memory_monitor.stop()

        result_queue.put(
            {
                "success": False,
                "dataset": config.get(
                    "name",
                    "unknown_real_dataset",
                ),
                "method": "SpaDAMA",
                "seed": SEED,
                "error": str(error),
                "traceback": traceback.format_exc(),
            }
        )


# ============================================================
# 9. Isolated subprocess execution
# ============================================================

def run_in_isolated_process(
    config: dict,
) -> dict:
    """
    Run one SpaDAMA benchmark in a fresh spawned subprocess.
    """
    context = mp.get_context("spawn")
    result_queue = context.Queue()

    process = context.Process(
        target=benchmark_spadama_real_dataset,
        args=(
            config,
            result_queue,
        ),
    )

    process.start()
    process.join()

    try:
        result = result_queue.get(
            timeout=5
        )

    except Empty:
        result = {
            "success": False,
            "dataset": config.get(
                "name",
                "unknown_real_dataset",
            ),
            "method": "SpaDAMA",
            "seed": SEED,
            "error": (
                "The benchmark subprocess exited without returning "
                f"a result. Exit code: {process.exitcode}"
            ),
            "traceback": "",
        }

    finally:
        result_queue.close()
        result_queue.join_thread()

    return result


# ============================================================
# 10. Console output
# ============================================================

def print_result(result: dict) -> None:
    """
    Print the SpaDAMA computational-cost result.
    """
    print()

    if not result["success"]:
        print("=" * 92)
        print(
            f"SpaDAMA benchmark failed: "
            f"{result['dataset']}"
        )
        print("=" * 92)

        print(
            f"Error: {result['error']}"
        )

        if result.get("traceback"):
            print()
            print(result["traceback"])

        return

    print("=" * 92)
    print("SpaDAMA computational-cost result")
    print(
        "Time is reported in seconds; "
        "memory values are reported in MB."
    )
    print("=" * 92)

    print(
        f"{'Dataset':<24}"
        f"{'Method':<14}"
        f"{'Time':>13}"
        f"{'Mem.':>13}"
        f"{'Peak':>13}"
        f"{'GPU':>13}"
    )

    print("-" * 92)

    print(
        f"{result['dataset']:<24}"
        f"{result['method']:<14}"
        f"{result['time_seconds']:>13.2f}"
        f"{result['memory_mb']:>13.2f}"
        f"{result['peak_memory_mb']:>13.2f}"
        f"{result['gpu_memory_mb']:>13.2f}"
    )

    print("=" * 92)

    print()
    print("Additional information")
    print("-" * 92)

    print(
        f"Random seed              : "
        f"{result['seed']}"
    )

    print(
        f"Available device         : "
        f"{result['device']}"
    )

    print(
        f"Original scRNA-seq shape : "
        f"{result['original_sc_cells']} × "
        f"{result['original_sc_genes']}"
    )

    print(
        f"Original spatial shape   : "
        f"{result['original_st_spots']} × "
        f"{result['original_st_genes']}"
    )

    print(
        f"Simulated spots          : "
        f"{result['simulated_spots']}"
    )

    print(
        f"Prepared spatial spots   : "
        f"{result['prepared_st_spots']}"
    )

    print(
        f"Prepared genes           : "
        f"{result['prepared_genes']}"
    )

    print(
        f"Cell types               : "
        f"{result['n_celltypes']}"
    )

    print(
        f"Prediction shape         : "
        f"{result['prediction_rows']} × "
        f"{result['prediction_columns']}"
    )

    print()
    print("SpaDAMA parameters")
    print("-" * 92)

    print(
        f"Number of layers         : "
        f"{result['n_layers']}"
    )

    print(
        f"Latent dimension         : "
        f"{result['n_latent']}"
    )

    print(
        f"Training epochs          : "
        f"{result['num_epochs']}"
    )

    print(
        f"Mask ratio               : "
        f"{result['mask_ratio']}"
    )

    print()
    print("Metric definitions")
    print("-" * 92)

    print(
        "Time : data loading + data preparation + intermediate-data "
        "loading + training + prediction"
    )

    print(
        "Mem. : average CPU RSS memory sampled during the complete run"
    )

    print(
        "Peak : peak CPU RSS memory sampled during the complete run"
    )

    print(
        "GPU  : peak PyTorch CUDA reserved memory during the complete run"
    )


# ============================================================
# 11. Main
# ============================================================

def main() -> None:
    """
    Run SpaDAMA only on the dataset specified in REAL_DATASET_CONFIG.
    """
    total_wall_start = time.perf_counter()

    result = run_in_isolated_process(
        REAL_DATASET_CONFIG
    )

    print_result(result)

    total_wall_time = (
        time.perf_counter() - total_wall_start
    )

    print()
    print(
        "Total wall-clock time, including subprocess startup: "
        f"{total_wall_time:.2f} seconds"
    )


if __name__ == "__main__":
    mp.freeze_support()
    main()