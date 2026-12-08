"""
Measure the computational cost of Spoint on one specified real dataset.

Reported metrics
----------------
Time : Total runtime from reading data to obtaining deconvolution results,
       in seconds.
Mem. : Average CPU RSS memory during execution, in MB.
Peak : Peak CPU RSS memory during execution, in MB.
GPU  : Peak PyTorch CUDA reserved memory, in MB.

Benchmark scope
---------------
The reported time and memory include:
1. Reading the scRNA-seq and spatial transcriptomics datasets.
2. Spoint model initialization and preprocessing.
3. Pseudo-spot generation performed inside init_model.
4. Model training.
5. Spatial deconvolution inference.

Notes
-----
1. Only one random seed is used: 42.
2. Only one specified real dataset is processed per run.
3. Prediction results and training histories are not saved.
4. A temporary directory is used for the checkpoint required by
   save_mode="best". It is automatically deleted after inference.
5. The benchmark runs in an isolated subprocess to reduce contamination
   from retained Python, scvi-tools and CUDA memory.
"""

import gc
import multiprocessing as mp
import os
import random
import tempfile
import threading
import time
import traceback
from queue import Empty

import anndata as ad
import numpy as np
import pandas as pd
import psutil
import scvi
import torch

from model import init_model


# ============================================================
# 1. Benchmark configuration
# ============================================================

SEED = 42

# CPU memory sampling interval, in seconds.
CPU_MEMORY_SAMPLE_INTERVAL = 0.1


# ------------------------------------------------------------
# Parameter mode
# ------------------------------------------------------------
# "current":
#     Retains the parameters in the executable code provided above.
#
# "author_doc":
#     Uses parameters closer to the official SPACEL/Spoint tutorial,
#     while retaining 10,000 pseudo-spots for comparison with StyleDecon.
# ------------------------------------------------------------

PARAM_MODE = "author_doc"


if PARAM_MODE == "current":
    N_TOP_MARKERS = 100
    N_TOP_HVG = 2500
    MAX_STEPS = 100
    BATCH_SIZE = 1024
    SM_LR = 0.01
    ST_LR = 0.01
    SM_SIZE = 10000

elif PARAM_MODE == "author_doc":
    N_TOP_MARKERS = 200
    N_TOP_HVG = None
    MAX_STEPS = 5000
    BATCH_SIZE = 1024
    SM_LR = None
    ST_LR = None
    SM_SIZE = 10000

else:
    raise ValueError(
        "PARAM_MODE must be either 'current' or 'author_doc'."
    )


# ------------------------------------------------------------
# Fill in one real dataset here.
#
# Only one dataset is processed each time the script is run.
# ------------------------------------------------------------

REAL_DATASET_CONFIG = {
    # TODO: Fill in the real dataset name.
    #
    # Example:
    # "name": "Real_dataset3",
    "name": "MLN",

    # TODO: Fill in the complete path of the scRNA-seq h5ad file.
    #
    # Example:
    # "sc_file": (
    #     "/home/dgj/paper/MACD-main/MACD_github/"
    #     "Datasets/preproced_data/Real_dataset3/"
    #     "Scdata_filter.h5ad"
    # ),
    "sc_file": "/home/dgj/paper/MACD-main/MACD_github/Datasets/preproced_data/Real_dataset2/Scdata_filter.h5ad",

    # TODO: Fill in the complete path of the spatial h5ad file.
    #
    # Example:
    # "st_file": (
    #     "/home/dgj/paper/MACD-main/MACD_github/"
    #     "Datasets/preproced_data/Real_dataset3/"
    #     "Real_STdata_filter.h5ad"
    # ),
    "st_file": "/home/dgj/paper/MACD-main/MACD_github/Datasets/preproced_data/Real_dataset2/Real_STdata_filter.h5ad",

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
# 2. Reproducibility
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

    try:
        scvi.settings.seed = seed
    except Exception:
        pass


# ============================================================
# 3. CPU memory monitor
# ============================================================

class CPUMemoryMonitor:
    """
    Periodically sample RSS memory of the current process and its children.

    Mem.:
        Mean sampled RSS memory during the complete benchmark.

    Peak:
        Maximum sampled RSS memory during the complete benchmark.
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
        Return the combined RSS memory of the current process and
        recursively created child processes.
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
        Sample memory repeatedly until monitoring is stopped.
        """
        while not self._stop_event.is_set():
            self.samples_mb.append(
                self._get_total_rss_mb()
            )
            self._stop_event.wait(self.interval)

    def start(self) -> None:
        """
        Start CPU RSS memory monitoring.
        """
        if self._running:
            return

        self.samples_mb = []
        self._stop_event.clear()

        # Record memory immediately before the benchmark starts.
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
        Stop monitoring and return mean and peak CPU RSS memory.

        Returns
        -------
        average_memory_mb : float
            Mean sampled RSS memory in MB.

        peak_memory_mb : float
            Maximum sampled RSS memory in MB.
        """
        if not self._running:
            return 0.0, 0.0

        self._stop_event.set()

        if self._thread is not None:
            self._thread.join()

        # Record the final memory state.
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
# 4. Configuration validation
# ============================================================

def check_dataset_config(config: dict) -> None:
    """
    Check whether all required real-dataset settings are valid.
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
            "The scRNA-seq reference file does not exist:\n"
            f"{config['sc_file']}"
        )

    if not os.path.isfile(config["st_file"]):
        raise FileNotFoundError(
            "The spatial transcriptomics file does not exist:\n"
            f"{config['st_file']}"
        )


# ============================================================
# 5. CUDA memory measurement
# ============================================================

def prepare_cuda_measurement() -> str:
    """
    Clear unused CUDA cache and reset peak CUDA memory statistics.

    Returns
    -------
    device_description : str
        Available CUDA device description, or "cpu".
    """
    if not torch.cuda.is_available():
        return "cpu"

    torch.cuda.set_device(0)
    torch.cuda.synchronize(0)

    # Release unused cached memory before the benchmark.
    torch.cuda.empty_cache()

    # Reset PyTorch peak-memory statistics.
    torch.cuda.reset_peak_memory_stats(0)

    return f"cuda:0 ({torch.cuda.get_device_name(0)})"


def get_peak_gpu_memory_mb() -> float:
    """
    Return peak PyTorch CUDA reserved memory in MB.

    max_memory_reserved is used so the reported value includes memory
    held by the PyTorch CUDA caching allocator.
    """
    if not torch.cuda.is_available():
        return 0.0

    torch.cuda.synchronize(0)

    peak_gpu_bytes = torch.cuda.max_memory_reserved(0)

    return float(
        peak_gpu_bytes / (1024 ** 2)
    )


# ============================================================
# 6. Output validation
# ============================================================

def inspect_prediction(prediction) -> tuple[int, int]:
    """
    Materialize and validate the Spoint prediction.

    Parameters
    ----------
    prediction
        Output returned by model.deconv_spatial().

    Returns
    -------
    n_rows, n_columns
        Shape of the prediction matrix.
    """
    if isinstance(prediction, pd.DataFrame):
        values = prediction.to_numpy()
    else:
        values = np.asarray(prediction)

    if values.ndim != 2:
        raise ValueError(
            "Spoint prediction must be a two-dimensional matrix, "
            f"but the returned shape is {values.shape}."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Spoint prediction contains NaN or infinite values."
        )

    return int(values.shape[0]), int(values.shape[1])


# ============================================================
# 7. Spoint benchmark worker
# ============================================================

def benchmark_spoint_real_dataset(
    config: dict,
    result_queue,
) -> None:
    """
    Run Spoint once on one specified real dataset.

    This function is executed in an isolated subprocess.
    No prediction or history files are retained.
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
        print("=" * 88)
        print(
            f"Running Spoint on real dataset: {dataset_name}"
        )
        print(f"Random seed          : {SEED}")
        print(f"Available device     : {device_description}")
        print(f"Cell-type column     : {celltype_key}")
        print(f"Parameter mode       : {PARAM_MODE}")
        print(f"Top marker genes     : {N_TOP_MARKERS}")
        print(f"Top HVGs             : {N_TOP_HVG}")
        print(f"Pseudo-spot number   : {SM_SIZE}")
        print(f"Maximum steps        : {MAX_STEPS}")
        print(f"Batch size           : {BATCH_SIZE}")
        print(f"Pseudo learning rate : {SM_LR}")
        print(f"Spatial learning rate: {ST_LR}")
        print(f"scRNA-seq file       : {sc_file}")
        print(f"Spatial data file    : {st_file}")
        print("=" * 88)

        # --------------------------------------------------------
        # Begin computational-cost measurement.
        #
        # The measurement includes:
        #   1. Data reading
        #   2. init_model preprocessing
        #   3. Pseudo-spot generation
        #   4. Model training
        #   5. Spatial deconvolution
        # --------------------------------------------------------
        memory_monitor = CPUMemoryMonitor(
            interval=CPU_MEMORY_SAMPLE_INTERVAL
        )
        memory_monitor.start()

        start_time = time.perf_counter()

        # --------------------------------------------------------
        # Step 1: Read input datasets
        # --------------------------------------------------------
        st_adata = ad.read_h5ad(st_file)
        sc_adata = ad.read_h5ad(sc_file)

        print()
        print(
            f"scRNA-seq data shape : "
            f"{sc_adata.n_obs} cells × "
            f"{sc_adata.n_vars} genes"
        )

        print(
            f"Spatial data shape   : "
            f"{st_adata.n_obs} spots × "
            f"{st_adata.n_vars} genes"
        )

        if celltype_key not in sc_adata.obs.columns:
            raise KeyError(
                f"Cell-type column '{celltype_key}' was not found "
                "in sc_adata.obs.\n"
                f"Available columns: "
                f"{list(sc_adata.obs.columns)}"
            )

        missing_labels = int(
            sc_adata.obs[celltype_key].isna().sum()
        )

        if missing_labels > 0:
            raise ValueError(
                f"The cell-type column '{celltype_key}' contains "
                f"{missing_labels} missing values."
            )

        n_celltypes = int(
            sc_adata.obs[celltype_key].nunique()
        )

        if n_celltypes < 2:
            raise ValueError(
                "Spoint requires at least two cell types, "
                f"but only {n_celltypes} cell type was found."
            )

        print(
            f"Number of cell types: {n_celltypes}"
        )

        # --------------------------------------------------------
        # Step 2: Initialize Spoint
        #
        # init_model can include preprocessing, marker selection,
        # HVG selection and pseudo-spot generation.
        # --------------------------------------------------------
        print()
        print("-" * 88)
        print("Initializing Spoint and generating pseudo-spots")
        print("-" * 88)

        model = init_model(
            sc_ad=sc_adata,
            st_ad=st_adata,
            celltype_key=celltype_key,
            n_top_markers=N_TOP_MARKERS,
            n_top_hvg=N_TOP_HVG,
            sm_size=SM_SIZE,
            seed=SEED,
        )

        # --------------------------------------------------------
        # Step 3: Construct training arguments
        # --------------------------------------------------------
        train_kwargs = {
            "max_steps": MAX_STEPS,
            "batch_size": BATCH_SIZE,

            # Retain save_mode="best" because the local Spoint
            # implementation may use the best checkpoint during
            # deconvolution.
            "save_mode": "best",
            "prefix": f"benchmark_seed_{SEED}",
        }

        if SM_LR is not None:
            train_kwargs["sm_lr"] = SM_LR

        if ST_LR is not None:
            train_kwargs["st_lr"] = ST_LR

        # --------------------------------------------------------
        # Step 4: Train Spoint
        #
        # A temporary directory is supplied because the local
        # implementation may require a checkpoint path.
        # All temporary files are automatically deleted after
        # deconvolution is complete.
        # --------------------------------------------------------
        print()
        print("-" * 88)
        print("Training Spoint")
        print("-" * 88)

        with tempfile.TemporaryDirectory(
            prefix="spoint_benchmark_"
        ) as temporary_checkpoint_dir:

            train_kwargs["save_path"] = (
                temporary_checkpoint_dir
            )

            model.model_train(
                **train_kwargs
            )

            # ----------------------------------------------------
            # Step 5: Spatial deconvolution
            # ----------------------------------------------------
            print()
            print("-" * 88)
            print("Running spatial deconvolution")
            print("-" * 88)

            prediction = model.deconv_spatial()

            prediction_rows, prediction_columns = (
                inspect_prediction(prediction)
            )

            if prediction_rows != st_adata.n_obs:
                raise ValueError(
                    "The number of Spoint prediction rows does not "
                    "match the number of spatial spots.\n"
                    f"Predictions: {prediction_rows}; "
                    f"spatial spots: {st_adata.n_obs}."
                )

            # Do not save prediction or history.
            # The temporary checkpoint directory is deleted when
            # execution exits this with block.

        # Wait until all asynchronous CUDA operations are complete.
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
                "method": "Spoint",
                "seed": SEED,
                "device": device_description,
                "parameter_mode": PARAM_MODE,
                "time_seconds": elapsed_time,
                "memory_mb": average_cpu_memory_mb,
                "peak_memory_mb": peak_cpu_memory_mb,
                "gpu_memory_mb": peak_gpu_memory_mb,
                "n_cells": int(sc_adata.n_obs),
                "n_spots": int(st_adata.n_obs),
                "n_sc_genes": int(sc_adata.n_vars),
                "n_st_genes": int(st_adata.n_vars),
                "n_celltypes": n_celltypes,
                "prediction_rows": prediction_rows,
                "prediction_columns": prediction_columns,
                "n_top_markers": N_TOP_MARKERS,
                "n_top_hvg": N_TOP_HVG,
                "sm_size": SM_SIZE,
                "max_steps": MAX_STEPS,
                "batch_size": BATCH_SIZE,
                "sm_lr": SM_LR,
                "st_lr": ST_LR,
            }
        )

        # --------------------------------------------------------
        # Explicit cleanup
        # --------------------------------------------------------
        del prediction
        del model
        del sc_adata
        del st_adata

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
                "method": "Spoint",
                "seed": SEED,
                "error": str(error),
                "traceback": traceback.format_exc(),
            }
        )


# ============================================================
# 8. Isolated subprocess execution
# ============================================================

def run_in_isolated_process(config: dict) -> dict:
    """
    Run one Spoint benchmark in a fresh spawned subprocess.
    """
    context = mp.get_context("spawn")
    result_queue = context.Queue()

    process = context.Process(
        target=benchmark_spoint_real_dataset,
        args=(
            config,
            result_queue,
        ),
    )

    process.start()
    process.join()

    try:
        result = result_queue.get(timeout=5)

    except Empty:
        result = {
            "success": False,
            "dataset": config.get(
                "name",
                "unknown_real_dataset",
            ),
            "method": "Spoint",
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
# 9. Console output
# ============================================================

def print_result(result: dict) -> None:
    """
    Print the Spoint computational-cost result.
    """
    print()

    if not result["success"]:
        print("=" * 88)
        print(
            f"Spoint benchmark failed: "
            f"{result['dataset']}"
        )
        print("=" * 88)
        print(f"Error: {result['error']}")

        if result.get("traceback"):
            print()
            print(result["traceback"])

        return

    print("=" * 88)
    print("Spoint computational-cost result")
    print("Time is reported in seconds; memory values are reported in MB.")
    print("=" * 88)

    print(
        f"{'Dataset':<22}"
        f"{'Method':<14}"
        f"{'Time':>13}"
        f"{'Mem.':>13}"
        f"{'Peak':>13}"
        f"{'GPU':>13}"
    )

    print("-" * 88)

    print(
        f"{result['dataset']:<22}"
        f"{result['method']:<14}"
        f"{result['time_seconds']:>13.2f}"
        f"{result['memory_mb']:>13.2f}"
        f"{result['peak_memory_mb']:>13.2f}"
        f"{result['gpu_memory_mb']:>13.2f}"
    )

    print("=" * 88)

    print()
    print("Additional information")
    print("-" * 88)
    print(
        f"Random seed              : "
        f"{result['seed']}"
    )
    print(
        f"Available device         : "
        f"{result['device']}"
    )
    print(
        f"Parameter mode           : "
        f"{result['parameter_mode']}"
    )
    print(
        f"scRNA-seq cells          : "
        f"{result['n_cells']}"
    )
    print(
        f"Spatial spots            : "
        f"{result['n_spots']}"
    )
    print(
        f"scRNA-seq genes          : "
        f"{result['n_sc_genes']}"
    )
    print(
        f"Spatial genes            : "
        f"{result['n_st_genes']}"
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
    print("Spoint parameters")
    print("-" * 88)
    print(
        f"Top marker genes         : "
        f"{result['n_top_markers']}"
    )
    print(
        f"Top HVGs                 : "
        f"{result['n_top_hvg']}"
    )
    print(
        f"Pseudo-spots             : "
        f"{result['sm_size']}"
    )
    print(
        f"Maximum training steps   : "
        f"{result['max_steps']}"
    )
    print(
        f"Batch size               : "
        f"{result['batch_size']}"
    )
    print(
        f"Pseudo learning rate     : "
        f"{result['sm_lr']}"
    )
    print(
        f"Spatial learning rate    : "
        f"{result['st_lr']}"
    )

    print()
    print("Metric definitions")
    print("-" * 88)
    print(
        "Time : data reading + model initialization + pseudo-spot "
        "generation + training + deconvolution"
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
# 10. Main
# ============================================================

def main() -> None:
    """
    Run Spoint only on the dataset specified in REAL_DATASET_CONFIG.
    """
    total_start_time = time.perf_counter()

    result = run_in_isolated_process(
        REAL_DATASET_CONFIG
    )

    print_result(result)

    total_wall_time = (
        time.perf_counter() - total_start_time
    )

    print()
    print(
        "Total wall-clock time, including subprocess startup: "
        f"{total_wall_time:.2f} seconds"
    )


if __name__ == "__main__":
    mp.freeze_support()
    main()