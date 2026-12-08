#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Measure the computational cost of STdGCN on one specified real dataset.

Reported metrics
----------------
Time : Total runtime of run_STdGCN, in seconds.
Mem. : Average CPU RSS memory during the complete STdGCN run, in MB.
Peak : Peak CPU RSS memory during the complete STdGCN run, in MB.
GPU  : Peak PyTorch CUDA reserved memory during the complete run, in MB.

Benchmark scope
---------------
The measurement includes:

1. Loading the prepared STdGCN input files.
2. Marker-gene selection.
3. Pseudo-spot generation.
4. Data normalization.
5. Source-target integration.
6. Expression and spatial graph construction.
7. GCN training.
8. Spatial cell-type proportion prediction.

The measurement does not include the upstream conversion from AnnData files
to the following STdGCN input files:

    sc_data/sc_data.tsv
    sc_data/sc_label.tsv
    ST_data/ST_data.tsv
    ST_data/coordinates.csv

Notes
-----
1. Only one random seed is used: 42.
2. Only one specified real dataset is processed per execution.
3. No prediction, result AnnData, checkpoint, plot, or permanent intermediate
   file is retained.
4. STdGCN outputs are written to a temporary directory and automatically
   deleted when the benchmark finishes.
5. The benchmark runs in an isolated subprocess to reduce contamination from
   memory retained by previous Python and CUDA workloads.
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

import numpy as np
import pandas as pd
import psutil
import torch

from STdGCN.STdGCN import run_STdGCN


# ============================================================
# 1. Global benchmark settings
# ============================================================

SEED = 42

# CPU memory sampling interval, in seconds.
CPU_MEMORY_SAMPLE_INTERVAL = 0.1

# STdGCN expects "GPU" or "CPU".
GCN_DEVICE = "GPU"

# Number of CPU jobs retained from the uploaded pipeline.
N_JOBS = -1


# ------------------------------------------------------------
# Parameter mode
# ------------------------------------------------------------
#
# "current_uploaded":
#     Retains the parameters in the uploaded code:
#         pseudo-spots = 10,000
#         marker preprocessing normalize=False, log=False
#
# "official_tutorial":
#     Uses:
#         pseudo-spots = 30,000
#         marker preprocessing normalize=True, log=True
# ------------------------------------------------------------

PARAM_MODE = "current_uploaded"


# ============================================================
# 2. Real-dataset configuration
# ============================================================

# ------------------------------------------------------------
# Fill in the prepared STdGCN input directories here.
#
# Only one real dataset is processed each time.
# ------------------------------------------------------------

REAL_DATASET_CONFIG = {
    # TODO: Fill in the dataset name.
    #
    # Example:
    # "name": "Real_dataset3",
    "name": "MLN",

    # TODO: Fill in the directory containing:
    #
    #     sc_data.tsv
    #     sc_label.tsv
    #
    # Example:
    # "sc_data_dir": (
    #     "/home/dgj/paper/MACD-main/MACD_github/"
    #     "Baseline/STdGCN/Result/Real_dataset3/sc_data"
    # ),
    "sc_data_dir": "/home/dgj/paper/MACD-main/MACD_github/Baseline/STdGCN/Result/Real_dataset2/sc_data",

    # TODO: Fill in the directory containing:
    #
    #     ST_data.tsv
    #     coordinates.csv
    #
    # Example:
    # "st_data_dir": (
    #     "/home/dgj/paper/MACD-main/MACD_github/"
    #     "Baseline/STdGCN/Result/Real_dataset3/ST_data"
    # ),
    "st_data_dir": "/home/dgj/paper/MACD-main/MACD_github/Baseline/STdGCN/Result/Real_dataset2/ST_data",
}


# ============================================================
# 3. Reproducibility
# ============================================================

def set_global_seed(seed: int) -> None:
    """
    Set random seeds for Python, NumPy, PyTorch and CUDA.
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


# ============================================================
# 4. STdGCN parameter definitions
# ============================================================

def get_parameter_sets(param_mode: str):
    """
    Return all STdGCN parameter dictionaries.
    """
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
        raise ValueError(
            "PARAM_MODE must be either "
            "'official_tutorial' or 'current_uploaded'."
        )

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

    return {
        "find_marker_genes_paras": find_marker_genes_paras,
        "pseudo_spot_simulation_paras": pseudo_spot_simulation_paras,
        "data_normalization_paras": data_normalization_paras,
        "integration_for_adj_paras": integration_for_adj_paras,
        "inter_exp_adj_paras": inter_exp_adj_paras,
        "spatial_adj_paras": spatial_adj_paras,
        "real_intra_exp_adj_paras": real_intra_exp_adj_paras,
        "pseudo_intra_exp_adj_paras": pseudo_intra_exp_adj_paras,
        "integration_for_feature_paras": integration_for_feature_paras,
        "GCN_paras": GCN_paras,
    }


# ============================================================
# 5. CPU memory monitoring
# ============================================================

class CPUMemoryMonitor:
    """
    Periodically sample RSS memory of the benchmark process and children.

    Mem.
        Average sampled RSS memory.

    Peak.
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
        Return combined RSS memory of this process and child processes.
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
        Sample CPU memory until monitoring is stopped.
        """
        while not self._stop_event.is_set():
            self.samples_mb.append(
                self._get_total_rss_mb()
            )

            self._stop_event.wait(self.interval)

    def start(self) -> None:
        """
        Start CPU memory monitoring.
        """
        if self._running:
            return

        self.samples_mb = []
        self._stop_event.clear()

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
        Stop monitoring and return average and peak CPU RSS memory.
        """
        if not self._running:
            return 0.0, 0.0

        self._stop_event.set()

        if self._thread is not None:
            self._thread.join()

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
# 6. GPU memory measurement
# ============================================================

def prepare_device_measurement(gcn_device: str) -> str:
    """
    Prepare GPU memory measurement when GCN_device="GPU".
    """
    device_upper = gcn_device.upper()

    if device_upper not in {"GPU", "CPU"}:
        raise ValueError(
            "GCN_DEVICE must be either 'GPU' or 'CPU'."
        )

    if device_upper == "CPU":
        return "cpu"

    if not torch.cuda.is_available():
        raise RuntimeError(
            "GCN_DEVICE='GPU', but torch.cuda.is_available() is False."
        )

    torch.cuda.set_device(0)
    torch.cuda.synchronize(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    return f"cuda:0 ({torch.cuda.get_device_name(0)})"


def get_peak_gpu_memory_mb(gcn_device: str) -> float:
    """
    Return peak PyTorch CUDA reserved memory in MB.
    """
    if (
        gcn_device.upper() != "GPU"
        or not torch.cuda.is_available()
    ):
        return 0.0

    torch.cuda.synchronize(0)

    peak_gpu_bytes = torch.cuda.max_memory_reserved(0)

    return float(
        peak_gpu_bytes / (1024 ** 2)
    )


# ============================================================
# 7. Configuration and input validation
# ============================================================

def check_dataset_config(config: dict) -> None:
    """
    Validate the real-dataset configuration and required files.
    """
    required_config_keys = [
        "name",
        "sc_data_dir",
        "st_data_dir",
    ]

    for key in required_config_keys:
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

    if not os.path.isdir(config["sc_data_dir"]):
        raise NotADirectoryError(
            "The STdGCN sc_data directory does not exist:\n"
            f"{config['sc_data_dir']}"
        )

    if not os.path.isdir(config["st_data_dir"]):
        raise NotADirectoryError(
            "The STdGCN ST_data directory does not exist:\n"
            f"{config['st_data_dir']}"
        )

    required_files = [
        os.path.join(
            config["sc_data_dir"],
            "sc_data.tsv",
        ),
        os.path.join(
            config["sc_data_dir"],
            "sc_label.tsv",
        ),
        os.path.join(
            config["st_data_dir"],
            "ST_data.tsv",
        ),
        os.path.join(
            config["st_data_dir"],
            "coordinates.csv",
        ),
    ]

    missing_files = [
        path
        for path in required_files
        if not os.path.isfile(path)
    ]

    if missing_files:
        raise FileNotFoundError(
            "The following required STdGCN input files "
            "were not found:\n"
            + "\n".join(missing_files)
        )


def validate_prediction_file(
    prediction_path: str,
) -> tuple[int, int]:
    """
    Read and validate STdGCN's generated predict_result.csv.

    The file remains inside a temporary directory and is deleted after
    the benchmark finishes.
    """
    if not os.path.isfile(prediction_path):
        raise FileNotFoundError(
            "STdGCN did not generate the expected prediction file:\n"
            f"{prediction_path}"
        )

    prediction_df = pd.read_csv(
        prediction_path,
        index_col=0,
    )

    prediction_df = prediction_df.apply(
        pd.to_numeric,
        errors="coerce",
    )

    prediction_values = prediction_df.to_numpy(
        dtype=np.float64
    )

    if prediction_values.ndim != 2:
        raise ValueError(
            "The STdGCN prediction must be two-dimensional."
        )

    if prediction_values.shape[0] == 0:
        raise ValueError(
            "The STdGCN prediction contains no spatial spots."
        )

    if prediction_values.shape[1] == 0:
        raise ValueError(
            "The STdGCN prediction contains no cell types."
        )

    if not np.isfinite(prediction_values).all():
        invalid_count = int(
            np.size(prediction_values)
            - np.isfinite(prediction_values).sum()
        )

        raise ValueError(
            "The STdGCN prediction contains "
            f"{invalid_count} NaN or infinite values."
        )

    return (
        int(prediction_values.shape[0]),
        int(prediction_values.shape[1]),
    )


# ============================================================
# 8. STdGCN benchmark worker
# ============================================================

def benchmark_stdgcn_real_dataset(
    config: dict,
    result_queue,
) -> None:
    """
    Run STdGCN once on one specified real dataset.

    All generated files are written to a temporary directory.
    """
    memory_monitor = None

    try:
        check_dataset_config(config)
        set_global_seed(SEED)

        dataset_name = config["name"]
        sc_data_dir = config["sc_data_dir"]
        st_data_dir = config["st_data_dir"]

        parameter_sets = get_parameter_sets(
            PARAM_MODE
        )

        pseudo_parameters = parameter_sets[
            "pseudo_spot_simulation_paras"
        ]

        gcn_parameters = parameter_sets[
            "GCN_paras"
        ]

        gc.collect()

        device_description = prepare_device_measurement(
            GCN_DEVICE
        )

        print()
        print("=" * 96)
        print(
            f"Running STdGCN on real dataset: "
            f"{dataset_name}"
        )
        print(f"Random seed             : {SEED}")
        print(f"Parameter mode          : {PARAM_MODE}")
        print(f"Requested GCN device    : {GCN_DEVICE}")
        print(f"Available device        : {device_description}")
        print(f"sc_data directory       : {sc_data_dir}")
        print(f"ST_data directory       : {st_data_dir}")
        print(f"Pseudo-spots            : {pseudo_parameters['spot_num']}")
        print(f"GCN maximum epochs      : {gcn_parameters['epoch_n']}")
        print(f"CPU jobs                : {N_JOBS}")
        print("=" * 96)

        # --------------------------------------------------------
        # All STdGCN output is written to a temporary directory.
        # --------------------------------------------------------
        with tempfile.TemporaryDirectory(
            prefix="stdgcn_benchmark_"
        ) as temporary_output_dir:

            paths = {
                "sc_path": sc_data_dir,
                "ST_path": st_data_dir,
                "output_path": temporary_output_dir,
            }

            print()
            print("-" * 96)
            print("Starting STdGCN")
            print("-" * 96)

            # ----------------------------------------------------
            # Begin complete method measurement.
            #
            # This includes input reading performed inside
            # run_STdGCN, pseudo-spot generation, graph
            # construction, training and prediction.
            # ----------------------------------------------------
            memory_monitor = CPUMemoryMonitor(
                interval=CPU_MEMORY_SAMPLE_INTERVAL
            )

            memory_monitor.start()

            start_time = time.perf_counter()

            # Reset the seed immediately before the main method call.
            set_global_seed(SEED)

            results = run_STdGCN(
                paths,
                load_test_groundtruth=False,
                use_marker_genes=True,
                external_genes=False,

                find_marker_genes_paras=parameter_sets[
                    "find_marker_genes_paras"
                ],

                # Generate pseudo-spots during this benchmark.
                generate_new_pseudo_spots=True,

                pseudo_spot_simulation_paras=parameter_sets[
                    "pseudo_spot_simulation_paras"
                ],

                data_normalization_paras=parameter_sets[
                    "data_normalization_paras"
                ],

                integration_for_adj_paras=parameter_sets[
                    "integration_for_adj_paras"
                ],

                inter_exp_adj_paras=parameter_sets[
                    "inter_exp_adj_paras"
                ],

                spatial_adj_paras=parameter_sets[
                    "spatial_adj_paras"
                ],

                real_intra_exp_adj_paras=parameter_sets[
                    "real_intra_exp_adj_paras"
                ],

                pseudo_intra_exp_adj_paras=parameter_sets[
                    "pseudo_intra_exp_adj_paras"
                ],

                integration_for_feature_paras=parameter_sets[
                    "integration_for_feature_paras"
                ],

                GCN_paras=parameter_sets[
                    "GCN_paras"
                ],

                fraction_pie_plot=False,
                cell_type_distribution_plot=False,
                n_jobs=N_JOBS,
                GCN_device=GCN_DEVICE,
            )

            # Wait for all asynchronous CUDA operations before
            # stopping the timer.
            if (
                GCN_DEVICE.upper() == "GPU"
                and torch.cuda.is_available()
            ):
                torch.cuda.synchronize(0)

            elapsed_time = (
                time.perf_counter() - start_time
            )

            (
                average_cpu_memory_mb,
                peak_cpu_memory_mb,
            ) = memory_monitor.stop()

            peak_gpu_memory_mb = (
                get_peak_gpu_memory_mb(
                    GCN_DEVICE
                )
            )

            # ----------------------------------------------------
            # Validate the prediction generated by STdGCN.
            # ----------------------------------------------------
            prediction_path = os.path.join(
                temporary_output_dir,
                "predict_result.csv",
            )

            (
                prediction_rows,
                prediction_columns,
            ) = validate_prediction_file(
                prediction_path
            )

            returned_result_type = type(
                results
            ).__name__

            # No results.write_h5ad().
            # No shutil.copy().
            # No permanent CSV output.
            # The complete temporary directory is deleted when
            # this block finishes.

        result_queue.put(
            {
                "success": True,
                "dataset": dataset_name,
                "method": "STdGCN",
                "seed": SEED,
                "parameter_mode": PARAM_MODE,
                "gcn_device": GCN_DEVICE,
                "device_description": device_description,

                "time_seconds": elapsed_time,
                "memory_mb": average_cpu_memory_mb,
                "peak_memory_mb": peak_cpu_memory_mb,
                "gpu_memory_mb": peak_gpu_memory_mb,

                "prediction_rows": prediction_rows,
                "prediction_columns": prediction_columns,
                "returned_result_type": returned_result_type,

                "pseudo_spots": int(
                    pseudo_parameters["spot_num"]
                ),
                "min_cells_per_pseudo_spot": int(
                    pseudo_parameters[
                        "min_cell_num_in_spot"
                    ]
                ),
                "max_cells_per_pseudo_spot": int(
                    pseudo_parameters[
                        "max_cell_num_in_spot"
                    ]
                ),
                "max_celltypes_per_pseudo_spot": int(
                    pseudo_parameters[
                        "max_cell_types_in_spot"
                    ]
                ),

                "gcn_epochs": int(
                    gcn_parameters["epoch_n"]
                ),
                "gcn_dimension": int(
                    gcn_parameters["dim"]
                ),
                "gcn_learning_rate": float(
                    gcn_parameters[
                        "learning_rate_SGD"
                    ]
                ),
                "gcn_early_stopping_patience": int(
                    gcn_parameters[
                        "early_stopping_patience"
                    ]
                ),
            }
        )

        del results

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
                "method": "STdGCN",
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
    Run one STdGCN benchmark in a fresh spawned subprocess.
    """
    context = mp.get_context("spawn")

    result_queue = context.Queue()

    process = context.Process(
        target=benchmark_stdgcn_real_dataset,
        args=(
            config,
            result_queue,
        ),
    )

    process.start()
    process.join()

    try:
        result = result_queue.get(
            timeout=10
        )

    except Empty:
        result = {
            "success": False,
            "dataset": config.get(
                "name",
                "unknown_real_dataset",
            ),
            "method": "STdGCN",
            "seed": SEED,
            "error": (
                "The STdGCN subprocess exited without returning "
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
    Print the STdGCN computational-cost result.
    """
    print()

    if not result["success"]:
        print("=" * 96)
        print(
            f"STdGCN benchmark failed: "
            f"{result['dataset']}"
        )
        print("=" * 96)

        print(f"Error: {result['error']}")

        if result.get("traceback"):
            print()
            print(result["traceback"])

        return

    print("=" * 96)
    print("STdGCN computational-cost result")
    print(
        "Time is reported in seconds; "
        "memory values are reported in MB."
    )
    print("=" * 96)

    print(
        f"{'Dataset':<24}"
        f"{'Method':<14}"
        f"{'Time':>14}"
        f"{'Mem.':>14}"
        f"{'Peak':>14}"
        f"{'GPU':>14}"
    )

    print("-" * 96)

    print(
        f"{result['dataset']:<24}"
        f"{result['method']:<14}"
        f"{result['time_seconds']:>14.2f}"
        f"{result['memory_mb']:>14.2f}"
        f"{result['peak_memory_mb']:>14.2f}"
        f"{result['gpu_memory_mb']:>14.2f}"
    )

    print("=" * 96)

    print()
    print("Additional information")
    print("-" * 96)

    print(
        f"Random seed                    : "
        f"{result['seed']}"
    )

    print(
        f"Parameter mode                 : "
        f"{result['parameter_mode']}"
    )

    print(
        f"Requested GCN device           : "
        f"{result['gcn_device']}"
    )

    print(
        f"Available device               : "
        f"{result['device_description']}"
    )

    print(
        f"Pseudo-spots                   : "
        f"{result['pseudo_spots']}"
    )

    print(
        f"Cells per pseudo-spot          : "
        f"{result['min_cells_per_pseudo_spot']}--"
        f"{result['max_cells_per_pseudo_spot']}"
    )

    print(
        f"Maximum cell types per spot    : "
        f"{result['max_celltypes_per_pseudo_spot']}"
    )

    print(
        f"GCN maximum epochs             : "
        f"{result['gcn_epochs']}"
    )

    print(
        f"GCN hidden dimension           : "
        f"{result['gcn_dimension']}"
    )

    print(
        f"GCN learning rate              : "
        f"{result['gcn_learning_rate']}"
    )

    print(
        f"GCN early-stopping patience    : "
        f"{result['gcn_early_stopping_patience']}"
    )

    print(
        f"Prediction shape               : "
        f"{result['prediction_rows']} × "
        f"{result['prediction_columns']}"
    )

    print(
        f"run_STdGCN returned object type: "
        f"{result['returned_result_type']}"
    )

    print()
    print("Metric definitions")
    print("-" * 96)

    print(
        "Time : prepared-input loading + marker selection + "
        "pseudo-spot generation + graph construction + "
        "GCN training + prediction"
    )

    print(
        "Mem. : average CPU RSS memory sampled during "
        "the complete STdGCN run"
    )

    print(
        "Peak : peak CPU RSS memory sampled during "
        "the complete STdGCN run"
    )

    print(
        "GPU  : peak PyTorch CUDA reserved memory during "
        "the complete STdGCN run"
    )

    print()
    print(
        "Note: the reported cost excludes the upstream conversion "
        "from AnnData files to the STdGCN TSV/CSV input files."
    )


# ============================================================
# 11. Main
# ============================================================

def main() -> None:
    """
    Run STdGCN only on the dataset specified in
    REAL_DATASET_CONFIG.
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