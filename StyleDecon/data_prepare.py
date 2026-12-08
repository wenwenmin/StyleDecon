import os

import numpy as np
import torch
from scipy.sparse import csr_matrix
import numba
import logging
import random
import simulation_st
from utils import *

def data_prepare(
    sc_ad,
    st_ad,
    celltype_key,
    h5ad_file_path,
    data_file_path,
    deg_method:str='wilcoxon',
    n_top_markers:int=200,
    n_top_hvg:int=None,
    log2fc_min=0.5,
    pval_cutoff=0.01,
    pct_diff=None,
    pct_min=0.1,
    sm_size:int=10000,
    # sm_size:int=20000
    cell_counts=None,
    clusters_mean=None,
    cells_mean=10,
    cells_min=1,
    cells_max=20,
    cell_sample_counts=None,
    cluster_sample_counts=None,
    ncell_sample_list=None,
    cluster_sample_list=None,
    n_threads=4,
        #seed=42,82
    seed=42,

):
    print('Setting global seed:', seed)
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    simulation_st.numba_set_seed(seed)
    numba.set_num_threads(n_threads)

    sc_ad = normalized_data(sc_ad, target_sum=1e4)
    st_ad = normalized_data(st_ad, target_sum=1e4)
    print("原始st的形状：",st_ad.shape)
    sc_ad, st_ad = filter_model_genes(
        sc_ad,
        st_ad,
        celltype_key=celltype_key,
        deg_method=deg_method,
        n_top_markers=n_top_markers,
        n_top_hvg=n_top_hvg,
        log2fc_min=log2fc_min,
        pval_cutoff=pval_cutoff,
        pct_diff=pct_diff,
        pct_min=pct_min
    )
    print("筛选后st的形状：", st_ad.shape)
    """产生模拟数据并进行下采样"""
    sm_ad =generate_sm_stdata(sc_ad,num_sample=sm_size,celltype_key=celltype_key,n_threads=n_threads,cell_counts=cell_counts,clusters_mean=clusters_mean,cells_mean=cells_mean,
                             cells_min=cells_min,cells_max=cells_max,cell_sample_counts=cell_sample_counts,cluster_sample_counts=cluster_sample_counts,
                             ncell_sample_list=ncell_sample_list,cluster_sample_list=cluster_sample_list)

    downsample_sm_spot_counts(sm_ad,st_ad,n_threads=n_threads)
    os.makedirs(h5ad_file_path, exist_ok=True)
    sc_adcopy = sc_ad
    if 'cluster_p_balance' in sc_adcopy.uns:
        del sc_adcopy.uns['cluster_p_balance']
        del sc_adcopy.uns['cluster_p_sqrt']
        del sc_adcopy.uns['cluster_p_unbalance']
    """将scdata和stdata进行预处理后存储，以便其他Baselines使用"""
    sc_adcopy.write_h5ad(data_file_path + '/Scdata_filter.h5ad')
    sm_ad.write_h5ad(data_file_path + '/Sm_STdata_filter.h5ad')
    st_ad.write_h5ad(data_file_path + '/Real_STdata_filter.h5ad')


