from collections import Counter

import anndata
import anndata as ad
import pandas as pd

from StyleDecon_model import StyleDeconModel
from data_prepare import *
import copy
import time
import anndata as ad
import os
import copy
import pandas as pd
from collections import Counter


def main(a, b, cell_key):
    for i in range(a, b):
        st_file = '/home/dgj/paper/MACD-main/MACD_github/Datasets/Real_datasets/dataset' + str(i) + '/Spatial.h5ad'
        sc_file = '/home/dgj/paper/MACD-main/MACD_github/Datasets/Real_datasets/dataset' + str(i) + '/scRNA.h5ad'
        st_data1 = ad.read_h5ad(st_file)
        sc_data1 = ad.read_h5ad(sc_file)
        sc_data = copy.deepcopy(sc_data1)
        st_data = copy.deepcopy(st_data1)
        # intermediate result
        datafile = '/home/dgj/paper/MACD-main/MACD_github/StyleDecon/Results/Real_dataset' + str(i)
        # Deconvolution result
        outfile = '/home/dgj/paper/MACD-main/MACD_github/StyleDecon/Results/Real_dataset' + str(i)
        if not os.path.exists(outfile):
            os.makedirs(outfile)
        if not os.path.exists(datafile):
            os.makedirs(datafile)

        """数据处理"""
        data_prepare(sc_ad=sc_data, st_ad=st_data, celltype_key=cell_key,
                     h5ad_file_path=outfile, data_file_path=datafile)

        real_sc_adata = anndata.read_h5ad(datafile + '/Scdata_filter.h5ad')
        sm_data = anndata.read_h5ad(datafile + '/Sm_STdata_filter.h5ad')
        st_data = anndata.read_h5ad(datafile + '/Real_STdata_filter.h5ad')
        print(real_sc_adata.shape, sm_data.shape, st_data.shape)

        sm_label = sm_data.obsm['label']
        count_ct_dict = Counter(list(real_sc_adata.obs[cell_key]))
        celltypenum = len(count_ct_dict)
        start_time = time.time()  # 记录开始时间
        print("------Start Running Stage------")
        model = StyleDeconModel(
            input_dim=sm_data.shape[1],
            num_classes=sm_label.shape[1],
            # mask_ratio=0.15,
            mask_ratio = 0.3,
            seed=42,
            outdir=outfile
            )

        model.train_model(
            pseudo_spot_data=sm_data,
            pseudo_spot_label=sm_label,
            target_st_data=st_data,
            epochs = 200,
            lr = 0.001,
            top_k = 4,
            lambda_recon=0.58,
            lambda_cont=0.43,
            lambda_style=1.49,
            lambda_consist=1.74,
            lambda_adv=0.76,
            is_tuning=False
            )
        
        pred_df = model.predict_st_composition()
        pred_df.columns = sm_label.columns.tolist()

        pred_df.index = st_data.obs_names

        pred_df.to_csv(outfile + '/StyleDecon_result.csv', index=True)

    end_time = time.time()  
    total_time = end_time - start_time  
    print(f"Total time taken: {total_time:.2f} seconds") 

main(2, 3, 'cell_types')