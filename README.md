# StyleDecon
**StyleDecon: Content-Style Disentangled Adaptation for Cell-Type Deconvolution in Spatial Transcriptomics**


## Overview

Cell-type deconvolution is essential for interpreting spot-resolution spatial transcriptomics (ST) data, where each measured spot contains mixed transcriptional signals from heterogeneous cell populations. Reference-based methods commonly transfer cell-type information from annotated scRNA-seq references to ST data by synthesizing pseudo-spots with known cell-type compositions. 
However, pseudo-spots generated from scRNA-seq references exhibit substantial distribution shifts from target ST profiles, causing existing methods to learn domain-entangled representations that limit cross-domain generalization.
To address this problem, we propose StyleDecon, a content-style disentangled adaptation framework for robust cell-type deconvolution in ST data. StyleDecon synthesizes composition-annotated pseudo-spots from scRNA-seq references and learns content and style embeddings to separate biological signals associated with cell-type composition from domain-specific measurement variation. It further transfers pseudo-spot supervision to target ST spots through content-guided cross-domain style transfer (CGST) and domain-adaptive content alignment, enabling composition inference from a transferable content space.
Extensive experiments on 32 simulated benchmark datasets and four real ST datasets demonstrate that StyleDecon achieves competitive overall deconvolution performance compared with representative state-of-the-art methods and produces biologically coherent spatial cell-type composition maps.

![StyleDecon](fig1.jpg)
**Figure 1:** Synthetic pseudo-spots provide composition labels but differ from target ST spots. StyleDecon disentangles composition-related content from domain-specific style and transfers pseudo-spot supervision to target ST spots for cell-type composition inference.

![StyleDecon](fig2.png)
**Figure 2:** Overview of the StyleDecon framework. (A) Stochastic pseudo-spot synthesis generates composition-annotated pseudo-spots from scRNA-seq references and calibrates library sizes to match target ST data. (B) Domain-adaptive content-style learning integrates masked reconstruction, content-guided cross-domain style transfer (CGST), and content alignment. (C) The deconvolution predictor is trained on pseudo-spot compositions. (D) The learned content encoder and predictor infer cell-type compositions for target ST spots.


Synthetic pseudo-spots are commonly used to generate cell-type composition labels for spatial transcriptomics (ST) deconvolution, but they suffer from domain mismatch with real target ST spots, limiting direct supervision.
Our approach addresses this gap by decoupling biological composition signals from dataset-specific style variations to enable effective cross-domain knowledge transfer.



## Datasets
All data used in this work are available at:  https://doi.org/10.5281/zenodo.14221635.

## Installations
- NVIDIA GPU (a single Nvidia GeForce RTX 4090).
- `pip install -r requiremnts.txt`

## Running demo
We provide demos for real ST datasets datasets as references. The [Tutorials folders](https://github.com/wenwenmin/StyleDecon/tree/main/Tutorials) includes the running results of StyleDecon on all datasets used in this study, along with the code for downstream analysis.


##  Citing
StyleDecon: Content-Style Disentangled Adaptation for Cell-Type Deconvolution in Spatial Transcriptomics, **AAAI 2027**
