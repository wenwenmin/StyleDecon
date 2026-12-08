import os
import random
from collections import defaultdict
from typing import List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import issparse
from tqdm import tqdm


class GradientReversalLayer(torch.autograd.Function):
    """Gradient reversal layer used for domain-adversarial content alignment."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return grad_output.neg() * ctx.alpha, None


class DomainDiscriminator(nn.Module):

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(64, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        init_linear_layers(self)

    def forward(self, x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        x = GradientReversalLayer.apply(x, alpha)
        return self.layer(x)


def init_linear_layers(module: nn.Module) -> None:

    for layer in module.modules():
        if isinstance(layer, nn.Linear):
            nn.init.kaiming_normal_(
                layer.weight.data,
                mode="fan_in",
                nonlinearity="leaky_relu",
                a=0.2,
            )
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)


def gram_matrix(style_feature: torch.Tensor) -> torch.Tensor:

    batch_size, feature_dim = style_feature.shape
    style_feature = style_feature.reshape(batch_size, feature_dim)
    return torch.mm(style_feature.t(), style_feature).div(batch_size)


class ContentEncoder(nn.Module):

    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.LayerNorm(latent_dim),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        init_linear_layers(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class StyleEncoder(nn.Module):

    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.LayerNorm(hidden_dim),
        )
        self.layer2 = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.LayerNorm(latent_dim),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        init_linear_layers(self)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        style_feature_l1 = self.layer1(x)
        style_embedding = self.layer2(style_feature_l1)
        return style_embedding, [style_feature_l1, style_embedding]


class FusionDecoder(nn.Module):

    def __init__(self, content_dim: int, style_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.layer_hidden = nn.Sequential(
            nn.Linear(content_dim + style_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.LayerNorm(hidden_dim),
        )
        self.layer_out = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.Softplus(),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        init_linear_layers(self)

    def forward(
        self,
        z_content: torch.Tensor,
        z_style: torch.Tensor,
        content_scale: torch.Tensor | float = 1.0,
    ) -> torch.Tensor:
        z = torch.cat([z_content * content_scale, z_style], dim=1)
        return self.layer_out(self.layer_hidden(z))


class TaskPredictor(nn.Module):

    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        hidden_dim = 64
        self.layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        init_linear_layers(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


class StyleDeconModel(nn.Module):
    """StyleDecon model for reference-guided ST cell-type deconvolution."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        outdir: str,
        seed: int = 2021,
        hidden_dim: int = 512,
        latent_dim: int = 256,
        mask_ratio: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.outdir = outdir
        self.seed = seed
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.mask_ratio = mask_ratio

        os.makedirs(self.outdir, exist_ok=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(self.device)
        self._set_seed(self.seed)

        self.content_encoder = ContentEncoder(input_dim, hidden_dim, latent_dim).to(self.device)
        self.style_encoder = StyleEncoder(input_dim, hidden_dim, latent_dim).to(self.device)
        self.decoder = FusionDecoder(latent_dim, latent_dim, 1024, input_dim).to(self.device)
        self.deconvolution_predictor = TaskPredictor(latent_dim, num_classes).to(self.device)
        self.domain_discriminator = DomainDiscriminator(latent_dim).to(self.device)

        self.w_ps_to_st = nn.Parameter(torch.tensor(1.0, device=self.device))
        self.w_st_to_ps = nn.Parameter(torch.tensor(1.0, device=self.device))

        self.mse_loss = nn.MSELoss().to(self.device)
        self.bce_loss = nn.BCEWithLogitsLoss().to(self.device)
        self.kl_loss_fn = nn.KLDivLoss(reduction="batchmean").to(self.device)

        self.x_ps: Optional[torch.Tensor] = None
        self.y_ps: Optional[torch.Tensor] = None
        self.x_st: Optional[torch.Tensor] = None
        self.st_index = None
        self.labels = [f"Class_{i}" for i in range(num_classes)]
        self.history = defaultdict(list)

    def _set_seed(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        cudnn.deterministic = True
        cudnn.benchmark = False

    @staticmethod
    def _extract_matrix(data) -> np.ndarray:
        if hasattr(data, "X"):
            x = data.X
            if issparse(x):
                x = x.toarray()
            return np.asarray(x)
        if hasattr(data, "values"):
            return np.asarray(data.values)
        return np.asarray(data)

    @staticmethod
    def _get_index(data):
        if hasattr(data, "obs_names"):
            return data.obs_names
        if hasattr(data, "index"):
            return data.index
        return None

    def _prepare_label_matrix(
        self,
        pseudo_spot_label,
        reference_columns: Optional[Sequence[str]] = None,
    ) -> Tuple[torch.Tensor, Optional[List[str]]]:
        if isinstance(pseudo_spot_label, pd.DataFrame):
            if reference_columns is not None:
                missing = [c for c in reference_columns if c not in pseudo_spot_label.columns]
                if missing:
                    raise ValueError(f"Pseudo-spot label is missing columns: {missing[:5]}")
                pseudo_spot_label = pseudo_spot_label.loc[:, reference_columns]
            y = pseudo_spot_label.values.astype(np.float32)
            label_names = list(pseudo_spot_label.columns)
        else:
            y = np.asarray(pseudo_spot_label)
            label_names = list(reference_columns) if reference_columns is not None else None

            if y.ndim == 1:
                if y.dtype.kind in {"U", "S", "O"}:
                    unique_names = label_names if label_names is not None else sorted(pd.unique(y).tolist())
                    mapping = {name: i for i, name in enumerate(unique_names)}
                    y_int = np.array([mapping[v] for v in y], dtype=np.int64)
                    y = np.eye(len(unique_names), dtype=np.float32)[y_int]
                    label_names = list(unique_names)
                else:
                    y_int = y.astype(np.int64)
                    y = np.eye(self.num_classes, dtype=np.float32)[y_int]
                    if label_names is None:
                        label_names = [f"Class_{i}" for i in range(self.num_classes)]
            else:
                y = y.astype(np.float32)
                if label_names is None:
                    label_names = [f"Class_{i}" for i in range(y.shape[1])]

        if y.ndim != 2:
            raise ValueError("Pseudo-spot label must be a 1D class vector or a 2D composition matrix.")
        if y.shape[1] != self.num_classes:
            raise ValueError(f"Label class number {y.shape[1]} != num_classes {self.num_classes}")

        y = y / (y.sum(axis=1, keepdims=True) + 1e-8)
        return torch.as_tensor(y, dtype=torch.float32, device=self.device), label_names

    def prepare_data(self, pseudo_spot_data, pseudo_spot_label, target_st_data) -> None:
        if hasattr(pseudo_spot_data, "columns") and hasattr(target_st_data, "columns"):
            if list(pseudo_spot_data.columns) != list(target_st_data.columns):
                raise ValueError("pseudo_spot_data and target_st_data gene columns are not in the same order.")

        raw_ps = self._extract_matrix(pseudo_spot_data).astype(np.float32)
        raw_st = self._extract_matrix(target_st_data).astype(np.float32)
        if raw_ps.shape[1] != self.input_dim or raw_st.shape[1] != self.input_dim:
            raise ValueError(
                "Input dimension mismatch: "
                f"pseudo_spot_data={raw_ps.shape[1]}, target_st_data={raw_st.shape[1]}, input_dim={self.input_dim}"
            )

        self.x_ps = torch.as_tensor(raw_ps, dtype=torch.float32, device=self.device)
        self.y_ps, label_names = self._prepare_label_matrix(pseudo_spot_label)
        self.labels = label_names if label_names is not None else self.labels

        if self.x_ps.shape[0] != self.y_ps.shape[0]:
            raise ValueError(f"Pseudo-spot rows {self.x_ps.shape[0]} != pseudo-spot labels {self.y_ps.shape[0]}")

        self.x_st = torch.as_tensor(raw_st, dtype=torch.float32, device=self.device)
        self.st_index = self._get_index(target_st_data)

    def mask_genes(self, X: torch.Tensor, mask_ratio: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """Randomly mask a fixed proportion of genes in each pseudo-spot or ST spot."""

        if mask_ratio < 0 or mask_ratio >= 1:
            raise ValueError("mask_ratio must be in [0, 1).")

        n_spots, n_genes = X.shape
        n_mask = int(round(mask_ratio * n_genes))
        mask = torch.zeros((n_spots, n_genes), dtype=torch.bool, device=X.device)

        if n_mask <= 0:
            return X.clone(), mask

        random_score = torch.rand((n_spots, n_genes), device=X.device)
        mask_idx = torch.topk(random_score, k=n_mask, dim=1, largest=True).indices
        mask.scatter_(1, mask_idx, True)

        masked_X = X.clone()
        masked_X[mask] = 0
        actual_mask_ratio = n_mask / float(n_genes)
        masked_X = masked_X / (1.0 - actual_mask_ratio)
        return masked_X, mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.deconvolution_predictor(self.content_encoder(x))
        return F.softmax(logits, dim=1)

    def predict_st_composition(self) -> pd.DataFrame:
        if self.x_st is None:
            raise RuntimeError("Target ST data have not been prepared. Call prepare_data() or train_model() first.")

        self.eval()
        print("Start predicting ST cell-type compositions...")
        with torch.no_grad():
            predictions = self.forward(self.x_st).cpu().numpy()

        prediction_df = pd.DataFrame(predictions, columns=self.labels)
        if self.st_index is not None and len(self.st_index) == len(predictions):
            prediction_df.index = self.st_index
            prediction_df.index.name = "SpotID"
        return prediction_df

    def _kl_deconvolution_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_prob = F.log_softmax(logits, dim=1)
        return self.kl_loss_fn(log_prob, target)

    def _masked_mse_loss(self, prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if mask.any():
            return self.mse_loss(prediction[mask], target[mask])
        return torch.zeros((), dtype=prediction.dtype, device=prediction.device)

    def save_checkpoint(self, filename: str = "model_final.pth") -> None:
        torch.save(self.state_dict(), os.path.join(self.outdir, filename))

    def plot_loss_curves(self, filename: str = "loss_curves.png") -> None:
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        if self.history["stage1_rec"]:
            plt.plot(self.history["stage1_rec"], label="L_rec")
            plt.plot(self.history["stage1_content"], label="L_cont")
            plt.plot(self.history["stage1_style"], label="L_style")
            plt.plot(self.history["stage1_consist"], label="L_consist")
            plt.plot(self.history["stage1_adv"], label="L_adv")
            plt.legend()
            plt.title("Content-Style Adaptation Losses")

        plt.subplot(1, 2, 2)
        if self.history["stage2_task"]:
            plt.plot(self.history["stage2_task"], label="L_task", linewidth=2)
            plt.plot(self.history["stage2_total"], label="Total", linestyle="--")
            plt.legend()
            plt.title("Cell-Type Deconvolution Loss")

        plt.tight_layout()
        plt.savefig(os.path.join(self.outdir, filename), dpi=300)
        plt.close()

    def content_guided_style_transfer(
        self,
        z_content_query: torch.Tensor,
        z_content_key_bank: torch.Tensor,
        z_style_value_bank: torch.Tensor,
        style_feature_value_bank_list: List[torch.Tensor],
        top_k: int = 5,
        temp: float = 0.1,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if temp <= 0:
            raise ValueError("temp must be positive.")

        sim_matrix = torch.matmul(
            F.normalize(z_content_query, dim=-1),
            F.normalize(z_content_key_bank.detach(), dim=-1).t(),
        )
        actual_k = min(top_k, sim_matrix.size(-1))
        topk_vals, topk_indices = torch.topk(sim_matrix, actual_k, dim=-1)

        topk_masked_sim = torch.full_like(sim_matrix, float("-inf"))
        topk_masked_sim.scatter_(-1, topk_indices, topk_vals)
        attention_weights = F.softmax(topk_masked_sim / temp, dim=-1)

        transferred_style_embedding = torch.matmul(attention_weights, z_style_value_bank)
        transferred_style_feature_list = [
            torch.matmul(attention_weights, style_feature) for style_feature in style_feature_value_bank_list
        ]
        return transferred_style_embedding, transferred_style_feature_list, attention_weights

    def train_model(
        self,
        pseudo_spot_data,
        pseudo_spot_label,
        target_st_data,
        epochs: int = 800,
        lr: float = 1e-3,
        top_k: int = 5,
        lambda_recon: float = 1.0,
        lambda_cont: float = 1.0,
        lambda_style: float = 1.0,
        lambda_consist: float = 1.0,
        lambda_adv: float = 0.1,
        is_tuning: bool = False,
    ) -> float:
        if epochs <= 0:
            raise ValueError("epochs must be a positive integer.")

        self.history.clear()
        self.prepare_data(pseudo_spot_data, pseudo_spot_label, target_st_data)

        if not is_tuning:
            print(f"Initializing full-batch StyleDecon training on device: {self.device}")

        optimizer_adaptation = torch.optim.Adam(
            list(self.content_encoder.parameters())
            + list(self.style_encoder.parameters())
            + list(self.decoder.parameters())
            + list(self.domain_discriminator.parameters())
            + [self.w_ps_to_st, self.w_st_to_ps],
            lr=lr,
        )
        optimizer_deconvolution = torch.optim.Adam(
            [
                {"params": self.deconvolution_predictor.parameters(), "lr": lr},
                {"params": self.content_encoder.parameters(), "lr": lr},
            ]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer_deconvolution,
            T_max=epochs,
            eta_min=1e-5,
        )

        style_ratio = (self.hidden_dim / self.latent_dim) ** 2
        style_weights = [1.0, style_ratio]
        progress_bar = range(epochs) if is_tuning else tqdm(range(epochs), desc="Training", unit="epoch")

        for epoch in progress_bar:
            self.train()

            x_ps_masked, mask_ps = self.mask_genes(self.x_ps, self.mask_ratio)
            x_st_masked, mask_st = self.mask_genes(self.x_st, self.mask_ratio)

            z_content_ps = self.content_encoder(x_ps_masked)
            z_style_ps, style_feature_ps_list = self.style_encoder(self.x_ps)
            z_content_st = self.content_encoder(x_st_masked)
            z_style_st, style_feature_st_list = self.style_encoder(self.x_st)

            x_ps_rec = self.decoder(z_content_ps, z_style_ps)
            x_st_rec = self.decoder(z_content_st, z_style_st)
            l_recon = self._masked_mse_loss(x_ps_rec, self.x_ps, mask_ps) + self._masked_mse_loss(
                x_st_rec,
                self.x_st,
                mask_st,
            )

            z_style_st_transfer, style_feature_st_transfer_list, _ = self.content_guided_style_transfer(
                z_content_query=z_content_ps,
                z_content_key_bank=z_content_st,
                z_style_value_bank=z_style_st,
                style_feature_value_bank_list=style_feature_st_list,
                top_k=top_k,
            )
            z_style_ps_transfer, style_feature_ps_transfer_list, _ = self.content_guided_style_transfer(
                z_content_query=z_content_st,
                z_content_key_bank=z_content_ps,
                z_style_value_bank=z_style_ps,
                style_feature_value_bank_list=style_feature_ps_list,
                top_k=top_k,
            )

            x_ps_to_st = self.decoder(z_content_ps, z_style_st_transfer, content_scale=self.w_ps_to_st)
            l_content_ps_to_st = self.mse_loss(self.content_encoder(x_ps_to_st), z_content_ps.detach())
            z_style_ps_to_st, style_feature_ps_to_st_list = self.style_encoder(x_ps_to_st)

            l_style_ps_to_st = torch.zeros((), dtype=x_ps_to_st.dtype, device=self.device)
            for i, (fake_feature, target_feature) in enumerate(
                zip(style_feature_ps_to_st_list, style_feature_st_transfer_list)
            ):
                l_style_ps_to_st = l_style_ps_to_st + style_weights[i] * self.mse_loss(
                    gram_matrix(fake_feature),
                    gram_matrix(target_feature.detach()),
                )

            x_st_to_ps = self.decoder(z_content_st, z_style_ps_transfer, content_scale=self.w_st_to_ps)
            l_content_st_to_ps = self.mse_loss(self.content_encoder(x_st_to_ps), z_content_st.detach())
            z_style_st_to_ps, style_feature_st_to_ps_list = self.style_encoder(x_st_to_ps)

            l_style_st_to_ps = torch.zeros((), dtype=x_st_to_ps.dtype, device=self.device)
            for i, (fake_feature, target_feature) in enumerate(
                zip(style_feature_st_to_ps_list, style_feature_ps_transfer_list)
            ):
                l_style_st_to_ps = l_style_st_to_ps + style_weights[i] * self.mse_loss(
                    gram_matrix(fake_feature),
                    gram_matrix(target_feature.detach()),
                )

            l_cont = 0.5 * (l_content_ps_to_st + l_content_st_to_ps)
            l_style = 0.5 * (l_style_ps_to_st + l_style_st_to_ps)
            l_consist = 0.5 * (
                self.mse_loss(z_style_ps_to_st, z_style_st_transfer.detach())
                + self.mse_loss(z_style_st_to_ps, z_style_ps_transfer.detach())
            )

            p = float(epoch) / max(epochs, 1)
            alpha = 2.0 / (1.0 + np.exp(-2 * p)) - 1.0
            domain_logits_ps = self.domain_discriminator(z_content_ps.reshape(z_content_ps.size(0), -1), alpha)
            domain_logits_st = self.domain_discriminator(z_content_st.reshape(z_content_st.size(0), -1), alpha)
            l_adv = 0.5 * (
                self.bce_loss(domain_logits_ps, torch.ones_like(domain_logits_ps))
                + self.bce_loss(domain_logits_st, torch.zeros_like(domain_logits_st))
            )

            loss_adaptation = (
                lambda_recon * l_recon
                + lambda_cont * l_cont
                + lambda_style * l_style
                + lambda_consist * l_consist
                + lambda_adv * l_adv
            )

            optimizer_adaptation.zero_grad(set_to_none=True)
            loss_adaptation.backward()
            optimizer_adaptation.step()

            z_content_ps_orig = self.content_encoder(self.x_ps)
            logits_ps = self.deconvolution_predictor(z_content_ps_orig)
            loss_task = self._kl_deconvolution_loss(logits_ps, self.y_ps)

            optimizer_deconvolution.zero_grad(set_to_none=True)
            loss_task.backward()
            optimizer_deconvolution.step()
            scheduler.step()

            self.history["stage2_task"].append(float(loss_task.item()))
            self.history["stage2_total"].append(float(loss_task.item()))

            if not is_tuning:
                self.history["stage1_rec"].append(float(l_recon.item()))
                self.history["stage1_content"].append(float(l_cont.item()))
                self.history["stage1_style"].append(float(l_style.item()))
                self.history["stage1_consist"].append(float(l_consist.item()))
                self.history["stage1_adv"].append(float(l_adv.item()))

                if epoch % 10 == 0:
                    progress_bar.set_postfix(
                        {
                            "L_adapt": f"{loss_adaptation.item():.2f}",
                            "L_task": f"{loss_task.item():.4f}",
                            "L_rec": f"{l_recon.item():.3f}",
                            "L_adv": f"{l_adv.item():.3f}",
                        }
                    )

        final_loss = float(np.mean(self.history["stage2_total"][-10:]))

        if not is_tuning:
            print("StyleDecon training finished.")
            print(f"Final cell-type deconvolution training loss: {final_loss:.4f}")
            self.save_checkpoint("model_final.pth")
            self.plot_loss_curves("final_training_curves.png")

        return final_loss
