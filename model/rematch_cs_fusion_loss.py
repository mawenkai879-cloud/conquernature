"""
Rematch + CS Divergence Fusion Loss

This module implements the fusion of:
1. Rematch (L2RM): Hard sample re-matching using optimal transport
2. CS Divergence: Cauchy-Schwarz divergence for distribution alignment

The fusion applies CS divergence specifically on hard samples identified by Rematch,
creating a more targeted distribution alignment mechanism.

Author: MWK
Date: 2026-03-24
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import ot
import math


class RematchCSFusionLoss(nn.Module):
    """
    Fusion of Rematch and CS Divergence for hard sample distribution alignment.
    
    This loss combines:
    1. Hard sample identification (from Rematch)
    2. Optimal transport soft matching (from Rematch)
    3. CS divergence on hard samples (new fusion)
    4. KL divergence alignment (from Rematch)
    
    Args:
        cs_sigma (float): Kernel bandwidth for CS divergence. Default: 1.0
        ot_reg (float): Entropic regularization for optimal transport. Default: 0.07
        tau (float): Temperature for softmax. Default: 0.07
        cs_weight (float): Weight for CS divergence term. Default: 0.5
        kl_weight (float): Weight for KL divergence term. Default: 0.5
    """
    
    def __init__(self, cs_sigma=1.0, ot_reg=0.07, tau=0.07, cs_weight=0.5, kl_weight=0.5):
        super(RematchCSFusionLoss, self).__init__()
        
        self.register_buffer('cs_sigma', torch.tensor(cs_sigma, dtype=torch.float32))
        self.ot_reg = ot_reg
        self.tau = tau
        self.cs_weight = cs_weight
        self.kl_weight = kl_weight
        self.epsilon = 1e-8
    
    def _compute_kernel(self, x, y):
        """
        Compute Gaussian kernel matrix K(x, y) = exp(-||x-y||²/(2σ²))
        
        Args:
            x: Tensor of shape (M, D)
            y: Tensor of shape (N, D)
            
        Returns:
            kernel_matrix: Tensor of shape (M, N)
        """
        x_square = torch.sum(x * x, dim=1, keepdim=True)
        y_square = torch.sum(y * y, dim=1, keepdim=True)
        distance = x_square + y_square.t() - 2 * torch.matmul(x, y.t())
        distance = torch.clamp(distance, min=0.0)
        kernel_matrix = torch.exp(-distance / (2 * self.cs_sigma ** 2))
        return kernel_matrix
    
    def _compute_cs_divergence(self, image_features, text_features):
        """
        Compute CS divergence for hard samples.
        
        Args:
            image_features: (N, D) - N hard image samples
            text_features: (N, D) - N hard text samples
            
        Returns:
            cs_loss: Scalar tensor
        """
        if image_features.size(0) == 0:
            return torch.tensor(0.0, device=image_features.device)
        
        M = image_features.size(0)
        N = text_features.size(0)
        
        # L2 normalize
        image_norm = F.normalize(image_features, p=2, dim=1)
        text_norm = F.normalize(text_features, p=2, dim=1)
        
        # Compute kernel matrices
        K_xx = self._compute_kernel(image_norm, image_norm)
        K_yy = self._compute_kernel(text_norm, text_norm)
        K_xy = self._compute_kernel(image_norm, text_norm)
        
        # CS Divergence with logsumexp for stability
        log_K_xx = torch.logsumexp(K_xx.flatten(), dim=0) - math.log(M * M)
        log_K_yy = torch.logsumexp(K_yy.flatten(), dim=0) - math.log(N * N)
        log_K_xy = torch.logsumexp(K_xy.flatten(), dim=0) - math.log(M * N)
        
        cs_loss = log_K_xx + log_K_yy - 2 * log_K_xy
        
        return cs_loss
    
    def forward(self, img_noisy, txt_noisy, cost_function):
        """
        Forward pass for Rematch + CS Fusion Loss.
        
        Args:
            img_noisy: (N_hard, D) - Hard image samples
            txt_noisy: (N_hard, D) - Hard text samples
            cost_function: Learned cost function for optimal transport
            
        Returns:
            loss_dict: Dictionary containing:
                - total_loss: Combined loss
                - loss_cs: CS divergence on hard samples
                - loss_kl: KL divergence alignment
                - pi: Optimal transport matrix (for visualization)
        """
        device = img_noisy.device
        
        if img_noisy.size(0) == 0:
            return {
                'total_loss': torch.tensor(0.0, device=device),
                'loss_cs': torch.tensor(0.0, device=device),
                'loss_kl': torch.tensor(0.0, device=device),
                'pi': None
            }
        
        # Step 1: Compute similarity matrix on hard samples
        sim_noisy = torch.matmul(img_noisy, txt_noisy.t())
        sim_noisy = torch.nan_to_num(sim_noisy, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Step 2: Learn cost matrix using cost function
        cost_function.eval()
        cost_noisy = cost_function(sim_noisy).detach().cpu().numpy()
        cost_noisy = np.nan_to_num(cost_noisy, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Step 3: Optimal transport to get soft matching matrix
        N = cost_noisy.shape[0]
        a = np.ones(N) / N
        b = np.ones(N) / N
        pi = ot.sinkhorn(a, b, cost_noisy, reg=self.ot_reg)
        pi = torch.from_numpy(np.nan_to_num(pi, nan=0.0, posinf=0.0, neginf=0.0)).to(device).float()
        
        # Step 4: Compute CS divergence on hard samples
        loss_cs = self._compute_cs_divergence(img_noisy, txt_noisy)
        loss_cs = torch.nan_to_num(loss_cs, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Step 5: Compute KL divergence alignment (from Rematch)
        # Soft labels from optimal transport
        pi_v2t = pi / (pi.sum(dim=1, keepdim=True) + self.epsilon)
        pi_t2v = pi / (pi.sum(dim=0, keepdim=True) + self.epsilon)
        
        # Predicted distributions from similarity
        pred_v2t = torch.softmax(sim_noisy / self.tau, dim=1)
        pred_t2v = torch.softmax(sim_noisy.t() / self.tau, dim=1)
        
        # Clamp for numerical stability
        pred_v2t = torch.clamp(torch.nan_to_num(pred_v2t, nan=0.0), min=self.epsilon)
        pred_t2v = torch.clamp(torch.nan_to_num(pred_t2v, nan=0.0), min=self.epsilon)
        pi_v2t = torch.clamp(torch.nan_to_num(pi_v2t, nan=0.0), min=self.epsilon)
        pi_t2v = torch.clamp(torch.nan_to_num(pi_t2v, nan=0.0), min=self.epsilon)
        
        # Bidirectional KL divergence
        log_pred_v2t = torch.log(pred_v2t)
        log_pred_t2v = torch.log(pred_t2v)
        log_pi_v2t = torch.log(pi_v2t + self.epsilon)
        log_pi_t2v = torch.log(pi_t2v + self.epsilon)
        
        kl_pi_pred_t2v = F.kl_div(log_pred_t2v, pi_t2v, reduction="batchmean")
        kl_pred_pi_t2v = F.kl_div(log_pi_t2v, pred_t2v, reduction="batchmean")
        loss_kl_t2v = kl_pi_pred_t2v + kl_pred_pi_t2v
        
        kl_pi_pred_v2t = F.kl_div(log_pred_v2t, pi_v2t, reduction="batchmean")
        kl_pred_pi_v2t = F.kl_div(log_pi_v2t, pred_v2t, reduction="batchmean")
        loss_kl_v2t = kl_pi_pred_v2t + kl_pred_pi_v2t
        
        loss_kl = loss_kl_v2t + loss_kl_t2v
        loss_kl = torch.nan_to_num(loss_kl, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Step 6: Combine losses
        total_loss = self.cs_weight * loss_cs + self.kl_weight * loss_kl
        
        return {
            'total_loss': total_loss,
            'loss_cs': loss_cs,
            'loss_kl': loss_kl,
            'pi': pi
        }


class AdaptiveRematchCSFusionLoss(RematchCSFusionLoss):
    """
    Adaptive version with learnable weights and sigma.
    
    This extends the basic fusion by making cs_weight, kl_weight, and cs_sigma
    learnable parameters that adapt during training.
    """
    
    def __init__(self, cs_sigma=1.0, ot_reg=0.07, tau=0.07, 
                 cs_weight=0.5, kl_weight=0.5, trainable_weights=True):
        super(AdaptiveRematchCSFusionLoss, self).__init__(
            cs_sigma=cs_sigma, ot_reg=ot_reg, tau=tau, 
            cs_weight=cs_weight, kl_weight=kl_weight
        )
        
        if trainable_weights:
            # Make sigma and weights learnable
            self.cs_sigma = nn.Parameter(torch.tensor(cs_sigma, dtype=torch.float32))
            self.cs_weight_param = nn.Parameter(torch.tensor(cs_weight, dtype=torch.float32))
            self.kl_weight_param = nn.Parameter(torch.tensor(kl_weight, dtype=torch.float32))
        else:
            self.register_buffer('cs_sigma', torch.tensor(cs_sigma, dtype=torch.float32))
            self.register_buffer('cs_weight_param', torch.tensor(cs_weight, dtype=torch.float32))
            self.register_buffer('kl_weight_param', torch.tensor(kl_weight, dtype=torch.float32))
    
    def forward(self, img_noisy, txt_noisy, cost_function):
        """Forward with adaptive weights."""
        # Use learned weights
        self.cs_weight = torch.sigmoid(self.cs_weight_param)  # Constrain to [0, 1]
        self.kl_weight = torch.sigmoid(self.kl_weight_param)
        
        return super().forward(img_noisy, txt_noisy, cost_function)
