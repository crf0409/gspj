"""
Drop-in replacements for KPConvLayer and FastBatchNorm1d originally from
torch_points3d.  Pure PyTorch, no external dependencies beyond torch.

Usage (replace the two torch_points3d imports in stratified_transformer.py):

    from model.kpconv_compat import KPConvLayer, FastBatchNorm1d
"""

import math
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Kernel point generation – regular disposition on a sphere
# ---------------------------------------------------------------------------

def _fibonacci_sphere(n_points: int) -> torch.Tensor:
    """Return *n_points* roughly-uniform points on the unit sphere using
    the Fibonacci / golden-spiral method.  Returns shape [n_points, 3]."""
    indices = torch.arange(0, n_points, dtype=torch.float32)
    phi = math.pi * (3.0 - math.sqrt(5.0))  # golden angle in radians

    # y goes from 1 to -1
    y = 1.0 - (2.0 * indices / (n_points - 1)) if n_points > 1 else torch.zeros(1)
    radius = torch.sqrt(1.0 - y * y)
    theta = phi * indices

    x = torch.cos(theta) * radius
    z = torch.sin(theta) * radius
    return torch.stack([x, y, z], dim=-1)  # [n_points, 3]


def _generate_kernel_points(num_kernel_points: int, radius: float) -> torch.Tensor:
    """Generate *num_kernel_points* arranged inside a sphere of the given
    *radius*.  One point sits at the origin; the remaining points are
    distributed on the sphere surface via the Fibonacci method, then scaled
    to radius * 0.66 so they sit well inside the influence sphere."""
    if num_kernel_points == 1:
        return torch.zeros(1, 3)

    # Centre point
    centre = torch.zeros(1, 3)
    # Remaining points on the sphere surface
    surface = _fibonacci_sphere(num_kernel_points - 1)
    # Scale surface points to ~2/3 of the influence radius (matches
    # the original torch_points3d / KPConv convention).
    surface = surface * (radius * 0.66)
    return torch.cat([centre, surface], dim=0)  # [K, 3]


# ---------------------------------------------------------------------------
# KPConvLayer
# ---------------------------------------------------------------------------

class KPConvLayer(nn.Module):
    """Kernel-Point Convolution layer (Thomas et al., ICCV 2019).

    Parameters
    ----------
    in_channels : int
    out_channels : int
    point_influence : float
        Radius of the influence sphere (sigma).
    num_kernel_points : int
        Number of kernel points (default 15).
    add_one : bool
        If True an extra constant-1 feature is concatenated to the input
        features before the convolution (not used in Stratified Transformer).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        point_influence: float,
        num_kernel_points: int = 15,
        add_one: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.point_influence = point_influence
        self.num_kernel_points = num_kernel_points
        self.add_one = add_one

        effective_in = in_channels + 1 if add_one else in_channels

        # Kernel point positions – learnable but initialised regularly
        kernel_points = _generate_kernel_points(num_kernel_points, point_influence)
        self.kernel_points = nn.Parameter(kernel_points, requires_grad=False)  # [K, 3]

        # Per-kernel-point weight matrix  [K, C_in, C_out]
        self.weight = nn.Parameter(
            torch.zeros(num_kernel_points, effective_in, out_channels)
        )
        nn.init.kaiming_uniform_(self.weight.view(-1, out_channels), a=math.sqrt(5))
        self.weight.data = self.weight.data.view(num_kernel_points, effective_in, out_channels)

    # ------------------------------------------------------------------ #
    def forward(
        self,
        query_points: torch.Tensor,
        support_points: torch.Tensor,
        neighbor_indices: torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        query_points   : [N_q, 3]   query xyz
        support_points : [N_s, 3]   support xyz
        neighbor_indices : [N_q, M]  indices into support_points (padded with
                                      values >= N_s for invalid neighbours)
        x : [N_s, C_in]  features on support points

        Returns
        -------
        out : [N_q, C_out]
        """
        N_s = support_points.shape[0]
        N_q, M = neighbor_indices.shape
        K = self.num_kernel_points
        sigma = self.point_influence

        # -- Optionally append a constant-one feature --------------------
        if self.add_one:
            x = torch.cat([x, torch.ones(N_s, 1, device=x.device, dtype=x.dtype)], dim=-1)

        C_in = x.shape[1]

        # -- Clamp & mask invalid neighbours -----------------------------
        # Padding indices are >= N_s.  Clamp to 0 for safe gather, then mask.
        valid_mask = neighbor_indices < N_s  # [N_q, M]  bool
        safe_idx = neighbor_indices.clamp(0, N_s - 1)  # [N_q, M]

        # -- Gather neighbour positions & features -----------------------
        neighbor_xyz = support_points[safe_idx]       # [N_q, M, 3]
        neighbor_feats = x[safe_idx]                   # [N_q, M, C_in]

        # Zero out invalid neighbours
        invalid_mask = ~valid_mask
        neighbor_feats[invalid_mask] = 0.0

        # -- Relative positions ------------------------------------------
        # query_points: [N_q, 3] -> [N_q, 1, 3]
        diff = neighbor_xyz - query_points.unsqueeze(1)  # [N_q, M, 3]

        # -- Kernel correlation  h_k(d) = max(0, 1 - ||diff - kp_k|| / sigma)
        # diff: [N_q, M, 1, 3],  kernel_points: [1, 1, K, 3]
        distances = torch.norm(
            diff.unsqueeze(2) - self.kernel_points[None, None, :, :],
            dim=-1,
        )  # [N_q, M, K]
        kernel_weights = torch.clamp(1.0 - distances / sigma, min=0.0)  # [N_q, M, K]

        # Zero out contributions from invalid neighbours
        kernel_weights[invalid_mask] = 0.0  # broadcast over K dim: [N_q, M, K]

        # -- Weighted feature aggregation --------------------------------
        # neighbor_feats: [N_q, M, C_in]
        # kernel_weights: [N_q, M, K]
        # We want:  out_k = sum_m  kernel_weights[:, m, k] * neighbor_feats[:, m, :]
        # Then apply weight[k] to get C_out.
        #
        # Efficient path: einsum  (N_q, M, K) x (N_q, M, C_in) -> (N_q, K, C_in)
        weighted = torch.einsum("nmk,nmc->nkc", kernel_weights, neighbor_feats)
        # weighted: [N_q, K, C_in]

        # Apply per-kernel linear:  [N_q, K, C_in] x [K, C_in, C_out] -> [N_q, K, C_out]
        out = torch.einsum("nki,kio->no", weighted, self.weight)
        # Sum over K is done inside the einsum -> [N_q, C_out]

        return out


# ---------------------------------------------------------------------------
# FastBatchNorm1d
# ---------------------------------------------------------------------------

class FastBatchNorm1d(nn.Module):
    """Thin wrapper around ``nn.BatchNorm1d`` that accepts 2-D input
    ``[N, C]`` directly (the original torch_points3d version just calls
    BatchNorm1d but also handles 3-D input by reshaping; we keep it
    simple here since Stratified Transformer only ever passes 2-D)."""

    def __init__(self, num_features: int, momentum: float = 0.02, **kwargs):
        super().__init__()
        # torch_points3d passes `momentum` through; nn.BatchNorm1d default
        # momentum is 0.1, but Stratified Transformer uses 0.02.
        self.bn = nn.BatchNorm1d(num_features, momentum=momentum, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : [N, C] or [N, C, L]"""
        if x.dim() == 2:
            return self.bn(x)
        # Handle the rare 3-D case for completeness
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        x = self.bn(x)
        return x.reshape(shape)
