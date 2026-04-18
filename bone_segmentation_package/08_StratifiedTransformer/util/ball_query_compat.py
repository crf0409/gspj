"""
Compatibility wrapper to replace torch_points_kernels.ball_query
with torch_cluster.radius for PyTorch 2.x.
"""

import torch
from torch_cluster import radius


def ball_query(r, k, x, y, mode="partial_dense", batch_x=None, batch_y=None):
    """
    Drop-in replacement for torch_points_kernels.ball_query.

    Args:
        r: search radius
        k: max number of neighbors
        x: query points (N, 3)
        y: support points (M, 3)
        mode: "partial_dense" (returns padded idx matrix)
        batch_x: batch indices for x (N,)
        batch_y: batch indices for y (M,)

    Returns:
        (idx, dist) where idx has shape (N, k), padded with N for missing neighbors
    """
    # torch_cluster.radius returns COO edge indices (2, E)
    # row[i] -> col[i] means y[col[i]] is a neighbor of x[row[i]]
    edge_index = radius(y, x, r, batch_y, batch_x, max_num_neighbors=k)
    row, col = edge_index[0], edge_index[1]  # row=x indices, col=y indices

    N = x.shape[0]
    # Initialize with padding value (N means "no neighbor")
    idx = torch.full((N, k), N, dtype=torch.long, device=x.device)

    # Count neighbors per query point
    # Group by row (query point index)
    for i in range(N):
        mask = row == i
        neighbors = col[mask]
        n = min(len(neighbors), k)
        if n > 0:
            idx[i, :n] = neighbors[:n]

    # Compute distances (placeholder, not actually used by the caller)
    dist = torch.zeros(N, k, device=x.device)

    return idx, dist


def ball_query_fast(r, k, x, y, mode="partial_dense", batch_x=None, batch_y=None):
    """
    Faster vectorized version of ball_query using scatter.
    """
    edge_index = radius(y, x, r, batch_y, batch_x, max_num_neighbors=k)
    row, col = edge_index[0], edge_index[1]

    N = x.shape[0]
    idx = torch.full((N, k), N, dtype=torch.long, device=x.device)

    if row.numel() == 0:
        return idx, torch.zeros(N, k, device=x.device)

    # Count per-row neighbors
    counts = torch.zeros(N, dtype=torch.long, device=x.device)
    ones = torch.ones_like(row)
    counts.scatter_add_(0, row, ones)

    # Build position indices within each row group
    # Sort by row to group neighbors together
    sorted_order = torch.argsort(row)
    sorted_row = row[sorted_order]
    sorted_col = col[sorted_order]

    # Compute local position within each group
    group_start = torch.zeros(N + 1, dtype=torch.long, device=x.device)
    group_start[1:] = counts.cumsum(0)

    global_pos = torch.arange(sorted_row.numel(), device=x.device)
    local_pos = global_pos - group_start[sorted_row]

    # Only keep first k neighbors per group
    valid = local_pos < k
    valid_row = sorted_row[valid]
    valid_col = sorted_col[valid]
    valid_pos = local_pos[valid]

    idx[valid_row, valid_pos] = valid_col

    dist = torch.zeros(N, k, device=x.device)
    return idx, dist
