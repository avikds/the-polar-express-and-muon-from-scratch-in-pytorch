"""
The Polar Express and Muon from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - polar_svd
import torch

def polar_svd(M):
    """
    Compute the exact polar factor U @ V^T of a 2-D matrix M
    using its reduced singular value decomposition.

    Args:
        M (torch.Tensor): A 2-D floating-point tensor.

    Returns:
        torch.Tensor: The polar factor with the same shape and
                      dtype as the input matrix.
    """

    # Promote low-precision inputs for SVD compatibility,
    # particularly when running on a CPU.
    if M.dtype in (torch.float32, torch.float64):
        svd_input = M
    else:
        svd_input = M.to(torch.float32)

    # Compute the reduced singular value decomposition.
    U, S, Vh = torch.linalg.svd(svd_input, full_matrices=False)

    # The polar factor is the product of the left and right
    # singular vector matrices.
    P = U @ Vh

    # Preserve the original input dtype.
    return P.to(dtype=M.dtype)

