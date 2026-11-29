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

# Step 2 - odd_poly
def odd_poly(X, coeffs):
    """
    Evaluate an odd matrix polynomial using matrix products
    and Horner's rule.

    p(X) = a_0 X + a_1 X(X^T X) + ... + a_q X(X^T X)^q

    The Gram matrix is formed on the smaller dimension to
    minimize computational cost.

    Args:
        X (torch.Tensor): Input tensor of shape (..., m, n).
        coeffs (tuple): Polynomial coefficients (a_0, ..., a_q).

    Returns:
        torch.Tensor: Polynomial evaluated at X, with the same
                      shape and dtype as X.
    """

    # Ensure coefficients can be indexed and traversed in reverse.
    coeffs = tuple(coeffs)

    if X.ndim < 2:
        raise ValueError("X must have at least two dimensions.")

    if len(coeffs) == 0:
        raise ValueError("At least one polynomial coefficient is required.")

    # Extract the matrix dimensions.
    m, n = X.shape[-2:]

    # A single coefficient gives p(X) = a_0 X.
    if len(coeffs) == 1:
        return coeffs[0] * X

    a0 = coeffs[0]

    if m > n:
        # Tall matrix: construct the smaller Gram matrix X^T X.
        Y = X.mT @ X

        # Horner's rule for the non-constant part:
        # B = a_1 Y + a_2 Y^2 + ... + a_q Y^q.
        B = coeffs[-1] * Y

        for a in reversed(coeffs[1:-1]):
            B = a * Y + B @ Y

        # Evaluate p(X) = a_0 X + X B.
        result = a0 * X + X @ B

    else:
        # Square or wide matrix: construct the smaller Gram matrix X X^T.
        Y = X @ X.mT

        # Horner's rule for the non-constant part:
        # B = a_1 Y + a_2 Y^2 + ... + a_q Y^q.
        B = coeffs[-1] * Y

        for a in reversed(coeffs[1:-1]):
            B = a * Y + Y @ B

        # Evaluate p(X) = a_0 X + B X.
        result = a0 * X + B @ X

    return result

# Step 3 - newton_schulz
def newton_schulz(M, steps=5, degree=5):
    """
    Approximate the polar factor of M using Newton-Schulz polynomial
    iterations.

    X_0 = M / ||M||_F

    Degree 3:
        p(x) = (3/2)x - (1/2)x^3

    Degree 5:
        p(x) = (15/8)x - (10/8)x^3 + (3/8)x^5

    Args:
        M (torch.Tensor): Input matrix of shape (..., m, n).
        steps (int): Number of polynomial iterations.
        degree (int): Polynomial degree, either 3 or 5.

    Returns:
        torch.Tensor: Approximation of the polar factor.
    """

    # Select the Newton-Schulz polynomial coefficients.
    if degree == 3:
        coeffs = (3.0 / 2.0, -1.0 / 2.0)

    elif degree == 5:
        coeffs = (15.0 / 8.0, -10.0 / 8.0, 3.0 / 8.0)

    else:
        raise ValueError("degree must be either 3 or 5.")

    # Compute the Frobenius norm independently for each matrix
    # while preserving any leading batch dimensions.
    norm = torch.linalg.matrix_norm(
        M, ord="fro", dim=(-2, -1), keepdim=True
    )

    # Avoid division by zero for zero matrices.
    # A zero matrix remains zero after normalization.
    norm = torch.where(norm > 0, norm, torch.ones_like(norm))

    # Initialize the iteration with the Frobenius-normalized matrix.
    X = M / norm

    # Apply the selected polynomial for the requested number of steps.
    for _ in range(steps):
        X = odd_poly(X, coeffs)

    return X

# Step 4 - jordan
def jordan(M, steps=5):
    """
    Approximate the polar factor of M using Jordan's fixed
    quintic polynomial iteration.

    X_0 = M / ||M||_F

    p(x) = 3.4445x - 4.7750x^3 + 2.0315x^5

    Args:
        M (torch.Tensor): Input matrix of shape (..., m, n).
        steps (int): Number of polynomial iterations (default: 5).

    Returns:
        torch.Tensor: Approximation of the polar factor.
    """

    # Jordan's quintic polynomial coefficients.
    coeffs = (3.4445, -4.7750, 2.0315)

    # Compute the Frobenius norm independently for each matrix,
    # supporting tensors with leading batch dimensions.
    norm = torch.linalg.matrix_norm(
        M,
        ord="fro",
        dim=(-2, -1),
        keepdim=True
    )

    # Prevent division by zero while ensuring zero matrices
    # remain unchanged.
    norm = torch.where(norm > 0, norm, torch.ones_like(norm))

    # Initialize with the Frobenius-normalized input matrix.
    X = M / norm

    # Apply Jordan's quintic polynomial for the requested
    # number of iterations.
    for _ in range(steps):
        X = odd_poly(X, coeffs)

    return X

# Step 5 - optimal_cubic
import math


def optimal_cubic(l, u):
    """
    Compute the optimal odd cubic polynomial p(x) = a*x + b*x^3
    that minimizes the maximum deviation from 1 over [l, u].

    The coefficients are derived from the closed-form solution
    given in the Polar Express paper:

        p(x) = beta * p_NS(alpha * x)

    where:
        p_NS(x) = (3/2)*x - (1/2)*x^3

        alpha = sqrt(3 / (u^2 + l*u + l^2))
        beta = 4 / (2 + l*u*(l + u)*alpha^3)

    Args:
        l (float): Lower endpoint of the interval (l > 0).
        u (float): Upper endpoint of the interval (u >= l).

    Returns:
        tuple: (a, b), the coefficients of x and x^3.
    """

    # Validate the interval.
    if not (0 < l <= u):
        raise ValueError("Require 0 < l <= u.")

    # Calculate the scaling factor alpha.
    alpha = math.sqrt(
        3.0 / (u**2 + l * u + l**2)
    )

    # Calculate the scaling factor beta.
    beta = 4.0 / (
        2.0 + l * u * (l + u) * alpha**3
    )

    # Expand beta * p_NS(alpha * x) to obtain
    # the coefficients of x and x^3.
    a = 1.5 * beta * alpha
    b = -0.5 * beta * alpha**3

    return float(a), float(b)

