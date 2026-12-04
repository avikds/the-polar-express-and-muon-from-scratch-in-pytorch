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

# Step 6 - optimal_quintic
import numpy as np


def optimal_quintic(l, u):
    """
    Compute the optimal odd quintic polynomial:

        p(x) = a*x + b*x^3 + c*x^5

    The coefficients minimize the maximum approximation error
    |1 - p(x)| over the interval [l, u].

    Uses the simplified Remez iteration described in the
    Polar Express paper.

    Args:
        l (float): Lower endpoint of the interval (l > 0).
        u (float): Upper endpoint of the interval (u >= l).

    Returns:
        tuple: (a, b, c), the optimal quintic coefficients.
    """

    # Validate the interval.
    l = float(l)
    u = float(u)

    if not (math.isfinite(l) and math.isfinite(u) and 0 < l <= u):
        raise ValueError("Require finite endpoints satisfying 0 < l <= u.")

    # For a sufficiently narrow interval, use the scaled
    # Newton-Schulz quintic directly.
    if l / u >= 1.0 - 5e-6:
        a = 15.0 / (8.0 * u)
        b = -10.0 / (8.0 * u**3)
        c = 3.0 / (8.0 * u**5)

        return float(a), float(b), float(c)

    # Initialize the two interior trial points.
    x1 = 0.75 * l + 0.25 * u
    x2 = 0.25 * l + 0.75 * u

    # Previous approximation error.
    previous_E = None

    # Perform at most 100 Remez iterations.
    for _ in range(100):

        # Construct the 4 x 4 linear system.
        # The alternating signs enforce equal-magnitude
        # errors at the four approximation points.
        A = np.array([
            [l,      l**3,      l**5,      1.0],
            [x1,     x1**3,     x1**5,    -1.0],
            [x2,     x2**3,     x2**5,     1.0],
            [u,      u**3,      u**5,     -1.0]
        ], dtype=np.float64)

        rhs = np.ones(4, dtype=np.float64)

        # Solve for the polynomial coefficients and error.
        a, b, c, E = np.linalg.solve(A, rhs)

        E = float(E)

        # Stop when the approximation error has converged.
        if previous_E is not None and abs(E - previous_E) <= 1e-15:
            break

        previous_E = E

        # Calculate the discriminant of the stationary-point
        # equation 5*c*x^4 + 3*b*x^2 + a = 0.
        discriminant = 9.0 * b**2 - 20.0 * a * c

        # Protect against tiny negative values caused by
        # floating-point rounding.
        sqrt_discriminant = math.sqrt(max(0.0, discriminant))

        # Locate the two positive stationary points.
        x1_squared = (-3.0 * b - sqrt_discriminant) / (10.0 * c)
        x2_squared = (-3.0 * b + sqrt_discriminant) / (10.0 * c)

        x1 = math.sqrt(max(0.0, x1_squared))
        x2 = math.sqrt(max(0.0, x2_squared))

    # Return the coefficients from the final iteration.
    return float(a), float(b), float(c)

# Step 7 - optimal_composition
def optimal_composition(l, num_iters, cushion=0.02407327424182761):
    """
    Construct the degree-5 Polar Express polynomials using
    greedy optimal composition.

    Each iteration:
        1. Computes the optimal quintic on the cushioned interval.
        2. Recentres the polynomial on the true interval.
        3. Stores the polynomial coefficients.
        4. Updates the singular-value interval.

    Args:
        l (float): Initial lower bound of the singular-value interval.
        num_iters (int): Number of polynomial iterations.
        cushion (float): Cushioning factor for the interval.

    Returns:
        list: A list of (a, b, c) tuples containing the
              polynomial coefficients for every iteration.
    """

    # Validate the input parameters.
    l = float(l)
    cushion = float(cushion)

    if not (math.isfinite(l) and 0.0 < l <= 1.0):
        raise ValueError("Require 0 < l <= 1.")

    if not isinstance(num_iters, int) or num_iters < 0:
        raise ValueError("num_iters must be a non-negative integer.")

    if not math.isfinite(cushion) or not (0.0 <= cushion <= 1.0):
        raise ValueError("cushion must be between 0 and 1.")

    # Initialize the singular-value interval.
    lower = l
    upper = 1.0

    # Store the polynomial coefficients from each iteration.
    polynomials = []

    for _ in range(num_iters):

        # Step 1: Find the optimal quintic on the cushioned interval.
        cushioned_lower = max(lower, cushion * upper)

        a, b, c = optimal_quintic(cushioned_lower, upper)

        # Evaluate the polynomial at the endpoints of the true interval.
        p_lower = (
            a * lower
            + b * lower**3
            + c * lower**5
        )

        p_upper = (
            a * upper
            + b * upper**3
            + c * upper**5
        )

        # Step 2: Recenter the polynomial so that the endpoint
        # errors have equal magnitude and opposite signs.
        scale = 2.0 / (p_lower + p_upper)

        a *= scale
        b *= scale
        c *= scale

        # Step 3: Store the recentered polynomial coefficients.
        polynomials.append((
            float(a),
            float(b),
            float(c)
        ))

        # Step 4: Update the lower singular-value bound.
        next_lower = (
            a * lower
            + b * lower**3
            + c * lower**5
        )

        # Numerical safeguard:
        # The theoretical lower bound cannot exceed 1.
        # Floating-point rounding can produce values slightly
        # greater than 1 after convergence.
        lower = min(max(float(next_lower), 0.0), 1.0)

        # Update the upper bound using the recentered interval.
        upper = 2.0 - lower

    return polynomials

# Step 8 - error_bounds
def error_bounds(polys, l):
    """
    Compute the theoretical worst-case error bounds after each
    iteration of a composition of odd polynomials.

    Each polynomial is represented by its coefficient tuple:

        p(x) = a_0*x + a_1*x^3 + ... + a_q*x^(2q+1)

    The lower singular-value bound is updated as:

        l_{t+1} = p_t(l_t)

    The error bound after each iteration is:

        E_t = 1 - l_{t+1}

    Args:
        polys (list): List of polynomial coefficient tuples.
        l (float): Initial lower bound of the singular values.

    Returns:
        list: Worst-case error bounds as Python floats.
    """

    # Initialize the lower singular-value bound.
    lower = float(l)

    # Store the error bound after each iteration.
    errors = []

    for coeffs in polys:

        # Evaluate the odd polynomial at the current lower bound
        # using Horner's rule.
        #
        # p(x) = x * (a_0 + a_1*x^2 + ... + a_q*x^(2q))
        #
        # This avoids explicitly calculating every power of x.

        y = lower * lower

        # Initialize Horner's evaluation with the highest coefficient.
        value = float(coeffs[-1])

        # Evaluate the remaining polynomial coefficients in reverse order.
        for a in reversed(coeffs[:-1]):
            value = float(a) + y * value

        # Update the lower singular-value bound.
        lower = lower * value

        # Calculate and store the theoretical worst-case error.
        errors.append(float(1.0 - lower))

    return errors

# Step 9 - polar_express
def polar_express(G, steps=5, dtype=None):
    """
    Approximate the polar factor of G using the Polar Express
    degree-5 polynomial iterations.

    The implementation follows the Polar Express paper:

        1. Optionally convert the input to the requested dtype.
        2. Apply the 1.01 safety factor to all polynomial rows
           except the final row.
        3. Normalize using the Frobenius norm.
        4. Apply the stored polynomials using odd_poly().
        5. Convert the result back to the original input dtype.

    Args:
        G (torch.Tensor): Input matrix of shape (..., m, n).
        steps (int): Number of polynomial iterations.
        dtype (torch.dtype, optional): Computation dtype.

    Returns:
        torch.Tensor: Approximation of the polar factor,
                      with the same shape and dtype as G.
    """

    # Preserve the original input dtype for the final result.
    original_dtype = G.dtype

    # Step 1: Convert to the requested computation dtype, if provided.
    X = G.to(dtype=dtype) if dtype is not None else G

    # Step 2: Apply the safety factor to every polynomial
    # except the final Newton-Schulz quintic.
    safety_factor = 1.01

    # Step 3: Normalize each matrix independently using its
    # Frobenius norm, ensuring its singular values are below 1.
    norm = X.norm(dim=(-2, -1), keepdim=True)

    X = X / (safety_factor * norm + 1e-7)

    # Step 4: Define the eight stored Polar Express polynomials.
    # These are the coefficients printed in the paper.
    paper_coeffs = [
        (8.28721201814563, -23.595886519098837, 17.300387312530933),
        (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
        (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
        (3.3184196573706015, -2.488488024314874, 0.51004894012372),
        (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
        (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
        (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
        (1.875, -1.25, 0.375),
    ]

    # If steps exceeds the number of stored polynomials,
    # continue using the final polynomial.
    num_polys = len(paper_coeffs)

    for t in range(steps):

        # Select the current polynomial, reusing the last row
        # when the requested number of iterations exceeds the table.
        idx = min(t, num_polys - 1)

        a, b, c = paper_coeffs[idx]

        # Transform the polynomial coefficients using the
        # safety factor, except for the final stored polynomial.
        if idx < num_polys - 1:
            a = a / safety_factor
            b = b / safety_factor**3
            c = c / safety_factor**5

        # Evaluate the degree-5 odd matrix polynomial.
        X = odd_poly(X, (a, b, c))

    # Step 5: Return the result in the original input dtype.
    return X.to(dtype=original_dtype)

# Step 10 - convergence
def convergence(M, polys):
    """
    Measure the convergence of a polynomial iteration method
    towards the exact polar factor of M.

    The initial matrix is X_0 = M, and each iteration computes:

        X_t = p_t(X_{t-1})

    The error at each iteration is measured using the spectral norm:

        e_t = ||polar(M) - X_t||_2

    Args:
        M (torch.Tensor): A 2-D matrix whose singular values
                          lie in (0, 1].
        polys (list): List of polynomial coefficient tuples,
                      one for each iteration.

    Returns:
        list: Python floating-point errors [e_0, e_1, ..., e_T].
    """

    # Compute the exact polar factor once using the SVD.
    P = polar_svd(M)

    # Initialize the iteration with the original matrix.
    X = M

    # Store the convergence errors, starting with the
    # initial error before applying any polynomial.
    errors = []

    # Calculate the initial spectral-norm error.
    initial_error = torch.linalg.matrix_norm(P - X, ord=2)
    errors.append(float(initial_error.item()))

    # Apply each polynomial sequentially.
    for coeffs in polys:

        # Update the matrix using the existing odd polynomial function.
        X = odd_poly(X, coeffs)

        # Calculate the spectral-norm distance from the exact
        # polar factor after the current iteration.
        error = torch.linalg.matrix_norm(P - X, ord=2)

        # Store the error as a native Python float.
        errors.append(float(error.item()))

    return errors

# Step 11 - Muon
class Muon(torch.optim.Optimizer):
    """
    Muon optimizer with a pluggable orthogonalisation function.

    Momentum update:
        M_t = beta * M_{t-1} + (1 - beta) * grad

    Parameter update:
        W_t = W_{t-1} - lr * orthogonalize(M_t)

    Args:
        params: Iterable of parameters to optimize.
        lr (float): Learning rate.
        beta (float): Momentum coefficient (default: 0.9).
        orthogonalize (callable, optional): Function that maps a
            matrix to an approximation of its polar factor.
            Defaults to polar_express with five iterations.
    """

    def __init__(self, params, lr, beta=0.9, orthogonalize=None):

        # Materialize the parameter iterable so it can be validated
        # before being passed to the PyTorch optimizer.
        params = list(params)

        # Muon operates on weight matrices, so every parameter
        # must have at least two dimensions.
        if any(p.ndim < 2 for p in params):
            raise ValueError(
                "Muon requires all parameters to have at least 2 dimensions."
            )

        # Initialize the base PyTorch optimizer.
        # Learning rate and momentum coefficient are stored
        # in each parameter group.
        super().__init__(
            params,
            dict(lr=lr, beta=beta)
        )

        # Use the supplied orthogonaliser, or Polar Express
        # with its default five iterations.
        self.orthogonalize = (
            orthogonalize if orthogonalize is not None
            else polar_express
        )

    @torch.no_grad()
    def step(self):
        """
        Perform one Muon optimization step.

        For every parameter with an available gradient:
            1. Initialize momentum if necessary.
            2. Update the exponential moving average of gradients.
            3. Orthogonalise the momentum matrix.
            4. Update the parameter in place.
        """

        # Iterate over all parameter groups.
        for group in self.param_groups:

            # Retrieve the learning rate and momentum coefficient
            # from the current parameter group.
            lr = group["lr"]
            beta = group["beta"]

            # Iterate over the parameters in this group.
            for p in group["params"]:

                # Skip parameters without gradients.
                if p.grad is None:
                    continue

                # Retrieve the optimizer state associated with
                # the current parameter.
                state = self.state[p]

                # Initialize the momentum matrix with zeros
                # the first time this parameter is updated.
                if "momentum" not in state:
                    state["momentum"] = torch.zeros_like(p)

                # Retrieve the existing momentum matrix.
                momentum = state["momentum"]

                # Update the exponential moving average:
                # M = beta * M + (1 - beta) * grad
                momentum.mul_(beta).add_(
                    p.grad,
                    alpha=1.0 - beta
                )

                # Compute the orthogonalised momentum matrix.
                orthogonal_update = self.orthogonalize(momentum)

                # Update the parameter in place:
                # W = W - lr * orthogonalize(M)
                p.add_(
                    orthogonal_update,
                    alpha=-lr
                )

# Step 12 - split_params
import torch.nn as nn


def split_params(model, unembedding="lm_head"):
    """
    Split model parameters into Muon and AdamW parameter groups.

    Muon receives parameters that:
        - Have at least two dimensions.
        - Are not nn.Embedding weights.
        - Do not belong to the unembedding module.

    AdamW receives all remaining parameters.

    The original ordering from model.named_parameters() is preserved.

    Args:
        model (nn.Module): The transformer model.
        unembedding (str): Name of the output/unembedding module.

    Returns:
        tuple: (muon_params, adamw_params), two lists of parameters.
    """

    # Collect the identities of all embedding weights.
    # Using parameter identities also handles shared or tied weights.
    embedding_weights = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, nn.Embedding)
    }

    # Initialize the two parameter groups.
    muon_params = []
    adamw_params = []

    # Iterate through parameters in their original model order.
    for name, param in model.named_parameters():

        # Check whether this parameter belongs to an embedding module.
        is_embedding = id(param) in embedding_weights

        # Check whether this parameter belongs to the unembedding module.
        is_unembedding = (
            name == f"{unembedding}.weight"
            or name.startswith(f"{unembedding}.")
        )

        # Muon is reserved for eligible weight matrices.
        if (
            param.ndim >= 2
            and not is_embedding
            and not is_unembedding
        ):
            muon_params.append(param)

        # All other parameters are assigned to AdamW.
        else:
            adamw_params.append(param)

    return muon_params, adamw_params

# Step 13 - lr_multiplier
def lr_multiplier(step, n_steps):
    """
    Compute the learning-rate multiplier using a constant phase
    followed by linear decay.

    The multiplier stays at 1.0 for the first 40% of training
    steps, then decreases linearly to 0 at step == n_steps.

    Args:
        step (int): Current training step.
        n_steps (int): Total number of training steps.

    Returns:
        float: Learning-rate multiplier.
    """

    # Validate the total number of training steps.
    if n_steps <= 0:
        raise ValueError("n_steps must be greater than zero.")

    # The constant phase lasts for the first 40% of training.
    h = 0.4 * n_steps

    # Keep the learning rate unchanged during the constant phase.
    if step < h:
        return 1.0

    # Linearly decay the learning rate towards zero.
    multiplier = (n_steps - step) / (n_steps - h)

    return float(multiplier)

# Step 14 - train
import torch.nn.functional as F

def train(
    model,
    stream,
    n_steps,
    orthogonalize,
    muon_lr=0.01,
    adamw_lr=0.003,
    batch_size=16,
    n_ctx=32,
    seed=0
):
    """
    Train a model using Muon for weight matrices and AdamW for all
    remaining parameters, following the paper's small-scale training setup.

    Muon uses the supplied orthogonalization function with its default
    beta value, while AdamW uses zero weight decay. Both optimizers follow
    the same learning-rate schedule defined by lr_multiplier().

    A seeded random number generator is used to sample batches of token
    sequences. Each input sequence is paired with its corresponding
    next-token targets by shifting the sampled window by one position.

    At every training step, the function:
        1. Samples a batch of input sequences and next-token targets.
        2. Computes the model's logits and mean cross-entropy loss over
           all batch and sequence positions.
        3. Clears the gradients of both optimizers and backpropagates
           the loss.
        4. Updates the learning rate of every parameter group in both
           optimizers using the shared learning-rate multiplier.
        5. Steps both optimizers and records the training loss.

    Args:
        model (torch.nn.Module): The model to train.
        stream (torch.Tensor): One-dimensional token stream used to
            generate random training sequences.
        n_steps (int): Number of optimization steps to perform.
        orthogonalize (callable): Orthogonalization function used by
            the Muon optimizer.
        muon_lr (float): Base learning rate for Muon. Defaults to 0.01.
        adamw_lr (float): Base learning rate for AdamW. Defaults to 0.003.
        batch_size (int): Number of sequences in each training batch.
            Defaults to 16.
        n_ctx (int): Context length of each input sequence.
            Defaults to 32.
        seed (int): Random seed used for reproducible batch sampling.
            Defaults to 0.

    Returns:
        list: Training losses recorded after each optimization step,
        containing n_steps values.
    """

    # Match the project's original random-window batch sampling.
    def get_batch(stream, batch_size, n_ctx, generator):
        start = torch.randint(
            0,
            len(stream) - n_ctx - 1,
            (batch_size,),
            generator=generator
        )

        chunk = stream[start[:, None] + torch.arange(n_ctx + 1)]

        return chunk[:, :-1], chunk[:, 1:]

    # Separate parameters for the two optimizers.
    muon_params, adamw_params = split_params(model)

    # Muon for weight matrices.
    muon_optimizer = Muon(
        muon_params,
        lr=muon_lr,
        orthogonalize=orthogonalize
    )

    # AdamW for all remaining parameters.
    adamw_optimizer = torch.optim.AdamW(
        adamw_params,
        lr=adamw_lr,
        weight_decay=0.0
    )

    # Reproducible batch sampling.
    generator = torch.Generator().manual_seed(seed)

    model.train()
    losses = []

    for t in range(n_steps):
        # Sample a batch.
        x, y = get_batch(stream, batch_size, n_ctx, generator)

        # Clear gradients.
        muon_optimizer.zero_grad()
        adamw_optimizer.zero_grad()

        # Forward pass and cross-entropy loss.
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1)
        )

        # Backpropagate.
        loss.backward()

        # Apply the same learning-rate multiplier to both optimizers.
        multiplier = lr_multiplier(t, n_steps)

        for group in muon_optimizer.param_groups:
            group["lr"] = muon_lr * multiplier

        for group in adamw_optimizer.param_groups:
            group["lr"] = adamw_lr * multiplier

        # Update parameters.
        muon_optimizer.step()
        adamw_optimizer.step()

        # Record the loss.
        losses.append(loss.item())

    return losses

