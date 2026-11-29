"""
The Polar Express and Muon from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""The Polar Express and Muon from Scratch in PyTorch (Amsel, Persson, Musco and Gower, 2025).

Story: run the offline stage and compare its polynomials with the eight printed in the paper; repeat the
paper's convergence experiment on a matrix with singular values from 1e-6 to 1 (Newton-Schulz, Jordan's
quintic, Polar Express with a right and a wrong lower bound); show what five iterations do to each
singular value and what the 1.01 safety factor prevents in bfloat16; then train a small GPT on TinyStories
with Muon under each orthogonaliser and print the losses next to the paper's GPT-2 numbers. The paper
trains GPT-2 Small and Large on a billion tokens on four H100 GPUs; ours is a two-block character model
trained for 250 updates on one CPU, so its losses are a comparison of method at toy scale, not a
reproduction of the paper's numbers.
"""
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)


# The eight degree-5 polynomials printed in the paper's code, as (a, b, c) of a x + b x^3 + c x^5. They are the
# output of the paper's offline stage for singular values in [0.001, 1], before the safety factor is applied.
PAPER_COEFFS = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
]


def matrix_with_singular_values(sigmas, m=None, n=None, seed=0, dtype=torch.float64):
    """An m x n matrix U diag(sigmas) V^T with seeded random orthonormal U (m x k) and V (n x k), k = len(sigmas).

    m and n default to k. The singular values of the result are exactly sigmas (in any order you give them)."""
    sigmas = torch.as_tensor(sigmas, dtype=dtype)
    k = len(sigmas)
    m, n = m or k, n or k
    g = torch.Generator().manual_seed(seed)
    U, _ = torch.linalg.qr(torch.randn(m, k, generator=g, dtype=dtype))
    V, _ = torch.linalg.qr(torch.randn(n, k, generator=g, dtype=dtype))
    return U @ torch.diag(sigmas) @ V.T


def load_corpus(n_stories=3000, n_valid=100_000):
    """The first n_stories TinyStories stories as one stream of character ids: returns (train, valid, vocab).

    The stories are lower-cased, curly quotes and dashes become plain ASCII, other non-ASCII symbols are dropped,
    runs of white space become one space, and the stories are joined by a newline. vocab is the sorted string of the
    characters that occur; every character is replaced by its index in vocab. The last n_valid characters are the
    validation stream, everything before them the training stream. Both are 1-D int64 tensors."""
    import dml_data
    swap = {"’": "'", "‘": "'", "“": '"', "”": '"', "…": "...", "—": "-", "–": "-"}
    stories = []
    for story in dml_data.load("tinystories").stories[:n_stories]:
        text = story.lower()
        for a, b in swap.items():
            text = text.replace(a, b)
        stories.append(" ".join(text.encode("ascii", "ignore").decode().split()))
    text = "\n".join(stories)
    vocab = "".join(sorted(set(text)))
    lookup = np.zeros(128, dtype=np.int64)
    lookup[[ord(c) for c in vocab]] = np.arange(len(vocab))
    ids = torch.from_numpy(lookup[np.frombuffer(text.encode("ascii"), dtype=np.uint8)])
    return ids[:-n_valid], ids[-n_valid:], vocab


def get_batch(stream, batch_size, n_ctx, generator):
    """batch_size random windows of the stream: inputs (B, n_ctx) and the same windows shifted by one, the targets."""
    start = torch.randint(0, len(stream) - n_ctx - 1, (batch_size,), generator=generator)
    chunk = stream[start[:, None] + torch.arange(n_ctx + 1)]
    return chunk[:, :-1], chunk[:, 1:]


class TinyGPT(nn.Module):
    """A small GPT-2 style decoder (pre-norm blocks, learned positions, untied output layer). forward(idx) -> logits.

    Parameters, by name: wte.weight (token embedding), wpe.weight (position embedding), and per block i
    blocks.i.c_attn.weight (3d x d, the query, key and value maps stacked), blocks.i.c_proj.weight (d x d),
    blocks.i.c_fc.weight (4d x d), blocks.i.c_out.weight (d x 4d), the gains and biases of blocks.i.ln_1 and
    blocks.i.ln_2, then ln_f and lm_head.weight (vocab x d, the unembedding). The linear layers have no bias."""

    def __init__(self, vocab_size, n_ctx=64, d_model=64, n_layers=2, n_heads=4):
        super().__init__()
        self.n_heads = n_heads
        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(n_ctx, d_model)
        self.blocks = nn.ModuleList([nn.ModuleDict(dict(
            ln_1=nn.LayerNorm(d_model), c_attn=nn.Linear(d_model, 3 * d_model, bias=False),
            c_proj=nn.Linear(d_model, d_model, bias=False), ln_2=nn.LayerNorm(d_model),
            c_fc=nn.Linear(d_model, 4 * d_model, bias=False), c_out=nn.Linear(4 * d_model, d_model, bias=False),
        )) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx):
        B, T = idx.shape
        x = self.wte(idx) + self.wpe(torch.arange(T))
        for blk in self.blocks:
            q, k, v = blk["c_attn"](blk["ln_1"](x)).split(x.shape[-1], dim=2)
            q, k, v = (t.view(B, T, self.n_heads, -1).transpose(1, 2) for t in (q, k, v))
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + blk["c_proj"](y.transpose(1, 2).reshape(B, T, -1))
            x = x + blk["c_out"](F.gelu(blk["c_fc"](blk["ln_2"](x))))
        return self.lm_head(self.ln_f(x))


NS5 = (15 / 8, -10 / 8, 3 / 8)
JORDAN = (3.4445, -4.7750, 2.0315)
N_STEPS, BATCH, N_CTX, MUON_LR, ADAMW_LR, SEEDS = 250, 16, 32, 0.03, 0.003, (0, 1, 2)
# best final validation losses printed in the paper (1B tokens of FineWeb, no weight decay, five iterations)
PAPER_GPT2 = [("GPT-2 Small", [("adamw", 4.197), ("muon-Jordan", 3.639), ("muon-You", 3.629), ("muon-PolarExp", 3.588)]),
              ("GPT-2 Large", [("muon-Jordan", 3.398), ("muon-You", 3.399), ("muon-PolarExp", 3.340)])]


def fmt(e):
    return f"{e:8.3f}" if e >= 1e-3 else f"{e:8.0e}"


def first_below(errors, tol):
    return next((t for t, e in enumerate(errors) if e < tol), None)


def apply_all(X, polys):
    for coeffs in polys:
        X = odd_poly(X, coeffs)
    return X


@torch.no_grad()
def evaluate(model, stream, n_ctx, n_windows=512):
    """Mean cross-entropy over the first n_windows consecutive windows of a stream the model never trained on."""
    model.eval()
    chunk = stream[:n_windows * (n_ctx + 1)].view(n_windows, n_ctx + 1)
    return float(F.cross_entropy(model(chunk[:, :-1]).flatten(0, 1), chunk[:, 1:].flatten()))


def main():
    t0 = time.time()

    # ---- 1. the offline stage ----
    polys = optimal_composition(1e-3, 8)
    gap = max(abs(v - w) for mine, paper in zip(polys, PAPER_COEFFS) for v, w in zip(mine, paper))
    bounds = error_bounds(polys, 1e-3)
    print("[1] Offline stage: optimal_composition(l = 1e-3, 8 iterations), cushion 0.02407 as in the paper's code.")
    print("      t        l_t        u_t            a            b            c   error bound 1 - l_(t+1)")
    l = 1e-3
    for t, ((a, b, c), e) in enumerate(zip(polys, bounds)):
        print(f"      {t + 1}  {l:9.6f}  {2 - l if t else 1.0:9.6f}  {a:11.6f}  {b:11.6f}  {c:11.6f}   {e:.2e}")
        l = 1 - e
    print(f"    largest difference from the eight polynomials printed in the paper: {gap:.1e}")
    a3, b3 = optimal_cubic(1e-3, 1.0)
    a5, b5, c5 = optimal_quintic(1e-3, 1.0)
    print(f"    one uncushioned optimal step on [0.001, 1] lifts the lower end to {a3 * 1e-3 + b3 * 1e-9:.5f} (cubic) or"
          f" {a5 * 1e-3 + b5 * 1e-9 + c5 * 1e-15:.5f} (quintic);")
    print(f"    Newton-Schulz lifts it to {1.5e-3:.5f} (cubic) or {1.875e-3:.5f} (quintic), Jordan's quintic to {3.4445e-3:.5f}.")

    # ---- 2. convergence on the paper's synthetic matrix ----
    T = 26
    M = matrix_with_singular_values(torch.logspace(-6, 0, 64, dtype=torch.float64), seed=0)
    curves = [("Newton-Schulz 5", convergence(M, [NS5] * T)), ("Jordan", convergence(M, [JORDAN] * T)),
              ("PolarExp l=1e-6", convergence(M, optimal_composition(1e-6, T))),
              ("PolarExp l=1e-4", convergence(M, optimal_composition(1e-4, T))),
              ("PolarExp l=1e-8", convergence(M, optimal_composition(1e-8, T)))]
    print("\n[2] Convergence, spectral-norm error to the exact polar factor. 64 x 64 matrix, singular values evenly spaced")
    print("    on a log scale from 1e-6 to 1 (the paper's synthetic test); all methods use degree-5 polynomials.")
    print("      iteration " + "".join(f"{name:>17s}" for name, _ in curves))
    for t in list(range(0, 16, 2)) + list(range(16, T + 1)):
        print(f"      {t:9d} " + "".join(f"{fmt(c[t]):>17s}" for _, c in curves))
    ns, jo, pe, hi, lo = (c for _, c in curves)
    print(f"    ours: Newton-Schulz error after 17 iterations {ns[17]:.3f}; Jordan {jo[11]:.3f} at iteration 11 and {jo[T]:.3f} at {T};")
    print(f"    Polar Express with l = sigma_min {pe[11]:.1e} at iteration 11. Error below 0.01 at iteration"
          f" {first_below(pe, 1e-2)} (Polar Express) and {first_below(ns, 1e-2)} (Newton-Schulz).")
    print(f"    With l off by 100 the error stays below Jordan's from iteration"
          f" {1 + max(t for t in range(T + 1) if hi[t] >= jo[t] - 1e-3)} on (l too large) and from"
          f" {1 + max(t for t in range(T + 1) if lo[t] >= jo[t] - 1e-3)} on (l too small).")
    print("    paper: Newton-Schulz makes almost no progress for the first 17 iterations; Jordan reaches about 0.3 after 11")
    print("    and stops; Polar Express with l = sigma_min has excellent accuracy after 11 and is about twice as fast as")
    print("    Newton-Schulz; with l wrong by two orders of magnitude it does not beat Jordan until iteration 13 or 14.")
    print("    (The paper also plots You's six-polynomial method; its coefficients are not printed there, so it is not run.)")

    # ---- 3. five iterations, and finite precision ----
    sig = torch.tensor([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0], dtype=torch.float64)
    x0 = sig / (1.01 * float(sig.pow(2).sum().sqrt()) + 1e-7)
    print("\n[3] What five iterations do to a singular value (relative to the largest), float64:")
    print("      start             " + "".join(f"{s:>9.0e}" for s in sig.tolist()))
    for name, table in [("Newton-Schulz 5", [NS5] * 5), ("Jordan", [JORDAN] * 5),
                        ("Polar Express", [(a / 1.01, b / 1.01 ** 3, c / 1.01 ** 5) for a, b, c in PAPER_COEFFS[:5]])]:
        x = (x0 if name == "Polar Express" else sig / float(sig.pow(2).sum().sqrt())).clone()
        for coeffs in table:
            x = sum(k * x ** (2 * i + 1) for i, k in enumerate(coeffs))
        print(f"      {name:18s}" + "".join(f"{v:9.3f}" for v in x.tolist()))
    print("    paper: five iterations of Polar Express map singular values above 1e-3 close to 1 and those below 1e-4")
    print("    close to 0, and GPT-2 training was insensitive to the singular values below about 1e-3 of the largest.")

    raw = optimal_composition(1e-3, 12, cushion=0.0)
    cushioned = optimal_composition(1e-3, 12)
    variants = [("stored polynomials with the 1.01 safety factor", lambda G, T: polar_express(G, T, dtype=torch.bfloat16)),
                ("cushioned, no safety factor", lambda G, T: apply_all((G / G.norm()).to(torch.bfloat16), cushioned[:T]).float()),
                ("optimal, no cushion, no safety factor", lambda G, T: apply_all((G / G.norm()).to(torch.bfloat16), raw[:T]).float())]
    trials = [matrix_with_singular_values(torch.logspace(-4, 0, 64), m=m, n=64, seed=s, dtype=torch.float32)
              for s in range(4) for m in (64, 256)]
    print("    bfloat16 arithmetic on 8 matrices (64 x 64 and 256 x 64, singular values 1e-4 to 1): runs whose largest")
    print("    singular value stays below 1.2, and the largest value seen, after 5 / 8 / 12 iterations:")
    for name, f in variants:
        cells = []
        for T in (5, 8, 12):
            tops = []
            for G in trials:
                X = f(G, T).double()
                tops.append(float(torch.linalg.svdvals(X).max()) if bool(torch.isfinite(X).all()) else math.inf)
            cells.append(f"{sum(v < 1.2 for v in tops)}/8 (max {max(tops):.3g})")
        print(f"      {name:46s} " + "   ".join(cells))
    print("    paper: round-off can push a singular value just above the design interval, where the polynomial grows fast,")
    print("    so it could grow to infinity; replacing p(x) by p(x / 1.01) prevents that.")

    # ---- 4. Muon on a small GPT ----
    train_stream, valid_stream, vocab = load_corpus()
    probe = TinyGPT(len(vocab), n_ctx=N_CTX)
    mu, ad = split_params(probe)
    print(f"\n[4] TinyStories as characters: {len(train_stream):,} training and {len(valid_stream):,} validation characters,"
          f" vocabulary {len(vocab)}.")
    print(f"    TinyGPT: 2 blocks, d = 64, 4 heads, context {N_CTX}; Muon trains {len(mu)} matrices"
          f" ({sum(p.numel() for p in mu):,} parameters), AdamW the other {sum(p.numel() for p in ad):,}")
    print(f"    (embeddings, unembedding, layer-norm vectors). {N_STEPS} updates of {BATCH} x {N_CTX} characters, Muon lr {MUON_LR},")
    print(f"    AdamW lr {ADAMW_LR}, beta 0.9, no weight decay, constant for 40% of the updates then linear decay, float32.")
    print("    Every orthogonaliser runs five iterations, as in the paper. Same initial weights and batches for a given seed.")
    methods = [("muon-NewtonSchulz5", newton_schulz), ("muon-Jordan", jordan), ("muon-PolarExp", polar_express),
               ("muon-exact (SVD)", polar_svd)]
    results = {}
    for name, f in methods + [("adamw only", None)]:
        rows = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = TinyGPT(len(vocab), n_ctx=N_CTX)
            if f is None:
                opt = torch.optim.AdamW(model.parameters(), lr=ADAMW_LR, weight_decay=0.0)
                g, losses = torch.Generator().manual_seed(seed), []
                for t in range(N_STEPS):
                    x, y = get_batch(train_stream, BATCH, N_CTX, g)
                    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
                    opt.zero_grad(); loss.backward()
                    opt.param_groups[0]["lr"] = ADAMW_LR * lr_multiplier(t, N_STEPS)
                    opt.step(); losses.append(loss.item())
            else:
                losses = train(model, train_stream, N_STEPS, f, muon_lr=MUON_LR, adamw_lr=ADAMW_LR, batch_size=BATCH,
                               n_ctx=N_CTX, seed=seed)
            rows.append((float(np.mean(losses[-20:])), evaluate(model, valid_stream, N_CTX)))
        results[name] = rows
    print("      method                 train loss (last 20 updates)   validation loss, mean over seeds   per seed")
    for name, rows in results.items():
        print(f"      {name:22s} {np.mean([r[0] for r in rows]):12.3f} {'':16s} {np.mean([r[1] for r in rows]):12.3f}"
              f"{'':22s}" + "  ".join(f"{r[1]:.3f}" for r in rows))
    val = {k: float(np.mean([r[1] for r in rows])) for k, rows in results.items()}
    spread = max(max(r[1] for r in results[k]) - min(r[1] for r in results[k]) for k in ("muon-Jordan", "muon-PolarExp"))
    order = sorted((k for k, _ in methods), key=lambda k: val[k])
    pe_j = val["muon-Jordan"] - val["muon-PolarExp"]
    wins = sum(a[1] < b[1] for a, b in zip(results["muon-PolarExp"], results["muon-Jordan"]))
    print("    ours, best to worst validation loss: " + " < ".join(order) + ".")
    print(f"    Polar Express minus Jordan: {-pe_j:+.3f} (lower on {wins} of {len(SEEDS)} seeds); largest seed-to-seed range of"
          f" either method: {spread:.3f}.")
    if abs(pe_j) < spread:
        print("    That gap is smaller than the spread between seeds, so this run does not separate the two methods.")
        ns_gap = val["muon-NewtonSchulz5"] - max(val["muon-Jordan"], val["muon-PolarExp"])
        print(f"    Newton-Schulz is behind both by {ns_gap:.3f}, " + ("more" if ns_gap > spread else "no more") + " than that spread.")
    else:
        print("    That gap is larger than the spread between seeds." if pe_j > 0 else
              "    Jordan's method is ahead here by more than the spread between seeds: the paper's ordering is not reproduced.")
    print("    paper, best final validation loss on 1B tokens of FineWeb:")
    for model_name, rows in PAPER_GPT2:
        print(f"      {model_name}: " + ", ".join(f"{k} {v:.3f}" for k, v in rows))
    print("    The paper finds Polar Express ahead of Jordan's and You's methods at every learning rate, no gain from the")
    print("    exact SVD over five or six iterations, and no consistent difference between the methods on image classifiers.")
    print(f"\n[done in {time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()

