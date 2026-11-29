# The Polar Express and Muon from Scratch in PyTorch

The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm (Amsel, Persson, Musco and Gower, 2025; ICLR 2026), rebuilt in PyTorch on a CPU. Muon steps along the polar factor of the momentum matrix, and the paper is about computing that factor with matrix products only. Compute the exact polar factor with an SVD, write an odd matrix polynomial with Horner's rule, and build the two baselines the paper compares against: Newton-Schulz and Jordan's quintic. Then derive Polar Express: the optimal cubic in closed form, the optimal quintic with the paper's short Remez iteration, and the greedy composition with cushioning and recentring that reproduces the eight polynomials printed in the paper, together with the error bound the theory gives after each iteration. Assemble the method as the paper's code runs it, with the 1.01 safety factor for bfloat16, and measure convergence on matrices with chosen singular values. Finally write Muon with a pluggable orthogonaliser, the paper's split between Muon and AdamW and its learning-rate schedule, and train a small GPT on TinyStories. The final script repeats the paper's convergence comparison, shows what the safety factor prevents in bfloat16, and prints the losses of Muon under each orthogonaliser next to the paper's GPT-2 numbers, with the gaps and the seed-to-seed spread stated plainly.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** polar_svd
- [x] **2.** odd_poly
- [x] **3.** newton_schulz
- [x] **4.** jordan
- [x] **5.** optimal_cubic
- [x] **6.** optimal_quintic
- [x] **7.** optimal_composition
- [x] **8.** error_bounds
- [x] **9.** polar_express
- [x] **10.** convergence
- [x] **11.** Muon
- [x] **12.** split_params
- [x] **13.** lr_multiplier
- [x] **14.** train

---

Built on Deep-ML.
