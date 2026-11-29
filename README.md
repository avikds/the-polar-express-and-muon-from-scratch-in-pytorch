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

## Results

```
[1] Offline stage: optimal_composition(l = 1e-3, 8 iterations), cushion 0.02407 as in the paper's code.
      t        l_t        u_t            a            b            c   error bound 1 - l_(t+1)
      1   0.001000   1.000000     8.287212   -23.595887    17.300387   9.92e-01
      2   0.008287   1.991713     4.107059    -2.947850     0.544843   9.66e-01
      3   0.034034   1.965966     3.948691    -2.908902     0.551819   8.66e-01
      4   0.134276   1.865724     3.318420    -2.488488     0.510049   5.60e-01
      5   0.439583   1.560417     2.300652    -1.668904     0.418807   1.24e-01
      6   0.876441   1.123559     1.891301    -1.267996     0.376804   1.18e-03
      7   0.998815   1.001185     1.875001    -1.250002     0.375000   1.04e-09
      8   1.000000   1.000000     1.875000    -1.250000     0.375000   0.00e+00
    largest difference from the eight polynomials printed in the paper: 3.9e-09
    one uncushioned optimal step on [0.001, 1] lifts the lower end to 0.00518 (cubic) or 0.00847 (quintic);
    Newton-Schulz lifts it to 0.00150 (cubic) or 0.00187 (quintic), Jordan's quintic to 0.00344.

[2] Convergence, spectral-norm error to the exact polar factor. 64 x 64 matrix, singular values evenly spaced
    on a log scale from 1e-6 to 1 (the paper's synthetic test); all methods use degree-5 polynomials.
      iteration   Newton-Schulz 5           Jordan  PolarExp l=1e-6  PolarExp l=1e-4  PolarExp l=1e-8
              0             1.000            1.000            1.000            1.000            1.000
              2             1.000            1.000            1.000            1.000            1.000
              4             1.000            1.000            0.999            0.999            1.000
              6             1.000            0.998            0.990            0.994            1.000
              8             1.000            0.980            0.835            0.975            0.998
             10             0.999            0.767            0.080            0.913            0.969
             12             0.998            0.318            3e-11            0.702            0.599
             14             0.993            0.318            2e-11            0.180            0.005
             16             0.977            0.318            2e-11            5e-06            2e-11
             17             0.956            0.318            2e-11            2e-11            2e-11
             18             0.918            0.318            2e-11            2e-11            2e-11
             19             0.847            0.318            2e-11            2e-11            2e-11
             20             0.718            0.318            2e-11            2e-11            2e-11
             21             0.498            0.318            2e-11            2e-11            2e-11
             22             0.205            0.318            2e-11            2e-11            2e-11
             23             0.018            0.318            2e-11            2e-11            2e-11
             24             2e-05            0.318            2e-11            2e-11            2e-11
             25             2e-11            0.318            2e-11            2e-11            2e-11
             26             2e-11            0.318            2e-11            2e-11            2e-11
    ours: Newton-Schulz error after 17 iterations 0.956; Jordan 0.318 at iteration 11 and 0.318 at 26;
    Polar Express with l = sigma_min 3.2e-04 at iteration 11. Error below 0.01 at iteration 11 (Polar Express) and 24 (Newton-Schulz).
    With l off by 100 the error stays below Jordan's from iteration 14 on (l too large) and from 13 on (l too small).
    paper: Newton-Schulz makes almost no progress for the first 17 iterations; Jordan reaches about 0.3 after 11
    and stops; Polar Express with l = sigma_min has excellent accuracy after 11 and is about twice as fast as
    Newton-Schulz; with l wrong by two orders of magnitude it does not beat Jordan until iteration 13 or 14.
    (The paper also plots You's six-polynomial method; its coefficients are not printed there, so it is not run.)

[3] What five iterations do to a singular value (relative to the largest), float64:
      start                 1e-05    1e-04    1e-03    1e-02    1e-01    1e+00
      Newton-Schulz 5       0.000    0.002    0.023    0.227    0.996    1.000
      Jordan                0.005    0.048    0.468    0.697    0.709    0.702
      Polar Express         0.010    0.096    0.837    1.048    0.902    0.870
    paper: five iterations of Polar Express map singular values above 1e-3 close to 1 and those below 1e-4
    close to 0, and GPT-2 training was insensitive to the singular values below about 1e-3 of the largest.
    bfloat16 arithmetic on 8 matrices (64 x 64 and 256 x 64, singular values 1e-4 to 1): runs whose largest
    singular value stays below 1.2, and the largest value seen, after 5 / 8 / 12 iterations:
      stored polynomials with the 1.01 safety factor 8/8 (max 1.12)   8/8 (max 1.01)   8/8 (max 1.01)
      cushioned, no safety factor                    2/8 (max 29.1)   3/8 (max inf)   3/8 (max inf)
      optimal, no cushion, no safety factor          3/8 (max 2.18)   6/8 (max 5.49e+21)   6/8 (max inf)
    paper: round-off can push a singular value just above the design interval, where the polynomial grows fast,
    so it could grow to infinity; replacing p(x) by p(x / 1.01) prevents that.

[4] TinyStories as characters: 2,492,754 training and 100,000 validation characters, vocabulary 48.
    TinyGPT: 2 blocks, d = 64, 4 heads, context 32; Muon trains 8 matrices (98,304 parameters), AdamW the other 8,832
    (embeddings, unembedding, layer-norm vectors). 250 updates of 16 x 32 characters, Muon lr 0.03,
    AdamW lr 0.003, beta 0.9, no weight decay, constant for 40% of the updates then linear decay, float32.
    Every orthogonaliser runs five iterations, as in the paper. Same initial weights and batches for a given seed.

      method                 train loss (last 20 updates)   validation loss, mean over seeds   per seed
      muon-NewtonSchulz5            2.051                         2.030                      2.029  1.995  2.065
      muon-Jordan                   1.884                         1.848                      1.830  1.847  1.867
      muon-PolarExp                 1.879                         1.846                      1.839  1.846  1.852
      muon-exact (SVD)              1.876                         1.844                      1.839  1.835  1.858
      adamw only                    2.134                         2.119                      2.094  2.121  2.143
    ours, best to worst validation loss: muon-exact (SVD) < muon-PolarExp < muon-Jordan < muon-NewtonSchulz5.
    Polar Express minus Jordan: -0.002 (lower on 2 of 3 seeds); largest seed-to-seed range of either method: 0.037.
    That gap is smaller than the spread between seeds, so this run does not separate the two methods.
    Newton-Schulz is behind both by 0.182, more than that spread.
    paper, best final validation loss on 1B tokens of FineWeb:
      GPT-2 Small: adamw 4.197, muon-Jordan 3.639, muon-You 3.629, muon-PolarExp 3.588
      GPT-2 Large: muon-Jordan 3.398, muon-You 3.399, muon-PolarExp 3.340
    The paper finds Polar Express ahead of Jordan's and You's methods at every learning rate, no gain from the
    exact SVD over five or six iterations, and no consistent difference between the methods on image classifiers.

[done in 54s]
```
