# OPAO — an asteroid's spin, measured by its onboard camera

<p align="center">
  <img src="docs/figures/hero.gif" width="448" alt="Itokawa spinning: in orange the surface details opao tracks, in blue the spin axis it finds">
</p>

<p align="center">
  <img alt="Rust 2024" src="https://img.shields.io/badge/Rust-2024-b7410e">
  <img alt="dependencies: nalgebra, png" src="https://img.shields.io/badge/dependencies-nalgebra%20%C2%B7%20png-555555">
  <img alt="SVD written by hand" src="https://img.shields.io/badge/SVD-written%20by%20hand-257de0">
  <img alt="QUEST certified in Lean 4" src="https://img.shields.io/badge/QUEST-certified%20in%20Lean%204-6a4ce2">
</p>

A probe approaches a small asteroid (Tianwen-2 and Kamoʻoalewa, Hayabusa and Itokawa) and films it as it
spins. From these images, **OPAO** works out the spin **period**, the direction of the spin **axis** and their
**error bars**. The program is written in Rust and has only two dependencies. It uses a hand-written SVD and a
faster variant of QUEST, which stops as soon as a certificate proven in Lean 4 guarantees its answer.

- **Accurate on real shapes.** Over 30 min of images: period within 0.6% and axis within 0.5° for a sphere,
  Kamoʻoalewa and Ryugu; 0.25% and 1.5° for Itokawa (two lobes and a concave neck).
- **Seven algorithms for Wahba's problem on the same bench**: TRIAD, SVD (hand-written Jacobi and nalgebra),
  q-method, QUEST, FOAM and certified QUEST, designed from Lean 4 proofs. The bench measures their accuracy
  against noise, the digits they keep when the problem is ill-conditioned, their behaviour near the half-turn
  and their speed.
- **An algorithm derived from Lean 4 proofs** (Mathlib): certified QUEST stops after a single Newton step as
  soon as a certificate, checked on every call, guarantees that its loss exceeds the least loss by a factor of
  at most 1 + 10⁻⁹. Lean proves, over the reals, that this certificate is enough. Certified QUEST is 13 to 14%
  faster than QUEST up to 32 directions, and 3 to 5 times more accurate in a narrow cone and at the half-turn.
- **A reproducible measurement bench**: 4 shapes, 3 axis tilts, 2 durations, 3 pipeline stages and
  7 solvers. The 360 runs take about twenty seconds, from a single command.

## How it works

```mermaid
flowchart LR
    A["PNG images"] --> B["Limb<br/>Kåsa circle"]
    B --> C["Dark details<br/>sub-pixel centroids"]
    C --> D["Matching<br/>frame to frame"]
    D --> E["Wahba<br/>7 solvers"]
    E --> F["Initial ω<br/>sphere model"]
    F --> G["Bundle adjustment<br/>Gauss-Newton, Schur"]
    G --> H["Rematching<br/>with the fitted model"]
    H --> G
    G --> I["Period, axis,<br/>error bars"]
```

1. **Each image**: OPAO finds the limb (a circle fitted to the lit edge), then the dark surface details, to a
   tenth of a pixel.
2. **Each pair of images**: the details are matched, then Wahba's problem gives the rotation between the two
   images. The mean of these rotations gives a first angular velocity. It is right only if the body is a
   sphere: between two images, a detail moves by the angle times its depth, and only a sphere fixes that
   depth.
3. **All images at once**: the matches, chained from image to image, give the track of each detail. The
   angular velocity, the image of the centre and the 3D position of each detail are fitted together
   (Gauss-Newton, with a Schur complement that reduces the system to 5 × 5). The curvature of the tracks gives
   the spin, whatever the shape of the body.
4. **Rematching**: the fitted model predicts where each detail goes. The details are matched again, within
   2 px, then fitted again (two rounds). This step brings Itokawa's axis error down from 21° to 1.5°.

## Seven algorithms for Wahba's problem

Between two images, the rotation $R$ sought is the one that best brings the directions $a_i$ of the details
onto their directions $b_i$ in the next image:

$$\min_{R \in SO(3)} \sum_i \lVert b_i - R\,a_i \rVert^2 \quad\Longleftrightarrow\quad \max_{R \in SO(3)} \operatorname{tr}\big(R\,B^\top\big), \qquad B = \sum_i b_i\,a_i^\top$$

This is Wahba's problem (1965), which every attitude sensor solves. The file
[`wahba.rs`](src/core_cam/wahba.rs) implements seven solutions:

| solver | principle | reference |
|---|---|---|
| **TRIAD** | two directions build a frame on each side; not optimal | Black 1964 |
| **SVD Jacobi** | $R = U\,\mathrm{diag}(1, 1, \pm 1)\,V^\top$ from the SVD of $B$, computed by one-sided Jacobi and written by hand ([`lib.rs`](src/lib.rs)) | Markley 1988 |
| **SVD nalgebra** | the same method, with the library's SVD | |
| **q-method** | the optimal quaternion is the dominant eigenvector of a 4 × 4 symmetric matrix, $K$ | Davenport 1968 |
| **QUEST** | $\lambda_{\max}$ of $K$ by Newton's method, then the quaternion by a closed-form formula, with sequential rotations near the half-turn | Shuster & Oh 1981 |
| **Certified QUEST** | QUEST without a change of frame: the quaternion is a column of $\operatorname{adj}(\lambda I - K)$, and Newton's method stops after one step as soon as a certificate proven in Lean 4 holds ([below](#certified-quest-in-lean-4)) | this repository, after ESOQ (Mortari 1997) |
| **FOAM** | $\lambda_{\max}$ by Newton, then $R$ by a closed-form formula in $B$, $\operatorname{adj} B$ and $B B^\top B$ | Markley 1993 |

The bench ([`examples/wahba_bench.rs`](examples/wahba_bench.rs)) feeds the same vectors to every solver. Here
is what it shows:

- **Against noise, the six optimal solvers reach the Cramér–Rao bound**, below which no unbiased estimator
  goes. TRIAD keeps only two directions out of twenty and is 3.6 times less accurate.
- **When the directions crowd into a narrow cone, the hand-written Jacobi SVD is the most accurate.** Without
  noise, for a 0.01° cone, its error stays at 5·10⁻¹¹°, while nalgebra's SVD drifts by 25°. The reason:
  nalgebra computes the 3 × 3 SVD from the eigenvalues of $B^\top B$ (the method of McAdams et al., designed
  for GPUs), which squares the condition number. One-sided Jacobi works on $B$ itself and keeps the relative
  accuracy of the small singular values (Demmel & Veselić 1992). The methods that go through $K$ (q-method,
  both QUESTs, FOAM) sit in between.
- **Without Shuster's sequential rotations, QUEST loses the half-turn**: 166° of error at 180°. With them, its
  error stays at 10⁻¹³°. Certified QUEST does not need them, since the column it keeps does not vanish: its
  error stays at 3·10⁻¹⁴°. The bench caught the first version of this code, which did not test the right
  criterion for changing frames.
- **QUEST, certified QUEST and FOAM are 5 to 9 times faster** than the SVD and eigenvalue methods: they solve a
  quartic equation by Newton's method instead of decomposing a matrix. Certified QUEST, which stops after one
  Newton step, is 13 to 14% faster than QUEST up to 32 directions, where FOAM keeps a 7 to 9% lead. Beyond
  that, the sum $B = \sum_i b_i a_i^\top$ takes most of the time and the gaps shrink: 1 to 3% at 512
  directions.

| solver | RMS error, noise 10⁻³ rad | worst error, 0.1° cone | worst error at 180° | time, 32 directions |
|---|---|---|---|---|
| SVD Jacobi (lib.rs) | 2.8·10⁻²° | 5.4·10⁻¹²° | 4.6·10⁻¹⁴° | 685 ns |
| SVD nalgebra | 2.8·10⁻²° | 6.9·10⁻³° | 6.9·10⁻¹⁴° | 532 ns |
| q-method (Davenport) | 2.8·10⁻²° | 3.8·10⁻⁸° | 1.1·10⁻¹³° | 586 ns |
| QUEST | 2.8·10⁻²° | 3.6·10⁻⁸° | 1.7·10⁻¹³° | 100 ns |
| Certified QUEST (Lean 4) | 2.8·10⁻²° | 1.2·10⁻⁸° | 3.3·10⁻¹⁴° | 86 ns |
| FOAM | 2.8·10⁻²° | 1.2·10⁻⁸° | 5.1·10⁻¹⁴° | 80 ns |
| TRIAD | 1.0·10⁻¹° | 3.1·10⁻¹²° | 3.7·10⁻¹⁴° | 349 ns |
| *Cramér–Rao bound* | 2.8·10⁻²° | | | |

*Measured on an Apple M3, 1,000 draws per point.*

In the pipeline (`opao --wahba <solver>`), the six optimal solvers give exactly the same result. TRIAD,
inaccurate and thrown by the slightest wrong match, derails the tracking of the details:

| solver | pairs alone (sphere model) | full pipeline |
|---|---|---|
| SVD Jacobi, SVD nalgebra, q-method, QUEST, certified QUEST, FOAM | 55.34% · 49.3° | 0.57% · 1.5° |
| TRIAD | 67.10% · 112.6° | 50.94% · 106.1° |

*Worst period error · worst axis error, over the 4 shapes × 3 tilts, 30 min of images.*

The Jacobi SVD remains the default, because it is the most robust numerically. Its relative slowness costs
nothing here: Wahba takes under 0.5 ms of the 220 ms the spin computation takes.

## Certified QUEST in Lean 4

The bench measures, but it proves nothing. The [`lean/`](lean/) folder proves with Lean 4 and Mathlib, in exact
arithmetic over the reals, the conditions that the `quest-lean` variant of [`wahba.rs`](src/core_cam/wahba.rs)
checks on every call, and what they guarantee:

| theorem | statement |
|---|---|
| `attitude_mem` | every nonzero quaternion $q$ gives a rotation: $R(q) \in SO(3)$ |
| `exists_attitude` | every rotation comes from a quaternion (Rodrigues' identity, Shepperd's formula) |
| `gain_attitude` | Davenport's identity: $q^\top K\,q = \lvert q \rvert^2 \operatorname{tr}\big(R(q)\,B^\top\big)$ |
| `quest_kernel` | for every $\lambda$, Shuster's quaternion satisfies $(\lambda I - K)\,q = \psi(\lambda)\,e_4$, where $\psi$ is Markley's polynomial |
| `quest_halfTurns_sum` | the $\gamma$ of the four sequential rotations add up to $\psi'(\lambda)$ |
| `hasDerivAt_psi` | the slope Newton's method follows is indeed $\psi'(\lambda)$ |
| `det_shifted` | $\det(\lambda I - K) = \psi(\lambda)$, so column $j$ of $\operatorname{adj}(\lambda I - K)$, call it $c$, satisfies $(\lambda I - K)\,c = \psi(\lambda)\,e_j$ (`mulVec_column`) |
| `column_diag_sum` | the diagonal entries of $\operatorname{adj}(\lambda I - K)$ add up to $\psi'(\lambda)$: if three stay below $\psi'(\lambda)/4$, the fourth exceeds it (`column_last`) |
| `gain_column` | the column $c$ gives a rotation with gain $\lambda - \psi(\lambda)\,c_j / \lvert c \rvert^2$ |
| `root_le` | if $\lambda^2 \ge \lVert B \rVert^2$ and $\psi'(\lambda) > 0$, the next Newton step stays above every root of $\psi$ |
| `quadratic_le` | that step then bounds the quadratic form of $K$, hence the gain of every rotation (spectral theorem) |
| `certified_minimises` | if the certificate holds, the output's loss exceeds the least loss over all rotations by a factor of at most $1 + \eta$ |
| `column_minimises` | at $\lambda_{\max}$, the output minimises $\sum_i \lVert b_i - R\,a_i \rVert^2$ over all rotations |

**From proofs to algorithm.** QUEST computes $\lambda_{\max}$ by Newton's method, then the quaternion by
Shuster's formula. Near the half-turn, that quaternion tends to zero, and QUEST moves to one of three
sequential rotations. The proofs brought two shortcuts to light:

1. **A column of the adjugate that does not vanish.** Shuster's quaternion solves the same equation as the
   last column of $\operatorname{adj}(\lambda I - K)$ (`quest_kernel`, `mulVec_column`), and ESOQ
   (Mortari 1997) already takes the quaternion from this matrix. Shuster's four $\gamma$ add up to
   $\psi'(\lambda)$, as do the diagonal entries of the adjugate (`quest_halfTurns_sum`, `column_diag_sum`): one
   of them therefore exceeds $\psi'(\lambda)/4$. `quest-lean` first tries the column of the largest diagonal
   entry of $K$, as Shepperd's formula does, and keeps it if its diagonal entry exceeds $\psi'(\lambda)/4$; the
   fourth column tried needs no test (`column_last`). Most of the time, a single column is computed, with no
   change of frame. Rust gets it by Cayley–Hamilton, with products by $K$ that do not depend on $\lambda$.
2. **One Newton step, then a certificate.** `quest-lean` takes a single Newton step from $n$, the number of
   directions, and computes the column at that $\lambda_1$. If $\lambda_1^2 \ge \lVert B \rVert^2$ and
   $\psi'(\lambda_1) > 0$, the next step would bound $\lambda_{\max}$ (`root_le`), hence the gain of every
   rotation (`quadratic_le`): there is no need to take it. The gain of the output, for its part, is known
   exactly (`gain_column`). An inequality between these numbers then certifies that the output's loss exceeds
   the least loss by a factor of at most $1 + \eta$, with $\eta = 10^{-9}$ (`certified_minimises`): the attitude
   is then about $\sqrt{2 n \eta}$ standard deviations from the optimum, a thousandth for 500 directions. If the
   certificate fails (strong noise, mirrored data), `quest-lean` finishes Newton's method, like QUEST.

On the bench's 64 speed problems (noise of 10⁻³ rad), the certificate holds every time.

What the proofs do not cover:
- **rounding**: Lean reasons over exact reals, while Rust evaluates the certificate in floating point; the
  bench measures the rest;
- **the link between Rust and Lean**: Rust computes the column by Cayley–Hamilton, Lean defines it as a column
  of the adjugate. The test `quest_keeps_the_identities_proven_in_lean` checks, to within 10⁻⁹ on 100 random
  matrices, that the Rust column satisfies $(\lambda I - K)\,c = \psi(\lambda)\,e_j$, that the diagonal entries
  add up to $\psi'(\lambda)$, and that QUEST's formulas satisfy `quest_kernel` and `quest_halfTurns_sum`;
- **unit directions**: `certified_minimises` contains $\sum_i (\lvert a_i \rvert^2 + \lvert b_i \rvert^2)/2$,
  which Rust replaces with $n$;
- **Newton's convergence** when the certificate fails: the output is then optimal only if Newton reaches
  $\lambda_{\max}$ (`column_minimises`).

The theorems rest on no `sorry`, only on Lean's three standard axioms (`propext`, `Classical.choice`,
`Quot.sound`):

```bash
cd lean
lake exe cache get   # precompiled Mathlib, ~8 GB
lake build           # a few minutes on an Apple M3
```

## The pipeline, stage by stage

Each stage is run alone on the same images (`opao --stage pairs|tracks|rematch`).

**30 min, 120 images.** Worst error over the 3 axis tilts (period · axis):

| shape | pairs (sphere model) | tracks | rematch |
|---|---|---|---|
| sphere | 0.46% · 0.3° | 0.45% · 0.1° | 0.46% · 0.3° |
| Kamoʻoalewa | 5.90% · 8.5° | 1.41% · 2.2° | 0.28% · 0.5° |
| Ryugu | 2.92% · 4.5° | 0.42% · 0.3° | 0.57% · 0.3° |
| Itokawa | 55.34% · 49.3° | 6.23% · 20.9° | 0.25% · 1.5° |

**2.5 min, 11 images**, same conventions:

| shape | pairs (sphere model) | tracks | rematch |
|---|---|---|---|
| sphere | 1.84% · 1.4° | 3.67% · 2.2° | 4.31% · 3.2° |
| Kamoʻoalewa | 11.41% · 46.0° | 3.88% · 3.9° | 3.71% · 3.0° |
| Ryugu | 88.64% · 22.2° | 49.79% · 13.5° | 12.91% · 5.6° |
| Itokawa | 518.00% · 59.4° | 80.71% · 24.2° | 59.76% · 30.6° |

Over 30 min, every stage counts as soon as the body is irregular. For Itokawa, the sphere model misses the
period by 55%, fitting the tracks brings the error down to 6%, and rematching to 0.25%. On a sphere, the three
stages are equivalent, as they should be. Over 2.5 min (a tenth of a turn), such a short arc does not reveal
the depth of the details of a body as irregular as Itokawa: the error reaches 60%.

## The measurement bench

![The four shapes of the bench: sphere, Kamoʻoalewa, Ryugu, Itokawa](docs/figures/shapes.png)

The images are simulated by [`render/mesh.py`](render/mesh.py) from published shape models: a sphere,
Kamoʻoalewa (a 68 × 46 × 39 m ellipsoid, Zhang et al. 2026), Ryugu (Watanabe et al. 2019) and Itokawa
(Gaskell, PDS). The rendering includes Lommel-Seeliger shading, cast shadows, albedo spots and noise. Each
sequence has 120 images of 256 px in 16 bits, one every 15 s, for a 28 min period, with the axis at 30°, 60°
or 85° from the line of sight.

```bash
python3 simulation/bench.py            # the first time, also renders the images (~5 min); then ~20 s
python3 simulation/bench.py --reuse    # only redraws the figures, from out/bench/
```

The bench writes three files:
- `out/bench/wahba.json`, for the solvers;
- `out/bench/pipeline.json`, with the 360 runs of opao, one row per shape × tilt × duration × solver × stage;
- `out/bench/tables.md`, with the tables above.

It also redraws the figures in `docs/figures/`.

## Getting started

```bash
cargo test --lib                                     # unit tests
python3 simulation/test_end_to_end.py                # simulated images -> opao -> comparison with the truth
python3 render/sphere.py out/sequence && cargo run --release -- out/sequence
cargo run --release -- out/sequence --wahba quest --stage tracks --tracks out/details.json
cargo run --release --example wahba_bench            # the solver bench alone (JSON)
python3 simulation/shapes_study.py                   # real shapes, 3 tilts (~5 min) -> out/study
```

The image folder holds `frames.txt`, with one line `<time_s> <image.png>` per image (grayscale PNG, 8 or
16 bits). The output is JSON, in the camera frame (x right, y up, z towards the camera):
- `period_s`, `period_sigma_s`, `axis`, `axis_sigma_deg`, `omega_rad_s` and `omega_cov`;
- `tracks_used`, the number of fitted tracks: 0 means the estimate comes from the image pairs alone and assumes
  a sphere;
- the solver, the stage and the computation times.

With `--tracks`, OPAO also writes the position the final fit gives each tracked detail, image by image.

The shape models go in `out/shapes/`:
- Ryugu: `ryugu/SHAPE_SFM_49k_v20180804.obj`, from
  <https://data.darts.isas.jaxa.jp/pub/hayabusa2/paper/Watanabe_2019/>;
- Itokawa: `itokawa/ver64q.tab`, from
  <https://data.darts.isas.jaxa.jp/pub/pds3/hay-a-amica-5-itokawashape-v1.0/data/vertex/>.

`render/mesh.py` also renders `sphere` and `kamooalewa`; the `--no-shadows` option removes cast shadows.

## Error bars and known limits

The error bars come from the spread between tracks ("sandwich" covariance). At the start, a prior puts each
detail on the sphere of the limb. It stabilises the fit, but it does not enter the error bars as information:
over a short arc, the images tell the depth poorly, and the body is not a sphere.

- **Orthographic projection.** The body is assumed small compared with its distance, of any shape, with details
  fixed on its surface. Over 2.5 min, the error stays at worst at 4.3% and 3.2° for the sphere, Kamoʻoalewa
  and Ryugu, except for Ryugu with the axis 60° from the line of sight (13%, 5.6°).
- **Camera fixed in inertial space** during the sequence. Otherwise, the probe's attitude (SPICE) would be
  needed.
- **Steady spin** about a fixed axis, of less than about 5° between two images.
- **Coverage of the error bars.** They cover the truth within 3 σ for the sphere, Kamoʻoalewa and Ryugu (at
  worst 3.6 σ), and for Itokawa over 11 images, except its axis at 30° from the line of sight (6 σ).
  - Over 30 min, those of Itokawa's axis are too small by half: 4 to 5 σ for 1° of error, with or without cast
    shadows. The centroids of its details probably keep a common bias, which the spread between tracks does
    not see.
  - They do not cover the probe's attitude errors either.

## Code layout

| File | Role |
|---|---|
| `src/lib.rs` | one-sided Jacobi SVD, written by hand |
| `src/core_cam/limb.rs` | circle of the limb, fitted to the lit edge of the disk |
| `src/core_cam/features.rs` | dark surface details (sub-pixel centroids), lifted onto the sphere |
| `src/core_cam/wahba.rs` | seven solvers of Wahba's problem: TRIAD, SVD (Jacobi, nalgebra), q-method, QUEST, certified QUEST, FOAM |
| `src/core_cam/attitude.rs` | matching between two images, then Wahba robust to wrong matches |
| `src/core_cam/spin.rs` | mean angular velocity of the pairs, period, axis, error bars |
| `src/core_cam/bundle.rs` | fit of the details' tracks: ω, centre, 3D position of each detail |
| `src/core_cam/algo.rs` | chains it all: images, pairs, tracks, rematching, with the chosen solver and stage |
| `src/main.rs` | command line: reads the PNGs, writes the JSON |
| `examples/wahba_bench.rs` | solver bench: noise and the Cramér–Rao bound, conditioning, half-turn, speed |
| `lean/Wahba/Rotation.lean` | proofs: quaternions and rotations (SO(3), Rodrigues, Shepperd, sequential rotations) |
| `lean/Wahba/Quest.lean` | proofs: Davenport's and Shuster's identities, Wahba's loss and gain |
| `lean/Wahba/Certified.lean` | proofs: the conditions certified QUEST checks, and what they guarantee |
| `render/sphere.py`, `render/mesh.py` | rendering of the image sequences (spotted sphere, real shapes) and of their truth |
| `simulation/test_end_to_end.py` | renders, measures, compares |
| `simulation/shapes_study.py` | real shapes × axis tilts: opao's errors against its error bars |
| `simulation/bench.py` | full bench: every solver and every stage on the same images; the figures and the README's tables |
| `.github/workflows/ci.yml` | continuous integration: clippy, tests, solver bench, end-to-end test, Lean proofs |

## Roadmap

- **Prove the floating-point computation too**: bound in Lean the rounding error of certified QUEST's
  certificate, which today holds only over the reals, and the convergence of Newton's method when it fails.
- Error bars of Itokawa's axis over 30 min, today too small by half.
- Probe attitude (SPICE) instead of a fixed camera, perspective projection, Hapke photometry.

## References

- G. Wahba, *A least squares estimate of satellite attitude*, SIAM Review 7, 1965.
- H. D. Black, *A passive system for determining the attitude of a satellite*, AIAA Journal 2, 1964 (TRIAD).
- P. B. Davenport, *A vector approach to the algebra of rotations with applications*, NASA TN D-4696, 1968 (q-method).
- M. D. Shuster, S. D. Oh, *Three-axis attitude determination from vector observations*, J. Guidance and Control 4, 1981 (QUEST).
- S. W. Shepperd, *Quaternion from rotation matrix*, J. Guidance and Control 1, 1978.
- F. L. Markley, *Attitude determination using vector observations and the singular value decomposition*, J. Astronautical Sciences 36, 1988.
- F. L. Markley, *Attitude determination using vector observations: a fast optimal matrix algorithm*, J. Astronautical Sciences 41, 1993 (FOAM).
- D. Mortari, *ESOQ: a closed-form solution to the Wahba problem*, J. Astronautical Sciences 45, 1997.
- J. Demmel, K. Veselić, *Jacobi's method is more accurate than QR*, SIAM J. Matrix Anal. Appl. 13, 1992.
- A. McAdams et al., *Computing the singular value decomposition of 3 × 3 matrices with minimal branching and elementary floating point operations*, University of Wisconsin, 2011.
- L. de Moura, S. Ullrich, *The Lean 4 theorem prover and programming language*, CADE 28, 2021.
- The mathlib Community, *The Lean mathematical library*, CPP 2020.
- I. Kåsa, *A circle fitting procedure and its error analysis*, IEEE Trans. Instrum. Meas. 25, 1976.
- S. Watanabe et al., *Hayabusa2 arrives at the carbonaceous asteroid 162173 Ryugu*, Science 364, 2019 (shape of Ryugu).
- R. W. Gaskell et al., *Gaskell Itokawa shape model V1.0*, NASA Planetary Data System, 2008 (shape of Itokawa).
