import Wahba.Rotation

/-!
# Davenport and Shuster

Davenport's and Shuster's identities, with exact reals. `Wahba.Certified` builds the certified QUEST on
`gain_attitude`, `gain_le` and `loss_eq`.

* `gain_attitude` (Davenport): `qᵀ K q = |q|² tr(R(q) Bᵀ)`.
* `quest_kernel`: Shuster's `(x, γ)`, `quest_quaternion` in `src/core_cam/wahba.rs`, solves
  `(λ − K) q = ψ(λ) e₄` for every λ, as column 4 of adj(λ − K) does.
* `quest_halfTurns_sum`: the γ of Shuster's four sequential rotations add up to `ψ'(λ)`, as the diagonal
  of adj(λ − K) does (`column_diag_sum`).
* `gain_le`: no rotation beats a λ that bounds K's quadratic form.
* `loss_eq`: on rotations, Wahba's loss is a constant minus twice the gain.
-/

open Matrix

noncomputable section

namespace Wahba

/-- Wahba's gain `tr(R Bᵀ) = Σ bᵢᵀ R aᵢ` for `B = Σ b aᵀ`. -/
def gain (B R : Matrix (Fin 3) (Fin 3) ℝ) : ℝ := (R * Bᵀ).trace

/-- Davenport's `K = [[B + Bᵀ − σ I, z], [zᵀ, σ]]`, `σ = tr B`, `z = axial B`: `davenport` in wahba.rs. -/
def davenport (B : Matrix (Fin 3) (Fin 3) ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
  !![2 * B 0 0 - B.trace, B 0 1 + B 1 0, B 0 2 + B 2 0, axial B 0;
     B 1 0 + B 0 1, 2 * B 1 1 - B.trace, B 1 2 + B 2 1, axial B 1;
     B 2 0 + B 0 2, B 2 1 + B 1 2, 2 * B 2 2 - B.trace, axial B 2;
     axial B 0, axial B 1, axial B 2, B.trace]

lemma gain_rotPoly (B : Matrix (Fin 3) (Fin 3) ℝ) (q : Fin 4 → ℝ) :
    gain B (rotPoly q) = q ⬝ᵥ davenport B *ᵥ q := by
  simp only [gain, Matrix.trace_fin_three, Matrix.mul_apply, transpose_apply, Fin.sum_univ_three]
  simp [rotPoly, davenport, axial, Matrix.trace_fin_three, mulVec, dotProduct, Fin.sum_univ_four]
  ring

/-- **Davenport's identity**: `qᵀ K q = |q|² tr(R(q) Bᵀ)`, so the best rotation comes from the best
quaternion for K. -/
theorem gain_attitude (B : Matrix (Fin 3) (Fin 3) ℝ) {q : Fin 4 → ℝ} (hq : q ≠ 0) :
    gain B (attitude q) * (q ⬝ᵥ q) = q ⬝ᵥ davenport B *ᵥ q := by
  rw [← gain_rotPoly]
  simp only [gain, attitude, Matrix.smul_mul, trace_smul, smul_eq_mul]
  rw [mul_comm, ← mul_assoc, mul_inv_cancel₀ (dot_self_pos hq).ne', one_mul]

/-- Markley's form of the characteristic polynomial of K, `psi` in wahba.rs:
`ψ(λ) = (λ² − ‖B‖²)² − 8 λ det B − 4 ‖adj B‖²`. -/
def psi (B : Matrix (Fin 3) (Fin 3) ℝ) (lam : ℝ) : ℝ :=
  (lam ^ 2 - ∑ i, ∑ j, B i j ^ 2) ^ 2 - 8 * lam * B.det - 4 * ∑ i, ∑ j, adjugate B i j ^ 2

/-- Newton's slope in wahba.rs, `ψ'(λ) = 4 λ (λ² − ‖B‖²) − 8 det B`. -/
def dpsi (B : Matrix (Fin 3) (Fin 3) ℝ) (lam : ℝ) : ℝ :=
  4 * lam * (lam ^ 2 - ∑ i, ∑ j, B i j ^ 2) - 8 * B.det

/-- `dpsi` is the derivative of `psi`. -/
theorem hasDerivAt_psi (B : Matrix (Fin 3) (Fin 3) ℝ) (lam : ℝ) :
    HasDerivAt (psi B) (dpsi B lam) lam := by
  have hx := hasDerivAt_id' (x := lam)
  have hk := (hx.mul hx).sub_const (∑ i, ∑ j, B i j ^ 2)
  have h := ((hk.mul hk).sub ((hx.const_mul 8).mul_const B.det)).sub_const
    (4 * ∑ i, ∑ j, adjugate B i j ^ 2)
  convert h using 1
  · funext l
    simp only [psi, Pi.mul_apply, Pi.sub_apply]
    ring
  · simp only [dpsi, Pi.mul_apply]
    ring

/-- Shuster's closed form of the best quaternion, not normalised: `quest_quaternion` in wahba.rs.
`x = (α I + (λ − σ) S + S²) z`, `γ = (λ + σ) α − det S`, with `S = B + Bᵀ`, `σ = tr B`, `z = axial B` and
`α = λ² − σ² + tr adj S`. -/
def quest (B : Matrix (Fin 3) (Fin 3) ℝ) (lam : ℝ) : Fin 4 → ℝ :=
  let S := B + Bᵀ
  let α := lam ^ 2 - B.trace ^ 2 + (adjugate S).trace
  let x := (α • (1 : Matrix (Fin 3) (Fin 3) ℝ) + (lam - B.trace) • S + S * S) *ᵥ axial B
  ![x 0, x 1, x 2, (lam + B.trace) * α - S.det]

set_option maxHeartbeats 2000000 in
/-- **Shuster's quaternion solves `(λ − K) q = ψ(λ) e₄` for every λ**: at a root of ψ, it is an
eigenvector of K. -/
theorem quest_kernel (B : Matrix (Fin 3) (Fin 3) ℝ) (lam : ℝ) :
    (lam • (1 : Matrix (Fin 4) (Fin 4) ℝ) - davenport B) *ᵥ quest B lam = ![0, 0, 0, psi B lam] := by
  ext i
  fin_cases i <;>
    simp [quest, davenport, axial, psi, mulVec, dotProduct, Fin.sum_univ_four, Fin.sum_univ_three,
      Matrix.adjugate_fin_three, Matrix.det_fin_three, Matrix.trace_fin_three, Matrix.mul_apply,
      Matrix.one_apply] <;>
    ring

set_option maxHeartbeats 2000000 in
/-- **The γ of Shuster's four sequential rotations add up to ψ'(λ)**, whatever λ. -/
theorem quest_halfTurns_sum (B : Matrix (Fin 3) (Fin 3) ℝ) (lam : ℝ) :
    ∑ k, quest (B * halfTurn k) lam 3 = dpsi B lam := by
  simp [Fin.sum_univ_four, quest, halfTurn, dpsi, Matrix.adjugate_fin_three, Matrix.det_fin_three,
    Matrix.trace_fin_three, Matrix.mul_diagonal, Matrix.diagonal_mul, Fin.sum_univ_three]
  ring

/-- **No rotation beats λ** when λ bounds K's Rayleigh quotient, that is when λ ≥ λ_max(K). -/
theorem gain_le {B : Matrix (Fin 3) (Fin 3) ℝ} {lam : ℝ}
    (hmax : ∀ q, q ⬝ᵥ davenport B *ᵥ q ≤ lam * (q ⬝ᵥ q)) {R : Matrix (Fin 3) (Fin 3) ℝ}
    (hR : R ∈ SO(3)) : gain B R ≤ lam := by
  obtain ⟨q, hq, rfl⟩ := exists_attitude hR
  exact le_of_mul_le_mul_right (by rw [gain_attitude B hq]; exact hmax q) (dot_self_pos hq)

/-- Wahba's loss `Σ |bᵢ − R aᵢ|²`. -/
def loss {n : ℕ} (a b : Fin n → Fin 3 → ℝ) (R : Matrix (Fin 3) (Fin 3) ℝ) : ℝ :=
  ∑ i, (b i - R *ᵥ a i) ⬝ᵥ (b i - R *ᵥ a i)

/-- The attitude profile `B = Σ b aᵀ`: `profile` in wahba.rs. -/
def profile {n : ℕ} (a b : Fin n → Fin 3 → ℝ) : Matrix (Fin 3) (Fin 3) ℝ := ∑ i, vecMulVec (b i) (a i)

lemma loss_term {R : Matrix (Fin 3) (Fin 3) ℝ} (hR : Rᵀ * R = 1) (a b : Fin 3 → ℝ) :
    (b - R *ᵥ a) ⬝ᵥ (b - R *ᵥ a) = b ⬝ᵥ b + a ⬝ᵥ a - 2 * gain (vecMulVec b a) R := by
  have col : ∀ i j, ∑ k, R k i * R k j = (1 : Matrix (Fin 3) (Fin 3) ℝ) i j := fun i j => by
    simpa [Matrix.mul_apply] using congrFun (congrFun hR i) j
  have c00 := col 0 0; have c11 := col 1 1; have c22 := col 2 2
  have c01 := col 0 1; have c02 := col 0 2; have c12 := col 1 2
  simp [Fin.sum_univ_three] at c00 c11 c22 c01 c02 c12
  simp only [gain, Matrix.trace_fin_three, Matrix.mul_apply, transpose_apply, Fin.sum_univ_three]
  simp [Matrix.vecMulVec_apply, dotProduct, mulVec, Fin.sum_univ_three]
  linear_combination a 0 * a 0 * c00 + a 1 * a 1 * c11 + a 2 * a 2 * c22 + 2 * a 0 * a 1 * c01 +
    2 * a 0 * a 2 * c02 + 2 * a 1 * a 2 * c12

lemma gain_sum {n : ℕ} (B : Fin n → Matrix (Fin 3) (Fin 3) ℝ) (R : Matrix (Fin 3) (Fin 3) ℝ) :
    gain (∑ i, B i) R = ∑ i, gain (B i) R := by
  simp only [gain, Matrix.transpose_sum, Finset.mul_sum, Matrix.trace_sum]

/-- On rotations, Wahba's loss is a constant minus twice the gain. -/
theorem loss_eq {n : ℕ} (a b : Fin n → Fin 3 → ℝ) {R : Matrix (Fin 3) (Fin 3) ℝ} (hR : R ∈ SO(3)) :
    loss a b R = ∑ i, (b i ⬝ᵥ b i + a i ⬝ᵥ a i) - 2 * gain (profile a b) R := by
  simp only [loss, profile, gain_sum, loss_term (so3_mats hR).2.1, Finset.mul_sum, Finset.sum_sub_distrib]

end Wahba
