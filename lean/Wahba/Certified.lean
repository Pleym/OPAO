import Wahba.Quest

/-!
# The certified QUEST

`quest_lean` in `src/core_cam/wahba.rs` takes its quaternion from a column of adj(λ − K), and stops
Newton's method as soon as a certificate holds. What it checks at run time are the hypotheses below.

* `det_shifted` : det(λ − K) = ψ(λ), Markley's polynomial.
* `mulVec_column` : the column c of adj(λ − K) solves (λ − K) c = ψ(λ) e_j.
* `column_diag_sum` : the diagonal of adj(λ − K) adds up to ψ'(λ), so (`column_last`) if three of its
  entries fall short of ψ'(λ)/4 the fourth exceeds it: the last column tried needs no test.
* `gain_column` : the attitude of c turns B with gain λ − ψ(λ) c_j / |c|².
* `root_le` : Newton's step from a λ with λ² ≥ ‖B‖² and ψ'(λ) > 0 stays above every root of ψ.
* `quadratic_le` : then the step bounds K's quadratic form too (spectral theorem).
* `certified_minimises` : when the certificate holds, the attitude's loss is within a factor 1 + η of
  the least loss over all rotations.
* `column_minimises` : at the largest root of ψ, the attitude is the best rotation.
-/

open Matrix

noncomputable section

namespace Wahba

/-- λ − K. -/
def shifted (B : Matrix (Fin 3) (Fin 3) ℝ) (lam : ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
  lam • (1 : Matrix (Fin 4) (Fin 4) ℝ) - davenport B

/-- Column j of adj(λ − K): the quaternion of the certified QUEST. -/
def column (B : Matrix (Fin 3) (Fin 3) ℝ) (lam : ℝ) (j : Fin 4) : Fin 4 → ℝ :=
  fun i => adjugate (shifted B lam) i j

set_option maxHeartbeats 4000000 in
/-- The characteristic polynomial of K is Markley's ψ. -/
theorem det_shifted (B : Matrix (Fin 3) (Fin 3) ℝ) (lam : ℝ) : (shifted B lam).det = psi B lam := by
  rw [Matrix.det_succ_row_zero, Fin.sum_univ_four]
  simp [shifted, davenport, axial, psi, Matrix.det_fin_three, Matrix.adjugate_fin_three,
    Matrix.trace_fin_three, Fin.sum_univ_three, Fin.succAbove, Fin.lt_def]
  ring

/-- Each column of the adjugate solves (λ − K) c = ψ(λ) e_j. -/
theorem mulVec_column (B : Matrix (Fin 3) (Fin 3) ℝ) (lam : ℝ) (j : Fin 4) :
    shifted B lam *ᵥ column B lam j = Pi.single j (psi B lam) := by
  ext i
  have h := congrFun (congrFun (Matrix.mul_adjugate (shifted B lam)) i) j
  rw [Matrix.mul_apply, det_shifted, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul] at h
  rw [Pi.single_apply]
  simp only [mulVec, dotProduct, column, h]
  split_ifs <;> simp

set_option maxHeartbeats 4000000 in
/-- The diagonal of adj(λ − K) adds up to ψ'(λ) (Jacobi's formula, for this K). -/
theorem column_diag_sum (B : Matrix (Fin 3) (Fin 3) ℝ) (lam : ℝ) :
    ∑ j, column B lam j j = dpsi B lam := by
  norm_num [column, shifted, davenport, axial, dpsi, Fin.sum_univ_succ,
    Matrix.adjugate_fin_succ_eq_det_submatrix, Matrix.det_fin_three, Matrix.trace_fin_three, Fin.succAbove]
  ring

/-- If three diagonal entries of adj(λ − K) fall short of ψ'(λ)/4, the fourth exceeds it. -/
theorem column_last {B : Matrix (Fin 3) (Fin 3) ℝ} {lam : ℝ} {j : Fin 4}
    (h : ∀ k ≠ j, column B lam k k < dpsi B lam / 4) : dpsi B lam / 4 < column B lam j j := by
  by_contra hj
  push Not at hj
  obtain ⟨k, hk⟩ := (by decide : ∀ j : Fin 4, ∃ k : Fin 4, k ≠ j) j
  have hlt : ∑ i, column B lam i i < ∑ _i : Fin 4, dpsi B lam / 4 :=
    Finset.sum_lt_sum (fun i _ => if hi : i = j then hi ▸ hj else (h i hi).le) ⟨k, Finset.mem_univ k, h k hk⟩
  rw [column_diag_sum, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hlt
  linarith

lemma column_ne_zero {B : Matrix (Fin 3) (Fin 3) ℝ} {lam : ℝ} {j : Fin 4}
    (hpos : 0 < column B lam j j) : column B lam j ≠ 0 := fun h => by
  have := congrFun h j
  simp only [Pi.zero_apply] at this
  linarith

/-- The attitude of a column c of adj(λ − K) turns B with gain λ − ψ(λ) c_j / |c|². -/
theorem gain_column (B : Matrix (Fin 3) (Fin 3) ℝ) (lam : ℝ) (j : Fin 4) (hc : column B lam j ≠ 0) :
    gain B (attitude (column B lam j)) * (column B lam j ⬝ᵥ column B lam j) =
      lam * (column B lam j ⬝ᵥ column B lam j) - psi B lam * column B lam j j := by
  have hK : davenport B = lam • (1 : Matrix (Fin 4) (Fin 4) ℝ) - shifted B lam := by
    rw [shifted, sub_sub_cancel]
  rw [gain_attitude B hc, hK, sub_mulVec, smul_mulVec, one_mulVec, mulVec_column, dotProduct_sub,
    dotProduct_smul, smul_eq_mul, dotProduct_single]
  ring

/-- Newton's step from a λ with λ² ≥ ‖B‖² and ψ'(λ) > 0 does not pass any root of ψ: Taylor's
formula for the quartic, ψ(λ) = ψ'(λ) e − e² (2 (λ² − ‖B‖²) + (λ + ρ)²) with e = λ − ρ. -/
theorem root_le {B : Matrix (Fin 3) (Fin 3) ℝ} {mu rho : ℝ} (hsq : ∑ i, ∑ j, B i j ^ 2 ≤ mu ^ 2)
    (hslope : 0 < dpsi B mu) (hroot : psi B rho = 0) : rho ≤ mu - psi B mu / dpsi B mu := by
  have key : psi B mu = dpsi B mu * (mu - rho) -
      (mu - rho) ^ 2 * (2 * (mu ^ 2 - ∑ i, ∑ j, B i j ^ 2) + (mu + rho) ^ 2) := by
    simp only [psi, dpsi] at hroot ⊢
    linear_combination hroot
  have hQ : 0 ≤ (mu - rho) ^ 2 * (2 * (mu ^ 2 - ∑ i, ∑ j, B i j ^ 2) + (mu + rho) ^ 2) :=
    mul_nonneg (sq_nonneg _) (by linarith [sq_nonneg (mu + rho)])
  rw [le_sub_comm, div_le_iff₀ hslope]
  linarith

lemma davenport_transpose (B : Matrix (Fin 3) (Fin 3) ℝ) : (davenport B)ᵀ = davenport B := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [davenport] <;> ring

lemma shifted_isHermitian (B : Matrix (Fin 3) (Fin 3) ℝ) (lam : ℝ) : (shifted B lam).IsHermitian := by
  rw [Matrix.IsHermitian, conjTranspose_eq_transpose_of_trivial, shifted, Matrix.transpose_sub,
    Matrix.transpose_smul, Matrix.transpose_one, davenport_transpose]

/-- If every root of ψ is at most μ, μ bounds K's quadratic form: μ − K is positive semidefinite, for
an eigenvalue ν of μ − K makes μ − ν an eigenvalue of K, a root of ψ. -/
theorem quadratic_le {B : Matrix (Fin 3) (Fin 3) ℝ} {mu : ℝ} (hroots : ∀ rho, psi B rho = 0 → rho ≤ mu)
    (q : Fin 4 → ℝ) : q ⬝ᵥ davenport B *ᵥ q ≤ mu * (q ⬝ᵥ q) := by
  have hN := shifted_isHermitian B mu
  have hpsd : (shifted B mu).PosSemidef := hN.posSemidef_iff_eigenvalues_nonneg.mpr fun i => by
    obtain ⟨ν, v, hν, hv, hv0⟩ : ∃ ν : ℝ, ∃ v : Fin 4 → ℝ, ν = hN.eigenvalues i ∧
        shifted B mu *ᵥ v = ν • v ∧ v ≠ 0 :=
      ⟨_, _, rfl, hN.mulVec_eigenvectorBasis i,
        fun h => (hN.eigenvectorBasis.orthonormal.ne_zero i) (by ext k; simpa using congrFun h k)⟩
    show 0 ≤ hN.eigenvalues i
    rw [← hν]
    have hk : shifted B (mu - ν) *ᵥ v = 0 := by
      simp only [shifted, sub_mulVec, smul_mulVec, one_mulVec] at hv ⊢
      rw [sub_smul, sub_right_comm, hv, sub_self]
    have hdet := Matrix.exists_mulVec_eq_zero_iff.mp ⟨v, hv0, hk⟩
    rw [det_shifted] at hdet
    linarith [hroots _ hdet]
  have h := hpsd.dotProduct_mulVec_nonneg q
  simp only [star_trivial, shifted, sub_mulVec, smul_mulVec, one_mulVec, dotProduct_sub,
    dotProduct_smul, smul_eq_mul] at h
  linarith

/-- **The certificate.** At any μ with μ² ≥ ‖B‖² and ψ'(μ) > 0, take a column c of adj(μ − K) with
c_j > 0. If ψ(μ) (ψ'(μ) c_j − |c|²) ≤ η |c|² (ψ'(μ) (L/2 − μ) + ψ(μ)), L = Σ (|b|² + |a|²), then the
attitude of c is a rotation whose loss is at most 1 + η times that of any rotation. -/
theorem certified_minimises {n : ℕ} (a b : Fin n → Fin 3 → ℝ) {mu eta : ℝ} {j : Fin 4} (heta : 0 ≤ eta)
    (hsq : ∑ i, ∑ k, profile a b i k ^ 2 ≤ mu ^ 2) (hslope : 0 < dpsi (profile a b) mu)
    (hpos : 0 < column (profile a b) mu j j)
    (hcert : psi (profile a b) mu * (dpsi (profile a b) mu * column (profile a b) mu j j -
        column (profile a b) mu j ⬝ᵥ column (profile a b) mu j) ≤
      eta * (column (profile a b) mu j ⬝ᵥ column (profile a b) mu j) *
        (dpsi (profile a b) mu * ((∑ i, (b i ⬝ᵥ b i + a i ⬝ᵥ a i)) / 2 - mu) + psi (profile a b) mu)) :
    attitude (column (profile a b) mu j) ∈ SO(3) ∧
      ∀ R ∈ SO(3), loss a b (attitude (column (profile a b) mu j)) ≤ (1 + eta) * loss a b R := by
  set B := profile a b
  set c := column B mu j
  set L := ∑ i, (b i ⬝ᵥ b i + a i ⬝ᵥ a i)
  have hc : c ≠ 0 := column_ne_zero hpos
  have hmem := attitude_mem hc
  refine ⟨hmem, fun R hR => ?_⟩
  have hR' : gain B R ≤ mu - psi B mu / dpsi B mu :=
    gain_le (quadratic_le fun _ h => root_le hsq hslope h) hR
  have hG := gain_column B mu j hc
  have htop : (mu - psi B mu / dpsi B mu) * dpsi B mu = mu * dpsi B mu - psi B mu := by
    rw [sub_mul, div_mul_cancel₀ _ hslope.ne']
  have hstep : L - 2 * gain B (attitude c) ≤ (1 + eta) * (L - 2 * (mu - psi B mu / dpsi B mu)) := by
    refine le_of_mul_le_mul_right ?_ (mul_pos (dot_self_pos hc) hslope)
    linear_combination 2 * hcert + (-2 * dpsi B mu) * hG + (2 * (1 + eta) * (c ⬝ᵥ c)) * htop
  rw [loss_eq a b hmem, loss_eq a b hR]
  nlinarith

/-- At the largest root of ψ, the attitude of a column with c_j > 0 is the best rotation. -/
theorem column_minimises {n : ℕ} (a b : Fin n → Fin 3 → ℝ) {lam : ℝ} {j : Fin 4}
    (hroots : ∀ rho, psi (profile a b) rho = 0 → rho ≤ lam) (hroot : psi (profile a b) lam = 0)
    (hpos : 0 < column (profile a b) lam j j) :
    attitude (column (profile a b) lam j) ∈ SO(3) ∧
      ∀ R ∈ SO(3), loss a b (attitude (column (profile a b) lam j)) ≤ loss a b R := by
  have hc := column_ne_zero hpos
  have hmem := attitude_mem hc
  refine ⟨hmem, fun R hR => ?_⟩
  have hG := gain_column (profile a b) lam j hc
  rw [hroot, zero_mul, sub_zero] at hG
  rw [loss_eq a b hmem, loss_eq a b hR, mul_right_cancel₀ (dot_self_pos hc).ne' hG]
  linarith [gain_le (quadratic_le hroots) hR]

end Wahba
