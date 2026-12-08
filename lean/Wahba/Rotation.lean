import Mathlib

/-!
# Quaternions and rotations

The rotation of a quaternion, `attitude` as in `src/core_cam/wahba.rs`, is a rotation (`attitude_mem`), and
every rotation is the rotation of a quaternion (`exists_attitude`): Shepperd's quaternion (z, 1 + tr R), through
Rodrigues' identity, after one of the half turns of Shuster's sequential rotations if R is near a half turn.
-/

open Matrix

noncomputable section

namespace Wahba

/-- The rotation group. -/
notation "SO(3)" => Matrix.specialOrthogonalGroup (Fin 3) ℝ

/-- `R(q) |q|²` for the quaternion `q = (x, y, z, s)`, vector part first: `(s² − |v|²) I + 2 v vᵀ − 2 s [v]×`. -/
def rotPoly (q : Fin 4 → ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  !![q 3 ^ 2 + q 0 ^ 2 - q 1 ^ 2 - q 2 ^ 2, 2 * (q 0 * q 1 + q 3 * q 2), 2 * (q 0 * q 2 - q 3 * q 1);
     2 * (q 0 * q 1 - q 3 * q 2), q 3 ^ 2 - q 0 ^ 2 + q 1 ^ 2 - q 2 ^ 2, 2 * (q 1 * q 2 + q 3 * q 0);
     2 * (q 0 * q 2 + q 3 * q 1), 2 * (q 1 * q 2 - q 3 * q 0), q 3 ^ 2 - q 0 ^ 2 - q 1 ^ 2 + q 2 ^ 2]

/-- The rotation `R(q)` of the quaternion `q`, which need not be normalised: `attitude` in wahba.rs. -/
def attitude (q : Fin 4 → ℝ) : Matrix (Fin 3) (Fin 3) ℝ := (q ⬝ᵥ q)⁻¹ • rotPoly q

lemma dot_self_pos {q : Fin 4 → ℝ} (hq : q ≠ 0) : 0 < q ⬝ᵥ q := by
  have h0 : 0 ≤ q ⬝ᵥ q := by
    simp only [dotProduct, Fin.sum_univ_four]
    exact add_nonneg (add_nonneg (add_nonneg (mul_self_nonneg _) (mul_self_nonneg _)) (mul_self_nonneg _))
      (mul_self_nonneg _)
  exact lt_of_le_of_ne h0 (Ne.symm fun h => hq (dotProduct_self_eq_zero.mp h))

lemma rotPoly_mul_transpose (q : Fin 4 → ℝ) : rotPoly q * (rotPoly q)ᵀ = (q ⬝ᵥ q) ^ 2 • 1 := by
  ext i j
  simp only [Matrix.mul_apply, transpose_apply, Fin.sum_univ_three]
  fin_cases i <;> fin_cases j <;> simp [rotPoly, dotProduct, Fin.sum_univ_four] <;> ring

lemma det_rotPoly (q : Fin 4 → ℝ) : (rotPoly q).det = (q ⬝ᵥ q) ^ 3 := by
  simp [rotPoly, Matrix.det_fin_three, dotProduct, Fin.sum_univ_four]
  ring

/-- **The rotation of a quaternion is a rotation**: `R(q) R(q)ᵀ = I` and `det R(q) = 1` for every `q ≠ 0`. -/
theorem attitude_mem {q : Fin 4 → ℝ} (hq : q ≠ 0) : attitude q ∈ SO(3) := by
  have hn := (dot_self_pos hq).ne'
  rw [mem_specialOrthogonalGroup_iff, mem_orthogonalGroup_iff]
  refine ⟨?_, ?_⟩
  · rw [attitude, transpose_smul, Matrix.smul_mul, Matrix.mul_smul, rotPoly_mul_transpose, smul_smul, smul_smul]
    convert one_smul ℝ (1 : Matrix (Fin 3) (Fin 3) ℝ) using 2
    field_simp
  · rw [attitude, Matrix.det_smul, det_rotPoly, Fintype.card_fin, inv_pow, inv_mul_cancel₀ (pow_ne_zero 3 hn)]

/-- `z = (R₂₃ − R₃₂, R₃₁ − R₁₃, R₁₂ − R₂₁)`: `axial` in wahba.rs, and `4 s v` for `R = R(v, s)`, `|q| = 1`. -/
def axial (B : Matrix (Fin 3) (Fin 3) ℝ) : Fin 3 → ℝ := ![B 1 2 - B 2 1, B 2 0 - B 0 2, B 0 1 - B 1 0]

lemma so3_mats {R : Matrix (Fin 3) (Fin 3) ℝ} (hR : R ∈ SO(3)) :
    R * Rᵀ = 1 ∧ Rᵀ * R = 1 ∧ adjugate R = Rᵀ := by
  rw [mem_specialOrthogonalGroup_iff, mem_orthogonalGroup_iff] at hR
  obtain ⟨h1, hdet⟩ := hR
  have h2 : Rᵀ * R = 1 := mul_eq_one_comm.mp h1
  refine ⟨h1, h2, ?_⟩
  calc adjugate R = Rᵀ * R * adjugate R := by rw [h2, Matrix.one_mul]
    _ = Rᵀ * (R * adjugate R) := Matrix.mul_assoc _ _ _
    _ = Rᵀ := by rw [Matrix.mul_adjugate, hdet, one_smul, Matrix.mul_one]

/-- **Rodrigues' identity** on SO(3): `z zᵀ = (1 + t)(R + Rᵀ) − (t² − 1) I`, with `z = axial R` and `t = tr R`.
It needs `det R = 1`: `−I`, orthogonal, breaks it. -/
theorem rodrigues {R : Matrix (Fin 3) (Fin 3) ℝ} (hR : R ∈ SO(3)) :
    vecMulVec (axial R) (axial R) =
      (1 + R.trace) • (R + Rᵀ) - (R.trace ^ 2 - 1) • (1 : Matrix (Fin 3) (Fin 3) ℝ) := by
  obtain ⟨h1, h2, h3⟩ := so3_mats hR
  have row : ∀ i j, ∑ k, R i k * R j k = (1 : Matrix (Fin 3) (Fin 3) ℝ) i j := fun i j => by
    simpa [Matrix.mul_apply] using congrFun (congrFun h1 i) j
  have col : ∀ i j, ∑ k, R k i * R k j = (1 : Matrix (Fin 3) (Fin 3) ℝ) i j := fun i j => by
    simpa [Matrix.mul_apply] using congrFun (congrFun h2 i) j
  have cof : ∀ i j, adjugate R i j = R j i := fun i j => by simpa using congrFun (congrFun h3 i) j
  have r00 := row 0 0; have r11 := row 1 1; have r22 := row 2 2
  have r01 := row 0 1; have r02 := row 0 2; have r12 := row 1 2
  have c00 := col 0 0; have c11 := col 1 1; have c22 := col 2 2
  have c01 := col 0 1; have c02 := col 0 2; have c12 := col 1 2
  have k00 := cof 0 0; have k11 := cof 1 1; have k22 := cof 2 2; have k01 := cof 0 1; have k10 := cof 1 0
  have k02 := cof 0 2; have k20 := cof 2 0; have k12 := cof 1 2; have k21 := cof 2 1
  simp [Fin.sum_univ_three] at r00 r11 r22 r01 r02 r12
  simp [Fin.sum_univ_three] at c00 c11 c22 c01 c02 c12
  simp [Matrix.adjugate_fin_three] at k00 k11 k22 k01 k10 k02 k20 k12 k21
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [axial, Matrix.trace_fin_three, Matrix.vecMulVec_apply]
  · linear_combination r11 + r22 + 2 * k00 - c00
  · linear_combination k10 + k01 - c01 - r01
  · linear_combination k02 + k20 - c02 - r02
  · linear_combination k10 + k01 - c01 - r01
  · linear_combination r22 + r00 + 2 * k11 - c11
  · linear_combination k21 + k12 - c12 - r12
  · linear_combination k02 + k20 - c02 - r02
  · linear_combination k21 + k12 - c12 - r12
  · linear_combination r00 + r11 + 2 * k22 - c22

/-- Shepperd's quaternion of a rotation, not normalised: `(z, 1 + tr R)`, which is `4 s q` for `R = R(q)`. -/
def shepperd (R : Matrix (Fin 3) (Fin 3) ℝ) : Fin 4 → ℝ := ![axial R 0, axial R 1, axial R 2, 1 + R.trace]

lemma shepperd_dot {R : Matrix (Fin 3) (Fin 3) ℝ} (hR : R ∈ SO(3)) :
    shepperd R ⬝ᵥ shepperd R = 4 * (1 + R.trace) := by
  have h := fun i j => congrFun (congrFun (rodrigues hR) i) j
  have h00 := h 0 0; have h11 := h 1 1; have h22 := h 2 2
  simp [axial, Matrix.trace_fin_three, Matrix.vecMulVec_apply] at h00 h11 h22
  simp [shepperd, axial, dotProduct, Fin.sum_univ_four, Matrix.trace_fin_three]
  linear_combination h00 + h11 + h22

lemma rotPoly_shepperd {R : Matrix (Fin 3) (Fin 3) ℝ} (hR : R ∈ SO(3)) :
    rotPoly (shepperd R) = (4 * (1 + R.trace)) • R := by
  have h := fun i j => congrFun (congrFun (rodrigues hR) i) j
  have h00 := h 0 0; have h11 := h 1 1; have h22 := h 2 2
  have h01 := h 0 1; have h02 := h 0 2; have h12 := h 1 2
  simp [axial, Matrix.trace_fin_three, Matrix.vecMulVec_apply] at h00 h11 h22 h01 h02 h12
  ext i j
  fin_cases i <;> fin_cases j <;> simp [rotPoly, shepperd, axial, Matrix.trace_fin_three]
  · linear_combination h00 - h11 - h22
  · linear_combination 2 * h01
  · linear_combination 2 * h02
  · linear_combination 2 * h01
  · linear_combination h11 - h00 - h22
  · linear_combination 2 * h12
  · linear_combination 2 * h02
  · linear_combination 2 * h12
  · linear_combination h22 - h00 - h11

/-- **Shepperd's quaternion gives back the rotation**, away from a half turn (`tr R > −1`). -/
theorem attitude_shepperd {R : Matrix (Fin 3) (Fin 3) ℝ} (hR : R ∈ SO(3)) (ht : 0 < 1 + R.trace) :
    attitude (shepperd R) = R := by
  rw [attitude, shepperd_dot hR, rotPoly_shepperd hR, smul_smul, inv_mul_cancel₀ (mul_pos four_pos ht).ne',
    one_smul]

/-- The half turns about no axis, x, y and z: Shuster's sequential rotations, `FLIPS` in wahba.rs. -/
def halfTurn (k : Fin 4) : Matrix (Fin 3) (Fin 3) ℝ :=
  diagonal (![![1, 1, 1], ![1, -1, -1], ![-1, 1, -1], ![-1, -1, 1]] k)

/-- The quaternion of `R(q)` followed by half turn `k`. -/
def halfTurnQuat (k : Fin 4) (q : Fin 4 → ℝ) : Fin 4 → ℝ :=
  ![q, ![q 3, -q 2, q 1, -q 0], ![q 2, q 3, -q 0, -q 1], ![-q 1, q 0, q 3, -q 2]] k

lemma halfTurn_mul_self (k : Fin 4) : halfTurn k * halfTurn k = 1 := by
  ext i j
  fin_cases k <;> fin_cases i <;> fin_cases j <;> simp [halfTurn]

lemma halfTurn_mem (k : Fin 4) : halfTurn k ∈ SO(3) := by
  rw [mem_specialOrthogonalGroup_iff, mem_orthogonalGroup_iff]
  refine ⟨?_, ?_⟩
  · rw [halfTurn, Matrix.diagonal_transpose, ← halfTurn, halfTurn_mul_self]
  · fin_cases k <;> simp [halfTurn, Matrix.det_diagonal, Fin.prod_univ_three]

lemma halfTurnQuat_dot (k : Fin 4) (q : Fin 4 → ℝ) : halfTurnQuat k q ⬝ᵥ halfTurnQuat k q = q ⬝ᵥ q := by
  fin_cases k <;> simp [halfTurnQuat, dotProduct, Fin.sum_univ_four] <;> ring

lemma attitude_halfTurn (k : Fin 4) (q : Fin 4 → ℝ) :
    attitude q * halfTurn k = attitude (halfTurnQuat k q) := by
  have h : rotPoly q * halfTurn k = rotPoly (halfTurnQuat k q) := by
    ext i j
    fin_cases k <;> fin_cases i <;> fin_cases j <;> simp [rotPoly, halfTurn, halfTurnQuat, Matrix.mul_diagonal] <;> ring
  rw [attitude, attitude, halfTurnQuat_dot, Matrix.smul_mul, h]

/-- **Every rotation is the rotation of a quaternion.** Of the four `1 + tr(R Fₖ)`, which add up to 4, one is at
least 1: Shepperd's quaternion of `R Fₖ`, turned back by `Fₖ`. -/
theorem exists_attitude {R : Matrix (Fin 3) (Fin 3) ℝ} (hR : R ∈ SO(3)) :
    ∃ q : Fin 4 → ℝ, q ≠ 0 ∧ attitude q = R := by
  have hsum : ∑ k, (1 + (R * halfTurn k).trace) = 4 := by
    simp [Fin.sum_univ_four, halfTurn, Matrix.trace_fin_three, Matrix.mul_diagonal]
    ring
  obtain ⟨k, hk⟩ : ∃ k, 0 < 1 + (R * halfTurn k).trace := by
    by_contra h
    push Not at h
    rw [Fin.sum_univ_four] at hsum
    linarith [h 0, h 1, h 2, h 3]
  have hRk := mul_mem hR (halfTurn_mem k)
  refine ⟨halfTurnQuat k (shepperd (R * halfTurn k)), fun h0 => ?_, ?_⟩
  · have h := halfTurnQuat_dot k (shepperd (R * halfTurn k))
    rw [h0, zero_dotProduct, shepperd_dot hRk] at h
    linarith
  · rw [← attitude_halfTurn, attitude_shepperd hRk hk, Matrix.mul_assoc, halfTurn_mul_self, Matrix.mul_one]

end Wahba
