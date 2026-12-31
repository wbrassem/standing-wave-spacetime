/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Core.Locality

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Algebra of oscillator configurations

A configuration assigns a pair of real coordinates to each vertex.
Pointwise operations and the coordinate representation work on any
vertex type. The inner product and L1 estimates use finite vertex sums.

These constructions are independent of adjacency and the evolution law.
-/

namespace StandingWave

section PointwiseOperations

/-- Add the two configurations coordinate by coordinate at each vertex. -/
def oscillator_configuration_add
    {V : Type*}
    (X Y : OscillatorConfiguration V) :
    OscillatorConfiguration V :=
  fun w =>
    ⟨(X w).q + (Y w).q,
     (X w).p + (Y w).p⟩

/-- The displacement from `X` to `Y`, with the final configuration first. -/
def oscillator_configuration_difference
    {V : Type*}
    (Y X : OscillatorConfiguration V) :
    OscillatorConfiguration V :=
  fun w =>
    ⟨(Y w).q - (X w).q,
     (Y w).p - (X w).p⟩

/-- Multiply both coordinates at every vertex by the same real scalar. -/
def oscillator_configuration_scale
    {V : Type*}
    (a : ℝ)
    (X : OscillatorConfiguration V) :
    OscillatorConfiguration V :=
  fun v =>
    ⟨a * (X v).q,
     a * (X v).p⟩

/-- The arithmetic mean of two configurations at each vertex. -/
noncomputable def oscillator_configuration_midpoint
    {V : Type*}
    (X Y : OscillatorConfiguration V) :
    OscillatorConfiguration V :=
  fun v =>
    ⟨((X v).q + (Y v).q) / 2,
     ((X v).p + (Y v).p) / 2⟩

end PointwiseOperations

section CoordinateRepresentation

/-- Identify a configuration with its pair of real coordinate functions `(q, p)`.
The inverse pairs the two values at each vertex. -/
def oscillator_configuration_coordinate_equiv
    (V : Type*) :
    OscillatorConfiguration V ≃
      ((V → ℝ) × (V → ℝ)) where

  toFun X :=
    (fun v => (X v).q,
     fun v => (X v).p)

  invFun qp :=
    fun v => ⟨qp.1 v, qp.2 v⟩

  left_inv X := by
    funext v
    apply OscillatorState.ext
    · rfl
    · rfl

  right_inv qp := by
    cases qp with
    | mk q p =>
        rfl

/-- Taking coordinates preserves pointwise addition. -/
theorem oscillator_configuration_coordinate_equiv_add
    {V : Type*}
    (X Y : OscillatorConfiguration V) :
    oscillator_configuration_coordinate_equiv V
        (oscillator_configuration_add X Y) =
      oscillator_configuration_coordinate_equiv V X +
        oscillator_configuration_coordinate_equiv V Y := by
  apply Prod.ext
  · funext v
    rfl
  · funext v
    rfl

/-- Taking coordinates preserves real scalar multiplication. -/
theorem oscillator_configuration_coordinate_equiv_scale
    {V : Type*}
    (a : ℝ)
    (X : OscillatorConfiguration V) :
    oscillator_configuration_coordinate_equiv V
        (oscillator_configuration_scale a X) =
      a • oscillator_configuration_coordinate_equiv V X := by
  apply Prod.ext
  · funext v
    rfl
  · funext v
    rfl

end CoordinateRepresentation

section FiniteConfigurationEstimates

/-- The sum of the Euclidean inner products of corresponding oscillator states. -/
noncomputable def oscillator_configuration_inner
    {V : Type*} [Fintype V]
    (X Y : OscillatorConfiguration V) : ℝ := by
  classical
  exact (Finset.univ : Finset V).sum
    (fun v : V =>
      (X v).q * (Y v).q +
      (X v).p * (Y v).p)

/-- The componentwise L1 magnitude, obtained by summing `|q| + |p|` over vertices.
This quantity serves as an estimate and carries no conservation assumption. -/
noncomputable def configurationL1
    {V : Type*} [Fintype V]
    (X : OscillatorConfiguration V) : ℝ :=
  ∑ v : V, (|(X v).q| + |(X v).p|)

/-- Every configuration has nonnegative L1 magnitude. -/
theorem configurationL1_nonneg
    {V : Type*} [Fintype V]
    (X : OscillatorConfiguration V) :
    0 ≤ configurationL1 X := by
  classical
  unfold configurationL1
  apply Finset.sum_nonneg
  intro v hv
  exact add_nonneg (abs_nonneg _) (abs_nonneg _)

/-- The contribution of any one vertex is bounded by the total L1 magnitude. -/
theorem configuration_vertex_le_L1
    {V : Type*} [Fintype V]
    (X : OscillatorConfiguration V)
    (v : V) :
    |(X v).q| + |(X v).p| ≤
      configurationL1 X := by
  unfold configurationL1
  apply Finset.single_le_sum
    (f := fun w : V => |(X w).q| + |(X w).p|)
    (a := v)
  · intro w _
    exact add_nonneg (abs_nonneg _) (abs_nonneg _)
  · exact Finset.mem_univ v

/-- Scaling a configuration scales its L1 magnitude by the absolute scalar value. -/
theorem configurationL1_scale
    {V : Type*} [Fintype V]
    (a : ℝ)
    (X : OscillatorConfiguration V) :
    configurationL1
        (oscillator_configuration_scale a X) =
      |a| * configurationL1 X := by
  unfold configurationL1
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro v _
  simp only [oscillator_configuration_scale,
    abs_mul, mul_add]

/-- The L1 magnitude of a finite sum is at most the sum of the L1 magnitudes.
Both oscillator coordinates are summed separately at each vertex. -/
theorem configurationL1_finite_sum_le
    {V : Type*} [Fintype V]
    (S : Finset ℕ)
    (F : ℕ → OscillatorConfiguration V) :
    configurationL1 (V := V)
      (fun v =>
        { q := ∑ n ∈ S, (F n v).q
          p := ∑ n ∈ S, (F n v).p }) ≤
      ∑ n ∈ S, configurationL1 (F n) := by
  unfold configurationL1
  conv_rhs => rw [Finset.sum_comm]
  apply Finset.sum_le_sum
  intro v _
  rw [Finset.sum_add_distrib]
  exact add_le_add
    (Finset.abs_sum_le_sum_abs _ _)
    (Finset.abs_sum_le_sum_abs _ _)

end FiniteConfigurationEstimates

end StandingWave
