/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Complex.ComplexAdjoint

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Spectral decomposition of the finite network coupling

The same vertex fields can be equipped with the Euclidean inner product.
The explicit adjoint identity then gives a symmetric linear map in the
sense required by the finite-dimensional spectral theorem. Each term of
the decomposition includes its complex coefficient and may be zero.
-/

namespace StandingWave

variable {V : Type*} [Fintype V]

/-- The coupling on complex Euclidean space, in the original vertex coordinates. -/
noncomputable def networkCouplingOperator (network : OscillatorNetwork V) (κ : ℝ) :
    EuclideanSpace ℂ V →ₗ[ℂ] EuclideanSpace ℂ V where
  toFun x := WithLp.toLp 2 (complex_network_coupling network κ (fun v => x v))
  map_add' x y := by
    ext v : 1
    change complex_network_coupling network κ (fun w => x w + y w) v =
      complex_network_coupling network κ (fun w => x w) v +
      complex_network_coupling network κ (fun w => y w) v
    simpa only [one_mul] using!
      complex_network_coupling_linear_combination network κ 1 1
        (fun w => x w) (fun w => y w) v
  map_smul' c x := by
    ext v : 1
    change complex_network_coupling network κ (fun w => c * x w) v =
      c * complex_network_coupling network κ (fun w => x w) v
    simpa only [zero_mul, add_zero] using!
      complex_network_coupling_linear_combination network κ c 0
        (fun w => x w) (fun w => x w) v

/-- Symmetric adjacency and real coupling supply the spectral hypothesis. -/
theorem networkCouplingOperator_symmetric (network : OscillatorNetwork V) (κ : ℝ) :
    (networkCouplingOperator network κ).IsSymmetric := by
  intro x y
  simp only [PiLp.inner_apply, RCLike.inner_apply']
  exact (complex_network_coupling_self_adjoint network κ
    (fun w => x w) (fun w => y w)).symm

/-- Real frequencies, indexed with multiplicity. -/
noncomputable def networkFrequency (network : OscillatorNetwork V) (κ : ℝ) :
    Fin (Fintype.card V) → ℝ :=
  (networkCouplingOperator_symmetric network κ).eigenvalues
    (by simp : Module.finrank ℂ (EuclideanSpace ℂ V) = Fintype.card V)

/-- An orthonormal eigenbasis chosen once for the network and coupling. -/
noncomputable def networkEigenbasis (network : OscillatorNetwork V) (κ : ℝ) :
    OrthonormalBasis (Fin (Fintype.card V)) ℂ (EuclideanSpace ℂ V) :=
  (networkCouplingOperator_symmetric network κ).eigenvectorBasis
    (by simp : Module.finrank ℂ (EuclideanSpace ℂ V) = Fintype.card V)

/-- Each chosen basis vector satisfies the coupling eigenvalue equation. -/
theorem networkEigenbasis_apply (network : OscillatorNetwork V) (κ : ℝ)
    (j : Fin (Fintype.card V)) :
    networkCouplingOperator network κ (networkEigenbasis network κ j) =
      (networkFrequency network κ j : ℂ) • networkEigenbasis network κ j := by
  exact (networkCouplingOperator_symmetric network κ).apply_eigenvectorBasis
    (by simp : Module.finrank ℂ (EuclideanSpace ℂ V) = Fintype.card V) j

/-- Component of a field along the j-th chosen eigenvector, in vertex coordinates. -/
noncomputable def networkMode (network : OscillatorNetwork V) (κ : ℝ)
    (x : V → ℂ) (j : Fin (Fintype.card V)) : V → ℂ :=
  let e := WithLp.linearEquiv 2 ℂ (V → ℂ)
  let b := networkEigenbasis network κ
  e (b.repr (e.symm x) j • b j)

/-- The weighted components reconstruct any input, including on the empty network. -/
theorem networkMode_sum (network : OscillatorNetwork V) (κ : ℝ) (x : V → ℂ) :
    (∑ j, networkMode network κ x j) = x := by
  let e := WithLp.linearEquiv 2 ℂ (V → ℂ)
  let b := networkEigenbasis network κ
  change (∑ j, e (b.repr (e.symm x) j • b j)) = x
  rw [← map_sum, b.sum_repr, e.apply_symm_apply]

/-- The weighted components obey the eigenmode hypothesis in the original API. -/
theorem networkMode_eigen (network : OscillatorNetwork V) (κ : ℝ)
    (x : V → ℂ) (j : Fin (Fintype.card V)) (v : V) :
    complex_network_coupling network κ (networkMode network κ x j) v =
      (networkFrequency network κ j : ℂ) * networkMode network κ x j v := by
  let e := WithLp.linearEquiv 2 ℂ (V → ℂ)
  let b := networkEigenbasis network κ
  let c := b.repr (e.symm x) j
  have he : networkCouplingOperator network κ (c • b j) =
      (networkFrequency network κ j : ℂ) • (c • b j) := by
    rw [map_smul, smul_comm (networkFrequency network κ j : ℂ) c]
    exact congrArg (fun z : EuclideanSpace ℂ V => c • z)
      (networkEigenbasis_apply network κ j)
  exact congrArg (fun z : EuclideanSpace ℂ V => z v) he

end StandingWave
