/-
Copyright (c) 2026-2027 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# StandingWave regression examples

Run this file from the Lean project directory with `lake env lean Verification.lean`.
Each example must elaborate against the public interface. Keep this file outside
the production import tree. Logical dependencies are reported separately in
`AxiomAudit.lean`.
-/

open StandingWave

/-! ## Rotation group and its matrix representation -/

example (r₁ r₂ : NormalizedRotation) :
    r₁ * r₂ = r₂ * r₁ := by
  exact mul_comm r₁ r₂

example (r : NormalizedRotation) :
    r⁻¹ * r = 1 := by
  exact inv_mul_cancel r

example (r₁ r₂ r₃ : NormalizedRotation) :
    (r₁ * r₂) * r₃ = r₁ * (r₂ * r₃) := by
  exact mul_assoc r₁ r₂ r₃

example (r₁ r₂ : NormalizedRotation) :
    normalized_rotation_equiv_so2 (r₁ * r₂) =
      normalized_rotation_equiv_so2 r₁ *
        normalized_rotation_equiv_so2 r₂ := by
  exact normalized_rotation_equiv_so2.map_mul r₁ r₂

example :
    normalized_rotation_equiv_so2 (1 : NormalizedRotation) =
      1 := by
  exact normalized_rotation_equiv_so2.map_one

example (r : NormalizedRotation) :
    normalized_rotation_equiv_so2 r⁻¹ =
      (normalized_rotation_equiv_so2 r)⁻¹ := by
  exact normalized_rotation_equiv_so2.map_inv r

/-! ## Complete and partial transfer of quadratic magnitude -/

example :
    let r : NormalizedRotation :=
      ⟨0, 1, by norm_num⟩
    let A : OscillatorState := ⟨1, 0⟩
    let B : OscillatorState := ⟨0, 0⟩
    let output := mix_oscillators r (A, B)
    oscillator_magnitude_sq output.1 = 0 ∧
      oscillator_magnitude_sq output.2 = 1 ∧
      combined_magnitude_sq output.1 output.2 =
        combined_magnitude_sq A B := by
  norm_num [mix_oscillators, oscillator_magnitude_sq,
    combined_magnitude_sq]

example :
    let r : NormalizedRotation :=
      ⟨3 / 5, 4 / 5, by norm_num⟩
    let A : OscillatorState := ⟨1, 0⟩
    let B : OscillatorState := ⟨0, 0⟩
    let output := mix_oscillators r (A, B)
    oscillator_magnitude_sq output.1 = 9 / 25 ∧
      oscillator_magnitude_sq output.2 = 16 / 25 ∧
      combined_magnitude_sq output.1 output.2 =
        combined_magnitude_sq A B := by
  norm_num [mix_oscillators, oscillator_magnitude_sq,
    combined_magnitude_sq]

/-! ## Composition of interactions -/

example (F G H : OscillatorInteraction) :
    (F * G) * H = F * (G * H) := by
  exact mul_assoc F G H

/-!
## Two distinct entry flips

Flipping the lower-right entry and then the upper-right entry negates the
second column. Separability returns even though the final matrix changes.
-/

section DoubleFlipExperiment

private noncomputable def walkM : JointModeState :=
  !![4, 6; 2, 3]

private noncomputable def walkAfterD : JointModeState :=
  joint_mode_flip_at (1, 1) walkM

private noncomputable def walkAfterDB : JointModeState :=
  joint_mode_flip_at (0, 1) walkAfterD

private theorem initial_det : Matrix.det walkM = 0 := by
  norm_num [Matrix.det_fin_two, walkM]

private theorem first_flip_det : Matrix.det walkAfterD = -24 := by
  norm_num [Matrix.det_fin_two, walkAfterD, joint_mode_flip_at, walkM]

example : Matrix.det walkAfterDB = 0 := by
  norm_num [Matrix.det_fin_two, walkAfterDB, walkAfterD, joint_mode_flip_at, walkM]

private theorem initial_separable : joint_mode_separable walkM :=
  (joint_mode_separable_iff_det_eq_zero walkM).2 initial_det

example : ¬ joint_mode_separable walkAfterD := by
  rw [joint_mode_separable_iff_det_eq_zero, first_flip_det]
  norm_num

example : joint_mode_separable walkAfterDB :=
  (joint_mode_double_flip_separable_iff walkM (1, 1) (0, 1)).2 initial_separable

example : walkAfterDB ≠ walkM := by
  intro h
  have hb := congrArg (fun M : JointModeState => M 0 1) h
  norm_num [walkAfterDB, walkAfterD, joint_mode_flip_at, walkM] at hb

end DoubleFlipExperiment

/-! ## The public midpoint update on the three-vertex chain -/

example : (symmetric_network_midpoint_update
    exampleChain 1 1 exampleInitial 2).q = (-24 : ℝ) / 205 :=
  exampleCayley_two_hop_response

example (h : ℝ) (hh : h ≠ 0) :
    (symmetric_network_midpoint_update exampleChain 1 h exampleInitial 2).p ≠ 0 :=
  exampleCayleyAtStep_two_hop_nonzero h hh

/-! ## Complex representation and conservation -/

section ComplexRegression

variable {V : Type*} [Fintype V]

example (X : OscillatorConfiguration V) :
    (oscillator_configuration_complex_equiv V).symm
      (oscillator_configuration_complex_equiv V X) = X :=
  (oscillator_configuration_complex_equiv V).symm_apply_apply X

example (net : OscillatorNetwork V) (κ : ℝ) (X : ℝ → OscillatorConfiguration V) :
    (∀ t, network_generator_evolution_at net κ X t) ↔
      ∀ t, network_schrodinger_at net κ
        (fun s => oscillator_configuration_complex_equiv V (X s)) t :=
  network_generator_evolution_iff_schrodinger net κ X

example (net : OscillatorNetwork V) (κ : ℝ) (φ : ℝ → V → ℂ)
    (hs : ∀ t, network_schrodinger_at net κ φ t) (t : ℝ) :
    (∑ v, Complex.normSq (φ t v)) = ∑ v, Complex.normSq (φ 0 v) :=
  network_schrodinger_normSq_conserved net κ φ hs 0 t

example (net : OscillatorNetwork V) (κ : ℝ) (a : V → ℂ)
    (ha : ∀ v, complex_network_adjacency net a v = 0) (t : ℝ) :
    network_schrodinger_at net κ
      (fun s v => Complex.exp ((s : ℂ) * (-Complex.I)) * a v) t :=
  network_schrodinger_adjacency_kernel_mode net κ a ha t

end ComplexRegression

/-! ## Interference and phase -/

example (z : ℂ) :
    Complex.normSq (z + z) = 4 * oscillator_magnitude_sq
      (oscillator_complex_equiv.symm z) := by
  rw [complex_interference_constructive, ← oscillator_complex_normSq,
    Equiv.apply_symm_apply]

example (t : ℝ) :
    ChainInterference.signal 1 t 1 + ChainInterference.signal (-1) t 1 = 0 :=
  ChainInterference.persistent_node t

example (x y : ℝ) (z : ℂ) :
    Complex.normSq (cayleyPhase x * (cayleyPhase y * z)) = Complex.normSq z := by
  rw [cayleyPhase_preserves_normSq, cayleyPhase_preserves_normSq]

example (h ω : ℝ) (z w : ℂ)
    (hs : w - z = (h : ℂ) * (-Complex.I * (ω : ℂ)) * ((z + w) / 2)) :
    Complex.normSq w = Complex.normSq z := by
  rw [(cayleyPhase_frequency_midpoint_iff h ω z w).mpr hs,
    cayleyPhase_preserves_normSq]

/-! ## Two vertices and finite subdivision -/

section SubdivisionRegression

open StandingWave.TwoVertexComparison

example (h : ℝ) : endpoint h = trajectory (Real.arctan h) :=
  endpoint_eq_trajectory_arctan h

example : trajectory Real.pi ≠ endpoint Real.pi := by
  intro heq
  have h := target_strict_gap_at_pi
  rw [heq] at h
  exact (lt_irrefl _) h

example (δ : ℝ) :
    complex_network_midpoint network 1 δ initial (stepState δ 1) := by
  have hs := stepState_succ δ 0
  rw [stepState_zero] at hs
  exact hs

/-- At elapsed parameter one, twenty equal steps guarantee an absolute
target error below one thousandth. -/
example :
    |Complex.normSq (stepState (1 / 20) 20 1) - Complex.normSq (trajectory 1 1)| <
      1 / 1000 := by
  have h := subdivided_target_within 1 (1 / 1000) 20
    (by norm_num) (by norm_num) (by norm_num)
  norm_num at h ⊢
  exact h

end SubdivisionRegression

/-! ## The explicit two-vertex endpoints agree with the general update. -/

section MidpointCorrespondenceRegression

open StandingWave.TwoVertexComparison

example (h : ℝ) :
    endpoint h = complex_network_midpoint_update network 1 h initial :=
  (complex_network_midpoint_iff_update network 1 h initial (endpoint h)).mp
    (endpoint_solves h)

example (δ : ℝ) (k : ℕ) :
    stepState δ (k + 1) = complex_network_midpoint_update network 1 δ (stepState δ k) :=
  (complex_network_midpoint_iff_update network 1 δ _ _).mp (stepState_succ δ k)

end MidpointCorrespondenceRegression

/-! ## A three-frequency obstruction to a common effective time -/

section ThreeVertexComparisonRegression

open StandingWave.ChainInterference

example :
    phaseDefect (complex_network_midpoint_update exampleChain coupling 0 (signal 1 0)) =
      0 :=
  (midpoint_phaseDefect_eq_zero_iff 0).mpr rfl

example (h : ℝ) (hh : h ≠ 0) :
    ¬ ∃ t : ℝ, complex_network_midpoint_update exampleChain coupling h (signal 1 0) =
      signal 1 t := by
  rintro ⟨t, he⟩
  exact midpoint_ne_scaled_signal h hh t 1 (by simpa using he)

example (t : ℝ) (c : ℂ) :
    complex_network_midpoint_update exampleChain coupling 1 (signal 1 0) ≠
      fun v => c * signal 1 t v :=
  midpoint_ne_scaled_signal 1 one_ne_zero t c

end ThreeVertexComparisonRegression

section ThreeVertexIntensityRegression

open StandingWave.ChainInterference

example :
    intensityDiscriminant
      (complex_network_midpoint_update exampleChain coupling 1 (signal 1 0)) =
      -(1 / 100) := by
  rw [midpoint_intensityDiscriminant]
  norm_num

example (t : ℝ) :
    ∃ v, Complex.normSq
      (complex_network_midpoint_update exampleChain coupling 1 (signal 1 0) v) ≠
      Complex.normSq (signal 1 t v) :=
  midpoint_intensities_ne_signal 1 one_ne_zero t

end ThreeVertexIntensityRegression

section IntensityPeakRegression

open StandingWave.ChainInterference

example : intensityGap 0 < intensityGap intensityPeakStep :=
  intensityGap_lt_peak 0 (by rw [abs_zero]; exact intensityPeakStep_pos.ne)

example : intensityGap (-intensityPeakStep) = intensityGap intensityPeakStep := by
  simpa only [abs_neg, abs_of_pos intensityPeakStep_pos] using
    (intensityGap_abs (-intensityPeakStep)).symm

end IntensityPeakRegression

section IntensityLimitRegression

open StandingWave.ChainInterference
open Filter Topology

example : (∀ v, Complex.normSq (limitingField v) =
    Complex.normSq (signal 1 (Real.pi / 2) v)) ∧
    ¬ ∃ c : ℂ, limitingField = fun v => c * signal 1 (Real.pi / 2) v := by
  refine ⟨limitingField_normSq_eq_signal, ?_⟩
  rintro ⟨c, hc⟩
  exact limitingField_ne_scaled_signal _ c hc

example : Tendsto intensityGap atTop (𝓝 0) ∧
    Tendsto (fun h => phaseDefect
      (complex_network_midpoint_update exampleChain coupling h (signal 1 0)))
      atTop (𝓝 1) :=
  ⟨intensityGap_tendsto_atTop, midpoint_phaseDefect_tendsto_one⟩

end IntensityLimitRegression

section PhaseReadoutRegression

open StandingWave.ChainInterference

example : ConservesCombinedMagnitude (readoutEvent balancedReadout).1.interaction :=
  readoutEvent_conserves balancedReadout

example :
    centreReadout balancedReadout limitingField -
      centreReadout balancedReadout (signal 1 (Real.pi / 2)) = Real.sqrt 2 / 4 := by
  rw [balancedReadout_values.1, balancedReadout_values.2]
  ring

example (r : NormalizedRotation) :
    |centreReadout r limitingField - centreReadout r (signal 1 (Real.pi / 2))| ≤
      Real.sqrt 2 / 4 := by
  have h := balancedReadout_optimal r
  rw [balancedReadout_values.1, balancedReadout_values.2, add_sub_cancel_left] at h
  exact h

end PhaseReadoutRegression

/-! ## Subdivision on a single network eigenmode -/

section EigenmodeSubdivisionRegression

example (h : ℝ) (N : ℕ) (hN : 0 < N) :
    cayleyPhase (h / N * (0 : ℝ) / 2) ^ N = 1 := by
  have he := cayley_subdivision_multiplier_error h 0 N hN
  simpa [sub_eq_zero] using he

example : |(4 : ℝ) * cayleyPhaseAngle (-1 / 4) 2 - 2| ≤ 1 / 24 := by
  have he := cayley_subdivision_angle_error (-1) 2 4 (by decide)
  norm_num at he ⊢
  exact he

open StandingWave.TwoVertexComparison

example (h : ℝ) (N : ℕ) (hN : 0 < N) (v : Fin 2) :
    ‖midpointSubdivision network 1 h N symmetricMode v -
      Complex.exp ((h : ℂ) * (-Complex.I * 2)) * symmetricMode v‖ ≤
      |h * 2| ^ 3 / (12 * (N : ℝ) ^ 2) * ‖symmetricMode v‖ := by
  simpa using midpointSubdivision_eigenmode_error network 1 h 2 symmetricMode
    (by simpa using symmetric_eigen) N hN v

end EigenmodeSubdivisionRegression

/-! ## Finite sums and the original two-vertex field -/

section SuperpositionSubdivisionRegression

open StandingWave.TwoVertexComparison

example (h : ℝ) (N : ℕ) :
    midpointSubdivision network 1 h N (0 : Fin 2 → ℂ) = 0 := by
  simpa using midpointSubdivision_sum network 1 h N (∅ : Finset ℕ)
    (fun _ => symmetricMode)

example (h : ℝ) (N : ℕ) (hN : 0 < N) (v : Fin 2) :
    ‖midpointSubdivision network 1 h N initial v - trajectory h v‖ ≤
      |h| ^ 3 / (12 * (N : ℝ) ^ 2) * 4 := by
  let ω : Fin 2 → ℝ := ![2, 0]
  let φ : Fin 2 → Fin 2 → ℂ := ![symmetricMode, antisymmetricMode]
  have ha : ∀ j ∈ Finset.univ, ∀ w, complex_network_coupling network 1 (φ j) w =
      (ω j : ℂ) * φ j w := by
    intro j _
    fin_cases j
    · simpa [φ, ω] using symmetric_eigen
    · simpa [φ, ω] using antisymmetric_eigen
  have hi : ∑ j, φ j = initial := by
    rw [Fin.sum_univ_two]
    exact initial_eq_modes.symm
  have ht : modeTrajectory Finset.univ ω φ h v = trajectory h v := by
    simp [modeTrajectory, Fin.sum_univ_two, ω, φ, trajectory, field]
  have hw : modeCubicWeight Finset.univ ω φ v = 4 := by
    norm_num [modeCubicWeight, Fin.sum_univ_two, ω, φ, symmetricMode, norm_div]
  have he := midpointSubdivision_modes_error network 1 h Finset.univ ω φ ha N hN v
  rw [hi, ht, hw] at he
  exact he

end SuperpositionSubdivisionRegression

/-! ## Arbitrary initial fields without a supplied mode decomposition -/

section NetworkSubdivisionRegression

open Filter Topology

example (network : OscillatorNetwork (Fin 0)) (κ : ℝ) (x : Fin 0 → ℂ) :
    networkSpectralTrajectory network κ x 0 = x :=
  networkSpectralTrajectory_zero network κ x

example (κ : ℝ) (x : Fin 3 → ℂ) :
    ∃ ψ : ℝ → Fin 3 → ℂ, ψ 0 = x ∧
      ∀ t, network_schrodinger_at exampleChain κ ψ t :=
  ⟨networkSpectralTrajectory exampleChain κ x,
    networkSpectralTrajectory_zero exampleChain κ x,
    networkSpectralTrajectory_solves exampleChain κ x⟩

example (h : ℝ) :
    Tendsto (fun N => midpointSubdivision exampleChain ChainInterference.coupling h N
      (ChainInterference.signal 1 0)) atTop
      (𝓝 (networkSpectralTrajectory exampleChain ChainInterference.coupling
        (ChainInterference.signal 1 0) h)) :=
  midpointSubdivision_network_tendsto _ _ _ _

end NetworkSubdivisionRegression

/-! ## Global uniqueness and subdivision against an independently supplied solution -/

section GlobalEvolutionRegression

open Filter Topology
open StandingWave.ChainInterference

example (κ : ℝ) (X : OscillatorConfiguration (Fin 3)) :
    ∃! Y : ℝ → OscillatorConfiguration (Fin 3), Y 0 = X ∧
      ∀ t, network_generator_evolution_at exampleChain κ Y t :=
  network_generator_evolution_existsUnique exampleChain κ X

example (network : OscillatorNetwork (Fin 0)) (κ : ℝ) (x : Fin 0 → ℂ) :
    ∃! ψ : ℝ → Fin 0 → ℂ, ψ 0 = x ∧ ∀ t, network_schrodinger_at network κ ψ t :=
  network_schrodinger_existsUnique network κ x

example (a : ℂ) (s : ℝ) (ψ : ℝ → Fin 3 → ℂ)
    (hs : ∀ t, network_schrodinger_at exampleChain coupling ψ t)
    (he : ψ s = signal a s) : ψ = signal a :=
  network_schrodinger_unique exampleChain coupling ψ (signal a) hs (signal_solves a) s he

example (a : ℂ) (h : ℝ) :
    Tendsto (fun N => midpointSubdivision exampleChain coupling h N (signal a 0))
      atTop (𝓝 (signal a h)) :=
  midpointSubdivision_solution_tendsto exampleChain coupling h (signal a 0)
    (signal a) rfl (signal_solves a)

example (z : ℂ) (B : ℝ) (he : ‖z‖ ≤ B) : ‖z‖ ^ 2 ≤ B ^ 2 := by
  have h := complex_intensity_error_le z 0 B (by simpa using he)
  simpa [pow_two] using h

end GlobalEvolutionRegression

/-! ## Uncoupled oscillators have unit angular frequency on any network -/

example {V : Type*} [Fintype V] (network : OscillatorNetwork V)
    (X : ℝ → OscillatorConfiguration V)
    (hx : ∀ s, network_generator_evolution_at network 0 X s) (t : ℝ) (v : V) :
    HasDerivAt (deriv (fun s => (X s v).q)) (-(X t v).q) t ∧
    HasDerivAt (deriv (fun s => (X s v).p)) (-(X t v).p) t := by
  simpa [realNetworkCoupling] using!
    network_generator_second_derivatives network 0 X hx t v

/-! ## The two scalar equations alone do not enforce the first-order system -/

example (network : OscillatorNetwork (Fin 1)) :
    let X : ℝ → OscillatorConfiguration (Fin 1) :=
      fun t _ => ⟨Real.cos t, 0⟩
    (∀ t, network_second_order_at network 0 (fun s v => (X s v).q) t ∧
      network_second_order_at network 0 (fun s v => (X s v).p) t) ∧
    ¬ network_generator_evolution_at network 0 X 0 := by
  dsimp only
  constructor
  · intro t
    constructor
    · intro v
      refine ⟨(Real.hasDerivAt_cos t).differentiableAt, ?_⟩
      have hd : deriv Real.cos = fun s => -Real.sin s :=
        funext fun s => (Real.hasDerivAt_cos s).deriv
      change HasDerivAt (deriv Real.cos) _ t
      rw [hd]
      simpa [realNetworkCoupling] using! (Real.hasDerivAt_sin t).neg
    · intro v
      have hz := hasDerivAt_const t (0 : ℝ)
      refine ⟨hz.differentiableAt, ?_⟩
      have hd : deriv (fun _ : ℝ => (0 : ℝ)) = fun _ => 0 :=
        funext fun s => (hasDerivAt_const s (0 : ℝ)).deriv
      rw [hd]
      simpa [realNetworkCoupling] using! hz
  · intro hx
    have hp := (hx.coupled 0).2
    have he := hp.unique (hasDerivAt_const (0 : ℝ) (0 : ℝ))
    norm_num [realNetworkCoupling] at he

/-! ## Two-step walks on the three-vertex chain -/

example (f : Fin 3 → ℝ) :
    networkTwoStepSum exampleChain f 0 = f 0 + f 2 ∧
    networkTwoStepSum exampleChain f 1 = f 1 + f 1 ∧
    networkTwoStepSum exampleChain f 2 = f 0 + f 2 := by
  norm_num [networkTwoStepSum, networkNeighborSum, Finset.sum_filter,
    exampleChain, Fin.sum_univ_succ]

/-- A unit displacement at vertex 0 gives acceleration −κ² at vertex 2. -/
example (κ : ℝ) (u : ℝ → Fin 3 → ℝ)
    (hu : network_second_order_at exampleChain κ u 0)
    (h0 : u 0 = fun v => (exampleInitial v).q) :
    deriv (deriv (fun s => u s 2)) 0 = -(κ ^ 2) := by
  have he := hu.expanded 2
  rw [h0] at he
  norm_num [networkTwoStepSum, networkNeighborSum, Finset.sum_filter,
    exampleChain, exampleInitial, Fin.sum_univ_succ] at he
  linarith only [he]

/-! ## The Laplacian and its degree correction on the three-vertex chain -/

example (f : Fin 3 → ℝ) :
    networkLaplacian exampleChain f 1 = (f 1 - f 0) + (f 1 - f 2) := by
  rw [networkLaplacian_eq_sum]
  simp only [networkNeighborSum, Finset.sum_filter]
  norm_num [exampleChain, Fin.sum_univ_succ]

/-- The constant unit field has zero Laplacian but nonzero degree correction. -/
example :
    networkDegreeCorrection exampleChain (fun _ => 1) 0 = 1 ∧
    networkDegreeCorrection exampleChain (fun _ => 1) 1 = -2 ∧
    networkDegreeCorrection exampleChain (fun _ => 1) 2 = 1 := by
  have hdeg (v : Fin 3) : (networkNeighborCount exampleChain v : ℝ) =
      networkNeighborSum exampleChain v (fun _ => 1) := by
    unfold networkNeighborCount networkNeighborSum
    simp
  unfold networkDegreeCorrection
  simp only [hdeg, networkNeighborSum,
    Finset.sum_filter, Fin.sum_univ_succ]
  norm_num [exampleChain]

/-! ## Exact graph wave agreement depends on the network -/

/-- On a single edge, κ = −1 gives H = L and L² = 2L. -/
example : networkWaveAgreement TwoVertexComparison.network (-1) 2 := by
  intro f v
  rw [realNetworkCoupling_sq_apply, networkLaplacian_eq_sum]
  simp only [networkTwoStepSum, networkNeighborSum, Finset.sum_filter,
    Fin.sum_univ_succ]
  fin_cases v <;> norm_num [TwoVertexComparison.network] <;> ring

/-- The endpoint and centre have different degrees, excluding every κ and b. -/
example (κ b : ℝ) : ¬ networkWaveAgreement exampleChain κ b := by
  intro ha
  have hd := ha.equal_degree 0 1
  have hc (v : Fin 3) : (networkNeighborCount exampleChain v : ℝ) =
      networkNeighborSum exampleChain v (fun _ => 1) := by
    unfold networkNeighborCount networkNeighborSum
    simp
  have he := congrArg (fun n : ℕ => (n : ℝ)) hd
  simp only [hc, networkNeighborSum, Finset.sum_filter, Fin.sum_univ_succ] at he
  norm_num [exampleChain] at he

/-! ## Regularity alone is insufficient on a periodic four-cycle -/

section FourVertexCycleRegression

open StandingWave.FourVertexCycle

example : (∀ v, networkNeighborCount network v = 2) ∧
    ¬ ∃ κ b : ℝ, networkWaveAgreement network κ b := by
  refine ⟨degree_two, ?_⟩
  rintro ⟨κ, b, ha⟩
  exact no_wave_agreement κ b ha

/-- At the coupling required by degree two, the opposite vertex has
acceleration −1/2 while the graph wave equation would give zero. -/
example (u : ℝ → Fin 4 → ℝ) (hu : network_second_order_at network (-(1 / 2)) u 0)
    (h0 : u 0 = pulse) :
    deriv (deriv (fun s => u s 2)) 0 = -(1 / 2) ∧ networkLaplacian network (u 0) 2 = 0 := by
  obtain ⟨hs, hl⟩ := opposite_operators (-(1 / 2))
  have he := hu.equation 2
  rw [h0, hs] at he
  constructor
  · linarith only [he]
  · rw [h0]
    exact hl

end FourVertexCycleRegression

/-! ## Periodic chains -/

/-- The general cycle specializes to the original four-vertex counterexample. -/
example : PeriodicChain.network 4 = FourVertexCycle.network := by
  rfl

/-- Both directions wrap correctly at the smallest nondegenerate size. -/
example (f : Fin 3 → ℝ) :
    networkNeighborSum (PeriodicChain.network 3) 0 f = f 1 + f 2 ∧
    networkNeighborSum (PeriodicChain.network 3) 2 f = f 0 + f 1 := by
  have hs := PeriodicChain.neighbor_sum (N := 3) (by decide) f
  exact ⟨hs 0, hs 2⟩

example (N : ℕ) (hN : 3 ≤ N) (v : Fin N) :
    networkNeighborCount (PeriodicChain.network N) v = 2 :=
  PeriodicChain.degree_two hN v

section FourierRegression

open StandingWave.PeriodicChain

/-- The uniform mode sees both neighbors with identical phase. -/
example (κ : ℝ) : modeFrequency κ (0 : Fin 4) = 1 + 2 * κ := by
  simp [modeFrequency, modeAngle]

/-- The alternating mode has the opposite adjacency eigenvalue. -/
example (κ : ℝ) : modeFrequency κ (2 : Fin 4) = 1 - 2 * κ := by
  have ha : modeAngle (2 : Fin 4) = Real.pi := by
    change 2 * Real.pi * ((2 : ℕ) : ℝ) / ((4 : ℕ) : ℝ) = Real.pi
    push_cast
    ring
  rw [modeFrequency, ha, Real.cos_pi]
  ring

/-- Crossing the seam from the last vertex returns to unit amplitude. -/
example (k : Fin 3) : phaseStep k * fourierMode k 2 = 1 := by
  rw [← fourierMode_forward]
  change phaseStep k ^ 0 = 1
  exact pow_zero _

end FourierRegression

section DispersionRegression

open StandingWave.PeriodicChain

/-- The uniform mode has zero frequency under both laws after tuning. -/
example : modeFrequency (-(1 / 2)) (0 : Fin 4) = 0 ∧
    waveFrequency (modeAngle (0 : Fin 4)) = 0 := by
  rw [modeFrequency_tuned]
  simp [modeAngle, tunedFrequency, waveFrequency]

/-- At a quarter turn the squared frequencies differ by a factor of two. -/
example : modeFrequency (-(1 / 2)) (1 : Fin 4) ^ 2 = 1 ∧
    waveFrequency (modeAngle (1 : Fin 4)) ^ 2 = 2 := by
  have ha : modeAngle (1 : Fin 4) = Real.pi / 2 := by
    change 2 * Real.pi * ((1 : ℕ) : ℝ) / ((4 : ℕ) : ℝ) = Real.pi / 2
    push_cast
    ring
  rw [modeFrequency_tuned, waveFrequency_sq, ha, tunedFrequency, laplacianSymbol,
    Real.cos_pi_div_two]
  norm_num

end DispersionRegression

section VelocityRegression

open StandingWave.PeriodicChain

/-- The first nonconstant mode on four vertices samples the peak slope. -/
example : groupVelocity tunedFrequency (modeAngle (1 : Fin 4)) = 1 := by
  have ha : modeAngle (1 : Fin 4) = Real.pi / 2 := by
    change 2 * Real.pi * ((1 : ℕ) : ℝ) / ((4 : ℕ) : ℝ) = Real.pi / 2
    push_cast
    ring
  rw [ha, tuned_groupVelocity_peak]

/-- Reversing the quarter turn reverses the group velocity. -/
example : groupVelocity tunedFrequency (-(Real.pi / 2)) = -1 := by
  rw [tuned_groupVelocity, Real.sin_neg, Real.sin_pi_div_two]

/-- The alternating mode has nonzero frequency but zero slope for both curves. -/
example : groupVelocity tunedFrequency Real.pi = 0 ∧
    groupVelocity waveFrequency Real.pi = 0 := by
  have hp := Real.pi_pos
  rw [tuned_groupVelocity, Real.sin_pi, wave_groupVelocity_pos_angle hp (by linarith),
    Real.cos_pi_div_two]
  exact ⟨rfl, rfl⟩

end VelocityRegression

section VertexEdgeRegression

open StandingWave.VertexEdge StandingWave.FourVertexCycle

/-- The new generator gives zero opposite acceleration on the P08 test pulse. -/
example (p : Fin 4 → Fin 4 → ℝ) :
    (generator network (generator network pulse p).1 (generator network pulse p).2).1 2 =
      0 := by
  rw [generator_sq_vertex, (opposite_operators 0).2, neg_zero]

/-- The same acceleration identity holds on the irregular three-vertex chain. -/
example (q : Fin 3 → ℝ) (v : Fin 3) :
    VertexEdge.adjoint exampleChain (VertexEdge.gradient exampleChain q) v =
      networkLaplacian exampleChain q v :=
  adjoint_gradient exampleChain q v

/-- Initializing every vertex with unit velocity is impossible on this ring. -/
example (q : Fin 4 → ℝ) (p : Fin 4 → Fin 4 → ℝ) :
    ¬ (∀ v, (generator network q p).1 v = 1) := by
  intro h
  have hz := vertex_rate_sum_zero network q p
  simp [h] at hz

/-- Both conserved quantities on the irregular chain, relative to time zero. -/
example (q : ℝ → Fin 3 → ℝ) (p : ℝ → Fin 3 → Fin 3 → ℝ)
    (he : ∀ r, EvolvesAt exampleChain q p r) (t : ℝ) :
    (∑ v, q t v) = (∑ v, q 0 v) ∧
      magnitudeSq (q t) (p t) = magnitudeSq (q 0) (p 0) :=
  ⟨vertexSum_conserved exampleChain q p he 0 t,
    magnitudeSq_conserved exampleChain q p he 0 t⟩

/-- Arbitrary initial fields on the irregular chain have a unique global solution. -/
example (q : Fin 3 → ℝ) (p : Fin 3 → Fin 3 → ℝ) :
    ∃! x : ℝ → VertexEdge.State (Fin 3), x 0 = (q, p) ∧
      ∀ t, EvolvesAt exampleChain (fun s => (x s).1) (fun s => (x s).2) t :=
  existsUnique_evolution exampleChain (q, p)

/-- The four-cycle pulse now has an actual trajectory satisfying the wave law. -/
example (t : ℝ) (v : Fin 4) :
    let x := VertexEdge.evolution network (pulse, 0)
    deriv (deriv (fun s => (x s).1 v)) t + networkLaplacian network (x t).1 v = 0 := by
  let y := VertexEdge.evolution network (pulse, 0)
  exact VertexEdge.wave_equation network (fun s => (y s).1) (fun s => (y s).2)
    (evolution_evolvesAt network (pulse, 0)) t v

end VertexEdgeRegression

section ImmediateResponseRegression

open StandingWave.FourVertexCycle

/-- At unit edge length and unit proposed speed, vertex 1 responds before time 1. -/
example : ∃ t : ℝ, 0 < t ∧ t < 1 ∧ 0 < (VertexEdge.evolution network (pulse, 0) t).1 1 := by
  have hadj : network.adjacent 1 0 := by norm_num [network]
  obtain ⟨t, ht, hlt, _, hpos⟩ := VertexEdge.response_before_cone network pulse
    (source := 0) (target := 1) (by simp [pulse]) (fun w hw => by simp [pulse, hw])
    (by decide) hadj (length := 1) (c := 1) (deadline := 1) zero_lt_one zero_lt_one zero_lt_one
  exact ⟨t, ht, hlt, hpos⟩

/-- Every proposed positive constant speed fails on the wraparound edge. -/
example (c : ℝ) (hc : 0 < c) :
    ¬ (∀ t : ℝ, 0 < t → c * t < 1 → (VertexEdge.evolution network (pulse, 0) t).1 3 = 0) := by
  intro h
  have hadj : network.adjacent 3 0 := by norm_num [network]
  obtain ⟨t, ht, _, hct, hpos⟩ := VertexEdge.response_before_cone network pulse
    (source := 0) (target := 3) (by simp [pulse]) (fun w hw => by simp [pulse, hw])
    (by decide) hadj (length := 1) (deadline := 1) zero_lt_one hc zero_lt_one
  exact hpos.ne' (h t ht hct)

end ImmediateResponseRegression

section TwoVertexTransferRegression

open StandingWave.TwoVertexTransfer

/-- The unit-rate trajectory reaches the reflected pulse for the first time. -/
example : IsLeast {t : ℝ | 0 < t ∧ trajectory 1 t = localized 1}
    (Real.pi / Real.sqrt 2) := by
  simpa only [transferTime, mul_one] using first_transfer (κ := 1) zero_lt_one

/-- Halving the rate doubles the time to complete transfer. -/
example : transferTime (1 / 2) = 2 * transferTime 1 := by
  rw [transferTime, transferTime, mul_one, mul_one_div, div_eq_mul_inv Real.pi,
    div_eq_mul_inv (Real.sqrt 2), mul_inv_rev, inv_inv]
  ring

/-- On a fixed edge, halving the rate halves the completion speed. -/
example (d : ℝ) : d / transferTime (1 / 2) = (d / transferTime 1) / 2 := by
  rw [transfer_speed d (by norm_num : (0 : ℝ) < 1 / 2), transfer_speed d zero_lt_one]
  ring

end TwoVertexTransferRegression

section ThreeVertexTransferRegression

/-- The same rate and time give different transfer outcomes on the two graphs. -/
example (κ : ℝ) (hκ : 0 < κ) :
    TwoVertexTransfer.trajectory κ (TwoVertexTransfer.transferTime κ) =
        TwoVertexTransfer.localized 1 ∧
    ThreeVertexTransfer.trajectory κ (TwoVertexTransfer.transferTime κ) ≠
        ThreeVertexTransfer.localized 2 :=
  ⟨TwoVertexTransfer.complete_transfer hκ, ThreeVertexTransfer.no_complete_transfer _ _⟩

/-- Waiting longer cannot restore exact transfer, even at the vertex alone. -/
example (κ : ℝ) : ¬ ∃ t : ℝ, (ThreeVertexTransfer.trajectory κ t).1 2 = 1 := by
  rintro ⟨t, ht⟩
  exact (ThreeVertexTransfer.endpoint_lt_one κ t).ne ht

end ThreeVertexTransferRegression

section ThreeVertexApproximationRegression

open StandingWave.ThreeVertexTransfer

/-- The first two improved approximations occur at odd slow half-turn counts 15 and 209. -/
example : (turns 1).1 = 7 ∧ (turns 2).1 = 104 := by decide

/-- The same witness beats the tolerance and still fails exact transfer. -/
example (κ ε : ℝ) (hκ : 0 < κ) (hε : 0 < ε) :
    ∃ t : ℝ, 0 < t ∧ transferError κ t < ε ∧ trajectory κ t ≠ localized 2 := by
  obtain ⟨t, ht, _, hclose⟩ := arbitrarily_close hκ hε
  exact ⟨t, ht, hclose, no_complete_transfer κ t⟩

end ThreeVertexApproximationRegression
