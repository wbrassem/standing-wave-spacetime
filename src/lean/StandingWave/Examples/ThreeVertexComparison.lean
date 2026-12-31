/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Examples.ThreeVertexInterference
import StandingWave.Cayley.MidpointCorrespondence

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# A single midpoint step can leave the continuous trajectory

Use the left source of the three-vertex chain at coupling √2 / 2.
The frequencies 0, 1 and 2 impose a quadratic relation on the three
continuous amplitudes. Even a common complex rescaling preserves its
vanishing. The midpoint update violates it for every nonzero real step.
-/

namespace StandingWave.ChainInterference

/-- A quadratic test for the phase relation of the left-source signal. -/
noncomputable def phaseDefect (φ : Fin 3 → ℂ) : ℂ :=
  φ 1 ^ 2 - 2 * φ 0 * φ 2

/-- A common scalar changes the defect by its square. -/
theorem phaseDefect_scale (c : ℂ) (φ : Fin 3 → ℂ) :
    phaseDefect (fun v => c * φ v) = c ^ 2 * phaseDefect φ := by
  simp only [phaseDefect]
  ring

/-- The two arguments multiply the modes of frequencies one and two. -/
private noncomputable def modes (z w : ℂ) (v : Fin 3) : ℂ :=
  low 1 v + w * high 1 v + z * oddMode v

private theorem modes_defect (z w : ℂ) :
    phaseDefect (modes z w) = (z ^ 2 - w) / 2 := by
  norm_num [phaseDefect, modes, low, high, oddMode]
  linear_combination ((w - 1) ^ 2 / 4) * coupling_sq

/-- The continuous left-source solution passes the test at every real time. -/
theorem signal_phaseDefect (t : ℝ) : phaseDefect (signal 1 t) = 0 := by
  let z := Complex.exp ((t : ℂ) * (-Complex.I))
  have hd : Complex.exp ((t : ℂ) * (-Complex.I * 2)) = z ^ 2 := by
    unfold z
    rw [pow_two, ← Complex.exp_add]
    congr 1
    ring
  have hs : signal 1 t = modes z (z ^ 2) := by
    funext v
    simp only [signal, modes, hd, mul_zero, Complex.exp_zero, one_mul, mul_one, z]
  rw [hs, modes_defect, sub_self, zero_div]

private theorem update_modes (h : ℝ) :
    complex_network_midpoint_update exampleChain coupling h (signal 1 0) =
      modes (cayleyPhase (h / 2)) (cayleyPhase h) := by
  have hl := complex_network_cayley_two_modes exampleChain coupling h 0 2
    (low 1) (high 1) (by simpa using low_eigen 1) (by simpa using high_eigen 1)
  have ho := complex_network_cayley_eigenmode exampleChain coupling h 1
    oddMode (by simpa using odd_eigen)
  have hm := complex_network_midpoint_add exampleChain coupling h _ _ _ _ hl ho
  have hc : cayleyPhase 0 = 1 := by simp [cayleyPhase]
  have hh : h * 2 / 2 = h := by ring
  symm
  apply (complex_network_midpoint_iff_update exampleChain coupling h _ _).mp
  delta signal modes
  simpa only [Complex.ofReal_zero, zero_mul, Complex.exp_zero,
    one_mul, hh, mul_zero, zero_div, hc, mul_one] using! hm

/-- Exact defect of the actual network update, for arbitrary real step size. -/
theorem midpoint_phaseDefect (h : ℝ) :
    phaseDefect (complex_network_midpoint_update exampleChain coupling h (signal 1 0)) =
      (cayleyPhase (h / 2) ^ 2 - cayleyPhase h) / 2 := by
  rw [update_modes, modes_defect]

/-- Only the zero step preserves this left-source relation. -/
theorem midpoint_phaseDefect_eq_zero_iff (h : ℝ) :
    phaseDefect (complex_network_midpoint_update exampleChain coupling h (signal 1 0)) =
      0 ↔ h = 0 := by
  rw [midpoint_phaseDefect, div_eq_iff (by norm_num : (2 : ℂ) ≠ 0), zero_mul,
    sub_eq_zero, eq_comm]
  have hd := cayleyPhase_double_eq_sq_iff (h / 2)
  rw [show 2 * (h / 2) = h by ring] at hd
  exact hd.trans (by simp)

/--
For every nonzero step, no time on the explicit continuous trajectory
reproduces the midpoint field, even allowing an arbitrary global phase
or, more generally, any common complex scalar.
-/
theorem midpoint_ne_scaled_signal (h : ℝ) (hh : h ≠ 0) (t : ℝ) (c : ℂ) :
    complex_network_midpoint_update exampleChain coupling h (signal 1 0) ≠
      fun v => c * signal 1 t v := by
  intro he
  apply hh
  apply (midpoint_phaseDefect_eq_zero_iff h).mp
  rw [he, phaseDefect_scale, signal_phaseDefect, mul_zero]

/-! ## Distinguishing the trajectories using only squared magnitudes -/

/-- The discriminant of the three vertex intensities in chain order. -/
noncomputable def intensityDiscriminant (φ : Fin 3 → ℂ) : ℝ :=
  Complex.normSq (φ 1) ^ 2 - 4 * Complex.normSq (φ 0) * Complex.normSq (φ 2)

/-- Taking squared norms of the continuous amplitude identity eliminates phase. -/
theorem signal_intensityDiscriminant (t : ℝ) :
    intensityDiscriminant (signal 1 t) = 0 := by
  have hd := signal_phaseDefect t
  unfold phaseDefect at hd
  have he := congrArg Complex.normSq (sub_eq_zero.mp hd)
  have htwo : Complex.normSq 2 = 4 := by norm_num [Complex.normSq_apply]
  rw [map_pow, map_mul, map_mul, htwo] at he
  exact sub_eq_zero.mpr he

-- Clear the two Cayley denominators before taking real and imaginary parts.
private theorem modes_coordinates (u z w : ℂ)
    (hz : (2 + u) * z = 2 - u) (hw : (1 + u) * w = 1 - u)
    (hu : 1 + u ≠ 0) (hv : 2 + u ≠ 0) :
    modes z w 0 = (4 + 2 * u - u ^ 2) / (2 * (1 + u) * (2 + u)) ∧
    modes z w 1 = -(coupling : ℂ) * u / (1 + u) ∧
    modes z w 2 = u ^ 2 / (2 * (1 + u) * (2 + u)) := by
  have hn := mul_ne_zero (mul_ne_zero (by norm_num : (2 : ℂ) ≠ 0) hu) hv
  refine ⟨(eq_div_iff hn).mpr ?_, (eq_div_iff hu).mpr ?_, (eq_div_iff hn).mpr ?_⟩
  · norm_num [modes, low, high, oddMode]
    linear_combination (1 + u) * hz + ((2 + u) / 2) * hw
  · norm_num [modes, low, high, oddMode]
    linear_combination ((coupling : ℂ) / 2) * hw
  · norm_num [modes, low, high, oddMode]
    linear_combination -(1 + u) * hz + ((2 + u) / 2) * hw

private theorem phase_mul_denominator (x : ℝ) :
    (1 + (x : ℂ) * Complex.I) * cayleyPhase x = 1 - (x : ℂ) * Complex.I := by
  rw [mul_comm, cayleyPhase, div_mul_cancel₀ _ (cayleyPhase_denominator_ne_zero x)]

/-- The three squared magnitudes after one midpoint step from the left source. -/
theorem midpoint_intensities (h : ℝ) :
    let φ := complex_network_midpoint_update exampleChain coupling h (signal 1 0)
    Complex.normSq (φ 0) = ((4 + h ^ 2) ^ 2 + 4 * h ^ 2) /
      (4 * (1 + h ^ 2) * (4 + h ^ 2)) ∧
    Complex.normSq (φ 1) = h ^ 2 / (2 * (1 + h ^ 2)) ∧
    Complex.normSq (φ 2) = h ^ 4 / (4 * (1 + h ^ 2) * (4 + h ^ 2)) := by
  let u := (h : ℂ) * Complex.I
  have hz : (2 + u) * cayleyPhase (h / 2) = 2 - u := by
    have he := phase_mul_denominator (h / 2)
    push_cast at he
    unfold u
    linear_combination 2 * he
  have hv : 2 + u ≠ 0 := by
    intro he
    have hr := congrArg Complex.re he
    norm_num [u] at hr
  obtain ⟨ha, hb, hc⟩ := modes_coordinates u _ _ hz (phase_mul_denominator h)
    (cayleyPhase_denominator_ne_zero h) hv
  have hk : coupling ^ 2 = 1 / 2 := by
    unfold coupling
    rw [div_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
    norm_num
  dsimp only
  rw [update_modes, ha, hb, hc]
  refine ⟨?_, ?_, ?_⟩
  · rw [map_div₀, map_mul, map_mul]
    congr 1
    all_goals norm_num [u, Complex.normSq_apply, pow_two]
    all_goals ring
  · rw [map_div₀, map_mul]
    have hκ : Complex.normSq (-(coupling : ℂ)) = 1 / 2 := by
      simpa [Complex.normSq_apply, pow_two] using hk
    rw [hκ]
    norm_num [u, Complex.normSq_apply, pow_two]
    field_simp
  · have hu : Complex.normSq u = h ^ 2 := by
      simp [u, Complex.normSq_apply, pow_two]
    have hd :
        Complex.normSq (2 * (1 + u) * (2 + u)) =
          4 * (1 + h ^ 2) * (4 + h ^ 2) := by
      rw [map_mul, map_mul]
      norm_num [u, Complex.normSq_apply, pow_two]
    rw [map_div₀, map_pow, hu, hd, ← pow_mul]

/-- The midpoint intensity discriminant has a sixth-order zero at the origin. -/
theorem midpoint_intensityDiscriminant (h : ℝ) :
    intensityDiscriminant
      (complex_network_midpoint_update exampleChain coupling h (signal 1 0)) =
      -(h ^ 6) / ((1 + h ^ 2) ^ 2 * (4 + h ^ 2) ^ 2) := by
  obtain ⟨ha, hb, hc⟩ := midpoint_intensities h
  rw [intensityDiscriminant, ha, hb, hc]
  have h₁ : 0 < 1 + h ^ 2 := by positivity
  have h₄ : 0 < 4 + h ^ 2 := by positivity
  field_simp
  ring

/-- Every nonzero step gives a strictly negative discriminant. -/
theorem midpoint_intensityDiscriminant_neg (h : ℝ) (hh : h ≠ 0) :
    intensityDiscriminant
      (complex_network_midpoint_update exampleChain coupling h (signal 1 0)) < 0 := by
  rw [midpoint_intensityDiscriminant]
  exact div_neg_of_neg_of_pos (neg_neg_of_pos (by positivity)) (by positivity)

/-- Whatever time we choose, at least one vertex has a different squared magnitude. -/
theorem midpoint_intensities_ne_signal (h : ℝ) (hh : h ≠ 0) (t : ℝ) :
    ∃ v, Complex.normSq
      (complex_network_midpoint_update exampleChain coupling h (signal 1 0) v) ≠
      Complex.normSq (signal 1 t v) := by
  by_contra! he
  have hn := midpoint_intensityDiscriminant_neg h hh
  rw [intensityDiscriminant, he 0, he 1, he 2] at hn
  exact (ne_of_lt hn) (signal_intensityDiscriminant t)

/-! ## Large-step agreement of intensities and disagreement of fields -/

open Filter Topology

/-- The stationary mode is unchanged and both moving modes reverse sign. -/
noncomputable def limitingField : Fin 3 → ℂ := modes (-1) (-1)

/-- Coordinates of the large-step field in left-to-right order. -/
theorem limitingField_apply (v : Fin 3) :
    limitingField v =
      if v = 0 then -1 / 2 else if v = 1 then -(coupling : ℂ) else 1 / 2 := by
  fin_cases v <;> norm_num [limitingField, modes, low, high, oddMode]
  all_goals ring

/-- The entire field converges as the size of one midpoint step grows. -/
theorem midpoint_tendsto_limitingField :
    Tendsto (fun h => complex_network_midpoint_update exampleChain coupling h (signal 1 0))
      atTop (𝓝 limitingField) := by
  have ht : Tendsto (fun h : ℝ => h / 2) atTop atTop := by
    refine tendsto_atTop.2 fun b => ?_
    filter_upwards [eventually_ge_atTop (2 * b)] with h hh
    change b ≤ h / 2
    linarith
  have hz : Tendsto (fun h : ℝ => cayleyPhase (h / 2)) atTop (𝓝 (-1 : ℂ)) :=
    cayleyPhase_tendsto_atTop.comp ht
  apply tendsto_pi_nhds.mpr
  intro v
  simp only [update_modes, limitingField, modes]
  exact (tendsto_const_nhds.add (cayleyPhase_tendsto_atTop.mul_const (high 1 v))).add
    (hz.mul_const (oddMode v))

/-- At π/2 the frequency-one mode has made a quarter-turn. -/
theorem signal_half_pi_apply (v : Fin 3) :
    signal 1 (Real.pi / 2) v =
      if v = 0 then -Complex.I / 2 else if v = 1 then -(coupling : ℂ)
      else Complex.I / 2 := by
  have h₁ : Complex.exp (((Real.pi / 2 : ℝ) : ℂ) * (-Complex.I * 1)) =
      -Complex.I := by
    push_cast
    rw [mul_one, mul_neg,
      Complex.exp_neg, Complex.exp_pi_div_two_mul_I]
    simp
  have h₂ : Complex.exp (((Real.pi / 2 : ℝ) : ℂ) * (-Complex.I * 2)) = -1 := by
    rw [show (((Real.pi / 2 : ℝ) : ℂ) * (-Complex.I * 2)) =
        -((Real.pi : ℂ) * Complex.I) by push_cast; ring,
      Complex.exp_neg, Complex.exp_pi_mul_I]
    norm_num
  rw [signal, h₁, h₂]
  fin_cases v <;> norm_num [low, high, oddMode]
  all_goals ring

/-- Intensity measurements agree vertex by vertex at the limiting field. -/
theorem limitingField_normSq_eq_signal (v : Fin 3) :
    Complex.normSq (limitingField v) = Complex.normSq (signal 1 (Real.pi / 2) v) := by
  rw [limitingField_apply, signal_half_pi_apply]
  fin_cases v <;> norm_num [map_div₀, Complex.normSq_apply]

/-- The midpoint intensities approach the continuous intensities at π/2. -/
theorem midpoint_normSq_tendsto_half_pi (v : Fin 3) :
    Tendsto (fun h => Complex.normSq
      (complex_network_midpoint_update exampleChain coupling h (signal 1 0) v))
      atTop (𝓝 (Complex.normSq (signal 1 (Real.pi / 2) v))) := by
  rw [← limitingField_normSq_eq_signal]
  exact (Complex.continuous_normSq.tendsto _).comp
    (tendsto_pi_nhds.mp midpoint_tendsto_limitingField v)

/-- The complex phase defect remains nonzero at the limiting field. -/
theorem limitingField_phaseDefect : phaseDefect limitingField = 1 := by
  rw [limitingField, modes_defect]
  norm_num

/-- The complex phase defect tends to one even as the intensity gap vanishes. -/
theorem midpoint_phaseDefect_tendsto_one :
    Tendsto (fun h => phaseDefect
      (complex_network_midpoint_update exampleChain coupling h (signal 1 0)))
      atTop (𝓝 1) := by
  have hc : Continuous phaseDefect := by unfold phaseDefect; fun_prop
  have ht := (hc.tendsto limitingField).comp midpoint_tendsto_limitingField
  rw [limitingField_phaseDefect] at ht
  exact ht

/-- No common rescaling of the continuous field at any time gives this limit. -/
theorem limitingField_ne_scaled_signal (t : ℝ) (c : ℂ) :
    limitingField ≠ fun v => c * signal 1 t v := by
  intro he
  have hd := limitingField_phaseDefect
  rw [he, phaseDefect_scale, signal_phaseDefect, mul_zero] at hd
  exact zero_ne_one hd

end StandingWave.ChainInterference
