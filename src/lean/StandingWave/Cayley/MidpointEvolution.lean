/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Generator.NetworkGenerator

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Implicit midpoint evolution on finite oscillator networks

Given an initial configuration X and a real step parameter h, the midpoint
equation specifies an endpoint Y by `Y - X = h G ((X + Y) / 2)`, where G
is the simultaneous symmetric network generator.

The equation implies conservation of the total squared magnitude and
uniqueness of the endpoint. To construct that endpoint, we pass to real
coordinate functions and invert `I - (h / 2) G`. This works for every real
h and coupling coefficient κ, independently of any series expansion.

The resulting Cayley update specifies the endpoint. It leaves the choice
of intermediate states and the physical interpretation of h open.
-/

namespace StandingWave

section MidpointEquation

/-- Any two configurations related by the midpoint equation have the same
total squared magnitude. The difference of the two totals reduces to the
pairing of the midpoint with its generated state. -/
theorem symmetric_network_midpoint_conserves
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (X Y : OscillatorConfiguration V)
    (hstep : ∀ v : V,
      (Y v).q - (X v).q =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y) v).q
      ∧
      (Y v).p - (X v).p =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y) v).p) :
    (∑ v : V, oscillator_magnitude_sq (Y v)) =
      ∑ v : V, oscillator_magnitude_sq (X v) := by
  classical
  let Z := oscillator_configuration_midpoint X Y
  have hrate :=
    symmetric_network_generator_quadratic_rate
      network κ Z
  have hvertex (v : V) :
      oscillator_magnitude_sq (Y v) -
        oscillator_magnitude_sq (X v) =
      2 * h *
        ((Z v).q *
          (symmetric_network_generator network κ Z v).q +
         (Z v).p *
          (symmetric_network_generator network κ Z v).p) := by
    obtain ⟨hq, hp⟩ := hstep v
    change
      (Y v).q - (X v).q =
        h * (symmetric_network_generator
          network κ Z v).q at hq
    change
      (Y v).p - (X v).p =
        h * (symmetric_network_generator
          network κ Z v).p at hp
    have hmidq :
        (X v).q + (Y v).q =
          2 * (Z v).q := by
      dsimp [Z, oscillator_configuration_midpoint]
      ring
    have hmidp :
        (X v).p + (Y v).p =
          2 * (Z v).p := by
      dsimp [Z, oscillator_configuration_midpoint]
      ring
    calc
      oscillator_magnitude_sq (Y v) -
          oscillator_magnitude_sq (X v) =
        ((Y v).q - (X v).q) *
          ((X v).q + (Y v).q) +
        ((Y v).p - (X v).p) *
          ((X v).p + (Y v).p) := by
            dsimp [oscillator_magnitude_sq]
            ring
      _ = 2 * h *
            ((Z v).q *
              (symmetric_network_generator
                network κ Z v).q +
             (Z v).p *
              (symmetric_network_generator
                network κ Z v).p) := by
            rw [hmidq, hmidp, hq, hp]
            ring
  have hsum :
      (Finset.univ : Finset V).sum
        (fun v : V =>
          oscillator_magnitude_sq (Y v) -
            oscillator_magnitude_sq (X v)) = 0 := by
    calc
      _ = ∑ v : V,
            2 * h *
              ((Z v).q *
                (symmetric_network_generator
                  network κ Z v).q +
               (Z v).p *
                (symmetric_network_generator
                  network κ Z v).p) := by
              apply Finset.sum_congr rfl
              intro v hv
              exact hvertex v
      _ = 2 * h *
            (Finset.univ : Finset V).sum
              (fun v : V =>
                (Z v).q *
                  (symmetric_network_generator
                    network κ Z v).q +
                (Z v).p *
                  (symmetric_network_generator
                    network κ Z v).p) := by
              rw [Finset.mul_sum]
      _ = 0 := by
              rw [hrate]
              ring
  rw [Finset.sum_sub_distrib] at hsum
  exact sub_eq_zero.mp hsum

/-- Two solutions with the same initial configuration coincide. Their difference
satisfies the midpoint equation with zero initial configuration, so conservation
forces every component of the difference to vanish. -/
theorem symmetric_network_midpoint_unique
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (X Y₁ Y₂ : OscillatorConfiguration V)
    (hstep₁ : ∀ v : V,
      (Y₁ v).q - (X v).q =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y₁) v).q
      ∧
      (Y₁ v).p - (X v).p =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y₁) v).p)
    (hstep₂ : ∀ v : V,
      (Y₂ v).q - (X v).q =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y₂) v).q
      ∧
      (Y₂ v).p - (X v).p =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y₂) v).p) :
    Y₁ = Y₂ := by
  classical
  let O : OscillatorConfiguration V :=
    fun _ => ⟨0, 0⟩
  let D : OscillatorConfiguration V :=
    oscillator_configuration_difference Y₁ Y₂
  let M₁ := oscillator_configuration_midpoint X Y₁
  let M₂ := oscillator_configuration_midpoint X Y₂
  have hmid :
      oscillator_configuration_midpoint O D =
        oscillator_configuration_difference M₁ M₂ := by
    funext v
    apply OscillatorState.ext <;>
      dsimp [O, D, M₁, M₂,
        oscillator_configuration_midpoint,
        oscillator_configuration_difference] <;>
      ring
  have hgen :
      symmetric_network_generator network κ
        (oscillator_configuration_midpoint O D) =
      oscillator_configuration_difference
        (symmetric_network_generator network κ M₁)
        (symmetric_network_generator network κ M₂) := by
    rw [hmid]
    exact symmetric_network_generator_difference
      network κ M₂ M₁
  have hstepD : ∀ v : V,
      (D v).q - (O v).q =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint O D) v).q
      ∧
      (D v).p - (O v).p =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint O D) v).p := by
    intro v
    obtain ⟨hq₁, hp₁⟩ := hstep₁ v
    obtain ⟨hq₂, hp₂⟩ := hstep₂ v
    have hg := congrFun hgen v
    have hgq := congrArg OscillatorState.q hg
    have hgp := congrArg OscillatorState.p hg
    constructor
    · rw [hgq]
      change
        (Y₁ v).q - (Y₂ v).q - 0 =
          h * (
            (symmetric_network_generator
              network κ M₁ v).q -
            (symmetric_network_generator
              network κ M₂ v).q)
      simp only [sub_zero]
      linear_combination hq₁ - hq₂
    · rw [hgp]
      change
        (Y₁ v).p - (Y₂ v).p - 0 =
          h * (
            (symmetric_network_generator
              network κ M₁ v).p -
            (symmetric_network_generator
              network κ M₂ v).p)
      simp only [sub_zero]
      linear_combination hp₁ - hp₂
  have hconserve :=
    symmetric_network_midpoint_conserves
      network κ h O D hstepD
  have hsum :
      (Finset.univ : Finset V).sum
        (fun v : V =>
          oscillator_magnitude_sq (D v)) = 0 := by
    simpa [O, oscillator_magnitude_sq]
      using hconserve
  have hnonneg :
      ∀ v ∈ (Finset.univ : Finset V),
        (0 : ℝ) ≤
          oscillator_magnitude_sq (D v) := by
    intro v hv
    exact oscillator_magnitude_sq_nonneg (D v)
  have hall :
      ∀ v : V,
        oscillator_magnitude_sq (D v) = 0 := by
    have hz :=
      (Finset.sum_eq_zero_iff_of_nonneg
        hnonneg).mp hsum
    intro v
    exact hz v (Finset.mem_univ v)
  funext v
  obtain ⟨hq, hp⟩ :=
    (oscillator_magnitude_sq_eq_zero_iff
      (D v)).mp (hall v)
  apply OscillatorState.ext
  · change
      (Y₁ v).q - (Y₂ v).q = 0 at hq
    exact sub_eq_zero.mp hq
  · change
      (Y₁ v).p - (Y₂ v).p = 0 at hp
    exact sub_eq_zero.mp hp

end MidpointEquation

section MidpointOperator

/-- The coordinate operator `I - a G`. The midpoint equation uses `a = h / 2`. -/
noncomputable def symmetric_network_midpoint_left_operator
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ a : ℝ) :
    ((V → ℝ) × (V → ℝ)) →ₗ[ℝ]
      ((V → ℝ) × (V → ℝ)) :=
  LinearMap.id -
    a • symmetric_network_generator_linear network κ

/-- The kernel of `I - a G` is trivial for every real `a`. In configuration
coordinates the kernel condition says that the state equals `a` times its
generated state. -/
theorem symmetric_network_midpoint_left_kernel_zero
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ a : ℝ)
    (z : (V → ℝ) × (V → ℝ))
    (hz :
      symmetric_network_midpoint_left_operator
        network κ a z = 0) :
    z = 0 := by
  have hscaled :
      z = a •
        symmetric_network_generator_linear
          network κ z := by
    have hz' :
        z - a •
          symmetric_network_generator_linear
            network κ z = 0 := by
      simpa [symmetric_network_midpoint_left_operator]
        using hz
    exact sub_eq_zero.mp hz'
  let E := oscillator_configuration_coordinate_equiv V
  let X : OscillatorConfiguration V := E.symm z
  have hpoint : ∀ v : V,
      (X v).q =
        a * (symmetric_network_generator
          network κ X v).q
      ∧
      (X v).p =
        a * (symmetric_network_generator
          network κ X v).p := by
    intro v
    constructor
    · have hq := congrArg
        (fun t : (V → ℝ) × (V → ℝ) => t.1 v)
        hscaled
      change
        (X v).q =
          a * (symmetric_network_generator
            network κ X v).q at hq
      exact hq
    · have hp := congrArg
        (fun t : (V → ℝ) × (V → ℝ) => t.2 v)
        hscaled
      change
        (X v).p =
          a * (symmetric_network_generator
            network κ X v).p at hp
      exact hp
  have hzero :
      X = fun _ => ⟨0, 0⟩ :=
    symmetric_network_generator_scaled_fixed_zero
      network κ a X hpoint
  have hcoord := congrArg E hzero
  change z = (0 : (V → ℝ) × (V → ℝ))
    at hcoord
  exact hcoord

/-- The left operator is injective because its kernel is trivial. -/
theorem symmetric_network_midpoint_left_injective
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ a : ℝ) :
    Function.Injective
      (symmetric_network_midpoint_left_operator
        network κ a) := by
  intro z₁ z₂ h
  have hzero :
      symmetric_network_midpoint_left_operator
        network κ a (z₁ - z₂) = 0 := by
    rw [map_sub, h, sub_self]
  have hdiff :
      z₁ - z₂ = 0 :=
    symmetric_network_midpoint_left_kernel_zero
      network κ a (z₁ - z₂) hzero
  exact sub_eq_zero.mp hdiff

/-- The left operator is surjective by injectivity on the finite-dimensional
real coordinate space. -/
theorem symmetric_network_midpoint_left_surjective
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ a : ℝ) :
    Function.Surjective
      (symmetric_network_midpoint_left_operator
        network κ a) := by
  exact
    (LinearMap.injective_iff_surjective
      (f := symmetric_network_midpoint_left_operator
        network κ a)).mp
      (symmetric_network_midpoint_left_injective
        network κ a)

/-- Package `I - a G` as a linear equivalence so its inverse can be used
to construct the midpoint update. -/
noncomputable def symmetric_network_midpoint_left_equiv
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ a : ℝ) :
    ((V → ℝ) × (V → ℝ)) ≃ₗ[ℝ]
      ((V → ℝ) × (V → ℝ)) :=
  LinearEquiv.ofBijective
    (symmetric_network_midpoint_left_operator
      network κ a)
    ⟨symmetric_network_midpoint_left_injective
       network κ a,
     symmetric_network_midpoint_left_surjective
       network κ a⟩

end MidpointOperator

section MidpointUpdate

/-- Apply the Cayley transform in real coordinates and return to oscillator
configurations. The inverse left operator acts on `X + (h / 2) G X`. -/
noncomputable def symmetric_network_midpoint_update
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (X : OscillatorConfiguration V) :
    OscillatorConfiguration V :=
  let E := oscillator_configuration_coordinate_equiv V
  let z := E X
  let G := symmetric_network_generator_linear network κ
  E.symm
    ((symmetric_network_midpoint_left_equiv
        network κ (h / 2)).symm
      (z + (h / 2) • G z))

/-- In coordinates, the change from `z` to `w` equals `h / 2` times the sum
of the generator values at the two endpoints. -/
theorem symmetric_network_midpoint_update_coordinate_identity
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (X : OscillatorConfiguration V) :
    let E := oscillator_configuration_coordinate_equiv V
    let G := symmetric_network_generator_linear network κ
    let z := E X
    let w := E (symmetric_network_midpoint_update
      network κ h X)
    w - z = (h / 2) • (G z + G w) := by
  classical
  let E := oscillator_configuration_coordinate_equiv V
  let G := symmetric_network_generator_linear network κ
  let z := E X
  let w := E (symmetric_network_midpoint_update
    network κ h X)
  let T := symmetric_network_midpoint_left_equiv
    network κ (h / 2)
  change w - z = (h / 2) • (G z + G w)
  have hw :
      w = T.symm (z + (h / 2) • G z) := by
    change
      E (E.symm (T.symm (z + (h / 2) • G z))) =
        T.symm (z + (h / 2) • G z)
    exact E.apply_symm_apply _
  have hT :
      T w = z + (h / 2) • G z := by
    rw [hw]
    exact T.apply_symm_apply _
  have hoperator :
      w - (h / 2) • G w =
        z + (h / 2) • G z := by
    change
      w - (h / 2) • G w =
        z + (h / 2) • G z at hT
    exact hT
  calc
    w - z =
        (w - (h / 2) • G w - z) +
          (h / 2) • G w := by
      abel
    _ = (h / 2) • G z +
          (h / 2) • G w := by
      rw [hoperator]
      abel
    _ = (h / 2) • (G z + G w) := by
      rw [smul_add]

/-- The constructed update satisfies both components of the implicit midpoint
equation at every vertex. -/
theorem symmetric_network_midpoint_update_satisfies
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (X : OscillatorConfiguration V) :
    let Y :=
      symmetric_network_midpoint_update
        network κ h X
    ∀ v : V,
      (Y v).q - (X v).q =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y) v).q
      ∧
      (Y v).p - (X v).p =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y) v).p := by
  classical
  let E := oscillator_configuration_coordinate_equiv V
  let G := symmetric_network_generator_linear network κ
  let Y := symmetric_network_midpoint_update network κ h X
  have hmid :
      E (oscillator_configuration_midpoint X Y) =
        (1 / 2 : ℝ) • (E X + E Y) := by
    apply Prod.ext
    · funext v
      change
        ((X v).q + (Y v).q) / 2 =
          (1 / 2 : ℝ) * ((X v).q + (Y v).q)
      ring
    · funext v
      change
        ((X v).p + (Y v).p) / 2 =
          (1 / 2 : ℝ) * ((X v).p + (Y v).p)
      ring
  have hGmid :
      G (E (oscillator_configuration_midpoint X Y)) =
        (1 / 2 : ℝ) • (G (E X) + G (E Y)) := by
    rw [hmid, map_smul, map_add]
  have hcoordinate :
      E Y - E X =
        h • G (E (oscillator_configuration_midpoint X Y)) := by
    calc
      E Y - E X =
          (h / 2) • (G (E X) + G (E Y)) := by
        exact
          symmetric_network_midpoint_update_coordinate_identity
            network κ h X
      _ = h • ((1 / 2 : ℝ) •
            (G (E X) + G (E Y))) := by
        have hscalar :
            h / 2 = h * (1 / 2 : ℝ) := by
          ring
        rw [smul_smul, ← hscalar]
      _ = h • G
            (E (oscillator_configuration_midpoint X Y)) := by
        rw [hGmid]
  intro Y' v
  constructor
  · have hq := congrArg
        (fun z : (V → ℝ) × (V → ℝ) => z.1 v)
        hcoordinate
    change
      (Y v).q - (X v).q =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y) v).q
      at hq
    exact hq
  · have hp := congrArg
        (fun z : (V → ℝ) × (V → ℝ) => z.2 v)
        hcoordinate
    change
      (Y v).p - (X v).p =
        h * (symmetric_network_generator network κ
          (oscillator_configuration_midpoint X Y) v).p
      at hp
    exact hp

/-- The midpoint update preserves the sum of the squared oscillator magnitudes
over all vertices for every real step parameter. -/
theorem symmetric_network_midpoint_update_conserves
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ h : ℝ)
    (X : OscillatorConfiguration V) :
    (∑ v : V,
      oscillator_magnitude_sq
        (symmetric_network_midpoint_update
          network κ h X v)) =
    ∑ v : V, oscillator_magnitude_sq (X v) := by
  classical
  exact symmetric_network_midpoint_conserves
    network κ h X
    (symmetric_network_midpoint_update
      network κ h X)
    (symmetric_network_midpoint_update_satisfies
      network κ h X)

/-- At step parameter zero, the update returns the initial configuration. -/
theorem symmetric_network_midpoint_update_zero
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (X : OscillatorConfiguration V) :
    symmetric_network_midpoint_update
      network κ 0 X = X := by
  have h :=
    symmetric_network_midpoint_update_coordinate_identity
      network κ 0 X
  dsimp only at h
  simp only [zero_div, zero_smul] at h
  exact
    (oscillator_configuration_coordinate_equiv V).injective
      (sub_eq_zero.mp h)

end MidpointUpdate

end StandingWave
