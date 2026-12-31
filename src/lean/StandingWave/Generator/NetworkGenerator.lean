/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Core.ConfigurationAlgebra

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Simultaneous generators on symmetric oscillator networks

Let A sum a real coordinate function over adjacent vertices and write
B = I + κA. The network generator acts on coordinate functions by
`G(q, p) = (B p, -B q)`. Both coordinates use the same input configuration.

Symmetry of adjacency lets us exchange the two vertex indices in the
quadratic pairing. This gives ⟪X, G X⟫ = 0. Applying that identity to
X + Y yields the skew-adjoint identity ⟪X, G Y⟫ = -⟪G X, Y⟫.

The final declaration represents G as a real linear map on pairs of
coordinate functions. The choice of an evolution law remains open.
-/

namespace StandingWave

section ThreeSiteGenerator

/-- The simultaneous generator on a chain of three oscillators.
The center couples to both outer sites, each of which couples only to the center. -/
def symmetric_three_site_generator
    (κ : ℝ)
    (L C R : OscillatorState) :
    OscillatorState × OscillatorState × OscillatorState :=
  (⟨L.p + κ * C.p,
     -(L.q + κ * C.q)⟩,
   ⟨C.p + κ * (L.p + R.p),
     -(C.q + κ * (L.q + R.q))⟩,
   ⟨R.p + κ * C.p,
     -(R.q + κ * C.q)⟩)

/-- The sum of the three pairings of each state with its generated state vanishes. -/
theorem symmetric_three_site_generator_quadratic_rate
    (κ : ℝ)
    (L C R : OscillatorState) :
    let d :=
      symmetric_three_site_generator κ L C R
    L.q * d.1.q + L.p * d.1.p +
    C.q * d.2.1.q + C.p * d.2.1.p +
    R.q * d.2.2.q + R.p * d.2.2.p = 0 := by
  dsimp [symmetric_three_site_generator]
  ring

/-- With opposite outer states and a zero center, the two contributions to
the center cancel for every coupling coefficient. -/
theorem symmetric_three_site_generator_antisymmetric
    (κ : ℝ)
    (A : OscillatorState) :
    symmetric_three_site_generator κ
      A
      ⟨0, 0⟩
      ⟨-A.q, -A.p⟩ =
    (⟨A.p, -A.q⟩,
     ⟨0, 0⟩,
     ⟨-A.p, A.q⟩) := by
  simp [symmetric_three_site_generator]

end ThreeSiteGenerator

section NetworkGenerator

/-- Apply the local oscillator term and the adjacency coupling at every vertex.
Each adjacent vertex contributes once, including the vertex itself when
self-adjacency is present. -/
noncomputable def symmetric_network_generator
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (X : OscillatorConfiguration V) :
    OscillatorConfiguration V := by
  classical
  exact fun v =>
    ⟨(X v).p + κ *
        ∑ w : V,
          if network.adjacent v w then
            (X w).p
          else 0,
     -((X v).q + κ *
        ∑ w : V,
          if network.adjacent v w then
            (X w).q
          else 0)⟩

/-- The configuration is orthogonal to its generated state. Symmetry of
adjacency cancels the cross terms in the sum over the network. -/
theorem symmetric_network_generator_quadratic_rate
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (X : OscillatorConfiguration V) :
    (Finset.univ : Finset V).sum
      (fun v : V =>
        (X v).q *
          (symmetric_network_generator
            network κ X v).q +
        (X v).p *
          (symmetric_network_generator
            network κ X v).p) = 0 := by
  classical
  have hcross :
      (∑ v : V,
        (X v).q *
          (∑ w : V,
            if network.adjacent v w then
              (X w).p else 0)) =
      (∑ v : V,
        (X v).p *
          (∑ w : V,
            if network.adjacent v w then
              (X w).q else 0)) := by
    calc
      _ = ∑ v : V, ∑ w : V,
            if network.adjacent v w then
              (X v).q * (X w).p else 0 := by
          apply Finset.sum_congr rfl
          intro v hv
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro w hw
          split_ifs <;> simp
      _ = ∑ w : V, ∑ v : V,
            if network.adjacent v w then
              (X v).q * (X w).p else 0 := by
          rw [Finset.sum_comm]
      _ = ∑ w : V, ∑ v : V,
            if network.adjacent w v then
              (X w).p * (X v).q else 0 := by
          apply Finset.sum_congr rfl
          intro w hw
          apply Finset.sum_congr rfl
          intro v hv
          by_cases ha : network.adjacent v w
          · have hb : network.adjacent w v :=
              network.symmetric v w ha
            simp [ha, hb, mul_comm]
          · have hb : ¬ network.adjacent w v := by
              intro h
              exact ha (network.symmetric w v h)
            simp [ha, hb]
      _ = ∑ w : V,
            (X w).p *
              (∑ v : V,
                if network.adjacent w v then
                  (X v).q else 0) := by
          apply Finset.sum_congr rfl
          intro w hw
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro v hv
          split_ifs <;> simp
  have hstep (v : V) :
      (X v).q *
        (symmetric_network_generator network κ X v).q +
      (X v).p *
        (symmetric_network_generator network κ X v).p =
      κ * (
        (X v).q *
          (∑ w : V,
            if network.adjacent v w then
              (X w).p else 0) -
        (X v).p *
          (∑ w : V,
            if network.adjacent v w then
              (X w).q else 0)) := by
    dsimp [symmetric_network_generator]
    ring
  calc
    _ = ∑ v : V,
          κ * (
            (X v).q *
              (∑ w : V,
                if network.adjacent v w then
                  (X w).p else 0) -
            (X v).p *
              (∑ w : V,
                if network.adjacent v w then
                  (X w).q else 0)) := by
          apply Finset.sum_congr rfl
          intro v hv
          exact hstep v
    _ = κ * (
          (∑ v : V,
            (X v).q *
              (∑ w : V,
                if network.adjacent v w then
                  (X w).p else 0)) -
          (∑ v : V,
            (X v).p *
              (∑ w : V,
                if network.adjacent v w then
                  (X w).q else 0))) := by
          rw [← Finset.sum_sub_distrib,
              Finset.mul_sum]
    _ = 0 := by
          rw [hcross]
          ring

end NetworkGenerator

section GeneratorLinearity

/-- The generator preserves pointwise addition. -/
theorem symmetric_network_generator_add
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (X Y : OscillatorConfiguration V) :
    symmetric_network_generator network κ
        (oscillator_configuration_add X Y) =
      oscillator_configuration_add
        (symmetric_network_generator network κ X)
        (symmetric_network_generator network κ Y) := by
  classical
  funext v
  have hsum (f g : V → ℝ) :
      (Finset.univ : Finset V).sum
        (fun w : V =>
          if network.adjacent v w then
            f w + g w else 0) =
      (Finset.univ : Finset V).sum
        (fun w : V =>
          if network.adjacent v w then
            f w else 0) +
      (Finset.univ : Finset V).sum
        (fun w : V =>
          if network.adjacent v w then
            g w else 0) := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro w hw
    by_cases ha : network.adjacent v w <;>
      simp [ha]
  apply OscillatorState.ext
  · change
        ((X v).p + (Y v).p) +
          κ * (∑ w : V,
            if network.adjacent v w then
              (X w).p + (Y w).p else 0) =
        ((X v).p +
          κ * (∑ w : V,
            if network.adjacent v w then
              (X w).p else 0)) +
        ((Y v).p +
          κ * (∑ w : V,
            if network.adjacent v w then
              (Y w).p else 0))
    rw [hsum
      (fun w => (X w).p)
      (fun w => (Y w).p)]
    ring
  · change
        -(((X v).q + (Y v).q) +
          κ * (∑ w : V,
            if network.adjacent v w then
              (X w).q + (Y w).q else 0)) =
        -((X v).q +
          κ * (∑ w : V,
            if network.adjacent v w then
              (X w).q else 0)) +
        -((Y v).q +
          κ * (∑ w : V,
            if network.adjacent v w then
              (Y w).q else 0))
    rw [hsum
      (fun w => (X w).q)
      (fun w => (Y w).q)]
    ring

/-- The generator applied to the difference from `X` to `Y` gives the
difference from the generated state of `X` to that of `Y`. -/
theorem symmetric_network_generator_difference
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (X Y : OscillatorConfiguration V) :
    symmetric_network_generator network κ
        (oscillator_configuration_difference Y X) =
      oscillator_configuration_difference
        (symmetric_network_generator network κ Y)
        (symmetric_network_generator network κ X) := by
  classical
  funext v
  have hsum (f g : V → ℝ) :
      (Finset.univ : Finset V).sum
        (fun w : V =>
          if network.adjacent v w then
            f w - g w else 0) =
      (Finset.univ : Finset V).sum
        (fun w : V =>
          if network.adjacent v w then
            f w else 0) -
      (Finset.univ : Finset V).sum
        (fun w : V =>
          if network.adjacent v w then
            g w else 0) := by
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro w hw
    by_cases ha : network.adjacent v w <;>
      simp [ha]
  apply OscillatorState.ext
  · change
        ((Y v).p - (X v).p) +
          κ * (∑ w : V,
            if network.adjacent v w then
              (Y w).p - (X w).p else 0) =
        ((Y v).p +
          κ * (∑ w : V,
            if network.adjacent v w then
              (Y w).p else 0)) -
        ((X v).p +
          κ * (∑ w : V,
            if network.adjacent v w then
              (X w).p else 0))
    rw [hsum
      (fun w => (Y w).p)
      (fun w => (X w).p)]
    ring
  · change
        -(((Y v).q - (X v).q) +
          κ * (∑ w : V,
            if network.adjacent v w then
              (Y w).q - (X w).q else 0)) =
        -((Y v).q +
          κ * (∑ w : V,
            if network.adjacent v w then
              (Y w).q else 0)) -
        -((X v).q +
          κ * (∑ w : V,
            if network.adjacent v w then
              (X w).q else 0))
    rw [hsum
      (fun w => (Y w).q)
      (fun w => (X w).q)]
    ring

/-- A uniform real scalar factor commutes with the generator. -/
theorem symmetric_network_generator_scale
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ a : ℝ)
    (X : OscillatorConfiguration V) :
    symmetric_network_generator network κ
        (oscillator_configuration_scale a X) =
      oscillator_configuration_scale a
        (symmetric_network_generator network κ X) := by
  classical
  funext v
  have hsum (f : V → ℝ) :
      (Finset.univ : Finset V).sum
        (fun w : V =>
          if network.adjacent v w then
            a * f w else 0) =
      a * (Finset.univ : Finset V).sum
        (fun w : V =>
          if network.adjacent v w then
            f w else 0) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro w hw
    by_cases ha : network.adjacent v w <;>
      simp [ha]
  apply OscillatorState.ext
  · change
        a * (X v).p +
          κ * ((Finset.univ : Finset V).sum
            (fun w : V =>
              if network.adjacent v w then
                a * (X w).p else 0)) =
        a * ((X v).p +
          κ * ((Finset.univ : Finset V).sum
            (fun w : V =>
              if network.adjacent v w then
                (X w).p else 0)))
    rw [hsum (fun w => (X w).p)]
    ring
  · change
        -(a * (X v).q +
          κ * ((Finset.univ : Finset V).sum
            (fun w : V =>
              if network.adjacent v w then
                a * (X w).q else 0))) =
        a * (-((X v).q +
          κ * ((Finset.univ : Finset V).sum
            (fun w : V =>
              if network.adjacent v w then
                (X w).q else 0))))
    rw [hsum (fun w => (X w).q)]
    ring

end GeneratorLinearity

section GeneratorPairings

/-- For every real scalar `a`, the only solution of `X = a G X` is zero.
Pairing the equation with `X` forces its squared magnitude to vanish. -/
theorem symmetric_network_generator_scaled_fixed_zero
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ a : ℝ)
    (X : OscillatorConfiguration V)
    (heq : ∀ v : V,
      (X v).q =
        a * (symmetric_network_generator
          network κ X v).q
      ∧
      (X v).p =
        a * (symmetric_network_generator
          network κ X v).p) :
    X = fun _ => ⟨0, 0⟩ := by
  classical
  have hrate :=
    symmetric_network_generator_quadratic_rate
      network κ X
  have hmag :
      (Finset.univ : Finset V).sum
        (fun v : V =>
          oscillator_magnitude_sq (X v)) = 0 := by
    calc
      _ = (Finset.univ : Finset V).sum
            (fun v : V =>
              a * (
                (X v).q *
                  (symmetric_network_generator
                    network κ X v).q +
                (X v).p *
                  (symmetric_network_generator
                    network κ X v).p)) := by
            apply Finset.sum_congr rfl
            intro v hv
            obtain ⟨hq, hp⟩ := heq v
            dsimp [oscillator_magnitude_sq]
            rw [hq, hp]
            ring
      _ = a * (Finset.univ : Finset V).sum
            (fun v : V =>
              (X v).q *
                (symmetric_network_generator
                  network κ X v).q +
              (X v).p *
                (symmetric_network_generator
                  network κ X v).p) := by
            rw [Finset.mul_sum]
      _ = 0 := by
            rw [hrate]
            ring
  have hnonneg :
      ∀ v ∈ (Finset.univ : Finset V),
        (0 : ℝ) ≤
          oscillator_magnitude_sq (X v) := by
    intro v hv
    exact oscillator_magnitude_sq_nonneg (X v)
  have hall :
      ∀ v : V,
        oscillator_magnitude_sq (X v) = 0 := by
    have hz :=
      (Finset.sum_eq_zero_iff_of_nonneg
        hnonneg).mp hmag
    intro v
    exact hz v (Finset.mem_univ v)
  funext v
  obtain ⟨hq, hp⟩ :=
    (oscillator_magnitude_sq_eq_zero_iff
      (X v)).mp (hall v)
  apply OscillatorState.ext
  · exact hq
  · exact hp

/-- Moving the generator between the two arguments of the configuration
inner product reverses the sign of the pairing. -/
theorem symmetric_network_generator_skew_adjoint
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ)
    (X Y : OscillatorConfiguration V) :
    oscillator_configuration_inner X
        (symmetric_network_generator network κ Y) =
      -oscillator_configuration_inner
        (symmetric_network_generator network κ X) Y := by
  classical
  let G := symmetric_network_generator network κ
  let S := oscillator_configuration_add X Y
  have hX :
      oscillator_configuration_inner X (G X) = 0 := by
    exact symmetric_network_generator_quadratic_rate
      network κ X
  have hY :
      oscillator_configuration_inner Y (G Y) = 0 := by
    exact symmetric_network_generator_quadratic_rate
      network κ Y
  have hS :
      oscillator_configuration_inner S (G S) = 0 := by
    exact symmetric_network_generator_quadratic_rate
      network κ S
  have hG :
      G S = oscillator_configuration_add
        (G X) (G Y) := by
    exact symmetric_network_generator_add
      network κ X Y
  have hexpand :
      oscillator_configuration_inner S (G S) =
        oscillator_configuration_inner X (G X) +
        oscillator_configuration_inner X (G Y) +
        oscillator_configuration_inner Y (G X) +
        oscillator_configuration_inner Y (G Y) := by
    rw [hG]
    simp only [oscillator_configuration_inner,
      S, oscillator_configuration_add]
    simp only [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro v hv
    ring
  have hcross :
      oscillator_configuration_inner X (G Y) +
        oscillator_configuration_inner Y (G X) = 0 := by
    rw [hexpand, hX, hY] at hS
    simpa using hS
  have hsym :
      oscillator_configuration_inner Y (G X) =
        oscillator_configuration_inner (G X) Y := by
    unfold oscillator_configuration_inner
    apply Finset.sum_congr rfl
    intro v hv
    ring
  rw [hsym] at hcross
  change
    oscillator_configuration_inner X (G Y) =
      -oscillator_configuration_inner (G X) Y
  linear_combination hcross

end GeneratorPairings

section GeneratorCoordinates

/-- Represent the generator as a real linear endomorphism on the pair of
coordinate functions using `oscillator_configuration_coordinate_equiv`. -/
noncomputable def symmetric_network_generator_linear
    {V : Type*} [Fintype V]
    (network : OscillatorNetwork V)
    (κ : ℝ) :
    ((V → ℝ) × (V → ℝ)) →ₗ[ℝ]
      ((V → ℝ) × (V → ℝ)) where

  toFun z :=
    oscillator_configuration_coordinate_equiv V
      (symmetric_network_generator network κ
        ((oscillator_configuration_coordinate_equiv V).symm z))

  map_add' z₁ z₂ := by
    let E := oscillator_configuration_coordinate_equiv V
    have hback :
        E.symm (z₁ + z₂) =
          oscillator_configuration_add
            (E.symm z₁) (E.symm z₂) := by
      funext v
      apply OscillatorState.ext <;> rfl
    change
      E (symmetric_network_generator network κ
          (E.symm (z₁ + z₂))) =
        E (symmetric_network_generator network κ
          (E.symm z₁)) +
        E (symmetric_network_generator network κ
          (E.symm z₂))
    rw [hback,
      symmetric_network_generator_add,
      oscillator_configuration_coordinate_equiv_add]

  map_smul' a z := by
    let E := oscillator_configuration_coordinate_equiv V
    have hback :
        E.symm (a • z) =
          oscillator_configuration_scale a
            (E.symm z) := by
      funext v
      apply OscillatorState.ext <;> rfl
    change
      E (symmetric_network_generator network κ
          (E.symm (a • z))) =
        a • E (symmetric_network_generator network κ
          (E.symm z))
    rw [hback,
      symmetric_network_generator_scale,
      oscillator_configuration_coordinate_equiv_scale]

end GeneratorCoordinates

end StandingWave
