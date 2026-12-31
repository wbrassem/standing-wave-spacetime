/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Complex.ComplexGenerator

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Continuous generator evolution and the network Schrödinger equation

The independent parameter t is real. The vertices form a finite network.
For a proposed trajectory X, encode each state as Φ(q,p) = q + i p.
Then X satisfies the real generator equations exactly when Φ(X) satisfies
i φ′ = (1 + κ A) φ, with A the adjacency operator.

The statements compare differential equations on given trajectories.
They leave existence, physical units and comparison with finite midpoint
updates to separate investigations.
-/

namespace StandingWave

/-- A complex curve has the encoded derivative precisely when its two
real coordinates have the corresponding real derivatives. -/
theorem oscillator_complex_hasDerivAt_iff
    (x : ℝ → OscillatorState) (u : OscillatorState) (t : ℝ) :
    HasDerivAt (fun s => oscillator_complex_equiv (x s))
        (oscillator_complex_equiv u) t ↔
      HasDerivAt (fun s => (x s).q) u.q t ∧
      HasDerivAt (fun s => (x s).p) u.p t := by
  constructor
  · intro h
    constructor
    · exact Complex.reCLM.hasFDerivAt.comp_hasDerivAt t h
    · exact Complex.imCLM.hasFDerivAt.comp_hasDerivAt t h
  · rintro ⟨hq, hp⟩
    simpa only [oscillator_complex_eq] using!
      hq.ofReal_comp.add (hp.ofReal_comp.mul_const Complex.I)

variable {V : Type*} [Fintype V]

/-- At t, both coordinate derivatives at each vertex equal the corresponding
components of the original simultaneous generator. -/
def network_generator_evolution_at
    (network : OscillatorNetwork V) (κ : ℝ)
    (X : ℝ → OscillatorConfiguration V) (t : ℝ) : Prop :=
  ∀ v : V,
    HasDerivAt (fun s => (X s v).q)
      (symmetric_network_generator network κ (X t) v).q t ∧
    HasDerivAt (fun s => (X s v).p)
      (symmetric_network_generator network κ (X t) v).p t

/-- At every vertex the complex derivative exists at t and multiplication
of that derivative by i gives the coupled field at t. -/
def network_schrodinger_at
    (network : OscillatorNetwork V) (κ : ℝ)
    (φ : ℝ → V → ℂ) (t : ℝ) : Prop :=
  ∀ v : V, ∃ z : ℂ,
    HasDerivAt (fun s => φ s v) z t ∧
    Complex.I * z = complex_network_coupling network κ (φ t) v

/-- The real generator equations and the network Schrödinger equation
are equivalent at any given parameter value under the encoding Φ. -/
theorem network_generator_evolution_iff_schrodinger_at
    (network : OscillatorNetwork V) (κ : ℝ)
    (X : ℝ → OscillatorConfiguration V) (t : ℝ) :
    network_generator_evolution_at network κ X t ↔
      network_schrodinger_at network κ
        (fun s => oscillator_configuration_complex_equiv V (X s)) t := by
  constructor
  · intro h v
    refine ⟨oscillator_configuration_complex_equiv V
      (symmetric_network_generator network κ (X t)) v, ?_, ?_⟩
    · exact (oscillator_complex_hasDerivAt_iff (fun s => X s v)
        (symmetric_network_generator network κ (X t) v) t).mpr (h v)
    · exact I_mul_symmetric_network_generator_complex network κ (X t) v
  · intro h v
    obtain ⟨z, hz, heq⟩ := h v
    have hvalue : z = oscillator_configuration_complex_equiv V
        (symmetric_network_generator network κ (X t)) v := by
      apply mul_left_cancel₀ Complex.I_ne_zero
      exact heq.trans
        (I_mul_symmetric_network_generator_complex network κ (X t) v).symm
    rw [hvalue] at hz
    exact (oscillator_complex_hasDerivAt_iff (fun s => X s v)
      (symmetric_network_generator network κ (X t) v) t).mp hz

/-- The same correspondence holds along the entire real parameter axis. -/
theorem network_generator_evolution_iff_schrodinger
    (network : OscillatorNetwork V) (κ : ℝ)
    (X : ℝ → OscillatorConfiguration V) :
    (∀ t : ℝ, network_generator_evolution_at network κ X t) ↔
      (∀ t : ℝ, network_schrodinger_at network κ
        (fun s => oscillator_configuration_complex_equiv V (X s)) t) := by
  exact forall_congr' (network_generator_evolution_iff_schrodinger_at network κ X)

end StandingWave
