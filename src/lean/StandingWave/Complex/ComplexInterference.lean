/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Complex.ComplexConservation

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Local interference and global conservation

For two solutions with disjoint support at a reference time, their sum
retains the sum of the two initial squared magnitudes. If the fields cancel
at one vertex later, the other vertices account for that entire total.
The cancellation result is conditional on the two amplitudes at the target.
-/

namespace StandingWave

open scoped ComplexConjugate

/-- The cross term measures the change relative to adding the two
squared magnitudes separately. -/
theorem complex_interference_identity (z w : ℂ) :
    Complex.normSq (z + w) =
      Complex.normSq z + Complex.normSq w + 2 * (conj z * w).re := by
  simp only [Complex.normSq_apply, Complex.add_re, Complex.add_im,
    Complex.mul_re, Complex.conj_re, Complex.conj_im]
  ring

/-- A quarter turn gives zero cross term for two equal-length contributions. -/
theorem complex_interference_quarter_turn (z : ℂ) :
    Complex.normSq (z + Complex.I * z) = 2 * Complex.normSq z := by
  simp only [Complex.normSq_apply, Complex.add_re, Complex.add_im,
    Complex.mul_re, Complex.mul_im, Complex.I_re, Complex.I_im]
  ring

/-- Equal and opposite contributions cancel completely. -/
theorem complex_interference_opposite (z : ℂ) :
    Complex.normSq (z + (-z)) = 0 := by
  simp

variable {V : Type*} [Fintype V]

/-- Two fields satisfying the same network equation at t can be added. -/
theorem network_schrodinger_at.add
    {network : OscillatorNetwork V} {κ : ℝ} {φ ψ : ℝ → V → ℂ} {t : ℝ}
    (hφ : network_schrodinger_at network κ φ t)
    (hψ : network_schrodinger_at network κ ψ t) :
    network_schrodinger_at network κ (fun r v => φ r v + ψ r v) t := by
  intro v
  obtain ⟨a, ha, ea⟩ := hφ v
  obtain ⟨b, hb, eb⟩ := hψ v
  refine ⟨a + b, ha.add hb, ?_⟩
  rw [mul_add, ea, eb]
  simpa only [one_mul] using!
    (complex_network_coupling_linear_combination network κ 1 1 (φ t) (ψ t) v).symm

/-- The combined field conserves its total squared magnitude even
when the two fields overlap at the reference time. -/
theorem network_superposition_normSq_conserved
    (network : OscillatorNetwork V) (κ : ℝ) (φ ψ : ℝ → V → ℂ)
    (hφ : ∀ r, network_schrodinger_at network κ φ r)
    (hψ : ∀ r, network_schrodinger_at network κ ψ r) (s t : ℝ) :
    (∑ v : V, Complex.normSq (φ t v + ψ t v)) =
      ∑ v : V, Complex.normSq (φ s v + ψ s v) := by
  exact network_schrodinger_normSq_conserved network κ
    (fun r v => φ r v + ψ r v) (fun r => (hφ r).add (hψ r)) s t

/-- Disjoint support at s makes the two reference totals additive.
No disjointness is required at t. -/
theorem network_superposition_normSq_of_disjoint
    (network : OscillatorNetwork V) (κ : ℝ) (φ ψ : ℝ → V → ℂ)
    (hφ : ∀ r, network_schrodinger_at network κ φ r)
    (hψ : ∀ r, network_schrodinger_at network κ ψ r) (s t : ℝ)
    (hsep : ∀ v, φ s v = 0 ∨ ψ s v = 0) :
    (∑ v : V, Complex.normSq (φ t v + ψ t v)) =
      (∑ v : V, Complex.normSq (φ s v)) + ∑ v : V, Complex.normSq (ψ s v) := by
  rw [network_superposition_normSq_conserved network κ φ ψ hφ hψ s t,
    ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro v _
  rcases hsep v with h | h <;> simp [h]

/-- If the fields cancel at the target, the rest of the network
accounts for the full combined reference total. The hypothesis also
covers the case in which both amplitudes at the target vanish. -/
theorem network_superposition_normSq_off_cancelled_vertex
    [DecidableEq V]
    (network : OscillatorNetwork V) (κ : ℝ) (φ ψ : ℝ → V → ℂ)
    (hφ : ∀ r, network_schrodinger_at network κ φ r)
    (hψ : ∀ r, network_schrodinger_at network κ ψ r) (s t : ℝ)
    (hsep : ∀ v, φ s v = 0 ∨ ψ s v = 0)
    (target : V) (hcancel : ψ t target = -φ t target) :
    (∑ v ∈ Finset.univ.erase target, Complex.normSq (φ t v + ψ t v)) =
      (∑ v : V, Complex.normSq (φ s v)) + ∑ v : V, Complex.normSq (ψ s v) := by
  have h := Finset.sum_erase_add (Finset.univ : Finset V)
    (fun v => Complex.normSq (φ t v + ψ t v)) (Finset.mem_univ target)
  rw [hcancel, complex_interference_opposite, add_zero] at h
  exact h.trans (network_superposition_normSq_of_disjoint network κ φ ψ hφ hψ s t hsep)

end StandingWave
