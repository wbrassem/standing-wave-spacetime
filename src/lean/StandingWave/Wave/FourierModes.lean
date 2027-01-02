/-
Copyright (c) 2027 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Wave.PeriodicChain
import StandingWave.Complex.SchrodingerEigenmode

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Fourier modes of a periodic chain

The angle measures spatial phase advance per edge. Periodicity quantizes it.
The adjacency eigenvalue depends only on the chain. The signed temporal
frequency below is specific to the coupling operator 1 + κ A.
-/

namespace StandingWave.PeriodicChain

variable {N : ℕ}

/-- Spatial phase advance in radians per forward step. -/
noncomputable def modeAngle (k : Fin N) : ℝ :=
  2 * Real.pi * k.val / N

/-- Complex phase factor for one forward step. -/
noncomputable def phaseStep (k : Fin N) : ℂ :=
  Complex.exp ((modeAngle k : ℂ) * Complex.I)

/-- The kth spatial mode, with amplitude one at the origin. -/
noncomputable def fourierMode (k v : Fin N) : ℂ :=
  phaseStep k ^ v.val

/-- After one circuit the accumulated phase is an integer number of turns. -/
theorem phaseStep_period (k : Fin N) : phaseStep k ^ N = 1 := by
  have hn : (N : ℝ) ≠ 0 := by
    exact_mod_cast Nat.ne_of_gt (lt_of_le_of_lt (Nat.zero_le k.val) k.isLt)
  have ha : (N : ℝ) * modeAngle k = k.val * (2 * Real.pi) := by
    unfold modeAngle
    rw [mul_comm (N : ℝ), div_mul_cancel₀ _ hn, mul_comm]
  have hc := congrArg Complex.ofReal ha
  push_cast at hc
  unfold phaseStep
  rw [← Complex.exp_natCast_mul, ← mul_assoc, hc, mul_assoc,
    Complex.exp_natCast_mul, Complex.exp_two_pi_mul_I, one_pow]

/-- No spatial mode vanishes at any vertex. -/
theorem fourierMode_ne_zero (k v : Fin N) : fourierMode k v ≠ 0 :=
  pow_ne_zero _ (Complex.exp_ne_zero _)

/-- The same phase law holds on the edge that crosses the origin. -/
theorem fourierMode_forward (k v : Fin N) :
    fourierMode k (forward v) = phaseStep k * fourierMode k v := by
  unfold fourierMode
  rw [forward_val, ← pow_succ']
  split
  · rfl
  · rw [show v.val + 1 = N by omega, phaseStep_period, pow_zero]

/-- The backward shift contributes the reciprocal phase. -/
theorem fourierMode_backward (k v : Fin N) :
    fourierMode k (backward v) = (phaseStep k)⁻¹ * fourierMode k v := by
  have h := fourierMode_forward k (backward v)
  rw [(forward_eq_iff (backward v) v).mpr rfl] at h
  have hn : phaseStep k ≠ 0 := Complex.exp_ne_zero _
  rw [h, ← mul_assoc, inv_mul_cancel₀ hn, one_mul]

/-- A complex field contributes once from each distinct neighbor. -/
theorem complex_neighbor_sum (hN : 3 ≤ N) (f : Fin N → ℂ) (v : Fin N) :
    complex_network_adjacency (network N) f v = f (forward v) + f (backward v) := by
  classical
  unfold complex_network_adjacency
  rw [← Finset.sum_filter, neighbors]
  simp [directions_ne hN v]

/-- Opposite shifts cancel the imaginary part of the phase factor. -/
theorem phaseStep_add_inv (k : Fin N) :
    phaseStep k + (phaseStep k)⁻¹ = 2 * (Real.cos (modeAngle k) : ℂ) := by
  rw [phaseStep, ← Complex.exp_neg, Complex.ofReal_cos, Complex.cos, neg_mul]
  ring

/-- Adjacency eigenvalue determined solely by the periodic geometry. -/
theorem fourierMode_adjacency (hN : 3 ≤ N) (k v : Fin N) :
    complex_network_adjacency (network N) (fourierMode k) v =
      2 * (Real.cos (modeAngle k) : ℂ) * fourierMode k v := by
  rw [complex_neighbor_sum hN, fourierMode_forward, fourierMode_backward,
    ← add_mul, phaseStep_add_inv]

/-- Signed frequency for the continuous generator with coupling 1 + κ A. -/
noncomputable def modeFrequency (κ : ℝ) (k : Fin N) : ℝ :=
  1 + 2 * κ * Real.cos (modeAngle k)

/-- Exact coupling eigenvalue for every allowed spatial frequency. -/
theorem fourierMode_coupling (hN : 3 ≤ N) (κ : ℝ) (k v : Fin N) :
    complex_network_coupling (network N) κ (fourierMode k) v =
      (modeFrequency κ k : ℂ) * fourierMode k v := by
  rw [complex_network_coupling, fourierMode_adjacency hN, modeFrequency]
  push_cast
  ring

/-- The spatial mode evolves with temporal phase exp(−i ω t). -/
theorem fourierMode_schrodinger (hN : 3 ≤ N) (κ : ℝ) (k : Fin N) (t : ℝ) :
    network_schrodinger_at (network N) κ
      (fun s v => Complex.exp ((s : ℂ) * (-Complex.I * (modeFrequency κ k : ℂ))) *
        fourierMode k v) t :=
  network_schrodinger_eigenmode (network N) κ (modeFrequency κ k : ℂ)
    (fourierMode k) (fourierMode_coupling hN κ k) t

end StandingWave.PeriodicChain
