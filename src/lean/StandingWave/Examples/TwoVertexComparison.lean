/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Cayley.CayleyEigenmode
import StandingWave.Complex.ComplexInterference
import StandingWave.Complex.SchrodingerEigenmode

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Two modes on a single edge

At unit coupling the symmetric mode has frequency two and the
antisymmetric mode has frequency zero. Both evolution laws start
from unit amplitude at vertex zero. Only the symmetric mode changes
phase, so its phase relative to the stationary mode controls the
amplitude measured at vertex one.
-/

namespace StandingWave.TwoVertexComparison

/-- A single undirected edge with no self-adjacency. -/
def network : OscillatorNetwork (Fin 2) where
  adjacent u v := u ≠ v
  symmetric := by
    intro u v h
    exact Ne.symm h

/-- Unit amplitude at the source, zero at the target. -/
noncomputable def initial (v : Fin 2) : ℂ :=
  if v = 0 then 1 else 0

/-- Equal contributions at both vertices. -/
noncomputable def symmetricMode (_v : Fin 2) : ℂ := 1 / 2

/-- Equal and opposite contributions at the two vertices. -/
noncomputable def antisymmetricMode (v : Fin 2) : ℂ :=
  if v = 0 then 1 / 2 else -(1 / 2)

/-- At unit coupling the field operator is the sum of the two amplitudes
at either vertex. -/
theorem coupling_apply (φ : Fin 2 → ℂ) (v : Fin 2) :
    complex_network_coupling network 1 φ v = φ 0 + φ 1 := by
  fin_cases v <;> norm_num [complex_network_coupling,
    complex_network_adjacency, network, Fin.sum_univ_succ, add_comm]

/-- The symmetric mode has frequency two. -/
theorem symmetric_eigen (v : Fin 2) :
    complex_network_coupling network 1 symmetricMode v =
      (2 : ℂ) * symmetricMode v := by
  rw [coupling_apply]
  norm_num [symmetricMode]

/-- The antisymmetric mode is in the kernel of the coupled operator. -/
theorem antisymmetric_eigen (v : Fin 2) :
    complex_network_coupling network 1 antisymmetricMode v =
      (0 : ℂ) * antisymmetricMode v := by
  rw [coupling_apply]
  norm_num [antisymmetricMode]

/-- The modes reinforce at the source and cancel at the target initially. -/
theorem initial_eq_modes :
    initial = fun v => symmetricMode v + antisymmetricMode v := by
  funext v
  fin_cases v <;> norm_num [initial, symmetricMode, antisymmetricMode]

/-- Multiply just the symmetric mode by c. -/
noncomputable def field (c : ℂ) (v : Fin 2) : ℂ :=
  c * symmetricMode v + antisymmetricMode v

/-- With no relative phase shift the initial configuration is recovered. -/
theorem field_one : field 1 = initial := by
  rw [initial_eq_modes]
  funext v
  simp [field]

/-- The target amplitude measures the departure of c from one. -/
theorem field_target (c : ℂ) : field c 1 = (c - 1) / 2 := by
  norm_num [field, symmetricMode, antisymmetricMode]
  ring

/-- The source amplitude is the complementary sum. -/
theorem field_source (c : ℂ) : field c 0 = (c + 1) / 2 := by
  norm_num [field, symmetricMode, antisymmetricMode]
  ring

/-- Continuous evolution of the two modes. -/
noncomputable def trajectory (t : ℝ) : Fin 2 → ℂ :=
  field (Complex.exp ((t : ℂ) * (-Complex.I * 2)))

theorem trajectory_zero : trajectory 0 = initial := by
  simp [trajectory, field_one]

/-- The continuous trajectory satisfies the network equation at every time. -/
theorem trajectory_solves (t : ℝ) :
    network_schrodinger_at network 1 trajectory t := by
  have hs := network_schrodinger_eigenmode network 1 2 symmetricMode symmetric_eigen t
  have ha := network_schrodinger_eigenmode network 1 0 antisymmetricMode antisymmetric_eigen t
  simpa only [trajectory, field, mul_zero, Complex.exp_zero, one_mul] using! hs.add ha

/-- A single midpoint step from the same localized state. -/
noncomputable def endpoint (h : ℝ) : Fin 2 → ℂ :=
  field (cayleyPhase h)

theorem endpoint_zero : endpoint 0 = initial := by
  have hc : cayleyPhase 0 = 1 := by simp [cayleyPhase]
  rw [endpoint, hc, field_one]

/-- The two-mode Cayley theorem gives the midpoint equation for every step size. -/
theorem endpoint_solves (h : ℝ) :
    complex_network_midpoint network 1 h initial (endpoint h) := by
  have hs : ∀ v, complex_network_coupling network 1 symmetricMode v =
      ((2 : ℝ) : ℂ) * symmetricMode v := by
    simpa using symmetric_eigen
  have ha : ∀ v, complex_network_coupling network 1 antisymmetricMode v =
      ((0 : ℝ) : ℂ) * antisymmetricMode v := by
    simpa using antisymmetric_eigen
  have hc : cayleyPhase 0 = 1 := by simp [cayleyPhase]
  have hh : h * 2 / 2 = h := by ring
  rw [initial_eq_modes]
  simpa only [endpoint, field, hh, mul_zero, zero_div, hc, one_mul] using!
    complex_network_cayley_two_modes network 1 h 2 0
      symmetricMode antisymmetricMode hs ha

end StandingWave.TwoVertexComparison
