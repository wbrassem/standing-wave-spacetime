/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Complex.NetworkSpectrum
import StandingWave.Cayley.SuperpositionSubdivision

/-!
# Subdivision for arbitrary finite network data

Use the spectral decomposition to remove the supplied-mode hypothesis.
The interval and network remain fixed while the number of steps increases.
-/

namespace StandingWave

open Filter Topology

variable {V : Type*} [Fintype V]

/-- Continuous evolution obtained by rotating every weighted eigenmode. -/
noncomputable def networkSpectralTrajectory (network : OscillatorNetwork V)
    (κ : ℝ) (x : V → ℂ) : ℝ → V → ℂ :=
  modeTrajectory Finset.univ (networkFrequency network κ) (networkMode network κ x)

/-- At time zero the spectral trajectory recovers its prescribed initial field. -/
theorem networkSpectralTrajectory_zero (network : OscillatorNetwork V)
    (κ : ℝ) (x : V → ℂ) : networkSpectralTrajectory network κ x 0 = x := by
  rw [networkSpectralTrajectory, modeTrajectory_zero, networkMode_sum]

/-- Existence of a trajectory satisfying the network equation at every real time. -/
theorem networkSpectralTrajectory_solves (network : OscillatorNetwork V)
    (κ : ℝ) (x : V → ℂ) (t : ℝ) :
    network_schrodinger_at network κ (networkSpectralTrajectory network κ x) t :=
  modeTrajectory_solves network κ Finset.univ (networkFrequency network κ)
    (networkMode network κ x) (fun j _ => networkMode_eigen network κ x j) t

/-- Finite subdivision error at a vertex for arbitrary initial data.
The frequency weight is fixed independently of the subdivision count. -/
theorem midpointSubdivision_network_error (network : OscillatorNetwork V)
    (κ h : ℝ) (x : V → ℂ) (N : ℕ) (hN : 0 < N) (v : V) :
    ‖midpointSubdivision network κ h N x v - networkSpectralTrajectory network κ x h v‖ ≤
      |h| ^ 3 / (12 * (N : ℝ) ^ 2) *
        modeCubicWeight Finset.univ (networkFrequency network κ) (networkMode network κ x) v := by
  have he := midpointSubdivision_modes_error network κ h Finset.univ
    (networkFrequency network κ) (networkMode network κ x)
    (fun j _ => networkMode_eigen network κ x j) N hN v
  rw [networkMode_sum] at he
  exact he

/-- For every initial field, equal midpoint subdivisions converge to the
continuous spectral solution over any fixed real interval. -/
theorem midpointSubdivision_network_tendsto (network : OscillatorNetwork V)
    (κ h : ℝ) (x : V → ℂ) :
    Tendsto (fun N => midpointSubdivision network κ h N x) atTop
      (𝓝 (networkSpectralTrajectory network κ x h)) := by
  have ht := midpointSubdivision_modes_tendsto network κ h Finset.univ
    (networkFrequency network κ) (networkMode network κ x)
    (fun j _ => networkMode_eigen network κ x j)
  rw [networkMode_sum] at ht
  exact ht

end StandingWave
