/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Complex.NetworkSpectrum
import StandingWave.Cayley.SuperpositionSubdivision

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Subdivision for arbitrary finite network data

Use the spectral decomposition to remove the supplied-mode hypothesis.
The interval and network remain fixed while the number of steps increases.
-/

namespace StandingWave

open Filter Topology

variable {V : Type*} [Fintype V]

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

/-- The finite error bound holds against any solution with the same initial field. -/
theorem midpointSubdivision_solution_error (network : OscillatorNetwork V)
    (κ h : ℝ) (x : V → ℂ) (ψ : ℝ → V → ℂ) (h0 : ψ 0 = x)
    (hs : ∀ t, network_schrodinger_at network κ ψ t)
    (N : ℕ) (hN : 0 < N) (v : V) :
    ‖midpointSubdivision network κ h N x v - ψ h v‖ ≤
      |h| ^ 3 / (12 * (N : ℝ) ^ 2) *
        modeCubicWeight Finset.univ (networkFrequency network κ) (networkMode network κ x) v := by
  rw [network_schrodinger_eq_spectral network κ x ψ h0 hs]
  exact midpointSubdivision_network_error network κ h x N hN v

/-- Explicit vertex intensity error for a positive number of equal steps. -/
theorem midpointSubdivision_solution_intensity_error (network : OscillatorNetwork V)
    (κ h : ℝ) (x : V → ℂ) (ψ : ℝ → V → ℂ) (h0 : ψ 0 = x)
    (hs : ∀ t, network_schrodinger_at network κ ψ t)
    (N : ℕ) (hN : 0 < N) (v : V) :
    let B := |h| ^ 3 / (12 * (N : ℝ) ^ 2) *
      modeCubicWeight Finset.univ (networkFrequency network κ) (networkMode network κ x) v
    |‖midpointSubdivision network κ h N x v‖ ^ 2 - ‖ψ h v‖ ^ 2| ≤ B * (2 * ‖ψ h v‖ + B) :=
  complex_intensity_error_le _ _ _
    (midpointSubdivision_solution_error network κ h x ψ h0 hs N hN v)

/-- At fixed total time, subdivision converges to the field specified by
the differential equation and initial data alone. -/
theorem midpointSubdivision_solution_tendsto (network : OscillatorNetwork V)
    (κ h : ℝ) (x : V → ℂ) (ψ : ℝ → V → ℂ) (h0 : ψ 0 = x)
    (hs : ∀ t, network_schrodinger_at network κ ψ t) :
    Tendsto (fun N => midpointSubdivision network κ h N x) atTop (𝓝 (ψ h)) := by
  rw [network_schrodinger_eq_spectral network κ x ψ h0 hs]
  exact midpointSubdivision_network_tendsto network κ h x

end StandingWave
