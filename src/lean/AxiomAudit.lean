/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Logical dependencies of selected StandingWave results

Run `lake env lean AxiomAudit.lean` separately from the regression examples.
Inspect the output for dependencies beyond propext, Classical.choice and
Quot.sound. The print commands report dependencies without enforcing a policy.
-/

/-! ## Rotations and magnitude -/

#print axioms StandingWave.oscillator_magnitude_sq_nonneg
#print axioms StandingWave.oscillator_magnitude_sq_eq_zero_iff
#print axioms StandingWave.oscillator_magnitude_sq_rotate
#print axioms StandingWave.apply_rotation_magnitude_sq
#print axioms StandingWave.rotate_sequence_magnitude_sq
#print axioms StandingWave.compose_rotation_assoc
#print axioms StandingWave.compose_rotation_comm
#print axioms StandingWave.rotation_to_so2_mul
#print axioms StandingWave.normalized_rotation_equiv_so2

/-! ## Histories and interactions -/

#print axioms StandingWave.execute_history_eq_of_equivalent
#print axioms StandingWave.history_equivalent_has_precedence_equiv
#print axioms StandingWave.mix_oscillators_conserves
#print axioms StandingWave.scale_half_exhibits_loss
#print axioms StandingWave.conservative_interactions_lt_nonincreasing

/-! ## Structural distance -/

#print axioms StandingWave.interaction_hop_distance_triangle
#print axioms StandingWave.execute_history_difference_bounded_by_length
#print axioms StandingWave.execute_history_single_source_no_influence_beyond_length
#print axioms StandingWave.execute_history_difference_support_subset_ball
#print axioms StandingWave.interaction_reachable_equivalence
#print axioms StandingWave.execute_history_no_cross_component_influence
#print axioms StandingWave.interaction_hop_distance_eq_zero_iff
#print axioms StandingWave.interaction_hop_distance_eq_top_iff
#print axioms StandingWave.apply_admissible_event_difference_within_one_hop

/-! ## Joint modes -/

#print axioms StandingWave.joint_mode_flip_sequence_odd_separable_iff
#print axioms StandingWave.joint_mode_mix_oscillators_det
#print axioms StandingWave.joint_mode_double_flip_separable_iff

/-! ## Mixing events and paths -/

#print axioms StandingWave.mixing_step_conserves
#print axioms StandingWave.mixing_step_zero_target
#print axioms StandingWave.mixing_step_target_general
#print axioms StandingWave.mixing_steps_two_hop_target
#print axioms StandingWave.mixing_steps_two_hop_nonzero_target
#print axioms StandingWave.mixing_path_history_length
#print axioms StandingWave.mixing_path_state_after_zero
#print axioms StandingWave.mixing_path_state_after_succ_later
#print axioms StandingWave.mixing_path_frontier_step
#print axioms StandingWave.mixing_path_frontier_gain
#print axioms StandingWave.mixing_path_gain_ne_zero
#print axioms StandingWave.mixing_path_frontier_difference_nonzero

/-! ## Generator and midpoint evolution -/

#print axioms StandingWave.symmetric_network_generator_skew_adjoint
#print axioms StandingWave.symmetric_network_midpoint_unique
#print axioms StandingWave.symmetric_network_midpoint_left_kernel_zero
#print axioms StandingWave.symmetric_network_midpoint_left_equiv
#print axioms StandingWave.symmetric_network_midpoint_update_conserves
#print axioms StandingWave.symmetric_network_midpoint_update_zero
#print axioms StandingWave.symmetric_network_midpoint_update_satisfies

/-! ## Locality and summation -/

#print axioms StandingWave.generatorIter_locality
#print axioms StandingWave.generatorIter_L1_le
#print axioms StandingWave.finiteGeneratorExpansion_zero_outside_reach
#print axioms StandingWave.symmetric_network_generator_hasSum

/-! ## Series and endpoint bounds -/

#print axioms StandingWave.finiteCayleyExpansion_tendsto
#print axioms StandingWave.infiniteCayleyExpansion_satisfies_midpoint
#print axioms StandingWave.midpoint_solution_eq_infiniteCayleyExpansion
#print axioms StandingWave.symmetric_network_midpoint_exponential_bound
#print axioms StandingWave.symmetric_network_midpoint_truncation_L1_le

/-! ## Exact three-vertex response -/

#print axioms StandingWave.exampleCayleyAtStep_nonlocal_response

/-! ## Complex fields and generator identities -/

#print axioms StandingWave.oscillator_complex_normSq
#print axioms StandingWave.oscillator_configuration_complex_normSq_sum
#print axioms StandingWave.symmetric_network_generator_complex
#print axioms StandingWave.complex_network_adjacency_self_adjoint
#print axioms StandingWave.complex_network_coupling_self_adjoint
#print axioms StandingWave.complex_network_generator_skew_adjoint

/-! ## Continuous evolution and conservation -/

#print axioms StandingWave.network_generator_evolution_iff_schrodinger
#print axioms StandingWave.network_schrodinger_inner_conserved
#print axioms StandingWave.network_schrodinger_normSq_conserved
#print axioms StandingWave.network_generator_evolution_magnitude_sq_conserved
#print axioms StandingWave.network_schrodinger_eigenmode
#print axioms StandingWave.network_schrodinger_adjacency_kernel_mode

/-! ## Superposition and phase -/

#print axioms StandingWave.network_schrodinger_at.add
#print axioms StandingWave.network_superposition_normSq_off_cancelled_vertex
#print axioms StandingWave.complex_interference_phase_weighted
#print axioms StandingWave.complex_interference_half_angle
#print axioms StandingWave.oscillator_interference_phase

/-! ## Three-vertex interference -/

#print axioms StandingWave.ChainInterference.signal_solves
#print axioms StandingWave.ChainInterference.initial_sources
#print axioms StandingWave.ChainInterference.combined_solves
#print axioms StandingWave.ChainInterference.persistent_node
#print axioms StandingWave.ChainInterference.nontrivial_cancellation

/-! ## Coupling independence on the chain -/

#print axioms StandingWave.exampleChain_antisymmetric_kernel
#print axioms StandingWave.exampleChain_coupling_independent_mode

/-! ## Scalar Cayley phase -/

#print axioms StandingWave.cayleyPhase_normSq
#print axioms StandingWave.cayleyPhase_preserves_normSq
#print axioms StandingWave.cayleyPhase_frequency_midpoint_iff
#print axioms StandingWave.cayleyPhase_eq_exp
#print axioms StandingWave.cayleyPhaseAngle_div_tendsto
#print axioms StandingWave.cayleyEvolution_hasDerivAt_zero

/-! ## Network midpoint modes -/

#print axioms StandingWave.complex_network_cayley_eigenmode
#print axioms StandingWave.complex_network_midpoint_add
#print axioms StandingWave.complex_network_cayley_two_modes

/-! ## Two-vertex comparison -/

#print axioms StandingWave.TwoVertexComparison.trajectory_zero
#print axioms StandingWave.TwoVertexComparison.trajectory_solves
#print axioms StandingWave.TwoVertexComparison.endpoint_solves
#print axioms StandingWave.TwoVertexComparison.endpoint_eq_trajectory_arctan
#print axioms StandingWave.TwoVertexComparison.trajectory_source_normSq
#print axioms StandingWave.TwoVertexComparison.trajectory_target_normSq
#print axioms StandingWave.TwoVertexComparison.endpoint_source_normSq
#print axioms StandingWave.TwoVertexComparison.endpoint_target_normSq
#print axioms StandingWave.TwoVertexComparison.both_totals_one
#print axioms StandingWave.TwoVertexComparison.target_strict_gap_at_pi

/-! ## Finite subdivision -/

#print axioms StandingWave.TwoVertexComparison.stepState_zero
#print axioms StandingWave.TwoVertexComparison.stepState_succ
#print axioms StandingWave.TwoVertexComparison.subdivided_target_normSq
#print axioms StandingWave.TwoVertexComparison.effectiveTime_error
#print axioms StandingWave.TwoVertexComparison.subdivided_target_error
#print axioms StandingWave.TwoVertexComparison.subdivided_target_within

/-! ## Real and complex midpoint correspondence -/

#print axioms StandingWave.oscillator_configuration_complex_midpoint
#print axioms StandingWave.complex_network_midpoint_iff_real
#print axioms StandingWave.complex_network_midpoint_iff_update
#print axioms StandingWave.complex_network_midpoint_existsUnique
#print axioms StandingWave.complex_network_midpoint_conserves

/-! ## Three-frequency phase comparison -/

#print axioms StandingWave.cayleyPhase_double_eq_sq_iff
#print axioms StandingWave.ChainInterference.phaseDefect_scale
#print axioms StandingWave.ChainInterference.signal_phaseDefect
#print axioms StandingWave.ChainInterference.midpoint_phaseDefect
#print axioms StandingWave.ChainInterference.midpoint_phaseDefect_eq_zero_iff
#print axioms StandingWave.ChainInterference.midpoint_ne_scaled_signal

/-! ## Three-vertex squared magnitudes -/

#print axioms StandingWave.ChainInterference.signal_intensityDiscriminant
#print axioms StandingWave.ChainInterference.midpoint_intensities
#print axioms StandingWave.ChainInterference.midpoint_intensityDiscriminant
#print axioms StandingWave.ChainInterference.midpoint_intensityDiscriminant_neg
#print axioms StandingWave.ChainInterference.midpoint_intensities_ne_signal

/-! ## Peak and positive tail of the intensity discrepancy -/

#print axioms StandingWave.ChainInterference.intensityGap_zero
#print axioms StandingWave.ChainInterference.intensityGap_abs
#print axioms StandingWave.ChainInterference.intensityGap_increasing
#print axioms StandingWave.ChainInterference.intensityGap_decreasing
#print axioms StandingWave.ChainInterference.intensityGap_lt_peak
#print axioms StandingWave.ChainInterference.intensityGap_le_inv_sq
#print axioms StandingWave.ChainInterference.intensityGap_tendsto_atTop

/-! ## Large-step field and intensities -/

#print axioms StandingWave.cayleyPhase_tendsto_atTop
#print axioms StandingWave.ChainInterference.limitingField_apply
#print axioms StandingWave.ChainInterference.midpoint_tendsto_limitingField
#print axioms StandingWave.ChainInterference.signal_half_pi_apply
#print axioms StandingWave.ChainInterference.limitingField_normSq_eq_signal
#print axioms StandingWave.ChainInterference.midpoint_normSq_tendsto_half_pi
#print axioms StandingWave.ChainInterference.limitingField_phaseDefect
#print axioms StandingWave.ChainInterference.midpoint_phaseDefect_tendsto_one
#print axioms StandingWave.ChainInterference.limitingField_ne_scaled_signal

/-! ## Relative phase revealed by conservative mixing -/

#print axioms StandingWave.ChainInterference.readoutEvent_conserves
#print axioms StandingWave.ChainInterference.centreReadout_eq
#print axioms StandingWave.ChainInterference.centreReadout_half_pi
#print axioms StandingWave.ChainInterference.centreReadout_limit
#print axioms StandingWave.ChainInterference.centreReadout_contrast
#print axioms StandingWave.ChainInterference.balancedReadout_values
#print axioms StandingWave.ChainInterference.balancedReadout_distinguishes
#print axioms StandingWave.ChainInterference.balancedReadout_optimal
#print axioms StandingWave.ChainInterference.balancedReadout_tendsto

/-! ## Subdivision of a network eigenmode -/

#print axioms StandingWave.arctan_lag_le
#print axioms StandingWave.abs_arctan_lag_le
#print axioms StandingWave.cayley_subdivision_angle_error
#print axioms StandingWave.cayley_subdivision_multiplier_error
#print axioms StandingWave.midpoint_iterate_eigenmode
#print axioms StandingWave.midpointSubdivision_eigenmode_error

/-! ## Subdivision of finite superpositions -/

#print axioms StandingWave.modeTrajectory_zero
#print axioms StandingWave.modeTrajectory_solves
#print axioms StandingWave.complex_network_midpoint_update_add
#print axioms StandingWave.midpointSubdivision_sum
#print axioms StandingWave.midpointSubdivision_modes_error
#print axioms StandingWave.midpointSubdivision_modes_tendsto

/-! ## Spectral decomposition and arbitrary finite network fields -/

#print axioms StandingWave.networkCouplingOperator_symmetric
#print axioms StandingWave.networkEigenbasis_apply
#print axioms StandingWave.networkMode_sum
#print axioms StandingWave.networkMode_eigen
#print axioms StandingWave.networkSpectralTrajectory_zero
#print axioms StandingWave.networkSpectralTrajectory_solves
#print axioms StandingWave.midpointSubdivision_network_error
#print axioms StandingWave.midpointSubdivision_network_tendsto

/-! ## Global solutions and convergence to any solution with matching data -/

#print axioms StandingWave.network_schrodinger_at.sub
#print axioms StandingWave.network_schrodinger_distance_sq_conserved
#print axioms StandingWave.network_schrodinger_unique
#print axioms StandingWave.network_schrodinger_eq_spectral
#print axioms StandingWave.network_schrodinger_existsUnique
#print axioms StandingWave.network_generator_evolution_existsUnique
#print axioms StandingWave.midpointSubdivision_solution_error
#print axioms StandingWave.midpointSubdivision_solution_tendsto
#print axioms StandingWave.complex_intensity_error_le
#print axioms StandingWave.midpointSubdivision_solution_intensity_error

/-! ## Second-order network equations -/

#print axioms StandingWave.realNetworkCoupling_neg
#print axioms StandingWave.networkNeighborSum_hasDerivAt
#print axioms StandingWave.realNetworkCoupling_hasDerivAt
#print axioms StandingWave.network_generator_evolution_at.coupled
#print axioms StandingWave.network_generator_second_derivatives
#print axioms StandingWave.network_second_order_at.equation
#print axioms StandingWave.network_generator_second_order
#print axioms StandingWave.networkTwoStepSum_return
#print axioms StandingWave.networkNeighborSum_realNetworkCoupling
#print axioms StandingWave.realNetworkCoupling_sq_apply
#print axioms StandingWave.network_second_order_at.expanded

/-! ## Graph Laplacian and irregular degree correction -/

#print axioms StandingWave.networkLaplacian_eq_sum
#print axioms StandingWave.networkLaplacian_const
#print axioms StandingWave.networkDegreeCorrection_zero
#print axioms StandingWave.networkTwoStepSum_laplacian
#print axioms StandingWave.realNetworkCoupling_sq_laplacian
#print axioms StandingWave.network_second_order_at.laplacian
#print axioms StandingWave.network_second_order_at.laplacian_regular

/-! ## Exact agreement with the scalar graph wave operator -/

#print axioms StandingWave.realNetworkCoupling_sum
#print axioms StandingWave.realNetworkCoupling_sq_sum_one
#print axioms StandingWave.networkWaveAgreement.tuning
#print axioms StandingWave.networkWaveAgreement.equal_degree
#print axioms StandingWave.realNetworkCoupling_sq_tuned
#print axioms StandingWave.networkWaveAgreement_iff
#print axioms StandingWave.network_second_order_at.wave

/-! ## Two-step obstruction on a regular periodic network -/

#print axioms StandingWave.networkWaveAgreement.twoStep_zero
#print axioms StandingWave.FourVertexCycle.degree_two
#print axioms StandingWave.FourVertexCycle.opposite_sums
#print axioms StandingWave.FourVertexCycle.opposite_operators
#print axioms StandingWave.FourVertexCycle.no_wave_agreement
