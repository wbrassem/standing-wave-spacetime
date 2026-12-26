/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave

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
