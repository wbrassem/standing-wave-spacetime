/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Cayley.CayleyAnalysis
import StandingWave.Examples.ThreeVertexExample

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Analysis of oscillator network evolution

This entry point collects results on generator locality, convergence of
the Cayley series and the spatial reach of an exact midpoint update.

## Generator powers and finite expansions

In `StandingWave.Generator.GeneratorAnalysis`, each application of the generator
extends the radius of dependence by at most one edge. A polynomial of
degree at most N therefore cannot carry a single-source excitation beyond
N edges, regardless of its coefficients.

## Exact midpoint bounds

Let Δ be the maximum neighbor count and r = |h| (1 + |κ| Δ) / 2.
For r < 1, `StandingWave.Cayley.CayleyExpansion` establishes absolute convergence
of the coordinate series. `StandingWave.Cayley.CayleyAnalysis` identifies the
sum with the unique midpoint endpoint Y for input X.

* `StandingWave.symmetric_network_midpoint_exponential_bound` bounds the
  target magnitude |q| + |p| by 2 ‖X‖₁ rᵈ / (1 - r) when X is supported
  at one source and no path of fewer than d edges reaches it from the
  target, with d positive.
* `StandingWave.symmetric_network_midpoint_truncation_L1_le` bounds the
  global L1 error after retaining powers zero through N by
  2 ‖X‖₁ r^(N + 1) / (1 - r) for arbitrary X.

## Exact example

`StandingWave.Examples.ThreeVertexExample` checks the midpoint equation directly
on a three-vertex chain with unit coupling. A unit q excitation at one
end produces a nonzero p component at the other end for every nonzero
step parameter. This includes arbitrarily small steps satisfying r < 1.

The spatial estimate thus allows a response beyond one edge. The update
specifies the endpoint and leaves the intermediate trajectory open.
-/
