/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Examples.ThreeVertexInterference
import StandingWave.Examples.TwoVertexSubdivision

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Complex evolution on finite oscillator networks

This entry point collects the complex representation, Schrödinger
correspondence, conservation laws, eigenmodes and finite examples.

The three-vertex chain exhibits a persistent interference node.
The two-vertex comparison gives exact continuous and midpoint solutions
and a finite subdivision error bound for the target squared magnitude.

For general results without either example, import SchrodingerEigenmode,
PhaseInterference or CayleyEigenmode directly as needed.
-/
