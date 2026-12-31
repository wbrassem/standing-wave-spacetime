/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave.Interaction.CausalDistance
import StandingWave.Interaction.MixingPaths
import StandingWave.Cayley.MidpointEvolution

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# Wave propagation in discrete oscillator networks

This entry point collects two descriptions of evolution on a symmetric
oscillator network. Both use the configuration operations defined in
`StandingWave.Core.ConfigurationAlgebra`.

## Ordered local interactions

`StandingWave.Interaction.LocalMixing` defines conservative mixing across one edge.
`StandingWave.Interaction.MixingPaths` composes these events along a simple path.
The state after each prefix is explicit. If two inputs agree at every
path vertex after the source, their difference at the frontier equals
the source difference multiplied by the gain of that prefix.

## Simultaneous network evolution

`StandingWave.Generator.NetworkGenerator` defines a real linear generator G and
proves its skew-adjoint identity. For every real step parameter h,
`StandingWave.Cayley.MidpointEvolution` constructs the unique endpoint Y solving
`Y - X = h G ((X + Y) / 2)` and proves conservation of the total squared
oscillator magnitude.

The midpoint equation leaves intermediate states unspecified. Whether a
sequence of local interactions can reproduce its endpoint is a separate
question.

## Structural distance

`StandingWave.Interaction.CausalDistance` supplies the graph distance and reachability
results for local event histories. Neither an event count nor the midpoint
parameter is assigned a physical duration here.
-/
