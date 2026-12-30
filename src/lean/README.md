# StandingWave 0.3.0

[Release notes](CHANGELOG.md) · [Module dependencies](DEPENDENCIES.md)

StandingWave is a Lean 4 library for finite networks of coupled oscillators.
It studies how local interactions spread, which quantities evolution preserves,
and how real oscillator pairs correspond to complex fields.

Two questions give different answers for the same generator. Equal midpoint
steps converge to the continuous oscillator solution on every fixed finite
symmetric network. Exact agreement with the scalar graph wave equation
depends on the network, even when every vertex has the same number of neighbors.

## Continuous evolution and midpoint steps

Let $A$ sum a field over adjacent vertices, $H=I+κA$ for real coupling $κ$,
and $ψ=q+ip$. The real equations $q'=Hp$ and $p'=-Hq$ give $iψ'=Hψ$.
Each initial field has a unique solution for all real times. The total
squared magnitude $∑_v |ψ_v|^2$ is conserved.

Fix the graph, coupling, initial field and elapsed time $h$. After $N>0$
midpoint steps of size $h/N$, the amplitude error at a vertex is bounded by

$$
B_N(v)=\frac{|h|^3}{12N^2}\sum_j |ω_j|^3 |φ_j(v)|,
$$

where $φ_j$ includes the initial field's coefficient in mode $j$ and $ω_j$
is its frequency. The squared magnitude error is at most
$B_N(v)(2|ψ_v(h)|+B_N(v))$. At a vertex with $ψ_v(h)=0$, this gives
an upper bound of order $N^{-4}$. These estimates concern time refinement
on a fixed graph. They give no spatial continuum limit or physical time scale.

See [global existence and uniqueness](StandingWave/Complex/SchrodingerEvolution.lean)
and [finite errors and convergence](StandingWave/Cayley/NetworkSubdivision.lean).

## When is the equation a graph wave equation?

Each real coordinate field satisfies $u''+H^2u=0$. The first-order equations
also constrain the initial velocities. With $D$ the diagonal neighbor counts
and $L=D-A$, exact agreement of accelerations for **all** fields means
$H^2=bL$. A self-loop contributes once to each of $D$ and $A$.

The [criterion](StandingWave/Wave/WaveCriterion.lean) allows any real $b$.
Agreement holds exactly when both conditions hold.

1. Every vertex satisfies $1+κd_v=0$, where $d_v$ is its neighbor count.
2. The operators satisfy $κ^2L^2=bL$.

A single edge works with $κ=-1$ and $b=2$. The three-vertex path fails
the first condition. The [four-cycle](StandingWave/Examples/FourVertexCycle.lean)
shows why uniform degree alone is insufficient. Place unit displacement at
vertex 0 and zero elsewhere. At vertex 2 the Laplacian is zero, but two
length-two walks reach the source. The degree condition forces $κ=-1/2$,
so the oscillator acceleration is $-1/2$ where the wave acceleration is zero.

This counterexample concerns exact equality for this generator. Approximate
agreement on selected modes and other generators remain open to investigation.

## Build and check

Install [elan](https://github.com/leanprover/elan) and Git. From this directory
(`src/lean`), run the following commands. The project pins Lean and mathlib
to v4.35.0-rc4. The cache command downloads available mathlib build artifacts.

```sh
lake exe cache get
lake build
lake env lean Verification.lean
lake env lean AxiomAudit.lean
```

`Verification.lean` checks selected results through the public imports.
`AxiomAudit.lean` prints the axioms of selected declarations. Inspect the output
for dependencies beyond `propext`, `Classical.choice` and `Quot.sound`, especially
`sorryAx`. A successful exit alone does not check the list.

## Try a theorem

Save this example as a local Lean file in this directory and run
`lake env lean` with its filename. Inspect the hypotheses for convergence,
the general wave criterion and the periodic counterexample.

```lean
import StandingWave

#check StandingWave.midpointSubdivision_solution_tendsto
#check StandingWave.networkWaveAgreement_iff
#check StandingWave.FourVertexCycle.no_wave_agreement
```

For a narrower import, choose a module from the table. For example,
`lake build StandingWave.Cayley` builds the Cayley module and its dependencies.

| Import | Subject |
| --- | --- |
| `StandingWave.Core` | Oscillator states, rotations, coupling and configuration algebra |
| `StandingWave.Interaction` | Hop distance, local mixing and propagation along paths |
| `StandingWave.Generator` | Symmetric network generator, locality and magnitude estimates |
| `StandingWave.Cayley` | Midpoint updates, Cayley series and fixed-time subdivision bounds |
| `StandingWave.Complex` | Spectral decomposition, global Schrödinger solutions, conservation and interference |
| `StandingWave.Wave` | Second derivatives, graph Laplacian and exact wave agreement |
| `StandingWave.Examples` | Single edge, three-vertex chain and periodic four-cycle |

## Updating imports

The existing public import paths from 0.2.0 remain available. For direct access
to continuous mode sums and spectral trajectories, import
`StandingWave.Complex.SchrodingerEvolution`. The wave results are available
through `StandingWave.Wave`. The earlier `StandingWave.WavePropagation`
entry point covers local mixing histories and midpoint evolution.

### From 0.1.0

The top-level import remains `import StandingWave`. For direct imports,
update the following module paths.

| Previous module | Current module |
| --- | --- |
| `StandingWave.Oscillator` | `StandingWave.Core.Oscillator` |
| `StandingWave.Coupling` | `StandingWave.Core.Coupling` |
| `StandingWave.Locality` | `StandingWave.Core.Locality` |
| `StandingWave.CausalDistance` | `StandingWave.Interaction.CausalDistance` |

See the [dependency map](DEPENDENCIES.md) for individual modules.
After changing imports, regenerate and check the map with Python 3.9 or later.

```sh
python scripts/lean_dependencies.py
python scripts/lean_dependencies.py --check
```

## License and citation

The original code and documentation under `src/lean`, including the helper
scripts, are available under the [Apache License, Version 2.0](LICENSE).
Dependencies retain their own licenses. This grant covers only this subtree.

If you use StandingWave in research, please cite Wayne Brassem, *StandingWave*,
with the version or commit and a [repository link](https://github.com/wbrassem/standing-wave-spacetime).
Citation is appreciated and voluntary.
