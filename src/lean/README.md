# StandingWave 0.3.1

[Release notes](CHANGELOG.md) · [Module dependencies](DEPENDENCIES.md) · [AI collaboration](../../AI_COLLABORATION.md)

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

Install [elan](https://github.com/leanprover/elan), Git and Python 3.9 or later.
The scripts use the Python standard library. Lean and mathlib are pinned to
v4.35.0-rc4. In a fresh checkout, run `lake exe cache get` from `src/lean`
to fetch available mathlib artifacts. For routine checks, run this command
from the same directory.

```sh
python scripts/check_project.py
```

The runner stops at the first failed stage. Run any command below separately
to investigate. Build the library before running the last two commands.

| Stage | Command |
| --- | --- |
| Module approval and map freshness | `python scripts/lean_dependencies.py --check` |
| Import regression tests | `python scripts/test_lean_dependencies.py` |
| Auditor regression tests | `python scripts/test_axiom_audit.py` |
| Library build | `lake build` |
| Handwritten public interface examples | `lake env lean Verification.lean` |
| Axiom policy | `lake env lean scripts/DiscoverAxioms.lean` |

The regression scripts use temporary projects. Their deliberately invalid
cases must fail for the expected reason. A library build alone omits the
standalone checks. On Windows, if a fresh build struggles with memory,
try closing VS Code and setting `$env:LEAN_NUM_THREADS = "1"` in a fresh
PowerShell window before running the checks.

### What the audit covers

[DiscoverAxioms.lean](scripts/DiscoverAxioms.lean) checks each distinct Lean
name recorded in the imported StandingWave modules, including definitions
and generated theorems. It reports repeated compiled entries separately.
The distribution includes empty categories. A project axiom declaration
fails even if unused. Allowed transitive dependencies are `propext`,
`Classical.choice` and `Quot.sound`. An unfinished proof using `sorry`
introduces a forbidden dependency on `sorryAx`.

The auditor also checks that the names listed in [AxiomAudit.lean](AxiomAudit.lean)
remain present. New declarations are discovered automatically. Use
`python scripts/check_project.py --reference` to append the original
per-name reports. Keep [Verification.lean](Verification.lean) handwritten
so that examples express the intended behavior of the public interface.

### Experiments and module approval

For example, to try a local `StandingWave/Generator/Trial.lean`, leave it
out of the directory imports and run `lake build StandingWave.Generator.Trial`.
Experiments may import other experiments. Run
`python scripts/lean_dependencies.py --check-blessing` to list experiments
and check isolation independently of map freshness.

To admit the module, add `import StandingWave.Generator.Trial` to
`StandingWave/Generator.lean`. Admit each experimental prerequisite through
its own container too. Add relevant examples to `Verification.lean`,
[refresh the map](DEPENDENCIES.md#keeping-the-map-current) and run the full
checks. The map includes experimental sources even before approval.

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
