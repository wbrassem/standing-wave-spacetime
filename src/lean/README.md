# StandingWave 0.4.0

[Release notes](CHANGELOG.md) · [Module dependencies](DEPENDENCIES.md) · [AI collaboration](../../AI_COLLABORATION.md)

StandingWave studies continuous evolution on finite networks. The first
model puts two real fields at each vertex. The second moves one field to
the edges. This change determines which wave equation the vertices obey.

For a localized pulse, three questions lead to different calculations.

- [How fast do long waves travel?](#waves-on-a-ring) Compare the slopes of the dispersion curves.
- [When does a neighbor first respond?](#local-coupling-and-immediate-response) Test whether its field stays zero for a positive time.
- [When does the whole pulse arrive?](#complete-state-transfer) Compare every vertex and edge with the target state.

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

## Waves on a ring

On a [periodic chain](StandingWave/Wave/PeriodicChain.lean) with $N \ge 3$,
each vertex has two distinct neighbors. A [Fourier mode](StandingWave/Wave/FourierModes.lean)
with angle $\theta=2\pi k/N$ has Laplacian eigenvalue $2-2\cos\theta$.
The uniform mode forces $κ=-1/2$ if the oscillator is to match wave
acceleration for every field. At this tuning the two frequencies satisfy

$$
\omega_{\rm osc}(\theta)=1-\cos\theta
=\tfrac12\omega_{\rm wave}(\theta)^2,
\qquad
\omega_{\rm wave}(\theta)=2|\sin(\theta/2)|.
$$

The difference matters most at long wavelengths. Extend the frequency
formulas to real angles and approach zero from the positive side.

| Model | Leading frequency | Phase velocity $\omega/\theta$ tends to | Group velocity $d\omega/d\theta$ tends to |
| --- | --- | --- | --- |
| Tuned oscillator | $\theta^2/2$ | 0 | 0 |
| Graph wave with unit coefficient | $\theta$ | 1 | 1 |

The [dispersion](StandingWave/Wave/Dispersion.lean) and
[velocity](StandingWave/Wave/Velocities.lean) proofs use normalized units.
A fixed ring has only finitely many angles. The limits describe the extended
curves. The tuned group velocity $\sin\theta$ has sharp absolute bound 1,
attained at $\pi/2$ on the curve. For the wave, the limiting slopes are
$-1$ from the left and $1$ from the right.

## A wave generator on vertices and edges

Let $q$ be a vertex field and $p$ a field on ordered pairs. Define
$Gq(v,w)=q(w)-q(v)$ on adjacent pairs and zero elsewhere. Count both
orientations with weight $1/2$ in the edge inner product. With this
convention the adjoint satisfies $G^{\ast}G=L$, so the first-order laws give

$$
q'=-G^{\ast}p,\qquad p'=Gq,\qquad q''=-G^{\ast}Gq=-Lq.
$$

Every initial pair determines a [unique trajectory for all real times](StandingWave/Wave/VertexEdgeEvolution.lean).
The [skew-adjoint generator](StandingWave/Wave/VertexEdge.lean) preserves
both the sum of the vertex field and the squared magnitude

$$
\sum_v q_v,\qquad M(q,p)=\sum_v q_v^2+\tfrac12\sum_{v,w}p_{vw}^2.
$$

Individual vertices can change while their sum stays fixed. In particular,
the initial vertex velocities must sum to zero. A solution of the scalar
wave equation with a nonzero total initial velocity cannot arise this way.

## Local coupling and immediate response

Start with a unit pulse at one vertex, zero elsewhere and zero edge field.
At a distinct neighbor the value and velocity both start at zero, but the
initial acceleration is one. The neighbor's value is positive for every
sufficiently small positive time.

Assign the edge length $\ell>0$. For **any** proposed speed $c>0$ and
deadline $T>0$, [response_before_cone](StandingWave/Wave/ImmediateResponse.lean)
gives a positive response at some $0<t<T$ with $ct<\ell$. A strict speed
limit would require the response to remain exactly zero until $\ell/c$.
A bound on group velocity alone cannot supply that guarantee.

This obstruction concerns the stated continuous graph wave dynamics.
It leaves open other evolution laws and the question of when a response
would be detectable.

## Complete state transfer

Keep the unit pulse and zero edge data. The target has the unit pulse at
the opposite endpoint and every edge entry zero. In these examples $κ>0$
rescales **both** evolution equations through $s=κt$. The coupling in
$H=I+κA$ above plays a different role.

- **[One edge](StandingWave/Examples/TwoVertexTransfer.lean).** The first
  complete transfer occurs at $t_{\ast}=\pi/(\sqrt{2}\,κ)$. For edge length
  $\ell$, the ratio $\ell/t_{\ast}=\sqrt{2}\,κ\ell/\pi$ measures the speed
  of complete transfer. The neighbor already responds before $t_{\ast}$.
- **[Three vertices in a path](StandingWave/Examples/ThreeVertexTransfer.lean).**
  The far endpoint has value
  $q_2(t)=1/3-\cos(s)/2+\cos(\sqrt{3}s)/6$.
  Reaching one requires $s$ to be an odd multiple of $\pi$ and
  $\sqrt{3}s$ an even multiple of $\pi$. Irrationality rules this out.

How close can the three-vertex system get? Conservation reduces the squared
distance from the target pulse $e_2$ to a single measurement,

$$
E(t)=M(q(t)-e_2,p(t))=2(1-q_2(t)).
$$

The [approximation proof](StandingWave/Examples/ThreeVertexApproximation.lean)
constructs sample times starting at $κt=\pi,15\pi,209\pi,\ldots$.
Along this sequence $E$ tends to zero. For every $\varepsilon>0$ there
is a positive time with $0<E(t)<\varepsilon$. The proof gives no earliest
arrival time for a given tolerance and makes no claim of convergence as
$t$ tends to infinity over all times.

## Build and check

Install [elan](https://github.com/leanprover/elan), Git and Python 3.9 or later.
The scripts use the Python standard library. Lean and mathlib are pinned to
v4.37.1. In a fresh checkout, run `lake exe cache get` from `src/lean`
to fetch available mathlib artifacts. For routine checks, run this command
from the same directory.

```sh
python scripts/check_project.py
```

The runner reports elapsed time for each stage and the total run. It stops
at the first failed stage. Run any command below separately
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
wave agreement, immediate response and endpoint transfer.

```lean
import StandingWave

#check StandingWave.midpointSubdivision_solution_tendsto
#check StandingWave.networkWaveAgreement_iff
#check StandingWave.FourVertexCycle.no_wave_agreement
#check StandingWave.VertexEdge.response_before_cone
#check StandingWave.TwoVertexTransfer.first_transfer
#check StandingWave.ThreeVertexTransfer.no_complete_transfer
#check StandingWave.ThreeVertexTransfer.arbitrarily_close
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
| `StandingWave.Wave` | Wave agreement, periodic dispersion, vertex-edge evolution and immediate response |
| `StandingWave.Examples` | Two- and three-vertex transfer, interference and the four-cycle counterexample |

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
