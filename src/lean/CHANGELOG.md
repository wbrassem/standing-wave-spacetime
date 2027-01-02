# StandingWave release notes

## 0.4.0 — Discrete Spatial Networks and Continuous Wave Evolution

A field on the edges lets the vertex field obey the graph wave equation
exactly. The resulting evolution separates three questions about propagation.

- **How fast do long waves travel?** On a periodic chain, Fourier modes
  give different dispersion curves for the tuned oscillator and the graph
  wave. As the spatial angle approaches zero from above, phase and group
  velocities tend to zero for the oscillator and one for the graph wave
  in normalized units.
- **When does a neighbor respond?** Starting from a unit vertex pulse
  with zero edge field, every distinct neighbor responds at arbitrarily
  small positive times. This rules out a strict finite propagation speed
  across a positive-length edge for these dynamics. Whether other
  evolution laws can enforce a finite speed remains open here.
- **When does the whole state arrive?** On a single edge, the first
  complete transfer takes a positive time determined by the common rate.
  On a three-vertex path, the two frequencies have an irrational ratio.
  The full state approaches the reflected pulse along an explicit sequence
  of times but never reaches it.

The [vertex-edge evolution](README.md#a-wave-generator-on-vertices-and-edges)
has a unique global solution for every initial state on a finite network.
It preserves the sum of the vertex field and the quadratic magnitude of
the combined vertex and edge fields.

Lean and mathlib move from v4.35.0-rc4 to v4.37.1. The
[project checks](README.md#build-and-check) now report elapsed time for
each stage and the full run.

## 0.3.1 — Project checks and axiom auditing

- Run `python scripts/check_project.py` for the six checks described in the
  [build guide](README.md#build-and-check). The runner stops on the first failure.
- Check explicit module approval against the full import graph. Dependency
  diagrams now follow directories and use stable identifiers.
- Audit each distinct imported project name in Lean and report exact axiom
  combinations. Reject direct project axioms and unapproved dependencies.
- Exercise import rules and the auditor with isolated regression tests.

The mathematical library and public imports are unchanged from 0.3.0.

## 0.3.0 — Spectral Evolution and Graph Wave Correspondence

### Continuous solutions and discrete updates

- Every initial field on a finite symmetric oscillator network determines a
  unique global solution, in both real and complex coordinates. The squared
  distance between two solutions is conserved.
- For a fixed network, initial field and elapsed time, splitting the interval
  into N equal midpoint steps bounds the amplitude error at each vertex by
  a constant times 1/N². The bound depends on the frequencies and mode
  amplitudes. Where the continuous field vanishes, the corresponding
  squared magnitude error is bounded by a constant times 1/N⁴.
- The three-vertex examples show how matching limiting vertex intensities
  can conceal relative phase differences. A conservative mixing operation
  makes the difference visible in an intensity measurement.

### Exact graph wave agreement

Both real coordinates satisfy a second-order equation with spatial operator
H², where H = I + κA. The original first-order equations also constrain the
initial velocities. The new `StandingWave.Wave` modules characterize when
H² equals a scalar multiple of the graph Laplacian on every field.

| Network | Result |
| --- | --- |
| Single edge | At κ = −1, H² equals twice the Laplacian. |
| Three-vertex path | Unequal degrees exclude exact agreement for every coupling. |
| Four-vertex cycle | Even with uniform degree and periodic adjacency, exact agreement fails. |

The [four-cycle proof](StandingWave/Examples/FourVertexCycle.lean) tests a
unit displacement at one vertex. At the coupling required by the degree
condition, the opposite vertex has acceleration −1/2 under the oscillator
equation and zero under the graph wave equation. This result concerns the
specified generator and exact agreement on all fields. It leaves open
approximation on selected modes and other choices of generator.

### Using the library

The root import remains `import StandingWave`. For focused development use
`StandingWave.Complex.SchrodingerEvolution` for continuous solutions,
`StandingWave.Cayley.NetworkSubdivision` for convergence or
`StandingWave.Wave.WaveCriterion` for the wave criterion.

Lean and mathlib remain pinned to v4.35.0-rc4. See the
[build and verification instructions](README.md#build-and-check).
