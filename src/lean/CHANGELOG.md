# StandingWave release notes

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
