# StandingWave · Lean module dependencies

Use [StandingWave.lean](StandingWave.lean) for the public library. For a focused development, start with the smallest module that supplies the declarations you need. This map tracks source imports. See [the axiom audit](README.md#what-the-audit-covers) for logical dependencies.

## Directory imports

Each directory has a sibling entry point. For example, `import StandingWave.Complex` loads all the complex-field modules. A narrower import such as `import StandingWave.Complex.SchrodingerEigenmode` loads that module and its prerequisites. Declaration names retain their existing namespaces.

| Entry point | Contents |
|---|---|
| [Core](StandingWave/Core.lean) | Oscillators, coupling, locality, configuration algebra and joint modes |
| [Interaction](StandingWave/Interaction.lean) | Structural distance, local mixing and ordered paths |
| [Generator](StandingWave/Generator.lean) | Simultaneous generators, iterates and locality estimates |
| [Cayley](StandingWave/Cayley.lean) | Midpoint updates, convergence, phase and eigenmode results |
| [Complex](StandingWave/Complex.lean) | Complex representation, adjoints, continuous evolution and interference |
| [Wave](StandingWave/Wave.lean) | Second-order equations, graph Laplacian, wave agreement, periodic chains, Fourier modes, dispersion, velocities and vertex–edge dynamics |
| [Examples](StandingWave/Examples.lean) | Single edge, three-vertex chain and four-cycle |

The root and the three subject imports below remain available. For older direct imports, insert the directory name before the filename. The source links below show the new paths.

## Where to start

| Question | Entry point or focused module |
|---|---|
| How do local events and mixing histories propagate? | `WavePropagation` |
| How do generator powers, Cayley series and midpoint bounds fit together? | `EvolutionAnalysis` |
| Where are the complex evolution examples collected? | `ComplexEvolution` |
| How can I work with continuous modes without importing a particular network example? | `Complex.SchrodingerEigenmode` |
| Where is the scalar midpoint phase compared with continuous rotation? | `Cayley.CayleyPhase` |
| Where is the two-vertex tolerance bound checked? | `Examples.TwoVertexSubdivision` |
| How are existence and uniqueness proved? | `Complex.SchrodingerEvolution` |
| How does subdivision converge for arbitrary initial data? | `Cayley.NetworkSubdivision` |
| How does the real generator determine acceleration? | `Wave.SecondOrder` |
| Where do unequal neighbor counts enter the equation? | `Wave.GraphLaplacian` |
| When does the spatial operator equal a multiple of the Laplacian? | `Wave.WaveCriterion` |
| Why can a regular periodic network fail the criterion? | `Examples.FourVertexCycle` |
| How do neighbors wrap around a finite ring? | [Wave.PeriodicChain](StandingWave/Wave/PeriodicChain.lean) |
| Which Fourier modes diagonalize adjacency and how do they evolve? | [Wave.FourierModes](StandingWave/Wave/FourierModes.lean) |
| Why do the tuned oscillator and graph wave have different long-wavelength limits? | [Wave.Dispersion](StandingWave/Wave/Dispersion.lean) |
| How do phase and group velocities behave near zero spatial angle? | [Wave.Velocities](StandingWave/Wave/Velocities.lean) |
| Which first-order vertex and edge laws recover the graph wave acceleration? | [Wave.VertexEdge](StandingWave/Wave/VertexEdge.lean) |
| Does every initial vertex-edge state determine a unique global trajectory? | [Wave.VertexEdgeEvolution](StandingWave/Wave/VertexEdgeEvolution.lean) |
| Can a neighbor respond before any proposed travel time? | [Wave.ImmediateResponse](StandingWave/Wave/ImmediateResponse.lean) |
| When does a two-vertex pulse first transfer completely? | [Examples.TwoVertexTransfer](StandingWave/Examples/TwoVertexTransfer.lean) |
| Can a pulse transfer perfectly across the three-vertex path? | [Examples.ThreeVertexTransfer](StandingWave/Examples/ThreeVertexTransfer.lean) |
| Can the entire three-vertex state approach the reflected pulse arbitrarily closely? | [Examples.ThreeVertexApproximation](StandingWave/Examples/ThreeVertexApproximation.lean) |

The map counts modules under `StandingWave/` separately from the root.
The axiom audit includes the root in its module total. The standalone
files are top-level Lean files outside the library. The map excludes tools
under `scripts/`, including `DiscoverAxioms.lean`.

## Keeping the map current

The [flat layout at 8f69f9a](https://github.com/wbrassem/standing-wave-spacetime/tree/8f69f9aae4bf0c87cc3533ee26b52910b441b29f/src/lean) is the reference point before the directory migration. Git history preserves earlier maps. Refresh this document in the same commit as a structural change. Proof edits that leave imports unchanged require no refresh.

From `src/lean`, use Python 3.9 or later with the standard library.

```powershell
python .\scripts\lean_dependencies.py
python .\scripts\lean_dependencies.py --check
lake build
```

The first command rewrites only the generated section. Maintain the directory table and question guide above by hand. The second checks it without writing. The script scans top-level Lean files and the entire `StandingWave/` subtree, using one module per import line. It checks local cycles, unresolved `StandingWave.*` imports and accidental imports of standalone files by library modules. Lean remains the authority on elaboration and external imports.

Diagrams group modules by directory. A module keeps its diagram identifier
as long as its full name stays the same. Review the hand-written entry points
above when moving modules.

## Approval rules

Start at `StandingWave.lean` and follow explicit imports of immediate children.
A directory container such as `StandingWave/Generator.lean` can approve
`StandingWave.Generator.Trial`. Importing that module from a sibling,
a convenience entry point or the root directly cannot bypass the container.

The checker separately follows every local import from the root. If it reaches
an unapproved module, both map generation and checking fail with an import
path. Unreachable experiments still appear in the map and must satisfy the
source graph checks. Run `python scripts/lean_dependencies.py --check-blessing`
to inspect membership without reading or updating the map.

<!-- Generated by scripts/lean_dependencies.py -->

## Current import map

**61 library modules** under `StandingWave/`, one root and 3 standalone files. The graph contains 143 direct local imports.

The root reaches every library module.

Read **A → B** as **A imports B**. Each diagram shows the outgoing imports of one group. A dependency can reappear in another diagram. Dotted borders mark dependencies whose own imports appear elsewhere. External imports appear only in the table.

### Library entry point and standalone checks

```mermaid
flowchart TD
    m_AxiomAudit["AxiomAudit"]
    m_Scratch["Scratch"]
    m_StandingWave["StandingWave"]
    m_StandingWave_2e_Cayley["Cayley"]
    style m_StandingWave_2e_Cayley stroke-dasharray: 4 3
    m_StandingWave_2e_Complex["Complex"]
    style m_StandingWave_2e_Complex stroke-dasharray: 4 3
    m_StandingWave_2e_ComplexEvolution["ComplexEvolution"]
    style m_StandingWave_2e_ComplexEvolution stroke-dasharray: 4 3
    m_StandingWave_2e_Core["Core"]
    style m_StandingWave_2e_Core stroke-dasharray: 4 3
    m_StandingWave_2e_EvolutionAnalysis["EvolutionAnalysis"]
    style m_StandingWave_2e_EvolutionAnalysis stroke-dasharray: 4 3
    m_StandingWave_2e_Examples["Examples"]
    style m_StandingWave_2e_Examples stroke-dasharray: 4 3
    m_StandingWave_2e_Generator["Generator"]
    style m_StandingWave_2e_Generator stroke-dasharray: 4 3
    m_StandingWave_2e_Interaction["Interaction"]
    style m_StandingWave_2e_Interaction stroke-dasharray: 4 3
    m_StandingWave_2e_Wave["Wave"]
    style m_StandingWave_2e_Wave stroke-dasharray: 4 3
    m_StandingWave_2e_WavePropagation["WavePropagation"]
    style m_StandingWave_2e_WavePropagation stroke-dasharray: 4 3
    m_Verification["Verification"]
    m_AxiomAudit --> m_StandingWave
    m_Scratch --> m_StandingWave
    m_StandingWave --> m_StandingWave_2e_Cayley
    m_StandingWave --> m_StandingWave_2e_Complex
    m_StandingWave --> m_StandingWave_2e_ComplexEvolution
    m_StandingWave --> m_StandingWave_2e_Core
    m_StandingWave --> m_StandingWave_2e_EvolutionAnalysis
    m_StandingWave --> m_StandingWave_2e_Examples
    m_StandingWave --> m_StandingWave_2e_Generator
    m_StandingWave --> m_StandingWave_2e_Interaction
    m_StandingWave --> m_StandingWave_2e_Wave
    m_StandingWave --> m_StandingWave_2e_WavePropagation
    m_Verification --> m_StandingWave
```

### Directory and subject entry points

```mermaid
flowchart TD
    m_StandingWave_2e_Cayley["Cayley"]
    m_StandingWave_2e_Cayley_2e_CayleyAnalysis["Cayley.CayleyAnalysis"]
    style m_StandingWave_2e_Cayley_2e_CayleyAnalysis stroke-dasharray: 4 3
    m_StandingWave_2e_Cayley_2e_CayleyEigenmode["Cayley.CayleyEigenmode"]
    style m_StandingWave_2e_Cayley_2e_CayleyEigenmode stroke-dasharray: 4 3
    m_StandingWave_2e_Cayley_2e_CayleyExpansion["Cayley.CayleyExpansion"]
    style m_StandingWave_2e_Cayley_2e_CayleyExpansion stroke-dasharray: 4 3
    m_StandingWave_2e_Cayley_2e_CayleyPhase["Cayley.CayleyPhase"]
    style m_StandingWave_2e_Cayley_2e_CayleyPhase stroke-dasharray: 4 3
    m_StandingWave_2e_Cayley_2e_EigenmodeSubdivision["Cayley.EigenmodeSubdivision"]
    style m_StandingWave_2e_Cayley_2e_EigenmodeSubdivision stroke-dasharray: 4 3
    m_StandingWave_2e_Cayley_2e_MidpointCorrespondence["Cayley.MidpointCorrespondence"]
    style m_StandingWave_2e_Cayley_2e_MidpointCorrespondence stroke-dasharray: 4 3
    m_StandingWave_2e_Cayley_2e_MidpointEvolution["Cayley.MidpointEvolution"]
    style m_StandingWave_2e_Cayley_2e_MidpointEvolution stroke-dasharray: 4 3
    m_StandingWave_2e_Cayley_2e_NetworkSubdivision["Cayley.NetworkSubdivision"]
    style m_StandingWave_2e_Cayley_2e_NetworkSubdivision stroke-dasharray: 4 3
    m_StandingWave_2e_Cayley_2e_SuperpositionSubdivision["Cayley.SuperpositionSubdivision"]
    style m_StandingWave_2e_Cayley_2e_SuperpositionSubdivision stroke-dasharray: 4 3
    m_StandingWave_2e_Complex["Complex"]
    m_StandingWave_2e_Complex_2e_ComplexAdjoint["Complex.ComplexAdjoint"]
    style m_StandingWave_2e_Complex_2e_ComplexAdjoint stroke-dasharray: 4 3
    m_StandingWave_2e_Complex_2e_ComplexConservation["Complex.ComplexConservation"]
    style m_StandingWave_2e_Complex_2e_ComplexConservation stroke-dasharray: 4 3
    m_StandingWave_2e_Complex_2e_ComplexGenerator["Complex.ComplexGenerator"]
    style m_StandingWave_2e_Complex_2e_ComplexGenerator stroke-dasharray: 4 3
    m_StandingWave_2e_Complex_2e_ComplexInterference["Complex.ComplexInterference"]
    style m_StandingWave_2e_Complex_2e_ComplexInterference stroke-dasharray: 4 3
    m_StandingWave_2e_Complex_2e_ComplexRepresentation["Complex.ComplexRepresentation"]
    style m_StandingWave_2e_Complex_2e_ComplexRepresentation stroke-dasharray: 4 3
    m_StandingWave_2e_Complex_2e_NetworkSpectrum["Complex.NetworkSpectrum"]
    style m_StandingWave_2e_Complex_2e_NetworkSpectrum stroke-dasharray: 4 3
    m_StandingWave_2e_Complex_2e_PhaseInterference["Complex.PhaseInterference"]
    style m_StandingWave_2e_Complex_2e_PhaseInterference stroke-dasharray: 4 3
    m_StandingWave_2e_Complex_2e_SchrodingerCorrespondence["Complex.SchrodingerCorrespondence"]
    style m_StandingWave_2e_Complex_2e_SchrodingerCorrespondence stroke-dasharray: 4 3
    m_StandingWave_2e_Complex_2e_SchrodingerEigenmode["Complex.SchrodingerEigenmode"]
    style m_StandingWave_2e_Complex_2e_SchrodingerEigenmode stroke-dasharray: 4 3
    m_StandingWave_2e_Complex_2e_SchrodingerEvolution["Complex.SchrodingerEvolution"]
    style m_StandingWave_2e_Complex_2e_SchrodingerEvolution stroke-dasharray: 4 3
    m_StandingWave_2e_ComplexEvolution["ComplexEvolution"]
    m_StandingWave_2e_Core["Core"]
    m_StandingWave_2e_Core_2e_ConfigurationAlgebra["Core.ConfigurationAlgebra"]
    style m_StandingWave_2e_Core_2e_ConfigurationAlgebra stroke-dasharray: 4 3
    m_StandingWave_2e_Core_2e_Coupling["Core.Coupling"]
    style m_StandingWave_2e_Core_2e_Coupling stroke-dasharray: 4 3
    m_StandingWave_2e_Core_2e_JointModes["Core.JointModes"]
    style m_StandingWave_2e_Core_2e_JointModes stroke-dasharray: 4 3
    m_StandingWave_2e_Core_2e_Locality["Core.Locality"]
    style m_StandingWave_2e_Core_2e_Locality stroke-dasharray: 4 3
    m_StandingWave_2e_Core_2e_Oscillator["Core.Oscillator"]
    style m_StandingWave_2e_Core_2e_Oscillator stroke-dasharray: 4 3
    m_StandingWave_2e_EvolutionAnalysis["EvolutionAnalysis"]
    m_StandingWave_2e_Examples["Examples"]
    m_StandingWave_2e_Examples_2e_FourVertexCycle["Examples.FourVertexCycle"]
    style m_StandingWave_2e_Examples_2e_FourVertexCycle stroke-dasharray: 4 3
    m_StandingWave_2e_Examples_2e_ThreeVertexApproximation["Examples.ThreeVertexApproximation"]
    style m_StandingWave_2e_Examples_2e_ThreeVertexApproximation stroke-dasharray: 4 3
    m_StandingWave_2e_Examples_2e_ThreeVertexComparison["Examples.ThreeVertexComparison"]
    style m_StandingWave_2e_Examples_2e_ThreeVertexComparison stroke-dasharray: 4 3
    m_StandingWave_2e_Examples_2e_ThreeVertexDiscriminant["Examples.ThreeVertexDiscriminant"]
    style m_StandingWave_2e_Examples_2e_ThreeVertexDiscriminant stroke-dasharray: 4 3
    m_StandingWave_2e_Examples_2e_ThreeVertexExample["Examples.ThreeVertexExample"]
    style m_StandingWave_2e_Examples_2e_ThreeVertexExample stroke-dasharray: 4 3
    m_StandingWave_2e_Examples_2e_ThreeVertexInterference["Examples.ThreeVertexInterference"]
    style m_StandingWave_2e_Examples_2e_ThreeVertexInterference stroke-dasharray: 4 3
    m_StandingWave_2e_Examples_2e_ThreeVertexReadout["Examples.ThreeVertexReadout"]
    style m_StandingWave_2e_Examples_2e_ThreeVertexReadout stroke-dasharray: 4 3
    m_StandingWave_2e_Examples_2e_ThreeVertexTransfer["Examples.ThreeVertexTransfer"]
    style m_StandingWave_2e_Examples_2e_ThreeVertexTransfer stroke-dasharray: 4 3
    m_StandingWave_2e_Examples_2e_TwoVertexComparison["Examples.TwoVertexComparison"]
    style m_StandingWave_2e_Examples_2e_TwoVertexComparison stroke-dasharray: 4 3
    m_StandingWave_2e_Examples_2e_TwoVertexMagnitudes["Examples.TwoVertexMagnitudes"]
    style m_StandingWave_2e_Examples_2e_TwoVertexMagnitudes stroke-dasharray: 4 3
    m_StandingWave_2e_Examples_2e_TwoVertexSubdivision["Examples.TwoVertexSubdivision"]
    style m_StandingWave_2e_Examples_2e_TwoVertexSubdivision stroke-dasharray: 4 3
    m_StandingWave_2e_Examples_2e_TwoVertexTransfer["Examples.TwoVertexTransfer"]
    style m_StandingWave_2e_Examples_2e_TwoVertexTransfer stroke-dasharray: 4 3
    m_StandingWave_2e_Generator["Generator"]
    m_StandingWave_2e_Generator_2e_GeneratorAnalysis["Generator.GeneratorAnalysis"]
    style m_StandingWave_2e_Generator_2e_GeneratorAnalysis stroke-dasharray: 4 3
    m_StandingWave_2e_Generator_2e_NetworkGenerator["Generator.NetworkGenerator"]
    style m_StandingWave_2e_Generator_2e_NetworkGenerator stroke-dasharray: 4 3
    m_StandingWave_2e_Interaction["Interaction"]
    m_StandingWave_2e_Interaction_2e_CausalDistance["Interaction.CausalDistance"]
    style m_StandingWave_2e_Interaction_2e_CausalDistance stroke-dasharray: 4 3
    m_StandingWave_2e_Interaction_2e_LocalMixing["Interaction.LocalMixing"]
    style m_StandingWave_2e_Interaction_2e_LocalMixing stroke-dasharray: 4 3
    m_StandingWave_2e_Interaction_2e_MixingPaths["Interaction.MixingPaths"]
    style m_StandingWave_2e_Interaction_2e_MixingPaths stroke-dasharray: 4 3
    m_StandingWave_2e_Wave["Wave"]
    m_StandingWave_2e_Wave_2e_Dispersion["Wave.Dispersion"]
    style m_StandingWave_2e_Wave_2e_Dispersion stroke-dasharray: 4 3
    m_StandingWave_2e_Wave_2e_FourierModes["Wave.FourierModes"]
    style m_StandingWave_2e_Wave_2e_FourierModes stroke-dasharray: 4 3
    m_StandingWave_2e_Wave_2e_GraphLaplacian["Wave.GraphLaplacian"]
    style m_StandingWave_2e_Wave_2e_GraphLaplacian stroke-dasharray: 4 3
    m_StandingWave_2e_Wave_2e_ImmediateResponse["Wave.ImmediateResponse"]
    style m_StandingWave_2e_Wave_2e_ImmediateResponse stroke-dasharray: 4 3
    m_StandingWave_2e_Wave_2e_PeriodicChain["Wave.PeriodicChain"]
    style m_StandingWave_2e_Wave_2e_PeriodicChain stroke-dasharray: 4 3
    m_StandingWave_2e_Wave_2e_SecondOrder["Wave.SecondOrder"]
    style m_StandingWave_2e_Wave_2e_SecondOrder stroke-dasharray: 4 3
    m_StandingWave_2e_Wave_2e_Velocities["Wave.Velocities"]
    style m_StandingWave_2e_Wave_2e_Velocities stroke-dasharray: 4 3
    m_StandingWave_2e_Wave_2e_VertexEdge["Wave.VertexEdge"]
    style m_StandingWave_2e_Wave_2e_VertexEdge stroke-dasharray: 4 3
    m_StandingWave_2e_Wave_2e_VertexEdgeEvolution["Wave.VertexEdgeEvolution"]
    style m_StandingWave_2e_Wave_2e_VertexEdgeEvolution stroke-dasharray: 4 3
    m_StandingWave_2e_Wave_2e_WaveCriterion["Wave.WaveCriterion"]
    style m_StandingWave_2e_Wave_2e_WaveCriterion stroke-dasharray: 4 3
    m_StandingWave_2e_WavePropagation["WavePropagation"]
    m_StandingWave_2e_Cayley --> m_StandingWave_2e_Cayley_2e_CayleyAnalysis
    m_StandingWave_2e_Cayley --> m_StandingWave_2e_Cayley_2e_CayleyEigenmode
    m_StandingWave_2e_Cayley --> m_StandingWave_2e_Cayley_2e_CayleyExpansion
    m_StandingWave_2e_Cayley --> m_StandingWave_2e_Cayley_2e_CayleyPhase
    m_StandingWave_2e_Cayley --> m_StandingWave_2e_Cayley_2e_EigenmodeSubdivision
    m_StandingWave_2e_Cayley --> m_StandingWave_2e_Cayley_2e_MidpointCorrespondence
    m_StandingWave_2e_Cayley --> m_StandingWave_2e_Cayley_2e_MidpointEvolution
    m_StandingWave_2e_Cayley --> m_StandingWave_2e_Cayley_2e_NetworkSubdivision
    m_StandingWave_2e_Cayley --> m_StandingWave_2e_Cayley_2e_SuperpositionSubdivision
    m_StandingWave_2e_Complex --> m_StandingWave_2e_Complex_2e_ComplexAdjoint
    m_StandingWave_2e_Complex --> m_StandingWave_2e_Complex_2e_ComplexConservation
    m_StandingWave_2e_Complex --> m_StandingWave_2e_Complex_2e_ComplexGenerator
    m_StandingWave_2e_Complex --> m_StandingWave_2e_Complex_2e_ComplexInterference
    m_StandingWave_2e_Complex --> m_StandingWave_2e_Complex_2e_ComplexRepresentation
    m_StandingWave_2e_Complex --> m_StandingWave_2e_Complex_2e_NetworkSpectrum
    m_StandingWave_2e_Complex --> m_StandingWave_2e_Complex_2e_PhaseInterference
    m_StandingWave_2e_Complex --> m_StandingWave_2e_Complex_2e_SchrodingerCorrespondence
    m_StandingWave_2e_Complex --> m_StandingWave_2e_Complex_2e_SchrodingerEigenmode
    m_StandingWave_2e_Complex --> m_StandingWave_2e_Complex_2e_SchrodingerEvolution
    m_StandingWave_2e_ComplexEvolution --> m_StandingWave_2e_Examples_2e_ThreeVertexInterference
    m_StandingWave_2e_ComplexEvolution --> m_StandingWave_2e_Examples_2e_TwoVertexSubdivision
    m_StandingWave_2e_Core --> m_StandingWave_2e_Core_2e_ConfigurationAlgebra
    m_StandingWave_2e_Core --> m_StandingWave_2e_Core_2e_Coupling
    m_StandingWave_2e_Core --> m_StandingWave_2e_Core_2e_JointModes
    m_StandingWave_2e_Core --> m_StandingWave_2e_Core_2e_Locality
    m_StandingWave_2e_Core --> m_StandingWave_2e_Core_2e_Oscillator
    m_StandingWave_2e_EvolutionAnalysis --> m_StandingWave_2e_Cayley_2e_CayleyAnalysis
    m_StandingWave_2e_EvolutionAnalysis --> m_StandingWave_2e_Examples_2e_ThreeVertexExample
    m_StandingWave_2e_Examples --> m_StandingWave_2e_Examples_2e_FourVertexCycle
    m_StandingWave_2e_Examples --> m_StandingWave_2e_Examples_2e_ThreeVertexApproximation
    m_StandingWave_2e_Examples --> m_StandingWave_2e_Examples_2e_ThreeVertexComparison
    m_StandingWave_2e_Examples --> m_StandingWave_2e_Examples_2e_ThreeVertexDiscriminant
    m_StandingWave_2e_Examples --> m_StandingWave_2e_Examples_2e_ThreeVertexExample
    m_StandingWave_2e_Examples --> m_StandingWave_2e_Examples_2e_ThreeVertexInterference
    m_StandingWave_2e_Examples --> m_StandingWave_2e_Examples_2e_ThreeVertexReadout
    m_StandingWave_2e_Examples --> m_StandingWave_2e_Examples_2e_ThreeVertexTransfer
    m_StandingWave_2e_Examples --> m_StandingWave_2e_Examples_2e_TwoVertexComparison
    m_StandingWave_2e_Examples --> m_StandingWave_2e_Examples_2e_TwoVertexMagnitudes
    m_StandingWave_2e_Examples --> m_StandingWave_2e_Examples_2e_TwoVertexSubdivision
    m_StandingWave_2e_Examples --> m_StandingWave_2e_Examples_2e_TwoVertexTransfer
    m_StandingWave_2e_Generator --> m_StandingWave_2e_Generator_2e_GeneratorAnalysis
    m_StandingWave_2e_Generator --> m_StandingWave_2e_Generator_2e_NetworkGenerator
    m_StandingWave_2e_Interaction --> m_StandingWave_2e_Interaction_2e_CausalDistance
    m_StandingWave_2e_Interaction --> m_StandingWave_2e_Interaction_2e_LocalMixing
    m_StandingWave_2e_Interaction --> m_StandingWave_2e_Interaction_2e_MixingPaths
    m_StandingWave_2e_Wave --> m_StandingWave_2e_Wave_2e_Dispersion
    m_StandingWave_2e_Wave --> m_StandingWave_2e_Wave_2e_FourierModes
    m_StandingWave_2e_Wave --> m_StandingWave_2e_Wave_2e_GraphLaplacian
    m_StandingWave_2e_Wave --> m_StandingWave_2e_Wave_2e_ImmediateResponse
    m_StandingWave_2e_Wave --> m_StandingWave_2e_Wave_2e_PeriodicChain
    m_StandingWave_2e_Wave --> m_StandingWave_2e_Wave_2e_SecondOrder
    m_StandingWave_2e_Wave --> m_StandingWave_2e_Wave_2e_Velocities
    m_StandingWave_2e_Wave --> m_StandingWave_2e_Wave_2e_VertexEdge
    m_StandingWave_2e_Wave --> m_StandingWave_2e_Wave_2e_VertexEdgeEvolution
    m_StandingWave_2e_Wave --> m_StandingWave_2e_Wave_2e_WaveCriterion
    m_StandingWave_2e_WavePropagation --> m_StandingWave_2e_Cayley_2e_MidpointEvolution
    m_StandingWave_2e_WavePropagation --> m_StandingWave_2e_Interaction_2e_CausalDistance
    m_StandingWave_2e_WavePropagation --> m_StandingWave_2e_Interaction_2e_MixingPaths
```

### Cayley modules

```mermaid
flowchart TD
    m_StandingWave_2e_Cayley_2e_CayleyAnalysis["Cayley.CayleyAnalysis"]
    m_StandingWave_2e_Cayley_2e_CayleyEigenmode["Cayley.CayleyEigenmode"]
    m_StandingWave_2e_Cayley_2e_CayleyExpansion["Cayley.CayleyExpansion"]
    m_StandingWave_2e_Cayley_2e_CayleyPhase["Cayley.CayleyPhase"]
    m_StandingWave_2e_Cayley_2e_EigenmodeSubdivision["Cayley.EigenmodeSubdivision"]
    m_StandingWave_2e_Cayley_2e_MidpointCorrespondence["Cayley.MidpointCorrespondence"]
    m_StandingWave_2e_Cayley_2e_MidpointEvolution["Cayley.MidpointEvolution"]
    m_StandingWave_2e_Cayley_2e_NetworkSubdivision["Cayley.NetworkSubdivision"]
    m_StandingWave_2e_Cayley_2e_SuperpositionSubdivision["Cayley.SuperpositionSubdivision"]
    m_StandingWave_2e_Complex_2e_ComplexAdjoint["Complex.ComplexAdjoint"]
    style m_StandingWave_2e_Complex_2e_ComplexAdjoint stroke-dasharray: 4 3
    m_StandingWave_2e_Complex_2e_NetworkSpectrum["Complex.NetworkSpectrum"]
    style m_StandingWave_2e_Complex_2e_NetworkSpectrum stroke-dasharray: 4 3
    m_StandingWave_2e_Complex_2e_SchrodingerEigenmode["Complex.SchrodingerEigenmode"]
    style m_StandingWave_2e_Complex_2e_SchrodingerEigenmode stroke-dasharray: 4 3
    m_StandingWave_2e_Complex_2e_SchrodingerEvolution["Complex.SchrodingerEvolution"]
    style m_StandingWave_2e_Complex_2e_SchrodingerEvolution stroke-dasharray: 4 3
    m_StandingWave_2e_Generator_2e_GeneratorAnalysis["Generator.GeneratorAnalysis"]
    style m_StandingWave_2e_Generator_2e_GeneratorAnalysis stroke-dasharray: 4 3
    m_StandingWave_2e_Generator_2e_NetworkGenerator["Generator.NetworkGenerator"]
    style m_StandingWave_2e_Generator_2e_NetworkGenerator stroke-dasharray: 4 3
    m_StandingWave_2e_Cayley_2e_CayleyAnalysis --> m_StandingWave_2e_Cayley_2e_CayleyExpansion
    m_StandingWave_2e_Cayley_2e_CayleyAnalysis --> m_StandingWave_2e_Cayley_2e_MidpointEvolution
    m_StandingWave_2e_Cayley_2e_CayleyEigenmode --> m_StandingWave_2e_Cayley_2e_CayleyPhase
    m_StandingWave_2e_Cayley_2e_CayleyEigenmode --> m_StandingWave_2e_Complex_2e_ComplexAdjoint
    m_StandingWave_2e_Cayley_2e_CayleyExpansion --> m_StandingWave_2e_Generator_2e_GeneratorAnalysis
    m_StandingWave_2e_Cayley_2e_EigenmodeSubdivision --> m_StandingWave_2e_Cayley_2e_MidpointCorrespondence
    m_StandingWave_2e_Cayley_2e_EigenmodeSubdivision --> m_StandingWave_2e_Complex_2e_SchrodingerEigenmode
    m_StandingWave_2e_Cayley_2e_MidpointCorrespondence --> m_StandingWave_2e_Cayley_2e_CayleyEigenmode
    m_StandingWave_2e_Cayley_2e_MidpointCorrespondence --> m_StandingWave_2e_Cayley_2e_MidpointEvolution
    m_StandingWave_2e_Cayley_2e_MidpointEvolution --> m_StandingWave_2e_Generator_2e_NetworkGenerator
    m_StandingWave_2e_Cayley_2e_NetworkSubdivision --> m_StandingWave_2e_Cayley_2e_SuperpositionSubdivision
    m_StandingWave_2e_Cayley_2e_NetworkSubdivision --> m_StandingWave_2e_Complex_2e_NetworkSpectrum
    m_StandingWave_2e_Cayley_2e_SuperpositionSubdivision --> m_StandingWave_2e_Cayley_2e_EigenmodeSubdivision
    m_StandingWave_2e_Cayley_2e_SuperpositionSubdivision --> m_StandingWave_2e_Complex_2e_SchrodingerEvolution
```

### Complex modules

```mermaid
flowchart TD
    m_StandingWave_2e_Complex_2e_ComplexAdjoint["Complex.ComplexAdjoint"]
    m_StandingWave_2e_Complex_2e_ComplexConservation["Complex.ComplexConservation"]
    m_StandingWave_2e_Complex_2e_ComplexGenerator["Complex.ComplexGenerator"]
    m_StandingWave_2e_Complex_2e_ComplexInterference["Complex.ComplexInterference"]
    m_StandingWave_2e_Complex_2e_ComplexRepresentation["Complex.ComplexRepresentation"]
    m_StandingWave_2e_Complex_2e_NetworkSpectrum["Complex.NetworkSpectrum"]
    m_StandingWave_2e_Complex_2e_PhaseInterference["Complex.PhaseInterference"]
    m_StandingWave_2e_Complex_2e_SchrodingerCorrespondence["Complex.SchrodingerCorrespondence"]
    m_StandingWave_2e_Complex_2e_SchrodingerEigenmode["Complex.SchrodingerEigenmode"]
    m_StandingWave_2e_Complex_2e_SchrodingerEvolution["Complex.SchrodingerEvolution"]
    m_StandingWave_2e_Core_2e_ConfigurationAlgebra["Core.ConfigurationAlgebra"]
    style m_StandingWave_2e_Core_2e_ConfigurationAlgebra stroke-dasharray: 4 3
    m_StandingWave_2e_Generator_2e_NetworkGenerator["Generator.NetworkGenerator"]
    style m_StandingWave_2e_Generator_2e_NetworkGenerator stroke-dasharray: 4 3
    m_StandingWave_2e_Complex_2e_ComplexAdjoint --> m_StandingWave_2e_Complex_2e_ComplexGenerator
    m_StandingWave_2e_Complex_2e_ComplexConservation --> m_StandingWave_2e_Complex_2e_ComplexAdjoint
    m_StandingWave_2e_Complex_2e_ComplexConservation --> m_StandingWave_2e_Complex_2e_SchrodingerCorrespondence
    m_StandingWave_2e_Complex_2e_ComplexGenerator --> m_StandingWave_2e_Complex_2e_ComplexRepresentation
    m_StandingWave_2e_Complex_2e_ComplexGenerator --> m_StandingWave_2e_Generator_2e_NetworkGenerator
    m_StandingWave_2e_Complex_2e_ComplexInterference --> m_StandingWave_2e_Complex_2e_ComplexConservation
    m_StandingWave_2e_Complex_2e_ComplexRepresentation --> m_StandingWave_2e_Core_2e_ConfigurationAlgebra
    m_StandingWave_2e_Complex_2e_NetworkSpectrum --> m_StandingWave_2e_Complex_2e_ComplexAdjoint
    m_StandingWave_2e_Complex_2e_PhaseInterference --> m_StandingWave_2e_Complex_2e_ComplexInterference
    m_StandingWave_2e_Complex_2e_SchrodingerCorrespondence --> m_StandingWave_2e_Complex_2e_ComplexGenerator
    m_StandingWave_2e_Complex_2e_SchrodingerEigenmode --> m_StandingWave_2e_Complex_2e_ComplexAdjoint
    m_StandingWave_2e_Complex_2e_SchrodingerEigenmode --> m_StandingWave_2e_Complex_2e_SchrodingerCorrespondence
    m_StandingWave_2e_Complex_2e_SchrodingerEvolution --> m_StandingWave_2e_Complex_2e_ComplexInterference
    m_StandingWave_2e_Complex_2e_SchrodingerEvolution --> m_StandingWave_2e_Complex_2e_NetworkSpectrum
    m_StandingWave_2e_Complex_2e_SchrodingerEvolution --> m_StandingWave_2e_Complex_2e_SchrodingerEigenmode
```

### Core modules

```mermaid
flowchart TD
    m_StandingWave_2e_Core_2e_ConfigurationAlgebra["Core.ConfigurationAlgebra"]
    m_StandingWave_2e_Core_2e_Coupling["Core.Coupling"]
    m_StandingWave_2e_Core_2e_JointModes["Core.JointModes"]
    m_StandingWave_2e_Core_2e_Locality["Core.Locality"]
    m_StandingWave_2e_Core_2e_Oscillator["Core.Oscillator"]
    m_StandingWave_2e_Core_2e_ConfigurationAlgebra --> m_StandingWave_2e_Core_2e_Locality
    m_StandingWave_2e_Core_2e_Coupling --> m_StandingWave_2e_Core_2e_Oscillator
    m_StandingWave_2e_Core_2e_JointModes --> m_StandingWave_2e_Core_2e_Coupling
    m_StandingWave_2e_Core_2e_Locality --> m_StandingWave_2e_Core_2e_Coupling
```

### Examples modules

```mermaid
flowchart TD
    m_StandingWave_2e_Cayley_2e_CayleyEigenmode["Cayley.CayleyEigenmode"]
    style m_StandingWave_2e_Cayley_2e_CayleyEigenmode stroke-dasharray: 4 3
    m_StandingWave_2e_Cayley_2e_MidpointCorrespondence["Cayley.MidpointCorrespondence"]
    style m_StandingWave_2e_Cayley_2e_MidpointCorrespondence stroke-dasharray: 4 3
    m_StandingWave_2e_Cayley_2e_MidpointEvolution["Cayley.MidpointEvolution"]
    style m_StandingWave_2e_Cayley_2e_MidpointEvolution stroke-dasharray: 4 3
    m_StandingWave_2e_Complex_2e_ComplexInterference["Complex.ComplexInterference"]
    style m_StandingWave_2e_Complex_2e_ComplexInterference stroke-dasharray: 4 3
    m_StandingWave_2e_Complex_2e_PhaseInterference["Complex.PhaseInterference"]
    style m_StandingWave_2e_Complex_2e_PhaseInterference stroke-dasharray: 4 3
    m_StandingWave_2e_Complex_2e_SchrodingerEigenmode["Complex.SchrodingerEigenmode"]
    style m_StandingWave_2e_Complex_2e_SchrodingerEigenmode stroke-dasharray: 4 3
    m_StandingWave_2e_Examples_2e_FourVertexCycle["Examples.FourVertexCycle"]
    m_StandingWave_2e_Examples_2e_ThreeVertexApproximation["Examples.ThreeVertexApproximation"]
    m_StandingWave_2e_Examples_2e_ThreeVertexComparison["Examples.ThreeVertexComparison"]
    m_StandingWave_2e_Examples_2e_ThreeVertexDiscriminant["Examples.ThreeVertexDiscriminant"]
    m_StandingWave_2e_Examples_2e_ThreeVertexExample["Examples.ThreeVertexExample"]
    m_StandingWave_2e_Examples_2e_ThreeVertexInterference["Examples.ThreeVertexInterference"]
    m_StandingWave_2e_Examples_2e_ThreeVertexReadout["Examples.ThreeVertexReadout"]
    m_StandingWave_2e_Examples_2e_ThreeVertexTransfer["Examples.ThreeVertexTransfer"]
    m_StandingWave_2e_Examples_2e_TwoVertexComparison["Examples.TwoVertexComparison"]
    m_StandingWave_2e_Examples_2e_TwoVertexMagnitudes["Examples.TwoVertexMagnitudes"]
    m_StandingWave_2e_Examples_2e_TwoVertexSubdivision["Examples.TwoVertexSubdivision"]
    m_StandingWave_2e_Examples_2e_TwoVertexTransfer["Examples.TwoVertexTransfer"]
    m_StandingWave_2e_Interaction_2e_LocalMixing["Interaction.LocalMixing"]
    style m_StandingWave_2e_Interaction_2e_LocalMixing stroke-dasharray: 4 3
    m_StandingWave_2e_Wave_2e_VertexEdgeEvolution["Wave.VertexEdgeEvolution"]
    style m_StandingWave_2e_Wave_2e_VertexEdgeEvolution stroke-dasharray: 4 3
    m_StandingWave_2e_Wave_2e_WaveCriterion["Wave.WaveCriterion"]
    style m_StandingWave_2e_Wave_2e_WaveCriterion stroke-dasharray: 4 3
    m_StandingWave_2e_Examples_2e_FourVertexCycle --> m_StandingWave_2e_Wave_2e_WaveCriterion
    m_StandingWave_2e_Examples_2e_ThreeVertexApproximation --> m_StandingWave_2e_Examples_2e_ThreeVertexTransfer
    m_StandingWave_2e_Examples_2e_ThreeVertexComparison --> m_StandingWave_2e_Cayley_2e_MidpointCorrespondence
    m_StandingWave_2e_Examples_2e_ThreeVertexComparison --> m_StandingWave_2e_Examples_2e_ThreeVertexInterference
    m_StandingWave_2e_Examples_2e_ThreeVertexDiscriminant --> m_StandingWave_2e_Examples_2e_ThreeVertexComparison
    m_StandingWave_2e_Examples_2e_ThreeVertexExample --> m_StandingWave_2e_Cayley_2e_MidpointEvolution
    m_StandingWave_2e_Examples_2e_ThreeVertexInterference --> m_StandingWave_2e_Complex_2e_ComplexInterference
    m_StandingWave_2e_Examples_2e_ThreeVertexInterference --> m_StandingWave_2e_Complex_2e_SchrodingerEigenmode
    m_StandingWave_2e_Examples_2e_ThreeVertexInterference --> m_StandingWave_2e_Examples_2e_ThreeVertexExample
    m_StandingWave_2e_Examples_2e_ThreeVertexReadout --> m_StandingWave_2e_Examples_2e_ThreeVertexComparison
    m_StandingWave_2e_Examples_2e_ThreeVertexReadout --> m_StandingWave_2e_Interaction_2e_LocalMixing
    m_StandingWave_2e_Examples_2e_ThreeVertexTransfer --> m_StandingWave_2e_Examples_2e_ThreeVertexExample
    m_StandingWave_2e_Examples_2e_ThreeVertexTransfer --> m_StandingWave_2e_Wave_2e_VertexEdgeEvolution
    m_StandingWave_2e_Examples_2e_TwoVertexComparison --> m_StandingWave_2e_Cayley_2e_CayleyEigenmode
    m_StandingWave_2e_Examples_2e_TwoVertexComparison --> m_StandingWave_2e_Complex_2e_ComplexInterference
    m_StandingWave_2e_Examples_2e_TwoVertexComparison --> m_StandingWave_2e_Complex_2e_SchrodingerEigenmode
    m_StandingWave_2e_Examples_2e_TwoVertexMagnitudes --> m_StandingWave_2e_Complex_2e_PhaseInterference
    m_StandingWave_2e_Examples_2e_TwoVertexMagnitudes --> m_StandingWave_2e_Examples_2e_TwoVertexComparison
    m_StandingWave_2e_Examples_2e_TwoVertexSubdivision --> m_StandingWave_2e_Examples_2e_TwoVertexMagnitudes
    m_StandingWave_2e_Examples_2e_TwoVertexTransfer --> m_StandingWave_2e_Examples_2e_TwoVertexComparison
    m_StandingWave_2e_Examples_2e_TwoVertexTransfer --> m_StandingWave_2e_Wave_2e_VertexEdgeEvolution
```

### Generator modules

```mermaid
flowchart TD
    m_StandingWave_2e_Core_2e_ConfigurationAlgebra["Core.ConfigurationAlgebra"]
    style m_StandingWave_2e_Core_2e_ConfigurationAlgebra stroke-dasharray: 4 3
    m_StandingWave_2e_Generator_2e_GeneratorAnalysis["Generator.GeneratorAnalysis"]
    m_StandingWave_2e_Generator_2e_NetworkGenerator["Generator.NetworkGenerator"]
    m_StandingWave_2e_Generator_2e_GeneratorAnalysis --> m_StandingWave_2e_Generator_2e_NetworkGenerator
    m_StandingWave_2e_Generator_2e_NetworkGenerator --> m_StandingWave_2e_Core_2e_ConfigurationAlgebra
```

### Interaction modules

```mermaid
flowchart TD
    m_StandingWave_2e_Core_2e_ConfigurationAlgebra["Core.ConfigurationAlgebra"]
    style m_StandingWave_2e_Core_2e_ConfigurationAlgebra stroke-dasharray: 4 3
    m_StandingWave_2e_Core_2e_Locality["Core.Locality"]
    style m_StandingWave_2e_Core_2e_Locality stroke-dasharray: 4 3
    m_StandingWave_2e_Interaction_2e_CausalDistance["Interaction.CausalDistance"]
    m_StandingWave_2e_Interaction_2e_LocalMixing["Interaction.LocalMixing"]
    m_StandingWave_2e_Interaction_2e_MixingPaths["Interaction.MixingPaths"]
    m_StandingWave_2e_Interaction_2e_CausalDistance --> m_StandingWave_2e_Core_2e_Locality
    m_StandingWave_2e_Interaction_2e_LocalMixing --> m_StandingWave_2e_Core_2e_ConfigurationAlgebra
    m_StandingWave_2e_Interaction_2e_MixingPaths --> m_StandingWave_2e_Interaction_2e_LocalMixing
```

### Wave modules

```mermaid
flowchart TD
    m_StandingWave_2e_Complex_2e_SchrodingerCorrespondence["Complex.SchrodingerCorrespondence"]
    style m_StandingWave_2e_Complex_2e_SchrodingerCorrespondence stroke-dasharray: 4 3
    m_StandingWave_2e_Complex_2e_SchrodingerEigenmode["Complex.SchrodingerEigenmode"]
    style m_StandingWave_2e_Complex_2e_SchrodingerEigenmode stroke-dasharray: 4 3
    m_StandingWave_2e_Generator_2e_GeneratorAnalysis["Generator.GeneratorAnalysis"]
    style m_StandingWave_2e_Generator_2e_GeneratorAnalysis stroke-dasharray: 4 3
    m_StandingWave_2e_Wave_2e_Dispersion["Wave.Dispersion"]
    m_StandingWave_2e_Wave_2e_FourierModes["Wave.FourierModes"]
    m_StandingWave_2e_Wave_2e_GraphLaplacian["Wave.GraphLaplacian"]
    m_StandingWave_2e_Wave_2e_ImmediateResponse["Wave.ImmediateResponse"]
    m_StandingWave_2e_Wave_2e_PeriodicChain["Wave.PeriodicChain"]
    m_StandingWave_2e_Wave_2e_SecondOrder["Wave.SecondOrder"]
    m_StandingWave_2e_Wave_2e_Velocities["Wave.Velocities"]
    m_StandingWave_2e_Wave_2e_VertexEdge["Wave.VertexEdge"]
    m_StandingWave_2e_Wave_2e_VertexEdgeEvolution["Wave.VertexEdgeEvolution"]
    m_StandingWave_2e_Wave_2e_WaveCriterion["Wave.WaveCriterion"]
    m_StandingWave_2e_Wave_2e_Dispersion --> m_StandingWave_2e_Wave_2e_FourierModes
    m_StandingWave_2e_Wave_2e_Dispersion --> m_StandingWave_2e_Wave_2e_WaveCriterion
    m_StandingWave_2e_Wave_2e_FourierModes --> m_StandingWave_2e_Complex_2e_SchrodingerEigenmode
    m_StandingWave_2e_Wave_2e_FourierModes --> m_StandingWave_2e_Wave_2e_PeriodicChain
    m_StandingWave_2e_Wave_2e_GraphLaplacian --> m_StandingWave_2e_Wave_2e_SecondOrder
    m_StandingWave_2e_Wave_2e_ImmediateResponse --> m_StandingWave_2e_Wave_2e_VertexEdgeEvolution
    m_StandingWave_2e_Wave_2e_PeriodicChain --> m_StandingWave_2e_Generator_2e_GeneratorAnalysis
    m_StandingWave_2e_Wave_2e_SecondOrder --> m_StandingWave_2e_Complex_2e_SchrodingerCorrespondence
    m_StandingWave_2e_Wave_2e_SecondOrder --> m_StandingWave_2e_Generator_2e_GeneratorAnalysis
    m_StandingWave_2e_Wave_2e_Velocities --> m_StandingWave_2e_Wave_2e_Dispersion
    m_StandingWave_2e_Wave_2e_VertexEdge --> m_StandingWave_2e_Wave_2e_GraphLaplacian
    m_StandingWave_2e_Wave_2e_VertexEdgeEvolution --> m_StandingWave_2e_Wave_2e_VertexEdge
    m_StandingWave_2e_Wave_2e_WaveCriterion --> m_StandingWave_2e_Wave_2e_GraphLaplacian
```

## Direct imports and impact of changes

The last column counts other local files that depend on the module directly or indirectly, including the standalone checks. It does not predict Lake job counts.

| Source | Direct local imports | External imports | Dependents |
|---|---|---|---:|
| [AxiomAudit](AxiomAudit.lean) | [StandingWave](StandingWave.lean) | — | 0 |
| [Cayley](StandingWave/Cayley.lean) | [Cayley.CayleyAnalysis](StandingWave/Cayley/CayleyAnalysis.lean), [Cayley.CayleyEigenmode](StandingWave/Cayley/CayleyEigenmode.lean), [Cayley.CayleyExpansion](StandingWave/Cayley/CayleyExpansion.lean), [Cayley.CayleyPhase](StandingWave/Cayley/CayleyPhase.lean), [Cayley.EigenmodeSubdivision](StandingWave/Cayley/EigenmodeSubdivision.lean), [Cayley.MidpointCorrespondence](StandingWave/Cayley/MidpointCorrespondence.lean), [Cayley.MidpointEvolution](StandingWave/Cayley/MidpointEvolution.lean), [Cayley.NetworkSubdivision](StandingWave/Cayley/NetworkSubdivision.lean), [Cayley.SuperpositionSubdivision](StandingWave/Cayley/SuperpositionSubdivision.lean) | — | 4 |
| [Cayley.CayleyAnalysis](StandingWave/Cayley/CayleyAnalysis.lean) | [Cayley.CayleyExpansion](StandingWave/Cayley/CayleyExpansion.lean), [Cayley.MidpointEvolution](StandingWave/Cayley/MidpointEvolution.lean) | — | 6 |
| [Cayley.CayleyEigenmode](StandingWave/Cayley/CayleyEigenmode.lean) | [Cayley.CayleyPhase](StandingWave/Cayley/CayleyPhase.lean), [Complex.ComplexAdjoint](StandingWave/Complex/ComplexAdjoint.lean) | — | 18 |
| [Cayley.CayleyExpansion](StandingWave/Cayley/CayleyExpansion.lean) | [Generator.GeneratorAnalysis](StandingWave/Generator/GeneratorAnalysis.lean) | — | 7 |
| [Cayley.CayleyPhase](StandingWave/Cayley/CayleyPhase.lean) | — | Mathlib | 19 |
| [Cayley.EigenmodeSubdivision](StandingWave/Cayley/EigenmodeSubdivision.lean) | [Cayley.MidpointCorrespondence](StandingWave/Cayley/MidpointCorrespondence.lean), [Complex.SchrodingerEigenmode](StandingWave/Complex/SchrodingerEigenmode.lean) | — | 7 |
| [Cayley.MidpointCorrespondence](StandingWave/Cayley/MidpointCorrespondence.lean) | [Cayley.CayleyEigenmode](StandingWave/Cayley/CayleyEigenmode.lean), [Cayley.MidpointEvolution](StandingWave/Cayley/MidpointEvolution.lean) | — | 12 |
| [Cayley.MidpointEvolution](StandingWave/Cayley/MidpointEvolution.lean) | [Generator.NetworkGenerator](StandingWave/Generator/NetworkGenerator.lean) | — | 21 |
| [Cayley.NetworkSubdivision](StandingWave/Cayley/NetworkSubdivision.lean) | [Cayley.SuperpositionSubdivision](StandingWave/Cayley/SuperpositionSubdivision.lean), [Complex.NetworkSpectrum](StandingWave/Complex/NetworkSpectrum.lean) | — | 5 |
| [Cayley.SuperpositionSubdivision](StandingWave/Cayley/SuperpositionSubdivision.lean) | [Cayley.EigenmodeSubdivision](StandingWave/Cayley/EigenmodeSubdivision.lean), [Complex.SchrodingerEvolution](StandingWave/Complex/SchrodingerEvolution.lean) | — | 6 |
| [Complex](StandingWave/Complex.lean) | [Complex.ComplexAdjoint](StandingWave/Complex/ComplexAdjoint.lean), [Complex.ComplexConservation](StandingWave/Complex/ComplexConservation.lean), [Complex.ComplexGenerator](StandingWave/Complex/ComplexGenerator.lean), [Complex.ComplexInterference](StandingWave/Complex/ComplexInterference.lean), [Complex.ComplexRepresentation](StandingWave/Complex/ComplexRepresentation.lean), [Complex.NetworkSpectrum](StandingWave/Complex/NetworkSpectrum.lean), [Complex.PhaseInterference](StandingWave/Complex/PhaseInterference.lean), [Complex.SchrodingerCorrespondence](StandingWave/Complex/SchrodingerCorrespondence.lean), [Complex.SchrodingerEigenmode](StandingWave/Complex/SchrodingerEigenmode.lean), [Complex.SchrodingerEvolution](StandingWave/Complex/SchrodingerEvolution.lean) | — | 4 |
| [Complex.ComplexAdjoint](StandingWave/Complex/ComplexAdjoint.lean) | [Complex.ComplexGenerator](StandingWave/Complex/ComplexGenerator.lean) | — | 31 |
| [Complex.ComplexConservation](StandingWave/Complex/ComplexConservation.lean) | [Complex.ComplexAdjoint](StandingWave/Complex/ComplexAdjoint.lean), [Complex.SchrodingerCorrespondence](StandingWave/Complex/SchrodingerCorrespondence.lean) | — | 21 |
| [Complex.ComplexGenerator](StandingWave/Complex/ComplexGenerator.lean) | [Complex.ComplexRepresentation](StandingWave/Complex/ComplexRepresentation.lean), [Generator.NetworkGenerator](StandingWave/Generator/NetworkGenerator.lean) | — | 42 |
| [Complex.ComplexInterference](StandingWave/Complex/ComplexInterference.lean) | [Complex.ComplexConservation](StandingWave/Complex/ComplexConservation.lean) | — | 20 |
| [Complex.ComplexRepresentation](StandingWave/Complex/ComplexRepresentation.lean) | [Core.ConfigurationAlgebra](StandingWave/Core/ConfigurationAlgebra.lean) | — | 43 |
| [Complex.NetworkSpectrum](StandingWave/Complex/NetworkSpectrum.lean) | [Complex.ComplexAdjoint](StandingWave/Complex/ComplexAdjoint.lean) | — | 9 |
| [Complex.PhaseInterference](StandingWave/Complex/PhaseInterference.lean) | [Complex.ComplexInterference](StandingWave/Complex/ComplexInterference.lean) | — | 9 |
| [Complex.SchrodingerCorrespondence](StandingWave/Complex/SchrodingerCorrespondence.lean) | [Complex.ComplexGenerator](StandingWave/Complex/ComplexGenerator.lean) | — | 37 |
| [Complex.SchrodingerEigenmode](StandingWave/Complex/SchrodingerEigenmode.lean) | [Complex.ComplexAdjoint](StandingWave/Complex/ComplexAdjoint.lean), [Complex.SchrodingerCorrespondence](StandingWave/Complex/SchrodingerCorrespondence.lean) | — | 24 |
| [Complex.SchrodingerEvolution](StandingWave/Complex/SchrodingerEvolution.lean) | [Complex.ComplexInterference](StandingWave/Complex/ComplexInterference.lean), [Complex.NetworkSpectrum](StandingWave/Complex/NetworkSpectrum.lean), [Complex.SchrodingerEigenmode](StandingWave/Complex/SchrodingerEigenmode.lean) | — | 8 |
| [ComplexEvolution](StandingWave/ComplexEvolution.lean) | [Examples.ThreeVertexInterference](StandingWave/Examples/ThreeVertexInterference.lean), [Examples.TwoVertexSubdivision](StandingWave/Examples/TwoVertexSubdivision.lean) | — | 4 |
| [Core](StandingWave/Core.lean) | [Core.ConfigurationAlgebra](StandingWave/Core/ConfigurationAlgebra.lean), [Core.Coupling](StandingWave/Core/Coupling.lean), [Core.JointModes](StandingWave/Core/JointModes.lean), [Core.Locality](StandingWave/Core/Locality.lean), [Core.Oscillator](StandingWave/Core/Oscillator.lean) | — | 4 |
| [Core.ConfigurationAlgebra](StandingWave/Core/ConfigurationAlgebra.lean) | [Core.Locality](StandingWave/Core/Locality.lean) | — | 58 |
| [Core.Coupling](StandingWave/Core/Coupling.lean) | [Core.Oscillator](StandingWave/Core/Oscillator.lean) | — | 62 |
| [Core.JointModes](StandingWave/Core/JointModes.lean) | [Core.Coupling](StandingWave/Core/Coupling.lean) | — | 5 |
| [Core.Locality](StandingWave/Core/Locality.lean) | [Core.Coupling](StandingWave/Core/Coupling.lean) | — | 60 |
| [Core.Oscillator](StandingWave/Core/Oscillator.lean) | — | Mathlib | 63 |
| [EvolutionAnalysis](StandingWave/EvolutionAnalysis.lean) | [Cayley.CayleyAnalysis](StandingWave/Cayley/CayleyAnalysis.lean), [Examples.ThreeVertexExample](StandingWave/Examples/ThreeVertexExample.lean) | — | 4 |
| [Examples](StandingWave/Examples.lean) | [Examples.FourVertexCycle](StandingWave/Examples/FourVertexCycle.lean), [Examples.ThreeVertexApproximation](StandingWave/Examples/ThreeVertexApproximation.lean), [Examples.ThreeVertexComparison](StandingWave/Examples/ThreeVertexComparison.lean), [Examples.ThreeVertexDiscriminant](StandingWave/Examples/ThreeVertexDiscriminant.lean), [Examples.ThreeVertexExample](StandingWave/Examples/ThreeVertexExample.lean), [Examples.ThreeVertexInterference](StandingWave/Examples/ThreeVertexInterference.lean), [Examples.ThreeVertexReadout](StandingWave/Examples/ThreeVertexReadout.lean), [Examples.ThreeVertexTransfer](StandingWave/Examples/ThreeVertexTransfer.lean), [Examples.TwoVertexComparison](StandingWave/Examples/TwoVertexComparison.lean), [Examples.TwoVertexMagnitudes](StandingWave/Examples/TwoVertexMagnitudes.lean), [Examples.TwoVertexSubdivision](StandingWave/Examples/TwoVertexSubdivision.lean), [Examples.TwoVertexTransfer](StandingWave/Examples/TwoVertexTransfer.lean) | — | 4 |
| [Examples.FourVertexCycle](StandingWave/Examples/FourVertexCycle.lean) | [Wave.WaveCriterion](StandingWave/Wave/WaveCriterion.lean) | — | 5 |
| [Examples.ThreeVertexApproximation](StandingWave/Examples/ThreeVertexApproximation.lean) | [Examples.ThreeVertexTransfer](StandingWave/Examples/ThreeVertexTransfer.lean) | — | 5 |
| [Examples.ThreeVertexComparison](StandingWave/Examples/ThreeVertexComparison.lean) | [Cayley.MidpointCorrespondence](StandingWave/Cayley/MidpointCorrespondence.lean), [Examples.ThreeVertexInterference](StandingWave/Examples/ThreeVertexInterference.lean) | — | 7 |
| [Examples.ThreeVertexDiscriminant](StandingWave/Examples/ThreeVertexDiscriminant.lean) | [Examples.ThreeVertexComparison](StandingWave/Examples/ThreeVertexComparison.lean) | — | 5 |
| [Examples.ThreeVertexExample](StandingWave/Examples/ThreeVertexExample.lean) | [Cayley.MidpointEvolution](StandingWave/Cayley/MidpointEvolution.lean) | — | 13 |
| [Examples.ThreeVertexInterference](StandingWave/Examples/ThreeVertexInterference.lean) | [Complex.ComplexInterference](StandingWave/Complex/ComplexInterference.lean), [Complex.SchrodingerEigenmode](StandingWave/Complex/SchrodingerEigenmode.lean), [Examples.ThreeVertexExample](StandingWave/Examples/ThreeVertexExample.lean) | — | 9 |
| [Examples.ThreeVertexReadout](StandingWave/Examples/ThreeVertexReadout.lean) | [Examples.ThreeVertexComparison](StandingWave/Examples/ThreeVertexComparison.lean), [Interaction.LocalMixing](StandingWave/Interaction/LocalMixing.lean) | — | 5 |
| [Examples.ThreeVertexTransfer](StandingWave/Examples/ThreeVertexTransfer.lean) | [Examples.ThreeVertexExample](StandingWave/Examples/ThreeVertexExample.lean), [Wave.VertexEdgeEvolution](StandingWave/Wave/VertexEdgeEvolution.lean) | — | 6 |
| [Examples.TwoVertexComparison](StandingWave/Examples/TwoVertexComparison.lean) | [Cayley.CayleyEigenmode](StandingWave/Cayley/CayleyEigenmode.lean), [Complex.ComplexInterference](StandingWave/Complex/ComplexInterference.lean), [Complex.SchrodingerEigenmode](StandingWave/Complex/SchrodingerEigenmode.lean) | — | 9 |
| [Examples.TwoVertexMagnitudes](StandingWave/Examples/TwoVertexMagnitudes.lean) | [Complex.PhaseInterference](StandingWave/Complex/PhaseInterference.lean), [Examples.TwoVertexComparison](StandingWave/Examples/TwoVertexComparison.lean) | — | 7 |
| [Examples.TwoVertexSubdivision](StandingWave/Examples/TwoVertexSubdivision.lean) | [Examples.TwoVertexMagnitudes](StandingWave/Examples/TwoVertexMagnitudes.lean) | — | 6 |
| [Examples.TwoVertexTransfer](StandingWave/Examples/TwoVertexTransfer.lean) | [Examples.TwoVertexComparison](StandingWave/Examples/TwoVertexComparison.lean), [Wave.VertexEdgeEvolution](StandingWave/Wave/VertexEdgeEvolution.lean) | — | 5 |
| [Generator](StandingWave/Generator.lean) | [Generator.GeneratorAnalysis](StandingWave/Generator/GeneratorAnalysis.lean), [Generator.NetworkGenerator](StandingWave/Generator/NetworkGenerator.lean) | — | 4 |
| [Generator.GeneratorAnalysis](StandingWave/Generator/GeneratorAnalysis.lean) | [Generator.NetworkGenerator](StandingWave/Generator/NetworkGenerator.lean) | — | 25 |
| [Generator.NetworkGenerator](StandingWave/Generator/NetworkGenerator.lean) | [Core.ConfigurationAlgebra](StandingWave/Core/ConfigurationAlgebra.lean) | — | 52 |
| [Interaction](StandingWave/Interaction.lean) | [Interaction.CausalDistance](StandingWave/Interaction/CausalDistance.lean), [Interaction.LocalMixing](StandingWave/Interaction/LocalMixing.lean), [Interaction.MixingPaths](StandingWave/Interaction/MixingPaths.lean) | — | 4 |
| [Interaction.CausalDistance](StandingWave/Interaction/CausalDistance.lean) | [Core.Locality](StandingWave/Core/Locality.lean) | — | 6 |
| [Interaction.LocalMixing](StandingWave/Interaction/LocalMixing.lean) | [Core.ConfigurationAlgebra](StandingWave/Core/ConfigurationAlgebra.lean) | — | 9 |
| [Interaction.MixingPaths](StandingWave/Interaction/MixingPaths.lean) | [Interaction.LocalMixing](StandingWave/Interaction/LocalMixing.lean) | — | 6 |
| [Scratch](Scratch.lean) | [StandingWave](StandingWave.lean) | — | 0 |
| [StandingWave](StandingWave.lean) | [Cayley](StandingWave/Cayley.lean), [Complex](StandingWave/Complex.lean), [ComplexEvolution](StandingWave/ComplexEvolution.lean), [Core](StandingWave/Core.lean), [EvolutionAnalysis](StandingWave/EvolutionAnalysis.lean), [Examples](StandingWave/Examples.lean), [Generator](StandingWave/Generator.lean), [Interaction](StandingWave/Interaction.lean), [Wave](StandingWave/Wave.lean), [WavePropagation](StandingWave/WavePropagation.lean) | — | 3 |
| [Verification](Verification.lean) | [StandingWave](StandingWave.lean) | — | 0 |
| [Wave](StandingWave/Wave.lean) | [Wave.Dispersion](StandingWave/Wave/Dispersion.lean), [Wave.FourierModes](StandingWave/Wave/FourierModes.lean), [Wave.GraphLaplacian](StandingWave/Wave/GraphLaplacian.lean), [Wave.ImmediateResponse](StandingWave/Wave/ImmediateResponse.lean), [Wave.PeriodicChain](StandingWave/Wave/PeriodicChain.lean), [Wave.SecondOrder](StandingWave/Wave/SecondOrder.lean), [Wave.Velocities](StandingWave/Wave/Velocities.lean), [Wave.VertexEdge](StandingWave/Wave/VertexEdge.lean), [Wave.VertexEdgeEvolution](StandingWave/Wave/VertexEdgeEvolution.lean), [Wave.WaveCriterion](StandingWave/Wave/WaveCriterion.lean) | — | 4 |
| [Wave.Dispersion](StandingWave/Wave/Dispersion.lean) | [Wave.FourierModes](StandingWave/Wave/FourierModes.lean), [Wave.WaveCriterion](StandingWave/Wave/WaveCriterion.lean) | — | 6 |
| [Wave.FourierModes](StandingWave/Wave/FourierModes.lean) | [Complex.SchrodingerEigenmode](StandingWave/Complex/SchrodingerEigenmode.lean), [Wave.PeriodicChain](StandingWave/Wave/PeriodicChain.lean) | — | 7 |
| [Wave.GraphLaplacian](StandingWave/Wave/GraphLaplacian.lean) | [Wave.SecondOrder](StandingWave/Wave/SecondOrder.lean) | — | 16 |
| [Wave.ImmediateResponse](StandingWave/Wave/ImmediateResponse.lean) | [Wave.VertexEdgeEvolution](StandingWave/Wave/VertexEdgeEvolution.lean) | — | 5 |
| [Wave.PeriodicChain](StandingWave/Wave/PeriodicChain.lean) | [Generator.GeneratorAnalysis](StandingWave/Generator/GeneratorAnalysis.lean) | — | 8 |
| [Wave.SecondOrder](StandingWave/Wave/SecondOrder.lean) | [Complex.SchrodingerCorrespondence](StandingWave/Complex/SchrodingerCorrespondence.lean), [Generator.GeneratorAnalysis](StandingWave/Generator/GeneratorAnalysis.lean) | — | 17 |
| [Wave.Velocities](StandingWave/Wave/Velocities.lean) | [Wave.Dispersion](StandingWave/Wave/Dispersion.lean) | — | 5 |
| [Wave.VertexEdge](StandingWave/Wave/VertexEdge.lean) | [Wave.GraphLaplacian](StandingWave/Wave/GraphLaplacian.lean) | — | 11 |
| [Wave.VertexEdgeEvolution](StandingWave/Wave/VertexEdgeEvolution.lean) | [Wave.VertexEdge](StandingWave/Wave/VertexEdge.lean) | — | 10 |
| [Wave.WaveCriterion](StandingWave/Wave/WaveCriterion.lean) | [Wave.GraphLaplacian](StandingWave/Wave/GraphLaplacian.lean) | — | 9 |
| [WavePropagation](StandingWave/WavePropagation.lean) | [Cayley.MidpointEvolution](StandingWave/Cayley/MidpointEvolution.lean), [Interaction.CausalDistance](StandingWave/Interaction/CausalDistance.lean), [Interaction.MixingPaths](StandingWave/Interaction/MixingPaths.lean) | — | 4 |
