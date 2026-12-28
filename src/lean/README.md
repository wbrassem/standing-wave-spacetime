# StandingWave 0.2.0

StandingWave is a Lean 4 library for finite networks of coupled oscillators.
It studies how local interactions spread, which quantities evolution preserves,
and how real oscillator pairs correspond to complex fields.

The theorems describe a mathematical model. Whether that model describes
physical spacetime remains an empirical question.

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
`lake env lean` with its filename. The first check shows the hypotheses for
conservation. The second shows the extra condition needed for the series estimate.

```lean
import StandingWave

#check StandingWave.symmetric_network_midpoint_update_conserves
#check StandingWave.symmetric_network_midpoint_truncation_L1_le
```

For a narrower import, choose a module from the table. For example,
`lake build StandingWave.Cayley` builds the Cayley module and its dependencies.

| Import | Subject |
| --- | --- |
| `StandingWave.Core` | Oscillator states, rotations, coupling and configuration algebra |
| `StandingWave.Interaction` | Hop distance, local mixing and propagation along paths |
| `StandingWave.Generator` | Symmetric network generator, locality and magnitude estimates |
| `StandingWave.Cayley` | Cayley expansions, error bounds and real–complex midpoint correspondence |
| `StandingWave.Complex` | Complex fields, Schrödinger equations, conservation and interference |
| `StandingWave.Examples` | Two- and three-vertex examples |

## Updating imports from 0.1.0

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
