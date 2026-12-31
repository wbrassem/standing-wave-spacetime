# AI collaboration in Standing Wave Spacetime

I am Wayne Brassem, the author of this project. I could not have developed
Standing Wave Spacetime in its present form without sustained assistance
from OpenAI's ChatGPT. I take sole responsibility for what I publish here,
including any errors or omissions.

## How we work

I brought the original physical hypotheses and the questions I wanted to
investigate. I set the research direction and decide which assumptions,
arguments and interpretations to retain. ChatGPT has helped shape the
mathematics itself. It has proposed definitions and conjectures, derived
equations, challenged my reasoning, identified counterexamples and suggested
alternative models. Our exchanges have changed both the questions I ask
and the conclusions I am prepared to draw.

ChatGPT has written substantial portions of the Lean code, including theorem
statements and proofs. It has diagnosed failed proofs from compiler output,
revised arguments and prepared patches. It has also helped design the module
structure and written tools for tracing dependencies, checking axiom use and
testing those checks. I review the proposed changes, run the builds and tests,
investigate discrepancies with ChatGPT and decide what enters the repository.

## An example from the research

I wanted to know whether our oscillator equations reproduce the ordinary
graph wave equation. Working through the mathematics with ChatGPT led to a
precise test and a [four-vertex counterexample](src/lean/StandingWave/Examples/FourVertexCycle.lean).
On that ring, a displacement at one vertex can affect the acceleration at
the opposite vertex in the oscillator model, while the ordinary graph
Laplacian gives zero there. The formal result rules out exact agreement
for all initial fields on that network for the proposed generator. It
gave me a concrete reason to investigate other generators.

## What verification establishes

Lean checks formal proofs against their stated assumptions. The
[project checks](src/lean/README.md#build-and-check) also exercise selected
examples and inspect the axioms used by the imported project declarations.
I remain responsible for judging whether the formal statements capture the
intended questions. Claims about nature require independent physical evidence.

## Scope and credit

This disclosure applies across the repository. The extent of AI assistance
varies by file and stage of the work. The Lean headers point here to
acknowledge that collaboration. ChatGPT is credited for its contributions
and is not listed as an author. The licenses applicable to individual parts
of the repository remain unchanged.
