/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave
import Lean

/-!
# StandingWave declaration discovery

Run `lake env lean scripts/DiscoverAxioms.lean` from the Lean project root
after building StandingWave. This probe counts compiled declarations by
originating module, including generated theorems. It checks coverage of the
existing one-name-per-line audit and samples two logical dependencies.
Every imported project declaration is checked independently of the reference
list. Direct project axioms and dependencies outside the allowed set fail
the command.
-/

open Lean

set_option maxHeartbeats 0 in
run_cmd do
  let allowed : List Name := [``propext, ``Classical.choice, ``Quot.sound]
  let mut checkedCount : Nat := 0
  let mut independentCount : Nat := 0
  let mut violations : Nat := 0
  let env ← getEnv
  let names := env.header.moduleNames
  let data := env.header.moduleData
  unless names.size == data.size do
    throwError "Imported module names and data have different lengths"
  let mut modules : Nat := 0
  let mut declarations : Nat := 0
  let mut inventory : Std.HashSet String := {}
  let mut theorems : Std.HashSet String := {}
  let mut projectAxioms : Array Name := #[]
  for modName in names, modData in data do
    if (`StandingWave).isPrefixOf modName then
      modules := modules + 1
      declarations := declarations + modData.constants.size
      for info in modData.constants do
        inventory := inventory.insert info.name.toString
        let axiomsUsed ← Lean.collectAxioms info.name
        checkedCount := checkedCount + 1
        if axiomsUsed.isEmpty then
          independentCount := independentCount + 1
        for ax in axiomsUsed do
          unless allowed.contains ax do
            violations := violations + 1
            logError m!"{modName} / {info.name} depends on unapproved axiom {ax}"
        match info with
        | .thmInfo thm => theorems := theorems.insert thm.name.toString
        | .axiomInfo ax => projectAxioms := projectAxioms.push ax.name
        | _ => pure ()
  if modules == 0 || theorems.isEmpty then
    throwError "No StandingWave theorems discovered"
  -- The old audit is a comparison set only. It never selects the modules.
  let audit ← IO.FS.readFile "AxiomAudit.lean"
  let mut selected : Std.HashSet String := {}
  for line in audit.splitOn "\n" do
    match line.trimAscii.toString.splitOn " " with
    | ["#print", "axioms", decl] => selected := selected.insert decl
    | _ => pure ()
  if selected.isEmpty then
    throwError "No reference declarations found in AxiomAudit.lean"
  let mut missing : Nat := 0
  for decl in selected do
    unless inventory.contains decl do
      missing := missing + 1
      logWarning m!"Reference entry absent from project inventory: {decl}"
  logInfo m!"StandingWave modules including root: {modules}"
  logInfo m!"Compiled declarations: {declarations}, distinct theorem names: {theorems.size}"
  logInfo m!"Reference entries found as declarations: {selected.size - missing}/{selected.size}"
  logInfo m!"Direct project axiom declarations: {projectAxioms.size}"
  for ax in projectAxioms do
    logError m!"Direct project axiom: {ax}"
  for decl in [``StandingWave.interaction_reachable_equivalence,
      ``StandingWave.FourVertexCycle.no_wave_agreement] do
    let used ← Lean.collectAxioms decl
    logInfo m!"{decl} depends on {used.toList}"
  logInfo m!"Axiom checks: {checkedCount}, with no axioms: {independentCount}"
  logInfo m!"Unapproved declaration-axiom pairs: {violations}"
  if checkedCount != declarations || violations != 0 || !projectAxioms.isEmpty then
    throwError "StandingWave axiom audit failed"
  if missing != 0 then
    throwError "Some reference declarations were absent from the project inventory"
  logInfo "StandingWave axiom audit passed."
