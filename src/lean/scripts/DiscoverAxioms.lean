/-
Copyright (c) 2026 Wayne Brassem. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Wayne Brassem
-/

import StandingWave
import Lean

-- Developed in collaboration with OpenAI ChatGPT.
-- See AI_COLLABORATION.md at the repository root for details.

/-!
# StandingWave declaration discovery

Run `lake env lean scripts/DiscoverAxioms.lean` from the Lean project root
after building StandingWave. This probe counts compiled declarations by
originating module, including generated theorems. It checks coverage of the
existing one-name-per-line audit and reports exact axiom sets by declaration kind.
Each distinct project name is audited once in the imported environment.
The reference list never selects which names to audit. Direct project axioms and dependencies outside the allowed set fail
the command.
-/

open Lean

set_option maxHeartbeats 0 in
run_cmd do
  let allowed : List Name := [``propext, ``Classical.choice, ``Quot.sound]
  let mut checkedCount : Nat := 0
  let mut independentCount : Nat := 0
  -- Generate each subset in policy order, including those with zero uses.
  let subsets : List (List Name) := allowed.foldl
    (fun sets ax => sets ++ sets.map (fun xs => xs ++ [ax])) [[]]
  let mut rows : List (Option (List Name) × Bool) := []
  let mut violations : Nat := 0
  let env ← getEnv
  let names := env.header.moduleNames
  let data := env.header.moduleData
  unless names.size == data.size do
    throwError "Imported module names and data have different lengths"
  let mut modules : Nat := 0
  let mut declarations : Nat := 0
  let mut inventory : Std.HashSet String := {}
  let mut theorems : Std.HashSet Name := {}
  let mut seen : Std.HashSet Name := {}
  let mut repeats : Nat := 0
  let mut theoremEntries : Nat := 0
  let mut projectAxioms : Array Name := #[]
  for modName in names, modData in data do
    if (`StandingWave).isPrefixOf modName then
      modules := modules + 1
      declarations := declarations + modData.constants.size
      for info in modData.constants do
        -- Count all module entries and flag direct axioms before deduplication.
        match info with
        | .thmInfo thm =>
          theoremEntries := theoremEntries + 1
          theorems := theorems.insert thm.name
        | .axiomInfo ax => projectAxioms := projectAxioms.push ax.name
        | _ => pure ()
        -- collectAxioms resolves a Name in the shared environment.
        if seen.contains info.name then
          repeats := repeats + 1
          continue
        seen := seen.insert info.name
        inventory := inventory.insert info.name.toString
        let axiomsUsed ← Lean.collectAxioms info.name
        checkedCount := checkedCount + 1
        if axiomsUsed.isEmpty then
          independentCount := independentCount + 1
        let before := violations
        for ax in axiomsUsed do
          unless allowed.contains ax do
            violations := violations + 1
            logError m!"{modName} / {info.name} depends on unapproved axiom {ax}"
        -- One row per declaration, even when several axioms violate policy.
        let key := if violations == before then
            some (allowed.filter (fun ax => axiomsUsed.contains ax))
          else none
        let isThm := match info with
          | .thmInfo _ => true
          | _ => false
        rows := (key, isThm) :: rows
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
  logInfo m!"Compiled entries: {declarations}, theorem entries: {theoremEntries}"
  logInfo m!"Distinct names: {seen.size}, distinct theorem names: {theorems.size}"
  logInfo m!"Repeated entries: {repeats}, of which theorems: {theoremEntries - theorems.size}"
  logInfo m!"Reference entries found as declarations: {selected.size - missing}/{selected.size}"
  logInfo m!"Direct project axiom declarations: {projectAxioms.size}"
  for ax in projectAxioms do
    logError m!"Direct project axiom: {ax}"
  let mut reported : Nat := 0
  let mut reportedTheorems : Nat := 0
  for key in (subsets.map some ++ [none]) do
    let group := rows.filter (fun row => row.1 == key)
    let thms := (group.filter (fun row => row.2)).length
    let others := group.length - thms
    let label := match key with
      | some [] => "No axioms"
      | some xs => String.intercalate " + " (xs.map (fun ax => ax.toString))
      | none => "Unapproved dependencies"
    logInfo m!"{label}: {group.length} total ({thms} theorems, {others} other)"
    reported := reported + group.length
    reportedTheorems := reportedTheorems + thms
  if reported != checkedCount || reportedTheorems != theorems.size then
    throwError "Axiom distribution does not match the number of checks"
  logInfo m!"Axiom checks: {checkedCount}, with no axioms: {independentCount}"
  logInfo m!"Unapproved declaration-axiom pairs: {violations}"
  if checkedCount != seen.size || checkedCount + repeats != declarations then
    throwError "Distinct checks and repeated entries do not reconcile"
  if violations != 0 || !projectAxioms.isEmpty then
    throwError "StandingWave axiom audit failed"
  if missing != 0 then
    throwError "Some reference declarations were absent from the project inventory"
  logInfo "StandingWave axiom audit passed."
