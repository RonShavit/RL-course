"""
Exercise 4 — POMDP / POMCP for the Box-Pushing environment.
===========================================================

Full implementation: observation function, rejection-sampling particle filter,
POMCP with UCB1, and the 30-run experiment harness.

Action space
------------
The planner reasons in the assignment's four directional moves (up/down/left/
right); one planner action is "turn to face the direction, then move one cell",
and one planner action is one reported step. The environment itself only offers
{rotate-left, rotate-right, forward}, so execute_macro() translates. The turns
are synchronized across agents (agents that finish turning early are omitted
from the action dict, which the environment treats as a no-op) because a heavy
box only moves when both robots issue `forward` on the same environment step.

Contents
--------
  GridModel / State   static board knowledge + hashable world state
  observe()           THE OBSERVATION FUNCTION, variants A ("north") and B
                      ("egocentric", the default; see the report for why)
  generative_step()   G(s,a) -> (s', o, r, done); mirrors the real environment
                      and is verified against it by --selftest
  update_particles()  unweighted rejection sampling + reinvigoration
  POMCP               UCB1 tree search over the particle filter, with an
                      enforced per-decision time budget
  run_experiment()    n runs x time budgets x scenarios -> CSV + Markdown table

Hyper-parameters actually used (report section 3)
-------------------------------------------------
  particles         500        (300 also works; depletion never observed once
                                the belief collapses, which happens on step 1)
  c (UCB1)          1.0        applied to a value range normalised per node
  max_depth         30         search / rollout horizon (one action = one cell)
  gamma             0.95
  rollout           random playout closed with a heuristic leaf value
  rollout_depth     0          heuristic evaluated at the expanded node

Two non-obvious things, both found by debugging and both worth a sentence in
the report's discussion:

  1. The rollout heuristic must be MONOTONE along the intended solution. Two
     earlier versions dropped in value right after a correct push (once across
     boxes, once across a corner in a single box's path) and the planner
     responded by standing still forever. See _heuristic_value.
  2. UCB's exploration term must be scaled to the value range at the node.
     Values here are discounted leaf estimates that range from ~0.4 (single
     agent, one box left) down to ~0.01 (two robots, three boxes left); a fixed
     c=1 bonus swamps the latter and reduces UCB to uniform random selection.
     See _ucb_select.

Run:
    python3 -m exercises.ex4.pomcp_box_push --selftest
    python3 -m exercises.ex4.pomcp_box_push --runs 30 --budgets 1 20

Set POMCP_IMPLEMENTED = False for a uniform-random baseline (useful as a
control column in the results table).
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import os
import random
import statistics
import time
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from environment.stochastic_env import StochasticMultiAgentBoxPushEnv

# ---------------------------------------------------------------------------
# Constants / hyper-parameters
# ---------------------------------------------------------------------------

# MiniGrid direction encoding: 0=right, 1=down, 2=left, 3=up.
DIR_TO_VEC: Tuple[Tuple[int, int], ...] = ((1, 0), (0, 1), (-1, 0), (0, -1))

# Primitive actions of the environment (per agent).
# Primitive actions the ENVIRONMENT accepts.
ACT_LEFT, ACT_RIGHT, ACT_FORWARD = 0, 1, 2
PRIMITIVE_ACTIONS = (ACT_LEFT, ACT_RIGHT, ACT_FORWARD)

# Actions the PLANNER reasons about, as defined by the assignment: four
# directional moves. One planner action = turn to face the direction, then move
# one cell. The turns are deterministic and free (they change nothing about the
# world), so the whole macro carries exactly the 0.8 / 0.1 / 0.1 noise of a
# single move, and one planner action == one reported step.
MOVE_ACTIONS = (0, 1, 2, 3)          # indexes DIR_TO_VEC: right, down, left, up

MOVE_SUCCESS_PROB = 0.8   # must match StochasticMultiAgentBoxPushEnv
PUSH_SUCCESS_PROB = 0.8

GAMMA = 0.99
GOAL_REWARD = 1.0
STEP_COST = 0.0           # optional shaping; keep 0.0 to match the environment

# --- Observation variant -----------------------------------------------------
# "egocentric" = variant B (3x3 window centred on the agent)      <-- recommended
# "north"      = variant A (3x3 window one row north of the agent)
OBS_MODE = "egocentric"

# Cell codes used inside an observation window.
C_WALL, C_FREE, C_GOAL, C_SMALL, C_HEAVY, C_AGENT = "#", ".", "G", "B", "C", "A"

# Set to False to fall back to a uniform random policy (useful as a baseline
# for the report: it shows how much of the performance comes from POMCP).
POMCP_IMPLEMENTED = True

DEFAULT_MAPS: Dict[str, List[str]] = {
    # Single-agent scenario
    "single": [
        "WWWWWWWW",
        "W  A   W",
        "W B    W",
        "W    B W",
        "W     GW",
        "W  G   W",
        "WWWWWWWW",
    ],
    # Two-robot scenario, small board (the map from visualize_plan.py):
    # 2 small boxes, 1 heavy box that requires a joint push, 3 goals.
    # Tight enough that the 3x3 window pins the robots down on the very first
    # observation, so this map isolates coordination from localisation.
    "dual_s": [
        "WWWWWWWW",
        "W  AA  W",
        "W B C  W",
        "W      W",
        "W   B  W",
        "W G G GW",
        "WWWWWWWW",
    ],
    # Two-robot scenario, large board: same piece count, wide open interior.
    #
    # Built so the belief does NOT collapse on the first observation. The wide
    # featureless interior means many cells share the same all-free 3x3 window:
    # the joint prior is 137^2 = 18,769 hypotheses and the first observation
    # still leaves ~3,200 of them alive (the small map drops straight to 1).
    # A robot has to reach a wall, a box
    # or a goal before it is localised (~6 actions). Boxes and goals sit in rows
    # near the edges precisely so they do not disambiguate the middle.
    #
    # Use more particles here (2000+): with 500 the initial belief barely covers
    # the prior and the filter leans on reinvigoration for the first few steps.
    "dual_l": [
        "WWWWWWWWWWWWWWWW",
        "W              W",
        "W              W",
        "W   A      A   W",
        "W              W",
        "W              W",
        "W              W",
        "W   B  C  B    W",
        "W              W",
        "W              W",
        "W  G   G   G   W",
        "WWWWWWWWWWWWWWWW",
    ],
}


# ---------------------------------------------------------------------------
# Static board knowledge
# ---------------------------------------------------------------------------


class GridModel:
    """Everything about the board that is known to the agent and never changes."""

    def __init__(self, ascii_map: Sequence[str]):
        self.ascii_map = list(ascii_map)
        self.height = len(self.ascii_map)
        self.width = len(self.ascii_map[0])

        self.walls = set()
        self.goals: List[Tuple[int, int]] = []
        self.free_cells: List[Tuple[int, int]] = []
        self.init_boxes: List[Tuple[int, int, str]] = []
        self.init_agents: List[Tuple[int, int]] = []

        for y, row in enumerate(self.ascii_map):
            for x, ch in enumerate(row):
                if ch == "W":
                    self.walls.add((x, y))
                    continue
                self.free_cells.append((x, y))
                if ch == "G":
                    self.goals.append((x, y))
                elif ch == "B":
                    self.init_boxes.append((x, y, "small"))
                elif ch == "C":
                    self.init_boxes.append((x, y, "heavy"))
                elif ch == "A":
                    self.init_agents.append((x, y))

        self.goals = sorted(self.goals)
        self.n_agents = len(self.init_agents)

    def is_wall(self, x: int, y: int) -> bool:
        """Out-of-bounds counts as a wall."""
        if not (0 <= x < self.width and 0 <= y < self.height):
            return True
        return (x, y) in self.walls

    def spawnable_cells(self) -> List[Tuple[int, int]]:
        """Free cells an agent could initially occupy (not walls, not boxes)."""
        boxed = {(bx, by) for bx, by, _ in self.init_boxes}
        return [c for c in self.free_cells if c not in boxed]


# ---------------------------------------------------------------------------
# State representation
# ---------------------------------------------------------------------------


class State(NamedTuple):
    """Hashable full world state.

    agents: tuple of (x, y, dir) per agent, ordered like env.possible_agents.
            Only the (x, y) part is hidden from the agent; `dir` is fully known
            because rotations are deterministic and the initial dir is fixed.
    boxes : sorted tuple of (x, y, size) with size in {"small", "heavy"}.
            Fully observable per the assignment, but kept inside the state so
            the generative model can roll it forward during simulation.
    """

    agents: Tuple[Tuple[int, int, int], ...]
    boxes: Tuple[Tuple[int, int, str], ...]


def box_at(state: State, pos: Tuple[int, int]) -> Optional[str]:
    for bx, by, size in state.boxes:
        if (bx, by) == pos:
            return size
    return None


def blocked(grid: GridModel, state: State, pos: Tuple[int, int]) -> bool:
    """A cell blocks movement iff it is a wall or holds a box.

    NOTE: agents do NOT block each other — the environment removes all agent
    sprites from the grid at the start of step(), so two agents may share a cell
    (this is exactly what the joint heavy-box push relies on).
    """
    return grid.is_wall(*pos) or box_at(state, pos) is not None


def is_terminal(grid: GridModel, state: State) -> bool:
    """Terminal iff every goal cell is covered by a box."""
    if not grid.goals:
        return False
    box_cells = {(bx, by) for bx, by, _ in state.boxes}
    return all(g in box_cells for g in grid.goals)


# ---------------------------------------------------------------------------
# THE OBSERVATION FUNCTION  (implemented — variants A and B)
# ---------------------------------------------------------------------------


def _cell_code(grid: GridModel, state: State, pos: Tuple[int, int], self_idx: int) -> str:
    """Deterministic symbol for one cell of an observation window."""
    x, y = pos
    if grid.is_wall(x, y):
        return C_WALL
    size = box_at(state, pos)
    if size == "small":
        return C_SMALL
    if size == "heavy":
        return C_HEAVY
    for j, (ax, ay, _d) in enumerate(state.agents):
        if j != self_idx and (ax, ay) == pos:
            return C_AGENT
    if pos in grid.goals:
        return C_GOAL
    return C_FREE


def observe_agent(grid: GridModel, state: State, idx: int, mode: str = OBS_MODE) -> Tuple[str, ...]:
    """3x3 window for a single agent, flattened row-major into a 9-tuple.

    mode == "egocentric" (variant B): window centred on the agent, i.e. cells
        (x+dx, y+dy) for dx,dy in {-1,0,1}. Index 4 is the agent's own cell.
    mode == "north" (variant A): window centred one cell north of the agent,
        i.e. rows y-2..y and columns x-1..x+1, independent of the agent's dir.

    The window is a fixed compass window in BOTH variants — it is never rotated
    with the agent's facing direction, and it is deterministic given the state:
        O(o | s', a) = 1  iff  o == observe(s'),  else 0.
    """
    x, y, _d = state.agents[idx]
    cy = y if mode == "egocentric" else y - 1
    if mode not in ("egocentric", "north"):
        raise ValueError(f"unknown observation mode: {mode!r}")
    return tuple(
        _cell_code(grid, state, (x + dx, cy + dy), idx)
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
    )


def observe(grid: GridModel, state: State, mode: str = OBS_MODE) -> Tuple[Tuple[str, ...], ...]:
    """Joint observation: one 3x3 window per agent. Hashable, comparable with ==."""
    return tuple(observe_agent(grid, state, i, mode) for i in range(len(state.agents)))


def render_window(win: Tuple[str, ...]) -> str:
    """Pretty-print a 9-tuple window (debugging aid)."""
    return "\n".join("".join(win[r * 3:(r + 1) * 3]) for r in range(3))


# ---------------------------------------------------------------------------
# Generative model  G(s, a) -> (s', o, r, done)
# ---------------------------------------------------------------------------


def generative_step(
    grid: GridModel,
    state: State,
    joint_action: Tuple[int, ...],
    rng: random.Random,
    mode: str = OBS_MODE,
    with_obs: bool = True,
) -> Tuple[State, Optional[Tuple[Tuple[str, ...], ...]], float, bool]:
    """Simulate one environment step. Mirrors StochasticMultiAgentBoxPushEnv.step().

    with_obs=False skips building the observation (it is never used inside a
    rollout) — this is worth roughly 30% of the simulation throughput.

    Order of resolution (identical to the environment):
      1. each agent turns to face its requested direction (deterministic);
      2. movement intents are collected;
      3. heavy-box joint pushes are resolved (>=2 agents, same origin cell,
         same direction, destination free) with probability PUSH_SUCCESS_PROB;
      4. remaining forward intents are resolved individually:
           - box in front  -> push (0.8) if the cell behind the box is free,
           - otherwise     -> move with 0.8 / 0.1 / 0.1 directional noise.
    """
    agents = [list(a) for a in state.agents]
    boxes = {(bx, by): size for bx, by, size in state.boxes}

    def cell_blocked(pos: Tuple[int, int]) -> bool:
        return grid.is_wall(*pos) or pos in boxes

    # --- 1+2: face the requested direction, then intend to move -------------
    # Turning is deterministic and part of the same action, so every agent
    # always ends up with a movement intent.
    intents: Dict[int, Dict] = {}
    for i, d in enumerate(joint_action):
        x, y, _old = agents[i]
        agents[i][2] = d
        vec = DIR_TO_VEC[d]
        intents[i] = {"target": (x + vec[0], y + vec[1]), "dir": d, "vec": vec}

    # --- 3: heavy-box joint pushes ------------------------------------------
    heavy_groups: Dict[Tuple[int, int], List[int]] = {}
    for i, it in intents.items():
        if boxes.get(it["target"]) == "heavy":
            heavy_groups.setdefault(it["target"], []).append(i)

    for box_pos, pushers in heavy_groups.items():
        if len(pushers) >= 2:
            origins = {(agents[i][0], agents[i][1]) for i in pushers}
            dirs = {intents[i]["dir"] for i in pushers}
            if len(origins) == 1 and len(dirs) == 1:
                vec = DIR_TO_VEC[next(iter(dirs))]
                dest = (box_pos[0] + vec[0], box_pos[1] + vec[1])
                if not cell_blocked(dest) and rng.random() < PUSH_SUCCESS_PROB:
                    del boxes[box_pos]
                    boxes[dest] = "heavy"
                    for i in pushers:
                        agents[i][0], agents[i][1] = box_pos
        for i in pushers:                      # intent consumed either way
            intents.pop(i, None)

    # --- 4: individual forward actions --------------------------------------
    for i, it in intents.items():
        x, y, _d = agents[i]
        target, vec = it["target"], it["vec"]

        if boxes.get(target) == "small":
            behind = (target[0] + vec[0], target[1] + vec[1])
            if not cell_blocked(behind) and rng.random() < PUSH_SUCCESS_PROB:
                del boxes[target]
                boxes[behind] = "small"
                agents[i][0], agents[i][1] = target
        elif not cell_blocked(target):
            # Directional noise: 0.8 intended, 0.1 each 90-degree deviation.
            r = rng.random()
            if r < MOVE_SUCCESS_PROB:
                actual_dir = it["dir"]
            elif r < MOVE_SUCCESS_PROB + (1 - MOVE_SUCCESS_PROB) / 2:
                actual_dir = (it["dir"] - 1) % 4
            else:
                actual_dir = (it["dir"] + 1) % 4
            avec = DIR_TO_VEC[actual_dir]
            dest = (x + avec[0], y + avec[1])
            if not cell_blocked(dest):
                agents[i][0], agents[i][1] = dest
        # else: wall / heavy box in front -> no-op

    next_state = State(
        agents=tuple(tuple(a) for a in agents),
        boxes=tuple(sorted((bx, by, s) for (bx, by), s in boxes.items())),
    )
    done = is_terminal(grid, next_state)
    reward = (GOAL_REWARD if done else 0.0) - STEP_COST
    obs = observe(grid, next_state, mode) if with_obs else None
    return next_state, obs, reward, done


def joint_actions(n_agents: int) -> List[Tuple[int, ...]]:
    """Joint action space: 4^n_agents directional moves (4 for one robot, 16 for
    two). Each component is a direction index into DIR_TO_VEC."""
    return list(itertools.product(MOVE_ACTIONS, repeat=n_agents))


# ---------------------------------------------------------------------------
# Particle filter  (belief state)
# ---------------------------------------------------------------------------


def init_uniform_particles(
    grid: GridModel, n_particles: int, rng: random.Random, init_dir: int = 1
) -> List[State]:
    """Uniform prior: agent positions spread over all free (box-less) cells.

    Box positions are known, so every particle starts with the true box layout.
    `init_dir` is the direction the environment assigns on reset (1 = down).
    """
    cells = grid.spawnable_cells()
    boxes = tuple(sorted(grid.init_boxes))
    particles: List[State] = []
    for _ in range(n_particles):
        if grid.n_agents == 1:
            poses = [rng.choice(cells)]
        else:
            poses = rng.sample(cells, grid.n_agents)   # distinct cells on reset
        particles.append(
            State(agents=tuple((x, y, init_dir) for x, y in poses), boxes=boxes)
        )
    return particles


def resync_boxes(particles: List[State], true_boxes: Tuple[Tuple[int, int, str], ...]) -> List[State]:
    """Box positions are fully observable — overwrite them in every particle."""
    return [State(agents=p.agents, boxes=true_boxes) for p in particles]


def update_particles(
    grid: GridModel,
    particles: List[State],
    joint_action: Tuple[int, ...],
    real_obs: Tuple[Tuple[str, ...], ...],
    n_particles: int,
    rng: random.Random,
    mode: str = OBS_MODE,
    max_attempts_factor: int = 100,
    stats: Optional[Dict[str, float]] = None,
) -> List[State]:
    """Unweighted rejection-sampling belief update (Silver & Veness 2010).

    Step 1 — rejection sampling. Draw s ~ Uniform(belief), push it through the
    generative model, and keep the successor only if the simulated observation
    is *identical* to the real one. Because O(o|s',a) is deterministic, the
    equality test is exactly the likelihood weight, so the accepted states are
    unbiased samples from the posterior. Attempts are capped at
    n_particles * max_attempts_factor so a step can never hang.

    Step 2 — depletion handling. A deterministic observation function makes the
    rejection rate high, and after an unlikely 0.1-deviation move it is possible
    that *no* particle can reproduce the real observation, emptying the filter.
    We then reinvigorate: enumerate the states that are consistent with the
    observation directly from the known map (states_consistent_with) and refill
    from them. This exploits the fact that walls, goals and boxes are fully
    known — only the agent's position is hidden — so the consistent set is
    exactly the support of the posterior after a perfect sensor reading.

    Always returns exactly `n_particles` states.
    """
    max_attempts = n_particles * max_attempts_factor
    new: List[State] = []
    attempts = 0

    while len(new) < n_particles and attempts < max_attempts:
        attempts += 1
        s = rng.choice(particles)
        s2, o, _r, _done = generative_step(grid, s, joint_action, rng, mode)
        if o == real_obs:
            new.append(s2)

    n_accepted = len(new)
    if n_accepted < n_particles:
        # --- reinvigoration -------------------------------------------------
        # Box layout after the step: taken from an accepted successor when we
        # have one (run_episode re-syncs the true layout right afterwards
        # anyway, since boxes are fully observable).
        boxes = new[0].boxes if new else particles[0].boxes
        dirs = _dirs_after(particles[0], joint_action)
        candidates = states_consistent_with(grid, real_obs, boxes, dirs, mode)
        if candidates:
            while len(new) < n_particles:
                new.append(rng.choice(candidates))
        elif new:
            # Should not happen; duplicate what survived rather than crash.
            while len(new) < n_particles:
                new.append(rng.choice(new))
        else:
            # Total failure (usually a mismatch between the model and the real
            # environment) — restart from the uniform prior and keep going.
            new = init_uniform_particles(grid, n_particles, rng)

    if stats is not None:
        stats["attempts"] = attempts
        stats["accept_rate"] = n_accepted / max(1, attempts)
        stats["reinvigorated"] = n_particles - n_accepted

    return new


def _dirs_after(state: State, joint_action: Tuple[int, ...]) -> Tuple[int, ...]:
    """Agent headings after `joint_action`. With directional macro-actions the
    heading is simply the action taken, identically in every particle."""
    return tuple(joint_action)


def _placeholder_filter(
    grid: GridModel,
    particles: List[State],
    joint_action: Tuple[int, ...],
    real_obs,
    n_particles: int,
    rng: random.Random,
    mode: str = OBS_MODE,
) -> List[State]:
    """NOT A VALID BELIEF UPDATE — plumbing test only (--dry-run).

    Propagates particles through the generative model and ignores the
    observation entirely, so the belief never actually narrows. It exists only
    so you can smoke-test the loop, the timing and the CSV output before
    update_particles() is written. Never use it for reported results.
    """
    out = []
    for _ in range(n_particles):
        s = rng.choice(particles)
        s2, _o, _r, _d = generative_step(grid, s, joint_action, rng, mode)
        out.append(s2)
    return out


def states_consistent_with(
    grid: GridModel,
    real_obs: Tuple[Tuple[str, ...], ...],
    boxes: Tuple[Tuple[int, int, str], ...],
    agent_dirs: Tuple[int, ...],
    mode: str = OBS_MODE,
) -> List[State]:
    """All world states whose observation equals `real_obs` (exhaustive enumeration).

    Cheap on these small boards and very useful for reinvigoration and for the
    self-test. For n agents this enumerates |free|^n candidates — fine for n<=2.
    """
    boxed = {(bx, by) for bx, by, _ in boxes}
    cells = [c for c in grid.free_cells if c not in boxed]
    out: List[State] = []
    for combo in itertools.product(cells, repeat=len(agent_dirs)):
        cand = State(
            agents=tuple((x, y, d) for (x, y), d in zip(combo, agent_dirs)),
            boxes=boxes,
        )
        if observe(grid, cand, mode) == real_obs:
            out.append(cand)
    return out


def belief_summary(particles: List[State], true_state: State) -> Dict[str, float]:
    """Diagnostics: how tight and how correct is the belief right now?"""
    counts: Dict[Tuple[Tuple[int, int], ...], int] = {}
    for p in particles:
        key = tuple((x, y) for x, y, _ in p.agents)
        counts[key] = counts.get(key, 0) + 1
    truth = tuple((x, y) for x, y, _ in true_state.agents)
    mode_key = max(counts, key=counts.get)
    err = sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(mode_key, truth)) / len(truth)
    return {
        "n_distinct": float(len(counts)),
        "p_true": counts.get(truth, 0) / max(1, len(particles)),
        "mode_error": float(err),
    }


def top_belief_states(
    particles: List[State],
    k: int = 6,
    true_state: Optional[State] = None,
) -> str:
    """The `k` most likely agent-position hypotheses in the belief, formatted.

    Particles are grouped by agent positions (headings are deterministic and so
    carry no information). Shows fewer than `k` lines when the belief holds
    fewer distinct hypotheses, and marks the true one when it is supplied.
    """
    counts: Dict[Tuple[Tuple[int, int], ...], int] = {}
    for p in particles:
        key = tuple((x, y) for x, y, _ in p.agents)
        counts[key] = counts.get(key, 0) + 1

    total = max(1, len(particles))
    truth = (
        tuple((x, y) for x, y, _ in true_state.agents) if true_state is not None else None
    )
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]

    lines = [f"  top {len(ranked)} of {len(counts)} hypotheses:"]
    for rank, (key, n) in enumerate(ranked, 1):
        where = " ".join(f"a{i}=({x},{y})" for i, (x, y) in enumerate(key))
        mark = "  <- true" if truth is not None and key == truth else ""
        lines.append(f"    {rank}. p={n / total:.3f}  {where}{mark}")
    if truth is not None and truth not in dict(ranked):
        p_true = counts.get(truth, 0) / total
        lines.append(f"    (true state p={p_true:.3f}, outside the top {len(ranked)})")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# POMCP
# ---------------------------------------------------------------------------


class Node:
    """History node h: statistics over the belief reached by that history."""

    __slots__ = ("N", "children", "particles")

    def __init__(self) -> None:
        self.N: int = 0                              # N(h)
        self.children: Dict[Tuple[int, ...], "ActionNode"] = {}
        self.particles: List[State] = []             # belief attached to h


class ActionNode:
    """History-action node ha: visit count and mean return."""

    __slots__ = ("N", "V", "children")

    def __init__(self) -> None:
        self.N: int = 0                              # N(h, a)
        self.V: float = 0.0                          # V(h, a), running mean
        self.children: Dict[Tuple[Tuple[str, ...], ...], Node] = {}


class POMCP:
    def __init__(
        self,
        grid: GridModel,
        rng: random.Random,
        gamma: float = GAMMA,
        c: float = 1.0,
        max_depth: int = 30,
        mode: str = OBS_MODE,
        rollout: str = "heuristic",
        rollout_depth: Optional[int] = None,
        max_node_particles: int = 1000,
    ) -> None:
        self.grid = grid
        self.rng = rng
        self.gamma = gamma
        self.c = c
        self.max_depth = max_depth
        self.mode = mode
        self.rollout_kind = rollout
        # MM (matching only) vs EMM (matching + linear conflicts).
        self.use_linear_conflicts = (rollout == "emm")
        # Random steps taken before the leaf heuristic is applied. A long random
        # walk destroys the information the heuristic carries, so with the
        # heuristic we evaluate immediately (0) by default; with rollout="random"
        # we must play all the way out, since only a terminal state pays off.
        # MM/EMM contain no agent-position term (Sokoban counts pushes, not the
        # man's moves), so their value is FLAT while the robots walk and only
        # moves when a box does. Evaluating at depth 0 therefore gives UCB
        # nothing to rank by and the tree never grows deep enough to find a
        # push. They need a real playout to convert agent movement into box
        # movement, exactly like rollout="random".
        self.rollout_depth = (
            rollout_depth if rollout_depth is not None
            else (max_depth if rollout in ("random", "mm", "emm") else 0)
        )
        self.max_node_particles = max_node_particles
        self.actions = joint_actions(grid.n_agents)
        self.n_simulations_last = 0
        # Pre-computed distance field per goal (BFS over free cells), used by
        # the leaf heuristic. Walls are static, so this is done once.
        self._dist = {g: self._bfs(g) for g in grid.goals}
        # Naive push distances for the MM heuristic (Junghanns & Schaeffer),
        # computed once per goal. Distinct from self._bfs: a push is only legal
        # if the pusher has somewhere to stand, so these fields are the real
        # single-stone solution costs rather than plain grid distances.
        self._push_dist = {g: self._push_bfs(g) for g in grid.goals}

    # -- public API ---------------------------------------------------------

    def plan(self, particles: List[State], time_budget: float) -> Tuple[int, ...]:
        """Run simulations until `time_budget` seconds elapse, return the best action.

        The budget is enforced HERE, inside the search loop — not as a comment.
        The clock is checked every simulation, and a simulation is a bounded
        walk of at most max_depth generative steps, so the overshoot is one
        simulation's worth of work (sub-millisecond on these boards).
        """
        if not POMCP_IMPLEMENTED:
            self.n_simulations_last = 0
            return self.rng.choice(self.actions)      # random-policy fallback

        root = Node()
        root.particles = list(particles)
        deadline = time.monotonic() + time_budget
        sims = 0
        while time.monotonic() < deadline:
            s = self.rng.choice(particles)
            self._simulate(s, root, depth=0)
            sims += 1
        self.n_simulations_last = sims

        # Greedy over the root's estimated action values, ties broken at random.
        # Without random tie-breaking an all-zero value function (e.g. a random
        # rollout that never reaches the goal) would make every decision return
        # self.actions[0] and the robots would march into the same wall forever.
        best: List[Tuple[int, ...]] = []
        best_v = -math.inf
        for a in self.actions:
            an = root.children.get(a)
            v = an.V if an is not None and an.N > 0 else -math.inf
            if v > best_v + 1e-12:
                best, best_v = [a], v
            elif v > best_v - 1e-12:
                best.append(a)
        return self.rng.choice(best) if best else self.rng.choice(self.actions)

    # -- tree policy --------------------------------------------------------

    def _ucb_select(self, node: Node) -> Tuple[int, ...]:
        """UCB1: argmax_a  V(h,a) + c * sqrt( log N(h) / N(h,a) ).

        Every untried action is played once before the bonus starts to matter;
        ties among untried actions are broken at random so the search does not
        inherit a fixed action ordering.
        """
        if not node.children:
            for a in self.actions:
                node.children[a] = ActionNode()

        untried = [a for a in self.actions if node.children[a].N == 0]
        if untried:
            return self.rng.choice(untried)

        log_n = math.log(max(node.N, 1))
        values = [node.children[a].V for a in self.actions]
        # Scale the exploration term to the value range actually seen at this
        # node. Returns here are heuristic leaf values discounted over a long
        # horizon, so they can sit anywhere between ~0.4 (single agent, one box
        # left) and ~0.01 (two robots, three boxes left). A fixed c=1 bonus
        # completely swamps the latter and turns UCB into uniform random
        # selection — which is precisely why the two-robot runs looked like the
        # planner was doing nothing. Normalising keeps c ~ 1 meaningful on any
        # map, and c stays the tunable knob required by the assignment.
        #
        # The floor matters: with rollout="random" on a sparse-reward map every
        # value is 0.0, the spread is 0, and without a floor the bonus vanishes
        # and the search stops exploring altogether (it would then re-select the
        # same action forever). Falling back to a fraction of the reward range
        # makes UCB degrade gracefully to visit-balancing in that case.
        spread = max(values) - min(values)
        scale = max(spread, abs(max(values)) * 0.1, GOAL_REWARD * 0.01)

        best: List[Tuple[int, ...]] = []
        best_score = -math.inf
        for a in self.actions:
            an = node.children[a]
            score = an.V + self.c * scale * math.sqrt(log_n / an.N)
            if score > best_score + 1e-12:
                best, best_score = [a], score
            elif score > best_score - 1e-12:
                best.append(a)
        # Ties are broken at random: when all values are equal (a sparse-reward
        # rollout, or simply early in the search) a deterministic argmax would
        # always return the same action and the tree would grow down one branch.
        return self.rng.choice(best)

    # -- simulation ---------------------------------------------------------

    def _simulate(self, state: State, node: Node, depth: int) -> float:
        """One POMCP trial: descend the tree with UCB, expand once, roll out."""
        if depth >= self.max_depth or is_terminal(self.grid, state):
            return 0.0

        action = self._ucb_select(node)
        an = node.children[action]
        s2, obs, r, done = generative_step(self.grid, state, action, self.rng, self.mode)

        if done:
            total = r
        else:
            child = an.children.get(obs)
            if child is None:
                # Leaving the tree: expand one node, then estimate by rollout.
                child = Node()
                an.children[obs] = child
                total = r + self.gamma * self._rollout(s2, depth + 1)
            else:
                total = r + self.gamma * self._simulate(s2, child, depth + 1)
            # Particles accumulate per history — this is how POMCP builds the
            # belief of every node for free.
            if len(child.particles) < self.max_node_particles:
                child.particles.append(s2)

        # Backpropagation: incremental means, no stored return lists.
        node.N += 1
        an.N += 1
        an.V += (total - an.V) / an.N
        return total

    def _rollout(self, state: State, depth: int) -> float:
        """Random playout to the horizon, closed with a heuristic leaf value.

        A uniformly random rollout almost never stumbles onto the goal on these
        boards (the reward is a single terminal 1.0), so with rollout="random"
        nearly every simulation returns 0 and UCB has nothing to rank actions
        by. Adding an admissible-style leaf estimate gives the search a usable
        gradient while keeping the rollout itself cheap and unbiased in shape.
        """
        s = state
        total, discount = 0.0, 1.0
        d = depth
        limit = min(self.max_depth, depth + self.rollout_depth)
        while d < limit:
            action = self.rng.choice(self.actions)
            s, _o, r, done = generative_step(
                self.grid, s, action, self.rng, self.mode, with_obs=False
            )
            total += discount * r
            discount *= self.gamma
            d += 1
            if done:
                return total
        if self.rollout_kind != "random":
            total += discount * self._heuristic_value(s, self.rollout_kind)
        
        return total

    # -- heuristics ---------------------------------------------------------

    def _bfs(self, source: Tuple[int, int]) -> Dict[Tuple[int, int], int]:
        """Shortest-path distances from `source` over free cells (ignoring boxes)."""
        dist = {source: 0}
        queue = [source]
        while queue:
            cur = queue.pop(0)
            for vec in DIR_TO_VEC:
                nxt = (cur[0] + vec[0], cur[1] + vec[1])
                if nxt not in dist and not self.grid.is_wall(*nxt):
                    dist[nxt] = dist[cur] + 1
                    queue.append(nxt)
        return dist

    def _push_bfs(self, goal: Tuple[int, int]) -> Dict[Tuple[int, int], int]:
        """Naive push distance from every cell to `goal`, as in Junghanns and
        Schaeffer's MM heuristic: the cost of solving an instance containing a
        single stone, i.e. ignoring all other boxes.

        Computed by a reverse BFS from the goal. A push carries the box from b
        to b+v with the pusher standing at b-v, so in reverse the predecessors
        of cell c are the cells c-v whose stand cell c-2v is also free. Cells
        that never appear are exactly the paper's dead squares with respect to
        this goal: a box there can never reach it.
        """
        dist = {goal: 0}
        queue = [goal]
        while queue:
            cur = queue.pop(0)
            for vec in DIR_TO_VEC:
                prev = (cur[0] - vec[0], cur[1] - vec[1])
                stand = (cur[0] - 2 * vec[0], cur[1] - 2 * vec[1])
                if prev in dist:
                    continue
                if self.grid.is_wall(*prev) or self.grid.is_wall(*stand):
                    continue
                dist[prev] = dist[cur] + 1
                queue.append(prev)
        return dist

    def _min_cost_matching(
        self,
        boxes: List[Tuple[int, int]],
        goals: List[Tuple[int, int]],
    ) -> Tuple[float, Dict[Tuple[int, int], Tuple[int, int]]]:
        """Exact minimum-cost matching of boxes to goals under push distances.

        The paper uses the Hungarian algorithm (O(k^3)); with a handful of boxes
        an exact bitmask DP over goals is simpler and just as fast. Returns
        (cost, box -> goal). Cost is inf when no box can reach some goal, which
        is the paper's deadlock condition.
        """
        n, m = len(boxes), len(goals)
        if m == 0:
            return 0.0, {}
        cost = [
            [self._push_dist[g].get(b, math.inf) for g in goals] for b in boxes
        ]
        full = (1 << m) - 1
        # dp[mask] = (cost, choices) after considering the first i boxes.
        dp: Dict[int, Tuple[float, Tuple[Tuple[int, int], ...]]] = {0: (0.0, ())}
        for i in range(n):
            nxt = dict(dp)                       # option: leave box i unmatched
            for mask, (c, choice) in dp.items():
                for j in range(m):
                    if mask & (1 << j) or cost[i][j] is math.inf:
                        continue
                    nm = mask | (1 << j)
                    nc = c + cost[i][j]
                    if nm not in nxt or nc < nxt[nm][0]:
                        nxt[nm] = (nc, choice + ((i, j),))
            dp = nxt
        if full not in dp:
            return math.inf, {}
        total, choice = dp[full]
        return total, {boxes[i]: goals[j] for i, j in choice}

    def _linear_conflicts(
        self,
        boxes: List[Tuple[int, int]],
        matching: Dict[Tuple[int, int], Tuple[int, int]],
    ) -> int:
        """Number of linear conflicts (each box counted in at most one).

        The paper's rule: two adjacent stones lying on each other's optimal path
        each need a detour, so the bound rises by two. Implemented in the
        strictly mutual form — box A's shortest push path runs through B's cell
        AND B's runs through A's — which is the case where the penalty is
        clearly sound. Backout conflicts are NOT implemented: they need the
        pusher's reachable component and articulation squares, which this
        environment does not expose.
        """
        used, conflicts = set(), 0
        for a in boxes:
            if a in used or a not in matching:
                continue
            for vec in DIR_TO_VEC:
                b = (a[0] + vec[0], a[1] + vec[1])
                if b in used or b not in matching:
                    continue
                fa, fb = self._push_dist[matching[a]], self._push_dist[matching[b]]
                a_wants_b = fa.get(b, math.inf) < fa.get(a, math.inf)
                b_wants_a = fb.get(a, math.inf) < fb.get(b, math.inf)
                if a_wants_b and b_wants_a:
                    used.update((a, b))
                    conflicts += 1
                    break
        return conflicts

    def _mm_value(self, state: State) -> float:
        """Junghanns & Schaeffer's MM / EMM heuristic (Pereira et al. 2015, 1.1.3).

        A lower bound on the number of PUSHES still required: relax the rule
        that a box can block another, take each box's single-box distance to
        each goal, and take the minimum-cost perfect matching between boxes and
        goals. Optionally add 2 per linear conflict (that is EMM).

        Unlike the hand-tuned heuristic in _heuristic_value this bound is
        admissible for the push objective — but note two consequences for POMCP:

        * It ignores the agents entirely, because Sokoban counts pushes and not
          the man's moves. The value is therefore FLAT while the robots walk,
          and only changes when a box moves. The search gets no gradient for
          approaching a box or for the rendezvous a heavy box requires.
        * It has no notion of a heavy box needing two pushers.

        Both are faithful to the source; they are limitations of applying a
        push-count bound to an objective that counts agent actions.
        """
        boxes = [(bx, by) for bx, by, _ in state.boxes]
        goals = list(self.grid.goals)
        if all(g in boxes for g in goals):
            return GOAL_REWARD

        pushes, matching = self._min_cost_matching(boxes, goals)
        if pushes is math.inf:
            return 0.0                       # deadlock: some goal unreachable
        if self.use_linear_conflicts:
            pushes += 2 * self._linear_conflicts(boxes, matching)
        return GOAL_REWARD * (self.gamma ** pushes)

    def _push_options(
        self, boxes: Dict[Tuple[int, int], str], box: Tuple[int, int], goal: Tuple[int, int]
    ) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
        """(stand cell, destination) for every push of `box` that moves it closer
        to `goal`, given the current box layout."""
        field = self._dist[goal]
        here = field.get(box, math.inf)
        out = []
        for vec in DIR_TO_VEC:
            stand = (box[0] - vec[0], box[1] - vec[1])
            dest = (box[0] + vec[0], box[1] + vec[1])
            if self.grid.is_wall(*stand) or stand in boxes:
                continue
            if self.grid.is_wall(*dest) or dest in boxes:
                continue
            if field.get(dest, math.inf) >= here:
                continue
            out.append((stand, dest))
        return out

    def _push_is_safe(
        self,
        boxes: Dict[Tuple[int, int], str],
        assignment: List[Tuple[Tuple[int, int], Tuple[int, int]]],
        moved: Tuple[int, int],
        dest: Tuple[int, int],
    ) -> bool:
        """Would moving `moved` to `dest` leave every other box with a legal push?"""
        after = {b: s for b, s in boxes.items() if b != moved}
        after[dest] = boxes[moved]
        for other, other_goal in assignment:
            if other == moved:
                continue
            if not self._push_options(after, other, other_goal):
                return False
        return True

    def _heuristic_value(self, state: State, kind: str) -> float:
        """Optimistic value of `state`: GOAL_REWARD discounted by an estimate of
        the number of actions still needed.

        The estimate greedily matches each uncovered goal to its nearest box and
        adds the cost of getting into position for the cheapest remaining
        sub-task. A heavy box costs BOTH agents' travel (they must occupy the
        same cell to push it), a small box only the nearest agent's — without
        this distinction the search has no gradient towards the joint push and
        the two robots never rendezvous. Costs are in planner actions, where one
        action moves one cell (turn + move), inflated somewhat because pushes
        only succeed 80% of the time.
        """
        if kind in ("mm", "emm"):
            return self._mm_value(state)

        boxes = {(bx, by): size for bx, by, size in state.boxes}
        uncovered = [g for g in self.grid.goals if g not in boxes]
        if not uncovered:
            return GOAL_REWARD

        free_boxes = [b for b in boxes if b not in self.grid.goals]
        if not free_boxes:
            return 0.0

        est, assignment = 0, []
        taken = set()
        for g in uncovered:
            field = self._dist[g]
            best_b, best_d = None, math.inf
            for b in free_boxes:
                if b in taken:
                    continue
                d = field.get(b, math.inf)
                if d < best_d:
                    best_b, best_d = b, d
            if best_b is None:
                # Fewer boxes than goals: the task cannot terminate at all. Score
                # the goals that CAN be covered rather than returning 0 for every
                # state — a flat value function makes every action tie, and the
                # planner then repeats one action forever (classically: both
                # robots pressing into a wall). This keeps the robots doing
                # something sensible on an unsatisfiable map.
                break
            if best_d is math.inf:
                return 0.0        # goal unreachable from this box
            taken.add(best_b)
            assignment.append((best_b, g))
            est += best_d
        if not assignment:
            return 0.0

        # Cost of getting into position, summed over EVERY remaining sub-task.
        #
        # Two things matter here and both were learned the hard way:
        #  * We aim at the actual *push cell* (the cell opposite the direction
        #    of travel), not at the box. For a heavy box this makes "both agents
        #    on the same cell" the attractor, which is the only configuration a
        #    joint push is legal from.
        #  * The cost is SUMMED over all sub-tasks rather than taken over the
        #    cheapest one. With a min, finishing the cheap sub-task exposes the
        #    expensive one, so the estimate got *worse* right after a successful
        #    push and the planner learned never to push. Summing makes the
        #    potential monotone: completing a sub-task always deletes its whole
        #    term, and approaching any sub-task always shrinks that term.
        # Cost weights. The relation between them is what matters, not their
        # absolute size: a push must always pay for the repositioning it forces.
        # After a push the agents end up behind the box, so if the path turns a
        # corner they must walk around it — with a heavy box that is paid twice.
        # PUSH_COST therefore has to exceed the largest plausible jump in the
        # walk term, otherwise the estimate drops right after a successful push
        # and the planner sits still (observed: with too small a PUSH_COST, H
        # fell from 0.440 to 0.324 across a correct push and the robots froze).
        # PUSH_COST is deliberately larger than the true cost of a push: it is
        # calibrated for monotonicity, not physical accuracy.
        PUSH_COST = 6.0        # per cell the box still has to travel
        SETUP_ACTIONS = 8.0    # fixed overhead per box still to be delivered
        WALK_COST = 1.0        # per cell an agent must walk to the push cell

        if kind == "simple":
            # Pure box-to-goal distance: the total number of cells the boxes
            # still have to travel, and nothing else. No agent-approach term, no
            # per-box setup overhead, no heavy-box weighting, no deadlock check.
            # Mapped onto the value scale the same way as the other heuristics,
            # so a state k pushes from the goal is worth gamma^k and terminal
            # states are worth GOAL_REWARD. Keeping every variant on one scale
            # matters because _simulate mixes leaf values with the terminal
            # reward in the same backup.
            est = sum(self._dist[goal].get(box, 0) for box, goal in assignment)
            return GOAL_REWARD * (self.gamma ** est)
        
        est_actions = 0.0
        for box, goal in assignment:
            size = boxes[box]
            options = self._push_options(boxes, box, goal)
            # Drop pushes that would strand another box (Sokoban-style deadlock):
            # on the default two-robot map, shoving the heavy box straight down
            # parks it on the only cell an agent could push the lower box from.
            safe = [
                (stand, dest)
                for stand, dest in options
                if self._push_is_safe(boxes, assignment, box, dest)
            ]
            options = safe or options
            approach = math.inf
            for stand, _dest in options:
                dists = sorted(
                    abs(ax - stand[0]) + abs(ay - stand[1]) for ax, ay, _d in state.agents
                )
                if size == "heavy":
                    cost = sum(dists[:2]) if len(dists) >= 2 else math.inf
                else:
                    cost = dists[0]
                approach = min(approach, cost)
            if approach is math.inf:
                # No progressing push for this box. Charge a large penalty
                # instead of returning 0.0: zeroing the whole state flattens the
                # value function and the search loses its gradient for the other
                # boxes too, which is how the planner ends up frozen.
                est_actions += 60.0
                continue
            field_dist = self._dist[goal].get(box, 0)
            est_actions += (
                PUSH_COST * field_dist + SETUP_ACTIONS + WALK_COST * approach
            )

        return GOAL_REWARD * (self.gamma ** est_actions)


# ---------------------------------------------------------------------------
# Bridge between the real environment and our state representation
# ---------------------------------------------------------------------------


def execute_macro(
    env: StochasticMultiAgentBoxPushEnv, joint_action: Tuple[int, ...]
) -> Tuple[bool, bool]:
    """Execute one planner action (a directional move per agent) in the real env.

    The environment only offers {rotate-left, rotate-right, forward}, so one
    planner action becomes: turn every agent to face its direction, then step
    them all forward together.

    The turns must be SYNCHRONIZED. Agents generally need different numbers of
    rotations (0, 1 or 2), and a heavy box only moves when both agents issue
    `forward` on the same environment step from the same cell. Executing each
    agent's rotations back-to-back would desynchronize them and the joint push
    would silently fail. We therefore pad: an agent that has finished turning is
    simply omitted from the action dict for the remaining rotation steps, which
    the environment treats as a no-op, and all agents then move forward on one
    final shared step.

    Rotations cannot move a box, so only the final forward step can terminate
    the episode. Returns (terminated, truncated) from that step.
    """
    seqs: List[List[int]] = []
    for i, name in enumerate(env.possible_agents):
        diff = (joint_action[i] - env.agent_dirs[name]) % 4
        if diff == 0:
            seqs.append([])
        elif diff == 1:
            seqs.append([ACT_RIGHT])
        elif diff == 3:
            seqs.append([ACT_LEFT])
        else:                       # 180 degrees: two turns, either way
            seqs.append([ACT_RIGHT, ACT_RIGHT])

    for k in range(max((len(q) for q in seqs), default=0)):
        turn = {
            name: seqs[i][k]
            for i, name in enumerate(env.possible_agents)
            if k < len(seqs[i])
        }
        if turn:
            env.step(turn)

    _obs, _rew, terminations, truncations, _info = env.step(
        {name: ACT_FORWARD for name in env.possible_agents}
    )
    return any(terminations.values()), any(truncations.values())


def world_to_ascii(
    grid: GridModel,
    state: State,
    particles: Optional[List[State]] = None,
) -> str:
    """Render a world state as an ASCII map.

        #  wall              B  small box        0/1  agent (index)
        .  free floor        C  heavy box        &    both agents on one cell
        G  goal              *  box on a goal    []   agent standing on a goal

    If `particles` is given, free cells the belief still considers possible are
    shaded by agent 0's marginal particle mass, ":" (low) through "@" (high).
    A plain "." means the belief has ruled that cell out, so the collapse of the
    belief is visible at a glance.
    """
    boxes = {(bx, by): size for bx, by, size in state.boxes}
    agents = {}
    for i, (ax, ay, _d) in enumerate(state.agents):
        agents.setdefault((ax, ay), []).append(i)

    mass: Dict[Tuple[int, int], float] = {}
    if particles:
        for p in particles:
            cell = (p.agents[0][0], p.agents[0][1])
            mass[cell] = mass.get(cell, 0.0) + 1.0 / len(particles)
    shades = ":-=+*#@"   # always visible: a shaded cell carries belief mass

    lines = []
    for y in range(grid.height):
        row = []
        for x in range(grid.width):
            pos = (x, y)
            if grid.is_wall(x, y):
                row.append("#")
            elif pos in agents:
                idx = agents[pos]
                row.append("&" if len(idx) > 1 else str(idx[0]))
            elif pos in boxes:
                row.append("*" if pos in grid.goals else
                           ("C" if boxes[pos] == "heavy" else "B"))
            elif pos in grid.goals:
                row.append("G")
            elif pos in mass:
                row.append(shades[min(int(mass[pos] * len(shades)), len(shades) - 1)])
            else:
                row.append(".")
        lines.append("".join(row))

    covered = sum(1 for g in grid.goals if g in boxes)
    header = " ".join(
        f"agent{i}=({ax},{ay},{'>v<^'[d]})" for i, (ax, ay, d) in enumerate(state.agents)
    )
    lines.append(f"{header}  goals {covered}/{len(grid.goals)}")
    if particles:
        distinct = len({tuple((a[0], a[1]) for a in p.agents) for p in particles})
        truth = tuple((a[0], a[1]) for a in state.agents)
        p_true = sum(
            1 for p in particles if tuple((a[0], a[1]) for a in p.agents) == truth
        ) / len(particles)
        lines.append(f"belief: {distinct} distinct hypotheses, P(true)={p_true:.2f}")
    return "\n".join(lines)


def print_world(
    env: StochasticMultiAgentBoxPushEnv,
    particles: Optional[List[State]] = None,
    title: str = "",
) -> None:
    """Print the environment's current state as an ASCII map.

    Reads the true state out of the environment, so this is a debugging /
    visualisation tool for the harness — never call it from the planner.
    """
    grid = GridModel(env.ascii_map)
    if title:
        print(title)
    print(world_to_ascii(grid, state_from_env(env), particles))


def state_from_env(env: StochasticMultiAgentBoxPushEnv) -> State:
    """ORACLE — harness only. The planner must NEVER call this.

    Used exclusively to (a) generate the true observation that is handed to the
    belief update, and (b) measure localisation error for the report.
    """
    agents = tuple(
        (env.agent_positions[a][0], env.agent_positions[a][1], env.agent_dirs[a])
        for a in env.possible_agents
    )
    boxes = []
    for y in range(env.height):
        for x in range(env.width):
            cell = env.core_env.grid.get(x, y)
            size = getattr(cell, "box_size", None)
            if size:
                boxes.append((x, y, size))
    return State(agents=agents, boxes=tuple(sorted(boxes)))


# ---------------------------------------------------------------------------
# Online planning loop — one episode
# ---------------------------------------------------------------------------


def run_episode(
    ascii_map: Sequence[str],
    time_budget: float,
    seed: int,
    n_particles: int = 500,
    c: float = 1.0,
    max_depth: int = 30,
    max_steps: int = 100,
    mode: str = OBS_MODE,
    rollout: str = "heuristic",
    verbose: bool = False,
    dry_run: bool = False,
) -> Dict[str, float]:
    rng = random.Random(seed)
    np.random.seed(seed)          # the environment uses np.random internally

    grid = GridModel(ascii_map)
    # One planner action costs up to 3 environment steps (2 turns + 1 move), so
    # the environment's own step cap is set out of the way and truncation is
    # counted here, in planner actions — which is what the report must quote.
    env = StochasticMultiAgentBoxPushEnv(
        ascii_map=list(ascii_map), max_steps=3 * max_steps + 10, render_mode=None
    )
    env.reset(seed=seed)

    planner = POMCP(grid, rng, gamma=GAMMA, c=c, max_depth=max_depth, mode=mode,
                    rollout=rollout)
    particles = init_uniform_particles(grid, n_particles, rng)

    steps, done, success = 0, False, False
    decision_times: List[float] = []
    errors: List[float] = []
    t0 = time.monotonic()

    while not done:
        # 1. PLAN over the current belief (budget enforced inside plan()).
        t_dec = time.monotonic()
        action = planner.plan(particles, time_budget)
        decision_times.append(time.monotonic() - t_dec)

        # 2. EXECUTE in the real environment (turn + move, synchronized).
        terminated, env_truncated = execute_macro(env, action)
        steps += 1

        # 3. OBSERVE (our own observation function, not MiniGrid's default view)
        #    and UPDATE the belief.
        true_state = state_from_env(env)
        real_obs = observe(grid, true_state, mode)
        pf_stats: Dict[str, float] = {}
        if dry_run:
            particles = _placeholder_filter(
                grid, particles, action, real_obs, n_particles, rng, mode
            )
        else:
            particles = update_particles(
                grid, particles, action, real_obs, n_particles, rng, mode,
                stats=pf_stats,
            )
        particles = resync_boxes(particles, true_state.boxes)  # boxes are known

        stats = belief_summary(particles, true_state)
        errors.append(stats["mode_error"])
        if verbose:
            print(
                f"  step {steps:3d}  a={action}  sims={planner.n_simulations_last:6d}  "
                f"distinct={stats['n_distinct']:.0f}  p_true={stats['p_true']:.2f}  "
                f"accept={pf_stats.get('accept_rate', float('nan')):.2f}"
            )
            print_world(env, particles, title=f"step {steps:3d}  a={action}")
            print(top_belief_states(particles, k=6, true_state=true_state))

        success = terminated
        done = success or env_truncated or steps >= max_steps

    return {
        "steps": steps,
        "success": float(success),
        "wall_time": time.monotonic() - t0,
        "mean_decision_time": statistics.fmean(decision_times) if decision_times else 0.0,
        "max_decision_time": max(decision_times) if decision_times else 0.0,
        "mean_belief_error": statistics.fmean(errors) if errors else float("nan"),
    }


# ---------------------------------------------------------------------------
# Experiment: 30 runs x {1s, 20s} x {single, dual_s, dual_l}
# ---------------------------------------------------------------------------


def run_experiment(
    scenarios: Sequence[str],
    budgets: Sequence[float],
    n_runs: int,
    out_csv: str,
    maps: Dict[str, List[str]],
    **episode_kwargs,
) -> List[Dict]:
    rows: List[Dict] = []
    summary: List[Dict] = []

    for scenario in scenarios:
        ascii_map = maps[scenario]
        for budget in budgets:
            print(f"\n=== scenario={scenario}  budget={budget}s  runs={n_runs} ===")
            per_run = []
            for i in range(n_runs):
                res = run_episode(ascii_map, budget, seed=1000 * int(budget) + i, **episode_kwargs)
                res.update(scenario=scenario, budget=budget, run=i)
                rows.append(res)
                per_run.append(res)
                print(
                    f"  run {i + 1:2d}/{n_runs}: steps={res['steps']:3d} "
                    f"success={int(res['success'])} "
                    f"max_dec={res['max_decision_time']:.2f}s"
                )

            solved = [r["steps"] for r in per_run if r["success"]]
            all_steps = [r["steps"] for r in per_run]
            summary.append(
                {
                    "scenario": scenario,
                    "budget": budget,
                    "success_rate": len(solved) / len(per_run),
                    "mean_steps_solved": statistics.fmean(solved) if solved else float("nan"),
                    "std_steps_solved": statistics.stdev(solved) if len(solved) > 1 else 0.0,
                    "mean_steps_all": statistics.fmean(all_steps),
                    "std_steps_all": statistics.stdev(all_steps) if len(all_steps) > 1 else 0.0,
                    "mean_belief_error": statistics.fmean(
                        [r["mean_belief_error"] for r in per_run]
                    ),
                }
            )

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nRaw results written to {out_csv}")

    # Markdown table — paste straight into the report.
    print("\n| Scenario | Budget | Success | Mean steps (solved) | Std | Mean steps (all) | Std |")
    print("|---|---|---|---|---|---|---|")
    for s in summary:
        print(
            f"| {s['scenario']} | {s['budget']:g}s | {s['success_rate']:.0%} | "
            f"{s['mean_steps_solved']:.2f} | {s['std_steps_solved']:.2f} | "
            f"{s['mean_steps_all']:.2f} | {s['std_steps_all']:.2f} |"
        )
    return summary


# ---------------------------------------------------------------------------
# Self-test — run this before trusting any number
# ---------------------------------------------------------------------------


def selftest(scenario: str = "single", steps: int = 25, seed: int = 0) -> None:
    """Checks that observation + generative model agree with the real environment."""
    rng = random.Random(seed)
    np.random.seed(seed)
    ascii_map = DEFAULT_MAPS[scenario]
    grid = GridModel(ascii_map)
    env = StochasticMultiAgentBoxPushEnv(ascii_map=list(ascii_map), max_steps=3 * steps + 10)
    env.reset(seed=seed)

    s = state_from_env(env)
    print(f"[selftest] map={scenario} agents={grid.n_agents} free_cells={len(grid.free_cells)}")
    print(f"[selftest] initial true state: {s.agents}")
    print(f"[selftest] initial observation (agent 0), mode={OBS_MODE}:")
    print(render_window(observe_agent(grid, s, 0)))

    # 1. Prior size and how much a single observation narrows it down.
    prior = len(grid.spawnable_cells()) ** grid.n_agents
    consistent = states_consistent_with(
        grid, observe(grid, s), s.boxes, tuple(d for _, _, d in s.agents)
    )
    print(f"[selftest] prior candidates={prior}, consistent with first obs={len(consistent)}")
    assert s in consistent, "true state must be consistent with its own observation"

    # 2. The generative model must reproduce environment transitions.
    acts = joint_actions(grid.n_agents)
    mismatches = 0
    for t in range(steps):
        a = rng.choice(acts)
        execute_macro(env, a)
        true_next = state_from_env(env)
        # The transition is stochastic, so we can only assert reachability:
        outcomes = set()
        for _ in range(400):
            s2, _o, _r, _d = generative_step(grid, s, a, rng)
            outcomes.add(s2)
        if true_next not in outcomes:
            mismatches += 1
            print(f"  [!] step {t}: env reached {true_next.agents} — model never did (action {a})")
        s = true_next
        if not env.agents:
            break
    print(f"[selftest] transition mismatches: {mismatches}/{steps} (should be 0)")
    print("[selftest] done.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description="Ex4 — POMCP for Box Pushing")
    p.add_argument("--selftest", action="store_true", help="run sanity checks and exit")
    p.add_argument("--scenarios", nargs="+", default=["dual_s", "dual_l"],
                   choices=list(DEFAULT_MAPS))
    p.add_argument("--budgets", nargs="+", type=float, default=[1.0, 20.0],
                   help="planning time budget per decision, in seconds")
    p.add_argument("--runs", type=int, default=30)
    p.add_argument("--particles", type=int, default=500)
    p.add_argument("--c", type=float, default=1.0, help="UCB1 exploration constant")
    p.add_argument("--max-depth", type=int, default=30, help="rollout / search horizon")
    p.add_argument("--max-steps", type=int, default=100, help="episode truncation limit")
    p.add_argument("--mode", default=OBS_MODE, choices=["egocentric", "north"])
    p.add_argument("--rollout", default="heuristic",
                   choices=["heuristic", "random", "simple", "mm", "emm"],
                   help="rollout evaluation: pure random return, or random rollout "
                        "closed with a heuristic leaf value")
    p.add_argument("--out", default="exercises/ex4/results/ex4_results.csv")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--dry-run", action="store_true",
                   help="smoke-test the pipeline with a placeholder (invalid) filter")
    args = p.parse_args()

    if args.selftest:
        for sc in args.scenarios:
            selftest(sc)
        return

    run_experiment(
        scenarios=args.scenarios,
        budgets=args.budgets,
        n_runs=args.runs,
        out_csv=args.out,
        maps=DEFAULT_MAPS,
        n_particles=args.particles,
        c=args.c,
        max_depth=args.max_depth,
        max_steps=args.max_steps,
        mode=args.mode,
        rollout=args.rollout,
        verbose=args.verbose,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
