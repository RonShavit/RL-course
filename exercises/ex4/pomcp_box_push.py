"""
Exercise 4 — POMDP / POMCP for the Box-Pushing environment.
===========================================================

SKELETON FILE.

What is already implemented here (you should read it, not rewrite it):
  * GridModel        — static board knowledge parsed from the ASCII map.
  * State            — hashable world state (agent poses + box poses).
  * observe()        — THE OBSERVATION FUNCTION (both variants A and B).
  * generative_step()— the generative model G(s,a) -> (s', o, r, done) used both
                       by POMCP internally and by the rejection-sampling filter.
  * run_episode() / run_experiment() — the online-planning loop, the 30-run
                       experiment, statistics and CSV/Markdown output.
  * --selftest       — sanity checks you should run before trusting anything.

What YOU must implement (marked with "TODO(student)"):
  * update_particles()  — the rejection-sampling particle filter + reinvigoration.
  * POMCP._simulate(), POMCP._rollout(), POMCP._ucb_select().

Until POMCP_IMPLEMENTED is set to True the planner falls back to a uniform
random policy, so the whole pipeline (env -> belief -> stats -> CSV) already
runs end-to-end and you can verify the harness before writing the algorithm.

Run:
    python3 -m exercises.ex4.pomcp_box_push --selftest
    python3 -m exercises.ex4.pomcp_box_push --runs 30 --budgets 1 20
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
ACT_LEFT, ACT_RIGHT, ACT_FORWARD = 0, 1, 2
PRIMITIVE_ACTIONS = (ACT_LEFT, ACT_RIGHT, ACT_FORWARD)

MOVE_SUCCESS_PROB = 0.8   # must match StochasticMultiAgentBoxPushEnv
PUSH_SUCCESS_PROB = 0.8

GAMMA = 0.95              # TODO(student): set to the gamma you used in ex2/ex3
GOAL_REWARD = 1.0
STEP_COST = 0.0           # optional shaping; keep 0.0 to match the environment

# --- Observation variant -----------------------------------------------------
# "egocentric" = variant B (3x3 window centred on the agent)      <-- recommended
# "north"      = variant A (3x3 window one row north of the agent)
OBS_MODE = "egocentric"

# Cell codes used inside an observation window.
C_WALL, C_FREE, C_GOAL, C_SMALL, C_HEAVY, C_AGENT = "#", ".", "G", "B", "C", "A"

# Flip to True once _simulate/_rollout/_ucb_select are implemented.
POMCP_IMPLEMENTED = False

DEFAULT_MAPS: Dict[str, List[str]] = {
    # Single-agent scenario: one small box, one goal.
    "single": [
        "WWWWWWWW",
        "W  A   W",
        "W B    W",
        "W      W",
        "W      W",
        "W  G   W",
        "WWWWWWWW",
    ],
    # Two-robot scenario (the map from visualize_plan.py): 2 small boxes,
    # 1 heavy box that requires a joint push, 3 goals.
    "dual": [
        "WWWWWWWW",
        "W  AA  W",
        "W B C  W",
        "W      W",
        "W   B  W",
        "W G G GW",
        "WWWWWWWW",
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
) -> Tuple[State, Tuple[Tuple[str, ...], ...], float, bool]:
    """Simulate one environment step. Mirrors StochasticMultiAgentBoxPushEnv.step().

    Order of resolution (identical to the environment):
      1. rotations are applied immediately and deterministically;
      2. forward intents are collected;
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

    # --- 1+2: rotations and forward intents ---------------------------------
    intents: Dict[int, Dict] = {}
    for i, act in enumerate(joint_action):
        x, y, d = agents[i]
        if act == ACT_LEFT:
            agents[i][2] = (d - 1) % 4
        elif act == ACT_RIGHT:
            agents[i][2] = (d + 1) % 4
        elif act == ACT_FORWARD:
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
    return next_state, observe(grid, next_state, mode), reward, done


def joint_actions(n_agents: int) -> List[Tuple[int, ...]]:
    """Joint action space: 3^n_agents. (3 for one robot, 9 for two.)"""
    return list(itertools.product(PRIMITIVE_ACTIONS, repeat=n_agents))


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
) -> List[State]:
    """TODO(student): unweighted rejection-sampling belief update (Silver & Veness 2010).

    Required behaviour:
      1. Repeat until `n_particles` new particles are collected, or the attempt
         budget (n_particles * max_attempts_factor) is exhausted:
           a. sample s ~ Uniform(particles)
           b. (s', o, r, done) = generative_step(grid, s, joint_action, rng, mode)
           c. if o == real_obs: keep s'   else: reject and resample
      2. Depletion handling (the observation function is deterministic, so the
         rejection rate can be very high and the filter can empty out entirely).
         Choose one and justify it in the report, e.g.:
           - particle reinvigoration: refill from the set of states that are
             *consistent with real_obs*, computed directly from the known map
             (see states_consistent_with() below), optionally restricted to the
             successors reachable from the previous belief;
           - or add a small fraction of reinvigorated particles every step to
             avoid over-confident collapse.
      3. Always return exactly `n_particles` states, never an empty list.

    Returns the new belief (list of States).
    """
    raise NotImplementedError("update_particles: implement the rejection-sampling filter")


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


# ---------------------------------------------------------------------------
# POMCP
# ---------------------------------------------------------------------------


class Node:
    """One node of the POMCP search tree, keyed by an action-observation history."""

    __slots__ = ("N", "V", "children", "particles")

    def __init__(self) -> None:
        self.N: int = 0                       # visit count
        self.V: float = 0.0                   # mean value estimate
        self.children: Dict = {}              # action -> {observation -> Node}
        self.particles: List[State] = []      # belief attached to this history


class POMCP:
    def __init__(
        self,
        grid: GridModel,
        rng: random.Random,
        gamma: float = GAMMA,
        c: float = 1.0,
        max_depth: int = 30,
        mode: str = OBS_MODE,
    ) -> None:
        self.grid = grid
        self.rng = rng
        self.gamma = gamma
        self.c = c
        self.max_depth = max_depth
        self.mode = mode
        self.actions = joint_actions(grid.n_agents)
        self.n_simulations_last = 0

    # -- public API ---------------------------------------------------------

    def plan(self, particles: List[State], time_budget: float) -> Tuple[int, ...]:
        """Run simulations until `time_budget` seconds elapse, return the best action.

        The budget is enforced HERE, inside the search loop — not as a comment.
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
            self._simulate(s, root, depth=0, deadline=deadline)
            sims += 1
        self.n_simulations_last = sims

        # Greedy over the root's estimated action values.
        best, best_v = self.actions[0], -math.inf
        for a in self.actions:
            child = root.children.get(a)
            v = child.V if child is not None and child.N > 0 else -math.inf
            if v > best_v:
                best, best_v = a, v
        return best

    # -- to implement -------------------------------------------------------

    def _ucb_select(self, node: Node) -> Tuple[int, ...]:
        """TODO(student): UCB1 action selection.

            argmax_a  V(h,a) + c * sqrt( log N(h) / N(h,a) )

        Unvisited actions (N(h,a) == 0) must be tried first (infinite bonus).
        """
        raise NotImplementedError

    def _rollout(self, state: State, depth: int) -> float:
        """TODO(student): random (or heuristic) rollout until max_depth / terminal.

        Returns the discounted return collected from `state`, using
        generative_step() as the simulator. Keep it cheap — this runs thousands
        of times per decision.
        """
        raise NotImplementedError

    def _simulate(self, state: State, node: Node, depth: int, deadline: float) -> float:
        """TODO(student): one POMCP simulation from `state` at tree node `node`.

        Sketch:
            if depth >= max_depth or is_terminal(state): return 0.0
            a = self._ucb_select(node)
            s2, o, r, done = generative_step(grid, state, a, rng, mode)
            child = node.children[a].get(o)
            if child is None:                       # leaving the tree
                child = Node(); node.children[a][o] = child
                total = r + gamma * self._rollout(s2, depth + 1)
            else:
                total = r if done else r + gamma * self._simulate(s2, child, depth+1, deadline)
            child.particles.append(s2)              # particles accumulate in-tree
            update N(h), N(h,a), V(h,a) incrementally:
                N += 1;  V += (total - V) / N
            return total

        Remember to also keep per-action statistics (visits + value) so that
        _ucb_select and plan() can read them.
        """
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Bridge between the real environment and our state representation
# ---------------------------------------------------------------------------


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
    verbose: bool = False,
    dry_run: bool = False,
) -> Dict[str, float]:
    rng = random.Random(seed)
    np.random.seed(seed)          # the environment uses np.random internally

    grid = GridModel(ascii_map)
    env = StochasticMultiAgentBoxPushEnv(
        ascii_map=list(ascii_map), max_steps=max_steps, render_mode=None
    )
    env.reset(seed=seed)

    planner = POMCP(grid, rng, gamma=GAMMA, c=c, max_depth=max_depth, mode=mode)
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

        # 2. EXECUTE in the real environment.
        act_dict = {name: action[i] for i, name in enumerate(env.possible_agents)}
        _obs, _rew, terminations, truncations, _info = env.step(act_dict)
        steps += 1

        # 3. OBSERVE (our own observation function, not MiniGrid's default view)
        #    and UPDATE the belief.
        true_state = state_from_env(env)
        real_obs = observe(grid, true_state, mode)
        belief_update = _placeholder_filter if dry_run else update_particles
        particles = belief_update(
            grid, particles, action, real_obs, n_particles, rng, mode
        )
        particles = resync_boxes(particles, true_state.boxes)  # boxes are known

        stats = belief_summary(particles, true_state)
        errors.append(stats["mode_error"])
        if verbose:
            print(
                f"  step {steps:3d}  a={action}  sims={planner.n_simulations_last:6d}  "
                f"distinct={stats['n_distinct']:.0f}  p_true={stats['p_true']:.2f}"
            )

        success = any(terminations.values())
        done = success or any(truncations.values())

    return {
        "steps": steps,
        "success": float(success),
        "wall_time": time.monotonic() - t0,
        "mean_decision_time": statistics.fmean(decision_times) if decision_times else 0.0,
        "max_decision_time": max(decision_times) if decision_times else 0.0,
        "mean_belief_error": statistics.fmean(errors) if errors else float("nan"),
    }


# ---------------------------------------------------------------------------
# Experiment: 30 runs x {1s, 20s} x {single, dual}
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
    env = StochasticMultiAgentBoxPushEnv(ascii_map=list(ascii_map), max_steps=steps + 5)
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
        env.step({name: a[i] for i, name in enumerate(env.possible_agents)})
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
    p.add_argument("--scenarios", nargs="+", default=["single", "dual"],
                   choices=list(DEFAULT_MAPS))
    p.add_argument("--budgets", nargs="+", type=float, default=[1.0, 20.0],
                   help="planning time budget per decision, in seconds")
    p.add_argument("--runs", type=int, default=30)
    p.add_argument("--particles", type=int, default=500)
    p.add_argument("--c", type=float, default=1.0, help="UCB1 exploration constant")
    p.add_argument("--max-depth", type=int, default=30, help="rollout / search horizon")
    p.add_argument("--max-steps", type=int, default=100, help="episode truncation limit")
    p.add_argument("--mode", default=OBS_MODE, choices=["egocentric", "north"])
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
        verbose=args.verbose,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
