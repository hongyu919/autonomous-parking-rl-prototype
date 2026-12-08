# ==============================================================================
# app.py — Autonomous Parking RL Prototype (Multi-Paradigm + Wide-Roam Pedestrians)
# ==============================================================================
import os
from pathlib import Path
import pickle
import time
from collections import deque
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Autonomous Parking RL Prototype", layout="wide")

ACTION_NAMES_4 = ["UP", "DOWN", "LEFT", "RIGHT"]
ACTION_NAMES_5 = ["UP", "DOWN", "LEFT", "RIGHT", "WAIT"]
ACTION_ARROWS_4 = ["↑", "↓", "←", "→"]
ACTION_ARROWS_5 = ["↑", "↓", "←", "→", "W"]
DELTAS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1), 4: (0, 0)}
DIRS_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_BUNDLE_PATH = BASE_DIR / "parking_demo_bundle.pkl"

STATIC_ALGO_OPTIONS = [
    "Hybrid Ensemble",
    "DP (Value Iteration)",
    "Stochastic Dyna-Q",
    "Q-Learning",
    "SARSA",
    "First-Visit MC",
]

DYNAMIC_AGENT_OPTIONS = [
    "Double DQN",
    "Tabular Q-Learning",
    "Static DP (Blind Baseline)",
]


@st.cache_resource
def load_bundle(path=str(DEFAULT_BUNDLE_PATH)):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def predict_dqn_q(feat, bundle):
    w = bundle["dqn_weights"]
    if bundle.get("dqn_backend") == "PyTorch":
        z1 = feat @ w["net.0.weight"].T + w["net.0.bias"]
        h1 = np.maximum(0.0, z1)
        z2 = h1 @ w["net.2.weight"].T + w["net.2.bias"]
        h2 = np.maximum(0.0, z2)
        return h2 @ w["net.4.weight"].T + w["net.4.bias"]
    else:
        z1 = feat @ w["W1"] + w["b1"]
        h1 = np.maximum(0.0, z1)
        z2 = h1 @ w["W2"] + w["b2"]
        h2 = np.maximum(0.0, z2)
        return h2 @ w["W3"] + w["b3"]


def get_static_q_value(q_dict, state, n_actions=4):
    if isinstance(q_dict, dict) and state in q_dict:
        arr = np.asarray(q_dict[state], dtype=np.float64)[:n_actions]
        if len(arr) < n_actions:
            arr = np.pad(arr, (0, n_actions - len(arr)))
        return arr
    return np.zeros(n_actions, dtype=np.float64)


def blend_q_vector(q1, q2, w_ql=0.5):
    return w_ql * q1 + (1.0 - w_ql) * q2


# [EDIT 1] Unified resolver for all 5 static paradigms + legacy bundle keys
def _resolve_static_table(bundle, map_name, kind):
    sp = bundle.get("static_paradigms", {})
    key_map = {
        "ql": "ql_norm",
        "sa": "sarsa_norm",
        "dp": "dp",
        "mc": "mc",
        "dyna_q": "dyna_q",
    }
    sp_sub = sp.get(key_map[kind], {})
    if isinstance(sp_sub, dict) and map_name in sp_sub:
        return sp_sub[map_name]

    if kind == "ql":
        if "static_models" in bundle and map_name in bundle["static_models"]:
            return bundle["static_models"][map_name].get("ql", {})
        return bundle.get("q_ql_static", {})
    if kind == "sa":
        if "static_models" in bundle and map_name in bundle["static_models"]:
            return bundle["static_models"][map_name].get("sa", {})
        return bundle.get("q_sa_static", {})
    return {}


def get_static_q_by_algo(bundle, map_name, state, algo, w_ql=0.5, n_actions=4):
    if algo == "Q-Learning":
        return get_static_q_value(_resolve_static_table(bundle, map_name, "ql"), state, n_actions)
    if algo == "SARSA":
        return get_static_q_value(_resolve_static_table(bundle, map_name, "sa"), state, n_actions)
    if algo == "DP (Value Iteration)":
        return get_static_q_value(_resolve_static_table(bundle, map_name, "dp"), state, n_actions)
    if algo == "First-Visit MC":
        return get_static_q_value(_resolve_static_table(bundle, map_name, "mc"), state, n_actions)
    if algo == "Stochastic Dyna-Q":
        return get_static_q_value(_resolve_static_table(bundle, map_name, "dyna_q"), state, n_actions)

    q_ql = get_static_q_value(_resolve_static_table(bundle, map_name, "ql"), state, n_actions)
    q_sa = get_static_q_value(_resolve_static_table(bundle, map_name, "sa"), state, n_actions)
    return blend_q_vector(q_ql, q_sa, w_ql)


def get_shortest_path_cells(grid, start, goal):
    rows, cols = len(grid), len(grid[0])
    q = deque([start])
    parent = {start: None}
    while q:
        cur = q.popleft()
        if cur == goal:
            break
        for dr, dc in DIRS_4:
            nr, nc = cur[0] + dr, cur[1] + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != "#" and (nr, nc) not in parent:
                parent[(nr, nc)] = cur
                q.append((nr, nc))
    path = set()
    if goal in parent:
        node = goal
        while node is not None:
            path.add(node)
            node = parent[node]
    return path


def build_dynamic_features(grid, goal, c_pos, peds, p_dels):
    rows, cols = len(grid), len(grid[0])
    r, c = c_pos
    gr, gc = goal
    dists = [abs(pr - r) + abs(pc - c) for (pr, pc) in peds]
    ni = int(np.argmin(dists))
    pr, pc = peds[ni]
    pdr, pdc = p_dels[ni]
    min_d = dists[ni]
    pset = set(peds)
    blk = []
    for a in range(4):
        dr, dc = DELTAS[a]
        nr, nc = r + dr, c + dc
        blk.append(
            1.0 if (nr < 0 or nr >= rows or nc < 0 or nc >= cols or grid[nr][nc] == "#" or (nr, nc) in pset)
            else 0.0
        )
    return np.array([
        r / max(rows - 1, 1), c / max(cols - 1, 1),
        (gr - r) / float(rows), (gc - c) / float(cols),
        (pr - r) / float(rows), (pc - c) / float(cols),
        min_d / float(rows + cols), 1.0 if min_d <= 2 else 0.0,
        float(pdr), float(pdc), blk[0], blk[1], blk[2], blk[3]
    ], dtype=np.float32)


def get_dynamic_tab_q(bundle, map_name, c_pos, peds):
    if len(peds) < 2:
        return np.zeros(5)
    if "dynamic_tab_local" in bundle and map_name in bundle["dynamic_tab_local"]:
        d0 = abs(peds[0][0] - c_pos[0]) + abs(peds[0][1] - c_pos[1])
        d1 = abs(peds[1][0] - c_pos[0]) + abs(peds[1][1] - c_pos[1])
        near = peds[0] if d0 <= d1 else peds[1]
        dr = near[0] - c_pos[0]
        dc = near[1] - c_pos[1]
        key = (c_pos[0], c_pos[1], 99, 99) if (abs(dr) > 2 or abs(dc) > 2) else (c_pos[0], c_pos[1], dr, dc)
        return bundle["dynamic_tab_local"][map_name].get(key, np.zeros(5))
    ts = (c_pos[0], c_pos[1], peds[0][0], peds[0][1], peds[1][0], peds[1][1])
    return bundle["q_tab_dynamic"].get(ts, np.zeros(5))


# [EDIT 2] Support Blind DP in Dynamic mode + all 5 paradigms in Static mode
def compute_policy_grid(grid, map_name, bundle, scenario, agent_choice,
                        w_ql=0.5, cur_peds=None, cur_ped_deltas=None):
    rows, cols = len(grid), len(grid[0])
    goal = next((r, c) for r in range(rows) for c in range(cols) if grid[r][c] == "G")
    policy_map = {}

    if scenario.startswith("Dynamic"):
        peds = cur_peds or []
        p_dels = cur_ped_deltas or [(0, 0)] * len(peds)

        for r in range(rows):
            for c in range(cols):
                if grid[r][c] not in (".", "S"):
                    continue
                if agent_choice == "Static DP (Blind Baseline)":
                    q_vals = get_static_q_by_algo(bundle, map_name, (r, c), "DP (Value Iteration)", n_actions=4)
                    arrows = ACTION_ARROWS_4
                elif agent_choice == "Double DQN":
                    feat = build_dynamic_features(grid, goal, (r, c), peds, p_dels)
                    q_vals = predict_dqn_q(feat, bundle)
                    arrows = ACTION_ARROWS_5
                else:
                    q_vals = get_dynamic_tab_q(bundle, map_name, (r, c), peds)
                    arrows = ACTION_ARROWS_5

                if np.allclose(q_vals, 0.0):
                    policy_map[(r, c)] = ("·", False, 0.0)
                else:
                    best_a = int(np.argmax(q_vals))
                    policy_map[(r, c)] = (arrows[best_a], True, float(np.max(q_vals)))
    else:
        for r in range(rows):
            for c in range(cols):
                if grid[r][c] not in (".", "S"):
                    continue
                q_vals = get_static_q_by_algo(bundle, map_name, (r, c), agent_choice, w_ql=w_ql, n_actions=4)
                if np.allclose(q_vals, 0.0):
                    policy_map[(r, c)] = ("·", False, 0.0)
                else:
                    best_a = int(np.argmax(q_vals))
                    policy_map[(r, c)] = (ACTION_ARROWS_4[best_a], True, float(np.max(q_vals)))

    return policy_map


def build_winding_patrol_paths(safe, opt_cells, max_len=11):
    """Build two long multi-turn patrol paths (8-11 cells) spanning optimal path & aisles."""
    if not safe:
        return [], []
    anchors = sorted(
        safe,
        key=lambda x: (x in opt_cells, sum((x[0] + dr, x[1] + dc) in safe for dr, dc in DIRS_4)),
        reverse=True,
    )
    paths, used = [], set()

    for _ in range(2):
        start_candidates = [a for a in anchors if a not in used]
        if not start_candidates:
            start_candidates = anchors
        cur = start_candidates[0]
        path = [cur]
        local_used = {cur}
        prev_dir = None

        for _step in range(max_len - 1):
            nbrs = []
            for dr, dc in DIRS_4:
                nxt = (cur[0] + dr, cur[1] + dc)
                if nxt in safe and nxt not in local_used:
                    score = 0.0
                    if nxt not in used:
                        score += 3.0
                    if nxt in opt_cells:
                        score += 2.2
                    if prev_dir is not None and (dr, dc) == prev_dir:
                        score += 0.8
                    nbrs.append((score, (dr, dc), nxt))
            if not nbrs:
                break
            nbrs.sort(key=lambda t: t[0], reverse=True)
            _, prev_dir, cur = nbrs[0]
            path.append(cur)
            local_used.add(cur)

        paths.append(path)
        used.update(path)

    return paths, [set(p) for p in paths]


def build_standard_1d_paths(rows, cols, safe, goal):
    cands = []
    for r in range(rows):
        run = []
        for c in range(cols):
            if (r, c) in safe:
                run.append((r, c))
            else:
                if len(run) >= 3:
                    cands.append(run)
                run = []
        if len(run) >= 3:
            cands.append(run)
    for c in range(cols):
        run = []
        for r in range(rows):
            if (r, c) in safe:
                run.append((r, c))
            else:
                if len(run) >= 3:
                    cands.append(run)
                run = []
        if len(run) >= 3:
            cands.append(run)

    cands.sort(
        key=lambda p: len(p) - 0.6 * (abs(np.mean([x[0] for x in p]) - rows / 2.0) +
                                      abs(np.mean([x[1] for x in p]) - cols / 2.0)),
        reverse=True,
    )
    ped_paths, used = [], set()
    for cand in cands:
        if not (set(cand) & used):
            ped_paths.append(cand[:5])
            used.update(cand[:5])
        if len(ped_paths) == 2:
            break

    if len(ped_paths) < 2:
        for r in range(rows):
            for c in range(cols - 1):
                if (r, c) in safe and (r, c + 1) in safe and not ({(r, c), (r, c + 1)} & used):
                    ped_paths.append([(r, c), (r, c + 1)])
                    used.update({(r, c), (r, c + 1)})
                    if len(ped_paths) == 2:
                        break
            if len(ped_paths) == 2:
                break

    while len(ped_paths) < 2:
        rem = sorted(safe - used)
        if rem:
            ped_paths.append([rem[0]])
            used.add(rem[0])
        elif safe:
            ped_paths.append([sorted(safe)[0]])
        else:
            ped_paths.append([goal])

    return ped_paths, [set(p) for p in ped_paths]


def build_wide_2d_zones(rows, cols, safe, opt_cells):
    """Create two broad overlapping 2D patrol zones covering the drivable parking lot."""
    if not safe:
        return [set(), set()]
    ordered = sorted(safe, key=lambda x: (x[0] + x[1], x[0], x[1]))
    n = len(ordered)
    cut1 = max(2, int(np.ceil(0.75 * n)))
    cut2 = min(n - 2, int(np.floor(0.25 * n)))
    z1 = set(ordered[:cut1]) | (opt_cells & safe)
    z2 = set(ordered[cut2:]) | (opt_cells & safe)
    return [z1 if z1 else set(safe), z2 if z2 else set(safe)]


def pick_2d_heading(pos, cur_heading, zone, opt_cells, car_pos, threat_bias, rng):
    """Choose next 2D step direction with smooth momentum + optional cross-path threat bias."""
    valid = []
    for dr, dc in DIRS_4:
        nxt = (pos[0] + dr, pos[1] + dc)
        if nxt in zone:
            valid.append((dr, dc, nxt))
    if not valid:
        return (0, 0)

    weights = []
    car_dist_now = abs(pos[0] - car_pos[0]) + abs(pos[1] - car_pos[1])
    rev = (-cur_heading[0], -cur_heading[1])

    for dr, dc, nxt in valid:
        w = 1.0
        if (dr, dc) == cur_heading:
            w += 1.8
        elif (dr, dc) == rev and len(valid) > 1:
            w *= 0.25

        if threat_bias > 0.0:
            if nxt in opt_cells:
                w += 1.6 * threat_bias
            nxt_car_dist = abs(nxt[0] - car_pos[0]) + abs(nxt[1] - car_pos[1])
            if 2 <= car_dist_now <= 5 and nxt_car_dist < car_dist_now and nxt_car_dist >= 1:
                w += 2.4 * threat_bias

        weights.append(max(w, 0.05))

    probs = np.array(weights, dtype=np.float64)
    probs /= probs.sum()
    idx = int(rng.choice(len(valid), p=probs))
    return (valid[idx][0], valid[idx][1])


# [EDIT 3] Route static episode rollout through get_static_q_by_algo
def rollout_static_episode(map_name, layout, bundle, policy_mode="Hybrid Ensemble",
                           w_ql=0.5, slip_prob=0.15, dropout_rate=0.20,
                           handler="dead_reckoning", seed=42, max_steps=80):
    grid = [list(r) for r in layout]
    rows, cols = len(grid), len(grid[0])
    start = next((r, c) for r in range(rows) for c in range(cols) if grid[r][c] == "S")
    goal = next((r, c) for r in range(rows) for c in range(cols) if grid[r][c] == "G")

    rng = np.random.default_rng(seed)
    pos = start
    last_obs = start
    last_action = None
    total_ret = 0.0
    visit_counts = {start: 1}

    def _get_q(s):
        return get_static_q_by_algo(bundle, map_name, s, policy_mode, w_ql=w_ql, n_actions=4)

    history = [{
        "step": 0, "car": pos, "peds": [], "ped_deltas": [], "action": "START", "action_idx": None,
        "waited": False, "slipped": False, "dropped": False, "close_call": False,
        "reward": 0.0, "total_reward": 0.0, "q_vals": _get_q(pos), "outcome": "start"
    }]

    for step in range(1, max_steps + 1):
        dropped = bool(rng.random() < dropout_rate)
        if not dropped:
            obs = pos
            last_obs = pos
        else:
            if handler == "forward_fill":
                obs = last_obs
            elif handler == "dead_reckoning" and last_action is not None:
                dr, dc = DELTAS[last_action]
                nr, nc = last_obs[0] + dr, last_obs[1] + dc
                if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != "#":
                    obs = (nr, nc)
                else:
                    obs = last_obs
                last_obs = obs
            else:
                obs = None

        if obs is None:
            q_vals = np.zeros(4)
            a = int(rng.integers(4))
        else:
            q_vals = _get_q(obs)
            decision_q = q_vals.copy()
            for act_i in range(4):
                dr_i, dc_i = DELTAS[act_i]
                nr_i, nc_i = obs[0] + dr_i, obs[1] + dc_i
                if nr_i < 0 or nr_i >= rows or nc_i < 0 or nc_i >= cols:
                    decision_q[act_i] -= 50.0
                else:
                    decision_q[act_i] -= min(5.0, 1.5 * visit_counts.get((nr_i, nc_i), 0))
            a = int(rng.choice(np.flatnonzero(np.isclose(decision_q, np.max(decision_q)))))

        exec_a = a
        slipped = bool(rng.random() < slip_prob)
        if slipped:
            perp = [2, 3] if a in (0, 1) else [0, 1]
            exec_a = int(rng.choice(perp))

        dr, dc = DELTAS[exec_a]
        nr, nc = pos[0] + dr, pos[1] + dc
        last_action = exec_a

        if nr < 0 or nr >= rows or nc < 0 or nc >= cols:
            r, done, outcome = -0.5, False, "running"
        elif grid[nr][nc] == "#":
            pos = (nr, nc)
            r, done, outcome = -10.0, True, "crash"
        elif (nr, nc) == goal:
            pos = (nr, nc)
            r, done, outcome = 20.0, True, "success"
        else:
            pos = (nr, nc)
            r, done, outcome = -0.1, False, "running"

        visit_counts[pos] = visit_counts.get(pos, 0) + 1
        if step == max_steps and not done:
            done, outcome = True, "timeout"

        total_ret += r
        history.append({
            "step": step, "car": pos, "peds": [], "ped_deltas": [], "action": ACTION_NAMES_4[a],
            "action_idx": a, "waited": False, "slipped": slipped, "dropped": dropped, "close_call": False,
            "reward": r, "total_reward": total_ret, "q_vals": q_vals, "outcome": outcome
        })
        if done:
            break

    return grid, [], [], history


# [EDIT 4] Support Static DP (Blind Baseline) inside dynamic rollout
def rollout_dynamic_episode(map_name, layout, bundle, agent_type="Double DQN",
                            ped_mode="Wide 2D Free-Roam", threat_bias=0.45,
                            slip_prob=0.10, ped_pause_prob=0.15,
                            prefer_yield=True, base_seed=2025, max_steps=65):
    grid = [list(r) for r in layout]
    rows, cols = len(grid), len(grid[0])
    start = next((r, c) for r in range(rows) for c in range(cols) if grid[r][c] == "S")
    goal = next((r, c) for r in range(rows) for c in range(cols) if grid[r][c] == "G")

    opt_cells = get_shortest_path_cells(grid, start, goal)
    all_drivable = {
        (r, c) for r in range(rows) for c in range(cols)
        if grid[r][c] == "."
    }
    safe_spawn = {
        (r, c) for (r, c) in all_drivable
        if abs(r - start[0]) + abs(c - start[1]) >= 2
    }
    safe = safe_spawn if len(safe_spawn) >= 2 else all_drivable

    is_free_roam = ped_mode.startswith("Wide 2D")
    if is_free_roam:
        ped_paths = []
        ped_zones = build_wide_2d_zones(rows, cols, all_drivable, opt_cells)
    elif ped_mode.startswith("Extended"):
        ped_paths, ped_zones = build_winding_patrol_paths(safe, opt_cells, max_len=11)
    else:
        ped_paths, ped_zones = build_standard_1d_paths(rows, cols, safe, goal)

    is_blind_dp = (agent_type == "Static DP (Blind Baseline)")
    trials = 1 if is_blind_dp else (35 if prefer_yield else 1)
    best_hist = None
    best_score = -1e9

    for t in range(trials):
        rng = np.random.default_rng(base_seed + t)
        car = start

        if is_free_roam:
            p_pos = []
            for i in range(2):
                spawn_pool = sorted((ped_zones[i] & safe) - set(p_pos))
                if not spawn_pool:
                    spawn_pool = sorted(ped_zones[i]) if ped_zones[i] else [goal]
                near_opt = [x for x in spawn_pool if any(abs(x[0] - o[0]) + abs(x[1] - o[1]) <= 2 for o in opt_cells)]
                pool = near_opt if (near_opt and threat_bias >= 0.2) else spawn_pool
                p_pos.append(pool[int(rng.integers(len(pool)))])
            p_heading = [
                pick_2d_heading(p_pos[i], (0, 0), ped_zones[i], opt_cells, car, threat_bias, rng)
                for i in range(2)
            ]
        else:
            p_idx = [int(rng.integers(len(p))) for p in ped_paths]
            p_dir = [int(rng.choice([-1, 1])) for _ in ped_paths]

        def _ped_pos():
            if is_free_roam:
                return list(p_pos)
            return [ped_paths[i][p_idx[i]] for i in range(len(ped_paths))]

        def _ped_deltas():
            if is_free_roam:
                return list(p_heading)
            out = []
            for i, p in enumerate(ped_paths):
                if len(p) <= 1:
                    out.append((0, 0))
                    continue
                idx, d = p_idx[i], p_dir[i]
                nxt = idx + d
                if nxt < 0 or nxt >= len(p):
                    d = -d
                    nxt = idx + d
                out.append((p[nxt][0] - p[idx][0], p[nxt][1] - p[idx][1]))
            return out

        def _q_for_state(c_pos, peds, p_dels):
            if is_blind_dp:
                return get_static_q_by_algo(bundle, map_name, c_pos, "DP (Value Iteration)", n_actions=4)
            if agent_type == "Double DQN":
                return predict_dqn_q(build_dynamic_features(grid, goal, c_pos, peds, p_dels), bundle)
            return get_dynamic_tab_q(bundle, map_name, c_pos, peds)

        init_peds = _ped_pos()
        init_dels = _ped_deltas()
        hist = [{
            "step": 0, "car": car, "peds": init_peds, "ped_deltas": init_dels,
            "action": "START", "action_idx": None,
            "waited": False, "slipped": False, "dropped": False, "close_call": False,
            "reward": 0.0, "total_reward": 0.0,
            "q_vals": _q_for_state(car, init_peds, init_dels), "outcome": "start"
        }]
        total_ret, yields, close_calls = 0.0, 0, 0

        for step in range(1, max_steps + 1):
            cur_peds = _ped_pos()
            cur_dels = _ped_deltas()
            q_vals = _q_for_state(car, cur_peds, cur_dels)
            a = int(rng.choice(np.flatnonzero(np.isclose(q_vals, np.max(q_vals)))))

            old_car = car
            old_dist = abs(car[0] - goal[0]) + abs(car[1] - goal[1])
            exec_a = a
            slipped = bool(exec_a < 4 and rng.random() < slip_prob)
            if slipped:
                perp = [2, 3] if exec_a in (0, 1) else [0, 1]
                exec_a = int(rng.choice(perp))

            dr, dc = DELTAS[exec_a]
            nr, nc = old_car[0] + dr, old_car[1] + dc
            wall_bump = False
            if nr < 0 or nr >= rows or nc < 0 or nc >= cols:
                nr, nc = old_car
                wall_bump = True
            elif grid[nr][nc] == "#":
                car = (nr, nc)
                total_ret += -10.0
                hist.append({
                    "step": step, "car": car, "peds": cur_peds, "ped_deltas": cur_dels,
                    "action": ACTION_NAMES_5[a], "action_idx": a,
                    "waited": False, "slipped": slipped, "dropped": False, "close_call": False,
                    "reward": -10.0, "total_reward": total_ret, "q_vals": q_vals, "outcome": "car_crash"
                })
                break

            car = (nr, nc)

            if is_free_roam:
                for i in range(2):
                    if rng.random() >= ped_pause_prob:
                        hdr, hdc = p_heading[i]
                        cand = (p_pos[i][0] + hdr, p_pos[i][1] + hdc)
                        if cand in ped_zones[i]:
                            p_pos[i] = cand
                    p_heading[i] = pick_2d_heading(
                        p_pos[i], p_heading[i], ped_zones[i], opt_cells, car, threat_bias, rng
                    )
            else:
                for i, p in enumerate(ped_paths):
                    if len(p) <= 1 or rng.random() < ped_pause_prob:
                        continue
                    nxt = p_idx[i] + p_dir[i]
                    if nxt < 0 or nxt >= len(p):
                        p_dir[i] = -p_dir[i]
                        nxt = p_idx[i] + p_dir[i]
                    p_idx[i] = nxt

            new_peds = _ped_pos()
            new_dels = _ped_deltas()

            min_ped_dist = min(abs(car[0] - pr) + abs(car[1] - pc) for (pr, pc) in new_peds)
            close_call = bool(min_ped_dist <= 2)
            if close_call:
                close_calls += 1

            ped_hit = any(
                car == new_peds[i] or (cur_peds[i] == car and new_peds[i] == old_car)
                for i in range(len(new_peds))
            )
            waited = bool(exec_a == 4)
            if waited:
                yields += 1

            if ped_hit:
                r, done, outcome = -15.0, True, "ped_crash"
            elif car == goal:
                r, done, outcome = 20.0, True, "success"
            else:
                new_dist = abs(car[0] - goal[0]) + abs(car[1] - goal[1])
                r = -0.12 + 0.25 * (old_dist - new_dist) - (0.35 if wall_bump else 0.0)
                done = (step == max_steps)
                outcome = "timeout" if done else "running"

            total_ret += r
            hist.append({
                "step": step, "car": car, "peds": new_peds, "ped_deltas": new_dels,
                "action": ACTION_NAMES_5[a], "action_idx": a,
                "waited": waited, "slipped": slipped, "dropped": False, "close_call": close_call,
                "reward": float(r), "total_reward": float(total_ret), "q_vals": q_vals, "outcome": outcome
            })
            if done:
                break

        score = (
            (100.0 if hist[-1]["outcome"] == "success" else 0.0)
            + 12.0 * min(yields, 3)
            + 5.0 * min(close_calls, 5)
            + total_ret
        )
        if score > best_score:
            best_score = score
            best_hist = hist
        if prefer_yield and hist[-1]["outcome"] == "success" and yields >= 1 and close_calls >= 2:
            break

    return grid, ped_paths, ped_zones, best_hist


def render_step_figure(grid, ped_paths, ped_zones, history, frame_idx, title_label, policy_map=None):
    rows, cols = len(grid), len(grid[0])
    h = history[frame_idx]
    action_labels = ACTION_NAMES_5 if len(h["q_vals"]) == 5 else ACTION_NAMES_4

    base_img = np.ones((rows, cols, 3))
    for r in range(rows):
        for c in range(cols):
            ch = grid[r][c]
            base_img[r, c] = (
                [0.20, 0.25, 0.33] if ch == "#" else
                [0.85, 0.93, 1.00] if ch == "S" else
                [0.78, 0.96, 0.85] if ch == "G" else [0.97, 0.98, 0.99]
            )

    if ped_paths:
        for p_path in ped_paths:
            for (pr, pc) in p_path:
                base_img[pr, pc] = [1.00, 0.93, 0.84]
    elif ped_zones:
        all_zone_cells = set().union(*ped_zones)
        for (pr, pc) in all_zone_cells:
            if grid[pr][pc] == ".":
                base_img[pr, pc] = [1.00, 0.95, 0.89]

    fig, (ax_g, ax_q) = plt.subplots(1, 2, figsize=(10.8, 4.9), gridspec_kw={"width_ratios": [1.28, 1.0]})
    ax_g.imshow(base_img)

    for r in range(rows):
        for c in range(cols):
            ch = grid[r][c]
            if ch == "#":
                ax_g.text(c, r, "CAR", color="#E2E8F0", ha="center", va="center", fontsize=6.5, fontweight="bold")
            elif ch == "S":
                y_off = r - 0.28 if policy_map else r
                ax_g.text(c, y_off, "START", color="#1D4ED8", ha="center", va="center", fontsize=6.2, fontweight="bold")
            elif ch == "G":
                ax_g.text(c, r, "BAY", color="#047857", ha="center", va="center", fontsize=7.5, fontweight="bold")

    if policy_map:
        occupied = {h["car"]} | set(h["peds"])
        font_sz = 12 if max(rows, cols) <= 8 else 9.5
        for (r, c), (sym, is_known, _) in policy_map.items():
            if (r, c) in occupied:
                continue
            y_pos_txt = r + 0.14 if grid[r][c] == "S" else r
            if not is_known:
                ax_g.text(c, y_pos_txt, sym, color="#94A3B8", ha="center", va="center",
                          fontsize=font_sz + 2, fontweight="bold", zorder=3)
            elif sym == "W":
                ax_g.text(c, y_pos_txt, "W", color="#7C3AED", ha="center", va="center",
                          fontsize=font_sz - 1, fontweight="bold", zorder=3)
            else:
                ax_g.text(c, y_pos_txt, sym, color="#0F172A", ha="center", va="center",
                          fontsize=font_sz, fontweight="bold", alpha=0.68, zorder=3)

    for p_path in ped_paths:
        ax_g.plot([c for (_, c) in p_path], [r for (r, _) in p_path], color="#EA580C", linestyle="--", lw=1.5, alpha=0.65)

    trail = [item["car"] for item in history[:frame_idx + 1]]
    if len(trail) > 1:
        ty, tx = zip(*trail)
        ax_g.plot(tx, ty, color="#2563EB", lw=2.3, alpha=0.8)

    if not ped_paths and h["peds"]:
        for idx_p in range(len(h["peds"])):
            ptrail = [item["peds"][idx_p] for item in history[:frame_idx + 1] if len(item["peds"]) > idx_p]
            if len(ptrail) > 1:
                py, px = zip(*ptrail)
                ax_g.plot(px, py, color="#EA580C", lw=1.6, linestyle=":", alpha=0.65, zorder=3)

    wait_pts = [item["car"] for item in history[:frame_idx + 1] if item["waited"]]
    if wait_pts:
        wy, wx = zip(*wait_pts)
        ax_g.scatter(wx, wy, color="#7C3AED", s=95, marker="s", edgecolors="white", lw=0.8, zorder=4)

    ped_dels = h.get("ped_deltas", [(0, 0)] * len(h["peds"]))
    for idx_p, (pr, pc) in enumerate(h["peds"]):
        pdr, pdc = ped_dels[idx_p] if idx_p < len(ped_dels) else (0, 0)
        if pdr != 0 or pdc != 0:
            ax_g.annotate(
                "", xy=(pc + 0.52 * pdc, pr + 0.52 * pdr), xytext=(pc, pr),
                arrowprops=dict(arrowstyle="->", color="#991B1B", lw=2.0), zorder=4
            )
        ax_g.scatter(pc, pr, s=330, c="#DC2626", edgecolors="white", lw=1.2, zorder=5)
        ax_g.text(pc, pr, f"P{idx_p + 1}", color="white", ha="center", va="center", fontsize=8, fontweight="bold", zorder=6)

    cr, cc = h["car"]
    car_col = (
        "#B91C1C" if "crash" in h["outcome"] else
        "#059669" if h["outcome"] == "success" else
        "#7C3AED" if h["waited"] else "#1D4ED8"
    )
    car_txt = "CRASH" if "crash" in h["outcome"] else "PARKED" if h["outcome"] == "success" else "YIELD" if h["waited"] else "AV"
    ax_g.scatter(cc, cr, s=430, c=car_col, marker="s", edgecolors="white", lw=1.4, zorder=7)
    ax_g.text(cc, cr, car_txt, color="white", ha="center", va="center", fontsize=6.8, fontweight="bold", zorder=8)

    ax_g.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax_g.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax_g.grid(which="minor", color="#CBD5E1", lw=0.9)
    ax_g.set_xticks(range(cols))
    ax_g.set_yticks(range(rows))
    sub_pol = " | Policy: ↑↓←→ Move, W=Wait, ·=Unseen" if policy_map else ""
    ax_g.set_title(f"Step {h['step']} / {len(history) - 1} | Pos: {h['car']}{sub_pol}", fontweight="bold", fontsize=9.5)

    q_vals = np.asarray(h["q_vals"], dtype=np.float64)
    y_pos = np.arange(len(action_labels))
    bar_cols = [
        ("#7C3AED" if i == 4 else "#2563EB") if h["action_idx"] == i else "#CBD5E1"
        for i in range(len(action_labels))
    ]
    bars = ax_q.barh(y_pos, q_vals, color=bar_cols, edgecolor="#475569", lw=0.7)
    ax_q.axvline(0.0, color="#64748B", lw=1.0, linestyle="--")
    ax_q.set_yticks(y_pos)
    ax_q.set_yticklabels(action_labels, fontweight="bold")
    ax_q.invert_yaxis()
    pad = max(1.5, 0.25 * (np.max(np.abs(q_vals)) + 1.0))
    ax_q.set_xlim(min(np.min(q_vals) - pad, -2.0), max(np.max(q_vals) + pad, 2.0))
    ax_q.set_xlabel("Action Q-Value")
    ax_q.grid(axis="x", alpha=0.25)
    for b, val in zip(bars, q_vals):
        ax_q.text(val + (0.12 if val >= 0 else -0.12), b.get_y() + b.get_height() / 2,
                  f"{val:+.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=8.5, fontweight="bold")
    ax_q.set_title(f"Decision Q-Values ({h['action']})", fontweight="bold")

    fig.suptitle(
        f"{title_label}  |  Step Reward: {h['reward']:+.2f}  |  Total Return: {h['total_reward']:+.2f}  |  {h['outcome'].upper()}",
        fontsize=11, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


st.title("🚗 Autonomous Parking RL — Interactive Playback Prototype")

bundle = load_bundle()
if bundle is None:
    st.error("`parking_demo_bundle.pkl` not found! Please run Cell 14 in your Jupyter Notebook first to export trained models.")
    st.stop()

# [EDIT 5A] Expanded sidebar options for all 5 static paradigms + Dynamic Blind Baseline
with st.sidebar:
    st.header("Simulation Settings")
    scenario = st.radio(
        "Environment Mode",
        ["Dynamic Pedestrian Lot (2 Pedestrians)", "Static / Noisy Lot (Multi-Map)"]
    )
    map_name = st.selectbox("Parking Map Layout", list(bundle["maps"].keys()))
    show_policy = st.checkbox("🧭 Show Learned Policy Arrows", value=True)

    if scenario.startswith("Dynamic"):
        agent_choice = st.selectbox("Agent", DYNAMIC_AGENT_OPTIONS)
        ped_mode = st.selectbox(
            "Pedestrian Range / Behavior",
            [
                "Wide 2D Free-Roam (Full Aisles)",
                "Extended Multi-Turn Loop (8-11 Cells)",
                "Standard 1D Corridor (Original 5 Cells)"
            ]
        )
        threat_bias = st.slider(
            "Cross-Path Threat Bias", 0.0, 1.0, 0.45, 0.05,
            disabled=not ped_mode.startswith("Wide 2D")
        )
        slip_prob = st.slider("Steering Slip Prob", 0.0, 0.30, 0.10, 0.05)
        ped_pause = st.slider("Pedestrian Pause Prob", 0.0, 0.50, 0.15, 0.05)
        prefer_yield = st.checkbox(
            "Auto-pick episode with threat & yield",
            value=True,
            disabled=(agent_choice == "Static DP (Blind Baseline)"),
        )
        w_ql = 0.5
    else:
        agent_choice = st.selectbox("Policy", STATIC_ALGO_OPTIONS)
        w_ql = st.slider(
            "Hybrid Weight (w_QL)", 0.0, 1.0, 0.5, 0.1,
            disabled=(agent_choice != "Hybrid Ensemble"),
        )
        slip_prob = st.slider("Steering Slip Prob", 0.0, 0.30, 0.15, 0.05)
        dropout_rate = st.slider("Sensor Dropout Rate", 0.0, 0.50, 0.20, 0.05)
        handler = st.selectbox("Dropout Handler", ["dead_reckoning", "forward_fill", "random"])
        ped_mode = "Standard"
        threat_bias = 0.0

    seed = st.number_input("Simulation Seed", min_value=1, max_value=99999, value=2025, step=1)
    play_speed = st.slider("Auto-Play Delay (sec/step)", 0.15, 1.50, 0.55, 0.05)

    if st.button("🎲 Generate / Rollout New Episode", type="primary", use_container_width=True):
        st.session_state["seed_bump"] = st.session_state.get("seed_bump", 0) + 1

active_seed = int(seed) + st.session_state.get("seed_bump", 0)

cfg_key = (
    scenario, map_name, agent_choice, active_seed, slip_prob,
    (ped_mode, threat_bias, ped_pause, prefer_yield) if scenario.startswith("Dynamic")
    else (dropout_rate, handler, w_ql)
)
if st.session_state.get("cfg_key") != cfg_key:
    if scenario.startswith("Dynamic"):
        grid, ped_paths, ped_zones, history = rollout_dynamic_episode(
            map_name, bundle["maps"][map_name], bundle, agent_type=agent_choice,
            ped_mode=ped_mode, threat_bias=threat_bias,
            slip_prob=slip_prob, ped_pause_prob=ped_pause,
            prefer_yield=prefer_yield, base_seed=active_seed
        )
    else:
        grid, ped_paths, ped_zones, history = rollout_static_episode(
            map_name, bundle["maps"][map_name], bundle, policy_mode=agent_choice,
            w_ql=w_ql, slip_prob=slip_prob, dropout_rate=dropout_rate,
            handler=handler, seed=active_seed
        )
    st.session_state["cfg_key"] = cfg_key
    st.session_state["sim_data"] = (grid, ped_paths, ped_zones, history)
    st.session_state["frame_idx"] = 0

grid, ped_paths, ped_zones, history = st.session_state["sim_data"]
max_frame = len(history) - 1

final_step = history[-1]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Final Outcome", final_step["outcome"].upper())
c2.metric("Total Steps", f"{max_frame}")
c3.metric("Cumulative Return", f"{final_step['total_reward']:+.2f}")
c4.metric("Yield / Wait Count", f"{sum(1 for x in history if x['waited'])}")
c5.metric("Close Encounters (d≤2)", f"{sum(1 for x in history if x.get('close_call'))}")

col_play, col_prev, col_next, col_slider = st.columns([1.2, 0.8, 0.8, 4.2])
play_clicked = col_play.button("▶ Auto Play", use_container_width=True)
if col_prev.button("⏮ Prev", use_container_width=True):
    st.session_state["frame_idx"] = max(0, st.session_state["frame_idx"] - 1)
if col_next.button("⏭ Next", use_container_width=True):
    st.session_state["frame_idx"] = min(max_frame, st.session_state["frame_idx"] + 1)

st.session_state["frame_idx"] = col_slider.slider(
    "Step Scrubber (Drag to inspect any step)", 0, max_frame, st.session_state["frame_idx"]
)

plot_slot = st.empty()
title_text = f"{agent_choice} ({map_name})"


def _draw_frame(idx):
    h_cur = history[idx]
    pol = compute_policy_grid(
        grid, map_name, bundle, scenario, agent_choice,
        w_ql=w_ql, cur_peds=h_cur["peds"], cur_ped_deltas=h_cur["ped_deltas"]
    ) if show_policy else None
    fig = render_step_figure(grid, ped_paths, ped_zones, history, idx, title_text, policy_map=pol)
    plot_slot.pyplot(fig, clear_figure=True)
    plt.close(fig)


if play_clicked:
    for idx in range(st.session_state["frame_idx"], max_frame + 1):
        st.session_state["frame_idx"] = idx
        _draw_frame(idx)
        time.sleep(play_speed)
else:
    _draw_frame(st.session_state["frame_idx"])

with st.expander("📋 View Full Step-by-Step Trajectory Log"):
    df_log = pd.DataFrame([
        {
            "Step": x["step"], "Car Pos": str(x["car"]), "Pedestrians": str(x["peds"]),
            "Action": x["action"], "Close (d≤2)": x.get("close_call", False),
            "Slipped": x["slipped"], "Sensor Drop": x["dropped"],
            "Reward": round(x["reward"], 2), "Total Return": round(x["total_reward"], 2),
            "Status": x["outcome"]
        }
        for x in history
    ])
    st.dataframe(df_log, use_container_width=True, hide_index=True)

# [EDIT 5B] Built-in Benchmark Summary & Figures viewer from Cell 17-18
with st.expander("📊 Benchmark Summary & Figures (Cell 17–18)"):
    summary = bundle.get("final_benchmark_summary", {})
    if summary.get("static_table"):
        st.markdown("**1. Static 5-Paradigm Benchmark (1,000-ep Shared-Seed Evaluation)**")
        st.dataframe(pd.DataFrame(summary["static_table"]), use_container_width=True, hide_index=True)
    if summary.get("dynamic_wide2d_table"):
        st.markdown("**2. Wide-2D Dynamic Pedestrian Benchmark**")
        st.dataframe(pd.DataFrame(summary["dynamic_wide2d_table"]), use_container_width=True, hide_index=True)

    fig1_p = BASE_DIR / "fig_static_paradigms.png"
    fig2_p = BASE_DIR / "fig_dynamic_comparison.png"
    if fig1_p.exists() or fig2_p.exists():
        fc1, fc2 = st.columns(2)
        if fig1_p.exists():
            fc1.image(str(fig1_p), caption="Static Paradigms Comparison", use_container_width=True)
        if fig2_p.exists():
            fc2.image(str(fig2_p), caption="Dynamic Wide-2D Comparison", use_container_width=True)
