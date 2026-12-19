# -*- coding: utf-8 -*-
"""L08. POMCP  ·  HiddenGoalGrid   (단일 파일: 다른 모듈을 import하지 않음)

계보     : MuZero  →  POMCP
바뀐 것   : belief state(입자) MCTS 계획
게임     : HiddenGoalGrid 
실행     : python HiddenGoalGrid/L08_POMCP.py --seed 10          (결과: runs/POMCP_HiddenGoalGrid/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — POMCP   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : generative model (s, a) → (s', o, r) of the hidden-goal grid; belief = particles of the hidden state   ◀
    (5 × 5 grid, the goal is one of two corners, a noisy direction signal is observed each step)
Parameters : simulations per step, UCB constant c, number of particles, search depth, γ (no learning: pure planning)
for episode = 1, … do
    Initial belief: particles from the prior, kept if consistent with the first observation (rejection)   ◀
    for each simulation: draw a state from the belief, descend the history tree by UCB, expand, random rollout, back up   ◀
    Take the action with the highest value; observe o
    New root = the child for (a, o); refill its particles by rejection sampling with the observation likelihood   ◀
end for
"""

import argparse
import csv
import itertools
import json
import os
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


NAME = "POMCP_HiddenGoalGrid"
ENV_ID = "HiddenGoalGrid"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=1500, simulations=200, ucb_c=10.0, particles=200,
    max_depth=30, gamma=0.95, p_obs=0.85,
)

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 장치, 성공 판정, 관측 인코더, 기록·판정
# ======================================================================
def make_env():
    return gym.make(ENV_ID, **ENV_KWARGS)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(prefer):
    """cuda를 요청했는데 없으면 조용히 CPU로 바꾸지 않고 멈춘다."""
    if prefer == "auto":
        prefer = "cuda" if torch.cuda.is_available() else "cpu"
    if prefer.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("device=cuda was requested but CUDA is not available")
    return torch.device(prefer)


def is_success(terminated, reward):
    """MountainCar·Acrobot·Taxi: 목표 도달 = terminated."""
    return bool(terminated)


class ObsEncoder(nn.Module):
    """연속 관측 → observation_space의 low/high로 [-1, 1] 정규화. 범위가 ±∞인 차원은 그대로 둔다."""

    def __init__(self, space):
        super().__init__()
        low = torch.as_tensor(space.low, dtype=torch.float32)
        high = torch.as_tensor(space.high, dtype=torch.float32)
        finite = torch.isfinite(low) & torch.isfinite(high)
        self.register_buffer("center", torch.where(finite, (high + low) / 2, torch.zeros_like(low)))
        self.register_buffer("scale", torch.where(finite, (high - low) / 2, torch.ones_like(low)))
        self.out_dim = int(space.shape[0])

    def forward(self, x):
        return (x.float() - self.center) / self.scale


def to_t(x, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


class Recorder:
    """train.csv / eval.csv / summary.json / curve.png. 판정은 학습 episode 이동 평균."""

    def __init__(self, out_dir, name, seed, window=100):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.name, self.seed, self.window = out_dir, name, seed, window
        self.threshold = None                      # MPE에는 기준값이 없다 (학습 곡선만 본다)
        self.returns, self.evals = [], []
        self.solved_episode = self.solved_step = self.first_success_step = None
        self.t0 = time.time()
        self.f_train = open(os.path.join(out_dir, "train.csv"), "w", newline="", encoding="utf-8")
        self.w_train = csv.writer(self.f_train)
        self.w_train.writerow(["step", "episode", "return", "length", "success", "ma"])
        print(f"[run] {name} env={ENV_ID} {ENV_KWARGS} seed={seed} threshold={self.threshold} out={out_dir}", flush=True)

    def episode(self, step, ret, length, success):
        self.returns.append(ret)
        ep = len(self.returns) - 1
        if success and self.first_success_step is None:
            self.first_success_step = step
        ma = float(np.mean(self.returns[-self.window:])) if len(self.returns) >= self.window else None
        if ma is not None and self.threshold is not None and self.solved_episode is None and ma >= self.threshold:
            self.solved_episode, self.solved_step = ep, step
        self.w_train.writerow([step, ep, round(ret, 4), length, int(success), "" if ma is None else round(ma, 4)])
        if ep % 100 == 0:
            self.f_train.flush()
            print(f"[ep {ep}] step={step} return={ret:.2f} ma={ma} solved={self.solved_episode}", flush=True)

    def evaluate(self, act_greedy, step, n_episodes):
        env = make_env()
        rets, succ = [], 0
        for k in range(n_episodes):
            s, _ = env.reset(seed=self.seed + 10_000 + k)
            ret = 0.0
            while True:
                s, r, terminated, truncated, _ = env.step(act_greedy(s))
                ret += float(r)
                if terminated or truncated:
                    succ += int(is_success(terminated, r))
                    break
            rets.append(ret)
        self.evals.append((step, float(np.mean(rets)), succ / n_episodes))
        env.close()

    def close(self):
        self.f_train.close()
        with open(os.path.join(self.out_dir, "eval.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "eval_return_mean", "eval_success_rate"])
            w.writerows(self.evals)
        r = np.asarray(self.returns, dtype=float)
        last = r[-self.window:] if len(r) else np.zeros(1)
        summary = dict(name=self.name, env=ENV_ID, env_kwargs=ENV_KWARGS, seed=self.seed, threshold=self.threshold,
                       episodes=len(r), solved=self.solved_episode is not None, solved_episode=self.solved_episode,
                       solved_step=self.solved_step, first_success_step=self.first_success_step,
                       final_mean=float(last.mean()), final_std=float(last.std()),
                       eval_last=self.evals[-1] if self.evals else None, wall_sec=round(time.time() - self.t0, 1))
        with open(os.path.join(self.out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            ax[0].plot(r, alpha=0.3, label="return")
            if len(r) >= self.window:
                ax[0].plot(np.arange(self.window - 1, len(r)), np.convolve(r, np.ones(self.window) / self.window, "valid"), label="ma100")
            if self.threshold is not None:
                ax[0].axhline(self.threshold, color="k", ls="--", lw=0.8)
            ax[0].set_title(f"{self.name} seed{self.seed}")
            ax[0].legend()
            if self.evals:
                e = np.asarray(self.evals)
                ax[1].plot(e[:, 0], e[:, 1], label="greedy eval return")
                ax[1].legend()
            fig.tight_layout()
            fig.savefig(os.path.join(self.out_dir, "curve.png"), dpi=100)
            plt.close(fig)
        except Exception as ex:
            print(f"[plot] skipped: {ex}")
        print(f"[done] solved={summary['solved']} solved_episode={self.solved_episode} "
              f"final_mean={summary['final_mean']:.3f} wall={summary['wall_sec']}s", flush=True)
        print("RL_RUN_END status=ok", flush=True)


class HiddenGoalGrid:
    """5×5 격자, 가운데에서 시작. 목표는 오른쪽 위 또는 왼쪽 아래 모서리 중 하나(숨김).
    관측 = 목표 방향 신호(정확도 p_obs), 모서리 두 곳에 들어가면 끝: 맞으면 +10, 틀리면 −10, step마다 −0.1, 최대 30 step."""
    n, corners = 5, ((0, 4), (4, 0))
    moves = ((-1, 0), (1, 0), (0, -1), (0, 1))

    def __init__(self, p_obs, rng):
        self.p_obs, self.rng = p_obs, rng

    def reset(self):
        self.pos, self.goal, self.t = (2, 2), int(self.rng.integers(2)), 0
        return self.observe(self.goal)

    def observe(self, goal, rng=None):
        rng = rng or self.rng
        return goal if rng.random() < self.p_obs else 1 - goal

    def sim_step(self, pos, goal, a, t, rng):
        """생성 모형 (계획에서도 같은 것을 쓴다). 반환: (pos', obs, r, done)."""
        dr, dc = self.moves[a]
        pos2 = (min(max(pos[0] + dr, 0), self.n - 1), min(max(pos[1] + dc, 0), self.n - 1))
        if pos2 in self.corners:
            return pos2, None, (10.0 if self.corners.index(pos2) == goal else -10.0), True
        return pos2, self.observe(goal, rng), -0.1, t + 1 >= 30

    def step(self, a):
        self.pos, o, r, done = self.sim_step(self.pos, self.goal, a, self.t, self.rng)
        self.t += 1
        return o, r, done


class HNode:
    __slots__ = ("N", "V", "children", "particles")

    def __init__(self):
        self.N, self.V, self.children, self.particles = 0, 0.0, {}, []


def pomcp_plan(env, root, pos, t, cfg, rng):
    """POMCP: 루트 belief(입자)에서 상태를 뽑아 UCB 트리 탐색, 새 노드는 무작위 rollout."""
    def rollout(pos, goal, t, depth):
        ret, disc = 0.0, 1.0
        for d in range(depth, cfg["max_depth"]):
            pos, o, r, done = env.sim_step(pos, goal, int(rng.integers(4)), t, rng)
            ret += disc * r
            disc *= cfg["gamma"]
            t += 1
            if done:
                break
        return ret

    def simulate(node, pos, goal, t, depth):
        if depth >= cfg["max_depth"]:
            return 0.0
        if not node.children:
            node.children = {a: HNode() for a in range(4)}
            return rollout(pos, goal, t, depth)
        logN = np.log(node.N + 1)
        a = max(range(4), key=lambda b: float("inf") if node.children[b].N == 0
                else node.children[b].V + cfg["ucb_c"] * np.sqrt(logN / node.children[b].N))
        pos2, o, r, done = env.sim_step(pos, goal, a, t, rng)
        ch = node.children[a]
        q = r
        if not done:
            obs_node = ch.children.setdefault(("o", o), HNode())
            obs_node.particles.append(goal)
            q += cfg["gamma"] * simulate(obs_node, pos2, goal, t + 1, depth + 1)
        ch.N += 1
        ch.V += (q - ch.V) / ch.N
        node.N += 1
        return q

    for _ in range(cfg["simulations"]):
        goal = int(rng.choice(root.particles))                  # belief에서 상태 표본
        simulate(root, pos, goal, t, 0)
    acts = {a: ch for a, ch in root.children.items() if isinstance(a, int)}
    return max(acts, key=lambda a: acts[a].V)


# ======================================================================
# train(): 의사코드 순서 (계획만, 학습 없음)
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = HiddenGoalGrid(cfg["p_obs"], rng)
    rec = Recorder(out_dir, name, seed)
    t0 = time.time()
    rand_rets, step = [], 0
    # [PC] Input  : generative model (s, a) → (s', o, r) of the hidden-goal grid; belief = particles of the hidden state
    # [PC] Parameters : simulations per step, UCB constant c, number of particles, search depth, γ (no learning: pure planning)
    n_ep = max(1, total_steps // 30)
    # [PC] for episode = 1, … do
    for ep in range(n_ep):
        o = env.reset()
        # [PC] Initial belief: particles from the prior, kept if consistent with the first observation (rejection)
        root = HNode()
        root.particles = [g for g in rng.integers(0, 2, cfg["particles"]) if rng.random() < (cfg["p_obs"] if g == o else 1 - cfg["p_obs"])]
        ret, length = 0.0, 0
        while True:
            # [PC] for each simulation: draw a state from the belief, descend the history tree by UCB, expand, random rollout, back up
            a = pomcp_plan(env, root, env.pos, env.t, cfg, rng)
            # [PC] Take the action with the highest value; observe o
            o, r, done = env.step(a)
            ret += r
            length += 1
            step += 1
            if done:
                break
            # [PC] New root = the child for (a, o); refill its particles by rejection sampling with the observation likelihood
            nxt = root.children[a].children.get(("o", o))
            root = nxt if nxt is not None and nxt.particles else HNode()
            while len(root.particles) < cfg["particles"]:            # 입자 보충 (관측 가능도로 거부 표본)
                g = int(rng.integers(2))
                if rng.random() < (cfg["p_obs"] if g == o else 1 - cfg["p_obs"]):
                    root.particles.append(g)
        rec.episode(step, ret, length, ret > 0)
    # 의사코드 밖: 기준값 (무작위 정책, 목표를 아는 최적 정책 = 2 step 이동 후 도착)
    for _ in range(200):
        env.reset()
        ret = 0.0
        while True:
            _, r, done = env.step(int(rng.integers(4)))
            ret += r
            if done:
                break
        rand_rets.append(ret)
    optimal = -0.1 * 3 + 10.0                                       # 가운데에서 모서리까지 4 step (마지막 step은 +10)
    rnd, final = float(np.mean(rand_rets)), float(np.mean(rec.returns[-100:]))
    extra = dict(random_return=round(rnd, 3), optimal_known_goal=optimal, normalized=round(100 * (final - rnd) / (optimal - rnd), 2))
    print(f"[pomcp] random={rnd:.2f} optimal(known goal)={optimal:.2f} normalized={extra['normalized']} ({time.time() - t0:.0f}s)", flush=True)
    rec.close()
    path = os.path.join(out_dir, "summary.json")                   # 학습 확인은 normalized >= 50으로 판정 (계획만 하므로)
    with open(path, encoding="utf-8") as f:
        summary = json.load(f)
    summary.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="environment step budget (default: CFG['total_steps'])")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{args.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.steps or CFG["total_steps"], out, args.device, NAME)

