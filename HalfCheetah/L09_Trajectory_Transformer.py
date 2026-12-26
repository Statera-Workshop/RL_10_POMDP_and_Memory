# -*- coding: utf-8 -*-
"""L09. Trajectory Transformer  ·  HalfCheetah   (단일 파일: 다른 모듈을 import하지 않음)

계보     : Decision Transformer  →  Trajectory Transformer
바뀐 것   : (s, a, r, R) 차원별 토큰의 Transformer + beam 계획
게임     : HalfCheetah-v5 
실행     : python HalfCheetah/L09_Trajectory_Transformer.py --seed 10          (예산 --steps = gradient step 수, 결과: runs/Trajectory_Transformer_HalfCheetah/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           학습은 고정 데이터셋 D만 쓰고 환경은 평가에만 쓴다. 판정 = 최종 평가 episode의 평균 반환
           (100개 이상이면 reward_threshold 판정). summary.json에 BC 기준선과 정규화 점수를 함께 저장.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Trajectory Transformer   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : per-dimension quantile tokenizer of (s, a, r, R) (R = discounted return-to-go), causal Transformer over the tokens
             planning: sampled beam of W candidates over H steps (actions sampled, r and R by expectation, next states sampled),
             score Σ γ^h r̂_h + γ^(H−1) R̂_H; execute the first action of the best candidate
Parameters : α, |B|, sequence length, bins V, beam W, planning horizon H
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    Sample |B| trajectory segments from D (inside one episode)
    Update on the next-token cross-entropy over all dimensions
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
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


NAME = "Trajectory_Transformer_HalfCheetah"
ENV_ID = "HalfCheetah-v5"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=30000, batch_size=64, gamma=0.99, tau=0.005,
    hidden=256, data_episodes=60, noise_sigma=0.3, eval_interval=10000,
    eval_episodes=1, eval_runs=10, bc_steps=20000, lr=0.0003,
    seq_len=8, bins=64, d_model=128, n_layer=4,
    n_head=4, beam=32, plan_horizon=3, temperature=1.0,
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
    """Pendulum·HalfCheetah: 종료 상태가 없어 성공 개념 없음 (판정은 반환 기준값으로만)."""
    return False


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
        self.threshold = gym.spec(ENV_ID).reward_threshold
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


# ======================================================================
# 고정 데이터셋 D (의사코드 D): 무작위 정책 · 규칙 정책 · 잡음 섞은 규칙 정책의 episode를 1/3씩
# ======================================================================
_env = make_env()
DISCRETE = isinstance(_env.action_space, gym.spaces.Discrete)
_env.close()
# 규칙 정책 = 손으로 맞춘 개방 루프 사인파 보행 (시간 t만 사용). 측정 평균 약 1,600 (시드 10-17).
GAIT_PERIOD = 12
GAIT_PHASE = np.array([4.96, 0.14, 3.87, 1.57, 5.69, 3.08], dtype=np.float32)
GAIT_AMP = np.array([0.84, 0.88, 1.00, 0.99, 0.94, 0.85], dtype=np.float32)


def rule_action(env, s, t):
    """HalfCheetah: 사인파 보행."""
    return np.clip(GAIT_AMP * np.sin(2 * np.pi * t / GAIT_PERIOD + GAIT_PHASE), -1, 1).astype(np.float32)


def behavior_action(kind, env, s, t, rng, cfg):
    """kind 0 = 무작위, 1 = 규칙, 2 = 잡음 섞은 규칙."""
    if kind == 0:
        return env.action_space.sample()
    a = rule_action(env, s, t)
    if kind == 1:
        return a
    if DISCRETE:
        return env.action_space.sample() if rng.random() < cfg["noise_eps"] else a
    return np.clip(a + cfg["noise_sigma"] * rng.standard_normal(a.shape), -1, 1).astype(np.float32)


def collect_dataset(n_episodes, seed, cfg):
    """의사코드 D. 반환: transition 배열 + episode별 (시작 위치, 길이, 반환, 종류)."""
    env = make_env()
    env.action_space.seed(seed + 30_000)
    rng = np.random.default_rng(seed + 30_000)
    obs, act, rew, nxt, done, eps = [], [], [], [], [], []
    for k in range(n_episodes):
        kind = k % 3
        s, _ = env.reset(seed=seed + 30_000 + k)
        start, ret, t = len(obs), 0.0, 0
        while True:
            a = behavior_action(kind, env, s, t, rng, cfg)
            s2, r, terminated, truncated, _ = env.step(a)
            obs.append(s)
            act.append(a)
            rew.append(float(r))
            nxt.append(s2)
            done.append(float(terminated))
            ret += float(r)
            t += 1
            s = s2
            if terminated or truncated:
                break
        eps.append((start, t, ret, kind))
    env.close()
    data = dict(obs=np.asarray(obs), act=np.asarray(act), rew=np.asarray(rew, dtype=np.float32),
                next_obs=np.asarray(nxt), done=np.asarray(done, dtype=np.float32))
    if not DISCRETE:
        data["act"] = data["act"].astype(np.float32).reshape(len(obs), -1)
    return data, eps


# ======================================================================
# 신경망 정의 (의사코드 Input). 연속 관측은 데이터셋 평균·표준편차로 정규화, 행동은 [-1, 1]
# ======================================================================
class DataEncoder(nn.Module):
    def __init__(self, space, data_obs):
        super().__init__()
        self.discrete_obs = isinstance(space, gym.spaces.Discrete)
        if self.discrete_obs:
            self.n = int(space.n)
            self.out_dim = self.n
        else:
            x = torch.as_tensor(data_obs, dtype=torch.float32)
            self.register_buffer("mean", x.mean(0))
            self.register_buffer("std", x.std(0) + 1e-3)
            self.out_dim = int(space.shape[0])

    def forward(self, x):
        if self.discrete_obs:
            return F.one_hot(x.long().view(-1), self.n).float()
        return (x.float() - self.mean) / self.std


def mlp(i, o, h, n_hidden=2):
    layers, d = [], i
    for _ in range(n_hidden):
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


class QNet(nn.Module):
    """연속 행동: Q(s, a) 스칼라.  이산 행동: Q(s, ·) 벡터."""

    def __init__(self, enc, act_dim, hidden, discrete=False):
        super().__init__()
        self.enc, self.discrete = enc, discrete
        self.body = mlp(enc.out_dim + (0 if discrete else act_dim), act_dim if discrete else 1, hidden)

    def forward(self, x, a=None):
        if self.discrete:
            return self.body(self.enc(x))
        return self.body(torch.cat([self.enc(x), a], dim=-1)).squeeze(-1)


def seq_index(eps, L):
    """episode 안에서 길이 L인 구간의 시작 위치 (episode를 넘지 않음)."""
    return np.concatenate([np.arange(st, st + ln - L + 1) for st, ln, _, _ in eps if ln >= L]).astype(np.int64)


def discounted_rtg(rew, eps, gamma):
    """할인 반환-to-go Σ_k γ^k r_{t+k} (episode 끝까지)."""
    out = np.zeros_like(rew)
    for st, ln, _, _ in eps:
        acc = 0.0
        for t in reversed(range(st, st + ln)):
            acc = rew[t] + gamma * acc
            out[t] = acc
    return out


class Discretizer:
    """차원마다 따로 분위수 bin V개 (Janner 2021의 quantile 방식). 복원은 bin 안 자료의 평균."""

    def __init__(self, X, V):
        self.V = V
        qs = np.linspace(0, 1, V + 1)
        self.edges = np.quantile(X, qs, axis=0)                              # (V + 1, D)
        idx = self.encode(X)
        self.centers = np.stack([np.array([X[idx[:, d] == v, d].mean() if np.any(idx[:, d] == v)
                                           else 0.5 * (self.edges[v, d] + self.edges[v + 1, d]) for v in range(V)])
                                 for d in range(X.shape[1])], 1)             # (V, D)

    def encode(self, X):
        return np.stack([np.clip(np.searchsorted(self.edges[1:-1, d], X[:, d], side="right"), 0, self.V - 1)
                         for d in range(X.shape[1])], 1)


class TrajGPT(nn.Module):
    """토큰 = (s_1 … s_n, a_1 … a_m, r, R) 차원별 bin. 차원마다 다른 임베딩 범위, 출력은 다음 토큰의 bin V개."""

    def __init__(self, D, V, L, d_model, n_layer, n_head):
        super().__init__()
        self.D, self.V = D, V
        self.tok = nn.Embedding(D * V, d_model)
        self.pos = nn.Embedding(L * D, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_head, 4 * d_model, dropout=0.1, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, n_layer, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, V)

    def forward(self, tokens):
        """tokens (B, K) bin 번호, 위치 k의 차원 = k mod D. 반환 (B, K, V) = 위치 k + 1의 bin logits."""
        K = tokens.shape[1]
        dim = torch.arange(K, device=tokens.device) % self.D
        x = self.tok(tokens + dim * self.V) + self.pos(torch.arange(K, device=tokens.device))
        mask = torch.triu(torch.full((K, K), float("-inf"), device=tokens.device), 1)
        return self.head(self.ln(self.tf(x, mask=mask)))


class OfflineRecorder(Recorder):
    """summary.json에 관문 값(데이터 수집 정책·BC 기준선·정규화 점수)을 더한다."""
    extra = {}

    def close(self):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            super().close()
        path = os.path.join(self.out_dir, "summary.json")
        with open(path, encoding="utf-8") as f:
            summary = json.load(f)
        summary.update(self.extra)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print("[offline] " + ", ".join(f"{k}={v}" for k, v in self.extra.items()), flush=True)
        print(buf.getvalue(), end="", flush=True)


# ======================================================================
# train(): 의사코드 순서 (예산 total_steps = gradient step 수, 환경 step이 아님)
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:                                     # 의사코드 밖: smoke 등 짧은 실행은 데이터·평가를 줄인다
        cfg.update(data_episodes=6, eval_runs=2, eval_episodes=1, bc_steps=200, vae_steps=200, eval_interval=1000)
        print("[quick] small budget: dataset, BC baseline and evaluation are reduced", flush=True)
    if quick:
        cfg.update(beam=2, plan_horizon=1, eval_interval=total_steps, n_layer=1, seq_len=4, d_model=64)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    device = pick_device(device)
    rec = OfflineRecorder(out_dir, name, seed)
    B, gamma, tau = cfg["batch_size"], cfg["gamma"], cfg.get("tau", 0.005)
    act_dim = int(env.action_space.n) if DISCRETE else int(env.action_space.shape[0])

    # [PC] D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise
    data, eps = collect_dataset(cfg["data_episodes"], seed, cfg)
    N = len(data["rew"])
    kind_ret = [float(np.mean([e[2] for e in eps if e[3] == k])) for k in range(3)]
    print(f"[data] transitions={N} episodes={len(eps)} return random={kind_ret[0]:.2f} rule={kind_ret[1]:.2f} "
          f"noisy={kind_ret[2]:.2f} mean={np.mean([e[2] for e in eps]):.2f}", flush=True)
    T = {k: to_t(v, device, torch.long if (k == "act" and DISCRETE) or (k in ("obs", "next_obs") and v.dtype.kind == "i")
                 else torch.float32) for k, v in data.items()}

    def batch(n=B):
        i = torch.as_tensor(rng.integers(0, N, size=n), device=device)
        return T["obs"][i], T["act"][i], T["rew"][i], T["next_obs"][i], T["done"][i]

    def soft(net, targ):
        with torch.no_grad():
            for p, pt in zip(net.parameters(), targ.parameters()):
                pt.mul_(1 - tau).add_(tau * p)

    def copy_of(net):
        import copy
        t = copy.deepcopy(net)
        for p in t.parameters():
            p.requires_grad_(False)
        return t

    enc = DataEncoder(env.observation_space, data["obs"]).to(device)
    H = cfg["hidden"]
    # [PC] Input  : per-dimension quantile tokenizer of (s, a, r, R) (R = discounted return-to-go), causal Transformer over the tokens
    n_obs = enc.out_dim
    S_mu, S_sd = data["obs"].mean(0), data["obs"].std(0) + 1e-3
    norm_s = lambda x: (np.asarray(x, np.float32) - S_mu) / S_sd
    rtg = discounted_rtg(data["rew"], eps, gamma)
    L, V = cfg["seq_len"], cfg["bins"]
    X_all = np.concatenate([data["obs"], data["act"], data["rew"][:, None], rtg[:, None]], 1).astype(np.float64)
    disc = Discretizer(X_all, V)
    D = X_all.shape[1]
    T["tok"] = to_t(disc.encode(X_all), device, torch.long)
    model = TrajGPT(D, V, L, cfg["d_model"], cfg["n_layer"], cfg["n_head"]).to(device)
    starts = seq_index(eps, L)
    # [PC] Parameters : α, |B|, sequence length, bins V, beam W, planning horizon H
    opt = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    centers = torch.as_tensor(disc.centers, device=device, dtype=torch.float32)

    @torch.no_grad()
    def policy(s):
        """표본 beam 계획 (Janner 2021의 beam search를 단순화): W개 후보가 행동 토큰을 표본하고, 보상·가치 토큰은
        기댓값, 다음 상태 토큰은 표본으로 이어 간다. 점수 = Σ γ^h r̂_h + γ^(H−1) R̂_H. 가장 좋은 후보의 첫 행동."""
        W, Hp = cfg["beam"], cfg["plan_horizon"]
        full = np.concatenate([np.asarray(s, np.float64), np.zeros(D - n_obs)])[None]
        st = torch.as_tensor(disc.encode(full), device=device)[:, :n_obs].repeat(W, 1)
        seq, score, first = st, torch.zeros(W, device=device), None
        for h in range(Hp):
            for d in range(n_obs, D):
                logits = model(seq)[:, -1]
                if d < n_obs + act_dim:
                    nxt = torch.distributions.Categorical(logits=logits / cfg["temperature"]).sample()
                else:
                    p = logits.softmax(-1)
                    val = (p * centers[:, d]).sum(-1)
                    nxt = (p * torch.arange(V, device=device)).sum(-1).round().long()
                    if d == n_obs + act_dim:
                        score += gamma ** h * val
                    elif h == Hp - 1:
                        score += gamma ** h * val
                seq = torch.cat([seq, nxt[:, None]], 1)
            if first is None:
                first = seq[:, n_obs:n_obs + act_dim].clone()
            if h < Hp - 1:
                for d in range(n_obs):
                    logits = model(seq)[:, -1]
                    seq = torch.cat([seq, torch.distributions.Categorical(logits=logits).sample()[:, None]], 1)
        best = int(score.argmax())
        a = centers[first[best], torch.arange(n_obs, n_obs + act_dim, device=device)]
        return a.cpu().numpy().astype(np.float32).clip(-1, 1)

    def run_episodes(make_policy, n, start_seed, label=False):
        """정책 실행 (평가만, 데이터에 넣지 않음). make_policy()는 episode마다 새 정책(DT는 상태가 있음)."""
        rets, total = [], 0
        for k in range(n):
            pol = make_policy()
            s, _ = env.reset(seed=start_seed + k)
            ret, length, r = 0.0, 0, None
            while True:
                a = pol(s, r) if method_is_dt else pol(s)
                s, r, terminated, truncated, _ = env.step(a)
                ret += float(r)
                length += 1
                total += 1
                if terminated or truncated:
                    break
            rets.append(ret)
            if label:
                rec.episode(total, ret, length, is_success(terminated, r))
        return float(np.mean(rets))
    method_is_dt = False
    make_policy = lambda: policy

    t0 = time.time()
    # [PC] for g = 1, G do   (gradient steps on the fixed dataset)
    for g in range(1, total_steps + 1):
        # [PC] Sample |B| trajectory segments from D (inside one episode)
        j = torch.as_tensor(starts[rng.integers(0, len(starts), B)], device=device)
        tok = T["tok"][j[:, None] + torch.arange(L, device=device)[None]].reshape(B, -1)
        # [PC] Update on the next-token cross-entropy over all dimensions
        logits = model(tok[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, V), tok[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        info = f"loss={loss.detach().item():.4f}"
        if g % cfg["eval_interval"] == 0 or g == total_steps:
            # [PC] every K steps: run the greedy policy in the environment (evaluation only, not stored)
            ev = run_episodes(make_policy, cfg["eval_episodes"], seed + 10_000)
            rec.evals.append((g, ev, 0.0))
            print(f"[g {g}] eval_return={ev:.2f} {info} ({time.time() - t0:.0f}s)", flush=True)

    # [PC] Run the final policy for the evaluation episodes; the judgment uses their mean return
    final = run_episodes(make_policy, cfg["eval_runs"], seed + 10_000, label=True)

    # 의사코드 밖: 관문용 BC 기준선 (같은 데이터셋 D 전체를 지도 학습, 같은 평가 시드)
    bc = mlp(enc.out_dim, act_dim, H).to(device)
    opt_b = optim.Adam(bc.parameters(), lr=1e-3)
    for _ in range(cfg["bc_steps"]):
        s, a, _, _, _ = batch()
        out = bc(enc(s))
        loss_b = F.cross_entropy(out, a) if DISCRETE else ((torch.tanh(out) - a) ** 2).sum(-1).mean()
        opt_b.zero_grad()
        loss_b.backward()
        opt_b.step()

    @torch.no_grad()
    def bc_policy(s, r_prev=None):
        out = bc(enc(to_t([s], device)))[0]
        return int(out.argmax()) if DISCRETE else torch.tanh(out).cpu().numpy()
    bc_ret = run_episodes(lambda: bc_policy, cfg["eval_runs"], seed + 10_000)
    norm = lambda x: round(100.0 * (x - kind_ret[0]) / (kind_ret[1] - kind_ret[0]), 2) if kind_ret[1] != kind_ret[0] else None
    rec.extra = dict(data_transitions=N, random_return=round(kind_ret[0], 3), rule_return=round(kind_ret[1], 3),
                     noisy_return=round(kind_ret[2], 3), data_return=round(float(np.mean([e[2] for e in eps])), 3),
                     offline_return=round(final, 3), bc_return=round(bc_ret, 3),
                     normalized=norm(final), bc_normalized=norm(bc_ret))
    env.close()
    rec.close()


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

