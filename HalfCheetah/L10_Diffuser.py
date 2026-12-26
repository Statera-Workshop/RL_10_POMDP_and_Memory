# -*- coding: utf-8 -*-
"""L10. Diffuser  ·  HalfCheetah   (단일 파일: 다른 모듈을 import하지 않음)

계보     : Decision Transformer  →  Diffuser
바뀐 것   : 궤적 확산 모델 + 가치 guidance 계획 (첫 상태 inpainting)
게임     : HalfCheetah-v5 
실행     : python HalfCheetah/L10_Diffuser.py --seed 10          (예산 --steps = gradient step 수, 결과: runs/Diffuser_HalfCheetah/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           학습은 고정 데이터셋 D만 쓰고 환경은 평가에만 쓴다. 판정 = 최종 평가 episode의 평균 반환
           (100개 이상이면 reward_threshold 판정). summary.json에 BC 기준선과 정규화 점수를 함께 저장.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Diffuser   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : DDPM over segments τ = (s_t, a_t)_{t<H} with a temporal U-Net ε_θ, value J_φ(τ_k, k) of noisy segments
             planning: K candidates, s_0 fixed by inpainting at every denoising step, guidance τ ← τ + η ∇_τ J;
             execute the first action of the candidate with the highest J
Parameters : α, |B|, horizon H, diffusion steps, candidates K, guidance scale η
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    Sample |B| trajectory segments from D (inside one episode)
    Update ε_θ on ‖ε_θ(τ_k, k) − ε‖² (s_0 excluded) and J_φ on the normalized discounted return-to-go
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


NAME = "Diffuser_HalfCheetah"
ENV_ID = "HalfCheetah-v5"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=30000, batch_size=64, gamma=0.99, tau=0.005,
    hidden=256, data_episodes=60, noise_sigma=0.3, eval_interval=10000,
    eval_episodes=1, eval_runs=10, bc_steps=20000, lr=0.0002,
    plan_horizon=32, diffusion_steps=20, unet_base=32, candidates=16,
    guide_scale=0.1,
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


def time_emb(t, dim):
    half = dim // 2
    f = torch.exp(-np.log(10_000) * torch.arange(half, device=t.device) / half)
    x = t.float()[:, None] * f[None]
    return torch.cat([x.sin(), x.cos()], -1)


class ResBlock1D(nn.Module):
    def __init__(self, i, o, e):
        super().__init__()
        self.c1, self.c2 = nn.Conv1d(i, o, 5, padding=2), nn.Conv1d(o, o, 5, padding=2)
        self.n1, self.n2 = nn.GroupNorm(8, o), nn.GroupNorm(8, o)
        self.e = nn.Linear(e, o)
        self.skip = nn.Conv1d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, e):
        h = F.mish(self.n1(self.c1(x))) + self.e(e)[:, :, None]
        return F.mish(self.n2(self.c2(h))) + self.skip(x)


class TemporalUNet(nn.Module):
    """시간축 1D U-Net (Janner 2022): 입력 (B, H, C) → 같은 모양. 조건 = 확산 시각 (+ 반환, Decision Diffuser)."""

    def __init__(self, C, base, cond_dim=0):
        super().__init__()
        e = base * 4
        self.emb = nn.Sequential(nn.Linear(base, e), nn.Mish(), nn.Linear(e, e))
        self.cond = nn.Sequential(nn.Linear(cond_dim, e), nn.Mish(), nn.Linear(e, e)) if cond_dim else None
        self.base = base
        self.d1, self.d2 = ResBlock1D(C, base, e), ResBlock1D(base, 2 * base, e)
        self.mid = ResBlock1D(2 * base, 2 * base, e)
        self.u2, self.u1 = ResBlock1D(4 * base, base, e), ResBlock1D(2 * base, base, e)
        self.down, self.up = nn.Conv1d(base, base, 3, 2, 1), nn.ConvTranspose1d(base, base, 4, 2, 1)
        self.out = nn.Conv1d(base, C, 1)

    def forward(self, x, t, cond=None):
        e = self.emb(time_emb(t, self.base))
        if self.cond is not None and cond is not None:
            e = e + self.cond(cond)
        x = x.transpose(1, 2)
        h1 = self.d1(x, e)
        h2 = self.d2(self.down(h1), e)
        m = self.mid(h2, e)
        u = self.up(self.u2(torch.cat([m, h2], 1), e))
        u = self.u1(torch.cat([u, h1], 1), e)
        return self.out(u).transpose(1, 2)


class DDPM:
    """이산 시각 DDPM (cosine β, ε 예측). 조건 상태(맨 앞 상태)는 매 단계 덮어쓴다(inpainting)."""

    def __init__(self, n_steps, device):
        s = 0.008
        x = torch.linspace(0, n_steps, n_steps + 1, device=device)
        ac = torch.cos(((x / n_steps) + s) / (1 + s) * np.pi * 0.5) ** 2
        ac = ac / ac[0]
        self.beta = (1 - ac[1:] / ac[:-1]).clamp(1e-4, 0.999)
        self.alpha = 1 - self.beta
        self.abar = torch.cumprod(self.alpha, 0)
        self.T = n_steps

    def q_sample(self, x0, t, noise):
        a = self.abar[t][:, None, None]
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def step(self, x, t, eps_hat):
        """p(x_{t−1} | x_t): 평균 + (t > 0이면) 잡음."""
        a, ab, b = self.alpha[t], self.abar[t], self.beta[t]
        mean = (x - b / (1 - ab).sqrt() * eps_hat) / a.sqrt()
        return mean + (b.sqrt() * torch.randn_like(x) if t > 0 else 0.0)


class TrajValue(nn.Module):
    """잡음 낀 궤적 (B, H, C)와 확산 시각 → 할인 반환-to-go 추정 (guidance용)."""

    def __init__(self, C, H, base):
        super().__init__()
        self.base = base
        self.net = nn.Sequential(nn.Conv1d(C, base, 5, padding=2), nn.Mish(), nn.Conv1d(base, base, 5, 2, 2), nn.Mish(),
                                 nn.Conv1d(base, base, 5, 2, 2), nn.Mish(), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(base * ((H + 3) // 4) + base, 256), nn.Mish(), nn.Linear(256, 1))

    def forward(self, x, t):
        return self.head(torch.cat([self.net(x.transpose(1, 2)), time_emb(t, self.base)], -1)).squeeze(-1)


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
        cfg.update(diffusion_steps=5, candidates=2, eval_interval=total_steps, unet_base=16)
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
    # [PC] Input  : DDPM over segments τ = (s_t, a_t)_{t<H} with a temporal U-Net ε_θ, value J_φ(τ_k, k) of noisy segments
    n_obs = enc.out_dim
    S_mu, S_sd = data["obs"].mean(0), data["obs"].std(0) + 1e-3
    norm_s = lambda x: (np.asarray(x, np.float32) - S_mu) / S_sd
    rtg = discounted_rtg(data["rew"], eps, gamma)
    Hz = cfg["plan_horizon"]
    starts = seq_index(eps, Hz)
    S_n = to_t(norm_s(data["obs"]), device)
    A_t = T["act"]
    diff = DDPM(cfg["diffusion_steps"], device)
    C = n_obs + act_dim
    model = TemporalUNet(C, cfg["unet_base"]).to(device)
    value = TrajValue(C, Hz, cfg["unet_base"]).to(device)
    R_t = to_t(rtg, device)
    R_scale = float(np.abs(rtg).max() + 1e-6)
    # [PC] Parameters : α, |B|, horizon H, diffusion steps, candidates K, guidance scale η
    opt = optim.Adam(model.parameters(), lr=cfg["lr"])
    opt_v = optim.Adam(value.parameters(), lr=cfg["lr"])

    @torch.no_grad()
    def policy(s):
        """값 기울기 guidance로 후보 K개 표본 (s_0 고정) → 가치가 가장 큰 계획의 첫 행동."""
        K = cfg["candidates"]
        s0 = to_t(norm_s(s), device)
        x = torch.randn(K, Hz, C, device=device)
        for t in reversed(range(diff.T)):
            x[:, 0, :n_obs] = s0
            tt = torch.full((K,), t, device=device, dtype=torch.long)
            x = diff.step(x, t, model(x, tt))
            with torch.enable_grad():
                xg = x.detach().requires_grad_(True)
                g = torch.autograd.grad(value(xg, tt).sum(), xg)[0]
            x = x + cfg["guide_scale"] * g
            x[:, 0, :n_obs] = s0
        best = int(value(x, torch.zeros(K, device=device, dtype=torch.long)).argmax())
        return x[best, 0, n_obs:].clamp(-1, 1).cpu().numpy().astype(np.float32)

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
        idx = j[:, None] + torch.arange(Hz, device=device)[None]
        x0 = torch.cat([S_n[idx], A_t[idx]], -1)
        t = torch.as_tensor(rng.integers(0, diff.T, B), device=device)
        noise = torch.randn_like(x0)
        xt = diff.q_sample(x0, t, noise)
        xt[:, 0, :n_obs] = x0[:, 0, :n_obs]                     # 첫 상태는 조건 (inpainting)
        # [PC] Update ε_θ on ‖ε_θ(τ_k, k) − ε‖² (s_0 excluded) and J_φ on the normalized discounted return-to-go
        e_hat = model(xt, t)
        keep = torch.ones_like(x0)
        keep[:, 0, :n_obs] = 0.0                                 # 조건으로 고정한 첫 상태는 손실에서 뺀다
        loss = (((e_hat - noise) ** 2) * keep).sum() / keep.sum()
        loss_v = F.mse_loss(value(xt, t), R_t[j] / R_scale)
        opt_v.zero_grad()
        loss_v.backward()
        opt_v.step()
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

