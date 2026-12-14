# -*- coding: utf-8 -*-
"""L07. GTrXL  ·  CartPoleNoVelocity   (단일 파일: 다른 모듈을 import하지 않음)

계보     : F08  →  GTrXL
바뀐 것   : 게이트 Transformer-XL 기억으로 PPO (부분 관측)
게임     : CartPole-v1 
실행     : python CartPoleNoVelocity/L07_GTrXL.py --seed 10          (결과: runs/GTrXL_CartPoleNoVelocity/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — GTrXL   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : gated Transformer-XL over the last M observations m_t = (o_{t−M+1}, …, o_t);  heads π(a | m_t; θ), V(m_t; θ)   ◀
    (each layer: x ← g(x, Attn(LN(x))),  x ← g(x, MLP(LN(x))),  g = GRU-type gate instead of the residual sum)
Parameters : α, γ, GAE λ, clip ε, epochs K, minibatch size |B|, rollout length L, β_H, memory length M   ◀
Initialize the rollout storage and the episode memory (the last M observations)   ◀
total_step ← 0
while total_step < num_steps do
    for t = 1, L do   (collect a rollout; reset the environment whenever an episode ends)
        Sample a_t ~ π(· | m_t; θ)   (the memory window replaces the unobserved velocity)   ◀
        Execute a_t, observe r_t, o_{t+1}, d_t;  store (m_t, a_t, r_t, d_t);  append o_{t+1} to the memory   ◀
        if the episode ended then reset the environment and clear the memory   ◀
    end for
    δ_t ← r_t + γ (1 − d_t) V(s_{t+1}) − V(s_t),   Â_t ← Σ_l (γλ)^l δ_{t+l},   R̂_t ← Â_t + V(s_t);   π_old ← π_θ
    for epoch = 1, K do, for each random minibatch B of the rollout
        Update the actor on − mean[min(r_t Â_t, clip(r_t, 1 − ε, 1 + ε) Â_t)] − β_H mean[H],  r_t = π_θ(a_t | s_t) / π_old(a_t | s_t)
        Update the critic on mean (R̂_t − V(s_t; φ))²
    end for;  clear the rollout storage
end while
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


NAME = "GTrXL_CartPoleNoVelocity"
ENV_ID = "CartPole-v1"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=200000, lr=0.0003, gamma=0.99, gae_lambda=0.95,
    clip=0.2, epochs=10, minibatch=64, rollout_len=1024,
    ent_coef=0.01, d_model=64, n_layer=2, n_head=2,
    mem_len=16,
)
OBS_KEEP = [0, 2]          # 남기는 관측 차원 (속도 제외)
STACK = 1                 # 최근 관측을 쌓는 개수


# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 장치, 성공 판정, 관측 인코더, 기록·판정
# ======================================================================
class MaskVelocity(gym.ObservationWrapper):
    """관측에서 OBS_KEEP 차원만 남긴다 (속도를 가려 부분 관측 MDP로)."""

    def __init__(self, env, keep):
        super().__init__(env)
        self.keep = list(keep)
        sp = env.observation_space
        self.observation_space = gym.spaces.Box(sp.low[self.keep], sp.high[self.keep], dtype=np.float32)

    def observation(self, obs):
        return np.asarray(obs, dtype=np.float32)[self.keep]


class StackObs(gym.Wrapper):
    """최근 k개 관측을 이어 붙인다 (reset 때는 첫 관측을 k번)."""

    def __init__(self, env, k):
        super().__init__(env)
        self.k, self.frames = k, deque(maxlen=k)
        sp = env.observation_space
        self.observation_space = gym.spaces.Box(np.tile(sp.low, k), np.tile(sp.high, k), dtype=np.float32)

    def reset(self, **kw):
        o, info = self.env.reset(**kw)
        for _ in range(self.k):
            self.frames.append(o)
        return np.concatenate(self.frames), info

    def step(self, a):
        o, r, terminated, truncated, info = self.env.step(a)
        self.frames.append(o)
        return np.concatenate(self.frames), r, terminated, truncated, info


def make_env():
    env = MaskVelocity(gym.make(ENV_ID, **ENV_KWARGS), OBS_KEEP)
    return StackObs(env, STACK) if STACK > 1 else env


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
    """CartPole·InvertedPendulum: 쓰러지면 terminated → 시간 끝까지 버티면(terminated 아님) 성공."""
    return not bool(terminated)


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
# GTrXL 정책 (의사코드 Input): 최근 M개 관측 창 → 게이트 Transformer → 행동 분포·가치
# ======================================================================
class GRUGate(nn.Module):
    """GTrXL의 게이트: 잔차 x + y 대신 GRU식 결합 (b_g > 0이면 처음에는 거의 항등)."""

    def __init__(self, d, bg=2.0):
        super().__init__()
        self.Wr, self.Ur = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.Wz, self.Uz = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.Wg, self.Ug = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.bg = bg

    def forward(self, x, y):
        r = torch.sigmoid(self.Wr(y) + self.Ur(x))
        z = torch.sigmoid(self.Wz(y) + self.Uz(x) - self.bg)
        h = torch.tanh(self.Wg(y) + self.Ug(r * x))
        return (1 - z) * x + z * h


class GTrXLLayer(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_head, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))
        self.g1, self.g2 = GRUGate(d), GRUGate(d)

    def forward(self, x, mask):
        h = self.ln1(x)
        y = self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        x = self.g1(x, F.relu(y))
        return self.g2(x, F.relu(self.mlp(self.ln2(x))))


class GTrXLPolicy(nn.Module):
    def __init__(self, enc, n_actions, d, n_layer, n_head, mem_len):
        super().__init__()
        self.enc, self.n_head = enc, n_head
        self.inp = nn.Linear(enc.out_dim, d)
        self.pos = nn.Parameter(torch.zeros(1, mem_len, d))
        self.layers = nn.ModuleList([GTrXLLayer(d, n_head) for _ in range(n_layer)])
        self.pi, self.v = nn.Linear(d, n_actions), nn.Linear(d, 1)

    def forward(self, win, pad):
        """win (B, M, obs), pad (B, M) True = 빈 칸(왼쪽). 마지막 칸 = 현재 관측. 반환: logits (B, A), V (B,)."""
        B, M = pad.shape
        x = self.inp(self.enc(win.reshape(B * M, -1)).view(B, M, -1)) + self.pos[:, :M]
        causal = torch.triu(torch.ones(M, M, dtype=torch.bool, device=x.device), 1)
        blocked = (causal[None] | pad[:, None, :]) & ~torch.eye(M, dtype=torch.bool, device=x.device)[None]
        mask = blocked.repeat_interleave(self.n_head, dim=0)
        for layer in self.layers:
            x = layer(x, mask)
        h = x[:, -1]
        return self.pi(h), self.v(h).squeeze(-1)


# ======================================================================
# train(): 의사코드 순서 (PPO + 게이트 Transformer 기억)
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    seed_everything(seed)
    env = make_env()
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    enc = ObsEncoder(env.observation_space)
    nA = env.action_space.n
    M, L = CFG["mem_len"], CFG["rollout_len"]
    # [PC] Input  : gated Transformer-XL over the last M observations m_t = (o_{t−M+1}, …, o_t);  heads π(a | m_t; θ), V(m_t; θ)
    net = GTrXLPolicy(enc, nA, CFG["d_model"], CFG["n_layer"], CFG["n_head"], M).to(device)
    # [PC] Parameters : α, γ, GAE λ, clip ε, epochs K, minibatch size |B|, rollout length L, β_H, memory length M
    opt = optim.Adam(net.parameters(), lr=CFG["lr"])
    gamma, lam, clip = CFG["gamma"], CFG["gae_lambda"], CFG["clip"]
    obs_dim = int(np.prod(env.observation_space.shape))
    # [PC] Initialize the rollout storage and the episode memory (the last M observations)
    hist = deque(maxlen=M)

    def window():
        w = np.zeros((M, obs_dim), dtype=np.float32)
        p = np.ones(M, dtype=bool)
        k = len(hist)
        w[M - k:] = np.asarray(hist, dtype=np.float32).reshape(k, obs_dim)
        p[M - k:] = False
        return w, p

    # [PC] total_step ← 0
    total_step, ep_ret, ep_len = 0, 0.0, 0
    s, _ = env.reset(seed=seed)
    hist.append(s)
    t0 = time.time()
    # [PC] while total_step < num_steps do
    while total_step < total_steps:
        Wb, Pb, Ab, LPb, Rb, Vb, Tb, Eb, Bb = [], [], [], [], [], [], [], [], []
        # [PC] for t = 1, L do   (collect a rollout; reset the environment whenever an episode ends)
        for t in range(L):
            w, p = window()
            # [PC] Sample a_t ~ π(· | m_t; θ)   (the memory window replaces the unobserved velocity)
            with torch.no_grad():
                logits, v = net(to_t(w[None], device), torch.as_tensor(p[None], device=device))
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
            # [PC] Execute a_t, observe r_t, o_{t+1}, d_t;  store (m_t, a_t, r_t, d_t);  append o_{t+1} to the memory
            s2, r, terminated, truncated, _ = env.step(int(a))
            ended = terminated or truncated
            boot = 0.0
            if truncated and not terminated:          # 시간 제한: 다음 상태의 가치로 bootstrap
                hist.append(s2)
                with torch.no_grad():
                    w2, p2 = window()
                    boot = float(net(to_t(w2[None], device), torch.as_tensor(p2[None], device=device))[1])
            Wb.append(w)
            Pb.append(p)
            Ab.append(int(a))
            LPb.append(float(dist.log_prob(a)))
            Rb.append(float(r))
            Vb.append(float(v))
            Tb.append(float(terminated))
            Eb.append(float(ended))
            Bb.append(boot)
            ep_ret += float(r)
            ep_len += 1
            total_step += 1
            # [PC] if the episode ended then reset the environment and clear the memory
            if ended:
                rec.episode(total_step, ep_ret, ep_len, is_success(terminated, r))
                s, _ = env.reset()
                hist.clear()
                hist.append(s)
                ep_ret, ep_len = 0.0, 0
            else:
                hist.append(s2)
            if total_step >= total_steps:
                break
        # [PC] δ_t ← r_t + γ (1 − d_t) V(s_{t+1}) − V(s_t),   Â_t ← Σ_l (γλ)^l δ_{t+l},   R̂_t ← Â_t + V(s_t);   π_old ← π_θ
        with torch.no_grad():
            w, p = window()
            v_last = float(net(to_t(w[None], device), torch.as_tensor(p[None], device=device))[1])
        n = len(Rb)
        adv = np.zeros(n, dtype=np.float32)
        last = 0.0
        for t in reversed(range(n)):
            if Eb[t]:
                nv, cont = (0.0 if Tb[t] else Bb[t]), 0.0
            else:
                nv, cont = (Vb[t + 1] if t + 1 < n else v_last), 1.0
            delta = Rb[t] + gamma * nv - Vb[t]
            last = delta + gamma * lam * cont * last
            adv[t] = last
        ret = adv + np.asarray(Vb, dtype=np.float32)
        W, P = to_t(np.asarray(Wb), device), torch.as_tensor(np.asarray(Pb), device=device)
        A, LP = torch.as_tensor(Ab, device=device), to_t(LPb, device)
        ADV, RET = to_t((adv - adv.mean()) / (adv.std() + 1e-8), device), to_t(ret, device)
        # [PC] for epoch = 1, K do, for each random minibatch B of the rollout
        for _ in range(CFG["epochs"]):
            for idx in torch.randperm(n, device=device).split(CFG["minibatch"]):
                logits, v = net(W[idx], P[idx])
                dist = torch.distributions.Categorical(logits=logits)
                ratio = torch.exp(dist.log_prob(A[idx]) - LP[idx])
                # [PC] Update the actor on − mean[min(r_t Â_t, clip(r_t, 1 − ε, 1 + ε) Â_t)] − β_H mean[H],  r_t = π_θ(a_t | s_t) / π_old(a_t | s_t)
                loss_pi = -torch.min(ratio * ADV[idx], ratio.clamp(1 - clip, 1 + clip) * ADV[idx]).mean() - CFG["ent_coef"] * dist.entropy().mean()
                # [PC] Update the critic on mean (R̂_t − V(s_t; φ))²
                loss_v = F.mse_loss(v, RET[idx])
                opt.zero_grad()
                (loss_pi + 0.5 * loss_v).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        recent = np.mean(rec.returns[-20:]) if rec.returns else float("nan")
        print(f"[step {total_step}] episodes={len(rec.returns)} return(last 20)={recent:.2f} "
              f"loss_pi={loss_pi.detach().item():.3f} loss_v={loss_v.detach().item():.3f} ({time.time() - t0:.0f}s)", flush=True)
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

