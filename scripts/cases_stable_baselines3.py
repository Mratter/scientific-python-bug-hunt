"""Stable-Baselines3 properties against independent references (Hypothesis)."""
import copy
import pickle
import warnings

from hypothesis import assume, given, note, strategies as st
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import torch as th

from stable_baselines3.common.buffers import DictReplayBuffer, ReplayBuffer, RolloutBuffer
from stable_baselines3.common import distributions as D
from stable_baselines3.common.preprocessing import get_flattened_obs_dim, get_obs_shape, preprocess_obs
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecMonitor, VecNormalize

from harness import settings, tree_same

warnings.filterwarnings("ignore")
th.set_num_threads(1)


# ------------------------------------------------------------------ GAE

@settings(300)
@given(st.integers(1, 8), st.integers(1, 3), st.floats(0.0, 1.0), st.floats(0.0, 1.0), st.data())
def gae_matches_direct_sum(T, n_envs, gamma, lam, data):
    """Advantage = sum_l (gamma*lam)^l delta_{t+l}, truncated at episode ends (GAE paper, eq. 16)."""
    f = lambda shape: np.array(data.draw(st.lists(st.floats(-5, 5, width=32), min_size=int(np.prod(shape)),
                                                   max_size=int(np.prod(shape)))), np.float32).reshape(shape)
    rewards, values = f((T, n_envs)), f((T, n_envs))
    starts = np.array(data.draw(st.lists(st.booleans(), min_size=T * n_envs, max_size=T * n_envs)),
                      np.float32).reshape(T, n_envs)
    dones = np.array(data.draw(st.lists(st.booleans(), min_size=n_envs, max_size=n_envs)), np.float32)
    last_values = f((n_envs,))
    buf = RolloutBuffer(T, spaces.Box(-1, 1, (1,)), spaces.Discrete(2), device="cpu", gae_lambda=lam,
                        gamma=gamma, n_envs=n_envs)
    for t in range(T):
        buf.add(np.zeros((n_envs, 1), np.float32), np.zeros((n_envs, 1)), rewards[t], starts[t],
                th.as_tensor(values[t]), th.zeros(n_envs))
    buf.compute_returns_and_advantage(th.as_tensor(last_values), dones)
    # Independent reference in float64: episode ends after step t when the next step starts one.
    ends = np.vstack([starts[1:], dones[None]]).astype(bool)
    next_v = np.vstack([values[1:], last_values[None]]).astype(np.float64)
    delta = rewards + gamma * next_v * (~ends) - values
    adv = np.zeros((T, n_envs))
    for e in range(n_envs):
        for t in range(T):
            total, k = 0.0, t
            while k < T:
                total += (gamma * lam) ** (k - t) * delta[k, e]
                if ends[k, e]:
                    break
                k += 1
            adv[t, e] = total
    np.testing.assert_allclose(buf.advantages, adv, rtol=1e-4, atol=1e-4, err_msg="advantages")
    np.testing.assert_allclose(buf.returns, adv + values, rtol=1e-4, atol=1e-4, err_msg="returns")


@settings(150)
@given(st.integers(1, 6), st.integers(1, 3), st.one_of(st.none(), st.integers(1, 7)))
def rollout_get_is_a_permutation(T, n_envs, batch):
    buf = RolloutBuffer(T, spaces.Box(-1e6, 1e6, (2,)), spaces.Box(-1e6, 1e6, (1,)), device="cpu", n_envs=n_envs)
    for t in range(T):
        obs = np.array([[t, e] for e in range(n_envs)], np.float32)
        buf.add(obs, obs[:, :1] * 10 + obs[:, 1:], obs[:, 0] + obs[:, 1] / 10, np.zeros(n_envs),
                th.as_tensor(obs[:, 0] * 100), th.as_tensor(obs[:, 1]))
    buf.compute_returns_and_advantage(th.zeros(n_envs), np.zeros(n_envs))
    seen = []
    for b in buf.get(batch):
        o = b.observations.numpy()
        np.testing.assert_array_equal(b.actions.numpy()[:, 0], o[:, 0] * 10 + o[:, 1])
        np.testing.assert_array_equal(b.old_values.numpy(), o[:, 0] * 100)
        np.testing.assert_array_equal(b.old_log_prob.numpy(), o[:, 1])
        seen += [tuple(x) for x in o]
        if batch:
            assert len(o) <= batch
    assert sorted(seen) == sorted((t, e) for t in range(T) for e in range(n_envs)), "get() must yield each sample once"


# ------------------------------------------------------------------ replay buffers

@settings(200)
@given(st.integers(2, 9), st.integers(1, 3), st.booleans(), st.booleans(), st.integers(1, 25), st.data())
def replay_samples_are_genuine(size, n_envs, optimize, dict_obs, steps, data):
    """Every sampled transition is one that was added, with its own next_obs, reward and done."""
    assume(not (optimize and dict_obs))  # DictReplayBuffer documents optimize_memory_usage as unsupported
    per_env = max(size // n_envs, 1)  # SB3 splits buffer_size across envs
    assume(not (optimize and per_env < 2))  # one slot cannot hold obs and next_obs
    box = spaces.Box(-1e6, 1e6, (2,), np.float32)
    obs_space = spaces.Dict(a=box, b=spaces.Box(-1e6, 1e6, (1,), np.float32)) if dict_obs else box
    cls = DictReplayBuffer if dict_obs else ReplayBuffer
    buf = cls(size, obs_space, spaces.Box(-1e6, 1e6, (1,), np.float32), device="cpu", n_envs=n_envs,
              optimize_memory_usage=optimize, handle_timeout_termination=not optimize)
    dones = np.array(data.draw(st.lists(st.booleans(), min_size=steps * n_envs, max_size=steps * n_envs))
                     ).reshape(steps, n_envs)
    wrap = (lambda x: dict(a=x, b=x[:, :1] * 3)) if dict_obs else (lambda x: x)
    truth = {}
    for t in range(steps):
        obs = np.array([[t, e] for e in range(n_envs)], np.float32)
        nxt = np.array([[t + 1 if not dones[t, e] else t + 0.5, e] for e in range(n_envs)], np.float32)
        act = (obs[:, :1] * 10 + obs[:, 1:]).astype(np.float32)
        rew = (obs[:, 0] + obs[:, 1] / 10).astype(np.float32)
        buf.add(wrap(obs), wrap(nxt), act, rew, dones[t], [{} for _ in range(n_envs)])
        for e in range(n_envs):
            truth[(t, e)] = (nxt[e], act[e], rew[e], dones[t, e])
    np.random.seed(data.draw(st.integers(0, 999)))
    s = buf.sample(64)
    o = s.observations["a"].numpy() if dict_obs else s.observations.numpy()
    n = s.next_observations["a"].numpy() if dict_obs else s.next_observations.numpy()
    newest = steps - 1
    for i in range(len(o)):
        key = (int(o[i, 0]), int(o[i, 1]))
        assert key in truth, f"sampled obs {o[i]} was never added"
        assert key[0] > newest - per_env, f"sampled {key} that should have been overwritten (per-env size {per_env})"
        nxt, act, rew, done = truth[key]
        assert s.actions.numpy()[i, 0] == act[0], f"{key}: action {s.actions[i]} != {act}"
        assert s.rewards.numpy()[i, 0] == np.float32(rew), f"{key}: reward {s.rewards[i]} != {rew}"
        assert bool(s.dones.numpy()[i, 0]) == bool(done), f"{key}: done {s.dones[i]} != {done}"
        if not (optimize and done):  # documented trade-off: terminal next_obs is not kept
            np.testing.assert_array_equal(n[i], nxt, err_msg=f"{key}: next_obs")
        if dict_obs:
            np.testing.assert_array_equal(s.next_observations["b"].numpy()[i], nxt[:1] * 3)


# ------------------------------------------------------------------ preprocessing

space_strategy = st.one_of(
    st.builds(lambda shape: spaces.Box(-1, 1, shape, np.float32), st.lists(st.integers(1, 3), min_size=1, max_size=3).map(tuple)),
    st.builds(spaces.Discrete, st.integers(1, 6)),
    st.builds(spaces.MultiDiscrete, st.lists(st.integers(1, 4), min_size=1, max_size=3)),
    st.builds(spaces.MultiBinary, st.one_of(st.integers(1, 4), st.lists(st.integers(1, 3), min_size=1, max_size=2))),
)


@settings(300)
@given(st.one_of(space_strategy, st.dictionaries(st.sampled_from("abc"), space_strategy, min_size=1).map(spaces.Dict)),
       st.integers(1, 3), st.integers(0, 999))
def preprocess_matches_declared_dims(space, batch, seed):
    space.seed(seed)
    xs = [space.sample() for _ in range(batch)]
    if isinstance(space, spaces.Dict):
        obs = {k: th.as_tensor(np.stack([x[k] for x in xs])) for k in space.spaces}
        out = preprocess_obs(obs, space)
        for k, sub in space.spaces.items():
            check_one(sub, out[k], [x[k] for x in xs])
    else:
        check_one(space, preprocess_obs(th.as_tensor(np.stack(xs)), space), xs)


def check_one(space, out, xs):
    batch = len(xs)
    if isinstance(space, spaces.Box):
        assert tuple(out.shape) == (batch, *get_obs_shape(space)), f"{space}: {tuple(out.shape)}"
        np.testing.assert_allclose(out.numpy(), np.stack(xs))
        return
    flat = out.reshape(batch, -1)
    assert flat.shape[1] == get_flattened_obs_dim(space), f"{space}: {flat.shape[1]} != {get_flattened_obs_dim(space)}"
    # Gymnasium's own flatten is the reference encoding for discrete spaces.
    expected = np.stack([spaces.flatten(space, x) for x in xs]).astype(np.float32)
    np.testing.assert_array_equal(flat.numpy(), expected, err_msg=str(space))


# ------------------------------------------------------------------ distributions

@settings(200)
@given(st.lists(st.integers(1, 5), min_size=1, max_size=4), st.integers(1, 4), st.integers(0, 999))
def multicategorical_matches_independent_categoricals(nvec, batch, seed):
    th.manual_seed(seed)
    dist = D.MultiCategoricalDistribution(nvec)
    logits = th.randn(batch, sum(nvec))
    dist.proba_distribution(logits)
    actions = dist.sample()
    assert actions.shape == (batch, len(nvec))
    parts = th.split(logits, nvec, dim=1)
    ref = [th.distributions.Categorical(logits=p) for p in parts]
    lp = sum(c.log_prob(actions[:, i]) for i, c in enumerate(ref))
    ent = sum(c.entropy() for c in ref)
    th.testing.assert_close(dist.log_prob(actions), lp)
    th.testing.assert_close(dist.entropy(), ent)
    th.testing.assert_close(dist.mode(), th.stack([p.argmax(1) for p in parts], 1))
    assert spaces.MultiDiscrete(nvec).contains(actions[0].numpy().astype(np.int64))


@settings(200)
@given(st.integers(1, 4), st.integers(1, 4), st.integers(0, 999))
def squashed_gaussian_log_prob_matches_change_of_variables(dim, batch, seed):
    th.manual_seed(seed)
    dist = D.SquashedDiagGaussianDistribution(dim)
    mean, log_std = th.randn(batch, dim, dtype=th.float64) * 0.5, th.randn(batch, dim, dtype=th.float64) * 0.3
    dist.proba_distribution(mean, log_std)
    u = mean + th.exp(log_std) * th.randn(batch, dim, dtype=th.float64)
    a = th.tanh(u)
    assume(bool((a.abs() < 0.99).all()))  # stay away from the documented clipping near +-1
    # SB3 documents epsilon=1e-6 inside log(1 - tanh(u)^2 + epsilon) for numerical stability.
    ref = (th.distributions.Normal(mean, th.exp(log_std)).log_prob(u) - th.log(1 - a ** 2 + 1e-6)).sum(-1)
    th.testing.assert_close(dist.log_prob(a), ref, rtol=1e-5, atol=1e-5)
    th.testing.assert_close(dist.log_prob(a, u), ref, rtol=1e-6, atol=1e-6)


@settings(150)
@given(st.integers(1, 4), st.integers(1, 4), st.integers(0, 999))
def bernoulli_and_diag_gaussian_match_torch(dim, batch, seed):
    th.manual_seed(seed)
    logits = th.randn(batch, dim)
    b = D.BernoulliDistribution(dim).proba_distribution(logits)
    x = b.sample()
    ref = th.distributions.Bernoulli(logits=logits)
    th.testing.assert_close(b.log_prob(x), ref.log_prob(x).sum(1))
    th.testing.assert_close(b.entropy(), ref.entropy().sum(1))
    mean, log_std = th.randn(batch, dim), th.randn(batch, dim) * 0.3
    g = D.DiagGaussianDistribution(dim).proba_distribution(mean, log_std)
    y = g.sample()
    gref = th.distributions.Normal(mean, log_std.exp())
    th.testing.assert_close(g.log_prob(y), gref.log_prob(y).sum(1))
    th.testing.assert_close(g.entropy(), gref.entropy().sum(1))


# ------------------------------------------------------------------ running statistics and VecNormalize

@settings(200)
@given(st.lists(st.integers(1, 6), min_size=1, max_size=5), st.integers(1, 3), st.integers(0, 999))
def running_mean_std_matches_numpy(batches, dim, seed):
    rng = np.random.default_rng(seed)
    rms = RunningMeanStd(epsilon=1e-4, shape=(dim,))
    chunks = [rng.normal(3, 2, (n, dim)) for n in batches]
    for c in chunks:
        rms.update(c)
    allx = np.concatenate(chunks)
    # Prior of mean 0, var 1 with weight epsilon, combined exactly with the data.
    n, eps = len(allx), 1e-4
    mean = n * allx.mean(0) / (n + eps)
    m2 = eps * 1.0 + n * allx.var(0) + (allx.mean(0) ** 2) * eps * n / (n + eps)
    np.testing.assert_allclose(rms.mean, mean, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(rms.var, m2 / (n + eps), rtol=1e-9, atol=1e-9)
    assert np.isclose(rms.count, n + eps)


class Counter(gym.Env):
    """Deterministic env with a known observation and reward sequence and a fixed episode length."""

    def __init__(self, length=4, dim=2, offset=0.0):
        self.observation_space = spaces.Box(-1e3, 1e3, (dim,), np.float32)
        self.action_space = spaces.Discrete(2)
        self.length, self.offset = length, offset

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self._obs(), {}

    def _obs(self):
        return np.full(self.observation_space.shape, self.t + self.offset, np.float32) * \
            np.arange(1, self.observation_space.shape[0] + 1, dtype=np.float32)

    def step(self, action):
        self.t += 1
        return self._obs(), float(self.t + self.offset) + float(action), self.t >= self.length, False, {}


@settings(100)
@given(st.integers(1, 3), st.integers(1, 5), st.integers(1, 15), st.floats(0.5, 0.999), st.data())
def vecnormalize_matches_reference(n_envs, length, steps, gamma, data):
    venv = DummyVecEnv([lambda i=i: Counter(length, 2, offset=i) for i in range(n_envs)])
    vn = VecNormalize(venv, gamma=gamma, clip_obs=1e9, clip_reward=1e9)
    returns = np.zeros(n_envs)
    vn.reset()  # updates obs_rms with the reset observations
    ref_obs, ref_ret = copy.deepcopy(vn.obs_rms), copy.deepcopy(vn.ret_rms)
    for t in range(steps):
        actions = np.array(data.draw(st.lists(st.integers(0, 1), min_size=n_envs, max_size=n_envs)))
        obs, rew, done, info = vn.step(actions)
        raw_obs, raw_rew = vn.get_original_obs(), vn.get_original_reward()
        ref_obs.update(raw_obs)
        returns = returns * gamma + raw_rew
        ref_ret.update(returns)
        np.testing.assert_allclose(obs, (raw_obs - ref_obs.mean) / np.sqrt(ref_obs.var + 1e-8), rtol=1e-5,
                                   atol=1e-5, err_msg=f"obs t={t}")
        np.testing.assert_allclose(rew, raw_rew / np.sqrt(ref_ret.var + 1e-8), rtol=1e-5, atol=1e-5,
                                   err_msg=f"reward t={t}")
        returns[done] = 0
    clone = pickle.loads(pickle.dumps(vn))
    np.testing.assert_array_equal(clone.obs_rms.mean, vn.obs_rms.mean)
    np.testing.assert_array_equal(clone.ret_rms.var, vn.ret_rms.var)


# ------------------------------------------------------------------ VecFrameStack, VecMonitor

@settings(150)
@given(st.integers(1, 3), st.integers(1, 4), st.integers(1, 5), st.integers(1, 15))
def vecframestack_matches_manual_stack(n_envs, n_stack, length, steps):
    venv = DummyVecEnv([lambda i=i: Counter(length, 2, offset=10 * i) for i in range(n_envs)])
    fs = VecFrameStack(venv, n_stack)
    frames = [[np.zeros(2, np.float32)] * (n_stack - 1) for _ in range(n_envs)]
    obs = fs.reset()
    singles = [Counter(length, 2, offset=10 * i) for i in range(n_envs)]
    for e, env in enumerate(singles):
        frames[e].append(env.reset()[0])
    assert fs.observation_space.contains(obs[0])
    for t in range(steps + 1):
        for e in range(n_envs):
            np.testing.assert_array_equal(obs[e], np.concatenate(frames[e][-n_stack:]), err_msg=f"t={t} env {e}")
        if t == steps:
            break
        obs, _, done, info = fs.step(np.zeros(n_envs, int))
        for e, env in enumerate(singles):
            o, _, term, _, _ = env.step(0)
            if term:
                terminal = np.concatenate((frames[e] + [o])[-n_stack:])
                np.testing.assert_array_equal(info[e]["terminal_observation"], terminal,
                                              err_msg=f"terminal_observation t={t} env {e}")
                frames[e] = [np.zeros(2, np.float32)] * (n_stack - 1) + [env.reset()[0]]
            else:
                frames[e].append(o)
            assert done[e] == term


@settings(80)
@given(st.integers(1, 3), st.integers(1, 5), st.integers(1, 20))
def vecmonitor_episode_statistics(n_envs, length, steps):
    vm = VecMonitor(DummyVecEnv([lambda i=i: Counter(length, 2, offset=i) for i in range(n_envs)]))
    vm.reset()
    totals, lens = np.zeros(n_envs), np.zeros(n_envs, int)
    for _ in range(steps):
        _, r, done, info = vm.step(np.ones(n_envs, int))
        totals += r
        lens += 1
        for e in np.flatnonzero(done):
            ep = info[e]["episode"]
            assert ep["l"] == lens[e] and np.isclose(ep["r"], totals[e], rtol=1e-6), (ep, totals[e], lens[e])
            totals[e], lens[e] = 0, 0


def properties():
    for f in (gae_matches_direct_sum, rollout_get_is_a_permutation, replay_samples_are_genuine,
              preprocess_matches_declared_dims, multicategorical_matches_independent_categoricals,
              squashed_gaussian_log_prob_matches_change_of_variables, bernoulli_and_diag_gaussian_match_torch,
              running_mean_std_matches_numpy, vecnormalize_matches_reference, vecframestack_matches_manual_stack,
              vecmonitor_episode_statistics):
        yield f.__name__, f
