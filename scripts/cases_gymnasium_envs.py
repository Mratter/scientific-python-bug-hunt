"""Gymnasium environment, wrapper and vector properties (Hypothesis over env x wrapper chains)."""
from contextlib import closing
import warnings

from hypothesis import assume, given, note, strategies as st
import numpy as np
import gymnasium as gym
from gymnasium import spaces as s
from gymnasium import wrappers as w

from gymnasium.wrappers.utils import create_zero_array

from harness import settings, tree_same

warnings.filterwarnings("ignore")

ENVS = ["CartPole-v1", "MountainCar-v0", "MountainCarContinuous-v0", "Pendulum-v1", "Acrobot-v1",
        "Blackjack-v1", "FrozenLake-v1", "CliffWalking-v1", "CliffWalkingSlippery-v1", "Taxi-v4"]


class Probe(gym.Wrapper):
    """Records what the wrapped env receives and returns, beneath the wrappers under test."""

    def __init__(self, env):
        super().__init__(env)
        self.actions, self.obs, self.rewards = [], [], []

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.obs.append(obs)
        return obs, info

    def step(self, action):
        assert self.env.action_space.contains(action), \
            f"wrapper passed action {action!r} outside the inner action space {self.env.action_space}"
        self.actions.append(action)
        out = self.env.step(action)
        self.obs.append(out[0])
        self.rewards.append(out[1])
        return out


def finite_box(space):
    return isinstance(space, s.Box) and np.all(np.isfinite(space.low)) and np.all(np.isfinite(space.high))


# Each entry: name -> (applicable(env), strategy of kwargs, factory(env, **kw))
OBS_WRAPPERS = {
    "flatten": (lambda e: True, st.just({}), lambda e: w.FlattenObservation(e)),
    "framestack": (lambda e: True, st.fixed_dictionaries(dict(k=st.integers(1, 3), pad=st.sampled_from(["reset", "zero"]))),
                   lambda e, k, pad: w.FrameStackObservation(e, k, padding_type=pad)),
    "timeaware": (lambda e: True, st.fixed_dictionaries(dict(flatten=st.booleans(), normalize=st.booleans())),
                  lambda e, flatten, normalize: w.TimeAwareObservation(e, flatten=flatten, normalize_time=normalize)),
    "delay": (lambda e: True, st.fixed_dictionaries(dict(d=st.integers(0, 3))), lambda e, d: w.DelayObservation(e, d)),
    "normalize": (lambda e: isinstance(e.observation_space, s.Box), st.just({}), lambda e: w.NormalizeObservation(e)),
    "dtype": (lambda e: isinstance(e.observation_space, (s.Box, s.Discrete, s.MultiDiscrete, s.MultiBinary)),
              st.fixed_dictionaries(dict(dt=st.sampled_from(["float32", "float64", "int64"]))),
              lambda e, dt: w.DtypeObservation(e, dt)),
    "reshape": (lambda e: isinstance(e.observation_space, s.Box), st.just({}),
                lambda e: w.ReshapeObservation(e, (int(np.prod(e.observation_space.shape)), 1))),
    "rescale": (lambda e: finite_box(e.observation_space), st.fixed_dictionaries(dict(lo=st.sampled_from([-1.0, 0.0]))),
                lambda e, lo: w.RescaleObservation(e, np.float32(lo), np.float32(1.0))),
    "discretize": (lambda e: finite_box(e.observation_space),
                   st.fixed_dictionaries(dict(bins=st.integers(2, 5), md=st.booleans())),
                   lambda e, bins, md: w.DiscretizeObservation(e, bins, multidiscrete=md)),
    "maxskip": (lambda e: isinstance(e.observation_space, s.Box), st.fixed_dictionaries(dict(k=st.integers(1, 3))),
                lambda e, k: w.MaxAndSkipObservation(e, k)),
}
ACT_WRAPPERS = {
    "none": (lambda e: True, st.just({}), lambda e: e),
    "clip": (lambda e: isinstance(e.action_space, s.Box), st.just({}), lambda e: w.ClipAction(e)),
    "rescale": (lambda e: isinstance(e.action_space, s.Box), st.fixed_dictionaries(dict(lo=st.sampled_from([-1.0, 0.0]))),
                lambda e, lo: w.RescaleAction(e, np.float32(lo), np.float32(1.0))),
    "discretize": (lambda e: isinstance(e.action_space, s.Box),
                   st.fixed_dictionaries(dict(bins=st.integers(2, 5), md=st.booleans())),
                   lambda e, bins, md: w.DiscretizeAction(e, bins, multidiscrete=md)),
    "sticky": (lambda e: True, st.fixed_dictionaries(dict(p=st.sampled_from([0.0, 0.5, 0.9]))),
               lambda e, p: w.StickyAction(e, p)),
    "repeat": (lambda e: True, st.fixed_dictionaries(dict(n=st.integers(1, 3))), lambda e, n: w.RepeatAction(e, n)),
}


def make(env_id, steps=None):
    kw = dict(max_episode_steps=steps) if steps else {}
    return gym.make(env_id, disable_env_checker=True, **kw)


@st.composite
def chains(draw):
    env_id = draw(st.sampled_from(ENVS))
    act = draw(st.sampled_from(sorted(ACT_WRAPPERS)))
    obs = draw(st.lists(st.sampled_from(sorted(OBS_WRAPPERS)), min_size=1, max_size=2))
    kws = [draw(OBS_WRAPPERS[o][1]) for o in obs]
    return env_id, act, draw(ACT_WRAPPERS[act][1]), list(zip(obs, kws))


def build(chain):
    env_id, act, act_kw, obs = chain
    probe = Probe(make(env_id, 12))
    env = probe
    if not ACT_WRAPPERS[act][0](env):
        assume(False)
    env = ACT_WRAPPERS[act][2](env, **act_kw)
    for name, kw in obs:
        if not OBS_WRAPPERS[name][0](env):
            assume(False)
        try:
            env = OBS_WRAPPERS[name][2](env, **kw)
        except (ValueError, TypeError, AssertionError, gym.error.Error) as exc:
            note(f"constructor rejected: {exc!r}")
            assume(False)
    return probe, env


@settings(150)
@given(chains(), st.integers(0, 1000), st.integers(1, 25))
def wrapper_observations_in_declared_space(chain, seed, n):
    probe, env = build(chain)
    note(f"observation_space={env.observation_space} action_space={env.action_space}")
    env.action_space.seed(seed)
    obs, _ = env.reset(seed=seed)
    assert env.observation_space.contains(obs), f"reset obs {obs!r} not in {env.observation_space}"
    for t in range(n):
        a = env.action_space.sample()
        obs, r, term, trunc, _ = env.step(a)
        assert env.observation_space.contains(obs), f"step {t} obs {obs!r} not in {env.observation_space}"
        if term or trunc:
            obs, _ = env.reset()
            assert env.observation_space.contains(obs), f"re-reset obs {obs!r} not in {env.observation_space}"


@settings(120)
@given(st.sampled_from(ENVS), st.integers(0, 1000), st.integers(1, 3), st.sampled_from(["reset", "zero"]),
       st.integers(0, 3), st.integers(1, 20))
def framestack_delay_timeaware_semantics(env_id, seed, k, pad, d, n):
    """Stacked frames are the last k inner observations; delayed obs lag by d; time counts steps."""
    probe = Probe(make(env_id, 30))
    fs = w.FrameStackObservation(probe, k, padding_type=pad)
    ta = w.TimeAwareObservation(w.DelayObservation(Probe(make(env_id, 30)), d), flatten=False)
    inner_d = ta.env.env
    fs.action_space.seed(seed)
    stack, _ = fs.reset(seed=seed)
    tobs, _ = ta.reset(seed=seed)
    for t in range(n + 1):
        if t:
            a = fs.action_space.sample()
            stack, _, term, trunc, _ = fs.step(a)
            tobs, _, term2, trunc2, _ = ta.step(a)
            if term or trunc or term2 or trunc2:
                break
        frames = probe.obs[-k:]
        if len(frames) < k:
            padding = [probe.obs[0]] * (k - len(frames)) if pad == "reset" else \
                [create_zero_array(probe.observation_space)] * (k - len(frames))
            frames = padding + frames
        tree_same(list(gym.vector.utils.iterate(fs.observation_space, stack)), frames, f"framestack t={t}")
        # Documented layout with flatten=False: Tuple obs get time appended, others a Dict.
        time, inner = (tobs[-1], tobs[:-1]) if isinstance(tobs, tuple) else (tobs["time"], tobs["obs"])
        assert time == t, f"TimeAwareObservation time {time} at step {t}"
        if t >= d:
            tree_same(tuple(inner) if isinstance(tobs, tuple) else inner, inner_d.obs[t - d], f"delay t={t}")


@settings(80)
@given(st.sampled_from(ENVS), st.integers(0, 1000), st.integers(1, 40))
def record_episode_statistics(env_id, seed, n):
    probe = Probe(make(env_id, 10))
    env = w.RecordEpisodeStatistics(probe)
    env.action_space.seed(seed)
    env.reset(seed=seed)
    start = 0
    for _ in range(n):
        _, _, term, trunc, info = env.step(env.action_space.sample())
        if term or trunc:
            ep = info["episode"]
            rewards = probe.rewards[start:]
            assert ep["l"] == len(rewards), f"episode length {ep['l']} != {len(rewards)}"
            assert np.isclose(ep["r"], np.sum(rewards, dtype=np.float64), rtol=1e-6), f"{ep['r']} != {sum(rewards)}"
            start = len(probe.rewards)
            env.reset()


@settings(80)
@given(st.sampled_from(["MountainCarContinuous-v0", "Pendulum-v1"]), st.integers(0, 1000),
       st.sampled_from([(-1.0, 1.0), (0.0, 1.0), (-0.5, 2.0)]), st.integers(1, 10))
def rescale_action_is_affine(env_id, seed, bounds, n):
    probe = Probe(make(env_id))
    lo, hi = bounds
    env = w.RescaleAction(probe, np.float32(lo), np.float32(hi))
    inner = probe.action_space
    env.action_space.seed(seed)
    env.reset(seed=seed)
    for _ in range(n):
        a = env.action_space.sample()
        env.step(a)
        expected = inner.low + (inner.high - inner.low) * ((a - lo) / (hi - lo))
        np.testing.assert_allclose(probe.actions[-1], expected, rtol=1e-5, atol=1e-6)


def single_rollout(env_id, steps, seed, actions, mode):
    env = make(env_id, steps)
    out = []
    obs, _ = env.reset(seed=seed)
    out.append(("reset", obs))
    pending = False
    for a in actions:
        if mode == "NextStep" and pending:
            obs, _ = env.reset()
            out.append(("step", obs, 0.0, False, False))
            pending = False
            continue
        obs, r, term, trunc, _ = env.step(a)
        if mode == "SameStep" and (term or trunc):
            final = obs
            obs, _ = env.reset()
            out.append(("step", obs, r, term, trunc, final))
        else:
            out.append(("step", obs, r, term, trunc))
        pending = term or trunc
    env.close()
    return out


def vector_rollout(vec, seed, actions, mode, i):
    out = []
    split = lambda batch: list(gym.vector.utils.iterate(vec.observation_space, batch))
    obs, _ = vec.reset(seed=seed)
    out.append(("reset", split(obs)[i]))
    for a in actions:
        obs, r, term, trunc, info = vec.step(a)
        row = ("step", split(obs)[i], r[i], term[i], trunc[i])
        if mode == "SameStep" and (term[i] or trunc[i]):
            row += (info["final_obs"][i],)
        out.append(row)
    return out


def compare_rollouts(vec_rows, single_rows, label):
    assert len(vec_rows) == len(single_rows)
    for t, (v, s_) in enumerate(zip(vec_rows, single_rows)):
        assert len(v) == len(s_), f"{label} t={t}: {v!r} vs {s_!r}"
        for j, (x, y) in enumerate(zip(v[1:], s_[1:])):
            tree_same(x, y, f"{label} t={t} field={j}")


@settings(80)
@given(st.sampled_from(ENVS), st.integers(1, 3), st.integers(0, 1000), st.sampled_from(["NextStep", "SameStep"]),
       st.integers(1, 30))
def sync_vector_matches_single(env_id, num, seed, mode, n):
    with closing(gym.vector.SyncVectorEnv([lambda: make(env_id, 8)] * num, autoreset_mode=mode)) as vec:
        vec.action_space.seed(seed)
        actions = [vec.action_space.sample() for _ in range(n)]
        for i in range(num):
            rows = vector_rollout(vec, seed, actions, mode, i)
            single = single_rollout(env_id, 8, seed + i, [a[i] for a in actions], mode)
            compare_rollouts(rows, single, f"{env_id} env {i}")


@settings(12)
@given(st.sampled_from(["CartPole-v1", "FrozenLake-v1", "Pendulum-v1", "Blackjack-v1"]), st.integers(0, 1000),
       st.sampled_from(["NextStep", "SameStep"]))
def async_vector_matches_sync(env_id, seed, mode):
    fns = [lambda: make(env_id, 6)] * 2
    with closing(gym.vector.SyncVectorEnv(fns, autoreset_mode=mode)) as a, \
            closing(gym.vector.AsyncVectorEnv(fns, autoreset_mode=mode, context="spawn")) as b:
        a.action_space.seed(seed)
        actions = [a.action_space.sample() for _ in range(15)]
        ra, rb = a.reset(seed=seed), b.reset(seed=seed)
        tree_same(rb[0], ra[0], "reset obs")
        for t, act in enumerate(actions):
            xa, xb = a.step(act), b.step(act)
            for j in range(4):
                tree_same(xb[j], xa[j], f"t={t} field={j}")
                assert np.asarray(xb[j]).dtype == np.asarray(xa[j]).dtype, f"dtype t={t} field={j}"
            if mode == "SameStep" and "final_obs" in xa[4]:
                mask = xa[4]["_final_obs"]
                tree_same(xb[4]["_final_obs"], mask, f"_final_obs t={t}")
                for i in np.flatnonzero(mask):
                    tree_same(xb[4]["final_obs"][i], xa[4]["final_obs"][i], f"final_obs t={t} env {i}")


@settings(80)
@given(st.sampled_from(ENVS), st.integers(0, 2**31 - 1), st.integers(1, 25))
def reset_seed_determinism(env_id, seed, n):
    rows = []
    for _ in range(2):
        env = make(env_id, 50)
        env.action_space.seed(seed)
        obs, _ = env.reset(seed=seed)
        traj = [obs]
        for _ in range(n):
            o, r, term, trunc, _ = env.step(env.action_space.sample())
            traj += [o, r, term, trunc]
            if term or trunc:
                traj.append(env.reset()[0])
        rows.append(traj)
        # Re-seeding the same instance must restart the same stream.
        again, _ = env.reset(seed=seed)
        tree_same(again, obs, "reseed same instance")
    tree_same(rows[0], rows[1], "two instances")


@settings(100)
@given(st.integers(0, 1000), st.integers(1, 4), st.lists(st.integers(0, 1), min_size=1, max_size=30),
       st.booleans())
def cartpole_vector_entry_point_matches_single(seed, num, actions, sutton):
    """CartPoleVectorEnv dynamics, rewards and terminations against CartPoleEnv from the same state."""
    vec = gym.make_vec("CartPole-v1", num, vectorization_mode="vector_entry_point", sutton_barto_reward=sutton)
    singles = [gym.make("CartPole-v1", sutton_barto_reward=sutton, disable_env_checker=True).unwrapped
               for _ in range(num)]
    obs, _ = vec.reset(seed=seed)
    for i, e in enumerate(singles):
        e.reset(seed=0)
        e.state = np.array(obs[i], dtype=np.float64)
        e.steps_beyond_terminated = None
    done = np.zeros(num, bool)
    for t, a in enumerate(actions):
        obs, r, term, trunc, _ = vec.step(np.full(num, a))
        for i, e in enumerate(singles):
            if done[i]:
                continue
            o, rs, ts, _, _ = e.step(a)
            np.testing.assert_allclose(obs[i], o, rtol=1e-6, atol=1e-6, err_msg=f"obs env {i} t={t}")
            assert r[i] == np.float32(rs), f"reward env {i} t={t}: vector {r[i]} single {rs}"
            assert bool(term[i]) == bool(ts), f"terminated env {i} t={t}: vector {term[i]} single {ts}"
            done[i] = ts
        if done.any():
            break
    vec.close()


def properties():
    for f in (wrapper_observations_in_declared_space, framestack_delay_timeaware_semantics,
              record_episode_statistics, rescale_action_is_affine, sync_vector_matches_single,
              async_vector_matches_sync, reset_seed_determinism, cartpole_vector_entry_point_matches_single):
        yield f.__name__, f
