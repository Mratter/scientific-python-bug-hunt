from contextlib import closing

import gymnasium as gym
from gymnasium import spaces as s
import numpy as np


def discrete(n, dtype, mode):
    space = s.Discrete(n, start=0, dtype=dtype, seed=5)
    kwargs = {"mask": np.ones(n, np.int8)} if mode == "mask" else {}
    if mode == "weighted":
        weights = np.zeros(n, np.float64)
        weights[-1] = 1
        kwargs = {"probability": weights}
    value = space.sample(**kwargs)
    assert space.contains(value), (repr(value), str(space))


def roundtrip(dtype, n, start):
    space = s.MultiDiscrete([n, n], start=[start, start], dtype=dtype, seed=7)
    value = space.sample()
    assert space.contains(value), repr(value)
    flat = s.flatten(space, value)
    assert s.flatten_space(space).contains(flat), repr(flat)
    np.testing.assert_array_equal(s.unflatten(space, flat), value)


def sequence(length, stack):
    space = s.Sequence(s.Discrete(2), stack=stack, seed=2)
    value = space.sample(mask=(length, None))
    assert space.contains(value)
    flat = s.flatten(space, value)
    assert s.flatten_space(space).contains(flat)
    np.testing.assert_array_equal(s.unflatten(space, flat), value)


def wrapper(name, seed):
    env = gym.make("CartPole-v1")
    wrappers = {"stack": lambda e: gym.wrappers.FrameStackObservation(e, 2),
                "time": gym.wrappers.TimeAwareObservation, "flat": gym.wrappers.FlattenObservation,
                "delay": lambda e: gym.wrappers.DelayObservation(e, 1)}
    with wrappers[name](env) as wrapped:
        obs, _ = wrapped.reset(seed=seed)
        assert wrapped.observation_space.contains(obs)
        for action in (0, 1):
            obs, *_ = wrapped.step(action)
            assert wrapped.observation_space.contains(obs)


def vector(seed, action):
    make = lambda: gym.make("CartPole-v1")
    with make() as env, closing(gym.vector.SyncVectorEnv([make])) as vec:
        obs, _ = env.reset(seed=seed)
        batch, _ = vec.reset(seed=seed)
        np.testing.assert_array_equal(batch[0], obs)
        for single, batched in zip(env.step(action)[:4], vec.step([action])[:4], strict=True):
            np.testing.assert_array_equal(batched[0], single)


def properties():
    yield "discrete-membership", ([1, 2, 4], ["int64", "int8", "uint8"], ["plain", "mask", "weighted"]), discrete
    yield "multidiscrete-roundtrip", (["int64", "int8", "uint8", "uint64"], [1, 2, 4], [0, 1]), roundtrip
    yield "sequence-roundtrip", ([0, 1, 2, 4], [False, True]), sequence
    yield "wrapper-membership", (["flat", "stack", "time", "delay"], [0, 1, 2]), wrapper
    yield "vector-single", ([0, 1, 2], [0, 1]), vector
