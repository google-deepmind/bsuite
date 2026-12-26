# pylint: disable=g-bad-file-header
# Copyright 2019 DeepMind Technologies Limited. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or  implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Tests for bsuite.utils.gym_wrapper."""

from absl.testing import absltest
from bsuite.utils import gym_wrapper

from dm_env import specs
import gym
import numpy as np


class DMEnvFromGymTest(absltest.TestCase):

  def test_gym_cartpole(self):
    env = gym_wrapper.DMEnvFromGym(gym.make('CartPole-v0'))

    # Test converted observation spec.
    observation_spec = env.observation_spec()
    self.assertEqual(type(observation_spec), specs.BoundedArray)
    self.assertEqual(observation_spec.shape, (4,))
    self.assertEqual(observation_spec.minimum.shape, (4,))
    self.assertEqual(observation_spec.maximum.shape, (4,))
    self.assertEqual(observation_spec.dtype, np.dtype('float32'))

    # Test converted action spec.
    action_spec = env.action_spec()
    self.assertEqual(type(action_spec), specs.DiscreteArray)
    self.assertEqual(action_spec.shape, ())
    self.assertEqual(action_spec.minimum, 0)
    self.assertEqual(action_spec.maximum, 1)
    self.assertEqual(action_spec.num_values, 2)
    self.assertEqual(action_spec.dtype, np.dtype('int64'))

    # Test step.
    timestep = env.reset()
    self.assertTrue(timestep.first())
    timestep = env.step(1)
    self.assertEqual(timestep.reward, 1.0)
    self.assertEqual(timestep.observation.shape, (4,))
    env.close()

  def test_episode_truncation(self):
    # Pendulum has no early termination condition.
    gym_env = gym.make('Pendulum-v0')
    env = gym_wrapper.DMEnvFromGym(gym_env)
    ts = env.reset()
    while not ts.last():
      ts = env.step(env.action_spec().generate_value())
    self.assertEqual(ts.discount, 1.0)
    env.close()


class _Counter(gym.Env):
  """A gym.Env whose episodes never end on their own.

  Uses the step/reset signatures DMEnvFromGym expects: reset() returns a
  bare observation and step() returns a 4-tuple, the same as gym's own
  TimeLimit wrapper used when this adapter was written.
  """

  action_space = gym.spaces.Discrete(2)
  observation_space = gym.spaces.Box(0, 1, (1,), dtype=np.float32)

  def reset(self):
    return np.zeros(1, np.float32)

  def step(self, action):
    return np.ones(1, np.float32), 2., False, {}


class _TimeLimit(gym.Wrapper):
  """Minimal stand-in for gym's own (old-style) TimeLimit wrapper."""

  def __init__(self, env, max_episode_steps):
    super().__init__(env)
    self._max_episode_steps = max_episode_steps
    self._elapsed_steps = 0

  def reset(self):
    self._elapsed_steps = 0
    return self.env.reset()

  def step(self, action):
    observation, reward, done, info = self.env.step(action)
    self._elapsed_steps += 1
    if self._elapsed_steps >= self._max_episode_steps:
      info = dict(info, **{'TimeLimit.truncated': not done})
      done = True
    return observation, reward, done, info


class GymFromDMEnvTest(absltest.TestCase):

  def test_time_limit_is_reported_as_truncated_not_terminal(self):
    gym_env = _TimeLimit(_Counter(), max_episode_steps=1)
    env = gym_wrapper.GymFromDMEnv(gym_wrapper.DMEnvFromGym(gym_env))
    env.reset()
    _, _, done, info = env.step(0)
    self.assertTrue(done)
    self.assertTrue(info.get('TimeLimit.truncated'))

  def test_true_termination_is_not_reported_as_truncated(self):

    class _OneStepEpisode(_Counter):

      def step(self, action):
        return np.ones(1, np.float32), 2., True, {}

    env = gym_wrapper.GymFromDMEnv(gym_wrapper.DMEnvFromGym(_OneStepEpisode()))
    env.reset()
    _, _, done, info = env.step(0)
    self.assertTrue(done)
    self.assertNotIn('TimeLimit.truncated', info)


class Space2SpecTest(absltest.TestCase):

  def test_multi_discrete_upper_bound_is_inclusive_like_the_gym_space(self):
    space = gym.spaces.MultiDiscrete([2, 3])
    spec = gym_wrapper.space2spec(space)
    for values in ([0, 0], [1, 2]):
      action = np.array(values, dtype=space.dtype)
      self.assertTrue(space.contains(action))
      spec.validate(action)  # Should not raise.
    for values in ([2, 0], [0, 3], [2, 3]):
      action = np.array(values, dtype=space.dtype)
      self.assertFalse(space.contains(action))
      with self.assertRaises(ValueError):
        spec.validate(action)


if __name__ == '__main__':
  absltest.main()
