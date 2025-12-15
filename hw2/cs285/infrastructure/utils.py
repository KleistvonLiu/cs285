from collections import OrderedDict
import numpy as np
from cs285.networks.policies import MLPPolicy
import gym
import cv2
from typing import Dict, Tuple, List, Any


def _reset_env(env: gym.Env) -> np.ndarray:
    """
    Gym 0.26+: env.reset() -> (obs, info)
    Old gym: env.reset() -> obs
    """
    out = env.reset()
    if isinstance(out, tuple) and len(out) == 2:
        ob, _info = out
        return ob
    return out


def _step_env(env: gym.Env, action: Any):
    """
    Gym 0.26+: env.step(a) -> (obs, reward, terminated, truncated, info)
    Old gym:  env.step(a) -> (obs, reward, done, info)
    Returns: next_ob, rew, done, info
    """
    out = env.step(action)
    if isinstance(out, tuple) and len(out) == 5:
        next_ob, rew, terminated, truncated, info = out
        done = bool(terminated or truncated)
        return next_ob, rew, done, info
    elif isinstance(out, tuple) and len(out) == 4:
        next_ob, rew, done, info = out
        return next_ob, rew, bool(done), info
    else:
        raise RuntimeError(f"Unexpected env.step() return format: {type(out)} / {out}")


def _render_image(env: gym.Env) -> np.ndarray:
    """
    Try several render pathways to support different gym versions.
    Returns an HxWxC uint8 image.
    """
    # Mujoco-like envs
    if hasattr(env, "sim"):
        img = env.sim.render(camera_name="track", height=500, width=500)[::-1]
        return img

    # Old gym API: env.render(mode="rgb_array") or "single_rgb_array"
    try:
        img = env.render(mode="single_rgb_array")
        if img is not None:
            return img
    except TypeError:
        pass
    except Exception:
        pass

    try:
        img = env.render(mode="rgb_array")
        if img is not None:
            return img
    except TypeError:
        pass
    except Exception:
        pass

    # Newer gym/gymnasium: env.render() returns frame depending on render_mode
    try:
        img = env.render()
        if img is not None:
            return img
    except Exception:
        pass

    raise RuntimeError(
        "Rendering requested, but env does not support known render APIs. "
        "Consider creating env with render_mode='rgb_array' (gymnasium) or using a compatible gym version."
    )


def sample_trajectory(
    env: gym.Env, policy: MLPPolicy, max_length: int, render: bool = False
) -> Dict[str, np.ndarray]:
    """Sample a rollout in the environment from a policy."""
    ob = _reset_env(env)
    obs, acs, rewards, next_obs, terminals, image_obs = [], [], [], [], [], []
    steps = 0

    while True:
        # render an image
        if render:
            img = _render_image(env)
            image_obs.append(
                cv2.resize(img, dsize=(250, 250), interpolation=cv2.INTER_CUBIC)
            )

        # TODO use the most recent ob and the policy to decide what to do
        # policy.get_action usually returns a numpy array; sometimes returns (action, info)
        ac_out = policy.get_action(ob)
        if isinstance(ac_out, tuple):
            ac = ac_out[0]
        else:
            ac = ac_out

        # ensure correct shape/type for env.step
        # Discrete envs often expect scalar int, not shape (1,) array
        if isinstance(env.action_space, gym.spaces.Discrete):
            if isinstance(ac, np.ndarray):
                ac_env = int(ac.item())
            else:
                ac_env = int(ac)
        else:
            ac_env = ac

        # TODO: use that action to take a step in the environment
        next_ob, rew, done, _info = _step_env(env, ac_env)

        # TODO rollout can end due to done, or due to max_length
        steps += 1
        rollout_done: bool = bool(done) or (steps >= max_length)

        # record result of taking that action
        obs.append(ob)
        acs.append(ac)
        rewards.append(rew)
        next_obs.append(next_ob)
        terminals.append(rollout_done)

        ob = next_ob  # jump to next timestep

        # end the rollout if the rollout ended
        if rollout_done:
            break

    return {
        "observation": np.array(obs, dtype=np.float32),
        "image_obs": np.array(image_obs, dtype=np.uint8),
        "reward": np.array(rewards, dtype=np.float32),
        "action": np.array(acs, dtype=np.float32),
        "next_observation": np.array(next_obs, dtype=np.float32),
        "terminal": np.array(terminals, dtype=np.float32),
    }


def sample_trajectories(
    env: gym.Env,
    policy: MLPPolicy,
    min_timesteps_per_batch: int,
    max_length: int,
    render: bool = False,
) -> Tuple[List[Dict[str, np.ndarray]], int]:
    """Collect rollouts using policy until we have collected min_timesteps_per_batch steps."""
    timesteps_this_batch = 0
    trajs: List[Dict[str, np.ndarray]] = []
    while timesteps_this_batch < min_timesteps_per_batch:
        traj = sample_trajectory(env, policy, max_length, render)
        trajs.append(traj)

        timesteps_this_batch += get_traj_length(traj)
        # print(
        #     f"\n********** timesteps this batch/ min timesteps "
        #     f"{timesteps_this_batch}/{min_timesteps_per_batch} ************"
        # )

    return trajs, timesteps_this_batch


def sample_n_trajectories(
    env: gym.Env, policy: MLPPolicy, ntraj: int, max_length: int, render: bool = False
) -> List[Dict[str, np.ndarray]]:
    """Collect ntraj rollouts."""
    trajs: List[Dict[str, np.ndarray]] = []
    for _ in range(ntraj):
        traj = sample_trajectory(env, policy, max_length, render)
        trajs.append(traj)
    return trajs


def compute_metrics(trajs, eval_trajs):
    """Compute metrics for logging."""
    train_returns = [traj["reward"].sum() for traj in trajs]
    eval_returns = [eval_traj["reward"].sum() for eval_traj in eval_trajs]

    train_ep_lens = [len(traj["reward"]) for traj in trajs]
    eval_ep_lens = [len(eval_traj["reward"]) for eval_traj in eval_trajs]

    logs = OrderedDict()
    logs["Eval_AverageReturn"] = np.mean(eval_returns)
    logs["Eval_StdReturn"] = np.std(eval_returns)
    logs["Eval_MaxReturn"] = np.max(eval_returns)
    logs["Eval_MinReturn"] = np.min(eval_returns)
    logs["Eval_AverageEpLen"] = np.mean(eval_ep_lens)

    logs["Train_AverageReturn"] = np.mean(train_returns)
    logs["Train_StdReturn"] = np.std(train_returns)
    logs["Train_MaxReturn"] = np.max(train_returns)
    logs["Train_MinReturn"] = np.min(train_returns)
    logs["Train_AverageEpLen"] = np.mean(train_ep_lens)

    return logs


def convert_listofrollouts(trajs):
    """
    Take a list of rollout dictionaries and return separate arrays, where each array is a concatenation of that array
    from across the rollouts.
    """
    observations = np.concatenate([traj["observation"] for traj in trajs])
    actions = np.concatenate([traj["action"] for traj in trajs])
    next_observations = np.concatenate([traj["next_observation"] for traj in trajs])
    terminals = np.concatenate([traj["terminal"] for traj in trajs])
    concatenated_rewards = np.concatenate([traj["reward"] for traj in trajs])
    unconcatenated_rewards = [traj["reward"] for traj in trajs]
    return (
        observations,
        actions,
        next_observations,
        terminals,
        concatenated_rewards,
        unconcatenated_rewards,
    )


def get_traj_length(traj):
    return len(traj["reward"])
