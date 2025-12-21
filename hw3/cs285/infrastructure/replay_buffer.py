from cs285.infrastructure.utils import *

"""
Replay Buffer（经验回放）相关实现。

本文件包含两种经验回放缓冲区：
1) `ReplayBuffer`：通用版本，直接存储 (s, a, r, s', done) 五元组。
2) `MemoryEfficientReplayBuffer`：面向 Atari 等“帧堆叠”观测的省内存版本，
   只保存单帧（H, W）到一个大 `framebuffer`，并用索引数组重建堆叠后的观测。

约定/术语：
- `capacity`/`max_size`：最多保留的 transition 数量（环形覆盖）。
- `size`：累计插入的 transition 数量（可能大于 `max_size`）；真实可采样数量为 `min(size, max_size)`，
  本实现通过取模实现环形访问。
- `done`：是否终止（episode 结束）标志，标量形状 `()`。
"""


class ReplayBuffer:
    """
    基本经验回放缓冲区（ring buffer）。

    设计要点（中文说明）：
    - 延迟初始化：第一次 `insert` 时才根据输入的 `observation/action` 形状与 dtype 分配连续数组。
    - 环形覆盖：写入位置使用 `self.size % self.max_size`；当累计插入超过容量后会覆盖最旧数据。
    - `sample`：从当前已写入的数据里随机抽取 batch，并返回一个字典（键名与训练代码对齐）。
    """

    def __init__(self, capacity=1000000):
        # 最大容量（最多保留多少条 transition）
        self.max_size = capacity
        # 已插入的 transition 总数（可大于 max_size）
        self.size = 0
        # 下列数组形状均为 (max_size, *data_shape)，第一次 insert 时分配
        self.observations = None
        self.actions = None
        self.rewards = None
        self.next_observations = None
        self.dones = None

    def sample(self, batch_size):
        # 从 [0, size) 中均匀采样索引；再对 max_size 取模实现环形缓冲区访问。
        rand_indices = np.random.randint(0, self.size, size=(batch_size,)) % self.max_size
        return {
            # observations: (batch, *obs_shape)
            "observations": self.observations[rand_indices],
            # actions: (batch, *act_shape)
            "actions": self.actions[rand_indices],
            # rewards: (batch,) 或 (batch, 1) 取决于 reward 的存储形状；本实现约束 reward 为标量 ()
            "rewards": self.rewards[rand_indices],
            # next_observations: (batch, *obs_shape)
            "next_observations": self.next_observations[rand_indices],
            # dones: (batch,)；存储为标量 ()
            "dones": self.dones[rand_indices],
        }

    def __len__(self):
        # 返回累计插入数量（注意：不等于当前缓冲区内不同 transition 的数量）
        return self.size

    def insert(
        self,
        /,
        observation: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        next_observation: np.ndarray,
        done: np.ndarray,
    ):
        """
        Insert a single transition into the replay buffer.

        中文说明：
        - 每次插入一条 transition： (observation, action, reward, next_observation, done)
        - `reward`/`done` 期望是标量（shape == ()）；如果传入 python 标量会自动转成 0-d numpy array。
        - `action` 如果是离散动作且以 python int 传入，会转为 int64 的 numpy 标量/数组。
        - 第一次插入时会根据输入的 shape/dtype 分配 (max_size, ...) 的连续数组，后续复用。

        Use like:
            replay_buffer.insert(
                observation=observation,
                action=action,
                reward=reward,
                next_observation=next_observation,
                done=done,
            )
        """
        if isinstance(reward, (float, int)):
            reward = np.array(reward)
        if isinstance(done, bool):
            done = np.array(done)
        if isinstance(action, int):
            action = np.array(action, dtype=np.int64)

        if self.observations is None:
            # 延迟分配：根据第一次插入的数据形状/类型创建底层存储。
            self.observations = np.empty(
                (self.max_size, *observation.shape), dtype=observation.dtype
            )
            self.actions = np.empty((self.max_size, *action.shape), dtype=action.dtype)
            self.rewards = np.empty((self.max_size, *reward.shape), dtype=reward.dtype)
            self.next_observations = np.empty(
                (self.max_size, *next_observation.shape), dtype=next_observation.dtype
            )
            self.dones = np.empty((self.max_size, *done.shape), dtype=done.dtype)

        # 形状一致性检查：确保每次插入的数据维度不变（便于批量采样）。
        assert observation.shape == self.observations.shape[1:]
        assert action.shape == self.actions.shape[1:]
        # reward/done 被约束为标量（0-d array），shape == ()
        assert reward.shape == ()
        assert next_observation.shape == self.next_observations.shape[1:]
        assert done.shape == ()

        # 环形写入：超过容量则覆盖最旧 transition。
        self.observations[self.size % self.max_size] = observation
        self.actions[self.size % self.max_size] = action
        self.rewards[self.size % self.max_size] = reward
        self.next_observations[self.size % self.max_size] = next_observation
        self.dones[self.size % self.max_size] = done

        self.size += 1


class MemoryEfficientReplayBuffer:
    """
    A memory-efficient version of the replay buffer for when observations are stacked.

    中文说明（为什么更省内存）：
    - 对于 Atari 等任务，常见输入是将最近 `frame_history_len` 帧堆叠作为一个观测，
      例如 (4, H, W) 或 (H, W, 4)（本实现采用前者的“索引堆叠”方式）。
    - 朴素做法会在每条 transition 里存一份堆叠后的 observation 与 next_observation，
      内存开销约为 O(max_size * frame_history_len * H * W)。
    - 本实现只把“单帧”存到 `framebuffer`（形状约为 (max_framebuffer_size, H, W)），
      并在每条 transition 里存该 transition 对应的“帧索引序列”（长度为 frame_history_len）。
      采样时通过高级索引一次性取出 (batch, frame_history_len, H, W) 的堆叠观测。

    使用方式（重要）：
    - 每个 episode 开始时必须先调用 `on_reset(observation)`（传入第一帧）。
    - 之后每一步调用 `insert(action, reward, next_observation, done)`。
    """

    def __init__(self, frame_history_len: int, capacity=1000000):
        # transition 容量（环形覆盖）
        self.max_size = capacity

        # Technically we need max_size*2 to support both obs and next_obs.
        # Otherwise we'll end up overwriting old observations' frames, but the
        # corresponding next_observation_framebuffer_idcs will still point to the old frames.
        # (It's okay though because the unused data will be paged out)
        self.max_framebuffer_size = 2 * capacity

        # 每个观测由多少帧堆叠而成（例如 Atari 常用 4）
        self.frame_history_len = frame_history_len
        self.size = 0
        self.actions = None
        self.rewards = None
        self.dones = None

        self.observation_framebuffer_idcs = None
        self.next_observation_framebuffer_idcs = None
        self.framebuffer = None
        self.observation_shape = None

        self.current_trajectory_begin = None
        self.current_trajectory_framebuffer_begin = None
        self.framebuffer_idx = None

        self.recent_observation_framebuffer_idcs = None

    def sample(self, batch_size):
        # 随机抽取 transition 索引（环形访问）
        rand_indices = (
            np.random.randint(0, self.size, size=(batch_size,)) % self.max_size
        )

        # 取出对应的帧索引序列，并对 max_framebuffer_size 取模以保持在 framebuffer 范围内。
        # 结果形状: (batch_size, frame_history_len)
        observation_framebuffer_idcs = (
            self.observation_framebuffer_idcs[rand_indices] % self.max_framebuffer_size
        )
        next_observation_framebuffer_idcs = (
            self.next_observation_framebuffer_idcs[rand_indices]
            % self.max_framebuffer_size
        )

        return {
            # 通过高级索引重建堆叠观测：
            # framebuffer: (max_framebuffer_size, H, W)
            # idcs: (batch, frame_history_len)
            # => observations: (batch, frame_history_len, H, W)
            "observations": self.framebuffer[observation_framebuffer_idcs],
            "actions": self.actions[rand_indices],
            "rewards": self.rewards[rand_indices],
            "next_observations": self.framebuffer[next_observation_framebuffer_idcs],
            "dones": self.dones[rand_indices],
        }

    def __len__(self):
        return self.size

    def _insert_frame(self, frame: np.ndarray) -> int:
        """
        Insert a single frame into the replay buffer.

        中文说明：
        - `frame` 是单帧图像，形状为 (H, W)，dtype 必须为 uint8（0~255）。
        - 返回该帧在 `framebuffer` 中的索引（用于之后重建堆叠观测）。

        Returns the index of the frame in the replay buffer.
        """
        assert (
            frame.ndim == 2
        ), "Single-frame observation should have dimensions (H, W)"
        assert frame.dtype == np.uint8, "Observation should be uint8 (0-255)"

        self.framebuffer[self.framebuffer_idx] = frame
        frame_idx = self.framebuffer_idx
        self.framebuffer_idx = self.framebuffer_idx + 1

        return frame_idx

    def _compute_frame_history_idcs(
        self, latest_framebuffer_idx: int, trajectory_begin_framebuffer_idx: int
    ) -> np.ndarray:
        """
        Get the indices of the frames in the replay buffer corresponding to the
        frame history for the given latest frame index and trajectory begin index.

        中文说明：
        - 给定“最新帧”在 framebuffer 中的索引 `latest_framebuffer_idx`，
          需要构造长度为 `frame_history_len` 的索引序列：
            [latest-(k-1), ..., latest-1, latest]
        - 但在 episode 刚开始时可用帧不足，需要用 `trajectory_begin_framebuffer_idx`
          将越界的历史索引“夹到” episode 起始帧上，相当于用第一帧进行 padding。
        - 返回 shape 为 (frame_history_len,) 的 int64 索引数组。

        Indices are into the observation buffer, not the regular buffers.
        """
        return np.maximum(
            np.arange(-self.frame_history_len + 1, 1) + latest_framebuffer_idx,
            trajectory_begin_framebuffer_idx,
        )

    def on_reset(
        self,
        /,
        observation: np.ndarray,
    ):
        """
        Call this with the first observation of a new episode.

        中文说明：
        - 在环境 reset 后、开始新 episode 时调用。
        - 该函数会把第一帧写入 framebuffer，并初始化“最近一次 observation 的帧索引序列”。
        - 注意：此时还没有 next_observation，因此只“计算并缓存” observation 的索引序列，
          直到下一次 `insert(...)` 才会把它写入 `observation_framebuffer_idcs`。
        """
        assert (
            observation.ndim == 2
        ), "Single-frame observation should have dimensions (H, W)"
        assert observation.dtype == np.uint8, "Observation should be uint8 (0-255)"

        if self.observation_shape is None:
            self.observation_shape = observation.shape
        else:
            assert self.observation_shape == observation.shape

        if self.observation_framebuffer_idcs is None:
            # transition 级别：存每条 transition 对应的 (frame_history_len,) 帧索引序列
            self.observation_framebuffer_idcs = np.empty(
                (self.max_size, self.frame_history_len), dtype=np.int64
            )
            self.next_observation_framebuffer_idcs = np.empty(
                (self.max_size, self.frame_history_len), dtype=np.int64
            )
            # frame 级别：存储所有单帧 (H, W)
            self.framebuffer = np.empty(
                (self.max_framebuffer_size, *observation.shape), dtype=observation.dtype
            )
            self.framebuffer_idx = 0
            self.current_trajectory_begin = 0
            self.current_trajectory_framebuffer_begin = 0

        # 记录该 episode 的起始 transition 索引（用于调试/扩展；核心用途是跟踪 episode 边界）
        self.current_trajectory_begin = self.size

        # Insert the observation.
        self.current_trajectory_framebuffer_begin = self._insert_frame(observation)
        # Compute, but don't store until we have a next observation.
        self.recent_observation_framebuffer_idcs = self._compute_frame_history_idcs(
            self.current_trajectory_framebuffer_begin,
            self.current_trajectory_framebuffer_begin,
        )

    def insert(
        self,
        /,
        action: np.ndarray,
        reward: np.ndarray,
        next_observation: np.ndarray,
        done: np.ndarray,
    ):
        """
        Insert a single transition into the replay buffer.

        中文说明：
        - 与 `ReplayBuffer.insert` 类似，但这里不直接传入 observation：
          observation 来自上一次 `on_reset` 或 `insert` 后缓存的 `recent_observation_framebuffer_idcs`。
        - 本次 `insert` 会：
          1) 将“当前 observation 的帧索引序列”写入 `observation_framebuffer_idcs`
          2) 写入 action/reward/done
          3) 把 next_observation 的单帧写入 framebuffer，得到 next_frame_idx
          4) 由 next_frame_idx 计算 next_observation 的帧索引序列，并写入 `next_observation_framebuffer_idcs`
          5) 更新 `recent_observation_framebuffer_idcs`，供下一步使用

        Use like:
            replay_buffer.insert(
                observation=observation,
                action=action,
                reward=reward,
                next_observation=next_observation,
                done=done,
            )
        """
        if isinstance(reward, (float, int)):
            reward = np.array(reward)
        if isinstance(done, bool):
            done = np.array(done)
        if isinstance(action, int):
            action = np.array(action, dtype=np.int64)

        assert (
            next_observation.ndim == 2
        ), "Single-frame observation should have dimensions (H, W)"
        assert next_observation.dtype == np.uint8, "Observation should be uint8 (0-255)"

        if self.actions is None:
            # 延迟分配 transition 级别数组（action/reward/done）
            self.actions = np.empty((self.max_size, *action.shape), dtype=action.dtype)
            self.rewards = np.empty((self.max_size, *reward.shape), dtype=reward.dtype)
            self.dones = np.empty((self.max_size, *done.shape), dtype=done.dtype)

        assert action.shape == self.actions.shape[1:]
        assert reward.shape == ()
        assert next_observation.shape == self.observation_shape
        assert done.shape == ()

        # 将“当前 observation”的帧索引序列写入（对应当前 transition）
        self.observation_framebuffer_idcs[
            self.size % self.max_size
        ] = self.recent_observation_framebuffer_idcs
        self.actions[self.size % self.max_size] = action
        self.rewards[self.size % self.max_size] = reward
        self.dones[self.size % self.max_size] = done

        # 写入 next_observation 单帧，并得到其在 framebuffer 中的索引
        next_frame_idx = self._insert_frame(next_observation)

        # Compute indices for the next observation.
        # 由 next_frame_idx 构造 next_observation 的帧索引序列（长度 frame_history_len）
        next_framebuffer_idcs = self._compute_frame_history_idcs(
            next_frame_idx, self.current_trajectory_framebuffer_begin
        )
        self.next_observation_framebuffer_idcs[
            self.size % self.max_size
        ] = next_framebuffer_idcs

        self.size += 1

        # Set up the observation for the next step.
        # This won't be sampled yet, and it will be overwritten if we start a new episode.
        # 更新“最近一次 observation”的帧索引序列，供下一次 insert 写入。
        self.recent_observation_framebuffer_idcs = next_framebuffer_idcs
