"""End-to-end smoke test of HEFastSACAgent on a fake env (no simulator needed).

Covers setup, learn (grouped and single-group, eager and compiled), eval rounds, reward normalization,
checkpoint save/load and ONNX export. Run via pytest (skipped without CUDA: the agent uses fused AdamW and CUDA
autocast).
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hefastsac.agents.he_fast_sac.he_fast_sac_agent import HEFastSACAgent
from hefastsac.config_types.algo import HEFastSACConfig
from hefastsac.config_values.algo import fast_sac_opt

N_ENVS, N_OBS, N_ACT = 64, 32, 10


@dataclass
class _GroupCfg:
    terms: list
    history_length: int = 1


class _ObsMgr:
    def __init__(self, dims):
        self._dims = dims
        self.cfg = SimpleNamespace(
            groups={k: _GroupCfg(terms=[k]) for k in dims},
            clip_observations=100.0,
        )

    def get_obs_dims(self):
        return dict(self._dims)

    def get_observation_layout(self, group_names):
        return [{"group": k, "name": k, "dim": self._dims[k], "history_length": 1} for k in group_names]


class _CommandMgr:
    def __init__(self, motion_command):
        self._motion_command = motion_command

    def get_state(self, name):
        return self._motion_command if name == "motion_command" else None


def _motion_command(n_act, frames=7, bodies=3):
    motion = SimpleNamespace(
        joint_pos=torch.randn(frames, n_act),
        joint_vel=torch.randn(frames, n_act),
        body_pos_w=torch.randn(frames, bodies, 3),
        body_quat_w=torch.randn(frames, bodies, 4),
    )
    return SimpleNamespace(motion=motion, ref_body_index=1)


class FakeEnv:
    def __init__(self, urdf_path, num_envs=N_ENVS, n_obs=N_OBS, n_act=N_ACT, max_ep=6, device="cuda", motion=False):
        self.num_envs = num_envs
        self.device = device
        self.n_obs, self.n_act = n_obs, n_act
        self.max_episode_length = max_ep
        self.observation_manager = _ObsMgr({"actor_obs": n_obs, "critic_obs": n_obs + 4})
        self.command_manager = _CommandMgr(_motion_command(n_act) if motion else None)
        self.robot_config = SimpleNamespace(
            actions_dim=n_act,
            dof_names=[f"j{i}" for i in range(n_act)],
            dof_pos_lower_limit_list=[-1.0] * n_act,
            dof_pos_upper_limit_list=[1.0] * n_act,
            init_state=SimpleNamespace(default_joint_angles={}),
            control=SimpleNamespace(action_scale=1.0, stiffness={"j": 40.0}, damping={"j": 2.0}),
            asset=SimpleNamespace(urdf_file=str(urdf_path), asset_root=None),
        )
        self._t = torch.zeros(num_envs, dtype=torch.long, device=device)

    def set_is_evaluating(self):
        pass

    def get_checkpoint_state(self):
        return {}

    def load_checkpoint_state(self, s):
        pass

    def _obs(self):
        actor_obs = torch.randn(self.num_envs, self.n_obs, device=self.device)
        return {"actor_obs": actor_obs, "critic_obs": torch.cat([actor_obs, actor_obs[:, :4] ** 2], 1)}

    def reset_all(self, random_start_init: bool = True):
        self._t.zero_()
        return self._obs()

    def step(self, action):
        self._t = self._t + 1
        dones = self._t >= self.max_episode_length
        obs = self._obs()
        self._t = torch.where(dones, torch.zeros_like(self._t), self._t)
        infos = {
            "time_outs": dones.clone(),
            "final_observations": obs,
            "episode": {},
            "episode_all": {},
            "raw_episode": {},
            "raw_episode_all": {},
            "to_log": {},
        }
        return obs, torch.randn(self.num_envs, device=self.device) + action["actions"][:, 0], dones, infos


SMALL_RUN = dict(
    num_learning_iterations=12,
    learning_starts=3,
    buffer_size=128 * N_ENVS,  # total over all envs: 128 per env
    num_steps=3,
    batch_size=4096,
    num_updates=4,
    eval_interval=6,
    logging_interval=5,
    save_interval=0,
)
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="HE-FastSAC needs CUDA")


def _make_agent(cfg: HEFastSACConfig, log_dir: Path, motion: bool = False, num_envs: int = N_ENVS) -> HEFastSACAgent:
    log_dir.mkdir(parents=True, exist_ok=True)
    urdf = log_dir / "robot.urdf"
    urdf.write_text("<robot name='fake'/>")
    env = FakeEnv(urdf, num_envs=num_envs, motion=motion)
    agent = HEFastSACAgent(env=env, config=cfg, device="cuda", log_dir=str(log_dir), multi_gpu_cfg=None)
    agent.setup()
    agent.attach_checkpoint_metadata(SimpleNamespace(to_serializable_dict=lambda: {"fake": True}))
    return agent


def _run(log_dir: Path, compile_on: bool = False, base: HEFastSACConfig | None = None, motion=False, **overrides):
    """Train briefly; learn() ends by saving and exporting model_0000012.{pt,onnx} into log_dir."""
    cfg = dataclasses.replace(base or HEFastSACConfig(), **SMALL_RUN, compile=compile_on, **overrides)
    agent = _make_agent(cfg, log_dir, motion=motion)
    agent.learn()
    assert torch.isfinite(agent.log_alpha).all(), "log_alpha went non-finite"
    return agent


def _events(log_dir: Path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(log_dir))
    events.Reload()
    return events


def _onnx_session(path: Path):
    ort = pytest.importorskip("onnxruntime")
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _onnx_metadata(path: Path) -> dict:
    onnx = pytest.importorskip("onnx")
    return {p.key: json.loads(p.value) for p in onnx.load(str(path)).metadata_props}


def _reference_actions(agent: HEFastSACAgent, obs: torch.Tensor, group: int) -> torch.Tensor:
    """The PyTorch policy of one group, on CPU: normalize, then the actor with that group's conditioning row."""
    cpu_copy = agent._actor_onnx_wrapper(group)
    normalized = cpu_copy.obs_normalizer(obs, update=False)
    group_cond = agent._cond_table[group : group + 1].cpu().expand(len(obs), -1) if agent.grouped else None
    return cpu_copy.actor(normalized, group_cond)[0]


@requires_cuda
def test_grouped_paper_grid(tmp_path):
    agent = _run(tmp_path)
    assert agent.grouped and agent.num_groups == 9 and agent.log_alpha.shape == (9,)
    assert agent.het_gamma and agent.reward_normalizer.G_r.shape == (N_ENVS, 3)
    assert agent.actor.net[0].in_features == N_OBS + 2
    metrics = agent.eval_round()
    assert "return_mean" in metrics and not any("/group_" in key for key in metrics)
    agent.config = dataclasses.replace(agent.config, eval_all_groups=True)
    metrics = agent.eval_round()
    assert "return_mean" in metrics and all(f"return_mean/group_{g}" in metrics for g in range(9))
    # evaluations are logged at the iteration they ran, the first one before any training
    events = _events(tmp_path)
    assert [e.step for e in events.Scalars("Eval/return_mean")] == [0, 6, 12]
    tags = set(events.Tags()["scalars"])
    assert {"Train/mean_reward_deploy_group", "Groups/mean_reward/group_8", "Groups/alpha_value/group_8"} <= tags
    assert not any("/group_" in tag for tag in tags if not tag.startswith("Groups/"))


class _RecordingCallback:
    def __init__(self):
        self.steps = []

    def on_pre_evaluate_policy(self):
        pass

    def on_post_evaluate_policy(self):
        pass

    def on_pre_eval_env_step(self, actor_state):
        self.steps.append((actor_state["obs"].clone(), actor_state["actions"].clone()))
        return actor_state

    def on_post_eval_env_step(self, actor_state):
        return actor_state


@requires_cuda
def test_evaluate_policy_acts_as_deploy_group(tmp_path):
    agent = _run(tmp_path)
    callback = _RecordingCallback()
    agent.eval_callbacks.append(callback)
    agent.evaluate_policy(max_eval_steps=3)
    assert len(callback.steps) == 3
    policy = agent.get_inference_policy()
    for obs, actions in callback.steps:
        assert torch.equal(actions, policy({"actor_obs": obs}))


@requires_cuda
def test_fast_sac_preset(tmp_path):
    agent = _run(tmp_path, base=fast_sac_opt.config)
    assert not agent.grouped and agent.num_groups == 1 and agent.log_alpha.shape == (1,)
    assert agent.actor.cond_dim == 0 and agent.reward_normalizer is None and not agent.noise_repeat
    assert set(agent.eval_round()) == {"return_mean", "episode_length"}
    tags = set(_events(tmp_path).Tags()["scalars"])
    assert "Train/mean_reward_deploy_group" in tags and not any(tag.startswith("Groups/") for tag in tags)


@requires_cuda
def test_compiled(tmp_path):
    _run(tmp_path / "grouped", compile_on=True)
    # single group with reward normalization and noise repeat
    agent = _run(tmp_path / "single", compile_on=True, target_entropy_ratios=[], gammas=[])
    assert not agent.grouped and agent.noise_repeat and agent.reward_normalizer.G_r.shape == (N_ENVS,)


@requires_cuda
def test_save_load_round_trip(tmp_path):
    agent = _run(tmp_path)
    ckpt = tmp_path / "model_0000012.pt"
    assert ckpt.exists()
    restored = _make_agent(agent.config, tmp_path / "restored")
    restored.load(str(ckpt))
    assert restored.global_step == agent.global_step
    for name in ("actor", "qnet", "qnet_target", "obs_normalizer", "critic_obs_normalizer", "reward_normalizer"):
        a, b = getattr(agent, name).state_dict(), getattr(restored, name).state_dict()
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), name
    assert torch.equal(agent.log_alpha, restored.log_alpha)
    obs = torch.randn(N_ENVS, N_OBS, device="cuda")
    actions = agent.get_inference_policy()({"actor_obs": obs})
    assert torch.equal(actions, restored.get_inference_policy()({"actor_obs": obs}))


@requires_cuda
def test_load_with_other_env_count(tmp_path):
    # evaluation loads a training checkpoint into fewer envs; the per-env running returns start fresh
    agent = _run(tmp_path)
    restored = _make_agent(agent.config, tmp_path / "restored", num_envs=1)
    restored.load(str(tmp_path / "model_0000012.pt"))
    assert restored.reward_normalizer.G_r.shape[0] == 1
    assert torch.equal(restored.reward_normalizer.var, agent.reward_normalizer.var)


@requires_cuda
def test_onnx_export_all_groups(tmp_path):
    agent = _run(tmp_path, export_all_groups=True)
    obs = torch.randn(1, N_OBS)  # holosoma exports a fixed batch of one
    deploy = tmp_path / "model_0000012.onnx"
    files = {None: deploy} | {g: tmp_path / f"model_0000012_g{g}.onnx" for g in range(agent.num_groups)}
    for group, path in files.items():
        out = _onnx_session(path).run(None, {"actor_obs": obs.numpy()})[0]
        expected = _reference_actions(agent, obs, agent._deploy_group if group is None else group)
        assert torch.allclose(torch.from_numpy(out), expected, atol=1e-5), path.name
    # the groups' policies differ, so each file carries its own conditioning
    assert not torch.allclose(_reference_actions(agent, obs, 0), _reference_actions(agent, obs, 8))
    meta = _onnx_metadata(deploy)
    assert meta["policy_group"] == 4 and meta["target_entropy_ratio"] == 0.0 and meta["gamma"] == 0.99
    assert meta["observation_clip"] == 100.0 and meta["observation_layout"][0]["dim"] == N_OBS
    assert meta["kp"] == [40.0] * N_ACT and meta["iteration"] == 12
    assert _onnx_metadata(files[8])["policy_group"] == 8 and _onnx_metadata(files[8])["gamma"] == 0.995


@requires_cuda
def test_onnx_export_motion(tmp_path):
    # the motion exporter traces with the actor input width, which must exclude the group conditioning
    agent = _run(tmp_path, motion=True)
    obs = torch.randn(1, N_OBS)
    outputs = _onnx_session(tmp_path / "model_0000012.onnx").run(
        None, {"obs": obs.numpy(), "time_step": torch.zeros(1, 1).numpy()}
    )
    assert torch.allclose(torch.from_numpy(outputs[0]), _reference_actions(agent, obs, agent._deploy_group), atol=1e-5)
