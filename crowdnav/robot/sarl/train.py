"""Deep V-learning for SARL (port of the original crowd_nav/train.py, invoked via
crowdnav/train.py):

1. imitation learning: run ORCA demonstration episodes, regress the value network on
   the cumulative discounted rewards;
2. reinforcement learning: epsilon-greedy exploration with one-step lookahead, value
   iteration against a periodically updated target network.

Example:
  python -m crowdnav.train robot=sarl train=sarl sim.human_num=5
"""

import logging
import multiprocessing
import os

import torch
import wandb
from omegaconf import OmegaConf

from crowdnav.factory import make_env, make_robot_policy
from crowdnav.robot.orca import OrcaRobotPolicy
from crowdnav.robot.sarl.explorer import Explorer
from crowdnav.robot.sarl.memory import ReplayMemory
from crowdnav.robot.sarl.trainer import Trainer

log = logging.getLogger(__name__)


def _make_il_policy(cfg):
    # an invisible robot needs extra clearance in the demonstrations
    safety_space = 0 if cfg.robot.body.visible else cfg.train.il_safety_space
    return OrcaRobotPolicy(
        time_step=cfg.sim.time_step,
        safety_space=safety_space,
        max_speed=cfg.robot.body.v_pref,
    )


def _collect_il_worker(cfg, rank, num_workers, episodes):
    """Collect ORCA demonstration episodes in a subprocess; returns (state, value)
    pairs as numpy/float. Seeding mirrors make_vec_envs (this_seed = seed + rank,
    nenv = num_workers), so the union over all workers runs exactly the same episode
    cases as a sequential run — only the order in memory differs, which is irrelevant
    because the IL data loader shuffles."""
    torch.set_num_threads(1)
    cfg.device = "cpu"  # cfg arrives pickled, so this is a worker-local copy
    env = make_env(cfg)
    env.phase = "train"
    env.this_seed = cfg.seed + rank
    env.nenv = num_workers
    policy = make_robot_policy(cfg, env)  # only transform() is used; the net stays untrained
    memory = ReplayMemory(cfg.train.capacity)
    explorer = Explorer(env, policy, torch.device("cpu"), memory, gamma=policy.gamma)
    explorer.run_k_episodes(episodes, "train", policy=_make_il_policy(cfg),
                            update_memory=True, imitation_learning=True)
    return [(state.numpy(), value.item()) for state, value in memory.memory]


def _collect_il_demonstrations(cfg, explorer, memory, device):
    """Fill the replay memory with ORCA demonstrations, in parallel unless
    train.il_workers=1 (which keeps the original in-process behavior)."""
    tcfg = cfg.train
    num_workers = min(tcfg.il_workers or os.cpu_count(), tcfg.il_episodes)
    if num_workers <= 1:
        explorer.run_k_episodes(tcfg.il_episodes, "train", policy=_make_il_policy(cfg),
                                update_memory=True, imitation_learning=True)
        return

    log.info(f"collecting {tcfg.il_episodes} demonstration episodes "
             f"with {num_workers} workers")
    shares = [(rank, tcfg.il_episodes // num_workers + (rank < tcfg.il_episodes % num_workers))
              for rank in range(num_workers)]
    # spawn, not fork: the parent may already hold CUDA state
    with multiprocessing.get_context("spawn").Pool(num_workers) as pool:
        results = pool.starmap(_collect_il_worker,
                               [(cfg, rank, num_workers, n) for rank, n in shares if n > 0])
    for pairs in results:
        for state, value in pairs:
            memory.push((torch.from_numpy(state).to(device), torch.Tensor([value]).to(device)))


def train(cfg, out_dir):
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)
    tcfg = cfg.train

    env = make_env(cfg)
    env.phase = "train"
    env.this_seed = cfg.seed
    policy = make_robot_policy(cfg, env)
    model = policy.model

    # with wandb.mode=disabled this returns a no-op run, so logging below is unconditional
    run = wandb.init(
        mode=cfg.wandb.mode,
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        group=cfg.wandb.group,
        name=os.path.basename(out_dir),
        dir=out_dir,
        config=OmegaConf.to_container(cfg, resolve=True),
    )
    # IL progresses in epochs, RL in episodes — give each its own x-axis
    run.define_metric("il/epoch")
    run.define_metric("il/*", step_metric="il/epoch")
    run.define_metric("episode")
    run.define_metric("train/*", step_metric="episode")
    run.define_metric("val/*", step_metric="episode")

    il_weight_file = os.path.join(out_dir, "il_model.pth")
    rl_weight_file = os.path.join(out_dir, "rl_model.pth")

    memory = ReplayMemory(tcfg.capacity)
    trainer = Trainer(model, memory, device, tcfg.batch_size, max_grad_norm=tcfg.max_grad_norm)
    explorer = Explorer(env, policy, device, memory, gamma=policy.gamma)

    # ------------------------------------------------------------------
    # imitation learning (skipped when resuming from an RL checkpoint)
    # ------------------------------------------------------------------
    if tcfg.resume:
        model.load_state_dict(torch.load(tcfg.resume, map_location=device, weights_only=True))
        log.info(f"resumed RL-trained weights from {tcfg.resume}")
    else:
        trainer.set_learning_rate(tcfg.il_learning_rate)
        _collect_il_demonstrations(cfg, explorer, memory, device)
        trainer.optimize_epoch(
            tcfg.il_epochs,
            on_epoch=lambda epoch, loss: run.log({"il/epoch": epoch, "il/loss": loss}))
        torch.save(model.state_dict(), il_weight_file)
        log.info(f"finished imitation learning ({len(memory)}/{memory.capacity} experiences); "
                 f"weights saved to {il_weight_file}")
    explorer.update_target_model(model)

    # ------------------------------------------------------------------
    # reinforcement learning
    # ------------------------------------------------------------------
    trainer.set_learning_rate(tcfg.rl_learning_rate)
    if tcfg.resume:
        # fill the memory pool with some experience from the resumed policy
        policy.set_epsilon(tcfg.epsilon_end)
        explorer.run_k_episodes(100, "train", update_memory=True, episode=0)
        log.info(f"experience set size: {len(memory)}/{memory.capacity}")

    for episode in range(tcfg.train_episodes):
        if tcfg.resume:
            epsilon = tcfg.epsilon_end
        elif episode < tcfg.epsilon_decay:
            epsilon = tcfg.epsilon_start + (tcfg.epsilon_end - tcfg.epsilon_start) \
                / tcfg.epsilon_decay * episode
        else:
            epsilon = tcfg.epsilon_end
        policy.set_epsilon(epsilon)

        if episode % tcfg.evaluation_interval == 0:
            val_stats = explorer.run_k_episodes(tcfg.val_episodes, "val", episode=episode)
            run.log({"episode": episode,
                     **{f"val/{key}": value for key, value in val_stats.items()}})

        # sample episodes into memory and optimize over the generated memory
        train_stats = explorer.run_k_episodes(tcfg.sample_episodes, "train",
                                              update_memory=True, episode=episode)
        loss = trainer.optimize_batch(tcfg.train_batches)
        run.log({"episode": episode, "train/epsilon": epsilon, "train/value_loss": loss,
                 **{f"train/{key}": value for key, value in train_stats.items()}})
        if episode % 100 == 0:
            log.info(f"episode {episode}: epsilon {epsilon:.3f}, value loss {loss:.2E}")

        if (episode + 1) % tcfg.target_update_interval == 0:
            explorer.update_target_model(model)
        if (episode + 1) % tcfg.checkpoint_interval == 0:
            torch.save(model.state_dict(), rl_weight_file)

    torch.save(model.state_dict(), rl_weight_file)
    log.info(f"finished training; weights saved to {rl_weight_file}")

    test_stats = explorer.run_k_episodes(tcfg.test_episodes, "test", episode=tcfg.train_episodes)
    for key, value in test_stats.items():
        run.summary[f"test/{key}"] = value
    run.finish()
