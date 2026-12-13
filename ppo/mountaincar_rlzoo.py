"""
PPO en MountainCar-v0 con los hiperparametros de rl-baselines3-zoo (la consigna avisa que
con los de por defecto no funciona): 16 entornos x 16 pasos, 4 epocas, lambda 0.98,
observaciones y recompensas normalizadas.

    python ppo/mountaincar_rlzoo.py
    python ppo/mountaincar_rlzoo.py --eval runs/<carpeta>/model_final.pt --render
"""

import argparse
import csv
import json
import os
import random
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

import sys


class Teclado:
    """Lee teclas de la consola sin frenar el entrenamiento (V muestra/oculta la ventana)."""

    def __init__(self):
        self.activo = sys.stdin is not None and sys.stdin.isatty()
        self._windows = sys.platform.startswith("win")
        if self._windows:
            import msvcrt
            self._msvcrt = msvcrt

    def teclas(self):
        if not self.activo:
            return ""
        out = ""
        try:
            if self._windows:
                while self._msvcrt.kbhit():
                    out += self._msvcrt.getwch().lower()
            else:
                import select
                while select.select([sys.stdin], [], [], 0)[0]:
                    linea = sys.stdin.readline()
                    if not linea:
                        break
                    out += linea.strip().lower()
        except Exception:
            self.activo = False
        return out


# ----------------------------------------------------------------------------
# Argumentos
# ----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="PPO discreto sobre MountainCar-v0")
    p.add_argument("--env-id", default="MountainCar-v0")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--total-timesteps", type=int, default=1_000_000)
    p.add_argument("--num-envs", type=int, default=16, help="entornos en paralelo")
    p.add_argument("--num-steps", type=int, default=16, help="pasos por entorno en cada rollout")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--anneal-lr", action="store_true", help="bajar el lr linealmente hasta 0")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.98)
    p.add_argument("--minibatch-size", type=int, default=64)
    p.add_argument("--update-epochs", type=int, default=4, help="K epocas sobre cada batch")
    p.add_argument("--clip-coef", type=float, default=0.2, help="epsilon del clip del ratio")
    p.add_argument("--clip-vloss", action="store_true", help="clipear tambien la perdida del critico")
    p.add_argument("--no-norm-adv", action="store_true", help="no normalizar ventajas")
    p.add_argument("--ent-coef", type=float, default=0.0, help="bono de entropia c2")
    p.add_argument("--vf-coef", type=float, default=0.5, help="peso de la perdida del critico c1")
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=None,
                   help="cortar las epocas si la KL aproximada pasa este umbral (ej. 0.02)")
    p.add_argument("--checkpoint-freq", type=int, default=100_000)
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--run-dir", default="runs")
    # Visualizacion durante el entrenamiento
    p.add_argument("--no-render-train", action="store_true",
                   help="no mostrar el auto mientras entrena (mucho mas rapido)")
    # Evaluacion
    p.add_argument("--eval", default=None, help="ruta a un .pt para evaluar (no entrena)")
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--render", action="store_true", help="mostrar el auto al evaluar")
    p.add_argument("--video", default=None, help="guardar los episodios de evaluacion como GIF")
    return p.parse_args()


def get_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------
# Normalizacion de observaciones (media/varianza corrida, compartida entre entornos).
# Se guarda en el checkpoint para evaluar con la misma normalizacion.
# ----------------------------------------------------------------------------
class RunningMeanStd:
    def __init__(self, shape, epsilon=1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x):
        batch_mean, batch_var, batch_count = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        self.mean = self.mean + delta * batch_count / tot
        m2 = self.var * self.count + batch_var * batch_count + delta ** 2 * self.count * batch_count / tot
        self.var = m2 / tot
        self.count = tot


def normalize_obs(obs, mean, var, clip=10.0):
    return np.clip((obs - mean) / np.sqrt(var + 1e-8), -clip, clip).astype(np.float32)


# ----------------------------------------------------------------------------
# Entornos
# ----------------------------------------------------------------------------
def make_env(env_id, gamma):
    def thunk():
        env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)   # registra el retorno ORIGINAL
        env = gym.wrappers.NormalizeReward(env, gamma=gamma)
        env = gym.wrappers.TransformReward(env, lambda r: float(np.clip(r, -10, 10)))
        return env
    return thunk


def set_render(envs, on):
    """Prende/apaga la ventana del entorno 0 mientras entrena."""
    base = envs.envs[0].unwrapped
    base.render_mode = "human" if on else None
    if not on and getattr(base, "screen", None) is not None:
        try:
            base.close()
        except Exception:
            pass
        base.screen = None   # para que al volver a prender abra una ventana nueva
        base.clock = None


def episode_returns_from_infos(infos):
    """Extrae los retornos de episodios terminados, para distintas versiones de gymnasium."""
    out = []
    sources = [infos]
    fi = infos.get("final_info")
    if isinstance(fi, dict):
        sources.append(fi)
    elif isinstance(fi, (list, np.ndarray)):
        sources.extend(x for x in fi if isinstance(x, dict))
    for src in sources:
        ep = src.get("episode")
        if ep is None:
            continue
        r, l = np.atleast_1d(ep["r"]), np.atleast_1d(ep["l"])
        mask = np.atleast_1d(src.get("_episode", np.ones(len(r), dtype=bool)))
        out.extend((float(ri), int(li)) for ri, li, m in zip(r, l, mask) if m)
    return out


# ----------------------------------------------------------------------------
# Agente: actor (categorico) + critico, dos redes separadas
# ----------------------------------------------------------------------------
def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(self, obs_dim, n_actions):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, n_actions), std=0.01),
        )

    def get_value(self, x):
        return self.critic(x)

    def get_action_and_value(self, x, action=None):
        dist = Categorical(logits=self.actor(x))
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(x)


# ----------------------------------------------------------------------------
# Entrenamiento
# ----------------------------------------------------------------------------
def train(args):
    device = get_device(args.device)
    set_seed(args.seed)

    batch_size = args.num_envs * args.num_steps
    minibatch_size = min(args.minibatch_size, batch_size)
    num_updates = args.total_timesteps // batch_size

    run_name = f"ppo_{args.env_id}_seed{args.seed}_{int(time.time())}"
    run_dir = os.path.join(args.run_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # SAME_STEP: al terminar un episodio, el reset ocurre en el mismo step y la
    # observacion final queda en infos["final_obs"] (la usamos para el bootstrap al truncar).
    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, args.gamma) for _ in range(args.num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    render_train = not args.no_render_train
    try:
        import pygame  # noqa: F401  (MountainCar dibuja la ventana con pygame)
        can_render = True
    except ImportError:
        can_render = False
        if render_train:
            print("Aviso: falta pygame, entreno sin ventana. Instalalo con: "
                  "pip install \"gymnasium[classic-control]\"")
        render_train = False
    set_render(envs, render_train)
    teclado = Teclado()
    if render_train:
        print("Mostrando el auto durante el entrenamiento (entorno 0).")
    if teclado.activo:
        print(">>> Apreta V en esta consola para mostrar/ocultar el auto "
              "(oculto entrena mucho mas rapido).")

    obs_dim = envs.single_observation_space.shape[0]
    n_actions = envs.single_action_space.n
    print(f"Entorno: {args.env_id} | obs {obs_dim} | acciones {n_actions} | device {device}")
    print(f"Batch {batch_size} ({args.num_envs} entornos x {args.num_steps} pasos) | "
          f"minibatch {minibatch_size} | updates {num_updates}")
    print(f"Resultados en: {run_dir}")

    agent = Agent(obs_dim, n_actions).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    obs_rms = RunningMeanStd(obs_dim)

    # Almacenamiento del rollout
    obs_buf = torch.zeros((args.num_steps, args.num_envs, obs_dim), device=device)
    act_buf = torch.zeros((args.num_steps, args.num_envs), dtype=torch.long, device=device)
    logp_buf = torch.zeros((args.num_steps, args.num_envs), device=device)
    rew_buf = torch.zeros((args.num_steps, args.num_envs), device=device)
    done_buf = torch.zeros((args.num_steps, args.num_envs), device=device)
    val_buf = torch.zeros((args.num_steps, args.num_envs), device=device)

    ep_file = open(os.path.join(run_dir, "episodes.csv"), "w", newline="")
    ep_writer = csv.writer(ep_file)
    ep_writer.writerow(["step", "return", "length"])
    up_file = open(os.path.join(run_dir, "updates.csv"), "w", newline="")
    up_writer = csv.writer(up_file)
    up_writer.writerow(["step", "lr", "pg_loss", "v_loss", "entropy", "approx_kl",
                        "clipfrac", "explained_var", "sps"])

    raw_obs, _ = envs.reset(seed=args.seed)
    obs_rms.update(raw_obs)
    next_obs = torch.as_tensor(normalize_obs(raw_obs, obs_rms.mean, obs_rms.var), device=device)
    next_done = torch.zeros(args.num_envs, device=device)

    global_step = 0
    recent_returns = []
    warned_no_final_obs = False
    start = time.time()
    next_ckpt = args.checkpoint_freq
    last_print = 0.0

    for update in range(1, num_updates + 1):
        if args.anneal_lr:
            optimizer.param_groups[0]["lr"] = (1.0 - (update - 1.0) / num_updates) * args.lr

        # ================= 1) Rollout con pi_old fija =================
        for t in range(args.num_steps):
            if "v" in teclado.teclas() and can_render:
                render_train = not render_train
                set_render(envs, render_train)
                print(">>> Vista ACTIVADA (entrena mas lento). V para ocultar." if render_train
                      else ">>> Vista DESACTIVADA (entrenando rapido). V para mostrar.")
            global_step += args.num_envs
            obs_buf[t] = next_obs
            done_buf[t] = next_done

            with torch.no_grad():
                action, logp, _, value = agent.get_action_and_value(next_obs)
            act_buf[t] = action
            logp_buf[t] = logp
            val_buf[t] = value.flatten()

            raw_obs, reward, terminated, truncated, infos = envs.step(action.cpu().numpy())
            reward = np.asarray(reward, dtype=np.float32).copy()

            # Truncamiento (MountainCar corta a los 200 pasos): no es un estado terminal,
            # asi que hacemos bootstrap con el valor de la observacion final: r += gamma * v(s_final)
            trunc_only = np.logical_and(truncated, np.logical_not(terminated))
            if trunc_only.any():
                final_obs = infos.get("final_obs")
                if final_obs is not None:
                    for i in np.where(trunc_only)[0]:
                        fo = normalize_obs(np.asarray(final_obs[i], dtype=np.float64),
                                           obs_rms.mean, obs_rms.var)
                        with torch.no_grad():
                            v = agent.get_value(torch.as_tensor(fo[None], device=device)).item()
                        reward[i] += args.gamma * v
                elif not warned_no_final_obs:
                    print("Aviso: no hay infos['final_obs']; el truncamiento se trata como terminal.")
                    warned_no_final_obs = True

            done = np.logical_or(terminated, truncated)   # corta la traza de GAE
            rew_buf[t] = torch.as_tensor(reward, device=device)
            next_done = torch.as_tensor(done, dtype=torch.float32, device=device)

            obs_rms.update(raw_obs)
            next_obs = torch.as_tensor(normalize_obs(raw_obs, obs_rms.mean, obs_rms.var),
                                       device=device)

            for ret, length in episode_returns_from_infos(infos):
                ep_writer.writerow([global_step, ret, length])
                recent_returns.append(ret)

        # ================= 2) Ventaja con GAE (hacia atras) =================
        with torch.no_grad():
            next_value = agent.get_value(next_obs).flatten()
            advantages = torch.zeros_like(rew_buf)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - done_buf[t + 1]
                    nextvalues = val_buf[t + 1]
                delta = rew_buf[t] + args.gamma * nextvalues * nextnonterminal - val_buf[t]
                advantages[t] = lastgaelam = (
                    delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam)
            returns = advantages + val_buf   # target del critico: y_t = A_t + v(s_t)

        # Aplanar el batch
        b_obs = obs_buf.reshape(-1, obs_dim)
        b_act = act_buf.reshape(-1)
        b_logp = logp_buf.reshape(-1)
        b_adv = advantages.reshape(-1)
        b_ret = returns.reshape(-1)
        b_val = val_buf.reshape(-1)

        # ================= 3) K epocas sobre el mismo batch =================
        b_inds = np.arange(batch_size)
        clipfracs, approx_kl = [], torch.tensor(0.0)
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start_i in range(0, batch_size, minibatch_size):
                mb = b_inds[start_i:start_i + minibatch_size]

                _, newlogp, entropy, newvalue = agent.get_action_and_value(b_obs[mb], b_act[mb])
                logratio = newlogp - b_logp[mb]
                ratio = logratio.exp()   # rho_t = exp(log pi_theta - log pi_old)

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())

                mb_adv = b_adv[mb]
                if not args.no_norm_adv:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                # Perdida de politica: -min(rho*A, clip(rho)*A)  (cota pesimista)
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Perdida del critico
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_unclipped = (newvalue - b_ret[mb]) ** 2
                    v_clipped = b_val[mb] + torch.clamp(newvalue - b_val[mb],
                                                        -args.clip_coef, args.clip_coef)
                    v_loss = 0.5 * torch.max(v_unclipped, (v_clipped - b_ret[mb]) ** 2).mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_ret[mb]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + args.vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break   # la politica se alejo demasiado de pi_old: cortamos las epocas

        # ================= 4) Logging =================
        y_pred, y_true = b_val.cpu().numpy(), b_ret.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
        sps = int(global_step / (time.time() - start))
        up_writer.writerow([global_step, optimizer.param_groups[0]["lr"], pg_loss.item(),
                            v_loss.item(), entropy_loss.item(), approx_kl.item(),
                            np.mean(clipfracs), explained_var, sps])

        # Con batches chicos hay muchos updates: imprimimos como mucho cada 2 segundos
        if time.time() - last_print > 2 or update == num_updates:
            last_print = time.time()
            ep_file.flush()
            up_file.flush()
            avg_ret = np.mean(recent_returns[-50:]) if recent_returns else float("nan")
            print(f"update {update:>5}/{num_updates} | step {global_step:>8} | avg50 ret {avg_ret:7.1f} | "
                  f"kl {approx_kl.item():.4f} | clipfrac {np.mean(clipfracs):.3f} | "
                  f"ev {explained_var:5.2f} | ent {entropy_loss.item():.3f} | {sps} steps/s")

        if global_step >= next_ckpt:
            save_model(agent, obs_rms, args, obs_dim, n_actions,
                       os.path.join(run_dir, f"model_step{global_step}.pt"))
            next_ckpt += args.checkpoint_freq

    envs.close()
    ep_file.close()
    up_file.close()
    final_path = os.path.join(run_dir, "model_final.pt")
    save_model(agent, obs_rms, args, obs_dim, n_actions, final_path)
    plot_training(run_dir, f"PPO {args.env_id}")
    print(f"Listo. Modelo final: {final_path}  ({(time.time() - start) / 60:.1f} min)")


def save_model(agent, obs_rms, args, obs_dim, n_actions, path):
    torch.save({
        "model": agent.state_dict(),
        "obs_mean": torch.as_tensor(obs_rms.mean),
        "obs_var": torch.as_tensor(obs_rms.var),
        "env_id": args.env_id,
        "obs_dim": obs_dim,
        "n_actions": n_actions,
    }, path)


def plot_training(run_dir, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def read(name):
        with open(os.path.join(run_dir, name)) as f:
            return list(csv.DictReader(f))

    eps, ups = read("episodes.csv"), read("updates.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    if eps:
        steps = [int(r["step"]) for r in eps]
        rets = [float(r["return"]) for r in eps]
        smooth = [np.mean(rets[max(0, i - 99):i + 1]) for i in range(len(rets))]
        axes[0].plot(steps, rets, alpha=0.25)
        axes[0].plot(steps, smooth)
        axes[0].set_title("retorno por episodio (-200 = no llego)")
        axes[0].set_xlabel("pasos")
    if ups:
        steps = [int(r["step"]) for r in ups]
        axes[1].plot(steps, [float(r["approx_kl"]) for r in ups], label="KL aprox.")
        axes[1].plot(steps, [float(r["clipfrac"]) for r in ups], label="clipfrac")
        axes[1].set_title("KL y fraccion recortada")
        axes[1].legend()
        axes[1].set_xlabel("pasos")
        axes[2].plot(steps, [float(r["explained_var"]) for r in ups])
        axes[2].set_title("varianza explicada del critico")
        axes[2].set_xlabel("pasos")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "training.png"), dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Evaluacion de un modelo guardado (accion greedy = argmax de los logits)
# ----------------------------------------------------------------------------
def evaluate(args):
    device = get_device(args.device)
    ckpt = torch.load(args.eval, map_location=device)
    render_mode = "rgb_array" if args.video else ("human" if args.render else None)
    env = gym.make(ckpt["env_id"], render_mode=render_mode)
    agent = Agent(ckpt["obs_dim"], ckpt["n_actions"]).to(device)
    agent.load_state_dict(ckpt["model"])
    agent.eval()
    mean, var = ckpt["obs_mean"].cpu().numpy(), ckpt["obs_var"].cpu().numpy()

    returns, frames = [], []
    for ep in range(args.eval_episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        done, ep_ret, ep_len = False, 0.0, 0
        if args.video:
            frames.append(env.render())
        while not done:
            x = torch.as_tensor(normalize_obs(obs, mean, var)[None], device=device)
            with torch.no_grad():
                action = int(agent.actor(x).argmax(dim=1).item())
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_ret += reward
            ep_len += 1
            done = terminated or truncated
            if args.video:
                frames.append(env.render())
        returns.append(ep_ret)
        llego = "llego a la bandera" if terminated else "NO llego"
        print(f"Episodio {ep + 1}: retorno {ep_ret:.0f} ({ep_len} pasos, {llego})")
    env.close()
    if frames:
        from PIL import Image
        os.makedirs(os.path.dirname(os.path.abspath(args.video)), exist_ok=True)
        images = [Image.fromarray(f) for f in frames]
        images[0].save(args.video, save_all=True, append_images=images[1:], duration=33, loop=0)
        print(f"Video guardado en: {args.video}")
    print(f"Retorno medio en {ckpt['env_id']}: {np.mean(returns):.1f} +- {np.std(returns):.1f}")


if __name__ == "__main__":
    args = parse_args()
    if args.eval:
        evaluate(args)
    else:
        train(args)
