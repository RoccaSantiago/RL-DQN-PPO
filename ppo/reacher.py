"""
PPO con accion continua en Reacher-v5 (MuJoCo). Politica gaussiana: la red da la media
y log(sigma) es un parametro aparte.

Basado en ppo_continuous_action.py de CleanRL.

    python ppo/reacher.py
    python ppo/reacher.py --eval runs/<carpeta>/model_final.pt --render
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
from torch.distributions.normal import Normal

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
    p = argparse.ArgumentParser(description="PPO continuo sobre MuJoCo Reacher")
    p.add_argument("--env-id", default="Reacher-v5")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--total-timesteps", type=int, default=1_000_000)
    p.add_argument("--num-envs", type=int, default=1, help="entornos en paralelo (A2C-style)")
    p.add_argument("--num-steps", type=int, default=2048, help="pasos por entorno en cada rollout")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--no-anneal-lr", action="store_true", help="no bajar el lr linealmente")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--num-minibatches", type=int, default=32)
    p.add_argument("--update-epochs", type=int, default=10, help="K epocas sobre cada batch")
    p.add_argument("--clip-coef", type=float, default=0.2, help="epsilon del clip del ratio")
    p.add_argument("--no-clip-vloss", action="store_true", help="no clipear la perdida del critico")
    p.add_argument("--no-norm-adv", action="store_true", help="no normalizar ventajas")
    p.add_argument("--ent-coef", type=float, default=0.0, help="bono de entropia c2")
    p.add_argument("--vf-coef", type=float, default=0.5, help="peso de la perdida del critico c1")
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=None,
                   help="cortar las epocas si la KL aproximada pasa este umbral (ej. 0.02)")
    p.add_argument("--checkpoint-freq", type=int, default=100_000)
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--run-dir", default="runs")
    # Visualizacion durante el entrenamiento (limita la velocidad a la del monitor, ~60 pasos/s)
    p.add_argument("--no-render-train", action="store_true",
                   help="no mostrar el brazo mientras entrena (mucho mas rapido)")
    # Evaluacion
    p.add_argument("--eval", default=None, help="ruta a un .pt para evaluar (no entrena)")
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--render", action="store_true", help="mostrar el brazo al evaluar")
    p.add_argument("--slow", type=float, default=3.0,
                   help="al mostrar el test: cuantas veces mas lento que el tiempo real (1 = real)")
    p.add_argument("--pause", type=float, default=1.5,
                   help="al mostrar el test: segundos de pausa al final de cada episodio")
    p.add_argument("--video", default=None,
                   help="guardar los episodios de evaluacion como GIF en esta ruta "
                        "(sin ventana: sirve en PCs remotas)")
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
# Normalizacion de observaciones (media/varianza corrida, compartida entre entornos)
# Se guarda en el checkpoint para poder evaluar con la misma normalizacion.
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
def make_env(env_id, gamma, render_mode=None):
    def thunk():
        env = gym.make(env_id, render_mode=render_mode)
        env = gym.wrappers.RecordEpisodeStatistics(env)   # registra el retorno ORIGINAL
        env = gym.wrappers.ClipAction(env)
        env = gym.wrappers.NormalizeReward(env, gamma=gamma)
        env = gym.wrappers.TransformReward(env, lambda r: float(np.clip(r, -10, 10)))
        return env
    return thunk


def open_window_without_menu(base_env):
    """Abre la ventana de MuJoCo sin los recuadros grises de ayuda (se muestran con H)."""
    try:
        viewer = base_env.mujoco_renderer._get_viewer("human")
        viewer._hide_menu = True
    except Exception:
        pass


def set_render(envs, on):
    """Prende/apaga la ventana de MuJoCo del entorno 0 mientras entrena."""
    base = envs.envs[0].unwrapped
    base.render_mode = "human" if on else None
    if on:
        open_window_without_menu(base)
    else:
        r = base.mujoco_renderer
        try:
            r.close()
        except Exception:
            pass
        r._viewers = {}   # para que al volver a prender cree una ventana nueva
        r.viewer = None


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
# Agente: actor (gaussiana) + critico, dos redes separadas
# ----------------------------------------------------------------------------
def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, act_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def get_value(self, x):
        return self.critic(x)

    def get_action_and_value(self, x, action=None):
        mean = self.actor_mean(x)
        std = self.actor_logstd.expand_as(mean).exp()
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        # log pi(a|s) de una gaussiana diagonal = suma sobre las dimensiones de la accion
        return action, dist.log_prob(action).sum(1), dist.entropy().sum(1), self.critic(x)


# ----------------------------------------------------------------------------
# Entrenamiento
# ----------------------------------------------------------------------------
def train(args):
    device = get_device(args.device)
    set_seed(args.seed)

    batch_size = args.num_envs * args.num_steps
    minibatch_size = batch_size // args.num_minibatches
    num_updates = args.total_timesteps // batch_size

    run_name = f"ppo_{args.env_id}_seed{args.seed}_{int(time.time())}"
    run_dir = os.path.join(args.run_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # SAME_STEP: al terminar un episodio, el reset ocurre en el mismo step y la
    # observacion final queda en infos["final_obs"] (la usamos para el bootstrap al truncar).
    # Si se muestra el entrenamiento, solo el entorno 0 abre ventana
    render_train = not args.no_render_train
    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, args.gamma) for _ in range(args.num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    set_render(envs, render_train)
    teclado = Teclado()
    if render_train:
        print("Mostrando el brazo durante el entrenamiento (entorno 0).")
    if teclado.activo:
        print(">>> Apreta V en esta consola para mostrar/ocultar el brazo "
              "(oculto entrena mucho mas rapido).")
    obs_dim = envs.single_observation_space.shape[0]
    act_dim = envs.single_action_space.shape[0]
    print(f"Entorno: {args.env_id} | obs {obs_dim} | acciones {act_dim} | device {device}")
    print(f"Batch {batch_size} | minibatch {minibatch_size} | updates {num_updates}")
    print(f"Resultados en: {run_dir}")

    agent = Agent(obs_dim, act_dim).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    obs_rms = RunningMeanStd(obs_dim)

    # Almacenamiento del rollout
    obs_buf = torch.zeros((args.num_steps, args.num_envs, obs_dim), device=device)
    act_buf = torch.zeros((args.num_steps, args.num_envs, act_dim), device=device)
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
                        "clipfrac", "explained_var", "std_mean", "sps"])

    raw_obs, _ = envs.reset(seed=args.seed)
    obs_rms.update(raw_obs)
    next_obs = torch.as_tensor(normalize_obs(raw_obs, obs_rms.mean, obs_rms.var), device=device)
    next_done = torch.zeros(args.num_envs, device=device)

    global_step = 0
    recent_returns = []
    warned_no_final_obs = False
    start = time.time()
    next_ckpt = args.checkpoint_freq

    for update in range(1, num_updates + 1):
        if not args.no_anneal_lr:
            optimizer.param_groups[0]["lr"] = (1.0 - (update - 1.0) / num_updates) * args.lr

        # ================= 1) Rollout con pi_old fija =================
        for t in range(args.num_steps):
            if "v" in teclado.teclas():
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

            # Truncamiento (limite de tiempo): no es un estado terminal, asi que
            # hacemos bootstrap con el valor de la observacion final: r += gamma * v(s_final)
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
        b_act = act_buf.reshape(-1, act_dim)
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
                if not args.no_clip_vloss:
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
        std_mean = agent.actor_logstd.exp().mean().item()
        up_writer.writerow([global_step, optimizer.param_groups[0]["lr"], pg_loss.item(),
                            v_loss.item(), entropy_loss.item(), approx_kl.item(),
                            np.mean(clipfracs), explained_var, std_mean, sps])
        ep_file.flush()
        up_file.flush()

        avg_ret = np.mean(recent_returns[-50:]) if recent_returns else float("nan")
        print(f"update {update:>4}/{num_updates} | step {global_step:>8} | avg50 ret {avg_ret:7.2f} | "
              f"kl {approx_kl.item():.4f} | clipfrac {np.mean(clipfracs):.3f} | "
              f"ev {explained_var:5.2f} | std {std_mean:.3f} | {sps} steps/s")

        if global_step >= next_ckpt:
            save_model(agent, obs_rms, args, obs_dim, act_dim,
                       os.path.join(run_dir, f"model_step{global_step}.pt"))
            next_ckpt += args.checkpoint_freq

    envs.close()
    ep_file.close()
    up_file.close()
    final_path = os.path.join(run_dir, "model_final.pt")
    save_model(agent, obs_rms, args, obs_dim, act_dim, final_path)
    plot_training(run_dir, f"PPO {args.env_id}")
    print(f"Listo. Modelo final: {final_path}  ({(time.time() - start) / 60:.1f} min)")


def save_model(agent, obs_rms, args, obs_dim, act_dim, path):
    torch.save({
        "model": agent.state_dict(),
        "obs_mean": torch.as_tensor(obs_rms.mean),
        "obs_var": torch.as_tensor(obs_rms.var),
        "env_id": args.env_id,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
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
        smooth = [np.mean(rets[max(0, i - 49):i + 1]) for i in range(len(rets))]
        axes[0].plot(steps, rets, alpha=0.25)
        axes[0].plot(steps, smooth)
        axes[0].set_title("retorno por episodio")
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
# Evaluacion de un modelo guardado (accion deterministica = media de la gaussiana)
# ----------------------------------------------------------------------------
def evaluate(args):
    device = get_device(args.device)
    ckpt = torch.load(args.eval, map_location=device)
    if args.video:
        if args.render:
            print("Con --video no se abre ventana: los cuadros se guardan en el GIF.")
        render_mode = "rgb_array"
    else:
        render_mode = "human" if args.render else None
    env = gym.make(ckpt["env_id"], render_mode=render_mode)
    if render_mode == "human":
        open_window_without_menu(env.unwrapped)
    frames = []
    agent = Agent(ckpt["obs_dim"], ckpt["act_dim"]).to(device)
    agent.load_state_dict(ckpt["model"])
    agent.eval()
    mean, var = ckpt["obs_mean"].cpu().numpy(), ckpt["obs_var"].cpu().numpy()
    low, high = env.action_space.low, env.action_space.high

    showing = render_mode == "human"
    step_delay = env.unwrapped.dt * args.slow   # dt de Reacher = 0.02 s por paso

    def hold(seconds):
        # mantener la ventana dibujada (y sin "no responde") durante una pausa
        end = time.time() + seconds
        while time.time() < end:
            env.render()
            time.sleep(1 / 60)

    returns = []
    for ep in range(args.eval_episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        done, ep_ret, ep_len = False, 0.0, 0
        if args.video:
            frames.append(env.render())
        if showing:
            hold(0.5)   # ver donde quedo la bolita antes de arrancar
        while not done:
            t0 = time.time()
            x = torch.as_tensor(normalize_obs(obs, mean, var)[None], device=device)
            with torch.no_grad():
                action = agent.actor_mean(x).cpu().numpy()[0]
            obs, reward, terminated, truncated, _ = env.step(np.clip(action, low, high))
            ep_ret += reward
            ep_len += 1
            done = terminated or truncated
            if args.video:
                frames.append(env.render())
            if showing:
                time.sleep(max(0.0, step_delay - (time.time() - t0)))
        returns.append(ep_ret)
        print(f"Episodio {ep + 1}: retorno {ep_ret:.2f} ({ep_len} pasos)")
        if showing:
            hold(args.pause)
    env.close()
    if frames:
        from PIL import Image
        os.makedirs(os.path.dirname(os.path.abspath(args.video)), exist_ok=True)
        images = [Image.fromarray(f) for f in frames]
        images[0].save(args.video, save_all=True, append_images=images[1:], duration=40, loop=0)
        print(f"Video guardado en: {args.video}")
    print(f"Retorno medio en {ckpt['env_id']}: {np.mean(returns):.2f} +- {np.std(returns):.2f}")


if __name__ == "__main__":
    args = parse_args()
    if args.eval:
        evaluate(args)
    else:
        train(args)
