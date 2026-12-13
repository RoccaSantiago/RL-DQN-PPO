"""
DQN en MinAtar (por defecto Freeway).

Red y hiperparametros del paper de MinAtar (Young & Tian, 2019) y de su examples/dqn.py.

    python dqn/minatar_freeway.py --game freeway
    python dqn/minatar_freeway.py --eval runs/<carpeta>/model_final.pt --render
"""

import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from minatar import Environment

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
    p = argparse.ArgumentParser(description="DQN sobre MinAtar")
    p.add_argument("--game", default="freeway",
                   choices=["asterix", "breakout", "freeway", "seaquest", "space_invaders"])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--total-steps", type=int, default=3_000_000,
                   help="pasos (frames) totales de interaccion. El paper usa 5M.")
    p.add_argument("--buffer-size", type=int, default=100_000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--target-update-freq", type=int, default=1_000,
                   help="cada cuantos pasos se copia la red Q a la red objetivo")
    p.add_argument("--train-freq", type=int, default=1, help="un update cada N pasos")
    p.add_argument("--learning-starts", type=int, default=5_000,
                   help="pasos al azar para llenar el buffer antes de entrenar")
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--eps-end", type=float, default=0.1)
    p.add_argument("--eps-decay-steps", type=int, default=100_000)
    p.add_argument("--double-dqn", action="store_true", help="usar Double DQN para el target")
    p.add_argument("--sticky-action-prob", type=float, default=0.1,
                   help="prob. de repetir la accion anterior (estocasticidad estandar de MinAtar)")
    p.add_argument("--max-episode-steps", type=int, default=10_000,
                   help="corte de seguridad por episodio (se trata como truncamiento)")
    p.add_argument("--checkpoint-freq", type=int, default=250_000)
    p.add_argument("--log-every-episodes", type=int, default=20)
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--run-dir", default="runs")
    # Visualizacion durante el entrenamiento (hace todo MUCHO mas lento)
    p.add_argument("--no-render-train", action="store_true",
                   help="no mostrar el juego mientras entrena (mucho mas rapido)")
    p.add_argument("--render-every", type=int, default=1,
                   help="mostrar 1 de cada N episodios mientras entrena (1 = todos)")
    # Evaluacion
    p.add_argument("--eval", default=None, help="ruta a un .pt para evaluar (no entrena)")
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--eval-epsilon", type=float, default=0.0)
    p.add_argument("--render", action="store_true", help="mostrar el juego al evaluar")
    p.add_argument("--video", default=None,
                   help="guardar el primer episodio de evaluacion como GIF en esta ruta")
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
# Red Q
# ----------------------------------------------------------------------------
class QNetwork(nn.Module):
    """Arquitectura del paper de MinAtar: conv(16, 3x3) -> fc(128) -> Q(s, .)"""

    def __init__(self, in_channels, num_actions):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 16, kernel_size=3, stride=1)
        self.fc = nn.Linear(16 * 8 * 8, 128)    # 10x10 -> 8x8 tras conv 3x3 sin padding
        self.out = nn.Linear(128, num_actions)

    def forward(self, x):
        x = F.relu(self.conv(x))
        x = F.relu(self.fc(x.flatten(start_dim=1)))
        return self.out(x)


# ----------------------------------------------------------------------------
# Replay buffer (arrays de numpy preasignados: rapido y con memoria acotada)
# ----------------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, capacity, obs_shape):
        self.capacity = capacity
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, done):
        self.obs[self.pos] = obs
        self.next_obs[self.pos] = next_obs
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.dones[self.pos] = done
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device):
        idx = np.random.randint(0, self.size, size=batch_size)

        def t(x, dtype=torch.float32):
            return torch.as_tensor(x[idx], device=device, dtype=dtype)

        return (t(self.obs), t(self.actions, torch.int64), t(self.rewards),
                t(self.next_obs), t(self.dones))

    def __len__(self):
        return self.size


# ----------------------------------------------------------------------------
# Utilidades del entorno
# ----------------------------------------------------------------------------
def make_minatar(game, sticky_action_prob, seed):
    env = Environment(game, sticky_action_prob=sticky_action_prob)
    env.seed(seed)   # MinAtar fija la semilla con seed(), no en el constructor
    return env


def get_obs(env):
    # MinAtar devuelve (10, 10, canales) booleano -> (canales, 10, 10) uint8 para la conv
    return np.transpose(env.state(), (2, 0, 1)).astype(np.uint8)


def epsilon_at(step, args):
    frac = min(1.0, step / args.eps_decay_steps)
    return args.eps_start + frac * (args.eps_end - args.eps_start)


def select_action(q_net, obs, epsilon, num_actions, device):
    if random.random() < epsilon:
        return random.randrange(num_actions)
    with torch.no_grad():
        x = torch.as_tensor(obs[None], device=device, dtype=torch.float32)
        return int(q_net(x).argmax(dim=1).item())


# ----------------------------------------------------------------------------
# Entrenamiento
# ----------------------------------------------------------------------------
def train(args):
    device = get_device(args.device)
    set_seed(args.seed)

    env = make_minatar(args.game, args.sticky_action_prob, args.seed)
    num_actions = env.num_actions()
    env.reset()
    obs = get_obs(env)
    obs_shape = obs.shape

    run_name = f"dqn_{args.game}_seed{args.seed}{'_double' if args.double_dqn else ''}_{int(time.time())}"
    run_dir = os.path.join(args.run_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    print(f"Juego: {args.game} | obs {obs_shape} | acciones {num_actions} | device {device}")
    print(f"Resultados en: {run_dir}")

    q_net = QNetwork(obs_shape[0], num_actions).to(device)
    target_net = QNetwork(obs_shape[0], num_actions).to(device)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()

    # Optimizador del paper de MinAtar (RMSProp centrado)
    optimizer = torch.optim.RMSprop(q_net.parameters(), lr=args.lr, alpha=0.95,
                                    centered=True, eps=0.01)
    buffer = ReplayBuffer(args.buffer_size, obs_shape)

    ep_file = open(os.path.join(run_dir, "episodes.csv"), "w", newline="")
    ep_writer = csv.writer(ep_file)
    ep_writer.writerow(["step", "episode", "return", "length", "epsilon"])

    episode, ep_return, ep_len = 0, 0.0, 0
    recent_returns, recent_losses = [], []
    render_train = not args.no_render_train
    teclado = Teclado()
    if render_train:
        print(f"Mostrando el juego durante el entrenamiento (1 de cada {args.render_every} episodios).")
    if teclado.activo:
        print(">>> Apreta V en esta consola para mostrar/ocultar el juego "
              "(oculto entrena mucho mas rapido).")
    start = time.time()

    for step in range(1, args.total_steps + 1):
        if "v" in teclado.teclas():
            render_train = not render_train
            if render_train:
                print(">>> Vista ACTIVADA (entrena mas lento). V para ocultar.")
            else:
                try:
                    env.close_display()
                except Exception:
                    pass
                print(">>> Vista DESACTIVADA (entrenando rapido). V para mostrar.")

        epsilon = epsilon_at(step, args)
        action = select_action(q_net, obs, epsilon, num_actions, device)

        reward, terminated = env.act(action)
        if render_train and episode % args.render_every == 0:
            env.display_state(1)
        next_obs = get_obs(env)
        ep_return += reward
        ep_len += 1
        truncated = ep_len >= args.max_episode_steps

        # Solo "terminated" corta el bootstrap. El truncamiento no es un estado terminal.
        buffer.add(obs, action, reward, next_obs, float(terminated))
        obs = next_obs

        if terminated or truncated:
            episode += 1
            ep_writer.writerow([step, episode, ep_return, ep_len, round(epsilon, 4)])
            recent_returns.append(ep_return)
            if episode % args.log_every_episodes == 0:
                ep_file.flush()
                sps = step / (time.time() - start)
                avg_ret = np.mean(recent_returns[-100:])
                avg_loss = np.mean(recent_losses[-1000:]) if recent_losses else float("nan")
                print(f"step {step:>9} | ep {episode:>6} | ret {ep_return:7.2f} | "
                      f"avg100 {avg_ret:7.2f} | eps {epsilon:.3f} | loss {avg_loss:.4f} | "
                      f"{sps:6.0f} steps/s")
            env.reset()
            obs = get_obs(env)
            ep_return, ep_len = 0.0, 0

        # ---- Update de la red Q ----
        if step > args.learning_starts and step % args.train_freq == 0:
            s, a, r, s2, d = buffer.sample(args.batch_size, device)
            with torch.no_grad():   # semi-gradiente: el target no propaga gradiente
                if args.double_dqn:
                    best_a = q_net(s2).argmax(dim=1, keepdim=True)          # elige la red
                    next_q = target_net(s2).gather(1, best_a).squeeze(1)    # evalua la target
                else:
                    next_q = target_net(s2).max(dim=1).values
                y = r + args.gamma * next_q * (1.0 - d)
            q = q_net(s).gather(1, a.unsqueeze(1)).squeeze(1)
            loss = F.smooth_l1_loss(q, y)   # Huber: acota el tamano del update ("clipping")

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            recent_losses.append(loss.item())

        # ---- Sincronizar red objetivo ----
        if step % args.target_update_freq == 0:
            target_net.load_state_dict(q_net.state_dict())

        if step % args.checkpoint_freq == 0:
            save_model(q_net, args, obs_shape, num_actions,
                       os.path.join(run_dir, f"model_step{step}.pt"))

    ep_file.close()
    try:
        env.close_display()
    except Exception:
        pass
    final_path = os.path.join(run_dir, "model_final.pt")
    save_model(q_net, args, obs_shape, num_actions, final_path)
    plot_returns(os.path.join(run_dir, "episodes.csv"), os.path.join(run_dir, "returns.png"),
                 f"DQN MinAtar {args.game}")
    print(f"Listo. Modelo final: {final_path}  ({(time.time() - start) / 60:.1f} min)")


def save_model(q_net, args, obs_shape, num_actions, path):
    torch.save({"model": q_net.state_dict(), "game": args.game,
                "obs_shape": list(obs_shape), "num_actions": num_actions}, path)


def plot_returns(csv_path, png_path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps, rets = [], []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"]))
            rets.append(float(row["return"]))
    if not rets:
        return
    window = 100
    smooth = [np.mean(rets[max(0, i - window + 1):i + 1]) for i in range(len(rets))]
    plt.figure(figsize=(8, 4.5))
    plt.plot(steps, rets, alpha=0.25, label="retorno por episodio")
    plt.plot(steps, smooth, label=f"media movil ({window})")
    plt.xlabel("pasos")
    plt.ylabel("retorno")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(png_path, dpi=120)
    plt.close()


# ----------------------------------------------------------------------------
# Evaluacion de un modelo guardado
# ----------------------------------------------------------------------------
def evaluate(args):
    device = get_device(args.device)
    ckpt = torch.load(args.eval, map_location=device)
    game = ckpt["game"]
    env = make_minatar(game, args.sticky_action_prob, args.seed)
    q_net = QNetwork(ckpt["obs_shape"][0], ckpt["num_actions"]).to(device)
    q_net.load_state_dict(ckpt["model"])
    q_net.eval()

    returns, frames = [], []
    for ep in range(args.eval_episodes):
        env.reset()
        obs, done, ep_ret, ep_len = get_obs(env), False, 0.0, 0
        record = args.video is not None and ep == 0
        if record:
            frames.append(state_to_rgb(env.state()))
        while not done and ep_len < args.max_episode_steps:
            action = select_action(q_net, obs, args.eval_epsilon, ckpt["num_actions"], device)
            reward, done = env.act(action)
            obs = get_obs(env)
            ep_ret += reward
            ep_len += 1
            if args.render:
                env.display_state(50)
            if record:
                frames.append(state_to_rgb(env.state()))
        returns.append(ep_ret)
        print(f"Episodio {ep + 1}: retorno {ep_ret:.1f} ({ep_len} pasos)")
    if args.render:
        env.close_display()
    if frames:
        save_gif(frames, args.video, duration_ms=60)
        print(f"Video guardado en: {args.video}")
    print(f"Retorno medio en {game}: {np.mean(returns):.2f} +- {np.std(returns):.2f}")


def state_to_rgb(state, scale=24):
    """Convierte el estado de MinAtar (10x10xC booleano) en una imagen RGB, un color por canal."""
    import matplotlib
    n_channels = state.shape[2]
    cmap = matplotlib.colormaps["cubehelix"]
    colors = [np.array(cmap((c + 1) / (n_channels + 1))[:3]) for c in range(n_channels)]
    img = np.zeros((state.shape[0], state.shape[1], 3))
    for c in range(n_channels):
        img[state[:, :, c].astype(bool)] = colors[c]
    img = (img * 255).astype(np.uint8)
    return np.kron(img, np.ones((scale, scale, 1), dtype=np.uint8))   # agrandar cada celda


def save_gif(frames, path, duration_ms):
    from PIL import Image
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    images = [Image.fromarray(f) for f in frames]
    images[0].save(path, save_all=True, append_images=images[1:], duration=duration_ms, loop=0)


if __name__ == "__main__":
    args = parse_args()
    if args.eval:
        evaluate(args)
    else:
        train(args)
