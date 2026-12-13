# python -m tensorboard.main --logdir runs
# python main.py --env-id MountainCar-v0 --save-model

# Importación de librerías
import random
import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from torch.utils.tensorboard import SummaryWriter

from stable_baselines3.common.buffers import ReplayBuffer

# Hiperparámetros del algoritmo
@dataclass
class Args:
    exp_name: str = "MountainCar-v0"
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    save_model: bool = False
    """whether to save model into the `runs/{run_name}` folder"""
    upload_model: bool = False
    """whether to upload the saved model to huggingface"""
    hf_entity: str = ""
    """the user or org name of the model repository from the Hugging Face Hub"""

    # Entorno que debe resolver el agente
    env_id: str = "MountainCar-v0"
    """the id of the environment"""

    # Cantidad de interacciones entre el agente y el entorno
    total_timesteps: int = 500000
    """total timesteps of the experiments"""

    # Tasa de aprendizaje del optimizador
    learning_rate: float = 4e-3
    """the learning rate of the optimizer"""
    num_envs: int = 1
    """the number of parallel game environments"""

    # Capacidad máxima del Replay Buffer
    # Cuando se llena, reemplaza las experiencias más antiguas
    buffer_size: int = 10000
    """the replay memory buffer size"""

    # Factor de descuento gamma
    # Determina la importancia de las recompensas futuras
    gamma: float = 0.98
    """the discount factor gamma"""

    # Factor de actualización de la Target Network
    # tau = 1 implica copiar completamente los pesos
    tau: float = 1.0
    """the target network update rate"""

    # Frecuencia de actualización de la Target Network
    # Se sincroniza cada 600 pasos después de arrancar la fase de aprendizaje
    target_network_frequency: int = 600
    """the timesteps it takes to update the target network"""

    # Cantidad de experiencias seleccionadas aleatoriamente
    # del Replay Buffer en cada actualización de entrenamiento
    batch_size: int = 128
    """the batch size of sample from the reply memory"""

    # Probabilidad inicial de seleccionar una acción aleatoria (epsilon = 1 significa exploración completamente aleatoria)
    start_e: float = 1
    """the starting epsilon for exploration"""

    # Probabilidad mínima de exploración.
    # Aunque avance el entrenamiento, el agente continúa seleccionando acciones aleatorias con probabilidad 0.05.
    end_e: float = 0.05
    """the ending epsilon for exploration"""

    # Fracción del entrenamiento durante la cual epsilon
    # disminuye linealmente desde start_e hasta end_e
    exploration_fraction: float = 0.2
    """the fraction of `total-timesteps` it takes from start-e to go end-e"""

    # Cantidad de pasos que deben transcurrir antes
    # de comenzar a entrenar la Q-Network
    learning_starts: int = 1000
    """timestep to start learning"""

    # Frecuencia de entrenamiento de la Q-Network.
    # train_frequency = 16 significa una actualización
    # de entrenamiento cada 16 pasos, una vez superado
    # el período inicial definido por learning_starts
    train_frequency: int = 16
    """the frequency of training"""

# Creación y configuración del entorno
def make_env(env_id, seed, idx, capture_video, run_name):
    def thunk():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed)

        return env

    return thunk


# Arquitectura de la Q-Network
class QNetwork(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.network = nn.Sequential(
            # Capa de entrada
            # MountainCar tiene 2 observaciones:
            # posición y velocidad.
            #
            # Esta capa recibe esos 2 valores y produce
            # un vector de 120 características.
            nn.Linear(np.array(env.single_observation_space.shape).prod(), 120),
            nn.ReLU(),
            # Segunda Capa
            # Recibe 120 valores y produce 84
            nn.Linear(120, 84),
            nn.ReLU(),
            # Capa de salida
            # Recibe 84 valores y devuelve 3 valores Q
            nn.Linear(84, env.single_action_space.n),
        )

    def forward(self, x):
        return self.network(x)

# Esta función calcula la probabilidad de exploración correspondiente al paso actual del entrenamiento
def linear_schedule(start_e: float, end_e: float, duration: int, t: int):
    # Calculamos cuánto debe disminuir epsilon por paso
    slope = (end_e - start_e) / duration
    # Calculamos el epsilon correspondiente al paso actual
    # max() evita que epsilon disminuya por debajo de end_e
    return max(slope * t + start_e, end_e)


if __name__ == "__main__":
    args = tyro.cli(Args)
    assert args.num_envs == 1, "vectorized envs are not supported at the moment"
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # env setup
    envs = gym.vector.SyncVectorEnv(
    [make_env(args.env_id, args.seed + i, i, args.capture_video, run_name)
     for i in range(args.num_envs)],
    autoreset_mode=gym.vector.AutoresetMode.SAME_STEP
)
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"

    # Creamos la Q-Network (red principal)
    q_network = QNetwork(envs).to(device)
    # Creamos el optimizador Adam.
    optimizer = optim.Adam(q_network.parameters(), lr=args.learning_rate)
    # Creamos una segunda red: Target Network.
    target_network = QNetwork(envs).to(device)
    # Copiamos los parámetros iniciales de la Q-Network a la Target Network
    target_network.load_state_dict(q_network.state_dict())

    # Inalización del replay buffer
    rb = ReplayBuffer(
        args.buffer_size,
        envs.single_observation_space,
        envs.single_action_space,
        device,
        handle_timeout_termination=False,
    )
    start_time = time.time()

    # Ciclo principal del algoritmo
    obs, _ = envs.reset(seed=args.seed)
    for global_step in range(args.total_timesteps):
        # Selección de acciones con Epsilon-greedy
        epsilon = linear_schedule(args.start_e, args.end_e, args.exploration_fraction * args.total_timesteps, global_step)
        # Generamos un número aleatorio entre 0 y 1.
        # Si es menor que epsilon, exploramos. En caso contrario, utilizamos la Q-Network.
        if random.random() < epsilon:
            # EXPLORACIÓN
            # Seleccionamos una acción aleatoria.
            actions = np.array([envs.single_action_space.sample() for _ in range(envs.num_envs)])
        else:
            # EXPLOTACIÓN
            # Ingresamos el estado actual a la Q-Network.
            #
            # La red recibe: [posición, velocidad]
            # Y devuelve: [Q(izquierda), Q(sin empuje), Q(derecha)]
            q_values = q_network(torch.Tensor(obs).to(device))
            actions = torch.argmax(q_values, dim=1).cpu().numpy()

        # Ejecutamos la acción seleccionada.
        # MountainCar calcula cómo cambian la posición y la velocidad del auto.
        next_obs, rewards, terminations, truncations, infos = envs.step(actions)

        # Cuando termina un episodio, Gymnasium puede devolver información estadística dentro de final_info.
        if "final_info" in infos:
            final_info = infos["final_info"]

            if isinstance(final_info, dict) and "episode" in final_info:
                episode = final_info["episode"]

                episodic_return = float(np.asarray(episode["r"]).item())
                episodic_length = int(np.asarray(episode["l"]).item())

                print(
                    f"global_step={global_step}, "
                    f"episodic_return={episodic_return}"
                )

                writer.add_scalar(
                    "charts/episodic_return",
                    episodic_return,
                    global_step
                )

                writer.add_scalar(
                    "charts/episodic_length",
                    episodic_length,
                    global_step
                )

        # Copiamos la observación devuelta por el entorno
        real_next_obs = next_obs.copy()

        for idx, trunc in enumerate(truncations):
            if trunc:
                real_next_obs[idx] = infos["final_obs"][idx]

        # Guardamos la experiencia en el Replay Buffer.
        rb.add(
            obs,
            real_next_obs,
            actions,
            rewards,
            terminations,
            [{} for _ in range(envs.num_envs)]
        )

        obs = next_obs

        # Entrenamiento de la Q-Network
        # Primero verificamos que ya hayamos pasado la "etapa inicial"
        if global_step > args.learning_starts:
            # Ahora verificamos que corresponda realizar una actualización de entrenamiento
            if global_step % args.train_frequency == 0:
                # Seleccionamos experiencias de forma aleatoria para entrenar
                data = rb.sample(args.batch_size)

                # Cálculo del objetivo de Bellman
                with torch.no_grad():
                    target_max, _ = target_network(data.next_observations).max(dim=1)
                    td_target = data.rewards.flatten() + args.gamma * target_max * (1 - data.dones.flatten())
                old_val = q_network(data.observations).gather(1, data.actions).squeeze()
                
                # Comparamos los objetivos de Bellman con las predicciones de la Q-Network.
                loss = F.mse_loss(td_target, old_val)

                # Cada 100 pasos registramos información para analizar la evolución del entrenamiento
                if global_step % 100 == 0:
                    writer.add_scalar("losses/td_loss", loss, global_step)
                    writer.add_scalar("losses/q_values", old_val.mean().item(), global_step)
                    print("SPS:", int(global_step / (time.time() - start_time)))
                    writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

                # Actualización de los pesos
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # Actualización de la target network
            if global_step % args.target_network_frequency == 0:
                for target_network_param, q_network_param in zip(target_network.parameters(), q_network.parameters()):
                    target_network_param.data.copy_(
                        args.tau * q_network_param.data + (1.0 - args.tau) * target_network_param.data
                    )

    # Guardado del modelo entrenado
    if args.save_model:
        model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
        torch.save(q_network.state_dict(), model_path)
        print(f"model saved to {model_path}")

        if args.upload_model:

            repo_name = f"{args.env_id}-{args.exp_name}-seed{args.seed}"
            repo_id = f"{args.hf_entity}/{repo_name}" if args.hf_entity else repo_name

    envs.close()
    writer.close()