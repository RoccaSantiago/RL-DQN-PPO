# DQN y PPO: MountainCar, MinAtar Freeway y Reacher

Trabajo final de la materia optativa *Introducción teórico-práctica al Aprendizaje por Refuerzo* (Departamento de Computación, FCEN-UBA, 2026).

Grupo 2: Martina Perez, Santiago Rocca y Natalí Biasoni.

Implementamos DQN y PPO sobre MountainCar-v0, que era la parte mínima del TP, y después llevamos cada algoritmo a un entorno más difícil: DQN a MinAtar Freeway y PPO a Reacher-v5 de MuJoCo. Las slides de la presentación final están en [`docs/presentacion/presentacion.pdf`](docs/presentacion/presentacion.pdf).

## Resultados

| Algoritmo | Entorno | Pasos | Últimos 100 episodios |
|---|---|---|---|
| DQN | MountainCar-v0 | 500.000 | 98 % de éxito, retorno −141,5 |
| PPO | MountainCar-v0 | 1.000.000 | 100 % de éxito, retorno −125 |
| DQN | MinAtar Freeway | 3.000.000 | 53,6 cruces por episodio (el paper de MinAtar da ≈50) |
| PPO | Reacher-v5 | 1.000.000 | retorno −5,7 (un buen agente queda entre −4 y −5) |

Todas las corridas son con una sola semilla.

<p>
  <img src="docs/presentacion/freeway_retorno.png" width="49%" alt="Curva de DQN en Freeway">
  <img src="docs/presentacion/reacher_retorno.png" width="49%" alt="Curva de PPO en Reacher">
</p>

El agente de Freeway ya entrenado:

<img src="resultados/dqn_minatar_freeway/test_model_step3000000.gif" width="240" alt="DQN jugando Freeway">

## Estructura

```
dqn/
  mountaincar_cleanrl.py     DQN de CleanRL adaptado a MountainCar (Martina)
  mountaincar_colab.py       la misma idea, exportada de Colab (Natalí)
  mountaincar_desde_cero.py  primer intento, sin CleanRL (Santiago)
  minatar_freeway.py         DQN con CNN para MinAtar (Santiago)
ppo/
  mountaincar_cleanrl.py     PPO de CleanRL en MountainCar (Martina)
  mountaincar_rlzoo.py       PPO con los hiperparámetros de rl-baselines3-zoo (Santiago)
  reacher.py                 PPO con política gaussiana para Reacher-v5 (Santiago)
resultados/                  curvas, CSV, logs de TensorBoard y modelos finales
docs/
  presentacion/              slides (LaTeX y PDF)
  apuntes/                   apuntes de RL, MountainCar y PPO (Martina)
  consignas/                 enunciados de los TP
```

## Cómo correrlo

Con Python 3.10–3.12:

```bash
python -m venv .venv
.venv/Scripts/activate        # en Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # o la versión de CUDA que tengas
pip install -r requirements.txt
```

Entrenar:

```bash
python dqn/mountaincar_cleanrl.py
python ppo/mountaincar_cleanrl.py
python dqn/minatar_freeway.py --game freeway
python ppo/mountaincar_rlzoo.py
python ppo/reacher.py
```

Los scripts de CleanRL guardan los logs en `runs/` y se miran con `tensorboard --logdir runs`. Los otros tres guardan en `runs/<nombre>/` un CSV por episodio, un gráfico y el modelo. Por defecto muestran el entorno mientras entrenan, lo que es bastante más lento: apretando `V` en la consola se oculta la ventana, o se puede arrancar directamente con `--no-render-train`.

Para ver un modelo entrenado:

```bash
python dqn/minatar_freeway.py --eval resultados/dqn_minatar_freeway/model_final.pt --render
python ppo/reacher.py --eval resultados/ppo_reacher/model_final.pt --render
python ppo/mountaincar_rlzoo.py --eval resultados/ppo_mountaincar_rlzoo/model_final.pt --render
```

`dqn/mountaincar_colab.py` es un export de un notebook de Colab (tiene líneas `!pip`), así que hay que correrlo ahí.

Freeway tarda varias horas aun con GPU (lo entrenamos en una RTX 3060); MountainCar y Reacher tardan bastante menos.

## Algunas notas

- **MountainCar con PPO**: la consigna avisaba que con los hiperparámetros por defecto no aprende. Usamos los de [rl-baselines3-zoo](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml) (16 entornos × 16 pasos, λ = 0,98, normalización de observaciones y recompensas).
- **Cortes por tiempo**: MountainCar corta a los 200 pasos y Reacher a los 50. Ese corte no es un estado terminal, así que en vez de tratarlo como un final hacemos bootstrap con el valor del Critic en el último estado.
- **Freeway**: usamos la red y los hiperparámetros del paper de MinAtar (una convolución de 16 filtros de 3×3 y una capa de 128), con 3 millones de pasos en lugar de 5. MinAtar usa 6 acciones en todos los juegos, aunque en Freeway solo importan quedarse, subir y bajar.
- **Recompensa de Reacher**: la documentación de Gymnasium dice que el costo de control pesa 0,1, pero en el código de `Reacher-v5` el peso por defecto es 1. La recompensa real es −distancia − ‖a‖².

## Referencias

- Mnih et al. (2015). *Human-level control through deep reinforcement learning*.
- Schulman et al. (2017). *Proximal Policy Optimization Algorithms*. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
- Young y Tian (2019). *MinAtar: An Atari-Inspired Testbed for Thorough and Reproducible Reinforcement Learning Experiments*. [arXiv:1903.03176](https://arxiv.org/abs/1903.03176)
- Huang et al. (2022). [*The 37 Implementation Details of Proximal Policy Optimization*](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/).
- [CleanRL](https://github.com/vwxyzjn/cleanrl), [MinAtar](https://github.com/kenjyoung/MinAtar), [rl-baselines3-zoo](https://github.com/DLR-RM/rl-baselines3-zoo).
