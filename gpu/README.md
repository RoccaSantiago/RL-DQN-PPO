# Scripts para la PC con GPU

| Script | TP | Qué hace |
|---|---|---|
| `dqn_minatar.py` | DQN, opción A | DQN completo (replay buffer, red objetivo, Huber, ε-greedy, Double DQN opcional) en MinAtar. Por defecto, Freeway. |
| `ppo_mountaincar.py` | PPO, implementación mínima | PPO con acción discreta (política categórica, GAE, ratio con clip, crítico, K épocas) en `MountainCar-v0`, con los hiperparámetros de rl-baselines3-zoo. `run_ppo_mc.ps1` / `test_ppo_mc.ps1`. |
| `ppo_reacher.py` | PPO, opción B | PPO con acción continua (gaussiana, GAE, ratio con clip, crítico, K épocas) en el brazo `Reacher-v5` de MuJoCo. |

## 1. Instalar (una sola vez)

Copiá esta carpeta `gpu/` a la PC con GPU. Conviene Python 3.10–3.12.

Windows (PowerShell):
```powershell
.\setup_gpu.ps1
```
Linux:
```bash
bash setup_gpu.sh
```
Al final tiene que decir `CUDA disponible: True` y `MuJoCo y MinAtar OK`.
Si CUDA sale `False`, cambiá `TORCH_INDEX` en el script de setup por el que indique
https://pytorch.org/get-started/locally/ para tu versión de CUDA.

> Si PowerShell no deja correr scripts: `Set-ExecutionPolicy -Scope Process Bypass`

## 2. Entrenar

```powershell
.\run_dqn.ps1                              # DQN en Freeway, 3M pasos
.\run_dqn.ps1 --game breakout --double-dqn # otro juego, con Double DQN
.\run_ppo.ps1                              # PPO en Reacher-v5, 1M pasos
```
(en Linux: `bash run_dqn.sh ...`, `bash run_ppo.sh ...`)

**Por defecto se ve el entrenamiento en una ventana** (el juego en DQN, el brazo en PPO).
Eso lo hace MUCHO más lento:
- DQN: cada paso se dibuja. Para ver solo algunos episodios: `--render-every 20`.
- PPO: la ventana limita la velocidad a la del monitor (~60 pasos/s → 1M pasos ≈ 5 horas).
- **Mientras entrena, apretá `V` en la consola** para ocultar la vista (entrena rápido) o volver a
  mostrarla. La consola tiene que tener el foco: hacé clic en ella, no en la ventana del juego.
  En Linux: `v` + Enter.
- Para arrancar directamente sin ventana: `--no-render-train` (con `V` la podés prender después).
- La ventana se abre en la sesión donde corrés el script: si lo lanzás por SSH no la vas a ver.

Cada corrida crea `runs/<nombre>/` con:
- `config.json`: hiperparámetros usados
- `episodes.csv`: retorno de cada episodio
- `updates.csv` (PPO): pérdidas, KL aproximada, clipfrac, varianza explicada
- `model_stepXXXX.pt` y `model_final.pt`
- `returns.png` (DQN) / `training.png` (PPO)

Referencias para comparar:
- **Freeway (MinAtar)**: compará la curva con la del DQN en el paper de MinAtar (arXiv:1903.03176).
- **Reacher-v5**: un PPO que anda bien queda alrededor de -4 / -5. Con acciones al azar da unos -40.

## 3. Ver el agente entrenado (test)

Los scripts de test buscan solos el último modelo guardado en `runs/`:

```powershell
.\test_dqn.ps1          # abre ventana con el juego y guarda test_*.gif en la carpeta del run
.\test_ppo.ps1          # abre ventana con el brazo (3x mas lento que tiempo real, 10 episodios)
.\test_ppo.ps1 -Slow 6 -Pause 3   # todavia mas lento, con pausas mas largas entre episodios
.\test_ppo.ps1 -Video   # guarda un GIF en vez de abrir ventana (PC remota / sin pantalla)
.\test_dqn.ps1 -Model runs\<carpeta>\model_step500000.pt   # un modelo en particular
```
En Linux: `bash test_dqn.sh` / `bash test_ppo.sh`. Si no hay pantalla (`$DISPLAY` vacío),
no abren ventana y solo guardan el GIF.

## Parámetros útiles

- `--seed N`: cambiar la semilla (conviene correr 2–3 seeds y comparar).
- `--total-steps` (DQN) / `--total-timesteps` (PPO): duración del entrenamiento.
- `--device cpu`: forzar CPU. En PPO la red es chica y la CPU puede ser igual de rápida.
- `python dqn_minatar.py --help` / `python ppo_reacher.py --help`: lista completa.
