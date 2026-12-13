
# DQN aplicado a MountainCar-v0

## Entorno MountainCar: estados, acciones y recompensas

### ¿En qué consiste MountainCar-v0?

El problema consiste en controlar un auto ubicado en un valle entre dos montañas. El objetivo del agente es conseguir que el auto alcance la cima de la montaña de la derecha.

Sin embargo, existe una dificultad: **el motor del auto no tiene suficiente potencia para subir directamente hasta la meta**.

Para resolver el problema, el agente debe aprender a aprovechar la gravedad y acumular energía mediante movimientos de balanceo.

---

### Espacio de estados

En MountainCar, el estado está representado por dos variables continuas:

$$
\boxed{s_t=(x_t,v_t)}
$$

Donde:

- $x_t$: posición horizontal del auto.
- $v_t$: velocidad horizontal del auto.

Los valores posibles son:

| Variable | Mínimo | Máximo |
|---|---|---|
| Posición | -1.2 | 0.6 |
| Velocidad | -0.07 | 0.07 |

Como ambas variables son continuas, el espacio de estados también es continuo.
---

### Espacio de acciones

El agente dispone de tres acciones discretas:

$$
\boxed{A=\{0,1,2\}}
$$

| Acción | Significado |
|---|---|
| 0 | Acelerar hacia la izquierda |
| 1 | No aplicar fuerza del motor |
| 2 | Acelerar hacia la derecha |
---

### Dinámica física del entorno

MountainCar utiliza ecuaciones que determinan cómo cambian la velocidad y la posición después de ejecutar una acción.

---

### Función de recompensa

La recompensa estándar del entorno es:

$$
\boxed{R_{t+1}=-1}
$$

El agente recibe una recompensa de -1 por cada paso ejecutado. Esto ocurre independientemente de si acelera a la izquierda, a la derecha o no acelera.

El objetivo consiste en maximizar la recompensa acumulada, lo que en este entorno equivale a minimizar la cantidad de pasos hasta alcanzar la meta.

---

### Condiciones de finalización

Un episodio termina cuando ocurre alguna de estas condiciones:

**Terminación (`terminated`):**

El auto alcanza la posición objetivo:

$$
\boxed{x_t\geq0.5}
$$

**Truncamiento (`truncated`):**

El episodio alcanza el límite de 200 pasos establecido por el entorno.

---

## ¿Cómo utiliza la Q-Network los estados de MountainCar?

### ¿Qué recibe la red neuronal?

En MountainCar, el agente observa dos variables:

$$
s_t=(x_t,v_t)
$$

Donde:

- $x_t$: posición del auto.
- $v_t$: velocidad del auto.

El objetivo de la red es estimar qué tan conveniente es ejecutar cada una de las tres acciones disponibles desde ese estado.

---

### ¿Qué representan las tres salidas?

La red devuelve un vector:

$$
\boxed{
Q_\theta(s_t)=
\begin{bmatrix}
Q_\theta(s_t,0)\\
Q_\theta(s_t,1)\\
Q_\theta(s_t,2)
\end{bmatrix}
}
$$

Supongamos que para el estado:

$$
s_t=(-0.5,0.01)
$$

La red produce los siguientes valores hipotéticos:

| Acción | Valor Q |
|---|---|
| Izquierda | -125 |
| Sin empuje | -140 |
| Derecha | -110 |

La interpretación es:

- Si acelera hacia la izquierda, estima un retorno futuro de -125.
- Si no acelera, estima un retorno futuro de -140.
- Si acelera hacia la derecha, estima un retorno futuro de -110.

**Los valores Q no son probabilidades ni recompensas inmediatas: son estimaciones de retornos futuros descontados.**

---

### ¿Cómo selecciona una acción?

Cuando el agente utiliza su conocimiento, selecciona la acción con mayor valor Q.
Sin embargo, durante el entrenamiento no siempre selecciona la mejor acción estimada.
También utiliza exploración mediante epsilon-greedy.


## Ejemplo completo del aprendizaje de DQN en MountainCar

### Situación inicial

Supongamos que el agente se encuentra en el siguiente estado:

$$
s_t=(-0.5,0.01)
$$

Esto significa:

La Q-Network recibe este estado y devuelve tres valores Q:

| Acción | Valor Q |
|---|---|
| 0 - Izquierda | -55 |
| 1 - Sin empuje | -53 |
| 2 - Derecha | -50 |

Si el agente decide explotar su conocimiento, seleccionará:

$$
a_t=\arg\max(-55,-53,-50)=2
$$

Por lo tanto, acelera hacia la derecha.

Recordemos que durante el entrenamiento también puede seleccionar una acción aleatoria mediante epsilon-greedy.

### Interacción con el entorno

El agente ejecuta:

$$
a_t=2
$$

Gymnasium calcula el siguiente estado utilizando las ecuaciones físicas de MountainCar.
Por lo tanto:

$$
\boxed{s_{t+1}=(-0.489177,0.010823)}
$$

El agente recibe una recompensa:

$$
r_{t+1}=-1
$$

Como todavía no alcanzó la meta:

$$
d_t=0
$$

La experiencia resultante es:

$$
\boxed{
e_t=(s_t,2,-1,s_{t+1},0)
}
$$

Esta experiencia se almacena en el Replay Buffer.

---

### Selección de experiencias del Replay Buffer

El agente continúa interactuando con el entorno.

Cuando corresponde realizar una actualización de entrenamiento, selecciona un minibatch aleatorio del Replay Buffer.

En nuestra configuración original:

$$
N=128
$$

Por lo tanto, cada entrenamiento utiliza 128 experiencias.
---

### Paso A: calcular el objetivo de Bellman

Primero tomamos el siguiente estado:

$$
s_{t+1}=(-0.489177,0.010823)
$$

Y lo ingresamos a la **Target Network**.

Supongamos que devuelve:

| Acción | Valor Q estimado |
|---|---|
| Izquierda | -48 |
| Sin empuje | -47 |
| Derecha | -45 |

Seleccionamos el mayor valor:

$$
\max_{a'}Q(s_{t+1},a';\theta^-)=-45
$$

Después utilizamos la ecuación de Bellman:

$$
\boxed{
y_t=r_{t+1}+\gamma(1-d_t)\max_{a'}Q(s_{t+1},a';\theta^-)
}
$$

Con:

$$
r_{t+1}=-1
$$

$$
\gamma=0.99
$$

$$
d_t=0
$$

Obtenemos:

$$
y_t=-1+0.99(1-0)(-45)
$$

$$
y_t=-1-44.55
$$

$$
\boxed{y_t=-45.55}
$$

Este es el **objetivo de Bellman**.

Representa el valor al que queremos acercar la predicción de la Q-Network para la acción ejecutada.

---

## Paso B: obtener la predicción de la Q-Network

Ahora utilizamos el estado original:

$$
s_t=(-0.5,0.01)
$$

La Q-Network había estimado:

| Acción | Valor Q |
|---|---|
| Izquierda | -55 |
| Sin empuje | -53 |
| Derecha | -50 |

Como la acción ejecutada fue derecha:

$$
a_t=2
$$

Seleccionamos únicamente:

$$
\boxed{Q(s_t,2;\theta)=-50}
$$

Por lo tanto, tenemos:

- Objetivo de Bellman: -45.55.
- Predicción de la Q-Network: -50.

La red está estimando un valor menor que el objetivo.

---

### Paso C: calcular el error

Primero calculamos el TD Error:

$$
\delta_t=y_t-Q(s_t,a_t;\theta)
$$

Reemplazando:

$$
\delta_t=-45.55-(-50)
$$

$$
\boxed{\delta_t=4.45}
$$

El TD Error es positivo, lo que indica que la predicción actual está por debajo del objetivo.

Ahora calculamos el error cuadrático:

$$
L=(y_t-Q(s_t,a_t;\theta))^2
$$

$$
L=(-45.55+50)^2
$$

$$
\boxed{L=19.8025}
$$

Este es el error cuadrático correspondiente a una sola experiencia.

En nuestro código real, utilizamos la pérdida MSE:

$$
\boxed{
L(\theta)=\frac{1}{128}\sum_{i=1}^{128}
\left[y_i-Q(s_i,a_i;\theta)\right]^2
}
$$

Es decir, calculamos el promedio de los errores cuadrados de las 128 experiencias.

---

### Paso D: actualizar los pesos

Una vez calculada la pérdida, utilizamos backpropagation para obtener los gradientes.

Después, el optimizador Adam modifica los parámetros de la Q-Network.
Conceptualmente, queremos minimizar:

$$
L(\theta)
$$

Para eso modificamos los parámetros de la red:

$$
\theta_{\text{nuevo}}
\approx
\theta_{\text{actual}}-\eta\nabla_\theta L(\theta)
$$

Supongamos que, después de actualizar los pesos, volvemos a ingresar el mismo estado a la Q-Network.

Antes del entrenamiento:

$$
Q(s_t,2;\theta)=-50
$$

Después del entrenamiento, podría predecir:

$$
Q(s_t,2;\theta_{\text{nuevo}})=-49.7
$$

Este último valor es hipotético.
Lo importante es que la actualización intenta acercar la predicción al objetivo:

$$
y_t=-45.55
$$

---

### Actualización de la Target Network

Mientras entrenamos la Q-Network, la Target Network conserva sus parámetros durante varios pasos.

En nuestra configuración original:

```python id="duf9r6"
target_network_frequency = 500
tau = 1.0
```

Esto significa que, una vez iniciada la fase de aprendizaje, cada 500 pasos se realiza una copia completa de los parámetros:

$$
\boxed{\theta^-\leftarrow\theta}
$$

Así, la Target Network incorpora periódicamente lo aprendido por la Q-Network.

Este mecanismo permite que los objetivos de Bellman permanezcan relativamente estables entre actualizaciones.

### ¿Por qué DQN puede no aprender a resolver MountainCar?

Existen varias dificultades.

**1. Recompensas poco informativas**

Si el agente nunca alcanza la meta, muchos episodios pueden terminar con un retorno de -200.
Esto dificulta distinguir estrategias mediante el retorno total.

**2. Exploración insuficiente**

El agente puede no descubrir trayectorias que permitan acumular suficiente impulso.
Si epsilon disminuye demasiado rápido, puede comenzar a explotar una política deficiente.

**3. Hiperparámetros inadecuados**

Parámetros como la tasa de aprendizaje, gamma, tamaño del Replay Buffer o frecuencia de entrenamiento pueden afectar considerablemente los resultados.

---
