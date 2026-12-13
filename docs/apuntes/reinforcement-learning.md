# Aprendizaje por refuerzo

En cada instante $t$:

1. El agente observa el estado actual $S_t$.
2. Selecciona una acción $A_t$.
3. El entorno procesa esa acción y pasa a un nuevo estado $S_{t+1}$.
4. El agente recibe una recompensa $R_{t+1}$.
5. El proceso se repite hasta que termina el episodio.

El objetivo no es necesariamente obtener la mayor recompensa inmediata, sino maximizar la recompensa acumulada a lo largo del tiempo.

Un **Proceso de Decisión de Markov (Markov Decision Process)** es un modelo matemático utilizado para representar problemas donde un agente debe tomar decisiones secuenciales.

Un MDP se define mediante la tupla:

$$
\boxed{\mathcal{M}=(\mathcal{S},\mathcal{A},P,R,\gamma)}
$$
Dónde S es el conjunto de estados posibles.
A es el conjunto de acciones.
P es la dinámica de transición.
R es la función de recompensa.
Gamma es el factor de descuento.

#### Función de transición

La función de transición describe cómo evoluciona el entorno cuando el agente ejecuta una acción.

Se representa mediante:

$$
\boxed{P(s' \mid s,a)}
$$

Esta expresión significa:

> Probabilidad de llegar al estado $s'$, dado que el agente se encuentra en el estado $s$ y ejecuta la acción $a$.

#### Función de recompensa

La función de recompensa determina qué señal recibe el agente como consecuencia de sus acciones.

Podemos representarla como:

$$
R(s,a,s')
$$

Es decir, la recompensa asociada a realizar una acción $a$ en el estado $s$ y llegar al estado $s'$.

#### Factor de descuento

El factor de descuento $\gamma$ determina qué importancia tienen las recompensas futuras respecto de las inmediatas.

Su valor suele estar comprendido entre:

$$
0 \leq \gamma \leq 1
$$

### ¿Qué es una política?

Una **política** es la regla que utiliza el agente para seleccionar acciones.

Se representa mediante:

$$
\boxed{\pi(a\mid s)}
$$

Esta expresión indica la probabilidad de elegir la acción $a$ cuando el agente se encuentra en el estado $s$.

Existen las políticas estocásticas, las cuales asignan probabilidades a las diferentes acciones; y las políticas deterministas que selecciona una única acción para cada estado:

El objetivo del aprendizaje por refuerzo es encontrar una política que permita obtener el mayor retorno esperado.

### ¿Qué es el retorno acumulado?

El **retorno (return)** es la suma de las recompensas que recibe el agente desde un instante determinado hasta el final del episodio.

Se representa mediante:

$$
G_t
$$

En un episodio finito, sin considerar descuentos:

$$
\boxed{
G_t = R_{t+1} + R_{t+2} + \cdots + R_T
}
$$

Donde $T$ representa el instante en que termina el episodio.

El retorno descontado se define como:

$$
\boxed{
G_t = \sum_{k=0}^{T-t-1} \gamma^k R_{t+k+1}
}
$$

Desarrollando la sumatoria:

$$
G_t =
R_{t+1}
+ \gamma R_{t+2}
+ \gamma^2 R_{t+3}
+ \gamma^3 R_{t+4}
+ \cdots
$$


## Funciones de valor: V(s) y Q(s,a)

### 1.3.1. ¿Por qué necesitamos funciones de valor?

**¿Cómo puede el agente saber qué acción le conviene ejecutar si todavía no conoce las recompensas que recibirá en el futuro?**

Para resolver este problema aparecen las **funciones de valor (value functions)**.

Estas funciones permiten estimar qué tan favorable es encontrarse en un estado o ejecutar una acción, considerando las recompensas futuras.

Existen dos funciones principales:

1. Función de valor de estado: $V^\pi(s)$.
2. Función de valor de acción: $Q^\pi(s,a)$.

---

### Función de valor de estado: V(s)

La función de valor de estado responde a la pregunta:

> ¿Qué tan conveniente es estar en este estado si después sigo una determinada política?

Se define matemáticamente como:

$$
\boxed{
V^\pi(s)=\mathbb{E}_{\pi}[G_t\mid S_t=s]
}
$$

Reemplazando el retorno:

$$
V^\pi(s)=
\mathbb{E}_{\pi}
\left[
\sum_{k=0}^{T-t-1}
\gamma^k R_{t+k+1}
\;\middle|\;
S_t=s
\right]
$$

Donde:

- $V^\pi(s)$: valor del estado $s$ siguiendo la política $\pi$.
- $\mathbb{E}_{\pi}$: esperanza (promedio ponderado de los posibles resultados) bajo esa política.
- $G_t$: retorno futuro descontado.
- $S_t=s$: condición de encontrarse en el estado $s$.


### Función de valor de acción: Q(s,a)

La función Q responde una pregunta ligeramente diferente:

> ¿Qué tan conveniente es ejecutar una acción específica en un estado y después continuar siguiendo una determinada política?

Su definición matemática es:

$$
\boxed{
Q^\pi(s,a)=
\mathbb{E}_{\pi}
[G_t\mid S_t=s,A_t=a]
}
$$

Desarrollándola:

$$
Q^\pi(s,a)=
\mathbb{E}_{\pi}
\left[
R_{t+1}
+\gamma R_{t+2}
+\gamma^2 R_{t+3}
+\cdots
\;\middle|\;
S_t=s,A_t=a
\right]
$$

La diferencia respecto de $V(s)$ es que ahora evaluamos una acción concreta.

Podemos relacionarlas mediante:

$$
\boxed{
V^\pi(s)=\sum_{a\in\mathcal{A}}\pi(a\mid s)Q^\pi(s,a)
}
$$

Esta ecuación indica que el valor de un estado es el promedio ponderado de los valores de las acciones, utilizando las probabilidades de la política.


#### Función de valor de estado óptima

$$
\boxed{
V^*(s)=\max_{\pi}V^\pi(s)
}
$$

Representa el máximo retorno esperado que puede alcanzarse desde un estado, considerando todas las políticas posibles.

#### Función de valor de acción óptima

$$
\boxed{
Q^*(s,a)=\max_{\pi}Q^\pi(s,a)
}
$$

Representa el máximo retorno esperado al ejecutar la acción $a$ desde el estado $s$ y después comportarse de manera óptima.

Una vez que conocemos $Q^*(s,a)$, podemos obtener una política óptima seleccionando la acción con mayor valor:

$$
\boxed{
\pi^*(s)\in\arg\max_{a\in\mathcal{A}}Q^*(s,a)
}
$$


### De Bellman a Q-Learning

La ecuación de optimalidad describe qué relación debería cumplir la función Q óptima.

Pero todavía necesitamos un procedimiento para aprender sus valores.

Aquí aparece **Q-Learning**.

Q-Learning es un algoritmo de aprendizaje por refuerzo que actualiza las estimaciones Q utilizando las transiciones observadas.

Cada experiencia tiene la forma:

$$
(s_t,a_t,r_{t+1},s_{t+1})
$$

A partir de una transición, podemos construir un valor objetivo:

$$
\boxed{
y_t=r_{t+1}+\gamma\max_{a'}Q(s_{t+1},a')
}
$$

Esta fórmula corresponde a una transición no terminal.

El objetivo $y_t$ representa una estimación mejorada del valor de la acción que acabamos de ejecutar.

Sin embargo, no queremos reemplazar necesariamente toda nuestra estimación anterior por ese nuevo valor.

En Q-Learning tabular realizamos una actualización gradual.

---

### La regla de actualización de Q-Learning

La ecuación de actualización es:

$$
\boxed{
Q(s_t,a_t)\leftarrow
Q(s_t,a_t)+
\alpha
\left[
r_{t+1}+
\gamma\max_{a'}Q(s_{t+1},a')
-
Q(s_t,a_t)
\right]
}
$$

Donde:

- $Q(s_t,a_t)$: estimación actual del valor de la acción.
- $\alpha$: tasa de aprendizaje.
- $r_{t+1}$: recompensa recibida.
- $\gamma$: factor de descuento.
- $\max_{a'}Q(s_{t+1},a')$: mejor valor estimado del siguiente estado.

La expresión entre corchetes es el **error de diferencia temporal**, conocido como *Temporal Difference Error* o TD Error.

Lo representamos mediante:

$$
\boxed{
\delta_t=
r_{t+1}+
\gamma\max_{a'}Q(s_{t+1},a')
-
Q(s_t,a_t)
}
$$

Por lo tanto, podemos escribir:

$$
\boxed{
Q_{\text{nuevo}}(s_t,a_t)=
Q_{\text{actual}}(s_t,a_t)+\alpha\delta_t
}
$$

> Nueva estimación = estimación anterior + corrección basada en el error.


### El papel de alpha y gamma

En la ecuación de Q-Learning aparecen dos parámetros distintos:

$$
Q_{\text{nuevo}}=
Q_{\text{actual}}+
\alpha
\left[
r+\gamma\max Q(s',a')-Q_{\text{actual}}
\right]
$$

**Alpha ($\alpha$): tasa de aprendizaje**

Controla cuánto modificamos el valor Q a partir del error observado.

Por ejemplo:

- $\alpha=0.01$: correcciones pequeñas.
- $\alpha=0.1$: correcciones moderadas.
- $\alpha=1$: se reemplaza la estimación por el objetivo calculado.

**Gamma ($\gamma$): factor de descuento**

Controla cuánto influye la estimación de las recompensas futuras.

Por ejemplo:

- $\gamma=0$: solo importa la recompensa inmediata.
- $\gamma=0.9$: el futuro tiene un peso considerable.
- $\gamma=0.99$: se valoran consecuencias más lejanas.

Alpha controla **cuánto aprendemos de una actualización**.

Gamma controla **cuánto valoramos las recompensas futuras**.

### ¿Por qué Q-Learning es off-policy?

Q-Learning es un algoritmo **off-policy**.

Esto significa que puede aprender sobre una política objetivo diferente de la política utilizada para recopilar experiencias.


## De Q-Learning a Deep Q-Network (DQN)

### ¿Por qué necesitamos pasar de Q-Learning a DQN?

En Q-Learning tradicional, los valores de las acciones se almacenan en una tabla.
Este mecanismo funciona bien cuando el espacio de estados es pequeño y discreto.
Sin embargo, en MountainCar tenemos un problema: La posición y la velocidad son variables continuas.

### ¿Qué recibe y qué devuelve la red neuronal?

En nuestro DQN de MountainCar, la red recibe el estado:

$$
s=(x,v)
$$

Es decir, dos valores numéricos:

- Posición del auto.
- Velocidad del auto.

Como MountainCar tiene tres acciones discretas, la red produce tres valores Q.

Matemáticamente:

$$
\boxed{
Q_\theta(s)=
\begin{bmatrix}
Q_\theta(s,0)\\
Q_\theta(s,1)\\
Q_\theta(s,2)
\end{bmatrix}
}
$$

Cada salida representa la estimación del retorno esperado para una acción.

Por ejemplo, supongamos que ingresamos:

$$
s=(-0.5,0.01)
$$

Y la red devuelve:

$$
Q_\theta(s)=
\begin{bmatrix}
-145\\
-160\\
-120
\end{bmatrix}
$$

Interpretamos:

| Acción | Valor Q |
|---|---|
| Izquierda | -145 |
| Sin empuje | -160 |
| Derecha | -120 |

Si el agente quiere explotar su conocimiento, selecciona la acción con mayor valor Q:

$$
a^*=\arg\max_a Q_\theta(s,a)
$$

Por lo tanto:

$$
\boxed{a^*=2}
$$

El agente acelera hacia la derecha.

Es importante remarcar que **la salida de la red no representa probabilidades**.

Los valores Q son estimaciones de retornos futuros descontados.

### ¿Cómo aprende la red neuronal?

Se necesita definir una **función de pérdida (loss function)** que mida qué tan incorrectas son sus predicciones.

Para ello se utiliza el objetivo basado en Bellman.

Para una transición no terminal:

$$
\boxed{
y=r+\gamma\max_{a'}Q(s',a';\theta^-)
}
$$

Donde:

- $y$: valor objetivo.
- $r$: recompensa inmediata.
- $\gamma$: factor de descuento.
- $s'$: siguiente estado.
- $\theta^-$: parámetros de una segunda red llamada Target Network.

La Target Network se utiliza para proporcionar objetivos más estables.

La red principal predice:

$$
Q(s,a;\theta)
$$

Queremos que esa predicción se acerque al objetivo $y$.

Por eso definimos una función de pérdida.

### ¿Cómo se modifican los parámetros de la red?

Para reducir la pérdida utilizamos **descenso por gradiente (gradient descent)**.


### ¿Por qué DQN necesita mecanismos de estabilidad?

**Entrenar una red neuronal con Q-Learning no garantiza que el aprendizaje sea estable.**

Esto ocurre principalmente por dos motivos:

1. Las experiencias consecutivas del agente están correlacionadas.
2. Los valores objetivo utilizados para entrenar la red cambian durante el aprendizaje.

---

### Problema 1: experiencias correlacionadas

Como el entorno evoluciona progresivamente, las experiencias consecutivas suelen ser similares.

Si entrenáramos la red únicamente con la transición más reciente, las actualizaciones estarían muy condicionadas por la región del espacio de estados que el agente está visitando en ese momento.

**La solución que utiliza DQN es Experience Replay.**

---

### Experience Replay: almacenar experiencias

Experience Replay consiste en utilizar una memoria denominada **Replay Buffer**.

Esta memoria almacena transiciones que el agente experimentó durante su interacción con el entorno.

#### ¿Qué hacemos con esas experiencias?

En lugar de entrenar directamente con la última transición, seleccionamos una muestra aleatoria de la memoria.

De esta manera, una actualización puede utilizar experiencias que ocurrieron en momentos muy diferentes.

Esto reduce la correlación temporal de las muestras utilizadas para entrenar.
---

### Problema 2: los objetivos de entrenamiento cambian

Si utilizamos una única red neuronal, los parámetros $\theta$ aparecen en dos lugares:

1. En la predicción que queremos corregir.
2. En el objetivo utilizado para calcular la corrección.

Esto significa que, cuando actualizamos los pesos de la red, también modificamos los valores que utilizaremos como objetivos en las siguientes actualizaciones.

En otras palabras:

**Estamos intentando alcanzar un objetivo que también se mueve cuando modificamos nuestra red.**

---

### Target Network: una segunda red neuronal

DQN utiliza dos redes:

**1. Q-Network (red principal)**

Es la red que aprende durante el entrenamiento.

**2. Target Network (red objetivo)**

Es una copia de la red principal utilizada para calcular los objetivos de Bellman.

---

### ¿Cómo se actualiza la Target Network?

La Target Network no se actualiza mediante backpropagation en cada paso.

En su lugar, sus parámetros se actualizan periódicamente a partir de los parámetros de la red principal.

Existen dos mecanismos habituales.

#### A. Hard Update

Consiste en copiar completamente los parámetros de la Q-Network.

#### B. Soft Update

Consiste en actualizar gradualmente los parámetros.

## Algoritmo DQN completo

### ¿Cuál es el objetivo de DQN?

Deep Q-Network (DQN) es un algoritmo de aprendizaje por refuerzo que busca aprender una política óptima mediante la aproximación de la función de valor de acción:

$$
Q(s,a;\theta)\approx Q^*(s,a)
$$

En lugar de almacenar valores Q en una tabla, utiliza una **red neuronal** cuyos parámetros $\theta$ se ajustan durante el entrenamiento.


Para aprender esta función, DQN combina:

- **Q-Network:** red neuronal que aproxima los valores Q.
- **Epsilon-greedy:** estrategia para equilibrar exploración y explotación.
- **Replay Buffer:** memoria que almacena experiencias anteriores.
- **Target Network:** segunda red utilizada para calcular objetivos más estables.
- **Ecuación de Bellman:** permite construir los objetivos de aprendizaje.
- **Backpropagation:** permite actualizar los parámetros de la red.

---

### Funcionamiento paso a paso

El entrenamiento de DQN puede dividirse en seis etapas.

**1. Inicialización**

Se crean dos redes neuronales:

$$
Q(s,a;\theta)
$$

$$
Q(s,a;\theta^-)
$$

Inicialmente, ambas tienen los mismos parámetros.

**2. Selección de una acción (epsilon-greedy)**

El agente observa el estado $s_t$ y elige una acción:

$$
a_t=
\begin{cases}
\text{Acción aleatoria} & \text{con probabilidad }\epsilon\\
\arg\max_a Q(s_t,a;\theta) & \text{con probabilidad }1-\epsilon
\end{cases}
$$

Al principio, epsilon suele ser alto para favorecer la exploración. Después disminuye para aprovechar progresivamente lo aprendido.

**3. Interacción con el entorno**

El agente ejecuta la acción y obtiene:

$$
(s_t,a_t,r_{t+1},s_{t+1},d_t)
$$

Esta transición contiene el estado, la acción, la recompensa, el siguiente estado y un indicador de terminación.

**4. Almacenamiento y muestreo**

La transición se almacena en el Replay Buffer.

Cuando corresponde entrenar, se selecciona un minibatch aleatorio de experiencias:

$$
B=\{(s_i,a_i,r_i,s'_i,d_i)\}_{i=1}^{N}
$$

Esto permite reutilizar experiencias y reducir la correlación temporal entre las muestras.

La frecuencia de entrenamiento es uno de los hiperparámetros que se definen.
"learning_starts" define que durante los primeros x pasos, el agente realiza acciones y va almacenando esos datos y "train_frequency" indica que la Q-Network se entrena cada y pasos.

### 5. Cálculo de la pérdida y entrenamiento

Una vez que comienza la fase de aprendizaje, DQN selecciona periódicamente un **minibatch de experiencias aleatorias** del Replay Buffer.

La cantidad de experiencias está determinada por el hiperparámetro `batch_size`.

Cada experiencia contiene:

- $s_i$: estado inicial.
- $a_i$: acción ejecutada.
- $r_i$: recompensa recibida.
- $s'_i$: siguiente estado.
- $d_i$: indicador de si la transición terminó el episodio.

El objetivo de esta etapa es **comparar lo que predice la Q-Network con lo que debería predecir según Bellman**, para luego corregir sus pesos.

#### Paso A: calcular el objetivo de Bellman (TD Target)

Para cada experiencia, utilizamos la **Target Network** para estimar el valor de la mejor acción en el siguiente estado.

El objetivo se calcula como:

$$
\boxed{
y_i=r_i+\gamma(1-d_i)\max_{a'}Q(s'_i,a';\theta^-)
}
$$

#### Paso B: obtener la predicción de la Q-Network

Ahora ingresamos el **estado original** $s_i$ a la Q-Network.

La red devuelve un valor Q para cada acción posible, pero seleccionamos únicamente el correspondiente a la acción que realmente se ejecutó ($a_i$).

#### Paso C: calcular el error y la función de pérdida

Primero podemos calcular el **error de diferencia temporal (TD Error)**.

#### Paso D: actualizar los pesos de la Q-Network

Una vez calculada la pérdida, necesitamos modificar los parámetros de la red neuronal ($\theta$) para intentar reducirla.

Para eso utilizamos **backpropagation y un optimizador**, en nuestro caso Adam.

**Este es el momento en el que la Q-Network aprende:** sus parámetros cambian para intentar producir predicciones más cercanas a los objetivos de Bellman.

La Target Network no modifica sus pesos durante este proceso. Se actualiza periódicamente en la etapa 6.


**6. Actualización de la Target Network**

Periódicamente, se actualizan los parámetros de la red objetivo:

$$
\boxed{
\theta^-\leftarrow\tau\theta+(1-\tau)\theta^-
}
$$

Cuando $\tau=1$, se realiza una copia completa de los parámetros de la red principal.

El proceso se repite durante el entrenamiento.