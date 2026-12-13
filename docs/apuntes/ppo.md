
# Fundamentos de PPO

### ¿Qué es PPO?

**Proximal Policy Optimization (PPO)** es un algoritmo de aprendizaje por refuerzo que aprende a mejorar directamente la política utilizada por un agente para seleccionar acciones.

La diferencia fundamental está en cómo aprendemos a tomar decisiones.

- **DQN:** aprende el valor esperado de cada acción y selecciona la de mayor valor.
- **PPO:** aprende directamente una distribución de probabilidades sobre las acciones.

PPO utiliza una arquitectura Actor-Critic, que combina el aprendizaje de la política con la estimación del valor de los estados.

---

### Diferencia entre Value-Based y Policy-Based

#### DQN: Value-Based

DQN aprende una función de valor de acción:

$$
Q(s,a;\theta)
$$

Esta función estima el retorno futuro descontado de ejecutar cada acción.
Cuando explota su conocimiento, DQN selecciona:

$$
a^*=\arg\max_a Q(s,a;\theta)
$$

Durante el entrenamiento, utiliza epsilon-greedy para incorporar exploración.

#### PPO: Policy-Based

PPO aprende una política parametrizada:

$$
\boxed{\pi_\theta(a|s)}
$$

Donde $\theta$ representa los parámetros de la red neuronal que define la política.

En lugar de devolver valores Q, la red del Actor genera una distribución de probabilidades.

Por ejemplo:

| Acción | Probabilidad |
|---|---|
| Izquierda | 0.20 |
| Sin empuje | 0.10 |
| Derecha | 0.70 |

El agente puede seleccionar cualquiera de las tres acciones, de acuerdo con esas probabilidades.

---

### ¿Qué significa que PPO sea on-policy?

Esta es otra diferencia fundamental respecto de DQN.

**DQN es off-policy.**
**PPO es on-policy.**

Entrena principalmente con experiencias recopiladas utilizando la política actual, antes de actualizarla.

**La diferencia con DQN es que PPO reutiliza temporalmente las experiencias de la política reciente, mientras que DQN mantiene una memoria histórica de transiciones.**

---


## Arquitectura Actor-Critic

### ¿Qué es Actor-Critic?

PPO utiliza una arquitectura denominada **Actor-Critic**, que combina dos componentes con responsabilidades diferentes:

- **Actor:** aprende la política, es decir, qué acciones conviene ejecutar.
- **Critic:** aprende a estimar qué tan favorable es el estado actual.

Ambos trabajan conjuntamente durante el entrenamiento.
La idea es que el Actor aprenda a tomar mejores decisiones utilizando información proporcionada por el Critic.

En términos matemáticos:

**Actor:**

$$
\boxed{\pi_\theta(a|s)}
$$

Representa la probabilidad de seleccionar la acción $a$ en el estado $s$.

**Critic:**

$$
\boxed{V_\phi(s)}
$$

Estima el retorno futuro esperado desde el estado $s$, siguiendo la política actual.

Donde:

- $\theta$: parámetros del Actor.
- $\phi$: parámetros del Critic.

En nuestra implementación, cada componente tiene su propia red neuronal.

---

### Actor: la red que toma decisiones

El Actor recibe el estado de MountainCar:

$$
s=(x,v)
$$

Y genera tres valores llamados **logits**, que permiten construir una distribución de probabilidades sobre las acciones.

Por ejemplo:

$$
\pi_\theta(a|s)=[0.2,0.1,0.7]
$$

Esto significa:

| Acción | Probabilidad |
|---|---|
| Izquierda | 20% |
| Sin empuje | 10% |
| Derecha | 70% |

El agente selecciona una acción mediante muestreo de esta distribución.

A diferencia de DQN, **el Actor no predice valores Q**, sino una política que determina con qué probabilidad se selecciona cada acción.

Su objetivo es aprender a asignar mayor probabilidad a las acciones que producen mejores resultados.

---

### Critic: la red que evalúa estados

El Critic también recibe el estado:

$$
s=(x,v)
$$

Pero devuelve un único valor:

$$
\boxed{V_\phi(s)}
$$

Este valor representa una estimación del retorno futuro descontado desde ese estado.

Por ejemplo:

$$
V_\phi(s)=-120
$$

Esto significa que, según la estimación del Critic, el agente obtendría un retorno futuro descontado de aproximadamente -120 si continuara siguiendo la política actual.

El Critic no selecciona acciones directamente.

Su función principal es proporcionar una referencia para evaluar si las acciones ejecutadas produjeron resultados mejores o peores de lo esperado.

---

### ¿Cómo trabajan juntos el Actor y el Critic?

Supongamos que el auto se encuentra en:

$$
s=(-0.5,0.01)
$$

El Actor genera una distribución:

$$
\pi_\theta(a|s)=[0.2,0.1,0.7]
$$

El agente selecciona la acción derecha.

Mientras tanto, el Critic estima:

$$
V_\phi(s)=-120
$$

Después de ejecutar la acción y analizar la trayectoria, el algoritmo estima que el retorno desde ese estado fue:

$$
\hat{R}_t=-100
$$

Podemos comparar ambos valores:

$$
\hat{A}_t=\hat{R}_t-V_\phi(s_t)
$$

$$
\hat{A}_t=-100-(-120)
$$

$$
\boxed{\hat{A}_t=20}
$$

Esta diferencia se denomina **ventaja estimada (Advantage)**.

Como es positiva, indica que el resultado fue mejor de lo que estimaba el Critic.

Por lo tanto, el Actor recibe una señal para aumentar la probabilidad de la acción ejecutada.

Si la ventaja fuera negativa, recibiría una señal para reducir su probabilidad.



## Policy Gradient y función de ventaja

### ¿Cómo aprende el Actor?

Como queremos maximizar $J(\theta)$, necesitamos calcular cómo cambia el retorno esperado cuando modificamos los parámetros del Actor.

Para eso utilizamos **Policy Gradient**.

---

### ¿Qué es Policy Gradient?

Policy Gradient es una familia de métodos que utilizan gradientes para mejorar directamente una política parametrizada.

---

### ¿Qué es la función de ventaja?

La función de ventaja (*Advantage Function*) compara el valor de una acción con el valor promedio esperado del estado.

Se define como:

$$
\boxed{
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)
}
$$

Donde:

- $Q^\pi(s,a)$: retorno esperado al ejecutar la acción y continuar siguiendo la política.
- $V^\pi(s)$: retorno esperado desde ese estado siguiendo la política.

Por lo tanto, la ventaja responde:

> ¿Esta acción es mejor o peor que lo que normalmente esperamos obtener desde este estado?

Su interpretación es:

| Ventaja | Significado | Efecto buscado |
|---|---|---|
| $A>0$ | Acción mejor que lo esperado | Aumentar su probabilidad |
| $A<0$ | Acción peor que lo esperado | Disminuir su probabilidad |
| $A=0$ | Acción equivalente a lo esperado | No favorecerla ni penalizarla |

---

### ¿Cómo se utiliza la ventaja para actualizar la política?

La expresión de Policy Gradient puede reformularse utilizando la ventaja:

$$
\boxed{
\nabla_\theta J(\theta)=
\mathbb{E}
\left[
\nabla_\theta\log\pi_\theta(a_t|s_t)
A^\pi(s_t,a_t)
\right]
}
$$

---

### 1.3.6. ¿Qué papel cumple el Critic en este proceso?

El Critic aprende una función:

$$
V_\phi(s)
$$

Que estima el retorno esperado desde cada estado.
Su función es proporcionar una referencia para calcular las ventajas.

### Diferencia entre Policy Gradient y PPO

Es importante distinguir ambos conceptos.

**Policy Gradient** es el enfoque general que permite optimizar directamente una política utilizando gradientes.

**PPO** es un algoritmo específico que utiliza Policy Gradient, pero incorpora mecanismos para evitar que la política cambie demasiado durante una actualización.