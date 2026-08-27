# Space Invaders con Deep Q-Learning (DQN)

Agente de aprendizaje por refuerzo entrenado para jugar a **Space Invaders** (Arcade Learning Environment / Gymnasium), implementado desde cero con TensorFlow/Keras. Se implementó un DQN base y tres propuestas de mejora, comparando su rendimiento bajo las limitaciones de cómputo de Google Colab gratuito.

**Objetivo del ejercicio:** superar una recompensa media de 20 puntos, con reward clipping, durante más de 100 episodios consecutivos en modo test.

Trabajo en equipo — Máster en Inteligencia Artificial (VIU):

- Carmen Carrera Rodríguez
- Inés Pastor Espinosa
- Sara Mesa Rodríguez
- Nerea Comesaña Pereira

## Qué se implementó

Un agente DQN completo construido desde cero (sin librerías de RL de alto nivel como keras-rl2): replay buffer, política ε-greedy con decaimiento lineal, red objetivo (*target network*) y reward clipping. Sobre esa base se compararon cuatro variantes:

- **Baseline** — DQN vanilla, arquitectura CNN estándar (inspirada en Mnih et al., 2015).
- **Propuesta 1 — Double DQN**: mismo modelo, cambia el cálculo del objetivo de entrenamiento para reducir la sobreestimación del valor Q.
- **Propuesta 2 — Dueling DQN**: separa la estimación del valor del estado *V(s)* y la ventaja de cada acción *A(s,a)* (Wang et al., 2016).
- **Propuesta 3 — CNN ligera**: reduce filtros y tamaño de capas para estudiar el compromiso entre rendimiento y coste de entrenamiento.

El preprocesamiento incluye conversión a escala de grises, redimensionado a 84×84 y *frame stacking* de 4 frames para que la red perciba movimiento.

## Resultados

Evaluación sobre 100 episodios completos en modo test (ε=0.05):

| Modelo | Recompensa media |
|---|---|
| Baseline (DQN vanilla) | 95.8 |
| **Dueling DQN** | **228.9** |

**Dueling DQN fue la variante con mejor rendimiento**, más que duplicando la recompensa media del baseline — confirma que separar la estimación del valor del estado de la ventaja de cada acción aprovecha mejor el presupuesto de pasos de entrenamiento disponible. Las cuatro variantes superaron el requisito mínimo del ejercicio.

Recompensa por episodio durante el entrenamiento:

![Recompensa durante el entrenamiento](results/recompensa_entrenamiento.png)

Eficiencia — recompensa de test frente a tiempo de entrenamiento (clave dado el límite de GPU gratuita de Colab):

![Eficiencia frente a tiempo de entrenamiento](results/eficiencia_tiempo.png)

## Contenido del repositorio

- [`Proyecto_final_v0.ipynb`](./Proyecto_final_v0.ipynb) — notebook completo: instalación, preprocesamiento, arquitecturas, entrenamiento, evaluación y análisis de resultados.
- `weights.weights.h5` — pesos del mejor modelo entrenado (Dueling DQN).
- `results/` — gráficas de resultados exportadas del notebook.

## Cómo ejecutarlo

Pensado para ejecutarse en Google Colab (usa `gymnasium[atari]`, `ale-py` y TensorFlow/Keras preinstalados en Colab). Si se ejecuta en local, instalar esas mismas dependencias y montar/ajustar las rutas de guardado de checkpoints que en el notebook apuntan a Google Drive.
