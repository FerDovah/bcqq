# Proyecto Aprendizaje por Refuerzo

Este repositorio contiene el código fuente desarrollado como parte del proyecto de la asignatura Aprendizaje por Refuerzo: **"Hibridación cuántica aplicada al aprendizaje por refuerzo offline"**.

Puedes consultar la memoria completa del trabajo en el archivo [PDF](Hibridacion-cuantica-aplicada-al-aprendizaje-por-refuerzo-offline.pdf) incluido.

Los autores del trabajo son:
- Fernando Revillas González (100561670@alumnos.uc3m.es)
- Juan Carlos Estefanía Ovejero (100566197@alumnos.uc3m.es)
- Manuel Grijuela Muñoz (100563705@alumnos.uc3m.es)

## Descripción General
El objetivo de este proyecto es explorar la integración de la computación cuántica en algoritmos de aprendizaje por refuerzo (RL), enfocándose específicamente en escenarios offline (Batch RL). El repositorio incluye implementaciones para:
- **DQN Clásica** (Online y Offline/BCQ)
- **DQN Cuántica** (Online y Offline/BCQQ)
- Herramientas para generación de datasets en entornos _Gymnasium_.

**Disclaimer**: La parte de entrenamiento online está basada en el código de Skolik et al. disponible en [https://github.com/askolik/quantum_agents](https://github.com/askolik/quantum_agents).

## Instalación

Se requiere tener instalado *__Python 3.11__* en el sistema o disponer de un entorno virtual con *__Python 3.11__*. Además es necesario disponer del paquete *__Poetry__*.

Para instalar las dependencias se empleará el siguiente comando:
```bash
poetry install --no-root
```

## Ejecución
El proyecto está compuesto por 5 scripts ejecutables encargados de las siguientes funciones:
1. Entrenamiento de una DQN clásica online
2. Generación de datasets de interacciones con un entorno de _Gymnasium_
3. Entrenamiento de una DQN clásica offline (_discrete BCQ_)
4. Entrenamiento de una DQN cuántica online
5. Entrenamiento de una DQN cuántica offline (_discrete BCQQ_)

### 1. Entrenamiento de una DQN clásica online
Se pueden configurar los hiperparámetros de la red y del entrenamiento y las carpetas de guardado en el script `run_classical.py`.

Para entrenar la DQN se emplea el siguiente comando:
```bash
poetry run python run_classical.py --hyper <índice_hiperparámetros>
```

Para probar un modelo entrenado se empleará el siguiente comando:
```bash
poetry run python run_classical.py --hyper <índice_hiperparámetros> --test
```

### 2. Generación de datasets de interacciones con un entorno de _Gymnasium_
Para generar los datasets se empleará el siguiente comando:
```bash
poetry run python generate_dataset.py --model_path <ruta_modelo.h5> --samples <tamaño_dataset>
```

### 3. Entrenamiento de una DQN clásica offline (_discrete BCQ_)
Para entrenar la DQN se empleará el siguiente comando:
```bash
poetry run python run_bcq_classical.py --dataset <ruta_dataset.pkl> --epochs <epocas_entrenamiento>
```

Para probar la DQN entrenada se empleará el siguiente comando:
```bash
poetry run python run_bcq_classical.py --test
```

### 4. Entrenamiento de una DQN cuántica online
Se pueden configurar los hiperparámetros de la red y del entrenamiento y las carpetas de guardado en el script `run_quantum.py`.

Para entrenar la DQN se emplea el siguiente comando:
```bash
poetry run python run_quantum.py --hyper <índice_hiperparámetros>
```

Para probar un modelo entrenado se empleará el siguiente comando:
```bash
poetry run python run_quantum.py --hyper <índice_hiperparámetros> --test
```

### 5. Entrenamiento de una DQN cuántica offline (_discrete BCQQ_)
Para entrenar la DQN se empleará el siguiente comando:
```bash
poetry run python run_bcq_quantum.py --dataset <ruta_dataset.pkl> --epochs <epocas_entrenamiento> --batch_size <batch_size>
```

Para probar la DQN entrenada se empleará el siguiente comando:
```bash
poetry run python run_bcq_quantum.py --test
```