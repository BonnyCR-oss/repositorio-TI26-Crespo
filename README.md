# Proyecto ML — Predicción de Demanda de Transporte Público (Escenario N.º 10)

**Asignatura:** LI22 - Proyecto ML + Exposición (Universidad del Valle)  
**Estudiante:** Bonny Alberto Crespo Romero  
**Escenario N.º 10:** Predicción de demanda de transporte público  

## Descripción general
Este proyecto integra tres enfoques complementarios de Machine Learning aplicados a la demanda horaria de transporte público urbano en buses de Nueva York (MTA, 2024), enriquecida con variables meteorológicas oficiales:

1. **Aprendizaje Supervisado — Árboles de Decisión (Regresión):** Estimación de pasajeros por ruta y horario a partir de variables temporales, estacionales, operativas y climáticas.
2. **Aprendizaje No Supervisado — Clustering Jerárquico:** Agrupamiento de rutas de bus según sus patrones de demanda horaria, estacional y de fin de semana, representado mediante dendrogramas y perfilamiento de grupos.
3. **Aprendizaje por Refuerzo — Multi-Armed Bandits:** Simulador interactivo de asignación de flota de vehículos entre estrategias de distribución de rutas según la demanda real observada, comparando políticas $\varepsilon$-greedy, UCB1 y Thompson Sampling.

## Fuentes de datos
* **MTA Bus Hourly Ridership: 2020–2024** — Portal de Datos Abiertos del Estado de Nueva York (`data.ny.gov`, dataset ID `kv7t-n8in`).
* **Open-Meteo Historical Weather API (ERA5/NOAA)** — Registros meteorológicos horarios de Nueva York para 2024.

## Estructura del repositorio
```text
repositorio-TI26-Crespo/
├── README.md
├── requirements.txt
├── scripts/
│   └── download_dataset.py
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_supervised_model.ipynb
│   ├── 04_unsupervised_model.ipynb
│   ├── 05_reinforcement_learning.ipynb
│   └── 06_model_comparison.ipynb
└── docs/
    ├── informe_final.pdf
    └── presentacion.pdf
```

## Reproducibilidad
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_dataset.py
```
