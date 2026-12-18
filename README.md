# Riesgo de abandono de clientes (churn) en telecomunicaciones

Proyecto ACA 1 · Aprendizaje Automático · Especialización en Inteligencia Artificial · CUN · 2026
Integrantes: *(completar)*

Predice qué clientes de una empresa de telecomunicaciones tienen mayor probabilidad de cancelar el servicio, comparando tres modelos: **regresión logística**, **Random Forest** y una **red neuronal MLP**. Incluye una app interactiva en Streamlit.

- **App:** *(enlace de Streamlit Community Cloud)*
- **Video de sustentación:** *(enlace de YouTube)*

## Resultados (conjunto de prueba, 1.409 clientes)

| Modelo | AUC-ROC | Recall | F1 |
|---|---|---|---|
| Regresión logística | 0,84 | 0,71 | 0,62 |
| Random Forest | 0,84 | 0,72 | 0,63 |
| Red neuronal MLP | 0,84 | 0,77 | 0,63 |

Contactando al 20 % de clientes con mayor riesgo se detecta cerca de la mitad de los abandonos. Las cifras exactas están en el notebook.

## Archivos

| Archivo | Contenido |
|---|---|
| `ACA1_Telco_Churn.ipynb` | Notebook completo: calidad de datos, EDA, limpieza, ingeniería de variables, entrenamiento y comparación de los 3 modelos, exportación |
| `app.py` | App de Streamlit: predicción individual, comparación de modelos, exploración de datos y predicción por lotes |
| `modelos_churn.joblib` | Modelos entrenados, umbrales de decisión y metadatos (generado por el notebook) |
| `telco_churn_limpio.csv` | Dataset limpio (generado por el notebook) |
| `requirements.txt` | Librerías con la versión de scikit-learn usada en el entrenamiento |

## Ejecutar localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Referencias

IBM. (2019). *Telco customer churn* [Conjunto de datos]. GitHub. https://github.com/IBM/telco-customer-churn-on-icp4d

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
