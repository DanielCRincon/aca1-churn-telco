"""
Predicción de abandono de clientes (churn) en telecomunicaciones.
ACA 1 · Aprendizaje Automático · Especialización en Inteligencia Artificial · CUN

Archivos necesarios en la misma carpeta (se generan con el notebook):
    modelos_churn.joblib   modelos entrenados, umbrales y metadatos
    telco_churn_limpio.csv dataset limpio, para la pestaña de exploración
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn
import streamlit as st

BASE = Path(__file__).parent
st.set_page_config(page_title="Riesgo de abandono de clientes", layout="wide")

COLORES_MODELOS = {"Regresión logística": "#4C72B0", "Random Forest": "#55A868", "Red neuronal MLP": "#C44E52"}
COLOR_ABANDONO = "#DD8452"

# Etiquetas en español para los valores originales del dataset (los modelos usan los valores originales)
ES = {
    "Yes": "Sí", "No": "No", "Female": "Mujer", "Male": "Hombre",
    "DSL": "DSL", "Fiber optic": "Fibra óptica",
    "No internet service": "Sin internet", "No phone service": "Sin telefonía",
    "Month-to-month": "Mes a mes", "One year": "Un año", "Two year": "Dos años",
    "Electronic check": "Cheque electrónico", "Mailed check": "Cheque por correo",
    "Bank transfer (automatic)": "Transferencia bancaria (automática)",
    "Credit card (automatic)": "Tarjeta de crédito (automática)",
}
NOMBRES_VARIABLES = {
    "tenure": "Antigüedad", "Contract": "Contrato", "InternetService": "Tipo de internet",
    "MonthlyCharges": "Cargo mensual", "TotalCharges": "Total facturado", "PaymentMethod": "Medio de pago",
    "TechSupport": "Soporte técnico", "OnlineSecurity": "Seguridad en línea", "OnlineBackup": "Respaldo en línea",
    "DeviceProtection": "Protección de equipos", "StreamingTV": "TV en streaming",
    "StreamingMovies": "Películas en streaming", "PaperlessBilling": "Factura electrónica",
    "SeniorCitizen": "Adulto mayor", "Partner": "Tiene pareja", "Dependents": "Personas a cargo",
    "PhoneService": "Telefonía", "MultipleLines": "Líneas múltiples", "gender": "Género",
    "num_servicios": "Número de servicios", "cargo_promedio_hist": "Cargo promedio histórico",
    "variacion_cargo": "Variación del cargo", "pago_automatico": "Pago automático", "tiene_familia": "Tiene familia",
}
ADICIONALES = {
    "OnlineSecurity": "Seguridad en línea", "OnlineBackup": "Respaldo en línea",
    "DeviceProtection": "Protección de equipos", "TechSupport": "Soporte técnico",
    "StreamingTV": "TV en streaming", "StreamingMovies": "Películas en streaming",
}
SERVICIOS = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
             "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


def es(valor):
    return ES.get(valor, valor)


# Formato numérico en español: coma decimal y punto de miles
def pct(x, dec=1):
    return f"{x:.{dec}%}".replace(".", ",")


def num(x, dec=3):
    return f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def ajustar(fig):
    """Separadores decimales en español para las gráficas de Plotly."""
    fig.update_layout(separators=",.")
    return fig


# ---------------------------------------------------------------- Preparación (idéntica al notebook)
def crear_variables(df):
    """Variables derivadas; mismo código que la sección 7 del notebook."""
    df = df.copy()
    df["num_servicios"] = (df[SERVICIOS] == "Yes").sum(axis=1) + (df["InternetService"] != "No").astype(int)
    df["cargo_promedio_hist"] = np.where(df["tenure"] > 0,
                                         df["TotalCharges"] / df["tenure"].clip(lower=1),
                                         df["MonthlyCharges"])
    df["variacion_cargo"] = df["MonthlyCharges"] - df["cargo_promedio_hist"]
    df["pago_automatico"] = np.where(df["PaymentMethod"].str.contains("automatic"), "Yes", "No")
    df["tiene_familia"] = np.where((df["Partner"] == "Yes") | (df["Dependents"] == "Yes"), "Yes", "No")
    return df


def preparar(df, art):
    """Limpia y transforma un DataFrame con las columnas originales del dataset."""
    df = df.copy()
    if "customerID" in df.columns:
        df = df.set_index("customerID")
    df = df.drop(columns=["Churn"], errors="ignore")
    if pd.api.types.is_numeric_dtype(df["SeniorCitizen"]):
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    for c in df.select_dtypes(exclude="number").columns:
        df[c] = df[c].astype(str).str.strip()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    return crear_variables(df)[art["vars_numericas"] + art["vars_categoricas"]]


@st.cache_resource
def cargar_modelos():
    return joblib.load(BASE / "modelos_churn.joblib")


@st.cache_data
def cargar_datos():
    return pd.read_csv(BASE / "telco_churn_limpio.csv", index_col=0)


art = cargar_modelos()
datos = cargar_datos()
modelos, umbrales, mejor = art["modelos"], art["umbrales"], art["mejor_modelo"]
metricas = pd.DataFrame(art["metricas"]).T

# ---------------------------------------------------------------- Encabezado
st.title("Riesgo de abandono de clientes")
st.markdown(
    "Estima la probabilidad de que un cliente de telecomunicaciones cancele el servicio, "
    "comparando **tres modelos de aprendizaje automático**: regresión logística, Random Forest y una red neuronal MLP."
)
if sklearn.__version__ != art["version_sklearn"]:
    st.warning(f"Los modelos se entrenaron con scikit-learn {art['version_sklearn']} y esta app usa "
               f"{sklearn.__version__}. Fije la misma versión en requirements.txt.")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Clientes en el dataset", f"{len(datos):,}".replace(",", "."))
k2.metric("Tasa de abandono", pct(art["tasa_base"]))
k3.metric("Modelo recomendado", mejor)
k4.metric("AUC-ROC en prueba", num(metricas.loc[mejor, "AUC-ROC prueba"]))

tab_pred, tab_modelos, tab_datos, tab_lote = st.tabs(
    ["Predecir un cliente", "Comparar modelos", "Explorar datos", "Predicción por lotes"])

# ================================================================ 1. Predicción individual
with tab_pred:
    st.caption("Cambie los datos del cliente: la predicción se actualiza al instante.")
    c1, c2, c3 = st.columns(3)

    with c1:
        with st.container(border=True):
            st.markdown("**Perfil del cliente**")
            gender = st.radio("Género", ["Female", "Male"], format_func=es, horizontal=True)
            senior = st.radio("Adulto mayor", ["No", "Yes"], format_func=es, horizontal=True)
            partner = st.radio("Tiene pareja", ["No", "Yes"], format_func=es, horizontal=True)
            dependents = st.radio("Tiene personas a cargo", ["No", "Yes"], format_func=es, horizontal=True)

    with c2:
        with st.container(border=True):
            st.markdown("**Cuenta**")
            tenure = st.slider("Antigüedad (meses)", 0, 72, 3)
            contract = st.selectbox("Tipo de contrato", art["opciones"]["Contract"], format_func=es)
            payment = st.selectbox("Medio de pago", art["opciones"]["PaymentMethod"],
                                   index=art["opciones"]["PaymentMethod"].index("Electronic check"), format_func=es)
            paperless = st.radio("Factura electrónica", ["No", "Yes"], index=1, format_func=es, horizontal=True)
            monthly = st.slider("Cargo mensual (USD)", 18.0, 120.0, 85.0, step=0.5)
            total = round(tenure * monthly, 2)
            st.caption(f"Total facturado estimado: {num(total, 2)} USD (antigüedad × cargo mensual)")

    with c3:
        with st.container(border=True):
            st.markdown("**Servicios**")
            phone = st.radio("Telefonía", ["No", "Yes"], index=1, format_func=es, horizontal=True)
            multiple = (st.radio("Líneas múltiples", ["No", "Yes"], format_func=es, horizontal=True)
                        if phone == "Yes" else "No phone service")
            internet = st.selectbox("Internet", ["DSL", "Fiber optic", "No"], index=1,
                                    format_func=lambda v: "Sin internet" if v == "No" else es(v))
            if internet != "No":
                elegidos = st.multiselect("Servicios adicionales", list(ADICIONALES),
                                          default=["StreamingTV"], format_func=ADICIONALES.get)
                adicionales = {c: ("Yes" if c in elegidos else "No") for c in ADICIONALES}
            else:
                adicionales = {c: "No internet service" for c in ADICIONALES}
                st.caption("Sin internet: los servicios adicionales no aplican.")

    if phone == "No" and internet == "No":
        st.error("El cliente debe tener al menos telefonía o internet.")
    else:
        cliente = {"gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
                   "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple, "InternetService": internet,
                   **adicionales, "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
                   "MonthlyCharges": monthly, "TotalCharges": total}
        entrada = preparar(pd.DataFrame([cliente]), art)
        probs = {n: float(m.predict_proba(entrada)[0, 1]) for n, m in modelos.items()}
        votos = sum(probs[n] >= umbrales[n] for n in modelos)

        st.divider()
        st.subheader("Resultado")
        p = probs[mejor]
        if p >= umbrales[mejor]:
            nivel, mensaje = "Alto", st.error
        elif p >= art["tasa_base"]:
            nivel, mensaje = "Medio", st.warning
        else:
            nivel, mensaje = "Bajo", st.success

        r1, r2 = st.columns([1, 2])
        with r1:
            st.metric(f"Probabilidad de abandono ({mejor})", pct(p))
            mensaje(f"Riesgo **{nivel}** · {votos} de 3 modelos predicen que el cliente abandona.")
            st.caption(f"Alto: supera el umbral del modelo ({pct(umbrales[mejor], 0)}). "
                       f"Medio: supera la tasa promedio ({pct(art['tasa_base'], 0)}). Bajo: por debajo del promedio.")
        with r2:
            fig = go.Figure()
            for n, prob in probs.items():
                fig.add_bar(y=[n], x=[prob], orientation="h", marker_color=COLORES_MODELOS[n],
                            text=pct(prob), textposition="outside", showlegend=False)
                fig.add_scatter(y=[n], x=[umbrales[n]], mode="markers", showlegend=False,
                                marker=dict(symbol="line-ns", size=26, line=dict(width=3, color="black")),
                                hovertemplate=f"Umbral de {n}: {pct(umbrales[n], 0)}<extra></extra>")
            fig.update_layout(title="Probabilidad según cada modelo (línea negra: umbral de decisión)",
                              xaxis=dict(range=[0, 1.1], tickformat=".0%"), height=260,
                              margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(ajustar(fig))

        # Factores de riesgo observados en el análisis exploratorio y acción de retención sugerida
        reglas = [
            (contract == "Month-to-month", "Contrato mes a mes (abandona el 43 %)",
             "Ofrecer descuento por pasar a contrato de un año"),
            (tenure <= 12, "Cliente nuevo, 12 meses o menos (más de la mitad de los que se van)",
             "Llamada de bienvenida y seguimiento en los primeros meses"),
            (internet == "Fiber optic", "Internet de fibra óptica (abandona el 42 %)",
             "Revisar calidad del servicio y precio frente a la competencia"),
            (payment == "Electronic check", "Pago con cheque electrónico (abandona el 45 %)",
             "Incentivo por activar pago automático"),
            (internet != "No" and adicionales["TechSupport"] == "No", "Sin soporte técnico (abandona el 42 %)",
             "Ofrecer soporte técnico gratis por 3 meses"),
            (internet != "No" and adicionales["OnlineSecurity"] == "No", "Sin seguridad en línea (abandona el 42 %)",
             "Incluir seguridad en línea en el plan"),
            (senior == "Yes", "Adulto mayor (abandona el 42 %)", "Atención preferencial y plan simplificado"),
        ]
        activos = [(f, a) for cond, f, a in reglas if cond]
        with st.expander(f"Factores de riesgo del cliente ({len(activos)}) y acciones sugeridas", expanded=True):
            if activos:
                st.dataframe(pd.DataFrame(activos, columns=["Factor de riesgo", "Acción sugerida"]),
                             hide_index=True)
            else:
                st.write("El cliente no tiene ninguno de los factores de riesgo principales del análisis exploratorio.")
            st.caption("Tasas calculadas sobre los 7.043 clientes del dataset (análisis exploratorio del notebook).")

# ================================================================ 2. Comparación de modelos
with tab_modelos:
    st.markdown("Métricas sobre el **conjunto de prueba** (20 % de los clientes, que ningún modelo vio en el entrenamiento). "
                "*Recall*: porcentaje de los clientes que abandonan que el modelo detecta.")
    columnas = ["AUC-ROC (CV)", "AUC-ROC prueba", "PR-AUC prueba", "Exactitud", "Precisión", "Recall", "F1", "Umbral"]
    st.dataframe(metricas[columnas].style.format(num).highlight_max(
        subset=["AUC-ROC prueba", "PR-AUC prueba", "Recall", "F1"], color="#d6e6f5"))

    a, b = st.columns(2)
    with a:
        largo = (metricas[["AUC-ROC prueba", "PR-AUC prueba", "Recall", "F1"]]
                 .reset_index(names="Modelo").melt(id_vars="Modelo", var_name="Métrica", value_name="Valor"))
        fig = px.bar(largo, x="Métrica", y="Valor", color="Modelo", barmode="group", text_auto=".2f",
                     color_discrete_map=COLORES_MODELOS, title="Comparación de métricas")
        fig.update_layout(yaxis_range=[0, 1], legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(ajustar(fig))
    with b:
        imp = pd.DataFrame(art["importancias"])
        top = imp.mean(axis=1).sort_values(ascending=False).index[:10]
        largo = (imp.loc[top].rename(index=NOMBRES_VARIABLES).reset_index(names="Variable")
                 .melt(id_vars="Variable", var_name="Modelo", value_name="Importancia"))
        fig = px.bar(largo, y="Variable", x="Importancia", color="Modelo", barmode="group", orientation="h",
                     color_discrete_map=COLORES_MODELOS, title="Variables más importantes (caída del AUC-ROC al desordenarlas)")
        fig.update_layout(yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=-0.2), height=480)
        st.plotly_chart(ajustar(fig))
    st.info("Los tres modelos quedan prácticamente empatados (diferencia de AUC-ROC menor a 0,01). "
            "El modelo recomendado es el de mejor AUC-ROC en validación cruzada; la regresión logística es la más fácil de explicar.")

# ================================================================ 3. Exploración de datos
with tab_datos:
    f1, f2 = st.columns(2)
    contratos = f1.multiselect("Contrato", art["opciones"]["Contract"], default=art["opciones"]["Contract"], format_func=es)
    internets = f2.multiselect("Internet", art["opciones"]["InternetService"], default=art["opciones"]["InternetService"],
                               format_func=lambda v: "Sin internet" if v == "No" else es(v))
    filtro = datos[datos["Contract"].isin(contratos) & datos["InternetService"].isin(internets)]
    if filtro.empty:
        st.warning("No hay clientes con ese filtro.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Clientes", f"{len(filtro):,}".replace(",", "."))
        dif = filtro["Churn"].mean() - art["tasa_base"]
        m2.metric("Tasa de abandono", pct(filtro["Churn"].mean()),
                  delta=(f"{'+' if dif > 0 else ''}{pct(dif)} vs. total" if abs(dif) >= 0.0005 else None),
                  delta_color="inverse")
        m3.metric("Cargo mensual mediano", f"{num(filtro['MonthlyCharges'].median(), 1)} USD")

        vista = filtro.assign(Abandona=filtro["Churn"].map({0: "No", 1: "Sí"}))
        g1, g2 = st.columns(2)
        with g1:
            fig = px.histogram(vista, x="tenure", color="Abandona", barmode="overlay", nbins=36,
                               color_discrete_map={"No": "#4C72B0", "Sí": COLOR_ABANDONO},
                               labels={"tenure": "Antigüedad (meses)"}, title="Antigüedad de los clientes")
            fig.update_layout(yaxis_title="Clientes")
            st.plotly_chart(ajustar(fig))
        with g2:
            tasa = (vista.groupby("PaymentMethod")["Churn"].mean().sort_values().rename(index=es)
                    .reset_index(name="Tasa de abandono"))
            fig = px.bar(tasa, x="Tasa de abandono", y="PaymentMethod", orientation="h", text_auto=".0%",
                         color_discrete_sequence=[COLOR_ABANDONO], title="Tasa de abandono por medio de pago",
                         labels={"PaymentMethod": ""})
            fig.update_layout(xaxis_tickformat=".0%")
            st.plotly_chart(ajustar(fig))
        fig = px.scatter(vista.sample(min(len(vista), 2500), random_state=42), x="tenure", y="MonthlyCharges",
                         color="Abandona", opacity=0.6, color_discrete_map={"No": "#4C72B0", "Sí": COLOR_ABANDONO},
                         labels={"tenure": "Antigüedad (meses)", "MonthlyCharges": "Cargo mensual (USD)"},
                         title="Antigüedad vs. cargo mensual (los que abandonan se concentran arriba a la izquierda)")
        st.plotly_chart(ajustar(fig))

# ================================================================ 4. Predicción por lotes
with tab_lote:
    st.markdown("Suba un CSV con las mismas columnas del dataset original para calcular el riesgo de muchos clientes a la vez. "
                "La columna `customerID` es opcional; si el archivo trae `Churn`, se ignora.")
    plantilla = datos.drop(columns="Churn").head(20).reset_index()
    st.download_button("Descargar plantilla de ejemplo (20 clientes)", plantilla.to_csv(index=False).encode("utf-8"),
                       file_name="plantilla_clientes.csv", mime="text/csv")
    archivo = st.file_uploader("Archivo CSV", type="csv")
    if archivo is not None:
        lote = pd.read_csv(archivo)
        requeridas = [c for c in datos.columns if c != "Churn"]
        faltan = [c for c in requeridas if c not in lote.columns]
        if faltan:
            st.error(f"Faltan columnas: {', '.join(faltan)}")
        else:
            x = preparar(lote, art)
            salida = pd.DataFrame(index=x.index)
            for n, m in modelos.items():
                salida[f"Prob. {n}"] = m.predict_proba(x)[:, 1]
            salida["Riesgo"] = np.where(salida[f"Prob. {mejor}"] >= umbrales[mejor], "Alto",
                                        np.where(salida[f"Prob. {mejor}"] >= art["tasa_base"], "Medio", "Bajo"))
            salida = salida.sort_values(f"Prob. {mejor}", ascending=False)
            conteo = salida["Riesgo"].value_counts()
            n1, n2, n3 = st.columns(3)
            n1.metric("Riesgo alto", int(conteo.get("Alto", 0)))
            n2.metric("Riesgo medio", int(conteo.get("Medio", 0)))
            n3.metric("Riesgo bajo", int(conteo.get("Bajo", 0)))
            st.dataframe(salida.style.format({c: pct for c in salida.columns if c.startswith("Prob.")}))
            st.download_button("Descargar resultados", salida.to_csv().encode("utf-8"),
                               file_name="riesgo_abandono.csv", mime="text/csv")

st.divider()
st.caption("Datos: IBM, *Telco Customer Churn* (empresa ficticia, 7.043 clientes). "
           "ACA 1 · Aprendizaje Automático · Especialización en Inteligencia Artificial · CUN · 2026.")
