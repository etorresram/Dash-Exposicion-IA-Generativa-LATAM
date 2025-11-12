import numpy as np
import pandas as pd
from dash import Dash, dcc, html, Input, Output
import plotly.express as px
import plotly.graph_objs as go

# ------------------------------------------------------------
# 0) Cargar datos
# ------------------------------------------------------------
df_total = pd.read_csv("df_total.csv")

# Asegurar columna 'weight'
if "weight" not in df_total.columns:
    df_total["weight"] = 1.0

# Normalizar nombres clave si vienen con mayúsculas
if "country" not in df_total.columns and "Country" in df_total.columns:
    df_total = df_total.rename(columns={"Country": "country"})

# Crear iso3 si falta
if "iso3" not in df_total.columns:
    country_to_iso3 = {
        # Con variantes comunes en ES/EN
        "Argentina": "ARG", "Bolivia": "BOL", "Estado Plurinacional de Bolivia": "BOL",
        "Brasil": "BRA", "Brazil": "BRA",
        "Chile": "CHL",
        "Colombia": "COL",
        "Costa Rica": "CRI",
        "Cuba": "CUB",
        "República Dominicana": "DOM", "Dominican Republic": "DOM",
        "Ecuador": "ECU",
        "El Salvador": "SLV",
        "Guatemala": "GTM",
        "Honduras": "HND",
        "México": "MEX", "Mexico": "MEX",
        "Nicaragua": "NIC",
        "Panamá": "PAN", "Panama": "PAN",
        "Paraguay": "PRY",
        "Perú": "PER", "Peru": "PER",
        "Uruguay": "URY",
        "Venezuela": "VEN",
        "Barbados": "BRB",
    }
    if "country" in df_total.columns:
        df_total["iso3"] = df_total["country"].map(country_to_iso3)
    else:
        df_total["iso3"] = np.nan  # fallback

# ------------------------------------------------------------
# 1) Etiquetas de variables categóricas (df_total)
# ------------------------------------------------------------
gender_map = {1: "Hombre", 2: "Mujer"}
age_group_map = {1: "15-24", 2: "25-45", 3: "46-64"}
education_map = {
    2: "Primaria",
    3: "Secundaria",
    4: "Superior técnica",
    5: "Superior universitaria",
    6: "Postgrado",
}
formal_map = {1: "Formal", 0: "Informal"}
q_income_map = {
    1: "Quintil 1",
    2: "Quintil 2",
    3: "Quintil 3",
    4: "Quintil 4",
    5: "Quintil 5",
}

metric_label_map = {
    "gpt4_rubric1_alpha": "Exposición directa (alfa)",
    "gpt4_rubric1_beta": "Exposición aumentada (beta)",
    "gpt4_rubric1_gamma": "Exposición total (gamma)",
}

# ------------------------------------------------------------
# 2) Limpieza de variable de quintil
# ------------------------------------------------------------
if "q_income" in df_total.columns:
    if df_total["q_income"].dtype == "object":
        df_total["q_income_clean"] = (
            df_total["q_income"]
            .astype(str)
            .str.upper()
            .str.replace("Q", "", regex=False)
            .str.extract(r"(\d+)")
        )
        df_total["q_income_clean"] = pd.to_numeric(
            df_total["q_income_clean"], errors="coerce"
        )
    else:
        df_total["q_income_clean"] = df_total["q_income"]
else:
    df_total["q_income_clean"] = np.nan

# ------------------------------------------------------------
# 3) Construir result_df para cada métrica (matrices 1..100 x países)
# ------------------------------------------------------------
def build_result_df(metric_col: str) -> pd.DataFrame:
    if "country" not in df_total.columns or metric_col not in df_total.columns:
        return pd.DataFrame({"index": np.arange(1, 101)})

    temp = df_total.copy()

    # Normalizar a 0–100
    exposure = pd.to_numeric(temp[metric_col], errors="coerce").astype(float)
    exposure_max = exposure.max()
    if pd.isna(exposure_max) or exposure_max == 0:
        temp["exposure_normalized"] = 0.0
    else:
        temp["exposure_normalized"] = (exposure / exposure_max) * 100

    countries = temp["country"].dropna().unique()
    exposure_levels = np.arange(1, 101)  # 1..100
    result_data = []

    for country in countries:
        country_data = temp[temp["country"] == country]
        weights = pd.to_numeric(country_data["weight"], errors="coerce").fillna(0).to_numpy(dtype=float)
        exposure_values = pd.to_numeric(country_data["exposure_normalized"], errors="coerce").fillna(0).to_numpy(dtype=float)

        total_w = weights.sum()
        if total_w == 0:
            percentages = [0.0] * len(exposure_levels)
        else:
            percentages = []
            for level in exposure_levels:
                mask = exposure_values >= level
                pct = (weights[mask].sum() / total_w) * 100
                percentages.append(pct)

        result_data.append(percentages)

    df_res = pd.DataFrame(result_data, columns=exposure_levels, index=countries).T
    df_res.index.name = "Exposición (%)"

    # Pasar índice a columna 'index' para el interpolador
    df_res = df_res.reset_index().rename(columns={"Exposición (%)": "index"})
    df_res["index"] = pd.to_numeric(df_res["index"], errors="coerce")
    df_res = df_res.sort_values("index").reset_index(drop=True)
    return df_res

# Crear matrices por métrica
result_df_alpha = build_result_df("gpt4_rubric1_alpha")
result_df_beta  = build_result_df("gpt4_rubric1_beta")
result_df_gamma = build_result_df("gpt4_rubric1_gamma")

metric_result_map = {
    "gpt4_rubric1_alpha": result_df_alpha,
    "gpt4_rubric1_beta":  result_df_beta,
    "gpt4_rubric1_gamma": result_df_gamma,
}

# Slider: siempre 0–100
min_count, max_count = 0, 100

# ------------------------------------------------------------
# 4) Interpolación de exposición
# ------------------------------------------------------------
def interpolate_shares(thr: float, result_df: pd.DataFrame):
    if "index" not in result_df.columns:
        return {}
    counts = result_df["index"].to_numpy(dtype=float)
    country_cols = [c for c in result_df.columns if c != "index"]
    shares = {}

    for c in country_cols:
        y = pd.to_numeric(result_df[c], errors="coerce").fillna(0).to_numpy(dtype=float)

        if thr <= counts.min():
            shares[c] = 100.0
            continue
        if thr >= counts.max():
            shares[c] = 0.0
            continue

        i = np.searchsorted(counts, thr, side="left")

        if i < len(counts) and counts[i] == thr:
            shares[c] = float(y[i])
            continue

        x0, x1 = counts[i - 1], counts[i]
        y0, y1 = y[i - 1], y[i]

        if x1 == x0:
            shares[c] = float(y0)
        else:
            t = (thr - x0) / (x1 - x0)
            shares[c] = float(y0 + t * (y1 - y0))

    return shares

# ------------------------------------------------------------
# 5) Helpers de gráficos
# ------------------------------------------------------------
def _ensure_and_filter(df, group_col, value_col):
    if group_col not in df.columns or value_col not in df.columns:
        return pd.DataFrame(columns=[group_col, value_col, "weight"])
    tmp = df[[group_col, value_col, "weight"]].copy()
    tmp = tmp[tmp[group_col].notna() & tmp[value_col].notna()]
    return tmp

def make_weighted_bar(df_country, group_col, label_map, title, xaxis_title, value_col, yaxis_title):
    tmp = _ensure_and_filter(df_country, group_col, value_col)
    if tmp.empty:
        fig = px.bar(title=f"{title} (sin datos)")
        fig.update_layout(template="plotly_white")
        return fig

    if np.issubdtype(tmp[group_col].dtype, np.number):
        tmp[group_col] = tmp[group_col].astype(int)

    tmp = tmp[tmp[group_col].isin(label_map.keys())]
    if tmp.empty:
        fig = px.bar(title=f"{title} (sin datos)")
        fig.update_layout(template="plotly_white")
        return fig

    grp = (
        tmp.groupby(group_col)
        .apply(lambda g: np.average(g[value_col], weights=g["weight"]))
        .reset_index(name="mean_exposure")
    )
    grp["label"] = grp[group_col].map(label_map)
    grp = grp.sort_values(group_col)

    fig = px.bar(grp, x="label", y="mean_exposure", text="mean_exposure", title=title)
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig.update_layout(
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        uniformtext_minsize=10,
        uniformtext_mode="hide",
        template="plotly_white",
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig

def make_weighted_bar_topk(df_country, group_col, title, value_col, xaxis_title, yaxis_title, k=25, bar_color=None):
    tmp = _ensure_and_filter(df_country, group_col, value_col)
    if tmp.empty:
        fig = px.bar(title=f"{title} (sin datos)")
        fig.update_layout(template="plotly_white")
        return fig

    grp = (
        tmp.groupby(group_col)
        .apply(lambda g: np.average(g[value_col], weights=g["weight"]))
        .reset_index(name="mean_exposure")
    ).sort_values("mean_exposure", ascending=False).head(k)

    fig = px.bar(grp, x="mean_exposure", y=group_col, orientation="h", text="mean_exposure", title=title)
    if bar_color is not None:
        fig.update_traces(marker_color=bar_color)

    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig.update_layout(
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        uniformtext_minsize=8,
        uniformtext_mode="hide",
        template="plotly_white",
        margin=dict(l=160, r=20, t=60, b=40),
    )
    return fig

# ------------------------------------------------------------
# 6) Lista de países
# ------------------------------------------------------------
if "country" in df_total.columns:
    country_list = df_total["country"].dropna().drop_duplicates().sort_values().tolist()
else:
    country_list = []

# ------------------------------------------------------------
# 7) Crear app Dash
# ------------------------------------------------------------
app = Dash(__name__)
server = app.server  # útil para despliegue (Heroku/Render)
app.title = "Exposición a la IA generativa en América Latina"

app.layout = html.Div(
    style={
        "backgroundColor": "#0f172a",
        "minHeight": "100vh",
        "padding": "20px",
        "fontFamily": "system-ui, -apple-system, Segoe UI, Roboto",
        "color": "white",
    },
    children=[
        html.H1(
            "Exposición de la población ocupada a la Inteligencia Artificial Generativa en América Latina",
            style={"textAlign": "center", "fontSize": "40px", "marginBottom": "40px", "color": "#f1f5f9"},
        ),
        html.Div(
            style={"display": "flex", "justifyContent": "center", "marginBottom": "20px"},
            children=[
                dcc.RadioItems(
                    id="metric-selector",
                    options=[
                        {"label": "Exposición directa (alfa)", "value": "gpt4_rubric1_alpha"},
                        {"label": "Exposición aumentada (beta)", "value": "gpt4_rubric1_beta"},
                        {"label": "Exposición total (gamma)", "value": "gpt4_rubric1_gamma"},
                    ],
                    value="gpt4_rubric1_beta",
                    inline=True,
                    style={"display": "flex", "gap": "15px", "fontSize": "14px"},
                    inputStyle={"marginRight": "6px", "marginLeft": "12px"},
                )
            ],
        ),

        # Sección 1: gradiente + mapa
        html.Div(
            style={"maxWidth": "1200px", "margin": "0 auto 30px auto"},
            children=[
                html.H2("Gradiente de exposición a la IA generativa", style={"marginTop": "10px"}),
                html.Label("Umbral de exposición (0–100):", style={"fontWeight": 600}),
                dcc.Slider(
                    id="thr-slider",
                    min=min_count,
                    max=max_count,
                    step=1,
                    value=10,
                    marks={i: str(i) for i in range(min_count, max_count + 1, 10)},
                    tooltip={"placement": "bottom", "always_visible": True},
                ),
                html.Div(id="thr-display", style={"marginBottom": "8px", "fontWeight": 600}),
                html.Div(
                    dcc.Graph(id="bars-graph", config={"displayModeBar": True}),
                    style={"backgroundColor": "#111827", "padding": "10px", "borderRadius": "12px",
                           "boxShadow": "0 10px 25px rgba(0,0,0,0.4)", "marginBottom": "20px"},
                ),
                html.Div(
                    dcc.Graph(id="fig-map"),
                    style={"backgroundColor": "#111827", "padding": "10px", "borderRadius": "12px",
                           "boxShadow": "0 10px 25px rgba(0,0,0,0.4)"},
                ),
                html.Div(
                    "Arriba: % de población ocupada con exposición ≥ al umbral seleccionado. Abajo: exposición promedio por país.",
                    style={"color": "#cbd5f5", "fontSize": "14px", "marginTop": "8px"},
                ),
            ],
        ),

        html.Hr(style={"borderColor": "#1f2937"}),

        # Sección 2: dashboard detallado por país
        html.H2("Descomposición interna de la exposición por país", style={"textAlign": "center", "marginTop": "20px"}),
        html.P(
            "Promedios ponderados por género, edad, educación, formalidad, quintil de ingreso, ocupación (ISCO-08) y rama de actividad (ISIC Rev.4).",
            style={"textAlign": "center", "color": "#cbd5f5"},
        ),
        html.Div(
            style={"maxWidth": "600px", "margin": "0 auto 30px auto", "backgroundColor": "#111827",
                   "padding": "15px 20px", "borderRadius": "12px",
                   "boxShadow": "0 10px 25px rgba(0,0,0,0.4)"},
            children=[
                html.Label("Selecciona país:", style={"fontWeight": "600"}),
                dcc.Dropdown(
                    id="country-dropdown",
                    options=[{"label": c, "value": c} for c in country_list],
                    value=country_list[0] if len(country_list) > 0 else None,
                    clearable=False,
                    style={"color": "#000"},
                ),
            ],
        ),

        html.Div(
            style={"display": "grid", "gridTemplateColumns": "minmax(0, 1fr)", "gap": "20px", "marginBottom": "20px"},
            children=[
                html.Div(dcc.Graph(id="fig-isco"),
                         style={"backgroundColor": "#111827", "padding": "10px", "borderRadius": "12px",
                                "boxShadow": "0 10px 25px rgba(0,0,0,0.4)"}),
                html.Div(dcc.Graph(id="fig-isic"),
                         style={"backgroundColor": "#111827", "padding": "10px", "borderRadius": "12px",
                                "boxShadow": "0 10px 25px rgba(0,0,0,0.4)"}),
            ],
        ),

        html.Div(
            style={"display": "grid", "gridTemplateColumns": "repeat(2, minmax(0, 1fr))", "gap": "20px"},
            children=[
                html.Div(dcc.Graph(id="fig-gender"),
                         style={"backgroundColor": "#111827", "padding": "10px", "borderRadius": "12px",
                                "boxShadow": "0 10px 25px rgba(0,0,0,0.4)"}),
                html.Div(dcc.Graph(id="fig-age"),
                         style={"backgroundColor": "#111827", "padding": "10px", "borderRadius": "12px",
                                "boxShadow": "0 10px 25px rgba(0,0,0,0.4)"}),
                html.Div(dcc.Graph(id="fig-education"),
                         style={"backgroundColor": "#111827", "padding": "10px", "borderRadius": "12px",
                                "boxShadow": "0 10px 25px rgba(0,0,0,0.4)"}),
                html.Div(dcc.Graph(id="fig-formal"),
                         style={"backgroundColor": "#111827", "padding": "10px", "borderRadius": "12px",
                                "boxShadow": "0 10px 25px rgba(0,0,0,0.4)"}),
            ],
        ),
        html.Div(
            style={"marginTop": "20px", "display": "grid", "gridTemplateColumns": "minmax(0, 1fr)"},
            children=[
                html.Div(dcc.Graph(id="fig-q-income"),
                         style={"backgroundColor": "#111827", "padding": "10px", "borderRadius": "12px",
                                "boxShadow": "0 10px 25px rgba(0,0,0,0.4)"}),
            ],
        ),
    ],
)

# ------------------------------------------------------------
# 8) Callbacks
# ------------------------------------------------------------
@app.callback(
    Output("bars-graph", "figure"),
    Output("thr-display", "children"),
    Input("thr-slider", "value"),
    Input("metric-selector", "value"),
)
def update_chart(thr, metric_col):
    result_df = metric_result_map.get(metric_col, pd.DataFrame({"index": []}))
    metric_label = metric_label_map.get(metric_col, metric_col)

    shares = interpolate_shares(thr, result_df)
    if not shares:
        fig = px.bar(title="Sin datos")
        fig.update_layout(template="plotly_white")
        return fig, f"Umbral actual: {thr}% | Métrica: {metric_label}"

    paises = list(shares.keys())
    valores = [shares[p] for p in paises]
    order = np.argsort(valores)[::-1]
    paises = [paises[i] for i in order]
    valores = [valores[i] for i in order]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=valores, y=paises, orientation="h",
            text=[f"{v:.2f}%" for v in valores],
            textposition="auto",
            hovertemplate="<b>%{y}</b><br>%{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"{metric_label}: población con exposición normalizada ≥ {thr}% por país",
        xaxis_title="Porcentaje de población ocupada",
        xaxis=dict(range=[0, 100]),
        margin=dict(l=90, r=30, t=60, b=50),
        height=560,
        template="plotly_white",
    )
    subtitle = f"Umbral actual: {thr}% | Métrica: {metric_label}"
    return fig, subtitle

@app.callback(
    Output("fig-map", "figure"),
    Input("metric-selector", "value"),
)
def update_map(metric_col):
    metric_label = metric_label_map.get(metric_col, metric_col)

    needed = {"iso3", "country", metric_col}
    if not needed.issubset(df_total.columns):
        fig = px.choropleth(title="Sin datos para el mapa")
        fig.update_layout(template="plotly_white")
        return fig

    df_country = (
        df_total.dropna(subset=["iso3", "country", metric_col])
        .groupby(["iso3", "country"])
        .apply(lambda g: np.average(g[metric_col], weights=g["weight"]))
        .reset_index(name="mean_exposure")
    )

    latin_america_iso3 = [
        "ARG","BOL","BRA","CHL","COL","CRI","CUB","DOM","ECU","SLV",
        "GTM","HND","MEX","NIC","PAN","PRY","PER","URY","VEN","BRB"
    ]
    df_country = df_country[df_country["iso3"].isin(latin_america_iso3)]

    if df_country.empty:
        fig = px.choropleth(title="Sin datos para el mapa")
        fig.update_layout(template="plotly_white")
        return fig

    fig_map = px.choropleth(
        df_country,
        locations="iso3",
        color="mean_exposure",
        hover_name="country",
        color_continuous_scale="Viridis_r",  # viridis invertido
        title=f"{metric_label}: exposición promedio en América Latina",
    )
    fig_map.update_geos(
        projection_type="mercator",
        visible=False,
        showcountries=True,
        showcoastlines=True,
        showland=True,
        landcolor="#F0F0F0",
        fitbounds="locations",
    )
    fig_map.update_layout(
        margin=dict(l=0, r=0, t=60, b=0),
        coloraxis_colorbar=dict(title="Exposición promedio"),
        template="plotly_white",
    )
    return fig_map

@app.callback(
    Output("fig-isco", "figure"),
    Output("fig-isic", "figure"),
    Output("fig-gender", "figure"),
    Output("fig-age", "figure"),
    Output("fig-education", "figure"),
    Output("fig-formal", "figure"),
    Output("fig-q-income", "figure"),
    Input("country-dropdown", "value"),
    Input("metric-selector", "value"),
)
def update_figures(selected_country, metric_col):
    if selected_country is None or "country" not in df_total.columns or metric_col not in df_total.columns:
        empty_fig = px.bar(title="Sin datos")
        empty_fig.update_layout(template="plotly_white")
        return (empty_fig,) * 7

    metric_label = metric_label_map.get(metric_col, metric_col)
    df_country = df_total[df_total["country"] == selected_country].copy()
    df_country = df_country[df_country[metric_col].notna()]
    yaxis_title = f"{metric_label} promedio"

    fig_isco = make_weighted_bar_topk(
        df_country, "isco_2008_es",
        f"{metric_label} promedio por ocupación (ISCO-08) - {selected_country}",
        metric_col, yaxis_title, "Ocupación (ISCO-08)", k=10, bar_color="#3b82f6"
    )

    fig_isic = make_weighted_bar_topk(
        df_country, "isic_rev4_es",
        f"{metric_label} promedio por rama de actividad (ISIC Rev.4) - {selected_country}",
        metric_col, yaxis_title, "Rama de actividad (ISIC Rev.4)", k=10, bar_color="#22c55e"
    )

    fig_gender = make_weighted_bar(
        df_country, "gender", gender_map,
        f"{metric_label} por género - {selected_country}",
        "Género", metric_col, yaxis_title
    )
    fig_age = make_weighted_bar(
        df_country, "age_group", age_group_map,
        f"{metric_label} por edad - {selected_country}",
        "Grupo de edad", metric_col, yaxis_title
    )
    fig_education = make_weighted_bar(
        df_country, "education", education_map,
        f"{metric_label} por educación - {selected_country}",
        "Educación", metric_col, yaxis_title
    )
    fig_formal = make_weighted_bar(
        df_country, "formal", formal_map,
        f"{metric_label} por formalidad - {selected_country}",
        "Condición laboral", metric_col, yaxis_title
    )
    fig_q_income = make_weighted_bar(
        df_country, "q_income_clean", q_income_map,
        f"{metric_label} por quintil de ingreso - {selected_country}",
        "Quintil", metric_col, yaxis_title
    )

    return fig_isco, fig_isic, fig_gender, fig_age, fig_education, fig_formal, fig_q_income

# ------------------------------------------------------------
# 9) Ejecutar app
# ------------------------------------------------------------
if __name__ == "__main__":
    # Para desarrollo local
    app.run_server(debug=True, host="0.0.0.0", port=8050)
